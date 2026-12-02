"""
Memory indicators for a long training run.

A `ctc` run on mini-librispeech was SIGKILLed three times on a 15.6GiB CI
runner, and the host-side sample taken every thirty seconds showed the
trainer climbing from 1.3GiB in epoch 1 to 9.3GiB by epoch 7, where the
runner ran out. That sample says *how much* and *when*; it cannot say
*what*, and without that the only remedy is to train fewer epochs.

What is missing is the composition. The loss path was ruled out locally
-- two thousand steps of `GraphLoss`, with fixed and with varying batch
shapes, held flat at about 400MiB -- so whatever accumulates needs the
real data path to show itself, and the real data path costs three and a
half hours a look. That is the case for instrumenting rather than
guessing again.

The reading is deliberately a *difference*. An absolute count says
little: a trainer legitimately holds a lexicon FST, a topology, cached
features and an optimiser state. A type whose instance count rises every
epoch and never falls is a leak, and naming that type is the whole
question -- `k2.Fsa` would point at the graph, `torch.Tensor` at a
retained autograd graph, `dict` or `list` at something the trainer
appends to.

The first real reading answered that question with a no, and the module
kept growing because of it. Two epochs on mini-librispeech: resident
808MiB, 7894MiB, 9130MiB, against live tensor storage of 130MiB, 169MiB,
169MiB and a tracked object count flat within four hundred of 961,000.
No Python type is accumulating, so there is nothing for a type name to
point at and 8.3GiB is held below Python -- which is what `trim_malloc`
is for, and why the per-epoch reading now takes a resident size either
side of it.

Taking the reading costs memory itself: `gc.get_objects()` builds a list
of every tracked object, which on a large run is millions of references.
So the resident size is read *before* that list exists, and the reading
is taken once an epoch rather than per step.

**And the answer, now that both readings are in, is that nothing leaks.**
glibc was holding the heap: run 45554764613 ended epoch 1 at 6030MiB and
epoch 2 at 6645MiB, and `malloc_trim(0)` took both back to the *same*
1058MiB. Identical post-trim sizes two epochs apart is the proof --
nothing accumulates, each epoch simply leaves about 5.5GiB of free heap
that glibc will not return of its own accord. `fit` trims once an epoch,
on every rank, which bounds the resident size at one epoch's allocation.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import gc
import os
import subprocess
import sys
import threading
import warnings
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

__all__ = [
    "rss_bytes",
    "trim_malloc",
    "count_live_objects",
    "tensor_bytes",
    "MemoryReporter",
]


def rss_bytes() -> Optional[int]:
    """
    The process's current resident size in bytes, or None if unavailable.

    The *current* size, not the peak: `resource.getrusage`'s `ru_maxrss`
    never decreases, so it cannot show a plateau or a release and is the
    wrong tool for watching growth. Note also that `ru_maxrss` is bytes on
    macOS and kilobytes on Linux, a unit difference that has already been
    misreported once in this project.

    Returns
    -------
    rss: Optional[int]
        Resident size in bytes, or None where it cannot be read.
    """
    # Linux: field 2 of /proc/self/statm is the resident set in pages.
    try:
        with open("/proc/self/statm", "r") as handle:
            resident_pages = int(handle.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        pass
    # Windows: the working set is the analogue of the resident set, read
    # through psapi with ctypes so that this needs no new dependency --
    # tier 1 installs pytest and pyyaml only, and an indicator that is
    # blank on a developer's own machine is an indicator they will not
    # use.
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            # The signatures are declared rather than left to ctypes'
            # defaults, and that is the whole of why a first attempt here
            # returned nothing. `GetCurrentProcess` hands back the
            # pseudo-handle -1; with the default `c_int` return type that
            # becomes a 32-bit -1, and passing it where a 64-bit HANDLE is
            # wanted truncates it, so the call fails and reports no error
            # anyone sees.
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.GetCurrentProcess.argtypes = []
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_Counters),
                wintypes.DWORD,
            ]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            ):
                return int(counters.WorkingSetSize)
        except Exception:
            pass
        return None
    # macOS and other POSIX systems: ps reports kilobytes.
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if out:
            return int(out.split()[0]) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


class PeakRss:
    """
    The highest resident size seen while a block of work runs.

    `rss_bytes` is deliberately the *current* size, so it says nothing
    about a transient peak -- and a transient peak is exactly what decides
    whether a configuration fits on a 15.6GiB runner. Three
    mini-librispeech runs were SIGKILLed by one, and the sampled profile
    of the decoder showed a resident size oscillating between about 5 and
    10GiB that came within 231MiB of death at one minute and died at the
    next. A mean would have reported both minutes as healthy.

    `resource.getrusage`'s `ru_maxrss` is the obvious alternative and
    cannot do this job: it is a high-water mark for the whole process that
    never decreases, so it cannot attribute a peak to one configuration of
    several measured in sequence. It is still worth reading **once** at
    the end, as an upper bound on what the sampling missed, and
    `max_rss_bytes` is here for that.

    **What this cannot see, stated because it bounds every conclusion
    drawn from it: a peak shorter than the sampling interval.** The
    sampler is a thread, so it observes the process between reads and a
    spike that allocates and frees inside one interval is invisible. That
    is why `samples` is reported alongside `peak`: a row with few samples
    has not been measured so much as glanced at. Comparing `peak` with
    `max_rss_bytes` at the end is the cheap check on whether anything was
    missed overall.

    The interval has to suit the reader, which is not uniform across
    platforms: on Linux `rss_bytes` reads `/proc/self/statm`, which is
    cheap enough to poll every few milliseconds, while on macOS it forks
    `ps`, which is not. Pass an interval that suits the platform rather
    than taking a default as portable -- `DEFAULT_RSS_INTERVAL` is the
    per-platform suggestion.

    Arguments
    ---------
    interval: float
        Seconds between reads.
    reader: Callable[[], Optional[int]]
        How to read the current resident size. Injected so the sampler
        can be tested without a real process to grow, which is the only
        way to assert that it keeps the *maximum* rather than the last or
        the mean.

    Attributes
    ----------
    peak: Optional[int]
        The largest reading taken, or None if none succeeded.
    samples: int
        How many readings succeeded, so an undersampled block is visible
        rather than silently reported as a measurement.
    """

    def __init__(
        self,
        interval: float = 0.01,
        reader: Callable[[], Optional[int]] = rss_bytes,
    ) -> None:
        self.interval = interval
        self.reader = reader
        self.peak: Optional[int] = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _observe(self) -> None:
        """Take one reading and keep it if it is the largest so far."""
        value = self.reader()
        if value is None:
            return
        self.samples += 1
        if self.peak is None or value > self.peak:
            self.peak = value

    def _run(self) -> None:
        # It waits before its first read rather than after, because the
        # read on entry has already taken one. The other order makes the
        # entry read a duplicate of the thread's first -- which was the
        # original shape here, and a mutation deleting the entry read
        # survived the tests twice because of it, the thread happening to
        # be scheduled in time. With this order the entry read is the
        # only one a block shorter than an interval gets, and losing it
        # fails a test rather than opening a race.
        #
        # `wait` rather than `sleep` so stopping does not have to pay out
        # the rest of an interval; it returns True once the flag is set,
        # which is the loop's exit.
        while not self._stop.wait(self.interval):
            self._observe()

    def __enter__(self) -> "PeakRss":
        # Sampled once before the thread starts, so a block shorter than
        # one interval still yields a reading rather than None -- a probe
        # that reports nothing for its quickest row looks broken -- and
        # so that memory already resident when the block begins is
        # counted. The probe allocates its input tensor before this
        # point, which is exactly that case.
        self._observe()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        # And once after, for the same reason: the peak may well be where
        # the work ended.
        self._observe()


#: Seconds between resident-size reads, per platform, because the reader
#: is not equally cheap everywhere -- `/proc/self/statm` on Linux against
#: a forked `ps` on macOS. Sampling a fork every 10ms would perturb the
#: measurement it is taking.
DEFAULT_RSS_INTERVAL = 0.01 if sys.platform.startswith("linux") else 0.2


def max_rss_bytes() -> Optional[int]:
    """
    The whole process's peak resident size, as the kernel recorded it.

    This is `ru_maxrss`, which never decreases -- so it is an upper bound
    on everything that has run, useful as a cross-check on `PeakRss` and
    useless for attributing a peak to one configuration of several.

    **The unit differs by platform**: `ru_maxrss` is kilobytes on Linux
    and bytes on macOS. That difference has been misreported in this
    project before, which is why the conversion lives here once rather
    than at each call site.

    Returns
    -------
    peak: Optional[int]
        Peak resident size in bytes, or None where `resource` is absent,
        which is Windows.
    """
    try:
        import resource
    except ImportError:
        # Windows has no `resource`. None rather than a guess: a zero
        # would read as "nothing was resident".
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def trim_malloc() -> Optional[bool]:
    """
    Ask glibc to return free heap pages to the operating system.

    This is a question rather than a remedy, and it is here because the
    first real reading made it the next one to ask. Over two epochs on
    mini-librispeech the resident size went 808MiB, 7894MiB, 9130MiB
    while the live tensor storage went 130MiB, 169MiB, 169MiB and the
    tracked object count stayed flat within four hundred. So the growth
    is **not** in Python: nothing the collector can see is accumulating,
    and 8.3GiB is unaccounted for by every tensor the process owns.

    What that leaves is the allocator. glibc serves large blocks from
    per-thread arenas and never returns a free block in a secondary arena
    to the kernel of its own accord, so a workload that allocates and
    frees large arrays across many threads -- which k2's intersection and
    torch's CPU kernels both are -- can hold a large resident size made
    entirely of memory it has already released. `malloc_trim` releases
    what it can, so the reading taken either side of it separates the two
    cases: a resident size that falls is free memory being held, and one
    that does not is memory genuinely still in use.

    Returns
    -------
    trimmed: Optional[bool]
        True if glibc released anything, False if it had nothing to
        release, and None where `malloc_trim` does not exist -- macOS,
        Windows and musl have no counterpart, so this is a Linux-only
        reading and the caller must treat None as "not asked".
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        trim = libc.malloc_trim
    except (OSError, AttributeError):
        # musl has no `libc.so.6` and no `malloc_trim`; a static build has
        # neither either. Nothing to report rather than an error.
        return None
    trim.restype = ctypes.c_int
    trim.argtypes = [ctypes.c_size_t]
    return bool(trim(0))


def _scan() -> Tuple[Dict[str, int], Optional[int]]:
    """
    Walk the live objects once, counting types and tensor storage.

    One pass rather than two, because the walk is the expensive part and
    `gc.get_objects()` allocates a list of every tracked object -- taking
    it twice doubles both the time and the memory the reading itself
    costs.

    Inspection is done with warnings suppressed. Touching an attribute of
    a deprecated alias during the walk raises `FutureWarning` from inside
    torch, which has nothing to do with the run being measured and would
    otherwise print once per reading.

    Returns
    -------
    counts: Dict[str, int]
        Type name to number of live instances.
    total: Optional[int]
        Bytes held by distinct live tensor storages, or None without
        torch.
    """
    try:
        import torch

        tensor_type = torch.Tensor
    except ImportError:
        tensor_type = None

    counts: Counter = Counter()
    seen = set()
    total = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in gc.get_objects():
            try:
                counts[type(obj).__name__] += 1
            except Exception:  # pragma: no cover - a broken __name__
                counts["<unknown>"] += 1
                continue
            if tensor_type is None:
                continue
            try:
                if not isinstance(obj, tensor_type):
                    continue
                storage = obj.untyped_storage()
                key = (storage.data_ptr(), storage.device)
            except Exception:
                # A tensor can raise on inspection -- a meta tensor, or
                # one whose storage has been freed. Skipping it is right:
                # it holds no resident memory to account for.
                continue
            if key[0] and key not in seen:
                seen.add(key)
                total += storage.nbytes()
    return dict(counts), (None if tensor_type is None else total)


def count_live_objects() -> Dict[str, int]:
    """
    Count the live garbage-collected objects by type name.

    Only objects the collector tracks are counted, which excludes plain
    integers and strings but includes every container, every instance of a
    class, and so every `k2.Fsa` and `torch.Tensor`.

    Returns
    -------
    counts: Dict[str, int]
        Type name to number of live instances.
    """
    return _scan()[0]


def tensor_bytes() -> Optional[int]:
    """
    The total storage of every live torch tensor, in bytes.

    Distinct storages are counted once, because a view and the tensor it
    views share their memory and adding both would double-count it. This
    is the figure that separates "the trainer is holding tensors" from
    "the allocator is holding memory the trainer has released".

    Returns
    -------
    total: Optional[int]
        Bytes held by live tensor storages, or None without torch.
    """
    return _scan()[1]


class MemoryReporter:
    """
    Report resident size and what grew since the previous reading.

    Arguments
    ---------
    top: int
        How many of the fastest-growing types to name, by default 6.

    Notes
    -----
    The first reading has nothing to compare against and so names no
    growers; it establishes the baseline. Keep one reporter for the run
    rather than one per epoch, or every reading is a first reading.
    """

    def __init__(self, top: int = 6):
        self.top = top
        self._previous: Optional[Dict[str, int]] = None

    def growth(self, counts: Dict[str, int]) -> List[Tuple[str, int]]:
        """
        The types that gained the most instances since the last reading.

        Arguments
        ---------
        counts: Dict[str, int]
            The current counts, as `count_live_objects` returns them.

        Returns
        -------
        growers: List[Tuple[str, int]]
            Type name and increase, largest first. Empty on the first
            reading, and types that did not grow are left out -- a leak is
            a rise that does not come back, so a fall is not interesting
            and a flat count is the normal case.
        """
        previous = self._previous
        self._previous = dict(counts)
        if previous is None:
            return []
        risen = [
            (name, count - previous.get(name, 0))
            for name, count in counts.items()
            if count - previous.get(name, 0) > 0
        ]
        risen.sort(key=lambda item: (-item[1], item[0]))
        return risen[: self.top]

    def report(self, label: str = "", trim: bool = False) -> str:
        """
        Take a reading and format it as one line for the log.

        Arguments
        ---------
        label: str
            Prefix identifying the reading, such as `epoch 3`.
        trim: bool
            Whether to call `trim_malloc` after the reading and report
            the resident size again. False by default, because the
            reading should be able to be taken without changing the
            process it measures; the training loop asks for it because
            the difference is the only thing that separates a held free
            heap from memory still in use.

        Returns
        -------
        line: str
            A single line: resident size, live tensor storage, the types
            that grew since the previous reading, and -- if asked -- what
            the allocator gave back.
        """
        # Read before `gc.get_objects()` exists, since that list is itself
        # millions of references on a large run.
        rss = rss_bytes()
        counts, tensors = _scan()
        growth = self.growth(counts)

        parts = [f"memory{' ' + label if label else ''}:"]
        parts.append(
            f"rss {rss / 2 ** 20:.0f}MiB" if rss is not None else "rss unavailable"
        )
        if tensors is not None:
            parts.append(f"tensors {tensors / 2 ** 20:.0f}MiB")
        parts.append(f"objects {sum(counts.values())}")
        if growth:
            grew = ", ".join(f"{name} +{count}" for name, count in growth)
            parts.append(f"grew: {grew}")
        if trim:
            trimmed = trim_malloc()
            if trimmed is None:
                parts.append("trim unavailable")
            else:
                after = rss_bytes()
                if after is None or rss is None:
                    parts.append(f"trimmed {trimmed}")
                else:
                    parts.append(
                        f"after trim {after / 2 ** 20:.0f}MiB "
                        f"(released {(rss - after) / 2 ** 20:.0f}MiB)"
                    )
        return " ".join(parts)
