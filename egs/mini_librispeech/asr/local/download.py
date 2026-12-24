#!/usr/bin/env python3
"""
Fetch mini-librispeech's corpus and language models, without Kaldi.

Replaces `local/download_and_untar.sh` and `local/download_lm.sh`, the
last two things stage 0 took from the Kaldi checkout.

**It downloads 21MB of language model where Kaldi downloaded 815MB, and
that is the point of rewriting it rather than a liberty taken while
doing so.** Kaldi fetches three n-gram models -- `3-gram.arpa.gz` at
759,636,181 bytes, `3-gram.pruned.1e-7` at 34,094,057 and
`3-gram.pruned.3e-7` at 13,654,242 -- and symlinks them to `lm_tglarge`,
`lm_tgmed` and `lm_tgsmall`. This recipe reads **`tgsmall` alone**:
`run/format_lm.sh --suffix tgsmall` is the only consumer, and
`run/format_lm.sh` already dropped the `tgmed` graph Kaldi's
`format_lms.sh` built because nothing read it. So 793MB of the 815MB was
fetched, cached and never opened. At the 68 KB/s openslr has been
measured at from a CI runner that is over three hours, and it is 793MB of
a 10GB Actions cache budget the corpus caches already compete for.
`--all-lms` restores Kaldi's behaviour for anyone who wants all three.

**And `--lms` names which, which is what makes a larger model usable at
all.** `--all-lms` is all-or-the-minimum, so decoding with `tgmed` --
worth 1.27 points of WER, measured -- cost the whole 815MB to open 34MB
of it, *including the 759MB `tglarge` that cannot be used*: the unpruned
3-gram exceeds a 16GiB runner for Kaldi's `fstdeterminizestar` and for
our graph build alike. So the all-or-nothing flag priced the one
affordable upgrade at the cost of the unaffordable one. `--lms tgmed`
fetches 41MB.

**It shells out to `wget` rather than using `urllib`, deliberately.**
Three reasons, and the first is the one that matters: the nightly points
`WGETRC` at `.github/wgetrc` to coarsen the progress meter to
`dot:giga`, which is what lets a whole recipe's output fit inside the
~2MB live log buffer while keeping the transfer *rate* -- and the rate is
what showed openslr serving at 68 KB/s. A Python downloader would have
to reimplement both halves of that. Second, `run.sh` passes URLs with no
scheme (`www.openslr.org/resources/31`), which `wget` resolves and
`urllib` rejects. Third, `wget` is already required by the recipe's
environment, so this adds no dependency.

The untarring drops Kaldi's `-v`. A verbose extraction of
`train-clean-5` is some 1,500 lines of the log budget the paragraph above
exists to protect, and the file list is recoverable from the archive.

Usage
-----
    local/download.py --corpus ./corpus \\
        --data-url www.openslr.org/resources/31 \\
        --lm-url www.openslr.org/resources/11 \\
        --lm-dir data/local/lm

Authors:
 * Zeyu Zhao (The University of Edinburgh) 2024
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

#: The corpus parts this recipe uses, with the archive size Kaldi expects.
#: Kaldi checks each archive against *either* size rather than its own, so
#: a mismatch here is reported rather than fatal -- see `_size_ok`.
PARTS: Dict[str, int] = {
    "dev-clean-2": 126046265,
    "train-clean-5": 332954390,
}

#: Every language-model file, with the exact size Kaldi expects.
LM_FILES: Dict[str, int] = {
    "3-gram.arpa.gz": 759636181,
    "3-gram.pruned.1e-7.arpa.gz": 34094057,
    "3-gram.pruned.3e-7.arpa.gz": 13654242,
    "librispeech-lexicon.txt": 5627653,
    "librispeech-vocab.txt": 1737588,
    # **The LM training text, and nothing in the recipe reads it.** It is
    # the corpus LibriSpeech's own n-grams were estimated from -- some 40
    # million sentences -- and it is here for a *neural* language model to
    # train on, since rescoring with one is the author's standing
    # requirement and a model trained on this corpus's own 1,519
    # transcripts would not come close to `tglarge`. Fetched only when
    # `--lm-text` asks, because 1,437MiB is sixty-five times what a
    # decoding run needs and this file is the one thing here that no
    # stage opens.
    #
    # The size is from a range request against openslr rather than from
    # the documentation: `Content-Range: bytes 0-0/1507274412`.
    "librispeech-lm-norm.txt.gz": 1507274412,
}

#: The LM training text's name, named once because three places refer to
#: it -- the table, `--all-lms`'s exclusion and `--lm-text`'s help -- and
#: a name written out three times is a name that drifts.
LM_TEXT = "librispeech-lm-norm.txt.gz"

#: The two files every run needs whatever it decodes with: the lexicon
#: `prepare_dict.py` reads and the vocabulary its guard checks.
LM_ALWAYS = (
    "librispeech-lexicon.txt",
    "librispeech-vocab.txt",
)

#: The names `format_lm.sh` and `prepare_dict.py` look for, and the file
#: each is a symlink to. Kaldi makes all five; one per file fetched is
#: made here, so a name that was not downloaded is absent rather than
#: dangling.
LM_LINKS: Dict[str, str] = {
    "lm_tglarge.arpa.gz": "3-gram.arpa.gz",
    "lm_tgmed.arpa.gz": "3-gram.pruned.1e-7.arpa.gz",
    "lm_tgsmall.arpa.gz": "3-gram.pruned.3e-7.arpa.gz",
    "librispeech-lexicon.txt": "librispeech-lexicon.txt",
    "librispeech-vocab.txt": "librispeech-vocab.txt",
}

#: The suffixes `--lms` accepts, which are `LM_LINKS`' own names with the
#: `lm_` and `.arpa.gz` stripped -- read off that table rather than
#: listed, because two tables of one mapping is how the two come to
#: disagree, and what they would disagree about is which grammar a
#: reported WER was measured against.
LM_SUFFIXES: Tuple[str, ...] = tuple(
    name[len("lm_") : -len(".arpa.gz")] for name in LM_LINKS if name.startswith("lm_")
)


def arpa_for(suffix: str) -> str:
    """The archive `lm_<suffix>.arpa.gz` is a symlink to."""
    return LM_LINKS[f"lm_{suffix}.arpa.gz"]


def files_for(suffixes: Iterable[str]) -> Tuple[str, ...]:
    """
    Every file needed to decode with `suffixes`, in `LM_FILES` order.

    Ordered by the table rather than by the argument, so two equivalent
    requests fetch in one order and a log stays diffable.

    Arguments
    ---------
    suffixes: Iterable[str]
        One or more of `LM_SUFFIXES`.

    Returns
    -------
    Tuple[str, ...]
        Names drawn from `LM_FILES`.
    """
    wanted = {arpa_for(suffix) for suffix in suffixes} | set(LM_ALWAYS)
    return tuple(name for name in LM_FILES if name in wanted)


#: What a default run opens: `tgsmall` plus the two constants above.
#: Derived rather than written out, so it cannot drift from `files_for`.
NEEDED_LM_FILES: Tuple[str, ...] = files_for(("tgsmall",))


#: What `wget` is told to retry, and why each is listed.
#:
#: **`wget` retries a dropped connection by default and a 503 not at
#: all**, and openslr serves 503 under load: on 23 December it took two
#: queued Kaggle GPU dispatches down inside a second, before either had
#: fetched a byte, because stage 0 is the first thing a session runs and
#: a failed part is fatal. The recipe cannot cache its way out of that --
#: a Kaggle session has no cache -- so the fetch has to survive a
#: refusal that the mirror will answer differently a minute later.
#:
#: `--retry-on-http-error` is what makes that happen; `--tries` alone
#: does not, because `wget` treats a 5xx as a final answer. The list is
#: the transient statuses only: 503 and 429 are "come back later" and
#: 500, 502 and 504 are a gateway between us and the file. A 404 is
#: **not** here, and must not be -- a part that does not exist should
#: fail at once rather than five times over.
#:
#: **This said "five tries 30 seconds apart is at most two minutes of
#: waiting", and it was wrong by a factor of twelve.** `--waitretry`
#: ramps *from one second*, adding a second per failure up to its
#: ceiling, so five tries wait 1 + 2 + 3 + 4 = ten seconds and never
#: reach 30 at all. The sentence even stated the mechanism -- "ramps to
#: that ceiling rather than sleeping it each time" -- and then totalled
#: it as though each wait were the ceiling.
#:
#: Measured, not reasoned: the dropout-0.3 dispatch of 23 December
#: retried at 17:01:48, :50, :53 and :58, which is **ten seconds across
#: four retries**, and openslr was still refusing. So the first version
#: of this protected against a blip of seconds where the outage it was
#: written for lasted minutes.
#:
#: `RETRY_SECONDS` below computes the real total from these flags, and a
#: test asserts it clears two minutes -- so the claim cannot drift from
#: the arithmetic again, which is what happened here.
#:
#: **Retrying is a band-aid and the honest fix is not to depend on
#: openslr per session.** A Kaggle session has no cache, so every
#: dispatch re-downloads 458MB, and a mirror attached as a dataset would
#: remove the dependency outright. That is the thing to build; this is
#: what keeps a transient 503 from costing a queued GPU slot until it
#: exists.
RETRY_ARGS: Tuple[str, ...] = (
    "--tries=16",
    "--waitretry=30",
    "--retry-on-http-error=503,429,500,502,504",
)


def _retry_seconds(args: Tuple[str, ...] = RETRY_ARGS) -> int:
    """
    How long `RETRY_ARGS` really waits, computed from the flags.

    `wget` waits one second after the first failure, two after the
    second and so on, capped at `--waitretry`. The total is therefore
    the sum of that ramp over every retry, which is **not** the ceiling
    times the number of tries -- the mistake this function exists to
    stop anyone making twice.

    Arguments
    ---------
    args: Tuple[str, ...]
        The flags to read, `RETRY_ARGS` by default.

    Returns
    -------
    int
        Seconds spent waiting across every retry, excluding the
        requests themselves.
    """
    tries = next(int(a.split("=")[1]) for a in args if a.startswith("--tries="))
    ceiling = next(int(a.split("=")[1]) for a in args if a.startswith("--waitretry="))
    return sum(min(attempt, ceiling) for attempt in range(1, tries))


#: The openslr hosts that serve this corpus, in the order to try them.
#:
#: **Retrying one host harder is a band-aid, and five dispatches have now
#: been lost to it.** openslr answers 503 under load and the retry only
#: buys seconds; what the fetch really lacks is somewhere else to ask.
#: openslr publishes mirrors, so it has one.
#:
#: Checked on 24 December before this list was written, because a mirror
#: that served a catch-all page for every path would be **worse** than no
#: mirror -- the download would succeed and leave a corrupt archive.
#: A `HEAD` is not enough to see that: both mirrors answer it 200 with no
#: `content-length`. A range request is, and all three hosts serve
#: `application/x-gzip` with identical leading bytes and identical totals
#: -- 126,046,265 for `dev-clean-2.tar.gz` -- on the corpus path and the
#: language-model path alike. So they are copies rather than redirects,
#: and `_size_ok` is comparing against the same bytes whichever answers.
#:
#: **`us.openslr.org` is deliberately absent.** openslr lists it, and it
#: refused a connection outright on the same probe where the other three
#: answered. A dead host in this list costs a connect timeout on every
#: fallback, so the list is what was measured live rather than what the
#: site advertises.
MIRRORS: Tuple[str, ...] = (
    "www.openslr.org",
    "openslr.elda.org",
    "openslr.magicdatatech.com",
)


def _host_of(url: str) -> str:
    """
    The host of a URL that may have no scheme.

    Arguments
    ---------
    url: str
        The URL, with or without a scheme.

    Returns
    -------
    str
        Its host, lower-cased, or `""` if it has none.
    """
    return url.rpartition("://")[2].split("/", 1)[0].lower()


def _with_host(url: str, host: str) -> str:
    """
    The same URL against a different host.

    Arguments
    ---------
    url: str
        The URL, with or without a scheme.
    host: str
        The host to put in its place.

    Returns
    -------
    str
        The URL with its host replaced and its scheme and path kept.

    Notes
    -----
    Rebuilt from the parts rather than by `str.replace`, which would also
    rewrite a host that happened to appear further along the path.
    """
    scheme, sep, rest = url.rpartition("://")
    _, slash, path = rest.partition("/")
    return f"{scheme}{sep}{host}{slash}{path}"


def _candidates(url: str) -> Tuple[str, ...]:
    """
    The URL, followed by the same file on every other openslr mirror.

    Arguments
    ---------
    url: str
        The URL, which may have no scheme.

    Returns
    -------
    Tuple[str, ...]
        The URL alone where its host is not one this list knows, and the
        URL followed by the alternatives where it is.

    Notes
    -----
    **A host this function does not recognise is returned untouched, and
    that is the whole of its safety.** Substituting the host of any URL
    would mean a recipe pointed at some other server quietly fetching
    from openslr instead -- a download that succeeds while answering a
    different question, which is this project's "wrong rather than
    broken" shape and the one that costs a run rather than a minute.
    """
    host = _host_of(url)
    if host not in MIRRORS:
        return (url,)
    return (url,) + tuple(
        _with_host(url, mirror) for mirror in MIRRORS if mirror != host
    )


def _wget(url: str, output: Path) -> bool:
    """
    Fetch one URL to one path with `wget`, retrying a transient refusal
    and then falling back to openslr's mirrors.

    Arguments
    ---------
    url: str
        The URL, which may have no scheme.
    output: Path
        Where to write it.

    Returns
    -------
    bool
        Whether any host served it, `wget` exiting zero.

    Notes
    -----
    A file that is simply absent now costs one attempt per mirror rather
    than one. That is accepted rather than worked around: a 404 comes
    back at once, so three of them are still immediate, and telling one
    apart from a 503 would mean parsing `--server-response` to save no
    measurable time.

    Each attempt passes `-O`, which truncates, so a mirror never
    continues another's partial file.
    """
    for attempt, candidate in enumerate(_candidates(url)):
        if attempt:
            print(
                f"trying the mirror at {_host_of(candidate)}",
                file=sys.stderr,
            )
        completed = subprocess.run(
            [
                "wget",
                "--no-check-certificate",
                *RETRY_ARGS,
                "-O",
                str(output),
                candidate,
            ],
            check=False,
        )
        if completed.returncode == 0:
            return True
    return False


def _size_ok(path: Path, expected: int, known: List[int]) -> bool:
    """
    Whether a file on disc is the size it should be.

    Arguments
    ---------
    path: Path
        The file.
    expected: int
        The size for this particular name.
    known: List[int]
        Every size this kind of file is known to have. Kaldi accepts any
        of them, and that tolerance is kept: rejecting a good archive
        because a recorded constant is stale would delete it and
        re-download it, which on a 332MB file over openslr is the most
        expensive possible way to be wrong. A size that is known but not
        the expected one is reported.

    Returns
    -------
    bool
        Whether to accept the file as complete.
    """
    actual = path.stat().st_size
    if actual == expected:
        return True
    if actual in known:
        print(
            f"warning: {path} is {actual} bytes, which is a known size but "
            f"not the {expected} expected for it; accepting it",
            file=sys.stderr,
        )
        return True
    return False


def fetch_part(corpus: Path, url: str, part: str) -> bool:
    """
    Download and unpack one corpus part, unless it is already there.

    Arguments
    ---------
    corpus: Path
        The directory holding the archives and `LibriSpeech/`.
    url: str
        The base URL.
    part: str
        One of `PARTS`.

    Returns
    -------
    bool
        Whether the part is now unpacked.

    Notes
    -----
    The `.complete` sentinel inside the unpacked part is Kaldi's and is
    kept, because the corpus cache restores the unpacked tree and this is
    what stops a cached run paying for the download again.
    """
    if part not in PARTS:
        print(
            f"expected a corpus part to be one of {' '.join(PARTS)}, "
            f"but got '{part}'",
            file=sys.stderr,
        )
        return False

    if (corpus / "LibriSpeech" / part / ".complete").is_file():
        print(f"part {part} was already successfully extracted, nothing to do")
        return True

    archive = corpus / f"{part}.tar.gz"
    known = sorted(set(PARTS.values()))
    if archive.is_file() and not _size_ok(archive, PARTS[part], known):
        print(
            f"removing {archive}: its size {archive.stat().st_size} is not "
            f"that of any known archive",
            file=sys.stderr,
        )
        archive.unlink()

    if not archive.is_file():
        print(f"downloading {part}.tar.gz; this may take some time")
        if not _wget(f"{url}/{part}.tar.gz", archive):
            print(f"error downloading {part}.tar.gz", file=sys.stderr)
            return False

    # No `-v`: see the module docstring on the log budget.
    completed = subprocess.run(
        ["tar", "-xzf", str(archive.name)], cwd=corpus, check=False
    )
    if completed.returncode != 0:
        print(f"error un-tarring {archive}", file=sys.stderr)
        return False

    (corpus / "LibriSpeech" / part / ".complete").touch()
    print(f"successfully downloaded and un-tarred {archive}")
    return True


def fetch_lms(corpus: Path, url: str, lm_dir: Path, names) -> bool:
    """
    Download the language-model files and make the recipe's symlinks.

    Arguments
    ---------
    corpus: Path
        Where the files are stored, so the corpus cache covers them.
    url: str
        The base URL.
    lm_dir: Path
        Where the symlinks go, usually `data/local/lm`.
    names: Iterable[str]
        Which of `LM_FILES` to fetch.

    Returns
    -------
    bool
        Whether every requested file is present at its expected size.
    """
    corpus.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)
    wanted = list(names)

    for name in wanted:
        expected = LM_FILES[name]
        target = corpus / name
        if target.is_file() and _size_ok(target, expected, [expected]):
            print(f"'{name}' already exists and appears to be complete")
            continue
        print(f"downloading '{name}' into '{corpus}'")
        if not _wget(f"{url}/{name}", target):
            print(f"error downloading {name}", file=sys.stderr)
            return False
        if not target.is_file() or target.stat().st_size != expected:
            print(f"{name}: file size mismatch", file=sys.stderr)
            return False

    resolved = corpus.resolve()
    for link, name in LM_LINKS.items():
        if name not in wanted:
            continue
        path = lm_dir / link
        if path.is_symlink() or path.exists():
            path.unlink()
        path.symlink_to(resolved / name)
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download mini-librispeech's corpus and language models."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--data-url", required=True)
    parser.add_argument("--lm-url", required=True)
    parser.add_argument("--lm-dir", type=Path, required=True)
    parser.add_argument(
        "--parts",
        nargs="*",
        default=list(PARTS),
        help="which corpus parts to fetch. `--parts` with nothing after "
        "it fetches none of the audio, which is what a graph-only job "
        "wants: the language model and the lexicon are 21MB against the "
        "corpus's 458MB, and a determinisation or graph probe reads no "
        "audio at all.",
    )
    parser.add_argument(
        "--lms",
        nargs="+",
        default=["tgsmall"],
        choices=LM_SUFFIXES,
        metavar="SUFFIX",
        help="which n-gram models to fetch, by the suffix the recipe "
        "decodes with. tgsmall is 20MiB and tgmed 40MiB; tglarge is "
        "731MiB and cannot be composed into a decoding graph on a 16GiB "
        "runner -- it can be *rescored* against, which reads the n-grams "
        "the hypotheses ask for and composes nothing, so the recipe's "
        "`--rescore_lm` asks for it here.",
    )
    parser.add_argument(
        "--all-lms",
        action="store_true",
        help="fetch every n-gram model, as Kaldi did -- 815MB. Prefer "
        "--lms, which fetches the one being decoded with.",
    )
    parser.add_argument(
        "--lm-text",
        action="store_true",
        help=f"also fetch {LM_TEXT}, the LM training corpus -- 1,437MiB, "
        "which no stage of this recipe reads. It is for training a "
        "neural language model to rescore with.",
    )
    args = parser.parse_args(argv)

    args.corpus.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        if not fetch_part(args.corpus, args.data_url, part):
            return 1

    # **`--all-lms` means every n-gram, not every file in the table.**
    # It restores Kaldi's behaviour, which fetched three models and no
    # training text; sweeping the 1,437MiB corpus in with it would make
    # a flag documented as 815MB fetch 2.2GB. `--lm-text` is its own
    # request because it is its own purpose.
    names = (
        [name for name in LM_FILES if name != LM_TEXT]
        if args.all_lms
        else list(files_for(args.lms))
    )
    if args.lm_text:
        names.append(LM_TEXT)
    if not fetch_lms(args.corpus, args.lm_url, args.lm_dir, names):
        return 1

    total = sum(LM_FILES[name] for name in names)
    print(f"{parser.prog}: language models ready ({total / 2**20:.0f}MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
