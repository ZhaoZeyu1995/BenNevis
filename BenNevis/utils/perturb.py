"""
Three-way speed perturbation, without sox.

**Why this exists.** `egs/mini_librispeech/asr` trains on five hours of audio
and scores 35.22%, against 18.10% for Kaldi's own `tri3b` GMM and 10.7% for
its chain TDNN on the *same* five hours. The largest single thing those
recipes have and this one did not is **three-fold speed perturbation**: Ko et
al. (2015) resample each utterance at 0.9, 1.0 and 1.1, which trebles the
training set and is the standard first move on a corpus this small.

**How it is done here, and why not Kaldi's way.** Kaldi's
`utils/data/perturb_data_dir_speed.sh` rewrites `wav.scp` to pipe each
utterance through `sox ... speed 0.9`. That would put **sox** on the training
path, and CLAUDE.md records that `flac` is the only non-Python dependency left
there -- a goal-2 regression for a feature that needs no new binary. So the
factor is recorded *in the data directory*, as `utt2speed`, and the resampling
happens in Python where the waveform is already being read:
`run/make_fbank.py` applies it immediately before the filterbank. Nothing is
written to disc, so three-fold perturbation costs no corpus storage -- which
matters on a free runner with a 10GB cache budget and on a Kaggle session with
none.

**What this is equivalent to, stated honestly.** `sox speed X` reinterprets
the sample rate as `X * rate` and resamples back, so the audio changes
duration *and* pitch together -- that is the augmentation, not a side effect.
`speed_perturb` does exactly that arithmetic with
`torchaudio.functional.resample`, and the frame counts agree with sox's
definition to the sample. It is **not** bit-equivalent to Kaldi's output and
cannot be: sox's resampler and torchaudio's are different filter designs, the
same situation as the filterbank, where CLAUDE.md's rule is to state the
tolerance rather than to chase bits. What *is* exact is the identity case --
factor 1.0 returns the waveform unchanged, bit for bit, so the unperturbed
third of the data is untouched and the baseline cannot move for free.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

__all__ = [
    "SPEED_FACTORS",
    "SPEED_FILE",
    "PerturbError",
    "speed_perturb",
    "perturbed_prefix",
    "read_speeds",
    "perturb_data_dir",
]

#: The three factors of Ko et al. (2015), which is what Kaldi's
#: `perturb_data_dir_speed_3way.sh` applies.
SPEED_FACTORS: Tuple[float, ...] = (0.9, 1.0, 1.1)

#: The file recording each utterance's factor. Every utterance gets an
#: entry, the unperturbed ones included, so that a directory half way
#: through being built fails loudly rather than extracting some of its
#: features at the wrong speed.
SPEED_FILE = "utt2speed"

#: The files a perturbed copy carries over, and what to do with each.
#: Everything else is either derived later or would be stale -- see
#: `perturb_data_dir`.
_COPIED = ("wav.scp", "text", "utt2uniq", "utt2lang")


class PerturbError(Exception):
    """A data directory that cannot be perturbed, or must not be."""


def perturbed_prefix(factor: float) -> str:
    """
    The prefix an utterance and speaker id take at this factor.

    Kaldi's, so that a perturbed directory is readable beside one of its:
    `sp0.9-` and `sp1.1-`, and **no prefix at all at 1.0**, because the
    unperturbed copy is the original directory and renaming it would make
    every id in the WER ledgers and the captured references unrecognisable.

    Arguments
    ---------
    factor: float
        The speed factor.

    Returns
    -------
    prefix: str
        The prefix, empty at factor 1.0.
    """
    if factor == 1.0:
        return ""
    # Kaldi formats the factor with `%g`-like trailing-zero removal, so
    # 0.9 is `sp0.9-` and not `sp0.90-`.
    return f"sp{factor:g}-"


def speed_perturb(samples, rate: int, factor: float):
    """
    Resample a waveform by `factor`, changing its duration and pitch
    together, as `sox speed` does.

    The waveform's **scale is preserved**. Kaldi reads a wav and does not
    normalise, so samples are in int16 range and the log mel energies are
    about `log(32768 ** 2)` larger than they would be for a waveform in
    [-1, 1]. CLAUDE.md records that as a pinned property with an
    implausible symptom, so this returns the same scale it was given and
    does no normalisation of its own.

    Arguments
    ---------
    samples: numpy.ndarray or torch.Tensor
        The waveform, of shape `(n,)` or `(1, n)`.
    rate: int
        The sample rate in Hz.
    factor: float
        The speed factor. Above 1.0 the audio gets shorter and higher.

    Returns
    -------
    samples: torch.Tensor
        The resampled waveform, of the input's shape and dtype family,
        with `round(n / factor)` samples.
    """
    import torch
    import torchaudio

    if factor <= 0:
        raise PerturbError(f"a speed factor must be positive, but got {factor}")

    if not isinstance(samples, torch.Tensor):
        # `kaldiio` hands back a **read-only** array and `torch.as_tensor`
        # on one warns that writing to the tensor is undefined. Nothing
        # here writes to it, but a copy costs microseconds on a
        # twelve-second waveform and the warning would otherwise appear
        # once per run and be read as a defect.
        flags = getattr(samples, "flags", None)
        if flags is not None and not flags.writeable:
            samples = samples.copy()
        samples = torch.as_tensor(samples)
    # Identity, and bit-exact rather than a resample by 1.0, which would
    # put the unperturbed third of the data through a filter and move the
    # baseline for nothing.
    if factor == 1.0:
        return samples

    flat = samples.dim() == 1
    waveform = samples.unsqueeze(0) if flat else samples
    # `resample` needs a float; the input is int16-ranged and may be an
    # integer dtype, and the scale is restored on the way out.
    resampled = torchaudio.functional.resample(
        waveform.to(torch.float32),
        orig_freq=round(rate * factor),
        new_freq=rate,
    )
    if samples.dtype.is_floating_point:
        resampled = resampled.to(samples.dtype)
    else:
        # Rounding rather than truncation, and clamped to the dtype, so a
        # resampler's overshoot at a transient cannot wrap to the opposite
        # extreme -- which would be a click in the training data and
        # nothing in the logs.
        info = torch.iinfo(samples.dtype)
        resampled = resampled.round().clamp(info.min, info.max).to(samples.dtype)
    return resampled.squeeze(0) if flat else resampled


def read_speeds(data_dir: Path) -> Dict[str, float]:
    """
    Read a directory's `utt2speed`, or return an empty mapping when it has
    none.

    An absent file means "no perturbation", which is what every recipe's
    dev set and every unperturbed run has. An entry that is not a positive
    number is an error rather than a default, because the default would be
    to extract features at the wrong speed and say nothing.

    Arguments
    ---------
    data_dir: pathlib.Path
        The data directory.

    Returns
    -------
    speeds: Dict[str, float]
        Utterance id to factor.
    """
    path = Path(data_dir) / SPEED_FILE
    if not path.is_file():
        return {}
    speeds: Dict[str, float] = {}
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = line.split()
        if len(fields) != 2:
            raise PerturbError(
                f"{path}:{number}: expected 'uttid factor', got {line!r}"
            )
        try:
            factor = float(fields[1])
        except ValueError as failure:
            raise PerturbError(
                f"{path}:{number}: {fields[1]!r} is not a speed factor"
            ) from failure
        if factor <= 0:
            raise PerturbError(f"{path}:{number}: a factor must be positive")
        speeds[fields[0]] = factor
    return speeds


def _read(path: Path) -> List[Tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, _, rest = line.partition(" ")
        rows.append((key, rest))
    return rows


def _write(path: Path, rows: Iterable[Tuple[str, str]]) -> None:
    path.write_text(
        "".join(f"{key} {value}\n" if value else f"{key}\n" for key, value in rows),
        encoding="utf-8",
    )


def perturb_data_dir(
    source: Path,
    destination: Path,
    factors: Sequence[float] = SPEED_FACTORS,
) -> int:
    """
    Write a speed-perturbed copy of a data directory.

    Four rules decide what the copy holds, and three of them are about what
    it must **not** hold.

    **The ids are prefixed and so are the speakers'**, which is Kaldi's
    rule and is not cosmetic: CMVN is per speaker, so prefixing the speaker
    makes the statistics per `(speaker, factor)`. Pooling the three speeds
    under one speaker would normalise away part of the variation the
    perturbation exists to add.

    **`utt2dur` is scaled rather than copied**, by `1 / factor`, because
    the samplers batch on it and `Dataset` filters on it -- an unscaled
    duration would mis-sort every perturbed utterance and could filter the
    wrong ones out. `run/make_fbank.py` then overwrites it with the
    measured waveform's duration, which is exact; this value is what the
    directory is usable with in the meantime.

    **`utt2num_frames`, `feats.scp`, `feats.cmvn.scp`, `cmvn.scp` and
    `spk2utt` are not copied at all.** The first four describe features
    that do not exist yet for this directory and would be read by a later
    stage as though they did -- the stale-file hazard
    `BenNevis.utils.datadir` documents from the other side. `spk2utt` is
    derived from `utt2spk`, which is Kaldi's own rule.

    **`segments` is refused rather than handled.** With one, `wav.scp` is
    recording-indexed rather than utterance-indexed, so prefixing
    utterances would not touch the audio's keys and the mapping would
    break. Neither recipe has one.

    Arguments
    ---------
    source: pathlib.Path
        The data directory to perturb.
    destination: pathlib.Path
        Where to write the perturbed copy. Created if absent.
    factors: Sequence[float]
        The speed factors, by default `SPEED_FACTORS`.

    Returns
    -------
    utterances: int
        How many utterances the copy holds.
    """
    source, destination = Path(source), Path(destination)
    if not factors:
        raise PerturbError("at least one speed factor is needed")
    if len(set(factors)) != len(factors):
        raise PerturbError(f"the speed factors repeat: {list(factors)}")
    if (source / "segments").is_file():
        raise PerturbError(
            f"{source} has a segments file, so wav.scp is indexed by "
            f"recording rather than by utterance and prefixing the "
            f"utterance ids would not reach it"
        )
    for required in ("wav.scp", "utt2spk"):
        if not (source / required).is_file():
            raise PerturbError(f"{source}/{required} does not exist")

    destination.mkdir(parents=True, exist_ok=True)
    prefixes = [perturbed_prefix(factor) for factor in factors]

    for name in _COPIED:
        path = source / name
        if not path.is_file():
            continue
        rows = _read(path)
        _write(
            destination / name,
            [(f"{prefix}{key}", value) for prefix in prefixes for key, value in rows],
        )

    utt2spk = _read(source / "utt2spk")
    _write(
        destination / "utt2spk",
        [
            (f"{prefix}{utt}", f"{prefix}{spk}")
            for prefix in prefixes
            for utt, spk in utt2spk
        ],
    )

    if (source / "spk2gender").is_file():
        rows = _read(source / "spk2gender")
        _write(
            destination / "spk2gender",
            [(f"{prefix}{spk}", value) for prefix in prefixes for spk, value in rows],
        )

    if (source / "utt2dur").is_file():
        rows = _read(source / "utt2dur")
        scaled = []
        for prefix, factor in zip(prefixes, factors):
            for utt, value in rows:
                scaled.append((f"{prefix}{utt}", f"{float(value) / factor:.6f}"))
        _write(destination / "utt2dur", scaled)

    # **`spk2utt` is derived and written, and leaving it out broke stage
    # 2 on the first run of this.** `run/compute_cmvn_stats.py` requires
    # it -- statistics are per speaker unless `--per-utt` -- and it runs
    # *before* `fix_data_dir.py`, which is what would otherwise have
    # produced it. Kaldi's `copy_data_dir.sh` writes it for the same
    # reason. It is derived from the prefixed `utt2spk` rather than
    # prefixed from the source's copy, because `utt2spk` is primary and
    # `spk2utt` derived, which is Kaldi's own rule and the one
    # `BenNevis.utils.datadir` follows.
    speakers: Dict[str, List[str]] = {}
    for prefix in prefixes:
        for utt, spk in utt2spk:
            speakers.setdefault(f"{prefix}{spk}", []).append(f"{prefix}{utt}")
    _write(
        destination / "spk2utt",
        [(spk, " ".join(utts)) for spk, utts in speakers.items()],
    )

    _write(
        destination / SPEED_FILE,
        [
            (f"{prefix}{utt}", f"{factor:g}")
            for prefix, factor in zip(prefixes, factors)
            for utt, _ in utt2spk
        ],
    )
    return len(utt2spk) * len(factors)
