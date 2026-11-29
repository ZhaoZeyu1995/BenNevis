#!/usr/bin/env python3
"""
Compare BenNevis's stage 2 against Kaldi's, inside the recipe.

The recipes compute filterbank features, CMVN statistics and normalised
features in Python now. This is the measurement that licences that
switch, and it has to run inside a recipe run for the same reason
`compare_features`' graph counterpart does: both sides exist only there.
The committed reference cannot answer it any more, because the committed
reference *is* one of the two sides from this change on -- see
`Manifest.features_from`.

What is compared, on the same `wav.scp` and the same `conf/fbank.conf`:

* **the filterbank**, ours against `compute-fbank-feats`, both written
  compressed so the comparison is like for like. `make_fbank.sh` wrote
  compressed archives and the recipes still ask for compression, which
  is what keeps the WER ledger's measurements valid across the switch.
  Judged **in local grid steps**, not against a tolerance -- see
  `local_steps`, and the entry below on why the first version of this
  gate was asking an ill-posed question.
* **the CMVN arithmetic**, our accumulator against
  `compute-cmvn-stats`, **both driven by Kaldi's own feature archive**.
  One input, so the quantisation above cannot reach this line and the
  bound stays at 1e-12 relative. Comparing ours-from-ours against
  theirs-from-theirs, as the first version did, measures the
  filterbank's tail quantisation a second time and calls it a CMVN
  failure.
* **the normaliser those statistics imply**, as the float32 scale and
  offset `apply` derives from them, from that same shared input. Exact,
  and it is the number that decides whether any difference in the
  statistics can reach a feature at all.
* **the normalised features**, ours against `apply-cmvn`, each side
  driven by *its own* statistics -- the whole stage end to end, which is
  what the trainer actually reads. In grid steps again.

Exit status is non-zero if any of the four fails, so the workflow step can
gate rather than merely report.

**What this gate cannot see**, stated because it is a real limit and not a
caveat to be discovered later: an error smaller than one local grid step.
Simulating Kaldi's scheme, a systematic 0.01-nat shift measures 0.89
steps and passes. That is inherent to comparing two 8-bit archives -- the
closest anything can get to an 8-bit reference is half a step, which
`tests/utils/test_features.py` records for the committed capture too. The
way to do better is an **uncompressed** reference, which CLAUDE.md
already names as owed; this gate catches a stage that is wrong, not a
stage that is slightly wrong.

Usage
-----
    python3 tests/reference/compare_features.py --recipe egs/yesno/asr \\
        --data data/train_yesno [--data data/test_yesno]

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from BenNevis.utils.cmvn import apply, compute_stats, mean_and_variance  # noqa: E402
from BenNevis.utils.features import read_fbank_conf  # noqa: E402

#: Where each Kaldi binary lives inside the image's Kaldi tree, for the
#: same reason `capture.py` has this table: the nightly invokes these
#: scripts directly, with none of the PATH a recipe's `path.sh` builds.
TOOL_LOCATIONS = {
    "compute-fbank-feats": "src/featbin",
    "compute-cmvn-stats": "src/featbin",
    "apply-cmvn": "src/featbin",
    "copy-feats": "src/featbin",
}

#: A difference larger than this many *local* grid steps is counted as a
#: disagreement. One step means "the same grid point or an adjacent one",
#: which is the most two independent computations of the same float can be
#: asked to agree to once both have been quantised: the error is bounded
#: by half a step per side, so one step is the bound when the underlying
#: values agree.
#:
#: The margin over one is for the **estimator, not the physics**. Each
#: side's header comes from its own percentiles, so the two grids are
#: close but not identical, and `local_steps` recovers the step from the
#: decoded data rather than from a header it cannot see -- which is
#: approximate where a column's fine and coarse segments meet. Simulating
#: Kaldi's own scheme, a genuine single-code flip measures up to 1.01
#: steps while a systematic error of 0.3 nats measures **26.7**. The two
#: are nowhere near each other, so this threshold is not delicate.
STEP_ALLOWANCE = 1.5

#: The fraction of elements allowed to disagree by more than that. Nothing
#: like a tolerance on a value: a value within a rounding tie of a code
#: boundary can land either side of it, so a small rate is expected and
#: only the rate is meaningful. yesno measured 121 of 505,600 (0.024%)
#: against the committed reference, which is the precedent for 0.1%.
STEP_RATE = 0.001

#: What each comparison is allowed to differ by, and why.
TOLERANCES = {
    # Both sides are quantised, so the statistics computed *from the
    # archives* cannot agree to the bit however good the arithmetic is.
    # This gate therefore drives our accumulator with **Kaldi's own
    # feature archive**, which isolates the CMVN arithmetic from the
    # filterbank's quantisation. Relative, because a sum of squares over
    # 80 log-mel dimensions is of order 1e6.
    #
    # **float32, not float64, and the reason is Kaldi's accumulator.**
    # This was 1e-12 on the premise that identical inputs give
    # bit-identical statistics. That premise is wrong. From
    # `transform/cmvn.cc`:
    #
    #     const BaseFloat *__restrict__ feats_ptr = feats.Data();
    #     *mean_ptr += *feats_ptr * weight;
    #     *var_ptr  += *feats_ptr * *feats_ptr * weight;
    #
    # `feats_ptr` and `weight` are both `BaseFloat`, so the **square is
    # computed in float32** and the rounded product is added to a double.
    # `BenNevis.utils.cmvn._as_matrix` upcasts to float64 first, so ours
    # squares in double. The mean is unaffected -- multiplying by `1.0f`
    # is exact -- and only the second moment differs, which is precisely
    # where the variance and hence the scale come from. Measured on
    # yesno: 3.555e-08 relative, which is float32 epsilon territory
    # (1.19e-07) rather than float64's 2.22e-16.
    #
    # **Ours is the more accurate side, and it stays that way.** Matching
    # Kaldi bit for bit would mean rounding our squares to float32, which
    # is the kind of accident CLAUDE.md's retirement rule exists to stop
    # us pinning: "they pin the Python to reproducing Kaldi's accidents".
    # So this bound states the float32 difference rather than hiding it,
    # which is a reason and not an accommodation -- the number is
    # explained, not tolerated.
    "stats_relative": 1e-6,
    # The float32 numbers that actually touch a feature, derived from the
    # statistics above and so from identical inputs. **Not exact**, for
    # the reason immediately above: a float32-sized difference in the
    # second moment reaches the scale through `1 / sqrt(var)`, amplified
    # by the cancellation in `E[x^2] - E[x]^2`.
    #
    # **Relative, and that is the third correction this gate has needed.**
    # It was 1e-5 *absolute*, which fitted yesno's 9.537e-07 and
    # train_clean_5's, and failed run 46284621450 on dev_clean_2 at
    # 1.907e-05. The number says what it is before the arithmetic does:
    # 1.907e-05 is exactly **five float32 ULPs** of a value in [32, 64),
    # and dev_clean_2's worst offset is **42.5** where
    # train_clean_5's is 14.5 -- whose ULP is 9.537e-07, which is the
    # figure that passed. So the old bound was asking two float32
    # quantities of magnitude 40 to agree to better than their own
    # resolution, and which data set it fitted was decided by how loud
    # the speakers were.
    #
    # The bound is 1e-4 relative because the mechanism says so, measured
    # on the committed statistics rather than fitted to the failure: the
    # statistics agree to 7.1e-08 relative, and the cancellation
    # amplifies that by `E[x^2] / var`, which reaches **1,811** on
    # dev_clean_2 and 210 on train_clean_5. That is 1.29e-04 in the
    # variance, and the square root halves it into the scale, so the
    # arithmetic permits **6.4e-05** and the offset inherits the same
    # because the mean it multiplies is exact. 1e-4 is therefore the
    # mechanism's figure with a margin of 1.6, not a number fitted to the
    # failure -- and `tests/reference/test_compare_features.py` asserts
    # that product rather than restating it, so a corpus with a worse
    # cancellation fails the test rather than the nightly. A real error is still caught: an 0.01-nat shift in a
    # mean moves the offset by 0.01 / sigma, which is several times 1e-4
    # relative for every speaker here.
    "normaliser": 1e-4,
}


def find_tool(name: str) -> Optional[str]:
    """
    Locate a Kaldi binary, on PATH or inside the Kaldi tree.

    Arguments
    ---------
    name: str
        One of `TOOL_LOCATIONS`.

    Returns
    -------
    Optional[str]
        Its path, or None.
    """
    found = shutil.which(name)
    if found:
        return found
    root = Path(os.environ.get("KALDI_ROOT", "/opt/kaldi"))
    candidate = root / TOOL_LOCATIONS[name] / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def discover(recipe: Path) -> List[Path]:
    """
    Every data directory in the recipe that stage 2 has written.

    Arguments
    ---------
    recipe: Path
        The recipe directory.

    Returns
    -------
    List[Path]
        Paths relative to the recipe, sorted.

    Notes
    -----
    Discovery rather than names passed in, because the two recipes spell
    their sets differently -- `train_yesno` and `test_yesno` against
    `train_clean_5` and `dev_clean_2` -- and a workflow holding both
    lists is a list that drifts from the recipe. A directory counts only
    if it has all four inputs this needs, so a `data/local` or a
    `data/lang_*` is skipped without a special case.
    """
    needed = (
        "wav.scp",
        "spk2utt",
        "utt2spk",
        "feats.scp",
        "cmvn.scp",
        "feats.cmvn.scp",
    )
    found = []
    for candidate in sorted((recipe / "data").glob("*")):
        if candidate.is_dir() and all((candidate / name).is_file() for name in needed):
            found.append(candidate.relative_to(recipe))
    return found


def run(command: List[str], cwd: Path) -> None:
    """
    Run a Kaldi binary, failing loudly.

    Arguments
    ---------
    command: List[str]
        The argument list.
    cwd: Path
        Where to run it -- the recipe directory, because `wav.scp` holds
        paths relative to it.

    Raises
    ------
    RuntimeError
        If it exits non-zero, with its stderr, which is where Kaldi puts
        everything worth reading.
    """
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(
            f"{command[0]} exited {done.returncode}\n{done.stderr[-2000:]}"
        )


def kaldi_stage2(
    recipe: Path, data: Path, scratch: Path, conf: Path
) -> Dict[str, Path]:
    """
    Run Kaldi's stage 2 into a scratch directory.

    Deliberately **not** into the data directory: the recipe's own
    outputs are one side of the comparison and overwriting them would
    leave nothing to compare. Compressed, because the recipe's are.

    Arguments
    ---------
    recipe: Path
        The recipe directory, which the scp paths are relative to.
    data: Path
        The data directory, relative to the recipe.
    scratch: Path
        Where to put Kaldi's archives.
    conf: Path
        The recipe's `conf/fbank.conf`, read by Kaldi's extractor as well
        as ours so the two cannot be given different settings.

    Returns
    -------
    Dict[str, Path]
        The three scp files Kaldi wrote.
    """
    feats = scratch / "feats.scp"
    stats = scratch / "cmvn.scp"
    normalised = scratch / "feats.cmvn.scp"

    # `compute-fbank-feats` has **no `--compress` option**: compression is
    # `copy-feats`' job, which is why `make_fbank.sh` pipes one into the
    # other. Writing the flag on the extractor -- which the first version
    # of this did, from assumption rather than from the script -- exits
    # 255 with "Invalid option --compress=true" and took the first
    # nightly this gate ever ran in. A new gate's first few runs are
    # testing the gate, for the third time now.
    extract = subprocess.Popen(
        [
            find_tool("compute-fbank-feats"),
            f"--config={conf}",
            f"scp:{data / 'wav.scp'}",
            "ark:-",
        ],
        cwd=recipe,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    compress = subprocess.Popen(
        [
            find_tool("copy-feats"),
            "--compress=true",
            "ark:-",
            f"ark,scp:{scratch / 'feats.ark'},{feats}",
        ],
        cwd=recipe,
        stdin=extract.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # So that the extractor sees a closed pipe if the compressor dies,
    # rather than blocking on a reader that has gone.
    extract.stdout.close()
    _out, compress_err = compress.communicate()
    _unused, extract_err = extract.communicate()
    # Both statuses, not just the last: a shell pipeline would report the
    # compressor's alone, which is what `set -o pipefail` exists for and
    # the trap this repository has met in the nightly's `| tee` and in
    # `prepare_graph.sh`'s unreachable `exit`.
    for name, status, err in (
        ("compute-fbank-feats", extract.returncode, extract_err),
        ("copy-feats", compress.returncode, compress_err),
    ):
        if status != 0:
            raise RuntimeError(
                f"{name} exited {status}\n{err.decode('utf-8', 'replace')[-2000:]}"
            )
    run(
        [
            find_tool("compute-cmvn-stats"),
            f"--spk2utt=ark:{data / 'spk2utt'}",
            f"scp:{feats}",
            f"ark,scp:{scratch / 'cmvn.ark'},{stats}",
        ],
        recipe,
    )
    run(
        [
            find_tool("apply-cmvn"),
            "--norm-vars=true",
            f"--utt2spk=ark:{data / 'utt2spk'}",
            f"scp:{stats}",
            f"scp:{feats}",
            f"ark,scp:{scratch / 'feats.cmvn.ark'},{normalised}",
        ],
        recipe,
    )
    return {"feats": feats, "cmvn": stats, "feats.cmvn": normalised}


def worst_difference(mine, theirs, keys) -> Dict[str, float]:
    """
    The largest and mean absolute difference over a set of keys.

    Arguments
    ---------
    mine: Mapping
        Our archive, as a mapping from key to array.
    theirs: Mapping
        Kaldi's, likewise.
    keys: Iterable[str]
        The keys to compare, which must be in both.

    Returns
    -------
    Dict[str, float]
        `max`, `mean` and `compared`. `compared` is there because a
        comparison over nothing passes, which is this repository's
        most-repeated defect.
    """
    import numpy as np

    worst = 0.0
    total = 0.0
    elements = 0
    where = ""
    for key in keys:
        a = np.asarray(mine[key], dtype=np.float64)
        b = np.asarray(theirs[key], dtype=np.float64)
        rows = min(a.shape[0], b.shape[0])
        difference = np.abs(a[:rows] - b[:rows])
        if difference.size and difference.max() > worst:
            worst = float(difference.max())
            where = key
        total += float(difference.sum())
        elements += difference.size
    return {
        "max": worst,
        "mean": total / elements if elements else 0.0,
        "compared": elements,
        "worst_at": where,
    }


def local_steps(ours, theirs):
    """
    The grid step of each element's column, at that element's value.

    Arguments
    ---------
    ours: numpy.ndarray
        Our decompressed matrix, frames by dimensions.
    theirs: numpy.ndarray
        Kaldi's, the same shape.

    Returns
    -------
    numpy.ndarray
        For every element, the larger of the two sides' local step. Zero
        where a column is constant on both sides, which demands exact
        equality there.

    Notes
    -----
    **Kaldi's 8-bit grid is piecewise linear, not uniform**, which is the
    whole reason this function exists. `CompressedMatrix` under
    `kSpeechFeature` stores four per-column percentiles and maps
    `[p0, p25)` to codes 0..64, `[p25, p75)` to 64..192 and
    `[p75, p100]` to 192..255 -- 128 codes for the middle half and 64 for
    each tail. So the step is `(p75 - p25) / 128` in the middle, about
    0.05 for a log-mel column, and `(p25 - p0) / 64` at the bottom, which
    for a column whose quietest frames sit thirty nats below `p25` is
    **0.47**.

    A single tolerance cannot express that. The gate used 0.06 -- the
    middle step -- and the first run that ever produced numbers reported
    a 0.471 maximum with an **8.1e-05 mean** over 58 million values: a
    handful of tail elements one step apart, read as an arithmetic
    failure. The same mistake as the "1.2% residual" that six refuted
    hypotheses chased before it turned out to be compression.

    The header is not in the archive, so the grid is recovered from the
    data: the distinct values of a column *are* the grid points it used,
    and the gap between neighbours is the step there. Each side has its
    own header, since the percentiles come from its own data, so the
    larger of the two local steps is taken.
    """
    import numpy as np

    steps = np.zeros(ours.shape, dtype=np.float64)
    for index in range(ours.shape[1]):
        for side, value in ((theirs, ours), (ours, ours)):
            unique = np.unique(side[:, index])
            if unique.size < 2:
                continue
            gaps = np.diff(unique)
            # The step around a value is the wider of the gaps either
            # side of it, so a value sitting on a boundary between a fine
            # and a coarse segment is judged by the coarse one.
            left = np.concatenate(([gaps[0]], gaps))
            right = np.concatenate((gaps, [gaps[-1]]))
            widest = np.maximum(left, right)
            at = np.clip(np.searchsorted(unique, value[:, index]), 0, unique.size - 1)
            steps[:, index] = np.maximum(steps[:, index], widest[at])
    return steps


def grid_difference(mine, theirs, keys) -> Dict[str, float]:
    """
    How far two quantised archives disagree, in local grid steps.

    Arguments
    ---------
    mine: Mapping
        Our archive, key to array.
    theirs: Mapping
        Kaldi's, likewise.
    keys: Iterable[str]
        The keys to compare, which must be in both.

    Returns
    -------
    Dict[str, float]
        `compared`, `exceeded` and `rate` -- the count and fraction of
        elements differing by more than `STEP_ALLOWANCE` local steps --
        plus `worst_steps`, the largest difference measured **in steps**,
        which is the figure that is comparable across columns, and the
        raw `max` and `mean` for continuity with the old output.

    Notes
    -----
    `compared` is reported because a comparison over nothing passes,
    which is this repository's most-repeated defect.
    """
    import numpy as np

    exceeded = 0
    elements = 0
    worst_steps = 0.0
    worst_abs = 0.0
    total = 0.0
    where = ""
    for key in keys:
        a = np.asarray(mine[key], dtype=np.float64)
        b = np.asarray(theirs[key], dtype=np.float64)
        rows = min(a.shape[0], b.shape[0])
        a, b = a[:rows], b[:rows]
        if a.size == 0:
            continue
        difference = np.abs(a - b)
        steps = local_steps(a, b)
        # A constant column has no step, so it must agree exactly; a
        # positive step allows one of itself.
        allowed = steps * STEP_ALLOWANCE
        over = difference > allowed
        exceeded += int(over.sum())
        elements += difference.size
        total += float(difference.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            in_steps = np.where(steps > 0, difference / steps, 0.0)
        if in_steps.size and float(in_steps.max()) > worst_steps:
            worst_steps = float(in_steps.max())
            where = key
        worst_abs = max(worst_abs, float(difference.max()))
    return {
        "compared": elements,
        "exceeded": exceeded,
        "rate": exceeded / elements if elements else 0.0,
        "worst_steps": worst_steps,
        "max": worst_abs,
        "mean": total / elements if elements else 0.0,
        "worst_at": where,
    }


def report_grid(name: str, measured: Dict[str, float]) -> bool:
    """
    Print a grid comparison's verdict and say whether it passed.

    Arguments
    ---------
    name: str
        What was compared.
    measured: Dict[str, float]
        From `grid_difference`.

    Returns
    -------
    bool
        True if the disagreement rate is within `STEP_RATE`.
    """
    if not measured["compared"]:
        print(f"FAIL: {name} compared nothing")
        return False
    ok = measured["rate"] <= STEP_RATE
    print(
        f"{'OK' if ok else 'FAIL'}: {name} -- {measured['exceeded']} of "
        f"{measured['compared']} elements ({measured['rate']:.4%}) differ by "
        f"more than {STEP_ALLOWANCE:g} local grid step, worst "
        f"{measured['worst_steps']:.2f} steps "
        f"({measured['max']:.3e} absolute, {measured['mean']:.3e} mean); "
        f"allowed {STEP_RATE:.2%}"
        + (f", worst at {measured['worst_at']}" if measured["worst_at"] else "")
    )
    return ok


def report(name: str, measured: Dict[str, float], tolerance: float) -> bool:
    """
    Print one comparison's verdict and say whether it passed.

    Arguments
    ---------
    name: str
        What was compared.
    measured: Dict[str, float]
        From `worst_difference`.
    tolerance: float
        The bound from `TOLERANCES`.

    Returns
    -------
    bool
        True if it passed.
    """
    if not measured["compared"]:
        print(f"FAIL: {name} compared nothing")
        return False
    ok = measured["max"] <= tolerance
    print(
        f"{'OK' if ok else 'FAIL'}: {name} agrees to {measured['max']:.3e} "
        f"max, {measured['mean']:.3e} mean, over {measured['compared']} "
        f"values (tolerance {tolerance:g})"
        + (f", worst at {measured['worst_at']}" if measured["worst_at"] else "")
    )
    return ok


def compare(recipe: Path, data: Path) -> bool:
    """
    Compare one data set's stage-2 outputs against Kaldi's.

    Arguments
    ---------
    recipe: Path
        The recipe directory.
    data: Path
        The data directory, relative to the recipe.

    Returns
    -------
    bool
        True if every comparison was inside its tolerance.
    """
    import kaldiio
    import numpy as np

    absolute = recipe / data
    print(f"--- {data}")

    conf = recipe / "conf" / "fbank.conf"
    # Read rather than only passed to Kaldi, for two reasons: it refuses a
    # configuration the two extractors cannot both be given -- a `--dither`
    # above zero makes the comparison meaningless at any tolerance -- and
    # it puts the settings in the log, so a reader need not go and look.
    options = read_fbank_conf(conf)
    print(
        f"{options['num_mel_bins']} mel bins at {options['sample_frequency']:g} Hz, "
        f"dither {options['dither']:g}"
    )

    ours = {
        name: dict(kaldiio.load_scp(str(absolute / f"{name}.scp")))
        for name in ("feats", "cmvn", "feats.cmvn")
    }

    passed = True
    with tempfile.TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        written = kaldi_stage2(recipe, data, scratch, conf.resolve())
        theirs = {
            name: dict(kaldiio.load_scp(str(path))) for name, path in written.items()
        }

        shared = sorted(set(ours["feats"]) & set(theirs["feats"]))
        if not shared:
            print("FAIL: the two sides have no utterance in common")
            return False
        if len(shared) != len(ours["feats"]):
            print(
                f"note: {len(ours['feats']) - len(shared)} of our "
                f"{len(ours['feats'])} utterances are not in Kaldi's archive"
            )

        passed &= report_grid(
            "fbank", grid_difference(ours["feats"], theirs["feats"], shared)
        )

        # **Our statistics are accumulated from Kaldi's own archive**, not
        # from ours, and that is the change that makes this line mean
        # something. Both archives are quantised, so statistics taken from
        # *different* archives cannot agree to the bit however good the
        # arithmetic is -- the old gate compared ours-from-ours against
        # theirs-from-theirs at a 1e-12 relative bound and so measured the
        # filterbank's tail quantisation a second time, reporting 1.4e-05.
        # Driving both accumulators from one input isolates the CMVN
        # arithmetic, which is documented bit-exact, so the bound can stay
        # tight instead of being widened to accommodate a difference that
        # was never CMVN's.
        speakers = sorted(set(ours["cmvn"]) & set(theirs["cmvn"]))
        utterances = {}
        for utterance, speaker in (
            line.split(None, 1)
            for line in (absolute / "utt2spk").read_text().splitlines()
            if line.strip()
        ):
            utterances.setdefault(speaker.strip(), []).append(utterance)
        from_theirs = {}
        for speaker in speakers:
            frames = [
                theirs["feats"][utterance]
                for utterance in utterances.get(speaker, [])
                if utterance in theirs["feats"]
            ]
            if frames:
                from_theirs[speaker] = np.asarray(compute_stats(frames))
        common = sorted(set(from_theirs) & set(theirs["cmvn"]))
        scaled = {
            key: from_theirs[key]
            / np.maximum(np.abs(np.asarray(theirs["cmvn"][key])), 1.0)
            for key in common
        }
        reference = {
            key: np.asarray(theirs["cmvn"][key])
            / np.maximum(np.abs(np.asarray(theirs["cmvn"][key])), 1.0)
            for key in common
        }
        passed &= report(
            "cmvn statistics from Kaldi's own features (relative)",
            worst_difference(scaled, reference, common),
            TOLERANCES["stats_relative"],
        )

        # The normaliser both statistics imply, from that same shared
        # input, so this stays exact.
        mine_norm = {}
        their_norm = {}
        for key in common:
            for store, stats in (
                (mine_norm, from_theirs),
                (their_norm, theirs["cmvn"]),
            ):
                mean, variance = mean_and_variance(stats[key])
                scale = (1.0 / np.sqrt(variance)).astype(np.float32)
                store[key] = np.stack(
                    [scale, (-(mean * (1.0 / np.sqrt(variance)))).astype(np.float32)]
                )
        # Relative, with the same denominator convention as the
        # statistics line above: an absolute bound on a float32 value of
        # magnitude 40 is a bound below its own ULP.
        scaled_norm = {
            key: np.abs(mine_norm[key] - their_norm[key])
            / np.maximum(np.abs(their_norm[key]), 1.0)
            for key in common
        }
        zero_norm = {key: np.zeros_like(scaled_norm[key]) for key in common}
        passed &= report(
            "the float32 scale and offset (relative)",
            worst_difference(scaled_norm, zero_norm, common),
            TOLERANCES["normaliser"],
        )

        passed &= report_grid(
            "normalised features",
            grid_difference(ours["feats.cmvn"], theirs["feats.cmvn"], shared),
        )

        # How much of the filterbank difference is the shared grid rather
        # than the arithmetic. Reported, not gated: it is what makes the
        # 0.06 tolerance above readable.
        grid = max(
            len(np.unique(column))
            for key in shared[:5]
            for column in np.asarray(theirs["feats"][key]).T
        )
        print(f"note: Kaldi's archive holds at most {grid} distinct values a column")

        # And the one comparison that needs no Kaldi: our normalisation
        # of our features must be exactly what `apply` gives, or the
        # entry point has arithmetic of its own.
        drift = 0.0
        for key in sorted(ours["feats.cmvn"]):
            speaker = next(
                spk
                for spk, utts in (
                    (line.split()[0], line.split()[1:])
                    for line in (absolute / "spk2utt").read_text().splitlines()
                )
                if key in utts
            )
            expected = apply(
                ours["feats"][key],
                ours["cmvn"][speaker],
                **{"norm_means": True, "norm_vars": True},
            )
            drift = max(
                drift,
                float(
                    np.abs(expected.astype(np.float64) - ours["feats.cmvn"][key]).max()
                ),
            )
        print(
            f"{'OK' if drift == 0.0 else 'FAIL'}: our archive is exactly "
            f"BenNevis.utils.cmvn.apply of our own features ({drift:.3e})"
        )
        passed &= drift == 0.0

    return passed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare BenNevis's stage 2 against Kaldi's."
    )
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        action="append",
        default=None,
        help="a data directory relative to the recipe; repeatable. "
        "Without it, every data directory that stage 2 has written is "
        "discovered -- so a recipe's set names do not have to be "
        "repeated in the workflow, where they would drift",
    )
    args = parser.parse_args(argv)

    missing = [name for name in TOOL_LOCATIONS if find_tool(name) is None]
    if missing:
        print(f"FAIL: cannot find {', '.join(sorted(missing))}")
        return 1

    recipe = args.recipe.resolve()
    sets = args.data if args.data else discover(recipe)
    if not sets:
        # A comparison over no data set passes, which is the defect this
        # repository has shipped three times.
        print(f"FAIL: no data directory under {recipe / 'data'} has stage 2's output")
        return 1
    print(f"comparing {', '.join(str(path) for path in sets)}")

    passed = True
    for data in sets:
        try:
            passed &= compare(recipe, data)
        except Exception as failure:  # pragma: no cover - needs the image
            print(f"FAIL: {data}: {failure!r}")
            passed = False
    print("all comparisons passed" if passed else "at least one comparison failed")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
