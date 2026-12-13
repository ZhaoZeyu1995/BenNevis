#!/usr/bin/env python3
"""
What an encoder's forward and backward cost, against threads and batch size.

**Why this exists.** mini-librispeech costs 20 to 70.4 minutes an epoch on
a CI runner with no predictor, and until now nothing said *where* that
goes. One reading settles it: a single utterance's forward and backward
through `egs/mini_librispeech/asr`'s own encoder measured 1,938ms on a
developer machine at one thread, and 1,519 utterances of that is about
forty minutes -- so the encoder is very nearly the whole epoch, and the
data pipeline, the graph loss and the optimiser are rounding error.

That makes two knobs worth measuring rather than assuming, because both
are set to values nobody has tested:

* **threads.** The nightly passes `OMP_NUM_THREADS=1` to the training
  container, set as a control while the 20-versus-34-minute variance was
  being diagnosed and never revisited. A BLSTM at these widths is a
  sequence of small matrix-vector products -- 1,185 timesteps times three
  layers times two directions is some seven thousand of them per
  utterance -- so whether threading pays at all is a question about
  synchronisation overhead against a 410k-MAC product, not something to
  reason out from core count.
* **batch size.** `max_sum_dur` is 30 seconds against a mean utterance of
  11.85, so batches hold one or two utterances. Widening them makes each
  product wider without changing how many are sequential, which is why
  the gain is small and has to be measured before anything is traded for
  it.

It samples **peak resident size** per configuration as well as time,
because the two answer different questions and the memory one has
already decided three runs. The training lane's cost per utterance
*rises* beyond batch 2 -- 6,289.5ms at batch 8 against 1,416.2 at batch 2
on one thread -- while the validation lane under `no_grad` improves all
the way to batch 16, and that difference was read as the backward pass's
stored activations: a BLSTM keeps its gates for every one of 1,185
timesteps across three layers and two directions. **That was an inference
from the two lanes and is a reading now**, which is what the peak column
is for. The same wall SIGKILLed three mini-librispeech runs on a 15.6GiB
runner.

Each configuration is preceded by a `malloc_trim`, and the peak is
reported both absolutely and **over the baseline taken after that trim**.
Without the trim a row would inherit the previous row's freed-but-held
arenas -- glibc does not return a free block in a secondary arena to the
kernel of its own accord, which is the whole subject of
`BenNevis.utils.memory` -- so the absolute peaks would climb across the
sweep whatever the encoder did. The figure to compare between rows is the
one over baseline.

**What this does not measure**, stated because it bounds every conclusion
drawn from it: the graph loss, the data loader and the optimiser step.
The encoder is the measured bottleneck and this isolates it; a figure
from here is a floor on the epoch, not the epoch. The peak is likewise
the encoder's and not a run's: a trainer additionally holds a lexicon
FST, a topology and an optimiser state.

The encoder is built from a **recipe's own** `conf/model/*.yaml`, so the
shape measured cannot drift from the shape trained. `idim` and `odim` are
`null` there -- derived from the features and the language directory at
training time -- so they are supplied here and reported.

Usage
-----
    python3 tools/profile/encoder_probe.py \
        --recipe egs/mini_librispeech/asr \
        --threads 1 2 4 --batches 1 2 8 --frames 1185

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import contextlib
import importlib
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


#: **torch is imported inside the functions that need it, not at module
#: scope.** `read_model_conf` and `recipe_model` are a `yaml` read and a
#: regular expression, and the tests that pin which encoder this probe
#: builds are the cheapest and most valuable it has -- so they belong in
#: tier 1, which installs pytest and pyyaml and nothing else. With the
#: import up here they could not run there: `exec`ing this file to reach
#: those two functions pulled in torch and failed on five jobs at once,
#: which is the same mistake `decoder_probe.py` already records ("`--
#: compare` is arithmetic over two JSON files and has no business
#: needing torch, so the heavy imports are behind a function").
#: It was made again here because tier 1 was run locally, in a venv that
#: has torch, which is precisely what CLAUDE.md says that check cannot
#: tell you.
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# So the probe runs from anywhere without PYTHONPATH being set, which is
# what the recipes and the nightly rely on and a developer invoking this
# by path does not have.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: mini-librispeech's mean utterance is 11.85s, which at Kaldi's 10ms
#: frame shift is this many frames. The default rather than a round
#: number, so one row is directly comparable with an epoch.
DEFAULT_FRAMES = 1185

#: 80 filterbank coefficients, which every recipe now has, and the 364
#: phones mini-librispeech's `phones.txt` holds. Both are reported, since
#: `idim` and `odim` are `null` in the configuration.
DEFAULT_IDIM = 80
DEFAULT_ODIM = 364


def mib(value: Optional[int]) -> Optional[int]:
    """
    Bytes as whole mebibytes, passing None through.

    None rather than zero where the reading failed, because a zero would
    read as "nothing was resident" on a platform where the question was
    never put -- the same rule `trim_malloc` follows for a missing
    `malloc_trim`.

    Arguments
    ---------
    value: Optional[int]
        Bytes, or None.

    Returns
    -------
    mebibytes: Optional[int]
        `value` in MiB rounded to the nearest whole number, or None.
    """
    if value is None:
        return None
    return round(value / 2**20)


def recipe_model(recipe: Path) -> Optional[str]:
    """
    The model a recipe trains by default, read from `run.sh`.

    **The recipe's default and Hydra's are different things, and they
    disagree today.** `egs/mini_librispeech/asr/run.sh` declares
    `model=conformer` and passes it as an override, while
    `conf/config.yaml`'s `defaults:` still names `rnnp` -- so a probe
    taking the Hydra default built a **BLSTM** while this recipe has
    trained a conformer since the re-anchoring, and reported it as "the
    recipe's own encoder". The figures that came of it are in CLAUDE.md
    as though they described the model being trained: 1,416ms a step,
    and the conclusion that the encoder is nearly a whole epoch.
    That is this file's own stated reason for reading the config rather
    than restating it -- "a probe measuring a shape the recipe does not
    train would be worse than no probe" -- defeated by reading the
    *wrong* authority rather than by hardcoding anything.

    Arguments
    ---------
    recipe: Path
        The recipe directory.

    Returns
    -------
    model: Optional[str]
        The `model=` default in `run.sh`, or None where the recipe has
        no such variable, in which case Hydra's default is the answer.
    """
    script = recipe / "run.sh"
    if not script.is_file():
        return None
    found = re.search(r"^model=(\S+)", script.read_text(), re.M)
    return found.group(1) if found else None


def read_model_conf(recipe: Path, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Read a recipe's model configuration.

    Read rather than restated: a probe measuring a shape the recipe does
    not train would be worse than no probe, and this is the same reason
    `tests/recipes/test_decode_k2_settings.py` reads the recipe's flags
    instead of holding a copy of them.

    Arguments
    ---------
    recipe: Path
        The recipe directory, for example `egs/mini_librispeech/asr`.
    model: Optional[str]
        A model to read instead of the recipe's default, for measuring
        one the recipe does not currently train.

    Returns
    -------
    conf: Dict[str, Any]
        The parsed `conf/model/<name>.yaml`, whose `module`, `name` and
        `kwargs` say what to build.
    """
    default = recipe / "conf" / "config.yaml"
    if not default.is_file():
        raise SystemExit(f"{default} does not exist")
    # `run.sh` first, because that is what a dispatch runs; Hydra's
    # default is the fallback for a recipe that declares no `model=`.
    chosen: Optional[str] = model or recipe_model(recipe)
    if chosen is None:
        for entry in yaml.safe_load(default.read_text()).get("defaults", []):
            if isinstance(entry, dict) and "model" in entry:
                chosen = entry["model"]
    if chosen is None:
        raise SystemExit(f"{default} names no model in its defaults")
    path = recipe / "conf" / "model" / f"{chosen}.yaml"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    return yaml.safe_load(path.read_text())


def build_encoder(conf: Dict[str, Any], idim: int, odim: int) -> "Any":
    """
    Instantiate the encoder the configuration names.

    Arguments
    ---------
    conf: Dict[str, Any]
        A model configuration, as `read_model_conf` returns.
    idim: int
        The feature dimension, which the configuration leaves `null`.
    odim: int
        The output dimension, which the configuration leaves `null`.

    Returns
    -------
    model: torch.nn.Module
        The encoder, called as `model(inputs, input_lens)`.
    """
    import torch

    kwargs = dict(conf.get("kwargs") or {})
    # **The feature width's name is the model's to choose.** `rnnp` and
    # the conformer call it `idim` and `n_mels` respectively, for the
    # same quantity -- which is why the input-width guard became
    # `resolve_input_width`, keyed on whichever alias a model declares,
    # after `TransformerModel` carried an unchecked literal 80 under the
    # second name. Setting `idim` unconditionally here would hand the
    # conformer an argument it does not take.
    for alias in ("idim", "n_mels"):
        if alias in kwargs:
            kwargs[alias] = idim
            break
    else:
        kwargs["idim"] = idim
    kwargs["odim"] = odim
    module = importlib.import_module(conf["module"])
    torch.manual_seed(0)
    return getattr(module, conf["name"])(**kwargs)


def time_steps(
    model: "Any",
    batch: int,
    frames: int,
    idim: int,
    steps: int,
    backward: bool,
    rss_interval: float = 0.0,
) -> Dict[str, Any]:
    """
    Seconds a step and the peak resident size, with one untimed warm-up.

    The warm-up is not politeness: the first call through an LSTM
    allocates its workspaces, and counting it would make the smallest
    batch look dearest. **The peak is sampled across the warm-up too**,
    deliberately: those workspaces are real memory the configuration
    needs, and a peak that excluded them would understate what has to
    fit. Time and memory want different treatment of the same call, so
    this is stated rather than left to look like an oversight.

    Arguments
    ---------
    model: torch.nn.Module
        The encoder to time.
    batch: int
        Utterances a step.
    frames: int
        Frames an utterance. Every utterance is the same length, so this
        measures compute rather than how ragged a real batch is.
    idim: int
        The feature dimension.
    steps: int
        Timed steps.
    backward: bool
        Whether to run the backward pass. `False` is the validation
        path, which runs under `no_grad`.
    rss_interval: float
        Seconds between resident-size reads. Zero does not sample, which
        is what a platform with no readable resident size gets.

    Returns
    -------
    reading: Dict[str, Any]
        `seconds` is the mean seconds a step over the timed steps;
        `baseline` and `peak` are bytes or None; `samples` is how many
        resident-size reads succeeded, so an undersampled row is visible
        rather than passing as a measurement.
    """
    import torch

    from BenNevis.utils.memory import PeakRss, rss_bytes, trim_malloc

    # Before the baseline, not after: the previous configuration's freed
    # arenas are exactly what would otherwise be counted as this one's.
    trim_malloc()
    baseline = rss_bytes()

    inputs = torch.randn(batch, frames, idim)
    lens = torch.full((batch,), frames, dtype=torch.long)
    started = 0.0
    sampler = PeakRss(interval=rss_interval) if rss_interval > 0 else None
    with sampler or contextlib.nullcontext():
        for index in range(steps + 1):
            if index == 1:
                started = time.perf_counter()
            if backward:
                model.train()
                outputs = model(inputs, lens)
                outputs[0].sum().backward()
                model.zero_grad(set_to_none=True)
            else:
                model.eval()
                with torch.no_grad():
                    model(inputs, lens)
        seconds = (time.perf_counter() - started) / steps
    return {
        "seconds": seconds,
        "baseline": baseline,
        "peak": sampler.peak if sampler is not None else None,
        "samples": sampler.samples if sampler is not None else 0,
    }


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        default="egs/mini_librispeech/asr",
        help="the recipe whose conf/model/*.yaml names the encoder",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="torch thread counts to sweep",
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 2, 8],
        help="batch sizes to sweep",
    )
    parser.add_argument(
        "--frames", type=int, default=DEFAULT_FRAMES, help="frames an utterance"
    )
    parser.add_argument("--idim", type=int, default=DEFAULT_IDIM)
    parser.add_argument("--odim", type=int, default=DEFAULT_ODIM)
    parser.add_argument(
        "--steps", type=int, default=3, help="timed steps per configuration"
    )
    parser.add_argument(
        "--utterances",
        type=int,
        default=1519,
        help="training utterances, for the projected epoch column "
        "(mini-librispeech's train_clean_5)",
    )
    parser.add_argument(
        "--valid-utterances",
        type=int,
        default=1089,
        help="validation utterances, which the valid lane is projected "
        "with (mini-librispeech's dev_clean_2). Projecting both lanes "
        "with one count would make the two columns incomparable, and "
        "the point of the valid lane is what it adds to an epoch",
    )
    parser.add_argument(
        "--rss-interval-ms",
        type=float,
        default=None,
        help="milliseconds between resident-size reads; 0 to turn the "
        "sampling off. The default suits the platform, because the "
        "reader does not cost the same everywhere -- /proc/self/statm "
        "on Linux against a forked ps on macOS",
    )
    parser.add_argument(
        "--out", default="", help="where to write the JSON, if anywhere"
    )
    args = parser.parse_args()

    recipe = (REPO_ROOT / args.recipe).resolve()
    conf = read_model_conf(recipe)
    print(f"recipe: {args.recipe}")
    print(f"encoder: {conf['module']}.{conf['name']} {conf.get('kwargs')}")
    print(f"idim {args.idim}, odim {args.odim}, frames {args.frames}")
    print(f"torch {torch.__version__} on {platform.machine()}")
    print(f"cores reported: {torch.get_num_threads()} default threads")

    from BenNevis.utils.memory import DEFAULT_RSS_INTERVAL, max_rss_bytes, rss_bytes

    if args.rss_interval_ms is None:
        rss_interval = DEFAULT_RSS_INTERVAL
    else:
        rss_interval = args.rss_interval_ms / 1000.0
    # Asked once here rather than discovered row by row, so a platform
    # with no readable resident size says so at the top instead of
    # printing a column of dashes that reads like a failure.
    if rss_bytes() is None:
        print("resident size: unreadable on this platform, not sampled")
        rss_interval = 0.0
    elif rss_interval > 0:
        print(f"resident size: sampled every {rss_interval * 1000:.0f}ms")
    else:
        print("resident size: sampling turned off")
    print()

    rows: List[Dict[str, Any]] = []
    for threads in args.threads:
        torch.set_num_threads(threads)
        model = build_encoder(conf, args.idim, args.odim)
        for backward in (True, False):
            lane = "train" if backward else "valid"
            for batch in args.batches:
                reading = time_steps(
                    model,
                    batch,
                    args.frames,
                    args.idim,
                    args.steps,
                    backward,
                    rss_interval,
                )
                secs = reading["seconds"]
                per_utterance = secs / batch
                count = args.utterances if backward else args.valid_utterances
                row = {
                    "threads": threads,
                    "lane": lane,
                    "batch": batch,
                    "ms_per_step": round(secs * 1000, 1),
                    "ms_per_utterance": round(per_utterance * 1000, 1),
                    "projected_minutes": round(per_utterance * count / 60, 1),
                    "peak_mib": mib(reading["peak"]),
                    # The figure to compare between rows: the absolute
                    # peak carries whatever the process already held.
                    "peak_over_baseline_mib": mib(
                        None
                        if reading["peak"] is None or reading["baseline"] is None
                        else reading["peak"] - reading["baseline"]
                    ),
                    "baseline_mib": mib(reading["baseline"]),
                    "rss_samples": reading["samples"],
                }
                rows.append(row)
                # Printed as it finishes rather than at the end. Three
                # measurements in this project have been lost to a job
                # that died with its results only in a log.
                over = row["peak_over_baseline_mib"]
                print(
                    f"threads {threads}  {lane:5s}  batch {batch:3d}  "
                    f"{row['ms_per_step']:9.1f} ms/step  "
                    f"{row['ms_per_utterance']:8.1f} ms/utt  "
                    f"{row['projected_minutes']:6.1f} min projected  "
                    + (
                        "peak unsampled"
                        if over is None
                        else f"{over:7.0f} MiB peak over baseline "
                        f"({row['rss_samples']} samples)"
                    )
                )
                if args.out:
                    Path(args.out).write_text(
                        json.dumps(
                            {
                                "recipe": args.recipe,
                                "encoder": conf,
                                "frames": args.frames,
                                "idim": args.idim,
                                "odim": args.odim,
                                "utterances": args.utterances,
                                "torch": torch.__version__,
                                "machine": platform.machine(),
                                "rss_interval_s": rss_interval,
                                "rows": rows,
                            },
                            indent=2,
                        )
                    )
    print()
    # Compared **within** a lane. The validation lane is forward-only, so
    # it is cheaper than training by construction and a summary that
    # ranked the two together would always name it and say nothing.
    for lane in ("train", "valid"):
        in_lane = [row for row in rows if row["lane"] == lane]
        if not in_lane:
            continue
        base = next(
            row
            for row in in_lane
            if row["threads"] == args.threads[0] and row["batch"] == args.batches[0]
        )
        best = min(in_lane, key=lambda row: row["ms_per_utterance"])
        gain = base["ms_per_utterance"] / best["ms_per_utterance"]
        print(
            f"{lane}: cheapest is threads {best['threads']} batch "
            f"{best['batch']} at {best['ms_per_utterance']} ms/utt "
            f"({best['projected_minutes']} min), which is {gain:.2f}x "
            f"threads {base['threads']} batch {base['batch']}'s "
            f"{base['ms_per_utterance']} ms/utt "
            f"({base['projected_minutes']} min)"
        )
    train = [row for row in rows if row["lane"] == "train"]
    valid = [row for row in rows if row["lane"] == "valid"]

    # The reading the peak column exists to take. The two lanes run the
    # same encoder over the same batch and differ in the backward pass
    # alone, so the gap between their peaks at one batch size *is* the
    # stored activations -- which had been inferred from the lanes' timing
    # and is measured here. Compared at the largest batch both lanes ran,
    # because the gap is what grows with the batch and at batch 1 there is
    # little to see.
    shared = sorted({row["batch"] for row in train} & {row["batch"] for row in valid})
    if shared:
        widest = shared[-1]

        def peak_at(lane: List[Dict[str, Any]]) -> Optional[int]:
            at_batch = [
                row["peak_over_baseline_mib"]
                for row in lane
                if row["batch"] == widest and row["peak_over_baseline_mib"] is not None
            ]
            return max(at_batch) if at_batch else None

        train_peak, valid_peak = peak_at(train), peak_at(valid)
        if train_peak is not None and valid_peak is not None:
            print(
                f"at batch {widest} the train lane peaks {train_peak} MiB "
                f"over baseline against the valid lane's {valid_peak} MiB, "
                f"a difference of {train_peak - valid_peak} MiB -- the "
                f"backward pass's stored activations, the two lanes being "
                f"the same encoder on the same batch"
            )
        whole = mib(max_rss_bytes())
        sampled = [row["peak_mib"] for row in rows if row["peak_mib"] is not None]
        if whole is not None and sampled:
            # ru_maxrss is the kernel's own high-water mark for the whole
            # process, so it bounds from above everything the sampler may
            # have missed between reads. A large gap says the interval was
            # too coarse rather than that a row was cheap.
            print(
                f"peak for the whole process: {whole} MiB, against the "
                f"largest sampled row's {max(sampled)} MiB -- a gap here "
                f"is what the sampling missed between reads"
            )

    if train and valid:
        # What the two lanes together cost, which is the figure an epoch
        # is actually made of -- and the reason the valid lane is here at
        # all, since mini-librispeech validates 1,089 utterances one at a
        # time against 894 training steps.
        cheapest = min(t["projected_minutes"] for t in train) + min(
            v["projected_minutes"] for v in valid
        )
        print(
            f"an epoch at the cheapest of each: {cheapest:.1f} minutes, "
            f"encoder only -- the graph loss, the data loader and the "
            f"optimiser are not measured here"
        )


if __name__ == "__main__":
    sys.exit(main())
