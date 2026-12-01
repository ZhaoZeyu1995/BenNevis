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

**What this does not measure**, stated because it bounds every conclusion
drawn from it: the graph loss, the data loader and the optimiser step.
The encoder is the measured bottleneck and this isolates it; a figure
from here is a floor on the epoch, not the epoch.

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
import importlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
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


def read_model_conf(recipe: Path) -> Dict[str, Any]:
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

    Returns
    -------
    conf: Dict[str, Any]
        The parsed `conf/model/<name>.yaml`, whose `module`, `name` and
        `kwargs` say what to build.
    """
    default = recipe / "conf" / "config.yaml"
    if not default.is_file():
        raise SystemExit(f"{default} does not exist")
    chosen: Optional[str] = None
    for entry in yaml.safe_load(default.read_text()).get("defaults", []):
        if isinstance(entry, dict) and "model" in entry:
            chosen = entry["model"]
    if chosen is None:
        raise SystemExit(f"{default} names no model in its defaults")
    path = recipe / "conf" / "model" / f"{chosen}.yaml"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist")
    return yaml.safe_load(path.read_text())


def build_encoder(conf: Dict[str, Any], idim: int, odim: int) -> torch.nn.Module:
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
    kwargs = dict(conf.get("kwargs") or {})
    kwargs["idim"] = idim
    kwargs["odim"] = odim
    module = importlib.import_module(conf["module"])
    torch.manual_seed(0)
    return getattr(module, conf["name"])(**kwargs)


def time_steps(
    model: torch.nn.Module,
    batch: int,
    frames: int,
    idim: int,
    steps: int,
    backward: bool,
) -> float:
    """
    Seconds a step, with one untimed warm-up.

    The warm-up is not politeness: the first call through an LSTM
    allocates its workspaces, and counting it would make the smallest
    batch look dearest.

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

    Returns
    -------
    seconds: float
        The mean seconds a step over the timed steps.
    """
    inputs = torch.randn(batch, frames, idim)
    lens = torch.full((batch,), frames, dtype=torch.long)
    started = 0.0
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
    return (time.perf_counter() - started) / steps


def main() -> None:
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
    print()

    rows: List[Dict[str, Any]] = []
    for threads in args.threads:
        torch.set_num_threads(threads)
        model = build_encoder(conf, args.idim, args.odim)
        for backward in (True, False):
            lane = "train" if backward else "valid"
            for batch in args.batches:
                secs = time_steps(
                    model,
                    batch,
                    args.frames,
                    args.idim,
                    args.steps,
                    backward,
                )
                per_utterance = secs / batch
                count = args.utterances if backward else args.valid_utterances
                row = {
                    "threads": threads,
                    "lane": lane,
                    "batch": batch,
                    "ms_per_step": round(secs * 1000, 1),
                    "ms_per_utterance": round(per_utterance * 1000, 1),
                    "projected_minutes": round(per_utterance * count / 60, 1),
                }
                rows.append(row)
                # Printed as it finishes rather than at the end. Three
                # measurements in this project have been lost to a job
                # that died with its results only in a log.
                print(
                    f"threads {threads}  {lane:5s}  batch {batch:3d}  "
                    f"{row['ms_per_step']:9.1f} ms/step  "
                    f"{row['ms_per_utterance']:8.1f} ms/utt  "
                    f"{row['projected_minutes']:6.1f} min projected"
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
            if row["threads"] == args.threads[0]
            and row["batch"] == args.batches[0]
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
