#!/usr/bin/env python3
"""
Average the weights of one training's best epochs into one checkpoint.

`Trainer` keeps the `save_top_k` epochs with the lowest validation loss,
each named `epoch_<e>_step_<s>_val_loss_<v>.pt`. This takes the best
`--count` of them and writes `avg<count>.pt` beside them, which
`run/predict.sh` loads like any other checkpoint. `--last` takes the latest
epochs instead, for a training with no validation data of its own.

The epochs must come from **one** training. Weights of separate trainings
do not correspond, and their mean is not a model.

Usage
-----
    python3 run/average_checkpoints.py --count 10 \\
        exp/conformer-large-ctc/checkpoints

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional

NAME = re.compile(r"epoch_(\d+)_step_(\d+)_val_loss_(-?\d+\.\d+)\.pt")


class Epoch(NamedTuple):
    """One saved epoch, ordered by its validation loss."""

    valid_loss: float
    epoch: int
    path: Path


def best_epochs(directory: Path, count: int, last: bool = False) -> List[Epoch]:
    """
    The `count` saved epochs with the lowest validation loss.

    Arguments
    ---------
    directory: Path
        A training's `checkpoints` directory.
    count: int
        How many epochs to take.
    last: bool
        Take the latest epochs instead, whatever their loss. They must be
        consecutive: a gap means the trainer deleted one for its loss.

    Returns
    -------
    List[Epoch]
        Best first, or latest first with `last`. Raises ValueError when fewer were saved, or when one
        epoch was saved twice, which means two trainings share the
        directory.
    """
    if count < 2:
        raise ValueError(f"averaging needs at least 2 epochs, not {count}")
    found = []
    for path in directory.iterdir():
        match = NAME.fullmatch(path.name)
        if match:
            found.append(Epoch(float(match.group(3)), int(match.group(1)), path))
    if len({entry.epoch for entry in found}) != len(found):
        raise ValueError(f"{directory} holds one epoch twice, so two trainings")
    if len(found) < count:
        raise ValueError(
            f"{directory} holds {len(found)} epochs and {count} were asked for; "
            "train with trainer.save_top_k at least that"
        )
    if not last:
        return sorted(found)[:count]
    found.sort(key=lambda entry: entry.epoch, reverse=True)
    if found[0].epoch - found[count - 1].epoch != count - 1:
        raise ValueError(
            f"{directory} does not hold the last {count} epochs; train with "
            "trainer.save_top_k at least the number of epochs"
        )
    return found[:count]


def average(paths: List[Path]) -> dict:
    """
    The first checkpoint, with every floating-point weight averaged.

    Summed in float64, so the result does not depend on the order. Integer
    buffers, which count rather than weigh, are the first checkpoint's.
    The optimisers' and schedulers' states are dropped, because they
    describe one epoch's weights and not these.

    Arguments
    ---------
    paths: List[Path]
        The checkpoints, the one to take the configuration from first.

    Returns
    -------
    dict
        A checkpoint `run/predict.py` can load.
    """
    import torch

    def load(path: Path) -> dict:
        return torch.load(path, map_location="cpu", weights_only=True)

    result = load(paths[0])
    first = result["MODEL_STATE"]
    total = {k: v.double() for k, v in first.items() if v.is_floating_point()}
    for path in paths[1:]:
        state = load(path)["MODEL_STATE"]
        if state.keys() != first.keys():
            raise ValueError(f"{path} is a different model from {paths[0]}")
        for key in total:
            total[key] = total[key] + state[key].double()
    result["MODEL_STATE"] = {
        k: (total[k] / len(paths)).to(v.dtype) if k in total else v
        for k, v in first.items()
    }
    return {
        k: v
        for k, v in result.items()
        if not k.startswith(("OPTIMIZER_", "SCHEDULER_"))
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Average the weights of one training's best epochs."
    )
    parser.add_argument("directory", type=Path, help="the checkpoints directory")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--last", action="store_true", help="the latest epochs, not the best"
    )
    args = parser.parse_args(argv)

    import torch

    try:
        chosen = best_epochs(args.directory, args.count, args.last)
        averaged = average([entry.path for entry in chosen])
    except ValueError as problem:
        print(problem, file=sys.stderr)
        return 1
    target = args.directory / f"avg{args.count}.pt"
    torch.save(averaged, target)
    print(f"{target}: epochs {sorted(entry.epoch for entry in chosen)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
