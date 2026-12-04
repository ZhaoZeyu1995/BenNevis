#!/usr/bin/env python3
"""
Write a speed-perturbed copy of a data directory.

The Python counterpart of `utils/data/perturb_data_dir_speed_3way.sh`, and
deliberately not a transcription of it: Kaldi's rewrites `wav.scp` to pipe
every utterance through `sox`, where this records the factor as `utt2speed`
and lets `run/make_fbank.py` resample in Python. `BenNevis.utils.perturb`
says why -- in short, sox would be a new non-Python dependency on the
training path for a feature that needs no new binary, and three-fold
perturbation this way costs no corpus storage at all.

**Perturb the training set and nothing else.** A perturbed dev set would
measure a WER on audio nobody is going to speak, and a perturbed one
mixed with the real one would measure it on three times as many words
than the ledger records. The recipe applies this to `train_clean_5` only.

Usage
-----
    python3 run/perturb_speed.py <in_dir> <out_dir> [--factors 0.9 1.0 1.1]

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from BenNevis.utils.perturb import (  # noqa: E402
    SPEED_FACTORS,
    PerturbError,
    perturb_data_dir,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="the data directory to perturb")
    parser.add_argument("output", type=Path, help="where to write the copy")
    parser.add_argument(
        "--factors",
        type=float,
        nargs="+",
        default=list(SPEED_FACTORS),
        help="the speed factors, 0.9 1.0 1.1 by default",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        utterances = perturb_data_dir(args.data_dir, args.output, args.factors)
    except PerturbError as failure:
        logging.error("%s", failure)
        return 1
    logging.info(
        "%s: %d utterances at %s",
        args.output,
        utterances,
        " ".join(f"{factor:g}" for factor in args.factors),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
