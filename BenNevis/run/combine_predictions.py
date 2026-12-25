#!/usr/bin/env python3
"""
Average several models' predictions into one prediction directory.

Each input is a directory `run/predict.sh` wrote, holding `output.scp` and
`ref.wrd.trn`, and so is the output: every consumer of a prediction --
both decoders and the alignment -- reads the ensemble as it would read a
single model. The arithmetic is `BenNevis.utils.ensemble`'s.

Usage
-----
    python3 run/combine_predictions.py <pred_dir> <pred_dir>... <out_dir>

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional


def _ensure_importable() -> None:
    """Make `BenNevis` importable when run straight from a checkout."""
    root = str(Path(__file__).resolve().parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Average several models' predictions into one."
    )
    parser.add_argument(
        "predictions", type=Path, nargs="+", help="what each model predicted"
    )
    parser.add_argument("output", type=Path, help="where to write the average")
    args = parser.parse_args(argv)
    _ensure_importable()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    import kaldiio

    from BenNevis.utils.ensemble import combine

    references = []
    for directory in args.predictions:
        for name in ("output.scp", "ref.wrd.trn"):
            if not (directory / name).is_file():
                logging.error("%s has no %s; run predict first", directory, name)
                return 1
        references.append((directory / "ref.wrd.trn").read_text(encoding="utf-8"))
    # As sets of lines, because the order is the data loader's.
    if len({frozenset(text.splitlines()) for text in references}) > 1:
        logging.error("the predictions are of different references")
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    ark = (args.output / "output.ark").resolve()
    scp = args.output / "output.scp"
    written = 0
    try:
        members = [
            kaldiio.load_scp(str(directory / "output.scp"))
            for directory in args.predictions
        ]
        with kaldiio.WriteHelper(f"ark,scp:{ark},{scp}") as writer:
            for uttid, log_probs in combine(members):
                writer(uttid, log_probs)
                written += 1
    except ValueError as failure:
        # Nothing half-written may be left where a decoder would read it.
        scp.unlink(missing_ok=True)
        logging.error("%s", failure)
        return 1
    if written == 0:
        logging.error("the predictions hold no utterances")
        return 1
    (args.output / "ref.wrd.trn").write_text(references[0], encoding="utf-8")
    logging.info(
        "averaged %d models over %d utterances into %s",
        len(args.predictions),
        written,
        args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
