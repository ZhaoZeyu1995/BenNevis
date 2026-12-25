#!/usr/bin/env python3
"""
Vote several systems' `hyp.wrd.trn` into one, and score it.

The arithmetic is `BenNevis.utils.voting`'s. It reads transcripts a decode
has already written, so combining systems costs seconds and no decoding.

Usage
-----
    python3 run/vote_transcripts.py --reference ref.wrd.trn \\
        [--output voted.trn] hyp1.trn hyp2.trn hyp3.trn ...

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import argparse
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
        description="Combine several transcripts by voting on each word."
    )
    parser.add_argument("transcripts", type=Path, nargs="+", help="one per system")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="where to write the result")
    args = parser.parse_args(argv)
    _ensure_importable()

    from BenNevis.utils.scoring import read_trn, score
    from BenNevis.utils.voting import vote

    reference = read_trn(args.reference)
    systems = [read_trn(path) for path in args.transcripts]
    for path, system in zip(args.transcripts, systems):
        if system.keys() != reference.keys():
            # A system missing an utterance would silently lose its vote.
            print(f"{path} does not cover the reference's utterances", file=sys.stderr)
            return 1

    voted = {name: vote([system[name] for system in systems]) for name in reference}

    def line(hypotheses) -> str:
        counts = score(reference, hypotheses)
        return (
            f"WER {100 * counts.errors / counts.reference_words:.2f}%  "
            f"[{counts.errors}/{counts.reference_words} words, "
            f"{counts.substitutions} sub, {counts.deletions} del, "
            f"{counts.insertions} ins]"
        )

    for path, system in zip(args.transcripts, systems):
        print(f"{line(system)}  {path}")
    print(f"{line(voted)}  voted over {len(systems)} systems")
    if args.output:
        args.output.write_text(
            "".join(f"{' '.join(words)} ({name})\n" for name, words in voted.items()),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
