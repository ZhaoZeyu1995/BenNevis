#!/usr/bin/env python3
"""
Split a data directory into training and validation by reader.

Validating on the test set lets it choose the epochs and set the learning
rate, which flatters the WER measured on it. This holds readers out of the
training set instead.

**By reader, not by speaker.** `data_prep.py` makes each chapter a speaker,
so a split over speakers could put one voice on both sides.

**Run it before `perturb_speed.py`.** Splitting the perturbed copy would
have to move three versions of every held-out utterance.

Usage
-----
    local/hold_out.py data/train_clean_5 data/train_clean_5_tr \\
        data/train_clean_5_cv --readers 1737 32

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from BenNevis.utils.datadir import read_table, write_table  # noqa: E402

#: What `data_prep.py` writes, by what each file is indexed with.
UTTERANCE_FILES = ("wav.scp", "text", "utt2spk")
SPEAKER_FILES = ("spk2utt", "spk2gender")


def reader_of(speaker: str) -> str:
    """The reader in `lbi-<reader>-<chapter>`."""
    fields = speaker.split("-")
    if len(fields) != 3:
        raise ValueError(f"{speaker!r} is not lbi-<reader>-<chapter>")
    return fields[1]


def hold_out(
    source: Path, train: Path, valid: Path, readers: Sequence[str]
) -> Tuple[int, int]:
    """
    Write the two halves of `source`.

    Arguments
    ---------
    source: Path
        The data directory to split, as `data_prep.py` wrote it.
    train: Path
        Where to write every other reader.
    valid: Path
        Where to write the readers held out.
    readers: Sequence[str]
        The readers to hold out.

    Returns
    -------
    Tuple[int, int]
        The number of utterances in `train` and in `valid`.
    """
    known = {file.name for file in source.iterdir() if file.is_file()}
    unknown = known - set(UTTERANCE_FILES) - set(SPEAKER_FILES)
    if unknown:
        raise ValueError(f"{source} holds {sorted(unknown)}, which would be lost")

    utt2spk = dict(read_table(source / "utt2spk"))
    present = {reader_of(speaker) for speaker in utt2spk.values()}
    held = set(readers)
    if not held or held - present:
        raise ValueError(f"cannot hold out {sorted(held - present)} from {source}")
    if held == present:
        raise ValueError("holding out every reader leaves nothing to train on")

    for name in UTTERANCE_FILES + SPEAKER_FILES:
        halves = {train: [], valid: []}
        for key, rest in read_table(source / name):
            speaker = utt2spk.get(key) if name in UTTERANCE_FILES else key
            if speaker is None:
                # Audio with no transcript, which `fix_data_dir.py` drops.
                continue
            out = valid if reader_of(speaker) in held else train
            halves[out].append((key, rest))
        for out, rows in halves.items():
            out.mkdir(parents=True, exist_ok=True)
            write_table(out / name, rows)
    count = sum(reader_of(speaker) in held for speaker in utt2spk.values())
    return len(utt2spk) - count, count


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("valid", type=Path)
    parser.add_argument("--readers", nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        kept, held = hold_out(args.source, args.train, args.valid, args.readers)
    except (OSError, ValueError) as failure:
        print(f"hold_out.py: {failure}", file=sys.stderr)
        return 1
    print(f"hold_out.py: {kept} utterances to {args.train}, {held} to {args.valid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
