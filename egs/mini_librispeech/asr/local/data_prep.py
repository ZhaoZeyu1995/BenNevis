#!/usr/bin/env python3
"""
mini-librispeech's data directories, without Kaldi or Perl.

Replaces Kaldi's `local/data_prep.sh` -- which mini-librispeech reaches
by a symlink into `egs/librispeech/s5/local/` -- and with it
`utils/utt2spk_to_spk2utt.pl` and `utils/validate_data_dir.sh`. It walks
an unpacked LibriSpeech part and writes `wav.scp`, `text`, `utt2spk`,
`spk2utt` and `spk2gender`.

Five of its decisions are not guessable from the output, and each was
read off the shell rather than inferred. Three of them decide numbers.

**The speaker is the chapter, not the reader.** `utt2spk` maps every
utterance to `lbi-<reader>-<chapter>`, and Kaldi's own comment says why:
"each chapter is considered to be a different speaker ... because we want
e.g. the CMVN to be calculated per-chapter". So this is load-bearing
rather than cosmetic -- per-reader speakers would pool statistics across
chapters, change every normalised feature and so move every WER. It is
also why `spk2gender` has one line per *chapter* and not per reader.

**`utt2spk` is built from the transcript file and `wav.scp` from the
audio.** Kaldi reads `${reader}-${chapter}.trans.txt` for the utterance
list in `utt2spk` and `find -iname "*.flac"` for `wav.scp`, so a `.flac`
with no transcript line lands in one and not the other. Reproducing that
asymmetry matters because the next stage is `fix_data_dir.py`, which
intersects them -- the mismatch is *meant* to be resolved there, and
resolving it here would hide a corpus problem that Kaldi surfaces.

**`wav.scp` holds a pipe, and its paths stay relative to the recipe.**
The entry is `flac -c -d -s <dir>/<id>.flac |`, because LibriSpeech ships
FLAC and Kaldi has no FLAC reader. Every stage of a recipe runs from the
recipe directory, so the path is as given -- which is the assumption
`tests/reference/capture.py` had to learn the hard way, having been
invoked from the repository root. Note this leaves the `flac` *binary* as
a dependency of stage 2. Decoding FLAC natively would remove it, since
`libsndfile` handles the format, but that rewrites `wav.scp` and so is a
separate decision of the same kind as writing features uncompressed: one
variable at a time.

**The utterance prefix is `lbi-`.** On the utterance ids, on the speaker
ids and on nothing else.

**Sorting is by bytes.** `path.sh` exports `LC_ALL=C`, and the reader and
chapter directories are numeric strings sorted *lexicographically* rather
than numerically -- so 1034 precedes 1272 precedes 19. Sorting them as
integers would produce a different `wav.scp` order and hence a different
`feats.scp` order.

Usage
-----
    local/data_prep.py corpus/LibriSpeech/train-clean-5 data/train_clean_5

Authors:
 * Zeyu Zhao (The University of Edinburgh) 2024
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: Every utterance and speaker id carries this, as Kaldi's does.
PREFIX = "lbi-"

#: A reader or chapter directory name. Kaldi tests `[ $reader -eq $reader ]`,
#: which is an arithmetic comparison and so fails on anything but an
#: integer; an unexpected directory is an error rather than something to
#: skip, because it means the corpus is not shaped as expected.
INTEGER = re.compile(r"^[0-9]+$")

#: `SPEAKERS.TXT` sits one level above the part directory.
SPEAKER_FILE = "SPEAKERS.TXT"


def _ensure_importable() -> None:
    """Put the repository root on `sys.path` when run as a script."""
    root = Path(__file__).resolve().parents[4]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def read_genders(path: Path) -> Dict[str, str]:
    """
    Read `SPEAKERS.TXT` as a reader-to-gender map.

    Arguments
    ---------
    path: Path
        The `SPEAKERS.TXT` shipped with the corpus.

    Returns
    -------
    Dict[str, str]
        Reader id to `"m"` or `"f"`.

    Notes
    -----
    Kaldi's parse is
    `awk -F'|' '{gsub(/[ ]+/, ""); print tolower($2)}'`, and the `gsub`
    has no target so it rewrites the whole line -- which re-splits it.
    So every space is removed *before* the fields are taken, and the
    second field is then the sex. Doing it the other way round, splitting
    first and stripping after, agrees on this file but is a different
    rule.

    Comment lines start with `;` and have no reader id, so they fall out
    by `INTEGER` rather than by being matched for.
    """
    genders = {}
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            squeezed = re.sub(r"[ ]+", "", line.rstrip("\n"))
            fields = squeezed.split("|")
            if len(fields) < 2 or not INTEGER.match(fields[0]):
                continue
            genders[fields[0]] = fields[1].lower()
    return genders


def _sorted_dirs(parent: Path) -> List[Path]:
    """
    The immediate subdirectories, byte-sorted by path, symlinks followed.

    Arguments
    ---------
    parent: Path
        The directory to list.

    Returns
    -------
    List[Path]
        Kaldi's `find -L <parent> -mindepth 1 -maxdepth 1 -type d | sort`.
    """
    entries = [child for child in parent.iterdir() if child.is_dir()]
    return sorted(entries, key=lambda child: str(child).encode("utf-8"))


def _sorted_flacs(chapter: Path) -> List[str]:
    """
    The chapter's FLAC basenames, byte-sorted by full path.

    Arguments
    ---------
    chapter: Path
        A chapter directory.

    Returns
    -------
    List[str]
        Each name without its extension. Kaldi matches with `-iname`, so
        the suffix test is case-insensitive.
    """
    found = [
        child
        for child in chapter.iterdir()
        if child.is_file() and child.suffix.lower() == ".flac"
    ]
    found.sort(key=lambda child: str(child).encode("utf-8"))
    return [child.stem for child in found]


def tables(src: Path, genders: Dict[str, str]) -> Dict[str, List[Tuple[str, str]]]:
    """
    Build every table for one unpacked LibriSpeech part.

    Arguments
    ---------
    src: Path
        The part directory, as the recipe gave it, so the paths written
        into `wav.scp` stay relative to the recipe.
    genders: Dict[str, str]
        Reader id to `"m"` or `"f"`, from `read_genders`.

    Returns
    -------
    Dict[str, List[Tuple[str, str]]]
        File name to its key-and-rest rows.

    Raises
    ------
    ValueError
        On a non-integer reader or chapter directory, an unexpected
        gender, a missing transcript, or a transcript count that does not
        match `utt2spk` -- all four of which Kaldi exits on.
    """
    wav_scp: List[Tuple[str, str]] = []
    text: List[Tuple[str, str]] = []
    utt2spk: List[Tuple[str, str]] = []
    spk2gender: List[Tuple[str, str]] = []

    for reader_dir in _sorted_dirs(src):
        reader = reader_dir.name
        if not INTEGER.match(reader):
            raise ValueError(f"unexpected subdirectory name {reader}")
        gender = genders.get(reader, "")
        if gender not in ("m", "f"):
            raise ValueError(f"Unexpected gender: '{gender}'")

        for chapter_dir in _sorted_dirs(reader_dir):
            chapter = chapter_dir.name
            if not INTEGER.match(chapter):
                raise ValueError(f"unexpected chapter-subdirectory name {chapter}")

            for stem in _sorted_flacs(chapter_dir):
                wav_scp.append(
                    (f"{PREFIX}{stem}", f"flac -c -d -s {chapter_dir}/{stem}.flac |")
                )

            trans = chapter_dir / f"{reader}-{chapter}.trans.txt"
            if not trans.is_file():
                raise ValueError(f"expected file {trans} to exist")
            speaker = f"{PREFIX}{reader}-{chapter}"
            with open(trans, "r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.rstrip("\n")
                    if not stripped.strip():
                        continue
                    fields = stripped.split(None, 1)
                    text.append(
                        (
                            f"{PREFIX}{fields[0]}",
                            fields[1] if len(fields) > 1 else "",
                        )
                    )
                    utt2spk.append((f"{PREFIX}{fields[0]}", speaker))

            spk2gender.append((speaker, gender))

    if len(text) != len(utt2spk):
        raise ValueError(
            f"Inconsistent #transcripts({len(text)}) and #utt2spk({len(utt2spk)})"
        )

    speakers: Dict[str, List[str]] = {}
    for utterance, speaker in utt2spk:
        speakers.setdefault(speaker, []).append(utterance)
    spk2utt = [
        (speaker, " ".join(speakers[speaker]))
        for speaker in sorted(speakers, key=lambda name: name.encode("utf-8"))
    ]

    return {
        "wav.scp": wav_scp,
        "text": text,
        "utt2spk": utt2spk,
        "spk2utt": spk2utt,
        "spk2gender": spk2gender,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write a mini-librispeech data directory from an "
        "unpacked LibriSpeech part."
    )
    parser.add_argument("src", type=Path, help="the unpacked part directory")
    parser.add_argument("dst", type=Path, help="the data directory to write")
    args = parser.parse_args(argv)

    _ensure_importable()
    from BenNevis.utils.datadir import write_table

    if not args.src.is_dir():
        print(f"{parser.prog}: no such directory {args.src}", file=sys.stderr)
        return 1
    speaker_file = args.src.parent / SPEAKER_FILE
    if not speaker_file.is_file():
        print(
            f"{parser.prog}: expected file {speaker_file} to exist",
            file=sys.stderr,
        )
        return 1

    try:
        built = tables(args.src, read_genders(speaker_file))
    except ValueError as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1

    args.dst.mkdir(parents=True, exist_ok=True)
    for name, rows in built.items():
        write_table(args.dst / name, rows)

    print(
        f"{parser.prog}: successfully prepared data in {args.dst} "
        f"({len(built['wav.scp'])} utterances, "
        f"{len(built['spk2utt'])} speakers)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
