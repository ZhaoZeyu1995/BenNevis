#!/usr/bin/env python3
"""
mini-librispeech's dictionary directory, without Kaldi or Perl.

Replaces stages 3 and 4 of Kaldi's `local/prepare_dict.sh` -- reached by
a symlink into `egs/librispeech/s5/local/` -- which is what the recipe
called it with (`--stage 3`). It writes `lexicon_raw_nosil.txt`,
`silence_phones.txt`, `optional_silence.txt`, `nonsilence_phones.txt`,
`extra_questions.txt` and `lexicon.txt`.

**The grapheme-to-phoneme stages are not reimplemented, and that is the
same deliberate gap the recipe already had.** Stages 0 to 2 fetch CMUdict
over Subversion and run Sequitur G2P over the words the supplied lexicon
does not cover, and the recipe passed `--stage 3` to skip all of it --
LibriSpeech's own `librispeech-lexicon.txt` covers its vocabulary. So
there is nothing here to miss; what would be missed is the thing the
recipe never ran. It is recorded rather than silently dropped because a
reader comparing this with Kaldi's script will find two thirds of it
absent.

Two of the four files it writes have rules that a reimplementation gets
wrong, and both were read off the shell.

**`nonsilence_phones.txt` lists a base phone that no pronunciation
uses.** Kaldi's awk prints each phone field *and* its digit-stripped
form, so the set being grouped contains both `AA1` and a bare `AA` that
appears in no lexicon entry. Grouping then keys on the non-digit prefix,
which is why the file reads `AA AA0 AA1 AA2` -- four tokens for a phone
with three stresses. Emitting only the phones that occur would give
`AA0 AA1 AA2` and a `phones.txt` three entries shorter, which would
renumber every phone and invalidate every checkpoint and FST built
against it.

**Each line ends in a space.** The Perl appends `"$_ "` per member and
prints the accumulation, so the separator is a terminator. That reaches
`phones.txt` through `prepare_lang`, so it is not cosmetic.

**`extra_questions.txt` is sorted here and is not in Kaldi.** Kaldi
prints `values %q` -- a Perl hash, whose order has been randomised per
process since 5.18 -- so its five lines come out in a different order
each run. `tests/reference/capture.py` already sorts them before storing
and digesting, for exactly that reason; sorting at the source makes the
file reproducible instead of making the reader of it tolerant. Nothing
reads it in this project -- it feeds the decision-tree questions of a GMM
build, and `BenNevis.lm prepare-lang` deliberately writes no
`phones/extra_questions.*` -- so this changes no number. It is written at
all because the dictionary directory is a captured artefact and an input
to `prepare-lang`, and a file that differs on every run is a poor thing
to have in either.

Usage
-----
    local/prepare_dict.py data/local/lm data/local/dict_nosp

Authors:
 * Zeyu Zhao (The University of Edinburgh) 2024
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: The two non-phone phones, in Kaldi's order.
SILENCE_PHONES = ("SIL", "SPN")

#: The optional-silence phone.
OPTIONAL_SILENCE = "SIL"

#: Prepended to the lexicon before sorting. `!SIL` is the silence word,
#: `<SPOKEN_NOISE>` the noise word and `<UNK>` the out-of-vocabulary word
#: `prepare-lang` is told about on the command line.
SPECIAL_ENTRIES = (
    "!SIL SIL",
    "<SPOKEN_NOISE> SPN",
    "<UNK> SPN",
)

#: A phone is non-digits followed by optional digits. Kaldi's Perl dies on
#: anything else and so does this, because a phone with a digit in the
#: middle would be grouped under a base that is not a prefix of it.
PHONE = re.compile(r"^([^0-9]+)([0-9]*)$")


def read_lexicon_phones(path: Path) -> List[str]:
    """
    Every phone token and digit-stripped base in a lexicon, byte-sorted.

    Arguments
    ---------
    path: Path
        `lexicon_raw_nosil.txt`, word then pronunciation per line.

    Returns
    -------
    List[str]
        The unique tokens, byte-sorted -- Kaldi's `sort -u` under
        `LC_ALL=C`.

    Notes
    -----
    Both the phone and its digit-stripped form are emitted, which is what
    puts a bare `AA` into a file whose lexicon only ever says `AA0`,
    `AA1` or `AA2`. See the module docstring.
    """
    tokens = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            for phone in fields[1:]:
                tokens.add(phone)
                tokens.add(re.sub(r"[0-9]", "", phone))
    return sorted(tokens, key=lambda token: token.encode("utf-8"))


def _split(phone: str) -> Tuple[str, str]:
    """
    A phone's base and stress digits.

    Arguments
    ---------
    phone: str
        The token.

    Returns
    -------
    Tuple[str, str]
        The non-digit prefix and the trailing digits, which may be empty.

    Raises
    ------
    ValueError
        If the token is not non-digits followed by digits, which is where
        Kaldi's Perl dies with "Bad phone".
    """
    matched = PHONE.match(phone)
    if matched is None:
        raise ValueError(f"Bad phone {phone}")
    return matched.group(1), matched.group(2)


def group_by(tokens: List[str], index: int) -> List[str]:
    """
    Group phones into space-terminated lines, sorted.

    Arguments
    ---------
    tokens: List[str]
        The phones, in the order they should appear within a line.
    index: int
        0 to group by base phone, which gives `nonsilence_phones.txt`; 1
        to group by stress digits, which gives the questions.

    Returns
    -------
    List[str]
        One line per group, each a space-separated list with a trailing
        space, the lines byte-sorted.

    Notes
    -----
    The trailing space is Kaldi's: the Perl appends `"$_ "` per member.
    The sort is Kaldi's for the base grouping and **is not** for the
    stress grouping -- see the module docstring.
    """
    groups: Dict[str, List[str]] = {}
    for phone in tokens:
        groups.setdefault(_split(phone)[index], []).append(phone)
    lines = [" ".join(members) + " " for members in groups.values()]
    return sorted(lines, key=lambda line: line.encode("utf-8"))


def write_lines(path: Path, lines) -> None:
    """
    Write one line per item, each newline-terminated.

    Arguments
    ---------
    path: Path
        Where to write.
    lines: Iterable[str]
        The lines, without their newlines.
    """
    with open(path, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{line}\n")


def build_lexicon(raw: Path) -> List[str]:
    """
    The lexicon with the three special entries, sorted and deduplicated.

    Arguments
    ---------
    raw: Path
        `lexicon_raw_nosil.txt`.

    Returns
    -------
    List[str]
        Kaldi's `(echo ...; ) | cat - raw | sort | uniq`, so the sort is
        over the whole line and duplicates of a whole line collapse. Two
        pronunciations of one word are different lines and both survive.
    """
    with open(raw, "r", encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip()]
    combined = list(SPECIAL_ENTRIES) + lines
    combined.sort(key=lambda line: line.encode("utf-8"))
    deduplicated = []
    for line in combined:
        if not deduplicated or deduplicated[-1] != line:
            deduplicated.append(line)
    return deduplicated


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write mini-librispeech's dictionary directory. "
        "This is stages 3 and 4 of Kaldi's prepare_dict.sh; the "
        "grapheme-to-phoneme stages are not reimplemented and the "
        "recipe never ran them."
    )
    parser.add_argument("lm_dir", type=Path, help="holds the downloaded lexicon")
    parser.add_argument("dst_dir", type=Path, help="the dictionary directory")
    args = parser.parse_args(argv)

    vocab = args.lm_dir / "librispeech-vocab.txt"
    if not vocab.is_file():
        print(
            f"{parser.prog}: vocabulary file not found at {vocab}",
            file=sys.stderr,
        )
        return 1

    args.dst_dir.mkdir(parents=True, exist_ok=True)
    raw = args.dst_dir / "lexicon_raw_nosil.txt"
    # Kaldi copies this outside any stage guard, which is what makes
    # `--stage 3` work at all: with the G2P stages skipped there is
    # nothing else to create it.
    if not raw.is_file() or raw.stat().st_size == 0:
        source = args.lm_dir / "librispeech-lexicon.txt"
        if not source.is_file():
            print(f"{parser.prog}: no lexicon at {source}", file=sys.stderr)
            return 1
        raw.write_bytes(source.read_bytes())

    try:
        tokens = read_lexicon_phones(raw)
        nonsilence = group_by(tokens, 0)
        questions = group_by(tokens, 1)
    except ValueError as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1

    write_lines(args.dst_dir / "silence_phones.txt", SILENCE_PHONES)
    write_lines(args.dst_dir / "optional_silence.txt", [OPTIONAL_SILENCE])
    write_lines(args.dst_dir / "nonsilence_phones.txt", nonsilence)
    write_lines(
        args.dst_dir / "extra_questions.txt",
        [" ".join(SILENCE_PHONES) + " "] + questions,
    )
    write_lines(args.dst_dir / "lexicon.txt", build_lexicon(raw))

    print(
        f"{parser.prog}: {len(SILENCE_PHONES)} silence phones, "
        f"{len(nonsilence)} non-silence phones, "
        f"{len(questions) + 1} clustering questions, "
        f"saved to {args.dst_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
