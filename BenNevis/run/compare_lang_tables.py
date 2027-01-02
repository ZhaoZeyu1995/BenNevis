#!/usr/bin/env python3
"""
Check that two language directories agree on what BenNevis reads.

**This exists to license deleting Kaldi's decoding lane, and it is a
measurement rather than an argument.**

Three consumers read a language directory, and between them they take
seven files. `run/decode_k2.py` takes four -- `words.txt`,
`phones.txt`, `k2/tokens.txt` and `k2/phones.txt` -- and builds
everything else itself from the lexicon and the ARPA. `bin/align.py`
adds `k2/topo.yaml` and the lexicon, which it reaches through `L.fst`.
And **anything that builds a `Lang` at all** -- prediction and training
included -- reads `phones/align_lexicon.int`, because
`load_align_lexicon()` runs in `__init__` whatever `load_topo` and
`load_lexicon` say.

Both are handed `data/lang_test_<lm>_<topo>`, which **stage 4 builds
with OpenFST**, while `tools/kaggle/train.py` hands the decode
`data/lang_<topo>` from stage 3 and it works -- the conformer's 31.77%
came that way. Stage 10 moved to stage 3's directory in #187 on this
comparison's own reading; **stages 8 and 9 have not**, and they are now
the only reason stage 4 cannot be made optional.

The construction says the two agree: `prepare_graph.sh` runs stage 3's
own `prepare_topo.sh` into its destination, from
`data/lang_nosp_test_<lm>`, which is `format_lm.sh`'s copy of
`data/lang_nosp` plus a `G.fst`. The same script, the same source
tables. **But the two invocations pass different flags** -- stage 3
gives `--lexicon`, `--sil-prob 0.5` and
`--position-dependent-phones true`, and `prepare_graph.sh` gives
neither of the last two, taking `prepare_topo.sh`'s deliberately
conservative defaults of 0.0 and false. Those settings decide
`k2/L.fst.txt`, which a k2 decode does not read, and the argument that
they cannot reach any of those four is a
reading of two scripts.

This project's rule for an argument of that shape is to measure it:
"a shell detail deciding whether something meant anything" has cost it
five defects, and `--position-dependent-phones` is on the list. So the
nightly runs this while **both** directories still exist, and the
switch is taken on a reading.

It compares bytes, not contents parsed and re-serialised: these are
symbol tables and FSTs, every byte of them an integer a checkpoint is
only valid against, and a difference of any kind is a real difference.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

#: What `run/decode_k2.py` reads from a language directory. Not every
#: file either directory holds -- `G.fst` is Kaldi's and `k2/L.fst.txt`
#: is ours, and neither lane reads the other's.
TABLES: Tuple[str, ...] = (
    "words.txt",
    "phones.txt",
    "k2/tokens.txt",
    # The k2 variant's **output** side: phones without the
    # disambiguation symbols. This one was missing from the first
    # version of this list and the test that reads the decode's own
    # source is what found it -- `build_graph` takes it from
    # `lang_dir / "k2" / "phones.txt"`, a two-part path the first scan
    # saw as the directory `k2`. A comparison that licenses deleting
    # Kaldi's lane has to cover every file the decode reads, and three
    # of four is the shape of gate this project keeps having to fix.
    "k2/phones.txt",
    # **Alignment's input, not the decode's.** `bin/align.py` builds
    # `Lang(..., load_topo=True, load_lexicon=True)`, and `load_topo`
    # expands this rather than reading `k2/T.fst` -- which is what lets
    # the training path manage without OpenFST. Stages 8 and 9 read
    # `data/lang_test_<lm>_<topo>` today, so they are the reason stage
    # 4 cannot yet be made optional, and this is one of the two things
    # that must agree before they can be moved.
    "k2/topo.yaml",
    # And `L.fst` itself, which is the other. Both directories hold a
    # copy of stage 1's: `prepare_topo.sh` copies its source, and
    # stage 4's source is `format_lm.sh`'s copy of `data/lang_nosp`.
    # It matters because `Lang` reads the lexicon by one of three
    # routes -- the `k2/L_inv.pt` cache, then `k2/L.fst.txt` in pure
    # Python, then `fstprint L.fst` with a warning -- and **stage 4's
    # directory has no `k2/L.fst.txt`**, its `prepare_topo.sh` call
    # passing no `--lexicon`. So alignment there takes the third route
    # and needs OpenFST, which `prepare_topo.sh` announces in every
    # run: "no --lexicon, so data/lang_test_tgmed_ctc/k2/L.fst.txt was
    # not written and training will read L.fst through fstprint once".
    # Identical `L.fst` bytes are what make the two routes read one
    # lexicon, and so what licenses moving alignment to the directory
    # that has the Python one.
    "L.fst",
    # **`Lang.__init__` reads this unconditionally, and the first
    # version of this list missed it.** `load_align_lexicon()` is
    # called for every `Lang`, whatever `load_topo` and `load_lexicon`
    # are -- so prediction, alignment and training all read it, and
    # #189 switched alignment to stage 3's directory on a comparison
    # that did not cover it.
    #
    # CLAUDE.md already names this file as the under-gated one: "the
    # one file the *training* path reads is ungated on the one corpus
    # that could gate it", because mini-librispeech's capture records
    # the dictionary and not this. So covering it here closes a gap the
    # capture could not, as well as correcting an omission of mine.
    "phones/align_lexicon.int",
)


def digest(path: Path) -> str:
    """The sha256 of a file, so a mismatch can be reported without it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(ours: Path, theirs: Path, tables: Sequence[str] = TABLES) -> List[str]:
    """
    Compare `tables` between two language directories.

    Arguments
    ---------
    ours: Path
        Stage 3's directory, `data/lang_<topo>`.
    theirs: Path
        Stage 4's, `data/lang_test_<lm>_<topo>`.
    tables: Sequence[str]
        Which files to compare; `TABLES` by default.

    Returns
    -------
    List[str]
        One line per problem, empty when the two agree. **A missing
        file is a problem**: a comparison that skipped what it could
        not find would pass most loudly when it had checked nothing,
        which is this project's most-repeated defect.
    """
    problems = []
    if (ours / "k2" / "context.json").is_file():
        # Stage 4 builds no context-dependent tokens, so there is no second
        # copy of this table to compare. Every other one is still the same.
        print("k2/tokens.txt: not compared, our tokens depend on the context")
        tables = [name for name in tables if name != "k2/tokens.txt"]
    for name in tables:
        here, there = ours / name, theirs / name
        if not here.is_file():
            problems.append(f"{name}: missing from {ours}")
            continue
        if not there.is_file():
            problems.append(f"{name}: missing from {theirs}")
            continue
        left, right = digest(here), digest(there)
        if left != right:
            problems.append(
                f"{name}: {ours} is {left[:12]} and {theirs} is {right[:12]}"
            )
    return problems


def discover(recipe: Path, lm: str) -> List[Tuple[str, Path, Path]]:
    """
    Every (topology, stage 3 directory, stage 4 directory) a recipe has.

    Discovered from `data/lang_test_<lm>_<topo>` rather than from a
    topology list given on the command line, so the nightly needs no
    shell loop -- this project's record is a catalogue of shell details
    deciding whether a check meant anything, and a list in YAML would be
    a second copy of the recipe's `topos`.

    Arguments
    ---------
    recipe: Path
        The recipe directory, which holds `data/`.
    lm: str
        The grammar suffix stage 4 built with, e.g. `tgmed`.

    Returns
    -------
    List[Tuple[str, Path, Path]]
        Sorted by topology. Empty when stage 4 has not run, which the
        caller must treat as a failure rather than as nothing to do.
    """
    data = recipe / "data"
    prefix = f"lang_test_{lm}_"
    pairs = []
    for built in sorted(data.glob(f"{prefix}*")):
        if not built.is_dir():
            continue
        topo = built.name[len(prefix) :]
        pairs.append((topo, data / f"lang_{topo}", built))
    return pairs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="compare_lang_tables.py", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("ours", type=Path, nargs="?", help="stage 3's data/lang_<topo>")
    parser.add_argument(
        "theirs", type=Path, nargs="?", help="stage 4's data/lang_test_<lm>_<topo>"
    )
    parser.add_argument(
        "--recipe",
        type=Path,
        help="compare every topology this recipe built, instead of one pair",
    )
    parser.add_argument(
        "--lm", default="tgmed", help="the grammar suffix stage 4 built with"
    )
    args = parser.parse_args(argv)

    if args.recipe is not None:
        pairs = discover(args.recipe, args.lm)
        if not pairs:
            # **A comparison that compared nothing must fail.** This
            # project's most-repeated defect is a gate that passes by
            # finding no work: the `G.fst` gate built a path that could
            # not exist and skipped unconditionally, and the graph gate
            # reported `compared LG on 0 sequences`.
            print(
                f"{parser.prog}: no data/lang_test_{args.lm}_* under "
                f"{args.recipe} -- stage 4 has not run, so there is nothing "
                "to compare and that is a failure rather than a pass",
                file=sys.stderr,
            )
            return 1
    elif args.ours is None or args.theirs is None:
        parser.error("give two directories, or --recipe")
    else:
        pairs = [("", args.ours, args.theirs)]

    status = 0
    for topo, ours, theirs in pairs:
        label = f"{topo}: " if topo else ""
        problems = compare(ours, theirs)
        for line in problems:
            print(f"{parser.prog}: {label}{line}", file=sys.stderr)
        if problems:
            status = 1
            continue
        print(
            f"{parser.prog}: {label}{len(TABLES)} table(s) identical -- "
            f"{', '.join(TABLES)}"
        )
    if status:
        print(
            f"{parser.prog}: the language directories disagree, so stage 10 "
            "cannot be pointed at stage 3's without changing the decode",
            file=sys.stderr,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
