"""
Read an OpenFST decoding graph, so this search can run on Kaldi's own.

Why this exists
---------------
`BenNevis/decode/viterbi.py` is Kaldi's `FasterDecoder` written in torch
tensor operations, and `BenNevis/decode/graph.py` builds its graph in k2.
The two differ from Kaldi in exactly one place: the graph. Kaldi's chain
determinises in the log semiring and minimises, k2 has neither, and the
result is **43,263,880 arcs against Kaldi's 12,878,151** -- so the search
evaluates some 46 times as many arcs a frame as `decode-faster` does.

That makes every comparison between the two lanes a comparison of two
things at once. This module removes one of them: it reads the graph
`prepare_graph.sh` built and hands it to our search, so the *search* can
be measured against `decode-faster` with the graph held identical. If our
search is then at least as quick, the whole remaining gap is the graph and
writing `DeterminizeStar` in Python is worth what it costs; if it is not,
the gap is in the search and no graph work would have found that out.

It is also the harness a Python determiniser would be judged by, since
the question there is likewise "the same posteriors, a different graph".

The two things that are not guessable
-------------------------------------
**The token tables differ by one, and comparing raw ids measures
nothing.** `prepare_topo.sh` writes `tokens.txt` *with* `<eps>` for
Kaldi's `T.fst` and `k2/tokens.txt` with neither `<eps>` nor the
disambiguation symbols for ours, so on mini-librispeech `<blk>` is **1**
in Kaldi's table and **0** in ours, `SIL` 2 and 1, and so on all the way
down. An input label is therefore resolved through each side's own table
**by name**; a loader that passed the integers through would line `<blk>`
up against `SIL` and produce a decode that runs and is quietly wrong.
The output side needs no such care, because `words.txt` is the same file
for both.

**`<eps>` has no id in our table at all**, because a network cannot emit
it, so it is given one above every real token and declared to the search
as its `epsilon`. Kaldi's graph keeps its input epsilons -- `fstrmsymbols`
turns the disambiguation symbols into them and `fstrmepslocal` removes
only what it can remove without growing the graph -- and
`ProcessNonemitting` is what consumes them. Ours has none, since
`compose_lg` ends in `remove_epsilon`. So this is the one place where the
difference between the two graphs shows up in the *search* rather than
only in its cost, and the non-emitting list is where it belongs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

# **Not a second reader.** `BenNevis.decode.pipeline` has one, and two
# implementations of one thing is how the two come to disagree -- here
# about the integers that fix the network's output indices. It is
# permissive, skipping a line that is not a name and an id, and that is
# safe for this use because `token_label_map` builds a lookup *indexed*
# by id and refuses a gap: a line it dropped is a gap, so the failure
# is reported where it has a consequence rather than where it was read.
from BenNevis.decode.pipeline import read_symbol_table


def token_label_map(
    theirs: Dict[str, int],
    ours: Dict[str, int],
    epsilon: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Translate Kaldi's input labels into ours, by name.

    Every symbol of *their* table must be either present in ours or one
    the search can treat as non-emitting -- `<eps>` itself and the
    disambiguation symbols, which `fstrmsymbols` has already turned into
    `<eps>` on the input side but which may still be listed in the table.
    Anything else is a symbol the acoustic model would have to emit and
    cannot, so it is refused rather than mapped to something plausible.

    Arguments
    ---------
    theirs: Dict[str, int]
        Kaldi's `tokens.txt`, the one beside `T.fst`.
    ours: Dict[str, int]
        `k2/tokens.txt`, which fixes the network's output indices.
    epsilon: Optional[int]
        The id to give the non-emitting symbols. `None` takes one above
        every id in `ours`, which is what the search wants: the token
        count is read off the emitting arcs, so an epsilon above them all
        cannot inflate the output layer.

    Returns
    -------
    Tuple[np.ndarray, int]
        A lookup indexed by *their* id giving ours, and the epsilon id.

    Raises
    ------
    ValueError
        If a symbol of theirs is neither ours nor non-emitting.
    """
    if epsilon is None:
        epsilon = max(ours.values()) + 1
    if len(set(theirs.values())) != len(theirs):
        raise ValueError(
            "two names of the Kaldi token table share an id, so a lookup "
            "indexed by id cannot say which symbol it means"
        )
    size = max(theirs.values()) + 1
    out = np.full(size, -1, dtype=np.int64)
    unknown: List[str] = []
    for name, their_id in theirs.items():
        if name == "<eps>" or name.startswith("#"):
            out[their_id] = epsilon
        elif name in ours:
            out[their_id] = ours[name]
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(
            "these symbols of the Kaldi token table are neither in "
            "k2/tokens.txt nor non-emitting, so there is no label to "
            f"decode them as: {sorted(unknown)[:10]}"
        )
    missing = np.nonzero(out < 0)[0]
    if missing.size:
        raise ValueError(
            "the Kaldi token table has gaps in its numbering, at "
            f"{missing[:10].tolist()}; a lookup indexed by id cannot be "
            "built from it"
        )
    return out, int(epsilon)


def load_openfst_graph(
    lines: Iterable[str],
    label_map: Optional[np.ndarray] = None,
) -> "object":
    """
    Read an OpenFST text transducer into a k2 FSA, streaming.

    `BenNevis.decode.graph.load_openfst_text` does this already and is
    the right thing for a lexicon or a grammar. It cannot be used here:
    mini-librispeech's `TLG.fst` is **334MB** as text, and holding it as
    one string, splitting it into 12.9 million line objects and joining
    it again costs several times that -- the same Python-object overhead
    that made the graph probe need `array.array`s. This reads a line at a
    time into numpy arrays and never holds the text twice.

    The conventions it reproduces, checked against `k2.Fsa.from_openfst`
    on graphs small enough for both:

    - the **start state is the source of the first arc line**, which for
      Kaldi's `G.fst` is state 2 rather than 0, and it is swapped with
      state 0 so k2 can start where it insists on starting;
    - a final state with a weight becomes an **arc labelled -1** into one
      new super-final state, which is how k2 says final where OpenFST
      says it with a line of its own;
    - a weight `fstprint` omitted is the semiring One, which is 0;
    - and an OpenFST weight is a **cost**, so the score is its negative.

    Arguments
    ---------
    lines: Iterable[str]
        The text, a line at a time: an open file, or the stdout of
        `fstprint`. Streamed, so a 334MB graph never exists as a string.
    label_map: Optional[np.ndarray]
        Applied to the input labels, from `token_label_map`. `None`
        leaves them alone, which is right when the two sides share a
        table.

    Returns
    -------
    k2.Fsa
        Arc-sorted, with `aux_labels` carrying the output side.

    Raises
    ------
    ValueError
        If a line holds a field count no OpenFST text FST uses, if the
        file names no state at all, or if an input label falls outside
        `label_map`.
    """
    import k2

    src_list: List[int] = []
    dst_list: List[int] = []
    ilabel_list: List[int] = []
    olabel_list: List[int] = []
    cost_list: List[float] = []
    final_state: List[int] = []
    final_cost: List[float] = []
    start: Optional[int] = None
    highest = 0

    for number, line in enumerate(lines, start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) in (4, 5):
            source = int(fields[0])
            destination = int(fields[1])
            if start is None:
                start = source
            src_list.append(source)
            dst_list.append(destination)
            ilabel_list.append(int(fields[2]))
            olabel_list.append(int(fields[3]))
            cost_list.append(float(fields[4]) if len(fields) == 5 else 0.0)
            highest = max(highest, source, destination)
        elif len(fields) in (1, 2):
            state = int(fields[0])
            if start is None:
                start = state
            final_state.append(state)
            final_cost.append(float(fields[1]) if len(fields) == 2 else 0.0)
            highest = max(highest, state)
        else:
            raise ValueError(
                f"line {number}: an OpenFST text FST has one or two fields "
                f"for a final state and four or five for an arc, not "
                f"{len(fields)}"
            )

    if start is None:
        raise ValueError("the FST names no state at all")
    if not final_state:
        # Refused here rather than left to k2, which aborts with
        # "there was a problem working out the final-state in the FSA.
        # No arcs with label -1" -- a message about k2's representation
        # rather than about the file, printed with a C++ stack trace. A
        # decoding graph always has a final state; an FST without one
        # accepts nothing.
        raise ValueError(
            "the FST has no final state, so it accepts nothing; a "
            "decoding graph always has one"
        )

    src = np.asarray(src_list, dtype=np.int64)
    dst = np.asarray(dst_list, dtype=np.int64)
    ilabel = np.asarray(ilabel_list, dtype=np.int64)
    olabel = np.asarray(olabel_list, dtype=np.int32)
    cost = np.asarray(cost_list, dtype=np.float32)
    del src_list, dst_list, ilabel_list, olabel_list, cost_list

    if label_map is not None and ilabel.size:
        if int(ilabel.max()) >= label_map.size:
            raise ValueError(
                f"input label {int(ilabel.max())} is outside the token table "
                f"the map was built from, which stops at {label_map.size - 1}"
            )
        ilabel = label_map[ilabel]

    # k2 starts at state 0, OpenFST wherever the first line said. Swapping
    # is enough and keeps every other state's number, which makes a
    # mismatch against `from_openfst` readable.
    if start != 0:
        for array in (src, dst):
            was_zero = array == 0
            array[array == start] = 0
            array[was_zero] = start
        finals = np.asarray(final_state, dtype=np.int64)
        was_zero = finals == 0
        finals[finals == start] = 0
        finals[was_zero] = start
        final_state = finals.tolist()

    super_final = highest + 1
    arcs_src = np.concatenate([src, np.asarray(final_state, dtype=np.int64)])
    arcs_dst = np.concatenate(
        [dst, np.full(len(final_state), super_final, dtype=np.int64)]
    )
    arcs_ilabel = np.concatenate(
        [ilabel, np.full(len(final_state), -1, dtype=np.int64)]
    )
    arcs_olabel = np.concatenate(
        [olabel, np.full(len(final_state), -1, dtype=np.int32)]
    )
    arcs_cost = np.concatenate([cost, np.asarray(final_cost, dtype=np.float32)])

    order = np.argsort(arcs_src, kind="stable")
    arcs = np.empty((order.size, 4), dtype=np.int32)
    arcs[:, 0] = arcs_src[order]
    arcs[:, 1] = arcs_dst[order]
    arcs[:, 2] = arcs_ilabel[order]
    # An OpenFST weight is a cost and a k2 score is its negative. The
    # score's bits go into an int32 column, which is k2's own convention
    # for building an FSA from a tensor.
    arcs[:, 3] = (-arcs_cost[order]).view(np.int32)

    fsa = k2.Fsa(
        torch.from_numpy(arcs),
        aux_labels=torch.from_numpy(arcs_olabel[order].copy()),
    )
    logging.info(
        "read an OpenFST graph: %d states, %d arcs",
        int(fsa.shape[0]),
        int(fsa.num_arcs),
    )
    return k2.arc_sort(fsa)


def load_kaldi_decoding_graph(
    graph: Path,
    their_tokens: Path,
    our_tokens: Path,
) -> Tuple["object", int]:
    """
    Kaldi's `TLG.fst`, as a graph this search can decode with.

    Arguments
    ---------
    graph: Path
        `fstprint`'s output for `TLG.fst`, as text. Printed rather than
        read as binary because OpenFST's binary format is its own and
        reimplementing it would be work in the direction this project is
        leaving; the recipe already has `fstprint` where it has `TLG.fst`.
    their_tokens: Path
        The `tokens.txt` beside Kaldi's `T.fst` -- the one **with**
        `<eps>`, not `k2/tokens.txt`.
    our_tokens: Path
        `k2/tokens.txt`, which fixes the network's output indices.

    Returns
    -------
    Tuple[k2.Fsa, int]
        The graph, and the input label that means non-emitting, to hand
        to `SearchGraph.from_fsa` as its `epsilon`.
    """
    mapping, epsilon = token_label_map(
        read_symbol_table(their_tokens), read_symbol_table(our_tokens)
    )
    with open(graph, encoding="utf-8") as handle:
        fsa = load_openfst_graph(handle, mapping)
    return fsa, epsilon
