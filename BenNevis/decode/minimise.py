"""
Minimisation for the decoding graph, as `fstminimizeencoded` does it.

Kaldi's first graph pipeline ends in `fstminimizeencoded`, and the Python
one does not minimise at all. The cost of that is measured: like for
like, our `LG` is **1.36x** Kaldi's and our `TLG` **3.36x**, and the
decoder loads the `TLG`. Nothing about correctness rests on it --
`intersect_dense_pruned` and `BenNevis.decode.viterbi` both run on a
graph that is neither deterministic nor minimal -- so this is a cost
question, and the cost is on the graph the search walks.

## Why this is reachable without determinisation

The pipeline's order suggests minimisation needs a deterministic input,
and OpenFST says otherwise: `AcceptorMinimize` uses Revuz only for
`kAcyclic | kIDeterministic` and otherwise falls back to Hopcroft, whose
own comment says it "also works for non-deterministic FSTs", and
`Minimize` allows it in any **idempotent** semiring, which tropical is.
So the two are separable, and `k2.determinize` -- measured at 56 minutes
for 3.4x the arcs -- is not a prerequisite.

What a partition refinement over **outgoing** behaviour computes on a
non-deterministic automaton is the coarsest forward bisimulation: two
states merge when, for every (label, weight, output) they share, they
reach the same block. Merging bisimilar states cannot change any state's
right language, so it cannot change which label sequences the graph
accepts or what the cheapest path through it costs. That is a weaker
statement than "the result is minimal among all equivalent automata" --
which for a non-deterministic graph is PSPACE-hard and not what Kaldi
computes either -- and it is the statement the decoder needs.

## What this is not

**It does not quantise, and that is deliberate.** `fstminimizeencoded`
rounds every weight to a multiple of OpenFST's `kDelta` as a side effect
of encoding them, which is where yesno's `2358/1024` for `-log(0.1)`
comes from. Our graph keeps full precision, and `CLAUDE.md` is explicit
that reproducing that rounding would be turning an accident into a
requirement. The consequence is that we merge **less** than Kaldi does,
because two arcs differing by less than 1/1024 are the same arc to
`fstminimizeencoded` and different arcs here -- so `quantise` exists to
*measure* that difference rather than to adopt it, and it is off.

**It does not merge epsilon pairs.** `fstrmepslocal` also rewrites
`(x:eps)(eps:y)` into `(x:y)`, which k2 has no counterpart for and which
is part of how Kaldi's stage shrinks a graph with few removable input
epsilons. That is a separate piece of work.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch

import k2

#: Two odd 64-bit constants for the pair of independent hashes whose sums
#: identify a state's arc set. **Two rather than one, with the arc count
#: beside them**, because the signature is compared for *equality* and a
#: collision would merge two states that are not equivalent -- which is a
#: silently wrong graph rather than a slow one. Three values compared
#: exactly put the collision probability for a 4.6-million-state graph at
#: about 1e-26; a single 64-bit hash would put it near 1e-6 a round.
_MIX_A = np.uint64(0x9E3779B97F4A7C15)
_MIX_B = np.uint64(0xBF58476D1CE4E5B9)


def _splitmix(values: np.ndarray, salt: np.uint64) -> np.ndarray:
    """
    A 64-bit mixing function over an array of keys.

    `splitmix64`'s finaliser, which spreads the low bits of a small
    integer across the whole word -- the keys here are
    `arc_key * blocks + block`, so they are dense and small and their
    low bits carry almost all the information.

    Arguments
    ---------
    values: np.ndarray
        The keys, as `uint64`.
    salt: np.uint64
        What makes the two hashes independent.

    Returns
    -------
    np.ndarray
        The mixed values, as `uint64`.
    """
    state = (values + salt) * _MIX_A
    state = state ^ (state >> np.uint64(30))
    state = state * _MIX_B
    state = state ^ (state >> np.uint64(27))
    return state ^ (state >> np.uint64(31))


def _arc_keys(
    fsa: k2.Fsa, quantise: Optional[float]
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    One integer per arc standing for everything but its endpoints.

    This is the "encoded" in `fstminimizeencoded`: the label, the output
    label and the weight become a single symbol, so the graph is an
    unweighted acceptor for the duration of the refinement and two arcs
    are interchangeable exactly when their keys match.

    Arguments
    ---------
    fsa: k2.Fsa
        The graph.
    quantise: Optional[float]
        Round the weights to this many nats before keying, to measure
        what Kaldi's `kDelta` rounding buys. None keeps full precision.

    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        The key per arc, and the row id per arc for a ragged
        `aux_labels` -- None when the output labels are dense or absent,
        in which case they are already part of the key.
    """
    columns = [fsa.labels.contiguous().numpy().astype(np.int64)]
    scores = fsa.scores.detach().numpy().astype(np.float64)
    if quantise:
        scores = np.floor(scores / quantise + 0.5) * quantise
    columns.append(_score_bits(scores))

    rows = None
    aux = getattr(fsa, "aux_labels", None)
    if isinstance(aux, k2.RaggedTensor):
        # A ragged row cannot go in a column, so each distinct row gets an
        # id. `remove_epsilon` is what makes `aux_labels` ragged -- an
        # arc that swallowed an epsilon carries the word the epsilon arc
        # held -- so this is the ordinary case for `LG`, not a corner.
        rows = _ragged_row_ids(aux)
        columns.append(rows)
    elif aux is not None:
        columns.append(aux.contiguous().numpy().astype(np.int64))

    stacked = np.stack(columns, axis=1)
    _, keys = np.unique(stacked, axis=0, return_inverse=True)
    return keys.astype(np.uint64), rows


def _score_bits(scores: np.ndarray) -> np.ndarray:
    """
    The scores as integers, so they can be compared exactly.

    Arguments
    ---------
    scores: np.ndarray
        The arc weights, as `float64`.

    Returns
    -------
    np.ndarray
        The same bits as `int64`. Equality of bits is what is wanted
        rather than equality of value: two weights that differ in the
        last bit are two different arcs, and merging them would be a
        quantisation nobody asked for.
    """
    return np.ascontiguousarray(scores).view(np.int64)


def _ragged_row_ids(aux: k2.RaggedTensor) -> np.ndarray:
    """
    An id per row of a ragged `aux_labels`, equal rows sharing an id.

    Padded to the widest row and uniqued as a matrix, **not** rendered
    one row at a time: the graph this has to survive is
    mini-librispeech's `TLG` at 43,263,880 arcs, and a `bytes` object an
    arc is some two gigabytes of Python objects before anything is
    compared -- the same trap `_arc_arrays` was written to avoid in the
    probe. The rows are short, because an arc carries nought, one or a
    few words, so the padding is cheap.

    Arguments
    ---------
    aux: k2.RaggedTensor
        The output labels, one row per arc.

    Returns
    -------
    np.ndarray
        The row id per arc, as `int64`.

    Raises
    ------
    ValueError
        If some row is wide enough to make the padding the expensive
        part, which would mean this graph is not what it is thought to
        be rather than that the limit is too low.
    """
    values = aux.values.contiguous().numpy().astype(np.int64)
    splits = aux.shape.row_splits(1).contiguous().numpy().astype(np.int64)
    lengths = np.diff(splits)
    width = int(lengths.max()) if lengths.size else 0
    if width > 64:
        raise ValueError(
            f"an arc carries {width} output labels, which is not a "
            "decoding graph's shape -- padding to that width would cost "
            "more than the rest of the minimisation"
        )
    # A padded matrix of rows: position j of row i is the j-th label when
    # the row is that long and a sentinel otherwise. -2 is safe as the
    # sentinel because -1 is the super-final label and every other label
    # is non-negative.
    padded = np.full((lengths.size, max(width, 1)), -2, dtype=np.int64)
    if values.size:
        offsets = np.repeat(splits[:-1], lengths)
        positions = np.arange(values.size, dtype=np.int64) - offsets
        padded[np.repeat(np.arange(lengths.size), lengths), positions] = values
    _, ids = np.unique(padded, axis=0, return_inverse=True)
    return ids.astype(np.int64).reshape(lengths.size)


def _dedupe(
    sources: np.ndarray, destinations: np.ndarray, keys: np.ndarray
) -> np.ndarray:
    """
    Which arcs to keep when identical arcs run in parallel.

    Two arcs with the same source, destination, label, output and weight
    are one arc for every purpose the decoder has, and dropping them
    before the refinement is what makes a state's signature a set rather
    than a multiset -- see `_refine`.

    Arguments
    ---------
    sources: np.ndarray
        The source state of each arc.
    destinations: np.ndarray
        The destination state of each arc.
    keys: np.ndarray
        The encoded label, output and weight of each arc.

    Returns
    -------
    np.ndarray
        The indices to keep, in ascending order, so the arcs stay sorted
        by source state as k2 requires.
    """
    rows = np.stack([sources, destinations, keys.astype(np.int64)], axis=1)
    _, first = np.unique(rows, axis=0, return_index=True)
    return np.sort(first)


def _group_bounds(
    sources: np.ndarray, num_states: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Where each state's arcs begin and end.

    k2 keeps the arcs sorted by source state, so this is two
    `searchsorted` calls rather than a sort -- which is the whole reason
    a round costs O(arcs) of vectorised work and no sort at all.

    Arguments
    ---------
    sources: np.ndarray
        The source state of each arc, ascending.
    num_states: int
        How many states the graph has.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        The first and one-past-last arc index per state.
    """
    states = np.arange(num_states + 1, dtype=np.int64)
    bounds = np.searchsorted(sources, states, side="left")
    return bounds[:-1], bounds[1:]


def _segment_sums(
    values: np.ndarray, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """
    Sum each segment of a `uint64` array, modulo 2**64.

    Differences of prefix sums, which is exact in unsigned arithmetic
    because the wrap is modular: `(a + b) - a == b` holds mod 2**64
    whether or not the sum overflowed. `np.add.reduceat` would be the
    obvious tool and is wrong here, because it returns the element itself
    rather than zero for an empty segment, and a state with no arcs is
    the ordinary case for the super-final one.

    Arguments
    ---------
    values: np.ndarray
        The per-arc hashes, as `uint64`.
    left: np.ndarray
        The first index of each segment.
    right: np.ndarray
        One past the last index of each segment.

    Returns
    -------
    np.ndarray
        One sum per segment, as `uint64`.
    """
    prefix = np.zeros(values.size + 1, dtype=np.uint64)
    np.cumsum(values, dtype=np.uint64, out=prefix[1:])
    return prefix[right] - prefix[left]


def _refine(
    sources: np.ndarray,
    destinations: np.ndarray,
    keys: np.ndarray,
    num_states: int,
    max_rounds: Optional[int],
) -> Tuple[np.ndarray, bool]:
    """
    Partition the states by what leaves them, to a fixed point.

    Moore's algorithm rather than Hopcroft's: every round recomputes
    every state's signature, which is O(arcs) of vectorised work, where
    Hopcroft's worklist is O(arcs log states) of scalar work. On 43
    million arcs the constant is what decides it, and the round count is
    bounded by how deep a distinguishing suffix has to be rather than by
    the graph's size.

    A state's signature is the **multiset** of (arc key, destination
    block) pairs leaving it, with the identical parallel arcs removed
    once beforehand. Two states merge only when their signatures match,
    so a multiset where the mathematics asks for a set is **sound and
    slightly incomplete**: it can refuse a merge, never make a wrong
    one. The incompleteness is reachable -- two arcs that differed only
    in their destination become duplicates once those destinations are
    merged -- and the remedy is to run the whole thing again, which is
    what `passes` does.

    Arguments
    ---------
    sources: np.ndarray
        The source state of each arc, ascending.
    destinations: np.ndarray
        The destination state of each arc.
    keys: np.ndarray
        The encoded label, output and weight of each arc.
    num_states: int
        How many states the graph has.
    max_rounds: Optional[int]
        Stop after this many rounds even if the partition is still
        splitting. A partition short of the fixed point is **coarser**
        than the truth and merging on it would be wrong, so this is for
        measuring how the rounds pay off and nothing else; None runs to
        the fixed point.

    Returns
    -------
    Tuple[np.ndarray, bool]
        The block of each state, numbered from 0, and whether the
        partition reached its fixed point.
    """
    # The initial partition separates the final state from the rest. In
    # k2 the final state is the one state with no outgoing arcs -- the
    # super-final state that every `-1` arc leads to -- so finality is
    # already an ordinary arc and no other distinction has to be made by
    # hand: two states whose final weights differ have different `-1`
    # arcs and split on the first round.
    blocks = np.zeros(num_states, dtype=np.int64)
    has_arcs = np.zeros(num_states, dtype=bool)
    has_arcs[sources] = True
    blocks[~has_arcs] = 1

    left, right = _group_bounds(sources, num_states)
    sizes = (right - left).astype(np.int64)

    previous = 0
    rounds = 0
    while True:
        count = int(blocks.max()) + 1
        settled = count == previous
        if settled or (max_rounds is not None and rounds >= max_rounds):
            logging.info(
                "minimise: %d block(s) for %d state(s) after %d round(s)%s",
                count,
                num_states,
                rounds,
                "" if settled else ", short of the fixed point",
            )
            return blocks, settled
        previous = count
        rounds += 1

        behaviour = keys * np.uint64(count) + blocks[destinations].astype(np.uint64)
        signature = np.stack(
            [
                blocks,
                sizes,
                _segment_sums(_splitmix(behaviour, _MIX_A), left, right).view(np.int64),
                _segment_sums(_splitmix(behaviour, _MIX_B), left, right).view(np.int64),
            ],
            axis=1,
        )
        _, blocks = np.unique(signature, axis=0, return_inverse=True)
        blocks = blocks.astype(np.int64).reshape(num_states)


def _renumber(blocks: np.ndarray, num_states: int) -> np.ndarray:
    """
    Map each block to a state id k2 will accept.

    Two of k2's conventions have to survive: **state 0 is the start
    state**, and the one state with no outgoing arcs is the last. The
    super-final state is alone in its block -- it is the only state with
    no arcs once the graph is connected -- so both are a matter of
    putting those two blocks at the ends.

    Arguments
    ---------
    blocks: np.ndarray
        The block of each state.
    num_states: int
        How many states the graph has.

    Returns
    -------
    np.ndarray
        The new state id of each old state.
    """
    start = blocks[0]
    final = blocks[num_states - 1]
    assert start != final or num_states == 1, "the start state cannot be final here"
    order = np.array(
        [start] + [b for b in np.unique(blocks) if b not in (start, final)] + [final]
    )
    mapping = np.full(int(blocks.max()) + 1, -1, dtype=np.int64)
    mapping[order] = np.arange(order.size, dtype=np.int64)
    return mapping[blocks]


def minimise(
    fsa: k2.Fsa,
    *,
    quantise: Optional[float] = None,
    passes: int = 2,
    max_rounds: Optional[int] = None,
) -> k2.Fsa:
    """
    Merge the states that behave alike, as `fstminimizeencoded` does.

    Arguments
    ---------
    fsa: k2.Fsa
        One FSA -- not an `FsaVec` -- whose arcs are sorted by source
        state, which k2 maintains.
    quantise: Optional[float]
        Round the weights to this many nats before deciding which arcs
        are interchangeable. `1 / 1024` is OpenFST's `kDelta` and so what
        `fstminimizeencoded` effectively does; the default of None keeps
        full precision and therefore merges **less** than Kaldi. This
        exists to measure that difference, not to adopt it -- see the
        module docstring.
    passes: int
        How many times to run the whole refinement. A second pass can
        merge what the first could not, because the signature is a
        multiset (see `_refine`); it stops early when a pass changes
        nothing, so the default costs one wasted round on a graph that
        was already minimal.
    max_rounds: Optional[int]
        Cap the rounds **within** a pass. For measurement only: a
        partition short of the fixed point is coarser than the truth, so
        merging on it would be wrong, and this raises rather than
        returning a graph that is not equivalent.

    Returns
    -------
    k2.Fsa
        An equivalent graph with no more states or arcs than the input,
        arc-sorted.

    Raises
    ------
    ValueError
        If given an `FsaVec`, or if `max_rounds` cut a pass short.
    """
    if len(fsa.shape) != 2:
        raise ValueError(
            f"minimise takes one FSA, not a vector of {fsa.shape[0]}; "
            "an FsaVec's arcs are three levels deep and its states are "
            "numbered per FSA"
        )

    for index in range(max(1, passes)):
        before = (fsa.shape[0], fsa.num_arcs)
        fsa = _one_pass(fsa, quantise=quantise, max_rounds=max_rounds)
        if (fsa.shape[0], fsa.num_arcs) == before:
            logging.info("minimise: pass %d changed nothing, stopping", index + 1)
            break
    return fsa


def _one_pass(
    fsa: k2.Fsa, *, quantise: Optional[float], max_rounds: Optional[int]
) -> k2.Fsa:
    """
    One refinement and one rebuild.

    Arguments
    ---------
    fsa: k2.Fsa
        The graph.
    quantise: Optional[float]
        As `minimise`.
    max_rounds: Optional[int]
        As `minimise`.

    Returns
    -------
    k2.Fsa
        The quotient graph.
    """
    num_states = fsa.shape[0]
    arcs = fsa.arcs.values()
    sources = arcs[:, 0].contiguous().numpy().astype(np.int64)
    destinations = arcs[:, 1].contiguous().numpy().astype(np.int64)
    keys, rows = _arc_keys(fsa, quantise)

    keep = _dedupe(sources, destinations, keys)
    if keep.size != sources.size:
        logging.info(
            "minimise: %d identical parallel arc(s) dropped",
            sources.size - keep.size,
        )

    blocks, settled = _refine(
        sources[keep],
        destinations[keep],
        keys[keep],
        num_states,
        max_rounds,
    )
    if not settled:
        raise ValueError(
            f"the partition had not settled after {max_rounds} round(s), "
            "and a partition short of the fixed point is coarser than the "
            "truth -- merging on it would change what the graph accepts. "
            "max_rounds is for measuring how the rounds pay off, not for "
            "building a graph"
        )

    mapping = _renumber(blocks, num_states)
    new_sources = mapping[sources[keep]]
    new_destinations = mapping[destinations[keep]]

    # Deduplicate again, in the new numbering: arcs that differed only in
    # where they went are the same arc once those destinations have been
    # merged, and these are the duplicates a single pass creates.
    second = _dedupe(new_sources, new_destinations, keys[keep])
    order = np.lexsort((new_destinations[second], new_sources[second]))
    chosen = keep[second[order]]

    columns = torch.stack(
        [
            torch.from_numpy(new_sources[second][order]).to(torch.int32),
            torch.from_numpy(new_destinations[second][order]).to(torch.int32),
            fsa.labels[chosen].to(torch.int32),
            torch.zeros(chosen.size, dtype=torch.int32),
        ],
        dim=1,
    )
    built = k2.Fsa(columns.contiguous())
    built.scores = fsa.scores.detach()[chosen].contiguous()

    aux = getattr(fsa, "aux_labels", None)
    if isinstance(aux, k2.RaggedTensor):
        built.aux_labels = aux.index(
            torch.from_numpy(chosen).to(torch.int32), axis=0, need_value_indexes=False
        )[0]
    elif aux is not None:
        built.aux_labels = aux[chosen].contiguous()
    assert rows is None or isinstance(aux, k2.RaggedTensor)
    return k2.arc_sort(built)
