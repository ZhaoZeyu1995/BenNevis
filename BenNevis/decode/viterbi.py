"""
Frame-synchronous Viterbi decoding, in place of `k2.intersect_dense_pruned`.

This is Kaldi's `FasterDecoder` written in torch tensor operations: one
token per graph state, a beam and a cap on active states, a back-pointer
per token and no lattice. It exists because the k2 route could not be made
to decode mini-librispeech inside a CI run, and because tuning it was
measured and found not to help.

Why, in numbers, on the real 43,263,880-arc `TLG` and 1,100-frame
utterances:

======================================================  ===========  =====
search                                                   ms a frame    WER
======================================================  ===========  =====
`intersect_dense_pruned`, search 20 / output 8             8.60       41.0%
the same, output beam 2 instead of 8                       8.66       41.0%
the same, max_active 5000 instead of 10000                 7.86       39.5%
this, beam 20 / max_active 7000                            **0.98**   41.0%
this, beam 32 / max_active 5000, which is the recipe's      3.57       38.0%
======================================================  ===========  =====

So the two pruning knobs k2 offers are worth -0.7% and 9%, and there is no
setting of them that closes a 19x gap. **The gap was never k2's CPU
implementation; it was the graph, and what k2 cannot do with it.** The
profile says it plainly: the states the search actually visits have a mean
out-degree of **168**, against the graph's own average of 9.31 and Kaldi's
3.66. One state carries 208,941 arcs over 106 distinct input labels, and
366 such states hold 52.5% of the whole graph. They are the word-boundary
states, and the cause is that `L_disambig` is a flower -- Kaldi's
`make_lexicon_fst.py` gives every pronunciation its own chain, so the loop
state has one arc per entry -- which Kaldi's `fstdeterminizestar` turns
into a trie. We do not determinise, because `k2.determinize` costs 56
minutes on this graph and returns 3.4 times the arcs.

**Label factoring** recovers most of what determinisation would, locally,
in one vectorised pass, and exactly. Where a state has *k* > 1 arcs sharing
an input label, they are replaced by one emitting arc into a new state
carrying the group's minimum weight, and *k* non-emitting arcs out of it
carrying the residuals. Every path keeps its exact weight, since
`min + (w - min) == w`. What it buys is that those *k* arcs are reached
only once the label has survived the beam **with its acoustic score
applied**: at a word boundary a handful of the 106 possible first phones
are acoustically plausible in a given frame, so the search expands a few
hundred arcs where it used to expand 206,721. Measured: 12,735 emitting
plus 10,727 non-emitting candidate arcs a frame, against 338,909 before,
and Kaldi's own ~18,300.

**This is not an approximation and there is nothing to trade.** A token at
the new state costs the group's minimum, so it survives exactly when some
member of the group would have, and the non-emitting pass then gives each
member its true cost and prunes it against the same cutoff. The surviving
token set is identical to the unfactored search's. Four factoring
thresholds on the real graph give the same WER and the same error counts
to the error, and 293 random graphs agree with `k2.intersect_dense`
followed by `k2.shortest_path` -- an exhaustive intersection and an exact
Viterbi -- on both the best path's cost and its word sequence, at three
thresholds each.

The pruning parameters are Kaldi's and mean what they mean there, which is
what makes the two searches comparable: `beam` on the cost difference from
the best token, `max_active` and `min_active` on the number of them. One
difference is worth knowing: `FasterDecoder` applies its cutoff to the
tokens it is about to expand, while this applies it to the candidates as
they are created. Those are the same set one frame apart -- a candidate
kept here is a token expanded there -- so the surviving sets agree; doing
it at creation simply means never building a token that will not be kept,
which is what `next_weight_cutoff` is for in the original.

Memory is the other half of why this exists. `intersect_dense_pruned`
returns a lattice, and on a 1,100-frame utterance with `max_active` 10,000
that lattice is gigabytes: run 45918000128 was SIGKILLed with 1,000 of
1,089 utterances decoded, having touched 14,988 MiB. Token passing keeps
one token per state and a back-pointer, so what it holds is the graph plus
some tens of megabytes.

Functions and classes
---------------------
SearchGraph
    A decoding graph prepared for this search: two CSRs, emitting and not.
ViterbiDecoder
    The search itself.
decode_archive
    An archive of log probabilities, one utterance at a time.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import logging
import multiprocessing
import pickle
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from BenNevis.decode.lattice import Lattice, LinkSet

__all__ = [
    "DEFAULT_BEAM",
    "DEFAULT_MAX_ACTIVE",
    "DEFAULT_MIN_ACTIVE",
    "DEFAULT_FACTOR_THRESHOLD",
    "SearchGraph",
    "ViterbiDecoder",
    "DEFAULT_LATTICE_BEAM",
    "decode_archive",
    "decode_shards",
]

#: `decode-faster`'s own defaults, so a run of each is comparable without
#: translating anything. `run/decode_faster.sh` overrides the beam to 32
#: and `max_active` to 5000, and `run/decode_k2.py` follows it.
DEFAULT_BEAM = 16.0
DEFAULT_MAX_ACTIVE = 7000
DEFAULT_MIN_ACTIVE = 20

#: `lattice-faster-decoder`'s own `--lattice-beam`, which Kaldi sets
#: well below its `--beam` -- 8 against 13 in its own defaults, and
#: against the 32 `decode_faster.sh` passes here. It is a *separate*
#: knob for the reason the class docstring gives: the one-best beam
#: bounds what the search must consider and this bounds what it must
#: remember, and the second is the one that costs memory per frame.
#: Nothing here makes it the default: a lattice is built only when one
#: is asked for.
DEFAULT_LATTICE_BEAM = 8.0

#: Factor a group of arcs sharing an input label only once there are this
#: many of them. Measured on mini-librispeech's `TLG`: at 8, 100,141 groups
#: cover 55.2% of all 43M arcs and the arc count grows by 0.2%, where at 2
#: it takes 2,848,972 new states to cover 74.9% and costs 6.6%. All four
#: thresholds tried gave identical WER and within 20% of the same speed,
#: so this is chosen for its memory.
DEFAULT_FACTOR_THRESHOLD = 8

#: `float("inf")` as a tensor fill, kept as a name because it means "no
#: token here" in two different arrays.
_INF = float("inf")

#: Sentinel for "no arc chosen yet" in the tie-breaking scatter. Larger
#: than any arc index a graph could have and still fit in int64.
_NO_ARC = 2**62


@dataclass
class SearchGraph:
    """
    A decoding graph in the form this search wants.

    Two compressed-sparse-row arc lists over one state numbering: the
    emitting arcs, which consume a frame, and the non-emitting ones, which
    do not. A graph with no parallel arcs has an empty second list, and a
    factored one has the groups' members there.

    `arc` maps each arc back to the source FSA's arc index, so the word
    labels stay where k2 put them and are read only for the few arcs on a
    best path. `-1` marks an arc this preparation invented, which carries
    no word.

    Attributes
    ----------
    num_states: int
        Including the states factoring introduced, which come last.
    num_tokens: int
        One more than the largest input label, i.e. what the acoustic
        model must emit.
    """

    num_states: int
    num_tokens: int
    emit_row_splits: torch.Tensor
    emit_dst: torch.Tensor
    emit_label: torch.Tensor
    emit_cost: torch.Tensor
    emit_arc: torch.Tensor
    eps_row_splits: torch.Tensor
    eps_dst: torch.Tensor
    eps_cost: torch.Tensor
    eps_arc: torch.Tensor
    eps_key: torch.Tensor
    final_cost: torch.Tensor
    aux_row_splits: Optional[torch.Tensor]
    aux_values: torch.Tensor

    @property
    def num_emitting_arcs(self) -> int:
        return int(self.emit_dst.numel())

    @property
    def num_non_emitting_arcs(self) -> int:
        return int(self.eps_dst.numel())

    def words_of(self, arc: int, non_emitting: bool) -> List[int]:
        """
        The word ids an arc of this graph emits.

        Arguments
        ---------
        arc: int
            An index into `eps_*` if `non_emitting`, else into `emit_*`.
        non_emitting: bool
            Which arc list the index is for.

        Returns
        -------
        List[int]
            Word ids, with `<eps>` and k2's `-1` marker dropped.
        """
        source = int(self.eps_arc[arc] if non_emitting else self.emit_arc[arc])
        if source < 0:
            return []
        if self.aux_row_splits is None:
            label = int(self.aux_values[source])
            return [label] if label > 0 else []
        start = int(self.aux_row_splits[source])
        end = int(self.aux_row_splits[source + 1])
        return [int(x) for x in self.aux_values[start:end] if x > 0]

    @classmethod
    def from_fsa(
        cls,
        fsa,
        factor_threshold: int = DEFAULT_FACTOR_THRESHOLD,
        epsilon: Optional[int] = None,
    ) -> "SearchGraph":
        """
        Prepare a k2 FSA for this search, factoring its parallel arcs.

        Arguments
        ---------
        fsa: k2.Fsa
            The decoding graph, arc-sorted. `aux_labels` carries the words
            and may be a plain tensor or a `k2.RaggedTensor`.
        factor_threshold: int
            The smallest group of arcs sharing an input label that is
            worth factoring. 1 or below factors every group, which costs a
            state per distinct `(state, label)` pair for no measured gain;
            a number above the largest group factors nothing, which is the
            unfactored search and is how the equivalence is tested.
        epsilon: Optional[int]
            The input label that means *no frame is consumed*, if the
            graph has one. `None`, the default, is right for every graph
            this project builds: `compose_lg` ends in `remove_epsilon`,
            so the only non-emitting arcs are the ones factoring makes.
            An **OpenFST** decoding graph keeps its input epsilons, and
            giving their label here puts them in the non-emitting list,
            where `ProcessNonemitting` already handles exactly this.
            It must not be a label the acoustic model emits; the token
            count is taken from the remaining arcs, so an epsilon id
            above every real token does not inflate the output layer.

        Returns
        -------
        SearchGraph
            Ready for `ViterbiDecoder`.

        Raises
        ------
        ValueError
            If the arcs are not sorted by `(state, label)`, since the
            grouping is read off their order rather than recomputed; or if
            an input label other than k2's `-1` final marker is negative.
        """
        import k2  # local, so importing this module needs no k2

        arcs = fsa.arcs.values()
        src = arcs[:, 0].long()
        dst = arcs[:, 1].long()
        label = arcs[:, 2].long()
        cost = -fsa.scores.detach().double()
        source_arc = torch.arange(src.numel(), dtype=torch.int64)
        num_states = int(fsa.shape[0])

        # k2 writes a final state as an arc labelled -1 into a single
        # super-final state, where OpenFST writes a final weight. Token
        # passing wants the second form: left in the arc list, every frame
        # would expand -1 as though it were a token a network could emit.
        is_final = label < 0
        final_cost = torch.full((num_states,), _INF, dtype=torch.float64)
        final_cost[src[is_final]] = cost[is_final]
        keep = ~is_final
        src, dst, label, cost, source_arc = (
            src[keep],
            dst[keep],
            label[keep],
            cost[keep],
            source_arc[keep],
        )
        if label.numel() and int(label.min()) < 0:
            raise ValueError(
                "an input label below zero survived dropping the final arcs; "
                "this search treats -1 as finality and every other label as "
                "a token the acoustic model emits"
            )

        # The graph's own non-emitting arcs, taken out before the grouping
        # so they are never a *member* of one: an epsilon arc consumes no
        # frame, so there is no acoustic score to share and nothing for
        # factoring to buy. Removing them from the middle of a state's
        # arcs leaves the rest sorted, which is what the grouping needs.
        epsilon_arcs = None
        if epsilon is not None:
            is_eps = label == epsilon
            epsilon_arcs = (
                src[is_eps],
                dst[is_eps],
                cost[is_eps],
                source_arc[is_eps],
            )
            # **A negative epsilon cost is refused, not tolerated.** The
            # closure is sound because a non-emitting arc can only make a
            # path dearer, which is what lets a token already past the
            # cutoff be abandoned; and `_residual_key` clamps at zero, so
            # a negative cost would sort into the first bucket and the
            # prefix would stop being a superset. A decoding graph built
            # from -log probabilities has no such arc, so meeting one
            # means a sign error -- and k2 reads the last column of a text
            # FST as a *score*, the negative of a cost, which is how that
            # error is usually made. Left to run it does not fail: a
            # negative epsilon cycle makes the search loop.
            if epsilon_arcs[2].numel() and float(epsilon_arcs[2].min()) < 0.0:
                raise ValueError(
                    "a non-emitting arc costs less than nothing "
                    f"({float(epsilon_arcs[2].min()):.6g}); the closure and "
                    "its prefix search both need every non-emitting arc to "
                    "be non-negative, and k2's scores are the negative of "
                    "costs, so check the sign of the graph's weights"
                )
            keep = ~is_eps
            src, dst, label, cost, source_arc = (
                src[keep],
                dst[keep],
                label[keep],
                cost[keep],
                source_arc[keep],
            )
        num_tokens = int(label.max()) + 1 if label.numel() else 0

        groups, group_min = _group_by_state_and_label(src, label, cost)
        graph = _factor(
            src,
            dst,
            label,
            cost,
            source_arc,
            groups,
            group_min,
            num_states,
            factor_threshold,
            epsilon_arcs,
        )

        aux = fsa.aux_labels
        if isinstance(aux, k2.RaggedTensor):
            aux_row_splits = aux.shape.row_splits(1).clone()
            aux_values = aux.values.clone()
        else:
            aux_row_splits = None
            aux_values = aux.detach().clone()

        total_states = graph["num_states"]
        final_cost = torch.cat(
            [
                final_cost,
                torch.full((total_states - num_states,), _INF, dtype=torch.float64),
            ]
        )
        return cls(
            num_states=total_states,
            num_tokens=num_tokens,
            final_cost=final_cost.float(),
            aux_row_splits=aux_row_splits,
            aux_values=aux_values,
            **{k: v for k, v in graph.items() if k != "num_states"},
        )


def _group_by_state_and_label(
    src: torch.Tensor, label: torch.Tensor, cost: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Which group of arcs sharing `(state, label)` each arc belongs to.

    The groups are read off the arc order rather than sorted for, because
    `k2.arc_sort` already leaves them contiguous -- and that is asserted,
    since a graph that was not arc-sorted would group silently wrongly and
    give a decoder that is merely a bit off.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        The group index of every arc, and each group's minimum cost.
    """
    if src.numel() == 0:
        return (
            torch.zeros(0, dtype=torch.int64),
            torch.zeros(0, dtype=torch.float64),
        )
    width = int(label.max()) + 2
    key = src * width + label
    if bool((key[1:] < key[:-1]).any()):
        raise ValueError(
            "the arcs are not sorted by (state, label); call k2.arc_sort on "
            "the graph before preparing it for this search"
        )
    boundary = torch.ones(key.numel(), dtype=torch.bool)
    boundary[1:] = key[1:] != key[:-1]
    groups = torch.cumsum(boundary.long(), 0) - 1
    count = int(groups[-1]) + 1
    group_min = torch.full((count,), _INF, dtype=torch.float64)
    group_min.scatter_reduce_(0, groups, cost, reduce="amin")
    return groups, group_min


def _factor(
    src: torch.Tensor,
    dst: torch.Tensor,
    label: torch.Tensor,
    cost: torch.Tensor,
    source_arc: torch.Tensor,
    groups: torch.Tensor,
    group_min: torch.Tensor,
    num_states: int,
    threshold: int,
    epsilon_arcs: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Dict[str, object]:
    """
    Split the arcs into an emitting list and a non-emitting one.

    Groups smaller than `threshold` stay as ordinary emitting arcs. Each
    larger one becomes a single emitting arc into a state of its own,
    carrying the group's minimum cost, plus one non-emitting arc per
    member carrying what that member costs above the minimum.

    `epsilon_arcs`, when given, is `(src, dst, cost, source_arc)` for arcs
    the *source graph* already made non-emitting -- an OpenFST graph's
    input epsilons. They join the same list as the factored members and
    are indistinguishable to the search, because the two mean the same
    thing to it: a non-negative cost to move without consuming a frame.
    What a residual and an epsilon weight share is exactly the property
    `_prefix_limits` rests on, so one sorted key serves both.
    """
    sizes = torch.bincount(groups, minlength=group_min.numel())
    factored = sizes >= max(threshold, 2)
    rank = torch.cumsum(factored.long(), 0) - 1
    num_new = int(factored.sum())
    total_states = num_states + num_new

    member_factored = factored[groups]
    plain = ~member_factored
    first = torch.zeros(groups.numel(), dtype=torch.bool)
    first[0] = True
    first[1:] = groups[1:] != groups[:-1]
    heads = first & member_factored

    emit_src = torch.cat([src[plain], src[heads]])
    emit_label = torch.cat([label[plain], label[heads]])
    emit_dst = torch.cat([dst[plain], num_states + rank[groups[heads]]])
    emit_cost = torch.cat([cost[plain], group_min[groups[heads]]])
    emit_arc = torch.cat(
        [source_arc[plain], torch.full((num_new,), -1, dtype=torch.int64)]
    )
    # Stable, so arcs of one state keep the label order they came in and
    # the grouping of the *next* preparation of this graph is the same.
    order = torch.argsort(emit_src, stable=True)

    # The members of a group, **sorted by their residual**, which is what
    # lets the search expand only a prefix of them -- see `_prefix_limits`.
    group_of_member = groups[member_factored]
    eps_src = num_states + rank[group_of_member]
    eps_dst = dst[member_factored]
    eps_cost = cost[member_factored] - group_min[group_of_member]
    eps_arc = source_arc[member_factored]
    if epsilon_arcs is not None:
        extra_src, extra_dst, extra_cost, extra_arc = epsilon_arcs
        eps_src = torch.cat([eps_src, extra_src])
        eps_dst = torch.cat([eps_dst, extra_dst])
        eps_cost = torch.cat([eps_cost, extra_cost])
        eps_arc = torch.cat([eps_arc, extra_arc])
    key = _residual_key(eps_src, eps_cost)
    inside = torch.argsort(key)

    return dict(
        num_states=total_states,
        emit_row_splits=_row_splits(emit_src[order], total_states),
        emit_dst=emit_dst[order].int(),
        emit_label=emit_label[order].int(),
        emit_cost=emit_cost[order].float(),
        emit_arc=emit_arc[order].int(),
        eps_row_splits=_row_splits(eps_src[inside], total_states),
        eps_dst=eps_dst[inside].int(),
        eps_cost=eps_cost[inside].float(),
        eps_arc=eps_arc[inside].int(),
        eps_key=key[inside],
    )


#: Steps per nat in the key the non-emitting prefix is found by. Coarse on
#: purpose: a coarser key only ever selects a *superset* of the arcs within
#: the beam, and the exact float comparison follows, so this trades nothing
#: but a few wasted comparisons.
_KEY_SCALE = 64

#: Residuals above this many nats are clamped together. A residual is how
#: much dearer a member of a group is than its cheapest, so one this large
#: is outside any beam anyone decodes with; clamping keeps the key small
#: and, being monotone, keeps it sorted.
_KEY_CEILING = 1024


def _residual_key(src: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """
    A single sorted key over all non-emitting arcs, state major.

    `torch.searchsorted` wants one sorted sequence, and the residuals are
    sorted only *within* a state -- so the state index is folded into the
    key above the residual. That makes the whole array non-decreasing and
    one `searchsorted` can answer every active token's question at once.
    """
    # **Clamped in float, before the cast, and that order is the whole
    # point.** A float-to-integer conversion that does not fit is
    # undefined in C, and the two architectures disagree: arm64 saturates
    # to INT64_MAX while x86-64 returns INT64_MIN. Clamping after the cast
    # therefore turns an over-large value into the ceiling on one machine
    # and into **zero** on the other. See `_prefix_limits`, where that
    # cost a day.
    quantised = (
        torch.clamp(residual * _KEY_SCALE, 0, _KEY_CEILING * _KEY_SCALE).floor().long()
    )
    return src * (_KEY_CEILING * _KEY_SCALE + 1) + quantised


def _prefix_limits(
    graph: "SearchGraph", active: torch.Tensor, budget: torch.Tensor
) -> torch.Tensor:
    """
    How many of each state's non-emitting arcs can be within the cutoff.

    A token at cost *c* under a cutoff *k* can only use an arc whose
    residual is at most *k - c*, and the residuals are sorted -- so the
    answer is a prefix, and the prefix length is one `searchsorted`
    against the key. The quantised budget is rounded **up** so the prefix
    is a superset of the arcs that will survive the exact comparison; it
    is never short, which would silently lose paths.

    This is the whole of the second optimisation, and the measurement that
    asked for it: at beam 32 the closure was evaluating 162,533 arcs a
    frame and keeping 24% of them.
    """
    # **The clamp is in float, before the cast.** This read
    # `clamp((budget * _KEY_SCALE).ceil().long(), 0, ...)`, and an
    # infinite budget -- which `decode` passes for the initial closure,
    # as `InitDecoding` passes `BaseFloat`'s max -- made the cast
    # overflow. That is undefined in C and the architectures disagree:
    # arm64 saturates to INT64_MAX, which clamped to the ceiling and
    # selected every arc, while x86-64 returns INT64_MIN, which clamped
    # to **zero** and selected none. So the initial closure expanded
    # nothing on Linux and Windows and everything on macOS, and the
    # symptom was a path 1.33 nats dearer than the oracle's on x86 alone
    # -- a green suite on a developer's machine and a red one in CI.
    # Clamping first is correct on both, because `torch.clamp` of an
    # infinity in floating point is the bound.
    quantised = (
        torch.clamp(budget * _KEY_SCALE, 0, _KEY_CEILING * _KEY_SCALE).ceil().long()
    )
    width = _KEY_CEILING * _KEY_SCALE + 1
    bound = torch.searchsorted(graph.eps_key, active * width + quantised, right=True)
    starts = graph.eps_row_splits[active]
    return torch.clamp(bound - starts, min=0)


def _arcs_within(
    row_splits: torch.Tensor, active: torch.Tensor, counts: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    `_arcs_of`, but taking only the first `counts[i]` arcs of each state.

    Used for the non-emitting pass, where the arcs of a state are sorted
    by residual so a prefix is all that can survive the cutoff.
    """
    total = int(counts.sum())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.int64)
        return empty, empty
    token = torch.repeat_interleave(
        torch.arange(active.numel(), dtype=torch.int64), counts
    )
    shift = row_splits.index_select(0, active) - (torch.cumsum(counts, 0) - counts)
    arc = shift.index_select(0, token) + torch.arange(total, dtype=torch.int64)
    return arc, token


def _row_splits(src: torch.Tensor, num_states: int) -> torch.Tensor:
    """CSR boundaries for arcs already ordered by source state."""
    out = torch.zeros(num_states + 1, dtype=torch.int64)
    torch.cumsum(torch.bincount(src, minlength=num_states), 0, out=out[1:])
    return out


def _arcs_of(
    row_splits: torch.Tensor, active: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Every arc out of `active`, and which of them each arc belongs to.

    The ragged expansion is three `repeat_interleave`s and an `arange`,
    which is the whole reason this search is affordable in Python: one
    frame is a handful of tensor operations over some ten thousand
    elements rather than a loop over them.
    """
    # `index_select` rather than `row_splits[active]`, here and
    # throughout the frame loop: advanced indexing goes through a slower
    # iterator for the same gather, and profiling the shipped search put
    # `aten::index` at 8.9us a call against `aten::index_select`'s 3.6us.
    starts = row_splits.index_select(0, active)
    counts = row_splits.index_select(0, active + 1) - starts
    total = int(counts.sum())
    if total == 0:
        empty = torch.zeros(0, dtype=torch.int64)
        return empty, empty
    token = torch.repeat_interleave(
        torch.arange(active.numel(), dtype=torch.int64), counts
    )
    # `base - offset` is one value per token, so it is a gather rather than
    # two more `repeat_interleave`s -- which were 10% of the whole search.
    shift = starts - (torch.cumsum(counts, 0) - counts)
    arc = shift.index_select(0, token) + torch.arange(total, dtype=torch.int64)
    return arc, token


class _Recorder:
    """
    The arcs `_recombine` discards, kept.

    One of these is built per `decode` when `lattice_beam` is set, and it
    is handed the same arrays the search already has: the candidates of a
    generation, which of them won their state, and what each arc added.
    Nothing it does feeds back into the search, which is what makes the
    lattice unable to move a word.

    **Two sets of links per generation, unioned.** Everything within
    `lattice_beam` of the generation's best cost, because that is what a
    rescoring pass wants; and the winning arc of every surviving token,
    because without it a token whose own best candidate sits outside the
    beam would be a node with no way in -- and then the one-best path
    could be missing from a lattice that looks perfectly healthy. The
    second set costs one link per token.

    The state-to-token map is a scratch array of the graph's state count,
    reset where it was written, which is how `_best` and `_arc` are
    handled one level down. It is allocated only when a lattice is asked
    for, so the one-best search pays no memory for the option existing.
    """

    def __init__(self, graph: "SearchGraph", beam: float) -> None:
        self.graph = graph
        self.beam = beam
        self.slot = torch.full((graph.num_states,), -1, dtype=torch.int64)
        self.links: List[LinkSet] = []
        self.sizes: List[int] = []
        self.costs: List[torch.Tensor] = []

    def add(
        self,
        dst: torch.Tensor,
        cost: torch.Tensor,
        arc: torch.Tensor,
        parent: torch.Tensor,
        step: torch.Tensor,
        chosen: torch.Tensor,
        non_emitting: bool,
    ) -> None:
        """
        One generation's links.

        Arguments
        ---------
        dst: torch.Tensor
            Each candidate's destination state.
        cost: torch.Tensor
            Each candidate's total path cost.
        arc: torch.Tensor
            Each candidate's arc, -1 where a token stays put.
        parent: torch.Tensor
            Each candidate's token in the generation before.
        step: torch.Tensor
            What each candidate's arc added, which is the lattice's own
            arc weight -- computed rather than recovered by subtracting
            two totals, since that cancels.
        chosen: torch.Tensor
            Which candidates won their state, as `_recombine` returns.
        non_emitting: bool
            Which arc list `arc` indexes.
        """
        inside = torch.nonzero(cost <= float(cost.min()) + self.beam, as_tuple=True)[0]
        keep = torch.unique(torch.cat([chosen, inside]))
        surviving = dst.index_select(0, chosen)
        self.slot[surviving] = torch.arange(chosen.numel(), dtype=torch.int64)
        to = self.slot.index_select(0, dst.index_select(0, keep))
        # Reset only what was written, as the search's own scratch arrays
        # are: a `fill_` here would make a frame cost the graph's size.
        self.slot[surviving] = -1
        self.links.append(
            LinkSet(
                to=to.int(),
                parent=parent.index_select(0, keep).int(),
                arc=arc.index_select(0, keep).int(),
                cost=step.index_select(0, keep).clone(),
                non_emitting=non_emitting,
            )
        )
        self.sizes.append(int(chosen.numel()))
        self.costs.append(cost.index_select(0, chosen).clone())

    def cap(self, keep: torch.Tensor) -> None:
        """
        Drop what `max_active` dropped, and renumber what is left.

        The last generation's tokens are what `keep` selects, so a link
        entering one that went must go with it -- the same reindexing
        `_cap` does to `history`, and for the same reason: a `to` that
        pointed into the old list would be a wrong back-pointer, which
        reads as a plausible transcription rather than as an error.
        """
        if not self.links:
            return
        link = self.links[-1]
        remap = torch.full((self.sizes[-1],), -1, dtype=torch.int64)
        remap[keep] = torch.arange(keep.numel(), dtype=torch.int64)
        to = remap.index_select(0, link.to.long())
        alive = torch.nonzero(to >= 0, as_tuple=True)[0]
        self.links[-1] = LinkSet(
            to=to.index_select(0, alive).int(),
            parent=link.parent.index_select(0, alive),
            arc=link.arc.index_select(0, alive),
            cost=link.cost.index_select(0, alive),
            non_emitting=link.non_emitting,
        )
        self.sizes[-1] = int(keep.numel())
        self.costs[-1] = self.costs[-1].index_select(0, keep)

    def done(self, final: torch.Tensor) -> Lattice:
        return Lattice(
            graph=self.graph,
            links=self.links,
            sizes=self.sizes,
            costs=self.costs,
            final=final,
        )


class ViterbiDecoder:
    """
    `FasterDecoder`'s search over a `SearchGraph`.

    One instance may decode any number of utterances; the scratch arrays it
    keeps are the size of the graph's state count and are reset only where
    they were touched, so a frame costs nothing in proportion to the graph.

    ## Where the lattice attaches, and what it costs

    This is `FasterDecoder`, which is **one-best by construction**: Kaldi
    keeps that decoder and `LatticeFasterDecoder` as separate classes, and
    the difference is not an output format but what the search is allowed
    to forget. Anything that rescores -- an RNNLM, a larger n-gram,
    MBR -- needs the alternatives this search discards, so the shape of
    that extension is worth stating before someone optimises it away.

    **`_recombine` is the hook, and `lattice_beam` is it taken.** It
    keeps one token per state, the cheapest, and the losing arcs are
    dropped there and nowhere else -- so a lattice is built by
    *recording* them instead, which is what `_Recorder` does: per
    generation, the arcs within `lattice_beam` of that generation's best,
    unioned with the winning arc of every surviving token. `history`
    keeps the single `(parent, arc)` pair it always did, because the
    traceback still wants exactly one.

    **The forward search is untouched by this, and that is the gate.**
    Recording an arc cannot change which token wins a state, so a decode
    with the lattice on returns the same words at the same cost as one
    without -- asserted over random graphs rather than argued, at several
    beams, including the cost to the bit. Nothing above `_recombine`
    changed: the frame loop, the cutoffs, the factoring and the prefix
    search are all indifferent to how many arcs are remembered.

    **What it costs is memory in proportion to the utterance**, which
    until now was the back-pointer table alone -- 91MiB at 1,500 frames
    and `max_active` 7000. A link is 20 bytes and the count per
    generation is bounded by the arcs the beam already admits, so the
    bound is `lattice_beam` rather than anything structural: that is why
    the beam is a separate knob from `beam` and why it defaults to
    nothing at all.

    Three things that extension inherits, each measured rather than
    guessed:

    * **`closure_beam` thins the alternatives, not just the work.** It is
      sound for one-best -- a residual is non-negative, so nothing a
      pruned token reaches is cheaper than the token -- and a lattice
      keeps near-misses *deliberately*. Kaldi tunes `lattice_beam`
      separately from `beam` for exactly this reason, and a lattice
      decoder here would want `closure_beam` set relative to the lattice
      beam rather than to the one-best beam.
    * **The lattice's weights would be max-based, not sum-based.**
      `compose_lg` skips determinisation, so where Kaldi's
      `fstdeterminizestar --use-log=true` log-adds the paths that share
      an input string, this keeps the cheapest. One-best picks the same
      path either way, which is why that trade was acceptable; a lattice
      does **not**, so a rescoring lane would be comparing against
      Kaldi's lattices rather than reproducing them.
    * **An arc carries its words already.** `words_of` resolves a
      factored arc's output labels, including the ragged case
      `remove_epsilon` produces, so a lattice arc has somewhere to get
      its word from without a second pass over the graph.

    `BenNevis.decode.lattice` is where the arithmetic over the result
    lives: the forward and backward passes, the exact pruning they
    license, the enumeration of distinct word sequences, and a k2 `Fsa`
    built from the same links so that `k2.shortest_path` can answer the
    one-best question by a route sharing no code with either.

    Arguments
    ---------
    graph: SearchGraph
        The prepared graph.
    beam: float
        Kaldi's `--beam`: how far above the best token's cost a token may
        be and still be kept.
    max_active: int
        Kaldi's `--max-active`, a cap on the number of tokens.
    min_active: int
        Kaldi's `--min-active`, a floor: the beam is widened rather than
        leave fewer than this active.
    acoustic_scale: float
        What the log probabilities are multiplied by, as Kaldi's
        `--acoustic-scale`.
    beam_delta: float
        Kaldi's `--beam-delta`, which it calls an obscure setting: how much
        slack the adaptive beam gets over whichever cutoff `max_active` or
        `min_active` forced.
    max_epsilon_rounds: int
        How many times the non-emitting closure may iterate in one frame.
        Factoring introduces exactly one level, so one round settles it;
        the loop is general because a graph from elsewhere need not be.
    closure_beam: Optional[float]
        A tighter beam for the non-emitting closure, or None for the
        emitting pass's own cutoff, which is Kaldi's arrangement.
    lattice_beam: Optional[float]
        Keep the losing arcs within this much of each generation's best,
        so that `lattice` holds the alternatives after a decode. None --
        the default -- keeps none of them and is the shipped one-best
        search exactly.
    """

    def __init__(
        self,
        graph: SearchGraph,
        beam: float = DEFAULT_BEAM,
        max_active: int = DEFAULT_MAX_ACTIVE,
        min_active: int = DEFAULT_MIN_ACTIVE,
        acoustic_scale: float = 1.0,
        beam_delta: float = 0.5,
        max_epsilon_rounds: int = 16,
        closure_beam: Optional[float] = None,
        lattice_beam: Optional[float] = None,
    ) -> None:
        if beam <= 0:
            raise ValueError(f"beam must be positive, got {beam}")
        if closure_beam is not None and closure_beam <= 0:
            raise ValueError(f"closure_beam must be positive, got {closure_beam}")
        if lattice_beam is not None and lattice_beam <= 0:
            raise ValueError(f"lattice_beam must be positive, got {lattice_beam}")
        if max_active < 1:
            raise ValueError(f"max_active must be at least 1, got {max_active}")
        if min_active < 0:
            raise ValueError(f"min_active must not be negative, got {min_active}")
        if min_active > max_active:
            raise ValueError(
                f"min_active {min_active} is above max_active {max_active}, so "
                f"no token count can satisfy both"
            )
        self.graph = graph
        self.beam = beam
        self.max_active = max_active
        self.min_active = min_active
        self.acoustic_scale = acoustic_scale
        self.beam_delta = beam_delta
        self.max_epsilon_rounds = max_epsilon_rounds
        #: A separate, tighter beam for the non-emitting closure, or None
        #: to give it the emitting pass's own cutoff -- which is Kaldi's
        #: arrangement and what this shipped with.
        #:
        #: **It is here because the closure is where our graph differs
        #: from Kaldi's most.** `ProcessNonemitting` is handed
        #: `next_weight_cutoff` in `FasterDecoder` too, and it does not
        #: blow up there because a determinised graph has few epsilon
        #: arcs. Ours has **23.8 million**, because label factoring puts
        #: a non-emitting arc behind every group it makes -- which is how
        #: the flower's out-degree comes back once determinisation is
        #: skipped. Profiled on the real 43M-arc graph, the closure grows
        #: the token list to some 74,000 and the frame's own cap then
        #: keeps 4,570, so **94% of what it expands dies in the same
        #: frame**.
        #:
        #: Pruning it is a beam and nothing cleverer: a residual is
        #: non-negative, so every descendant of a token costs at least
        #: what the token costs, and a token already dearer than
        #: `best + closure_beam` cannot produce anything that is not.
        self.closure_beam = closure_beam
        #: How far above a generation's best cost a *losing* arc is still
        #: remembered. None keeps none, which is `FasterDecoder`.
        self.lattice_beam = lattice_beam
        self._best = torch.full((graph.num_states,), _INF, dtype=torch.float64)
        self._arc = torch.full((graph.num_states,), _NO_ARC, dtype=torch.int64)
        #: Counted rather than timed, because a timing cannot be asserted:
        #: candidate arcs a frame is the quantity the factoring exists to
        #: reduce, and the one to watch if a graph changes shape.
        self.counters = dict(frames=0, emitting=0, non_emitting=0, rounds=0, links=0)
        #: The last `decode`'s lattice, or None when `lattice_beam` is
        #: unset. Set per call, like `best_cost`, so reading it after a
        #: different call is meaningless.
        self.lattice: Optional[Lattice] = None

    def _cutoff(self, cost: torch.Tensor) -> Tuple[float, float]:
        """
        Kaldi's `GetCutoff`, in its own order.

        `max_active` first, and if it binds tighter than the beam it wins;
        then `min_active`, and if it is looser than the beam it wins. The
        order matters when both would apply.

        **Two values, because Kaldi's `GetCutoff` returns two.** One is the
        cutoff for the tokens in hand; the other is the `adaptive_beam`
        that `ProcessEmitting` then prunes the *next* frame's candidates
        with, at `best_new + adaptive_beam`. They are not the same number
        and the coupling is the point: when `max_active` tightens the
        cutoff the candidate beam tightens with it, and when `min_active`
        loosens it the candidate beam loosens too, both by `beam_delta`.
        Splitting them -- applying only the plain beam to candidates --
        was tried here and makes `min_active` inert.

        Returns
        -------
        Tuple[float, float]
            The cutoff on the costs given, and the beam to prune the next
            frame's candidates with.

        **One token apart from Kaldi, deliberately.** `GetCutoff` takes
        `tmp_array_[max_active]` after an `nth_element`, which is the
        *(max_active + 1)*-th smallest cost, so `--max-active 5000` leaves
        5,001 tokens; `kthvalue(cost, max_active)` here is the
        5,000th. The same shift applies to `min_active`. The names are
        taken to mean what they say, and a one-token difference in a cap of
        five thousand is not worth reproducing an off-by-one for -- but it
        does mean the two searches are not expected to agree token for
        token at the cap.
        """
        count = cost.numel()
        best = float(cost.min())
        cutoff = best + self.beam
        if count > self.max_active:
            kth = float(torch.kthvalue(cost, self.max_active).values)
            if kth < cutoff:
                return kth, kth - best + self.beam_delta
        if count > self.min_active > 0:
            kth = float(torch.kthvalue(cost, self.min_active).values)
            if kth > cutoff:
                return kth, kth - best + self.beam_delta
        return cutoff, self.beam

    def _cap(
        self,
        active: torch.Tensor,
        cost: torch.Tensor,
        history: List[Tuple[torch.Tensor, torch.Tensor, bool]],
        recorder: Optional["_Recorder"] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Apply the cutoff to the token list, which is where Kaldi applies it.

        **This was wrong and the profile is what showed it.**
        `FasterDecoder` calls `GetCutoff` on `toks_` at the *start* of a
        frame, so `max_active` bounds the token list *after* the
        non-emitting closure has added to it. This applied it to the
        emitting candidates instead, and the consequence was large: at beam
        32 the emitting pass left 3,837 tokens, the closure took that to
        **18,038**, and nothing capped them -- so `--max-active 5000` was
        letting 3.6 times its own limit into the next frame. With factoring
        that is not a detail, because the closure's job is to add a token
        per member of every group it reaches.

        The last generation in `history` is aligned with `active` by
        construction, so dropping tokens means indexing that generation by
        the same mask -- otherwise the next generation's parent indices
        would point into a list that no longer exists, which is a
        back-pointer bug and would read as a plausible-but-wrong
        transcription.
        """
        if active.numel() <= 1:
            return active, cost, self.beam
        cutoff, adaptive = self._cutoff(cost)
        inside = cost <= cutoff
        if bool(inside.all()):
            return active, cost, adaptive
        # One `nonzero` for four gathers; see `_recombine` for the profile
        # that made this worth doing.
        keep = torch.nonzero(inside, as_tuple=True)[0]
        if recorder is not None:
            recorder.cap(keep)
        parent, arc, non_emitting = history[-1]
        history[-1] = (
            parent.index_select(0, keep),
            arc.index_select(0, keep),
            non_emitting,
        )
        return (
            active.index_select(0, keep),
            cost.index_select(0, keep),
            adaptive,
        )

    def _recombine(
        self, dst: torch.Tensor, cost: torch.Tensor, arc: torch.Tensor
    ) -> torch.Tensor:
        """
        One token per state, the cheapest.

        **This is where a lattice would be born**, and the only place:
        the arcs that lose here are the alternatives any rescoring pass
        would want, and they are discarded nowhere else. See the class
        docstring.

        Two scatters rather than one: the first finds each state's best
        cost, the second picks the smallest arc index among whatever tied,
        so which token survives does not depend on the order a reduction
        happened to visit them in. The scratch arrays are reset only at
        the states this frame touched.

        **It returns positions, not a mask, and that is a measured
        decision.** Every caller applies the answer to three or four
        tensors, and `tensor[mask]` runs `nonzero` over the mask afresh
        on each one -- so a mask returned here cost six `nonzero` calls
        where one does. Profiling the shipped search found `aten::nonzero`
        at **42.1% of the whole decode** at 12.5 calls a frame, more than
        any arithmetic in it. The arrays and their order are identical
        either way, so this moves no cost and no word.
        """
        self._best.scatter_reduce_(0, dst, cost, reduce="amin")
        is_best = torch.nonzero(cost == self._best.index_select(0, dst), as_tuple=True)[
            0
        ]
        best_dst = dst.index_select(0, is_best)
        best_arc = arc.index_select(0, is_best)
        self._arc.scatter_reduce_(0, best_dst, best_arc, reduce="amin")
        # The second comparison only over what won the first, since the
        # answer is a subset of it. `nonzero` returns ascending positions,
        # which `_close` relies on to split its frontier with a slice.
        chosen = is_best.index_select(
            0,
            torch.nonzero(
                self._arc.index_select(0, best_dst) == best_arc, as_tuple=True
            )[0],
        )
        self._best[dst] = _INF
        self._arc[dst] = _NO_ARC
        return chosen

    #: The cost of the path the last `decode` returned, or `None` when it
    #: returned nothing. Set by `decode`, so it belongs to the call rather
    #: than to the decoder, and reading it after a different call is
    #: meaningless.
    best_cost: Optional[float] = None

    def decode(self, log_probs: torch.Tensor) -> List[int]:
        """
        The word ids of the best path through one utterance.

        Arguments
        ---------
        log_probs: torch.Tensor
            `(frames, tokens)`, log-softmaxed.

        Returns
        -------
        List[int]
            Word ids in order, `<eps>` dropped.

        Raises
        ------
        ValueError
            If `log_probs` is not two dimensional, or has fewer tokens than
            the graph's input labels need -- which is the graph-and-model
            mismatch that cost the first real k2 decoding run, and is
            cheaper to name here than to diagnose from the search.
        """
        if log_probs.dim() != 2:
            raise ValueError(
                f"log_probs must be (frames, tokens), got " f"{tuple(log_probs.shape)}"
            )
        if log_probs.shape[1] < self.graph.num_tokens:
            raise ValueError(
                f"the graph has input labels up to "
                f"{self.graph.num_tokens - 1} but the acoustic model emits "
                f"{log_probs.shape[1]} tokens; the two were built from "
                f"different symbol tables"
            )
        g = self.graph
        active = torch.zeros(1, dtype=torch.int64)
        cost = torch.zeros(1, dtype=torch.float64)
        # One entry per generation: where each of its tokens came from in
        # the generation before, and on which arc. A frame is one emitting
        # generation and however many non-emitting ones it took to settle.
        history: List[Tuple[torch.Tensor, torch.Tensor, bool]] = []
        # None unless a lattice was asked for, so the one-best search
        # takes one `is None` test a generation and no allocation.
        recorder = (
            None if self.lattice_beam is None else _Recorder(g, self.lattice_beam)
        )
        self.lattice = None
        # The start state alone needs no cutoff, so the first frame's
        # candidates are pruned with the plain beam.
        adaptive = self.beam

        # **`InitDecoding` closes the initial token set, and this did not.**
        # Kaldi inserts the start state and then calls `ProcessNonemitting`
        # with `max()` before any frame, so a path leaving the start state
        # on an epsilon is available to the first frame. It was invisible
        # here for as long as the only non-emitting arcs were factoring's
        # own: those leave *invented* states, which nothing reaches except
        # through an emitting arc, so the start state never had one. A
        # graph OpenFST built does, and without this the whole first frame
        # loses every path that begins with an epsilon -- which the oracle
        # caught as a different word, not as a crash.
        #
        # The cutoff is infinite, as Kaldi's is and for Kaldi's reason:
        # before the first frame there is no best cost to be relative to,
        # so `closure_beam` has nothing to bound and is not applied.
        if g.num_non_emitting_arcs:
            active, cost = self._close(active, cost, float("inf"), history, recorder)

        for frame in range(log_probs.shape[0]):
            acoustic = -(log_probs[frame].double() * self.acoustic_scale)
            arc, token = _arcs_of(g.emit_row_splits, active)
            if arc.numel() == 0:
                break
            self.counters["emitting"] += int(arc.numel())
            candidate = (
                cost.index_select(0, token)
                + g.emit_cost.index_select(0, arc).double()
                + acoustic.index_select(0, g.emit_label.index_select(0, arc).long())
            )
            # Only the beam here. `max_active` belongs to the token list and
            # is applied below, which is where Kaldi applies it -- see
            # `_cap`.
            cutoff = float(candidate.min()) + adaptive
            # One `nonzero` for three gathers, and `index_select` rather
            # than `tensor[mask]`, which would run it again per tensor.
            alive = torch.nonzero(candidate <= cutoff, as_tuple=True)[0]
            if alive.numel() == 0:
                break
            arc = arc.index_select(0, alive)
            token = token.index_select(0, alive)
            candidate = candidate.index_select(0, alive)
            dst = g.emit_dst.index_select(0, arc).long()
            chosen = self._recombine(dst, candidate, arc)
            if recorder is not None:
                # The arc's own weight, computed rather than recovered as
                # `candidate - cost[token]`: that subtraction cancels two
                # large totals to get a small difference, and the lattice's
                # arc weights are what every later sum is built from.
                step = g.emit_cost.index_select(
                    0, arc
                ).double() + acoustic.index_select(
                    0, g.emit_label.index_select(0, arc).long()
                )
                recorder.add(dst, candidate, arc, token, step, chosen, False)
            active = dst.index_select(0, chosen)
            cost = candidate.index_select(0, chosen)
            # int32, because this is the only thing the search allocates in
            # proportion to the utterance: 1,500 frames by 7,000 tokens is
            # 91MiB at four bytes a field and twice that at eight.
            history.append(
                (
                    token.index_select(0, chosen).int(),
                    arc.index_select(0, chosen).int(),
                    False,
                )
            )
            self.counters["frames"] += 1
            # The closure gets the tighter of the two cutoffs. With
            # `closure_beam` unset this is exactly the emitting pass's,
            # which is what shipped.
            closure_cutoff = cutoff
            if self.closure_beam is not None:
                closure_cutoff = min(cutoff, float(cost.min()) + self.closure_beam)
            active, cost = self._close(active, cost, closure_cutoff, history, recorder)
            active, cost, adaptive = self._cap(active, cost, history, recorder)

        self.best_cost = None
        if not history:
            return []
        if recorder is not None:
            self.lattice = recorder.done(g.final_cost.index_select(0, active).double())
            self.counters["links"] += self.lattice.num_links
        # Kaldi prefers a token in a final state and falls back to the best
        # token anywhere when the search reached none, which an undertrained
        # model makes common rather than exotic.
        total = cost + g.final_cost[active].double()
        if not bool(torch.isfinite(total).any()):
            total = cost
        index = int(torch.argmin(total))
        # **The cost, because the word sequence is not the well-defined
        # answer and the cost is.** Two paths of equal cost may spell
        # different words -- 50,129 of mini-librispeech's entries share a
        # pronunciation with another word -- so an oracle test that
        # compares only words is comparing something the search is not
        # obliged to reproduce. CLAUDE.md records that as the first thing
        # the lexicon-tree tests got wrong; this is what lets a test
        # compare the thing that is defined.
        self.best_cost = float(total[index])

        words: List[int] = []
        for parent, arc, non_emitting in reversed(history):
            which = int(arc[index])
            if which >= 0:
                words.extend(reversed(g.words_of(which, non_emitting)))
            index = int(parent[index])
        words.reverse()
        return words

    def _close(
        self,
        active: torch.Tensor,
        cost: torch.Tensor,
        cutoff: float,
        history: List[Tuple[torch.Tensor, torch.Tensor, bool]],
        recorder: Optional["_Recorder"] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Kaldi's `ProcessNonemitting`, under the frame's own cutoff.

        The tokens already present compete with the new ones, because a
        non-emitting arc may reach a state the emitting pass reached more
        cheaply -- so each round recombines the union rather than appending.
        """
        g = self.graph
        if g.num_non_emitting_arcs == 0:
            return active, cost
        # A frontier, as `ProcessNonemitting` keeps a queue: after the first
        # round only a state whose cost *improved* can give anything new, so
        # re-expanding the whole token list repeats work that is guaranteed
        # to lose the recombination. It was doing exactly that -- 1,670
        # expansions for 1,092 frames, and the extra 578 found nothing,
        # because the states factoring introduces stay active and get
        # expanded again every frame.
        frontier, frontier_cost = active, cost
        # Where each frontier token sits in the token list, because the
        # history records parents as indices into that list. Carried rather
        # than looked up: `active` is `dst[chosen]` in arc order and so is
        # **not** sorted, and a `searchsorted` here gave wrong parents --
        # which the oracle caught and no hand-written graph did.
        frontier_index = torch.arange(active.numel(), dtype=torch.int64)
        for _round in range(self.max_epsilon_rounds):
            # The out-degrees first, since they are two gathers: most
            # second rounds end here, without paying for a `searchsorted`
            # over the whole non-emitting arc list.
            starts = g.eps_row_splits.index_select(0, frontier)
            counts = g.eps_row_splits.index_select(0, frontier + 1) - starts
            if int(counts.sum()) == 0:
                return active, cost
            # Only the prefix of each state's arcs that can be within the
            # cutoff, found by one `searchsorted` against the sorted
            # residuals. Expanding all of them and pruning afterwards was
            # what this did first, and at beam 32 that evaluated 162,533
            # arcs a frame to keep 24% of them.
            limits = torch.minimum(
                counts, _prefix_limits(g, frontier, cutoff - frontier_cost)
            )
            arc, token = _arcs_within(g.eps_row_splits, frontier, limits)
            if arc.numel() == 0:
                return active, cost
            self.counters["non_emitting"] += int(arc.numel())
            candidate = (
                frontier_cost.index_select(0, token)
                + g.eps_cost.index_select(0, arc).double()
            )
            # The prefix is a superset, because the key is quantised and
            # rounded outwards, so the exact comparison still decides.
            alive = torch.nonzero(candidate <= cutoff, as_tuple=True)[0]
            if alive.numel() == 0:
                return active, cost
            arc = arc.index_select(0, alive)
            token = token.index_select(0, alive)
            candidate = candidate.index_select(0, alive)
            self.counters["rounds"] += 1
            # The frontier's tokens are a subset of `active`, so a candidate
            # has to compete with the whole token list and not just with the
            # frontier -- a non-emitting arc may reach a state the emitting
            # pass already reached more cheaply.
            held = active.numel()
            dst = torch.cat([active, g.eps_dst.index_select(0, arc).long()])
            merged = torch.cat([cost, candidate])
            from_arc = torch.cat([torch.full((held,), -1, dtype=torch.int64), arc])
            parent = torch.cat(
                [
                    torch.arange(held, dtype=torch.int64),
                    frontier_index.index_select(0, token),
                ]
            )
            chosen = self._recombine(dst, merged, from_arc)
            if recorder is not None:
                # A token that stays put is a link of its own, weight
                # zero: the generations are layers and a path has to
                # cross every one of them, so there is no "no arc" for
                # the lattice to leave out.
                step = torch.cat(
                    [
                        torch.zeros(held, dtype=torch.float64),
                        g.eps_cost.index_select(0, arc).double(),
                    ]
                )
                recorder.add(dst, merged, from_arc, parent, step, chosen, True)
            # **`chosen` is ascending, so the frontier is a slice.** The
            # tokens that were already present occupy positions below
            # `held` and the new ones above it, so one `searchsorted`
            # splits the winners from the survivors -- where this cloned
            # the mask, zeroed its first `held` entries and summed it.
            split = int(torch.searchsorted(chosen, held))
            won = chosen[split:]
            if won.numel() == 0:
                return active, cost
            active = dst.index_select(0, chosen)
            cost = merged.index_select(0, chosen)
            history.append(
                (
                    parent.index_select(0, chosen).int(),
                    from_arc.index_select(0, chosen).int(),
                    True,
                )
            )
            # Only what improved can give anything in the round after.
            # Their positions in the token list just built are simply
            # where they sit in `chosen`, which is the `cumsum` over the
            # whole merged array that this used to compute.
            frontier = active[split:]
            frontier_cost = cost[split:]
            frontier_index = torch.arange(split, chosen.numel(), dtype=torch.int64)
        logging.warning(
            "the non-emitting closure did not settle in %d rounds; the graph "
            "has a chain of non-emitting arcs longer than this search expects",
            self.max_epsilon_rounds,
        )
        return active, cost


def decode_archive(
    graph: SearchGraph,
    utterances: Iterable[Tuple[str, torch.Tensor]],
    idx2word: Dict[int, str],
    acoustic_scale: float = 1.0,
    beam: float = DEFAULT_BEAM,
    closure_beam: Optional[float] = None,
    max_active: int = DEFAULT_MAX_ACTIVE,
    min_active: int = DEFAULT_MIN_ACTIVE,
    report_every: int = 100,
    lattice_beam: Optional[float] = None,
    nbest: int = 0,
) -> List[Tuple[str, List[str]]]:
    """
    Decode an archive of log probabilities, one utterance at a time.

    One at a time with no apology this time: the search is frame
    synchronous over one utterance's own active set, so batching buys
    nothing here -- which is the opposite of `intersect_dense_pruned`,
    where a batch was worth 2.65x because the work is tensor-shaped. What
    that gets back is the isolation batching cost: an utterance that fails
    names itself instead of taking seven others with it.

    Arguments
    ---------
    graph: SearchGraph
        The prepared decoding graph.
    utterances: Iterable[Tuple[str, torch.Tensor]]
        Utterance id and its `(frames, tokens)` log probabilities.
    idx2word: Dict[int, str]
        The word symbol table, inverted.
    acoustic_scale: float
        See `ViterbiDecoder`.
    beam: float
        See `ViterbiDecoder`.
    closure_beam: Optional[float]
        See `ViterbiDecoder`. None gives the closure the emitting pass's
        own cutoff, which is what shipped.
    max_active: int
        See `ViterbiDecoder`.
    min_active: int
        See `ViterbiDecoder`.
    report_every: int
        Log a line after this many utterances, so a long run can be told
        from a hung one. Zero turns it off.
    lattice_beam: Optional[float]
        See `ViterbiDecoder`. Required for `nbest`, and otherwise of no
        use here: nothing reads a lattice this function does not keep.
    nbest: int
        How many alternatives to keep per utterance. Zero -- the default
        -- keeps none and returns the search's own answer; anything else
        returns the **alternatives instead of the words**, as
        `(cost, words)` lists cheapest first, for a caller that means to
        choose between them.

        **The caller rather than this function, because of memory.** A
        rescoring pass has to read its model after the last utterance is
        decoded, since only then does it know which n-grams it will be
        asked about -- and doing that inside each shard would read the
        model eight times and hold eight slices of it, plus eight copies
        of the grammar the subtraction needs. Both fit once. The shards
        therefore hand their alternatives back and the parent decides.

    Returns
    -------
    List[Tuple[str, List[str]]]
        Utterance id and its words, in archive order -- which the recipe
        relies on, since it merges this against `ref.wrd.trn` by
        position. With `nbest` set, utterance id and its `(cost, words)`
        alternatives instead, in the same order.

    Raises
    ------
    ValueError
        If `nbest` is asked for without a `lattice_beam`: there would be
        no alternatives to return, and silently giving back the one-best
        would report a rescoring that did not happen.
    """
    if nbest and lattice_beam is None:
        raise ValueError(
            "nbest needs a lattice_beam, or there are no alternatives to "
            "choose between"
        )
    decoder = ViterbiDecoder(
        graph,
        beam=beam,
        max_active=max_active,
        min_active=min_active,
        acoustic_scale=acoustic_scale,
        closure_beam=closure_beam,
        lattice_beam=lattice_beam,
    )
    results: List[Tuple[str, List[str]]] = []
    alternatives: List[Tuple[str, List[Tuple[float, List[str]]]]] = []
    for uttid, scores in utterances:
        if scores.dim() != 2:
            raise ValueError(
                f"{uttid}: expected (frames, tokens), got {tuple(scores.shape)}"
            )
        ids = decoder.decode(scores)
        results.append((uttid, [idx2word[i] for i in ids if i in idx2word]))
        if nbest and decoder.lattice is not None:
            alternatives.append(
                (
                    uttid,
                    [
                        (cost, [idx2word[i] for i in words if i in idx2word])
                        for cost, words in decoder.lattice.prune(lattice_beam).nbest(
                            nbest
                        )
                    ],
                )
            )
        elif nbest:
            # No lattice means the search returned nothing for this
            # utterance, and an empty alternative list is the honest
            # record of that -- a caller choosing between alternatives
            # then has an empty list to recognise rather than a missing
            # utterance to wonder about.
            alternatives.append((uttid, []))
        if report_every and len(results) % report_every == 0:
            counters = decoder.counters
            logging.info(
                "decoded %d utterances (%.0f emitting and %.0f non-emitting "
                "candidate arcs a frame)",
                len(results),
                counters["emitting"] / max(counters["frames"], 1),
                counters["non_emitting"] / max(counters["frames"], 1),
            )
    return alternatives if nbest else results


def decode_shards(
    graph: SearchGraph,
    shards: Sequence[Callable[[], Iterable[Tuple[str, torch.Tensor]]]],
    idx2word: Dict[int, str],
    acoustic_scale: float = 1.0,
    beam: float = DEFAULT_BEAM,
    closure_beam: Optional[float] = None,
    max_active: int = DEFAULT_MAX_ACTIVE,
    min_active: int = DEFAULT_MIN_ACTIVE,
    lattice_beam: Optional[float] = None,
    nbest: int = 0,
) -> List[Tuple[str, List[str]]]:
    """
    Decode several shards of an archive at once, one process each.

    This is what `decode_faster.sh` gets from `run.pl JOB=1:8`, and without
    it a comparison of the two stages is a comparison of one core against
    four. Threads do not substitute: the tensors a frame touches are tens
    of thousands of elements, so four torch threads were measured at 1.44x
    against one, where four processes are 3.3x.

    **Processes by `fork`, and the reason is memory.** The search only ever
    reads the graph, so a forked child shares its 934MiB by
    copy-on-write and never copies it; the alternative -- each process
    building or loading its own -- is 934MiB each and does not fit a
    15.6GiB runner at four. `share_memory_()` would also work and is not
    used: it needs `/dev/shm`, which is 64MB inside Docker by default, and
    the nightly runs the recipe inside Docker. This is the same pattern
    torch's own `DataLoader` uses for its workers on POSIX.

    Each shard's results are written to a file of its own and concatenated
    in shard order, so a block-wise split restores the archive's order
    exactly -- which the recipe depends on. A shard that fails takes the
    whole call down with its exit status named, rather than leaving a
    short archive that would score as a run of deletions.

    Arguments
    ---------
    graph: SearchGraph
        The prepared decoding graph. Already built when this is called, so
        that the children inherit it rather than build it.
    shards: Sequence[Callable[[], Iterable[Tuple[str, torch.Tensor]]]]
        One callable per shard, each yielding that shard's utterances when
        called. Callables rather than iterables because the point is for
        the *child* to read the features: materialising 1,089 utterances of
        mini-librispeech in the parent is 1.6GB before any of it is
        decoded.
    idx2word: Dict[int, str]
        The word symbol table, inverted.
    acoustic_scale: float
        See `ViterbiDecoder`.
    beam: float
        See `ViterbiDecoder`.
    closure_beam: Optional[float]
        See `ViterbiDecoder`. None gives the closure the emitting pass's
        own cutoff, which is what shipped.
    max_active: int
        See `ViterbiDecoder`.
    min_active: int
        See `ViterbiDecoder`.
    lattice_beam: Optional[float]
        See `ViterbiDecoder`.
    nbest: int
        See `decode_archive`. Each shard returns its alternatives and
        they are concatenated like any other payload, so the parent --
        which is the only process that should read a large language
        model -- gets all of them.

    Returns
    -------
    List[Tuple[str, List[str]]]
        Every shard's results, concatenated in shard order.

    Raises
    ------
    RuntimeError
        If a shard fails, naming which -- on every platform, including the
        ones that cannot fork and decode the shards in this process. A
        short archive scores as a run of deletions and reads as a bad
        model, so this must never be allowed to pass for success.
    """
    search = dict(
        acoustic_scale=acoustic_scale,
        beam=beam,
        closure_beam=closure_beam,
        max_active=max_active,
        min_active=min_active,
        lattice_beam=lattice_beam,
        nbest=nbest,
    )
    if len(shards) == 1:
        return decode_archive(graph, shards[0](), idx2word, **search)
    if "fork" not in multiprocessing.get_all_start_methods():
        logging.warning(
            "this platform cannot fork, so %d shards will be decoded one "
            "after another in this process",
            len(shards),
        )
        results: List[Tuple[str, List[str]]] = []
        for index, shard in enumerate(shards):
            try:
                results.extend(
                    decode_archive(graph, shard(), idx2word, report_every=0, **search)
                )
            except Exception as failure:
                # Named the same way the forked path names it, so a failing
                # shard reads the same on every platform. Windows took this
                # branch and reported the shard's own exception instead,
                # which is a difference nobody would notice until they were
                # reading a Windows log to find out which shard broke.
                raise RuntimeError(
                    f"decoding failed in 1 of {len(shards)} shards: "
                    f"shard {index} raised {failure!r}"
                ) from failure
        return results

    context = multiprocessing.get_context("fork")
    directory = Path(tempfile.mkdtemp(prefix="bennevis-decode-"))
    # One torch thread in the parent *before* forking, for two reasons.
    # Oversubscription is the obvious one: four shards of four threads on
    # four cores spend the machine on contention, which is why `run.pl`
    # gives each Kaldi job one core. The other is that forking a process
    # with a live thread pool is what Python 3.12 warns about and what can
    # deadlock a child inside OpenMP -- with one thread there is no pool to
    # inherit. Restored afterwards, since the caller did not ask for this.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        workers = []
        for index, shard in enumerate(shards):
            output = directory / f"shard.{index}.pickle"
            process = context.Process(
                target=_decode_one_shard,
                args=(graph, shard, idx2word, search, output, index),
                daemon=False,
            )
            process.start()
            workers.append((process, output, index))
        results = []
        failures = []
        for process, output, index in workers:
            process.join()
            if process.exitcode != 0:
                failures.append(f"shard {index} exited with {process.exitcode}")
                continue
            if not output.is_file():
                failures.append(f"shard {index} wrote nothing")
                continue
            with output.open("rb") as handle:
                results.extend(pickle.load(handle))
        if failures:
            raise RuntimeError(
                "decoding failed in "
                + f"{len(failures)} of {len(shards)} shards: "
                + "; ".join(failures)
            )
        return results
    finally:
        torch.set_num_threads(threads)
        shutil.rmtree(directory, ignore_errors=True)


def _decode_one_shard(
    graph: SearchGraph,
    shard: Callable[[], Iterable[Tuple[str, torch.Tensor]]],
    idx2word: Dict[int, str],
    search: Dict[str, object],
    output: Path,
    index: int,
) -> None:
    """
    One shard, in a forked child, writing its results where told.

    One torch thread, because the parent's four would otherwise be
    multiplied by the number of shards and spend the machine on contention
    -- the same reason `run.pl` gives each Kaldi job a single core.
    """
    torch.set_num_threads(1)
    results = decode_archive(
        graph,
        shard(),
        idx2word,
        report_every=0,
        **search,
    )
    with output.open("wb") as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info("shard %d decoded %d utterances", index, len(results))
