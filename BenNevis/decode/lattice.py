"""
The alternatives `ViterbiDecoder` would otherwise discard.

`BenNevis/decode/viterbi.py` is Kaldi's `FasterDecoder`: **one-best by
construction**, keeping one token per state and dropping the losing arcs
in `_recombine` and nowhere else. Anything that rescores -- a larger
n-gram, an RNNLM, MBR -- needs exactly those arcs, so this module is the
record of them and the arithmetic over it.

What it is **not** is a second search. The forward pass is untouched:
recording a link cannot change which token wins, so a decode with the
lattice on returns the same words at the same cost as one without, and
that is asserted rather than argued -- see
`tests/decode/test_lattice.py::TestTheForwardSearchIsUnchanged`.

## Why a layered DAG rather than an FST straight away

The search already holds the shape a lattice wants. A frame is one
emitting generation and however many non-emitting rounds it took to
settle, and every generation is a *layer*: its tokens index into the
layer before by `parent`. So the lattice is a layered DAG whose nodes are
`(generation, token)` pairs, and the layering is a topological order for
free -- which is what makes the forward and backward passes here two
`scatter_reduce_` calls per layer rather than a graph traversal.

`to_fsa` exists for the independent check rather than for the
arithmetic: a k2 `Fsa` built from the same links lets `k2.shortest_path`
answer the one-best question by a route that shares no code with this
file, which is the standard CLAUDE.md asks of a probe.

## Not wired into a recipe yet, and what it is for

`run/decode_k2.py` does not pass `lattice_beam` and no stage asks for
one, so nothing in the pipeline builds a lattice today and no recorded
WER can move. That is deliberate rather than unfinished: the measurement
this exists for is **language-model rescoring**, and the arithmetic says
why it is worth the machinery. Kaldi's own chain figures on this corpus
go 10.64% with `tgsmall` to **7.17%** with `tglarge` -- a third of its
errors, from the grammar alone -- while our decode is composed against
`tgmed`, because the unpruned 759MB 3-gram exceeds a 16GiB runner for
`fstdeterminizestar` and for `compose_lg` alike.

**Rescoring a short list of alternatives needs no such graph.**
`BenNevis.lm.arpa` already scores a word sequence under an ARPA model
directly, and this file's `nbest` produces the sequences to score, so the
large model is read rather than composed. That is the next step and it is
why `nbest` returns distinct *word sequences* rather than paths.

## Two properties that are load-bearing

**Every token has at least one incoming link.** The recorder keeps the
links within `lattice_beam` of the generation's best *and* the winning
link of every surviving token, unioned. Without that second half a token
whose own best candidate sits outside the lattice beam would be a node
with no way in, and the one-best path could then be missing from a
lattice that looks healthy. It costs one link per token.

**The weights are max-based, not sum-based.** `compose_lg` skips
determinisation, so where Kaldi's `fstdeterminizestar --use-log=true`
log-adds the paths sharing an input string, our graph keeps the cheapest.
One-best picks the same path either way, which is why that trade was
acceptable; a lattice does **not**, so a rescoring lane built on this
compares against Kaldi's lattices rather than reproducing them.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

#: What an unreachable node or an impossible completion costs. Finite, so
#: that `scatter_reduce_` has something to minimise against and a
#: comparison against a beam cannot produce a NaN.
_INF = float("inf")


@dataclass
class LinkSet:
    """
    One generation's arcs, as parallel arrays.

    Attributes
    ----------
    to: torch.Tensor
        Which token of **this** generation the arc enters.
    parent: torch.Tensor
        Which token of the generation before it leaves.
    arc: torch.Tensor
        The index into the graph's emitting or non-emitting arc list,
        or -1 for the link a token takes to stay where it is through a
        non-emitting round -- which carries no word and costs nothing.
    cost: torch.Tensor
        What the arc adds: the graph's arc cost plus the scaled acoustic
        cost for an emitting arc, the graph's alone for the rest.
    non_emitting: bool
        Which arc list `arc` indexes, as `SearchGraph.words_of` needs.
    """

    to: torch.Tensor
    parent: torch.Tensor
    arc: torch.Tensor
    cost: torch.Tensor
    non_emitting: bool

    def __len__(self) -> int:
        return int(self.to.numel())

    def select(self, keep: torch.Tensor) -> "LinkSet":
        return LinkSet(
            to=self.to.index_select(0, keep),
            parent=self.parent.index_select(0, keep),
            arc=self.arc.index_select(0, keep),
            cost=self.cost.index_select(0, keep),
            non_emitting=self.non_emitting,
        )


@dataclass
class Lattice:
    """
    One utterance's lattice.

    Attributes
    ----------
    graph: Any
        The `SearchGraph` the arcs index. Typed loosely because this
        module is imported by `viterbi`, which defines it.
    links: List[LinkSet]
        One per generation, in order. `links[0].parent` indexes the start
        layer, which holds the single start token.
    sizes: List[int]
        How many tokens each generation kept, so a `to` or a `parent`
        can be checked against the layer it indexes.
    costs: List[torch.Tensor]
        The search's own forward cost per token, per generation. Kept
        because it is the exact Viterbi forward cost and so the exact
        heuristic a best-first enumeration wants, and because
        reproducing it from the links alone is the cheapest check that
        the links are complete.
    final: torch.Tensor
        The graph's final cost per token of the last generation, which is
        `inf` where the search ended off a final state.
    """

    graph: Any
    links: List[LinkSet]
    sizes: List[int]
    costs: List[torch.Tensor]
    final: torch.Tensor

    @property
    def num_links(self) -> int:
        return sum(len(link) for link in self.links)

    @property
    def num_nodes(self) -> int:
        """Including the start layer's one token and no super-final."""
        return 1 + sum(self.sizes)

    def check(self) -> None:
        """
        The invariants a wrong back-pointer breaks.

        Cheap enough to call from a test over every draw, and the thing
        it catches -- a `parent` indexing the wrong layer -- is the
        defect `_close` already records having had: `active` is not
        sorted, so a `searchsorted` for a token's position gave plausible
        parents and wrong words.
        """
        previous = 1
        for generation, (link, size) in enumerate(zip(self.links, self.sizes)):
            if len(link):
                assert int(link.to.max()) < size, generation
                assert int(link.parent.max()) < previous, generation
                assert int(link.to.min()) >= 0, generation
                assert int(link.parent.min()) >= 0, generation
            assert self.costs[generation].numel() == size, generation
            previous = size
        assert self.final.numel() == (self.sizes[-1] if self.sizes else 0)

    def forward_costs(self) -> List[torch.Tensor]:
        """
        The cheapest cost to reach each node, over the links alone.

        This duplicates what the search already computed, deliberately:
        comparing it against `costs` is what says the links are the
        search's own -- a lattice missing the winning link into some
        token would still enumerate paths, and they would be the wrong
        paths.
        """
        reached = [torch.zeros(1, dtype=torch.float64)]
        for link, size in zip(self.links, self.sizes):
            layer = torch.full((size,), _INF, dtype=torch.float64)
            if len(link):
                candidate = reached[-1].index_select(0, link.parent.long()) + (
                    link.cost.double()
                )
                layer.scatter_reduce_(0, link.to.long(), candidate, reduce="amin")
            reached.append(layer)
        return reached[1:]

    def final_costs(self) -> torch.Tensor:
        """
        The last generation's final costs, with `decode`'s fallback.

        Where no token sits on a final state -- which an undertrained
        model makes common rather than exotic -- the search keeps its
        best token anyway rather than returning nothing, so every token
        is final at no cost here.

        **One place decides this because four needed to agree**, and the
        first version of this module had them disagree: `backward_costs`
        used the raw finals while `nbest` applied the fallback, so an
        utterance that reached no final state had an infinite heuristic
        over a finite graph and the enumeration returned nothing where
        `decode` returned a path.
        """
        final = self.final.double()
        if bool(torch.isfinite(final).any()):
            return final
        return torch.zeros_like(final)

    def backward_costs(self) -> List[torch.Tensor]:
        """
        The cheapest completion from each node, the final cost included.

        An exact heuristic, which is what makes the enumeration in
        `nbest` explore only nodes that lie on some optimal completion.
        """
        if not self.sizes:
            return []
        completion: List[Optional[torch.Tensor]] = [None] * len(self.sizes)
        completion[-1] = self.final_costs().clone()
        for generation in range(len(self.links) - 1, 0, -1):
            link = self.links[generation]
            layer = torch.full((self.sizes[generation - 1],), _INF, dtype=torch.float64)
            if len(link):
                ahead = completion[generation]
                assert ahead is not None
                candidate = link.cost.double() + ahead.index_select(0, link.to.long())
                layer.scatter_reduce_(0, link.parent.long(), candidate, reduce="amin")
            completion[generation - 1] = layer
        return [layer for layer in completion if layer is not None]

    def total_cost(self) -> Optional[float]:
        """
        The best complete path's cost, or None when there is no path.

        It takes the fallback `decode` takes: where no token sits on a
        final state -- which an undertrained model makes common rather
        than exotic -- the final cost is dropped rather than the
        utterance.
        """
        if not self.sizes:
            return None
        total = self.forward_costs()[-1] + self.final_costs()
        if not bool(torch.isfinite(total).any()):
            return None
        return float(total.min())

    def prune(self, beam: float) -> "Lattice":
        """
        Drop every link no path within `beam` of the best can use.

        Exact, because both halves of a link's best total are exact: the
        forward cost of its parent is the search's own Viterbi cost and
        the completion from its destination is the backward pass above.
        A link is on no path within the beam exactly when
        `forward + cost + backward` exceeds the best total by more than
        it.

        **This is where a lattice gets small enough to determinise.** The
        forward recording keeps what was within the beam of each
        *generation's* best, which says nothing about whether a path
        through it can finish; a dead end is pruned here and nowhere
        else.
        """
        if beam <= 0:
            raise ValueError(f"beam must be positive, got {beam}")
        best = self.total_cost()
        if best is None:
            return Lattice(self.graph, [], [], [], self.final)
        forward = [torch.zeros(1, dtype=torch.float64)] + self.forward_costs()
        backward = self.backward_costs()
        ceiling = best + beam
        links = []
        for generation, link in enumerate(self.links):
            if not len(link):
                links.append(link)
                continue
            total = (
                forward[generation].index_select(0, link.parent.long())
                + link.cost.double()
                + backward[generation].index_select(0, link.to.long())
            )
            keep = torch.nonzero(total <= ceiling, as_tuple=True)[0]
            links.append(link.select(keep))
        return Lattice(self.graph, links, self.sizes, self.costs, self.final)

    def _by_parent(self) -> List[Tuple[List[int], List[int]]]:
        """
        Each generation's links grouped by the token they leave.

        Row splits over the *previous* layer, so expanding a node is a
        slice rather than a search -- the same compressed-sparse-row
        shape the graph itself is held in.

        **Returned as Python lists, deliberately.** The enumeration
        reads one link at a time, and `tensor[i]` builds a tensor to
        answer with: microseconds against the tens of nanoseconds a list
        index costs. This project has recorded that cost twice from the
        other direction -- the graph probe's `tolist()` turned out to be
        a 20x *speed* fix as well as a memory one, and "a cost
        attributed to an algorithm was in the marshalling around it" --
        so the conversion is paid once per generation rather than once
        per pop.
        """
        grouped = []
        previous = 1
        for index, link in enumerate(self.links):
            if len(link):
                order = torch.argsort(link.parent.long(), stable=True).tolist()
                counts = torch.bincount(link.parent.long(), minlength=previous)
                splits = [0] + torch.cumsum(counts, 0).tolist()
            else:
                order = []
                splits = [0] * (previous + 1)
            grouped.append((order, splits))
            previous = self.sizes[index]
        return grouped

    def nbest(
        self, count: int, max_pops: int = 2_000_000
    ) -> List[Tuple[float, List[int]]]:
        """
        The cheapest distinct word sequences, cheapest first.

        A best-first enumeration over the layered DAG with the backward
        costs as an **exact** heuristic, so the first complete path
        popped is the one-best and the k-th distinct word sequence is the
        k-th cheapest. Distinct *sequences* rather than distinct paths is
        the whole point: under a CTC topology a word sequence is spelled
        by astronomically many token paths -- blanks anywhere, labels
        repeated -- so an enumeration of paths would return `count`
        spellings of one sentence. Keeping the cheapest cost per sequence
        is what Kaldi gets from `lattice-determinize`, taken here by
        de-duplicating as the paths come out.

        That makes the pop count the thing to watch rather than `count`,
        which is why `max_pops` exists and why the result may be shorter
        than asked for. A caller that needs a guarantee should prune
        first: on a pruned lattice the alternatives are the ones a
        rescoring pass can actually use.

        Arguments
        ---------
        count: int
            How many distinct word sequences to return at most.
        max_pops: int
            A ceiling on the work, after which what has been found is
            returned. An enumeration over a long utterance's lattice is
            the one part of this module whose cost is not bounded by the
            arrays it was built from.

        Returns
        -------
        List[Tuple[float, List[int]]]
            `(cost, words)` ascending by cost, each word sequence once.
        """
        import heapq
        import math

        if count < 1:
            raise ValueError(f"count must be at least one, got {count}")
        if not self.sizes:
            return []
        backward = [layer.tolist() for layer in self.backward_costs()]
        grouped = self._by_parent()
        # The link arrays, once, for the reason `_by_parent` gives.
        flat = [
            (
                link.to.tolist(),
                link.arc.tolist(),
                link.cost.tolist(),
                link.non_emitting,
            )
            for link in self.links
        ]
        # `words_of` indexes the graph's own tensors, so it is that cost
        # again -- and an arc recurs across pops and across utterances,
        # which makes it worth remembering.
        spelling: Dict[Tuple[int, bool], Tuple[int, ...]] = {}

        def words_of(arc: int, non_emitting: bool) -> Tuple[int, ...]:
            key = (arc, non_emitting)
            found = spelling.get(key)
            if found is None:
                found = tuple(self.graph.words_of(arc, non_emitting))
                spelling[key] = found
            return found

        last = len(self.sizes) - 1
        final = self.final_costs().tolist()
        # Each entry is (priority, serial, generation, token, cost, trail),
        # where `trail` is a cons list of word lists -- a tuple rather
        # than a list so that sharing a prefix costs nothing, which
        # matters when a layer count runs into the thousands. The serial
        # keeps the heap total-ordered without ever comparing a trail.
        serial = 0
        start = min(backward[0]) if backward and backward[0] else 0.0
        queue: List[Tuple[float, int, int, int, float, Any]] = []
        # The start layer holds one token and generation 0's links leave
        # it, so the search begins at the single node before any layer.
        heapq.heappush(queue, (start, serial, -1, 0, 0.0, None))
        found: List[Tuple[float, List[int]]] = []
        seen = set()
        pops = 0
        while queue and len(found) < count and pops < max_pops:
            priority, _, generation, token, cost, trail = heapq.heappop(queue)
            pops += 1
            # **An infinite priority means every path left is impossible**,
            # and because the heuristic is exact there is no cheaper one
            # behind it. The case is ordinary rather than defensive: a
            # token off a final state has an infinite completion, and an
            # undertrained model leaves plenty of those -- `decode` drops
            # the final cost only when *no* token is on a final state, and
            # then `final` is zeros here and nothing is infinite.
            if not math.isfinite(priority):
                break
            if generation == last:
                total = cost + final[token]
                words: List[int] = []
                node = trail
                while node is not None:
                    words.extend(reversed(node[0]))
                    node = node[1]
                words.reverse()
                key = tuple(words)
                if key not in seen:
                    seen.add(key)
                    found.append((total, words))
                continue
            nxt = generation + 1
            order, splits = grouped[nxt]
            if not order:
                continue
            to_of, arc_of, cost_of, non_emitting = flat[nxt]
            ahead = backward[nxt]
            for position in order[splits[token] : splits[token + 1]]:
                to = to_of[position]
                step = cost + cost_of[position]
                which = arc_of[position]
                emitted = words_of(which, non_emitting) if which >= 0 else ()
                serial += 1
                heapq.heappush(
                    queue,
                    (
                        step + ahead[to],
                        serial,
                        nxt,
                        to,
                        step,
                        (emitted, trail) if emitted else trail,
                    ),
                )
        return found

    def to_fsa(self):
        """
        The same links as a k2 `Fsa`, for a check that shares no code.

        Node `(generation, token)` becomes one state, numbered by layer
        so that k2's requirement of a non-decreasing source state is met
        by the layering rather than by a sort over the whole arc list.
        The start layer's single token is state 0 and one super-final
        state is appended, which is where the graph's final costs go.

        Scores are negated costs, because k2 maximises.
        """
        import k2

        if not self.sizes:
            raise ValueError("an empty lattice has no FSA")
        offsets = [0]
        for size in self.sizes:
            offsets.append(offsets[-1] + size)
        # offsets[0] is the start layer's state 0; layer g starts at
        # 1 + offsets[g].
        super_final = 1 + offsets[-1]
        src: List[int] = []
        dst: List[int] = []
        labels: List[int] = []
        scores: List[float] = []
        words: List[List[int]] = []
        for generation, link in enumerate(self.links):
            base = 1 + offsets[generation]
            previous = 0 if generation == 0 else 1 + offsets[generation - 1]
            for position in range(len(link)):
                which = int(link.arc[position])
                src.append(previous + int(link.parent[position]))
                dst.append(base + int(link.to[position]))
                if which < 0:
                    labels.append(0)
                elif link.non_emitting:
                    labels.append(0)
                else:
                    labels.append(int(self.graph.emit_label[which]))
                scores.append(-float(link.cost[position]))
                words.append(
                    self.graph.words_of(which, link.non_emitting) if which >= 0 else []
                )
        # The **last layer's** offset, not the end of the numbering:
        # `offsets` has one entry more than there are layers, and its
        # last is where the super-final state goes.
        base = 1 + offsets[-2]
        final = self.final_costs()
        for token in range(self.sizes[-1]):
            weight = float(final[token])
            if weight == _INF:
                continue
            src.append(base + token)
            dst.append(super_final)
            labels.append(-1)
            scores.append(-weight)
            words.append([])
        order = sorted(range(len(src)), key=lambda i: (src[i], dst[i]))
        arcs = torch.tensor(
            [[src[i], dst[i], labels[i], 0] for i in order], dtype=torch.int32
        ).reshape(-1, 4)
        score = torch.tensor([scores[i] for i in order], dtype=torch.float32)
        arcs[:, 3] = score.view(torch.int32)
        fsa = k2.Fsa(arcs)
        ragged = [words[i] for i in order]
        splits = torch.zeros(len(ragged) + 1, dtype=torch.int32)
        for i, entry in enumerate(ragged):
            splits[i + 1] = splits[i] + len(entry)
        values = torch.tensor(
            [word for entry in ragged for word in entry], dtype=torch.int32
        )
        fsa.aux_labels = k2.RaggedTensor(
            k2.ragged.create_ragged_shape2(row_splits=splits), values
        )
        return fsa
