"""
`fstdeterminizestar` in Python: determinisation with epsilon removal.

Why this exists
---------------
This is the one stage of Kaldi's graph chain the Python pipeline skips,
and it is the whole of the remaining decoding gap. `compose_lg` composes
and cleans; Kaldi composes, then runs `fstdeterminizestar --use-log=true`,
then `fstminimizeencoded`. The result is **43,263,880 arcs against
12,878,151**, and the decoder's cost is proportional to arcs -- 23.8
nanoseconds an arc, measured -- so we evaluate some 46 times as many arcs
a frame as `decode-faster` does.

`k2.determinize` is not a substitute and that was measured rather than
assumed: in Kaldi's own order, epsilon-free with the disambiguation
symbols retained, it *grows* the graph by a ratio that grows with the
vocabulary -- 1.30x at 2,000 words, 2.15x at 8,000, 2.97x at 32,000. The
two reasons are both in the name of Kaldi's version. The **star** is
epsilon removal folded into the subset construction, which k2 has no
equivalent for; and `--use-log=true` determinises in the **log semiring**,
so paths sharing an input string are log-added rather than minimised,
which is what makes the result stochastic.

What this is read from
----------------------
`src/fstext/determinize-star-inl.h`, not from memory. Four things in it
decide the answer and none is guessable from the shell:

**The epsilon closure is a generic shortest-distance, not a Dijkstra.**
Each element carries an *unprocessed* weight and only that increment is
propagated, with the state re-queued when the total moves by more than
`delta`. A Dijkstra that settled each state once would be wrong in the log
semiring, where a state's weight is the sum over *all* epsilon paths to it
rather than the cheapest.

**A subset holds one element per state, and two routes to one state must
carry the same output string.** If they do not, the same input string maps
to two outputs, the transducer is not functional, and Kaldi stops with
"FST was not functional -> not determinizable". That is the error this
raises too. The disambiguation symbols exist to make `L_disambig o G`
functional, which is why `compose_lg` must *not* have stripped them before
this runs.

**Normalisation divides out the common weight and the common output
prefix**, and the arc into the subset carries both. The common weight is
`Plus` over the subset -- the minimum in the tropical semiring and the
log-sum in the log one -- so this is where `--use-log=true` has its whole
effect. Residuals are non-negative either way, since `Plus` is never
dearer than the cheapest member.

**The hash key is the subset *before* its epsilon closure.** Closure
happens when a subset is popped, not when it is created, so two subsets
that close to the same set are still two states. Keying on the closed
subset would be a different algorithm and is not what Kaldi does.

Where this deliberately differs from Kaldi
------------------------------------------
Kaldi's `Output` writes a multi-label output string as a **chain of states
joined by input epsilons**, because an OpenFST arc carries one output
label. That is why its determinised graphs have input epsilons at all, and
why `fstrmepslocal` runs afterwards. k2's `aux_labels` may be **ragged**,
so a string rides the arc it belongs to and no state is invented: the
result is input-epsilon-free by construction. Our decoder already handles
a ragged `aux_labels`, because `remove_epsilon` produces one.

That is a real difference in the product rather than a tidying: a
determinised graph from here needs no `epsilon` passed to
`SearchGraph.from_fsa`, so the non-emitting closure -- which label
factoring had made 23.8 million arcs, and which is the measured cost of
*not* determinising -- is gone rather than replaced.

What this cannot yet do
-----------------------
**Run on the real graph.** This is the algorithm, verified against an
exhaustive enumeration on small transducers in both semirings; it is not
yet the implementation that will determinise a 6.1-million-arc `LG`. Two
things stand in the way and both are known rather than suspected.

`_read_fsa` calls `.tolist()` on every arc, and this file's own history
says what that costs: a list of Python ints is some 160 bytes an arc, so
6.1 million arcs is around a gigabyte before the construction starts --
the same overhead that made the graph probe need `array.array`s and that
turned out to be a 20x speed cost as well as a memory one. And the
subset construction is a Python loop over dictionaries, where Kaldi's is
C++ over vectors with an interned hash.

So the order is: get it right, then measure it on a real sub-vocabulary,
then decide what has to be rewritten. The sub-vocabulary route already
exists -- the real 3-gram and lexicon reproduce the production graph on a
developer machine, and the 1.30x/2.15x/2.97x figures for `k2.determinize`
were taken at 2,000, 8,000 and 32,000 words that way -- so the next
measurement is this against those same three, on arcs and on time.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

#: The semiring's One, as a cost. A cost is `-log p`, so One is 0.
ONE = 0.0

#: The semiring's Zero, as a cost.
ZERO = float("inf")

#: Kaldi's `kDelta`, the weight resolution OpenFST works to. Used here
#: only where Kaldi uses it: deciding whether an epsilon closure's weight
#: has moved enough to re-queue a state.
DELTA = 1.0 / 1024.0


def plus_tropical(a: float, b: float) -> float:
    """`Plus` in the tropical semiring: the cheaper of two costs."""
    return a if a < b else b


def plus_log(a: float, b: float) -> float:
    """
    `Plus` in the log semiring: the cost of either, which is a sum of
    probabilities.

    `-log(exp(-a) + exp(-b))`, written so neither exponential overflows:
    with `m` the smaller cost and `d` their gap, that is
    `m - log1p(exp(-d))`.
    """
    if a == ZERO:
        return b
    if b == ZERO:
        return a
    if a < b:
        return a - math.log1p(math.exp(a - b))
    return b - math.log1p(math.exp(b - a))


class StringRepository:
    """
    Output label sequences interned as integers.

    Kaldi's `StringRepository`, and for its reason: a subset's elements
    are compared and hashed constantly, and comparing interned integers
    costs nothing where comparing tuples costs their length. The empty
    sequence is always id 0.
    """

    def __init__(self) -> None:
        self._sequences: List[Tuple[int, ...]] = [()]
        self._ids: Dict[Tuple[int, ...], int] = {(): 0}

    def __len__(self) -> int:
        return len(self._sequences)

    def intern(self, sequence: Sequence[int]) -> int:
        """The id of a sequence, allocating one if it is new."""
        key = tuple(sequence)
        found = self._ids.get(key)
        if found is None:
            found = len(self._sequences)
            self._sequences.append(key)
            self._ids[key] = found
        return found

    def sequence(self, string_id: int) -> Tuple[int, ...]:
        """The sequence an id stands for."""
        return self._sequences[string_id]

    def successor(self, string_id: int, labels: Sequence[int]) -> int:
        """
        The id of a sequence with `labels` appended.

        An output epsilon appends nothing, which is why a graph whose
        arcs mostly emit no word costs this almost nothing.
        """
        if not labels:
            return string_id
        return self.intern(self._sequences[string_id] + tuple(labels))

    def remove_prefix(self, string_id: int, length: int) -> int:
        """The id of a sequence with its first `length` labels dropped."""
        if length == 0:
            return string_id
        return self.intern(self._sequences[string_id][length:])


class NotFunctionalError(ValueError):
    """
    The transducer maps one input string to two different outputs.

    Kaldi stops here too -- "FST was not functional -> not
    determinizable" -- and the usual cause is the disambiguation symbols
    having been stripped before determinisation rather than after. They
    are what make `L_disambig o G` functional.
    """


class DeterminizationLimit(RuntimeError):
    """The subset construction passed the state or arc limit it was given."""


class _Input:
    """
    The input transducer, in the shape the subset construction wants.

    Arcs split into the epsilon-input ones and the rest, because the
    closure walks only the first and `ProcessTransitions` only the second,
    and each is walked once per subset that reaches the state.
    """

    __slots__ = ("epsilon_arcs", "labelled_arcs", "final_cost", "num_states")

    def __init__(
        self,
        num_states: int,
        epsilon_arcs: List[List[Tuple[int, Tuple[int, ...], float]]],
        labelled_arcs: List[List[Tuple[int, int, Tuple[int, ...], float]]],
        final_cost: List[float],
    ) -> None:
        self.num_states = num_states
        self.epsilon_arcs = epsilon_arcs
        self.labelled_arcs = labelled_arcs
        self.final_cost = final_cost


def _read_fsa(fsa, epsilon: int) -> _Input:
    """
    Pull a k2 FSA apart into per-state arc lists.

    k2 writes a final state as an arc labelled -1 into one super-final
    state where OpenFST writes a final weight, so those arcs become
    `final_cost` and leave the arc lists -- the same conversion
    `SearchGraph.from_fsa` makes, and for the same reason: every other
    stage here treats an arc as something that consumes or emits.

    Arguments
    ---------
    fsa: k2.Fsa
        The transducer. `aux_labels` may be a plain tensor or a
        `k2.RaggedTensor`; both occur, depending on whether composition
        has put several output labels on an arc.
    epsilon: int
        The input label meaning *no input symbol*. **Not assumed to be
        0**, because on a k2 topology's input side label 0 is `<blk>`: a
        probe that hardcoded 0 would skip blanks on one graph and
        epsilons on another while looking identical, which is a mistake
        this project has already made once.

    Returns
    -------
    _Input
        Per-state epsilon arcs, labelled arcs and final costs.
    """
    import k2

    arcs = fsa.arcs.values()
    num_states = int(fsa.shape[0])
    src = arcs[:, 0].tolist()
    dst = arcs[:, 1].tolist()
    label = arcs[:, 2].tolist()
    cost = (-fsa.scores.detach()).double().tolist()

    aux = fsa.aux_labels
    if isinstance(aux, k2.RaggedTensor):
        splits = aux.shape.row_splits(1).tolist()
        values = aux.values.tolist()

        def output_of(index: int) -> Tuple[int, ...]:
            return tuple(x for x in values[splits[index] : splits[index + 1]] if x > 0)

    else:
        flat = aux.detach().tolist()

        def output_of(index: int) -> Tuple[int, ...]:
            one = flat[index]
            return (one,) if one > 0 else ()

    epsilon_arcs: List[List[Tuple[int, Tuple[int, ...], float]]] = [
        [] for _ in range(num_states)
    ]
    labelled_arcs: List[List[Tuple[int, int, Tuple[int, ...], float]]] = [
        [] for _ in range(num_states)
    ]
    final_cost = [ZERO] * num_states

    for index in range(len(src)):
        this_label = label[index]
        if this_label == -1:
            # k2's finality. The super-final state it points at has no
            # arcs of its own and is not a state of the result.
            final_cost[src[index]] = cost[index]
            continue
        if this_label == epsilon:
            epsilon_arcs[src[index]].append((dst[index], output_of(index), cost[index]))
        else:
            labelled_arcs[src[index]].append(
                (this_label, dst[index], output_of(index), cost[index])
            )
    return _Input(num_states, epsilon_arcs, labelled_arcs, final_cost)


def _epsilon_closure(
    graph: _Input,
    subset: Sequence[Tuple[int, int, float]],
    strings: StringRepository,
    plus: Callable[[float, float], float],
    delta: float,
    max_expansions: int,
) -> List[Tuple[int, int, float]]:
    """
    Follow input epsilons, accumulating weight and output strings.

    **A generic shortest-distance, not a Dijkstra**, which is the detail
    that makes the log semiring work. Each state holds a settled weight
    and an *unprocessed* increment; only the increment is propagated, and
    a state is re-queued when adding its increment moves the total by
    more than `delta`. In the log semiring a state's weight is the sum
    over every epsilon path to it, so a search that settled each state
    once -- correct in the tropical semiring -- would under-count.

    Raises
    ------
    NotFunctionalError
        If two epsilon paths reach one state carrying different output
        strings. Every element of a subset was reached by the *same*
        input string, so that means one input string with two outputs.
    DeterminizationLimit
        If the relaxation runs longer than `max_expansions`, which an
        epsilon cycle that keeps improving its own weight would do.
    """
    settled: Dict[int, float] = {}
    pending: Dict[int, float] = {}
    string_of: Dict[int, int] = {}
    queue: deque = deque()
    queued: Dict[int, bool] = {}

    def offer(state: int, string_id: int, weight: float) -> None:
        known = string_of.get(state)
        if known is None:
            string_of[state] = string_id
            settled[state] = ZERO
            pending[state] = weight
            queued[state] = True
            queue.append(state)
            return
        if known != string_id:
            raise NotFunctionalError(
                "two routes reach state "
                f"{state} with different output strings, "
                f"{strings.sequence(known)} and {strings.sequence(string_id)}; "
                "the transducer maps one input string to two outputs, so it "
                "is not determinisable -- if this is L o G, check that the "
                "disambiguation symbols have not been stripped yet"
            )
        pending[state] = plus(pending[state], weight)
        if not queued.get(state, False):
            total = plus(settled[state], pending[state])
            if abs(total - settled[state]) > delta:
                queued[state] = True
                queue.append(state)

    for state, string_id, weight in subset:
        offer(state, string_id, weight)

    expansions = 0
    while queue:
        state = queue.popleft()
        queued[state] = False
        increment = pending[state]
        settled[state] = plus(settled[state], increment)
        pending[state] = ZERO
        if increment == ZERO:
            continue
        expansions += 1
        if expansions > max_expansions:
            raise DeterminizationLimit(
                f"the epsilon closure expanded more than {max_expansions} "
                "times; the graph has an epsilon cycle whose weight keeps "
                "improving, which this cannot close"
            )
        here = string_of[state]
        for destination, output, arc_cost in graph.epsilon_arcs[state]:
            offer(destination, strings.successor(here, output), increment + arc_cost)

    closed = []
    for state in sorted(string_of):
        total = settled[state]
        if pending[state] != ZERO:
            total = plus(total, pending[state])
        closed.append((state, string_of[state], total))
    return closed


def _normalise(
    subset: List[Tuple[int, int, float]],
    strings: StringRepository,
    plus: Callable[[float, float], float],
) -> Tuple[float, int, Tuple[Tuple[int, int, float], ...]]:
    """
    Divide out what every element of a subset has in common.

    The common weight is `Plus` over the subset -- the minimum in the
    tropical semiring, the log-sum in the log one -- and the common output
    string is the longest prefix they share. Both go on the arc *into*
    this subset, which is what makes the result a function of the input
    string rather than of the path taken to it, and the whole effect of
    `--use-log=true` is which `Plus` this is.

    Returns
    -------
    Tuple[float, int, Tuple[Tuple[int, int, float], ...]]
        The common weight, the common string's id, and the normalised
        subset -- sorted by state, which is what makes it a hash key.
    """
    total = ZERO
    for _state, _string_id, weight in subset:
        total = plus(total, weight)

    prefix: Optional[Tuple[int, ...]] = None
    for _state, string_id, _weight in subset:
        sequence = strings.sequence(string_id)
        if prefix is None:
            prefix = sequence
        else:
            limit = min(len(prefix), len(sequence))
            cut = limit
            for position in range(limit):
                if prefix[position] != sequence[position]:
                    cut = position
                    break
            prefix = prefix[:cut]
        if not prefix:
            break
    prefix = prefix or ()

    length = len(prefix)
    normalised = tuple(
        sorted(
            (state, strings.remove_prefix(string_id, length), weight - total)
            for state, string_id, weight in subset
        )
    )
    return total, strings.intern(prefix), normalised


def determinize_star(
    fsa,
    *,
    use_log: bool = True,
    epsilon: int = 0,
    delta: float = DELTA,
    max_states: int = 10_000_000,
    max_expansions: int = 1_000_000,
):
    """
    `fstdeterminizestar` over a k2 transducer.

    Arguments
    ---------
    fsa: k2.Fsa
        The transducer to determinise, with `aux_labels` carrying the
        output side. For the graph chain this is `L_disambig o G` **with
        the disambiguation symbols still on it**, because they are what
        make it functional; stripping them first makes this raise
        `NotFunctionalError`, which is the same thing Kaldi does and the
        reason `prepare_graph.sh` strips them afterwards.
    use_log: bool
        Determinise in the log semiring, which is `--use-log=true` and
        the default here because it is what `prepare_graph.sh` passes.
        Paths sharing an input string are then log-added rather than
        minimised, so the result is stochastic in the log sense. With
        `False` the arithmetic is tropical and one-best decoding sees the
        same answers, since a minimum of minima is a minimum -- but a
        lattice does not, which is the difference `compose_lg`'s
        docstring records from the other side.
    epsilon: int
        The input label meaning *no input symbol*. 0 for a phone-level
        graph, as `phones.txt` numbers it; **not** 0 for a k2 topology's
        input side, where 0 is `<blk>`.
    delta: float
        The weight resolution the epsilon closure re-queues on, which is
        Kaldi's `kDelta` and is used in the same one place.
    max_states: int
        Refuse rather than fill the machine. Kaldi's own limit, with its
        own default.
    max_expansions: int
        How far one epsilon closure may relax before it is called a
        cycle.

    Returns
    -------
    k2.Fsa
        Input-deterministic and input-epsilon-free, arc-sorted, with a
        ragged `aux_labels` carrying each arc's output string.

    Raises
    ------
    NotFunctionalError
        If one input string maps to two output strings.
    DeterminizationLimit
        If the construction passes `max_states`, or a closure passes
        `max_expansions`.
    """
    import k2
    import torch

    plus = plus_log if use_log else plus_tropical
    graph = _read_fsa(fsa, epsilon)
    strings = StringRepository()

    if graph.num_states == 0:
        return fsa

    # Kaldi's start subset: the start state alone, with One and the empty
    # string, neither closed nor normalised. **The hash key is the subset
    # before its closure**, because closure happens when a subset is
    # popped; keying on the closed subset would merge states Kaldi keeps
    # apart and is a different algorithm.
    start = ((0, 0, ONE),)
    state_of: Dict[Tuple[Tuple[int, int, float], ...], int] = {start: 0}
    pending: deque = deque([(start, 0)])
    # Per output state: the labelled arcs, and its final weight and string.
    out_arcs: List[List[Tuple[int, int, int, float]]] = [[]]
    out_final: List[Tuple[float, int]] = [(ZERO, 0)]

    def state_for(subset: Tuple[Tuple[int, int, float], ...]) -> int:
        found = state_of.get(subset)
        if found is not None:
            return found
        found = len(out_arcs)
        if found >= max_states:
            raise DeterminizationLimit(
                f"determinisation passed {max_states} states; the input may "
                "not be determinisable, or it may simply be too large for "
                "this limit"
            )
        state_of[subset] = found
        out_arcs.append([])
        out_final.append((ZERO, 0))
        pending.append((subset, found))
        return found

    while pending:
        subset, state = pending.popleft()
        closed = _epsilon_closure(graph, subset, strings, plus, delta, max_expansions)

        # ProcessFinal. The final weight carries a string too, and the
        # strings of every final element must agree for the same reason
        # the closure's must.
        final_weight = ZERO
        final_string = 0
        seen_final = False
        for member, string_id, weight in closed:
            this = graph.final_cost[member]
            if this == ZERO:
                continue
            if not seen_final:
                final_string = string_id
                final_weight = weight + this
                seen_final = True
            else:
                if string_id != final_string:
                    raise NotFunctionalError(
                        "two states of one subset are final with different "
                        f"output strings, {strings.sequence(final_string)} and "
                        f"{strings.sequence(string_id)}; the transducer is not "
                        "determinisable"
                    )
                final_weight = plus(final_weight, weight + this)
        if seen_final:
            out_final[state] = (final_weight, final_string)

        # ProcessTransitions: group the non-epsilon arcs out of the whole
        # subset by input label, one arc of the result per label.
        by_label: Dict[int, List[Tuple[int, int, float]]] = {}
        for member, string_id, weight in closed:
            for label, destination, output, arc_cost in graph.labelled_arcs[member]:
                by_label.setdefault(label, []).append(
                    (
                        destination,
                        strings.successor(string_id, output),
                        weight + arc_cost,
                    )
                )

        for label in sorted(by_label):
            # One element per destination state, weights combined.
            merged: Dict[int, Tuple[int, float]] = {}
            for destination, string_id, weight in by_label[label]:
                held = merged.get(destination)
                if held is None:
                    merged[destination] = (string_id, weight)
                    continue
                if held[0] != string_id:
                    raise NotFunctionalError(
                        f"input label {label} reaches state {destination} with "
                        f"two different output strings, "
                        f"{strings.sequence(held[0])} and "
                        f"{strings.sequence(string_id)}; the transducer is not "
                        "determinisable"
                    )
                merged[destination] = (held[0], plus(held[1], weight))
            elements = [
                (destination, string_id, weight)
                for destination, (string_id, weight) in merged.items()
            ]
            weight, common, normalised = _normalise(elements, strings, plus)
            out_arcs[state].append((label, state_for(normalised), common, weight))

    logging.info(
        "determinize_star: %d states in, %d out; %d distinct output strings",
        graph.num_states,
        len(out_arcs),
        len(strings),
    )
    return _build_fsa(out_arcs, out_final, strings, k2, torch)


def _build_fsa(
    out_arcs: List[List[Tuple[int, int, int, float]]],
    out_final: List[Tuple[float, int]],
    strings: StringRepository,
    k2,
    torch,
):
    """
    The result as a k2 FSA, with a ragged `aux_labels`.

    **This is where we deliberately differ from Kaldi.** Its `Output`
    writes an output string of several labels as a chain of states joined
    by input epsilons, because an OpenFST arc carries one output label --
    which is why its determinised graphs have input epsilons at all and
    why `fstrmepslocal` follows. A k2 `aux_labels` may be ragged, so the
    string rides its own arc and no state is invented: the result is
    input-epsilon-free, and the decoder's non-emitting closure has
    nothing to do.

    The final weight's string rides the arc labelled -1, which is k2's
    finality and whose `aux_labels` row the decoder already reads.
    """
    num_states = len(out_arcs)
    super_final = num_states
    rows: List[Tuple[int, ...]] = []
    src: List[int] = []
    dst: List[int] = []
    label: List[int] = []
    cost: List[float] = []

    for state in range(num_states):
        for arc_label, destination, string_id, weight in out_arcs[state]:
            src.append(state)
            dst.append(destination)
            label.append(arc_label)
            cost.append(weight)
            rows.append(strings.sequence(string_id))
        final_weight, final_string = out_final[state]
        if final_weight != ZERO:
            src.append(state)
            dst.append(super_final)
            label.append(-1)
            cost.append(final_weight)
            rows.append(strings.sequence(final_string))

    # Whole columns rather than one arc at a time, which on
    # mini-librispeech's 12.7 million arcs took twice as long as the
    # determinisation itself. No sort is needed: the arcs are already
    # grouped by state, and `arc_sort` below orders each state's labels.
    arcs = torch.stack(
        [
            torch.tensor(src, dtype=torch.int32),
            torch.tensor(dst, dtype=torch.int32),
            torch.tensor(label, dtype=torch.int32),
            (-torch.tensor(cost, dtype=torch.float32)).view(torch.int32),
        ],
        dim=1,
    )
    values = [word for row in rows for word in row]
    splits = [0, *itertools.accumulate(len(row) for row in rows)]

    aux = k2.RaggedTensor(
        k2.ragged.create_ragged_shape2(
            row_splits=torch.tensor(splits, dtype=torch.int32)
        ),
        torch.tensor(values, dtype=torch.int32),
    )
    return k2.arc_sort(k2.Fsa(arcs, aux_labels=aux))
