"""
Tests for minimising the decoding graph.

`fstminimizeencoded` is the step Kaldi's first graph pipeline ends in and
ours has never had, and the cost of not having it is measured: like for
like, our `LG` is 1.36x Kaldi's and our `TLG` 3.36x. Nothing about
correctness rests on it, so everything here is about **not** breaking a
graph while making it smaller.

The standard is an **oracle**, as it is for the token-passing decoder:
`BenNevis.decode.graph.LabelProbe` is an exact Dijkstra over
(state, position) pairs, so on a graph small enough to probe exhaustively
the least weight of every label sequence is known, and a minimisation is
correct exactly when every one of those weights is unchanged. That is a
stronger claim than "the arc count went down", and it is the claim a
decoder needs.

Two of these tests exist because the merge has to **happen**: a
`minimise` that returned its input unchanged would pass every
equivalence test there is. And one exists because a partition short of
its fixed point is coarser than the truth, which is the one way this
code can silently produce a graph that accepts more than it should.

Tier 2: k2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import random
from typing import List, Optional

import pytest

k2 = pytest.importorskip("k2")
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.k2

from BenNevis.decode.graph import LabelProbe  # noqa: E402
from BenNevis.decode.minimise import minimise  # noqa: E402

#: The input alphabet the random graphs draw from. Small, so that a
#: random label sequence has a real chance of being accepted -- a
#: comparison over sequences the graph rejects compares nothing, which is
#: the defect the LG gate shipped with when it reported
#: `compared LG on 0 sequences`.
ALPHABET = (1, 2, 3)


def arc(source, destination, label, word, cost):
    """
    One line of k2's text format, from a **cost**.

    `k2.Fsa.from_str` reads the last column as a *score*, and a score is
    the negative of a cost -- `LabelProbe` searches on `-scores`. So a
    fixture written with positive numbers builds a graph whose every arc
    costs *less* than nothing, which no pipeline built from `-log`
    probabilities can produce, and on which a Dijkstra does not
    terminate: the first version of this file hung on 8 of 20 seeds, in
    every case one with an epsilon cycle it could go round for free.
    Writing the sign once, here, is what stops that being rediscovered.

    Arguments
    ---------
    source: int
        The source state.
    destination: int
        The destination state.
    label: int
        The input label, or -1 for the arc into the super-final state.
    word: Optional[int]
        The output label, or None for an acceptor.
    cost: float
        What the arc costs, non-negative.

    Returns
    -------
    str
        The line, with the score negated.
    """
    assert cost >= 0.0, "a graph from -log probabilities has no negative costs"
    fields = [source, destination, label]
    if word is not None:
        fields.append(word)
    return " ".join(str(field) for field in fields) + f" {-cost}"


def random_graph(
    seed: int, states: int = 8, epsilons: bool = False, clones: float = 0.4
) -> k2.Fsa:
    """
    A random connected graph with non-negative costs.

    Non-negative because the probe is a Dijkstra: going round a cycle can
    then only make a path dearer, which is what bounds the search. Every
    graph built from `-log` probabilities has the property.

    **Some states are clones of earlier ones**, because a purely random
    graph almost never has two states that behave alike -- 40 seeds of
    the first version merged nothing at all, so every one of them passed
    the equivalence check without exercising a single merge. A clone has
    the same arcs to the same destinations at the same costs, so it is
    bisimilar to its original by construction and `minimise` must merge
    the two.

    Arguments
    ---------
    seed: int
        The seed, so a failure is reproducible.
    states: int
        How many states before minimisation.
    epsilons: bool
        Whether to include input epsilons, which consume no position and
        so are the case a probe can get wrong.
    clones: float
        The chance that a state copies an earlier state's arcs.

    Returns
    -------
    k2.Fsa
        The graph, arc-sorted, with `aux_labels`.
    """
    for attempt in range(16):
        fsa = _draw(seed * 16 + attempt, states, epsilons, clones)
        if fsa.num_arcs:
            return fsa
    raise AssertionError(f"seed {seed} drew no connected graph in 16 attempts")


def _draw(seed: int, states: int, epsilons: bool, clones: float) -> k2.Fsa:
    """
    One attempt at a random graph, which may come back **empty**.

    A clone has no backbone arc of its own -- it copies an earlier
    state's -- so cloning can break the chain that makes the final state
    reachable, and `connect` then returns a graph with no arcs at all. An
    empty graph passes every equivalence check here vacuously, so
    `random_graph` redraws instead of handing one to a test.

    Arguments
    ---------
    seed: int
        The seed for this attempt.
    states: int
        How many states before minimisation.
    epsilons: bool
        Whether to include input epsilons.
    clones: float
        The chance that a state copies an earlier state's arcs.

    Returns
    -------
    k2.Fsa
        The graph, possibly empty.
    """
    rng = random.Random(seed)
    final = states
    drawn = {}
    for state in range(states):
        earlier = [other for other in drawn if drawn[other]]
        # Never the last state, which is the one guaranteed to carry the
        # arc into the super-final state: cloning it left seed 25 with
        # no final arc anywhere, so nothing was co-reachable and
        # `connect` returned an **empty** graph -- which every
        # equivalence check here passes vacuously.
        if earlier and state < states - 1 and rng.random() < clones:
            drawn[state] = [
                (destination, label, word, cost)
                for destination, label, word, cost in drawn[rng.choice(earlier)]
            ]
            continue
        # A backbone arc, so that the graph is not emptied by `connect`:
        # without one, several seeds produced a graph with **no path to
        # the final state at all**, which `connect` reduces to nothing
        # and which the probe then cannot even be built for. An empty
        # graph passes an equivalence test vacuously, so this is a
        # fixture that had to be made to hold something.
        arcs = []
        if state + 1 < states:
            arcs.append((state + 1, rng.choice(ALPHABET), rng.randrange(1, 5), 0.5))
        for _ in range(rng.randint(1, 3)):
            label = rng.choice(ALPHABET + ((0,) if epsilons else ()))
            # Forward arcs mostly, with the occasional back arc so that
            # cycles are covered.
            destination = (
                rng.randrange(states)
                if rng.random() < 0.25
                else rng.randrange(state, states)
            )
            arcs.append(
                (
                    destination,
                    label,
                    rng.randrange(1, 5) if label else 0,
                    round(rng.uniform(0.0, 2.0), 3),
                )
            )
        if rng.random() < 0.5 or state == states - 1:
            arcs.append((final, -1, -1, round(rng.uniform(0.0, 1.0), 3)))
        drawn[state] = arcs
    lines = [arc(state, *fields) for state in range(states) for fields in drawn[state]]
    lines.append(f"{final}")
    fsa = k2.Fsa.from_str("\n".join(lines) + "\n", acceptor=False)
    return k2.arc_sort(k2.connect(fsa))


def sequences(length: int = 4) -> List[List[int]]:
    """
    Every label sequence up to `length`, so the check is exhaustive.

    Returns
    -------
    List[List[int]]
        The sequences, shortest first.
    """
    out = [[]]
    frontier = [[]]
    for _ in range(length):
        frontier = [prefix + [label] for prefix in frontier for label in ALPHABET]
        out.extend(frontier)
    return out


def weights(graph: k2.Fsa, epsilon: int = 0) -> List[Optional[float]]:
    """
    The least weight of every sequence, as the oracle sees it.

    Arguments
    ---------
    graph: k2.Fsa
        The graph to probe.
    epsilon: int
        The label that consumes no position.

    Returns
    -------
    List[Optional[float]]
        One weight per sequence from `sequences`, None where rejected.
    """
    probe = LabelProbe(graph, epsilon=epsilon)
    return [probe.weight(sequence) for sequence in sequences()]


def same(before: List[Optional[float]], after: List[Optional[float]]) -> bool:
    """
    Whether two weight vectors agree, None for None.

    Returns
    -------
    bool
        True when every pair is both-None or equal to 1e-6.
    """
    if len(before) != len(after):
        return False
    for first, second in zip(before, after):
        if (first is None) != (second is None):
            return False
        if first is not None and abs(first - second) > 1e-6:
            return False
    return True


class TestItPreservesEveryWeight:
    """The oracle: a smaller graph that answers differently is a bug."""

    @pytest.mark.parametrize("seed", range(40))
    def test_random_graphs(self, seed):
        graph = random_graph(seed)
        before = weights(graph)
        assert any(
            weight is not None for weight in before
        ), f"seed {seed} accepts nothing, so it compares nothing"
        after = weights(minimise(graph))
        assert same(before, after), f"seed {seed}"

    @pytest.mark.parametrize("seed", range(20))
    def test_random_graphs_with_epsilons(self, seed):
        """
        Input epsilons are the case the probe itself can get wrong, and
        `LG` has them -- `fstrmepslocal` removes only what it can remove
        without growing the graph.
        """
        graph = random_graph(seed, epsilons=True)
        before = weights(graph)
        if not any(weight is not None for weight in before):
            pytest.skip(f"seed {seed} accepts nothing")
        after = weights(minimise(graph))
        assert same(before, after), f"seed {seed}"

    @pytest.mark.parametrize("seed", range(20))
    def test_it_never_grows_the_graph(self, seed):
        graph = random_graph(seed)
        smaller = minimise(graph)
        assert smaller.shape[0] <= graph.shape[0]
        assert smaller.num_arcs <= graph.num_arcs

    @pytest.mark.parametrize("seed", range(10))
    def test_a_further_pass_changes_nothing(self, seed):
        """
        The fixed point is a fixed point. This is also the check that the
        multiset signature's incompleteness is cleaned up by `passes`
        rather than left.
        """
        once = minimise(random_graph(seed))
        twice = minimise(once)
        assert (twice.shape[0], twice.num_arcs) == (once.shape[0], once.num_arcs)


class TestItActuallyMerges:
    """
    A `minimise` that returned its input would pass every test above.

    The graphs here are written out rather than drawn, so their weights
    are **scores** and a cost of 0.25 appears as `-0.25` -- the sign
    `arc` exists to hide.
    """

    def test_identical_suffixes_become_one(self):
        """
        Two states with the same arcs to the same places are one state,
        and the two parallel arcs that reach them become one arc.
        """
        graph = k2.arc_sort(
            k2.Fsa.from_str(
                "0 1 5 0.0\n0 2 5 0.0\n1 3 7 -0.25\n2 3 7 -0.25\n3 4 -1 0.0\n4\n",
                acceptor=True,
            )
        )
        smaller = minimise(graph)
        assert (graph.shape[0], graph.num_arcs) == (5, 5)
        assert (smaller.shape[0], smaller.num_arcs) == (4, 3)
        probe = LabelProbe(smaller)
        assert probe.weight([5, 7]) == pytest.approx(0.25)
        assert probe.weight([5]) is None

    def test_different_weights_do_not_merge(self):
        """
        The weight is part of what makes two arcs interchangeable, so
        suffixes that cost differently must stay apart -- this is the
        mutation that would make the merge wrong rather than absent.
        """
        graph = k2.arc_sort(
            k2.Fsa.from_str(
                "0 1 5 0.0\n0 2 5 -1.0\n1 3 7 -0.25\n2 3 7 -0.75\n3 4 -1 0.0\n4\n",
                acceptor=True,
            )
        )
        smaller = minimise(graph)
        assert smaller.shape[0] == 5, "states that cost differently are not alike"
        probe = LabelProbe(smaller)
        assert probe.weight([5, 7]) == pytest.approx(0.25)

    def test_different_output_labels_do_not_merge(self):
        """
        Two arcs that read the same phone and emit different words are
        not interchangeable -- a transducer whose outputs were merged
        would decode to the wrong words at the right weight, which the
        weight oracle above cannot see.
        """
        graph = k2.arc_sort(
            k2.Fsa.from_str(
                "0 1 5 11 0.0\n0 2 5 22 0.0\n1 3 7 0 0.0\n2 3 7 0 0.0\n"
                "3 4 -1 -1 0.0\n4\n",
                acceptor=False,
            )
        )
        smaller = minimise(graph)
        words = set(smaller.aux_labels.tolist())
        assert {11, 22} <= words, f"an output label was lost: {sorted(words)}"


class TestTheFinalStateStaysAlone:
    """
    k2's final state is the one state with no outgoing arcs, and merging
    anything into it would make an accepting state out of one that is
    not.

    **Removing the initial split that separates it changes nothing**, and
    that mutation is deliberately recorded as surviving rather than
    hidden: a state with no arcs has an empty signature, so the first
    round separates it whatever the initial partition was. The explicit
    split stays because it states the intent at the one place a reader
    looks for it, and this test pins the property that makes it
    redundant -- so a future signature that stopped distinguishing an
    empty arc set would fail here rather than silently merge the final
    state into its predecessors.
    """

    @pytest.mark.parametrize("seed", range(12))
    def test_it_is_the_last_state_and_has_no_arcs(self, seed):
        smaller = minimise(random_graph(seed))
        sources = set(smaller.arcs.values()[:, 0].tolist())
        assert smaller.shape[0] - 1 not in sources, "the final state gained arcs"
        assert smaller.shape[0] - 1 in set(
            smaller.arcs.values()[:, 1].tolist()
        ), "nothing accepts any more"


class TestTheQuantisationIsOptional:
    """
    Kaldi merges more than this does, and the reason is its rounding.
    """

    @staticmethod
    def pair(gap: float) -> k2.Fsa:
        return k2.arc_sort(
            k2.Fsa.from_str(
                f"0 1 5 0.0\n0 2 5 0.0\n1 3 7 -0.25\n2 3 7 {-(0.25 + gap)}\n"
                "3 4 -1 0.0\n4\n",
                acceptor=True,
            )
        )

    def test_full_precision_keeps_them_apart(self):
        """
        A gap below `kDelta` is a real difference here and none to
        `fstminimizeencoded`, which is why our graph can only ever be
        larger than Kaldi's at equal structure.
        """
        assert minimise(self.pair(1e-4)).shape[0] == 5

    def test_quantising_merges_them(self):
        """
        With Kaldi's grid the two arcs are the same arc. The weight that
        survives is one of the two, which is what rounding to 1/1024
        means: a graph up to `kDelta / 2` different from the exact one.
        """
        smaller = minimise(self.pair(1e-4), quantise=1.0 / 1024)
        assert smaller.shape[0] == 4
        assert LabelProbe(smaller).weight([5, 7]) == pytest.approx(0.25, abs=1e-3)


class TestItRefusesWhatItCannotDo:
    """The two ways to ask for a graph that would not be equivalent."""

    def test_an_fsa_vec_is_refused(self):
        """
        An `FsaVec`'s arcs are three levels deep and its states are
        numbered per FSA, so the refinement would merge states across
        two unrelated graphs.
        """
        graph = random_graph(0)
        with pytest.raises(ValueError, match="one FSA"):
            minimise(k2.create_fsa_vec([graph, graph]))

    def test_a_partition_short_of_its_fixed_point_is_refused(self):
        """
        `max_rounds` exists to measure how the rounds pay off. Merging on
        a partition that is still splitting would merge states that are
        not equivalent -- a graph that accepts more than it should, which
        is the one silent failure this code has.
        """
        with pytest.raises(ValueError, match="had not settled"):
            minimise(random_graph(3, states=12), max_rounds=1)
