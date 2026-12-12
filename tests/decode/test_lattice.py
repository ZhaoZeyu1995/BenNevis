"""
The lattice the one-best search would otherwise throw away.

Three standards, and they are deliberately different in kind.

**The forward search must be untouched.** Recording an arc cannot change
which token wins a state, so a decode with `lattice_beam` set must return
the same words at the same cost -- to the bit -- as one without. That is
the property that makes this change unable to move the WER ledger, and it
is asserted over random graphs rather than argued.

**The lattice must agree with the search about itself.** Its forward
costs, recomputed from the links alone, must equal the costs the search
recorded; its best complete path must be the search's. A lattice missing
the winning link into some token would still enumerate paths, and they
would be the wrong paths -- which is why `forward_costs` exists at all.

**And the enumeration must be exhaustive.** `k2.intersect_dense` is
exact, so on a graph small enough to enumerate every path of the
intersection by hand, the cheapest distinct word sequences are known.
That oracle shares no code with the module under test, which is the
standard CLAUDE.md asks for and the one the decoder's own 293-graph
oracle already follows.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

k2 = pytest.importorskip("k2")
torch = pytest.importorskip("torch")

from BenNevis.decode.decoder import words_from_best_path  # noqa: E402
from BenNevis.decode.lattice import Lattice  # noqa: E402
from BenNevis.decode.viterbi import SearchGraph, ViterbiDecoder  # noqa: E402

pytestmark = pytest.mark.k2

#: Wide enough that nothing is pruned, so a test about the lattice is not
#: secretly a test about the beam.
UNPRUNED = dict(beam=1e9, max_active=10**9, min_active=0)

#: Four arcs out of state 0 sharing an input label, four words, four
#: weights: the shape factoring exists for, and four alternatives a
#: rescoring pass would want.
PARALLEL = (
    "0 1 1 1 0.5\n" "0 2 1 2 0.25\n" "0 3 1 3 1.5\n" "0 4 1 4 0.75\n" "1\n2\n3\n4\n"
)

#: Two routes to one state, so the lattice has a node with two ways in
#: and the cheaper one is not the only one recorded.
TWO_ROUTES = "0 1 1 1 0.0\n1 2 2 0 0.0\n0 3 1 2 0.3\n3 2 2 0 0.0\n2\n"

#: A self-loop and a weighted final state, so paths differ in length as
#: well as in words.
LOOPING = "0 0 1 0 0.2\n0 1 2 1 0.1\n1 1 1 0 0.3\n1 2 2 2 0.4\n2 0.5\n"

#: Three arcs into **one** state, so two of them lose their state and are
#: there to be dropped. `PARALLEL` cannot show the lattice beam working:
#: its four arcs each enter a different state, so each wins its own and
#: the union of winners keeps all four at any beam -- which is correct and
#: is what the first version of the beam test asserted against.
SAME_STATE = "0 1 1 1 0.0\n0 1 1 2 0.6\n0 1 1 3 2.0\n1\n"

#: A chain whose only final state is further along than the frames
#: reach, so the search ends with **no** token on a final state. That is
#: the common case for an undertrained model rather than an exotic one,
#: and `decode` keeps its best token anyway.
NO_FINAL = "0 1 1 1 0.0\n1 2 2 2 0.0\n2 3 1 3 0.0\n3\n"


def graph_from(text):
    return k2.arc_sort(k2.Fsa.from_openfst(text, acceptor=False))


def peaked(tokens, num_tokens=5):
    logits = torch.full((len(tokens), num_tokens), -20.0)
    for frame, token in enumerate(tokens):
        logits[frame, token] = 0.0
    return logits.log_softmax(-1)


def decoded(text, log_probs, threshold=8, **search):
    """A decoder that has run, so its lattice and counters are live."""
    graph = SearchGraph.from_fsa(graph_from(text), factor_threshold=threshold)
    options = dict(UNPRUNED)
    options.update(search)
    decoder = ViterbiDecoder(graph, **options)
    words = decoder.decode(log_probs)
    return decoder, words


def all_paths(lattice, limit=200000):
    """
    Every complete path of a k2 lattice, as `(cost, words)`.

    The oracle for `Lattice.nbest`, and it reads k2's own intersection
    rather than anything of ours: `k2.intersect_dense` is exhaustive, so
    enumerating its paths answers the n-best question exactly on any
    graph small enough to do it.

    Returns None when the path count runs past `limit`, so a draw that
    would take minutes is skipped rather than silently truncated -- a
    truncated oracle would be an oracle that agrees with a wrong answer.
    """
    arcs = lattice.arcs.values()
    src = arcs[:, 0].tolist()
    dst = arcs[:, 1].tolist()
    labels = arcs[:, 2].tolist()
    score = lattice.scores.tolist()
    # **An intersection with no arcs has no paths, and saying so is the
    # fix for an oracle that agreed with itself.** Without this, `final`
    # came out 0, the start state was the final state, and the enumeration
    # returned one empty path at cost zero -- so a draw where k2 finds no
    # complete path looked like a draw where the answer is "say nothing",
    # and the real decode's fallback was compared against it. The decoder's
    # own oracle in `test_viterbi.py` skips those draws for the same
    # reason, and this is that skip arriving one level up.
    if not src:
        return []
    aux = lattice.aux_labels
    if isinstance(aux, k2.RaggedTensor):
        splits = aux.shape.row_splits(1).tolist()
        values = aux.values.tolist()
        words_of = [
            [w for w in values[splits[i] : splits[i + 1]] if w > 0]
            for i in range(len(src))
        ]
    else:
        labels = aux.tolist()
        words_of = [[w] if w > 0 else [] for w in labels]
    outgoing = {}
    for index, state in enumerate(src):
        outgoing.setdefault(state, []).append(index)
    # The super-final state, found by the arcs that enter it rather than
    # by assuming the numbering: k2 labels a final arc -1.
    finals = {dst[index] for index, label in enumerate(labels) if label == -1}
    final = max(finals) if finals else max(dst)
    found = []
    stack = [(0, 0.0, ())]
    while stack:
        state, cost, words = stack.pop()
        if state == final:
            found.append((cost, list(words)))
            if len(found) > limit:
                return None
            continue
        for index in outgoing.get(state, ()):
            stack.append(
                (dst[index], cost - score[index], words + tuple(words_of[index]))
            )
    return found


def oracle_nbest(text, log_probs):
    """The cheapest cost per distinct word sequence, cheapest first."""
    fsa = graph_from(text)
    frames = log_probs.shape[0]
    segments = torch.tensor([[0, 0, frames]], dtype=torch.int32)
    dense = k2.DenseFsaVec(log_probs.unsqueeze(0), segments)
    lattice = k2.intersect_dense(fsa, dense, output_beam=1e9)
    paths = all_paths(lattice)
    if paths is None:
        return None
    best = {}
    for cost, words in paths:
        key = tuple(words)
        if key not in best or cost < best[key]:
            best[key] = cost
    return sorted((cost, list(key)) for key, cost in best.items())


class TestItIsOffByDefault:
    def test_no_beam_means_no_lattice(self):
        decoder, words = decoded(PARALLEL, peaked([1]))
        assert words == [2]
        assert decoder.lattice is None
        assert decoder.counters["links"] == 0

    @pytest.mark.parametrize("value", [0, -1.0])
    def test_a_non_positive_beam_is_refused(self, value):
        graph = SearchGraph.from_fsa(graph_from(PARALLEL))
        with pytest.raises(ValueError, match="lattice_beam"):
            ViterbiDecoder(graph, lattice_beam=value)

    def test_a_beam_means_a_lattice(self):
        decoder, _ = decoded(PARALLEL, peaked([1]), lattice_beam=1e9)
        assert decoder.lattice is not None
        assert decoder.counters["links"] == decoder.lattice.num_links


class TestTheForwardSearchIsUnchanged:
    """
    **The gate that makes this change unable to move a WER.**

    The recorder is handed the arrays the search has already computed and
    returns nothing to it, so the words and the cost must be identical --
    and the cost to the bit, not to a tolerance, because there is no
    arithmetic in the difference between these two runs.
    """

    @staticmethod
    def random_graph(generator):
        states = int(torch.randint(3, 12, (), generator=generator))
        tokens = int(torch.randint(2, 6, (), generator=generator))
        lines = []
        for state in range(states - 1):
            for _ in range(int(torch.randint(1, 5, (), generator=generator))):
                destination = int(torch.randint(0, states - 1, (), generator=generator))
                label = int(torch.randint(0, tokens, (), generator=generator))
                weight = round(float(torch.rand((), generator=generator)) * 3, 3)
                lines.append(f"{state} {destination} {label} {label + 1} {weight}")
            if int(torch.randint(0, 3, (), generator=generator)) == 0:
                weight = round(float(torch.rand((), generator=generator)) * 2, 3)
                lines.append(f"{state} {weight}")
        return "\n".join(lines) + "\n", tokens

    @pytest.mark.parametrize("threshold", [2, 10**9])
    @pytest.mark.parametrize("lattice_beam", [0.5, 4.0, 1e9])
    def test_the_words_and_the_cost_are_identical(self, threshold, lattice_beam):
        generator = torch.Generator().manual_seed(20261212)
        compared = 0
        for _trial in range(40):
            text, tokens = self.random_graph(generator)
            frames = int(torch.randint(1, 7, (), generator=generator))
            try:
                graph_from(text)
            except (RuntimeError, ValueError):
                continue
            log_probs = torch.randn(frames, tokens, generator=generator).log_softmax(-1)
            plain, without = decoded(text, log_probs, threshold=threshold)
            recorded, with_lattice = decoded(
                text, log_probs, threshold=threshold, lattice_beam=lattice_beam
            )
            compared += 1
            assert with_lattice == without, text
            # Bit-identical, not approximately: nothing in the recorder
            # feeds back into the search, so a difference of any size
            # would mean it does.
            assert recorded.best_cost == plain.best_cost, text
            assert recorded.counters["emitting"] == plain.counters["emitting"]
            assert recorded.counters["non_emitting"] == plain.counters["non_emitting"]
        assert compared > 20, f"only {compared} graphs were comparable"


class TestTheLatticeAgreesWithTheSearch:
    @pytest.mark.parametrize("text,tokens", [(PARALLEL, [1]), (TWO_ROUTES, [1, 2])])
    @pytest.mark.parametrize("threshold", [2, 10**9])
    def test_its_forward_costs_are_the_searchs(self, text, tokens, threshold):
        """
        **The check that says the links are complete.** The search's
        `costs` are the Viterbi forward costs; recomputing them from the
        links alone must give the same numbers, which it can only do if
        the winning arc into every token was recorded.
        """
        decoder, _ = decoded(text, peaked(tokens), threshold, lattice_beam=1e9)
        lattice = decoder.lattice
        lattice.check()
        recomputed = lattice.forward_costs()
        assert len(recomputed) == len(lattice.costs)
        for generation, (mine, theirs) in enumerate(zip(recomputed, lattice.costs)):
            assert torch.allclose(mine, theirs, atol=1e-12), generation

    @pytest.mark.parametrize("beam", [0.3, 1e9])
    def test_every_token_has_a_way_in(self, beam):
        """
        A node with no incoming link is a node no path can reach, and the
        one-best path could be among them: a token whose own best
        candidate sits outside the lattice beam is kept by the search and
        would be unreachable here. The recorder unions the winning arcs
        in for that reason, so **no** forward cost may be infinite, at
        any beam.
        """
        decoder, _ = decoded(LOOPING, peaked([1, 2, 1, 2]), lattice_beam=beam)
        for generation, layer in enumerate(decoder.lattice.forward_costs()):
            assert bool(torch.isfinite(layer).all()), generation

    @pytest.mark.parametrize(
        "text,tokens",
        [(PARALLEL, [1]), (TWO_ROUTES, [1, 2]), (LOOPING, [1, 2, 1, 2])],
    )
    def test_its_best_path_is_the_searchs(self, text, tokens):
        decoder, words = decoded(text, peaked(tokens), lattice_beam=1e9)
        lattice = decoder.lattice
        assert lattice.total_cost() == pytest.approx(decoder.best_cost, abs=1e-9)
        first = lattice.nbest(1)
        assert len(first) == 1
        assert first[0][1] == words
        assert first[0][0] == pytest.approx(decoder.best_cost, abs=1e-9)

    def test_an_utterance_that_reached_no_final_state(self):
        """
        **The fallback `decode` takes, taken here too.** Where no token
        sits on a final state the search keeps its best token rather
        than returning nothing, so a lattice that applied the graph's
        infinite final costs would report no path where the search
        reported one -- and it would do so silently, since an empty
        n-best list reads as a quiet utterance.

        Four places in the module needed to agree about this and the
        first version had two of them disagree: `backward_costs` used
        the raw finals while `nbest` applied the fallback, which made
        every path's priority infinite and the enumeration empty.
        """
        decoder, words = decoded(NO_FINAL, peaked([1, 2]), lattice_beam=1e9)
        assert words == [1, 2]
        lattice = decoder.lattice
        # The premise: without this the test would pass for the wrong
        # reason on a graph whose last tokens happen to be final.
        assert not bool(torch.isfinite(lattice.final).any())
        assert lattice.total_cost() == pytest.approx(decoder.best_cost, abs=1e-9)
        best = lattice.nbest(1)
        assert len(best) == 1, "the lattice reports no path where decode found one"
        assert best[0][1] == words
        assert best[0][0] == pytest.approx(decoder.best_cost, abs=1e-9)
        vector = k2.create_fsa_vec([lattice.to_fsa()])
        through_k2 = k2.shortest_path(vector, use_double_scores=True)
        assert words_from_best_path(through_k2)[0] == words

    def test_it_survives_the_token_cap(self):
        """
        `max_active` prunes the token list *after* the closure and
        renumbers the last generation, so the recorder has to follow --
        a `to` left pointing into the old list is a wrong back-pointer,
        which reads as a plausible transcription rather than an error.
        """
        decoder, words = decoded(
            LOOPING, peaked([1, 2, 1, 2]), max_active=1, lattice_beam=1e9
        )
        lattice = decoder.lattice
        lattice.check()
        assert all(size <= 1 for size in lattice.sizes)
        assert lattice.total_cost() == pytest.approx(decoder.best_cost, abs=1e-9)
        assert lattice.nbest(1)[0][1] == words


class TestAgainstK2ShortestPath:
    """
    `to_fsa` is built from the same links and read by code that shares
    none of this module's arithmetic, which is what makes it a check
    rather than a restatement.
    """

    @pytest.mark.parametrize(
        "text,tokens",
        [(PARALLEL, [1]), (TWO_ROUTES, [1, 2]), (LOOPING, [1, 2, 1, 2])],
    )
    @pytest.mark.parametrize("threshold", [2, 10**9])
    def test_k2_finds_the_same_best_path(self, text, tokens, threshold):
        decoder, words = decoded(text, peaked(tokens), threshold, lattice_beam=1e9)
        vector = k2.create_fsa_vec([decoder.lattice.to_fsa()])
        best = k2.shortest_path(vector, use_double_scores=True)
        cost = -float(best.get_tot_scores(True, False)[0])
        assert cost == pytest.approx(decoder.best_cost, abs=1e-5)
        assert words_from_best_path(best)[0] == words

    def test_an_empty_lattice_has_no_fsa(self):
        lattice = Lattice(
            graph=None, links=[], sizes=[], costs=[], final=torch.zeros(0)
        )
        with pytest.raises(ValueError, match="empty lattice"):
            lattice.to_fsa()


class TestTheEnumerationIsExhaustive:
    """
    Unpruned, the lattice holds **every** path the graph allows over
    those frames, so its distinct word sequences and their costs are
    exactly what an enumeration of `k2.intersect_dense`'s own lattice
    gives. This is the test that says `nbest` returns alternatives rather
    than spellings.
    """

    @pytest.mark.parametrize(
        "text,tokens",
        [(PARALLEL, [1]), (TWO_ROUTES, [1, 2]), (LOOPING, [1, 2, 1, 2])],
    )
    def test_it_matches_an_exhaustive_enumeration(self, text, tokens):
        log_probs = peaked(tokens)
        expected = oracle_nbest(text, log_probs)
        assert expected, text
        decoder, _ = decoded(text, log_probs, lattice_beam=1e9)
        got = decoder.lattice.nbest(len(expected) + 5)
        assert len(got) == len(expected), (got, expected)
        reference = {tuple(words): cost for cost, words in expected}
        for cost, words in got:
            assert tuple(words) in reference, words
            assert cost == pytest.approx(reference[tuple(words)], abs=1e-5), words
        costs = [cost for cost, _ in got]
        assert costs == sorted(costs)

    def test_random_graphs_agree_too(self):
        generator = torch.Generator().manual_seed(20261213)
        compared = 0
        for _trial in range(60):
            text, tokens = TestTheForwardSearchIsUnchanged.random_graph(generator)
            frames = int(torch.randint(1, 5, (), generator=generator))
            try:
                graph_from(text)
            except (RuntimeError, ValueError):
                continue
            log_probs = torch.randn(frames, tokens, generator=generator).log_softmax(-1)
            try:
                expected = oracle_nbest(text, log_probs)
            except (RuntimeError, ValueError):
                continue
            if not expected:
                continue
            decoder, _ = decoded(text, log_probs, lattice_beam=1e9)
            if decoder.lattice is None:
                continue
            got = decoder.lattice.nbest(8)
            if not got:
                continue
            compared += 1
            reference = {tuple(words): cost for cost, words in expected}
            for rank, (cost, words) in enumerate(got):
                assert tuple(words) in reference, (text, words)
                assert cost == pytest.approx(reference[tuple(words)], abs=1e-5), (
                    text,
                    words,
                )
                # The k-th cheapest, which is the claim `nbest` makes.
                assert cost == pytest.approx(expected[rank][0], abs=1e-5), text
        assert compared > 20, f"only {compared} graphs were comparable"

    def test_it_refuses_a_count_below_one(self):
        decoder, _ = decoded(PARALLEL, peaked([1]), lattice_beam=1e9)
        with pytest.raises(ValueError, match="at least one"):
            decoder.lattice.nbest(0)


class TestPruning:
    def test_a_wide_beam_keeps_everything(self):
        decoder, _ = decoded(PARALLEL, peaked([1]), lattice_beam=1e9)
        lattice = decoder.lattice
        assert lattice.prune(1e9).num_links == lattice.num_links

    def test_a_tight_beam_keeps_a_prefix_of_the_alternatives(self):
        decoder, _ = decoded(PARALLEL, peaked([1]), lattice_beam=1e9)
        lattice = decoder.lattice
        whole = lattice.nbest(10)
        assert len(whole) == 4
        pruned = lattice.prune(0.4)
        assert pruned.num_links < lattice.num_links
        kept = pruned.nbest(10)
        # 0.25 and 0.50 are within 0.4 of the best; 0.75 and 1.5 are not.
        assert [words for _, words in kept] == [words for _, words in whole[:2]]
        for (mine, _), (theirs, _) in zip(kept, whole):
            assert mine == pytest.approx(theirs, abs=1e-9)

    def test_pruning_never_moves_the_best_path(self):
        decoder, words = decoded(LOOPING, peaked([1, 2, 1, 2]), lattice_beam=1e9)
        lattice = decoder.lattice
        for beam in (0.01, 0.5, 5.0):
            pruned = lattice.prune(beam)
            assert pruned.total_cost() == pytest.approx(decoder.best_cost, abs=1e-9)
            assert pruned.nbest(1)[0][1] == words

    @pytest.mark.parametrize("beam", [0, -1.0])
    def test_a_non_positive_beam_is_refused(self, beam):
        decoder, _ = decoded(PARALLEL, peaked([1]), lattice_beam=1e9)
        with pytest.raises(ValueError, match="beam must be positive"):
            decoder.lattice.prune(beam)


class TestTheBeamBoundsTheRecord:
    def test_a_tighter_beam_records_fewer_links(self):
        counts = []
        for beam in (0.3, 1.0, 1e9):
            decoder, _ = decoded(SAME_STATE, peaked([1]), lattice_beam=beam)
            counts.append(decoder.lattice.num_links)
        # 0.0, 0.6 and 2.0 into one state: one, two and three of them.
        assert counts == [1, 2, 3], counts

    def test_the_alternatives_are_what_the_beam_admits(self):
        for beam, expected in ((0.3, [[1]]), (1.0, [[1], [2]])):
            decoder, _ = decoded(SAME_STATE, peaked([1]), lattice_beam=beam)
            assert [words for _, words in decoder.lattice.nbest(5)] == expected

    def test_a_winner_is_never_dropped(self):
        """
        Every state's cheapest arc is kept however tight the beam, which
        is the union the recorder exists for: at a beam of 1e-6 nothing
        is within it but the generation's own best, and the one-best path
        must still be there.
        """
        for text, tokens in ((PARALLEL, [1]), (SAME_STATE, [1]), (LOOPING, [1, 2])):
            decoder, words = decoded(text, peaked(tokens), lattice_beam=1e-6)
            assert decoder.lattice.nbest(1)[0][1] == words
            assert decoder.lattice.total_cost() == pytest.approx(
                decoder.best_cost, abs=1e-9
            )
