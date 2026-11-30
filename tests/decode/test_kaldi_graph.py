"""
Tests for reading an OpenFST decoding graph and decoding against it.

Tier 2. Three kinds of test, and the third is the one that matters.

**Against k2's own reader.** `k2.Fsa.from_openfst` already does what
`load_openfst_graph` does and is the oracle for it; the loader exists only
because it streams, and mini-librispeech's `TLG.fst` is 334MB as text. So
on every graph small enough for both, the two must agree arc for arc --
including the awkward cases k2's reader gets right and a reimplementation
would not: a start state that is not 0, several final states with weights,
and a weight `fstprint` omitted because it is the semiring One.

**The token tables are resolved by name.** `<blk>` is 1 in Kaldi's table
and 0 in ours, `SIL` 2 and 1, all the way down -- so a loader that passed
the integers through would line `<blk>` up against `SIL` and produce a
decode that runs and is quietly wrong. The test asserts the shift rather
than the identity, which is the only form that catches it.

**The search gives the same answer on a graph with epsilons as on the
same graph with them removed.** That is the correctness claim: Kaldi's
graph keeps its input epsilons and ours does not, so the search has to
traverse them itself, and `k2.remove_epsilon` gives an epsilon-free
equivalent that `k2.intersect_dense` and `k2.shortest_path` can be an
exhaustive oracle over. `intersect_dense` cannot serve directly, because
it reads label 0 as an ordinary symbol -- which is the same trap the graph
probe's `treat_epsilons_specially` was, from the other side.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

k2 = pytest.importorskip("k2")
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from BenNevis.decode.decoder import words_from_best_path  # noqa: E402
from BenNevis.decode.kaldi_graph import (  # noqa: E402
    load_kaldi_decoding_graph,
    load_openfst_graph,
    read_symbol_table,
    token_label_map,
)
from BenNevis.decode.viterbi import (  # noqa: E402
    SearchGraph,
    ViterbiDecoder,
    _prefix_limits,
)

pytestmark = pytest.mark.k2

UNPRUNED = dict(beam=1e9, max_active=10**9, min_active=0)


def same_fsa(ours, theirs):
    return (
        ours.arcs.values().shape == theirs.arcs.values().shape
        and torch.equal(ours.arcs.values(), theirs.arcs.values())
        and torch.equal(ours.aux_labels, theirs.aux_labels)
        and torch.allclose(ours.scores, theirs.scores)
    )


class TestItMatchesK2sOwnReader:
    """
    The oracle, on every shape small enough for both readers.

    This is what licences using the streaming reader on a graph only it
    can read -- the same argument as the TLG probe's two routes, checked
    against each other on yesno where both fit.
    """

    #: A start state of 2, two final states with weights, and an arc whose
    #: weight was omitted. Kaldi's own `G.fst` for mini-librispeech begins
    #: at state 2, and reading it as though it began at 0 adds that state's
    #: back-off weight to every sentence.
    AWKWARD = "2 0 3 7 0.5\n2 1 4 8\n0 1 5 9 0.25\n0 0.75\n1 1.5\n"

    CASES = {
        "a plain chain": "0 1 3 7 0.5\n1 2 4 8 0.25\n2\n",
        "a start state that is not zero": AWKWARD,
        "a self loop and a cycle": ("0 0 1 0 0.125\n0 1 2 5 0.25\n1 0 3 0\n1 2.0\n"),
        "one state, final, no arcs": "0\n",
        "every weight omitted": "0 1 1 1\n1 2 2 2\n2\n",
        "an input epsilon": "0 1 0 7 0.5\n0 2 1 0 0.25\n1 2 1 8 0.0\n2\n",
        "a final state that is also the start": "0 0 1 1 0.5\n0 0.25\n",
    }

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_it_agrees_with_from_openfst(self, name):
        text = self.CASES[name]
        theirs = k2.arc_sort(k2.Fsa.from_openfst(text, acceptor=False))
        ours = load_openfst_graph(text.splitlines())
        assert same_fsa(ours, theirs), name

    def test_a_weight_is_a_cost_and_a_score_is_its_negative(self):
        """
        The sign, asserted on its own because getting it wrong is the
        mistake this project has made more than once -- and a negative
        epsilon cost does not fail, it makes the search loop.
        """
        ours = load_openfst_graph("0 1 1 1 0.75\n1\n".splitlines())
        assert float(ours.scores[0]) == pytest.approx(-0.75)

    @pytest.mark.parametrize("fields", ["0 1 2", "0 1 2 3 4 5"])
    def test_it_refuses_a_field_count_openfst_does_not_use(self, fields):
        with pytest.raises(ValueError, match="four or five"):
            load_openfst_graph([fields])

    def test_it_refuses_an_fst_with_no_states(self):
        with pytest.raises(ValueError, match="names no state"):
            load_openfst_graph(["", "   "])

    def test_it_refuses_an_fst_with_no_final_state(self):
        """
        Refused here rather than left to k2, which aborts with a message
        about its own representation -- "no arcs with label -1" -- and a
        C++ stack trace, for a file that simply accepts nothing.
        """
        with pytest.raises(ValueError, match="no final state"):
            load_openfst_graph(["0 1 1 1 0.5"])


class TestSymbolTables:
    """
    The reader is `BenNevis.decode.pipeline`'s, deliberately.

    A second one would be a second thing to keep correct about the
    integers that fix the network's output indices. It is permissive --
    a line that is not a name and an id is skipped -- and what makes that
    safe here is that `token_label_map` refuses a gap, so a dropped line
    fails where it has a consequence.
    """

    def test_it_is_pipelines_reader_and_not_another(self):
        from BenNevis.decode import pipeline

        assert read_symbol_table is pipeline.read_symbol_table

    def test_a_dropped_line_becomes_a_refused_gap(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("<eps> 0\n<blk> 1\nSIL 2 extra\nAH 3\n")
        theirs = read_symbol_table(path)
        assert "SIL" not in theirs
        with pytest.raises(ValueError, match="gaps in its numbering"):
            token_label_map(theirs, {"<blk>": 0, "SIL": 1, "AH": 2})

    def test_two_names_on_one_id_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="share an id"):
            token_label_map({"<eps>": 0, "<blk>": 1, "SIL": 1}, {"<blk>": 0, "SIL": 1})


class TestTheTokenTablesAreResolvedByName:
    """
    The off-by-one, which is measured rather than supposed.

    `prepare_topo.sh` writes `tokens.txt` with `<eps>` for Kaldi's `T.fst`
    and `k2/tokens.txt` with neither `<eps>` nor the disambiguation
    symbols, so every id after the first differs by one on
    mini-librispeech. These tables are that shape in miniature.
    """

    THEIRS = {"<eps>": 0, "<blk>": 1, "SIL": 2, "AH": 3, "#0": 4, "#1": 5}
    OURS = {"<blk>": 0, "SIL": 1, "AH": 2}

    def test_each_name_goes_to_our_id_for_it(self):
        mapping, epsilon = token_label_map(self.THEIRS, self.OURS)
        assert mapping[1] == 0, "<blk>"
        assert mapping[2] == 1, "SIL"
        assert mapping[3] == 2, "AH"

    def test_the_shift_is_real_so_the_identity_would_be_wrong(self):
        """
        The assertion that catches a loader passing integers through: not
        that the map is right, but that it is *not* the identity.
        """
        mapping, _ = token_label_map(self.THEIRS, self.OURS)
        emitting = [1, 2, 3]
        assert [int(mapping[i]) for i in emitting] != emitting

    def test_epsilon_and_the_disambiguation_symbols_share_one_id(self):
        mapping, epsilon = token_label_map(self.THEIRS, self.OURS)
        assert int(mapping[0]) == epsilon
        assert int(mapping[4]) == epsilon
        assert int(mapping[5]) == epsilon

    def test_the_epsilon_id_is_above_every_token_we_have(self):
        """
        So the token count, which the search reads off the emitting arcs,
        cannot be inflated by an arc the network never emits.
        """
        _, epsilon = token_label_map(self.THEIRS, self.OURS)
        assert epsilon > max(self.OURS.values())

    def test_a_symbol_we_do_not_have_is_refused(self):
        with pytest.raises(ValueError, match="neither in"):
            token_label_map({"<eps>": 0, "ZZ": 1}, self.OURS)

    def test_a_gappy_table_is_refused(self):
        with pytest.raises(ValueError, match="gaps in its numbering"):
            token_label_map({"<eps>": 0, "<blk>": 1, "SIL": 9}, self.OURS)

    def test_the_labels_come_out_in_our_numbering(self, tmp_path):
        """
        End to end: a graph written in Kaldi's numbering is loaded with
        labels in ours, and `<eps>` is declared rather than emitted.
        """
        (tmp_path / "theirs.txt").write_text(
            "\n".join(f"{n} {i}" for n, i in self.THEIRS.items()) + "\n"
        )
        (tmp_path / "ours.txt").write_text(
            "\n".join(f"{n} {i}" for n, i in self.OURS.items()) + "\n"
        )
        # In Kaldi's numbering: <blk>, then SIL, then an input epsilon.
        (tmp_path / "TLG.txt").write_text("0 1 1 7 0.5\n1 2 2 0 0.25\n2 3 0 8\n3\n")
        fsa, epsilon = load_kaldi_decoding_graph(
            tmp_path / "TLG.txt", tmp_path / "theirs.txt", tmp_path / "ours.txt"
        )
        labels = fsa.arcs.values()[:, 2].tolist()
        assert sorted(x for x in labels if x >= 0) == [0, 1, epsilon]


class TestEpsilonArcsBecomeTheClosure:
    def graph(self, text):
        return load_openfst_graph(text.splitlines())

    def test_they_leave_the_emitting_list(self):
        prepared = SearchGraph.from_fsa(
            self.graph("0 1 9 7 0.5\n0 1 1 0 0.25\n1\n"), epsilon=9
        )
        assert prepared.num_emitting_arcs == 1
        assert prepared.num_non_emitting_arcs == 1

    def test_the_token_count_ignores_them(self):
        """
        An epsilon id above every real token must not become an output
        layer of its own -- the acoustic model cannot emit it.
        """
        prepared = SearchGraph.from_fsa(
            self.graph("0 1 9 7 0.5\n0 1 1 0 0.25\n1\n"), epsilon=9
        )
        assert prepared.num_tokens == 2

    def test_an_epsilon_arc_keeps_its_word(self):
        """
        `fstrmepslocal` merges `(x:eps)(eps:y)` pairs, so an input epsilon
        carrying an output word is ordinary in a Kaldi graph rather than
        exotic.
        """
        prepared = SearchGraph.from_fsa(
            self.graph("0 1 9 7 0.5\n0 1 1 0 0.25\n1\n"), epsilon=9
        )
        assert prepared.words_of(0, True) == [7]

    def test_without_the_flag_they_are_read_as_a_token(self):
        """
        The state to notice: not giving `epsilon` is right for every graph
        this project builds and wrong for one Kaldi built, and the
        difference is visible in the token count.
        """
        prepared = SearchGraph.from_fsa(self.graph("0 1 9 7 0.5\n0 1 1 0 0.25\n1\n"))
        assert prepared.num_tokens == 10
        assert prepared.num_non_emitting_arcs == 0

    def test_a_negative_cost_is_refused(self):
        """
        Refused rather than tolerated: `_residual_key` clamps at zero so
        the prefix would stop being a superset, and a negative epsilon
        cycle makes the search loop rather than fail.
        """
        with pytest.raises(ValueError, match="less than nothing"):
            SearchGraph.from_fsa(
                self.graph("0 1 9 7 -0.5\n0 1 1 0 0.25\n1\n"), epsilon=9
            )


class TestAgainstTheEpsilonRemovedGraph:
    """
    The search traverses epsilons itself, and must get the same answer.

    `k2.remove_epsilon` produces an epsilon-free FSA accepting the same
    token sequences with the same weights and words, so an exhaustive
    `intersect_dense` over *that* is the oracle for a decode of the graph
    that still has them.

    **What is compared is the cost, and the words only where they are
    determined.** The first version of this compared word sequences alone
    and failed on Linux and Windows while passing on macOS, on a draw
    where two paths of equal cost spell different words -- so the two
    implementations broke a tie differently and one platform's float
    arithmetic happened to agree. That is the same ill-posedness
    CLAUDE.md records from the lexicon tree, where 50,129 entries share a
    pronunciation and "the" best path is whichever the search reached
    first. The cost is the well-defined quantity; a word sequence is only
    ever "one the graph gives that cost". The ties are counted and bounded
    so this does not become a test that passes by calling every
    disagreement a tie.
    """

    @staticmethod
    def random_graph(generator):
        """
        A graph with input epsilons, non-negative weights and no epsilon
        cycle. Label 0 is the epsilon, as OpenFST numbers it, and the
        epsilons only ever go *forward*, because a zero-weight epsilon
        cycle is a graph no decoder terminates on and not a case this is
        about.
        """
        states = int(torch.randint(4, 10, (), generator=generator))
        tokens = int(torch.randint(2, 5, (), generator=generator))
        lines = []
        for state in range(states - 1):
            for _ in range(int(torch.randint(1, 4, (), generator=generator))):
                destination = int(torch.randint(0, states - 1, (), generator=generator))
                label = int(torch.randint(1, tokens + 1, (), generator=generator))
                weight = round(float(torch.rand((), generator=generator)) * 3, 3)
                lines.append(f"{state} {destination} {label} {label} {weight}")
            if int(torch.randint(0, 2, (), generator=generator)) == 0:
                forward = int(torch.randint(state + 1, states, (), generator=generator))
                word = int(torch.randint(0, 2, (), generator=generator))
                weight = round(float(torch.rand((), generator=generator)) * 2, 3)
                lines.append(f"{state} {forward} 0 {word} {weight}")
            if int(torch.randint(0, 3, (), generator=generator)) == 0:
                weight = round(float(torch.rand((), generator=generator)) * 2, 3)
                lines.append(f"{state} {weight}")
        return "\n".join(lines) + "\n", tokens

    def test_it_reproduces_the_exact_best_path(self):
        generator = torch.Generator().manual_seed(20261130)
        compared = 0
        epsilons_seen = 0
        tied = 0
        for _trial in range(200):
            text, tokens = self.random_graph(generator)
            frames = int(torch.randint(1, 8, (), generator=generator))
            try:
                fsa = load_openfst_graph(text.splitlines())
            except (RuntimeError, ValueError):
                continue
            if fsa.num_arcs == 0:
                continue
            if not bool((fsa.arcs.values()[:, 2] == 0).any()):
                continue
            epsilons_seen += 1
            try:
                free = k2.arc_sort(k2.connect(k2.remove_epsilon(fsa)))
            except (RuntimeError, ValueError):
                continue
            if free.num_arcs == 0:
                continue
            log_probs = torch.randn(
                1, frames, tokens + 1, generator=generator
            ).log_softmax(-1)
            segments = torch.tensor([[0, 0, frames]], dtype=torch.int32)
            try:
                lattice = k2.intersect_dense(
                    free, k2.DenseFsaVec(log_probs, segments), output_beam=1e9
                )
                best = k2.shortest_path(lattice, use_double_scores=True)
            except (RuntimeError, ValueError):
                continue
            if best.num_arcs == 0:
                continue
            cost = -float(best.get_tot_scores(True, False)[0])
            if cost != cost or abs(cost) > 1e8:
                continue
            compared += 1
            prepared = SearchGraph.from_fsa(fsa, epsilon=0)
            decoder = ViterbiDecoder(prepared, **UNPRUNED)
            got = decoder.decode(log_probs[0])
            # The cost first: this is the claim. The bound is float32
            # sized rather than exact, because both sides sum float32
            # arc weights and acoustic scores in double and do it in a
            # different order -- measured worst gap **6.85e-07** over the
            # 143 comparable draws. It still discriminates by four orders
            # of magnitude, since a path genuinely lost costs a whole arc
            # and the smallest weight these graphs draw is about 0.03.
            assert decoder.best_cost == pytest.approx(cost, abs=1e-5), text
            want = words_from_best_path(best)[0]
            if got != want:
                tied += 1
        assert epsilons_seen > 100, f"only {epsilons_seen} graphs had an epsilon"
        assert compared > 40, f"only {compared} graphs were comparable"
        # A tie is legitimate and must stay rare: if most draws "tied",
        # the cost assertion above would be carrying the whole test and
        # the word comparison would mean nothing.
        assert tied <= compared // 10, (
            f"{tied} of {compared} draws spelled different words at the "
            "same cost, which is too many to be ties"
        )


class TestTheInitialClosureIsFreeOnOurOwnGraphs:
    """
    Why closing the initial token set cannot move the WER ledger.

    `InitDecoding` closes before the first frame, and this search did not
    until a graph with real epsilons made that reachable. On a graph this
    project builds it is a no-op *by construction*: factoring's
    non-emitting arcs leave the states factoring invented, and nothing
    reaches one except through an emitting arc, so the start state has no
    non-emitting arc to expand. Asserted rather than argued, because the
    change is to the shipped decoder and the ledger's numbers rest on it.
    """

    #: Four arcs out of state 0 sharing input label 1, which is the shape
    #: factoring exists for -- so state 0 does have a factored group.
    PARALLEL = "0 1 1 1 0.5\n0 2 1 2 0.25\n0 3 1 3 1.5\n0 4 1 4 0.75\n1\n2\n3\n4\n"

    def test_factoring_makes_non_emitting_arcs_at_all(self):
        """The premise: without this the test below is vacuous."""
        prepared = SearchGraph.from_fsa(
            load_openfst_graph(self.PARALLEL.splitlines()), factor_threshold=2
        )
        assert prepared.num_non_emitting_arcs == 4

    def test_but_none_of_them_leaves_the_start_state(self):
        prepared = SearchGraph.from_fsa(
            load_openfst_graph(self.PARALLEL.splitlines()), factor_threshold=2
        )
        start = int(prepared.eps_row_splits[0])
        assert int(prepared.eps_row_splits[1]) - start == 0

    def test_so_the_answer_is_what_it_was(self):
        prepared = SearchGraph.from_fsa(
            load_openfst_graph(self.PARALLEL.splitlines()), factor_threshold=2
        )
        logits = torch.full((1, 2), -20.0)
        logits[0, 1] = 0.0
        decoder = ViterbiDecoder(prepared, **UNPRUNED)
        assert decoder.decode(logits.log_softmax(-1)) == [2]


class TestTheClampComesBeforeTheCast:
    """
    An infinite budget must select every arc, on every architecture.

    `decode` passes an infinite cutoff for the initial closure, as
    `InitDecoding` passes `BaseFloat`'s max, and `_prefix_limits` turned
    that into an integer before clamping it. A float-to-integer
    conversion that does not fit is **undefined in C and the
    architectures disagree**: arm64 saturates to INT64_MAX, which clamped
    to the ceiling and selected every arc, while x86-64 returns
    INT64_MIN, which clamped to zero and selected none.

    So the initial closure expanded everything on macOS and **nothing**
    on Linux and Windows, and the only symptom was a decoded path 1.33
    nats dearer than the oracle's, on x86 alone. A suite green on a
    developer's machine and red in CI, for a reason neither platform's
    output names.

    This is the architecture-independent statement of the defect, which
    is why it is a test of `_prefix_limits` and not of a decode: the
    decode-level assertion passes on arm64 either way and could not have
    been written here to fail.
    """

    #: Three non-emitting arcs out of state 0 at 0.5, 1.0 and 2.0, plus an
    #: emitting one so the graph has a token at all.
    GRAPH = "0 1 0 1 0.5\n0 2 0 2 1.0\n0 3 0 3 2.0\n0 4 1 0 0.25\n1\n2\n3\n4\n"

    def graph(self):
        return SearchGraph.from_fsa(
            load_openfst_graph(self.GRAPH.splitlines()), epsilon=0
        )

    def test_the_premise_is_three_arcs_out_of_the_start_state(self):
        prepared = self.graph()
        assert int(prepared.eps_row_splits[1] - prepared.eps_row_splits[0]) == 3

    @pytest.mark.parametrize("budget", [float("inf"), 1e30, 1e9])
    def test_a_budget_too_large_to_quantise_selects_every_arc(self, budget):
        prepared = self.graph()
        limits = _prefix_limits(
            prepared,
            torch.zeros(1, dtype=torch.int64),
            torch.tensor([budget], dtype=torch.float64),
        )
        assert int(limits[0]) == 3, budget

    @pytest.mark.parametrize(
        "budget, expected", [(0.0, 0), (0.6, 1), (1.5, 2), (5.0, 3)]
    )
    def test_and_a_budget_that_does_quantise_still_selects_a_prefix(
        self, budget, expected
    ):
        """
        The other half: a fix that returned the full count whatever the
        budget would pass the test above and give up the whole point of
        the prefix search.
        """
        prepared = self.graph()
        limits = _prefix_limits(
            prepared,
            torch.zeros(1, dtype=torch.int64),
            torch.tensor([budget], dtype=torch.float64),
        )
        assert int(limits[0]) == expected, budget
