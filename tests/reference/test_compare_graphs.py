"""
Tests for the nightly's graph equivalence gate.

The gate itself runs inside a recipe, because mini-librispeech's `LG.fst`
and `TLG.fst` are 138MB and 340MB and kept in the capture as digests, and
our side needs a 3-gram model that is downloaded rather than committed.
So the *script* cannot run here -- but its comparison functions can, and
they are what decides pass from fail.

They are imported rather than reimplemented. A comparison rewritten in
the test would pass while the shipped one failed, which is the mistake
`tests/recipes/test_decode_faster.py` exists to avoid.

Checked in both directions, because the dangerous failure is a gate that
cannot fail: it must agree on real graphs, and it must report a mismatch
when one is introduced. A third test covers the case that has already
shipped once elsewhere in this project -- agreement on an empty set --
by asserting the functions report *how many* sequences they compared.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.k2

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REFERENCE = REPO_ROOT / "tests" / "golden" / "reference" / "yesno"
YESNO = REPO_ROOT / "egs" / "yesno" / "asr" / "input"

if str(REPO_ROOT / "tests" / "reference") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests" / "reference"))


@pytest.fixture(scope="module")
def pieces():
    """Both LGs, the tables, and the lexicon-drawn sequences."""
    from compare_graphs import read_table

    from BenNevis.decode.graph import compose_lg, load_openfst_text
    from BenNevis.lm import build_fst_text, read_arpa
    from BenNevis.lm.lexicon import build_disambig_fst_text, read_lexicon
    from BenNevis.utils.fingerprint import sample_lexicon_sequences

    words = read_table(REFERENCE / "lang" / "words.txt")
    phones = read_table(REFERENCE / "lang" / "phones.txt")
    first = min(value for key, value in phones.items() if key.startswith("#"))
    lexicon = load_openfst_text(
        build_disambig_fst_text(
            read_lexicon(YESNO / "lexicon.txt"), words, phones, sil_prob=0.0
        )
    )
    grammar = load_openfst_text(build_fst_text(read_arpa(YESNO / "task.arpabo"), words))
    ours = compose_lg(lexicon, grammar, first)
    theirs = load_openfst_text(
        (REFERENCE / "graph" / "ctc" / "LG.fst.txt").read_text(), acceptor=False
    )
    drawn = sample_lexicon_sequences(read_lexicon(YESNO / "lexicon.txt"), count=24)
    return ours, theirs, words, phones, drawn


class TestReadTable:
    def test_it_reads_a_symbol_table(self, tmp_path):
        from compare_graphs import read_table

        path = tmp_path / "words.txt"
        path.write_text("<eps> 0\nYES 1\nNO 2\n")
        assert read_table(path) == {"<eps>": 0, "YES": 1, "NO": 2}

    def test_a_malformed_line_is_skipped(self, tmp_path):
        from compare_graphs import read_table

        path = tmp_path / "words.txt"
        path.write_text("<eps> 0\njunk\nYES 1 extra\nNO 2\n")
        assert read_table(path) == {"<eps>": 0, "NO": 2}


class TestCompareLg:
    def test_the_real_graphs_agree(self, pieces):
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, _words, phones, drawn = pieces
        compared, failures = compare_lg(ours, theirs, phones, drawn, QUANTISATION_DELTA)
        assert failures == []
        assert compared > 0, "the gate compared nothing, so it proved nothing"

    def test_a_perturbed_graph_is_caught(self, pieces):
        """
        The direction that matters. A gate that cannot fail is worse than
        no gate, because it reads as evidence.
        """
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, _words, phones, drawn = pieces
        perturbed = ours.clone()
        perturbed.scores = perturbed.scores - 0.05
        compared, failures = compare_lg(
            perturbed, theirs, phones, drawn, QUANTISATION_DELTA
        )
        assert compared > 0
        assert failures, "a 0.05 weight shift went unreported"
        assert "exceeds" in failures[0]

    def test_nothing_drawn_compares_nothing(self, pieces):
        """
        So the caller can refuse to pass on an empty comparison, which is
        how the `G.fst` gate came to skip unconditionally.
        """
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, _words, phones, _drawn = pieces
        compared, failures = compare_lg(ours, theirs, phones, [], QUANTISATION_DELTA)
        assert compared == 0
        assert failures == []

    def test_a_sequence_with_an_unknown_phone_is_skipped(self, pieces):
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, _words, phones, _drawn = pieces
        compared, failures = compare_lg(
            ours,
            theirs,
            phones,
            [(("X",), ("NOT_A_PHONE",))],
            QUANTISATION_DELTA,
        )
        assert compared == 0
        assert failures == []


@pytest.fixture(scope="module")
def tlgs(pieces):
    """Both TLGs, ours built the way stage 10 builds it."""
    from BenNevis.decode.graph import build_decoding_graph, load_openfst_text
    from BenNevis.lm import build_fst_text, read_arpa
    from BenNevis.lm.lexicon import build_disambig_fst_text, read_lexicon
    from BenNevis.topos import build as topo_build
    from BenNevis.topos import spec as topo_spec

    _ours_lg, _theirs_lg, words, phones, drawn = pieces
    first = min(value for key, value in phones.items() if key.startswith("#"))
    lexicon = load_openfst_text(
        build_disambig_fst_text(
            read_lexicon(YESNO / "lexicon.txt"), words, phones, sil_prob=0.0
        )
    )
    grammar = load_openfst_text(build_fst_text(read_arpa(YESNO / "task.arpabo"), words))
    # The k2 variant: tokens in, phones out, with neither the
    # disambiguation symbols nor `<eps>`.
    loaded = topo_spec.load("ctc")
    out_phones = {
        key: value for key, value in phones.items() if not key.startswith("#")
    }
    phone_list = [key for key, _ in sorted(out_phones.items(), key=lambda kv: kv[1])]
    tokens = {
        token: index
        for index, token in enumerate(
            topo_build.build_tokens(
                loaded, phone_list, with_eps=False, with_disambig=False
            )
        )
    }
    topology = load_openfst_text(
        topo_build.build_openfst_int_text(
            loaded, "k2", phone_list, isymbols=tokens, osymbols=out_phones
        )
    )
    ours = build_decoding_graph(topology, lexicon, grammar, first)
    theirs = load_openfst_text(
        (REFERENCE / "graph" / "ctc" / "TLG.fst.txt").read_text(),
        acceptor=False,
    )
    return ours, theirs, words, drawn


class TestInputEpsilons:
    """
    The failure that made the gate compare nothing on mini-librispeech.

    Kaldi's LG keeps input epsilons -- `fstrmepslocal` removes only the
    ones it can remove without growing the graph -- while ours is
    epsilon-free, because `compose_lg` ends in `remove_epsilon`. Under
    `treat_epsilons_specially=False` label 0 is an ordinary symbol, so a
    single epsilon on a path makes a linear probe reject it, Kaldi
    rejects every sequence, and the run reports `compared LG on 0
    sequences`.

    yesno could not show this: its LG has no input epsilons on the
    surviving paths, so both settings agree there and the gate looked
    verified on the one corpus where both graphs are committed. These
    tests use a hand-built pair instead, which is the only way to put an
    epsilon where it matters.
    """

    @staticmethod
    def _pair():
        import k2

        # Both score the phone sequence A B at zero. `theirs` reaches it
        # through an epsilon arc, as Kaldi's does; `ours` does not.
        theirs = k2.arc_sort(
            k2.Fsa.from_str(
                "0 1 1 0 0.0\n1 2 0 0 0.0\n2 3 2 0 0.0\n3 4 -1 0 0.0\n4\n",
                acceptor=False,
            )
        )
        ours = k2.arc_sort(
            k2.Fsa.from_str(
                "0 1 1 0 0.0\n1 2 2 0 0.0\n2 3 -1 0 0.0\n3\n",
                acceptor=False,
            )
        )
        return ours, theirs

    def test_an_epsilon_on_kaldis_side_is_not_a_rejection(self):
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs = self._pair()
        phones = {"<eps>": 0, "A": 1, "B": 2}
        drawn = [(["word"], ["A", "B"])]
        compared, failures = compare_lg(ours, theirs, phones, drawn, QUANTISATION_DELTA)
        assert failures == []
        assert compared == 1, (
            "an input epsilon on Kaldi's side made the probe reject the "
            "sequence, which is the mini-librispeech failure"
        )

    def test_a_real_disagreement_is_still_caught_across_an_epsilon(self):
        """
        The other direction, so the fix cannot be a blanket pass: the
        epsilon must be stepped over without the weights behind it being
        ignored.
        """
        import k2
        from compare_graphs import compare_lg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs = self._pair()
        theirs.scores[1] += 0.25
        compared, failures = compare_lg(
            k2.arc_sort(ours),
            k2.arc_sort(theirs),
            {"A": 1, "B": 2},
            [(["w"], ["A", "B"])],
            QUANTISATION_DELTA,
        )
        assert compared == 1
        assert len(failures) == 1 and "0.25" in failures[0]


class TestCompareTlg:
    def test_the_real_graphs_agree(self, tlgs):
        from compare_graphs import compare_tlg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, words, drawn = tlgs
        compared, failures = compare_tlg(ours, theirs, words, drawn, QUANTISATION_DELTA)
        assert failures == []
        assert compared > 0, "the gate compared nothing, so it proved nothing"

    def test_a_perturbed_graph_is_caught(self, tlgs):
        from compare_graphs import compare_tlg

        from BenNevis.decode.graph import QUANTISATION_DELTA

        ours, theirs, words, drawn = tlgs
        perturbed = ours.clone()
        perturbed.scores = perturbed.scores - 0.05
        compared, failures = compare_tlg(
            perturbed, theirs, words, drawn, QUANTISATION_DELTA
        )
        assert compared > 0
        assert failures, "a 0.05 weight shift went unreported"


class TestTheQuantisationBound:
    """
    The bound on how far two graphs' weights may differ, and **it was
    measuring the wrong thing until a bigger language model showed it.**

    `fstminimizeencoded` rounds every weight to a multiple of OpenFST's
    `kDelta`, so each arc of a Kaldi-built graph carries at most
    `delta / 2` of rounding error and a path through *n* arcs can differ
    by `n * delta / 2`. The bound scaled with the **word** count, which
    describes nothing about an `LG` path: it traverses an arc per phone.

    The `tgmed` diagnostic showed it twice over. The 24 gaps scattered
    either side of zero -- 15 positive, 9 negative, mean +0.0004, under
    half a grid step -- which is round-to-nearest quantisation rather
    than a systematic difference in our arc weights. And the **largest**
    gap of all, +0.003624 over five words, *passed* while +0.003249 over
    two words failed. A bound that admits the larger gap and rejects the
    smaller is not bounding the error.

    These are pure arithmetic and need no graph, which is why they do
    not share the module's fixtures.
    """

    DELTA = 1.0 / 1024

    @staticmethod
    def bound(words, phones):
        from compare_graphs import quantisation_bound

        return quantisation_bound(
            ["w"] * words, ["p"] * phones, TestTheQuantisationBound.DELTA
        )

    def test_it_grows_with_the_pronunciation(self):
        # The property the old bound lacked: two sequences of the same
        # word count and different pronunciation lengths get different
        # allowances, because the arcs are the phones.
        assert self.bound(2, 30) > self.bound(2, 6)

    def test_two_words_with_a_long_pronunciation_beat_the_old_bound(self):
        """
        The case that failed. `SPILLINI RECESSION` is two words of some
        seventeen phones and its gap was 0.003249, against an old bound
        of `(2 + 1) * delta` = 0.002930.
        """
        old = (2 + 1) * self.DELTA
        assert 0.003249 > old, "the old bound did not reject it"
        assert self.bound(2, 17) > 0.003249

    def test_the_largest_observed_gap_is_covered(self):
        # +0.003624 over five words, which the old bound happened to
        # admit for the wrong reason.
        assert self.bound(5, 34) > 0.003624

    def test_a_short_pronunciation_still_covers_the_observed_scale(self):
        """
        The pessimistic case: were a two-word draw to have only four
        phones, it must still tolerate the ±0.003 these graphs show,
        or the gate fails a correct graph on an unlucky draw.
        """
        assert self.bound(2, 4) > 0.0037

    def test_it_still_rejects_a_real_error(self):
        """
        The half of a widening that is easy to forget. The mutation
        tests perturb arc weights by 0.05, and one such arc on the
        shortest path this gate draws must still exceed the bound by a
        wide margin -- otherwise the bound has been widened into
        uselessness rather than corrected.
        """
        assert (
            0.05 > self.bound(1, 1) * 2
        ), "a single 0.05 perturbation no longer clears the bound"

    def test_it_is_symmetric_in_the_sense_the_caller_uses(self):
        # The caller compares `abs(kaldi - mine)`, so the bound must be
        # positive whatever the order; asserted because a signed bound
        # would pass one direction and fail the other.
        assert self.bound(3, 20) > 0

    def test_neither_comparison_computes_its_own_bound(self):
        """
        **A mutation survived without this.** Reverting the `TLG` side
        to the word-based bound passed every other test here, because
        they all exercise the helper directly and nothing said the call
        sites use it.

        Checked over the module's syntax rather than its text: every
        assignment to `bound` must be a call to `quantisation_bound`. A
        string search would pin the spelling, and an assignment that
        computed its own allowance is the thing to forbid -- the bound
        was wrong in one place for as long as it was written in two.
        """
        import ast

        source = (REPO_ROOT / "tests" / "reference" / "compare_graphs.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "bound" for t in node.targets)
        ]
        assert len(assignments) == 2, (
            f"expected the LG and TLG comparisons to bind `bound` once "
            f"each; found {len(assignments)}"
        )
        for node in assignments:
            assert isinstance(node.value, ast.Call), (
                f"line {node.lineno}: `bound` is computed inline rather "
                f"than by quantisation_bound"
            )
            assert getattr(node.value.func, "id", None) == "quantisation_bound", (
                f"line {node.lineno}: `bound` does not come from " f"quantisation_bound"
            )
