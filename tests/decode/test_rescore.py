"""
Choosing between the alternatives with a larger language model.

**The arithmetic under test, stated once.**

    rescored = decoded_cost - G_small(words) + lm_scale * rule_large(words)

`decoded_cost` carries the small model's contribution *as the decoding
graph charged it*, and this file's fixture is built so that the graph and
the back-off rule **disagree** about one of its sentences -- which is the
documented reason the subtraction uses the FST. On mini-librispeech's own
3-gram, Kaldi's `G.fst` scores *OR APPEARED MONGS* at 37.7573 where the
rule gives 39.8078, because an FST may back off early when that is
cheaper than the correct higher-order arc plus the price of leaving the
state it leads to. The same effect appears here at 0.46 nats, and it is
asserted rather than assumed: a fixture where the two agreed would let a
rescorer that subtracted the rule pass every test below.

The plumbing is gated separately, with a stub that chooses the last
alternative. A rescorer that was never called, or whose answer was
dropped, would otherwise look exactly like a rescorer that found nothing
worth changing -- which is this project's most-repeated defect.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

k2 = pytest.importorskip("k2")
torch = pytest.importorskip("torch")

from BenNevis.decode.rescore import (  # noqa: E402
    ArpaScorer,
    NbestRescorer,
    graph_weights,
)
from BenNevis.decode.viterbi import SearchGraph, decode_archive  # noqa: E402
from BenNevis.lm.arpa import read_arpa  # noqa: E402

pytestmark = pytest.mark.k2

#: A bigram model over two words. `B </s>` is deliberately absent, so
#: the rule pays `backoff(B)` and the unigram where the FST can leave the
#: bigram state and read `</s>` from the unigram state for less. That is
#: the early-back-off case, in two words.
SMALL = """\\data\\
ngram 1=5
ngram 2=3

\\1-grams:
-99 <s> -0.300
-1.000 </s>
-0.700 A -0.200
-0.700 B -0.200
-2.000 <UNK>

\\2-grams:
-0.300 <s> A
-0.300 <s> B
-0.500 A </s>

\\end\\
"""

#: The same vocabulary, preferring B after `<s>` by a wide margin, so a
#: rescoring against it has to change an answer.
LARGE = SMALL.replace("-0.300 <s> B", "-0.010 <s> B")

#: One with a word the small model's lexicon has and it does not, which
#: is a model and a lexicon disagreeing about the vocabulary.
NARROW = """\\data\\
ngram 1=3

\\1-grams:
-99 <s> -0.300
-1.000 </s>
-0.700 A -0.200

\\end\\
"""

WORDS = "<eps> 0\nA 1\nB 2\n<UNK> 3\n#0 4\n<s> 5\n</s> 6\n"


@pytest.fixture
def lang(tmp_path):
    """A language directory with just enough in it to price a sentence."""
    (tmp_path / "words.txt").write_text(WORDS, encoding="utf-8")
    for name, text in (
        ("small.arpa", SMALL),
        ("large.arpa", LARGE),
        ("narrow.arpa", NARROW),
    ):
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


class TestTheGrammarPricesTheWords:
    def test_it_agrees_with_the_rule_where_the_rule_is_right(self, lang):
        rule = read_arpa(lang / "small.arpa")
        weights = graph_weights(lang / "small.arpa", lang, [("A",)])
        assert weights[("A",)] == pytest.approx(rule.weight(["A"]), abs=1e-6)

    def test_and_is_cheaper_where_an_early_back_off_pays(self, lang):
        """
        **The premise of everything below.** `B </s>` is not in the
        model, so the rule pays `backoff(B)` and then the unigram, while
        the FST may leave the bigram state for the unigram state and read
        `</s>` there for less. A fixture where these agreed would make
        the subtraction untestable.
        """
        rule = read_arpa(lang / "small.arpa")
        weights = graph_weights(lang / "small.arpa", lang, [("B",)])
        assert weights[("B",)] < rule.weight(["B"]) - 0.1
        assert weights[("B",)] == pytest.approx(2.993361, abs=1e-5)
        assert rule.weight(["B"]) == pytest.approx(3.453878, abs=1e-5)

    def test_a_word_outside_the_table_cannot_be_priced(self, lang):
        weights = graph_weights(lang / "small.arpa", lang, [("NOTAWORD",)])
        assert weights[("NOTAWORD",)] is None

    def test_a_table_without_the_disambiguation_symbol_is_refused(self, tmp_path):
        (tmp_path / "words.txt").write_text("<eps> 0\nA 1\n", encoding="utf-8")
        (tmp_path / "small.arpa").write_text(SMALL, encoding="utf-8")
        with pytest.raises(ValueError, match="#0"):
            graph_weights(tmp_path / "small.arpa", tmp_path, [("A",)])


class TestTheRescoredScore:
    """
    The score is `acoustic + lexicon + lm_scale * rule_new(words)`, and
    that is checkable exactly: build the n-best costs *as the decoder
    would have*, from a known acoustic-and-lexicon part plus the
    grammar's own weight, and the rescored ranking must be the ranking of
    that known part plus the new model's rule score.
    """

    @staticmethod
    def nbest(lang, parts):
        """`(cost, words)` built the way a decode would have built it."""
        weights = graph_weights(
            lang / "small.arpa", lang, [tuple(words) for _, words in parts]
        )
        return [(am_lex + weights[tuple(words)], words) for am_lex, words in parts]

    def test_rescoring_with_the_same_model_ranks_by_the_rule(self, lang):
        """
        **Not the identity, and that is the arithmetic being right.**
        With one model on both sides the result is
        `am_lex + rule(words)`, which differs from the decoded cost by
        each hypothesis's own early-back-off saving -- 0.46 nats for `B`
        here. So `B` is *penalised* by rescoring against the very model
        the graph was built from, and a 0.3-nat head start is not enough
        to keep it.
        """
        rule = read_arpa(lang / "small.arpa")
        # B's acoustic-and-lexicon part is 1.5 cheaper, which is more
        # than the 1.151 the grammar's FST charges it over A -- so the
        # decode prefers B -- and less than the 1.612 the rule charges.
        parts = [(5.0, ["A"]), (3.5, ["B"])]
        nbest = self.nbest(lang, parts)
        # Before: B is the cheaper of the two, by the FST's reckoning.
        assert nbest[1][0] < nbest[0][0]
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "small.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer([("utt", nbest)]) == [("utt", ["A"])]
        # And the reason, to the digit: ranking by am_lex + the rule.
        assert 5.0 + rule.weight(["A"]) < 4.7 + rule.weight(["B"])

    def test_a_larger_model_can_change_the_answer(self, lang):
        parts = [(5.0, ["A"]), (5.2, ["B"])]
        nbest = self.nbest(lang, parts)
        assert nbest[0][0] < nbest[1][0], "A is the decode's own answer"
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "large.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        chosen = rescorer([("utt", nbest)])
        big = read_arpa(lang / "large.arpa")
        expected = min((am_lex + big.weight(words), words) for am_lex, words in parts)[
            1
        ]
        assert chosen == [("utt", expected)]
        assert rescorer.counters["changed"] == (expected != nbest[0][1])

    def test_the_scale_weighs_the_new_model(self, lang):
        """
        At zero the grammar is removed and nothing put back, so the
        choice is the acoustic and lexicon cost alone -- which is a
        different answer here, and so a test rather than a tautology.
        """
        parts = [(5.0, ["A"]), (4.0, ["B"])]
        nbest = self.nbest(lang, parts)
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "large.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
            lm_scale=0.0,
        )
        assert rescorer([("utt", nbest)]) == [("utt", ["B"])]

    def test_an_empty_alternative_list_is_not_a_crash(self, lang):
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "small.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer([("utt", [])]) == [("utt", [])]

    def test_nothing_to_do_returns_nothing(self, lang):
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "small.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer([]) == []


class TestWhatItRefusesToRescore:
    """
    An utterance it cannot price keeps the decode's own hypothesis --
    **the whole utterance**, not just the alternative that could not be
    priced. Rescoring one hypothesis and leaving its rivals alone would
    compare two different quantities and pick the smaller, which is a
    ranking with no meaning.
    """

    def test_a_word_the_new_model_has_never_seen(self, lang):
        parts = [(5.0, ["A"]), (4.0, ["B"])]
        nbest = TestTheRescoredScore.nbest(lang, parts)
        decoded = min(nbest)[1]
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "narrow.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer([("utt", nbest)]) == [("utt", decoded)]
        assert rescorer.counters["unscorable"] == 1
        assert rescorer.counters["rescored"] == 0

    def test_a_sequence_the_old_grammar_cannot_price(self, lang):
        nbest = [(5.0, ["A"]), (4.0, ["NOTAWORD"])]
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "small.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer([("utt", nbest)]) == [("utt", ["A"])]
        assert rescorer.counters["unpriced"] == 1
        assert rescorer.counters["rescored"] == 0


class TestTheSearchHandsBackTheAlternatives:
    """
    The plumbing: with `nbest` set, `decode_archive` returns each
    utterance's `(cost, words)` list **instead of** its words, so the
    caller can choose between them.

    **The caller and not the search**, because of memory: a rescoring
    pass must read its model only once the last utterance is decoded, and
    reading it inside each shard would hold eight sparse slices of a
    2.2GB model beside eight copies of the grammar whose contribution is
    subtracted. The parent does it once.
    """

    #: Two one-token paths, so an utterance has two alternatives and
    #: they differ in their word. B's arc costs 0.1 rather than nothing,
    #: so the search prefers A and the rescoring has something to
    #: overturn -- and 0.1 rather than more, because the large model's
    #: preference for B is worth 0.668 nats of which B's own
    #: early-back-off penalty under the small model eats 0.461.
    TWO_WORDS = "0 1 1 1 0.0\n0 2 2 2 0.1\n1\n2\n"

    @staticmethod
    def archive():
        """
        One frame of **flat** log probabilities, deliberately.

        Peaked acoustics would decide the answer by themselves: a token
        at -20 against one at 0 costs twenty nats, where everything this
        file is about moves a fraction of one. Flat posteriors leave the
        graph's own arc weights as the only difference, which is what
        makes a rescoring visible at all -- and they are also the regime
        this corpus decodes in, a 30% WER model being far from peaked.
        """
        return [("utt1", torch.zeros(1, 3).log_softmax(-1))]

    def graph(self):
        fsa = k2.arc_sort(k2.Fsa.from_openfst(self.TWO_WORDS, acceptor=False))
        return SearchGraph.from_fsa(fsa)

    def decode(self, **options):
        return decode_archive(
            self.graph(),
            self.archive(),
            {1: "A", 2: "B"},
            beam=1e9,
            max_active=10**9,
            min_active=0,
            **options,
        )

    def test_without_nbest_the_words_come_back(self):
        assert self.decode() == [("utt1", ["A"])]

    def test_with_nbest_the_alternatives_come_back(self):
        got = self.decode(lattice_beam=1e9, nbest=4)
        assert [uttid for uttid, _ in got] == ["utt1"]
        costs = [cost for cost, _ in got[0][1]]
        assert [words for _, words in got[0][1]] == [["A"], ["B"]]
        assert costs == sorted(costs)
        # The cheapest alternative is the search's own answer, which is
        # what lets a caller fall back to it.
        assert got[0][1][0][1] == self.decode()[0][1]

    def test_the_arc_weight_is_the_whole_difference(self):
        """
        Flat acoustics and a 0.1 arc: the two alternatives must differ
        by exactly that, or this fixture is measuring something else.
        """
        got = self.decode(lattice_beam=1e9, nbest=4)
        first, second = (cost for cost, _ in got[0][1])
        assert second - first == pytest.approx(0.1, abs=1e-6)

    def test_nbest_without_a_lattice_is_refused(self):
        """
        Returning the one-best from a run that asked for alternatives
        would report a rescoring that did not happen, which is worse
        than a failure: the WER would look like the model's.
        """
        with pytest.raises(ValueError, match="lattice_beam"):
            self.decode(nbest=4)

    def test_the_real_rescorer_chooses_between_them(self, lang):
        """
        End to end on the smallest thing that can be: the graph's words
        are the fixture's, so the rescorer prices real hypotheses and
        the dearer sentence wins because the large model prefers it.
        """
        alternatives = self.decode(lattice_beam=1e9, nbest=4)
        rescorer = NbestRescorer(
            scorer=ArpaScorer(path=lang / "large.arpa"),
            old_arpa=lang / "small.arpa",
            lang_dir=lang,
        )
        assert rescorer(alternatives) == [("utt1", ["B"])]
        assert rescorer.counters["rescored"] == 1
        assert rescorer.counters["changed"] == 1


class TestTheScorerIsAnInterface:
    """
    The n-best lane is not an ARPA lane.

    **RNNLM rescoring is the author's standing requirement**, and
    CLAUDE.md records that `BenNevis/decode/viterbi.py`'s whole shape was
    chosen to keep it reachable -- "`_recombine` is the extension point,
    and the only one". This is where that arrives on the scoring side: a
    neural model prices a word sequence exactly as an n-gram does and
    shares none of its machinery, so what the rescorer abstracts is the
    *pricing* rather than the model.

    These pin the contract a second implementation has to meet, which is
    the part a refactor can get wrong while every existing test passes:
    the ARPA path's own figures are unchanged -- the exact-value tests
    above see to that -- so what is left to check is that the interface
    is really the only thing the rescorer uses.
    """

    def test_the_rescorer_asks_the_scorer_and_nothing_else(self, lang):
        """
        A scorer with no ARPA behind it at all must work, which is the
        whole claim.
        """

        class Reversed(ArpaScorer.__mro__[1]):
            """
            Prefers one named sequence, by a margin nothing can overturn.

            **The margin is the point of the fixture.** A first version
            returned `-ord(first letter)`, a one-nat preference, and the
            old grammar's subtraction -- which differs between these two
            sequences by more than that -- decided the ranking instead.
            The test then failed for a reason that had nothing to do
            with the interface it was written to check. A hundred nats
            cannot be overturned by anything in a two-word fixture.
            """

            def __init__(self):
                self.prepared = None

            def describe(self):
                return "a test scorer"

            def prepare(self, sequences):
                self.prepared = list(sequences)

            def weight(self, words):
                return 0.0 if list(words) == ["B", "A"] else 100.0

        scorer = Reversed()
        rescorer = NbestRescorer(
            scorer=scorer, old_arpa=lang / "small.arpa", lang_dir=lang
        )
        chosen = rescorer([("utt", [(1.0, ["A", "B"]), (1.1, ["B", "A"])])])
        assert scorer.prepared is not None, "prepare was never called"
        assert chosen[0][1] == ["B", "A"], chosen
        assert rescorer.counters["rescored"] == 1

    def test_prepare_is_given_every_sequence_before_any_is_priced(self, lang):
        """
        The ordering the sparse read depends on: a 2.2GB model is read
        once, for the n-grams the whole shard needs, and a neural scorer
        batches for the same reason. A scorer asked to price before it
        is prepared cannot do either.
        """
        order = []

        class Recording(ArpaScorer.__mro__[1]):
            def describe(self):
                return "recording"

            def prepare(self, sequences):
                order.append(("prepare", len(list(sequences))))

            def weight(self, words):
                order.append(("weight", tuple(words)))
                return 1.0

        rescorer = NbestRescorer(
            scorer=Recording(), old_arpa=lang / "small.arpa", lang_dir=lang
        )
        rescorer([("a", [(1.0, ["A", "B"])]), ("b", [(1.0, ["B", "A"])])])
        assert order[0][0] == "prepare", order[:3]
        assert all(step[0] == "weight" for step in order[1:]), order

    def test_prepare_gets_deduplicated_sequences(self, lang):
        """
        An n-best list holds one sentence many times across utterances,
        and a scorer that batched the duplicates would pay for them --
        20,285 hypotheses came to 20,284 distinct sequences on the last
        real run, and a corpus with more repetition widens that.
        """
        seen = {}

        class Counting(ArpaScorer.__mro__[1]):
            def describe(self):
                return "counting"

            def prepare(self, sequences):
                seen["sequences"] = list(sequences)

            def weight(self, words):
                return 1.0

        rescorer = NbestRescorer(
            scorer=Counting(), old_arpa=lang / "small.arpa", lang_dir=lang
        )
        rescorer(
            [
                ("a", [(1.0, ["A", "B"]), (1.1, ["A", "B"])]),
                ("b", [(1.0, ["A", "B"])]),
            ]
        )
        assert seen["sequences"] == [("A", "B")], seen["sequences"]

    def test_a_scorer_that_cannot_price_leaves_the_utterance_alone(self, lang):
        """
        `KeyError` is the contract for "outside my vocabulary", and it
        must reach the counters whatever raises it -- an n-gram's missing
        unigram or a neural model's unknown token.
        """

        class Refusing(ArpaScorer.__mro__[1]):
            def describe(self):
                return "refusing"

            def prepare(self, sequences):
                return None

            def weight(self, words):
                raise KeyError(words[0])

        rescorer = NbestRescorer(
            scorer=Refusing(), old_arpa=lang / "small.arpa", lang_dir=lang
        )
        chosen = rescorer([("utt", [(1.0, ["A", "B"]), (2.0, ["B", "A"])])])
        assert chosen[0][1] == ["A", "B"], "the decode's own choice must stand"
        assert rescorer.counters["unscorable"] == 1
        assert rescorer.counters["rescored"] == 0

    def test_the_log_names_the_model_the_scorer_describes(self, lang, caplog):
        import logging as logging_module

        class Named(ArpaScorer.__mro__[1]):
            def describe(self):
                return "a neural language model"

            def prepare(self, sequences):
                return None

            def weight(self, words):
                return 1.0

        rescorer = NbestRescorer(
            scorer=Named(), old_arpa=lang / "small.arpa", lang_dir=lang
        )
        with caplog.at_level(logging_module.INFO):
            rescorer([("utt", [(1.0, ["A", "B"])])])
        assert any("a neural language model" in r.message for r in caplog.records), [
            r.message for r in caplog.records
        ]


class TestTheArpaScorerKeepsItsContract:
    def test_pricing_before_preparing_is_refused(self, lang):
        """
        Loudly, because the sparse read is the whole point: a scorer that
        answered anyway would be reading a model it had not loaded.
        """
        scorer = ArpaScorer(path=lang / "small.arpa")
        with pytest.raises(RuntimeError, match="prepare"):
            scorer.weight(["A", "B"])

    def test_it_describes_itself_by_its_path(self, lang):
        assert "small.arpa" in ArpaScorer(path=lang / "small.arpa").describe()

    def test_it_prices_after_preparing(self, lang):
        scorer = ArpaScorer(path=lang / "small.arpa")
        scorer.prepare([("A", "B")])
        assert scorer.weight(["A", "B"]) > 0
