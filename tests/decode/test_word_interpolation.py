"""
Two models mixed per word, which is what an interpolated LM means.

**Why this class exists at all is a measurement.** `InterpolatedScorer`
mixes the two *sentence* probabilities, and a sweep of seven weights over
one n-best list came out monotone with no interior optimum -- every
mixture worse than the neural model alone. The arithmetic says why: a
log-sum-exp of two far-apart terms is the smaller of them, so that
ranking is effectively `min(c_n - log w, c_g - log(1 - w))` and the
mixture **selects** a model per hypothesis rather than blending two
opinions. The literature's interpolated LM mixes per word and multiplies
over the sentence, so a model has to win every position to win outright.

**The gate that matters here is the decomposition, not the mixing.** The
mixing is six lines of log-sum-exp; what could be silently wrong is a
per-word breakdown that does not add up to the sentence cost every
reading in CLAUDE.md was taken against -- a scorer whose positions are
individually plausible and whose total has drifted would price a
sentence differently from the lane it is being compared with, and
nothing else would notice. So every scorer here is asserted to satisfy
`sum(word_costs(w)) == weight(w)`, and both real implementations get it
by construction rather than by agreement: `ArpaModel.score` already
accumulates one term per position, and `sequence_logprobs` is
`token_logprobs` summed.

**And the end of the sentence is its own position.** Both models predict
an end, so both decompositions are `len(words) + 1` terms -- fold it
into the last word and the two are mixed a word out of step, with a
plausible figure out the other end.

Tier 1: nothing here needs torch or k2. The neural side's own
decomposition is `tests/lm/test_neural_word_costs.py`'s, which does.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math

import pytest

from BenNevis.decode.rescore import (
    CachedScorer,
    InterpolatedScorer,
    LanguageModelScorer,
    WordInterpolatedScorer,
)


class Stub(LanguageModelScorer):
    """
    A model with a per-word price list, whose sentence cost is its sum.

    Built this way round deliberately: a stub whose `weight` were an
    independent number could satisfy the mixing tests while hiding the
    very inconsistency the real scorers are gated against.
    """

    def __init__(self, per_word, name="stub"):
        self.per_word = {tuple(k): list(v) for k, v in per_word.items()}
        self.name = name
        self.prepares = 0

    def describe(self):
        return self.name

    def prepare(self, sequences):
        self.prepares += 1

    def word_costs(self, words):
        key = tuple(words)
        if key not in self.per_word:
            raise KeyError(key)
        return list(self.per_word[key])

    def weight(self, words):
        return sum(self.word_costs(words))


#: Two words plus the end-of-sentence term. The neural model is cheap on
#: the first word and dear on the second; the n-gram is the other way
#: round -- so neither wins every position and a per-word mixture has
#: something to blend that a sentence-level one would have to choose
#: between.
NEURAL = {("A", "B"): [1.0, 9.0, 0.5]}
NGRAM = {("A", "B"): [9.0, 1.0, 0.5]}


def mixed(weight, neural=None, ngram=None):
    return WordInterpolatedScorer(
        neural=Stub(NEURAL if neural is None else neural, "neural"),
        ngram=Stub(NGRAM if ngram is None else ngram, "ngram"),
        weight_neural=weight,
    )


class TestTheDecompositionAddsUp:
    """
    The invariant the whole class rests on, asserted on the mixture
    itself as well as on its parts.
    """

    @pytest.mark.parametrize("weight", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_the_mixtures_positions_sum_to_its_sentence_cost(self, weight):
        scorer = mixed(weight)
        assert scorer.weight(["A", "B"]) == pytest.approx(
            sum(scorer.word_costs(["A", "B"])), rel=1e-12
        )

    def test_there_is_one_term_per_word_plus_the_end(self):
        assert len(mixed(0.5).word_costs(["A", "B"])) == 3


class TestItBlendsWhereTheSentenceFormSelects:
    """
    **The finding this class was built on, pinned as arithmetic.** On a
    fixture where each model wins one position, the sentence-level
    mixture is pulled to whichever model is better *overall* while the
    per-word mixture takes the better of the two at each position -- so
    it is strictly cheaper than either model alone, which no
    sentence-level mixture can be.
    """

    def test_the_per_word_mixture_beats_both_models(self):
        """
        A sum is at least its largest term, so a sentence-level mixture
        is never cheaper than the cheaper model -- it cannot improve on
        either. A product of mixed positions can, and here it does.
        """
        words = ["A", "B"]
        neural = Stub(NEURAL).weight(words)
        ngram = Stub(NGRAM).weight(words)
        per_word = mixed(0.5).weight(words)
        assert per_word < min(neural, ngram), (per_word, neural, ngram)

    def test_the_sentence_form_cannot(self):
        """
        The control, on the same fixture and the same weight: the
        sentence-level mixture sits at or above the cheaper model, which
        is the degeneracy the sweep measured.
        """
        words = ["A", "B"]
        sentence = InterpolatedScorer(
            neural=Stub(NEURAL, "neural"),
            ngram=Stub(NGRAM, "ngram"),
            weight_neural=0.5,
        )
        cheaper = min(Stub(NEURAL).weight(words), Stub(NGRAM).weight(words))
        assert sentence.weight(words) >= cheaper

    def test_each_position_follows_whichever_model_is_better_there(self):
        """
        **Position by position, so the blend is visible rather than
        inferred from a total -- and a mixed position is never cheaper
        than the better model there.** A weighted sum of two
        probabilities is at most the larger of them, so the mixed cost
        is at least `min(a, b)` and, at weight 0.5, at most `log 2`
        above it. The blending is that *which* model that is changes
        between positions: the neural model decides the first and the
        n-gram the second, which no sentence-level mixture can do.
        """
        costs = list(zip(NEURAL[("A", "B")], NGRAM[("A", "B")]))
        got = mixed(0.5).word_costs(["A", "B"])
        for position, (a, b) in enumerate(costs):
            assert min(a, b) <= got[position] <= min(a, b) + math.log(2) + 1e-12, (
                position,
                got,
            )
        # The first position is the neural model's and the second the
        # n-gram's, so the mixture is not following one model throughout.
        assert costs[0][0] < costs[0][1] and costs[1][1] < costs[1][0]


class TestTheEndsAreTheSingleModelLanes:
    """
    Exactly, and by a route that cannot be approximate: at the ends the
    other model is not consulted, so the mixture *is* one model's own
    decomposition and its sum is that model's sentence cost.
    """

    def test_one_is_the_neural_model(self):
        assert mixed(1.0).word_costs(["A", "B"]) == NEURAL[("A", "B")]
        assert mixed(1.0).weight(["A", "B"]) == Stub(NEURAL).weight(["A", "B"])

    def test_nought_is_the_n_gram(self):
        assert mixed(0.0).word_costs(["A", "B"]) == NGRAM[("A", "B")]
        assert mixed(0.0).weight(["A", "B"]) == Stub(NGRAM).weight(["A", "B"])

    def test_an_end_does_not_consult_the_other_model(self):
        """
        Which is what lets an end answer where the mixture cannot, and
        what makes a per-word sweep a superset of the two single-model
        readings rather than a third experiment.
        """
        assert mixed(1.0, ngram={}).weight(["A", "B"]) == pytest.approx(
            sum(NEURAL[("A", "B")])
        )
        with pytest.raises(KeyError):
            mixed(0.5, ngram={}).weight(["A", "B"])


class TestTheArithmeticIsTheMixtureAndNotAnAverage:
    def test_it_is_the_linear_mixture_of_probabilities(self):
        """
        Checked against the definition written out directly, rather than
        against a second copy of the implementation: `-log` of the
        weighted sum of probabilities, per position.
        """
        weight = 0.3
        got = mixed(weight).word_costs(["A", "B"])
        for position, (a, b) in enumerate(zip(NEURAL[("A", "B")], NGRAM[("A", "B")])):
            want = -math.log(weight * math.exp(-a) + (1 - weight) * math.exp(-b))
            assert got[position] == pytest.approx(want, rel=1e-12), position

    def test_it_is_not_the_average_of_the_costs(self):
        """
        A geometric mixture is the cheap mistake here and would pass a
        test that only checked the ends, since the two agree there.
        """
        weight = 0.3
        got = mixed(weight).word_costs(["A", "B"])
        geometric = [
            weight * a + (1 - weight) * b
            for a, b in zip(NEURAL[("A", "B")], NGRAM[("A", "B")])
        ]
        assert got != pytest.approx(geometric)

    def test_the_shift_survives_a_position_a_model_hates(self):
        """
        **A position's cost is not bounded by the sentence's.** A word
        the n-gram has never seen is dear at that position alone, and
        the naive form raises `ValueError: math domain error` past about
        746 nats -- which is reachable per position in a way it is not
        per sentence on this corpus.
        """
        far = WordInterpolatedScorer(
            neural=Stub({("A",): [1.0, 0.5]}, "neural"),
            ngram=Stub({("A",): [900.0, 0.5]}, "ngram"),
            weight_neural=0.5,
        )
        got = far.word_costs(["A"])
        # The n-gram's term underflows, so the mixture is the neural
        # model's cost plus -log(0.5) and is finite.
        assert got[0] == pytest.approx(1.0 + math.log(2), rel=1e-12)


class TestItRefusesWhatWouldBeMisaligned:
    def test_decompositions_of_different_lengths_raise(self):
        """
        Mixing position by position after that pairs a word with the
        wrong word -- quietly, and with a plausible figure out the other
        end, which is this project's most expensive failure shape.
        """
        scorer = WordInterpolatedScorer(
            neural=Stub({("A", "B"): [1.0, 1.0, 1.0]}, "neural"),
            ngram=Stub({("A", "B"): [1.0, 1.0]}, "ngram"),
        )
        with pytest.raises(ValueError, match="3 and 2 terms"):
            scorer.weight(["A", "B"])

    def test_a_weight_outside_the_unit_interval_raises(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            mixed(1.5)

    def test_a_scorer_without_a_decomposition_says_so(self):
        """
        `NotImplementedError` rather than `KeyError`, because a model
        that cannot be decomposed at all is not a model that cannot
        price this sentence -- the rescorer catches the second and would
        quietly leave every utterance alone.
        """

        class NoDecomposition(LanguageModelScorer):
            def describe(self):
                return "sentence only"

            def prepare(self, sequences):
                pass

            def weight(self, words):
                return 1.0

        with pytest.raises(NotImplementedError, match="per-word decomposition"):
            NoDecomposition().word_costs(["A"])


class TestItSaysWhichQuantityItIs:
    def test_the_description_names_the_level(self):
        """
        The log line is what a reader compares two runs by, and a
        per-word figure beside a sentence-level one with the same
        wording would be two different quantities looking like one.
        """
        assert "per word" in mixed(0.5).describe()
        assert (
            "per word"
            not in InterpolatedScorer(neural=Stub(NEURAL), ngram=Stub(NGRAM)).describe()
        )

    def test_both_models_are_prepared(self):
        scorer = mixed(0.5)
        scorer.prepare([("A", "B")])
        assert (scorer.neural.prepares, scorer.ngram.prepares) == (1, 1)


class TestTheCacheCarriesTheDecomposition:
    """
    A per-word sweep asks for `word_costs` once per hypothesis per
    weight, so the cache has to hold it -- and lazily, because a scorer
    need not have one and pricing it in `prepare` would make an optional
    capability a requirement.
    """

    def test_it_is_computed_once(self):
        inner = Stub(NEURAL)
        calls = []
        original = inner.word_costs
        inner.word_costs = lambda words: (calls.append(tuple(words)), original(words))[
            1
        ]
        cached = CachedScorer(inner=inner)
        cached.prepare([("A", "B")])
        # This stub's own `weight` is its positions summed, so `prepare`
        # has already asked once; what is counted is the reads after it.
        before = len(calls)
        for _ in range(4):
            assert cached.word_costs(["A", "B"]) == NEURAL[("A", "B")]
        assert len(calls) - before == 1, calls

    def test_prepare_does_not_price_it(self):
        """
        Lazily: a model with no decomposition must still work for
        sentence-level rescoring, which an eager `prepare` would break.
        """

        class SentenceOnly(Stub):
            def word_costs(self, words):
                raise NotImplementedError("no decomposition")

            def weight(self, words):
                # Not its positions summed, because it has none -- which
                # is the case this test exists for.
                return sum(NEURAL[tuple(words)])

        cached = CachedScorer(inner=SentenceOnly(NEURAL))
        cached.prepare([("A", "B")])
        assert cached.weight(["A", "B"]) == sum(NEURAL[("A", "B")])

    def test_an_unprepared_sequence_raises_rather_than_guessing(self):
        cached = CachedScorer(inner=Stub(NEURAL))
        with pytest.raises(RuntimeError, match="not among the sequences"):
            cached.word_costs(["A", "B"])
