"""
A weight sweep is one measurement, and the cache is what makes it one.

**What this file is really gating is cost, which is the hard thing to
assert.** Nothing a mixing weight changes is anything either model
computes, so a sweep done naively re-runs a batched forward pass and a
2.2GB sparse ARPA read once per weight -- and on this corpus's runner,
with no GPU, that is the whole cost of a rescoring run multiplied by the
number of weights. A test cannot time that, so it **counts**: the
scorers record how often they were prepared and `graph_weights` is
replaced by a counter, which is this project's own rule for a claim no
small fixture can show.

**And the second thing it gates is comparability**, which is why the
sweep exists rather than a loop over dispatches. CLAUDE.md records that
a difference between two runs is not evidence about what changed between
them until the same run has been repeated; here every weight reads the
same lattices and the same two models, so a difference between two
weights is the weight. The ends are the two single-model lanes exactly,
which makes a sweep self-checking against readings already on record.

Tier 1: `rescore.py` imports nothing heavier than the standard library
at module scope, and the one function that needs k2 -- `graph_weights`,
which imports it inside itself -- is replaced here.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from unittest import mock

import pytest

from BenNevis.decode.rescore import (
    CachedScorer,
    InterpolatedScorer,
    LanguageModelScorer,
    NbestRescorer,
    WordInterpolatedScorer,
    interpolation_sweep,
)


class Stub(LanguageModelScorer):
    """
    A model with a fixed price list that counts its preparations.

    Raises `KeyError` for a sequence it has no price for, the way
    `ArpaScorer` does for a word that is not even a unigram and a neural
    scorer does for a word outside its vocabulary.
    """

    def __init__(self, costs, name="stub"):
        self.costs = dict(costs)
        self.name = name
        self.prepares = 0
        self.prepared = []
        self.priced = 0

    def describe(self):
        return self.name

    def prepare(self, sequences):
        self.prepares += 1
        self.prepared.append(list(sequences))

    def weight(self, words):
        key = tuple(words)
        self.priced += 1
        if key not in self.costs:
            raise KeyError(key)
        return self.costs[key]


#: `A` is the decode's own choice and the neural model's; `B` is the
#: n-gram's. So the two ends disagree and a sweep has something to move
#: between, which a fixture where both models agree could not show.
NEURAL = {("A",): 1.0, ("B",): 9.0}
NGRAM = {("A",): 9.0, ("B",): 1.0}
ALTERNATIVES = [("u1", [(0.0, ["A"]), (0.0, ["B"])])]
FREE = {("A",): 0.0, ("B",): 0.0}


def sweep(weights, neural=None, ngram=None, alternatives=None, costs=None):
    """Run a sweep with `graph_weights` replaced by a counter."""
    neural = Stub(NEURAL, "neural") if neural is None else neural
    ngram = Stub(NGRAM, "ngram") if ngram is None else ngram
    with mock.patch(
        "BenNevis.decode.rescore.graph_weights",
        return_value=dict(FREE if costs is None else costs),
    ) as reads:
        swept = interpolation_sweep(
            weights,
            neural=neural,
            ngram=ngram,
            old_arpa="old.arpa",
            lang_dir="lang",
            alternatives=ALTERNATIVES if alternatives is None else alternatives,
        )
    return swept, neural, ngram, reads


class TestItPaysForThePricingOnce:
    def test_the_old_grammar_is_read_once_however_many_weights(self):
        """
        `graph_weights` builds an arc table over the whole model --
        249,532 states for mini-librispeech's 3-gram -- and the answer
        does not depend on the weight at all.
        """
        _, _, _, reads = sweep([0.0, 0.25, 0.5, 0.75, 1.0])
        assert reads.call_count == 1

    def test_each_model_is_prepared_once(self):
        _, neural, ngram, _ = sweep([0.0, 0.25, 0.5, 0.75, 1.0])
        assert (neural.prepares, ngram.prepares) == (1, 1)

    def test_each_sequence_is_priced_once_per_model(self):
        """
        Two sequences, five weights: ten pricings without the cache and
        two with it. Asserted as an exact count rather than a bound,
        because a cache that priced each sequence twice would still beat
        five times and would still be a defect.
        """
        _, neural, ngram, _ = sweep([0.0, 0.25, 0.5, 0.75, 1.0])
        assert (neural.priced, ngram.priced) == (2, 2)

    def test_one_weight_is_a_sweep_of_one(self):
        """
        The single-weight lane goes through the same code, so it is the
        case every existing reading was taken on and the case this file
        exercises most.
        """
        swept, _, _, reads = sweep([0.5])
        assert len(swept) == 1 and reads.call_count == 1


class TestTheEndsAreTheSingleModelLanes:
    """
    **What makes a sweep a superset of two readings rather than a third
    experiment.** At 0 and 1 `InterpolatedScorer` does not consult the
    other model, so a sweep including the ends must reproduce the
    n-gram's reading and the neural model's -- and a sweep whose ends
    disagree with figures already on record is measuring something other
    than the weight.
    """

    def test_one_is_the_neural_model(self):
        swept, _, _, _ = sweep([1.0])
        assert swept[0][1] == [("u1", ["A"])]

    def test_nought_is_the_n_gram(self):
        swept, _, _, _ = sweep([0.0])
        assert swept[0][1] == [("u1", ["B"])]

    def test_the_end_does_not_consult_the_other_model(self):
        """
        Which is what lets an end answer where the mixture cannot: a
        sequence only one model can price is priceable at that model's
        end and declines the mixture everywhere between.
        """
        ngram = Stub({}, "ngram")
        swept, _, _, _ = sweep([1.0, 0.5], ngram=ngram)
        assert swept[0][1] == [("u1", ["A"])], "the neural end was declined"
        assert swept[1][1] == [("u1", ["A"])], "the mixture should decline"
        assert swept[0][2]["rescored"] == 1
        assert swept[1][2]["unscorable"] == 1


class TestTheOrderIsTheOrderGiven:
    def test_the_weights_come_back_in_order(self):
        """
        The first is the reading and the rest are written beside it, so
        a sweep that sorted its weights would silently change which one
        the WER gate reads.
        """
        swept, _, _, _ = sweep([0.75, 0.0, 1.0])
        assert [weight for weight, _, _ in swept] == [0.75, 0.0, 1.0]

    def test_each_weight_reports_its_own_counters(self):
        """
        A shared dictionary would leave every entry holding the last
        weight's counts, which is the figure a reader compares weights
        by.
        """
        swept, _, _, _ = sweep([1.0, 0.0])
        assert swept[0][2]["changed"] == 0
        assert swept[1][2]["changed"] == 1


class TestItRefusesWhatWouldBeUnreadable:
    def test_no_weights_at_all(self):
        with pytest.raises(ValueError, match="at least one weight"):
            sweep([])

    def test_a_repeated_weight(self):
        """
        Two identical weights decode twice and write one file, and the
        log could not say which had won.
        """
        with pytest.raises(ValueError, match="repeated weight"):
            sweep([0.5, 0.9, 0.5])


class TestTheInjectedGrammarCostsAreChecked:
    """
    **The quiet failure the guard exists for.** `_best` reads a missing
    entry as unpriced and declines the whole utterance, so a partial
    dictionary would leave a sweep reporting the decode's own reading at
    every weight -- which is the failed-lookup-as-a-finding shape the
    oracle lane already paid for, where a dictionary miss read as "the
    n-best list is exhausted".
    """

    def test_a_missing_sequence_raises(self):
        rescorer = NbestRescorer(
            scorer=InterpolatedScorer(
                neural=CachedScorer(inner=Stub(NEURAL)),
                ngram=CachedScorer(inner=Stub(NGRAM)),
            ),
            old_arpa="old.arpa",
            lang_dir="lang",
            graph_costs={("A",): 0.0},
        )
        with pytest.raises(KeyError, match="missing 1 of 2"):
            rescorer(ALTERNATIVES)

    def test_a_complete_one_is_used_without_reading(self):
        rescorer = NbestRescorer(
            scorer=InterpolatedScorer(
                neural=CachedScorer(inner=Stub(NEURAL)),
                ngram=CachedScorer(inner=Stub(NGRAM)),
                weight_neural=1.0,
            ),
            old_arpa="old.arpa",
            lang_dir="lang",
            graph_costs=dict(FREE),
        )
        with mock.patch("BenNevis.decode.rescore.graph_weights") as reads:
            assert rescorer(ALTERNATIVES) == [("u1", ["A"])]
        assert reads.call_count == 0

    def test_without_it_the_grammar_is_read(self):
        """
        The control: the single-model lane passes no costs and must
        still read them, or every existing reading was taken without the
        subtraction the module's arithmetic rests on.
        """
        rescorer = NbestRescorer(
            scorer=Stub(NEURAL), old_arpa="old.arpa", lang_dir="lang"
        )
        with mock.patch(
            "BenNevis.decode.rescore.graph_weights", return_value=dict(FREE)
        ) as reads:
            rescorer(ALTERNATIVES)
        assert reads.call_count == 1


class TestTheCache:
    """
    `CachedScorer` on its own, because the sweep's cost claim rests on
    it and a cache is the kind of thing that can be correct about values
    and wrong about when it computes them.
    """

    def test_a_repeated_prepare_does_not_reach_the_model(self):
        inner = Stub(NEURAL)
        cached = CachedScorer(inner=inner)
        cached.prepare([("A",), ("B",)])
        cached.prepare([("A",), ("B",)])
        assert inner.prepares == 1

    def test_a_fresh_sequence_does(self):
        """
        The other direction, so the no-op above cannot be satisfied by a
        cache that never prepares anything.
        """
        inner = Stub({("A",): 1.0, ("C",): 2.0})
        cached = CachedScorer(inner=inner)
        cached.prepare([("A",)])
        cached.prepare([("A",), ("C",)])
        assert inner.prepares == 2
        assert inner.prepared[1] == [("C",)], "it re-prepared what it had"

    def test_it_returns_what_the_model_said(self):
        cached = CachedScorer(inner=Stub(NEURAL))
        cached.prepare([("A",), ("B",)])
        assert cached.weight(["A"]) == 1.0
        assert cached.weight(["B"]) == 9.0

    def test_a_refusal_is_reproduced_rather_than_retried(self):
        """
        An utterance declined at one weight and rescored at the next
        would make a sweep's weights incomparable, which is the one
        thing a sweep has to get right.
        """
        inner = Stub({("A",): 1.0})
        cached = CachedScorer(inner=inner)
        cached.prepare([("A",), ("B",)])
        before = inner.priced
        for _ in range(3):
            with pytest.raises(KeyError):
                cached.weight(["B"])
        assert inner.priced == before

    def test_an_unprepared_sequence_raises_rather_than_guessing(self):
        """
        And not `KeyError`, which `_best` catches and counts as a word
        the model does not have -- a cache asked for something it was
        never given is a caller's defect and would otherwise be reported
        as a vocabulary gap.
        """
        cached = CachedScorer(inner=Stub(NEURAL))
        with pytest.raises(RuntimeError, match="not among the sequences"):
            cached.weight(["A"])

    def test_it_describes_the_model_rather_than_itself(self):
        """
        The log line names what the figure was measured against, and a
        line saying "cache" would say nothing about that.
        """
        assert CachedScorer(inner=Stub(NEURAL, "a 4-gram")).describe() == "a 4-gram"


class PerWordStub(Stub):
    """A stub whose sentence cost is its per-word costs summed."""

    def __init__(self, per_word, name="stub"):
        super().__init__({tuple(k): sum(v) for k, v in per_word.items()}, name=name)
        self.per_word = {tuple(k): list(v) for k, v in per_word.items()}

    def word_costs(self, words):
        key = tuple(words)
        if key not in self.per_word:
            raise KeyError(key)
        return list(self.per_word[key])


class TestTheSweepCanMixPerWord:
    """
    **The flag's own wiring, end to end through the sweep**, because
    per-word and sentence-level mixing are different quantities and a
    `per_word` that reached the sweep and not the scorer would report
    one under the other's name.

    The fixture is the one from `test_word_interpolation.py`: each model
    wins one position and both have the same sentence cost, so the two
    levels are forced apart -- a fixture where one model is better
    everywhere would have them agree and the test would pass either way.
    """

    NEURAL = {("A", "B"): [1.0, 9.0, 0.5], ("B", "A"): [9.0, 1.0, 0.5]}
    NGRAM = {("A", "B"): [9.0, 1.0, 0.5], ("B", "A"): [1.0, 9.0, 0.5]}
    ALTERNATIVES = [("u1", [(0.0, ["A", "B"]), (0.0, ["B", "A"])])]
    COSTS = {("A", "B"): 0.0, ("B", "A"): 0.0}

    def swept(self, per_word):
        with mock.patch(
            "BenNevis.decode.rescore.graph_weights", return_value=dict(self.COSTS)
        ):
            return interpolation_sweep(
                [0.5],
                neural=PerWordStub(self.NEURAL, "neural"),
                ngram=PerWordStub(self.NGRAM, "ngram"),
                old_arpa="old.arpa",
                lang_dir="lang",
                alternatives=self.ALTERNATIVES,
                per_word=per_word,
            )

    def test_the_two_levels_price_differently(self):
        """
        Both hypotheses have the same cost under either model, so the
        sentence-level mixture cannot separate them and the per-word one
        gives both a far cheaper score -- the blend, visible as a
        number rather than inferred.
        """
        per_word_scorer = WordInterpolatedScorer(
            neural=PerWordStub(self.NEURAL, "neural"),
            ngram=PerWordStub(self.NGRAM, "ngram"),
            weight_neural=0.5,
        )
        sentence_scorer = InterpolatedScorer(
            neural=PerWordStub(self.NEURAL, "neural"),
            ngram=PerWordStub(self.NGRAM, "ngram"),
            weight_neural=0.5,
        )
        words = ["A", "B"]
        assert per_word_scorer.weight(words) < sentence_scorer.weight(words)

    def test_both_levels_run(self):
        """
        And both produce a hypothesis per utterance, which is what a
        `per_word` dropped on the way to the scorer would also do -- so
        this is the shape check and the test above is the discrimination.
        """
        for per_word in (False, True):
            swept = self.swept(per_word)
            assert len(swept) == 1
            assert len(swept[0][1]) == 1
            assert swept[0][2]["rescored"] == 1

    def test_the_level_reaches_the_scorer(self):
        """
        Counted at the class rather than inferred from a figure: the
        sweep must build `WordInterpolatedScorer` when asked and
        `InterpolatedScorer` when not.
        """
        built = []
        real = WordInterpolatedScorer.__init__

        def spy(self, *args, **kwargs):
            built.append("word")
            return real(self, *args, **kwargs)

        with mock.patch.object(WordInterpolatedScorer, "__init__", spy):
            self.swept(True)
        assert built == ["word"], built
        built.clear()
        with mock.patch.object(WordInterpolatedScorer, "__init__", spy):
            self.swept(False)
        assert built == [], built
