"""
Two language models priced as one, interpolated in the probability domain.

`InterpolatedScorer` is the "third kind of scorer" the rescoring module's
own refusal names: `--rescore-arpa` and `--rescore-lm` were alternatives
because the n-best list is rescored once, and the way to have both is not
to apply two models but to *be* one whose probability is theirs mixed.

The arithmetic is gated against the naive form computed in probability
space, which is well defined on the magnitudes these tests use and is the
definition rather than a reimplementation -- the shift exists for
numerical reasons alone, so the two must agree to the last bit wherever
the naive form is computable at all.

Three properties carry the design and each fails a mutation:

* the mixture is **linear** and not log-linear -- a geometric mixture is
  not a probability distribution, so the quantity added to the acoustic
  cost would stop being a log probability and `lm_scale` would stop
  meaning what it means everywhere else;
* the **ends are exactly the single-model lanes**, which is what makes a
  weight sweep a superset of both existing readings rather than a third
  experiment;
* **either model refusing declines the mixture**, because a missing term
  is an unknown probability and not a zero one -- falling back to the
  model that answered would price some hypotheses as a mixture and others
  as a single model, then compare the numbers and pick the smaller.

Tier 1: nothing here needs torch or k2. The scorers are stubs with fixed
costs, which is the only way to test the mixing rather than the models.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math

import pytest

from BenNevis.decode.rescore import InterpolatedScorer, LanguageModelScorer


class Fixed(LanguageModelScorer):
    """A scorer with the costs written into it, in nats."""

    def __init__(self, name, costs):
        self.name = name
        self.costs = costs
        self.prepared = None

    def describe(self):
        return self.name

    def prepare(self, sequences):
        self.prepared = list(sequences)

    def weight(self, words):
        key = tuple(words)
        if key not in self.costs:
            raise KeyError(f"{self.name} cannot price {key!r}")
        return self.costs[key]


def naive(weight_neural, cost_neural, cost_ngram):
    """The definition, in probability space."""
    return -math.log(
        weight_neural * math.exp(-cost_neural)
        + (1.0 - weight_neural) * math.exp(-cost_ngram)
    )


def scorer(weight_neural, neural=2.0, ngram=3.0):
    return InterpolatedScorer(
        neural=Fixed("neural", {("W",): neural}),
        ngram=Fixed("ngram", {("W",): ngram}),
        weight_neural=weight_neural,
    )


class TestItIsTheMixtureItClaims:
    @pytest.mark.parametrize("weight", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    @pytest.mark.parametrize("pair", [(2.0, 3.0), (10.0, 1.0), (106.0, 98.0)])
    def test_it_agrees_with_the_naive_form_to_the_bit(self, weight, pair):
        got = scorer(weight, *pair).weight(["W"])
        assert got == pytest.approx(naive(weight, *pair), abs=1e-12)

    def test_it_is_linear_and_not_log_linear(self):
        """
        The decision in the class. A geometric mixture -- averaging the
        costs -- is the cheap alternative and is not a probability
        distribution; at these costs the two differ by 0.12 nats, which
        is the size of a WER-moving difference in this project's record.
        """
        got = scorer(0.5, 2.0, 3.0).weight(["W"])
        geometric = 0.5 * 2.0 + 0.5 * 3.0
        assert got == pytest.approx(2.379885493, abs=1e-9)
        assert abs(got - geometric) > 0.1
        # And it is below the average, always: a sum is at least its
        # largest term, so a sentence either model likes stays cheap.
        assert got < geometric

    def test_a_sentence_one_model_likes_stays_cheap(self):
        """
        The property that makes interpolation worth doing: a hypothesis
        has to be rejected by **both** models to be rejected. The n-gram
        here hates it and the neural model does not.
        """
        mixed = scorer(0.5, neural=1.0, ngram=30.0).weight(["W"])
        assert mixed < 2.0, mixed
        # Never cheaper than the cheaper model alone, either -- the
        # mixture is a probability and halving one is not free.
        assert mixed > 1.0


class TestTheShiftIsWorthItsLine:
    """
    **A mutation setting the shift to nought passed every other test**,
    and that is the honest state of this detail: it is numerically idle
    on anything this corpus produces. The first docstring for it claimed
    a twenty-word sentence underflows, citing the 106 nats this project
    has measured for one -- `exp(-106)` is 9.2e-47, which is nowhere
    near float64's floor.

    What it does buy begins at about **746 nats**, where the naive form
    raises rather than returning anything. These tests pin that, so the
    line is justified by a property it has rather than by a failure it
    does not repair.
    """

    def test_the_naive_form_is_the_thing_that_breaks(self):
        with pytest.raises(ValueError, match="math domain error"):
            naive(0.5, 800.0, 802.0)

    def test_the_mixture_still_prices_it(self):
        got = scorer(0.5, 800.0, 802.0).weight(["W"])
        # The mixture of two costs 2 nats apart, shifted: the answer is
        # the smaller cost plus -log(0.5 * (1 + exp(-2))).
        assert got == pytest.approx(
            800.0 - math.log(0.5 * (1.0 + math.exp(-2.0))), abs=1e-9
        )
        assert math.isfinite(got)

    def test_the_boundary_is_where_exp_underflows(self):
        # Stated rather than assumed, since the figure is quoted in the
        # class's own docstring and in the module under test.
        assert math.exp(-745.0) > 0.0
        assert math.exp(-746.0) == 0.0


class TestTheEndsAreTheSingleModelLanes:
    def test_one_is_the_neural_model_exactly(self):
        assert scorer(1.0, 2.0, 3.0).weight(["W"]) == 2.0

    def test_zero_is_the_n_gram_exactly(self):
        assert scorer(0.0, 2.0, 3.0).weight(["W"]) == 3.0

    def test_the_unused_model_is_not_consulted_at_an_end(self):
        """
        Which is what makes the ends *exactly* the single-model lanes
        rather than nearly them: at lambda 1 a sequence the n-gram cannot
        price must still be priced, or the end would decline utterances
        the single-model lane rescores and the two would not be
        comparable.
        """
        mixed = InterpolatedScorer(
            neural=Fixed("neural", {("W",): 2.0}),
            ngram=Fixed("ngram", {}),
            weight_neural=1.0,
        )
        assert mixed.weight(["W"]) == 2.0


class TestWhatItRefuses:
    @pytest.mark.parametrize("weight", [-0.1, 1.1, 2.0, -1.0])
    def test_a_weight_outside_zero_to_one_is_refused(self, weight):
        with pytest.raises(ValueError, match="probability"):
            scorer(weight)

    def test_either_model_refusing_declines_the_mixture(self):
        mixed = InterpolatedScorer(
            neural=Fixed("neural", {("W",): 2.0}),
            ngram=Fixed("ngram", {}),
            weight_neural=0.5,
        )
        with pytest.raises(KeyError):
            mixed.weight(["W"])

    def test_it_declines_whichever_side_is_missing(self):
        mixed = InterpolatedScorer(
            neural=Fixed("neural", {}),
            ngram=Fixed("ngram", {("W",): 3.0}),
            weight_neural=0.5,
        )
        with pytest.raises(KeyError):
            mixed.weight(["W"])


class TestItPreparesBoth:
    def test_both_are_given_every_sequence(self):
        """
        The two do entirely different work -- a sparse ARPA read against
        a batched forward pass -- and both need the whole list, so there
        is nothing to divide between them. Preparing one would leave the
        other raising "was not given to prepare" for every hypothesis.
        """
        neural, ngram = Fixed("neural", {}), Fixed("ngram", {})
        sequences = [("A",), ("B", "C")]
        InterpolatedScorer(neural=neural, ngram=ngram, weight_neural=0.5).prepare(
            sequences
        )
        assert neural.prepared == sequences
        assert ngram.prepared == sequences


class TestTheLogLine:
    def test_it_names_both_models_and_both_weights(self):
        """
        The log line is where a reading's provenance comes from, and an
        interpolated figure is meaningless without the weight -- the
        directory tag is `_rsmix` precisely so the weight is not in the
        path.
        """
        described = scorer(0.3).describe()
        assert "neural" in described and "ngram" in described
        assert "0.3" in described and "0.7" in described
