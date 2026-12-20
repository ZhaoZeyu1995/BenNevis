"""
`ArpaModel.word_weights` is `weight`'s summand, not a second reading.

**The point of the decomposition is that it cannot disagree with the
total.** `score` already accumulates one `logprob(history, word)` per
position, so splitting the accumulation out is a rearrangement; a
per-word probability computed some other way could drift from the
sentence figure every interpolated reading was taken against and nothing
else would notice. So the gate here is the identity, on sentences chosen
to exercise what the back-off rule does differently per position.

Tier 1: `BenNevis.lm.arpa` is standard library.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

from BenNevis.lm import read_arpa

#: A 2-gram with back-off weights, so that some positions are scored by
#: a bigram and others by backing off to a unigram -- the two paths
#: through `logprob`, which a model with no back-off would not exercise.
ARPA = """\\data\\
ngram 1=6
ngram 2=3

\\1-grams:
-1.0\t<s>\t-0.3
-1.0\t</s>
-0.6\tA\t-0.2
-0.7\tB\t-0.1
-2.0\tC\t-0.4
-3.0\tD

\\2-grams:
-0.2\t<s> A
-0.3\tA B
-0.5\tB C

\\end\\
"""

#: `A B` is bigram all the way; `A C` has to back off at the second
#: position; `D` is a unigram with no back-off of its own; and the empty
#: sentence is `</s>` alone, which is the position a decomposition is
#: most likely to drop.
SENTENCES = [
    [],
    ["A"],
    ["A", "B"],
    ["A", "C"],
    ["A", "B", "C"],
    ["D", "A"],
    ["C", "D", "B", "A"],
]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("arpa") / "t.arpa"
    path.write_text(ARPA, encoding="utf-8")
    return read_arpa(path)


class TestTheDecompositionAddsUp:
    @pytest.mark.parametrize("words", SENTENCES, ids=lambda w: "_".join(w) or "empty")
    def test_the_terms_sum_to_the_sentence_weight(self, model, words):
        """
        Exactly, to float64: both sides add the same `logprob` terms, so
        a tolerance here would be hiding a difference rather than
        allowing for one.
        """
        assert sum(model.word_weights(words)) == pytest.approx(
            model.weight(words), rel=1e-12, abs=1e-12
        )

    @pytest.mark.parametrize("words", SENTENCES, ids=lambda w: "_".join(w) or "empty")
    def test_there_is_one_term_per_word_plus_the_end(self, model, words):
        assert len(model.word_weights(words)) == len(words) + 1


class TestTheTermsAreTheRightTerms:
    def test_each_term_is_that_word_given_the_words_before_it(self, model):
        """
        Compared against `logprob` directly rather than against a second
        copy of the loop: this is what catches a history that was not
        extended, which every sum and length check above would pass on a
        unigram-only sentence and which would make the whole sentence
        unigram-scored.
        """
        from BenNevis.lm.arpa import BOS, EOS, LOG10_TO_NAT

        words = ["A", "B", "C"]
        got = model.word_weights(words)
        history = (BOS,)
        for position, word in enumerate(words):
            assert got[position] == pytest.approx(
                -model.logprob(history, word) * LOG10_TO_NAT, rel=1e-12
            ), position
            history = history + (word,)
        assert got[-1] == pytest.approx(
            -model.logprob(history, EOS) * LOG10_TO_NAT, rel=1e-12
        )

    def test_the_history_really_is_extended(self, model):
        """
        **The paired check, so the test above cannot pass vacuously.**
        If `A B` and `B` were scored the same the comparison would hold
        for a model that ignored its history entirely, so this asserts
        the bigram and the unigram differ.
        """
        from BenNevis.lm.arpa import BOS

        assert model.logprob((BOS, "A"), "B") != model.logprob((BOS,), "B")

    def test_a_backed_off_position_costs_more_than_its_bigram(self, model):
        """
        `A C` has no bigram and `A B` does, so the second position of
        the first is dearer -- which is the other path through `logprob`
        and therefore the other thing this decomposition has to carry
        per position.
        """
        assert model.word_weights(["A", "C"])[1] > model.word_weights(["A", "B"])[1]

    def test_every_term_is_a_cost(self, model):
        for words in SENTENCES:
            assert all(cost > 0.0 for cost in model.word_weights(words))
