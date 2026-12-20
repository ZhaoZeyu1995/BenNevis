"""
A subword model has a per-word probability, and this is where it is.

**The fact that makes per-word interpolation exact rather than
apportioned.** `BpeTokeniser.encode` concatenates `encode_word` over the
words, so a word's pieces are a *contiguous block* of the encoded
sentence and the product of their conditional probabilities is exactly
that word's probability given the words before it. Nothing is smoothed,
split or redistributed -- the quantity already exists and the only
question is where its terms are.

**The gate is that the terms sum to the sentence cost**, which is the
figure every reading in CLAUDE.md was taken against. It holds by
construction rather than by agreement: `sequence_logprobs` is
`token_logprobs` summed, so a decomposition that did not add up would
mean the sum itself had changed. Asserted anyway, because "by
construction" is a claim about code that can be edited.

**And the end of the sentence is its own term.** The model predicts
`</s>` after the last piece, exactly as an n-gram predicts it after the
last word, so both decompositions are `len(words) + 1` long and the two
line up position for position. Folded into the final word, a mixture
would pair a word against a word-and-an-end -- quietly, since every
length would still agree.

Tier 1b: torch, no k2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch

from BenNevis.lm.neural import (  # noqa: E402
    EOS,
    PAD,
    NeuralScorer,
    SubwordLanguageModel,
    encode_for_lm,
    encode_for_lm_spans,
)
from BenNevis.lm.subword import BpeTokeniser, learn_bpe  # noqa: E402

#: Chosen so that the merge budget leaves several words split into more
#: than one piece: a fixture where every word is a single piece would
#: exercise the grouping not at all, which is the defect this file is
#: mostly about.
FREQUENCIES = {
    "RESCORING": 9,
    "RESCORE": 7,
    "SCORING": 6,
    "SCORE": 5,
    "A": 11,
    "THE": 10,
}


@pytest.fixture(scope="module")
def tokeniser():
    merges = learn_bpe(FREQUENCIES, merges=12)
    return BpeTokeniser(merges=merges, alphabet=sorted(set("".join(FREQUENCIES))))


@pytest.fixture(scope="module")
def scorer(tokeniser):
    torch.manual_seed(20261220)
    model = SubwordLanguageModel(
        vocabulary=len(tokeniser.index) + 4,
        n_state=32,
        n_head=2,
        n_layer=2,
        n_ctx=64,
        dropout=0.0,
        attention_dropout=0.0,
    )
    return NeuralScorer(model=model, tokeniser=tokeniser, batch_size=3)


#: Several lengths, and more sequences than one batch holds, so the
#: grouping is exercised across batch boundaries where the padded width
#: differs.
SEQUENCES = [
    ("A",),
    ("THE", "SCORE"),
    ("RESCORING", "THE", "SCORE"),
    ("A", "RESCORE", "ON", "THE", "SCORING"),
    ("THE",),
]


@pytest.fixture(scope="module")
def prepared(scorer):
    scorer.prepare(sorted(set(SEQUENCES)))
    return scorer


class TestTheFixtureSplitsWords:
    def test_some_word_takes_more_than_one_piece(self, tokeniser):
        """
        **Paired with the tests below so they cannot pass vacuously.**
        Grouping one piece per word is the identity, so a fixture whose
        words are all single pieces would check nothing about the
        grouping at all.
        """
        counts = {
            word: len(tokeniser.encode_word(word))
            for word in ("RESCORING", "SCORING", "RESCORE", "A")
        }
        assert max(counts.values()) > 1, counts

    def test_the_spans_are_the_piece_counts(self, tokeniser):
        words = ["RESCORING", "THE", "SCORE"]
        tokens, spans = encode_for_lm_spans(tokeniser, words)
        assert spans == [len(tokeniser.encode_word(word)) for word in words]
        # `<s>` and `</s>` are not words and are not in the spans.
        assert sum(spans) + 2 == len(tokens)

    def test_the_tokens_are_what_the_scorer_prices(self, tokeniser):
        """
        The two encoders must not drift: one is what `prepare` batches
        and the other is what the spans describe.
        """
        words = ["A", "RESCORE", "ON", "THE", "SCORING"]
        tokens, _ = encode_for_lm_spans(tokeniser, words)
        assert tokens == encode_for_lm(tokeniser, words)


class TestTheDecompositionAddsUp:
    @pytest.mark.parametrize("words", SEQUENCES)
    def test_the_terms_sum_to_the_sentence_cost(self, prepared, words):
        """
        **The gate.** Relative rather than absolute, because the two
        sums are float32 reductions in different orders -- torch's over
        a row and Python's over a list -- and CLAUDE.md records that an
        absolute bound on a quantity whose own resolution is coarser
        than the bound is a correction this project has already made
        three times.
        """
        per_word = prepared.word_costs(list(words))
        assert sum(per_word) == pytest.approx(prepared.weight(list(words)), rel=1e-6)

    @pytest.mark.parametrize("words", SEQUENCES)
    def test_there_is_one_term_per_word_plus_the_end(self, prepared, words):
        assert len(prepared.word_costs(list(words))) == len(words) + 1

    def test_every_term_is_a_cost(self, prepared):
        """
        Positive, since these are negative log probabilities -- a
        grouping that read past its own sequence would pick up the
        zeroed padding and show up here as a nought.
        """
        for words in SEQUENCES:
            assert all(cost > 0.0 for cost in prepared.word_costs(list(words)))


class TestTheGroupingIsTheTokenisersOwn:
    def test_a_words_term_is_its_pieces_summed(self, prepared, tokeniser):
        """
        **Checked against the per-token costs directly**, so the
        grouping is compared with the model's own output rather than
        with a second copy of the grouping. This is the assertion that
        would catch an off-by-one in the span arithmetic, which every
        length check above would pass.
        """
        words = ["RESCORING", "THE", "SCORE"]
        tokens, spans = encode_for_lm_spans(tokeniser, words)
        batch = torch.tensor([tokens], dtype=torch.long)
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        with torch.no_grad():
            per_token = (-prepared.model.token_logprobs(batch, lengths))[0].tolist()
        got = prepared.word_costs(words)
        at = 0
        for position, span in enumerate(spans):
            assert got[position] == pytest.approx(
                sum(per_token[at : at + span]), rel=1e-6
            ), position
            at += span
        # And the last term is the end-of-sentence position alone.
        assert got[-1] == pytest.approx(per_token[at], rel=1e-6)
        assert at == len(tokens) - 2, "the pieces did not cover the sequence"


class TestTokenLogprobsIsTheSummandOfTheSentence:
    def test_the_row_sum_is_the_sequence_logprob(self, prepared, tokeniser):
        """
        The refactor's own invariant: `sequence_logprobs` is defined as
        this summed, so they agree to the bit rather than to a
        tolerance.
        """
        tokens = encode_for_lm(tokeniser, ["A", "RESCORE", "ON", "THE", "SCORING"])
        batch = torch.tensor([tokens], dtype=torch.long)
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        with torch.no_grad():
            assert torch.equal(
                prepared.model.token_logprobs(batch, lengths).sum(dim=1),
                prepared.model.sequence_logprobs(batch, lengths),
            )

    def test_padding_contributes_nought(self, prepared, tokeniser):
        """
        So a row may be summed or sliced without consulting `lengths`
        again, which is what the grouping relies on -- and what keeps a
        batch's answer independent of how it was batched.
        """
        short = encode_for_lm(tokeniser, ["A"])
        long = encode_for_lm(tokeniser, ["RESCORING", "THE", "SCORE"])
        width = len(long)
        batch = torch.full((2, width), PAD, dtype=torch.long)
        batch[0, : len(short)] = torch.tensor(short, dtype=torch.long)
        batch[1] = torch.tensor(long, dtype=torch.long)
        lengths = torch.tensor([len(short), width], dtype=torch.long)
        with torch.no_grad():
            rows = prepared.model.token_logprobs(batch, lengths)
        assert torch.equal(
            rows[0, len(short) - 1 :], torch.zeros(width - len(short))
        ), rows[0]
        assert not torch.equal(rows[0, : len(short) - 1], torch.zeros(len(short) - 1))


class TestItRefusesWhatItCannotPrice:
    def test_a_sequence_prepare_never_saw(self, prepared):
        with pytest.raises(KeyError, match="was not given to prepare"):
            prepared.word_costs(["RESCORING", "RESCORING", "RESCORING"])

    def test_a_word_outside_the_alphabet(self, scorer, tokeniser):
        """
        The same refusal `weight` gives, since an impossible hypothesis
        is impossible at both granularities -- and the rescorer catches
        `KeyError` to leave that utterance alone.
        """
        fresh = NeuralScorer(model=scorer.model, tokeniser=tokeniser, batch_size=3)
        fresh.prepare([("A",), ("<UNK>",)])
        assert fresh.word_costs(["A"])
        with pytest.raises(KeyError, match="cannot be priced"):
            fresh.word_costs(["<UNK>"])
        with pytest.raises(KeyError, match="cannot be priced"):
            fresh.weight(["<UNK>"])


def test_the_end_of_sentence_token_is_what_is_priced_last(prepared, tokeniser):
    """
    Not a piece: the last term must be `</s>`'s own position, which is
    what lines the two models up. Checked by reading the token the final
    position predicts.
    """
    tokens, spans = encode_for_lm_spans(tokeniser, ["THE", "SCORE"])
    assert tokens[sum(spans) + 1] == EOS
