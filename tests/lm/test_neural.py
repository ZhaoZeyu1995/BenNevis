"""
The causal language model and the scorer that prices with it.

**The whole lane is exercised here on a model of a few thousand
parameters**, before 1,437MiB is downloaded or a GPU hour is spent: a
tokeniser is learned, a model is built over its vocabulary, a scorer
prices sequences with it, and `NbestRescorer` re-ranks an n-best list
through that scorer. That ordering is deliberate -- this project spent an
hour of GPU on an experiment that turned out to measure 1e-7, and the
cheaper half of its own rule is to check what something would do before
dispatching it.

What is asserted is never a perplexity, which an untrained model has no
business having. It is the properties a trained model's figures would
*rest* on and that nothing downstream could recover if they were wrong:
that a batch's answer does not depend on how it was batched, that
dropout is off in eval, that a sequence too long is refused rather than
truncated, and that the token table two things must agree on is defined
once.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import string

import pytest

torch = pytest.importorskip("torch")

from BenNevis.lm.neural import (  # noqa: E402
    BOS,
    EOS,
    PAD,
    PIECE_OFFSET,
    NeuralScorer,
    SubwordLanguageModel,
    encode_for_lm,
    vocabulary_size,
)
from BenNevis.lm.subword import BpeTokeniser, learn_bpe, word_frequencies  # noqa: E402

pytestmark = pytest.mark.torch

ALPHABET = set(string.ascii_uppercase) | {"'"}
SENTENCES = ["THE CAT SAT ON THE MAT", "THE CAT ATE THE RAT"] * 50


@pytest.fixture
def tokeniser():
    return BpeTokeniser(
        learn_bpe(word_frequencies(SENTENCES), merges=20), alphabet=ALPHABET
    )


@pytest.fixture
def model(tokeniser):
    torch.manual_seed(0)
    built = SubwordLanguageModel(
        vocabulary=vocabulary_size(tokeniser),
        n_state=32,
        n_head=4,
        n_layer=2,
        n_ctx=64,
    )
    built.eval()
    return built


class TestTheTokenTableIsDefinedOnce:
    """
    Two things turn words into indices -- the training script and the
    scorer -- and an index meaning one piece at training and another at
    scoring produces a model that prices fluent English badly and says
    nothing about why. The decoding graph's token table already carries
    this warning: it is read, never recomputed, because a shift of one
    reads `<blk>` as `<eps>`.
    """

    def test_the_reserved_indices_are_distinct_and_first(self):
        assert {PAD, BOS, EOS} == {0, 1, 2}
        assert PIECE_OFFSET == 3

    def test_the_vocabulary_leaves_room_for_them(self, tokeniser):
        assert vocabulary_size(tokeniser) == len(tokeniser.vocabulary) + 3

    def test_encoding_brackets_the_pieces(self, tokeniser):
        tokens = encode_for_lm(tokeniser, ["THE", "CAT"])
        assert tokens[0] == BOS and tokens[-1] == EOS
        assert all(token >= PIECE_OFFSET for token in tokens[1:-1])

    def test_no_piece_collides_with_a_reserved_index(self, tokeniser):
        tokens = encode_for_lm(tokeniser, ["THE", "CAT", "SAT"])
        assert PAD not in tokens[1:-1]
        assert BOS not in tokens[1:]
        assert EOS not in tokens[:-1]

    def test_an_unknown_character_propagates(self, tokeniser):
        # The rescorer turns this into "leave the utterance alone".
        with pytest.raises(KeyError):
            encode_for_lm(tokeniser, ["CAFÉ"])


class TestTheCostDoesNotDependOnTheBatch:
    """
    The property `decode_archive` had to establish for the decoder, and
    that nothing here would notice if it broke: padding is excluded by
    the sum rather than by a mask, so a short sequence's price is the
    same alone as beside a long one.
    """

    def test_padding_changes_nothing(self, model):
        alone = model.sequence_costs(
            torch.tensor([[BOS, 5, 6, EOS]]), torch.tensor([4]), eos=EOS
        )
        padded = model.sequence_costs(
            torch.tensor([[BOS, 5, 6, EOS, PAD, PAD, PAD]]),
            torch.tensor([4]),
            eos=EOS,
        )
        assert torch.allclose(alone, padded, atol=1e-6)

    def test_a_neighbour_changes_nothing(self, model):
        alone = model.sequence_costs(
            torch.tensor([[BOS, 5, 6, EOS]]), torch.tensor([4]), eos=EOS
        )
        together = model.sequence_costs(
            torch.tensor([[BOS, 5, 6, EOS, PAD], [BOS, 7, 8, 9, EOS]]),
            torch.tensor([4, 5]),
            eos=EOS,
        )
        assert torch.allclose(alone[0], together[0], atol=1e-6)

    def test_the_scorer_agrees_across_batch_sizes(self, model, tokeniser):
        sequences = [("THE", "CAT"), ("THE", "CAT", "SAT"), ("THE", "MAT")]
        prices = []
        for size in (1, 2, 16):
            scorer = NeuralScorer(model=model, tokeniser=tokeniser, batch_size=size)
            scorer.prepare(sequences)
            prices.append([scorer.weight(words) for words in sequences])
        for other in prices[1:]:
            # **Relative, and the first version was absolute at 1e-5,
            # which failed on macOS alone.** A batch is padded to a
            # different width per batch size, so the matmuls run at
            # different shapes and float32 reduces them in a different
            # order. The readings differed by 1.53e-05 on a cost of
            # 106.13 nats -- a relative 1.4e-07, which is **two ULPs**,
            # float32's resolution at that magnitude being 7.6e-06. So
            # the old bound asked two different summation orders to agree
            # to 1.3 ULP.
            #
            # This is the feature gate's third correction arriving here:
            # *an absolute bound on a quantity whose own resolution is
            # coarser than the bound*. 1e-6 relative is some 14 ULPs of
            # slack, and still catches a real error by orders of
            # magnitude -- a padding actually decoded as audio moves a
            # whole token's log probability, which is nats rather than
            # microns.
            #
            # It passed locally on the same architecture under a
            # different torch, which is the standing lesson that a green
            # suite on a developer's machine is not evidence about CI.
            assert other == pytest.approx(prices[0], rel=1e-6)


class TestWhatItRefusesToPrice:
    def test_a_sequence_longer_than_the_context_is_refused(self, tokeniser):
        """
        Refused rather than truncated: a truncated hypothesis would be
        priced as a different sentence, and the rescorer would rank it
        against ones priced whole.
        """
        torch.manual_seed(0)
        narrow = SubwordLanguageModel(
            vocabulary=vocabulary_size(tokeniser),
            n_state=16,
            n_head=2,
            n_layer=1,
            n_ctx=6,
        )
        narrow.eval()
        scorer = NeuralScorer(model=narrow, tokeniser=tokeniser)
        long = tuple(["THE"] * 20)
        scorer.prepare([("THE",), long])
        assert scorer.weight(["THE"]) > 0
        with pytest.raises(KeyError):
            scorer.weight(long)

    def test_the_model_itself_raises_rather_than_truncating(self, model):
        with pytest.raises(ValueError, match="n_ctx"):
            model(torch.zeros((1, model.n_ctx + 1), dtype=torch.long))

    def test_a_sequence_prepare_never_saw_is_an_error(self, model, tokeniser):
        scorer = NeuralScorer(model=model, tokeniser=tokeniser)
        scorer.prepare([("THE", "CAT")])
        with pytest.raises(KeyError, match="prepare"):
            scorer.weight(["THE", "MAT"])

    def test_an_unknown_character_refuses_only_its_own_sequence(self, model, tokeniser):
        # One impossible hypothesis must not stop the shard.
        scorer = NeuralScorer(model=model, tokeniser=tokeniser)
        scorer.prepare([("THE", "CAT"), ("CAFÉ",)])
        assert scorer.weight(["THE", "CAT"]) > 0
        with pytest.raises(KeyError):
            scorer.weight(["CAFÉ"])


class TestDropoutIsOffWhenItShouldBe:
    """
    `scaled_dot_product_attention`'s `dropout_p` is not mode-aware: it
    drops whatever it is given, exactly as `F.dropout`'s `training`
    defaults to True and never consults the module. That defect cost this
    project 0.96 points of WER and made a fixed checkpoint's decode
    irreproducible across runs.
    """

    def test_two_eval_forwards_are_bit_identical(self, model):
        tokens = torch.tensor([[BOS, 5, 6, 7, EOS]])
        first = model(tokens)
        second = model(tokens)
        assert torch.equal(first, second)

    def test_two_training_forwards_are_not(self, model):
        """
        The half that stops a "fix" which deletes the dropout instead of
        conditioning it.
        """
        model.train()
        torch.manual_seed(0)
        tokens = torch.tensor([[BOS, 5, 6, 7, EOS]])
        first = model(tokens)
        second = model(tokens)
        assert not torch.equal(first, second)

    def test_the_scorer_puts_the_model_in_eval(self, model, tokeniser):
        model.train()
        scorer = NeuralScorer(model=model, tokeniser=tokeniser)
        scorer.prepare([("THE", "CAT")])
        assert not model.training, (
            "the scorer trusted the caller's mode; this project has paid "
            "0.96 points of WER for a prediction path that silently trained"
        )


class TestTheModelsShape:
    def test_the_embeddings_are_tied(self, model):
        """
        The output projection is the input table transposed, so a 5,000
        vocabulary at width 512 costs 2.6M parameters once rather than
        twice -- which matters because the whole argument for subwords
        was that the word-level softmax did not fit.
        """
        names = {name for name, _ in model.named_parameters()}
        assert not any("output" in name or "head" in name for name in names), names
        logits = model(torch.tensor([[BOS, 5, EOS]]))
        assert logits.shape[-1] == model.vocabulary

    def test_the_tie_carries_gradient_as_well_as_shape(self, model):
        """
        **The test above cannot see a broken tie, and a mutation proved
        it.** Detaching the embedding in the output projection leaves
        every forward value identical and every shape right, while the
        output side stops training the table -- a subtly worse model that
        nothing downstream would report.

        The discriminator: a vocabulary index that appears in **no input
        token** still receives gradient, because the output projection
        reaches every row of the table. Detached, it receives none.
        """
        absent = model.vocabulary - 1
        tokens = torch.tensor([[BOS, 5, 6, EOS]])
        assert absent not in tokens.tolist()[0], "pick a row the input omits"

        model.zero_grad(set_to_none=True)
        model(tokens).sum().backward()
        gradient = model.embedding.weight.grad
        assert gradient is not None
        assert gradient[absent].abs().sum() > 0, (
            "a vocabulary row the input never used received no gradient, "
            "so the output projection is not tied to the embedding table "
            "-- only its shape is"
        )

    def test_the_initial_logits_are_of_order_one(self):
        """
        **The gate for a defect that a mutation found surviving, and
        that running the trainer found in the first place.** With tied
        embeddings the table *is* the output projection, so its
        initialisation scale sets the logits. `nn.Embedding`'s default of
        one gives an untrained model logits whose spread grows with the
        width -- 5.98, 14.45 and 42.86 at widths 32, 128 and 512 -- so it
        starts wildly overconfident about a vocabulary it has never seen
        and spends its first thousand steps undoing that. The trainer's
        loss sat at 31 nats a token and barely moved.

        At `n_state ** -0.5` the same measurements are 1.06, 1.19 and
        1.65. **The growth is the mechanism and the level is the
        symptom**, so both are asserted: a bound the default exceeds by
        14x at width 512, and the flatness that says why.

        Not gated on the loss at step zero, which is *not* near
        `log(vocabulary)` however well this is scaled: the residual
        stream carries the input embedding, so the tied projection gives
        the current token a large logit on every row and that outlier
        dominates the normaliser.
        """
        spreads = {}
        for width in (32, 512):
            torch.manual_seed(0)
            built = SubwordLanguageModel(
                vocabulary=200, n_state=width, n_head=4, n_layer=2, n_ctx=32
            )
            built.eval()
            with torch.no_grad():
                spreads[width] = float(built(torch.randint(3, 200, (4, 16))).std())

        assert spreads[512] < 4.0, (
            f"initial logits have a standard deviation of {spreads[512]:.2f} "
            f"at width 512; the embedding is initialised too wide and, "
            f"being tied, that is the output projection too"
        )
        assert spreads[512] / spreads[32] < 3.0, (
            f"the logit scale grew {spreads[512] / spreads[32]:.1f}x over a "
            f"16x width, so it is tracking sqrt(n_state) rather than being "
            f"cancelled by the sqrt(n_state) input scaling"
        )

    def test_heads_must_partition_the_width(self, tokeniser):
        with pytest.raises(ValueError, match="divisible"):
            SubwordLanguageModel(
                vocabulary=vocabulary_size(tokeniser), n_state=30, n_head=4
            )

    def test_it_is_causal(self, model):
        """
        Changing a later token must not change an earlier position's
        logits. Without this the model sees its own answer and its
        perplexity is meaningless -- and nothing downstream would say so,
        since a rescorer would simply prefer whatever it preferred.
        """
        first = model(torch.tensor([[BOS, 5, 6, 7, EOS]]))
        changed = model(torch.tensor([[BOS, 5, 6, 9, EOS]]))
        assert torch.allclose(first[0, :3], changed[0, :3], atol=1e-6)
        assert not torch.allclose(first[0, 3], changed[0, 3], atol=1e-6)


@pytest.mark.k2
class TestTheWholeLaneRuns:
    """
    Tokeniser to model to scorer to `NbestRescorer`, on a model of a few
    thousand parameters.

    **This is the point of building the lane before the corpus.** 1,437MiB
    of text and an afternoon of GPU buy a model; they do not buy the
    knowledge that the pieces fit, and if they do not fit the measurement
    is lost rather than cheap. This project has already spent an hour of
    GPU confirming a difference of 1e-7, and the cheaper half of its own
    rule -- check what something would do before dispatching it -- is what
    this class is.
    """

    def test_the_rescorer_re_ranks_through_a_neural_scorer(self, model, tokeniser):
        pytest.importorskip("k2")
        from BenNevis.decode.rescore import NbestRescorer

        lang = _language_directory(tokeniser)
        scorer = NeuralScorer(model=model, tokeniser=tokeniser, name="a tiny LM")
        rescorer = NbestRescorer(
            scorer=scorer, old_arpa=lang / "small.arpa", lang_dir=lang
        )
        chosen = rescorer([("utt", [(1.0, ["THE", "CAT"]), (1.2, ["THE", "MAT"])])])
        assert len(chosen) == 1
        assert chosen[0][0] == "utt"
        assert chosen[0][1] in (["THE", "CAT"], ["THE", "MAT"])
        assert rescorer.counters["rescored"] == 1
        assert rescorer.counters["unscorable"] == 0

    def test_an_unpriceable_hypothesis_leaves_the_utterance_alone(
        self, model, tokeniser
    ):
        pytest.importorskip("k2")
        from BenNevis.decode.rescore import NbestRescorer

        lang = _language_directory(tokeniser)
        scorer = NeuralScorer(model=model, tokeniser=tokeniser)
        rescorer = NbestRescorer(
            scorer=scorer, old_arpa=lang / "small.arpa", lang_dir=lang
        )
        # **`CAT9`, not `CAFÉ`.** The first version used a word the
        # lexicon does not hold, and the *old grammar* declined it before
        # the scorer was ever asked -- so the utterance was left alone for
        # the right reason by the wrong mechanism, and the test passed its
        # first assertion while proving nothing about the scorer. The word
        # has to be one the grammar prices and the tokeniser cannot
        # encode, which a digit gives: the alphabet is letters and an
        # apostrophe.
        chosen = rescorer([("utt", [(1.0, ["THE", "CAT"]), (1.2, ["CAT9"])])])
        assert chosen[0][1] == ["THE", "CAT"], "the decode's own choice must stand"
        assert rescorer.counters["unscorable"] == 1, (
            f"expected the scorer to refuse CAT9; counters say " f"{rescorer.counters}"
        )
        assert rescorer.counters["unpriced"] == 0, (
            "the old grammar declined first, so this does not test the "
            "scorer's refusal at all"
        )
        assert rescorer.counters["rescored"] == 0


def _language_directory(tokeniser):
    """
    A `words.txt` and a grammar covering the fixture's vocabulary.

    The rescorer subtracts the decoding graph's own language-model
    contribution before adding the new model's, so the old grammar has to
    price these sequences whatever the new model is. Built here rather
    than shared with `tests/decode/test_rescore.py`, whose fixture is
    over a different vocabulary.
    """
    import tempfile
    from pathlib import Path

    directory = Path(tempfile.mkdtemp())
    # `CAT9` is here deliberately: a word the grammar can price and the
    # tokeniser cannot encode, which is what the refusal test needs.
    words = ["<eps>", "THE", "CAT", "MAT", "CAT9", "<s>", "</s>", "#0"]
    (directory / "words.txt").write_text(
        "".join(f"{word} {index}\n" for index, word in enumerate(words)),
        encoding="utf-8",
    )
    unigrams = ["THE", "CAT", "MAT", "CAT9", "</s>"]
    lines = ["", "\\data\\", f"ngram 1={len(unigrams) + 1}", "", "\\1-grams:"]
    lines.append("-99\t<s>\t-0.3")
    for word in unigrams:
        lines.append(f"-0.7\t{word}")
    lines += ["", "\\end\\", ""]
    (directory / "small.arpa").write_text("\n".join(lines), encoding="utf-8")
    return directory


class TestLoadingAScorerFromACheckpoint:
    """
    `load_scorer` rebuilds a scorer from what `run/train_lm.py` wrote.

    **The checkpoint is self-contained and that is the property under
    test.** It carries the tokeniser's merges and alphabet beside the
    weights, so a decode need not be told how the model was built or
    which text it was learned from. A piece's index is a row of the
    embedding: pair a model with a tokeniser from a different sample and
    it reads one piece as another, silently, reporting a plausible
    perplexity for nothing -- the `k2/tokens.txt` hazard, which this
    project has already paid for once.
    """

    def _written(self, tmp_path, tokeniser):
        from BenNevis.lm.neural import vocabulary_size

        torch.manual_seed(0)
        model = SubwordLanguageModel(
            vocabulary=vocabulary_size(tokeniser),
            n_state=32,
            n_head=4,
            n_layer=2,
            n_ctx=48,
        )
        path = tmp_path / "lm.pt"
        torch.save(
            {
                "MODEL_STATE": model.state_dict(),
                "SHAPE": {
                    "vocabulary": vocabulary_size(tokeniser),
                    "n_state": 32,
                    "n_head": 4,
                    "n_layer": 2,
                    "n_ctx": 48,
                },
                "TOKENISER": {
                    "merges": [list(pair) for pair in tokeniser.merges],
                    "alphabet": sorted(tokeniser.alphabet),
                },
                "STEPS": 7,
            },
            path,
        )
        return path, model

    def test_it_prices_what_the_saved_model_prices(self, tmp_path, tokeniser):
        """
        The round trip, asserted on the **cost** rather than on the
        weights: equal state dictionaries would not prove the tokeniser
        survived, and the tokeniser is the half that fails silently.
        """
        from BenNevis.lm.neural import NeuralScorer, load_scorer

        path, model = self._written(tmp_path, tokeniser)
        model.eval()
        direct = NeuralScorer(model=model, tokeniser=tokeniser)
        direct.prepare([("THE", "CAT")])

        loaded = load_scorer(path)
        loaded.prepare([("THE", "CAT")])
        assert loaded.weight(["THE", "CAT"]) == pytest.approx(
            direct.weight(["THE", "CAT"]), rel=1e-6
        )

    def test_it_names_the_model_it_loaded(self, tmp_path, tokeniser):
        """
        So a log line says which model priced a WER, the way the ledger
        records which grammar an anchor was measured at.
        """
        from BenNevis.lm.neural import load_scorer

        path, _ = self._written(tmp_path, tokeniser)
        described = load_scorer(path).describe()
        assert "7 steps" in described and str(path) in described

    @pytest.mark.parametrize("section", ["MODEL_STATE", "SHAPE", "TOKENISER"])
    def test_a_checkpoint_missing_a_section_is_refused(
        self, tmp_path, tokeniser, section
    ):
        """
        Refused by name rather than failing inside torch, because the
        thing that produces such a file is a model saved by something
        else and the reader should say so.
        """
        from BenNevis.lm.neural import load_scorer

        path, _ = self._written(tmp_path, tokeniser)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        del saved[section]
        torch.save(saved, path)
        # **`match=` on the section name alone is satisfied by the bare
        # dictionary access, and a mutation proved it**: with the
        # explicit check deleted, `saved["SHAPE"]` raises
        # `KeyError('SHAPE')` and the test passed while the guard was
        # gone. What the guard is *for* is the explanation -- the file
        # that produces this is a model saved by something else, and the
        # reader should be told that rather than shown a key name.
        with pytest.raises(KeyError, match="does not look like") as raised:
            load_scorer(path)
        assert section in str(raised.value)
