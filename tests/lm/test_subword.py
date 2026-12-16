"""
The byte-pair encoding the neural language model will be trained on.

**Why the tokeniser is tested this hard for a model that does not yet
exist.** A segmentation decides what a language model's probabilities are
probabilities *of*. If two different words encode to the same pieces they
score identically for ever after, and nothing downstream can notice:
`NbestRescorer` would rank them equal and pick by cost, which looks like
a working rescorer. So the properties here are the ones a WER could
never recover -- invertibility, determinism, and a closed alphabet -- and
they are cheap to assert now and impossible to assert later.

**Tier 1**: pure Python, no torch, no compiled tokeniser. That is the
point of writing BPE here rather than taking `sentencepiece`, which the
module docstring argues; this file is the evidence that the argument cost
nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import string

import pytest

from BenNevis.lm.subword import END, BpeTokeniser, learn_bpe, word_frequencies

#: The corpus's real alphabet, measured on its own 206,507-word lexicon:
#: the 26 letters and an apostrophe, nothing else.
ALPHABET = set(string.ascii_uppercase) | {"'"}

SENTENCES = [
    "THE CAT SAT ON THE MAT",
    "THE CAT ATE THE RAT",
    "DON'T SIT THERE",
] * 40


@pytest.fixture
def tokeniser():
    merges = learn_bpe(word_frequencies(SENTENCES), merges=30)
    return BpeTokeniser(merges, alphabet=ALPHABET)


class TestItCountsTypesRatherThanTokens:
    def test_the_table_is_words_to_counts(self):
        counts = word_frequencies(["A B A", "A"])
        assert counts == {"A": 3, "B": 1}

    def test_it_reads_lazily(self):
        """
        A 1.4GiB corpus must not be held, so the input is an iterable and
        is consumed once.
        """
        consumed = []

        def lines():
            for line in ("A B", "B C"):
                consumed.append(line)
                yield line

        assert word_frequencies(lines()) == {"A": 1, "B": 2, "C": 1}
        assert consumed == ["A B", "B C"]


class TestTheMergesAreLearnedInOrder:
    def test_the_order_is_the_order_learned(self, tokeniser):
        """
        Applying them in any other order is a different segmentation: a
        later merge may consume a symbol an earlier one created, so the
        list is a sequence and not a set.
        """
        assert tokeniser.merges == sorted(
            tokeniser.merges, key=lambda pair: tokeniser._rank[pair]
        )

    def test_the_highest_ranked_pair_merges_first_not_the_leftmost(self):
        """
        **BPE's defining property, and the one all the other tests here
        missed.** A mutation applying merges left to right rather than by
        rank passed every one of them, because the toy corpus's merges do
        not overlap and the two orders agree on it.

        They disagree when an early merge *consumes a symbol* a better
        one needed. With `A B` ranked above `X A`, the word `XAB` must
        become `X` + `AB`: merging the leftmost pair first gives `XA` +
        `B` and the higher-ranked merge never fires. Both are plausible
        segmentations and only one is BPE's, so this is the case the
        implementation has to be pinned on rather than on a corpus.
        """
        tokeniser = BpeTokeniser(merges=[("A", "B"), ("X", "A")], alphabet=set("ABX"))
        assert tokeniser.encode_word("XAB") == ("X", "AB", END), (
            "merges are being applied by position rather than by rank, so "
            "a lower-ranked merge is consuming a symbol a higher-ranked "
            "one needed"
        )

    def test_the_order_matters_in_the_other_direction_too(self):
        # Paired, so a tokeniser that always preferred the *rightmost*
        # pair could not satisfy both.
        tokeniser = BpeTokeniser(merges=[("X", "A"), ("A", "B")], alphabet=set("ABX"))
        assert tokeniser.encode_word("XAB") == ("XA", "B", END)

    def test_a_rare_pair_is_not_merged(self):
        """
        It stops rather than continues: everything rarer is rarer still,
        so the remaining merges would describe typos.
        """
        merges = learn_bpe({"AB": 1}, merges=10, minimum_frequency=2)
        assert merges == []

    def test_it_can_return_fewer_merges_than_asked(self, tokeniser):
        # A short list is the honest answer to "learn 30" on a corpus
        # that does not hold 30 worthwhile merges.
        assert 0 < len(tokeniser.merges) <= 30

    def test_no_merges_is_a_character_tokeniser(self):
        plain = BpeTokeniser(merges=[], alphabet=ALPHABET)
        assert plain.encode_word("CAT") == ("C", "A", "T", END)

    def test_a_negative_count_is_refused(self):
        with pytest.raises(ValueError, match="negative"):
            learn_bpe({"A": 1}, merges=-1)


class TestItIsInvertible:
    """
    The property a WER could never recover.
    """

    @pytest.mark.parametrize(
        "words",
        [
            ["THE"],
            ["THE", "CAT"],
            ["CATS", "ATE"],
            ["DON'T", "SIT", "THERE"],
            ["UNSEEN", "WORDS", "ENCODE", "TOO"],
            ["A"],
            ["ZZZZ"],
        ],
    )
    def test_decode_undoes_encode(self, tokeniser, words):
        assert tokeniser.decode(tokeniser.encode(words)) == words

    def test_two_different_words_do_not_encode_alike(self, tokeniser):
        """
        The failure this file exists for: if they did, the model would
        score them identically and a rescorer would rank them equal, with
        nothing downstream able to notice.
        """
        words = ["CAT", "CATS", "SCAT", "ACT", "AT", "TAC", "CAT'S"]
        seen = {}
        for word in words:
            pieces = tokeniser.encode_word(word)
            assert pieces not in seen, f"{word} and {seen.get(pieces)} collide"
            seen[pieces] = word

    def test_the_end_mark_is_what_makes_it_invertible(self, tokeniser):
        # Without a word boundary in the pieces themselves there is
        # nothing to split on, and "THE CAT" and "THECAT" would be one
        # sequence.
        assert tokeniser.encode(["THE", "CAT"]) != tokeniser.encode(["THECAT"])
        assert any(piece.endswith(END) for piece in tokeniser.encode(["THE"]))


class TestItIsDeterministic:
    def test_the_same_word_encodes_the_same_way_twice(self, tokeniser):
        assert tokeniser.encode_word("CATS") == tokeniser.encode_word("CATS")

    def test_two_tokenisers_from_one_merge_list_agree(self, tokeniser):
        twin = BpeTokeniser(tokeniser.merges, alphabet=ALPHABET)
        for word in ("THE", "CATS", "UNSEEN"):
            assert twin.encode_word(word) == tokeniser.encode_word(word)

    def test_the_vocabulary_is_ordered(self, tokeniser):
        """
        A model's weights are valid only while the indices stay put, which
        is the lesson `k2/tokens.txt` already carries: the decoding graph's
        token table is **read, never recomputed**, because a shifted index
        reads one symbol as another.
        """
        assert tokeniser.vocabulary == sorted(tokeniser.vocabulary)
        twin = BpeTokeniser(tokeniser.merges, alphabet=ALPHABET)
        assert twin.vocabulary == tokeniser.vocabulary
        assert twin.index == tokeniser.index

    def test_every_piece_has_an_index(self, tokeniser):
        for word in ("THE", "CATS", "QUIXOTIC"):
            for piece in tokeniser.encode_word(word):
                assert piece in tokeniser.index


class TestAnUnknownCharacterIsRefused:
    """
    Refused, not mapped: the alphabet is closed and measured.
    """

    def test_a_character_outside_the_alphabet_raises(self, tokeniser):
        with pytest.raises(KeyError, match="alphabet"):
            tokeniser.encode_word("CAT1")

    def test_the_error_names_the_character(self, tokeniser):
        with pytest.raises(KeyError) as raised:
            tokeniser.encode_word("CAFÉ")
        assert "É" in str(raised.value)

    def test_a_sequence_refuses_as_a_whole(self, tokeniser):
        # `NbestRescorer` turns this into "cannot price", which leaves the
        # utterance alone rather than scoring it wrong.
        with pytest.raises(KeyError):
            tokeniser.encode(["THE", "CAT9"])

    def test_the_real_alphabet_is_letters_and_an_apostrophe(self):
        """
        Pinned because the refusal above is only safe if the inventory
        really is closed. Measured on the committed lexicon rather than
        assumed.
        """
        from pathlib import Path

        lexicon = (
            Path(__file__).resolve().parent.parent
            / "golden"
            / "reference"
            / "mini_librispeech"
            / "dict"
            / "lexicon.txt"
        )
        if not lexicon.is_file():
            pytest.skip("mini-librispeech's dictionary is not captured here")
        seen = set()
        words = 0
        for line in lexicon.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields or fields[0].startswith(("<", "!")):
                continue
            words += 1
            seen.update(fields[0])
        assert words > 200000, words
        assert seen == ALPHABET, sorted(seen ^ ALPHABET)


class TestItSurvivesARoundTripToDisc:
    def test_saving_and_loading_preserves_the_encoding(self, tokeniser, tmp_path):
        path = tmp_path / "bpe.json"
        tokeniser.save(path)
        loaded = BpeTokeniser.load(path)
        assert loaded.merges == tokeniser.merges
        assert loaded.vocabulary == tokeniser.vocabulary
        for word in ("THE", "CATS", "QUIXOTIC"):
            assert loaded.encode_word(word) == tokeniser.encode_word(word)

    def test_the_vocabulary_is_derived_rather_than_stored(self, tokeniser, tmp_path):
        """
        So a model's indices cannot disagree with the merges they were
        built from -- the same reason the decoding graph's token table is
        read rather than recomputed.
        """
        import json

        path = tmp_path / "bpe.json"
        tokeniser.save(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert set(data) == {"merges", "alphabet"}, sorted(data)
