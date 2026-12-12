"""
Reading only the n-grams a fixed set of sentences can ask for.

**Why this exists.** Rescoring against LibriSpeech's unpruned 3-gram is
the largest single gain available to this project's WER -- Kaldi's own
chain figures go 10.64% to 7.17% on that change of grammar alone -- and
the model is 2.2GB of ARPA text. Composing it into a decoding graph
exceeds a 16GiB runner, and so does holding it in Python dictionaries,
eight decoding shards over.

The way out is that scoring a *fixed* list of hypotheses consults only a
few n-grams per word: the back-off rule asks for `(history, word)` and
then for each shorter suffix, paying each history's back-off weight. So
the keys a thousand utterances' worth of n-best lists can touch are a
few hundred thousand of tens of millions.

The standard here is agreement with the whole model, read by the parser
that already has a test of its own. Anything else would be a second
implementation of the back-off rule to compare against the first.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

from BenNevis.lm.arpa import (
    LOG10_TO_NAT,
    ArpaModel,
    needed_ngrams,
    read_arpa,
    read_arpa_header,
    read_arpa_subset,
)

#: A 3-gram with gaps in it, so the back-off rule is exercised rather
#: than bypassed: `A B C` has no trigram, `C` has no bigram after `B`,
#: and every history carries a back-off weight worth paying.
ARPA = """\\data\\
ngram 1=6
ngram 2=5
ngram 3=2

\\1-grams:
-99 <s> -0.400
-1.100 </s>
-0.700 A -0.250
-0.800 B -0.350
-0.900 C -0.150
-2.300 <UNK> -0.050

\\2-grams:
-0.300 <s> A -0.200
-0.450 <s> B -0.300
-0.600 A B -0.180
-0.750 B A -0.220
-1.000 A </s>

\\3-grams:
-0.200 <s> A B
-0.350 A B A

\\end\\
"""

#: Sentences chosen so that each takes a different route through the
#: rule: a trigram hit, a trigram miss that backs off once, and one that
#: backs off twice.
SENTENCES = [
    ["A", "B", "A"],
    ["A", "B", "C"],
    ["C", "C"],
    ["B", "A"],
    ["A"],
]


@pytest.fixture
def arpa(tmp_path):
    path = tmp_path / "lm.arpa"
    path.write_text(ARPA, encoding="utf-8")
    return path


class TestTheHeader:
    def test_it_reads_the_counts(self, arpa):
        assert read_arpa_header(arpa) == {1: 6, 2: 5, 3: 2}

    def test_it_stops_before_the_body(self, tmp_path):
        """
        **The point of it is that it does not read the body**, and the
        only way to assert that is to give it a body it could not read.
        `read_arpa` raises on this file; the header does not care.
        """
        path = tmp_path / "broken.arpa"
        path.write_text(
            "\\data\\\nngram 1=1\n\n\\1-grams:\nthis is not an entry at all\n",
            encoding="utf-8",
        )
        assert read_arpa_header(path) == {1: 1}
        with pytest.raises(ValueError):
            read_arpa(path)

    def test_a_file_with_no_counts_is_refused(self, tmp_path):
        path = tmp_path / "empty.arpa"
        path.write_text("\\data\\\n\\end\\\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no ngram counts"):
            read_arpa_header(path)


class TestTheSubsetScoresLikeTheWholeModel:
    @pytest.mark.parametrize("sentence", SENTENCES)
    def test_one_sentence_at_a_time(self, arpa, sentence):
        whole = read_arpa(arpa)
        subset = read_arpa_subset(arpa, needed_ngrams([sentence], whole.order))
        assert subset.weight(sentence) == pytest.approx(
            whole.weight(sentence), abs=1e-12
        )
        # The premise, or the agreement above would be a comparison of a
        # model with itself: the subset must really be a subset.
        assert len(subset.entries) < len(whole.entries)

    def test_all_of_them_at_once(self, arpa):
        whole = read_arpa(arpa)
        subset = read_arpa_subset(arpa, needed_ngrams(SENTENCES, whole.order))
        for sentence in SENTENCES:
            assert subset.weight(sentence) == pytest.approx(
                whole.weight(sentence), abs=1e-12
            )

    def test_the_subset_is_small(self, arpa):
        """
        A set of keys that happened to be everything would make every
        other test here pass while measuring nothing.
        """
        whole = read_arpa(arpa)
        wanted = needed_ngrams([["A"]], whole.order)
        assert len(wanted) < len(whole.entries)

    def test_an_empty_request_keeps_nothing_but_the_order(self, arpa):
        subset = read_arpa_subset(arpa, set())
        assert subset.entries == {}
        assert subset.order == 3


class TestTheOrderIsTheFilesOwn:
    """
    **The back-off rule truncates a history to the model's order**, so a
    subset holding no trigram would be read as a bigram model and would
    skip a back-off weight it should have paid. That is a wrong score of
    a plausible size, which is this project's most expensive shape of
    defect.
    """

    def test_a_subset_with_no_trigram_still_says_three(self, arpa):
        # `B A` has no trigram in this file -- the only two are
        # `<s> A B` and `A B A` -- so the subset for it holds none.
        subset = read_arpa_subset(arpa, needed_ngrams([["B", "A"]], 3))
        assert not any(len(key) == 3 for key in subset.entries)
        assert subset.order == 3

    def test_and_scores_as_the_whole_model_does(self, arpa):
        whole = read_arpa(arpa)
        sentence = ["B", "A"]
        subset = read_arpa_subset(arpa, needed_ngrams([sentence], whole.order))
        assert subset.weight(sentence) == pytest.approx(
            whole.weight(sentence), abs=1e-12
        )
        # And a model told it is a bigram gets a *different* answer, which
        # is what makes the declared order load-bearing rather than tidy.
        pretend = ArpaModel(entries=subset.entries, counts=subset.counts)
        assert pretend.order == 2
        assert pretend.weight(sentence) != pytest.approx(
            whole.weight(sentence), abs=1e-6
        )

    def test_a_whole_model_still_takes_its_order_from_its_entries(self, arpa):
        assert read_arpa(arpa).declared_order is None
        assert read_arpa(arpa).order == 3


class TestWhatTheRuleWillAskFor:
    def test_it_includes_the_back_off_histories(self, arpa):
        """
        The weight of a back-off lives on the **history's own** entry, so
        a request that asked only for the windows would read every
        back-off as zero. Checked by taking those keys away again and
        seeing the score move.
        """
        whole = read_arpa(arpa)
        sentence = ["A", "B", "C"]
        wanted = needed_ngrams([sentence], whole.order)
        correct = read_arpa_subset(arpa, wanted)
        assert correct.weight(sentence) == pytest.approx(whole.weight(sentence))
        # `("A", "B")` is wanted **only** as a history: no word of this
        # sentence is scored against it, and its suffixes are already
        # there as windows. So taking it away takes away exactly one
        # back-off weight -- the one paid because `A B C` is not in the
        # file -- and the score must move by it.
        assert ("A", "B") in wanted
        without = read_arpa_subset(arpa, wanted - {("A", "B")})
        assert ("A",) in without.entries, "the unigrams are still there"
        # **And it moves the cheap way**, which is the half worth
        # knowing: `backoff_of` reads a missing entry as 0.0, and this
        # file's weight for `A B` is -0.180, so losing it makes the
        # sentence look *better* by 0.180 base-ten logs. A sparse read
        # that forgot the histories would flatter every hypothesis it
        # scored, in proportion to how much it had forgotten.
        moved = without.weight(sentence) - correct.weight(sentence)
        assert moved == pytest.approx(-0.180 * LOG10_TO_NAT, abs=1e-9), moved

    def test_it_bounds_the_history_by_the_order(self):
        wanted = needed_ngrams([["A", "B", "C", "D"]], 2)
        assert all(len(key) <= 2 for key in wanted), sorted(wanted)

    def test_the_sentence_boundaries_are_asked_for(self):
        wanted = needed_ngrams([["A"]], 3)
        assert ("<s>", "A") in wanted
        assert ("<s>", "A", "</s>") in wanted or ("A", "</s>") in wanted

    @pytest.mark.parametrize("order", [0, -1])
    def test_an_order_below_one_is_refused(self, order):
        with pytest.raises(ValueError, match="at least one"):
            needed_ngrams([["A"]], order)
