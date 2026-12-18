"""
The n-best list's oracle: the ceiling every rescoring result sits under.

`BenNevis.utils.scoring.oracle_choice` answers "how well could *any*
re-ranking of this list have done", by picking the candidate closest to
the reference. The figure it leads to is not a reading of anything -- it
reads the reference -- and these tests pin the four things that would
make it quietly the wrong bound rather than loudly broken:

* it minimises **errors** per utterance, which is what sums to the
  corpus minimum, rather than each utterance's own rate;
* a tie is broken by the decode's own order, so the oracle writes the
  decoded words wherever it cannot do better and a diff against the
  ordinary hypotheses is readable;
* an utterance the reference does not have is **counted** rather than
  scored against an empty reference, which would make every one of its
  words an insertion and report an oracle over a reference that is not
  there;
* and an utterance the search found nothing for keeps its empty
  hypothesis rather than disappearing, which is the silent-drop failure
  this project keeps meeting.

Tier 1: `levenshtein` is standard-library arithmetic and so is this, which
is the whole reason it lives in `scoring` rather than beside the rescorer
that needs k2 to subtract a grammar.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from BenNevis.utils.scoring import oracle_choice, score


def nbest(*candidates):
    """`(cost, words)` pairs, cheapest first, from space-separated text."""
    return [(float(index), text.split()) for index, text in enumerate(candidates)]


class TestItPicksTheClosest:
    def test_a_later_candidate_wins_when_it_has_fewer_errors(self):
        chosen, counters = oracle_choice(
            [("u1", nbest("A B X", "A B C"))],
            {"u1": "A B C".split()},
        )
        assert chosen == [("u1", ["A", "B", "C"])]
        assert counters["improved"] == 1

    def test_the_decoded_hypothesis_stands_when_nothing_beats_it(self):
        chosen, counters = oracle_choice(
            [("u1", nbest("A B C", "X Y Z"))],
            {"u1": "A B C".split()},
        )
        assert chosen == [("u1", ["A", "B", "C"])]
        assert counters["improved"] == 0

    def test_a_tie_keeps_the_decodes_own_order(self):
        # Both candidates are one substitution away, so the error counts
        # are equal and only the order can decide. Taking the last member
        # of a tie would put a different sentence of the same error count
        # in the file and make the diff against `hyp.wrd.trn` unreadable.
        chosen, counters = oracle_choice(
            [("u1", nbest("A B X", "A B Y"))],
            {"u1": "A B C".split()},
        )
        assert chosen == [("u1", ["A", "B", "X"])]
        assert counters["improved"] == 0

    def test_an_insertion_is_an_error_too(self):
        # The insertion-heavy candidate is first, so an oracle counting
        # only substitutions and deletions would score both at nought and
        # the tie-break would hand back the longer one. Insertions are
        # the column this corpus's improvements move *against* -- every
        # deletion recovered has cost a few -- so a bound blind to them
        # would be a bound on the wrong quantity.
        chosen, _ = oracle_choice(
            [("u1", nbest("A B C", "A B"))],
            {"u1": "A B".split()},
        )
        assert chosen == [("u1", ["A", "B"])]

    def test_a_deletion_is_an_error_too(self):
        chosen, _ = oracle_choice(
            [("u1", nbest("A", "A B"))],
            {"u1": "A B".split()},
        )
        assert chosen == [("u1", ["A", "B"])]

    def test_it_bounds_the_decode_over_a_whole_set(self):
        alternatives = [
            ("u1", nbest("A B X", "A B C")),
            ("u2", nbest("D E", "D Q")),
        ]
        reference = {"u1": "A B C".split(), "u2": "D E".split()}
        decoded = {uttid: list(entries[0][1]) for uttid, entries in alternatives}
        chosen, _ = oracle_choice(alternatives, reference)
        oracle = {uttid: words for uttid, words in chosen}
        # The point of the whole exercise, asserted rather than assumed:
        # the oracle can never be worse than the decode, because the
        # decoded hypothesis is a member of the list it chooses from.
        assert score(reference, oracle).errors <= score(reference, decoded).errors
        assert score(reference, oracle).errors == 0


class TestTheCorpusMinimumIsTheSumOfTheUtteranceMinima:
    def test_the_long_utterance_is_not_traded_for_the_short_one(self):
        # **This cannot discriminate a rate-based chooser, and says so.**
        # Within one utterance the denominator is the reference length
        # and does not depend on the candidate, so ranking by errors and
        # ranking by rate are the same ordering -- there is no fixture
        # that separates them. What it does pin is the property that
        # makes choosing each utterance independently correct at all: the
        # corpus figure is the summed errors over the summed words, so a
        # `short` utterance stuck at 1 error of 1 word buys `long`
        # nothing and costs it nothing.
        words = "A B C D E F G H I J".split()
        alternatives = [
            ("long", [(0.0, words[:-1] + ["X"]), (1.0, list(words))]),
            ("short", [(0.0, ["X"]), (1.0, ["Y"])]),
        ]
        reference = {"long": words, "short": ["Z"]}
        chosen, _ = oracle_choice(alternatives, reference)
        assert dict(chosen)["long"] == words
        counts = score(reference, dict(chosen))
        assert counts.errors == 1
        assert counts.reference_words == 11


class TestWhatItRefusesToGuess:
    def test_an_unreferenced_utterance_keeps_the_decoded_hypothesis(self):
        chosen, counters = oracle_choice(
            [("u1", nbest("A B C", "X"))],
            {},
        )
        # Not the single-word candidate, which scoring against an absent
        # reference would have preferred: every word is an insertion, so
        # the shortest hypothesis always "wins" a comparison with nothing.
        assert chosen == [("u1", ["A", "B", "C"])]
        assert counters["unreferenced"] == 1
        assert counters["improved"] == 0

    def test_an_utterance_with_no_hypotheses_survives(self):
        chosen, counters = oracle_choice(
            [("u1", []), ("u2", nbest("A"))],
            {"u1": ["A"], "u2": ["A"]},
        )
        assert chosen == [("u1", []), ("u2", ["A"])]
        assert counters["empty"] == 1
        assert counters["utterances"] == 2

    def test_the_order_given_is_the_order_returned(self):
        alternatives = [(f"u{index}", nbest("A")) for index in range(5)]
        chosen, _ = oracle_choice(
            alternatives, {f"u{index}": ["A"] for index in range(5)}
        )
        assert [uttid for uttid, _ in chosen] == [uttid for uttid, _ in alternatives]


class TestTheCounters:
    def test_they_account_for_every_hypothesis(self):
        alternatives = [
            ("u1", nbest("A", "B", "C")),
            ("u2", nbest("D", "E")),
            ("u3", []),
        ]
        _, counters = oracle_choice(
            alternatives, {"u1": ["A"], "u2": ["E"], "u3": ["F"]}
        )
        assert counters["hypotheses"] == 5
        assert counters["utterances"] == 3
        assert counters["improved"] == 1
        assert counters["empty"] == 1
        assert counters["unreferenced"] == 0
