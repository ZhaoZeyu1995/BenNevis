"""
Tests for combining transcripts by voting.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

from BenNevis.utils.scoring import read_trn
from BenNevis.utils.voting import align, vote

SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "BenNevis"
    / "run"
    / "vote_transcripts.py"
)


def voted(*transcripts):
    return " ".join(vote([transcript.split() for transcript in transcripts]))


@pytest.mark.parametrize(
    "transcripts, expected",
    (
        (("the cat sat",), "the cat sat"),
        (("the cat sat", "the cat sat", "the cat sat"), "the cat sat"),
        # One system's substitution, insertion and deletion are outvoted,
        # whichever system made it.
        (("the bat sat", "the cat sat", "the cat sat"), "the cat sat"),
        (("the cat sat", "the big cat sat", "the cat sat"), "the cat sat"),
        (("the big cat sat", "the cat sat", "the cat sat"), "the cat sat"),
        (("the cat sat", "the cat sat", "cat sat"), "the cat sat"),
        (("cat sat", "the cat sat", "the cat sat"), "the cat sat"),
        # Each system wrong once, in a different place.
        (("a cat sat down", "the hat sat down", "the cat sat"), "the cat sat down"),
        # A repeated word is two slots and not one.
        (("no no no", "no no no", "no"), "no no no"),
        # A tie goes to the earliest system.
        (("the cat", "the bat"), "the cat"),
        (("the bat", "the cat"), "the bat"),
        # Silence from some or all of them.
        (("", "", ""), ""),
        (("", "", "cat"), ""),
        (("", "the cat", "the cat"), "the cat"),
        (("the cat", "", ""), ""),
    ),
)
def test_the_majority_wins(transcripts, expected):
    assert voted(*transcripts) == expected


def test_a_later_system_keeps_its_place_after_silence():
    """
    Two silent systems and then two that agree is a tie of two against
    two, so it takes counting the silent ones to give it to silence.
    """
    assert voted("", "", "cat", "cat") == ""
    assert voted("", "", "cat", "cat", "cat") == "cat"


def test_every_slot_holds_one_entry_a_system():
    slots = [["the"], ["cat"], ["sat"]]
    for number, words in enumerate(("a cat", "the big cat sat down"), start=2):
        slots = align(slots, words.split())
        assert {len(slot) for slot in slots} == {number}
    # Nothing is lost or reordered on the way.
    for system, words in enumerate(("the cat sat", "a cat", "the big cat sat down")):
        assert [slot[system] for slot in slots if slot[system]] == words.split()


def test_different_words_in_one_place_share_a_slot():
    """
    Dearer than two gaps, a substitution would never be chosen: each word
    would take a slot of its own and neither would be voted against.
    """
    assert align([["the"], ["cat"], ["sat"]], ["the", "bat", "sat"]) == [
        ["the", "the"],
        ["cat", "bat"],
        ["sat", "sat"],
    ]


def test_a_word_joins_the_slot_no_system_left_empty():
    """Leaving out what another system left out is agreement, so it is free."""
    assert align([["no", "no"], ["no", None]], ["no"]) == [
        ["no", "no", "no"],
        ["no", None, None],
    ]


def test_no_systems_are_refused():
    with pytest.raises(ValueError):
        vote([])


class TestTheEntryPoint:
    @pytest.fixture
    def main(self):
        spec = importlib.util.spec_from_file_location("vote_transcripts", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.main

    @staticmethod
    def write(path, *lines):
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        return str(path)

    def test_it_scores_and_writes_the_vote(self, main, tmp_path, capsys):
        ref = self.write(tmp_path / "ref", "the cat (s-1)", "sat down (s-2)")
        systems = [
            self.write(tmp_path / "a", "the bat (s-1)", "sat down (s-2)"),
            # Another order, since utterances are matched by name.
            self.write(tmp_path / "b", "sat (s-2)", "the cat (s-1)"),
            self.write(tmp_path / "c", "the cat (s-1)", "sat down (s-2)"),
        ]
        out = tmp_path / "out"
        assert main(["--reference", ref, "--output", str(out), *systems]) == 0
        assert read_trn(out) == read_trn(Path(ref))
        lines = capsys.readouterr().out.splitlines()
        assert lines[0].startswith("WER 25.00%  [1/4 words, 1 sub, 0 del, 0 ins]")
        assert lines[-1].startswith("WER 0.00%  [0/4 words")

    def test_a_missing_utterance_is_refused(self, main, tmp_path):
        ref = self.write(tmp_path / "ref", "a (s-1)", "b (s-2)")
        short = self.write(tmp_path / "a", "a (s-1)")
        assert main(["--reference", ref, short]) == 1
