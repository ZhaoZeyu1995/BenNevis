"""
`write_oracle` composes five pieces, and getting any of them wrong is quiet.

**Lifted out of `main` to be exercised at all**, which is how the defect
below was found: nothing in tiers 1, 1b or 2 reaches an entry point's
`main` -- that is how the regression in #5 got in -- and running the
function by hand in a shell found, on the first attempt, that it looked a
raw utterance id up in a reference keyed `speaker-utterance`. It matched
**nothing for any utterance**, so every utterance kept its decoded
hypothesis and the oracle WER came out exactly equal to the reading --
which reads as "the n-best list is exhausted and rescoring has nothing
left to win". A failed dictionary lookup presented as a finding, and the
finding it supports is to stop work that is worth doing.

So the two tests that matter here are the key translation and the guard
that refuses an empty lookup. The rest pin the composition: the order,
the file names, and that the figure is read back off the file rather than
from the chosen hypotheses.

Tier 1: `BenNevis.utils.scoring` is standard library and
`BenNevis.decode.pipeline` resolves its k2-dependent submodules lazily,
which is the whole reason a `.trn` can be formatted without k2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

from BenNevis.decode.pipeline import trn_key
from BenNevis.run.decode_k2 import write_oracle

#: Two utterances, each with a candidate the decode did not choose. `u2`
#: comes first in the lists and second in the scp, so the output order is
#: a real question rather than an accident.
ALTERNATIVES = [
    ("u2", [(0.0, ["A", "X"]), (1.0, ["A", "B"])]),
    ("u1", [(0.0, ["C", "D"]), (1.0, ["C", "Q"])]),
]
ENTRIES = [("u1", "ark:1"), ("u2", "ark:2")]
UTT2SPK = {"u1": "spk1", "u2": "spk2"}
REFERENCE = {"spk1-u1": ["C", "D"], "spk2-u2": ["A", "B"]}


class TestTheKeyTranslation:
    def test_it_finds_the_reference_through_the_trn_id(self, tmp_path):
        """
        The defect, pinned. Reverting the translation leaves every
        utterance unreferenced, so the oracle chooses the decoded
        hypothesis everywhere and this reads 1 error rather than 0.
        """
        line = write_oracle(ALTERNATIVES, REFERENCE, ENTRIES, UTT2SPK, tmp_path)
        assert "oracle WER 0.00%" in line
        assert (tmp_path / "hyp.wrd.oracle.trn").read_text(encoding="utf-8") == (
            "C D (spk1-u1)\nA B (spk2-u2)\n"
        )

    def test_it_uses_the_rule_the_trn_is_written_with(self):
        # Not a prefix strip, which is what guessing at this would be:
        # LibriSpeech speakers contain hyphens themselves, so
        # `1272-128104-0000`'s line reads `(1272-128104-1272-128104-0000)`
        # and no amount of splitting recovers the utterance from it.
        assert trn_key("1272-128104-0000", {"1272-128104-0000": "1272-128104"}) == (
            "1272-128104-1272-128104-0000"
        )

    def test_an_utterance_with_no_speaker_still_resolves(self, tmp_path):
        """
        `format_trn` writes `utterance-utterance` where `utt2spk` has
        nothing, so the lookup has to as well -- otherwise an utterance
        the data directory forgot is silently outside the bound.
        """
        line = write_oracle(
            [("u1", [(0.0, ["X"]), (1.0, ["C"])])],
            {"u1-u1": ["C"]},
            [("u1", "ark:1")],
            {},
            tmp_path,
        )
        assert "oracle WER 0.00%" in line


class TestTheGuardAgainstAnEmptyLookup:
    def test_it_refuses_rather_than_reporting_the_reading(self, tmp_path):
        """
        A bound equal to the reading is a legitimate finding and an empty
        lookup is not, and **nothing in the figures tells them apart** --
        so this is refused where it would otherwise be reported.
        """
        with pytest.raises(KeyError) as raised:
            write_oracle(ALTERNATIVES, {"wrong-key": ["C"]}, ENTRIES, UTT2SPK, tmp_path)
        assert "spk2-u2" in str(raised.value), (
            "the message must name the key that was looked for, or the "
            "next reader cannot tell which side is keyed wrongly"
        )

    def test_some_matching_is_enough(self, tmp_path):
        """
        The guard is about *none* matching. A corpus where one utterance
        is missing from the reference is a data problem for `score` to
        refuse with its own message, not a reason to refuse the oracle.
        """
        with pytest.raises(KeyError):
            # `score` refuses it, which is the message worth getting: it
            # names the missing utterance where this guard would only say
            # the lookup was partial.
            write_oracle(
                ALTERNATIVES,
                {"spk1-u1": ["C", "D"]},
                ENTRIES,
                UTT2SPK,
                tmp_path,
            )

    def test_nothing_decoded_is_not_an_empty_lookup(self, tmp_path):
        """
        Zero utterances must not trip a guard about zero matches: a shard
        set that decoded nothing is a different failure and says so
        elsewhere.
        """
        line = write_oracle([], {}, [], {}, tmp_path)
        assert "oracle WER 0.00%" in line


class TestTheComposition:
    def test_the_hypotheses_are_in_the_scps_order(self, tmp_path):
        """
        The WER does not depend on it -- `score` looks every utterance up
        by id -- but every byte of the file does, and a file a human
        diffs against `hyp.wrd.trn` has to be in the same order as it.
        """
        write_oracle(ALTERNATIVES, REFERENCE, ENTRIES, UTT2SPK, tmp_path)
        ids = [
            line[line.index("(") :]
            for line in (tmp_path / "hyp.wrd.oracle.trn")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert ids == ["(spk1-u1)", "(spk2-u2)"]

    def test_it_writes_both_files_under_their_own_names(self, tmp_path):
        write_oracle(ALTERNATIVES, REFERENCE, ENTRIES, UTT2SPK, tmp_path)
        assert (tmp_path / "hyp.wrd.oracle.trn").is_file()
        assert (tmp_path / "results.wrd.oracle.txt").is_file()
        # The names the ledger gate reads are **not** written, which is
        # the property that keeps a bound out of a reading's place.
        assert not (tmp_path / "hyp.wrd.trn").exists()
        assert not (tmp_path / "results.wrd.txt").exists()

    def test_the_figure_is_the_label_and_the_file_agrees_with_the_line(self, tmp_path):
        line = write_oracle(ALTERNATIVES, REFERENCE, ENTRIES, UTT2SPK, tmp_path)
        assert line.startswith("oracle WER ")
        assert (tmp_path / "results.wrd.oracle.txt").read_text(
            encoding="utf-8"
        ) == line + "\n"

    def test_it_can_do_no_worse_than_the_decode(self, tmp_path):
        """
        The property the whole measurement rests on: the decoded
        hypothesis is a member of the list the oracle chooses from, so the
        bound can never be above the reading. Here every list's cheapest
        member is already the reference.
        """
        already_right = [
            ("u1", [(0.0, ["C", "D"]), (1.0, ["X", "Y"])]),
            ("u2", [(0.0, ["A", "B"]), (1.0, ["X", "Y"])]),
        ]
        line = write_oracle(already_right, REFERENCE, ENTRIES, UTT2SPK, tmp_path)
        assert "oracle WER 0.00%" in line


class TestMainActuallyCallsIt:
    """
    **The test the others cannot be.** Deleting `write_oracle`'s single
    call from `main` leaves every test above green while `--oracle` does
    nothing and a dispatch that asked for the measurement reports a
    successful decode without it -- which is the shape `checkout_commit`
    needed its own test for, and the fourth time this project has found
    a complete, tested replacement that nothing called.

    Parsed rather than searched as text, so reformatting cannot break it.
    """

    def tree(self):
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[2] / "BenNevis" / "run" / "decode_k2.py"
        )
        module = ast.parse(source.read_text(encoding="utf-8"))
        return next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )

    def test_main_calls_write_oracle(self):
        import ast

        called = {
            node.func.id
            for node in ast.walk(self.tree())
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "write_oracle" in called, (
            "nothing in main calls write_oracle, so --oracle is accepted "
            "and silently does nothing"
        )

    def test_the_call_is_guarded_by_the_flag(self):
        """
        And the other direction: an unguarded call would read the
        reference on every decode, which is the thing the flag exists to
        make opt-in.
        """
        import ast

        guarded = [
            node
            for node in ast.walk(self.tree())
            if isinstance(node, ast.If)
            and "write_oracle"
            in {
                inner.func.id
                for inner in ast.walk(node)
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
            }
        ]
        assert guarded, "write_oracle is called unconditionally"
        tests = {ast.unparse(node.test) for node in guarded}  # type: ignore[arg-type]
        assert any("oracle" in text for text in tests), tests
