"""
The WER gate's own two helpers, which both had defects.

**A gate is code, and these are the parts of it that stopped meaning
anything.** `tests/recipes/test_recipe_wer.py` runs only where a recipe
has left output behind -- tier 3, once a night at best -- so its
*helpers* were exercised by nothing that runs on a push, and two
regressions got in together:

**It named stage 10's directory exactly, and a default renamed it.**
`run.sh` writes `dec_k2_${x}${cb_tag}${as_tag}${rs_tag}`, so making
`rescore_lm` default to `tglarge` in #219 moved the output to
`dec_k2_dev_clean_2_rstglarge`. The gate looked for
`dec_k2_dev_clean_2`, missed, fell through to Kaldi's hypotheses and
**scored the wrong decoder** -- passing once by luck and then failing a
run whose own output was well inside the ledger. The same shape as
`"G.fst" in name` matching `LG.fst.txt`, from the other direction: there
a substring matched too much, here an exact name matched too little.

**And it judged an unrescorable reading against a rescored ceiling.**
`decode-faster` keeps no lattice and so cannot rescore at all, while
`max_wer` became the anchor plus an allowance over a *rescored* figure
-- a ceiling that decoder can never reach. Run 49671337331 failed on
31.74% from `decode-faster` against 31.5 sized for 28.56%.

Both are mine, from #219, and both are tier 1 now.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GATE = REPO_ROOT / "tests" / "recipes" / "test_recipe_wer.py"


@pytest.fixture(scope="module")
def gate():
    """
    The gate module, compiled from its source text.

    Compiled rather than imported for the reason the probe tests give:
    `SourceFileLoader` validates `__pycache__` on size and modification
    time, and a mutation can change neither.
    """
    spec = importlib.util.spec_from_file_location("wer_gate", GATE)
    module = importlib.util.module_from_spec(spec)
    exec(compile(GATE.read_text(encoding="utf-8"), str(GATE), "exec"), module.__dict__)
    return module


def plant(root: Path, directory: str, inner: str) -> Path:
    """Write a hypothesis file where a decode would have left one."""
    path = root / directory / inner / "hyp.wrd.trn"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("word (utt-1)\n", encoding="utf-8")
    return path


class TestItFindsTheOutputWhateverItIsTagged:
    def test_a_rescored_directory_is_found(self, gate, tmp_path):
        """
        The defect itself: this is the name #219 started producing.
        """
        experiment = tmp_path / "exp" / "conformer-ctc"
        planted = plant(experiment, "dec_k2_dev_clean_2_rstglarge", gate.K2_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found.get("python") == planted, found

    def test_an_untagged_directory_is_still_found(self, gate, tmp_path):
        # The name every reading before #219 was taken from, which must
        # not stop working.
        experiment = tmp_path / "exp" / "conformer-ctc"
        planted = plant(experiment, "dec_k2_dev_clean_2", gate.K2_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found.get("python") == planted

    def test_a_sweep_yields_the_most_tuned(self, gate, tmp_path):
        """
        Stage 10 can write several directories in one run -- the closure
        beam and acoustic scale sweeps both tag their own -- and an
        arbitrary one would make the gated number depend on filesystem
        order.
        """
        experiment = tmp_path / "exp" / "conformer-ctc"
        plant(experiment, "dec_k2_dev_clean_2", gate.K2_DECODE_DIR)
        last = plant(experiment, "dec_k2_dev_clean_2_rstglarge", gate.K2_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found["python"] == last, found

    def test_another_recognition_sets_directory_is_not_taken(self, gate, tmp_path):
        """
        The hazard the first version of this fix introduced.

        A bare `dec_k2_{test_set}*` glob matches a *different* set whose
        name begins with this one, so gating `test` would have scored
        `test_clean`'s hypotheses -- one set's WER judged on another's
        output, which is the "wrong rather than broken" shape every path
        defect in this repository has taken. The remainder after the
        set's name must be stage 10's own tags and nothing else.
        """
        experiment = tmp_path / "exp" / "conformer-ctc"
        plant(experiment, "dec_k2_test_clean", gate.K2_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "test")
        assert "python" not in found, (
            f"gating 'test' took {found.get('python')}, which belongs to "
            f"'test_clean'"
        )

    @pytest.mark.parametrize(
        "suffix, matched",
        [
            ("", True),
            ("_rstglarge", True),
            ("_cb24", True),
            ("_as1.4", True),
            ("_cb24_as1.4_rstglarge", True),
            ("_clean", False),
            ("_clean_2", False),
            ("_kaldigraph", False),
        ],
    )
    def test_the_tag_vocabulary_is_the_recipes(self, gate, tmp_path, suffix, matched):
        """
        Both directions, because a pattern that matched everything would
        satisfy the positive cases and a pattern that matched nothing
        would satisfy the negative ones.
        """
        experiment = tmp_path / "exp" / "conformer-ctc"
        plant(experiment, f"dec_k2_dev_clean_2{suffix}", gate.K2_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert ("python" in found) is matched, (suffix, found)

    def test_kaldis_output_is_still_found(self, gate, tmp_path):
        experiment = tmp_path / "exp" / "conformer-ctc"
        planted = plant(experiment, "dec_dev_clean_2", gate.KALDI_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found.get("kaldi") == planted

    def test_both_are_reported_when_both_exist(self, gate, tmp_path):
        # Which is what lets the gate prefer ours and keep Kaldi's as the
        # cross-check rather than as a fallback.
        experiment = tmp_path / "exp" / "conformer-ctc"
        plant(experiment, "dec_k2_dev_clean_2_rstglarge", gate.K2_DECODE_DIR)
        plant(experiment, "dec_dev_clean_2", gate.KALDI_DECODE_DIR)
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert set(found) == {"python", "kaldi"}

    def test_nothing_is_invented(self, gate, tmp_path):
        found = gate.decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found == {}


class TestItGatesTheModelThatWasDecoded:
    """
    Run 50675751001 decoded `conformer-large` and the gate looked in
    `exp/conformer-ctc`, the ledger's model, so a finished decode was
    reported as a failure.
    """

    LEDGER = {"model": "conformer"}

    def test_the_dispatched_model_is_used(self, gate, monkeypatch):
        monkeypatch.setenv("BENNEVIS_RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setenv("BENNEVIS_MODEL", "conformer-large")
        assert gate.model_for("mini_librispeech", self.LEDGER) == "conformer-large"

    @pytest.mark.parametrize("value", [None, "", " "])
    def test_no_dispatched_model_means_the_ledgers(self, gate, monkeypatch, value):
        # The workflow passes an empty string when the input is unset.
        monkeypatch.setenv("BENNEVIS_RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.delenv("BENNEVIS_MODEL", raising=False)
        if value is not None:
            monkeypatch.setenv("BENNEVIS_MODEL", value)
        assert gate.model_for("mini_librispeech", self.LEDGER) == "conformer"

    def test_another_corpus_keeps_its_own(self, gate, monkeypatch):
        monkeypatch.setenv("BENNEVIS_RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setenv("BENNEVIS_MODEL", "conformer-large")
        assert gate.model_for("yesno", {"model": "rnnp"}) == "rnnp"

    def planted(self, gate, monkeypatch, tmp_path, hypothesis):
        """A finished `conformer-large` decode, and a ledger to gate it."""
        import json

        experiment = tmp_path / "exp" / "conformer-large-ctc"
        out = plant(experiment, "dec_k2_dev_clean_2_rsmixw", gate.K2_DECODE_DIR)
        out.write_text(f"{hypothesis} (s-1)\n", encoding="utf-8")
        reference = experiment / "pred_dev_clean_2" / "ref.wrd.trn"
        reference.parent.mkdir(parents=True)
        reference.write_text("A B C D (s-1)\n", encoding="utf-8")
        ledger = tmp_path / "ledger.json"
        entry = {"max_wer": 30.0, "measured_wer": 28.0}
        ledger.write_text(
            json.dumps(
                {
                    "model": "conformer",
                    "test_set": "dev_clean_2",
                    "reference_words": 4,
                    "topologies": {"ctc": entry},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("BENNEVIS_RECIPE", "egs/mini_librispeech/asr")
        monkeypatch.setenv("BENNEVIS_MODEL", "conformer-large")
        monkeypatch.setattr(gate, "recipe_for", lambda corpus: tmp_path)
        return ledger

    def test_both_gates_read_its_output(self, gate, monkeypatch, tmp_path):
        ledger = self.planted(gate, monkeypatch, tmp_path, "A B C X")
        gate.test_wer_is_within_the_ledger("mini_librispeech", ledger, "ctc")
        gate.test_the_reference_word_count_is_the_one_recorded(
            "mini_librispeech", ledger, "ctc"
        )

    def test_it_is_still_held_to_the_ceiling(self, gate, monkeypatch, tmp_path):
        ledger = self.planted(gate, monkeypatch, tmp_path, "A B X X")
        with pytest.raises(AssertionError, match="50.00%"):
            gate.test_wer_is_within_the_ledger("mini_librispeech", ledger, "ctc")


class TestTheCeilingMatchesTheDecoder:
    LEDGER = {
        "measured": {"rescore_lm": "tglarge"},
        "topologies": {
            "ctc": {"max_wer": 31.5, "measured_wer": 28.56, "kaldi_wer": 30.6}
        },
    }

    def test_our_own_reading_is_held_to_max_wer(self, gate):
        ceiling, note = gate.ceiling_for(self.LEDGER, "ctc", "python")
        assert ceiling == 31.5
        assert note == ""

    def test_kaldis_reading_is_held_to_its_own_figure_plus_the_allowance(self, gate):
        """
        2.94 points over `kaldi_wer`, which is the same allowance the
        anchor gets -- not a wider one, and not a ceiling it cannot
        reach.
        """
        ceiling, note = gate.ceiling_for(self.LEDGER, "ctc", "kaldi")
        assert ceiling == pytest.approx(30.6 + (31.5 - 28.56))
        assert "cannot rescore" in note
        # The run that found this: 31.74% now passes, where 31.5 failed.
        assert 31.74 <= ceiling

    def test_it_still_gates_a_collapsed_kaldi_decode(self, gate):
        # The point is a comparable ceiling, not no ceiling.
        ceiling, _ = gate.ceiling_for(self.LEDGER, "ctc", "kaldi")
        assert 40.0 > ceiling, "a decode-faster at 40% must still fail"

    def test_an_unrescored_anchor_leaves_kaldi_on_max_wer(self, gate):
        """
        The other half: before #219 the anchor did not rescore and the
        two decoders were directly comparable, so the exception must not
        apply and widen a gate that was fine.
        """
        ledger = {
            "measured": {"rescore_lm": None},
            "topologies": {
                "ctc": {"max_wer": 33.0, "measured_wer": 30.05, "kaldi_wer": 30.6}
            },
        }
        ceiling, note = gate.ceiling_for(ledger, "ctc", "kaldi")
        assert ceiling == 33.0
        assert note == ""

    def test_a_ledger_with_no_measured_block_is_tolerated(self, gate):
        ledger = {"topologies": {"ctc": {"max_wer": 1.29, "measured_wer": 0.43}}}
        ceiling, _ = gate.ceiling_for(ledger, "ctc", "kaldi")
        assert ceiling == 1.29


class TestTheSupersededToleranceIsBounded:
    """
    The half of the relaxation that keeps it a gate.

    `test_every_superseded_reading_is_worse_than_the_anchor` admits a
    reading that beats the anchor by less than the recorded training
    spread -- because a change taken for speed at parity leaves a better
    superseded reading behind, and 0.21 points against a measured 1.26
    is not evidence of anything wrong.

    **The bound was claimed in a comment and tested by nothing.** A
    mutation replacing it with 99.0 passed every test in the suite: the
    relaxation was exercised, its limit was not. These assert the
    derivation itself.
    """

    @pytest.fixture(scope="module")
    def gate(self):
        import importlib.util

        path = REPO_ROOT / "tests" / "recipes" / "test_ledger.py"
        spec = importlib.util.spec_from_file_location("ledger_gate", path)
        module = importlib.util.module_from_spec(spec)
        exec(
            compile(path.read_text(encoding="utf-8"), str(path), "exec"),
            module.__dict__,
        )
        return module

    def test_it_is_the_recorded_spread(self, gate):
        assert gate.superseded_tolerance({"spread": {"points": 1.26}}) == 1.26

    def test_a_ledger_with_no_spread_admits_nothing(self, gate):
        """
        yesno records no spread, and its superseded readings must still
        be held to the unrelaxed rule -- the relaxation is a consequence
        of having measured the noise, not a general licence.
        """
        assert gate.superseded_tolerance({}) == 0.0
        assert gate.superseded_tolerance({"spread": None}) == 0.0

    def test_it_is_not_a_constant(self, gate):
        # The mutation that survived: a hardcoded tolerance passes every
        # test about the relaxation while admitting any reading at all.
        wide = gate.superseded_tolerance({"spread": {"points": 0.01}})
        narrow = gate.superseded_tolerance({"spread": {"points": 2.5}})
        assert wide != narrow, (
            "the tolerance does not follow the recorded spread, so it "
            "admits a superseded reading however far it beats the anchor"
        )
        assert wide == 0.01 and narrow == 2.5
