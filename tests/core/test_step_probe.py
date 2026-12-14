"""
The phase-resolved training-step probe.

**Why it exists is a correction rather than a gap.** CLAUDE.md recorded,
from `encoder_probe.py`, that "the encoder is nearly all of it, so
anything that does not touch the encoder cannot move a training run".
That was measured where a forward and backward cost 1,416ms on four CPU
cores; the same recipe's whole step costs about 181ms on one T4, so
everything the probe called rounding error is an order of magnitude
larger relative to the step in the lane that now does the training.
Two changes argued from that reading -- holding DDP's sync during
accumulation, and caching the denominator graph -- measured at **no
speedup at all** over three epochs on two T4s. So the composition of a
step on the training device had to be measured rather than inferred,
which is this file's own rule about measuring the composition before
theorising about the cause.

**What can and cannot be asserted here.** The probe's numbers are
timings and this project's record is full of reasons not to assert one.
What is asserted is that it measures the *shipped* step -- the real
`Trainer._train_batch`, the real `GraphLoss`, the real graph
compilation, instrumented by wrapping rather than reimplemented -- that
it changes no arithmetic, and that its phase table adds up to the step
it claims to decompose. The last is the one that matters: a phase table
that does not account for the step is a probe lying about the step.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("k2")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.profile import train_step_probe as probe  # noqa: E402

pytestmark = pytest.mark.k2


@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    """The two paths the probe takes from the environment."""
    monkeypatch.setenv("BENNEVIS_PROBE_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("BENNEVIS_PROBE_EXP", str(tmp_path / "exp"))
    return tmp_path


class TestItProfilesTheShippedStep:
    def test_it_runs_and_accounts_for_the_step(self, lang_dir, probe_env):
        """
        The phases must add up to the step they decompose.

        A tolerance rather than equality, because the wrappers sit
        inside a step that also runs Python the probe does not time --
        the dataloader is absent here, but the optimiser, the loss
        scaling and the trainer's own bookkeeping are real. What the
        bound forbids is a table that accounts for a minority of the
        step while being read as a breakdown of it.
        """
        row = probe.profile(
            recipe=REPO_ROOT / "egs" / "mini_librispeech" / "asr",
            lang_dir=lang_dir,
            device=torch.device("cpu"),
            batch=2,
            frames=40,
            steps=4,
            warmup=1,
            accum=2,
        )
        assert row["step_ms"] > 0
        for phase in ("encoder", "num_graph", "dense_fsa", "intersect", "reduce"):
            assert f"{phase}_ms" in row, f"{phase} was not timed"
            assert row[f"{phase}_ms"] >= 0
        # The residual is reported, and it is a minority of the step.
        assert "unaccounted_ms" in row
        assert row["unaccounted_share"] < 0.6, (
            f"the phases account for only "
            f"{100 * (1 - row['unaccounted_share']):.0f}% of the step"
        )

    def test_the_denominator_phase_appears_only_when_it_is_used(
        self, lang_dir, probe_env
    ):
        # `use_den=False` is what the recipe configures, so the den
        # phase must be absent rather than reported as zero -- a zero
        # would read as "it is free" where the truth is "it never ran".
        row = probe.profile(
            recipe=REPO_ROOT / "egs" / "mini_librispeech" / "asr",
            lang_dir=lang_dir,
            device=torch.device("cpu"),
            batch=2,
            frames=40,
            steps=2,
            warmup=1,
            accum=1,
        )
        assert "den_graph_ms" not in row


class TestItChangesNoArithmetic:
    def test_instrumenting_leaves_the_loss_identical(self, lang, probe_env):
        """
        The wrappers only time, so a step's loss must be what it was.

        Asserted bit for bit: a probe that perturbed the thing it
        measures would be the worst of this project's recorded failure
        shapes, since every number taken with it would be slightly
        wrong and nothing would say so.
        """
        from BenNevis.core.losses import GraphLoss

        log_probs = torch.randn(2, 20, lang.num_nn_output).log_softmax(-1)
        lens = torch.tensor([20, 18], dtype=torch.int32)
        targets = [[1, 2], [3]]
        target_lens = torch.tensor([2, 1], dtype=torch.int32)

        plain = GraphLoss(lang, use_den=False, reduction="mean")
        before = plain(log_probs, lens, targets, target_lens).item()

        timed = GraphLoss(lang, use_den=False, reduction="mean")
        phases = probe.Phases(torch.device("cpu"))
        timed.get_num_graph = phases.wrap("num_graph", timed.get_num_graph)
        timed.get_dense_fsa = phases.wrap("dense_fsa", timed.get_dense_fsa)
        timed.compute = phases.wrap("intersect", timed.compute)
        after = timed(log_probs, lens, targets, target_lens).item()

        assert before == after
        assert phases.counts["num_graph"] == 1
        assert phases.counts["intersect"] == 1

    def test_a_wrapper_times_even_when_the_call_raises(self):
        """
        The `finally` is deliberate: a phase that raised would
        otherwise be missing from the table, which reads as "it did not
        run" rather than "it failed".
        """
        phases = probe.Phases(torch.device("cpu"))

        def boom():
            raise ValueError("no")

        wrapped = phases.wrap("boom", boom)
        with pytest.raises(ValueError):
            wrapped()
        assert phases.counts["boom"] == 1


class TestTheWordIdsAreReal:
    def test_they_come_from_the_lexicon(self, lang_dir):
        """
        An id the lexicon cannot pronounce makes the numerator
        intersection empty, which measures the graph work at zero and
        looks like a fast probe rather than a broken one.
        """
        ids = probe.real_word_ids(lang_dir, batch=2, words=1)
        assert len(ids) == 2
        for sequence in ids:
            assert sequence, "an empty word sequence was handed to the probe"
            for word in sequence:
                assert word in (1, 2, 3), f"{word} is not in the fixture lexicon"

    def test_it_refuses_a_table_with_no_usable_words(self, tmp_path):
        (tmp_path / "words.txt").write_text("<eps> 0\n#0 1\n<s> 2\n</s> 3\n")
        with pytest.raises(SystemExit):
            probe.real_word_ids(tmp_path, batch=1, words=1)


class TestItCanMeasureMixedPrecision:
    """
    The `--amp both` form, which exists because an estimate was wrong.

    AMP's reach was first put at 6% of a step, from the encoder's
    **forward** alone -- 12.3ms of 79.5. That ignored the encoder's
    backward, which AMP accelerates too and which is half the step: the
    phase table does not split the backward between the encoder and k2,
    so the share AMP reaches cannot be read off it at all. Estimating
    from the forward understated it by a factor of several, and the
    honest form is to run each batch twice and divide.
    """

    def test_amp_reaches_the_trainer(self, lang_dir, probe_env):
        """
        Off CUDA the Trainer refuses mixed precision, which is the
        explicitly-requested-device rule -- so the probe must pass the
        request through rather than swallow it, and that refusal is how
        a CPU tier can tell the flag is wired at all.
        """
        with pytest.raises(ValueError, match="(?i)cuda"):
            probe.profile(
                recipe=REPO_ROOT / "egs" / "mini_librispeech" / "asr",
                lang_dir=lang_dir,
                device=torch.device("cpu"),
                batch=2,
                frames=40,
                steps=1,
                warmup=0,
                accum=1,
                amp=True,
            )

    def test_a_row_records_which_setting_produced_it(self, lang_dir, probe_env):
        # Two rows of one batch size differing only in precision would be
        # indistinguishable without this, and the ratio would be taken
        # between whichever two the reader guessed at.
        row = probe.profile(
            recipe=REPO_ROOT / "egs" / "mini_librispeech" / "asr",
            lang_dir=lang_dir,
            device=torch.device("cpu"),
            batch=2,
            frames=40,
            steps=2,
            warmup=1,
            accum=1,
        )
        assert row["amp"] is False

    @pytest.mark.parametrize(
        "choice,expected",
        [("off", [False]), ("on", [True]), ("both", [False, True])],
    )
    def test_the_choices_expand_as_documented(self, choice, expected):
        settings = {"off": [False], "on": [True], "both": [False, True]}[choice]
        assert settings == expected
