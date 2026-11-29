"""
Tests for how the Kaggle training kernel uses the session it was given.

A free Kaggle session grants **two T4s**, and the first mini-librispeech
run here trained on `cuda:0` alone -- because the recipes default to
`ngpu=1`, which is right for a repository where no CI tier has a GPU at
all and wrong for the one place that has two. Half of a scarce free
resource sat idle for 38 minutes, and nothing failed, which is why this
is pinned rather than remembered.

What these tests can reach without a GPU is the **argument list**, and
that is where the mistake was made: `--ngpu` was never passed, so the
recipe's own default applied. The lesson is the one `--compress` left --
a harness that drives an external tool should have its argv asserted
where the flag is built, not only in the run that pays for it.

Tier 1: the kernel imports nothing but the standard library at module
level, and the commands are pure functions.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest


class TestItUsesEveryGpuTheSessionGave:
    """
    `NGPU = 0` means "all of them", and 0 is the committed default.
    """

    def test_the_default_asks_for_everything(self, kernel):
        assert kernel.NGPU == 0

    def test_a_positive_setting_is_honoured(self, kernel, monkeypatch):
        """
        One rank is still wanted sometimes: it is the setting that makes
        a loss curve comparable with the single-rank CI run's.
        """
        monkeypatch.setattr(kernel, "NGPU", 1)
        assert kernel.ranks() == 1
        monkeypatch.setattr(kernel, "NGPU", 2)
        assert kernel.ranks() == 2

    def test_it_never_asks_for_no_ranks(self, kernel):
        """
        `torchrun --nproc_per_node=0` is not a run that trains slowly, it
        is a run that does not start -- and a CPU session reports no CUDA
        devices at all, which is the case that produces the zero.
        """
        assert kernel.ranks() >= 1

    def test_it_counts_the_devices_rather_than_guessing(self, kernel, monkeypatch):
        """
        Two T4s today; a session with one, or four, must not be assumed.
        Faked, because no tier of CI has a GPU -- the same reason the
        device-selection tests fake the availability probes.
        """
        monkeypatch.setattr(kernel, "NGPU", 0)
        fake = type("torch", (), {"cuda": type("cuda", (), {})()})()
        fake.cuda.device_count = lambda: 4
        monkeypatch.setitem(__import__("sys").modules, "torch", fake)
        assert kernel.ranks() == 4


class TestTheCommandsCarryTheRankCount:
    """
    The flag that was missing, asserted where it is built.
    """

    def test_training_passes_the_rank_count(self, kernel):
        command = kernel.training_command(2)
        assert "--ngpu" in command
        assert command[command.index("--ngpu") + 1] == "2"

    def test_prediction_passes_the_rank_count(self, kernel):
        command = kernel.predict_command(2)
        assert "--ngpu" in command
        assert command[command.index("--ngpu") + 1] == "2"

    @pytest.mark.parametrize("builder", ("training_command", "predict_command"))
    def test_neither_hardcodes_one_rank(self, kernel, builder):
        """
        The mutation that reintroduces the defect: a literal "1" where
        the count belongs passes every test that only checks the flag is
        present.
        """
        command = getattr(kernel, builder)(2)
        assert command[command.index("--ngpu") + 1] != "1"

    def test_training_asks_for_the_stage_it_means(self, kernel):
        """
        Stage 5 alone. Stage 4 builds the decoding graphs with OpenFST,
        which the image has not got, and `run.sh`'s range is contiguous
        -- so a `--stop_stage` past 5 would fail in stage 4 rather than
        skip it.
        """
        command = kernel.training_command(1)
        assert command[command.index("--stage") + 1] == "5"
        assert command[command.index("--stop_stage") + 1] == "5"

    def test_prediction_reads_the_training_language_directory(self, kernel):
        """
        `data/lang_<topo>` from stage 3, not `data/lang_test_tgsmall_...`
        from stage 4: nothing in prediction reads the grammar, and
        requiring stage 4 would require OpenFST.
        """
        command = kernel.predict_command(1)
        assert f"data/lang_{kernel.TOPOS}" in command
        assert not any("lang_test" in part for part in command)
