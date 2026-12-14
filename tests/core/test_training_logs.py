"""
Tests that a training run says where it is.

A nightly recipe run is ninety minutes inside a container, and the only
window onto it is the job log. Until this was fixed that log was useless:
`tqdm` writes a fresh line on every update when stderr is not a terminal,
so eighty epochs produced thousands of near-identical lines with no epoch
boundaries in them, and a healthy run looked exactly like a hung one. The
author of this repository went to check on a run and reported it stuck; it
was at epoch 68 of 79 and converging.

Two things are pinned here, because both are easy to lose and neither fails
anything when lost:

1. Progress bars disable themselves when stderr is not a terminal.
2. Each epoch logs one line, with the losses and the step count.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import logging
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch

TRAINER = (
    Path(__file__).resolve().parent.parent.parent / "BenNevis" / "core" / "trainer.py"
)


class TestProgressBarsAreQuietOffTerminal:
    def test_every_bar_disables_itself_when_not_a_terminal(self):
        """
        `disable=None` is tqdm's documented way of saying "off unless stderr
        is a terminal". `False` would keep the bar; omitting it defaults to
        `False`, which is what made the logs unreadable.
        """
        text = TRAINER.read_text()
        calls = len(re.findall(r"\btqdm\(", text))
        disabled = len(re.findall(r"disable=None", text))
        assert calls > 0
        assert disabled == calls, (
            f"{calls} tqdm call site(s) but {disabled} with disable=None; a "
            f"bar without it writes a line per update into the CI log"
        )

    def test_a_bar_really_is_disabled_off_terminal(self, monkeypatch):
        """
        Not just that the argument is passed, but that tqdm honours it --
        checked against the installed tqdm rather than assumed.
        """
        import io

        from tqdm import tqdm

        stream = io.StringIO()  # not a tty
        bar = tqdm(total=10, disable=None, file=stream)
        for _ in range(10):
            bar.update(1)
        bar.close()
        assert stream.getvalue() == "", "tqdm wrote to a non-terminal stream"


class TestEachEpochIsLogged:
    def test_fit_logs_one_line_per_epoch(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        """
        The line a reader needs. Without it, a run with the bars disabled
        says nothing at all between starting and finishing.
        """
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=3,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )

        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        lines = [
            record.message
            for record in caplog.records
            if record.message.startswith("Epoch ")
        ]
        # **Two kinds of line an epoch, and the test names both rather
        # than counting them.** It asserted exactly one, which was the
        # whole contract until the epoch gained a timing line -- and a
        # count is the loosest way to state "the log is readable and the
        # loss line is parseable". So the losses are counted as losses,
        # the timings as timings, and anything else beginning "Epoch "
        # fails: a third kind added without a decision is what this
        # guards, since `tqdm` off-terminal once wrote thousands.
        losses = [line for line in lines if "train loss" in line]
        timings = [line for line in lines if " timing:" in line]
        assert len(losses) == 3, losses
        assert len(timings) == 3, timings
        assert len(losses) + len(timings) == len(lines), lines
        assert losses[0].startswith("Epoch 1/3:")
        assert losses[-1].startswith("Epoch 3/3:")

    def test_the_line_carries_the_losses_and_the_step(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        line = next(r.message for r in caplog.records if r.message.startswith("Epoch "))
        assert "train loss" in line
        assert "valid loss" in line
        assert "step" in line
        # A number for each, so the line is informative rather than decorative.
        assert len(re.findall(r"\d+\.\d{6}", line)) == 2


class TestMemoryIsLoggedEachEpoch:
    """
    The reading that three SIGKILLs went without.

    A `ctc` run on mini-librispeech was killed three times on a 15.6GiB
    runner with the trainer at 9.3GiB, and the log said nothing about what
    was holding it -- so the next run had to be spent on measuring rather
    than on the WER it was dispatched for. These pin the line, because an
    indicator nothing asserts is one that disappears in a refactor and is
    missed only on the next long run.
    """

    def test_fit_logs_a_memory_line_per_epoch_and_a_baseline(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=2,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )

        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        lines = [
            record.message
            for record in caplog.records
            if record.message.startswith("memory")
        ]
        # One before training plus one per epoch: the baseline is what the
        # first epoch's growth is measured against.
        assert len(lines) == 3, lines
        assert "before training" in lines[0]
        assert "after epoch 1" in lines[1]
        assert "after epoch 2" in lines[2]

    def test_the_line_carries_a_resident_size(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        """A reading without a number is decoration."""
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        line = next(
            r.message for r in caplog.records if r.message.startswith("memory after")
        )
        assert re.search(r"objects \d+", line), line
        # Asserted against what this platform can actually report, so that
        # the line is pinned to carry a number wherever one exists rather
        # than being excused everywhere. `rss_bytes` covers Linux, macOS
        # and Windows, so in practice this is the number.
        from BenNevis.utils.memory import rss_bytes

        if rss_bytes() is None:
            assert "rss unavailable" in line, line
        else:
            assert re.search(r"rss \d+MiB", line), line


class TestTheHeapIsTrimmedEachEpoch:
    """
    The remedy, which is also the measurement that found it.

    Nothing in the trainer leaks. Run 45554764613 ended epoch 1 at
    6030MiB and epoch 2 at 6645MiB, and `malloc_trim(0)` took both back
    to the same 1058MiB -- releasing 4972MiB and then 5588MiB. The growth
    was free heap glibc had not returned to the kernel, which it will not
    do of its own accord for a block in a secondary arena.

    So the trim belongs in `fit` rather than only in the indicator, and
    these pin the two properties that matter. It must happen **once an
    epoch**, because the bound on the resident size is one epoch's worth
    of allocation. And it must happen on **every rank**, because only
    rank 0 logs: a four-rank run where three never gave the heap back
    would be the same failure with three quarters of the evidence
    missing.
    """

    def test_fit_trims_once_an_epoch(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        calls = []
        monkeypatch.setattr(
            "BenNevis.utils.memory.trim_malloc", lambda: calls.append(True) or True
        )
        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=3,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)
        # Three epochs, three trims. The baseline reading before training
        # does not trim: there is nothing to give back yet, and a trim
        # there would make the first epoch's growth unreadable.
        assert len(calls) == 3, calls

    def test_a_rank_that_does_not_log_still_trims(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        calls = []
        monkeypatch.setattr(
            "BenNevis.core.trainer.trim_malloc", lambda: calls.append(True) or True
        )
        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=2,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        # The one-rank group makes this rank 0, so pretend otherwise: the
        # point is the branch that never reaches a log line.
        trainer.gpu_id = 1
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)
        assert len(calls) == 2, calls
        assert not [r for r in caplog.records if r.message.startswith("memory")]


class TestTheEpochSaysWhereItsTimeWent:
    """
    The counters that closed a 40% hole in the arithmetic.

    `tools/profile/train_step_probe.py` puts a training step at 106.6ms
    on a T4 at this recipe's batch, and 448 of those is 48 seconds
    against epochs measured at **81** -- so about 40% of an epoch was
    outside the thing every optimisation of this lane has aimed at, and
    nothing measured it. Data loading, validation and the per-epoch
    `malloc_trim` all live in that gap.

    **These tests pin the accounting, not the figures.** A timing is a
    timing; what can be asserted is that the epoch reports one, that the
    counters separate waiting from computing, and that the loss line --
    which `tools/kaggle/train.py` selects on and the ledger's curve is
    read out of -- was not widened to carry them.
    """

    def test_a_trained_epoch_records_its_timing(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        timing = trainer.last_epoch_timing
        assert timing, "the epoch recorded no timing"
        for key in ("waiting", "computing", "batches"):
            assert key in timing, key
        assert timing["batches"] > 0
        assert timing["computing"] > 0
        assert timing["waiting"] >= 0

    def test_the_wait_is_really_the_dataloaders(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        """
        A deliberately slow loader, because `waiting >= 0` is satisfied
        by a counter that is never advanced.

        That is what the first version of the test above asserted, and
        deleting the accumulation passed it -- the fixture's dataset is
        in memory, so the real wait is microseconds and indistinguishable
        from zero. **A test of a timer has to make the thing it times
        take time.** Fifty milliseconds a batch against a four-dimensional
        toy model's forward is three orders of magnitude, so this is a
        discrimination rather than a race.
        """
        import time as timing_module

        from omegaconf import OmegaConf

        class Slow:
            """The loader, with a stall before each batch."""

            def __init__(self, inner, delay):
                self.inner = inner
                self.delay = delay

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def __iter__(self):
                for item in self.inner:
                    timing_module.sleep(self.delay)
                    yield item

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(Slow(loader, 0.05), valid)

        timing = trainer.last_epoch_timing
        assert timing["waiting"] > timing["computing"], (
            f"a loader stalled 50ms a batch reported {timing['waiting']:.4f}s "
            f"waiting against {timing['computing']:.4f}s computing, so the "
            f"wait is not being accumulated"
        )
        assert timing["waiting"] >= 0.05 * timing["batches"] * 0.8, timing

    def test_a_trainer_that_has_not_trained_has_a_shape(self, trainer_factory):
        # Empty rather than absent, so a caller reads a shape and not an
        # AttributeError -- the `num_batches` lesson from the samplers,
        # where declaring the attribute alone was not enough but having
        # none at all was worse.
        assert trainer_factory().last_epoch_timing == {}

    def test_the_loss_line_was_not_widened(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        """
        Two things parse that line, so the timing goes beside it.
        """
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        losses = [
            record.message
            for record in caplog.records
            if record.message.startswith("Epoch ") and "train loss" in record.message
        ]
        assert len(losses) == 1, losses
        for word in ("computing", "waiting", "validating"):
            assert word not in losses[0], (
                f"the loss line now carries {word!r}; tools/kaggle/train.py "
                f"selects on this line and the ledger's curve is read out "
                f"of it"
            )

    def test_the_timing_line_separates_waiting_from_computing(
        self, process_group, dataset_for_logs, tmp_path, monkeypatch, caplog
    ):
        from omegaconf import OmegaConf

        monkeypatch.setenv("WANDB_MODE", "disabled")
        trainer, loader, valid = dataset_for_logs(
            tmp_path,
            max_epochs=1,
            config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
        )
        with caplog.at_level(logging.INFO):
            trainer.fit(loader, valid)

        timings = [
            record.message
            for record in caplog.records
            if record.message.startswith("Epoch ") and " timing:" in record.message
        ]
        assert len(timings) == 1, timings
        for word in ("computing", "waiting on data", "validating", "a step"):
            assert word in timings[0], f"{word!r} missing from {timings[0]!r}"


class TestTheClockIsTheHighResolutionOne:
    """
    `time.monotonic` is ~15.6ms granular on Windows, and these intervals
    are shorter than that.

    This arrived as a tier 1b failure on `windows-latest` alone:
    `computing` measured **exactly 0.0** against a toy model whose step is
    under a millisecond, while every other platform reported a positive
    figure. `perf_counter` is the highest-resolution clock available on
    every platform, and `train_step_probe.py` already used it -- the
    trainer did not, and the difference is invisible anywhere but
    Windows.

    Pinned as a rule about the module rather than about one call, because
    the next timer added here would have the same problem and the same
    single-platform symptom.
    """

    def test_the_trainer_times_with_perf_counter(self):
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent.parent.parent
            / "BenNevis"
            / "core"
            / "trainer.py"
        ).read_text(encoding="utf-8")
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("#")
        )
        assert "time.monotonic" not in code, (
            "the trainer times an interval with time.monotonic, whose "
            "granularity on Windows is about 15.6ms -- longer than the "
            "intervals here, which then read as exactly zero"
        )
        assert "time.perf_counter" in code, (
            "the trainer no longer times anything, so the epoch cannot "
            "say where its time went"
        )

    def test_the_detector_would_see_the_defect(self):
        # Paired, so a scan that matched nothing could not make the test
        # above vacuous -- the shape `tests/ci/test_posix_paths.py` needs.
        sample = "        started = time.monotonic()\n"
        code = "\n".join(
            line for line in sample.splitlines() if not line.lstrip().startswith("#")
        )
        assert "time.monotonic" in code
