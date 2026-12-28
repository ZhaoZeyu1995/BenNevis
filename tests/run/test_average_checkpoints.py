"""
Averaging the weights of one training's best epochs.

Tier 1b: checkpoints are written and read with torch.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch

SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "BenNevis"
    / "run"
    / "average_checkpoints.py"
)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("average_checkpoints", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(directory: Path, epoch: int, loss: float, weight, name="weight") -> Path:
    """One checkpoint as `Trainer._save_checkpoint` writes it."""
    path = directory / f"epoch_{epoch}_step_{epoch * 85}_val_loss_{loss:.4f}.pt"
    torch.save(
        {
            "CONFIG": f"epoch: {epoch}",
            "MODEL_STATE": {name: torch.tensor(weight), "count": torch.tensor(epoch)},
            "EPOCH": epoch,
            "STEP": epoch * 85,
            "VALID_LOSS": loss,
            "OPTIMIZER_0": {"lr": 0.1},
            "SCHEDULER_0": {"best": loss},
        },
        path,
    )
    return path


class TestWhichEpochs:
    def test_the_lowest_losses_and_not_the_latest(self, script, tmp_path):
        for epoch, loss in ((8, 2.5), (9, 2.1), (10, 2.3), (11, 2.2)):
            save(tmp_path, epoch, loss, [0.0])
        (tmp_path / "best.pt").write_bytes(b"not an epoch")
        (tmp_path / "avg2.pt").write_bytes(b"not an epoch")
        assert [e.epoch for e in script.best_epochs(tmp_path, 3)] == [9, 11, 10]

    def test_a_negative_loss_is_read(self, script, tmp_path):
        """An MMI loss goes below nought once the model is good enough."""
        for epoch, loss in ((1, 0.2), (2, -0.9), (3, -1.1)):
            save(tmp_path, epoch, loss, [0.0])
        assert [e.epoch for e in script.best_epochs(tmp_path, 2)] == [3, 2]

    def test_the_last_ones_whatever_their_loss(self, script, tmp_path):
        for epoch, loss in ((8, 2.1), (9, 2.2), (10, 2.5), (11, 2.4)):
            save(tmp_path, epoch, loss, [0.0])
        assert [e.epoch for e in script.best_epochs(tmp_path, 3, True)] == [11, 10, 9]

    def test_a_gap_in_the_last_ones_is_refused(self, script, tmp_path):
        """The trainer deletes by loss, so a missing epoch was a bad one."""
        for epoch in (8, 9, 11):
            save(tmp_path, epoch, 2.0, [0.0])
        with pytest.raises(ValueError, match="last 3"):
            script.best_epochs(tmp_path, 3, True)

    def test_too_few_is_refused(self, script, tmp_path):
        """A mean of fewer would be a different measurement, unannounced."""
        save(tmp_path, 1, 2.0, [0.0])
        save(tmp_path, 2, 2.1, [0.0])
        with pytest.raises(ValueError, match="save_top_k"):
            script.best_epochs(tmp_path, 3)

    def test_two_trainings_in_one_directory_are_refused(self, script, tmp_path):
        save(tmp_path, 1, 2.0, [0.0])
        save(tmp_path, 1, 2.1, [0.0])
        with pytest.raises(ValueError, match="two trainings"):
            script.best_epochs(tmp_path, 2)

    def test_averaging_one_is_refused(self, script, tmp_path):
        save(tmp_path, 1, 2.0, [0.0])
        with pytest.raises(ValueError, match="at least 2"):
            script.best_epochs(tmp_path, 1)


class TestTheMean:
    def test_weights_are_averaged_and_counters_are_not(self, script, tmp_path):
        paths = [save(tmp_path, e, 2.0 + e, [float(e), 0.0]) for e in (1, 2, 6)]
        result = script.average(paths)
        assert result["MODEL_STATE"]["weight"].tolist() == [3.0, 0.0]
        assert result["MODEL_STATE"]["weight"].dtype == torch.float32
        assert result["MODEL_STATE"]["count"].item() == 1
        assert result["CONFIG"] == "epoch: 1"

    def test_no_optimiser_state_survives(self, script, tmp_path):
        """It belongs to one epoch, so resuming from it must not be possible."""
        paths = [save(tmp_path, e, 2.0, [0.0]) for e in (1, 2)]
        assert set(script.average(paths)) == {
            "CONFIG",
            "MODEL_STATE",
            "EPOCH",
            "STEP",
            "VALID_LOSS",
        }

    def test_a_different_model_is_refused(self, script, tmp_path):
        paths = [save(tmp_path, 1, 2.0, [0.0]), save(tmp_path, 2, 2.1, [0.0], "other")]
        with pytest.raises(ValueError, match="different model"):
            script.average(paths)


class TestTheCommand:
    def test_it_writes_beside_the_epochs(self, script, tmp_path, capsys):
        for epoch, loss, weight in ((1, 2.0, 1.0), (2, 2.1, 3.0), (3, 9.0, 99.0)):
            save(tmp_path, epoch, loss, [weight])
        assert script.main(["--count", "2", str(tmp_path)]) == 0
        written = torch.load(tmp_path / "avg2.pt", weights_only=True)
        assert written["MODEL_STATE"]["weight"].tolist() == [2.0]
        assert "[1, 2]" in capsys.readouterr().out

    def test_a_refusal_writes_nothing(self, script, tmp_path):
        save(tmp_path, 1, 2.0, [0.0])
        assert script.main(["--count", "2", str(tmp_path)]) == 1
        assert not (tmp_path / "avg2.pt").exists()

    def test_it_reads_the_names_the_trainer_writes(self, script):
        """The pattern and `Trainer`'s f-string are two copies of one format."""
        source = (SCRIPT.parent.parent / "core" / "trainer.py").read_text()
        template = 'f"epoch_{self.epoch:d}_step_{self.step:d}_val_loss_{valid_loss:.4f}'
        assert template in source
        name = f"epoch_{38:d}_step_{3230:d}_val_loss_{2.222347:.4f}.pt"
        assert script.NAME.fullmatch(name)
