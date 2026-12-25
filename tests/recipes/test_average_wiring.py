"""
mini-librispeech's `--average`, by running stages 5 and 6 with stubs.

Tier 1: `torchrun`, the averaging script and `predict.sh` only record how
they were called.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs/mini_librispeech/asr/run.sh"
SCRIPT = REPO_ROOT / "BenNevis/run/average_checkpoints.py"

needs_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)


def stages() -> str:
    """The recipe from where the checkpoint is chosen to the end of stage 6."""
    text = RECIPE.read_text(encoding="utf-8")
    return text[text.index("\ncheckpoint=best.pt") : text.index("if want_stage 7;")]


def run(tmp_path: Path, average: int, hydra_opts: str = "", topos: str = "ctc"):
    (tmp_path / "run").mkdir(exist_ok=True)
    for name in ("average_checkpoints.py", "predict.sh"):
        stub = tmp_path / "run" / name
        stub.write_text(f'#!/bin/bash\necho "{name} $*" >> calls\n')
        stub.chmod(0o755)
    setup = f"""
want_stage() {{ [ "$1" = 5 ] || [ "$1" = 6 ]; }}
torchrun() {{ echo "torchrun $*" >> calls; }}
average={average}; topos="{topos}"; hydra_opts="{hydra_opts}"
model=m; ngpu=1; train_data=t; dev_set=d; recog_sets=x
"""
    done = subprocess.run(
        ["bash", "-c", setup + stages()], cwd=tmp_path, capture_output=True, text=True
    )
    calls = tmp_path / "calls"
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_it_is_off_by_default():
    """The ledger's anchor was measured on the best epoch."""
    assert re.search(r"^average=0$", RECIPE.read_text(encoding="utf-8"), re.M)


@needs_shell
@pytest.mark.parametrize("topo", ["ctc", "2state"])
class TestTheStages:
    def test_off_changes_nothing(self, tmp_path, topo):
        done, calls = run(tmp_path, 0, topos=topo)
        assert done.returncode == 0, done.stderr
        assert [c.split()[0] for c in calls] == ["torchrun", "predict.sh"]
        assert "save_top_k" not in calls[0]
        assert f"exp/m-{topo}/checkpoints/best.pt" in calls[1].split()

    def test_on_saves_averages_and_predicts(self, tmp_path, topo):
        done, calls = run(tmp_path, 10, topos=topo)
        assert done.returncode == 0, done.stderr
        train, mean, predict = calls
        assert "trainer.save_top_k=10" in train.split()
        assert mean.split()[1:] == ["--count", "10", f"exp/m-{topo}/checkpoints"]
        assert f"exp/m-{topo}/checkpoints/avg10.pt" in predict.split()

    def test_another_trainings_epochs_are_refused(self, tmp_path, topo):
        old = tmp_path / f"exp/m-{topo}/checkpoints"
        old.mkdir(parents=True)
        (old / "epoch_1_step_85_val_loss_4.0000.pt").touch()
        done, calls = run(tmp_path, 10, topos=topo)
        assert done.returncode != 0 and not calls

    def test_an_explicit_override_comes_last(self, tmp_path, topo):
        _, calls = run(tmp_path, 5, hydra_opts="trainer.save_top_k=20", topos=topo)
        words = calls[0].split()
        assert words.index("trainer.save_top_k=5") < words.index(
            "trainer.save_top_k=20"
        )


def test_the_script_is_executable():
    """Read from git, because a Windows checkout has no execute bit."""
    listed = subprocess.run(
        ["git", "ls-files", "-s", SCRIPT.relative_to(REPO_ROOT).as_posix()],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert listed.startswith("100755")
