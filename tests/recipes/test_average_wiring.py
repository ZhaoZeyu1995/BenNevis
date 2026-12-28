"""
The recipes' `--average`, by running stages 5 and 6 with stubs, and the
nightly's handover of the averaged checkpoint between its two jobs.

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
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPES = ("mini_librispeech", "yesno")
WORKFLOW = REPO_ROOT / ".github/workflows/nightly.yml"
SCRIPT = REPO_ROOT / "BenNevis/run/average_checkpoints.py"

needs_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)


def script(corpus: str) -> str:
    return (REPO_ROOT / "egs" / corpus / "asr/run.sh").read_text(encoding="utf-8")


def stages(corpus: str) -> str:
    """The recipe from where the checkpoint is chosen to the end of stage 6."""
    text = script(corpus)
    return text[text.index("\ncheckpoint=best.pt") : text.index("if want_stage 7;")]


def run(
    tmp_path: Path,
    corpus: str,
    average: int,
    topos: str,
    hydra_opts: str = "",
    fixed: str = "false",
):
    (tmp_path / "run").mkdir(exist_ok=True)
    for name in ("average_checkpoints.py", "predict.sh"):
        stub = tmp_path / "run" / name
        stub.write_text(f'#!/bin/bash\necho "{name} $*" >> calls\n')
        stub.chmod(0o755)
    setup = f"""
want_stage() {{ [ "$1" = 5 ] || [ "$1" = 6 ]; }}
torchrun() {{ echo "torchrun $*" >> calls; }}
average={average}; topos="{topos}"; hydra_opts="{hydra_opts}"
fixed_schedule={fixed}
model=m; ngpu=1; train_data=t; train_set=t; dev_set=d; recog_sets=x
"""
    done = subprocess.run(
        ["bash", "-c", setup + stages(corpus)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    calls = tmp_path / "calls"
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_yesno_keeps_the_best_epoch():
    """What its ledger was measured with. `test_ledger.py` ties the other."""
    assert re.search(r"^average=0$", script("yesno"), re.M)


@needs_shell
@pytest.mark.parametrize("corpus", RECIPES)
@pytest.mark.parametrize("topo", ["ctc", "2state"])
class TestTheStages:
    def test_off_changes_nothing(self, tmp_path, corpus, topo):
        done, calls = run(tmp_path, corpus, 0, topo)
        assert done.returncode == 0, done.stderr
        assert [c.split()[0] for c in calls] == ["torchrun", "predict.sh"]
        assert "save_top_k" not in calls[0]
        assert f"exp/m-{topo}/checkpoints/best.pt" in calls[1].split()

    def test_on_saves_averages_and_predicts(self, tmp_path, corpus, topo):
        done, calls = run(tmp_path, corpus, 10, topo)
        assert done.returncode == 0, done.stderr
        train, mean, predict = calls
        assert "trainer.save_top_k=10" in train.split()
        assert mean.split()[1:] == ["--count", "10", f"exp/m-{topo}/checkpoints"]
        assert f"exp/m-{topo}/checkpoints/avg10.pt" in predict.split()

    def test_another_trainings_epochs_are_refused(self, tmp_path, corpus, topo):
        old = tmp_path / f"exp/m-{topo}/checkpoints"
        old.mkdir(parents=True)
        (old / "epoch_1_step_85_val_loss_4.0000.pt").touch()
        done, calls = run(tmp_path, corpus, 10, topo)
        assert done.returncode != 0 and not calls

    def test_an_explicit_override_comes_last(self, tmp_path, corpus, topo):
        _, calls = run(tmp_path, corpus, 5, topo, "trainer.save_top_k=20")
        words = calls[0].split()
        assert words.index("trainer.save_top_k=5") < words.index(
            "trainer.save_top_k=20"
        )


@needs_shell
class TestTheFixedSchedule:
    def test_no_validation_loss_decides_anything(self, tmp_path):
        done, calls = run(tmp_path, "mini_librispeech", 10, "ctc", fixed="true")
        assert done.returncode == 0, done.stderr
        train, mean, predict = calls
        assert {"opts=fixed", "trainer.save_top_k=1000"} <= set(train.split())
        assert mean.split()[1:4] == ["--count", "10", "--last"]
        assert "exp/m-ctc/checkpoints/avg10.pt" in predict.split()

    def test_the_best_epoch_is_refused(self, tmp_path):
        done, calls = run(tmp_path, "mini_librispeech", 0, "ctc", fixed="true")
        assert done.returncode != 0 and not calls


def step(job: str, name: str) -> str:
    (found,) = [
        entry["run"]
        for entry in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][job][
            "steps"
        ]
        if entry.get("name") == name
    ]
    return found


@needs_shell
@pytest.mark.parametrize("means", [[], ["avg10.pt"]])
def test_the_nightly_hands_over_what_stage_six_reads(tmp_path, means):
    """The two jobs' own shell, with the recipe's tree lost in between."""
    trained = tmp_path / "egs/r/exp/m-ctc/checkpoints"
    trained.mkdir(parents=True)
    (trained / "epoch_1.pt").write_text("best")
    (trained / "best.pt").symlink_to("epoch_1.pt")
    for mean in means:
        (trained / mean).write_text("mean")
    env = {**os.environ, "RECIPE": "egs/r", "GITHUB_OUTPUT": str(tmp_path / "out")}

    def bash(text):
        subprocess.run(["bash", "-c", text], cwd=tmp_path, env=env, check=True)

    bash(step("train", "Stage the checkpoints"))
    (tmp_path / "egs").rename(tmp_path / "lost")
    bash(step("decode", "Place the checkpoints"))
    assert sorted(path.name for path in trained.iterdir()) == means + ["best.pt"]
    assert (trained / "best.pt").read_text() == "best"
    assert all((trained / mean).read_text() == "mean" for mean in means)
    assert (tmp_path / "out").read_text() == "count=1\n"


def test_both_jobs_are_told_what_to_average():
    """`train` writes the file and `decode` reads it, so one alone fails."""
    for job, name in (
        ("train", "Run the recipe"),
        ("decode", "Prepare, decode and align"),
    ):
        assert 'opts+=(--average "${AVERAGE}")' in step(job, name)
    assert "--average" in step("decode", "Decode with no OpenFST at all")


def test_a_downloaded_checkpoint_is_decoded_as_it_is():
    """It is placed as `best.pt`, so the recipe must not look for a mean."""
    declared = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["env"]["AVERAGE"]
    assert "inputs.checkpoint_url != '' && '0'" in declared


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
