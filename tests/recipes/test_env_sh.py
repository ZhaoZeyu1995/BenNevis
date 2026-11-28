"""
`tools/env.sh` must not refuse to be set up.

Tier 1: it runs the shell, so it skips on Windows -- `shutil.which("bash")`
finds `C:\\Windows\\System32\\bash.exe`, the WSL launcher, which is present
whether or not a distribution is installed and exits 1 when one is not.

**All seven recipes source this file through a symlink**, and it used to
end in an unconditional `source tools/venv/bin/activate`. With
`. ./env.sh || exit 1` at the top of every `run.sh`, that made the whole
recipe unrunnable anywhere the venv had not been built -- a Kaggle kernel,
a Colab notebook, a container whose packages are already on the system
path. It is the same defect `path.sh` had with a missing Kaldi, and the
same fix: **the stage that cannot proceed complains, not the environment
refusing to be set up.**

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_SH = REPO_ROOT / "tools" / "env.sh"

needs_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="bash on Windows is the WSL launcher, which exits 1 with no distro",
)


def source_it(tmp_path, venv: bool):
    """
    Source `env.sh` from a fake recipe directory and report what happened.

    Arguments
    ---------
    tmp_path: Path
        A scratch directory to build the tree in.
    venv: bool
        Whether to put an activatable venv where `env.sh` looks.

    Returns
    -------
    subprocess.CompletedProcess
        With `python` echoed afterwards, so the test can tell which
        interpreter the recipe would have used.
    """
    # env.sh resolves ../../../tools/venv from the recipe directory, so the
    # fake tree needs the same depth as egs/<corpus>/<recipe>.
    recipe = tmp_path / "egs" / "corpus" / "asr"
    recipe.mkdir(parents=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    (recipe / "env.sh").write_text(ENV_SH.read_text())
    if venv:
        activate = tools / "venv" / "bin"
        activate.mkdir(parents=True)
        # Enough of an activate script to be sourced and to be visible
        # afterwards; the real one does far more and none of it matters
        # here.
        (activate / "activate").write_text(
            'export VIRTUAL_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." '
            '&& pwd)"\ndeactivate() { unset VIRTUAL_ENV; }\n'
        )
    return subprocess.run(
        [
            "bash",
            "-c",
            '. ./env.sh; echo "STATUS=$?"; echo "VENV=${VIRTUAL_ENV:-none}"',
        ],
        cwd=recipe,
        capture_output=True,
        text=True,
        check=False,
    )


@needs_shell
def test_a_missing_venv_is_not_fatal(tmp_path):
    """
    The defect. `source` on a path that does not exist fails, and with
    `|| exit 1` in run.sh that killed the recipe before stage 0.
    """
    result = source_it(tmp_path, venv=False)
    assert "STATUS=0" in result.stdout, (
        f"sourcing env.sh without a venv exited non-zero, so every recipe "
        f"refuses to start: {result.stdout!r} {result.stderr!r}"
    )


@needs_shell
def test_it_says_which_python_it_fell_back_to(tmp_path):
    """
    Silence here would be worse than the old failure: a recipe training
    against unexpected packages is a wrong run rather than a failed one.
    """
    result = source_it(tmp_path, venv=False)
    assert "no virtual environment" in result.stderr
    assert (
        "create_env.sh" in result.stderr
    ), "the warning should name the way to build one"


@needs_shell
def test_a_present_venv_is_still_activated(tmp_path):
    """
    The behaviour that must not regress: where the venv exists it is used,
    because every recorded WER was measured through it.
    """
    result = source_it(tmp_path, venv=True)
    assert "STATUS=0" in result.stdout
    assert (
        "VENV=none" not in result.stdout
    ), f"env.sh did not activate a venv that was there: {result.stdout!r}"


@needs_shell
def test_it_sets_pythonpath_either_way(tmp_path):
    """
    `PYTHONPATH=../../..` is how a recipe imports BenNevis at all, and it
    is set before the venv branch -- so it must survive the fallback.
    """
    for venv in (True, False):
        recipe = tmp_path / f"case-{venv}" / "egs" / "corpus" / "asr"
        recipe.mkdir(parents=True)
        (tmp_path / f"case-{venv}" / "tools").mkdir()
        (recipe / "env.sh").write_text(ENV_SH.read_text())
        result = subprocess.run(
            ["bash", "-c", '. ./env.sh; echo "PP=${PYTHONPATH}"'],
            cwd=recipe,
            capture_output=True,
            text=True,
            check=False,
        )
        assert "PP=../../.." in result.stdout, (venv, result.stdout)


def test_every_recipe_shares_this_file():
    """
    It is one file behind seven symlinks, so a fix reaches all of them.
    A recipe with its own copy would keep the old behaviour silently.
    """
    recipes = sorted(REPO_ROOT.glob("egs/*/*/env.sh"))
    assert recipes, "no recipe has an env.sh"
    for path in recipes:
        assert path.is_symlink(), f"{path} is a real file, not a symlink"
        assert (
            path.resolve() == ENV_SH.resolve()
        ), f"{path} resolves to {path.resolve()}, not {ENV_SH}"
