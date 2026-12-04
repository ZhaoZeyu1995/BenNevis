"""
Whisper is gone, and these are the three places it would come back from.

`tests/utils/test_nets.py` already guards the *code*: it imports
`BenNevis.models.transformer` with the `whisper` package made unimportable, so
an encoder reaching for it fails there. What that cannot see is the project
declaring the package as something to install -- an extra in
`pyproject.toml`, or a `pip install` line in `tools/create_env.sh` or the
README -- which is how `openai-whisper` came to be installed in every
developer's environment for the sake of one encoder and one positional
embedding.

So this reads the three files as text. Each test asserts the file it reads was
found and is not empty first, because a path that stopped resolving would
otherwise make the check pass while examining nothing -- the shape this
project has paid for in the `G.fst` gate that skipped unconditionally and the
`idim` reader that stopped matching.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: The distribution name, which is what an install line or an extra would
#: carry. The import name is `whisper` and is guarded in test_nets.py.
PACKAGE = "openai-whisper"

DECLARES_DEPENDENCIES = (
    "pyproject.toml",
    "tools/create_env.sh",
    "README.md",
)


@pytest.mark.parametrize("name", DECLARES_DEPENDENCIES)
def test_nothing_asks_for_the_whisper_package(name):
    path = REPO_ROOT / name
    text = path.read_text(encoding="utf-8")
    assert text.strip(), f"{name} is empty, so this test examined nothing"
    assert PACKAGE not in text, (
        f"{name} asks for {PACKAGE}. The Whisper encoder was deleted "
        f"deliberately and nothing in the project needs the package; if an "
        f"encoder does need it again, that is a decision to take explicitly "
        f"rather than by reinstating an install line."
    )


def test_the_encoder_module_is_gone():
    """
    The module itself, so a revert that restores the file without restoring
    the install lines is still caught. It imported `whisper` at module scope,
    so a recipe configuring it would fail at import on any machine that no
    longer installs the package.
    """
    assert not (REPO_ROOT / "BenNevis" / "models" / "whisper.py").exists()
    assert (
        REPO_ROOT / "BenNevis" / "models"
    ).is_dir(), "the models package was not found, so this test examined nothing"


def test_no_recipe_configures_it():
    """
    The configurations are the other half: a `conf/model/*.yaml` naming the
    module would be a recipe that cannot run, and `egs/librispeech/asr{2,3}`
    symlink asr1's `conf`, so one file served three recipes.
    """
    configs = sorted(REPO_ROOT.glob("egs/*/*/conf/**/*.yaml"))
    assert configs, "no recipe configurations were found"
    offenders = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in configs
        if "whisper" in path.read_text(encoding="utf-8").lower()
    ]
    assert (
        not offenders
    ), "these recipe configurations still name Whisper: " + "; ".join(offenders)
