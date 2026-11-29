"""
Shared fixtures for the Kaggle kernels' tests.

The kernels are single files by necessity -- Kaggle pushes exactly one
file per kernel, so there is no package to import and nowhere for a
shared module to live. Loading by path is therefore the only way to test
them, and it belongs here rather than in each test module.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN = REPO_ROOT / "tools" / "kaggle" / "train.py"


@pytest.fixture(scope="session")
def kernel():
    """
    `tools/kaggle/train.py`, as a module, **compiled from its source**.

    Not `spec_from_file_location` plus `exec_module`, and that is not a
    style preference: `SourceFileLoader` validates `__pycache__` against
    the source's size and modification time, and a mutation test here
    changes `NGPU = 0` to `NGPU = 1` -- identical in length. A restored
    file was served from the stale bytecode, so the suite reported a
    failure against code that was no longer there, and would equally
    have reported a pass against a mutation that was. Compiling the text
    cannot do that, and it writes no bytecode beside a kernel either.

    Session-scoped: the script imports nothing heavier than the standard
    library, so loading it once is free, and a test that needs one of its
    constants changed monkeypatches it.
    """
    module = types.ModuleType("kaggle_train")
    module.__file__ = str(TRAIN)
    source = TRAIN.read_text(encoding="utf-8")
    exec(compile(source, str(TRAIN), "exec"), module.__dict__)  # noqa: S102
    return module
