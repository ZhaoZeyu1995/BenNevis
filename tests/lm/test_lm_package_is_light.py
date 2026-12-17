"""
`BenNevis.lm` must not import torch.

**The defect this forbids has already happened once, in
`BenNevis/decode/__init__.py`.** That package imported its k2-dependent
submodules eagerly, so importing `BenNevis.decode.pipeline` to format a
`.trn` line pulled in k2 and broke tier 1 and tier 1b on *every platform
at once* -- nine jobs red for a module that needs nothing but the
standard library.

`BenNevis.lm` is now in the same position. `lm/arpa.py`, `lm/fst.py`,
`lm/lexicon.py` and `lm/subword.py` need nothing heavier than the
standard library, and tier 1 reads all four; `lm/neural.py` imports
torch. One line in `__init__.py` would make the cheap four as expensive
as the fifth.

A machine with torch installed cannot see this, which is why the import
runs in a subprocess with torch made unimportable -- the same technique
`tests/decode/test_pipeline.py` uses for k2 and
`tests/utils/test_memory.py` uses for `resource`, and the only way to
test a platform or an environment one is not in.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import subprocess
import sys
import textwrap

#: **`find_spec`, not `find_module`.** The first version of this used
#: `find_module`/`load_module`, which is the pre-3.12 finder protocol and
#: was *removed* in Python 3.12 -- so the blocker silently blocked
#: nothing, every "imports without torch" assertion passed vacuously, and
#: what they really checked was that torch is installed. The paired class
#: below caught it on the first run, which is the whole reason a detector
#: is written together with a sample it must flag.
BLOCKER = """
import importlib.abc
import sys


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None


sys.meta_path.insert(0, Block())
"""


def importable_without_torch(statement: str) -> subprocess.CompletedProcess:
    """
    Run one import in a subprocess that cannot import torch.

    Arguments
    ---------
    statement: str
        The import to attempt.

    Returns
    -------
    subprocess.CompletedProcess
        With `returncode` 0 if the import succeeded.
    """
    return subprocess.run(
        [sys.executable, "-c", BLOCKER + textwrap.dedent(statement)],
        capture_output=True,
        text=True,
    )


class TestTheCheapModulesStayCheap:
    def test_the_package_itself_imports(self):
        done = importable_without_torch("import BenNevis.lm")
        assert done.returncode == 0, (
            f"BenNevis.lm now needs torch, so every tier 1 test that reads "
            f"an ARPA, an FST, a lexicon or a subword vocabulary needs a "
            f"200MB wheel:\n{done.stderr}"
        )

    def test_the_subword_tokeniser_imports(self):
        done = importable_without_torch("import BenNevis.lm.subword")
        assert done.returncode == 0, done.stderr

    def test_the_arpa_reader_imports(self):
        done = importable_without_torch("import BenNevis.lm.arpa")
        assert done.returncode == 0, done.stderr

    def test_the_lexicon_builder_imports(self):
        done = importable_without_torch("import BenNevis.lm.lexicon")
        assert done.returncode == 0, done.stderr


class TestTheBlockerActuallyBlocks:
    """
    **The paired test, without which the four above are vacuous.** A
    blocker that blocked nothing would let them all pass while checking
    that torch is installed -- which is the shape of every test in this
    project's collection that could not fail, from the `G.fst` gate that
    skipped unconditionally to the `idim` reader that stopped matching.
    """

    def test_torch_itself_is_refused(self):
        done = importable_without_torch("import torch")
        assert done.returncode != 0, "the blocker did not block torch"
        assert "ModuleNotFoundError" in done.stderr

    def test_the_neural_model_is_refused_by_it(self):
        """
        And the positive control: `lm/neural.py` genuinely needs torch,
        so it must fail here. If it ever passes, either the blocker has
        stopped working or the model has stopped needing torch, and both
        are worth a failure.
        """
        done = importable_without_torch("import BenNevis.lm.neural")
        assert done.returncode != 0
