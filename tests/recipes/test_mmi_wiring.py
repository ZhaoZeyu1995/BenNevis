"""
mini-librispeech's `--mmi`, by running stages 3 and 5 with stubs.

Tier 1: the programs only record how they were called.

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

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)


def calls(tmp_path: Path, mmi: str, topos: str):
    text = RECIPE.read_text(encoding="utf-8")
    body = "\n".join(
        re.search(rf"^if want_stage {n}; then\n.*?^fi$", text, re.M | re.S).group(0)
        for n in (3, 5)
    )
    (tmp_path / "run").mkdir()
    stub = tmp_path / "run/prepare_topo.sh"
    stub.write_text('#!/bin/bash\necho "prepare_topo.sh $*" >> calls\n')
    stub.chmod(0o755)
    for topo in topos.split():
        (tmp_path / f"data/lang_{topo}/k2").mkdir(parents=True)
    setup = f"""
set -eo pipefail
want_stage() {{ true; }}
torchrun() {{ echo "torchrun $*" >> calls; }}
python3() {{ echo "python3 $*" >> calls; echo an-lm; }}
mmi={mmi}; topos="{topos}"; average=0; compile_fsts=false; lang=data/l
model=m; ngpu=1; train_data=data/tr_sp; train_set=tr; dev_set=cv
save_opts=""; average_opts=""; hydra_opts=""
"""
    subprocess.run(["bash", "-c", setup + body], cwd=tmp_path, check=True)
    return (tmp_path / "calls").read_text().splitlines()


def test_it_is_off_by_default():
    assert re.search(r"^mmi=false$", RECIPE.read_text(encoding="utf-8"), re.M)


def test_without_it_the_phone_lm_is_built_but_not_trained_with(tmp_path):
    """Prediction reads it for an MMI checkpoint trained elsewhere."""
    lines = calls(tmp_path, "false", "ctc 2state")
    assert not any("den_lm" in line for line in lines)
    for topo in ("ctc", "2state"):
        lm = tmp_path / f"data/lang_{topo}/k2/phone_lm.txt"
        assert lm.read_text() == "an-lm\n"


def test_each_topology_trains_against_the_lm_stage_3_wrote(tmp_path):
    lines = calls(tmp_path, "true", "ctc 2state")
    for topo in ("ctc", "2state"):
        lm = f"data/lang_{topo}/k2/phone_lm.txt"
        assert (tmp_path / lm).read_text() == "an-lm\n"
        (train,) = [
            line
            for line in lines
            if line.startswith("torchrun") and f"_{topo} " in line
        ]
        assert f"loss.kwargs.den_lm={lm}" in train
        assert "use_den=false" not in train


def test_the_lm_reads_the_training_text_and_the_lexicons_settings(tmp_path):
    """
    A wrong setting here gives phones or silences the numerator does not
    have, which trains without an error.
    """
    lines = calls(tmp_path, "true", "ctc")
    (topo,) = [line for line in lines if line.startswith("prepare_topo.sh")]
    (lm,) = [line for line in lines if "phone-lm" in line]
    for flag in ("--sil-prob", "--position-dependent-phones"):
        values = {line.split()[line.split().index(flag) + 1] for line in (topo, lm)}
        assert len(values) == 1, (flag, values)
    assert "data/tr/text" in lm.split()
