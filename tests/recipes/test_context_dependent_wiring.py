"""
mini-librispeech's `--context_dependent`, by running the recipe with stubs.

Tier 1.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs/mini_librispeech/asr"

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)


def run(tmp_path: Path, *options: str):
    """Stages 3, 7 and 9 of the recipe, each program only saying its name."""
    (tmp_path / "run.sh").write_text((RECIPE / "run.sh").read_text(encoding="utf-8"))
    (tmp_path / "env.sh").write_text("")
    (tmp_path / "path.sh").write_text("")
    (tmp_path / "run").mkdir()
    for name in ("prepare_topo.sh", "decode_faster.sh", "align.sh"):
        stub = tmp_path / "run" / name
        stub.write_text(f'#!/bin/bash\necho "CALL {name} $*"\n')
        stub.chmod(0o755)
    for name in ("parse_options.sh", "stage.sh"):
        source = REPO_ROOT / "BenNevis/run" / name
        (tmp_path / "run" / name).write_text(source.read_text(encoding="utf-8"))
    # What `prepare_topo.sh` would have made, and the phone n-gram's builder.
    (tmp_path / "data/lang_mmictc/k2").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    python = tmp_path / "bin/python3"
    python.write_text("#!/bin/bash\n")
    python.chmod(0o755)
    wanted = ["--stage", "3", "--stop_stage", "9", "--skip_stages", "4 5 6 8"]
    done = subprocess.run(
        ["bash", "run.sh", *wanted, "--topos", "mmictc", *options],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    calls = re.findall(r"^CALL (.*)$", done.stdout, re.M)
    return done, calls


def test_it_is_off_by_default(tmp_path):
    done, calls = run(tmp_path, "--kaldi_decode", "true")
    assert done.returncode == 0, done.stderr
    assert [call.split()[0] for call in calls] == [
        "prepare_topo.sh",
        "decode_faster.sh",
        "align.sh",
    ]
    assert "--context-text" not in calls[0]


def test_kaldis_lane_still_has_its_own_switch(tmp_path):
    done, calls = run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert [call.split()[0] for call in calls] == ["prepare_topo.sh"]


def test_the_tying_reads_the_unperturbed_text(tmp_path):
    """A decode prepares its data without the perturbation training had."""
    for perturb in ("true", "false"):
        where = tmp_path / perturb
        where.mkdir()
        done, calls = run(
            where, "--context_dependent", "true", "--speed_perturb", perturb
        )
        assert done.returncode == 0, done.stderr
        assert "--context-text data/train_clean_5_tr/text " in calls[0]


def test_kaldis_decoder_is_skipped(tmp_path):
    """Its graph has a token set for each phone, and would misread these."""
    done, calls = run(tmp_path, "--context_dependent", "true", "--kaldi_decode", "true")
    assert done.returncode == 0, done.stderr
    assert [call.split()[0] for call in calls] == ["prepare_topo.sh"]


def test_kaldis_graph_is_refused(tmp_path):
    options = ("--kaldi_decode", "true", "--kaldi_graph", "true")
    done, calls = run(tmp_path, "--context_dependent", "true", *options)
    assert done.returncode != 0
    assert calls == []


def test_the_word_position_reaches_the_tying(tmp_path):
    for position in ("true", "false"):
        where = tmp_path / position
        where.mkdir()
        options = ("--context_dependent", "true", "--context_position", position)
        done, calls = run(where, *options)
        assert done.returncode == 0, done.stderr
        assert f"--context-position {position} " in calls[0]
