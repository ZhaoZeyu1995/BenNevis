"""
The nightly can dispatch an interpolated decode, and the n-gram survives it.

**The interaction is the whole of this file.** A plain neural dispatch
passes `--rescore_lm ""` because the recipe's own default is `tglarge` and
the two are alternatives -- so leaving it alone sets both and the recipe
refuses, after the graph is built. An *interpolated* dispatch needs both,
so that same line is what makes it incoherent: it would leave
`interpolate` with one model, which the recipe refuses, **after stage 0
has downloaded a model it then would not use**.

So the condition is the thing to pin, in both directions. A text search
cannot do it -- *reading a value out of a script is not evidence that the
script passes it*, which this file's companion learned when a stray
comment stopped `docker run` receiving its image while the assertion
about `OMP_NUM_THREADS=2` still passed -- so the `case` block is executed
with the environment each dispatch would give it.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
NIGHTLY = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

needs_a_posix_shell = pytest.mark.skipif(
    os.name == "nt",
    reason=(
        "bash exists on a Windows runner and does not work: `shutil.which` "
        "finds the WSL launcher, which exits 1 with no distribution"
    ),
)


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(NIGHTLY.read_text(encoding="utf-8"))


def run_options(**environment) -> list:
    """The `case` block executed with `environment`, as the step runs it."""
    block = next(
        s["run"]
        for job in yaml.safe_load(NIGHTLY.read_text(encoding="utf-8"))["jobs"].values()
        for s in job.get("steps", [])
        if "opts+=(--kaldi_decode true)" in str(s.get("run", ""))
    )
    start = block.index('case "${RECIPE}" in')
    end = block.index("esac", start) + len("esac")
    script = "set -u\nopts=()\n" + block[start:end] + '\nprintf "%s\\n" "${opts[@]}"\n'
    env = {
        "RECIPE": "egs/mini_librispeech/asr",
        "LM": "",
        "RESCORE_LM": "",
        "RESCORE_NN_URL": "",
        "RESCORE_NN_PATH": "",
        "ORACLE": "false",
        "INTERPOLATE": "",
        "PATH": "/usr/bin:/bin",
    }
    env.update(environment)
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env=env
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split("\n")


class TestADispatchCanAskForIt:
    def test_the_input_exists(self, workflow):
        key = True if True in workflow else "on"
        assert "interpolate" in workflow[key]["workflow_dispatch"]["inputs"]

    def test_it_is_empty_by_default(self, workflow):
        key = True if True in workflow else "on"
        inputs = workflow[key]["workflow_dispatch"]["inputs"]
        assert inputs["interpolate"]["default"] == ""

    def test_the_environment_carries_it_at_the_workflow_level(self, workflow):
        """
        Not a step-level copy: the options are built in a step whose
        scope a step-level variable does not reach, which is how
        `--graph-prefix data/lang_test_${LM:-tgsmall}_` came to be passed
        literally and leave eight graph digests out of every capture.
        """
        assert workflow["env"]["INTERPOLATE"] == (
            "${{ github.event.inputs.interpolate || '' }}"
        )


class TestTheNgramSurvivesAnInterpolatedDispatch:
    """
    The interaction, executed. These two tests are the file's subject and
    the rest is scaffolding.
    """

    @needs_a_posix_shell
    def test_a_plain_neural_dispatch_still_turns_the_n_gram_off(self):
        """
        The control. Every neural reading on record was taken this way,
        so if this changed the comparison would have moved rather than
        been added to.
        """
        produced = run_options(
            RESCORE_NN_URL="https://example.invalid/lm.pt",
            RESCORE_NN_PATH="/workspace/artefacts/lm/subword-lm.pt",
        )
        assert "--rescore_lm" in produced
        assert "" in produced[produced.index("--rescore_lm") + 1 :]
        assert "--interpolate" not in produced

    @needs_a_posix_shell
    def test_an_interpolated_dispatch_leaves_it_on(self):
        """
        And the half that would otherwise fail after the graph is built:
        the recipe's `rescore_lm=tglarge` default is the n-gram half of
        the mixture, so turning it off here would leave `interpolate`
        with one model.
        """
        produced = run_options(
            RESCORE_NN_URL="https://example.invalid/lm.pt",
            RESCORE_NN_PATH="/workspace/artefacts/lm/subword-lm.pt",
            INTERPOLATE="0.5",
        )
        assert "--rescore_lm" not in produced, produced
        assert "--rescore_nn" in produced
        assert produced[produced.index("--interpolate") + 1] == "0.5"

    @needs_a_posix_shell
    def test_the_weight_is_forwarded_rather_than_restated(self):
        produced = run_options(
            RESCORE_NN_URL="https://example.invalid/lm.pt",
            RESCORE_NN_PATH="/x.pt",
            INTERPOLATE="0.25",
        )
        assert produced[produced.index("--interpolate") + 1] == "0.25"

    @needs_a_posix_shell
    def test_an_ordinary_dispatch_is_unchanged(self):
        """
        The second control. Every reading in the ledger was taken by a
        dispatch that sets none of this.
        """
        assert run_options(RESCORE_LM="tglarge") == [
            "--rescore_lm",
            "tglarge",
            "--kaldi_decode",
            "true",
            "",
        ]
