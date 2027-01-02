"""
The nightly can dispatch an oracle measurement, and only when asked.

The last link in a chain this project has had break at five levels now --
a call site, a Hydra config, a `main`, a recipe variable and a workflow
input. `--oracle` exists in `decode_k2.py` and `oracle` in the recipe;
this checks a dispatch reaches it, and that nothing else does.

**The "only when asked" half is the one that matters here**, and it is
not the usual caution about defaults. The oracle reads `ref.wrd.trn`, so
a run that quietly acquired it would carry a figure that knows the
answer -- and the project's own account of how a ledger stops meaning
anything is a gate widened to admit a run. The guard is that
`hyp.wrd.trn` and `results.wrd.txt` are untouched by it and the summary
table has no oracle row, both asserted below.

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
        "bash exists on a Windows runner and does not work: "
        "`shutil.which` finds the WSL launcher, which exits 1 with no "
        "distribution installed, so probing for the executable is not "
        "enough"
    ),
)


def commands(block: str) -> str:
    """
    A shell block with its comment lines removed.

    **Written after this file's own first version matched its own
    explanatory prose.** The comment above the `find` says why the glob
    is `results.wrd*.txt`, so a scan of the step's raw text found that
    string whether or not the `find` had it -- and narrowing the glob
    back passed every test. That is the defect CLAUDE.md records three
    times, arriving in the test written to prevent it: a scan for a
    command must look at the commands.
    """
    return "\n".join(
        line for line in block.splitlines() if not line.lstrip().startswith("#")
    )


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(NIGHTLY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(workflow) -> list:
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


@pytest.fixture(scope="module")
def options(steps) -> str:
    """The step that builds the recipe's arguments."""
    return next(
        s["run"]
        for s in steps
        if "opts+=(--kaldi_decode true)" in str(s.get("run", ""))
    )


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
        "DETERMINISE_LG": "",
        "MAX_ACTIVE": "",
        "CONTEXT_DEPENDENT": "",
        "CONTEXT_POSITION": "",
        "RESCORE_LM": "",
        "RESCORE_NN_URL": "",
        "RESCORE_NN_PATH": "",
        "ORACLE": "false",
        "INTERPOLATE": "",
        "INTERPOLATE_LEVEL": "",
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
        inputs = workflow[key]["workflow_dispatch"]["inputs"]
        assert "oracle" in inputs, (
            "the recipe takes an oracle setting and no dispatch can set "
            "it, so the bound cannot be measured"
        )

    def test_it_is_off_by_default(self, workflow):
        key = True if True in workflow else "on"
        assert workflow[key]["workflow_dispatch"]["inputs"]["oracle"]["default"] == (
            "false"
        )

    def test_the_environment_carries_it_at_the_workflow_level(self, workflow):
        """
        Not a step-level copy. CLAUDE.md records why: the options are
        built in a step whose scope a step-level variable does not
        reach, which is how `--graph-prefix data/lang_test_${LM:-tgsmall}_`
        came to be passed literally and leave eight graph digests out of
        every capture for thirteen pull requests.
        """
        assert workflow["env"]["ORACLE"] == (
            "${{ github.event.inputs.oracle || 'false' }}"
        )


class TestTheOptionsAreExecutedRatherThanRead:
    """
    *Reading a value out of a script is not evidence that the script
    passes it* -- the lesson `--position-dependent-phones` taught at
    stage 3, `--compress` taught in the feature gate, and a test
    asserting `OMP_NUM_THREADS=2` taught while a stray comment had
    stopped `docker run` receiving its image at all.
    """

    @needs_a_posix_shell
    def test_it_is_passed_when_asked_for(self):
        produced = run_options(ORACLE="true")
        assert "--oracle" in produced, produced
        assert produced[produced.index("--oracle") + 1] == "true", produced

    @needs_a_posix_shell
    def test_it_is_absent_otherwise(self):
        assert "--oracle" not in run_options()

    @needs_a_posix_shell
    def test_no_other_spelling_turns_it_on(self):
        # `= "true"` rather than `-n`, so a dispatch left at some other
        # falsehood cannot acquire a figure that knows the answer.
        for value in ("", "0", "no", "False"):
            assert "--oracle" not in run_options(ORACLE=value), value

    @needs_a_posix_shell
    def test_it_rides_with_a_neural_rescoring_dispatch(self):
        """
        The dispatch this was written for: one decode giving both the
        rescored reading and the ceiling it sits under, on one n-best
        list. Measured in two runs they would differ by a decode as well
        as by a chooser.
        """
        produced = run_options(
            ORACLE="true",
            RESCORE_NN_URL="https://example.invalid/lm.pt",
            RESCORE_NN_PATH="/workspace/artefacts/lm/subword-lm.pt",
        )
        assert "--oracle" in produced and "--rescore_nn" in produced

    @needs_a_posix_shell
    def test_an_ordinary_dispatch_is_unchanged(self):
        """
        The control. Every reading in the ledger was taken by a dispatch
        that sets none of this, so it must produce what it always did --
        otherwise the change has altered the measurement rather than
        added one beside it.
        """
        assert run_options(RESCORE_LM="tglarge") == [
            "--rescore_lm",
            "tglarge",
            "--speed_perturb",
            "false",
            "--kaldi_decode",
            "true",
            "",
        ]


class TestTheCommentStripperIsNotVacuous:
    """
    Paired with a sample it must strip and one it must keep, because a
    matcher that found nothing would satisfy every assertion above.
    """

    def test_it_removes_a_commented_claim(self):
        assert "results.wrd*.txt" not in commands(
            "  # results.wrd*.txt rather than the exact name\n  find exp\n"
        )

    def test_it_keeps_the_command(self):
        assert "results.wrd*.txt" in commands("  find -name 'results.wrd*.txt'\n")


class TestTheReadingIsNotTouched:
    def test_the_oracle_files_are_collected(self, steps):
        """
        The measurement has to survive the run. `find` named
        `results.wrd.txt` and `hyp.wrd.trn` exactly, so the oracle's
        files would have been left out of the artefact and the figure
        would have existed only in a log -- and this project has lost
        three measurements to a job that died with its results in a log.
        """
        collect = commands(
            next(s["run"] for s in steps if "scores.list" in str(s.get("run", "")))
        )
        assert "results.wrd*.txt" in collect
        assert "hyp.wrd*.trn" in collect

    def test_the_summary_table_has_no_oracle_row(self, steps):
        """
        And the exact glob is kept where the table is built, which is the
        deliberate asymmetry with the collection above. The table's rows
        read as error rates; an oracle row would read as one and is not.
        """
        collect = commands(
            next(s["run"] for s in steps if "scores.list" in str(s.get("run", "")))
        )
        table = collect[collect.index("error rates") :]
        assert "aw_*/results.wrd.txt" in table
        assert "results.wrd*.txt" not in table, (
            "the summary table would list the oracle as though it were a "
            "WER, which is a bound presented as a reading"
        )
