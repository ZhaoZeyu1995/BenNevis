"""
The nightly can dispatch a neural-rescoring decode.

**A flag the recipe accepts and no workflow passes is a flag no
measurement can use**, which is the last link in a chain this project has
now had break at four levels: a call site, a Hydra config, a `main`, and
a recipe variable. `rescore_nn` exists in the recipe; this checks a
dispatch can reach it.

**The interaction is the part that fails loudly and late.** The recipe's
*own* default is `rescore_lm=tglarge`, so a workflow that sets the
neural model and leaves the n-gram alone sets **both** -- which the
recipe refuses, correctly, and refuses after the graph is built. Turning
it off costs nothing here and a run there.

The step's shell is executed rather than read where that is possible,
because *reading a value out of a script is not evidence that the script
passes it*: this file's companion already records a test that asserted
`OMP_NUM_THREADS=2` was present while a stray comment had stopped the
whole `docker run` from receiving its image.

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


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(NIGHTLY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(workflow) -> list:
    """Every step of every job, flattened.

    Which job holds a step is not this file's subject, and six test files
    once navigated by job name and broke at once when the nightly split.
    """
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


class TestADispatchCanAskForIt:
    def test_the_input_exists(self, workflow):
        key = True if True in workflow else "on"
        inputs = workflow[key]["workflow_dispatch"]["inputs"]
        assert "rescore_nn_url" in inputs, (
            "the recipe takes rescore_nn and no dispatch can set it, so "
            "the lane cannot produce a reading"
        )

    def test_it_is_empty_by_default(self, workflow):
        key = True if True in workflow else "on"
        got = workflow[key]["workflow_dispatch"]["inputs"]["rescore_nn_url"]
        assert got.get("default", "") == ""

    def test_the_environment_carries_it_at_the_workflow_level(self, workflow):
        """
        Not in a step: a step-level copy is not in scope where the
        recipe's arguments are built, which is why `MODEL` had to move
        here beside `LM`.
        """
        assert "RESCORE_NN_URL" in workflow["env"]
        assert "RESCORE_NN_PATH" in workflow["env"]

    def test_the_path_is_absolute_inside_the_container(self, workflow):
        """
        The recipe runs with `-w /workspace/<recipe>`, so a runner-side
        relative path would be three directories up from where the
        recipe stands.
        """
        path = workflow["env"]["RESCORE_NN_PATH"]
        assert path.startswith("/workspace/"), path


class TestTheDownloadIsGuarded:
    """
    Without `--fail`, curl writes the error page to the file and exits
    **0**; the decode then dies inside torch with an unpickling error
    that names nothing. Three guards, as the checkpoint download has.
    """

    @pytest.fixture(scope="class")
    def step(self, steps):
        found = [
            s
            for s in steps
            if "Download the neural language model" in str(s.get("name", ""))
        ]
        assert found, "no download step for the language model"
        return found[0]

    def test_it_fails_on_a_bad_status(self, step):
        assert "--fail" in step["run"]

    def test_it_checks_the_size(self, step):
        assert "too small to be a language model" in " ".join(step["run"].split())

    def test_it_checks_the_file_is_a_checkpoint(self, step):
        assert "is_zipfile" in step["run"]

    def test_it_runs_only_when_asked(self, step):
        assert "RESCORE_NN_URL != ''" in step["if"]

    def test_it_is_not_allowed_to_fail_quietly(self, step):
        assert not step.get("continue-on-error"), (
            "a model that did not download would decode with the n-gram "
            "and report a neural reading"
        )


#: **`os.name`, not `shutil.which("bash")`.** A Windows runner *has* a
#: bash: `C:\Windows\System32\bash.exe`, the WSL launcher, present
#: whether or not a distribution is installed and exiting 1 when one is
#: not -- so probing for the executable finds it and running it fails.
#: CLAUDE.md records this, and the two tests below were written and
#: pushed without applying it: the seventh Windows-only tier failure in
#: this project's collection, and the second in a day where the hazard
#: was already written down.
needs_a_posix_shell = pytest.mark.skipif(
    os.name == "nt", reason="needs a POSIX shell; bash on Windows is WSL"
)


class TestTheTwoModelsCannotBothBeSet:
    """
    The interaction that would otherwise fail a run after the graph is
    built: the recipe's own default is `rescore_lm=tglarge`.
    """

    def test_the_options_turn_the_n_gram_off(self, steps):
        block = next(
            s["run"]
            for s in steps
            if "opts+=(--kaldi_decode true)" in str(s.get("run", ""))
        )
        assert '--rescore_lm ""' in block, (
            "a neural dispatch leaves the recipe's rescore_lm=tglarge "
            "default in place, so both models are set and the recipe "
            "refuses -- after the graph is built"
        )

    @needs_a_posix_shell
    def test_the_options_are_executed_rather_than_read(self, steps, tmp_path):
        """
        **The assertion the text search cannot make.** This file's
        companion records a test that found `OMP_NUM_THREADS=2` in a
        step's text while a stray comment had stopped `docker run` from
        receiving its image at all -- reading a value out of a script is
        not evidence that the script passes it.

        So the `case` block is extracted and run with the environment a
        neural dispatch would give it, and the options are read off what
        it built.
        """
        block = next(
            s["run"]
            for s in steps
            if "opts+=(--kaldi_decode true)" in str(s.get("run", ""))
        )
        start = block.index('case "${RECIPE}" in')
        end = block.index("esac", start) + len("esac")
        script = (
            "set -u\nopts=()\n" + block[start:end] + '\nprintf "%s\\n" "${opts[@]}"\n'
        )
        done = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={
                "RECIPE": "egs/mini_librispeech/asr",
                "LM": "",
                "DETERMINISE_LG": "",
                "MAX_ACTIVE": "",
                "CONTEXT_DEPENDENT": "",
                "CONTEXT_POSITION": "",
                "RESCORE_LM": "",
                "RESCORE_NN_URL": "https://example.invalid/lm.pt",
                "RESCORE_NN_PATH": "/workspace/artefacts/lm/subword-lm.pt",
                # The block runs under `set -u`, so every variable it
                # reads has to be here -- which is the point: a dispatch
                # variable added to the step and not to the workflow's
                # own `env` is out of scope exactly where the options are
                # built, and this is where that shows.
                "ORACLE": "false",
                "INTERPOLATE": "",
                "INTERPOLATE_LEVEL": "",
                "PATH": "/usr/bin:/bin",
            },
        )
        assert done.returncode == 0, done.stderr
        produced = done.stdout.split("\n")
        assert "--rescore_nn" in produced, produced
        assert "/workspace/artefacts/lm/subword-lm.pt" in produced, produced
        assert "--rescore_lm" in produced, produced
        # The empty string that turns the recipe's default off.
        assert "" in produced[produced.index("--rescore_lm") + 1 :], produced

    @needs_a_posix_shell
    def test_an_n_gram_dispatch_is_unchanged(self, steps):
        """
        The control: setting `rescore_lm` and no neural model must still
        pass the n-gram and nothing else, or this change has altered
        every reading already in the ledger.
        """
        block = next(
            s["run"]
            for s in steps
            if "opts+=(--kaldi_decode true)" in str(s.get("run", ""))
        )
        start = block.index('case "${RECIPE}" in')
        end = block.index("esac", start) + len("esac")
        script = (
            "set -u\nopts=()\n" + block[start:end] + '\nprintf "%s\\n" "${opts[@]}"\n'
        )
        done = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={
                "RECIPE": "egs/mini_librispeech/asr",
                "LM": "tgmed",
                "DETERMINISE_LG": "",
                "MAX_ACTIVE": "",
                "CONTEXT_DEPENDENT": "",
                "CONTEXT_POSITION": "",
                "RESCORE_LM": "tglarge",
                "RESCORE_NN_URL": "",
                "RESCORE_NN_PATH": "/workspace/artefacts/lm/subword-lm.pt",
                # The block runs under `set -u`, so every variable it
                # reads has to be here -- which is the point: a dispatch
                # variable added to the step and not to the workflow's
                # own `env` is out of scope exactly where the options are
                # built, and this is where that shows.
                "ORACLE": "false",
                "INTERPOLATE": "",
                "INTERPOLATE_LEVEL": "",
                "PATH": "/usr/bin:/bin",
            },
        )
        assert done.returncode == 0, done.stderr
        produced = done.stdout.split("\n")
        assert "--rescore_nn" not in produced, produced
        assert produced[produced.index("--rescore_lm") + 1] == "tglarge"
