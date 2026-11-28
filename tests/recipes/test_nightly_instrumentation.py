"""
Tests for the host facts and memory samples the nightly records.

Two dispatches of the same commit trained mini-librispeech at 20m09s and
34m30s an epoch, and the slower pair was then SIGKILLed in epoch 4 --
exit `-9` out of `torchrun`, 213 and 130 minutes in, both well inside the
350-minute ceiling. The second of those reproduced the first exactly:
the same 894 steps an epoch and the same losses to five decimal places,
so the work was identical and the kill was not a one-off.

Everything visible from outside the runner was ruled out. The image
differed only in `charset_normalizer` 3.5.2 to 3.5.3 and `packaging` 26.3
to 26.4, with torch, k2 and numpy the same build and every apt version
identical; `OMP_NUM_THREADS=1` is set for all three runs; the corpus came
from the same cache. That leaves the host, and `ubuntu-latest` promises
nothing about how much memory or how many cores it allocates -- the three
runs landed on three different runners.

So this is instrumentation rather than a fix, and the thing it is for is
a question that cannot be answered after the fact: was the runner short
of memory from the start, or did `python3` grow into it? `MemAvailable`
is sampled on the **host**, because the OOM killer decides on the host's
free memory rather than on anything the container reports, and the three
largest resident processes go beside it so that a growing trainer can be
told from a small runner.

What these tests pin is that the sampler **runs** and that what it writes
is **kept**. Both fail silently otherwise: it is backgrounded with its
output redirected to a file, so a syntax error in it would leave an empty
log and a green step, and a log nothing uploads is discarded with the
runner. The sampler is extracted from the workflow and executed, the way
`tests/recipes/test_decode_faster.py` runs `decode_faster.sh`'s awk --
a reimplementation in the test would pass while the shipped one failed.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"


def _steps():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    # Every job's steps, flattened. This was `(job,) = ...values()`, which
    # required the workflow to have exactly one job and so failed outright
    # when the nightly was split into `train` and `decode`. These tests
    # find their step by name, so which job holds it is not their subject.
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def _step(name):
    for step in _steps():
        if step.get("name") == name:
            return step
    raise AssertionError(f"no step named {name!r}")


#: The sampler is a file rather than an inline function because **two
#: jobs** need it: the nightly is split into `train` and `decode`, and
#: both have a memory history worth keeping -- training was SIGKILLed in
#: epochs 4, 4 and 7 before `trim_malloc`, and stage 10 was SIGKILLed
#: with 1,000 of 1,089 utterances decoded.
SAMPLER = REPO_ROOT / ".github" / "sample-memory.sh"


def _sampler_source():
    """The sampler exactly as the workflow ships it."""
    assert SAMPLER.is_file(), f"no sampler at {SAMPLER}"
    return SAMPLER.read_text()


def _sampler_callers():
    """
    Every step that starts the sampler.

    Returns
    -------
    list of dict
        The steps whose `run` invokes the script.
    """
    return [
        step
        for step in _steps()
        if ".github/sample-memory.sh" in str(step.get("run", ""))
    ]


class TestItRecordsTheHost:
    """The facts `ubuntu-latest` does not promise."""

    def test_the_host_is_recorded_before_the_recipe_runs(self):
        names = [step.get("name") for step in _steps()]
        assert "Record what the runner is" in names
        assert names.index("Record what the runner is") < names.index(
            "Run the recipe"
        ), "the host must be recorded before the recipe can exhaust it"

    @pytest.mark.parametrize("fact", ["nproc", "MemTotal", "MemAvailable"])
    def test_it_records_the_facts_that_explain_a_kill(self, fact):
        assert fact in _step("Record what the runner is")["run"]

    def test_it_lands_under_artefacts(self):
        assert "artefacts/host.log" in _step("Record what the runner is")["run"]


class TestItSamplesMemory:
    """A SIGKILL is only readable with free memory sampled beside it."""

    def test_both_jobs_sample(self):
        """
        Training and decoding have each been SIGKILLed, so each needs its
        own memory history. One job sampling and the other not is how a
        kill comes to have no numbers beside it.
        """
        jobs = {
            name
            for name, job in yaml.safe_load(WORKFLOW.read_text())["jobs"].items()
            for step in job["steps"]
            if ".github/sample-memory.sh" in str(step.get("run", ""))
        }
        assert jobs == set(yaml.safe_load(WORKFLOW.read_text())["jobs"]), (
            f"only {sorted(jobs)} sample memory; a job without the sampler "
            f"reports a SIGKILL with nothing to read beside it"
        )

    def test_the_sampler_is_executable(self):
        """
        It is invoked as `.github/sample-memory.sh`, so the mode git
        records decides whether the step runs at all. Read from the index
        rather than the working tree, because Windows reports no execute
        bit for any file.
        """
        completed = subprocess.run(
            ["git", "ls-files", "-s", "--", ".github/sample-memory.sh"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            pytest.skip("git has no index entry for the sampler")
        assert completed.stdout.split()[0] == "100755", (
            "the sampler is not committed executable, so every job that "
            "starts it fails with Permission denied"
        )

    @pytest.mark.parametrize(
        "log", ("artefacts/memory.log", "artefacts/memory-prepare.log")
    )
    def test_the_sampler_writes_under_artefacts(self, log):
        assert any(
            log in str(s["run"]) for s in _sampler_callers()
        ), f"no step writes the sampler's output to {log}"

    def test_every_caller_stops_the_sampler(self):
        for step in _sampler_callers():
            run = str(step["run"])
            assert "trap " in run and "kill" in run, (
                f"{step.get('name')!r} leaves the sampler running, which "
                f"keeps the step alive after the recipe has finished"
            )

    def test_it_samples_the_host_rather_than_the_container(self):
        assert "/proc/meminfo" in _sampler_source()
        for step in _sampler_callers():
            run = str(step["run"])
            assert "sample-memory.sh" not in run.split("docker run")[-1], (
                f"{step.get('name')!r} starts the sampler inside the "
                f"container, whose view of free memory is not what the OOM "
                f"killer acts on"
            )

    @pytest.mark.skipif(
        sys.platform != "linux",
        reason="needs /proc/meminfo and GNU ps, so it runs on the Linux tiers",
    )
    def test_the_shipped_sampler_really_emits_a_sample(self):
        """Run the workflow's own function; an empty log is the failure."""
        # The same flags the step sets, because they are what makes a
        # `head -3` in here fatal: SIGPIPE on `ps`, 141 out of the
        # pipeline, and `errexit` ending the loop after one sample.
        try:
            subprocess.run(
                ["bash", str(SAMPLER)],
                capture_output=True,
                text=True,
                timeout=6,
                env={"PATH": os.environ["PATH"], "SAMPLE_INTERVAL": "1"},
            )
        except subprocess.TimeoutExpired as expired:
            proc = expired
        else:
            raise AssertionError("the sampler returned; it should loop")
        out = (proc.stdout or b"").decode()
        lines = out.splitlines()
        assert len(lines) >= 2, (
            f"sampler stopped after {len(lines)} sample(s); a loop that "
            "dies silently is the failure mode, stderr "
            f"{(proc.stderr or b'').decode()!r}"
        )
        first = lines[0]
        assert re.fullmatch(
            r"\d{2}:\d{2}:\d{2} avail=\d+MiB( \S+=\d+MiB)+ ?",
            first,
        ), (
            f"sampler wrote {first!r}, stderr " f"{(proc.stderr or b'').decode()!r}"
        )


class TestItKeepsWhatItMeasured:
    """A log nothing uploads is discarded with the runner."""

    @pytest.mark.parametrize("log", ["host.log", "memory.log"])
    def test_the_upload_collects_it(self, log):
        step = _step("Upload the scores and logs")
        assert f"artefacts/{log}" in step["with"]["path"]
        assert step["if"] == "always()", (
            "a run that was killed is exactly the run whose numbers are "
            "wanted, so the upload cannot be conditional on success"
        )
