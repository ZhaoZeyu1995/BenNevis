"""
Tests for the recipe job's timeout against the platform's own limit.

A hosted GitHub runner kills a job at **360 minutes** whatever the
workflow asks for, so a `timeout-minutes` above that is not a longer
budget -- it is a workflow that no longer states when it expects to be
finished, and the job dies at six hours with GitHub's message rather than
the repository's. Below the measured run time it is the opposite problem:
a slow day reports as a failure.

The ceiling was 300 while mini-librispeech's epochs were believed to take
ten minutes. They take twenty, measured over the twelve epochs of run
45202289714, which was cancelled with only stage 10 outstanding. 350
leaves margin inside the platform limit.

What is pinned is the bracket, not the number: raising 350 to 355 needs no
edit here, and raising it to 400 does.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

#: What a hosted runner enforces regardless of the workflow, in minutes.
RUNNER_CEILING = 360

#: Four hours of training for twelve epochs, plus graphs and decoding, so
#: a ceiling below this would fail a healthy run.
MEASURED_RUN_MINUTES = 300


def jobs() -> dict:
    """
    Every job in the nightly, by name.

    The workflow is two jobs now -- `train` for stages 0 to 5 and
    `decode` for the rest -- so a single `training_job()` no longer
    describes it. Each needs its own ceiling, and the training one is
    what the measured-run figure below is about.
    """
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def training_job() -> dict:
    """
    The job that trains, which is the one a long run threatens.

    Returns
    -------
    dict
        The job holding the step that runs stage 5.
    """
    for job in jobs().values():
        for step in job["steps"]:
            if '--stop_stage "${STOP_STAGE:-5}"' in str(step.get("run", "")):
                return job
    raise AssertionError("no job runs the recipe up to stage 5")


def test_the_job_states_a_timeout():
    """
    Without one the job runs to the platform's six hours.

    A recipe that hangs would then hold a runner for six hours before
    anyone heard about it, and the workflow would say nothing about how
    long it expects to take.
    """
    assert "timeout-minutes" in training_job(), "the recipe job has no timeout"


def test_the_timeout_fits_inside_the_runner_ceiling():
    """
    Above 360 the number is a fiction: the runner kills the job anyway.

    Worth asserting rather than trusting, because nothing fails when it
    is wrong -- the job simply dies at six hours with a message that does
    not mention this file.
    """
    assert training_job()["timeout-minutes"] <= RUNNER_CEILING


def test_the_timeout_allows_a_measured_run_to_finish():
    """A ceiling under the real run time turns a slow day into a failure."""
    assert training_job()["timeout-minutes"] >= MEASURED_RUN_MINUTES


def test_a_recipe_container_has_room_for_audio_batches():
    """
    DataLoader workers pass batches through shared memory, of which Docker
    allows 64MB. Eight prefetched batches of four 32-second waveforms are 62MB,
    and running out is a bus error that names nothing.
    """
    workflow = yaml.safe_load(WORKFLOW.read_text())
    commands = [
        command
        for job in workflow["jobs"].values()
        for step in job["steps"]
        for command in step.get("run", "").replace("\\\n", " ").splitlines()
        if "docker run" in command and "./run.sh" in command
    ]
    assert len(commands) == 2
    for command in commands:
        assert "--shm-size=1g" in command
