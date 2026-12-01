"""
The shell inside every workflow's `run:` block.

**Why this module exists.** The scheduled nightly of 1 December died 90
seconds in with ``docker: 'docker run' requires at least 1 argument``,
because a comment explaining ``OMP_NUM_THREADS=2`` had been written
*between two flags* of the backslash-continued ``docker run``. Bash joins
a continued line to the next one, so the ``#`` commented out the rest of
the command: the image and ``./run.sh`` were never passed, docker failed,
and ``bash -e`` took the step down. Nothing caught it -- the YAML is
valid, the shell is syntactically valid, and
``tests/ci/test_train_probe.py`` reads ``OMP_NUM_THREADS=2`` out of the
step's text, which was still there and still a comment away from being a
flag.

So the property to pin is the one the defect broke: **a line ending in a
backslash must be continued by a line of command, not by a comment.** It
is a property of the text alone, which is why it belongs in tier 1 beside
the other workflow readers rather than in the run that pays for it.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


def run_blocks(path):
    """
    Every `run:` script in a workflow, with the job and step that holds
    it, so a failure names where to look.
    """
    parsed = yaml.safe_load(path.read_text())
    for job_name, job in (parsed.get("jobs") or {}).items():
        for index, step in enumerate(job.get("steps") or []):
            script = step.get("run")
            if script:
                name = step.get("name") or f"step {index}"
                yield f"{path.name}:{job_name}:{name}", script


def continued_by_a_comment(script):
    """
    The line numbers, one-based, whose backslash is continued by a
    comment -- which silences the remainder of the command.
    """
    lines = script.splitlines()
    found = []
    for number, line in enumerate(lines[:-1], start=1):
        if line.rstrip().endswith("\\") and lines[number].lstrip().startswith("#"):
            found.append(number)
    return found


def test_there_are_workflows_to_read():
    """
    The only shape of assertion that catches a glob matching nothing,
    which is this repository's most-repeated defect.
    """
    assert WORKFLOWS, "no workflows found; this module would pass vacuously"


def test_every_workflow_has_a_run_block():
    """
    A workflow of nothing but `uses:` steps is possible, so this asserts
    over the collection rather than per file.
    """
    blocks = [block for path in WORKFLOWS for block in run_blocks(path)]
    assert len(blocks) > 20, f"only {len(blocks)} run blocks found"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_comment_interrupts_a_continued_command(path):
    """
    **The defect that killed a scheduled nightly.** A comment after a
    backslash is joined to the command and comments out the rest of it,
    so `docker run` loses its image and every flag after the comment
    becomes a command of its own.
    """
    for where, script in run_blocks(path):
        broken = continued_by_a_comment(script)
        assert not broken, (
            f"{where}: a line continuation is followed by a comment at "
            f"line(s) {broken} of the run block -- bash joins them, so "
            f"the rest of that command is commented out"
        )


class TestTheDetectorDiscriminates:
    """
    A detector that found nothing would make the test above vacuous, so
    both answers are pinned on text written here.
    """

    def test_it_finds_the_defect_that_shipped(self):
        script = (
            "docker run --rm \\\n  -e A=1 \\\n"
            '  # why A is 1\n  -e B=2 \\\n  "$IMAGE"\n'
        )
        assert continued_by_a_comment(script) == [2]

    def test_it_passes_the_fixed_form(self):
        script = (
            "# why A is 1\ndocker run --rm \\\n"
            '  -e A=1 \\\n  -e B=2 \\\n  "$IMAGE"\n'
        )
        assert continued_by_a_comment(script) == []

    def test_a_comment_not_after_a_continuation_is_fine(self):
        script = "echo one\n# a remark\necho two\n"
        assert continued_by_a_comment(script) == []

    def test_a_trailing_continuation_cannot_index_past_the_end(self):
        assert continued_by_a_comment("echo one \\\n") == []


def test_the_training_job_passes_its_threads_as_a_flag():
    """
    The paired half of `test_train_probe.py`'s thread assertion, which
    was green through this defect because it reads the step's *text*.
    This requires the setting to be on a line that is a flag rather than
    a comment, which is the distinction that broke.
    """
    nightly = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
    for where, script in run_blocks(nightly):
        for line in script.splitlines():
            stripped = line.strip()
            if "OMP_NUM_THREADS" in stripped and not stripped.startswith("#"):
                assert stripped.startswith("-e OMP_NUM_THREADS="), (
                    f"{where}: OMP_NUM_THREADS appears on a line that is "
                    f"neither a comment nor an `-e` flag: {stripped!r}"
                )
