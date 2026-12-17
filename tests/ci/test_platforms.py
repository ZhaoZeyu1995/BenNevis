"""
Tests that CI still covers every platform the library claims to support.

Tier 1 stopped running on macOS on 23 November, because the macOS pool
failed to assign a runner four times in one day -- `cancelled`, with
`runner_name: ""`, zero steps and exactly 15m02s of queueing each time --
and every one of those cost a re-run before a green PR could merge. That
was a judgement about allocation, not about coverage: it is only safe
because tiers 1b and 2 still run there, carrying torch and k2.

So what is pinned here is the thing that judgement depends on. Dropping
one tier's macOS job is a trade; dropping the last one would end macOS
coverage altogether, and nothing would say so -- CI would simply go green
on two platforms while CLAUDE.md claimed three. The same holds for
Windows, where `as_posix()` and the `bash` probe are three real tier 1
breakages that no other platform showed.

The matrix shape is read rather than asserted, so putting macOS back into
tier 1 needs no change here.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path
from typing import Dict, Set

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"

#: The platforms the library supports, and so the ones CI must exercise.
#: Not the recipes, which are Linux and macOS only -- see CLAUDE.md.
SUPPORTED = {"ubuntu-latest", "macos-latest", "windows-latest"}

#: The jobs that run tests, by the id they carry in the workflow.
TEST_JOBS = ("test-tier1", "test-torch", "test-k2")


def jobs() -> Dict[str, dict]:
    """
    The workflow's jobs.

    Returns
    -------
    dict
        Job id to job body.
    """
    return yaml.safe_load(CI.read_text())["jobs"]


def platforms_of(job_id: str) -> Set[str]:
    """
    Every operating system a job runs on.

    Arguments
    ---------
    job_id: str
        The job's id in the workflow.

    Returns
    -------
    set of str
        The runner labels, gathered from both the matrix's `os` axis and
        any `include` entries, since the two are combined at run time and
        reading only one would miss half the matrix.
    """
    matrix = jobs()[job_id]["strategy"]["matrix"]
    # `or []` and not a default: an `include:` key left behind with its
    # last entry removed parses as None, and iterating that raised a
    # TypeError where the point is to report the missing platform.
    found = set(matrix.get("os") or [])
    for entry in matrix.get("include") or []:
        if "os" in entry:
            found.add(entry["os"])
    return found


def test_the_test_jobs_are_all_present():
    """Guards the ids the rest of the file rests on."""
    missing = [j for j in TEST_JOBS if j not in jobs()]
    assert not missing, f"{missing} no longer exist in ci.yml"


@pytest.mark.parametrize("platform", sorted(SUPPORTED))
def test_every_supported_platform_is_tested_somewhere(platform):
    """
    A platform CI stops running is a platform the library stops supporting.

    Tier 1 may drop one, as it did with macOS over runner allocation. The
    last tier covering a platform may not.
    """
    covering = [j for j in TEST_JOBS if platform in platforms_of(j)]
    assert covering, f"no CI job runs on {platform}"


@pytest.mark.parametrize("job_id", TEST_JOBS)
def test_no_job_runs_on_an_unsupported_platform(job_id):
    """A runner label nobody meant to add is a cost with no coverage."""
    extra = platforms_of(job_id) - SUPPORTED
    assert not extra, f"{job_id} runs on {extra}"


def test_linux_runs_every_tier():
    """
    The cheapest platform is the one that must never be narrowed.

    Linux is where the Python sweep lives and where tier 3 runs, so a tier
    that stopped running there would be a tier that effectively stopped
    running.
    """
    for job_id in TEST_JOBS:
        assert "ubuntu-latest" in platforms_of(job_id), job_id


class TestWhereMacosIsAndIsNot:
    """
    macOS runs tier 2 and not tier 1 or tier 1b, and that is an
    allocation decision rather than a coverage one.

    **The tests above cannot express it**, deliberately: they ask whether
    each platform is tested *somewhere*, which is the right question for
    coverage and says nothing about which tier carries it. What is pinned
    here is the reasoning, because the reasoning has a machine-checkable
    counterpart and a comment does not -- this file's own rule that a
    stale comment is a defect, applied to a comment that is currently
    true.
    """

    def test_tier_1b_does_not_run_on_macos(self):
        """
        Twelve allocation faults in one day on this job, across five
        pull requests -- `cancelled`, `runner_name: ""`, zero steps and
        about 15m02s of queueing each time, twelve re-runs, and no real
        defect among them.

        Asserted so that putting it back is a **decision** rather than a
        drift, and so that whoever does it meets the reason first.
        """
        assert "macos-latest" not in platforms_of("test-torch"), (
            "tier 1b is on macOS again; if the pool has settled that is "
            "welcome, but the comment above the job in ci.yml records "
            "twelve allocation faults in a day and should be updated with "
            "whatever evidence says it has stopped"
        )

    def test_but_tier_2_still_does_and_that_is_the_whole_argument(self):
        """
        **The coupling that matters.** Dropping tier 1b from macOS is
        defensible only because tier 2 still runs there, carrying torch
        *and* k2 -- so the one genuine Darwin risk this project has
        recorded, a k2 wheel missing for macOS at a given torch pin, is
        still caught. Drop macOS from tier 2 as well and Darwin is
        uncovered while `ci.yml`'s comment claims it is not, which is a
        gate that has stopped gating and says nothing.
        """
        assert "macos-latest" in platforms_of("test-k2"), (
            "macOS has left tier 2 as well, so nothing exercises Darwin at "
            "all -- and tier 1b's comment in ci.yml justifies its own "
            "absence by tier 2's presence, so that comment is now false"
        )

    def test_windows_is_not_treated_as_interchangeable(self):
        """
        Six real tier failures have been Windows-only -- `as_posix()`, the
        execute bit, the `bash` probe, `resource`, a path compared by its
        slashes and `time.monotonic`'s 15.6ms granularity -- and no other
        tier runs there at tier 1b's cost.
        """
        for job_id in ("test-torch", "test-k2"):
            assert "windows-latest" in platforms_of(job_id), job_id
