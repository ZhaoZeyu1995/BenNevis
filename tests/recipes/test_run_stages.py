"""
Tests for the recipe's stage selection.

`run.sh` is ten stages, each reading what the ones before it wrote, and
`--stage`/`--stop_stage` choose which to run. Getting that wrong is quiet
and expensive: an off-by-one skips a stage whose output the next one needs,
and the failure appears somewhere else entirely.

The guard expressions are extracted from the script and executed, rather
than reimplemented here, so these tests are about the conditions that ship.
The stage bodies are replaced with an echo, which is what makes it possible
to test the selection without Kaldi.

Tier 1: bash and awk only, and it skips where there is no bash.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EGS = REPO_ROOT / "egs"

#: Every recipe that has been given stage guards. A recipe without them is
#: not a failure here -- the librispeech and timit recipes still lack them --
#: but one that has them must have them consistently.
STAGED = [
    path for path in sorted(EGS.glob("*/*/run.sh")) if "${stage}" in path.read_text()
]
assert STAGED, "no recipe has stage guards; has run.sh been restructured?"

RECIPE = EGS / "yesno" / "asr"
RUN = RECIPE / "run.sh"

# Executing the guards needs a working bash, which Windows does not have for
# this purpose: `shutil.which("bash")` finds C:\Windows\System32\bash.exe,
# the WSL launcher, which exists whether or not a distribution is installed
# and exits 1 when one is not. So the presence of bash is not the question on
# Windows -- and the recipes are Linux and macOS only anyway (see CLAUDE.md).
#
# The structural tests below are pure text and run everywhere; only the ones
# that run the guards are skipped.
needs_bash = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="running the stage guards needs a working bash; on Windows the "
    "bash on PATH is the WSL launcher, and the recipes are not Windows",
)

# Negative stage numbers are part of the convention, not a mistake:
# egs/librispeech/asr3 uses stage -1 for an optional data download.
#
# **Two forms, because the converted recipes went through a predicate.**
# `--stage`/`--stop_stage` is a range and so cannot express "every stage
# but the training", which is exactly what the nightly's decode job
# wants -- it was two invocations of run.sh, and a flag reaching one and
# not the other cost three runs. `run/stage.sh` adds `--skip_stages` and
# `want_stage`, so a converted recipe's guard is one call rather than
# two comparisons. The old form is still read because the unconverted
# recipes still have it, and a recipe must be consistent in whichever it
# uses.
GUARD_RE = re.compile(
    r"^if \[ \$\{stage\} -le (?P<number>-?\d+) \] "
    r"&& \[ \$\{stop_stage\} -ge (?P<same>-?\d+) \]; then$",
    re.MULTILINE,
)
PREDICATE_RE = re.compile(r"^if want_stage (?P<number>-?\d+); then$", re.MULTILINE)

#: The shipped selector, sourced by the tests that run the guards so the
#: answers come from the code the recipes use rather than from a copy.
STAGE_SH = REPO_ROOT / "BenNevis" / "run" / "stage.sh"
LABEL_RE = re.compile(
    r'^\s*echo "\$0: stage (?P<number>-?\d+): (?P<label>[^"]+)"',
    re.MULTILINE | re.IGNORECASE,
)

#: Recipes brought up to the fuller convention: they announce each stage,
#: refuse an inverted range, and stop on a failing stage. yesno gained all
#: three after a stage failed silently and Kaldi's warning about two
#: unreadable files went unnoticed; mini_librispeech was written with them.
#:
#: The stage guards themselves predate this work -- egs/timit and
#: egs/librispeech/asr3 already used them, and asr3 uses stage -1 for an
#: optional download. What those recipes lack is the announcing and the
#: stopping: timit has nine guards and no announcements at all. They are
#: listed here rather than exempted silently, and the membership is itself
#: asserted, so a recipe cannot drift in or out unnoticed. Converting them is
#: its own piece of work on recipes that cannot currently be run to check.
CONVERTED = {"yesno/asr", "mini_librispeech/asr"}


def guards(run=None):
    """The stage guards in the script, in order, as (number, condition)."""
    text = (run or RUN).read_text()
    found = []
    for match in PREDICATE_RE.finditer(text):
        found.append((int(match.group("number")), match.group(0)))
    for match in GUARD_RE.finditer(text):
        assert match.group("number") == match.group("same"), (
            f"stage guard compares {match.group('number')} with "
            f"{match.group('same')}; one of them is a typo"
        )
        found.append((int(match.group("number")), match.group(0)))
    assert found, "no stage guards found; has run.sh been restructured?"
    assert len({"want_stage" in condition for _, condition in found}) == 1, (
        f"{(run or RUN)} mixes the two guard forms; a recipe is either on "
        "run/stage.sh's predicate or on the bare range"
    )
    return sorted(found)


def run_guards(stage, stop_stage, skip_stages=""):
    """
    Which stages run for a given selection, and what the shell said.

    Each guard is executed with its body replaced by an echo, so the
    answer comes from the real expressions rather than from a copy of
    them -- and `run/stage.sh` is **sourced** rather than reimplemented,
    so `want_stage` is the one the recipes call.

    `check` is deliberately off: the selector *exits* on an inverted
    range and on a skip that skips nothing, which are two of the things
    worth testing, and an exit before any guard runs selects nothing.
    """
    lines = [
        "set -eo pipefail",
        f"stage={stage}",
        f"stop_stage={stop_stage}",
        f'skip_stages="{skip_stages}"',
        f". {STAGE_SH}",
    ]
    for number, condition in guards():
        lines.append(condition)
        lines.append(f'    echo "{number}"')
        lines.append("fi")
    completed = subprocess.run(
        ["bash", "-c", "\n".join(lines)],
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        [int(line) for line in completed.stdout.split()],
        completed.returncode,
        completed.stderr,
    )


def select(stage, stop_stage, skip_stages=""):
    """The stages that run, discarding the status and the message."""
    return run_guards(stage, stop_stage, skip_stages)[0]


@pytest.mark.parametrize(
    "run", STAGED, ids=[p.relative_to(EGS).parent.as_posix() for p in STAGED]
)
class TestEveryStagedRecipe:
    """
    The structural rules, applied to every recipe that has stage guards.

    Written as a parametrised class so a new recipe is covered by adding the
    guards rather than by remembering to add tests.
    """

    def test_the_stages_are_contiguous(self, run):
        """
        A gap is a stage nobody can select by number and a repeat is two
        stages that cannot be run apart. The first number is not required to
        be zero: asr3 starts at -1 for an optional download.
        """
        numbers = [number for number, _ in guards(run)]
        assert numbers == list(range(numbers[0], numbers[0] + len(numbers))), numbers

    def test_every_stage_announces_itself_where_converted(self, run):
        name = run.relative_to(EGS).parent.as_posix()
        text = run.read_text()
        labelled = {int(m.group("number")) for m in LABEL_RE.finditer(text)}
        numbers = {number for number, _ in guards(run)}
        if name in CONVERTED:
            assert labelled == numbers, (
                f"{name} is listed as converted but labels {sorted(labelled)} "
                f"for stages {sorted(numbers)}"
            )
        else:
            assert (
                labelled != numbers
            ), f"{name} now announces every stage; add it to CONVERTED"

    def test_the_options_are_declared_before_parse_options(self, run):
        text = run.read_text()
        assert text.index("\nstage=") < text.index("parse_options.sh")
        assert text.index("\nstop_stage=") < text.index("parse_options.sh")

    def test_an_inverted_range_is_refused_where_the_recipe_does_so(self, run):
        """
        Only the converted recipes do this; see CONVERTED. The refusal
        itself lives in `run/stage.sh`, which they source, so what each
        recipe owes is the sourcing -- one implementation rather than a
        copy per recipe.
        """
        name = run.relative_to(EGS).parent.as_posix()
        if name not in CONVERTED:
            pytest.skip(f"{name} has not been converted")
        assert ". ./run/stage.sh" in run.read_text()
        assert "-gt ${stop_stage}" in STAGE_SH.read_text()

    def test_the_skip_option_is_declared_where_converted(self, run):
        """
        `parse_options.sh` only accepts a flag whose variable already
        exists, so `--skip_stages` has to be declared above the call --
        and the nightly passes it to both converted recipes, where an
        unknown option is fatal.
        """
        name = run.relative_to(EGS).parent.as_posix()
        text = run.read_text()
        if name not in CONVERTED:
            pytest.skip(f"{name} has not been converted")
        assert text.index("\nskip_stages=") < text.index("parse_options.sh")

    def test_it_stops_on_a_failing_stage_where_converted(self, run):
        """
        `set -e` plus `pipefail`. Without them a stage can fail and the recipe
        carries on with partial inputs, which is how Kaldi warning about two
        unreadable files went unnoticed on yesno.

        Asserted only for the recipes converted so far, and the membership of
        that set is itself checked below -- so a recipe cannot be quietly
        added to the exemption.
        """
        name = run.relative_to(EGS).parent.as_posix()
        text = run.read_text()
        stops = "set -eo pipefail" in text or "set -euo pipefail" in text
        if name in CONVERTED:
            assert stops, f"{name} is listed as converted but does not stop"
        else:
            assert not stops, f"{name} now stops on failure; add it to CONVERTED"


class TestStageNumbering:
    def test_the_stages_are_contiguous_from_zero(self):
        """
        A gap would mean a stage nobody can select by number, and a repeat
        would mean two stages that cannot be run separately.
        """
        numbers = [number for number, _ in guards()]
        assert numbers == list(range(len(numbers))), numbers

    def test_every_stage_announces_itself(self):
        """
        So a log says which stage is running. Finding out from the first
        error message instead is how a re-run from the wrong stage goes
        unnoticed.
        """
        text = RUN.read_text()
        labelled = {int(m.group("number")) for m in LABEL_RE.finditer(text)}
        assert labelled == {number for number, _ in guards()}

    def test_the_options_are_declared_before_parse_options(self):
        """
        Kaldi's parse_options.sh only accepts a flag whose variable already
        exists, so --stage would be rejected outright otherwise.
        """
        text = RUN.read_text()
        assert text.index("\nstage=") < text.index("parse_options.sh")
        assert text.index("\nstop_stage=") < text.index("parse_options.sh")

    def test_the_default_runs_everything(self):
        text = RUN.read_text()
        stage = re.search(r"^stage=(\d+)$", text, re.MULTILINE)
        stop = re.search(r"^stop_stage=(\d+)$", text, re.MULTILINE)
        assert stage and stop
        assert int(stage.group(1)) == 0
        assert int(stop.group(1)) >= len(guards()) - 1


@needs_bash
class TestSelection:
    def test_the_default_selects_every_stage(self):
        numbers = [number for number, _ in guards()]
        assert select(0, 100) == numbers

    def test_a_single_stage_selects_only_itself(self):
        for number, _ in guards():
            assert select(number, number) == [number]

    def test_a_range_is_inclusive_at_both_ends(self):
        assert select(2, 4) == [2, 3, 4]

    def test_starting_late_skips_the_earlier_stages(self):
        numbers = [number for number, _ in guards()]
        assert select(5, 100) == [n for n in numbers if n >= 5]

    def test_stopping_early_skips_the_later_stages(self):
        assert select(0, 1) == [0, 1]

    def test_an_inverted_range_selects_nothing(self):
        """
        The script refuses this before reaching any stage, but the guards
        must not quietly run something if it ever got through.
        """
        assert select(5, 2) == []


class TestInvertedRangeIsRefused:
    def test_the_selector_rejects_a_stage_past_stop_stage(self):
        """
        Rather than exiting 0 having done nothing, which in CI is
        indistinguishable from success.
        """
        text = STAGE_SH.read_text()
        assert "-gt ${stop_stage}" in text
        guard = text[text.index("-gt ${stop_stage}") :]
        assert "exit 1" in guard[:400]

    @needs_bash
    def test_it_refuses_rather_than_doing_nothing(self):
        stages, status, stderr = run_guards(5, 2)
        assert stages == []
        assert status == 1, stderr
        assert "past --stop_stage" in stderr


@needs_bash
class TestSkippingAStage:
    """
    **`--skip_stages` exists for one caller and one defect class.** The
    nightly's `decode` job prepares stages 0 to 4, loads a checkpoint
    somebody else trained and decodes from stage 6 -- which a range
    cannot express, so it was two invocations of `run.sh`. Every flag
    had to reach both, and `--lm`, `--kaldi_decode` and `--topos` each
    reached one of them, each dying on a directory the other call was
    meant to have built. One invocation cannot have that defect.
    """

    def test_it_takes_the_stage_out_of_the_middle(self):
        numbers = [number for number, _ in guards()]
        assert select(0, 100, "5") == [n for n in numbers if n != 5]

    def test_it_takes_several(self):
        numbers = [number for number, _ in guards()]
        assert select(0, 100, "5 6") == [n for n in numbers if n not in (5, 6)]

    def test_commas_separate_as_well_as_spaces(self):
        """
        Because `--skip_stages 5,6` is the form a reader expects of a
        list in one argument, and quoting a space inside a workflow's
        shell is where this repository's worst defects live.
        """
        assert select(0, 100, "5,6") == select(0, 100, "5 6")

    def test_skipping_nothing_is_the_default(self):
        numbers = [number for number, _ in guards()]
        assert select(0, 100) == numbers

    def test_a_number_outside_the_range_is_refused(self):
        """
        It would skip nothing, and what it would not skip is hours of
        training -- `--skip_stages 50` is a plausible typo for 5. A
        refusal is the only form of this that is loud.
        """
        _stages, status, stderr = run_guards(0, 4, "5")
        assert status == 1
        assert "skips nothing" in stderr

    def test_something_that_is_not_a_number_is_refused(self):
        _stages, status, stderr = run_guards(0, 100, "five")
        assert status == 1
        assert "not a" in stderr

    def test_a_refusal_runs_no_stage_at_all(self):
        """
        Paired with the two above: a selector that printed the message
        and carried on would have trained anyway.
        """
        assert run_guards(0, 4, "5")[0] == []
        assert run_guards(0, 100, "five")[0] == []
