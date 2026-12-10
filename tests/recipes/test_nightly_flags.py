"""
Every flag the nightly gives `run.sh` must be one that recipe declares.

**This is the general form of a defect hit three times in one day.**
`run/parse_options.sh` makes an unknown option **fatal** -- deliberately,
so that `--stop_stge 4` cannot quietly run every stage -- so a flag the
recipe does not declare does not degrade, it kills the run. And the
nightly runs two recipes from one set of steps, while the migration off
Kaldi has proceeded **per recipe**, so flags legitimately exist on one
and not the other:

- `--model`, fixed in #183: the capture fallback was `rnnp` for both
  while mini-librispeech had moved to `conformer`.
- `--lm`, fixed in #190: the language-table comparison passed
  `${LM:-tgmed}` to yesno, whose graphs are `data/lang_test_tg_*`.
  Three scheduled nightlies failed on it.
- `--kaldi_decode`, caught here before merging: yesno has no such
  option, so the flag would have killed every scheduled run.

The first two were found by a run and by three runs. This test is what
makes the third kind cheap: it reads the flags out of the workflow and
the declarations out of each recipe, and fails in tier 1.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

#: The recipes the nightly can run. yesno is the scheduled default and
#: mini-librispeech is what a dispatch asks for; both are named in the
#: workflow's own `case` blocks.
RECIPES = ("egs/yesno/asr", "egs/mini_librispeech/asr")


def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def recipe_options(recipe):
    """
    Every option a recipe's `run.sh` declares.

    `parse_options.sh` sets a shell variable per `--name`, turning
    dashes into underscores, so a declared option is a top-level
    assignment above the `parse_options.sh` call.
    """
    text = (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")
    head = text.split("parse_options.sh")[0]
    return {
        name.replace("_", "-")
        for name in re.findall(r"^([a-z][a-z0-9_]*)=", head, re.M)
    } | {name for name in re.findall(r"^([a-z][a-z0-9_]*)=", head, re.M)}


CASE = re.compile(r'case\s+"\$\{RECIPE\}"\s+in(.*?)\besac\b', re.S)


def flag_targets(body):
    """
    Which recipes each `--flag` in this step is given to.

    Returns a mapping from flag to the set of recipes it can reach:
    every recipe when the flag is passed unconditionally, and only the
    recipes an enclosing `case "${RECIPE}"` arm names when it is
    guarded.

    **The arms are parsed rather than matched by proximity.** The first
    version of this matched the recipe pattern, then any run of
    non-semicolon characters, then the flag -- which failed for an arm
    whose body spans lines containing a `;` -- an `if [ -n ... ]; then`
    inside the arm -- and so reported a correctly guarded flag as
    unconditional. A regex that stops at the wrong delimiter is the
    same family as a scan that matches a substring of a name.
    """
    targets = {}

    def record(flags, recipes):
        for flag in flags:
            targets.setdefault(flag, set()).update(recipes)

    unguarded = body
    for block in CASE.findall(body):
        unguarded = unguarded.replace(block, "")
        for arm in block.split(";;"):
            if ")" not in arm:
                continue
            pattern, _, content = arm.partition(")")
            named = set(re.findall(r"egs/[\w/]+", pattern))
            if not named:
                continue
            record(_flags(content), named)

    record(_flags(unguarded), set(RECIPES))
    return targets


def _flags(text):
    """Every `--flag` handed to `run.sh` in this fragment."""
    flags = set()
    for group in re.findall(r"opts\+?=\((.*?)\)", text, re.S):
        flags |= set(re.findall(r"--([a-z][a-z0-9_-]*)", group))
    for line in text.splitlines():
        if "run.sh" in line and not line.strip().startswith("#"):
            flags |= set(re.findall(r"--([a-z][a-z0-9_-]*)", line))
    return flags


def steps_that_run_the_recipe():
    """Every step whose shell invokes `run.sh`."""
    found = []
    for job_name, job in workflow()["jobs"].items():
        for step in job["steps"]:
            body = step.get("run") or ""
            if "run.sh" in body:
                found.append((job_name, step.get("name") or "?", body))
    return found


class TestEveryFlagIsDeclaredByTheRecipe:
    def test_the_steps_are_found(self):
        # Two wildcards' worth of searching; finding none would make
        # every assertion below vacuous.
        found = steps_that_run_the_recipe()
        assert found, "no nightly step invokes run.sh"
        assert len(found) >= 2, [(j, n) for j, n, _ in found]

    def test_each_recipe_declares_what_it_is_given(self):
        """
        The property. A flag passed unconditionally must be declared by
        **every** recipe the nightly runs; one passed inside a `case`
        need only be declared by the recipes that case names.
        """
        declared = {recipe: recipe_options(recipe) for recipe in RECIPES}
        for job_name, step_name, body in steps_that_run_the_recipe():
            for flag, targets in sorted(flag_targets(body).items()):
                for recipe in sorted(targets & set(RECIPES)):
                    assert flag in declared[recipe], (
                        f"{job_name}/{step_name} passes --{flag} to "
                        f"{recipe}, whose run.sh does not declare it -- "
                        "parse_options.sh makes an unknown option fatal, "
                        "so this kills the run"
                    )

    def test_the_declaration_reader_finds_the_known_options(self):
        """
        Paired with the test above, so a reader that found nothing could
        not make it pass. These four are declared by both recipes and
        are what the nightly actually varies.
        """
        for recipe in RECIPES:
            options = recipe_options(recipe)
            for name in ("stage", "stop_stage", "topos", "nj"):
                assert name in options, (recipe, name)

    def test_kaldi_decode_is_not_passed_to_a_recipe_without_it(self):
        """
        The instance that prompted this file, kept as its own assertion
        so the reason stays legible: yesno's lane cannot be optional
        until its decode, prediction and alignment have moved off
        Kaldi's language directory, so it carries no `kaldi_decode` and
        must not be handed one.
        """
        assert "kaldi_decode" not in recipe_options("egs/yesno/asr")
        assert "kaldi_decode" in recipe_options("egs/mini_librispeech/asr")
        for _job, _name, body in steps_that_run_the_recipe():
            if "kaldi_decode" not in body:
                continue
            assert "egs/mini_librispeech/asr)" in body, (
                "kaldi_decode is passed without naming the recipe that " "declares it"
            )


class TestAFlagGatingPreparationReachesTheRebuild:
    """
    **A flag that gates a stage the rebuild step runs must be passed to
    the rebuild step, not only to the decode.**

    The `decode` job invokes `run.sh` twice: once as
    `--stop_stage 4`, which prepares the data, the lexicon, the
    language directories and Kaldi's graphs, and once as `--stage 6`,
    which predicts, decodes, aligns and scores. A flag given to the
    second alone is absent from the first, so whatever the first was
    meant to build is missing when the second asks for it.

    This has now happened twice on the same path. `--lm` reached the
    decode alone, built the `tgsmall` graph and then looked for the
    `tgmed` one, and run 47206266867 died on
    `data/lang_test_tgmed_ctc/words.txt`; the fix left a comment in the
    rebuild step saying exactly that. Then #194 added
    `--kaldi_decode`, which gates **stage 4**, to the decode call only,
    and a decode-only dispatch died on
    `data/lang_test_tgmed_ctc/TLG.fst` -- same directory, same step,
    same shape, with the warning already written above the command.

    So the comment is not the guard; this is. It derives the stages each
    option gates from `run.sh` rather than holding a list, because a
    list is the thing that goes stale when the next flag is added --
    which is the whole history of this defect.
    """

    @staticmethod
    def flags_passed(body):
        """
        Every `--flag` an invocation in this step adds, **reading the
        commands and not the comments.**

        The first version of this did not strip comments, and the
        mutation that reverts the fix *survived it*: removing
        `lm_opt+=(--kaldi_decode true)` leaves the comment above it
        explaining what `--kaldi_decode` gates, so the flag was still
        "found" in the step. That is the seventh time in this work a
        scan has matched its own explanatory prose -- and the first
        time inside a test written to catch a different class of
        defect, which is the part worth remembering.
        """
        import re

        commands = "\n".join(
            line for line in body.splitlines() if not line.strip().startswith("#")
        )
        return set(re.findall(r"(--[a-z_]+)", commands))

    @staticmethod
    def stages_gated(option):
        """
        Which stages of mini-librispeech's `run.sh` test `option`'s
        variable, read off the script.
        """
        import re

        text = (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
            encoding="utf-8"
        )
        variable = option.lstrip("-")
        starts = [
            (int(m.group(1)), m.start())
            for m in re.finditer(r"\[ \$\{stage\} -le (\d+) \]", text)
        ]
        gated = set()
        for index, (number, position) in enumerate(starts):
            end = starts[index + 1][1] if index + 1 < len(starts) else len(text)
            block = text[position:end]
            # Strip comments, which is this repository's most-repeated
            # test defect -- a scan matching its own explanatory prose.
            commands = "\n".join(
                line for line in block.splitlines() if not line.strip().startswith("#")
            )
            if re.search(r"\$\{%s\}" % re.escape(variable), commands):
                gated.add(number)
        return gated

    @staticmethod
    def body(name):
        """The shell of the named step, from any job that holds it."""
        for _, step_name, body in steps_that_run_the_recipe():
            if step_name == name:
                return body
        raise AssertionError(f"no step named {name!r} invokes run.sh")

    def test_every_such_flag_reaches_both_invocations(self):
        decode = self.body("Decode and align")
        rebuild = self.body("Rebuild the recipe's inputs")
        rebuild_flags = self.flags_passed(rebuild)
        missing = []
        for option in sorted(self.flags_passed(decode)):
            if option in ("--stage", "--stop_stage", "--topos", "--model"):
                # The two invocations differ in these by design: the
                # stage range is the split itself, and `--topos` and
                # `--model` are passed to both already where they
                # matter.
                continue
            gated = self.stages_gated(option)
            if any(number <= 4 for number in gated) and option not in rebuild_flags:
                missing.append(f"{option} gates stage(s) {sorted(gated)}")
        assert not missing, (
            "these are passed to the decode but gate a stage the "
            "rebuild runs, so what they ask for is never built: "
            f"{missing}"
        )

    def test_the_detector_finds_the_stages_it_is_meant_to(self):
        """
        Paired, so a reader that matched nothing could not make the
        test above vacuous -- the shape the `G.fst` gate needed.
        """
        assert 4 in self.stages_gated("--kaldi_decode"), (
            "the stage-4 gate on Kaldi's lane is no longer detectable, "
            "so the test above has stopped checking anything"
        )
        assert self.stages_gated("--lm"), "--lm gates no stage?"
