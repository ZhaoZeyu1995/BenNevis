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


class TestTheDecodeJobInvokesTheRecipeOnce:
    """
    **The defect class this replaces, and why a structural guard
    retires it.**

    The `decode` job used to invoke `run.sh` twice: `--stop_stage 4` to
    prepare the data, the lexicon, the language directories and Kaldi's
    graphs, and `--stage 6` to predict, decode, align and score. A flag
    given to the second alone was absent from the first, so whatever
    the first was meant to build was missing when the second asked for
    it -- and that happened three times, each one past the comment the
    previous fix had left above the command:

    - `--lm` reached the decode alone, built the tgsmall graph and died
      on `data/lang_test_tgmed_ctc/words.txt` (run 47206266867).
    - `--kaldi_decode`, which gates stage 4, reached the decode alone
      and died on that directory's `TLG.fst`.
    - `--topos`, which gates stages 3 and 4, reached the decode alone
      and died on `data/lang_mmictc/words.txt` (runs 48484539289 and
      48487050836) -- **past the test that replaced the comments**,
      because that test's own exemption list named `--topos`.

    The test that caught the shape derived the stages each flag gates
    from `run.sh` and required a flag gating stage 4 or earlier to
    reach both calls. It is gone, and not because it was inconvenient:
    the job invokes the recipe **once** now, `--skip_stages 5` taking
    the training out of a single range, so there is no second call for
    a flag to miss. A derived check is still a check on a structure,
    and the structure is what changed.

    What is left to pin is that structure, which is this class. Were
    the split to come back, `--lm` would be one flag and one array
    again and nothing would say so.
    """

    @staticmethod
    def invocations(job):
        """Every step of `job` whose shell invokes `./run.sh`."""
        found = []
        for name, step in [
            (step.get("name") or "?", step) for step in workflow()["jobs"][job]["steps"]
        ]:
            run = str(step.get("run") or "")
            if any(
                "./run.sh" in line and not line.strip().startswith("#")
                for line in run.splitlines()
            ):
                found.append(name)
        return found

    def test_the_decode_job_calls_it_exactly_once(self):
        assert self.invocations("decode") == ["Prepare, decode and align"], (
            "the decode job invokes run.sh more than once, so a flag can "
            "reach one call and not another -- the defect --skip_stages "
            "was added to retire. See this class's docstring."
        )

    def test_the_train_job_calls_it_exactly_once_too(self):
        # Paired, so a reader that found nothing could not make the
        # assertion above pass: the train job has always had one call.
        assert self.invocations("train") == ["Run the recipe"]

    def test_the_one_call_skips_the_training_rather_than_narrowing(self):
        """
        `--skip_stages 5` is what makes one call cover both halves. A
        call that narrowed the range instead would be the old shape
        with one of its two steps deleted, which decodes without having
        prepared or prepares without decoding.
        """
        body = self.body("Prepare, decode and align")
        assert "--skip_stages 5" in body
        assert "--stage 6" not in body

    def test_the_recipes_accept_it(self):
        """
        `parse_options.sh` makes an unknown option fatal, so a recipe
        that does not declare `skip_stages` would die on the flag --
        and yesno is the scheduled recipe.
        """
        for recipe in RECIPES:
            assert "skip_stages" in recipe_options(recipe), recipe

    @staticmethod
    def body(name):
        """The shell of the named step, from any job that holds it."""
        for _, step_name, body in steps_that_run_the_recipe():
            if step_name == name:
                return body
        raise AssertionError(f"no step named {name!r} invokes run.sh")
