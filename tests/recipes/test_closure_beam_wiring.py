"""
Tests for the closure-beam comparison stage 10 can run.

The non-emitting closure grows the token list to some 74,000 where the
frame's own cap keeps 4,570, so **94% of what it expands dies in the
same frame**, and bounding it measured 2.0x to 2.6x with the words
unchanged -- on *synthetic* acoustics, over twelve utterances. A default
that changes the search wants a WER on real posteriors, and the only
honest way to get one is to decode the **same** posteriors twice: two
runs would be two models, and this corpus's own spread is 0.65 points.

**That measurement exists now and it is why 24 is the default.** Run
46313131471 decoded mini-librispeech's `dev_clean_2` twice from one
checkpoint, and the two `hyp.wrd.trn` files are **byte-identical** --
1,089 utterances, 47.52% either way -- for 658.7s of search against
1,073.2s, which is 1.63x. So the sweep this stage exists for has
answered its question, and what it is kept for is re-asking it: the
sentinel is `default` rather than a number, and `inf` is the unbounded
closure the comparison was against.

What these tests pin is the part that would quietly cost something:

* the **sweep's default is `default` alone**, so a scheduled nightly
  decodes once as it always has -- an extra decode of mini-librispeech is
  twenty minutes of a 120-minute job;
* the **decoder's own default is 24**, read off the parser rather than
  matched as a substring, because that number is the whole of this
  change and a recipe passing no flag is what carries it;
* the `default` decode still writes `dec_k2_<set>`, because that is the
  directory `tests/recipes/test_recipe_wer.py` reads, and a ledger gate
  that stopped finding its input would **skip** rather than fail, which
  is this repository's most-repeated defect;
* and the workflow passes the input on, because a flag parsed at one end
  and dropped in the middle is the shape that has twice cost a run here.

Tier 1: reading two shell scripts and a YAML file.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import ast
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
DECODE_K2 = REPO_ROOT / "BenNevis" / "run" / "decode_k2.py"

#: The beam the decoder ships with, measured on real posteriors by run
#: 46313131471: byte-identical hypotheses at 1.63x of the search.
SHIPPED_CLOSURE_BEAM = 24.0

#: The recipes with a stage 10. Asserted against the tree below rather
#: than trusted, the way `test_decode_k2_settings.py` does it.
RECIPES = ("egs/yesno/asr", "egs/mini_librispeech/asr")


def run_sh(recipe):
    return (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")


def stage_ten(recipe):
    """
    Stage 10's body, with comment lines dropped.

    Comments are stripped because a scan for a command that matched one
    is already in this file's history: `local/format_lms.sh` was found
    inside the comment explaining why it is no longer called.
    """
    text = run_sh(recipe)
    body = text[text.index("stage 10: decode again with k2") :]
    body = body[: body.index("\nfi")]
    return "\n".join(
        line for line in body.splitlines() if not line.strip().startswith("#")
    )


def test_the_recipes_listed_are_the_recipes_with_a_stage_ten():
    """A recipe gaining stage 10 must not go unchecked."""
    found = {
        str(path.parent.relative_to(REPO_ROOT).as_posix())
        for path in REPO_ROOT.glob("egs/*/*/run.sh")
        if "stage 10: decode again with k2" in path.read_text(encoding="utf-8")
    }
    assert found == set(RECIPES), found


@pytest.mark.parametrize("recipe", RECIPES)
class TestTheDefaultChangesNothing:
    def test_the_sweep_is_the_sentinel_alone(self, recipe):
        lines = [
            line
            for line in run_sh(recipe).splitlines()
            if line.startswith("closure_beams=")
        ]
        assert lines == ['closure_beams="default"'], lines

    def test_the_unbounded_decode_keeps_the_ledger_s_directory(self, recipe):
        """
        `dec_k2_${x}` with no suffix, because the WER gate reads it. A
        suffix here would make that gate skip, and a skip is how a
        ledger stops being read at all.
        """
        body = stage_ten(recipe)
        assert 'out="exp/${model}-${topo}/dec_k2_${x}"' in body
        assert "_cb${cb}" in body, "a bounded decode must not overwrite it"

    def test_only_a_named_beam_adds_the_flag(self, recipe):
        """
        `default` must pass no flag at all, so the shipped behaviour is
        the decoder's own default rather than a number that happens to
        match it -- which is what makes changing that default reach the
        recipes without touching them.
        """
        body = stage_ten(recipe)
        assert 'if [ "${cb}" != "default" ]; then' in body
        assert 'cb_opt="--closure-beam ${cb}"' in body
        assert "${cb_opt}" in body, "the flag is built and never passed"


class TestTheDecoderShipsWithTheMeasuredBeam:
    """
    The number itself, read off the parser.

    A recipe passes no flag for `default`, so this one value is what
    every decode in the project actually runs at -- and a substring
    search for it would be the fourth instance of the family this
    repository keeps recording, after `"G.fst" in name` matching
    `LG.fst.txt`, `--compile-fsts` reading as a binary called `fsts`,
    and `local/format_lms.sh` found inside the comment saying it is no
    longer called. So the default is taken from the syntax tree.
    """

    @staticmethod
    def closure_beam_argument():
        """
        The `add_argument` call for `--closure-beam`, as an AST node.

        Parsed rather than imported because this file is tier 1 and
        `decode_k2` reaches for k2.
        """
        tree = ast.parse(DECODE_K2.read_text(encoding="utf-8"))
        found = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--closure-beam"
        ]
        assert len(found) == 1, f"expected one --closure-beam, got {len(found)}"
        return found[0]

    def test_the_default_is_the_measured_beam(self):
        keywords = {kw.arg: kw.value for kw in self.closure_beam_argument().keywords}
        assert "default" in keywords, "an unset default would be None"
        default = ast.literal_eval(keywords["default"])
        assert default == SHIPPED_CLOSURE_BEAM, default

    def test_the_default_is_a_number_rather_than_unset(self):
        """
        The state being left behind, asserted on its own because it is
        the one a reader of the help text would doubt: `None` meant the
        closure took the emitting pass's cutoff, which is 1.63x dearer
        for the same hypotheses.
        """
        keywords = {kw.arg: kw.value for kw in self.closure_beam_argument().keywords}
        assert ast.literal_eval(keywords["default"]) is not None

    def test_the_help_says_how_to_get_the_unbounded_search_back(self):
        """
        `inf` is the escape, and it has to be discoverable: with the
        default set there is otherwise no way to ask for the search the
        oracle tests compare against, and a timing comparison against it
        is how this default would be revisited.
        """
        keywords = {kw.arg: kw.value for kw in self.closure_beam_argument().keywords}
        help_text = "".join(
            part.value
            for part in ast.walk(keywords["help"])
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
        assert "inf" in help_text, help_text


class TestTheWorkflowPassesItOn:
    @staticmethod
    def workflow():
        return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    @staticmethod
    def triggers(workflow):
        """
        YAML parses the `on:` key as the boolean True, which is a trap
        worth keeping in one place.
        """
        return workflow[True if True in workflow else "on"]

    def test_it_is_a_dispatch_input(self):
        inputs = self.triggers(self.workflow())["workflow_dispatch"]["inputs"]
        assert "closure_beams" in inputs
        assert inputs["closure_beams"]["default"] == ""

    def test_a_scheduled_run_is_unaffected(self):
        """
        The scheduled run has no inputs, so the fallback decides what it
        does -- and it must decode once. The same reasoning as `RECIPE`
        falling back to yesno.
        """
        env = self.workflow()["env"]
        assert "CLOSURE_BEAMS" in env
        assert "|| ''" in env["CLOSURE_BEAMS"]

    def test_the_decode_job_forwards_it(self):
        """
        The half that a test of the input alone would miss. Only the
        decode job needs it: `train` stops at stage 5.
        """
        text = WORKFLOW.read_text(encoding="utf-8")
        assert 'opts+=(--closure_beams "${CLOSURE_BEAMS}")' in text
        assert text.count("opts+=(--closure_beams") == 1

    def test_it_is_guarded_on_being_set(self):
        """
        An empty `--closure_beams ""` would make stage 10 loop over
        nothing and decode **not at all**, which is a green run that
        measured nothing.
        """
        text = WORKFLOW.read_text(encoding="utf-8")
        index = text.index("opts+=(--closure_beams")
        assert 'if [ -n "${CLOSURE_BEAMS}" ]; then' in text[index - 200 : index]
