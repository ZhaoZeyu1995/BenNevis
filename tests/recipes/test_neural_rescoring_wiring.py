"""
The recipe can reach the neural rescorer, and says so in its tag.

**A decode flag no recipe can pass is a flag no run can use**, which is
the shape this project has met in a call site (`run/make_fbank.py`), in a
Hydra config (`warmup_steps`, unreachable from every recipe for months),
and in a `main` (the Kaggle lane's own). `--rescore-lm` exists in
`run/decode_k2.py`; this checks a recipe hands it over.

**And the tag is the half that fails silently.** The WER gate finds a
decode directory by matching stage 10's own tag vocabulary, so a tag
outside it leaves `decode_outputs` unable to see this run's hypotheses --
whereupon it falls through to Kaldi's and gates the wrong decoder, which
is #219's defect exactly and passed once by luck before failing a run.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"


@pytest.fixture(scope="module")
def recipe() -> str:
    return RECIPE.read_text(encoding="utf-8")


def commands(text: str) -> str:
    """The recipe with its comment lines removed.

    A scan for a flag must look at the commands: `test_it_moved_rather
    _than_vanished` once passed because it matched a command named inside
    the *comment* explaining why that command no longer ran.
    """
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


class TestTheRecipeCanReachIt:
    def test_it_declares_the_setting(self, recipe):
        assert re.search(r"^rescore_nn=", recipe, re.M), (
            "the recipe has no rescore_nn, so --rescore-lm is a decoder "
            "flag no run can pass"
        )

    def test_it_is_empty_by_default(self, recipe):
        """
        The ledger anchors at 28.56% with `tglarge`; a default that
        changes the model is a re-anchoring rather than a knob.
        """
        line = re.search(r"^rescore_nn=(.*)$", recipe, re.M).group(1).strip()
        assert line in ("", '""'), f"rescore_nn defaults to {line!r}"

    def test_it_passes_the_decoder_flag(self, recipe):
        assert "--rescore-lm ${rescore_nn}" in commands(
            recipe
        ), "rescore_nn is declared and never handed to decode_k2.py"

    def test_it_passes_the_list_and_the_lattice_with_it(self, recipe):
        """
        `--rescore-lm` without `--nbest` and `--lattice-beam` is refused
        by `decode_k2.py` -- correctly, but *there* means after the graph
        is built, so the recipe has to pass them.

        **This asserted proximity and now asserts the property.** It
        required `--nbest` within 400 characters of `--rescore-lm`, which
        held while the pair sat inside each rescoring branch and survived
        their hoist into one shared block by about sixty characters -- so
        a fourth consumer of the n-best list would have failed a recipe
        that was correct, over a distance that was never the subject.
        `tests/recipes/test_nbest_options.py` runs the block instead and
        reads the flags off it, for this consumer and the other two.
        """
        block = commands(recipe)
        assert "--rescore-lm ${rescore_nn}" in block
        assert "--nbest ${nbest}" in block
        assert "--lattice-beam ${lattice_beam}" in block


class TestTheTagTheGateCanSee:
    def test_the_tag_is_in_stage_tens_own_vocabulary(self, recipe):
        """
        The assertion that would have caught #219 before a run did.
        """
        from tests.recipes.test_recipe_wer import DECODE_TAGS

        tag = re.search(r'rs_tag="(_rs[a-z]+)"\s*$', commands(recipe), re.M)
        assert tag is not None, "no neural rescoring tag found"
        assert DECODE_TAGS.fullmatch(tag.group(1)), (
            f"{tag.group(1)!r} is outside the tag vocabulary the WER gate "
            f"matches, so it could not find this run's hypotheses and "
            f"would score Kaldi's instead"
        )

    def test_it_differs_from_the_n_grams_tag(self, recipe):
        """
        Two rescoring runs must not write to one directory: the second
        would overwrite the first and the ledger would compare a model
        with itself.
        """
        block = commands(recipe)
        assert 'rs_tag="_rs${rescore_lm}"' in block
        assert 'rs_tag="_rsnn"' in block


class TestTheTwoAreAlternatives:
    def test_setting_both_is_refused_unless_they_are_interpolated(self, recipe):
        """
        **This asserted proximity and now asserts the property**, which
        is the second time that shape has bitten in this file: it
        required `exit 1` within 400 characters of the guard, and
        lengthening the refusal's message -- to name the `interpolate`
        setting that makes the pair coherent -- pushed it past the window
        while the guard was intact. A test that fails on a correct recipe
        over a distance that was never its subject.

        The refusal is **conditional** now: two models applied twice is
        still refused, and two models *mixed into one* is the point of
        `interpolate`. `tests/recipes/test_nbest_options.py` executes the
        block and checks what each combination really does, including
        this refusal's own message.
        """
        block = commands(recipe)
        guard = '[ -n "${rescore_lm}" ] && [ -n "${rescore_nn}" ]'
        assert guard in block, (
            "nothing stops a run setting both, which would subtract one "
            "grammar contribution and add two"
        )
        assert '[ -z "${interpolate}" ]' in block, (
            "the pair is refused unconditionally, so interpolating them "
            "-- the one coherent way to use both -- is unreachable"
        )

    def test_a_missing_checkpoint_is_refused_before_the_decode(self, recipe):
        """
        Discovering it after a twenty-minute decode is the avoidable half
        -- the same reason `${rescore_lm}` is checked in stage 0.
        """
        block = commands(recipe)
        assert '[ ! -f "${rescore_nn}" ]' in block
