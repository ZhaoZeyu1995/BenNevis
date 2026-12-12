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
import os
import subprocess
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


def run_tags(recipe, settings):
    """
    Stage 10's tag logic, executed with `settings` applied.

    **Run rather than matched**, which is what this file was written
    for: the first version asserted the literal
    `out="exp/${model}-${topo}/dec_k2_${x}"` and failed the moment the
    path was assembled from parts, while the property it protects still
    held. A text match over a shell expression pins the spelling and not
    the answer.

    The region taken is everything from the first `_opt=` assignment to
    the `out=` line -- one contiguous block, whole. It used to be three
    line filters applied twice over, which held while every tag was
    decided by comparing against `default` and broke the moment one was
    decided by `[ -n ... ]`: the `if` was dropped, its `fi` was kept,
    and both tests died on a syntax error rather than on the property.
    **A filter that keeps the body of a conditional and not its head is
    the shape to avoid.**
    """
    lines = stage_ten(recipe).splitlines()
    first = next(index for index, line in enumerate(lines) if "_opt=" in line)
    last = next(index for index, line in enumerate(lines) if "out=" in line.strip())
    assert first < last, "stage 10's tag logic is not where this expects it"
    # The loops' own headers go: the sweep variables are injected
    # directly, so a `for` with no `done` inside the region would be an
    # unterminated compound command. Conditionals are kept whole, which
    # is the distinction the old line filter could not make.
    body = [
        line
        for line in lines[first:last]
        if not line.strip().startswith("for ") and line.strip() != "done"
    ]
    script = (
        f"model=rnnp; topo=ctc; x=dev_clean_2; {settings}\n"
        + "\n".join(body)
        + '\necho "exp/${model}-${topo}/dec_k2_${x}${cb_tag}${as_tag}${rs_tag}"\n'
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


@pytest.mark.parametrize("recipe", RECIPES)
class TestTheDefaultChangesNothing:
    def test_the_sweep_is_the_sentinel_alone(self, recipe):
        lines = [
            line
            for line in run_sh(recipe).splitlines()
            if line.startswith("closure_beams=")
        ]
        assert lines == ['closure_beams="default"'], lines

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_the_unbounded_decode_keeps_the_ledger_s_directory(self, recipe):
        """
        `dec_k2_dev_clean_2` with no suffix, because the WER gate reads
        it. A suffix here would make that gate skip, and a skip is how a
        ledger stops being read at all.

        **Run rather than matched.** This asserted the literal
        `out="exp/${model}-${topo}/dec_k2_${x}"` and failed the moment
        the path was assembled from parts instead -- while the property
        it protects still held. A text match over a shell expression
        pins the spelling and not the answer, which is the mistake this
        repository keeps paying for from the other direction; the
        default's *value* is the thing the gate depends on, so the tag
        logic is extracted and executed.
        """
        out = run_tags(recipe, "cb=default; as=default; rescore_lm=''")
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "exp/rnnp-ctc/dec_k2_dev_clean_2", (
            "the default decode no longer writes where the WER gate "
            f"reads: {out.stdout.strip()!r}"
        )

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_a_named_beam_does_not_overwrite_it(self, recipe):
        # The other half: a swept decode must land somewhere else, or it
        # replaces the reading the gate is about to take.
        out = run_tags(recipe, "cb=24; as=1.4; rescore_lm=''")
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "exp/rnnp-ctc/dec_k2_dev_clean_2_cb24_as1.4"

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


@pytest.mark.parametrize("recipe", RECIPES)
class TestTheAcousticScaleSweep:
    """
    The same shape as the closure-beam sweep and for the same reason: an
    extra decode of the **same posteriors**, so a comparison is of two
    weightings rather than of two training runs.

    It exists because 1.0 was inherited from `decode_faster.sh` and has
    never been examined, while every reading taken at it deletes 19.4% of
    the reference words -- a deletion rate thirty times the insertion
    rate is what a mis-weighted grammar looks like, and the knob costs a
    decode rather than a training run.
    """

    def test_the_sweep_is_the_sentinel_alone(self, recipe):
        # The default has to leave the shipped behaviour exactly as it
        # was, or every reading in the ledger changes meaning.
        lines = [
            line
            for line in run_sh(recipe).splitlines()
            if line.startswith("acoustic_scales=")
        ]
        assert lines == ['acoustic_scales="default"'], lines

    def test_only_a_named_scale_adds_the_flag(self, recipe):
        """
        `default` must pass no flag, so the shipped behaviour is the
        decoder's own default rather than a number that happens to match
        it today -- which is what lets that default be changed in one
        place and reach both recipes.
        """
        body = stage_ten(recipe)
        assert 'if [ "${as}" != "default" ]; then' in body
        assert 'as_opt="--acoustic_scale ${as}"' in body
        assert "${as_opt}" in body, "the flag is built and never passed"

    def test_the_two_sweeps_are_independent(self, recipe):
        """
        Nested rather than zipped, so a sweep of three scales at two
        beams is six decodes and not an error. Asserted on the loop
        order because a flattened pair would silently decode fewer
        combinations than it was asked for.
        """
        body = stage_ten(recipe)
        beam = body.index("for cb in ${closure_beams}")
        scale = body.index("for as in ${acoustic_scales}")
        assert beam < scale, "the scale loop must sit inside the beam loop"
        assert "${cb_tag}${as_tag}" in body, (
            "both tags must reach the output directory, or two decodes "
            "of one posterior set overwrite each other"
        )


class TestTheWorkflowPassesTheScaleOn:
    """
    Mirrors `TestTheWorkflowPassesItOn`. Kept as its own class rather
    than parametrised over the two variable names, because what each
    guards is a different sentence and a shared test would have to say
    neither.
    """

    @staticmethod
    def workflow():
        return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    def test_it_is_a_dispatch_input(self):
        workflow = self.workflow()
        triggers = workflow[True if True in workflow else "on"]
        inputs = triggers["workflow_dispatch"]["inputs"]
        assert "acoustic_scales" in inputs
        assert inputs["acoustic_scales"]["default"] == ""

    def test_a_scheduled_run_is_unaffected(self):
        env = self.workflow()["env"]
        assert "ACOUSTIC_SCALES" in env
        assert "|| ''" in env["ACOUSTIC_SCALES"]

    def test_the_decode_job_forwards_it(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        assert 'opts+=(--acoustic_scales "${ACOUSTIC_SCALES}")' in text
        assert text.count("opts+=(--acoustic_scales") == 1

    def test_it_is_guarded_on_being_set(self):
        """
        An empty `--acoustic_scales ""` would make stage 10 loop over
        nothing and decode **not at all** -- a green run that measured
        nothing, which is the failure this repository keeps writing
        gates against.
        """
        text = WORKFLOW.read_text(encoding="utf-8")
        index = text.index("opts+=(--acoustic_scales")
        assert 'if [ -n "${ACOUSTIC_SCALES}" ]; then' in text[index - 200 : index]


@pytest.mark.parametrize("recipe", RECIPES)
class TestRescoringIsWiredWhereItIsDeclared:
    """
    **Rescoring is mini-librispeech's and not yesno's, and which is
    pinned rather than assumed.** yesno sits at nought to two word
    errors of 1,856, so a larger grammar there could not be shown to do
    anything; mini-librispeech is the corpus the measurement exists for.
    The group a recipe is in is therefore a decision, and this asserts
    the three halves of it agree: the variable, the stage-0 fetch and
    the output directory's suffix. A recipe wired at one end and not the
    other is the shape `test_lexicon_settings.py` already guards one
    stage down.
    """

    @staticmethod
    def declares(recipe):
        text = (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")
        return "\nrescore_lm=" in text

    def test_the_declaration_and_the_tag_agree(self, recipe):
        has_tag = "rs_tag=" in stage_ten(recipe)
        assert has_tag == self.declares(recipe), (
            f"{recipe} declares rescore_lm={self.declares(recipe)} while "
            f"stage 10 tags its output {has_tag}"
        )

    def test_the_declaration_and_the_download_agree(self, recipe):
        """
        Stage 0 has to fetch what stage 10 will read, and the single
        `run.sh` invocation the nightly makes is what guarantees the
        flag reaches both -- the defect class #208 retired was a flag
        reaching one of two calls.
        """
        text = (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")
        fetches = "--lms ${lm} ${rescore_lm}" in text
        assert fetches == self.declares(recipe), (
            f"{recipe} declares rescore_lm={self.declares(recipe)} while "
            f"stage 0 asks for it {fetches}"
        )

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_a_named_model_writes_somewhere_else(self, recipe):
        if not self.declares(recipe):
            pytest.skip(f"{recipe} does not rescore")
        out = run_tags(recipe, "cb=default; as=default; rescore_lm=tglarge")
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "exp/rnnp-ctc/dec_k2_dev_clean_2_rstglarge"

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_the_flags_reach_the_program(self, recipe, tmp_path):
        """
        **Built is not passed.** A mutation that deleted `${rs_opt}`
        from the `decode_k2.py` invocation left every other test here
        green: the variable was still assembled, the tag still suffixed
        the directory, and the decode would simply have rescored
        nothing while reporting a WER that looked like the model's. That
        is this repository's most-repeated defect -- `--compress` on the
        wrong binary, `--position-dependent-phones` read but not
        forwarded, `OMP_NUM_THREADS` behind a backslash -- and the
        answer it has arrived at twice is to **assert the argv**.

        So the stage runs, with a `python3` that records what it was
        given and an `align.sh` that does nothing.
        """
        if not self.declares(recipe):
            pytest.skip(f"{recipe} does not rescore")
        recorded = tmp_path / "argv"
        stub = tmp_path / "bin"
        stub.mkdir()
        (stub / "python3").write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" >> {recorded}\n', encoding="utf-8"
        )
        (stub / "python3").chmod(0o755)
        (tmp_path / "run").mkdir()
        (tmp_path / "run" / "align.sh").write_text(
            "#!/bin/sh\nexit 0\n", encoding="utf-8"
        )
        (tmp_path / "run" / "align.sh").chmod(0o755)
        lines = stage_ten(recipe).splitlines()
        # From the first option assignment, because `stage_ten`'s own
        # first line is the tail of the stage's announcement -- an
        # `echo` with one quote of a pair, which bash reads as an
        # unterminated string and reports at the end of the script.
        lines = lines[next(i for i, line in enumerate(lines) if "_opt=" in line) :]
        body = "\n".join(
            line
            for line in lines
            if not line.strip().startswith("for ") and line.strip() != "done"
        )
        script = (
            "model=conformer; topo=ctc; x=dev_clean_2; nj=8; lm=tgmed\n"
            "cb=default; as=default; nbest=20; lattice_beam=8\n"
            "rescore_lm=tglarge\n" + body + "\n"
        )
        out = subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path)},
        )
        assert recorded.is_file(), (out.stdout, out.stderr)
        argv = recorded.read_text(encoding="utf-8").split("\n")
        assert "--rescore-arpa" in argv, argv
        assert "data/local/lm/lm_tglarge.arpa.gz" in argv, argv
        assert "--nbest" in argv and "20" in argv, argv
        assert "--lattice-beam" in argv and "8" in argv, argv

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_and_nothing_reaches_it_when_no_model_is_named(self, recipe, tmp_path):
        """
        The other half, or the test above would pass on a recipe that
        rescored unconditionally -- which would re-anchor the ledger
        without anyone asking.
        """
        if not self.declares(recipe):
            pytest.skip(f"{recipe} does not rescore")
        recorded = tmp_path / "argv"
        stub = tmp_path / "bin"
        stub.mkdir()
        (stub / "python3").write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" >> {recorded}\n', encoding="utf-8"
        )
        (stub / "python3").chmod(0o755)
        (tmp_path / "run").mkdir()
        (tmp_path / "run" / "align.sh").write_text(
            "#!/bin/sh\nexit 0\n", encoding="utf-8"
        )
        (tmp_path / "run" / "align.sh").chmod(0o755)
        lines = stage_ten(recipe).splitlines()
        lines = lines[next(i for i, line in enumerate(lines) if "_opt=" in line) :]
        body = "\n".join(
            line
            for line in lines
            if not line.strip().startswith("for ") and line.strip() != "done"
        )
        script = (
            "model=conformer; topo=ctc; x=dev_clean_2; nj=8; lm=tgmed\n"
            "cb=default; as=default; nbest=20; lattice_beam=8\n"
            "rescore_lm=''\n" + body + "\n"
        )
        subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path)},
        )
        argv = recorded.read_text(encoding="utf-8") if recorded.is_file() else ""
        assert "--rescore-arpa" not in argv, argv
        assert "--nbest" not in argv, argv
        assert "--lattice-beam" not in argv, argv

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    def test_and_an_empty_one_does_not(self, recipe):
        """
        The half that protects the ledger: with no rescoring model the
        decode must land exactly where the WER gate reads, or the gate
        skips -- and a skip is how a ledger stops being read at all.
        """
        if not self.declares(recipe):
            pytest.skip(f"{recipe} does not rescore")
        out = run_tags(recipe, "cb=default; as=default; rescore_lm=''")
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "exp/rnnp-ctc/dec_k2_dev_clean_2"
