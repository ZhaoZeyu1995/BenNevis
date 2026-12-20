"""
Stage 10's n-best options, by running the shell rather than reading it.

Three things now want the search to keep a lattice and enumerate a list:
`--rescore-arpa`, `--rescore-lm` and `--oracle`. The pair of flags that
asks for it was written out once per rescoring branch, which is how two
branches come to disagree about `nbest` -- so it is hoisted into one
block guarded by "anything wants a list", and this executes that block to
say what each combination really produces.

**Executed and not scanned**, for the reason the closure-beam test was
rewritten: it matched the literal `out="exp/${model}-${topo}/dec_k2_${x}"`
and broke when the path was assembled from parts while the property
held. A neighbouring test here asserted `--nbest` appeared within 400
characters of `--rescore-lm`, which the hoist leaves true by a margin of
about sixty -- a test that would fail on a correct recipe as soon as a
fourth consumer is added, and whose subject was never proximity.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason=(
        "bash exists on a Windows runner and does not work: "
        "shutil.which finds the WSL launcher, which exits 1 with no "
        "distribution installed"
    ),
)


def rs_opt_block() -> str:
    """
    Stage 10's option assembly, lifted out of its loops.

    From `rs_opt=""` to the end of the shared list-and-lattice block.
    Sliced rather than copied, because a copy of a shell block in a test
    is a second implementation that agrees with the first until someone
    edits one of them.
    """
    lines = RECIPE.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == 'rs_opt=""')
    end = next(
        i
        for i, line in enumerate(lines)
        if i > start and "--lattice-beam ${lattice_beam}" in line
    )
    # Through the `fi` that closes the shared block.
    while lines[end].strip() != "fi":
        end += 1
    body = "\n".join(line.strip() for line in lines[start : end + 1])
    assert "--oracle" in body, "the slice missed the oracle branch"
    assert body.count("--nbest") == 1, (
        "stage 10 asks for an n-best list in more than one place, which "
        "is the duplication this block exists to remove"
    )
    return body


def flags(**settings) -> list:
    """What `rs_opt` comes to, with `settings` as the recipe's variables."""
    defaults = dict(
        rescore_lm="",
        rescore_nn="",
        oracle="false",
        interpolate="",
        interpolate_level="sentence",
        nbest="20",
        lattice_beam="8",
    )
    defaults.update(settings)
    script = "\n".join(
        [f"{name}={shlex.quote(value)}" for name, value in defaults.items()]
        + [rs_opt_block(), 'printf "%s" "${rs_opt}"']
    )
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )
    # The block contains `exit 1` guards, so a non-zero status is a
    # result rather than a harness failure -- the message is what the
    # refusal tests read, and `assert` carries it.
    assert done.returncode == 0, done.stderr
    return shlex.split(done.stdout)


class TestAPlainDecode:
    def test_it_asks_for_no_list_at_all(self):
        # The shipped default. A lattice costs memory per frame and the
        # enumeration costs time, and neither is spent by a decode that
        # has nothing to re-rank.
        assert flags() == []


class TestEachConsumerGetsTheList:
    def test_the_n_gram_rescorer_does(self):
        got = flags(rescore_lm="tglarge")
        assert "--rescore-arpa" in got
        assert got[got.index("--nbest") + 1] == "20"
        assert got[got.index("--lattice-beam") + 1] == "8"

    def test_the_neural_rescorer_does(self, tmp_path):
        checkpoint = tmp_path / "subword-lm.pt"
        checkpoint.write_bytes(b"not a checkpoint, and the recipe only stats it")
        got = flags(rescore_lm="", rescore_nn=str(checkpoint))
        assert got[:2] == ["--rescore-lm", str(checkpoint)]
        assert "--nbest" in got and "--lattice-beam" in got

    def test_the_oracle_does_on_its_own(self):
        """
        The case the hoist exists for. Before it, the two flags lived in
        the rescoring branches, so an oracle-only run would have asked
        `decode_k2.py` for a list with no lattice to draw it from -- which
        it refuses, correctly, *after* the graph is built.
        """
        got = flags(rescore_lm="", oracle="true")
        assert got == ["--oracle", "--nbest", "20", "--lattice-beam", "8"]

    def test_the_knobs_are_forwarded_rather_than_restated(self):
        got = flags(rescore_lm="", oracle="true", nbest="50", lattice_beam="10")
        assert got[got.index("--nbest") + 1] == "50"
        assert got[got.index("--lattice-beam") + 1] == "10"


class TestInterpolationPassesBothModels:
    """
    The recipe refused `rescore_lm` and `rescore_nn` together and exits 1
    saying so. `interpolate` is what makes the pair coherent, and the
    block is executed here rather than read because the refusal is an
    `exit 1` in the middle of it -- a text scan cannot tell a guard that
    fires from one that does not.
    """

    def checkpoint(self, tmp_path):
        path = tmp_path / "subword-lm.pt"
        path.write_bytes(b"the recipe only stats it")
        return str(path)

    def test_the_pair_alone_still_exits(self, tmp_path):
        with pytest.raises(AssertionError) as raised:
            flags(rescore_lm="tglarge", rescore_nn=self.checkpoint(tmp_path))
        assert "alternatives" in str(raised.value)

    def test_the_refusal_names_the_setting_that_fixes_it(self, tmp_path):
        with pytest.raises(AssertionError) as raised:
            flags(rescore_lm="tglarge", rescore_nn=self.checkpoint(tmp_path))
        assert "interpolate" in str(raised.value)

    def test_a_weight_passes_both_models_and_the_weight(self, tmp_path):
        checkpoint = self.checkpoint(tmp_path)
        got = flags(rescore_lm="tglarge", rescore_nn=checkpoint, interpolate="0.5")
        assert "--rescore-arpa" in got
        assert got[got.index("--rescore-lm") + 1] == checkpoint
        assert got[got.index("--interpolate") + 1] == "0.5"
        # And the list, once, from the shared block.
        assert got.count("--nbest") == 1

    def test_the_weight_is_forwarded_rather_than_restated(self, tmp_path):
        got = flags(
            rescore_lm="tgmed",
            rescore_nn=self.checkpoint(tmp_path),
            interpolate="0.25",
        )
        assert got[got.index("--interpolate") + 1] == "0.25"

    def test_a_comma_separated_sweep_survives_the_shell(self, tmp_path):
        """
        **The one way a list could be lost between the recipe and the
        decode, and it is a word-splitting question.** `run.sh` builds
        `rs_opt` as a string and expands it unquoted, so the whole
        argument has to be one shell word -- a weight list written with
        spaces would arrive as several arguments and `--interpolate`
        would take the first, sweeping one weight and reporting it as
        the reading while the rest became positional arguments.
        """
        got = flags(
            rescore_lm="tglarge",
            rescore_nn=self.checkpoint(tmp_path),
            interpolate="0,0.9,0.99,1",
        )
        assert got[got.index("--interpolate") + 1] == "0,0.9,0.99,1"
        # One decode directory for the whole sweep, which is what keeps
        # `decode_outputs` from choosing between several by sort order.
        assert got.count("--interpolate") == 1

    def test_the_mixing_level_is_forwarded(self, tmp_path):
        """
        Per-word and sentence-level mixing are different quantities, so
        a level the recipe accepts and does not pass would report one
        under the other's name -- and both land in the same range.
        """
        got = flags(
            rescore_lm="tglarge",
            rescore_nn=self.checkpoint(tmp_path),
            interpolate="0.5",
            interpolate_level="word",
        )
        assert got[got.index("--interpolate-level") + 1] == "word"

    def test_the_level_tags_the_decode_directory(self, tmp_path):
        """
        **So a per-word run and a sentence-level one keep their own
        figures.** Both write `results.wrd.txt` in their own directory,
        and one tag for both would have the second overwrite the first
        -- or, worse, have the WER gate read whichever sorted last.
        `_rsmixw` is still inside the gate's `_rs[^_]+` vocabulary.
        """
        import re

        source = RECIPE.read_text(encoding="utf-8")
        tags = set(re.findall(r'rs_tag="(_rsmix[a-z]*)"', source))
        assert tags == {"_rsmix", "_rsmixw"}, tags
        for tag in tags:
            assert re.fullmatch(r"_rs[^_]+", tag), tag

    def test_a_weight_with_one_model_exits(self, tmp_path):
        with pytest.raises(AssertionError) as raised:
            flags(rescore_lm="tglarge", rescore_nn="", interpolate="0.5")
        assert "interpolate needs both" in str(raised.value)

    def test_a_missing_checkpoint_is_caught_before_the_decode(self, tmp_path):
        """
        The same guard the neural lane has, and it has to be repeated in
        this branch: discovering a missing checkpoint after the graph is
        built is twenty minutes for nothing.
        """
        with pytest.raises(AssertionError) as raised:
            flags(
                rescore_lm="tglarge",
                rescore_nn=str(tmp_path / "absent.pt"),
                interpolate="0.5",
            )
        assert "does not exist" in str(raised.value)


class TestTheInterpolatedTag:
    def test_it_is_in_stage_tens_own_vocabulary(self):
        """
        The assertion that would have caught #219 before a run did: a tag
        outside `_cb`/`_as`/`_rs` leaves `decode_outputs` unable to see
        this run's hypotheses, whereupon the gate falls through to
        Kaldi's and scores the wrong decoder.
        """
        import re
        import sys

        sys.path.insert(0, str(REPO_ROOT))
        from tests.recipes.test_recipe_wer import DECODE_TAGS

        text = RECIPE.read_text(encoding="utf-8")
        tag = re.search(r'rs_tag="(_rsmix)"', text)
        assert tag is not None, "no interpolated tag found"
        assert DECODE_TAGS.fullmatch(tag.group(1)), tag.group(1)

    def test_it_carries_no_weight(self):
        """
        `_rs0.5` would admit a full stop into a directory name -- which
        the pattern `_rs[^_]+` does allow and which reads as a version
        number -- and a sweep writing one directory per weight would hand
        the gate whichever sorted last. The weight belongs in the log.
        """
        import re

        text = RECIPE.read_text(encoding="utf-8")
        tags = re.findall(r"^\s*(?:rs|cb|as)_tag=.*$", text, re.M)
        assert tags, "no directory tags found, so this checks nothing"
        carrying = [tag for tag in tags if "interpolate" in tag]
        assert carrying == [], f"the weight reached a directory tag: {carrying}"


class TestTheOracleIsOptedInto:
    def test_the_recipe_declares_it_off(self):
        """
        **Read out of `run.sh` and not out of this file's own fixture.**
        The first version of this class asserted that `flags()` produced
        no `--oracle`, with `oracle="false"` supplied by `flags`'s
        defaults -- so flipping the recipe's declared default to `true`
        passed every test here. A test that restates a value living
        elsewhere is a second copy of it, which this project has paid for
        four times.

        It matters because the oracle reads `ref.wrd.trn`: a figure that
        knows the answer must not appear in a run that did not ask.
        """
        import re

        text = RECIPE.read_text(encoding="utf-8")
        declared = re.search(r"^oracle=(.*)$", text, re.M)
        assert declared is not None, "the recipe has no oracle setting"
        assert declared.group(1).strip() == "false", (
            f"the recipe defaults oracle to {declared.group(1)!r}, so every "
            f"run would carry a figure measured against the reference"
        )

    def test_the_declared_default_is_what_produces_no_flag(self):
        """
        The other half: the value the recipe declares, run through the
        block, must be the one that adds nothing. Asserting the default
        alone would pass for a block that ignored it.
        """
        import re

        declared = re.search(
            r"^oracle=(.*)$", RECIPE.read_text(encoding="utf-8"), re.M
        ).group(1)
        assert "--oracle" not in flags(oracle=declared.strip(), rescore_lm="tglarge")

    def test_anything_but_true_leaves_it_off(self):
        # `= "true"` rather than `-n`, so the shell's usual spellings of
        # falsehood do not turn a measurement on.
        for value in ("false", "", "0", "no"):
            assert "--oracle" not in flags(oracle=value), value

    def test_it_rides_beside_a_rescorer_rather_than_instead_of_one(self):
        """
        The dispatch this was built for: one decode yielding both the
        rescored reading and the bound it sits under. The two are
        compared on *one* n-best list, so measuring them in separate runs
        would compare two decodes as well as two choosers.
        """
        got = flags(rescore_lm="tglarge", oracle="true")
        assert "--rescore-arpa" in got and "--oracle" in got
        assert got.count("--nbest") == 1


class TestTheReadingTheLedgerGatesIsUntouched:
    def test_the_oracle_adds_no_tag_to_the_output_directory(self):
        """
        Two harms in one tag, which is why there is none. A suffix
        outside stage 10's `_cb`/`_as`/`_rs` vocabulary leaves
        `decode_outputs` unable to see this run's hypotheses -- #219's
        defect, which gated `decode-faster`'s reading instead of ours --
        and a directory named after an oracle suggests it holds one,
        where in fact it holds the ordinary reading with the bound beside
        it.
        """
        lines = RECIPE.read_text(encoding="utf-8").splitlines()
        tags = [
            line
            for line in lines
            if line.strip().startswith(("rs_tag=", "cb_tag=", "as_tag="))
            and "oracle" in line
        ]
        assert tags == [], f"the oracle reached a directory tag: {tags}"

    def test_the_gate_reads_the_decodes_own_hypotheses(self, tmp_path):
        """
        Built as a planted directory rather than argued: the gate is
        handed a decode that holds both files and must take the reading.
        """
        sys.path.insert(0, str(REPO_ROOT))
        from tests.recipes.test_recipe_wer import K2_DECODE_DIR, decode_outputs

        directory = (
            tmp_path / "exp" / "conformer-ctc" / "dec_k2_dev_clean_2_rsnn"
        ) / K2_DECODE_DIR
        directory.mkdir(parents=True)
        (directory / "hyp.wrd.trn").write_text("A B (spk-1)\n", encoding="utf-8")
        (directory / "hyp.wrd.oracle.trn").write_text("A C (spk-1)\n", encoding="utf-8")
        found = decode_outputs(tmp_path, "conformer", "ctc", "dev_clean_2")
        assert found["python"].name == "hyp.wrd.trn"
        assert "oracle" not in found["python"].name
