"""
Stage 10's lexicon settings must match how its recipe prepared the lexicon.

`run/decode_k2.py` rebuilds `L_disambig` from the dictionary, so it has to
be told the same two things stage 1's `prepare-lang` is: the optional-silence
probability and whether phones are position-dependent. Both differ between
the two recipes:

| recipe           | --sil_prob | position-dependent |
| ---------------- | ---------- | ------------------ |
| yesno            | 0.0        | no                 |
| mini_librispeech | 0.5 (default) | yes (default)   |

Getting either wrong builds a lexicon that is **wrong rather than
broken** -- the graph composes, the decoder runs, and the transcriptions
are quietly worse. That is the failure this pins, and it is the same shape
as the token table: a difference in an argument nobody reads, surfacing as
a WER nobody can explain.

Tier 1: it reads the shell scripts as text.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: Recipes with a k2 decoding stage, and what their `prepare-lang` call
#: implies stage 10 must pass. Listed rather than derived, so adding a
#: recipe is a deliberate edit -- and the first test below checks the list
#: against what is actually on disc, so it cannot go stale silently.
EXPECTED = {
    "egs/yesno/asr": {"sil_prob": "0.0", "position_dependent": False},
    "egs/mini_librispeech/asr": {
        "sil_prob": "0.5",
        "position_dependent": True,
    },
}


def run_sh(recipe: str) -> str:
    return (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")


def stage_ten(text: str) -> str:
    """
    The **commands** of stage 10, or an empty string if there are none.

    Comment lines are stripped, and that is not cosmetic: a scan for a
    command name must look at the commands. `test_it_moved_rather_than_
    vanished` passed for a stage that no longer ran the thing it
    asserted, because it matched `local/format_lms.sh` inside the
    comment explaining why that script is no longer called -- and the
    test below found its own explanatory comment naming
    `data/lang_test_${lm}_${topo}` as evidence that stage 10 still read
    it. Same family as `"G.fst" in name` matching `LG.fst.txt` and
    `--compile-fsts` reading as a binary called `fsts`.
    """
    match = re.search(r"if want_stage 10; then\n(.*?)\nfi\n", text, re.DOTALL)
    if not match:
        return ""
    return "\n".join(
        line for line in match.group(1).splitlines() if not line.strip().startswith("#")
    )


def prepare_lang_call(text: str) -> str:
    """
    Stage 1's `prepare-lang` invocation, joined across its continuations.

    `utils/prepare_lang.sh` until stage 1 became Python; the settings are
    the same two and are now stated explicitly rather than falling back
    to a Kaldi default.
    """
    joined = text.replace("\\\n", " ")
    for line in joined.splitlines():
        if "BenNevis.lm prepare-lang" in line and not line.strip().startswith("#"):
            return line
    return ""


class TestEveryRecipeWithStageTenIsListed:
    def test_the_list_matches_what_is_on_disc(self):
        """
        A recipe that gains stage 10 without an entry here would go
        unchecked, which is the only way this test could quietly stop
        mattering.
        """
        found = {
            str(path.parent.relative_to(REPO_ROOT).as_posix())
            for path in REPO_ROOT.glob("egs/*/*/run.sh")
            if stage_ten(path.read_text(encoding="utf-8"))
        }
        assert found == set(EXPECTED), (
            f"recipes with a stage 10: {sorted(found)}; listed here: "
            f"{sorted(EXPECTED)}"
        )


@pytest.mark.parametrize("recipe", sorted(EXPECTED))
class TestTheSettingsAgree:
    def test_it_has_a_stage_ten(self, recipe):
        assert stage_ten(run_sh(recipe)), recipe

    def test_the_silence_probability_matches_prepare_lang(self, recipe):
        """
        yesno passes `--sil-prob 0.0` to `prepare-lang`, so stage 10
        must too -- which it does by taking the default.
        mini_librispeech passes 0.5, so stage 10 has to say so
        explicitly. Both are explicit in stage 1 now; while stage 1 was
        `prepare_lang.sh`, mini-librispeech's 0.5 came from that
        script's own default and so lived in Kaldi rather than in the
        recipe.
        """
        text = run_sh(recipe)
        body = stage_ten(text)
        expected = EXPECTED[recipe]["sil_prob"]
        match = re.search(r"--sil_prob\s+([0-9.]+)", body)
        given = match.group(1) if match else "0.0"
        assert given == expected, (
            f"{recipe}: stage 10 uses sil_prob {given}, but its "
            f"prepare-lang call implies {expected}"
        )

    def test_position_dependence_matches_prepare_lang(self, recipe):
        body = stage_ten(run_sh(recipe))
        given = "--position_dependent_phones" in body
        assert given == EXPECTED[recipe]["position_dependent"], (
            f"{recipe}: stage 10 "
            f"{'passes' if given else 'omits'} --position_dependent_phones, "
            f"which disagrees with its prepare-lang call"
        )

    def test_prepare_lang_still_says_what_we_think(self, recipe):
        """
        The other half: this reads the recipe's actual `prepare-lang`
        line, so the table above is checked against the source of truth
        rather than against itself. If someone changes the preparation,
        this fails and the stage-10 flags have to follow.
        """
        call = prepare_lang_call(run_sh(recipe))
        assert call, f"{recipe} has no prepare-lang call"

        sil = re.search(r"--sil-prob\s+(\S+)", call)
        assert sil, f"{recipe}: stage 1 passes no --sil-prob"
        assert sil.group(1) == EXPECTED[recipe]["sil_prob"], (
            f"{recipe}: prepare-lang is given --sil-prob {sil.group(1)} "
            f"where this table says {EXPECTED[recipe]['sil_prob']}"
        )

        position = re.search(r"--position-dependent-phones\s+(\S+)", call)
        assert position, f"{recipe}: stage 1 passes no --position-dependent-phones"
        assert (position.group(1) == "true") == EXPECTED[recipe][
            "position_dependent"
        ], (
            f"{recipe}: prepare-lang is given position-dependent-phones "
            f"{position.group(1)} where this table says "
            f"{EXPECTED[recipe]['position_dependent']}"
        )

    def test_the_lexicon_it_rebuilds_from_is_the_one_prepared(self, recipe):
        """
        `prepare-lang`'s first positional argument is the dictionary,
        and stage 10 must rebuild from the same one -- yesno's is
        `data/local/dict` and mini_librispeech's is `data/local/dict_nosp`.
        """
        text = run_sh(recipe)
        call = prepare_lang_call(text)
        dicts = re.findall(r"(data/local/dict\w*)", call)
        assert dicts, f"{recipe}: no dictionary in the prepare-lang call"
        prepared = dicts[0]

        body = stage_ten(text)
        match = re.search(r"--lexicon\s+(\S+)", body)
        assert match, f"{recipe}: stage 10 passes no --lexicon"
        assert match.group(1).startswith(prepared), (
            f"{recipe}: stage 10 rebuilds from {match.group(1)} but the "
            f"lexicon was prepared from {prepared}"
        )

    def test_it_decodes_into_its_own_directory(self, recipe):
        """
        `dec_k2_` rather than `dec_`, so the Kaldi decode is not
        overwritten -- the comparison needs both.
        """
        body = stage_ten(run_sh(recipe))
        assert "dec_k2_" in body, recipe

    def test_it_stops_the_recipe_on_failure(self, recipe):
        """
        Every other stage does. A k2 decode that failed silently would
        leave the summary table missing half its rows and nothing saying
        why.
        """
        body = stage_ten(run_sh(recipe))
        assert "exit 1" in body, recipe


class TestTheTwoSearchesArePrunedTheSame:
    """
    Stage 10's token-passing defaults must be `decode_faster.sh`'s.

    The two stages exist to compare *searches* on one checkpoint, so every
    other knob has to agree or the comparison measures the settings
    instead. `decode_faster.sh` sets the beam to 32 and `max_active` to
    5000, and `BenNevis.decode.viterbi` takes the same two parameters with
    the same meaning -- so the defaults in `run/decode_k2.py` are read out
    of the shell script here rather than restated.

    This does not apply to `--search k2`: `intersect_dense_pruned` prunes
    with two beams and a floor and a cap on active *states*, which do not
    correspond to Kaldi's one beam and one cap, and pretending they did is
    what the module docstring warns against.
    """

    @staticmethod
    def shell_default(name: str) -> str:
        text = (REPO_ROOT / "BenNevis" / "run" / "decode_faster.sh").read_text(
            encoding="utf-8"
        )
        match = re.search(rf"^{name}=['\"]?([0-9.]+)['\"]?\s*$", text, re.M)
        assert match, f"decode_faster.sh no longer sets {name}"
        return match.group(1)

    @staticmethod
    def python_default(name: str) -> str:
        text = (REPO_ROOT / "BenNevis" / "run" / "decode_k2.py").read_text(
            encoding="utf-8"
        )
        match = re.search(
            rf'add_argument\(\s*"--{name}",\s*type=\w+,\s*default=([0-9.]+)',
            text,
        )
        assert match, f"decode_k2.py no longer has a --{name} default"
        return match.group(1)

    def test_the_beam_matches(self):
        assert float(self.python_default("beam")) == float(self.shell_default("beam"))

    def test_max_active_matches(self):
        assert int(float(self.python_default("max_active"))) == int(
            float(self.shell_default("max_active"))
        )

    def test_the_acoustic_scale_matches(self):
        assert float(self.python_default("acoustic_scale")) == float(
            self.shell_default("acoustic_scale")
        )

    def test_token_passing_is_the_default_search(self):
        """
        Pinned because the reason is a measurement, not a preference:
        `intersect_dense_pruned` lost the mini-librispeech comparison three
        runs in a row, the last by SIGKILL at 14,988 MiB with 1,000 of
        1,089 utterances decoded.
        """
        text = (REPO_ROOT / "BenNevis" / "run" / "decode_k2.py").read_text(
            encoding="utf-8"
        )
        match = re.search(
            r'add_argument\(\s*"--search",.*?default="([a-z0-9]+)"', text, re.S
        )
        assert match and match.group(1) == "viterbi"


class TestTheMinimisationFlagIsForwarded:
    """
    A flag the entry point parses and the pipeline ignores.

    This is the shape that has already cost this project a run twice:
    `prepare_topo.sh` accepted `--position-dependent-phones` and dropped
    it on the way to `BenNevis.lm lexicon-fst`, and the recipe looked
    right from both ends. So the check is that `decode_k2.py` **passes**
    `--minimise-lg` on to `build_graph`, not that it has the option.

    Tier 1: reading two files.
    """

    @staticmethod
    def source():
        path = REPO_ROOT / "BenNevis" / "run" / "decode_k2.py"
        return path.read_text(encoding="utf-8")

    def test_the_entry_point_offers_it(self):
        assert '"--minimise-lg"' in self.source()

    def test_the_entry_point_forwards_it(self):
        """
        `argparse` turns `--minimise-lg` into `args.minimise_lg`, and the
        call to `build_graph` has to carry it.
        """
        source = self.source()
        assert "minimise_lg=args.minimise_lg" in source, (
            "decode_k2.py parses --minimise-lg and does not pass it on, "
            "so the graph is built unminimised whatever was asked for"
        )

    def test_the_pipeline_takes_it_and_passes_it_to_the_builder(self):
        pipeline = (REPO_ROOT / "BenNevis" / "decode" / "pipeline.py").read_text(
            encoding="utf-8"
        )
        assert "minimise_lg: bool = False" in pipeline
        assert "minimise_lg=minimise_lg" in pipeline

    def test_it_is_off_by_default(self):
        """
        6.3% of the arcs is not 6.3% of the search -- the out-degree the
        search meets is the lexicon's flower, which minimisation does not
        touch -- and 68 seconds of graph build is a real cost. Turning it
        on is a measured decision, so the default must stay off.
        """
        source = self.source()
        index = source.index('"--minimise-lg"')
        window = source[index : index + 400]
        assert "default=False" in window, window[:200]


class TestTheDeterminiseFlagIsForwarded:
    """`--determinise-lg` has to reach the builder, at every step."""

    @staticmethod
    def read(*parts):
        return (REPO_ROOT / "BenNevis").joinpath(*parts).read_text(encoding="utf-8")

    def test_each_step_passes_it_on(self):
        entry = self.read("run", "decode_k2.py")
        assert '"--determinise-lg"' in entry
        assert "determinise_lg=args.determinise_lg" in entry
        assert "determinise_lg=determinise_lg" in self.read("decode", "pipeline.py")
        assert "determinise=determinise_lg" in self.read("decode", "graph.py")


class TestItReadsTheLanguageDirectoryStageThreeWrote:
    """
    **Goal 2's last dependency, pinned as an absence.**

    Stage 10 used to read `data/lang_test_${lm}_${topo}`, which stage 4
    builds with OpenFST -- so BenNevis's own decode depended on Kaldi's
    decoding lane for four symbol tables stage 3 already writes.
    `tools/kaggle/train.py` has always passed `data/lang_${topo}` and
    decoded perfectly well; the conformer's 31.77% came that way.

    The switch was taken on a measurement rather than on the
    construction, because the construction is not evidence: both
    directories are written by `prepare_topo.sh`, but stage 3's call
    passes `--sil-prob 0.5 --position-dependent-phones true` and
    `prepare_graph.sh`'s passes neither. Run 47593176849 reported all
    four tables byte-identical, and the WER reproduced at 30.35% with
    the same substitution, deletion and insertion counts.

    So this pins the property that cannot be re-derived from a diff:
    the k2 decode must not name a directory stage 4 produces, because
    the whole point is that stage 4 can be deleted.
    """

    #: The recipes switched so far, and this is a list rather than a
    #: discovery **because the switch needs a measurement per corpus**.
    #: `compare_lang_tables.py` ran on mini-librispeech in run
    #: 47593176849 and reported four tables identical; yesno's reading
    #: comes from its own scheduled nightly, the comparison step being
    #: conditioned on the recipe it runs. Converting a recipe without
    #: adding it here fails the membership test below -- the pattern
    #: `test_lexicon_settings.py` already uses for the same reason.
    SWITCHED = ("egs/mini_librispeech/asr",)

    @staticmethod
    def recipes():
        found = []
        for path in sorted((REPO_ROOT / "egs").glob("*/*/run.sh")):
            text = path.read_text(encoding="utf-8")
            if "decode_k2.py" in text:
                # **`as_posix()`, never `str()`.** `relative_to` yields
                # the platform separator, so on Windows this produced
                # `egs\mini_librispeech\asr` and compared false against
                # the forward-slash names in `SWITCHED` -- tier 1 red on
                # one platform and green on the others. CLAUDE.md
                # records this breaking Windows three times before; this
                # was the fourth, and the rule was already written down.
                found.append((path.parent.relative_to(REPO_ROOT).as_posix(), text))
        return found

    def test_some_recipe_has_a_k2_decode(self):
        # The glob is two wildcards; one that matched nothing would make
        # every test below vacuous.
        assert self.recipes(), "no recipe invokes decode_k2.py"

    def test_the_switched_list_matches_what_is_on_disc(self):
        """
        Both directions. A recipe switched and not listed would go
        unchecked; a recipe listed and not switched would make the
        assertion below pass against nothing.
        """
        on_disc = {
            name
            for name, text in self.recipes()
            if "data/lang_${topo}" in stage_ten(text)
        }
        assert on_disc == set(self.SWITCHED), (
            f"switched on disc: {sorted(on_disc)}; listed: " f"{sorted(self.SWITCHED)}"
        )

    def test_a_switched_recipe_reads_no_stage_four_directory(self):
        for name, text in self.recipes():
            if name not in self.SWITCHED:
                continue
            call = stage_ten(text)
            assert "lang_test_" not in call, (
                f"{name}'s k2 decode reads a stage 4 language directory, so "
                "it still depends on OpenFST having run"
            )

    @staticmethod
    def align_calls(text):
        """
        Every `run/align.sh` invocation and its language directory.

        Comments are stripped for the reason `stage_ten` strips them: a
        scan for a command must look at the commands, and the comment
        explaining this very switch names the directory being left
        behind. That mistake has now been made five times in this piece
        of work.
        """
        import re

        commands = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("#")
        )
        return re.findall(r"run/align\.sh[^\n]*?(data/lang\S*)", commands)

    def test_alignment_reads_no_stage_four_directory(self):
        """
        **Alignment was the last thing needing OpenFST on a decode**, and
        not through a graph: `Lang` falls back to `fstprint L.fst` when
        `k2/L.fst.txt` is absent, and stage 4's directory has no
        `k2/L.fst.txt` because its `prepare_topo.sh` call passes no
        `--lexicon`. Stage 3's has one.

        Licensed by run 47787009421, which reported all six files either
        consumer reads byte-identical between the two directories --
        `L.fst` included, which is the one that makes the Python route
        and the `fstprint` route provably one lexicon.
        """
        for name, text in self.recipes():
            if name not in self.SWITCHED:
                continue
            calls = self.align_calls(text)
            assert calls, f"{name} invokes no alignment; re-read this test"
            for directory in calls:
                assert "lang_test_" not in directory, (
                    f"{name} aligns against {directory}, a stage 4 directory, "
                    "so alignment still needs OpenFST for its lexicon"
                )
                assert directory == "data/lang_${topo}", directory

    def test_it_reads_the_one_stage_three_writes(self):
        """
        And the same variable, not a literal: a topology spelled out here
        would decode one topology's acoustics against another's tables,
        which is the wrong-rather-than-broken shape.
        """
        import re

        for name, text in self.recipes():
            if name not in self.SWITCHED:
                continue
            call = stage_ten(text)
            assert (
                "data/lang_${topo}" in call
            ), f"{name}'s k2 decode does not read data/lang_${{topo}}"
            written = re.search(
                r"prepare_topo\.sh[^|]*?data/lang_\$\{topo\}", text, re.S
            )
            assert written, (
                f"{name} does not write data/lang_${{topo}} in stage 3, so "
                "stage 10 reads a directory nothing produces"
            )


class TestOnlyKaldisOwnLaneReadsStageFour:
    """
    **The precondition for making Kaldi's lane optional, pinned as an
    absence.**

    `data/lang_test_<lm>_<topo>` is stage 4's, built with OpenFST. Four
    BenNevis stages read it once: stage 6 (predict), stage 8 and 9
    (align) and stage 10 (the k2 decode). Each has been moved to stage
    3's `data/lang_<topo>` on a measurement, and what is left reading
    stage 4 is stage 4 itself, stage 7's `decode_faster.sh` and stage
    11's `fstprint` -- Kaldi's own lane, which is the thing being
    retired.

    So this test is what stops a BenNevis stage drifting back onto it.
    It names the stages allowed to read stage 4 rather than counting
    references, because a count goes stale and says nothing about
    which.
    """

    #: The stages that may read stage 4's directory: stage 4, which
    #: writes it, and the two that are Kaldi's lane.
    KALDI_STAGES = (4, 7, 11)

    @staticmethod
    def stage_bodies(text):
        """Every stage's commands, keyed by number, comments stripped."""
        import re

        bodies = {}
        for match in re.finditer(
            r"if want_stage (\d+); then\n(.*?)\nfi\n", text, re.DOTALL
        ):
            bodies[int(match.group(1))] = "\n".join(
                line
                for line in match.group(2).splitlines()
                if not line.strip().startswith("#")
            )
        return bodies

    def test_the_stages_are_found(self):
        bodies = self.stage_bodies(
            (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
                encoding="utf-8"
            )
        )
        # A regex that matched nothing would make the test below vacuous.
        assert len(bodies) >= 10, sorted(bodies)
        for stage in self.KALDI_STAGES:
            assert stage in bodies, stage

    def test_no_bennevis_stage_reads_stage_fours_directory(self):
        bodies = self.stage_bodies(
            (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
                encoding="utf-8"
            )
        )
        offenders = {
            stage
            for stage, body in bodies.items()
            if "lang_test_" in body and stage not in self.KALDI_STAGES
        }
        assert not offenders, (
            f"stage(s) {sorted(offenders)} read data/lang_test_<lm>_<topo>, "
            "which stage 4 builds with OpenFST -- so Kaldi's lane cannot be "
            "made optional without taking them with it"
        )

    def test_kaldis_own_stages_still_do(self):
        """
        Paired, so the test above cannot pass by the recipe having
        stopped building the graphs at all -- which would be a different
        change, and one this test must not silently accept.
        """
        bodies = self.stage_bodies(
            (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
                encoding="utf-8"
            )
        )
        reading = {
            stage for stage in self.KALDI_STAGES if "lang_test_" in bodies[stage]
        }
        assert reading == set(self.KALDI_STAGES), (
            f"only stage(s) {sorted(reading)} of {sorted(self.KALDI_STAGES)} "
            "still read stage 4's directory; if the lane has been retired, "
            "this test should go with it"
        )


class TestEachDecodeIsAlignedByTheStageThatMadeIt:
    """
    **A stage must not align a hypothesis a later stage writes, and that
    is a defect I shipped.**

    #191 pointed stage 9 at `dec_k2_${x}`, which is the right hypothesis
    to align -- the search this project keeps -- and is written by
    **stage 10**. Stage 9 runs first. The no-OpenFST proof run died on

        run/align.sh: Cannot find
        exp/conformer-ctc/dec_k2_dev_clean_2/aw_1.0/hyp.wrd.txt!

    and the ordering had been sound only while Kaldi's decode at stage 7
    was the only one there was.

    **No test could have caught it, and that is the point of this
    class.** Every test here reads `run.sh` as text, and nothing in the
    text says which stage writes which directory. A run settled it, for
    the third time in this recipe's history. So the mapping is written
    down once, with the reason, and the ordering is asserted against it.

    The fix is not a reordering but a relocation: each decode is aligned
    inside the stage that produced it, which needs no knowledge of what
    comes first and so cannot go stale.
    """

    RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"

    #: Which stage writes each decode directory. The only two there are,
    #: and the reason this mapping exists rather than being inferred:
    #: the recipe's text does not say, so an aligner pointed at the
    #: wrong one fails at run time and nowhere earlier.
    WRITTEN_BY = {"dec_k2_": 10, "dec_": 7}

    @classmethod
    def stages(cls):
        """Every stage's commands, keyed by number, comments stripped."""
        return TestOnlyKaldisOwnLaneReadsStageFour.stage_bodies(
            cls.RECIPE.read_text(encoding="utf-8")
        )

    @staticmethod
    def aligned_paths(body):
        """
        Every directory handed to `run/align.sh` as a hypothesis.

        **Two spellings, and missing the second cost a correction.** A
        literal path reads `exp/<model>-<topo>/dec...`, while stage 10
        passes `"${out}/aw_${as_dir}"` -- its own variable for the
        directory it has just written. A pattern anchored on `exp/`
        finds the first and not the second, so it reported stage 10 as
        aligning nothing while it aligned exactly the right thing.
        """
        import re

        found = re.findall(r"run/align\.sh((?:[^|&\n]|\n)*)", body)
        paths = []
        for chunk in found:
            paths += re.findall(r'(exp/\S*dec\S*|"\$\{out\}[^"]*")', chunk)
        return paths

    def test_some_stage_aligns_something(self):
        # Finding none would make the assertion below vacuous.
        found = {
            stage: self.aligned_paths(body)
            for stage, body in self.stages().items()
            if self.aligned_paths(body)
        }
        assert found, "no stage aligns a decode's output"

    def test_no_stage_aligns_a_decode_a_later_stage_writes(self):
        """
        The invariant, and the one that was violated. `${out}` is stage
        10's own variable for the directory it has just written, so it
        is exempt -- a stage aligning what it produced cannot be out of
        order with itself.
        """
        for stage, body in sorted(self.stages().items()):
            for path in self.aligned_paths(body):
                if "${out}" in path:
                    continue
                for prefix, writer in sorted(
                    self.WRITTEN_BY.items(), key=lambda kv: -len(kv[0])
                ):
                    if prefix in path:
                        assert writer <= stage, (
                            f"stage {stage} aligns {path}, which stage "
                            f"{writer} writes -- so it runs before the "
                            "hypothesis exists"
                        )
                        break

    def test_stage_ten_aligns_its_own_output(self):
        """
        Our hypothesis is still aligned -- moving it must not have
        dropped it -- and by the stage that wrote it.
        """
        body = self.stages()[10]
        paths = self.aligned_paths(body)
        assert paths, "stage 10 no longer aligns the decode it produced"
        assert any("${out}" in path for path in paths), paths

    def test_stage_nine_keeps_kaldis_and_is_gated_on_it(self):
        """
        Kaldi's decode is the only hypothesis that exists before stage
        10, so stage 9 aligns that -- and must say so when the lane is
        off rather than failing on a directory nobody built.
        """
        body = self.stages()[9]
        assert 'if [ "${kaldi_search}" != "true" ]' in body, (
            "stage 9 aligns Kaldi's decode but does not check that the " "lane ran"
        )
        assert (
            "dec_k2_" not in body
        ), "stage 9 aligns our decode again, which stage 10 writes"

    def test_the_acoustic_weight_matches_the_decoders_default(self):
        """
        `decode_k2.py` writes `aw_{acoustic_scale}`, so stage 10's
        alignment has to name the scale the decode used. The recipe sets
        `as_dir` to the decoder's own default when no scale is swept;
        this couples the two so a change to that default fails in tier 1
        rather than at stage 10 of a nightly.
        """
        import re

        source = (REPO_ROOT / "BenNevis" / "run" / "decode_k2.py").read_text(
            encoding="utf-8"
        )
        match = re.search(
            r'add_argument\(\s*"--acoustic_scale"[^)]*default=([0-9.]+)', source
        )
        assert match, "decode_k2.py no longer declares a default scale"
        body = self.stages()[10]
        assert f'as_dir="{match.group(1)}"' in body, (
            f"stage 10 does not default as_dir to the decoder's " f"{match.group(1)}"
        )


class TestKaldisLaneIsOptional:
    """
    **Goal 2's milestone: a recipe that decodes with no OpenFST.**

    Stage 4's `format_lm.sh` and `prepare_graph.sh` build `G.fst` and
    `TLG.fst` with OpenFST, and stage 7's `decode_faster.sh` is Kaldi's
    decoder reading them. Nothing of BenNevis's reads any of it any
    more -- the k2 decode, prediction and alignment were each moved to
    stage 3's `data/lang_${topo}` on a measurement -- so the lane is a
    flag now, off by default.

    What the default gives up is the independent cross-check, and every
    WER in this project has had one. So the **nightly turns it on**,
    where it costs nothing and keeps `decode-faster`'s number and the
    ledger's `kaldi_wer` alive. That split is the whole design, and
    these tests pin both halves: a default that needed OpenFST would
    defeat the point, and a nightly that did not run the lane would
    retire an equivalence gate by accident rather than by decision.
    """

    RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
    WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

    def test_the_lane_is_off_by_default(self):
        import re

        text = self.RECIPE.read_text(encoding="utf-8")
        match = re.search(r"^kaldi_decode=(\S+)$", text, re.M)
        assert match, "the recipe has no kaldi_decode option"
        assert match.group(1) == "false", (
            "Kaldi's lane is on by default, so a plain ./run.sh still " "needs OpenFST"
        )

    def test_both_kaldi_stages_are_gated(self):
        """
        Stage 4 and stage 7, by the one flag. A stage left ungated would
        reach for OpenFST in a run that asked for none. `kaldi_search` is
        that flag, except that context-dependent tokens turn it off.
        """
        text = self.RECIPE.read_text(encoding="utf-8")
        bodies = TestOnlyKaldisOwnLaneReadsStageFour.stage_bodies(text)
        assert "\nkaldi_search=${kaldi_decode}\n" in text
        for stage, flag in ((4, "kaldi_decode"), (7, "kaldi_search")):
            assert (
                f'if [ "${{{flag}}}" != "true" ]' in bodies[stage]
            ), f"stage {stage} is not gated on {flag}"

    def test_stage_eleven_requires_the_lane(self):
        """
        `--kaldi_graph true --kaldi_decode false` is incoherent: stage 11
        reads the `TLG.fst` stage 4 builds. Refused at the top rather
        than left to fail inside `fstprint`, which would say nothing
        about the flags -- the stage-10 settings trap's shape, a
        plausible failure four stages from its cause.
        """
        text = self.RECIPE.read_text(encoding="utf-8")
        assert "--kaldi_graph true needs --kaldi_decode true" in text
        # Before any stage runs, so the refusal is immediate.
        guard = text.index("--kaldi_graph true needs")
        first_stage = text.index("if want_stage 0;")
        assert guard < first_stage, "the refusal comes after a stage has already run"

    def test_the_nightly_turns_the_lane_on(self):
        """
        **The half that is easy to forget.** With the recipe defaulting
        off, a nightly that passed nothing would stop running
        `decode-faster` and the ledger's `kaldi_wer` would quietly have
        no source -- an equivalence gate retired by a default drifting,
        which is exactly what `CLAUDE.md` says must never happen.
        """
        import yaml

        workflow = yaml.safe_load(self.WORKFLOW.read_text(encoding="utf-8"))
        bodies = [
            step.get("run") or ""
            for job in workflow["jobs"].values()
            for step in job["steps"]
        ]
        assert any("opts+=(--kaldi_decode true)" in body for body in bodies), (
            "the nightly does not run Kaldi's lane, so it no longer "
            "cross-checks our decode against decode-faster"
        )

    def test_the_comparison_says_it_needs_the_lane(self):
        """
        The language-table comparison compares *against* stage 4's
        directory, so it can only run when stage 4 ran. The step says so
        where a reader meets it, because a future dispatch with the lane
        off will skip it -- and that is the one case where skipping is
        right, the thing being compared not existing.
        """
        import yaml

        workflow = yaml.safe_load(self.WORKFLOW.read_text(encoding="utf-8"))
        step = next(
            step
            for job in workflow["jobs"].values()
            for step in job["steps"]
            if "language tables" in (step.get("name") or "")
        )
        assert (
            "kaldi_decode" in step["run"]
        ), "the comparison does not record that it needs Kaldi's lane"
