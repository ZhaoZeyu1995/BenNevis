"""
Choosing the decoding language model.

**Why this is worth a knob.** The recipe has always decoded with
`tgsmall` -- `local/download.py`'s symlink to the 3-gram pruned at 3e-7,
13MB -- while Kaldi's own recipe fetches two larger models that this one
downloads only on request. A less aggressively pruned grammar is a
classic multi-point win on LibriSpeech and it costs **no training at
all**, which makes it the cheapest untried lever on a recipe that has
just been tuned from 46.56% to 35.22%.

**The property that matters is that it drives both decoders.** Stage 7
runs Kaldi's `decode-faster` against the `G` that `run/format_lm.sh`
built, and stage 10 hands the ARPA to `decode_k2.py`. Pointing only one
of them at a different model would turn the decoder comparison into a
comparison of two language models while still reporting it as a
comparison of two searches -- the confound this project has spent a
dozen entries learning to avoid, arriving in a new place.

The download guard is the other half: `--all-lms` fetches 815MB against
21MB, so a run that does not need the larger models must not pay three
hours of openslr at its measured 68 KB/s.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"


@pytest.fixture(scope="module")
def run_sh():
    return RECIPE.read_text(encoding="utf-8")


class TestTheDefaultIsWhatTheLedgerMeasured:
    """
    **This class used to assert the literal `tgsmall`, with the right
    reason and the wrong mechanism.** Its comment said "every number in
    the ledger was measured on this model, so the default changing would
    silently re-measure all of them" -- which is exactly the hazard, and
    freezing the literal here made the ledger's own authority a second
    copy of it. When the default moved to `tgmed` the test failed for a
    change that was correct, and the only way to satisfy it was to edit
    the value, which is no check at all.

    So the default is read against `measured.lm` in the ledger, where
    the provenance lives. There is then **one** copy of the suffix in
    the repository, and a default that moves without the anchor moving
    fails here and in `test_ledger.py` both.
    """

    def test_the_default_is_the_grammar_the_anchor_was_measured_with(self, run_sh):
        import json

        ledger = json.loads(
            (
                REPO_ROOT / "tests" / "golden" / "wer" / "mini_librispeech.json"
            ).read_text(encoding="utf-8")
        )
        measured = ledger["measured"]["lm"]
        default = re.search(r"^lm=(\S+)$", run_sh, re.MULTILINE)
        assert default, "the recipe has no lm default"
        assert default.group(1) == measured, (
            f"the recipe decodes with {default.group(1)} and the ledger "
            f"anchors on a {measured} reading, so the gate compares "
            "nothing"
        )

    def test_no_literal_grammar_path_remains(self, run_sh):
        """
        A path left as a literal would decode with one model while the
        rest of the recipe used another -- and the graph would compose
        and the decode would run, which is the wrong-rather-than-broken
        shape this repository keeps recording.
        """
        # A *path*, not any mention: `lm=tgsmall` is the default and
        # `[ "${lm}" != "tgsmall" ]` is a comparison against it, both of
        # which must name it. The first version of this flagged the
        # guard, which is the over-broad match this file warns about one
        # paragraph down.
        offenders = [
            (suffix, line.strip())
            for suffix in ("tgsmall", "tgmed", "tglarge")
            for line in run_sh.splitlines()
            if suffix in line
            and not line.strip().startswith("#")
            and ("data/" in line or f"lm_{suffix}" in line)
        ]
        assert not offenders, offenders


class TestTheDerivationHappensAfterTheOptions:
    """
    **A shell assignment expands immediately, and that cost a run.**
    `test_lang=data/lang_nosp_test_${lm}` sat above the
    `parse_options.sh` call, so `${lm}` was frozen at its default:
    `--lm tgmed` arrived too late, `run/format_lm.sh` wrote
    `data/lang_nosp_test_tgmed` from the flag while `prepare_graph.sh`
    was handed `data/lang_nosp_test_tgsmall` from the stale variable,
    and run 47208675051 died on a missing `L_disambig.fst`.

    **It failed loudly only by luck.** Had that directory existed, the
    graph would have composed a tgmed `G` against a tgsmall lexicon
    directory and decoded quietly worse -- the wrong-rather-than-broken
    shape the stage-10 settings trap already records.

    So this **runs** the preamble rather than reading it. A text check
    could assert the line order, which is one way to be right; executing
    it asserts the value, which is the thing that was wrong.
    """

    @staticmethod
    def resolve(lm=None):
        import subprocess

        recipe = RECIPE.parent
        preamble = []
        found = False
        for line in RECIPE.read_text(encoding="utf-8").splitlines():
            preamble.append(line)
            if line.startswith(". ./run/parse_options.sh"):
                found = True
            if found and line.startswith("test_lang="):
                break
        assert found, "the recipe no longer sources parse_options.sh"
        preamble.append('echo "RESOLVED=${test_lang}"')
        script = "\n".join(preamble)
        out = subprocess.run(
            ["bash", "-s", "--"] + (["--lm", lm] if lm else []),
            input=script,
            capture_output=True,
            text=True,
            cwd=recipe,
        )
        assert out.returncode == 0, out.stderr[-500:]
        for line in out.stdout.splitlines():
            if line.startswith("RESOLVED="):
                return line.split("=", 1)[1]
        raise AssertionError(f"nothing resolved: {out.stdout!r} {out.stderr[-300:]!r}")

    @pytest.mark.skipif(__import__("os").name == "nt", reason="needs a POSIX shell")
    def test_the_default_resolves_to_the_recipe_s_default(self, run_sh):
        # Derived from the recipe rather than restated, so moving the
        # default does not require editing an assertion about it.
        default = re.search(r"^lm=(\S+)$", run_sh, re.MULTILINE).group(1)
        assert self.resolve() == f"data/lang_nosp_test_{default}"

    @pytest.mark.skipif(__import__("os").name == "nt", reason="needs a POSIX shell")
    def test_the_flag_reaches_the_derived_directory(self):
        # The assertion the old ordering failed: this returned
        # `..._tgsmall` while format_lm.sh wrote `..._tgmed`.
        assert self.resolve("tgmed") == "data/lang_nosp_test_tgmed"


class TestItDrivesBothDecoders:
    def test_kaldis_grammar_follows_it(self, run_sh):
        # run/format_lm.sh builds the G that decode-faster reads.
        assert "--suffix ${lm}" in run_sh, (
            "Kaldi's G is built from a fixed suffix, so stage 7 would "
            "decode against a different grammar from stage 10"
        )

    def test_our_arpa_follows_it(self, run_sh):
        assert "--arpa data/local/lm/lm_${lm}.arpa.gz" in run_sh

    def test_the_graph_directory_follows_it(self, run_sh):
        # Both decoders read this directory for words.txt and the token
        # table, and stage 4 writes it.
        assert "data/lang_test_${lm}_${topo}" in run_sh
        assert "data/lang_nosp_test_${lm}" in run_sh

    def test_the_two_decoders_name_the_same_model(self, run_sh):
        """
        The property stated as one assertion rather than inferred from
        the three above: whatever `lm` is, the suffix Kaldi's graph is
        built from and the ARPA ours reads are the same variable.
        """
        kaldi = re.search(r"--suffix\s+(\S+)", run_sh)
        ours = re.search(r"--arpa\s+data/local/lm/lm_(\S+?)\.arpa\.gz", run_sh)
        assert kaldi and ours, (kaldi, ours)
        assert kaldi.group(1) == ours.group(1) == "${lm}"


class TestTheDownloadIsGuarded:
    """
    **The guard used to be all-or-nothing, and that priced the one
    affordable upgrade at the cost of the unaffordable one.** Stage 0
    passed `--all-lms` whenever `${lm}` was not tgsmall, so decoding with
    tgmed -- 34MB, worth 1.27 points, measured -- fetched the whole
    815MB, *including the 759MB tglarge that cannot be used at all*: the
    unpruned 3-gram exceeds a 16GiB runner for Kaldi's
    `fstdeterminizestar` and for our graph build alike. At openslr's
    measured 68 KB/s that is over three hours a run, for an archive
    nothing can open.

    So the recipe names the model instead, and these tests pin the
    property rather than the mechanism: whatever stage 0 fetches is
    whatever the decoders were pointed at. The old tests asserted the
    literal `all_lms="--all-lms"`, which is exactly the shape this file
    keeps paying for -- a test that restates a spelling has to be
    rewritten when the spelling changes while the property holds.
    """

    def test_the_download_is_given_the_model_the_recipe_decodes_with(self, run_sh):
        start = run_sh.index("local/download.py --corpus")
        invocation = run_sh[start : run_sh.index("|| exit 1;", start)]
        assert (
            "--lms ${lm}" in invocation
        ), f"stage 0 does not fetch the model being decoded with: {invocation!r}"

    def test_it_is_the_same_variable_the_decoders_read(self, run_sh):
        """
        The coupling, as one assertion. A stage 0 fetching a literal
        suffix while the decoders read `${lm}` would download one
        grammar and decode with a missing other -- or, had both existed
        in a cache, decode quietly against the wrong one, which is run
        47208675051's defect exactly.
        """
        start = run_sh.index("local/download.py --corpus")
        invocation = run_sh[start : run_sh.index("|| exit 1;", start)]
        fetched = re.search(r"--lms\s+(\S+)", invocation)
        ours = re.search(r"--arpa\s+data/local/lm/lm_(\S+?)\.arpa\.gz", run_sh)
        kaldi = re.search(r"--suffix\s+(\S+)", run_sh)
        assert fetched and ours and kaldi, (fetched, ours, kaldi)
        assert fetched.group(1) == ours.group(1) == kaldi.group(1) == "${lm}"

    def test_the_all_or_nothing_flag_is_not_used(self, run_sh):
        """
        It still exists in `download.py` for Kaldi parity and the recipe
        must not reach for it: passing it is how 759MB of unusable
        archive returns to every run that asked for 34MB.
        """
        live = [
            line.strip()
            for line in run_sh.splitlines()
            if "--all-lms" in line and not line.strip().startswith("#")
        ]
        assert live == [], live

    def test_tglarge_is_never_what_the_recipe_asks_for(self, run_sh):
        """
        Not a style rule: it is measured not to fit. A default of tglarge
        would make every run spend three hours fetching an archive that
        then kills the graph build.
        """
        assert re.search(r"^lm=(\w+)", run_sh, re.M).group(1) != "tglarge"


class TestTheWorkflowPassesItOn:
    @staticmethod
    def workflow():
        return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    def test_it_is_a_dispatch_input(self):
        workflow = self.workflow()
        triggers = workflow[True if True in workflow else "on"]
        inputs = triggers["workflow_dispatch"]["inputs"]
        assert "lm" in inputs
        assert inputs["lm"]["default"] == ""

    def test_a_scheduled_run_is_unaffected(self):
        env = self.workflow()["env"]
        assert "LM" in env
        assert "|| ''" in env["LM"]

    def test_the_decode_job_forwards_it(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        assert 'opts+=(--lm "${LM}")' in text

    def test_it_is_guarded_on_being_set(self):
        """
        An empty `--lm ""` would make every interpolated path read
        `data/lang_test__ctc` and the recipe would fail four stages from
        the cause.
        """
        text = WORKFLOW.read_text(encoding="utf-8")
        index = text.index('opts+=(--lm "${LM}")')
        assert 'if [ -n "${LM}" ]; then' in text[index - 200 : index]

    def test_every_recipe_invocation_in_the_decode_job_gets_it(self):
        """
        **The decode job ran `run.sh` twice and this is what I got
        wrong.** One invocation rebuilt stages 0 to 4 -- fetching the
        model and building `data/lang_test_<lm>_<topo>` -- and the other
        decoded from stage 6. Passing `--lm` to the second alone built
        the tgsmall graph and then looked for the tgmed one, and run
        47206266867 died on `data/lang_test_tgmed_ctc/words.txt`.

        That is the "built and never passed" shape this repository keeps
        recording, one level up: not a flag assembled and dropped, but a
        flag given to one of two callers. So the assertion is over
        **every** invocation rather than over the one I happened to
        edit, which is the only form that would have caught it.

        The job invokes the recipe **once** now -- `--skip_stages 5`
        takes the training out of one range -- so the defect this test
        was written for cannot recur. The assertion is kept in the form
        that would have caught it, over every invocation however many
        there are, because a second one coming back is exactly when it
        would be needed again.
        """
        workflow = self.workflow()
        jobs = workflow["jobs"]
        decode = next(
            job
            for name, job in jobs.items()
            if "decode" in name or "decode" in str(job.get("name", "")).lower()
        )
        # **The step, not the line.** This looked for `LM` or `opts` in
        # the `./run.sh` line itself, which was true while the flag was
        # interpolated there -- and stopped being true when `--lm`
        # became recipe-conditional and arrived through an array built
        # a few lines above. The property was intact and the match was
        # not, so the fix is to read the step. Renaming the array to
        # contain "opts" would have satisfied the old check by choosing
        # an identifier, which is this file's own stale-assertion shape.
        invocations = []
        for step in decode["steps"]:
            run = step.get("run", "")
            if any(
                "./run.sh" in line and not line.strip().startswith("#")
                for line in run.splitlines()
            ):
                invocations.append((step.get("name", "?"), run))
        assert invocations, "the decode job invokes the recipe nowhere"
        missing = [
            (name, "no language model reaches this invocation")
            for name, body in invocations
            if "LM" not in body and "lm_opt" not in body
        ]
        assert not missing, (
            "these recipe invocations in the decode job do not receive "
            f"the language model, so they would build or read the wrong "
            f"graph directory: {missing}"
        )

    def test_nothing_in_the_workflow_hardcodes_a_language_model(self):
        """
        **The third place one knob reached, and the second to be found
        by a run rather than a test.**

        Run 47206266867 died because `--lm` reached one of the job's two
        recipe invocations. Run 47210361340 then *decoded successfully*
        at 33.95% and still reported failure, because the graph gate and
        the capture read `data/lang_test_tgsmall_ctc` while the recipe
        had built `data/lang_test_tgmed_ctc`.

        So this asserts over the whole workflow rather than over the
        consumers I happened to think of: no `tgsmall` may appear
        outside a comment and outside the `${LM:-tgsmall}` fallback that
        supplies the default. A producer and a consumer disagreeing
        about a path is the shape, and listing the consumers would
        reproduce the mistake.
        """
        text = WORKFLOW.read_text(encoding="utf-8")
        offenders = []
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            # A *path*, not a mention: the dispatch input's own
            # description names the models in prose, and a detector that
            # flagged that would have to be weakened until it stopped
            # catching anything. These two spellings are how a path to a
            # graph directory or an ARPA is written.
            paths = ("lang_test_tgsmall", "lm_tgsmall")
            if not any(form in stripped for form in paths):
                continue
            if stripped.startswith("#"):
                continue
            # The fallback is how the default is supplied at all.
            if "${LM:-tgsmall}" in stripped:
                continue
            offenders.append(f"{number}: {stripped[:70]}")
        assert not offenders, (
            "these lines name a language model directly, so they would "
            "read or write the wrong path when --lm is given: " + "; ".join(offenders)
        )
