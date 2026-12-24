"""
The decode-only lane: decoding a saved checkpoint instead of training one.

**Why it exists.** Every decoding measurement this project has made had
to be bought with a training run first, and four of those runs were
cancelled at the ceiling *after* paying for the training -- run
45202289714 with only stage 10 outstanding, 45511013199 with 900 of 1,089
utterances decoded, 45715720923 with 600, and 46547870718 after four
epochs at 75.7 minutes each. A mini-librispeech epoch costs 20 to 76
minutes and the spread is the runner's, so whether the decode fits
afterwards is decided by which machine GitHub hands out.

With `checkpoint_url` set the `train` job is skipped outright and
`decode` fetches a `best.pt` from a URL -- a release asset being the
intended source. The run then costs the rebuild plus the decode, about
twenty minutes, and the model does not move between runs, which is what
makes two decoder measurements comparable by construction rather than by
argument.

**What these tests pin** is not that the lane works -- a dispatch says
that -- but the four ways it could silently decode the wrong thing, or
report success having decoded nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def triggers():
    """
    YAML 1.1 reads a bare `on` as the boolean true, so a workflow's
    triggers live under `True`.
    """
    parsed = workflow()
    return parsed[True] if True in parsed else parsed["on"]


def inputs():
    return triggers()["workflow_dispatch"]["inputs"]


def recipe_default_model(recipe):
    """
    The encoder a recipe trains unless told otherwise, read off its own
    `run.sh`.

    Derived rather than restated because the workflow carries a
    `${MODEL:-...}` fallback per recipe and the two recipes now disagree
    -- yesno trains `rnnp` and mini-librispeech `conformer`. A literal in
    a test is a third copy of a value that already lives in two places.
    """
    import re

    text = (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")
    match = re.search(r"^model=(\S+)$", text, re.M)
    assert match, f"{recipe}/run.sh has no model default"
    return match.group(1)


def job(name):
    return workflow()["jobs"][name]


def step(job_name, fragment):
    for candidate in job(job_name)["steps"]:
        if fragment in (candidate.get("name") or ""):
            return candidate
    raise AssertionError(f"no step of {job_name} whose name contains {fragment!r}")


class TestTheInputsExist:
    def test_both_inputs_are_declared(self):
        assert "checkpoint_url" in inputs()
        assert "checkpoint_exp" in inputs()

    def test_the_url_defaults_to_empty_so_the_nightly_is_unchanged(self):
        """
        The scheduled run passes no inputs, so an input that defaulted to
        a URL would turn every nightly into a decode-only run and stop
        training altogether.
        """
        assert inputs()["checkpoint_url"]["default"] == ""
        assert not inputs()["checkpoint_url"].get("required")

    def test_the_experiment_name_is_stated_rather_than_derived(self):
        """
        `exp/<name>/checkpoints/best.pt` is where stage 6 looks, and a
        checkpoint placed under the wrong name decodes against another
        topology's graph -- **wrong rather than broken**, the shape this
        repository keeps recording. So it is an input with a default
        rather than something assembled from `topos`, which may be blank
        and then means every topology.
        """
        # **The model half is derived, because it has already drifted
        # once.** This asserted the literal `rnnp-ctc`, and when the
        # recipe's default encoder became `conformer` the input went on
        # defaulting to a directory the recipe no longer writes -- so a
        # decode-only dispatch would place a checkpoint at
        # `exp/rnnp-ctc` while stage 6 looked in `exp/conformer-ctc`.
        # The topology half stays a literal: `ctc` is the only topology
        # this ledger covers, and deriving it from `topos` is what the
        # docstring above explains must not be done.
        default = inputs()["checkpoint_exp"]["default"]
        model = recipe_default_model("egs/mini_librispeech/asr")
        assert default == f"{model}-ctc", (
            f"checkpoint_exp defaults to {default!r} while the recipe "
            f"trains {model!r}"
        )


class TestTrainIsSkippedRatherThanShortCircuited:
    """
    **Skipped at the job, not inside a step.** An early `exit 0` in `Run
    the recipe` would still pay for the image pull and the corpus
    download, which on mini-librispeech is 458MiB and has been measured
    at 68 KB/s from openslr -- so a decode-only run would cost most of an
    hour before decoding anything.
    """

    def test_the_train_job_is_conditioned_on_the_url_being_absent(self):
        condition = job("train").get("if")
        assert condition, "the train job has no `if`, so it runs even for a decode"
        assert "checkpoint_url" in condition
        assert "''" in condition or '""' in condition

    def test_decode_still_runs_when_train_is_skipped(self):
        """
        `needs: train` with `if: always()` is what makes a skipped
        training job leave the decode running. Without `always()` a
        skipped dependency skips the dependent, and the lane would do
        nothing at all while reporting success.
        """
        assert job("decode")["needs"] == "train"
        assert "always()" in job("decode")["if"]


class TestTheTwoCheckpointSourcesAreExclusive:
    """
    One checkpoint, from one place. Both steps writing into
    `artefacts/checkpoints` would let an artefact overwrite the saved
    checkpoint, or the reverse, and the WER would be of a model nobody
    chose.
    """

    def test_the_saved_checkpoint_is_fetched_only_when_asked_for(self):
        assert step("decode", "Download the saved checkpoint")["if"] == (
            "github.event.inputs.checkpoint_url != ''"
        )

    def test_the_artefact_is_downloaded_only_when_no_url_was_given(self):
        assert step("decode", "Download the checkpoints")["if"] == (
            "github.event.inputs.checkpoint_url == ''"
        )

    def test_they_write_the_layout_the_placement_step_reads(self):
        """
        `Place the checkpoints` globs `artefacts/checkpoints/*/best.pt`
        and takes the exp name from the directory. The saved checkpoint
        therefore has to land in that shape, or the placement step finds
        nothing, reports `placed 0 checkpoint(s)`, and stages 6 to 10
        skip -- a decode-only run that decodes nothing and succeeds.
        """
        saved = step("decode", "Download the saved checkpoint")["run"]
        assert "artefacts/checkpoints/${EXP}" in saved
        assert "best.pt" in saved
        placement = step("decode", "Place the checkpoints")["run"]
        assert "artefacts/checkpoints/*/best.pt" in placement


class TestADownloadThatIsNotACheckpointFails:
    """
    **Three guards, because each catches what the others cannot.** The
    failure being defended against is not a dead URL but a live one
    serving the wrong thing: without `--fail`, curl writes a 404 page to
    `best.pt` and exits 0, the placement step copies it, and torch fails
    several minutes later inside stage 6 with an unpickling error that
    names nothing.

    All three were exercised against real servers while this was written:
    a 404 on github.com exits 56, a 200 serving 16 bytes trips the size
    guard, and a 200 serving 2MB of non-zip trips the zip check.
    """

    @pytest.fixture
    def script(self):
        return step("decode", "Download the saved checkpoint")["run"]

    def test_curl_refuses_an_http_error(self, script):
        assert "--fail" in script, (
            "curl without --fail writes the error page to best.pt and "
            "exits 0, so a dead URL becomes an unpickling error in stage 6"
        )

    def test_it_follows_redirects(self, script):
        """
        A release asset is served as a redirect to a storage host, so
        without this the download is a few hundred bytes of nothing --
        which the size guard would then catch, one step too late to be
        readable.
        """
        assert "--location" in script or " -L" in script

    def test_a_small_body_is_refused(self, script):
        assert "-lt 1000000" in script
        assert "::error::" in script

    def test_the_file_is_checked_for_being_a_torch_checkpoint(self, script):
        """
        `is_zipfile`, because a torch checkpoint is a zip archive and this
        job has no torch outside the container. It is the cheapest check
        that separates a checkpoint from anything else a web server might
        serve at the right size.
        """
        assert "zipfile" in script and "is_zipfile" in script

    def test_the_step_cannot_pass_by_ignoring_a_failure(self, script):
        assert "set -euo pipefail" in script
        assert "|| true" not in script
        assert (
            step("decode", "Download the saved checkpoint").get("continue-on-error")
            is not True
        ), (
            "the saved-checkpoint download is the whole point of a "
            "decode-only run; allowing it to fail would decode nothing "
            "and report success"
        )


class TestADecodeOnlyRunGetsItsOwnLane:
    """
    **The first dispatch of this lane never started, and that is what
    this pins.** One concurrency group for the whole workflow serialises
    every dispatch behind whatever is already running, and a training run
    holds it for hours -- so run 46765622704 sat `pending` with no jobs at
    all behind a yesno nightly, which is exactly the wait the lane exists
    to remove.

    A regression here fails nothing: the run still succeeds, it just
    waits, which looks identical to a busy runner pool.
    """

    def test_the_group_distinguishes_the_two_kinds_of_run(self):
        group = workflow()["concurrency"]["group"]
        assert "checkpoint_url" in group, (
            "the concurrency group does not mention checkpoint_url, so a "
            "decode-only dispatch queues behind a training run that may "
            "hold the lane for hours"
        )

    def test_the_expression_is_one_line(self):
        """
        A folded YAML scalar keeps the newline when its continuation is
        *more* indented, and an expression with a newline in it is not an
        expression GitHub will evaluate. Worth a test because the failure
        is a workflow that does not parse, found only on push.
        """
        assert "\n" not in workflow()["concurrency"]["group"]

    def test_neither_lane_cancels_a_run_in_progress(self):
        """
        A decode twenty minutes in has already paid for the corpus and
        the graphs, and a run cancelled to make way for another is this
        project's most expensive failure mode -- four mini-librispeech
        runs have been lost at their ceiling with the measurement still
        ahead of them.
        """
        assert workflow()["concurrency"]["cancel-in-progress"] is False


class TestTheModelIsDispatchable:
    """
    **The conformer scores 31.77% against the rnnp's 35.22% and CI could
    not decode it.** The recipe took `--model` from the beginning and the
    nightly never passed it, so every CI reading was of `rnnp` whatever
    the checkpoint held -- and a decode-only dispatch of a conformer's
    `best.pt` would have built an rnnp and failed on the state dict.

    Two of the three assertions here are about *following*, not about
    the flag existing, because that is where this family of defect lives:
    the Kaggle kernel had `rnnp` as a literal in eleven paths while the
    recipe took `--model`, so training another encoder trained the right
    model and then predicted, decoded and scored the **previous** run's
    checkpoint -- a WER that looks like a result and belongs to another
    model. The capture is the same hazard: `capture.py --model` names the
    experiment directory it records, so a capture left at `rnnp` would
    record one model's transcriptions beside another's features.
    """

    def test_it_is_declared_and_defaults_to_the_recipes_own(self):
        assert "model" in inputs()
        # Blank, so the scheduled run is unchanged and the recipe's own
        # default decides -- the same rule `checkpoint_url` follows.
        assert inputs()["model"]["default"] == ""
        assert not inputs()["model"].get("required")

    def test_both_jobs_forward_it_to_the_recipe(self):
        for job_name, fragment in (
            ("train", "Run the recipe"),
            ("decode", "Prepare, decode and align"),
        ):
            found = step(job_name, fragment)
            # Declared at the workflow level, beside LM, because the
            # capture arguments interpolate it where a step-level copy
            # would not be in scope -- see the expansion test below.
            assert (
                "MODEL" in workflow()["env"]
            ), "the model input is not in scope for any step"
            assert (
                'opts+=(--model "${MODEL}")' in found["run"]
            ), f"{job_name} takes the input and never passes it on"
            # Only when set, so a blank input leaves the recipe's default
            # alone rather than passing `--model ""`.
            assert 'if [ -n "${MODEL}" ]; then' in found["run"], job_name

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    @pytest.mark.parametrize(
        "env, model, grammar",
        (
            # `None` means "whatever the recipe defaults to", read off
            # `run.sh` rather than written here: the first version of
            # this test put `rnnp` in these rows, and when the default
            # became `conformer` it went on passing against a workflow
            # fallback that was now wrong. A test that restates a value
            # living elsewhere is a second copy of it.
            ({}, None, "tgmed"),
            ({"MODEL": "rnnp"}, "rnnp", "tgmed"),
            ({"LM": "tgsmall"}, None, "tgsmall"),
            ({"MODEL": "rnnp", "LM": "tgsmall"}, "rnnp", "tgsmall"),
        ),
    )
    def test_the_capture_arguments_are_expanded_not_quoted(
        self, tmp_path, env, model, grammar
    ):
        """
        **It runs the step, because reading it is what let the defect
        through.**

        The first version of this test asserted the *string*
        `--model ${MODEL:-rnnp}` was present -- satisfied whether or not
        anything ever expands it. Nothing did: the arguments were built
        in **single** quotes, so `$GITHUB_ENV` received those characters
        literally, and a shell does not expand the contents of a
        variable -- so `capture.py` was handed
        `data/lang_test_${LM:-tgmed}_` as a path. It found no graphs,
        printed `capture: no prepared graphs found`, and exited 0. Run
        47186493386 recorded **26** exact artefacts; every run from #168
        onward recorded **18**, the eight missing being the graph
        digests.

        That is this project's own rule arriving in a test I had just
        written: *reading a value out of a script is not evidence that
        the script passes it*, which `--position-dependent-phones`
        taught one stage down and `--compress` taught in the feature
        gate. So the `case` block is executed with the environment a
        dispatch would give it, and the **value** is asserted.
        """
        for job_name in ("train", "decode"):
            found = step(job_name, "Work out the capture arguments")
            script = tmp_path / f"{job_name}.sh"
            github_env = tmp_path / f"{job_name}.env"
            script.write_text(found["run"], encoding="utf-8")
            result = subprocess.run(
                ["bash", str(script)],
                capture_output=True,
                text=True,
                env={
                    "PATH": os.environ["PATH"],
                    "RECIPE": "egs/mini_librispeech/asr",
                    "GITHUB_ENV": str(github_env),
                    **env,
                },
            )
            assert result.returncode == 0, result.stderr
            written = github_env.read_text(encoding="utf-8")
            assert (
                "${" not in written
            ), f"{job_name} wrote an unexpanded argument: {written!r}"
            expected = model or recipe_default_model("egs/mini_librispeech/asr")
            assert f"--model {expected} " in written, written
            assert f"data/lang_test_{grammar}_" in written, written


class TestEachRecipesFallbackIsItsOwnDefault:
    """
    **The copies of the default encoder, counted and coupled — because
    flipping it found five and the suite found none.**

    Changing `egs/mini_librispeech/asr/run.sh` from `model=rnnp` to
    `model=conformer` broke nothing and passed 1,775 tier 1 tests, while
    leaving the nightly's two capture fallbacks at `rnnp`, the
    `checkpoint_exp` input defaulting to `rnnp-ctc`, the scores summary
    extracting a topology with `s|.*/exp/rnnp-([^/]*)/.*|\\1|`, and this
    file's own expansion test asserting `rnnp` as the expected value.
    Every one of those is the same defect CLAUDE.md records four times
    over: **a test that restates a value living elsewhere is a second
    copy of it.**

    The fallback cannot be one literal, which is what makes a coupling
    test the right answer rather than a shared constant: yesno trains
    `rnnp` and mini-librispeech now trains `conformer`, so the `case`
    block legitimately carries a different default per recipe. What must
    hold is that each branch's default is *that recipe's* own.
    """

    #: Each recipe the capture arguments branch on, and where its own
    #: default lives. Discovered from the workflow rather than listed, so
    #: a third recipe cannot be added without being checked.
    @staticmethod
    def branches():
        import re

        found = {}
        for job_name in ("train", "decode"):
            body = step(job_name, "Work out the capture arguments")["run"]
            for corpus, fallback in re.findall(
                # `[\w-]` rather than `\w` for the model: a model name
                # may hold a hyphen, and `conformer-large` is the first
                # that does. With `\w+` the pattern matched neither
                # mini-librispeech branch, which made the coupling below
                # vacuous for that recipe -- and it failed loudly here
                # only because this test counts what it found.
                r"--corpus (\w+) --model \$\{MODEL:-([\w-]+)\}",
                body,
            ):
                found.setdefault((job_name, corpus), fallback)
        return found

    def test_the_branches_are_found(self):
        found = self.branches()
        assert found, "no capture branch names a model fallback"
        # Two jobs times two corpora; a regex that matched less would
        # make the test below vacuous.
        assert len(found) == 4, sorted(found)

    def test_each_fallback_is_that_recipes_own_default(self):
        corpora = {
            "yesno": "egs/yesno/asr",
            "mini_librispeech": "egs/mini_librispeech/asr",
        }
        for (job_name, corpus), fallback in sorted(self.branches().items()):
            recipe = corpora.get(corpus)
            assert recipe, f"unknown corpus {corpus} in {job_name}"
            expected = recipe_default_model(recipe)
            assert fallback == expected, (
                f"{job_name}'s {corpus} capture falls back to {fallback!r} "
                f"while {recipe}/run.sh trains {expected!r} -- the capture "
                "would record one model's output under another's manifest"
            )

    def test_the_summary_does_not_assume_an_encoder(self):
        """
        The scores table extracts the topology from
        `exp/<model>-<topo>/dec_*`, and the pattern was written when
        `rnnp` was the only encoder. Against `exp/conformer-ctc/...` it
        matched nothing and left `topo` as the whole path -- a summary
        that is wrong rather than absent, which is this project's least
        favourite kind of failure.
        """
        for job_name in ("train", "decode"):
            for candidate in job(job_name)["steps"]:
                body = candidate.get("run") or ""
                if "topology | decoder | WER" not in body:
                    continue
                assert (
                    "exp/rnnp-" not in body
                ), f"{job_name}'s scores summary assumes the rnnp encoder"
                assert "exp/[^/]+-" in body, (
                    f"{job_name}'s scores summary does not extract a topology "
                    "for any encoder"
                )
