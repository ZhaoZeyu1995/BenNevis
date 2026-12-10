"""
The nightly is two jobs, and the properties that make that sound.

Tier 1: it reads the workflow and the recipes' `conf/fbank.conf`.

**Why it is split.** One job with a 350-minute ceiling covered data
preparation, training, decoding and alignment, and that ceiling was
reached or nearly reached four times: run 45202289714 cancelled with only
stage 10 outstanding, 45511013199 with 900 of 1,089 utterances decoded,
45715720923 with 600, and 46166589174 finished with 25 minutes to spare.
Two of those lost the decoder comparison the run existed to make, after
paying for the training that produced it. The cause is structural -- a
mini-librispeech epoch costs 20 to 36 minutes with no predictor, so
whether the decode fits depends on which machine GitHub hands out -- and
a longer ceiling cannot fix it, because a hosted runner stops at six
hours.

**What makes the split sound is `--dither=0`.** `decode` rebuilds stages
0 to 4 for itself rather than having the features and the 43-million-arc
graph shipped between jobs. That is only valid because the filterbank and
the CMVN statistics are deterministic, and with Kaldi's default dither of
1.0 they are not: the decode would normalise against different statistics
than training saw, silently. CLAUDE.md already calls that setting "a
precondition rather than a tuning choice" for the feature comparison; the
split is a second reason, and `test_every_recipe_disables_dither` is why
it cannot be turned on without this failing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def jobs():
    return workflow()["jobs"]


def step_of(job: str, name: str):
    for step in jobs()[job]["steps"]:
        if step.get("name") == name:
            return step
    raise AssertionError(f"job {job!r} has no step named {name!r}")


def steps_of(job: str):
    return jobs()[job]["steps"]


class TestTheTwoJobs:
    def test_there_are_exactly_two(self):
        assert sorted(jobs()) == ["decode", "train"]

    def test_decode_follows_train(self):
        assert jobs()["decode"]["needs"] == "train"

    def test_decode_runs_even_when_training_failed(self):
        """
        The point of the split rather than a detail. The three comparison
        gates need only stages 0 to 4, and CLAUDE.md records each as
        `always()` "because the graphs are built in stage 4 and a run
        that died in training still has graphs worth comparing" -- which
        was only half true while they lived in the job that trains, since
        a job cancelled at its ceiling never reached them.
        """
        assert str(jobs()["decode"]["if"]).strip() == "always()"

    @pytest.mark.parametrize("job", ("train", "decode"))
    def test_each_job_states_a_timeout_under_the_platform_ceiling(self, job):
        timeout = jobs()[job]["timeout-minutes"]
        assert isinstance(timeout, int)
        assert timeout < 360, (
            f"{job} asks for {timeout} minutes and a hosted runner stops at "
            f"360, so the ceiling would never be the thing that fired"
        )

    def test_the_decode_job_is_short(self):
        """
        Stages 0 to 4 are about five minutes, 6 to 9 about eight, and
        stage 10 twenty-one at --nj 8. A decode job sized like the old
        single job would give back the isolation the split buys.
        """
        assert jobs()["decode"]["timeout-minutes"] <= 180


class TestTheHandover:
    """
    One small artefact crosses the boundary, because
    `exp/<model>-<topo>/checkpoints/best.pt` is the only thing stages 6
    onward read from training.
    """

    def test_the_artefact_names_match(self):
        upload = step_of("train", "Upload the checkpoints")
        download = step_of("decode", "Download the checkpoints")
        assert upload["with"]["name"] == download["with"]["name"], (
            "the decode job downloads an artefact the train job does not "
            "upload, so it would silently find no checkpoint"
        )

    def test_the_symlink_is_resolved(self):
        """
        `best.pt` is a symlink where the platform allows one -- CLAUDE.md
        records that it is "a symlink where possible and a copy where
        not" -- so it is uploaded as a plain file. A link would arrive
        dangling and stage 6 would fail on a path that looks right.
        """
        run = step_of("train", "Stage the checkpoints")["run"]
        assert "cp -L" in run, "the checkpoint is copied without -L"

    def test_it_is_placed_where_stage_six_reads_it(self):
        """
        The recipe reads `exp/${model}-${topo}/checkpoints/best.pt`, so
        the decode job must reconstruct that path exactly.
        """
        run = step_of("decode", "Place the checkpoints")["run"]
        assert "exp/${name}/checkpoints" in run
        assert "best.pt" in run

    def test_both_sides_report_how_many_they_handled(self):
        """
        "training produced nothing" and "the glob did not match" look
        identical otherwise -- the same reason the score collector
        reports its own count and the capture says what it stored.
        """
        for job, name in (
            ("train", "Stage the checkpoints"),
            ("decode", "Place the checkpoints"),
        ):
            assert "echo" in step_of(job, name)["run"]

    def test_a_missing_checkpoint_does_not_fail_the_decode_job(self):
        """
        Without this the gates would be lost exactly when training died,
        which is the case the `always()` above exists for.
        """
        download = step_of("decode", "Download the checkpoints")
        assert download.get("continue-on-error") is True

    def test_the_range_depends_on_whether_a_checkpoint_arrived(self):
        """
        With one invocation doing both halves, "no checkpoint" is a
        narrower range rather than a skipped step: the preparation must
        still run, because the comparison gates read what stage 4
        builds and are the whole reason this job is `always()`.
        """
        decode = step_of("decode", "Prepare, decode and align")
        run = decode["run"]
        assert "steps.place.outputs.count" in str(decode.get("env", {})), (
            "the invocation cannot tell whether a checkpoint arrived, so "
            "it either decodes nothing or decodes without one"
        )
        assert "--stop_stage 4" in run, (
            "a run with no checkpoint no longer stops after the "
            "preparation, so it would decode with no model"
        )


class TestTheStageBoundary:
    def test_training_stops_after_stage_five(self):
        run = step_of("train", "Run the recipe")["run"]
        assert '--stop_stage "${STOP_STAGE:-5}"' in run, (
            "the training job does not stop at stage 5, so it would decode "
            "as well and the split would buy nothing"
        )

    def test_a_dispatch_can_still_stop_earlier(self):
        """
        `${STOP_STAGE:-5}` and not a literal 5, because
        `--stop_stage 4` dispatches are how the graph gate is exercised
        without paying for training.
        """
        assert "STOP_STAGE:-5" in step_of("train", "Run the recipe")["run"]

    def test_a_dispatch_past_training_does_not_invert_the_range(self):
        """
        `--stage 6 --stop_stage 5` is refused by run.sh, correctly -- an
        inverted range that exited 0 having done nothing would be
        indistinguishable from success in CI. So the job must not ask.
        """
        run = step_of("train", "Run the recipe")["run"]
        assert '"${STAGE}" -gt 5' in run

    def test_the_decode_job_takes_the_training_out_of_the_range(self):
        """
        It rebuilds stages 0 to 4 for itself -- cheaper than shipping
        them, about five minutes against hundreds of megabytes of
        features and a 334MB graph -- and then decodes from stage 6.

        **In one invocation, which is the point.** It was two,
        `--stop_stage 4` and then `--stage 6`, because the range cannot
        express "all but the training"; every flag therefore had to
        reach both, and three did not. `--skip_stages 5` takes the
        middle out of one range instead.
        """
        run = step_of("decode", "Prepare, decode and align")["run"]
        assert "--skip_stages 5" in run
        assert "--stage 6" not in run, (
            "the decode job is back to starting at stage 6, which means "
            "a second invocation prepared the inputs"
        )

    def test_the_decode_job_invokes_the_recipe_exactly_once(self):
        """
        The structural guard that retires a whole defect class. A flag
        cannot reach one invocation and not another when there is one;
        `--lm`, `--kaldi_decode` and `--topos` each did, and each died
        on a directory the other call was meant to have built.

        The no-OpenFST proof runs the recipe through
        `.github/no-openfst-run.sh`, which is mutually exclusive with
        this step and itself invokes `run.sh` once.
        """
        invocations = [
            step.get("name")
            for step in steps_of("decode")
            if "./run.sh" in str(step.get("run") or "")
        ]
        assert invocations == ["Prepare, decode and align"], invocations

    def test_the_stage_it_skips_is_the_training_stage(self):
        """
        `--skip_stages 5` is a stage *number*, so it is only the
        training while 5 is what the recipes number training. Both
        announce their stages, which is what makes this checkable: a
        renumbering that moved training would otherwise leave the
        nightly skipping a preparation stage and training for hours.
        """
        run = step_of("decode", "Prepare, decode and align")["run"]
        skipped = re.search(r"--skip_stages (\d+)", run)
        assert skipped, run
        number = skipped.group(1)
        for recipe in ("yesno", "mini_librispeech"):
            text = (REPO_ROOT / "egs" / recipe / "asr" / "run.sh").read_text(
                encoding="utf-8"
            )
            label = re.search(rf'echo "\$0: stage {number}: ([^"]+)"', text)
            assert label, f"{recipe} has no stage {number}"
            assert "train" in label.group(1), (
                f"{recipe}'s stage {number} is {label.group(1)!r}, not the "
                "training, so the nightly skips the wrong stage"
            )


class TestTheSplitIsSound:
    """
    The property the whole arrangement rests on.
    """

    @pytest.mark.parametrize("recipe", ("yesno", "mini_librispeech"))
    def test_every_recipe_disables_dither(self, recipe):
        """
        `decode` recomputes the features training used, so they have to be
        deterministic. Kaldi's default dither of 1.0 adds random noise to
        the waveform; measured on yesno, two draws differ by 0.045 mean
        and 2.59 max in the log-mel domain. With dither on, the decode
        would normalise against different statistics than training saw --
        quietly, and with no symptom but a worse WER.
        """
        conf = REPO_ROOT / "egs" / recipe / "asr" / "conf" / "fbank.conf"
        assert conf.is_file(), f"no {conf}"
        text = conf.read_text()
        assert "--dither=0" in text, (
            f"{conf} does not set --dither=0, so the features are not "
            f"reproducible and the nightly's two jobs would not agree on "
            f"them. See tests/recipes/test_nightly_split.py."
        )


class TestThePreambleDoesNotDrift:
    """
    The two jobs share a preamble by duplication, which is the cost of
    not introducing a composite action. `test_nightly_cache.py` already
    pins the cache steps; this pins the rest, because a drifted copy
    would have one job pulling a different image from the other and the
    comparison would be against the wrong Kaldi.
    """

    #: `Work out the image name` is deliberately absent: it is the one
    #: step that must differ, because `decode` takes the digest `train`
    #: resolved rather than resolving the tag again. The coupling that
    #: replaces the identity check is pinned by
    #: `TestTheTwoJobsRunUnderOneImage`.
    SHARED = (
        "Work out the capture arguments",
        "Log in to the registry",
        "Make the artefact directory",
        "Record what the runner is",
        "Pull the Kaldi image",
        "Restore the yesno corpus",
        "Restore the mini-librispeech corpus and language models",
    )

    @pytest.mark.parametrize("name", SHARED)
    def test_both_jobs_have_it(self, name):
        for job in ("train", "decode"):
            step_of(job, name)

    @pytest.mark.parametrize("name", SHARED)
    def test_the_two_copies_are_identical(self, name):
        assert step_of("train", name) == step_of("decode", name), (
            f"the {name!r} step differs between the two jobs; a drifted "
            f"preamble is how one job comes to use a different image or a "
            f"differently keyed cache from the other"
        )

    def test_the_shared_steps_come_first_in_both(self):
        """
        Order matters: the image has to be pulled before anything runs in
        it, and the corpus restored before the recipe looks for it.
        """
        for job in ("train", "decode"):
            names = [s.get("name") for s in steps_of(job)]
            positions = [names.index(name) for name in self.SHARED]
            assert positions == sorted(positions), f"{job} reorders the preamble"


class TestTheTwoJobsRunUnderOneImage:
    """
    **A six-hour run must not straddle an image rebuild, and one did.**
    Both jobs used to resolve `ghcr.io/<owner>/bennevis-kaldi:latest`
    in their own `Work out the image name` step, so run 46313131471
    trained its checkpoint under torch 2.15.0 and decoded it under
    2.11.0 -- the torch pin's rebuild having landed between the two
    halves -- and its WER ledger reading is a straddle rather than a
    reading of either configuration.

    The base image is pinned by digest precisely because an image that
    moved underneath the ledger would turn it into noise, and two jobs
    resolving *our own* image independently reintroduced exactly that
    one level up. So `train` publishes the digest it pulled and
    `decode` consumes it, and these tests pin both ends plus the one
    thing that makes the fix fail loudly rather than silently.
    """

    def test_train_publishes_the_digest_it_pulled(self):
        train = jobs()["train"]
        outputs = train.get("outputs") or {}
        assert "image" in outputs, (
            "the train job declares no `image` output, so decode has "
            "nothing to pin itself to and resolves the tag again"
        )
        step = step_of("train", "Pull the Kaldi image")
        assert step.get("id") == "pull", (
            "the pull step has no `id`, so its digest cannot be "
            "referenced as a job output"
        )
        assert "steps.pull.outputs.digest" in outputs["image"], (
            f"the train job's image output is {outputs['image']!r}, "
            f"which does not come from the pull step's digest"
        )
        assert 'echo "digest=${digest}" >> "$GITHUB_OUTPUT"' in step["run"], (
            "the pull step does not write its digest to $GITHUB_OUTPUT, "
            "so the job output would be empty"
        )

    def test_decode_waits_for_train_and_reads_its_digest(self):
        decode = jobs()["decode"]
        assert decode.get("needs") == "train", (
            "decode must depend on train, or `needs.train.outputs` is "
            "not available to it"
        )
        step = step_of("decode", "Work out the image name")
        env = step.get("env") or {}
        assert any(
            "needs.train.outputs.image" in str(value) for value in env.values()
        ), (
            f"decode's image step reads {env!r}, which does not include "
            f"the digest train resolved"
        )
        assert (
            "TRAINED_UNDER" in step["run"]
        ), "decode's image step does not use the digest it was given"

    def test_decode_does_not_resolve_the_tag_unconditionally(self):
        """
        The fallback is reachable -- `decode` is `always()`, so it runs
        when `train` was lost before it pulled anything -- so the tag
        must still appear. What must not appear is a tag resolved
        *regardless* of what train published, which is the defect.
        """
        run = step_of("decode", "Work out the image name")["run"]
        assert "bennevis-kaldi:latest" in run, (
            "decode has no fallback at all, so a lost train job would "
            "leave it with no image rather than an unpinned one"
        )
        assert "if [ -n " in run, (
            "decode resolves bennevis-kaldi:latest unconditionally, "
            "which is the straddle run 46313131471 produced"
        )
        assert "::warning::" in run, (
            "decode's fallback is silent; a straddle nobody is told "
            "about is the whole defect, so the fallback must warn"
        )

    def test_the_pull_step_is_still_one_copy(self):
        """
        Only the resolution differs between the jobs. The pull itself
        must not, because a drifted pull is how the two come to record
        different digests in the capture manifest.
        """
        assert step_of("train", "Pull the Kaldi image") == step_of(
            "decode", "Pull the Kaldi image"
        ), "the pull step has drifted between the two jobs"
