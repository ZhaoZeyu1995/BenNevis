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

    def test_decoding_is_skipped_when_no_checkpoint_arrived(self):
        decode = step_of("decode", "Decode and align")
        assert "steps.place.outputs.count" in str(decode["if"])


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

    def test_decoding_starts_at_stage_six(self):
        run = step_of("decode", "Decode and align")["run"]
        assert "--stage 6" in run

    def test_the_decode_job_rebuilds_the_inputs_first(self):
        """
        Cheaper than shipping them: stages 0 to 4 are about five minutes
        against hundreds of megabytes of features and a 334MB graph.
        """
        run = step_of("decode", "Rebuild the recipe's inputs")["run"]
        assert "--stop_stage 4" in run

    def test_the_rebuild_comes_before_the_decode(self):
        names = [s.get("name") for s in steps_of("decode")]
        assert names.index("Rebuild the recipe's inputs") < names.index(
            "Decode and align"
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

    SHARED = (
        "Work out the capture arguments",
        "Work out the image name",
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
