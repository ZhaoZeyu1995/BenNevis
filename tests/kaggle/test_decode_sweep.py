"""
Tests for the Kaggle kernel's decode sweep.

The sweep exists to answer one question with real acoustics: the decoder
was profiled at **1.02 seconds an utterance** at beam 32 and
`max_active` 5000, while run 46166589174 spent 1,216 seconds on 1,089
utterances at `--nj 8` on four cores -- which is what a *single* process
would have taken, so eight shards bought nothing. Either the profile's
calibrated synthetic acoustics were optimistic, or eight processes doing
random access over a 934MiB graph contend. Timing the same utterances at
several `--nj` separates the two.

What is testable here without Kaggle, a GPU or a corpus is the part that
would make the measurement wrong rather than absent: the subset must hold
the *same* utterances for every shard count and its references must match
it, and the timings must come out of the decoder's own log rather than
from a wall clock that includes a 60-second graph build. Both are pure
functions over text, so both are tier 1.

`run_in_background` has no counterpart here: a kernel that fails on
Kaggle costs an hour of GPU time, so its helpers are worth running
locally first. These are what "locally first" means.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "tools" / "kaggle" / "train.py"


@pytest.fixture(scope="module")
def kernel():
    """
    The kernel script, imported as a module.

    It is not a package and never will be -- Kaggle pushes exactly one
    file per kernel -- so it is loaded by path rather than imported.
    """
    spec = importlib.util.spec_from_file_location("kaggle_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTheCommittedCopyDecodesNothing:
    """
    The sweep is substituted in at push time, like the username.

    A committed `PREDICT = True` would make every training kernel decode
    as well, which is an hour of someone's GPU quota spent on a
    measurement they did not ask for.
    """

    def test_the_sweep_is_off(self, kernel):
        assert kernel.PREDICT is False
        assert tuple(kernel.SWEEP_NJ) == ()

    def test_the_subset_is_small_enough_to_sweep(self, kernel):
        """
        The whole of `dev_clean_2` at one shard is over an hour at the
        rate the run measured, and the sweep runs several points.
        """
        assert 0 < kernel.SWEEP_UTTERANCES <= 256


class TestItTimesTheSearchRatherThanTheJob:
    """
    The graph build is some 60 seconds and is the same for every `--nj`,
    so a wall-clock figure would flatten the very ratio being measured.
    """

    def test_it_reads_both_intervals_from_the_log(self, kernel):
        lines = [
            "2026-11-28 21:51:55,667 INFO building L_disambig from x",
            "2026-11-28 21:52:51,423 INFO prepared for token passing: 1 states",
            "2026-11-28 22:13:07,249 INFO decoded 1089 utterances",
        ]
        timings = kernel.intervals(lines)
        assert abs(timings["build"] - 55.756) < 0.01
        assert abs(timings["search"] - 1215.826) < 0.01

    def test_an_unfinished_run_reports_no_search(self, kernel):
        """
        A key that is absent rather than zero: a decode that was killed
        must not read as having taken no time.
        """
        lines = [
            "2026-11-28 21:51:55,667 INFO building L_disambig from x",
            "2026-11-28 21:52:51,423 INFO prepared for token passing: 1 states",
        ]
        timings = kernel.intervals(lines)
        assert "build" in timings
        assert "search" not in timings

    def test_unstamped_noise_is_ignored(self, kernel):
        """
        torch and the dataloader both warn on stderr, which is merged
        into this stream.
        """
        assert kernel.log_time("UserWarning: pin_memory is set") is None
        assert kernel.log_time("") is None
        assert kernel.log_time("2026-11-28 21:51:55,667 INFO x") is not None

    def test_the_first_occurrence_is_what_counts(self, kernel):
        """
        Timing over the last marker would silently measure a different
        interval from the one the labels claim.
        """
        lines = [
            "2026-11-28 10:00:00,000 INFO building L_disambig from x",
            "2026-11-28 10:00:10,000 INFO prepared for token passing: 1",
            "2026-11-28 10:00:20,000 INFO prepared for token passing: 1",
            "2026-11-28 10:00:30,000 INFO decoded 8 utterances",
        ]
        assert kernel.intervals(lines)["build"] == 10.0


class TestTheSubsetIsTheSameQuestionEveryTime:
    """
    A sweep that put different utterances to different shard counts would
    measure the corpus. These are the two ways that happens.
    """

    @staticmethod
    def write(directory: Path, count: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "output.scp", "w", encoding="utf-8") as handle:
            for index in range(count):
                handle.write(f"utt{index} /archive/feats.ark:{index * 100}\n")
        with open(directory / "ref.wrd.trn", "w", encoding="utf-8") as handle:
            # Reversed, because `ref.wrd.trn` is not in `output.scp`'s
            # order -- the real one is not, and a filter that assumed it
            # was would pass on a sorted fixture.
            for index in reversed(range(count)):
                handle.write(f"YES NO YES (utt{index})\n")

    def test_it_keeps_the_scp_prefix_and_matching_references(self, kernel, tmp_path):
        self.write(tmp_path / "pred", 20)
        subset = tmp_path / "sweep"
        kept = kernel.subset_predictions(str(tmp_path / "pred"), str(subset), 5)
        assert kept == 5
        entries = (subset / "output.scp").read_text().splitlines()
        assert [line.split()[0] for line in entries] == [f"utt{i}" for i in range(5)]
        references = (subset / "ref.wrd.trn").read_text().splitlines()
        assert len(references) == 5, references
        assert {line.rsplit("(", 1)[-1][:-1] for line in references} == {
            f"utt{i}" for i in range(5)
        }

    def test_it_does_not_copy_the_archive(self, kernel, tmp_path):
        """
        `output.scp` refers to the archive by path, and the archive is
        gigabytes.
        """
        self.write(tmp_path / "pred", 4)
        subset = tmp_path / "sweep"
        kernel.subset_predictions(str(tmp_path / "pred"), str(subset), 2)
        assert sorted(path.name for path in subset.iterdir()) == [
            "output.scp",
            "ref.wrd.trn",
        ]

    def test_asking_for_more_than_there_is_takes_what_there_is(self, kernel, tmp_path):
        """
        yesno's test set is 29 utterances and `SWEEP_UTTERANCES` is 64,
        so this is reachable rather than defensive.
        """
        self.write(tmp_path / "pred", 3)
        subset = tmp_path / "sweep"
        assert kernel.subset_predictions(str(tmp_path / "pred"), str(subset), 64) == 3
        assert len((subset / "ref.wrd.trn").read_text().splitlines()) == 3
