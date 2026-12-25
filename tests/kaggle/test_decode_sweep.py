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

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "tools" / "kaggle" / "train.py"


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
    measure the corpus. These are the ways that happens -- and the first
    of them **did** happen, which is why the fixture below looks the way
    it does.

    `ref.wrd.trn` is keyed by `<speaker>-<utterance>` and `output.scp` by
    `<utterance>`, and on LibriSpeech the speaker is a prefix of the
    utterance, so a real reference id reads
    `lbi-1272-135031-lbi-1272-135031-0002`. The first version of these
    tests wrote the **same** id into both files, so comparing them
    directly passed here and kept nought of 1,089 references on Kaggle,
    forty minutes of training later. A fixture that omits the shape of an
    input makes the code path untestable while the suite stays green --
    the same defect as the synthetic recipe with no `wav.scp` and the one
    with no `spk2gender`, and the third time it has cost a run.
    """

    @staticmethod
    def write(directory: Path, count: int, data: Path) -> None:
        """
        A prediction directory and the data directory beside it, keyed
        the way the real ones are.
        """
        directory.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)
        # The speaker prefixes the utterance, as LibriSpeech's chapter
        # ids do, so the reference id is the doubled-looking form.
        speaker = "lbi-1272-135031"
        utterances = [f"{speaker}-{index:04d}" for index in range(count)]
        with open(directory / "output.scp", "w", encoding="utf-8") as handle:
            for index, utterance in enumerate(utterances):
                handle.write(f"{utterance} /archive/feats.ark:{index * 100}\n")
        with open(data / "utt2spk", "w", encoding="utf-8") as handle:
            for utterance in utterances:
                handle.write(f"{utterance} {speaker}\n")
        with open(directory / "ref.wrd.trn", "w", encoding="utf-8") as handle:
            # Reversed, because `ref.wrd.trn` is not in `output.scp`'s
            # order -- the real one is not, and a filter that assumed it
            # was would pass on a sorted fixture.
            for utterance in reversed(utterances):
                handle.write(f"YES NO YES ({speaker}-{utterance})\n")

    def test_it_keeps_the_scp_prefix_and_matching_references(self, kernel, tmp_path):
        self.write(tmp_path / "pred", 20, tmp_path / "data")
        subset = tmp_path / "sweep"
        kept = kernel.subset_predictions(
            str(tmp_path / "pred"),
            str(subset),
            5,
            str(tmp_path / "data" / "utt2spk"),
        )
        assert kept == 5
        entries = (subset / "output.scp").read_text().splitlines()
        assert [line.split()[0] for line in entries] == [
            f"lbi-1272-135031-{index:04d}" for index in range(5)
        ]
        references = (subset / "ref.wrd.trn").read_text().splitlines()
        assert len(references) == 5, references
        assert {line.rsplit("(", 1)[-1][:-1] for line in references} == {
            f"lbi-1272-135031-lbi-1272-135031-{index:04d}" for index in range(5)
        }

    def test_it_refuses_a_subset_with_no_references(self, kernel, tmp_path):
        """
        The defect that cost the run, pinned: an empty reference file
        must stop the sweep here rather than at the scorer, after a
        43-million-arc graph has been built.
        """
        self.write(tmp_path / "pred", 4, tmp_path / "data")
        # A `utt2spk` naming a different speaker is the realistic way to
        # get no match: the ids are then well formed and wrong.
        with open(tmp_path / "data" / "utt2spk", "w", encoding="utf-8") as handle:
            for index in range(4):
                handle.write(f"lbi-1272-135031-{index:04d} someone-else\n")
        assert (
            kernel.subset_predictions(
                str(tmp_path / "pred"),
                str(tmp_path / "sweep"),
                4,
                str(tmp_path / "data" / "utt2spk"),
            )
            == 0
        )

    def test_it_does_not_copy_the_archive(self, kernel, tmp_path):
        """
        `output.scp` refers to the archive by path, and the archive is
        gigabytes.
        """
        self.write(tmp_path / "pred", 4, tmp_path / "data")
        subset = tmp_path / "sweep"
        kernel.subset_predictions(
            str(tmp_path / "pred"),
            str(subset),
            2,
            str(tmp_path / "data" / "utt2spk"),
        )
        assert sorted(path.name for path in subset.iterdir()) == [
            "output.scp",
            "ref.wrd.trn",
        ]

    def test_asking_for_more_than_there_is_takes_what_there_is(self, kernel, tmp_path):
        """
        yesno's test set is 29 utterances and `SWEEP_UTTERANCES` is 64,
        so this is reachable rather than defensive.
        """
        self.write(tmp_path / "pred", 3, tmp_path / "data")
        subset = tmp_path / "sweep"
        assert (
            kernel.subset_predictions(
                str(tmp_path / "pred"),
                str(subset),
                64,
                str(tmp_path / "data" / "utt2spk"),
            )
            == 3
        )
        assert len((subset / "ref.wrd.trn").read_text().splitlines()) == 3


class TestItKeepsTheCheckpoint:
    """
    An hour of training that leaves nothing behind.

    The first sweep trained for 2,384 seconds, failed in its own harness
    afterwards, and left no checkpoint -- the session's disc goes with
    the session, and only `/kaggle/working` is packaged as output. So the
    retry paid the forty minutes again.
    """

    @staticmethod
    def checkpoint(root: Path, kernel) -> Path:
        path = root / "exp" / f"rnnp-{kernel.TOPOS}" / "checkpoints"
        path.mkdir(parents=True)
        (path / "epoch-8.pt").write_bytes(b"weights")
        # `best.pt` is a symlink where the platform allows one, which is
        # why the copy dereferences rather than links.
        (path / "best.pt").symlink_to(path / "epoch-8.pt")
        return path / "best.pt"

    def test_it_dereferences_the_symlink(self, kernel, tmp_path, monkeypatch):
        published = tmp_path / "working"
        published.mkdir()
        monkeypatch.setattr(kernel, "PUBLISHED", str(published))
        self.checkpoint(tmp_path / "recipe", kernel)
        target = kernel.keep_checkpoint(str(tmp_path / "recipe"))
        assert target is not None
        assert not Path(target).is_symlink(), "a link would arrive dangling"
        assert Path(target).read_bytes() == b"weights"

    def test_a_local_run_has_nowhere_to_put_it(self, kernel, tmp_path, monkeypatch):
        """
        `tools/kaggle/train.py` runs on a developer machine too, and
        `/kaggle/working` is Kaggle's. Absent is not an error.
        """
        monkeypatch.setattr(kernel, "PUBLISHED", str(tmp_path / "nowhere"))
        self.checkpoint(tmp_path / "recipe", kernel)
        assert kernel.keep_checkpoint(str(tmp_path / "recipe")) is None

    def test_an_average_is_kept_beside_it(self, kernel, tmp_path, monkeypatch):
        published = tmp_path / "working"
        published.mkdir()
        monkeypatch.setattr(kernel, "PUBLISHED", str(published))
        best = self.checkpoint(tmp_path / "recipe", kernel)
        (best.parent / "avg10.pt").write_bytes(b"mean")
        kernel.keep_checkpoint(str(tmp_path / "recipe"))
        assert {p.name: p.read_bytes() for p in published.iterdir()} == {
            f"best-{kernel.TOPOS}.pt": b"weights",
            f"avg10-{kernel.TOPOS}.pt": b"mean",
        }

    def test_a_run_that_trained_nothing_says_so(self, kernel, tmp_path, monkeypatch):
        published = tmp_path / "working"
        published.mkdir()
        monkeypatch.setattr(kernel, "PUBLISHED", str(published))
        assert kernel.keep_checkpoint(str(tmp_path / "recipe")) is None
        assert not list(published.iterdir())


class TestItPublishesTheProbe:
    """
    The posteriors are the one ingredient a developer machine cannot make.

    The graph rebuilds locally in seconds from the committed lexicon and
    the ARPA, and the corpus is FLAC, so `flac` -- the only non-Python
    dependency left on the training path -- decides whether features can
    be computed at all. Publishing a few dozen utterances of log
    probabilities is therefore what turns a 25-minute cloud round trip
    into a local profiling loop, and every decoder figure this project
    has was measured on **synthetic** acoustics for want of it.
    """

    @staticmethod
    def subset(root, kernel, count=3):
        TestTheSubsetIsTheSameQuestionEveryTime.write(
            root / "pred", count, root / "data"
        )
        return str(root / "pred")

    def test_a_local_run_has_nowhere_to_put_it(self, kernel, tmp_path, monkeypatch):
        monkeypatch.setattr(kernel, "PUBLISHED", str(tmp_path / "nowhere"))
        assert (
            kernel.publish_probe(str(tmp_path), self.subset(tmp_path, kernel), 3)
            is None
        )

    def test_it_runs_before_the_sweep_not_after(self, kernel):
        """
        The timings are what the sweep exists for, and a failure in them
        -- which has already happened once, on the reference keying --
        must not cost the archive. So the publish is sequenced first, and
        that order is the assertion rather than a comment.
        """
        import inspect

        source = inspect.getsource(kernel.sweep)
        assert "publish_probe(" in source
        assert source.index("publish_probe(") < source.index("for shards in SWEEP_NJ")
