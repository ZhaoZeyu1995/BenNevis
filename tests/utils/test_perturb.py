"""
Three-way speed perturbation.

Split by what it needs, as this project's tiers are: the data-directory
rewriting is pathlib and string work and belongs in **tier 1**, while
`speed_perturb` resamples and so belongs in tier 1b behind the torch
marker. `BenNevis.utils.perturb` imports torch inside the one function that
needs it, which is what lets the cheap half stay cheap.

**Two of these tests exist because running the thing found what reading it
did not.** `run/compute_cmvn_stats.py` requires `spk2utt` and runs *before*
`fix_data_dir.py`, so a perturbed copy without one failed stage 2 outright;
and `utt2speed` was left unfiltered by `fix_data_dir`. Both are now
properties with tests rather than things that happened to work.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

from BenNevis.utils.perturb import (
    SPEED_FACTORS,
    SPEED_FILE,
    PerturbError,
    perturb_data_dir,
    perturbed_prefix,
    read_speeds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def write(directory, name, rows):
    (directory / name).write_text(
        "".join(f"{key} {value}\n" for key, value in rows), encoding="utf-8"
    )


@pytest.fixture
def source(tmp_path):
    """A small data directory of the shape `local/data_prep.py` writes."""
    data = tmp_path / "train"
    data.mkdir()
    write(data, "wav.scp", [("a-1", "/corpus/a1.flac"), ("b-1", "/corpus/b1.flac")])
    write(data, "utt2spk", [("a-1", "a"), ("b-1", "b")])
    write(data, "spk2utt", [("a", "a-1"), ("b", "b-1")])
    write(data, "text", [("a-1", "ONE TWO"), ("b-1", "THREE")])
    write(data, "utt2dur", [("a-1", "1.800000"), ("b-1", "3.000000")])
    write(data, "spk2gender", [("a", "m"), ("b", "f")])
    return data


class TestThePrefix:
    def test_the_three_factors(self):
        assert perturbed_prefix(0.9) == "sp0.9-"
        assert perturbed_prefix(1.1) == "sp1.1-"

    def test_the_unperturbed_copy_keeps_its_ids(self):
        """
        No prefix at 1.0, which is Kaldi's rule and is not cosmetic: the
        unperturbed copy is the original directory, and renaming its
        utterances would make every id in the WER ledgers and in the
        captured references unrecognisable.
        """
        assert perturbed_prefix(1.0) == ""

    def test_trailing_zeros_are_not_written(self):
        # `sp0.90-` would be a different id from Kaldi's for the same
        # thing, which matters the moment anything is compared.
        assert perturbed_prefix(0.90) == "sp0.9-"


class TestThePerturbedDirectory:
    @pytest.fixture
    def built(self, source, tmp_path):
        count = perturb_data_dir(source, tmp_path / "train_sp")
        return tmp_path / "train_sp", count

    def test_it_holds_every_utterance_at_every_factor(self, built):
        out, count = built
        assert count == 6
        assert len(read_speeds(out)) == 6

    def test_every_utterance_names_its_factor(self, built):
        """
        Including the unperturbed ones. `run/make_fbank.py` refuses a
        directory where an utterance has no entry, and that refusal is
        only possible if the file is complete -- otherwise a missing
        entry would read as "not perturbed" and the utterance would be
        extracted at the wrong speed with a duration saying otherwise.
        """
        out, _ = built
        speeds = read_speeds(out)
        assert speeds["a-1"] == 1.0
        assert speeds["sp0.9-a-1"] == 0.9
        assert speeds["sp1.1-a-1"] == 1.1

    def test_the_speakers_are_prefixed_too(self, built):
        """
        CMVN is per speaker, so prefixing the speaker makes the
        statistics per `(speaker, factor)`. Pooling the three speeds
        under one speaker would normalise away part of the variation the
        perturbation exists to add.
        """
        out, _ = built
        utt2spk = dict(
            line.split() for line in (out / "utt2spk").read_text().splitlines()
        )
        assert utt2spk["sp0.9-a-1"] == "sp0.9-a"
        assert utt2spk["a-1"] == "a"

    def test_spk2utt_is_written(self, built):
        """
        **This failed stage 2 on the first real run.**
        `run/compute_cmvn_stats.py` requires it -- statistics are per
        speaker unless `--per-utt` -- and it runs *before*
        `fix_data_dir.py`, which is what would otherwise have derived it.
        """
        out, _ = built
        rows = dict(
            line.split(maxsplit=1)
            for line in (out / "spk2utt").read_text().splitlines()
        )
        assert set(rows) == {"a", "b", "sp0.9-a", "sp0.9-b", "sp1.1-a", "sp1.1-b"}
        assert rows["sp0.9-a"].split() == ["sp0.9-a-1"]

    def test_spk2utt_agrees_with_utt2spk(self, built):
        # Derived rather than prefixed from the source's copy, which is
        # Kaldi's own rule that utt2spk is primary -- so the two cannot
        # disagree.
        out, _ = built
        utt2spk = dict(
            line.split() for line in (out / "utt2spk").read_text().splitlines()
        )
        for line in (out / "spk2utt").read_text().splitlines():
            speaker, *utterances = line.split()
            for utterance in utterances:
                assert utt2spk[utterance] == speaker

    def test_the_durations_are_scaled(self, built):
        """
        By `1 / factor`, because the samplers batch on `utt2dur` and
        `Dataset` filters on it -- an unscaled duration would mis-sort
        every perturbed utterance and could filter the wrong ones out.
        """
        out, _ = built
        durations = {
            key: float(value)
            for key, value in (
                line.split() for line in (out / "utt2dur").read_text().splitlines()
            )
        }
        assert durations["a-1"] == pytest.approx(1.8)
        assert durations["sp0.9-a-1"] == pytest.approx(2.0)
        assert durations["sp1.1-a-1"] == pytest.approx(1.636364, abs=1e-6)

    def test_the_transcription_follows_the_utterance(self, built):
        out, _ = built
        text = dict(
            line.split(maxsplit=1) for line in (out / "text").read_text().splitlines()
        )
        assert text["sp1.1-a-1"] == "ONE TWO"
        assert len(text) == 6

    def test_the_audio_is_not_rewritten(self, built):
        """
        The whole design: `wav.scp` points at the same files and the
        factor travels separately, so three-fold perturbation costs no
        corpus storage and adds no `sox` to the training path.
        """
        out, _ = built
        rows = dict(line.split() for line in (out / "wav.scp").read_text().splitlines())
        assert rows["sp0.9-a-1"] == rows["a-1"] == "/corpus/a1.flac"

    def test_spk2gender_is_prefixed_when_present(self, built):
        # mini-librispeech's preparation writes it, and `fix_data_dir`
        # filters utterances by it -- a copy keyed on unprefixed speakers
        # would drop every perturbed utterance.
        out, _ = built
        rows = dict(
            line.split() for line in (out / "spk2gender").read_text().splitlines()
        )
        assert rows["sp0.9-a"] == "m"
        assert len(rows) == 6

    @pytest.mark.parametrize(
        "stale",
        ["feats.scp", "feats.cmvn.scp", "cmvn.scp", "utt2num_frames"],
    )
    def test_it_copies_nothing_that_describes_features(self, source, tmp_path, stale):
        """
        Those describe features that do not exist for this directory and
        would be read by a later stage as though they did -- the
        stale-file hazard `BenNevis.utils.datadir` documents from the
        other side.
        """
        write(source, stale, [("a-1", "1"), ("b-1", "1")])
        out = tmp_path / "train_sp"
        perturb_data_dir(source, out)
        assert not (out / stale).exists()


class TestItRefusesWhatItMustNot:
    def test_a_directory_with_segments(self, source, tmp_path):
        """
        With a `segments` file `wav.scp` is **recording**-indexed rather
        than utterance-indexed, so prefixing the utterances would not
        reach the audio's keys and the mapping would break. Neither
        recipe has one, which is why this is a refusal rather than a
        feature.
        """
        (source / "segments").write_text("a-1 a 0.0 1.8\n", encoding="utf-8")
        with pytest.raises(PerturbError, match="segments"):
            perturb_data_dir(source, tmp_path / "out")

    @pytest.mark.parametrize("required", ["wav.scp", "utt2spk"])
    def test_a_directory_missing_an_input(self, source, tmp_path, required):
        (source / required).unlink()
        with pytest.raises(PerturbError, match=required):
            perturb_data_dir(source, tmp_path / "out")

    def test_no_factors(self, source, tmp_path):
        with pytest.raises(PerturbError):
            perturb_data_dir(source, tmp_path / "out", factors=())

    def test_repeated_factors(self, source, tmp_path):
        # Two copies at one factor would collide on every id, so the
        # second would silently overwrite the first.
        with pytest.raises(PerturbError, match="repeat"):
            perturb_data_dir(source, tmp_path / "out", factors=(1.0, 1.0))


class TestReadingTheFactors:
    def test_an_absent_file_is_no_perturbation(self, tmp_path):
        # Which is every dev set and every unperturbed run.
        assert read_speeds(tmp_path) == {}

    def test_a_malformed_line_is_refused(self, tmp_path):
        (tmp_path / SPEED_FILE).write_text("a-1\n", encoding="utf-8")
        with pytest.raises(PerturbError, match="uttid factor"):
            read_speeds(tmp_path)

    def test_a_non_numeric_factor_is_refused(self, tmp_path):
        (tmp_path / SPEED_FILE).write_text("a-1 fast\n", encoding="utf-8")
        with pytest.raises(PerturbError, match="speed factor"):
            read_speeds(tmp_path)

    @pytest.mark.parametrize("bad", ["0", "-0.9"])
    def test_a_non_positive_factor_is_refused(self, tmp_path, bad):
        # Zero would divide by zero in the duration scaling and resample
        # to nothing; negative is meaningless.
        (tmp_path / SPEED_FILE).write_text(f"a-1 {bad}\n", encoding="utf-8")
        with pytest.raises(PerturbError, match="positive"):
            read_speeds(tmp_path)


class TestTheDefaultFactors:
    def test_they_are_kaldi_s_three(self):
        assert SPEED_FACTORS == (0.9, 1.0, 1.1)

    def test_one_of_them_is_the_identity(self):
        # Without 1.0 the original audio would not be trained on at all,
        # which is a different experiment from the one this is.
        assert 1.0 in SPEED_FACTORS


class TestTheDataDirectoryContractIsHonoured:
    def test_utt2speed_is_filtered_but_never_intersected(self):
        """
        `fix_data_dir` must **rewrite** `utt2speed` when it drops an
        utterance, and must not let it decide which utterances survive.
        It is written before the features exist, so it is ahead of the
        other files rather than behind them -- the `vad.scp` case from
        the other direction.
        """
        from BenNevis.utils.datadir import INTERSECT_FILES, UTTERANCE_FILES

        assert SPEED_FILE in UTTERANCE_FILES
        assert SPEED_FILE not in INTERSECT_FILES
