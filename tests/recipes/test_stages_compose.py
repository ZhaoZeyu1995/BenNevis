"""
The stages compose: what stage 2 writes is what the trainer can read.

Tier 2, because `Dataset` builds a `Lang` and `BenNevis.core.lang`
imports k2. Tier 2 runs on every push, so this is cheap insurance in the
right place.

**This test exists because a regression shipped that every other test
missed.** `run/make_fbank.py` did not write `utt2dur`, which
`BenNevis.core.Dataset` requires -- it filters on `min_duration` and
`max_duration`, sorts by it, and the duration samplers batch on it -- so
for two commits on master the recipes could not start training while the
whole suite stayed green. `tests/recipes/test_stage2.py` checked the
archive, the frame counts, the normalisation and the compression; what
nothing did was **construct the thing that reads them**.

So this is deliberately not another test of any one stage. It runs the
real entry points over a synthetic three-utterance corpus -- prepare the
language directory, the topology, the features, the statistics, fix the
directory, normalise -- and then asks `Dataset` to load the result and
hand over a sample. Any file a stage forgets to write, or writes under
the wrong name, or writes in a form the reader cannot parse, fails here.

What it deliberately does **not** check is any value: the WERs, the
feature arithmetic and the table bytes are gated elsewhere and much more
precisely. This checks that the pipeline fits together.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import subprocess
import sys
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("kaldiio")
pytest.importorskip("k2")

pytestmark = pytest.mark.k2

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUN = REPO_ROOT / "BenNevis" / "run"

#: Three utterances over a two-word lexicon, which is enough for every
#: file in the chain to exist and be read.
UTTERANCES = {
    "spkA-001": "YES NO",
    "spkA-002": "NO NO",
    "spkB-001": "YES YES",
}


def write_wave(path, seconds=2.0, rate=8000, seed=0):
    rng = np.random.default_rng(seed)
    samples = (rng.standard_normal(int(rate * seconds)) * 3000).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def step(recipe, *argv, module=False):
    """Run one entry point from the recipe directory, as a recipe does."""
    command = [sys.executable]
    command += ["-m", *argv] if module else [str(RUN / argv[0]), *argv[1:]]
    done = subprocess.run(
        [str(part) for part in command],
        cwd=recipe,
        capture_output=True,
        text=True,
        env={**_environment()},
    )
    assert (
        done.returncode == 0
    ), f"{argv[0]} exited {done.returncode}\n--- stderr\n{done.stderr[-3000:]}"
    return done


def _environment():
    import os

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT)
    return environment


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """
    A recipe directory taken through stages 1, 2 and 3.

    Module-scoped: the chain is six subprocesses and nothing below
    mutates it.
    """
    recipe = tmp_path_factory.mktemp("recipe")
    (recipe / "conf").mkdir()
    (recipe / "corpus").mkdir()
    data = recipe / "data" / "train"
    data.mkdir(parents=True)

    (recipe / "conf" / "fbank.conf").write_text(
        "--num-mel-bins=80\n--sample-frequency=8000\n--dither=0\n", "utf-8"
    )

    # Stage 1, by hand: the corpus-specific part is per recipe, so what
    # is reproduced here is its *output*, which is what stage 2 reads.
    for index, utterance in enumerate(sorted(UTTERANCES)):
        write_wave(recipe / "corpus" / f"{utterance}.wav", seed=index)
    (data / "wav.scp").write_text(
        "".join(f"{u} ./corpus/{u}.wav\n" for u in sorted(UTTERANCES)), "utf-8"
    )
    (data / "text").write_text(
        "".join(f"{u} {UTTERANCES[u]}\n" for u in sorted(UTTERANCES)), "utf-8"
    )
    (data / "utt2spk").write_text(
        "".join(f"{u} {u.split('-')[0]}\n" for u in sorted(UTTERANCES)), "utf-8"
    )
    (data / "spk2utt").write_text("spkA spkA-001 spkA-002\nspkB spkB-001\n", "utf-8")
    # **`spk2gender` is here deliberately**, because its absence is what
    # let the stage-2 conversion break mini-librispeech. Kaldi's
    # `local/data_prep.sh` writes it from `SPEAKERS.TXT`, nothing in
    # BenNevis reads it, and `fix_data_dir.py` therefore *refused* every
    # real data directory -- which this fixture could not show while it
    # wrote only the files the Python stages happen to need. A fixture
    # that omits an input makes a whole code path untestable while the
    # suite stays green, which is the third time that shape has cost a
    # run here.
    (data / "spk2gender").write_text("spkA m\nspkB f\n", "utf-8")

    dictionary = recipe / "data" / "local" / "dict"
    dictionary.mkdir(parents=True)
    (dictionary / "lexicon.txt").write_text(
        "<UNK> SIL\nYES Y\nNO N\n", encoding="utf-8"
    )
    (dictionary / "silence_phones.txt").write_text("SIL\n", encoding="utf-8")
    (dictionary / "nonsilence_phones.txt").write_text("Y\nN\n", encoding="utf-8")
    (dictionary / "optional_silence.txt").write_text("SIL\n", encoding="utf-8")

    # The language directory, then the topology -- stage 1's tail and
    # stage 3, in the recipes' own order and with their own flags.
    step(
        recipe,
        "BenNevis.lm",
        "prepare-lang",
        "--position-dependent-phones",
        "false",
        "--sil-prob",
        "0.0",
        "--compile-fsts",
        "false",
        "data/local/dict",
        "<UNK>",
        "data/lang",
        module=True,
    )
    step(
        recipe,
        "prepare_topo.py",
        "--lexicon",
        "data/local/dict/lexicon.txt",
        "--sil-prob",
        "0.0",
        "--position-dependent-phones",
        "false",
        "--compile-fsts",
        "false",
        "--topo",
        "ctc",
        "data/lang",
        "data/lang_ctc",
    )

    # Stage 2, exactly as the recipes run it.
    step(
        recipe,
        "make_fbank.py",
        "--conf",
        "conf/fbank.conf",
        "--compress",
        "--write-utt2num-frames",
        "--ark-dir",
        "data/train/fbank",
        "data/train",
    )
    step(recipe, "compute_cmvn_stats.py", "--output", "data/train/cmvn", "data/train")
    step(recipe, "fix_data_dir.py", "data/train")
    step(recipe, "apply_cmvn.py", "data/train")
    return recipe


class TestTheDataDirectoryIsComplete:
    @pytest.mark.parametrize(
        "name",
        [
            "wav.scp",
            "text",
            "utt2spk",
            "spk2utt",
            "feats.scp",
            "feats.cmvn.scp",
            "cmvn.scp",
            "utt2num_frames",
            "utt2dur",
            "spk2gender",
        ],
    )
    def test_the_file_exists_and_covers_every_utterance(self, prepared, name):
        """
        `utt2dur` is in this list because it was the one missing, and the
        whole directory is listed because the next omission will be a
        different file.
        """
        path = prepared / "data" / "train" / name
        assert path.is_file(), name
        keys = [line.split()[0] for line in path.read_text().splitlines()]
        expected = sorted(UTTERANCES)
        if name in ("spk2utt", "cmvn.scp", "spk2gender"):
            expected = ["spkA", "spkB"]
        assert keys == expected, name


class TestTheTrainerCanReadIt:
    @pytest.fixture(scope="class")
    @staticmethod
    def dataset(prepared):
        """
        The reader the regression broke. `load_feats=True` because that
        is what every recipe but `wav2vec2` configures.
        """
        sys.path.insert(0, str(REPO_ROOT))
        from BenNevis.core.dataset import Dataset

        return Dataset(
            str(prepared / "data" / "train"),
            str(prepared / "data" / "lang_ctc"),
            load_feats=True,
        )

    def test_it_loads_every_utterance(self, dataset):
        assert sorted(dataset.uttids) == sorted(UTTERANCES)

    def test_the_durations_and_frame_counts_are_populated(self, dataset):
        """
        Both are read with a `mapping`, so a missing file raises and a
        malformed one raises differently. This is the assertion the
        `utt2dur` regression would have failed on.
        """
        for utterance in UTTERANCES:
            assert dataset.utt2dur[utterance] > 0.0
            assert dataset.utt2num_frames[utterance] > 0

    def test_the_duration_is_consistent_with_the_frame_count(self, dataset):
        """
        Not an arithmetic check -- the two are measured differently and
        deliberately so -- but they must describe the same utterance to
        within a frame or two, or one of them is being read from the
        wrong file.
        """
        for utterance in UTTERANCES:
            implied = dataset.utt2num_frames[utterance] * 0.01
            assert abs(dataset.utt2dur[utterance] - implied) < 0.05, utterance

    def test_a_sample_has_its_features_and_its_target(self, dataset):
        sample = dataset[0]
        assert sample["feats"].shape[1] == 80
        assert sample["feats_len"] == sample["feats"].shape[0]
        assert sample["target_length"] > 0
        assert sample["target"].numel() == sample["target_length"]
        assert sample["name"] in UTTERANCES
        assert sample["text"] == UTTERANCES[sample["name"]]

    def test_every_sample_loads(self, dataset):
        """
        Not just the first: the archive is read by offset, so a wrong
        offset shows on the second utterance rather than the first.
        """
        for index in range(len(dataset)):
            sample = dataset[index]
            assert sample["feats"].shape[0] > 0, sample["name"]

    def test_the_features_are_the_normalised_ones(self, dataset):
        """
        `Dataset` reads `feats.cmvn.scp`, not `feats.scp`. Reading the
        un-normalised archive would train on features whose mean is about
        12 -- a model that still trains, slightly worse, with no error.
        """
        import torch

        stacked = torch.cat([dataset[i]["feats"] for i in range(len(dataset))])
        assert abs(float(stacked.mean())) < 0.5, float(stacked.mean())

    def test_the_duration_filters_work(self, prepared):
        """
        The reason `utt2dur` is required rather than optional: these
        filters are what the recipes set, and with no durations they
        would silently keep everything.
        """
        from BenNevis.core.dataset import Dataset

        kept = Dataset(
            str(prepared / "data" / "train"),
            str(prepared / "data" / "lang_ctc"),
            load_feats=True,
            min_duration=1.0,
        )
        dropped = Dataset(
            str(prepared / "data" / "train"),
            str(prepared / "data" / "lang_ctc"),
            load_feats=True,
            min_duration=100.0,
        )
        assert len(kept) == len(UTTERANCES)
        assert len(dropped) == 0


@pytest.fixture(scope="module")
def perturbed(prepared, tmp_path_factory):
    """
    The same chain again with three-fold speed perturbation, which is how
    the recipe runs it with `--speed_perturb true`.

    **This fixture is the test.** Two defects in the perturbation were
    found by running this chain and by nothing else: `spk2utt` was not
    written, so `compute_cmvn_stats.py` -- which runs *before*
    `fix_data_dir.py`, the thing that would otherwise derive it -- failed
    outright; and `utt2speed` was left unfiltered by `fix_data_dir`. Both
    are stage-order properties that no unit test of either stage can see,
    which is the lesson this module already carries about `utt2dur`.

    It copies the prepared recipe rather than rebuilding it, because the
    language directory and the topology are unaffected by perturbation and
    cost six subprocesses.
    """
    import shutil

    recipe = tmp_path_factory.mktemp("perturbed")
    for name in ("conf", "corpus", "data"):
        shutil.copytree(prepared / name, recipe / name)
    # The features from the unperturbed run must not be inherited: they
    # would be read as though they described the perturbed audio.
    for stale in ("feats.scp", "feats.cmvn.scp", "cmvn.scp", "utt2num_frames"):
        (recipe / "data" / "train" / stale).unlink(missing_ok=True)

    step(recipe, "perturb_speed.py", "data/train", "data/train_sp")
    step(
        recipe,
        "make_fbank.py",
        "--conf",
        "conf/fbank.conf",
        "--compress",
        "--write-utt2num-frames",
        "--ark-dir",
        "data/train_sp/fbank",
        "data/train_sp",
    )
    step(
        recipe,
        "compute_cmvn_stats.py",
        "--output",
        "data/train_sp/cmvn",
        "data/train_sp",
    )
    step(recipe, "fix_data_dir.py", "data/train_sp")
    step(recipe, "apply_cmvn.py", "data/train_sp")
    return recipe


class TestThePerturbedChainComposes:
    """
    What the perturbed directory owes the stages after it. No *value* is
    asserted here, as nowhere else in this module: the resampling's
    arithmetic is gated in `tests/utils/test_speed_perturb_waveform.py`
    and the rewriting in `tests/utils/test_perturb.py`. What this adds is
    that the files one stage writes are the files the next stage and the
    trainer look for, under the names they look for them under.
    """

    def test_it_holds_three_times_the_utterances(self, perturbed):
        data = perturbed / "data" / "train_sp"
        original = len(
            (perturbed / "data" / "train" / "wav.scp").read_text().splitlines()
        )
        assert len((data / "feats.cmvn.scp").read_text().splitlines()) == 3 * original

    def test_the_statistics_are_per_speaker_and_speed(self, perturbed):
        # Three speeds of two speakers, because pooling them would
        # normalise away part of what the perturbation adds.
        rows = (perturbed / "data" / "train_sp" / "cmvn.scp").read_text().splitlines()
        assert len(rows) == 6

    @pytest.mark.parametrize(
        "name",
        [
            "feats.scp",
            "feats.cmvn.scp",
            "cmvn.scp",
            "utt2spk",
            "spk2utt",
            "utt2dur",
            "utt2num_frames",
            "utt2speed",
            "text",
        ],
    )
    def test_every_file_the_next_stage_reads_is_there(self, perturbed, name):
        assert (perturbed / "data" / "train_sp" / name).is_file()

    def test_the_durations_are_the_resampled_ones(self, perturbed):
        """
        `make_fbank.py` measures the waveform *after* resampling, so
        these are exact rather than the scaled estimates
        `perturb_speed.py` wrote. The samplers batch on this file.
        """
        data = perturbed / "data" / "train_sp"
        durations = {
            key: float(value)
            for key, value in (
                line.split() for line in (data / "utt2dur").read_text().splitlines()
            )
        }
        for uttid, duration in durations.items():
            if uttid.startswith("sp0.9-"):
                plain = durations[uttid[len("sp0.9-") :]]
                assert duration == pytest.approx(plain / 0.9, rel=1e-3)
            elif uttid.startswith("sp1.1-"):
                plain = durations[uttid[len("sp1.1-") :]]
                assert duration == pytest.approx(plain / 1.1, rel=1e-3)

    def test_the_frame_counts_follow_the_durations(self, perturbed):
        data = perturbed / "data" / "train_sp"
        frames = {
            key: int(value)
            for key, value in (
                line.split()
                for line in (data / "utt2num_frames").read_text().splitlines()
            )
        }
        for uttid, count in frames.items():
            if uttid.startswith("sp0.9-"):
                assert count > frames[uttid[len("sp0.9-") :]]
            elif uttid.startswith("sp1.1-"):
                assert count < frames[uttid[len("sp1.1-") :]]


class TestTheTrainerCanReadThePerturbedDirectory:
    @pytest.fixture(scope="class")
    @staticmethod
    def dataset(perturbed):
        sys.path.insert(0, str(REPO_ROOT))
        from BenNevis.core.dataset import Dataset

        return Dataset(
            str(perturbed / "data" / "train_sp"),
            str(perturbed / "data" / "lang_ctc"),
            load_feats=True,
        )

    def test_it_loads_every_utterance(self, dataset):
        # The check that caught `utt2dur` going missing: a stage-level
        # suite was green while master could not start training.
        assert len(dataset) == 9

    def test_a_sample_has_its_features_and_its_target(self, dataset):
        sample = dataset[0]
        assert sample is not None

    def test_every_sample_loads(self, dataset):
        for index in range(len(dataset)):
            assert dataset[index] is not None

    def test_a_waveform_model_hears_the_perturbed_audio(self, perturbed, monkeypatch):
        """
        `wav.scp` in a perturbed directory names the original audio, so a
        reader that ignored `utt2speed` would train on it three times over.
        """
        # Its paths are relative to the recipe, which every stage runs from.
        monkeypatch.chdir(perturbed)
        from BenNevis.core.dataset import Dataset

        dataset = Dataset(
            str(perturbed / "data" / "train_sp"),
            str(perturbed / "data" / "lang_ctc"),
            load_wav=True,
            resample_rate=None,
        )
        assert set(dataset.utt2speed.values()) == {0.9, 1.0, 1.1}
        for index, uttid in enumerate(dataset.uttids):
            rate, original = dataset.utt2wav[uttid]
            dataset.resample_rate = rate
            sample = dataset[index]
            assert sample["wav_len"] / rate == pytest.approx(sample["dur"], abs=1e-3)
            expected = len(original) / dataset.utt2speed[uttid]
            assert sample["wav_len"] == pytest.approx(expected, abs=2)
