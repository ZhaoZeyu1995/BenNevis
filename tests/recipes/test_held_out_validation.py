"""
mini-librispeech validates on training readers and never on its test set.

Tier 1. The defect this guards against fails nothing: a test set that
chooses the epochs gives a WER that is only slightly too good.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs/mini_librispeech/asr"
SCRIPT = RECIPE / "local/hold_out.py"

needs_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)

_spec = importlib.util.spec_from_file_location("hold_out", SCRIPT)
hold_out = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hold_out)


def script() -> str:
    return (RECIPE / "run.sh").read_text(encoding="utf-8")


def stage(number: int) -> str:
    found = re.search(rf"^if want_stage {number}; then\n.*?^fi$", script(), re.M | re.S)
    assert found
    return found.group(0)


def settings() -> str:
    """The recipe's own block of set names, `full_set` to `recog_sets`."""
    found = re.search(r"^full_set=.*?^recog_sets=.*?$", script(), re.M | re.S)
    assert found
    return found.group(0)


@pytest.fixture
def source(tmp_path):
    """Three readers; 32 has two chapters, and 322 only starts like it."""
    data = tmp_path / "full"
    data.mkdir()
    speakers = ["lbi-19-1", "lbi-32-1", "lbi-32-2", "lbi-322-1"]
    utts = [(f"{spk}-{n}", spk) for spk in speakers for n in range(2)]
    # One recording with no transcript, which data_prep.py can leave.
    wavs = [utt for utt, _ in utts] + ["lbi-19-1-9"]
    (data / "wav.scp").write_text("".join(f"{u} flac -c {u} |\n" for u in wavs))
    (data / "text").write_text("".join(f"{u} A B\n" for u, _ in utts))
    (data / "utt2spk").write_text("".join(f"{u} {s}\n" for u, s in utts))
    (data / "spk2utt").write_text("".join(f"{s} {s}-0 {s}-1\n" for s in speakers))
    (data / "spk2gender").write_text("".join(f"{s} f\n" for s in speakers))
    return data


def keys(path: Path):
    return [line.split()[0] for line in path.read_text().splitlines()]


class TestTheSplit:
    def test_every_chapter_of_a_reader_goes_together(self, source, tmp_path):
        train, valid = tmp_path / "tr", tmp_path / "cv"
        assert hold_out.hold_out(source, train, valid, ["32"]) == (4, 4)
        held = [f"lbi-32-{c}-{n}" for c in (1, 2) for n in (0, 1)]
        for name in hold_out.UTTERANCE_FILES:
            assert keys(valid / name) == held
        assert keys(train / "utt2spk") == [
            f"lbi-{r}-1-{n}" for r in (19, 322) for n in (0, 1)
        ]
        for name in hold_out.SPEAKER_FILES:
            assert keys(valid / name) == ["lbi-32-1", "lbi-32-2"]
            assert keys(train / name) == ["lbi-19-1", "lbi-322-1"]

    def test_the_values_are_kept_whole(self, source, tmp_path):
        hold_out.hold_out(source, tmp_path / "tr", tmp_path / "cv", ["32"])
        first = (tmp_path / "cv/wav.scp").read_text().splitlines()[0]
        assert first == "lbi-32-1-0 flac -c lbi-32-1-0 |"

    @pytest.mark.parametrize("readers", [[], ["7"], ["32", "7"], ["19", "32", "322"]])
    def test_a_split_that_cannot_be_made_is_refused(self, source, tmp_path, readers):
        with pytest.raises(ValueError):
            hold_out.hold_out(source, tmp_path / "tr", tmp_path / "cv", readers)
        assert not (tmp_path / "cv").exists()

    def test_a_file_it_would_lose_is_refused(self, source, tmp_path):
        (source / "utt2dur").write_text("")
        with pytest.raises(ValueError, match="utt2dur"):
            hold_out.hold_out(source, tmp_path / "tr", tmp_path / "cv", ["32"])


@needs_shell
class TestTheRecipe:
    @staticmethod
    def shell(body: str) -> str:
        done = subprocess.run(
            ["bash", "-c", settings() + "\n" + body], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def test_the_test_set_is_not_the_validation_set(self):
        train, valid, *tests = self.shell(
            "echo ${train_set} ${dev_set} ${recog_sets}"
        ).split()
        assert (train, valid) == ("train_clean_5_tr", "train_clean_5_cv")
        assert tests == ["dev_clean_2"]
        conf = yaml.safe_load((RECIPE / "conf/data/mini.yaml").read_text())
        assert conf["train_ds"] == f"data/{train}"
        assert conf["valid_ds"] == f"data/{valid}"

    def test_stage_one_splits_what_it_prepared(self, monkeypatch):
        call = re.search(r"local/hold_out\.py.*?\|\|", stage(1), re.S).group(0)
        shown = self.shell("echo " + call.replace("\\\n", " ").rstrip("|"))
        # Through the script's own parser: a list option written before the
        # directories swallows them, which the text alone does not show.
        given = []
        monkeypatch.setattr(
            hold_out, "hold_out", lambda *args: given.extend(args) or (1, 1)
        )
        assert hold_out.main(shown.split()[1:]) == 0
        *directories, readers = given
        assert [path.as_posix() for path in directories] == [
            "data/train_clean_5",
            "data/train_clean_5_tr",
            "data/train_clean_5_cv",
        ]
        assert readers == ["1737", "32", "7312", "669", "2136"]
        assert stage(1).index("local/data_prep.py") < stage(1).index(call)

    @pytest.mark.parametrize(
        "full, fixed, expected",
        [
            ("false", "false", "train_clean_5_tr"),
            ("false", "true", "train_clean_5_tr"),
            ("true", "true", "train_clean_5"),
            ("true", "false", None),
        ],
    )
    def test_training_on_every_reader_needs_a_fixed_schedule(
        self, full, fixed, expected
    ):
        block = re.search(
            r'^if \[ "\$\{full_data\}" = "true" \]; then\n.*?^fi$',
            script(),
            re.M | re.S,
        ).group(0)
        done = subprocess.run(
            [
                "bash",
                "-c",
                f"full_data={full}; fixed_schedule={fixed}\n{settings()}\n{block}\n"
                "echo ${train_set}",
            ],
            capture_output=True,
            text=True,
        )
        if expected is None:
            assert done.returncode != 0
        else:
            assert done.stdout.strip() == expected

    def test_all_three_sets_get_features(self):
        loop = re.search(r"^ *for x in \$\{train_data\}.*?; do$", stage(2), re.M)
        shown = self.shell(
            f"train_data=data/${{train_set}}_sp\n{loop.group(0)} echo $x; done"
        )
        assert shown.split() == [
            "data/train_clean_5_tr_sp",
            "data/train_clean_5_cv",
            "data/dev_clean_2",
        ]


def test_it_is_executable_in_the_index():
    done = subprocess.run(
        ["git", "ls-files", "-s", "egs/mini_librispeech/asr/local/hold_out.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.stdout.startswith("100755")
