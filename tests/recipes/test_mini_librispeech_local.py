"""
mini-librispeech's stage 0 and 1 in Python, pinned where it can be wrong.

Tier 1: the three scripts need only the standard library.

These replaced four Kaldi scripts -- `download_and_untar.sh`,
`download_lm.sh` and symlinks to `librispeech/s5/local/data_prep.sh` and
`prepare_dict.sh` -- so `egs/mini_librispeech/asr/local` is a real
directory rather than a symlink into the checkout, and that is asserted
here too: it is the thing that makes the rest of the recipe's stage 1
reachable without Kaldi.

**What these tests pin is the handful of rules that would be wrong rather
than broken.** A per-reader speaker, a numerically sorted reader list, a
lexicon missing its bare base phones -- each of those produces a complete
data directory that trains to a quietly worse WER, which is the failure
mode CLAUDE.md records again and again and which no smoke test catches.
Three of them are mutation-verified in the sense that matters: the test
states the figure Kaldi produces, not the figure this code happens to
produce.

**The fixture writes what the corpus really holds**, including the
`SPEAKERS.TXT` comment lines and a chapter whose name sorts before
another's numerically but after it lexicographically. A fixture that
omits an input is how `spk2gender` took out a five-hour run and how
`capture.py`'s waveform branch shipped untested, both recorded in
CLAUDE.md; a reader and chapter set that cannot distinguish two sort
orders would be the same mistake.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr"
LOCAL = RECIPE / "local"

sys.path.insert(0, str(LOCAL))
import data_prep  # noqa: E402
import download  # noqa: E402
import prepare_dict  # noqa: E402

#: Readers chosen so that a lexicographic sort and a numeric sort differ:
#: byte order gives 1034, 1272, 19 while numeric order gives 19 first.
READERS = {"19": "m", "1034": "f", "1272": "f"}

#: Likewise for chapters: "100" precedes "2" as bytes and follows it as a
#: number.
CHAPTERS = ("100", "2")

SPEAKERS_TXT = """; comment with no reader id
;ID  |SEX| SUBSET           |MINUTES| NAME
19   | M | train-clean-5    | 25.03 | Reader Nineteen
1034 | F | train-clean-5    | 12.00 | Reader Ten Thirty Four
1272 | F | dev-clean-2      |  8.00 | Reader Twelve Seventy Two
"""


def git_mode(path):
    """
    The file mode git has recorded for a path.

    Arguments
    ---------
    path: str
        Repository-relative, with forward slashes -- git's own spelling
        on every platform, which is why this takes a string rather than
        a `Path` whose `str()` would use backslashes on Windows.

    Returns
    -------
    str
        The six-digit mode, such as `100755` or `100644`.
    """
    completed = subprocess.run(
        ["git", "ls-files", "-s", "--", path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        pytest.skip(f"git has no index entry for {path}")
    return completed.stdout.split()[0]


@pytest.fixture
def part(tmp_path):
    """An unpacked LibriSpeech part, shaped like the real one."""
    root = tmp_path / "corpus" / "LibriSpeech"
    (root / "train-clean-5").mkdir(parents=True)
    (root / "SPEAKERS.TXT").write_text(SPEAKERS_TXT)
    for reader in READERS:
        for chapter in CHAPTERS:
            directory = root / "train-clean-5" / reader / chapter
            directory.mkdir(parents=True)
            lines = []
            for index in (1, 0):
                # Written out of order on purpose: the order in wav.scp
                # must come from the sort, not from the filesystem.
                (directory / f"{reader}-{chapter}-000{index}.flac").touch()
                lines.append(f"{reader}-{chapter}-000{index} WORD{index}")
            (directory / f"{reader}-{chapter}.trans.txt").write_text(
                "\n".join(sorted(lines)) + "\n"
            )
    return root / "train-clean-5"


class TestTheRecipeIsWiredToThePython:
    """
    The call site, which is the thing this project keeps finding absent.
    A replacement nothing calls is not a replacement.
    """

    def test_local_is_a_real_directory(self):
        assert not LOCAL.is_symlink(), (
            "egs/mini_librispeech/asr/local is a symlink again; it must be a "
            "real directory or the recipe takes Kaldi's scripts"
        )
        assert LOCAL.is_dir()

    @pytest.mark.parametrize(
        "script", ("data_prep.py", "download.py", "prepare_dict.py")
    )
    def test_the_scripts_are_executable(self, script):
        """
        `run/make_fbank.py` shipped without an execute bit and every
        converted recipe would have died in stage 2. The recipe calls
        these as `local/<name>.py`, so the bit is load-bearing.

        **It is read out of git's index, not off the working tree**,
        because Windows has no execute bit -- a checkout there reports
        mode 100666 for every file and the obvious `st_mode & S_IXUSR`
        failed all three cases on `windows-latest` while passing
        everywhere else. The index is also the thing that matters: what
        decides whether a recipe runs is the mode a fresh clone gets on
        the Linux or macOS machine that runs it, which is what git
        records. CLAUDE.md already said "there is no execute bit" there,
        under the `bash` probe entry, and this test was written against
        the working tree regardless.
        """
        mode = git_mode(f"egs/mini_librispeech/asr/local/{script}")
        assert mode == "100755", (
            f"{script} is committed as mode {mode}, not 100755, so a fresh "
            f"clone cannot execute it. Fix with: git update-index "
            f"--chmod=+x egs/mini_librispeech/asr/local/{script}"
        )

    @pytest.mark.parametrize(
        "command",
        (
            "local/download.py",
            "local/data_prep.py",
            "local/prepare_dict.py",
        ),
    )
    def test_run_sh_calls_it(self, command):
        body = self._stages()
        assert command in body, f"run.sh does not call {command}"

    @pytest.mark.parametrize(
        "gone",
        (
            "local/download_and_untar.sh",
            "local/download_lm.sh",
            "local/data_prep.sh",
            "local/prepare_dict.sh",
        ),
    )
    def test_the_kaldi_script_is_gone(self, gone):
        """
        Comment lines are stripped, because a scan for a command name that
        matches a comment is how `test_it_moved_rather_than_vanished`
        passed for a stage that no longer ran the thing -- the third
        substring-matching bug in this repository's history.
        """
        assert gone not in self._stages()

    @staticmethod
    def _stages():
        lines = []
        for line in (RECIPE / "run.sh").read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            lines.append(line.split(" #")[0])
        return "\n".join(lines)


class TestDataPrep:
    def test_the_speaker_is_the_chapter_not_the_reader(self, part):
        """
        Kaldi's own comment: "each chapter is considered to be a different
        speaker ... because we want e.g. the CMVN to be calculated
        per-chapter". Per-reader speakers would pool statistics across
        chapters and move every WER.
        """
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        speakers = {speaker for _, speaker in built["utt2spk"]}
        assert speakers == {
            f"lbi-{reader}-{chapter}" for reader in READERS for chapter in CHAPTERS
        }
        assert len(speakers) == len(READERS) * len(CHAPTERS)

    def test_readers_and_chapters_sort_as_bytes(self, part):
        """
        `LC_ALL=C`, so 1034 precedes 1272 precedes 19 and chapter 100
        precedes chapter 2. Sorting them as integers is the plausible
        mistake and gives a different `wav.scp` order, hence a different
        `feats.scp` order.
        """
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        keys = [key for key, _ in built["wav.scp"]]
        assert keys == sorted(keys, key=str.encode)
        assert keys[0].startswith("lbi-1034-100")
        assert keys[-1].startswith("lbi-19-2")

    def test_wav_scp_is_a_flac_pipe_at_the_given_path(self, part):
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        key, command = built["wav.scp"][0]
        assert command.startswith("flac -c -d -s ")
        assert command.endswith(".flac |")
        assert str(part) in command, "the path must be as the recipe gave it"

    def test_spk2gender_is_per_chapter(self, part):
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        assert len(built["spk2gender"]) == len(READERS) * len(CHAPTERS)
        assert dict(built["spk2gender"])["lbi-19-100"] == "m"
        assert dict(built["spk2gender"])["lbi-1034-2"] == "f"

    def test_genders_are_read_by_stripping_then_splitting(self, tmp_path):
        """
        Kaldi's `gsub(/[ ]+/, "")` has no target, so it rewrites the whole
        line and the fields are re-split from the stripped text. Splitting
        first and stripping after agrees on this file but is a different
        rule.
        """
        path = tmp_path / "SPEAKERS.TXT"
        path.write_text(SPEAKERS_TXT)
        assert data_prep.read_genders(path) == READERS

    def test_a_comment_line_is_not_a_reader(self, tmp_path):
        path = tmp_path / "SPEAKERS.TXT"
        path.write_text(SPEAKERS_TXT)
        assert ";ID" not in data_prep.read_genders(path)

    def test_spk2utt_covers_every_utterance_once(self, part):
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        listed = [
            utterance
            for _, utterances in built["spk2utt"]
            for utterance in utterances.split()
        ]
        assert sorted(listed) == sorted(key for key, _ in built["utt2spk"])

    def test_an_unexpected_gender_is_fatal(self, part):
        with pytest.raises(ValueError, match="Unexpected gender"):
            data_prep.tables(part, {reader: "x" for reader in READERS})

    def test_a_missing_reader_is_fatal(self, part):
        with pytest.raises(ValueError, match="Unexpected gender"):
            data_prep.tables(part, {})

    def test_a_non_integer_directory_is_fatal(self, part):
        (part / "notareader").mkdir()
        with pytest.raises(ValueError, match="unexpected subdirectory"):
            data_prep.tables(part, data_prep.read_genders(part.parent / "SPEAKERS.TXT"))

    def test_a_missing_transcript_is_fatal(self, part):
        next(part.glob("*/*/*.trans.txt")).unlink()
        with pytest.raises(ValueError, match="expected file"):
            data_prep.tables(part, data_prep.read_genders(part.parent / "SPEAKERS.TXT"))

    def test_audio_without_a_transcript_reaches_wav_scp_only(self, part):
        """
        Kaldi builds `utt2spk` from the transcript and `wav.scp` from the
        audio, so the two can disagree -- and the mismatch is meant to be
        resolved by `fix_data_dir.py`, which intersects them. Hiding it
        here would hide a corpus problem Kaldi surfaces.
        """
        chapter = next(part.glob("*/*"))
        (chapter / "99-99-9999.flac").touch()
        built = data_prep.tables(
            part, data_prep.read_genders(part.parent / "SPEAKERS.TXT")
        )
        assert "lbi-99-99-9999" in [key for key, _ in built["wav.scp"]]
        assert "lbi-99-99-9999" not in [key for key, _ in built["utt2spk"]]


class TestPrepareDict:
    @pytest.fixture
    def lexicon(self, tmp_path):
        path = tmp_path / "lexicon_raw_nosil.txt"
        path.write_text(
            "HELLO\tHH AH0 L OW1\n"
            "HELLO\tHH EH0 L OW1\n"
            "WORLD\tW ER1 L D\n"
            "ZEBRA\tZ IY1 B R AH0\n"
            "AAH\tAA AA1 AA2\n"
        )
        return path

    def test_a_bare_base_phone_is_listed(self, lexicon):
        """
        Kaldi's awk emits each phone *and* its digit-stripped form, so the
        file names a bare `AH` that no pronunciation uses. Emitting only
        the phones that occur gives a `phones.txt` shorter by one entry
        per stressed base, which renumbers every phone and invalidates
        every checkpoint built against it.
        """
        lines = prepare_dict.group_by(prepare_dict.read_lexicon_phones(lexicon), 0)
        assert "AH AH0 " in lines
        assert "AA AA1 AA2 " in lines

    def test_every_line_ends_in_a_space(self, lexicon):
        """The Perl appends "$_ " per member, so the separator terminates."""
        lines = prepare_dict.group_by(prepare_dict.read_lexicon_phones(lexicon), 0)
        assert lines, "no phones grouped"
        for line in lines:
            assert line.endswith(" ")

    def test_the_questions_group_by_stress(self, lexicon):
        groups = prepare_dict.group_by(prepare_dict.read_lexicon_phones(lexicon), 1)
        assert "AH0 EH0 " in groups
        assert "AA1 ER1 IY1 OW1 " in groups

    def test_the_questions_are_sorted_and_so_reproducible(self, lexicon):
        """
        Kaldi prints `values %q` and Perl randomises hash order per
        process, which is why `capture.py` sorts this file before storing
        and digesting it. Sorting at the source makes it reproducible
        instead.
        """
        tokens = prepare_dict.read_lexicon_phones(lexicon)
        once = prepare_dict.group_by(tokens, 1)
        assert once == sorted(once, key=str.encode)
        assert once == prepare_dict.group_by(tokens, 1)

    def test_a_phone_with_a_digit_in_the_middle_is_fatal(self, tmp_path):
        path = tmp_path / "raw.txt"
        path.write_text("ODD\tA1B\n")
        with pytest.raises(ValueError, match="Bad phone"):
            prepare_dict.group_by(prepare_dict.read_lexicon_phones(path), 0)

    def test_the_lexicon_gains_the_three_special_entries(self, lexicon):
        built = prepare_dict.build_lexicon(lexicon)
        for entry in prepare_dict.SPECIAL_ENTRIES:
            assert entry in built

    def test_the_lexicon_is_byte_sorted_and_deduplicated(self, lexicon):
        with open(lexicon, "a") as handle:
            handle.write("WORLD\tW ER1 L D\n")
        built = prepare_dict.build_lexicon(lexicon)
        assert built == sorted(built, key=str.encode)
        assert len(built) == len(set(built))

    def test_both_pronunciations_of_a_word_survive(self, lexicon):
        """
        `sort | uniq` collapses identical *lines*, not identical words. A
        word with two pronunciations must keep both or the lexicon loses
        an alternative.
        """
        built = prepare_dict.build_lexicon(lexicon)
        assert len([line for line in built if line.startswith("HELLO")]) == 2

    def test_it_copies_the_downloaded_lexicon(self, tmp_path):
        """
        Kaldi's copy sits outside every stage guard, which is what makes
        `--stage 3` work: with the G2P stages skipped nothing else creates
        `lexicon_raw_nosil.txt`.
        """
        lm_dir = tmp_path / "lm"
        lm_dir.mkdir()
        (lm_dir / "librispeech-vocab.txt").write_text("HELLO\n")
        (lm_dir / "librispeech-lexicon.txt").write_text("HELLO\tHH AH0 L OW1\n")
        dst = tmp_path / "dict"
        assert prepare_dict.main([str(lm_dir), str(dst)]) == 0
        assert (dst / "lexicon_raw_nosil.txt").read_text() == "HELLO\tHH AH0 L OW1\n"
        assert (dst / "silence_phones.txt").read_text() == "SIL\nSPN\n"
        assert (dst / "optional_silence.txt").read_text() == "SIL\n"
        assert (dst / "extra_questions.txt").read_text().startswith("SIL SPN \n")

    def test_a_missing_vocabulary_is_refused(self, tmp_path):
        """Kaldi's own guard, kept although stage 3 does not read it."""
        dst = tmp_path / "dict"
        assert prepare_dict.main([str(tmp_path / "lm"), str(dst)]) == 1


class TestDownload:
    def test_the_needed_models_are_a_subset_of_all_of_them(self):
        assert set(download.NEEDED_LM_FILES) <= set(download.LM_FILES)

    def test_the_default_skips_the_models_nothing_reads(self):
        """
        `lm_tglarge` and `lm_tgmed` have no consumer by default:
        `run/format_lm.sh` is called with `--suffix tgsmall` alone.
        Fetching them is 793MB of a 10GB cache budget and, at the 68 KB/s
        openslr has been measured at, over three hours.

        The LM **training text** is skipped for a different reason and is
        named separately so the two cannot be confused: the n-grams are
        skipped because this run decodes with a smaller one, while the
        text is skipped because **no stage of the recipe reads it at
        all**. It exists for training a neural language model to rescore
        with, which is a separate lane and a separate 1,437MiB.
        """
        skipped = set(download.LM_FILES) - set(download.NEEDED_LM_FILES)
        assert skipped == {
            "3-gram.arpa.gz",
            "3-gram.pruned.1e-7.arpa.gz",
            download.LM_TEXT,
        }
        saved = sum(download.LM_FILES[name] for name in skipped)
        assert saved > 700 * 2**20

    def test_the_training_text_is_not_an_n_gram(self):
        """
        `--all-lms` restores Kaldi's behaviour, which fetched three models
        and no training text. Sweeping the corpus in with it would make a
        flag documented as 815MB fetch 2.2GB, so it is excluded there and
        asked for by `--lm-text` alone.
        """
        assert download.LM_TEXT in download.LM_FILES
        assert download.LM_TEXT not in download.LM_LINKS, (
            "the training text has a symlink, which would make it look "
            "like a model `format_lm.sh` could be pointed at"
        )
        assert download.LM_TEXT not in download.NEEDED_LM_FILES

    def test_the_training_text_is_asked_for_on_its_own(self, monkeypatch):
        asked = {}
        monkeypatch.setattr(download, "fetch_part", lambda *a, **k: True)
        monkeypatch.setattr(
            download,
            "fetch_lms",
            lambda corpus, url, lm_dir, names: asked.setdefault("names", set(names))
            is None
            or True,
        )
        base = [
            "--corpus",
            "c",
            "--data-url",
            "d",
            "--lm-url",
            "u",
            "--lm-dir",
            "l",
            "--parts",
        ]
        assert download.main(base + ["--lm-text"]) == 0
        assert download.LM_TEXT in asked["names"]

        asked.clear()
        assert download.main(base + ["--all-lms"]) == 0
        assert download.LM_TEXT not in asked["names"], (
            "--all-lms fetched the 1,437MiB training corpus, which it is "
            "documented not to"
        )

    @pytest.mark.parametrize(
        "flags, expected",
        (
            ([], set(download.NEEDED_LM_FILES)),
            (
                ["--all-lms"],
                set(download.LM_FILES) - {download.LM_TEXT},
            ),
            (["--lms", "tgsmall"], set(download.NEEDED_LM_FILES)),
            (["--lms", "tgmed"], set(download.files_for(("tgmed",)))),
            (
                ["--lms", "tgsmall", "tgmed"],
                set(download.files_for(("tgsmall", "tgmed"))),
            ),
        ),
    )
    def test_main_fetches_exactly_that_set(
        self, tmp_path, monkeypatch, flags, expected
    ):
        """
        The constants above say what *should* be fetched; this says what
        `main` does fetch. Without it, a `main` that ignored
        `NEEDED_LM_FILES` passed every other test in this class -- the
        mutation survived, which is the same shape as checking a recipe
        passes a flag without checking the script forwards it.
        """
        asked = {}
        monkeypatch.setattr(
            download,
            "fetch_lms",
            lambda corpus, url, lm_dir, names: asked.setdefault("names", set(names))
            is not None
            or True,
        )
        monkeypatch.setattr(download, "fetch_part", lambda *a: True)
        assert (
            download.main(
                [
                    "--corpus",
                    str(tmp_path / "corpus"),
                    "--data-url",
                    "u",
                    "--lm-url",
                    "v",
                    "--lm-dir",
                    str(tmp_path / "lm"),
                    "--parts",
                    "dev-clean-2",
                ]
                + flags
            )
            == 0
        )
        assert asked["names"] == expected

    def test_asking_for_a_bigger_model_costs_what_it_is_worth(self):
        """
        **The point of `--lms`, as arithmetic.** The flag it replaces was
        all-or-nothing, so decoding with `tgmed` -- 34MB, worth 1.27
        points of WER, measured -- fetched the whole 815MB, including the
        759MB `tglarge` that *cannot be used*: the unpruned 3-gram
        exceeds a 16GiB runner for Kaldi's `fstdeterminizestar` and for
        our graph build alike. So the upgrade was priced at the cost of
        an archive nothing can open.
        """
        cost = {
            suffix: sum(download.LM_FILES[n] for n in download.files_for((suffix,)))
            for suffix in download.LM_SUFFIXES
        }
        everything = sum(download.LM_FILES.values())
        # tgmed is the affordable upgrade and all-or-nothing was not.
        assert cost["tgmed"] < 45 * 2**20
        assert everything - cost["tgmed"] > 700 * 2**20
        # And tglarge is dear enough that it has to be asked for by name.
        assert cost["tglarge"] > 700 * 2**20

    def test_the_suffixes_come_from_the_link_table(self):
        """
        Derived rather than listed, because two tables of one mapping is
        how the two come to disagree -- and what they would disagree
        about is which grammar a reported WER was measured against.
        """
        assert set(download.LM_SUFFIXES) == {"tgsmall", "tgmed", "tglarge"}
        for suffix in download.LM_SUFFIXES:
            assert download.arpa_for(suffix) in download.LM_FILES

    def test_every_request_includes_the_lexicon_and_the_vocabulary(self):
        # They are not a grammar and every run needs them: prepare_dict
        # reads the lexicon and its guard checks the vocabulary.
        for suffix in download.LM_SUFFIXES:
            assert set(download.LM_ALWAYS) <= set(download.files_for((suffix,)))

    def test_an_unknown_suffix_is_refused_rather_than_ignored(self, tmp_path):
        # argparse's `choices`, asserted: a typo that fetched the default
        # would decode against a grammar nobody chose.
        with pytest.raises(SystemExit):
            download.main(
                [
                    "--corpus",
                    str(tmp_path / "c"),
                    "--data-url",
                    "u",
                    "--lm-url",
                    "v",
                    "--lm-dir",
                    str(tmp_path / "lm"),
                    "--parts",
                    "--lms",
                    "tgmedium",
                ]
            )

    def test_the_recipe_reads_exactly_one_model_and_it_is_its_default(self):
        """
        **The premise of the paragraph above, and it has now fired once
        as designed.** It used to assert that `tgsmall` alone was read
        and that `tgmed` and `tglarge` appeared nowhere outside a
        comment, with its own docstring saying "if a stage ever reads
        `tgmed` or `tglarge`, this fails and the default has to change".
        The default did change -- to `tgmed`, worth 1.27 points on the
        same checkpoint -- so the test did its job and what it asserted
        then became wrong.

        What survives is the property it was really protecting: every
        stage reads **one** grammar, named by one variable, so the
        fetch, Kaldi's `G` and our ARPA cannot diverge. A literal
        suffix on a path is what would break that, whichever suffix it
        is.
        """
        body = (RECIPE / "run.sh").read_text()
        default = re.search(r"^lm=(\S+)$", body, re.M)
        assert default, "the recipe has no lm default"
        assert default.group(1) in download.LM_SUFFIXES, default.group(1)
        for suffix in download.LM_SUFFIXES:
            for line in body.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or stripped == f"lm={suffix}":
                    continue
                assert (
                    f"lm_{suffix}" not in line and f"test_{suffix}" not in line
                ), f"a literal {suffix} path: {stripped}"

    def test_every_link_names_a_real_file(self):
        for name in download.LM_LINKS.values():
            assert name in download.LM_FILES

    def test_a_complete_part_is_not_fetched_again(self, tmp_path, monkeypatch):
        """
        The `.complete` sentinel is what stops a cached run paying for the
        download again, so it must short-circuit before `wget`.
        """
        called = []
        monkeypatch.setattr(download, "_wget", lambda *a: called.append(a) or True)
        part = tmp_path / "LibriSpeech" / "dev-clean-2"
        part.mkdir(parents=True)
        (part / ".complete").touch()
        assert download.fetch_part(tmp_path, "url", "dev-clean-2")
        assert called == []

    def test_an_unknown_part_is_refused(self, tmp_path):
        assert not download.fetch_part(tmp_path, "url", "train-other-500")

    def test_wget_is_given_the_scheme_less_url_unchanged(self, tmp_path, monkeypatch):
        """
        `run.sh` passes `www.openslr.org/resources/31` with no scheme,
        which `wget` resolves and `urllib` rejects. Asserting the argv is
        the lesson from `--compress`, which was put on the wrong binary
        and cost a nightly: the argument list is built in Python, so it
        can be pinned in tier 1 rather than in the run that pays for it.
        """
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            seen["kwargs"] = kwargs
            (tmp_path / "3-gram.pruned.3e-7.arpa.gz").write_bytes(b"")

            class Completed:
                returncode = 0

            return Completed()

        monkeypatch.setattr(subprocess, "run", fake_run)
        download.fetch_lms(
            tmp_path,
            "www.openslr.org/resources/11",
            tmp_path / "lm",
            ["3-gram.pruned.3e-7.arpa.gz"],
        )
        assert seen["argv"][0] == "wget"
        assert "--no-check-certificate" in seen["argv"]
        assert seen["argv"][-1] == (
            "www.openslr.org/resources/11/3-gram.pruned.3e-7.arpa.gz"
        )

    def test_wget_is_told_to_retry_a_transient_refusal(self, tmp_path, monkeypatch):
        """
        **openslr answers 503 under load, and `wget` does not retry a 5xx
        on its own.** On 23 December that took down two queued Kaggle GPU
        dispatches inside a second, before either had fetched a byte.
        `--tries` alone would not have saved them: `wget` treats a 5xx as
        a final answer unless `--retry-on-http-error` names it.

        Asserted on the argv for the reason the test above gives -- the
        list is built in Python, so it can be pinned here rather than in
        the run that pays for it.
        """
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            (tmp_path / "3-gram.pruned.3e-7.arpa.gz").write_bytes(b"")

            class Completed:
                returncode = 0

            return Completed()

        monkeypatch.setattr(subprocess, "run", fake_run)
        download.fetch_lms(
            tmp_path,
            "www.openslr.org/resources/11",
            tmp_path / "lm",
            ["3-gram.pruned.3e-7.arpa.gz"],
        )
        argv = seen["argv"]
        statuses = next(
            arg.split("=", 1)[1]
            for arg in argv
            if arg.startswith("--retry-on-http-error=")
        ).split(",")
        assert "503" in statuses, argv
        # **A 404 must not be retried.** A part that does not exist
        # should fail at once, not five times over -- the list is for
        # "come back later", not for "no such file".
        assert "404" not in statuses, argv
        assert any(arg.startswith("--tries=") for arg in argv), argv
        # The URL stays last, so the retry flags cannot displace it.
        assert argv[-1].endswith("3-gram.pruned.3e-7.arpa.gz"), argv

    def test_the_retry_waits_long_enough_to_be_worth_having(self):
        """
        **The claim beside these flags was wrong by a factor of twelve,
        and this is what stops that recurring.** It said "five tries 30
        seconds apart is at most two minutes of waiting"; `--waitretry`
        ramps from one second, so five tries waited 1 + 2 + 3 + 4 = ten
        seconds and never reached the ceiling. Measured on the
        dropout-0.3 dispatch of 23 December, which retried at 17:01:48,
        :50, :53 and :58 -- ten seconds -- while openslr was down for
        minutes.

        Asserted as arithmetic over the flags rather than as a restated
        number, which is the whole point: a comment and a constant kept
        in step by hand is this repository's most-repeated defect, and
        here the comment had already drifted.
        """
        assert download._retry_seconds() >= 120, download.RETRY_ARGS

    def test_the_wait_is_the_ramp_and_not_the_ceiling(self):
        """
        The paired half, so the test above cannot be satisfied by a
        function that returns the ceiling times the tries. Four tries at
        a ceiling of 30 is 1 + 2 + 3 = 6 seconds, not 120.
        """
        ramped = download._retry_seconds(("--tries=4", "--waitretry=30"))
        assert ramped == 6, ramped
        # And the ceiling does bind once the ramp reaches it.
        capped = download._retry_seconds(("--tries=5", "--waitretry=2"))
        assert capped == 1 + 2 + 2 + 2, capped

    def test_tar_is_not_verbose(self, tmp_path, monkeypatch):
        """
        A verbose extraction of `train-clean-5` is some 1,500 lines of the
        ~2MB live log budget that `.github/wgetrc` exists to protect.
        """
        archive = tmp_path / "dev-clean-2.tar.gz"
        archive.write_bytes(b"x" * download.PARTS["dev-clean-2"])
        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            (tmp_path / "LibriSpeech" / "dev-clean-2").mkdir(parents=True)

            class Completed:
                returncode = 0

            return Completed()

        monkeypatch.setattr(subprocess, "run", fake_run)
        assert download.fetch_part(tmp_path, "url", "dev-clean-2")
        assert seen["argv"][0] == "tar"
        assert "-v" not in "".join(seen["argv"])

    def test_a_known_but_unexpected_size_is_accepted(self, tmp_path, capsys):
        """
        Kaldi accepts an archive matching *any* known size, and that
        tolerance is kept deliberately: rejecting a good 332MB archive
        over a stale constant deletes it and re-downloads it, which is the
        most expensive possible way to be wrong. It warns instead.
        """
        path = tmp_path / "dev-clean-2.tar.gz"
        path.write_bytes(b"x" * download.PARTS["train-clean-5"])
        known = sorted(set(download.PARTS.values()))
        assert download._size_ok(path, download.PARTS["dev-clean-2"], known)
        assert "known size but not" in capsys.readouterr().err

    def test_an_unknown_size_is_rejected(self, tmp_path):
        path = tmp_path / "dev-clean-2.tar.gz"
        path.write_bytes(b"x" * 11)
        known = sorted(set(download.PARTS.values()))
        assert not download._size_ok(path, download.PARTS["dev-clean-2"], known)


class TestTheFetchHasSomewhereElseToAsk:
    """
    Five Kaggle dispatches have been lost to openslr answering 503, and
    retrying one host harder is what failed each time. These pin the
    fallback and, more importantly, pin what it must **not** do.
    """

    def _wget_that_fails(self, outcomes, tmp_path, monkeypatch):
        """
        Replace `subprocess.run` with one that answers per attempt.

        Arguments
        ---------
        outcomes: List[int]
            A return code per call, in order.
        tmp_path: Path
            Where a successful call writes its file.
        monkeypatch: pytest.MonkeyPatch
            The patcher.

        Returns
        -------
        List[str]
            The URL of each attempt, appended as it is made.
        """
        tried = []
        codes = list(outcomes)

        def fake_run(argv, **kwargs):
            tried.append(argv[-1])
            code = codes.pop(0) if codes else 0
            if code == 0:
                Path(argv[argv.index("-O") + 1]).write_bytes(b"")

            class Completed:
                returncode = code

            return Completed()

        monkeypatch.setattr(subprocess, "run", fake_run)
        return tried

    def test_a_refusal_is_retried_against_the_other_mirrors(
        self, tmp_path, monkeypatch
    ):
        """
        The failure this exists for: openslr refuses and the second host
        answers. Both dropout dispatches of 23 December died with the
        primary returning 503 to every try.
        """
        tried = self._wget_that_fails([1, 0], tmp_path, monkeypatch)
        assert download._wget(
            "www.openslr.org/resources/31/dev-clean-2.tar.gz",
            tmp_path / "dev-clean-2.tar.gz",
        )
        assert [download._host_of(url) for url in tried] == [
            "www.openslr.org",
            "openslr.elda.org",
        ], tried
        # The path is carried across unchanged; a mirror that was asked
        # for the wrong file would answer 404 and look like an outage.
        assert all(
            url.endswith("/resources/31/dev-clean-2.tar.gz") for url in tried
        ), tried

    def test_every_mirror_refusing_is_still_a_failure(self, tmp_path, monkeypatch):
        """
        The fallback must not turn an outage into a success. Stage 0
        treats a failed part as fatal, which is what makes a silent one
        expensive.
        """
        tried = self._wget_that_fails([1, 1, 1], tmp_path, monkeypatch)
        assert not download._wget(
            "www.openslr.org/resources/31/dev-clean-2.tar.gz",
            tmp_path / "dev-clean-2.tar.gz",
        )
        assert len(tried) == len(download.MIRRORS), tried

    def test_a_host_we_do_not_know_is_left_alone(self, tmp_path, monkeypatch):
        """
        **The safety of the whole change is here.** Substituting the host
        of any URL would mean a recipe pointed at another server quietly
        fetching from openslr -- a download that succeeds while answering
        a different question, which is this project's "wrong rather than
        broken" shape.
        """
        tried = self._wget_that_fails([1, 1, 1, 1], tmp_path, monkeypatch)
        assert not download._wget(
            "mirror.example.org/resources/31/dev-clean-2.tar.gz",
            tmp_path / "dev-clean-2.tar.gz",
        )
        assert tried == ["mirror.example.org/resources/31/dev-clean-2.tar.gz"], tried

    def test_the_first_host_asked_is_the_one_the_recipe_gave(
        self, tmp_path, monkeypatch
    ):
        """
        A mirror is a fallback and not a preference: a run that succeeds
        must have fetched from the URL `run.sh` passed, so the ordinary
        path is unchanged and only an outage takes a different one.
        """
        tried = self._wget_that_fails([0], tmp_path, monkeypatch)
        assert download._wget(
            "openslr.magicdatatech.com/resources/11/librispeech-lexicon.txt",
            tmp_path / "librispeech-lexicon.txt",
        )
        assert tried == [
            "openslr.magicdatatech.com/resources/11/librispeech-lexicon.txt"
        ], tried

    def test_the_scheme_survives_the_substitution(self):
        """
        `run.sh` passes no scheme and a developer may pass one; a
        substitution that dropped it would hand `wget` a relative path.
        """
        swapped = download._with_host(
            "https://www.openslr.org/resources/11/x.gz", "openslr.elda.org"
        )
        assert swapped == "https://openslr.elda.org/resources/11/x.gz"

    def test_a_host_repeated_in_the_path_is_not_rewritten(self):
        """
        Rebuilt from the parts rather than by `str.replace`, which would
        also rewrite a host appearing further along the path.
        """
        swapped = download._with_host(
            "www.openslr.org/mirrors/www.openslr.org/x.gz", "openslr.elda.org"
        )
        assert swapped == "openslr.elda.org/mirrors/www.openslr.org/x.gz"

    def test_no_mirror_is_listed_twice(self):
        """
        A duplicate would ask one host twice over and read as two hosts.
        """
        assert len(set(download.MIRRORS)) == len(download.MIRRORS)

    def test_the_recipes_own_host_is_the_first_mirror(self):
        """
        `run.sh` passes `www.openslr.org`, so that host must be in the
        list or the ordinary path would get no fallback at all -- the
        defect being fixed, surviving the fix.
        """
        run_sh = (RECIPE / "run.sh").read_text()
        assert "www.openslr.org" in run_sh
        assert download.MIRRORS[0] == "www.openslr.org"


class TestTheChainReachesALanguageDirectory:
    """
    The three scripts, `prepare-lang`, and no Kaldi -- run rather than
    reasoned about.

    This is the check that matters, because every other test here is a
    unit test and CLAUDE.md's record is that a green suite of stage-level
    tests says nothing about whether the pipeline runs: `make_fbank.py`
    not writing `utt2dur` left master unable to train for two commits
    while four test files covered stage 2.
    """

    def test_part_to_lang_with_no_kaldi(self, part, tmp_path):
        lm_dir = tmp_path / "lm"
        lm_dir.mkdir()
        (lm_dir / "librispeech-vocab.txt").write_text("WORD0\nWORD1\n")
        (lm_dir / "librispeech-lexicon.txt").write_text(
            "WORD0\tW ER1 D Z IY0\nWORD1\tW ER1 D W AH1 N\n"
        )

        data = tmp_path / "data" / "train"
        assert data_prep.main([str(part), str(data)]) == 0
        for name in ("wav.scp", "text", "utt2spk", "spk2utt", "spk2gender"):
            assert (data / name).is_file(), f"{name} was not written"

        dict_dir = tmp_path / "dict"
        assert prepare_dict.main([str(lm_dir), str(dict_dir)]) == 0

        lang = tmp_path / "lang"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "BenNevis.lm",
                "prepare-lang",
                "--position-dependent-phones",
                "true",
                "--sil-prob",
                "0.5",
                "--compile-fsts",
                "false",
                str(dict_dir),
                "<UNK>",
                str(lang),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr

        table = {
            line.split()[0]
            for line in (lang / "phones.txt").read_text().splitlines()
            if line.strip()
        }
        # The silence phone keeps its bare form and a non-silence phone
        # does not -- the suffix lists differ by one empty string. A
        # `nonsilence_phones.txt` without its bare base phones would
        # still produce a table, shorter, renumbering everything.
        assert {"SIL", "SIL_B", "SIL_S"} <= table
        assert "AH1_B" in table and "AH1" not in table
        assert (lang / "words.txt").is_file()
        assert (lang / "k2" / "L.fst.txt").is_file()
