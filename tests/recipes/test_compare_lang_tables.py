"""
Tests for `run/compare_lang_tables.py`.

Tier 1: it reads files and hashes them, so it needs nothing but the
standard library -- which is the point. The comparison it performs runs
in a nightly against real language directories, and the thing that
cannot wait for a nightly is whether the comparator can fail at all.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "BenNevis" / "run" / "compare_lang_tables.py"


@pytest.fixture(scope="module")
def tool():
    """
    The script, compiled from its source.

    Compiled rather than loaded through `SourceFileLoader`, for the
    reason `tests/kaggle/conftest.py` records: that loader validates
    `__pycache__` on the source's size and modification time, and a
    mutation that changes neither is served from stale bytecode. A
    suite that reports a pass against code that is no longer there is
    worse than no suite.
    """
    spec = importlib.util.spec_from_loader("compare_lang_tables", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(
        compile(SCRIPT.read_text(encoding="utf-8"), str(SCRIPT), "exec"),
        module.__dict__,
    )
    return module


def lang(root: Path, name: str, **files) -> Path:
    """A language directory holding the given files."""
    directory = root / name
    (directory / "k2").mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        (directory / path).write_text(text, encoding="utf-8")
    return directory


DEFAULTS = {
    "words.txt": "<eps> 0\nTHE 1\n",
    "phones.txt": "<eps> 0\nAH0_B 1\n",
    "k2/tokens.txt": "<blk> 0\nAH0 1\n",
    # The k2 variant's output side, which the comparator covers because
    # `build_graph` reads it. Absent from the first version of this
    # fixture, which is how six tests reported it missing the moment
    # `TABLES` grew -- a fixture that omits an input makes a code path
    # untestable, and this project has paid for that three times.
    "k2/phones.txt": "AH0 0\nSIL 1\n",
}


class TestItAgrees:
    def test_identical_directories_report_nothing(self, tool, tmp_path):
        ours = lang(tmp_path, "lang_ctc", **DEFAULTS)
        theirs = lang(tmp_path, "lang_test_tgmed_ctc", **DEFAULTS)
        assert tool.compare(ours, theirs) == []

    def test_the_exit_status_says_so(self, tool, tmp_path, capsys):
        lang(tmp_path, "lang_ctc", **DEFAULTS)
        lang(tmp_path, "lang_test_tgmed_ctc", **DEFAULTS)
        status = tool.main(
            [str(tmp_path / "lang_ctc"), str(tmp_path / "lang_test_tgmed_ctc")]
        )
        assert status == 0
        assert "identical" in capsys.readouterr().out


class TestItCanFail:
    """
    **The half that matters.** A comparator that passed on anything
    would license deleting Kaldi's decoding lane on no evidence, which
    is the same shape as the `G.fst` gate that skipped unconditionally
    and the CMVN test that would have become `apply(x) == apply(x)`.
    """

    @pytest.mark.parametrize("table", sorted(DEFAULTS))
    def test_a_differing_table_is_reported(self, tool, tmp_path, table):
        ours = lang(tmp_path, "lang_ctc", **DEFAULTS)
        changed = dict(DEFAULTS)
        changed[table] = DEFAULTS[table].replace(" 1\n", " 2\n")
        theirs = lang(tmp_path, "lang_test_tgmed_ctc", **changed)
        problems = tool.compare(ours, theirs)
        assert len(problems) == 1, problems
        assert table in problems[0]

    def test_a_single_renumbered_symbol_is_caught(self, tool, tmp_path):
        """
        The difference that would actually bite: a token table whose ids
        shift by one makes a checkpoint decode `<blk>` as a phone, which
        this project has already paid for once -- `k2/tokens.txt` was
        derived rather than read and every label came out shifted,
        failing inside `intersect_dense_pruned` with a message about
        state counts.
        """
        ours = lang(tmp_path, "lang_ctc", **DEFAULTS)
        shifted = dict(DEFAULTS, **{"k2/tokens.txt": "<blk> 1\nAH0 2\n"})
        theirs = lang(tmp_path, "lang_test_tgmed_ctc", **shifted)
        assert tool.compare(ours, theirs)

    @pytest.mark.parametrize("side", ("ours", "theirs"))
    def test_a_missing_table_is_a_problem_not_a_skip(self, tool, tmp_path, side):
        """
        A comparison that skipped what it could not find would pass most
        loudly when it had checked nothing.
        """
        present = lang(tmp_path, "present", **DEFAULTS)
        absent = lang(
            tmp_path,
            "absent",
            **{k: v for k, v in DEFAULTS.items() if k != "words.txt"},
        )
        ours, theirs = (present, absent) if side == "theirs" else (absent, present)
        problems = tool.compare(ours, theirs)
        assert problems and "words.txt" in problems[0]
        assert "missing" in problems[0]

    def test_the_exit_status_says_so(self, tool, tmp_path, capsys):
        lang(tmp_path, "lang_ctc", **DEFAULTS)
        lang(
            tmp_path,
            "lang_test_tgmed_ctc",
            **dict(DEFAULTS, **{"words.txt": "<eps> 0\n"}),
        )
        status = tool.main(
            [str(tmp_path / "lang_ctc"), str(tmp_path / "lang_test_tgmed_ctc")]
        )
        assert status == 1
        assert "disagree" in capsys.readouterr().err


class TestWhatItCompares:
    def test_it_compares_what_a_k2_decode_reads(self, tool):
        # Exactly the three files `decode_k2.py` takes from a language
        # directory. Comparing more would fail on `G.fst`, which is
        # Kaldi's and which our lane never reads; comparing fewer would
        # license the switch on less than the decode depends on.
        assert set(tool.TABLES) == {
            "words.txt",
            "phones.txt",
            "k2/tokens.txt",
            "k2/phones.txt",
        }

    def test_it_covers_every_file_the_decode_reads(self, tool):
        """
                **The premise, read off the code rather than restated.**

                The first version of this asserted `"Lang" in source` with an
                `or` beside it, which is not far off a tautology -- and it
                failed, because `decode_k2.py` does not go through `Lang` at
                all. Worth recording: a test written to confirm an assumption
                found the assumption wrong, and would have passed either way
                had the `or` been satisfied.

        What the decode really reads is `lang_dir / "words.txt"` and,
                through `build_graph`, `phones.txt`, `k2/tokens.txt` and
                `k2/phones.txt`. **This test found the fourth**: the comparator
                listed three, and `k2/phones.txt` -- the k2 variant's output
                side -- was missing, because `lang_dir / "k2" / "phones.txt"`
                is a two-part path that a naive scan reads as the directory
                `k2`. A comparison covering three files of four would have
                licensed deleting Kaldi's lane on less than the decode
                depends on.
        """
        import re

        names = set()
        for module in ("run/decode_k2.py", "decode/pipeline.py"):
            source = (REPO_ROOT / "BenNevis" / module).read_text(encoding="utf-8")
            # Two-part paths first, so `lang_dir / "k2" / "phones.txt"`
            # is read as one name rather than as the directory `k2` --
            # which is how the first version of this test missed
            # `k2/phones.txt` and found the comparator incomplete.
            pairs = re.findall(r'lang_dir / "([^"]+)" / "([^"]+)"', source)
            names |= {"/".join(pair) for pair in pairs}
            singles = set(re.findall(r'lang_dir / "([^"]+)"', source))
            names |= {
                name for name in singles if not any(name == pair[0] for pair in pairs)
            }
            # `lang_dir / args.variant / "tokens.txt"` -- the variant is
            # `k2` by default and is what `TABLES` records.
            if re.search(r'lang_dir / args\.variant / "tokens\.txt"', source):
                names.add("k2/tokens.txt")
        assert names, "no language-directory reads found; re-read this test"
        # `tool.TABLES` imported rather than scraped: the first version
        # regexed the comparator's source and picked up a path quoted
        # inside a *comment* -- the fourth prose-for-value collision in
        # this session. Do not regex what you can import.
        assert names == set(tool.TABLES), (
            f"the decode reads {sorted(names)} but the comparison covers "
            f"{sorted(tool.TABLES)}"
        )


class TestDiscovery:
    """
    The mode the nightly uses: find every topology the recipe built and
    compare each, with no topology list in the workflow.
    """

    @staticmethod
    def recipe(root: Path, lm: str, topos, **override) -> Path:
        directory = root / "recipe"
        for topo in topos:
            files = dict(DEFAULTS, **override.get(topo, {}))
            lang(directory / "data", f"lang_{topo}", **files)
            lang(directory / "data", f"lang_test_{lm}_{topo}", **DEFAULTS)
        return directory

    def test_it_finds_every_topology_the_recipe_built(self, tool, tmp_path):
        recipe = self.recipe(tmp_path, "tgmed", ("ctc", "2state", "mmictc-1"))
        found = tool.discover(recipe, "tgmed")
        assert [topo for topo, _, _ in found] == ["2state", "ctc", "mmictc-1"]
        for topo, ours, theirs in found:
            assert ours.name == f"lang_{topo}"
            assert theirs.name == f"lang_test_tgmed_{topo}"

    def test_a_topology_name_with_a_hyphen_survives(self, tool, tmp_path):
        # `mmictc-1` and `3state-skip-2` are real names, and a split on
        # the wrong separator would turn them into `mmictc` -- a
        # comparison of a directory that does not exist.
        recipe = self.recipe(tmp_path, "tgsmall", ("3state-skip-2",))
        found = tool.discover(recipe, "tgsmall")
        assert [topo for topo, _, _ in found] == ["3state-skip-2"]

    def test_it_ignores_another_grammars_directories(self, tool, tmp_path):
        recipe = self.recipe(tmp_path, "tgmed", ("ctc",))
        lang(recipe / "data", "lang_test_tgsmall_ctc", **DEFAULTS)
        assert [topo for topo, _, _ in tool.discover(recipe, "tgmed")] == ["ctc"]

    def test_comparing_nothing_is_a_failure(self, tool, tmp_path, capsys):
        """
        **This project's most-repeated defect, refused by construction.**
        The `G.fst` gate built a path that could not exist and skipped
        unconditionally; the graph gate reported `compared LG on 0
        sequences` and passed. A comparison that finds no work must fail
        rather than report success.
        """
        empty = tmp_path / "recipe"
        (empty / "data").mkdir(parents=True)
        assert tool.main(["--recipe", str(empty), "--lm", "tgmed"]) == 1
        assert "nothing" in capsys.readouterr().err

    def test_every_topology_is_compared_not_just_the_first(
        self, tool, tmp_path, capsys
    ):
        # A loop that returned on the first agreement would report
        # success having checked one of eight.
        recipe = self.recipe(
            tmp_path,
            "tgmed",
            ("ctc", "2state"),
            **{"2state": {"words.txt": "<eps> 0\nDIFFERENT 1\n"}},
        )
        assert tool.main(["--recipe", str(recipe), "--lm", "tgmed"]) == 1
        captured = capsys.readouterr()
        assert "2state" in captured.err
        # And the one that agreed is still reported, so a reader can see
        # the comparison covered both.
        assert "ctc" in captured.out

    def test_two_directories_still_work(self, tool, tmp_path):
        # The pair form is what a developer runs by hand; `--recipe` must
        # not have displaced it.
        ours = lang(tmp_path, "lang_ctc", **DEFAULTS)
        theirs = lang(tmp_path, "lang_test_tgmed_ctc", **DEFAULTS)
        assert tool.main([str(ours), str(theirs)]) == 0

    def test_one_directory_alone_is_refused(self, tool, tmp_path):
        ours = lang(tmp_path, "lang_ctc", **DEFAULTS)
        with pytest.raises(SystemExit):
            tool.main([str(ours)])
