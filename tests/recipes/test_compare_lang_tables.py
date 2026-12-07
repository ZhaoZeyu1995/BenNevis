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
    # Alignment's two. `L.fst` is binary in a real directory; bytes are
    # bytes to a digest, so a short stand-in is honest here and the
    # nightly compares the real 33MB one.
    "k2/topo.yaml": "tokens:\n  - <blk>\n  - AH0\n",
    "L.fst": "0\t1\t1\t1\n1\n",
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
        # **Appended rather than substituted.** This was
        # `.replace(" 1\n", " 2\n")`, which silently did nothing for
        # `k2/topo.yaml` and `L.fst` -- neither contains that text -- so
        # the parametrised case compared two identical directories and
        # asserted a difference. A mutation that depends on the
        # fixture's content stops being a mutation the moment the
        # fixture grows.
        changed[table] = DEFAULTS[table] + "EXTRA\n"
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
    #: Alignment's two, which the decode does not read. `bin/align.py`
    #: builds `Lang(..., load_topo=True, load_lexicon=True)`:
    #: `load_topo` expands `k2/topo.yaml`, and the lexicon is reached
    #: through `L.fst` -- the one file both directories hold, which is
    #: what makes the comparison possible at all.
    ALIGNMENT = ("k2/topo.yaml", "L.fst")

    def test_the_decodes_reads_are_all_covered(self, tool):
        """
        Every file `decode_k2.py` takes from the language directory must
        be compared, or the switch #187 took rests on less than the
        decode depends on. A subset rather than equality now, because
        `TABLES` also carries alignment's inputs.
        """
        assert self.decode_reads() <= set(tool.TABLES), (
            f"the decode reads {sorted(self.decode_reads() - set(tool.TABLES))} "
            "which the comparison does not cover"
        )

    def test_alignments_reads_are_covered(self, tool):
        """
        **Why these two and not the other three.** `Lang` reaches the
        lexicon by one of three routes -- the `k2/L_inv.pt` cache, then
        `k2/L.fst.txt` in pure Python, then `fstprint L.fst` with a
        warning. `k2/L_inv.pt` is a cache this project writes, and
        `k2/L.fst.txt` exists in stage 3's directory and **not** in
        stage 4's, whose `prepare_topo.sh` call passes no `--lexicon`.
        So neither can be compared byte for byte across the two, and
        `L.fst` -- which both hold, copied from stage 1 -- is what makes
        the two routes provably one lexicon.
        """
        assert set(self.ALIGNMENT) <= set(tool.TABLES)

    def test_no_table_is_compared_that_nothing_reads(self, tool):
        """
        The other direction, so `TABLES` cannot grow an entry no
        consumer wants -- which would fail a comparison for a file
        BenNevis does not care about and teach everyone to loosen the
        gate.
        """
        extra = set(tool.TABLES) - self.decode_reads() - set(self.ALIGNMENT)
        assert not extra, f"compared but read by nothing: {sorted(extra)}"

    def test_alignment_goes_through_lang_with_both_loads(self):
        """
        The premise of `ALIGNMENT`, read off the code. If `align.py`
        stops loading the topology or the lexicon, or starts reading a
        file directly, these two entries are no longer what it needs.
        """
        source = (REPO_ROOT / "BenNevis" / "bin" / "align.py").read_text(
            encoding="utf-8"
        )
        assert "load_topo=True" in source, "align.py no longer loads a topology"
        assert "load_lexicon=True" in source, "align.py no longer loads a lexicon"

    @staticmethod
    def decode_reads():
        """
        Every language-directory file `decode_k2.py` and `pipeline.py`
        read, found with `re` over their source.

        Two-part paths first, so `lang_dir / "k2" / "phones.txt"` is one
        name rather than the directory `k2` -- which is how the first
        version of this missed `k2/phones.txt` and found the comparator
        incomplete.
        """
        import re

        names = set()
        for module in ("run/decode_k2.py", "decode/pipeline.py"):
            source = (REPO_ROOT / "BenNevis" / module).read_text(encoding="utf-8")
            pairs = re.findall(r'lang_dir / "([^"]+)" / "([^"]+)"', source)
            names |= {"/".join(pair) for pair in pairs}
            singles = set(re.findall(r'lang_dir / "([^"]+)"', source))
            names |= {
                name for name in singles if not any(name == pair[0] for pair in pairs)
            }
            if re.search(r'lang_dir / args\.variant / "tokens\.txt"', source):
                names.add("k2/tokens.txt")
        assert names, "no language-directory reads found; re-read this test"
        return names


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
