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
    (directory / "phones").mkdir(parents=True, exist_ok=True)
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
    # Read by every `Lang`, so by prediction and training too, not just
    # alignment. One line per word, the word repeated, then its phones.
    "phones/align_lexicon.int": "1 1 2 3\n",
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

    def test_context_dependent_tokens_excuse_their_own_table_alone(
        self, tool, tmp_path
    ):
        """Kaldi's stage builds no such tokens, and every other table's copy."""
        changed = {"k2/tokens.txt": "<blk> 0\nSIL/AH0 1\n", "k2/context.json": "{}"}
        theirs = lang(tmp_path, "theirs", **DEFAULTS)
        ours = lang(tmp_path, "ours", **dict(DEFAULTS, **changed))
        assert tool.compare(ours, theirs) == []
        changed["phones.txt"] = "<eps> 0\nAH0_E 1\n"
        ours = lang(tmp_path, "ours", **dict(DEFAULTS, **changed))
        (problem,) = tool.compare(ours, theirs)
        assert problem.startswith("phones.txt")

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

    #: Read by `Lang.__init__` whatever its flags, so by prediction and
    #: training as well as alignment -- which is why it is its own
    #: group rather than part of `ALIGNMENT`. `load_align_lexicon()`
    #: runs unconditionally, and the first version of `TABLES` missed
    #: it entirely.
    EVERY_LANG = ("phones/align_lexicon.int",)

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
        extra = (
            set(tool.TABLES)
            - self.decode_reads()
            - set(self.ALIGNMENT)
            - set(self.EVERY_LANG)
        )
        assert not extra, f"compared but read by nothing: {sorted(extra)}"

    def test_every_unconditional_lang_read_is_covered(self, tool):
        """
        **`Lang.__init__` reads four files whatever its flags, and the
        first version of this comparison covered three.**

        `load_align_lexicon()` runs unconditionally, so
        `phones/align_lexicon.int` is read by prediction and training as
        well as alignment -- and #189 switched alignment to stage 3's
        directory on a comparison that did not include it. CLAUDE.md
        already named it as the under-gated file: "the one file the
        *training* path reads is ungated on the one corpus that could
        gate it", because mini-librispeech's capture holds the
        dictionary and not this.

        So the set is read off `lang.py` rather than listed here. A
        fifth unconditional read would fail this rather than be switched
        over unnoticed.
        """
        import ast

        source = (REPO_ROOT / "BenNevis" / "core" / "lang.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        init = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        # `os.path.join(lang_dir, "a", "b")` -> "a/b", for the joins that
        # are not inside an `if`.
        guarded = {
            id(inner)
            for node in ast.walk(init)
            if isinstance(node, ast.If)
            for inner in ast.walk(node)
        }
        names = set()
        for node in ast.walk(init):
            if id(node) in guarded:
                continue
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "join"
            ):
                parts = [
                    arg.value
                    for arg in node.args[1:]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                ]
                if len(parts) == len(node.args) - 1 and parts:
                    names.add("/".join(parts))
        assert names, "no unconditional reads found; re-read this test"
        # `load_align_lexicon` is called from `__init__` but reads in its
        # own method, so add what that method takes.
        names |= set(self.EVERY_LANG)
        missing = names - set(tool.TABLES)
        assert not missing, (
            f"`Lang` reads {sorted(missing)} for every consumer and the "
            "comparison does not cover it"
        )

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


class TestTheNightlyUsesEachRecipesSuffix:
    """
    **Three scheduled nightlies failed because this was one literal.**

    The step passed `--lm ${LM:-tgmed}` whatever the recipe, and
    yesno's graph directories are `data/lang_test_tg_<topo>` -- suffix
    `tg`, hardcoded in its `run.sh`, with no `lm` option at all. So
    discovery looked for `data/lang_test_tgmed_*` under
    `egs/yesno/asr`, found none, and refused, which is what it is for:

        no data/lang_test_tgmed_* under egs/yesno/asr -- stage 4 has
        not run, so there is nothing to compare and that is a failure
        rather than a pass

    The comparison was right and the argument it was given was wrong.
    This is mini-librispeech's default used as though it were universal
    -- the defect #183 fixed for `--model`, where yesno trains `rnnp`
    and mini-librispeech `conformer`, and which this step did not learn
    from one commit later.

    So the suffix is per recipe, and these tests read each recipe's own
    `run.sh` for it rather than restating either value.
    """

    WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

    @staticmethod
    def recipe_suffix(recipe):
        """
        The grammar suffix a recipe's stage 4 builds its graphs under.

        Read from an `lm=` default where the recipe has one, and from
        the `data/lang_test_<suffix>_${topo}` paths where it does not --
        yesno hardcodes `tg`, so there is no variable to read.
        """
        import re

        text = (REPO_ROOT / recipe / "run.sh").read_text(encoding="utf-8")
        declared = re.search(r"^lm=(\S+)$", text, re.M)
        if declared:
            return declared.group(1)
        literals = set(re.findall(r"data/lang_test_([A-Za-z0-9]+)_\$\{topo\}", text))
        assert len(literals) == 1, (
            f"{recipe} names {sorted(literals)} graph suffixes; the "
            "comparison cannot be given one value"
        )
        return literals.pop()

    @classmethod
    def step_body(cls):
        """The language-tables step's shell, from either job."""
        import yaml

        workflow = yaml.safe_load(cls.WORKFLOW.read_text(encoding="utf-8"))
        for job in workflow["jobs"].values():
            for step in job["steps"]:
                if "language tables" in (step.get("name") or ""):
                    return step["run"]
        raise AssertionError("no language-tables step found")

    @classmethod
    def step_suffixes(cls):
        """What the step's `case` block assigns per recipe."""
        import re

        return dict(
            re.findall(r"(egs/[\w/]+)\)\s*suffix=\"?([^\";\s]+)", cls.step_body())
        )

    def test_the_step_names_both_recipes(self):
        found = self.step_suffixes()
        assert set(found) == {"egs/yesno/asr", "egs/mini_librispeech/asr"}, found

    def test_each_suffix_is_that_recipes_own(self):
        for recipe, assigned in sorted(self.step_suffixes().items()):
            expected = self.recipe_suffix(recipe)
            # mini-librispeech's is overridable, so the step may name the
            # variable with that default rather than the bare value.
            acceptable = {expected, "${LM:-" + expected + "}"}
            assert assigned in acceptable, (
                f"the comparison gives {recipe} the suffix {assigned!r} "
                f"while its run.sh builds graphs under {expected!r}"
            )

    def test_an_unknown_recipe_is_refused(self):
        """
        A third recipe must fail loudly rather than inherit a suffix: the
        wrong one finds no pair, and this step is blocking, so it would
        fail anyway -- with a message about a missing directory instead
        of about a missing case.
        """
        body = self.step_body()
        assert "no graph suffix known" in body
        assert "exit 1" in body
