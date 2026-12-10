"""
A relative path is compared and stored as POSIX, never as `str()`.

**This has broken tier 1 on Windows three times**, and CLAUDE.md names
all three: the reference manifest's file list, the recipe-name lookup
in the stage tests, and the parametrise ids that made the first two
hard to read. `Path.relative_to(...)` yields the *platform*
separator, so a literal like `"yesno/asr"` matches nothing on Windows
and a manifest keyed on forward slashes matches nothing either.

The rule was written down and then relied on being remembered, which
is how four fresh instances came to exist -- two parametrise ids and
two pathspecs handed to `git ls-files`. None of them was a live
failure: git for Windows tolerates a backslash pathspec, and an id is
cosmetic until something matches on it. That is exactly why a guard is
worth having rather than not: the rule's violations are silent until
the one that is not.

**It flags `str(x.relative_to(...))` and nothing else.** An f-string
interpolating a relative path into an assertion *message* is the same
conversion and is deliberately not flagged: the text is read by a
human looking at a failure, no comparison depends on it, and a scan
that reported those would need an exception list -- which is how
`test_only_kaldis_lane_reads_a_compiled_fst` came to be deleted rather
than maintained. Narrow and exact beats broad and negotiated.

The scan is `ast` rather than text, because this repository's
most-repeated test defect is a scan matching its own explanatory prose
-- seven times at the last count, and this module's docstring contains
the very string it looks for.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: Trees that are not ours. `tools/venv` and `tools/kaldi` are
#: installed rather than written, and `egs/` is a thicket of symlinks
#: into both -- the same reason the linters name each recipe file
#: rather than being pointed at the directory.
NOT_OURS = ("tools/venv", "tools/kaldi", ".git", "egs/", "build/")


def _sources():
    """Every Python file this repository is responsible for."""
    for path in sorted(REPO_ROOT.rglob("*.py")):
        relative = path.relative_to(REPO_ROOT).as_posix()
        if any(relative.startswith(prefix) for prefix in NOT_OURS):
            continue
        yield relative, path


def offenders(tree):
    """
    Every `str(<expr>.relative_to(...))` in a parsed module, as line
    numbers.

    Taken from the syntax tree, so a mention in a docstring, a comment
    or an error message is not a call -- which this module needs more
    than most, its own prose being full of the pattern.
    """
    found = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "str"
            and len(node.args) == 1
        ):
            continue
        inner = node.args[0]
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "relative_to"
        ):
            found.append(node.lineno)
    return found


class TestARelativePathIsPosix:
    def test_the_scan_reads_the_repository(self):
        """
        Paired with the property, because a walk that found no files
        would make it pass vacuously -- the shape the `G.fst` gate
        needed and the `idim` reader had.
        """
        names = [name for name, _ in _sources()]
        assert len(names) > 100, len(names)
        assert "BenNevis/core/lang.py" in names, names[:10]
        assert "tests/ci/test_posix_paths.py" in names, names[:10]

    def test_the_detector_finds_what_it_is_meant_to(self):
        """
        Paired the other way: a detector that matched nothing would
        make the property vacuous however many files it read. The
        second case is the one that matters -- this module's own
        docstring names `str(x.relative_to(...))` repeatedly, so a
        text scan would report itself.
        """
        caught = ast.parse("import pathlib\nx = str(p.relative_to(root))\n")
        assert offenders(caught) == [2]
        prose = ast.parse('"""Never write str(p.relative_to(root)) here."""\n')
        assert offenders(prose) == []
        allowed = ast.parse("y = p.relative_to(root).as_posix()\n")
        assert offenders(allowed) == []

    def test_no_source_converts_a_relative_path_with_str(self):
        """
        The property. `as_posix()` is the replacement in every case:
        it is what a manifest, a parametrise id and a pathspec all
        want, and it is identical to `str()` on the platforms where
        `str()` happened to work.
        """
        bad = []
        for name, path in _sources():
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):  # pragma: no cover
                continue
            bad += [f"{name}:{line}" for line in offenders(tree)]
        assert not bad, (
            "these convert a relative path with str(), which yields the "
            "platform separator and so breaks on Windows -- use "
            f".relative_to(...).as_posix(): {bad}"
        )
