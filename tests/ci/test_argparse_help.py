"""
Every `--help` must render, which means its percent signs must behave.

`argparse` **%-formats** a help string before printing it, so a bare
`%` followed by a letter is read as a conversion. `"6.3% of the arcs"`
therefore parses `% o` as an octal conversion with a space flag, and
`--help` raises `TypeError: %o format: an integer is required, not
dict` -- from the formatter, with a traceback through `argparse` that
names nothing in this repository.

That shipped in #135 and was found by adding the next flag beside it.
It is the cheapest possible defect to prevent and the easiest to miss,
because **nothing exercises a help string**: the recipes pass real
arguments, the tests pass real arguments, and `--help` is what a person
types once.

Static rather than a subprocess, so it is tier 1 and covers every entry
point including the ones that import torch, k2 or kaldiio.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: The conversions `argparse` itself documents, which a help string may
#: legitimately contain: it formats against a dict of the action's
#: attributes, so `%(default)s` and friends are the supported form.
ALLOWED = ("%(", "%%")


def python_files():
    """Every module in the package, plus the tools that take arguments."""
    roots = (REPO_ROOT / "BenNevis", REPO_ROOT / "tools", REPO_ROOT / "tests")
    # `tools/venv` holds the virtual environment, which is thousands of
    # third-party modules: walking it took this test from instant to
    # **42 seconds**, and tier 1's rule is that it stays instant. The
    # same trap `test_prepare_lang.py` records from the other direction,
    # where a function-scoped fixture rebuilt a 206,510-entry lexicon
    # four times.
    skip = {"__pycache__", "venv", "site-packages", "node_modules"}
    return sorted(
        path
        for root in roots
        if root.is_dir()
        for path in root.rglob("*.py")
        if not skip & set(path.parts)
    )


def help_strings():
    """
    Every literal `help=` passed to `add_argument`, with its location.

    Returns
    -------
    list of tuple
        `(path, line, text)`. Only literal strings are collected -- an
        f-string or a name is not something this check can read, and
        `test_the_scan_found_something` keeps the list from silently
        emptying.
    """
    found = []
    for path in python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover -- not expected in-tree
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", None)
            if name != "add_argument":
                continue
            for keyword in node.keywords:
                if keyword.arg != "help":
                    continue
                if isinstance(keyword.value, ast.Constant) and isinstance(
                    keyword.value.value, str
                ):
                    found.append(
                        (
                            path.relative_to(REPO_ROOT),
                            keyword.value.lineno,
                            keyword.value.value,
                        )
                    )
    return found


def test_the_scan_found_something():
    """
    A parametrised suite over an empty list passes, which is this
    repository's most-repeated defect -- and this scan is exactly the
    shape that goes quietly empty, since it depends on `add_argument`
    still being called by that name.
    """
    strings = help_strings()
    assert len(strings) > 20, f"only {len(strings)} help strings found"


def test_no_help_string_has_a_stray_percent():
    """
    The defect itself: `%` followed by anything but `(` or another `%`.
    """
    offenders = []
    for path, line, text in help_strings():
        index = 0
        while True:
            index = text.find("%", index)
            if index < 0:
                break
            if not text[index:].startswith(ALLOWED):
                offenders.append(
                    f"{path}:{line}: {text[max(0, index - 20):index + 20]!r}"
                )
                index += 1
                continue
            index += 2
    assert not offenders, (
        "argparse %-formats a help string, so these would raise when a "
        "user types --help:\n" + "\n".join(offenders)
    )
