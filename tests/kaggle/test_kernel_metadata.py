"""
The Kaggle kernels' metadata, and the traps it has already sprung.

Tier 1: JSON and a text file.

These kernels are not CI -- a pull request cannot block on a Kaggle run --
so what is testable here is the metadata and the shape of the script, not
the result. Both of the things pinned below have already gone wrong once,
which is the reason to pin them rather than trust them.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
KAGGLE = REPO_ROOT / "tools" / "kaggle"

#: Kaggle's placeholder. The real username is substituted into the copy
#: that is pushed, so it never lands in git.
PLACEHOLDER = "YOUR_KAGGLE_USERNAME"


def metadata_files():
    return sorted(KAGGLE.glob("*metadata.json"))


def load(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def slug(title: str) -> str:
    """
    The slug Kaggle derives from a title.

    Arguments
    ---------
    title: str
        The kernel's title.

    Returns
    -------
    str
        Lowercased, with runs of non-alphanumerics collapsed to hyphens,
        which is what the first push demonstrated it does.
    """
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def test_some_metadata_was_found():
    """A parametrised suite over an empty list passes."""
    assert metadata_files()


@pytest.mark.parametrize("path", metadata_files(), ids=lambda p: p.name)
class TestEveryKernel:
    def test_the_id_matches_the_slug_its_title_produces(self, path):
        """
        **Kaggle derives the slug from the title and ignores a mismatched
        id**, warning only that it "may result in surprising behavior".
        The yesno kernel was pushed with `bennevis-yesno-gpu` as its id
        and a title that slugs to `bennevis-yesno-on-a-gpu`; Kaggle
        created the latter, and a status call on the former failed with
        `Permission 'kernels.get' was denied` -- which reads like a
        private notebook rather than a wrong name.
        """
        data = load(path)
        assert data["id"].split("/")[-1] == slug(data["title"]), (
            f"{path.name}: id {data['id']!r} does not match the slug "
            f"{slug(data['title'])!r} that Kaggle derives from the title, so "
            f"it will create a kernel at the title's slug instead"
        )

    def test_the_username_is_not_committed(self, path):
        """The id carries an account name; the placeholder keeps it out."""
        assert load(path)["id"].startswith(PLACEHOLDER + "/")

    def test_the_code_file_exists(self, path):
        data = load(path)
        assert (
            KAGGLE / data["code_file"]
        ).is_file(), f"{path.name} names {data['code_file']}, which is not in {KAGGLE}"

    @pytest.mark.parametrize("flag", ("enable_gpu", "enable_internet"))
    def test_the_accelerator_and_network_are_on(self, path, flag):
        """
        Both are needed and both require phone verification on the
        account: the k2 CUDA wheel is downloaded at run time and the
        corpus is fetched in stage 0.
        """
        assert load(path)[flag] is True

    def test_it_is_a_script_rather_than_a_notebook(self, path):
        """
        Deliberate: the source is then a reviewable, diffable `.py` in the
        repository instead of JSON with outputs baked in, and the same
        file runs locally.
        """
        assert load(path)["kernel_type"] == "script"

    def test_it_is_private(self, path):
        assert load(path)["is_private"] is True


class TestTheSharedScript:
    """
    One script serves both kernels, with the recipe substituted at push
    time. Two near-identical files would drift, and the first yesno run
    already showed how little it takes for a kernel to test something
    other than what was intended -- it cloned `master` while the fix it
    needed was on a branch.
    """

    SCRIPT = KAGGLE / "train.py"

    def test_both_recipe_kernels_use_it(self):
        """
        The *recipe* kernels. `smoke.py` is a different kernel answering a
        different question -- does the stack run and agree with the CPU --
        and it deliberately trains nothing, so it is not a second copy of
        this script. The first version of this test asserted every kernel
        used `train.py` and failed on the smoke one, which was the test
        being wrong rather than the tree.
        """
        recipes = [p for p in metadata_files() if p.name != "kernel-metadata.json"]
        assert recipes, "no recipe kernel metadata found"
        used = {load(path)["code_file"] for path in recipes}
        assert used == {"train.py"}, (
            f"the recipe kernels reference {sorted(used)}; a second copy of "
            f"the script is how the two come to differ"
        )

    @pytest.mark.parametrize("name", ("RECIPE", "TOPOS", "MAX_EPOCHS", "BRANCH"))
    def test_the_substituted_constants_are_module_level(self, name):
        """
        The push copy rewrites these with `sed`, so each has to be a
        single assignment at the left margin. A renamed constant would
        make the substitution silently do nothing, and the kernel would
        run the wrong recipe while reporting the right one.
        """
        text = self.SCRIPT.read_text()
        matches = re.findall(rf"^{name} = .+$", text, re.M)
        assert len(matches) == 1, (
            f"{name} is assigned {len(matches)} times at the left margin; "
            f"the push-time substitution needs exactly one"
        )

    def test_it_reports_the_commit_it_got(self):
        """
        The first run failed on code that was not the code being tested,
        and the log named the branch nowhere.
        """
        text = self.SCRIPT.read_text()
        assert "git" in text and "--format=%h %s" in text

    def test_it_does_not_clone_into_the_published_directory(self):
        """
        `smoke.py` cloned into /kaggle/working, which Kaggle packages as
        the kernel's output -- so `kaggle kernels output` downloaded a git
        checkout instead of the log, and the log fetch then failed on a
        size mismatch.

        **This asserts the constant, not the file's text.** The first
        version searched the whole source for `/kaggle/working` and failed
        on the comment that explains why the directory is avoided: the
        fourth time in this repository that a scan for a name has matched
        prose rather than code, after `"G.fst" in name` matching
        `LG.fst.txt`, `--compile-fsts` reading as a binary called `fsts`,
        and `local/format_lms.sh` matching inside the comment that said it
        was no longer called.
        """
        text = self.SCRIPT.read_text()
        matches = re.findall(r'^CHECKOUT = "([^"]+)"$', text, re.M)
        assert len(matches) == 1, f"CHECKOUT is assigned {len(matches)} times"
        assert not matches[0].startswith("/kaggle/working"), (
            f"the checkout is at {matches[0]}, inside what Kaggle publishes "
            f"as the kernel's output"
        )
