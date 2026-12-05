"""
Tests for the determinisation scaling probe and its workflow.

Tier 1. The probe is a measurement rather than a gate, so what is pinned
here is the handful of things that would make the measurement wrong or
lose it:

**The pins must match tier 2's.** A figure taken against a different k2
or a different torch is not comparable with anything else in the project,
and `tests/docker/test_pins.py` already keeps the image and CI in step --
this adds the third copy to that chain.

**It must fetch no audio.** The probe reads no features and trains
nothing, so the 458MB corpus is pure cost; `--parts` with nothing after
it is what makes that possible, and the flag only accepts zero values
because `nargs` is `*`.

**It must not be able to fail a pull request**, and must not run on a
schedule: it is dispatch-only by design.

**And a row must survive the job.** Three measurements in this project
have been lost to a run that died with its results only in a log, so the
probe prints each row as it finishes and the upload is `always()`.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "determinize.yml"
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PROBE = REPO_ROOT / "tools" / "graph" / "determinize_probe.py"
DOWNLOAD = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "local" / "download.py"

yaml = pytest.importorskip("yaml")


def workflow():
    return yaml.safe_load(WORKFLOW.read_text())


def triggers(loaded):
    """
    `on:` is parsed as the boolean True by YAML 1.1, which is why this
    exists rather than a subscript.
    """
    return loaded[True] if True in loaded else loaded["on"]


class TestItIsADispatchOnlyMeasurement:
    def test_it_has_no_other_trigger(self):
        assert set(triggers(workflow())) == {"workflow_dispatch"}

    def test_it_is_not_scheduled(self):
        """
        A probe that may take hours and downloads a language model has no
        business on a schedule, and the scheduled nightly runs yesno.
        """
        assert "schedule" not in triggers(workflow())

    def test_it_cannot_fail_a_pull_request(self):
        for event in ("pull_request", "push"):
            assert event not in triggers(workflow())

    def test_it_takes_the_three_sizes_the_record_already_has(self):
        """
        2,000 / 8,000 / 32,000, so our column lands beside the
        `k2.determinize` growth figures in `compose_lg`'s docstring
        rather than beside nothing.
        """
        default = triggers(workflow())["workflow_dispatch"]["inputs"]["words"][
            "default"
        ]
        assert default.split() == ["2000", "8000", "32000"]


class TestThePinsMatchTierTwo:
    @staticmethod
    def versions(text):
        return {
            "torch": set(re.findall(r"torch==([0-9][^\s\"'\\]*)", text)),
            "k2": set(re.findall(r"k2==([0-9][^\s\"'\\]*)", text)),
        }

    def test_the_probe_pins_what_tier_two_pins(self):
        mine = self.versions(WORKFLOW.read_text())
        theirs = self.versions(CI.read_text())
        assert mine["torch"], "the probe pins no torch at all"
        assert mine["k2"], "the probe pins no k2 at all"
        assert mine["torch"] <= theirs["torch"], (mine, theirs)
        assert mine["k2"] <= theirs["k2"], (mine, theirs)

    def test_the_k2_pin_names_its_torch(self):
        """
        A k2 wheel is compiled against one exact torch, so a pin that did
        not name it could be satisfied by a wheel for another.
        """
        (k2_pin,) = self.versions(WORKFLOW.read_text())["k2"]
        (torch_pin,) = self.versions(WORKFLOW.read_text())["torch"]
        assert f"torch{torch_pin}" in k2_pin


class TestItFetchesNoAudio:
    def test_the_workflow_passes_parts_with_nothing(self):
        """
        The flag is last on its line with nothing after it, which is what
        "no parts" looks like.

        Read out of the **run steps**, not out of the file: the first
        line of this workflow mentioning `--parts` is the comment
        explaining why, and a scan that matched it would pass for a
        workflow that had stopped passing the flag. That is the third
        time a substring scan has found a command name inside a comment
        in this project.
        """
        steps = workflow()["jobs"]["probe"]["steps"]
        commands = "\n".join(
            line
            for step in steps
            for line in str(step.get("run", "")).splitlines()
            if not line.lstrip().startswith("#")
        )
        assert "--parts" in commands
        lines = [ln for ln in commands.splitlines() if "--parts" in ln]
        assert lines and all(ln.strip() == "--parts" for ln in lines), lines

    def test_the_download_accepts_zero_parts(self):
        """
        `nargs="*"`, not `"+"`. With `"+"` the flag demands a value and
        the job would fetch 458MB of audio it never opens.
        """
        tree = ast.parse(DOWNLOAD.read_text())
        found = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "attr", None) != "add_argument":
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            if node.args[0].value != "--parts":
                continue
            for keyword in node.keywords:
                if keyword.arg == "nargs":
                    found.append(keyword.value.value)
        assert found == ["*"], found

    def test_it_asks_for_the_lexicon_and_the_small_three_gram(self):
        text = WORKFLOW.read_text()
        assert "corpus/librispeech-lexicon.txt" in text
        assert "lm_tgsmall.arpa.gz" in text


class TestAMeasurementSurvivesTheJob:
    def test_the_upload_is_unconditional(self):
        steps = workflow()["jobs"]["probe"]["steps"]
        upload = [s for s in steps if "upload-artifact" in str(s.get("uses", ""))]
        assert upload, "nothing uploads the measurements"
        assert upload[0].get("if") == "always()"

    def test_the_probe_prints_each_row_as_it_finishes(self):
        """
        Not a table at the end. The largest size is the one that may not
        fit, and a job killed at its ceiling would otherwise take every
        row with it.
        """
        text = PROBE.read_text()
        assert "print(format_row(row), flush=True)" in text

    def test_the_probe_writes_its_json_as_it_goes(self):
        text = PROBE.read_text()
        body = text[text.index("def main(") :]
        # The write is inside the loop over sizes, not after it.
        assert body.index("args.out.write_text") < body.index("if not any(")

    def test_the_run_step_tees_so_the_log_is_an_artefact(self):
        steps = workflow()["jobs"]["probe"]["steps"]
        run = [s for s in steps if "determinize_probe.py" in str(s.get("run", ""))]
        assert run, "nothing runs the probe"
        assert "tee artefacts/determinize.log" in run[0]["run"]

    def test_the_run_step_sets_pipefail_before_the_tee(self):
        """
        Without it the pipeline's status is tee's, which is the shell
        detail that left the graph gate unable to fail twice.
        """
        steps = workflow()["jobs"]["probe"]["steps"]
        run = [s for s in steps if "determinize_probe.py" in str(s.get("run", ""))][0]
        assert "set -eo pipefail" in run["run"]


class TestTheProbeRefusesToMeasureNothing:
    def test_it_fails_when_nothing_was_determinised(self):
        """
        The `compared == 0` rule, which is how the `G.fst` gate in #41
        came to be a test that could not fail.
        """
        text = PROBE.read_text()
        assert 'logging.error("nothing was determinised' in text

    def test_it_records_which_words_it_chose(self):
        """
        The historical table gives arc counts without saying which words
        they were measured on, so it is not reproducible. The rule is
        written down here and the chosen count is in the output.
        """
        text = PROBE.read_text()
        assert "def most_probable_words" in text
        assert '"selected_words"' in text


class TestItDecodesWhatItFetches:
    """
    **The second site of the defect that cost a 60-epoch run, and this
    one is currently correct.**

    `tools/kaggle/train.py` asked `decode_k2.py` for
    `data/local/lm/lm_tgsmall.arpa.gz` as a literal while the recipe's
    stage 0 had moved to fetching `tgmed` alone, so a run trained in
    full and died in its scoring decode on `FileNotFoundError`. This
    workflow holds the same shape -- a `--arpa lm_<suffix>.arpa.gz` and,
    sixteen lines above it, the fetch that has to provide it -- and is
    self-consistent only because its `download.py` call passes no
    `--lms` and so takes that script's own default.

    That makes it *coupled to a default two files away*, which is
    exactly as fragile as the case that broke. It is pinned here rather
    than rewritten because the probe is deliberately independent of the
    recipe's decoding grammar: it measures determinisation scaling, and
    the smaller model is the right one for a probe. What must not drift
    is the pair.
    """

    def test_the_arpa_it_reads_is_the_one_its_download_step_provides(self, tmp_path):
        import importlib.util
        import re

        workflow = WORKFLOW.read_text(encoding="utf-8")
        arpa = re.search(r"--arpa\s+data/local/lm/lm_(\w+)\.arpa\.gz", workflow)
        assert arpa, "the probe passes no --arpa"

        # What the fetch provides: an explicit --lms if the step names
        # one, otherwise download.py's own default.
        named = re.search(r"download\.py[^\n]*(?:\n[^\n]*)*?--lms\s+([\w ]+)", workflow)
        if named:
            provided = set(named.group(1).split())
        else:
            spec = importlib.util.spec_from_file_location(
                "dl",
                REPO_ROOT
                / "egs"
                / "mini_librispeech"
                / "asr"
                / "local"
                / "download.py",
            )
            download = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(download)
            # **Derived from behaviour, not restated.** The first
            # version of this test wrote `["tgsmall"]` here, which is a
            # copy of download.py's default and so the very defect the
            # class is about. Driving `main` with the fetch stubbed asks
            # the script which files it wants, and `arpa_for` maps those
            # back to suffixes.
            asked = {}
            download.fetch_lms = (
                lambda corpus, url, lm_dir, names: asked.setdefault("names", set(names))
                is not None
                or True
            )
            download.fetch_part = lambda *a: True
            assert (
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
                    ]
                )
                == 0
            )
            provided = {
                suffix
                for suffix in download.LM_SUFFIXES
                if download.arpa_for(suffix) in asked["names"]
            }
            assert provided, "download.py's default fetches no grammar"

        assert arpa.group(1) in provided, (
            f"the probe decodes against lm_{arpa.group(1)} while its "
            f"download step provides {sorted(provided)}"
        )
