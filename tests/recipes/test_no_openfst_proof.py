"""
The wiring of the no-OpenFST proof.

**What this exists to stop is a proof that cannot fail.** The claim is
that `--kaldi_decode false` leaves the recipe needing no OpenFST, and
the honest way to establish it is to make the binaries unavailable and
see whether anything reaches for them -- the technique
`tests/decode/test_pipeline.py` already uses for k2. A proof of that
shape has three ways of being vacuous, and each is pinned here:

- the shadowing could replace nothing, so nothing could fail;
- the stubs could be shadowed *themselves*, which is what a `PATH`
  approach would have suffered, `path.sh` prepending Kaldi's own
  `openfst/bin`;
- the log could be absent and read as empty.

Tier 1: it reads two shell scripts and a workflow.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SHADOW = REPO_ROOT / ".github" / "shadow-openfst.sh"
RUNNER = REPO_ROOT / ".github" / "no-openfst-run.sh"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"

needs_shell = pytest.mark.skipif(
    os.name == "nt", reason="needs a POSIX shell; bash on Windows is WSL"
)


def decode_steps():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["decode"]["steps"]


def step(fragment):
    for candidate in decode_steps():
        if fragment in (candidate.get("name") or ""):
            return candidate
    raise AssertionError(f"no decode step named like {fragment!r}")


class TestTheShadowingCanFail:
    @needs_shell
    def test_it_replaces_every_copy(self, tmp_path):
        """
        Every copy, not the first on `PATH`: Kaldi builds some binaries
        into more than one directory, and a proof that shadowed one of
        two would be the vacuous kind.
        """
        root = tmp_path / "kaldi"
        for where in ("tools/openfst/bin", "src/bin"):
            (root / where).mkdir(parents=True)
            target = root / where / "fstprint"
            target.write_text("#!/bin/bash\necho REAL\n", encoding="utf-8")
            target.chmod(0o755)
        log = tmp_path / "shadow.log"
        assert (
            subprocess.run(
                ["bash", str(SHADOW), str(root), str(log)],
                capture_output=True,
                text=True,
            ).returncode
            == 0
        )
        for where in ("tools/openfst/bin", "src/bin"):
            out = subprocess.run(
                [str(root / where / "fstprint")], capture_output=True, text=True
            )
            assert out.returncode == 1, where
            assert "REAL" not in out.stdout, f"{where} still runs the real one"
        assert log.read_text(encoding="utf-8").count("fstprint") == 2

    @needs_shell
    def test_shadowing_nothing_is_a_failure(self, tmp_path):
        """
        This project's most-repeated defect, refused by construction: a
        gate that passes by finding no work. The `G.fst` gate skipped
        unconditionally; the graph gate reported `compared LG on 0
        sequences` and passed.
        """
        empty = tmp_path / "kaldi"
        empty.mkdir()
        out = subprocess.run(
            ["bash", str(SHADOW), str(empty), str(tmp_path / "log")],
            capture_output=True,
            text=True,
        )
        assert out.returncode == 1
        assert "proves nothing" in out.stderr

    @needs_shell
    def test_a_stub_records_which_binary_was_wanted(self, tmp_path):
        # The log is what turns a failure into a diagnosis: "something
        # reached for OpenFST" is not useful; "fsttablecompose was
        # invoked" names the stage.
        root = tmp_path / "kaldi" / "tools" / "openfst" / "bin"
        root.mkdir(parents=True)
        for name in ("fsttablecompose", "decode-faster"):
            (root / name).write_text("#!/bin/bash\n", encoding="utf-8")
            (root / name).chmod(0o755)
        log = tmp_path / "shadow.log"
        subprocess.run(
            ["bash", str(SHADOW), str(tmp_path / "kaldi"), str(log)], check=True
        )
        subprocess.run([str(root / "decode-faster")], capture_output=True)
        assert log.read_text(encoding="utf-8").strip() == "decode-faster"


class TestItDoesNotRelyOnPath:
    def test_the_binaries_are_replaced_rather_than_shadowed(self):
        """
        **`path.sh` prepends `$KALDI_ROOT/tools/openfst/bin` to `PATH`.**
        So a stub directory put at the front of `PATH` by the caller is
        overridden the moment the recipe sources it, and the proof would
        have passed while the real binaries were in use -- a gate that
        cannot fail. This asserts the premise against `path.sh` itself,
        so the reason stays true rather than remembered.
        """
        path_sh = (
            REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "path.sh"
        ).read_text(encoding="utf-8")
        exported = [
            line
            for line in path_sh.splitlines()
            if "export PATH=" in line and "openfst" in line
        ]
        assert exported, "path.sh no longer puts OpenFST on PATH; re-read this"
        for line in exported:
            before, _, after = line.partition("$PATH")
            assert "openfst" in before, (
                "path.sh appends OpenFST rather than prepending it, so a "
                "PATH-based proof would now work and this one is "
                "unnecessarily heavy"
            )
        # And the script must not be a PATH trick.
        shadow = SHADOW.read_text(encoding="utf-8")
        assert "mv " in shadow, "the shadowing no longer replaces the binary"


class TestTheWorkflowWiring:
    def test_the_input_exists_and_defaults_off(self):
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        triggers = workflow[True] if True in workflow else workflow["on"]
        inputs = triggers["workflow_dispatch"]["inputs"]
        assert "no_openfst" in inputs
        assert inputs["no_openfst"]["default"] == ""

    def test_the_two_decode_steps_are_mutually_exclusive(self):
        ordinary = step("Decode and align")["if"]
        proof = step("Decode with no OpenFST")["if"]
        assert "env.NO_OPENFST != 'true'" in ordinary
        assert "env.NO_OPENFST == 'true'" in proof

    def test_the_proof_passes_the_flag_explicitly(self):
        """
        Rather than relying on the default. The point of the run is that
        the lane is skippable, and a default that had silently changed
        would make it pass for the wrong reason.
        """
        runner = RUNNER.read_text(encoding="utf-8")
        assert "--kaldi_decode false" in runner

    def test_the_kaldi_gates_stand_aside(self):
        """
        They invoke the shadowed binaries **on purpose** -- the capture
        needs `fstprint`, the lang gate runs Kaldi's own
        `prepare_lang.sh` -- so a proof run that left them on would fail
        on them rather than on the recipe, and prove nothing about it.
        """
        for name in (
            "Capture the Kaldi reference",
            "Compare the Python language directory",
            "Compare the Python features",
            "Compare the language tables",
            "Compare the Python graphs",
        ):
            assert "env.NO_OPENFST != 'true'" in step(name)["if"], name

    def test_a_missing_log_fails_rather_than_passes(self):
        body = step("Check that nothing reached for OpenFST")["run"]
        assert "proves nothing about OpenFST" in body
        assert "always()" in step("Check that nothing reached for OpenFST")["if"]

    def test_the_check_runs_the_scripts_that_are_checked_in(self):
        # Not an inline `bash -c`: the shadowing and the recipe share one
        # container, and multi-line shell in YAML is where this
        # repository's worst defects have lived.
        body = step("Decode with no OpenFST")["run"]
        assert ".github/no-openfst-run.sh" in body
        assert "artefacts/shadow.log" in body

    def test_both_scripts_are_executable_in_gits_index(self):
        """
        The mode a fresh clone gets, read from git rather than from this
        checkout: a Windows working tree reports 100666 for everything,
        and `run/make_fbank.py` once shipped without an execute bit.
        """
        out = subprocess.run(
            [
                "git",
                "ls-files",
                "-s",
                str(SHADOW.relative_to(REPO_ROOT)),
                str(RUNNER.relative_to(REPO_ROOT)),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip(), "the scripts are not tracked"
        for line in out.stdout.strip().splitlines():
            assert line.startswith("100755"), line


class TestTheClaimIsBounded:
    """
    **What the proof covers, and why it is not the whole recipe.**

    Stages 1 and 3 take `--compile-fsts auto`, which decides by
    `shutil.which` -- so a *stub* on PATH reads as "OpenFST is
    available", `auto` tries to compile, and the stub refuses. That
    failure would be the detection working rather than the recipe
    needing OpenFST, and **a proof that fails for a reason other than
    its claim is worse than no proof**: it would be read as the claim
    being false.

    So the run covers stages 6 to 10, which is exactly what
    `kaldi_decode` gates, and the stages before it are covered by the
    GPU lane running them with no Kaldi checkout at all. These tests
    pin the boundary so nobody widens it without meeting the reason.
    """

    def test_the_proof_starts_at_the_decode(self):
        body = step("Decode with no OpenFST")["run"]
        assert "--stage 6" in body, (
            "the proof run no longer starts at stage 6; if it now covers "
            "the preparation, read the note in no-openfst-run.sh about "
            "--compile-fsts auto first"
        )

    def test_auto_detection_is_by_which(self):
        """
        The premise, read off the code. If `auto` ever stops deciding by
        `shutil.which` -- say it tries and tolerates failure -- then a
        stub would no longer be mistaken for the real thing and the
        proof could widen.
        """
        source = (REPO_ROOT / "BenNevis" / "utils" / "openfst.py").read_text(
            encoding="utf-8"
        )
        assert "shutil.which" in source, (
            "OpenFST availability is no longer decided by which(); the "
            "proof's boundary may be able to move"
        )

    def test_the_recipe_leaves_compile_fsts_at_auto(self):
        """
        The other half of the premise: the recipe passes no
        `--compile-fsts` in stages 1 and 3, so the default applies. If a
        stage ever passed `false`, a stub could not be mistaken for the
        real thing there either.
        """
        import re

        text = (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
            encoding="utf-8"
        )
        commands = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("#")
        )
        passed = re.findall(r"--compile-fsts\s+(\S+)", commands)
        assert "false" not in passed, (
            f"a stage now passes --compile-fsts {passed}; the proof's "
            "boundary may be able to move"
        )
