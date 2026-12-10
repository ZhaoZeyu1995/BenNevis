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
    """
    **Why the stubs replace the binaries instead of shadowing `PATH`,
    established by running `path.sh` rather than by reading it.**

    The first design put a stub directory at the front of `PATH`. That
    is overridden the moment the recipe sources `path.sh`, which
    *prepends* `$KALDI_ROOT/tools/openfst/bin` -- so the proof would
    have passed while the real binaries were in use, a gate that cannot
    fail. Reading the source said so; the test below makes it a
    measurement, because a claim about shell precedence is exactly the
    kind this project has been wrong about before.
    """

    @needs_shell
    def test_path_sh_overrides_a_stub_on_path(self, tmp_path):
        """
        Builds a tree that satisfies `path.sh`'s own Kaldi test --
        `tools/config/common_path.sh` -- puts a stub ahead on `PATH`,
        sources the **real** `path.sh`, and asks which one wins.

        Two false starts are worth recording. `KALDI_ROOT` is set
        *unconditionally inside* `path.sh` from `$PWD/../../..`, so
        exporting it beforehand does nothing; and without
        `tools/config/common_path.sh` the script takes its no-Kaldi
        branch, where it does not prepend at all and the stub survives.
        Either mistake would have shown the stub winning and been read
        as "PATH shadowing is fine".
        """
        root = tmp_path / "tree"
        recipe = root / "egs" / "x" / "y"
        kaldi = root / "tools" / "kaldi"
        for directory in (
            recipe,
            kaldi / "tools" / "config",
            kaldi / "tools" / "openfst" / "bin",
            kaldi / "tools" / "sctk" / "bin",
            kaldi / "egs" / "wsj" / "s5" / "utils",
            tmp_path / "stub",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        (kaldi / "tools" / "config" / "common_path.sh").write_text(
            "# a stand-in\n", encoding="utf-8"
        )
        real = kaldi / "tools" / "openfst" / "bin" / "fstprint"
        real.write_text("#!/bin/bash\necho REAL\n", encoding="utf-8")
        real.chmod(0o755)
        stub = tmp_path / "stub" / "fstprint"
        stub.write_text("#!/bin/bash\necho STUB\n", encoding="utf-8")
        stub.chmod(0o755)

        source = (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "path.sh").read_text(
            encoding="utf-8"
        )
        (recipe / "path.sh").write_text(source, encoding="utf-8")

        script = "\n".join(
            [
                "set -e",
                f'export PATH="{tmp_path / "stub"}:$PATH"',
                "before=$(fstprint)",
                ". ./path.sh >/dev/null 2>&1",
                "after=$(fstprint)",
                'echo "${before} ${after}"',
            ]
        )
        out = subprocess.run(
            ["bash", "-c", script],
            cwd=recipe,
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stderr
        before, after = out.stdout.split()
        assert before == "STUB", "the stub was not ahead on PATH to begin with"
        assert after == "REAL", (
            "path.sh no longer overrides a stub on PATH, so the simpler "
            "PATH-based proof is available and this machinery can shrink"
        )

    def test_the_shadowing_replaces_the_file(self):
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
        ordinary = step("Prepare, decode and align")["if"]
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
                SHADOW.relative_to(REPO_ROOT).as_posix(),
                RUNNER.relative_to(REPO_ROOT).as_posix(),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip(), "the scripts are not tracked"
        for line in out.stdout.strip().splitlines():
            assert line.startswith("100755"), line


class TestTheClaimCoversEveryStage:
    """
    **The claim widened, and the thing that was blocking it was ours.**

    This proof used to cover stages 6 to 10 alone, because stages 1 and
    3 took `--compile-fsts auto`, which decides by `shutil.which`: a
    *stub* on PATH reads as "OpenFST is available", so `auto` would try
    to compile and the stub would refuse. The run would have failed on
    the detection rather than on the claim, and a proof that fails for
    the wrong reason reads as the claim being false.

    The compiled FSTs -- `L.fst`, `L_disambig.fst`, `T.fst` -- have
    exactly one consumer, `run/prepare_graph.sh`, which **is** Kaldi's
    lane. Nothing of BenNevis's reads one: training reads
    `k2/L.fst.txt`, the decode builds its graph in k2, and `Lang`'s
    `fstprint` fallback is reached only when `k2/L.fst.txt` is absent,
    which stage 3's `--lexicon` prevents. So the recipe now derives
    `compile_fsts` from `kaldi_decode` and asks for none when the lane
    is off -- which is what makes **every** stage free of OpenFST
    rather than only the decode.
    """

    def test_the_proof_runs_the_preparation_and_the_decode(self):
        """
        One invocation of the whole range bar the training, which is
        what `--skip_stages 5` is for: it was `--stop_stage 4` and then
        `--stage 6`, two calls that every flag had to reach.

        What this must pin is the *coverage* -- that the proof still
        runs the preparation stages and not the decode alone, since a
        stage of ours reading a compiled FST would surface there and
        nowhere else. So it asserts the training is the only thing left
        out: no `--stage` and no `--stop_stage` narrowing the range.
        """
        runner = RUNNER.read_text(encoding="utf-8")
        invocation = runner[runner.index("./run.sh") :]
        assert (
            "--skip_stages 5" in invocation
        ), "the proof no longer runs the whole range bar the training"
        for narrowing in ("--stage ", "--stop_stage "):
            assert narrowing not in invocation, (
                f"the proof narrows the range with {narrowing.strip()}, so "
                "it no longer covers every stage it claims to"
            )

    def test_the_ordinary_decode_step_stands_aside(self):
        """
        Otherwise the preparation would happen in an earlier step with
        the **real** binaries, and the proof would cover stages it had
        not run. That step prepares and decodes in one invocation now,
        so standing aside is one condition rather than two.
        """
        assert "env.NO_OPENFST != 'true'" in step("Prepare, decode and align")["if"]

    def test_the_recipe_asks_for_no_compiled_fsts_when_the_lane_is_off(self):
        """
        The change that made the widening possible, pinned in both
        directions: `false` with the lane off, and `auto` with it on so
        `prepare_graph.sh` still gets what it composes.
        """
        text = (REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh").read_text(
            encoding="utf-8"
        )
        commands = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("#")
        )
        assert "compile_fsts=false" in commands
        assert "compile_fsts=auto" in commands
        assert 'if [ "${kaldi_decode}" = "true" ]' in commands
        # And both stages take it, rather than one being left on `auto`.
        assert commands.count("--compile-fsts ${compile_fsts}") == 2, (
            "a preparation stage still decides for itself whether to " "compile FSTs"
        )

    def test_the_premise_is_guarded_by_the_run_rather_than_by_a_scan(self):
        """
        **The premise is that only Kaldi's lane reads a compiled FST,
        and the proof run is what enforces it -- not a test.**

        A static scan cannot tell a *write* from a *read*: `prepare.py`
        and `prepare_topo.py` name `L.fst` and `T.fst` because they
        compile them, and `compare_lang_tables.py` names `L.fst`
        because it diffs the two language directories when the lane is
        on. I wrote that scan, watched it flag all three as offenders,
        and deleted it -- a test whose false positives outnumber its
        findings teaches people to ignore it.

        What makes the premise safe is behavioural and already in place:
        with the lane off the recipe compiles no FSTs, so anything of
        ours that read one would fail on a missing file **in the proof
        run**. That is a stronger guard than a scan and it needs no
        list of exceptions.

        So this test pins only that the guard exists -- that the proof
        runs the preparation under the shadowed binaries, where such a
        read would surface.
        """
        runner = RUNNER.read_text(encoding="utf-8")
        assert "--skip_stages 5" in runner, (
            "the proof no longer runs the preparation, so a stage of ours "
            "reading a compiled FST would go unnoticed"
        )
        assert "--kaldi_decode false" in runner
