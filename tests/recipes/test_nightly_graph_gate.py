"""
Tests for the nightly's graph equivalence gate.

The gate compares the Python `LG` and `TLG` against Kaldi's inside a
recipe run, which is the only place both sides exist: mini-librispeech's
graphs are 138MB and 340MB, so the capture keeps their digests and not
their bytes, and the Python side needs a 3-gram model that is downloaded
rather than committed.

What these tests pin is the part that can drift silently. **The gate
rebuilds the lexicon, so its settings must match the recipe's
`prepare_lang.sh` call** -- exactly the trap already recorded for stage
10, where `--sil_prob` and `--position_dependent_phones` getting out of
step builds a lexicon that is *wrong rather than broken*: the graph
composes, the comparison runs, and it compares the Python graph against a
Kaldi graph built from a different lexicon. Both numbers would look
plausible. So the flags are read out of the workflow and out of the
recipe and checked against each other, rather than against a copy of
either.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
STEP = "Compare the Python graphs against Kaldi's"


def _steps():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    # Every job's steps, flattened. This was `(job,) = ...values()`, which
    # required the workflow to have exactly one job and so failed outright
    # when the nightly was split into `train` and `decode`. These tests
    # find their step by name, so which job holds it is not their subject.
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def _step(name):
    for step in _steps():
        if step.get("name") == name:
            return step
    raise AssertionError(f"no step named {name!r}")


class TestTheGateIsWired:
    def test_the_step_exists(self):
        assert _step(STEP)["run"]

    def test_it_runs_only_for_mini_librispeech(self):
        """
        yesno cannot answer the question: there our TLG is 11 states and
        33 arcs against Kaldi's 10 and 29 and the weights agree, because a
        four-word lexicon leaves the second pipeline nothing to compact.
        Running it on yesno would report success that means nothing.
        """
        condition = _step(STEP)["if"]
        assert "egs/mini_librispeech/asr" in condition

    def test_it_runs_even_when_the_recipe_failed(self):
        """
        The graphs are built in stage 4, long before training -- so a run
        that died in stage 5 still has graphs worth comparing, and that is
        the case this gate is cheapest to get from.
        """
        assert _step(STEP)["if"].startswith("always()")

    def test_it_runs_after_the_capture(self):
        names = [step.get("name") for step in _steps()]
        assert names.index("Capture the Kaldi reference") < names.index(STEP)

    def test_it_is_blocking(self):
        """
        It was not, for its first four runs, and the condition for
        changing that was one clean verdict on mini-librispeech. Run
        45567166522 gave it: our LG agreed with Kaldi's on all 24
        lexicon-drawn sequences within 0.0009765625 per arc. **A check
        that cannot fail the build is a report, not a gate**, so if this
        ever goes back to `continue-on-error` it should be a decision
        with a reason beside it.
        """
        assert "continue-on-error" not in _step(STEP), (
            "the gate has stopped being able to fail the build; say why "
            "in the step's comment and here"
        )

    def test_the_pipe_to_tee_cannot_swallow_a_failure(self):
        """
        The half of blocking that is easy to miss.

        The command ends in `| tee artefacts/graph-comparison.log`, so
        without `pipefail` the pipeline's status is tee's and a non-zero
        exit from the gate is discarded -- removing `continue-on-error`
        alone would have left a gate that still could not fail. This is
        the same shape as the `G.fst` gate that skipped unconditionally
        and the nightly summary whose `grep` failed a passing run: a
        shell detail deciding whether a check means anything.
        """
        run = _step(STEP)["run"]
        assert "| tee" in run, "if the tee has gone, this test can go too"
        first = run.strip().splitlines()[0]
        assert (
            "pipefail" in first
        ), f"pipefail must be set before the pipeline, not {first!r}"

    def test_both_halves_run(self):
        """
        `--skip-tlg` was taken for as long as the TLG half went through
        `prepare_output_probe`: run 45554380456 showed
        `k2.remove_epsilon` on the 43,263,880-arc TLG stopping the step
        inside a minute with no traceback, which is what a SIGKILL looks
        like. The half is a Dijkstra over (state, position) pairs now,
        which needs no epsilon removal at all, so the flag goes back to
        being an escape.

        The flag still exists, deliberately -- the TLG half is the
        expensive one and may yet have to come off. What this pins is
        that taking it is a decision someone writes a reason for, rather
        than the state the gate quietly sits in.
        """
        assert "--skip-tlg" not in _step(STEP)["run"], (
            "the TLG half is off again; say what it cost here and in the "
            "step's comment"
        )

    def test_the_comments_do_not_contradict_the_step(self):
        """
        They did. #86 made the gate blocking and added a paragraph saying
        so, but left the paragraph above it that said
        "`continue-on-error` deliberately ... **Turn this into a blocking
        gate once the cost is known**" -- in fact the whole comment block
        was there twice, the older copy first. Two comments disagreeing
        about whether a check can fail the build is worse than neither,
        because the stale one is the one a reader meets first and has no
        reason to doubt.

        Only the claims that have a machine-checkable counterpart are
        pinned: a comment promising `continue-on-error` while the step
        has none, and one asking for a change that has been made.
        """
        raw = WORKFLOW.read_text()
        before = raw[: raw.index(f"- name: {STEP}")]
        comments = before[before.rindex("\n\n") :]
        step = _step(STEP)
        if "continue-on-error" not in step:
            assert "continue-on-error` deliberately" not in comments, (
                "the comment says the step cannot fail the build and the "
                "step says otherwise"
            )
        assert "Turn this into a blocking gate" not in comments, (
            "that was done; a comment asking for a change already made "
            "reads as a change still outstanding"
        )


@pytest.fixture(scope="module")
def run_sh():
    """The recipe, so the gate's flags are checked against the source."""
    return RECIPE.read_text()


def _templatise(path, topo, run_sh):
    """
    Turn a concrete path from the workflow into the recipe's template.

    The recipe interpolates both the topology and `${lm}`, so a literal
    comparison fails the moment either becomes a variable while the
    coupling it checks still holds -- which is what happened when the
    language model became selectable. The `lm` default is read out of
    the recipe rather than restated here, because a second copy of it is
    exactly what these tests exist to prevent.
    """
    import re as _re

    match = _re.search(r"^lm=(\S+)", run_sh, _re.MULTILINE)
    assert match, "the recipe declares no lm"
    # The workflow names the model either as a literal or, since the
    # gate had to follow the dispatch input, as `${LM:-<default>}`. Both
    # mean the recipe's `${lm}`, so both normalise to it -- requiring
    # the literal would force the workflow to hardcode the default,
    # which is the coupling this test exists to prevent.
    path = path.strip('"').replace("${LM:-" + match.group(1) + "}", "${lm}")
    return path.replace(f"_{topo}", "_${topo}").replace(match.group(1), "${lm}")


class TestTheSettingsMatchTheRecipe:
    """
    The gate rebuilds the lexicon, so these must agree with the recipe or
    it compares against a lexicon Kaldi never built.
    """

    def test_the_silence_probability_matches(self, run_sh):
        gate = _step(STEP)["run"]
        match = re.search(r"--sil-prob\s+([0-9.]+)", gate)
        assert match, "the gate passes no --sil-prob"
        recipe = re.search(r"--sil_prob\s+([0-9.]+)", run_sh)
        assert recipe, "stage 10 passes no --sil_prob"
        assert match.group(1) == recipe.group(1)

    def test_position_dependence_matches(self, run_sh):
        gate = _step(STEP)["run"]
        assert ("--position-dependent-phones" in gate) == (
            "--position_dependent_phones" in run_sh
        )

    def test_the_graph_directory_matches(self, run_sh):
        """
        Stage 10 passes the *graph* directory where a language directory
        is expected, because `prepare_topo.sh` writes `tokens.txt` and
        `k2/` there. The gate has to do the same or it reads the wrong
        token table.
        """
        gate = _step(STEP)["run"]
        match = re.search(r"--graph-dir\s+(\S+)", gate)
        assert match, "the gate passes no --graph-dir"
        topo = re.search(r"--topo\s+(\S+)", gate)
        assert topo, "the gate passes no --topo"
        # The recipe writes the directory with the topology **and the
        # language model** interpolated, so the comparison substitutes
        # both rather than matching a literal -- a first version got the
        # topology wrong and a later change to `${lm}` caught it again on
        # the other variable. Each is resolved from the recipe rather
        # than restated, so neither can drift.
        template = _templatise(match.group(1), topo.group(1), run_sh)
        assert template in run_sh, (
            f"{match.group(1)} does not correspond to any graph directory "
            f"the recipe builds (looked for {template})"
        )

    @pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
    @pytest.mark.parametrize("dispatched", ["", "true", "false"])
    def test_it_compares_the_graph_stage_10_decodes_with(self, run_sh, dispatched):
        """An empty dispatch has to mean the recipe's own default here too."""
        import subprocess

        run = _step(STEP)["run"]
        start = run.index('determinise=""')
        block = run[start : run.index("fi\n", start) + 3]
        flag = subprocess.run(
            ["bash", "-euc", block + 'echo "${determinise}"'],
            env={"DETERMINISE_LG": dispatched, "PATH": os.environ["PATH"]},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        default = re.search(r"^determinise_lg=(\w+)$", run_sh, re.M).group(1)
        wanted = (dispatched or default) == "true"
        assert flag == ("--determinise-lg" if wanted else "")
        assert "${determinise} \\\n" in run

    def test_the_lexicon_and_model_paths_are_the_recipe_s(self, run_sh):
        gate = _step(STEP)["run"]
        for flag in ("--lexicon", "--arpa"):
            match = re.search(rf"{flag}\s+(\S+)", gate)
            assert match, f"the gate passes no {flag}"
            template = _templatise(match.group(1), "ctc", run_sh)
            assert template in run_sh, (
                f"{flag} {match.group(1)} is not what the recipe decodes "
                f"with (looked for {template})"
            )


class TestItKeepsWhatItMeasured:
    def test_the_log_lands_under_artefacts(self):
        assert "artefacts/graph-comparison.log" in _step(STEP)["run"]

    def test_the_upload_collects_it(self):
        step = _step("Upload the scores and logs")
        assert "artefacts/graph-comparison.log" in step["with"]["path"]
        assert step["if"] == "always()"


class TestTheStepKeepsItsEnvironment:
    """
    The bug that cost the gate its first run.

    The first version wrapped the command in `bash -c '...'` so that
    `path.sh` could be sourced to put `fstprint` on the PATH. Single
    quotes mean the *container's* shell expands `${RECIPE}`, and `RECIPE`
    is a workflow-level `env:` that nothing passed in with `-e`. It became
    `--recipe ""`, every path resolved against `/workspace`, and the
    script died on `data/lang_test_tgsmall_ctc/words.txt` -- after the
    step had already reported success, because `continue-on-error` hides a
    non-zero exit.

    Two assertions, because either alone can be satisfied the wrong way:
    the command must not be wrapped in a single-quoted shell, and any
    workflow variable it uses must either be expanded by the runner or
    passed in explicitly.
    """

    def test_the_command_is_not_wrapped_in_a_quoted_shell(self):
        run = _step(STEP)["run"]
        assert "bash -c '" not in run, (
            "a single-quoted bash -c defers expansion to the container, "
            "where the workflow's env: variables do not exist"
        )

    def test_every_variable_it_uses_reaches_it(self):
        """
        `${RECIPE}` is expanded by the runner here. If a future edit moves
        the command inside a container shell, the variable has to be
        passed with `-e` instead -- this checks one or the other holds.
        """
        run = _step(STEP)["run"]
        import re

        used = set(re.findall(r"\$\{(\w+)\}", run))
        # IMAGE is referenced as "$IMAGE" and is a runner-side variable
        # like the rest; what matters is that nothing is left to a shell
        # inside the container.
        for name in used:
            passed = f"-e {name}" in run
            runner_side = "bash -c" not in run
            assert passed or runner_side, (
                f"${{{name}}} is expanded inside the container but never "
                f"passed in with -e"
            )

    def test_it_does_not_rely_on_path_sh_for_fstprint(self):
        """
        Sourcing `path.sh` is what motivated the shell wrapper. The script
        finds `fstprint` itself, the way `capture.py` does, so the step
        needs no shell at all.
        """
        run = _step(STEP)["run"]
        assert "path.sh" not in run


class TestItSaysWhyWhenThereIsNothingToCompare:
    """
    The gate is `always()` on purpose: the graphs are built in stage 4, so
    a run that died in **training** still has them and the comparison is
    worth making. But a run that died *before* stage 4 has none, and then
    reading `words.txt` raised a bare `FileNotFoundError` traceback on top
    of the real failure.

    Run 46164030031 is the example. Stage 2 exited 1 -- a genuine bug --
    and this step added eight lines of `pathlib` stack to the diagnosis,
    so the job showed two failures of which only one meant anything.

    The status is unchanged: a gate that could not compare has not
    passed. What changed is that it names the missing inputs and says
    which stage makes them.
    """

    @staticmethod
    def run_gate(recipe, tmp_path):
        import subprocess
        import sys

        return subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tests" / "reference" / "compare_graphs.py"),
                "--recipe",
                str(recipe),
                "--graph-dir",
                # `tgsmall` because that is the recipe's default `lm`,
                # and this test drives the gate rather than reading the
                # recipe -- `test_the_graph_directory_matches` is what
                # keeps the two in step.
                "data/lang_test_tgsmall_ctc",
                "--lexicon",
                "data/local/dict_nosp/lexicon.txt",
                "--arpa",
                "data/local/lm/lm_tgsmall.arpa.gz",
                "--topo",
                "ctc",
                "--sil-prob",
                "0.5",
                "--position-dependent-phones",
                # Any executable: the fstprint probe runs before the
                # input check and would otherwise stop this first.
                "--fstprint",
                "/bin/echo",
            ],
            capture_output=True,
            text=True,
        )

    @pytest.mark.skipif(
        not Path("/bin/echo").exists(), reason="needs a POSIX executable to stand in"
    )
    def test_it_names_the_missing_inputs(self, tmp_path):
        done = self.run_gate(tmp_path / "recipe", tmp_path)
        assert done.returncode == 1, done.stdout
        assert "nothing to compare" in done.stdout
        for expected in ("words.txt", "phones.txt", "lexicon.txt", "arpa"):
            assert expected in done.stdout, expected

    @pytest.mark.skipif(
        not Path("/bin/echo").exists(), reason="needs a POSIX executable to stand in"
    )
    def test_it_points_at_the_stage_that_makes_them(self, tmp_path):
        """
        So a reader meeting two failures knows which one to read first.
        """
        done = self.run_gate(tmp_path / "recipe", tmp_path)
        assert "stage 4" in done.stdout
        assert "downstream" in done.stdout

    @pytest.mark.skipif(
        not Path("/bin/echo").exists(), reason="needs a POSIX executable to stand in"
    )
    def test_it_does_not_raise_a_traceback(self, tmp_path):
        """
        The specific regression: a `FileNotFoundError` stack is not a
        diagnosis, and this step is read at exactly the moment when the
        job already has one real failure in it.
        """
        done = self.run_gate(tmp_path / "recipe", tmp_path)
        assert "Traceback" not in done.stdout + done.stderr
        assert "FileNotFoundError" not in done.stdout + done.stderr


class TestTheGateFollowsTheDispatchedTopology:
    """
    **The gate hardcoded `ctc`, and fixing the recipe is what exposed
    it.**

    `--topos` gates stages 3 and 4, so until #202 the rebuild always
    prepared the recipe's default and the gate's literal `_ctc` was
    right by accident. Once the flag reached the rebuild, a
    `-f topos=mmictc` dispatch built `data/lang_test_tgmed_mmictc`
    while this step asked for `data/lang_test_tgmed_ctc` and reported
    `nothing to compare` -- runs 48490662430 and 48493817271.

    That is the fourth time one knob has reached some of its sites and
    not others, and the second on this step: the comment above the
    command already records `${LM}` doing it, and was written while the
    topology beside it was a literal.

    **These run the step's shell rather than reading it**, with
    `docker` replaced by a stub that prints its arguments, because the
    defect this class is about is a value and not a spelling.
    `test_the_graph_directory_matches` above reads the text and passes
    whether the directory is `_ctc` or `_${topo}` -- correctly, since
    what it checks is the coupling to the recipe's template. It is the
    *resolution* that was wrong, and only running it shows that.
    """

    @staticmethod
    def resolve(tmp_path, topos, lm=""):
        """
        Run the gate's shell with a `docker` stub and return the
        arguments it was given.
        """
        import os
        import subprocess

        stubs = tmp_path / "stubs"
        stubs.mkdir(exist_ok=True)
        docker = stubs / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        docker.chmod(0o755)
        (tmp_path / "artefacts").mkdir(exist_ok=True)
        done = subprocess.run(
            ["bash", "-c", _step(STEP)["run"]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={
                "PATH": f"{stubs}:{os.environ['PATH']}",
                "HOME": str(tmp_path),
                "RECIPE": "egs/mini_librispeech/asr",
                "IMAGE": "image",
                "TOPOS": topos,
                "LM": lm,
            },
        )
        assert done.returncode == 0, done.stdout + done.stderr
        args = done.stdout.splitlines()
        return {
            flag: args[index + 1]
            for index, flag in enumerate(args)
            if flag.startswith("--") and index + 1 < len(args)
        }

    @pytest.mark.skipif(os.name == "nt", reason="the step is shell")
    def test_a_dispatched_topology_reaches_both_arguments(self, tmp_path):
        """
        The regression, stated as the two arguments that disagreed with
        the recipe. `--topo` alone would have been half the fix: the
        gate reads the token table out of `--graph-dir`, so a right
        topology against the wrong directory compares one topology's
        graph through another's tokens.
        """
        args = self.resolve(tmp_path, "mmictc")
        assert args["--graph-dir"] == "data/lang_test_tgmed_mmictc"
        assert args["--topo"] == "mmictc"

    @pytest.mark.skipif(os.name == "nt", reason="the step is shell")
    def test_an_absent_topology_means_the_recipe_s_own_default(self, tmp_path, run_sh):
        """
        A scheduled run passes no input, so the gate must land on what
        the recipe builds by itself -- read out of `run.sh` rather than
        restated, since a second copy of a default is what the rest of
        this file exists to prevent.
        """
        default = re.search(r"^topos=\"?(\S+?)\"?$", run_sh, re.M)
        assert default, "the recipe declares no topos"
        args = self.resolve(tmp_path, "")
        assert args["--topo"] == default.group(1)
        assert args["--graph-dir"].endswith(f"_{default.group(1)}")

    @pytest.mark.skipif(os.name == "nt", reason="the step is shell")
    def test_a_list_resolves_to_its_first_member(self, tmp_path):
        """
        `topos` is a space-separated list the recipe loops over, while
        this gate compares one graph pair -- so the arguments must be
        one topology's and not `mmictc mmictc-1`, which would read as a
        directory that exists nowhere and fail as "nothing to compare"
        again.
        """
        args = self.resolve(tmp_path, "mmictc mmictc-1")
        assert args["--topo"] == "mmictc"
        assert args["--graph-dir"] == "data/lang_test_tgmed_mmictc"

    @pytest.mark.skipif(os.name == "nt", reason="the step is shell")
    def test_the_grammar_still_follows_its_own_input(self, tmp_path):
        """
        Paired with the above, because the two interpolate into one
        path and a fix for the topology that dropped `${LM}` would
        reinstate run 47210361340's failure instead.
        """
        args = self.resolve(tmp_path, "mmictc", lm="tgsmall")
        assert args["--graph-dir"] == "data/lang_test_tgsmall_mmictc"
        assert args["--arpa"] == "data/local/lm/lm_tgsmall.arpa.gz"
