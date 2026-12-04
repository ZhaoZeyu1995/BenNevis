"""
mini-librispeech's speed-perturbation wiring.

Tier 1: this reads `run.sh` as text and runs its variable block in a shell.

**Three defects of this exact family are already on record**, and this file
exists because speed perturbation has the shape of all three.

A **derived variable above `parse_options.sh`** froze `${lm}` at its default
on run 47208675051: a shell assignment expands immediately, so `--lm tgmed`
arrived too late and the run composed one grammar against another's lexicon
directory. It failed loudly only by luck. `${train_data}` is derived from
`${speed_perturb}` in exactly that way, so it must sit **below** the parse,
and this asserts the ordering by line number -- the only form that cannot be
satisfied by a comment.

A **flag reaching one of two invocations** is the same defect from the other
side, and here it would be silent: stage 2 perturbs and stage 5 trains, so a
`${train_data}` used in one and `data/${train_set}` in the other trains on
five hours while its durations say fifteen, or on fifteen while normalising
against five. Neither fails.

And a **perturbed dev set** would measure a WER on audio nobody is going to
utter, against a ledger counting 20,138 real words.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RECIPE = REPO_ROOT / "egs/mini_librispeech/asr"

#: **Every test here that runs a shell carries this, and leaving it off
#: one of them is what broke tier 1 on Windows.** CLAUDE.md's rule is
#: exact: "`bash` exists on a Windows runner and does not work --
#: `shutil.which("bash")` finds `C:\Windows\System32\bash.exe`, the WSL
#: launcher, which is present whether or not a distribution is installed
#: and exits 1 when one is not. Probing for the executable is therefore
#: not enough: a test that runs shell must be skipped on
#: `os.name == "nt"`, not on `which`."
#:
#: It was applied to `TestTheDerivedDirectory` and not to
#: `test_the_parser_will_accept_it`, so one of the two shell tests ran on
#: Windows and failed -- the fourth tier 1 Windows breakage of this
#: family, and the first where the rule was already written down *and*
#: already used in the same file. A named marker rather than a decorator
#: written out twice, so that the next shell test is harder to add
#: without it.
needs_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="the recipes are POSIX, and Windows's bash is the WSL launcher",
)


def script():
    return (RECIPE / "run.sh").read_text(encoding="utf-8")


def joined():
    return script().replace("\\\n", " ")


def stage(number):
    """The commands of one stage, with comment lines stripped."""
    match = re.search(
        rf"if \[ \$\{{stage\}} -le {number} \].*?\n(.*?)\nfi\n",
        joined(),
        re.DOTALL,
    )
    assert match, f"stage {number} was not found"
    return "\n".join(
        line for line in match.group(1).splitlines() if not line.strip().startswith("#")
    )


def line_of(pattern):
    """The 1-based line number of the first match, or None."""
    for number, line in enumerate(script().splitlines(), start=1):
        if re.search(pattern, line):
            return number
    return None


class TestTheOptionExists:
    def test_it_is_declared(self):
        assert line_of(r"^speed_perturb=") is not None

    def test_it_defaults_to_off(self):
        """
        **Off, because the ledger anchors at 35.22% on the unperturbed
        recipe.** A default that changes the model is a re-anchoring and
        not a knob, which is the order `--lm` was taken in: measure,
        re-anchor, then change the default.
        """
        match = re.search(r"^speed_perturb=(\S+)", script(), re.M)
        assert match and match.group(1) == "false"

    @needs_shell
    def test_the_parser_will_accept_it(self):
        """
        `run/parse_options.sh` only sets a variable that already exists,
        and a `true`/`false` variable only to `true` or `false` -- so a
        declared default of `false` is what makes `--speed_perturb true`
        work at all.
        """
        done = subprocess.run(
            [
                "bash",
                "./run.sh",
                "--speed_perturb",
                "true",
                "--stage",
                "9",
                "--stop_stage",
                "0",
            ],
            cwd=RECIPE,
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": os.environ.get("PATH", "")},
        )
        # It must fail on the inverted range, which is proof the option
        # itself parsed: an unknown option is fatal in parse_options.sh
        # and would fail earlier with a different message.
        assert "stop_stage" in (done.stdout + done.stderr), (
            done.stdout[-2000:] + done.stderr[-2000:]
        )


@needs_shell
class TestTheDerivedDirectory:
    def test_it_is_derived_below_the_option_parsing(self):
        """
        The ordering, by line number. A shell assignment expands
        immediately, so `train_data` written above the parse would freeze
        `${speed_perturb}` at `false` and `--speed_perturb true` would
        perturb the data in stage 2 and train on the unperturbed
        directory in stage 5 -- fifteen hours of features and five hours
        of training, with nothing to read.
        """
        parse = line_of(r"\.\s+\./run/parse_options\.sh")
        derived = line_of(r"^train_data=")
        assert parse is not None and derived is not None
        assert derived > parse, (
            f"train_data is derived at line {derived}, above the "
            f"parse at line {parse}, so the option cannot reach it"
        )

    def test_it_resolves_both_ways(self):
        """
        Run the recipe's own variable block rather than restate it, so
        the test cannot drift from the script. Both values matter: the
        `false` case must be byte-identical to what every recorded
        figure was measured with.
        """
        block = re.search(
            r"^train_data=.*?^fi$",
            script(),
            re.M | re.DOTALL,
        )
        assert block, "the train_data block was not found"
        for setting, expected in (
            ("false", "data/train_clean_5"),
            ("true", "data/train_clean_5_sp"),
        ):
            done = subprocess.run(
                [
                    "bash",
                    "-c",
                    f"train_set=train_clean_5; speed_perturb={setting}\n"
                    + block.group(0)
                    + "\necho ${train_data}",
                ],
                capture_output=True,
                text=True,
            )
            assert done.returncode == 0, done.stderr
            assert done.stdout.strip() == expected


class TestStageTwoPerturbsBeforeExtracting:
    def test_it_calls_the_python_entry_point(self):
        assert "run/perturb_speed.py" in stage(2)

    def test_only_when_the_option_is_on(self):
        # Otherwise every run would pay for it and the unperturbed
        # baseline would not exist.
        commands = stage(2)
        perturb = commands.index("run/perturb_speed.py")
        guard = commands.rfind("speed_perturb", 0, perturb)
        assert guard != -1, "the call is not guarded by the option"

    def test_before_the_features(self):
        """
        The perturbed copy is what the features are extracted from --
        `utt2speed` is read by `make_fbank.py` as it reads each waveform.
        Extracting first and perturbing after would compute features for
        the unperturbed data and label them as perturbed.
        """
        commands = stage(2)
        assert commands.index("run/perturb_speed.py") < commands.index(
            "run/make_fbank.py"
        )

    def test_the_features_are_taken_from_the_derived_directory(self):
        # Not `data/${train_set}`, which is the unperturbed one.
        commands = stage(2)
        assert "${train_data}" in commands
        assert "data/${train_set}" not in commands.replace(
            "run/perturb_speed.py data/${train_set}", ""
        )

    def test_the_dev_set_is_not_perturbed(self):
        """
        A WER on resampled audio is a WER on speech nobody will utter,
        and the ledger counts 20,138 real words.
        """
        commands = stage(2)
        perturb = [line for line in commands.splitlines() if "perturb_speed.py" in line]
        assert perturb, "stage 2 does not perturb at all"
        for line in perturb:
            assert "${dev_set}" not in line


class TestStageFiveTrainsOnWhatStageTwoWrote:
    def test_every_invocation_reads_the_derived_directory(self):
        """
        **Every** one, which is the `--lm` lesson: that defect was a flag
        reaching one of two `run.sh` calls. Stage 5 invokes training
        twice -- once per branch of the rank count -- and one left on
        `data/${train_set}` would train on five hours of audio whose
        durations say fifteen.
        """
        commands = stage(5)
        invocations = [
            line for line in commands.splitlines() if "data.train_ds=" in line
        ]
        assert len(invocations) >= 2, (
            f"expected at least two training invocations, found " f"{len(invocations)}"
        )
        for line in invocations:
            assert "data.train_ds=${train_data}" in line, line

    def test_none_of_them_names_the_unperturbed_directory(self):
        commands = stage(5)
        assert "data.train_ds=data/${train_set}" not in commands

    def test_the_validation_set_is_the_real_one(self):
        commands = stage(5)
        for line in commands.splitlines():
            if "data.valid_ds=" in line:
                assert "data.valid_ds=data/${dev_set}" in line


class TestTheEntryPointIsRunnable:
    def test_it_is_executable_in_the_index(self):
        """
        Read from **git's index**, not the working tree: what decides
        whether a recipe runs is the mode a fresh clone gets on the
        machine that runs it, and a Windows checkout reports 100666 for
        every file. CLAUDE.md records this as the shape to assert, after
        `run/make_fbank.py` shipped without an execute bit and would have
        died in stage 2 after downloading the corpus.
        """
        done = subprocess.run(
            ["git", "ls-files", "-s", "BenNevis/run/perturb_speed.py"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip(), "the file is not tracked"
        mode = done.stdout.split()[0]
        assert mode == "100755", f"the mode in git's index is {mode}"
