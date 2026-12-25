"""
The ensemble's path from a dispatch to the decoder, by running the shell.

The failure to defend against is a member dropped on the way: the run
succeeds and reports one model's WER, or four models', as five's. So the
download, the placement and stage 6 are executed with the commands they
call replaced by stubs, and what each was handed is asserted.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
RECIPE = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
EXP = "exp/conformer-large-ctc/checkpoints"


def step(fragment):
    for candidate in yaml.safe_load(WORKFLOW.read_text())["jobs"]["decode"]["steps"]:
        if fragment in (candidate.get("name") or ""):
            return candidate["run"]
    raise AssertionError(f"no decode step whose name contains {fragment!r}")


def stub(directory, name, body):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def run(script, cwd, **env):
    return subprocess.run(
        ["bash", "-c", script],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PATH": f"{cwd}/bin:{os.environ['PATH']}", **env},
    )


def dispatch(tmp_path, urls):
    """Run the download and the placement, and return the step's outputs."""
    # A zip archive of over a megabyte whose content is the URL it came
    # from, so each member can be traced to where it lands.
    stub(
        tmp_path / "bin",
        "curl",
        'python3 - "$6" "$7" <<"P"\n'
        "import sys, zipfile\n"
        'with zipfile.ZipFile(sys.argv[1], "w") as archive:\n'
        '    archive.writestr("url", sys.argv[2])\n'
        '    archive.writestr("padding", b"0" * 1100000)\n'
        "P",
    )
    fetched = run(
        step("Download the saved checkpoint"),
        tmp_path,
        URL=urls,
        EXP="conformer-large-ctc",
    )
    assert fetched.returncode == 0, fetched.stdout + fetched.stderr
    outputs = tmp_path / "outputs"
    placed = run(
        step("Place the checkpoints"),
        tmp_path,
        RECIPE="recipe",
        GITHUB_OUTPUT=str(outputs),
    )
    assert placed.returncode == 0, placed.stderr
    return dict(line.split("=", 1) for line in outputs.read_text().splitlines())


def origin(path):
    import zipfile

    with zipfile.ZipFile(path) as archive:
        return archive.read("url").decode()


def test_every_url_becomes_a_checkpoint_the_recipe_can_read(tmp_path):
    urls = [f"https://example.org/{name}.pt" for name in "abcde"]
    outputs = dispatch(tmp_path, " ".join(urls))
    assert outputs["count"] == "1"
    recipe = tmp_path / "recipe"
    members = outputs["ensemble"].split()
    assert len(members) == 4
    found = [origin(recipe / EXP / "best.pt")]
    found += [origin(recipe / member) for member in members]
    assert found == urls


def test_one_url_is_not_an_ensemble(tmp_path):
    outputs = dispatch(tmp_path, "https://example.org/a.pt")
    assert outputs == {"count": "1", "ensemble": ""}


@pytest.mark.parametrize("ensemble", ("", "exp/x/2.pt exp/x/3.pt"))
def test_the_job_hands_the_members_to_the_recipe(tmp_path, ensemble):
    script = step("Prepare, decode and align")
    script = script[: script.index(".github/sample-memory.sh")]
    names = re.findall(r"\$\{([A-Z_]+)\}", script)
    env = {name: "" for name in names}
    env.update(RECIPE="egs/mini_librispeech/asr", PLACED="1", ENSEMBLE=ensemble)
    done = run(script + '\nprintf "%s\\n" "${opts[@]}"', tmp_path, **env)
    assert done.returncode == 0, done.stderr
    options = done.stdout.splitlines()
    if ensemble:
        assert options[options.index("--ensemble") + 1] == ensemble
    else:
        assert "--ensemble" not in options


def test_a_recipe_that_cannot_combine_models_refuses(tmp_path):
    script = step("Prepare, decode and align")
    script = script[: script.index(".github/sample-memory.sh")]
    env = {name: "" for name in re.findall(r"\$\{([A-Z_]+)\}", script)}
    env.update(RECIPE="egs/yesno/asr", PLACED="1", ENSEMBLE="two.pt")
    assert run(script, tmp_path, **env).returncode != 0


def predict(tmp_path, ensemble, failing="none"):
    """Execute stage 6 as the recipe has it, recording what it calls."""
    text = RECIPE.read_text(encoding="utf-8")
    body = re.search(r"^if want_stage 6; then\n.*?^fi$", text, re.M | re.S).group(0)
    record = f'echo "$(basename "$0") $*" >> {tmp_path}/calls'
    stub(
        tmp_path / "run", "predict.sh", f'{record}\n[[ "$*" != *{failing}* ]] || exit 1'
    )
    stub(tmp_path / "bin", "python3", f'echo "$*" >> {tmp_path}/calls')
    setup = (
        "set -eo pipefail; want_stage() { [ $1 = 6 ]; }; ngpu=1; topos=ctc; "
        f'recog_sets=dev; model=m; ensemble="{ensemble}"\n'
    )
    done = run(setup + body, tmp_path)
    return done, (tmp_path / "calls").read_text().splitlines()


def test_a_single_model_predicts_as_it_always_has(tmp_path):
    done, calls = predict(tmp_path, "")
    assert done.returncode == 0, done.stderr
    assert calls == [
        "predict.sh --ngpu 1 data/dev data/lang_ctc "
        "exp/m-ctc/checkpoints/best.pt exp/m-ctc/pred_dev"
    ]


def test_every_member_predicts_and_is_combined(tmp_path):
    done, calls = predict(tmp_path, "two.pt three.pt")
    assert done.returncode == 0, done.stderr
    checkpoints = ["exp/m-ctc/checkpoints/best.pt", "two.pt", "three.pt"]
    assert calls[:3] == [
        f"predict.sh --ngpu 1 data/dev data/lang_ctc {ckpt} "
        f"exp/m-ctc/pred_dev/member{number}"
        for number, ckpt in enumerate(checkpoints, start=1)
    ]
    members = " ".join(f"exp/m-ctc/pred_dev/member{n}" for n in (1, 2, 3))
    assert calls[3:] == [f"run/combine_predictions.py {members} exp/m-ctc/pred_dev"]


def test_a_member_that_fails_stops_the_recipe(tmp_path):
    done, calls = predict(tmp_path, "two.pt three.pt", failing="two.pt")
    assert done.returncode != 0
    assert not any("combine" in call for call in calls)
