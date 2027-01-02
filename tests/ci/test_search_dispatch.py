"""
The nightly's `determinise_lg` and `max_active` reach the decoder.

Both shell steps are executed rather than read, because a flag spelled
differently from the decoder's own is invisible in the text and fails
only after the graph inputs have been prepared.
"""

import os
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
NIGHTLY = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
RUN_SH = REPO_ROOT / "egs" / "mini_librispeech" / "asr" / "run.sh"
DECODE = REPO_ROOT / "BenNevis" / "run" / "decode_k2.py"

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="bash on a Windows runner is the WSL launcher"
)


def run(script):
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def dispatched(name, value):
    """The options the decode step adds for one workflow variable."""
    workflow = yaml.safe_load(NIGHTLY.read_text(encoding="utf-8"))
    assert workflow["env"][name].endswith("|| '' }}")
    (block,) = [
        step["run"]
        for step in workflow["jobs"]["decode"]["steps"]
        if f'"${{{name}}}"' in step.get("run", "")
    ]
    start = block.index(f'if [ -n "${{{name}}}" ]; then')
    guard = block[start : block.index("fi\n", start) + 3]
    return run(f"opts=(); {name}='{value}'\n{guard}\necho \"${{opts[@]}}\"")


def decoder_flags(determinise_lg, max_active):
    """What stage 10 passes to `decode_k2.py` for these settings."""
    text = RUN_SH.read_text(encoding="utf-8")
    start = text.index('search_opt=""')
    block = text[start : text.index("out=", start)]
    assert text.count("${search_opt} \\\n") == 1
    return run(
        f"determinise_lg={determinise_lg}; max_active={max_active}\n"
        f"{block}\necho ${{search_opt}}"
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("DETERMINISE_LG", "true"),
        ("MAX_ACTIVE", "15000"),
        ("CONTEXT_DEPENDENT", "true"),
        ("CONTEXT_POSITION", "true"),
    ],
)
def test_the_dispatch_hands_the_recipe_an_option_it_declares(name, value):
    option = name.lower()
    assert dispatched(name, "") == []
    assert dispatched(name, value) == [f"--{option}", value]
    assert f"\n{option}=" in RUN_SH.read_text(encoding="utf-8")


def test_the_recipe_hands_the_decoder_flags_it_declares():
    assert decoder_flags("false", "") == []
    flags = decoder_flags("true", "15000")
    assert flags == ["--determinise-lg", "--max_active", "15000"]
    source = DECODE.read_text(encoding="utf-8")
    assert all(f'"{flag}"' in source for flag in flags if flag.startswith("--"))
