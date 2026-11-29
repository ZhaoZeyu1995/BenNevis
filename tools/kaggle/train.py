"""
Train a BenNevis recipe on a free Kaggle GPU, with no Kaldi anywhere.

`smoke.py` answered whether the stack *runs* on a Kaggle GPU and whether
it agrees with the CPU. This answers the next question: **can a real
recipe train there?** One script serves both kernels, with `RECIPE`,
`TOPOS` and `MAX_EPOCHS` substituted into the copy that is pushed, the
way the username and the branch are -- two near-identical files would
drift apart, and the first run of the yesno one already showed how little
it takes for a kernel to test something other than what was intended.

It runs the recipe's stages 0 to 3 and then stage 5 -- the corpus, the
language directory, the features and CMVN, the topologies, and training.
Stage 4 is skipped because it builds the decoding graphs with OpenFST,
which the image has not got, and the stage range in `run.sh` is
contiguous, so it is two calls. That is the *training* half, which is
the half that has been Kaldi-free since the stage 0 and 1 conversion.

## The two recipes differ in what they need and in what they prove

**yesno** needs no binary at all beyond Python: its corpus is plain
`.wav`. Measured at 12s for stages 0 to 3 and **68s for 20 epochs** of
`ctc`, with the validation loss falling every epoch from 3.930 to 0.360.
It proves the pipeline runs; it proves nothing about speed, because 31
utterances of a few seconds cannot occupy a T4 -- `smoke.py` measured the
GPU at 0.26x the CPU on a batch of two, where the kernel launch
dominates.

**mini-librispeech** is the one where a GPU could earn its place: five
hours of audio at **20 to 36 minutes an epoch** on a four-core CI runner,
a figure with no predictor, which has three times cost a run its
measurement. It needs the `flac` binary, because LibriSpeech ships FLAC
and `wav.scp` holds `flac -c -d -s ... |` -- the only non-Python
dependency left on the training path. It fetches **458MiB**, not the
1215MiB Kaldi's `download_lm.sh` would, because this recipe reads
`tgsmall` alone.

## What it is not

**Not a source of ledger numbers**, for the reason
`tools/kaggle/README.md` gives: Kaggle runs its own image rather than one
pinned by digest, and ships a different torch from CI, so nothing
measured here is comparable with what is recorded. What *is* comparable
is the shape of the loss curve against the same recipe's CPU run, and
that is the thing to read.

Usage
-----
    kaggle kernels push -p <a directory holding this and its metadata>

Authors:
 * Zeyu Zhao (The University of Edinburgh) 2026
"""

import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import List, Optional

#: Where the k2 CUDA wheels are listed. Scraped rather than guessed, for
#: the reason `smoke.py` gives: the CUDA minor version k2 builds against
#: moves, and a guessed filename fails as "no matching distribution",
#: which reads like a broken network rather than a missing build.
K2_CUDA_INDEX = "https://k2-fsa.github.io/k2/cuda.html"

#: What CI and `docker/Dockerfile` pin. Reported when Kaggle differs,
#: never installed over Kaggle's own torch -- replacing that is a
#: multi-gigabyte download that can leave the image's CUDA setup
#: inconsistent.
PINNED_TORCH = "2.15.0"

#: The recipe, and the corpus it fetches in stage 0. **Substituted into
#: the copy that is pushed**, the way the username and the branch are, so
#: one script serves both kernels rather than two near-identical files
#: drifting apart.
REPOSITORY = "https://github.com/ZhaoZeyu1995/BenNevis"
RECIPE = "egs/yesno/asr"
TOPOS = "ctc"
MAX_EPOCHS = 20

#: Which ref to clone. **Overridable, and the first run is why.** It
#: cloned `master` while the one change this kernel needed -- `env.sh`
#: tolerating a missing venv -- was still on a branch, so the run died on
#: the old code with everything else about it working: both T4s found, the
#: k2 CUDA wheel discovered and installed, the dependencies installed, the
#: clone done. A kernel that can only ever test `master` cannot be used to
#: test the change it is being written alongside.
#:
#: Note Kaggle has no way to set a kernel's environment from
#: `kernel-metadata.json`, so on Kaggle this is substituted into the copy
#: that is pushed, the way the username is. The variable is for a local or
#: Colab run.
BRANCH = os.environ.get("BENNEVIS_BRANCH", "master")

#: Cloned outside /kaggle/working, which is what Kaggle packages as the
#: kernel's output: `smoke.py` cloned into it and `kaggle kernels output`
#: then downloaded a git checkout instead of the log.
CHECKOUT = "/tmp/bennevis/BenNevis"

#: Everything the training half imports that Kaggle's image may lack.
#: `wandb` is not installed: `WANDB_MODE=disabled` is set below and the
#: trainer falls back without it.
DEPENDENCIES = ("kaldiio", "hydra-core", "torchinfo")

#: Binaries a recipe's stage 2 needs that Kaggle's image may lack.
#: mini-librispeech's `wav.scp` holds `flac -c -d -s ... |`, because
#: LibriSpeech ships FLAC and Kaldi has no FLAC reader -- so the *binary*
#: is a real dependency of the Python feature extractor, and the only
#: non-Python one left on the training path. yesno needs none of this:
#: its corpus is plain `.wav`.
BINARIES = ("flac",)


def run(command: List[str], cwd: Optional[str] = None, env=None) -> int:
    """
    Run a command, streaming its output, and return its status.

    Arguments
    ---------
    command: List[str]
        The argument list. Never a shell string.
    cwd: Optional[str]
        Where to run it.
    env: Optional[dict]
        The environment, or None to inherit.

    Returns
    -------
    int
        The exit status.
    """
    print(f"\n$ {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, env=env, check=False)
    return completed.returncode


def report(label: str, detail: str = "") -> None:
    """Print one headline, immediately, so a cut-off session says something."""
    print(f"[{label}] {detail}" if detail else f"[{label}]", flush=True)


def describe_host() -> None:
    """What the kernel was given, the way the nightly's host.log does."""
    print("=" * 72, flush=True)
    print(f"python   {sys.version.split()[0]}", flush=True)
    for command in (["nvidia-smi", "-L"], ["nproc"], ["free", "-g"]):
        try:
            out = subprocess.run(command, capture_output=True, text=True, check=False)
            print(
                f"{command[0]}: {out.stdout.strip() or out.stderr.strip()}", flush=True
            )
        except FileNotFoundError:
            print(f"{command[0]}: not present", flush=True)
    print("=" * 72, flush=True)


def wheel_candidates(torch_version: str, cuda_version: str) -> List[str]:
    """
    The k2 CUDA wheels published for one torch and CUDA pair.

    Arguments
    ---------
    torch_version: str
        As `torch.__version__` reports it, less any local part.
    cuda_version: str
        As `torch.version.cuda` reports it, for example "13.0".

    Returns
    -------
    List[str]
        Full version strings, newest first; empty if the index could not
        be read or publishes nothing for this pair.
    """
    try:
        with urllib.request.urlopen(K2_CUDA_INDEX, timeout=60) as response:
            page = response.read().decode("utf-8", "replace")
    except Exception as error:  # noqa: BLE001 -- any failure means "unknown"
        print(f"could not read {K2_CUDA_INDEX}: {error}", flush=True)
        return []
    pattern = re.compile(
        r"k2-(\d[\w.]*\+cuda"
        + re.escape(cuda_version)
        + r"\.torch"
        + re.escape(torch_version)
        + r")-cp"
        + f"{sys.version_info.major}{sys.version_info.minor}"
    )
    return sorted(set(pattern.findall(page)), reverse=True)


def install_k2() -> bool:
    """
    Install a k2 CUDA wheel matching the torch already present.

    Returns
    -------
    bool
        Whether k2 imports with CUDA afterwards.
    """
    import torch

    torch_version = torch.__version__.split("+")[0]
    cuda_version = torch.version.cuda
    report("torch", f"{torch.__version__}, CUDA {cuda_version}")
    if torch_version != PINNED_TORCH:
        report(
            "NOTE",
            f"Kaggle ships torch {torch_version} where CI pins "
            f"{PINNED_TORCH}; figures here are not comparable with CI's",
        )
    if cuda_version is None:
        report("FAIL", "this is a CPU-only torch; there is no GPU lane here")
        return False

    candidates = wheel_candidates(torch_version, cuda_version)
    if not candidates:
        report("FAIL", f"no k2 CUDA wheel for torch {torch_version}/{cuda_version}")
        return False
    version = candidates[0]
    report("k2 wheel", version)
    if run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"k2=={version}",
            "-f",
            K2_CUDA_INDEX,
        ]
    ):
        report("FAIL", "the k2 wheel did not install")
        return False
    code = "import k2, torch; print(k2.__dev_version__)"
    return run([sys.executable, "-c", code]) == 0


def main() -> int:
    describe_host()

    if not install_k2():
        return 1
    if run([sys.executable, "-m", "pip", "install", "-q", *DEPENDENCIES]):
        report("FAIL", "the recipe's Python dependencies did not install")
        return 1

    os.makedirs(os.path.dirname(CHECKOUT), exist_ok=True)
    if not os.path.isdir(CHECKOUT):
        if run(
            ["git", "clone", "--depth", "1", "--branch", BRANCH, REPOSITORY, CHECKOUT]
        ):
            report("FAIL", f"could not clone {REPOSITORY} at {BRANCH}")
            return 1
    # Said out loud: the first run failed on code that was not the code
    # being tested, and the log named the branch nowhere.
    run(["git", "log", "-1", "--format=%h %s"], cwd=CHECKOUT)
    report("branch", BRANCH)

    missing = [name for name in BINARIES if shutil.which(name) is None]
    if missing:
        report("installing", " ".join(missing))
        run(["apt-get", "-qq", "update"])
        if run(["apt-get", "-qq", "install", "-y", *missing]):
            report("FAIL", f"could not install {' '.join(missing)}")
            return 1
        still = [name for name in missing if shutil.which(name) is None]
        if still:
            report("FAIL", f"{' '.join(still)} is still not on PATH")
            return 1
    for name in BINARIES:
        report(name, shutil.which(name) or "absent")

    recipe = os.path.join(CHECKOUT, RECIPE)
    environment = dict(os.environ)
    environment.update(
        {
            "HOME": "/tmp",
            "WANDB_MODE": "disabled",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": CHECKOUT,
        }
    )

    # Stages 0 to 3 and then 5. Stage 4 builds the decoding graphs with
    # OpenFST, which is absent, and the range in run.sh is contiguous --
    # so it is two calls rather than one, which is also how this was
    # verified on a developer machine with no `tools/kaldi` present.
    started = time.time()
    if run(["./run.sh", "--stop_stage", "3"], cwd=recipe, env=environment):
        report("FAIL", "stages 0 to 3 failed")
        return 1
    report("OK", f"stages 0 to 3 in {time.time() - started:.0f}s, with no Kaldi")

    started = time.time()
    status = run(
        [
            "./run.sh",
            "--stage",
            "5",
            "--stop_stage",
            "5",
            "--topos",
            TOPOS,
            "--hydra_opts",
            f"trainer.max_epochs={MAX_EPOCHS}",
        ],
        cwd=recipe,
        env=environment,
    )
    elapsed = time.time() - started
    if status:
        report("FAIL", f"training failed after {elapsed:.0f}s")
        return 1
    report(
        "OK",
        f"trained {TOPOS} for {MAX_EPOCHS} epochs in {elapsed:.0f}s "
        f"({elapsed / MAX_EPOCHS:.1f}s an epoch)",
    )

    # The loss curve, which is the thing worth reading: it says the model
    # learned rather than merely that the process exited zero.
    log = os.path.join(recipe, "exp", f"rnnp-{TOPOS}", "train.log")
    if os.path.isfile(log):
        with open(log, "r", encoding="utf-8", errors="replace") as handle:
            epochs = [line.strip() for line in handle if "valid loss" in line]
        print("\n".join(epochs[-25:]), flush=True)
        report("epochs logged", str(len(epochs)))
    else:
        report("NOTE", f"no training log at {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
