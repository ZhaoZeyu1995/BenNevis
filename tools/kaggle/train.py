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
from datetime import datetime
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

#: Which set to predict and decode, when `PREDICT` is on. Named rather
#: than read out of `run.sh`, because `recog_sets` is a shell variable in
#: a file this kernel never sources.
RECOG_SET = "test_yesno"

#: How many ranks to train and predict with. **0 means every GPU the
#: session was given**, which on Kaggle is two T4s -- the recipes default
#: to `ngpu=1` because no CI tier has a GPU at all, and the first
#: mini-librispeech run here inherited that and trained on `cuda:0`
#: alone, leaving half the accelerator the session was granted idle.
#:
#: **Two ranks is not the same training run, and that is the thing to
#: know before reading a loss curve from one.** DDP gives each rank its
#: own batches, so the effective batch doubles and the steps an epoch
#: halve -- mini-librispeech's 894 become about 447 -- and the duration
#: samplers synchronise across ranks. The model that comes out is a
#: legitimate model trained with a different effective batch size; it is
#: **not** comparable epoch for epoch with the single-rank CI run whose
#: curve `tools/kaggle/README.md` tabulates, and a figure from it must
#: not be read against that table. Set this to 1 when the curve is the
#: measurement, and leave it at 0 when the checkpoint is.
NGPU = 0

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

#: Where Kaggle packages a kernel's output. The **checkpoint is copied
#: here**, because it is the only part of an hour's work that outlives
#: the session and the first sweep threw one away: it trained for 2,384
#: seconds, died in the harness afterwards, and left nothing to retry
#: from. 50MB against a nine-hour session.
PUBLISHED = "/kaggle/working"

#: Everything the training half imports that Kaggle's image may lack.
#: `wandb` is not installed: `WANDB_MODE=disabled` is set below and the
#: trainer falls back without it.
DEPENDENCIES = ("kaldiio", "hydra-core", "torchinfo")

#: Whether to predict and then time the decode, and at which `--nj`. All
#: three are substituted at push time like the constants above, and all
#: three are off by default, because the training kernels are not meant to
#: decode.
#:
#: **This exists to settle a specific discrepancy.** The decoder was
#: profiled at **1.02 seconds an utterance** at beam 32 and
#: `max_active` 5000, so `dev_clean_2` is 1,111 seconds of single-process
#: work and four cores used perfectly would be 278 -- but run 46166589174
#: spent **1,216 seconds** on it at `--nj 8`, which is what one core
#: would have taken. Its shards are length-balanced and each takes one
#: torch thread under `OMP_NUM_THREADS=1`, so neither the split nor
#: thread oversubscription accounts for it, and two candidates remain:
#: the profile was taken on *calibrated synthetic* acoustics, which
#: `CLAUDE.md` flags as a risk about that very table, or eight processes
#: doing random access over a 934MiB graph on four cores contend in cache
#: and memory bandwidth, which a single-process profile cannot see.
#:
#: Timing the **same** utterances at several `--nj` separates them: if
#: `--nj 1` already costs about 4.5 seconds an utterance the profile was
#: optimistic, and if it costs about 1 while `--nj 8` costs 4.5 the cost
#: is contention. The first points at the beam, the second at the graph's
#: layout, and they want different work -- which is why this is measured
#: before anything is optimised.
PREDICT = False
SWEEP_NJ = ()
SWEEP_UTTERANCES = 64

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


def training_command(world: int) -> List[str]:
    """
    How stage 5 is invoked, as an argument list.

    Lifted out of `main` so that the **flags** can be asserted without a
    GPU, a corpus or an hour: `--ngpu` was the one that went wrong -- the
    recipes default to one rank because no CI tier has a GPU, and the
    first mini-librispeech run here inherited that and trained on
    `cuda:0` while a second T4 sat idle. That is the same lesson as
    `--compress` on the wrong side of a pipeline, which was checkable in
    tier 1 and was not checked there.

    Arguments
    ---------
    world: int
        How many ranks to launch.

    Returns
    -------
    List[str]
        The argument list, never a shell string.
    """
    return [
        "./run.sh",
        "--stage",
        "5",
        "--stop_stage",
        "5",
        "--ngpu",
        str(world),
        "--topos",
        TOPOS,
        "--hydra_opts",
        f"trainer.max_epochs={MAX_EPOCHS}",
    ]


def predict_command(world: int) -> List[str]:
    """
    How stage 6 is invoked, as an argument list.

    The language directory is the **training** one, from stage 3: nothing
    in prediction reads the grammar, and `data/lang_test_tgsmall_<topo>`
    is stage 4's, which needs OpenFST the image has not got.

    Arguments
    ---------
    world: int
        How many ranks to launch.

    Returns
    -------
    List[str]
        The argument list.
    """
    return [
        "./run/predict.sh",
        "--ngpu",
        str(world),
        f"data/{RECOG_SET}",
        f"data/lang_{TOPOS}",
        f"exp/rnnp-{TOPOS}/checkpoints/best.pt",
        f"exp/rnnp-{TOPOS}/pred_{RECOG_SET}",
    ]


def ranks() -> int:
    """
    How many ranks to launch, and the reason it is not always one.

    Returns
    -------
    int
        `NGPU` when it is positive, otherwise every visible CUDA device,
        and at least one so that a CPU session still runs.
    """
    if NGPU > 0:
        return NGPU
    try:
        import torch

        return max(1, torch.cuda.device_count())
    except Exception as error:  # noqa: BLE001 -- any failure means "one"
        print(f"could not count the GPUs: {error}", flush=True)
        return 1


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


#: Lines the decoder logs that bracket the search. `decode_k2.py` logs
#: through `logging` with a timestamp, so the *search* can be timed apart
#: from the graph build without the kernel having to instrument anything
#: -- which matters because the build is some 60s and the sweep's whole
#: subject is a per-utterance cost.
GRAPH_START = "building L_disambig"
SEARCH_START = "prepared for token passing"
SEARCH_END = "decoded "

#: How `logging`'s default formatter writes the time, for `strptime`.
LOG_TIME = "%Y-%m-%d %H:%M:%S,%f"


def log_time(line: str) -> Optional[float]:
    """
    The timestamp a decoder log line carries, in seconds.

    Arguments
    ---------
    line: str
        One line of `decode_k2.py`'s output.

    Returns
    -------
    Optional[float]
        Seconds since the epoch, or None when the line is not stamped --
        a warning from torch, say, or a blank line.
    """
    try:
        return datetime.strptime(line[:23], LOG_TIME).timestamp()
    except ValueError:
        return None


def intervals(lines: List[str]) -> dict:
    """
    How long the graph build and the search took, according to the log.

    Only the **first** occurrence of each marker counts, so a decoder
    that logged a marker twice would be timed over the first interval
    rather than silently over the last.

    Arguments
    ---------
    lines: List[str]
        The decoder's output, in order.

    Returns
    -------
    dict
        `build` and `search` in seconds, each present only when both of
        its ends were found. A missing key means the run did not get
        that far, which is worth seeing rather than reading as zero.
    """
    marks = {}
    for line in lines:
        stamp = log_time(line)
        if stamp is None:
            continue
        for key, needle in (
            ("graph", GRAPH_START),
            ("search", SEARCH_START),
            ("end", SEARCH_END),
        ):
            if needle in line and key not in marks:
                marks[key] = stamp
    timings = {}
    if "graph" in marks and "search" in marks:
        timings["build"] = marks["search"] - marks["graph"]
    if "search" in marks and "end" in marks:
        timings["search"] = marks["end"] - marks["search"]
    return timings


def subset_predictions(pred_dir: str, subset: str, count: int, utt2spk: str) -> int:
    """
    A prediction directory holding the first `count` utterances.

    The sweep must put the **same** utterances to every `--nj`, or it
    measures the corpus rather than the parallelism, and the whole of
    `dev_clean_2` at one shard would be over an hour. The feature archive
    is referred to by path from `output.scp`, so nothing is copied but
    two small text files.

    **The two files are not keyed alike, and assuming they were cost a
    run.** `Trainer` writes each reference as
    `"%s (%s-%s)" % (text, spk, name)`, so `ref.wrd.trn` is keyed by
    **speaker and utterance** where `output.scp` is keyed by the
    utterance alone -- and on LibriSpeech the speaker is itself a prefix
    of the utterance, so the reference id reads
    `lbi-1272-135031-lbi-1272-135031-0002` and looks like a doubled
    mistake rather than a convention. Comparing the two directly kept
    **nought of 1,089** references, and the sweep then died in the
    scorer, which is the right place for it to die but forty minutes of
    training too late.
    So the mapping is rebuilt from `utt2spk` rather than guessed at with
    a suffix match: that is the writer's own rule, and a suffix match
    would be right until one utterance id ended with another.

    Arguments
    ---------
    pred_dir: str
        What `run/predict.sh` wrote.
    subset: str
        Where to write the trimmed copy.
    count: int
        How many utterances to keep, in `output.scp`'s order.
    utt2spk: str
        The data directory's `utt2spk`, which is how the reference ids
        are reconstructed.

    Returns
    -------
    int
        How many utterances the subset holds, or 0 when it has no
        references -- which is refused rather than passed on, because a
        subset with no references is an hour of decoding that cannot be
        scored.
    """
    os.makedirs(subset, exist_ok=True)
    with open(os.path.join(pred_dir, "output.scp"), "r", encoding="utf-8") as handle:
        entries = [line for line in handle if line.strip()][:count]
    keep = {line.split(None, 1)[0] for line in entries}
    with open(utt2spk, "r", encoding="utf-8") as handle:
        speakers = dict(line.split()[:2] for line in handle if len(line.split()) >= 2)
    wanted = {f"{speakers[utt]}-{utt}" for utt in keep if utt in speakers}
    with open(os.path.join(subset, "output.scp"), "w", encoding="utf-8") as handle:
        handle.writelines(entries)
    # The references are filtered to match, because `score` looks every
    # reference up and a hypothesis with no reference is an error rather
    # than a skip -- the scoring is deliberately loud about a mismatch.
    source = os.path.join(pred_dir, "ref.wrd.trn")
    with open(source, "r", encoding="utf-8") as handle:
        lines = [
            line
            for line in handle
            if line.rstrip().endswith(")")
            and line.rstrip().rsplit("(", 1)[-1][:-1] in wanted
        ]
    with open(os.path.join(subset, "ref.wrd.trn"), "w", encoding="utf-8") as handle:
        handle.writelines(lines)
    report("subset", f"{len(entries)} utterances, {len(lines)} references")
    if not lines:
        report(
            "FAIL",
            "no reference matched the subset -- `ref.wrd.trn` is keyed by "
            "`<speaker>-<utterance>` and `output.scp` by `<utterance>`, "
            "and the mapping comes from utt2spk",
        )
        return 0
    return len(entries)


def publish_probe(recipe: str, subset: str, kept: int) -> Optional[str]:
    """
    Copy the subset's log probabilities where Kaggle will package them.

    **This is what makes the decoder profilable at all.** Every decoder
    measurement this project has is either from calibrated *synthetic*
    acoustics -- 1.70 ms a frame, 1.02 seconds an utterance, the table
    `CLAUDE.md` carries -- or from a five-hour CI run that reports one
    number at the end. The sweep then measured **2.55 seconds an
    utterance** on real posteriors, so the synthetic figure is optimistic
    by 2.5 to 4x and nothing has ever profiled the search on acoustics
    that a model actually produced.
    A few dozen utterances of log probabilities is all it takes, and
    `/kaggle/working` is the only part of a session that outlives it: the
    graph can be rebuilt on a developer machine in seconds from the
    committed lexicon and the ARPA, so the posteriors are the one
    ingredient that cannot be had locally -- mini-librispeech is FLAC and
    `flac` is not on every machine.

    Arguments
    ---------
    recipe: str
        The recipe directory.
    subset: str
        The trimmed prediction directory the sweep built.
    kept: int
        How many utterances it holds, for the report.

    Returns
    -------
    Optional[str]
        Where the archive was written, or None when there is nowhere to
        put it or kaldiio could not read it.
    """
    if not os.path.isdir(PUBLISHED):
        report("NOTE", f"{PUBLISHED} is absent, so the probe stays put")
        return None
    try:
        import kaldiio
    except ImportError as error:  # pragma: no cover -- installed above
        report("NOTE", f"no kaldiio, so no probe archive: {error}")
        return None

    source = os.path.join(subset, "output.scp")
    target = os.path.join(PUBLISHED, "probe")
    written = 0
    with kaldiio.WriteHelper(f"ark,scp:{target}.ark,{target}.scp") as writer:
        for uttid, array in kaldiio.load_scp_sequential(source):
            writer(uttid, array)
            written += 1
    shutil.copyfile(
        os.path.join(subset, "ref.wrd.trn"), os.path.join(PUBLISHED, "probe.ref.trn")
    )
    size = os.path.getsize(f"{target}.ark") / 1e6
    report(
        "probe",
        f"{written} of {kept} utterances, {size:.0f}MB at {target}.ark -- "
        f"real log probabilities, which is what the decoder has never "
        f"been profiled on",
    )
    return f"{target}.ark"


def predict(recipe: str, environment: dict) -> bool:
    """
    Stage 6, against the **training** language directory.

    The recipe points stage 6 at `data/lang_test_tgsmall_<topo>`, which
    stage 4 builds with OpenFST -- absent here. Nothing in prediction
    reads the grammar: the language directory supplies the token table
    and the topology, and `data/lang_<topo>` from stage 3 has both. So
    this calls `run/predict.sh` directly rather than `run.sh --stage 6`,
    which is the same reason stage 4 is skipped rather than fixed.

    Arguments
    ---------
    recipe: str
        The recipe directory.
    environment: dict
        The environment the recipe runs in.

    Returns
    -------
    bool
        Whether the log probabilities were written.
    """
    started = time.time()
    status = run(
        predict_command(ranks()),
        cwd=recipe,
        env=environment,
    )
    if status:
        report("FAIL", "prediction failed")
        return False
    report("OK", f"predicted {RECOG_SET} in {time.time() - started:.0f}s")
    return True


def keep_checkpoint(recipe: str) -> Optional[str]:
    """
    Copy the trained checkpoint where Kaggle will package it.

    The session's disc is discarded when it ends, so a kernel that
    trains for forty minutes and then fails in its own harness -- which
    is what the first sweep did -- leaves nothing to retry from. The
    copy is `best.pt` dereferenced, because it is a symlink where the
    platform allows one and a link would arrive dangling.

    Arguments
    ---------
    recipe: str
        The recipe directory.

    Returns
    -------
    Optional[str]
        Where it was put, or None when there was nothing to copy or
        nowhere to put it -- a local run has no `/kaggle/working`.
    """
    source = os.path.join(recipe, "exp", f"rnnp-{TOPOS}", "checkpoints", "best.pt")
    if not os.path.isdir(PUBLISHED):
        report("NOTE", f"{PUBLISHED} is absent, so the checkpoint stays put")
        return None
    if not os.path.isfile(source):
        report("NOTE", f"no checkpoint at {source}")
        return None
    target = os.path.join(PUBLISHED, f"best-{TOPOS}.pt")
    shutil.copyfile(os.path.realpath(source), target)
    report(
        "kept",
        f"{target}, {os.path.getsize(target) / 1e6:.0f}MB -- "
        f"`kaggle kernels output` will carry it",
    )
    return target


def sweep(recipe: str, environment: dict) -> int:
    """
    Time the same utterances at each `--nj`, and compare the hypotheses.

    Arguments
    ---------
    recipe: str
        The recipe directory.
    environment: dict
        The environment the recipe runs in.

    Returns
    -------
    int
        0 when every shard count decoded, 1 otherwise.
    """
    pred = os.path.join(recipe, "exp", f"rnnp-{TOPOS}", f"pred_{RECOG_SET}")
    subset = os.path.join(recipe, "exp", f"rnnp-{TOPOS}", "sweep_input")
    utt2spk = os.path.join(recipe, "data", RECOG_SET, "utt2spk")
    kept = subset_predictions(pred, subset, SWEEP_UTTERANCES, utt2spk)
    if not kept:
        report("FAIL", "the subset is empty")
        return 1
    # Before the sweep rather than after: the timings are what the sweep
    # is for, and a failure in them must not cost the archive.
    publish_probe(recipe, subset, kept)

    rows = []
    hypotheses = {}
    for shards in SWEEP_NJ:
        out = os.path.join(recipe, "exp", f"rnnp-{TOPOS}", f"sweep_nj{shards}")
        command = [
            sys.executable,
            "-u",
            "run/decode_k2.py",
            f"data/{RECOG_SET}",
            f"data/lang_{TOPOS}",
            os.path.relpath(subset, recipe),
            os.path.relpath(out, recipe),
            "--lexicon",
            "data/local/dict_nosp/lexicon.txt",
            "--arpa",
            "data/local/lm/lm_tgsmall.arpa.gz",
            "--topo",
            TOPOS,
            "--nj",
            str(shards),
            "--sil_prob",
            "0.5",
            "--position_dependent_phones",
        ]
        print(f"\n$ {' '.join(command)}", flush=True)
        started = time.time()
        completed = subprocess.run(
            command,
            cwd=recipe,
            env=environment,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        wall = time.time() - started
        # Printed whole: a sweep point that failed is the one whose
        # output is wanted, and the timings are parsed out of it below.
        print(completed.stdout, flush=True)
        if completed.returncode:
            report("FAIL", f"--nj {shards} exited with {completed.returncode}")
            return 1
        timings = intervals(completed.stdout.splitlines())
        rows.append((shards, wall, timings))
        search = timings.get("search")
        report(
            f"nj {shards}",
            f"{wall:.0f}s wall, graph {timings.get('build', float('nan')):.0f}s, "
            f"search {search:.1f}s"
            + (
                f" = {search / SWEEP_UTTERANCES:.2f}s an utterance"
                if search is not None
                else ""
            ),
        )
        path = os.path.join(out, "aw_1.0", "hyp.wrd.trn")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                hypotheses[shards] = handle.read()

    print("\n| nj | search (s) | s an utterance | speedup |", flush=True)
    print("| --- | --- | --- | --- |", flush=True)
    base = rows[0][2].get("search") if rows else None
    for shards, _, timings in rows:
        search = timings.get("search")
        if search is None:
            print(f"| {shards} | unknown | | |", flush=True)
            continue
        speedup = f"{base / search:.2f}x" if base else ""
        print(
            f"| {shards} | {search:.1f} | "
            f"{search / SWEEP_UTTERANCES:.2f} | {speedup} |",
            flush=True,
        )

    # Free, and a property worth checking on real acoustics: the
    # hypotheses are meant to be byte-identical for every `--nj`, which
    # `in_scp_order` makes true by construction rather than by the
    # accident of a contiguous split.
    distinct = set(hypotheses.values())
    if len(distinct) > 1:
        report("FAIL", f"{len(distinct)} distinct hypothesis files across --nj")
        return 1
    if hypotheses:
        report("OK", f"identical hypotheses at every --nj ({len(hypotheses)} runs)")
    return 0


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
    world = ranks()
    report(
        "ranks",
        f"{world} -- the recipes default to one because no CI tier has a "
        f"GPU"
        + (
            "; with more than one the effective batch grows and the steps "
            "an epoch fall, so this curve is not comparable with the "
            "single-rank CI run's"
            if world > 1
            else ""
        ),
    )
    status = run(
        training_command(world),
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

    keep_checkpoint(recipe)

    if not PREDICT:
        return 0
    if not predict(recipe, environment):
        return 1
    if not SWEEP_NJ:
        return 0
    return sweep(recipe, environment)


if __name__ == "__main__":
    sys.exit(main())
