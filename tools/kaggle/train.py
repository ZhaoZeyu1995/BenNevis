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

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from typing import List, Optional, Tuple

#: Where the k2 CUDA wheels are listed. Scraped rather than guessed, for
#: the reason `smoke.py` gives: the CUDA minor version k2 builds against
#: moves, and a guessed filename fails as "no matching distribution",
#: which reads like a broken network rather than a missing build.
K2_CUDA_INDEX = "https://k2-fsa.github.io/k2/cuda.html"

#: What CI and `docker/Dockerfile` pin. Reported when Kaggle differs,
#: never installed over Kaggle's own torch -- replacing that is a
#: multi-gigabyte download that can leave the image's CUDA setup
#: inconsistent.
PINNED_TORCH = "2.11.0"

#: The recipe, and the corpus it fetches in stage 0. **Substituted into
#: the copy that is pushed**, the way the username and the branch are, so
#: one script serves both kernels rather than two near-identical files
#: drifting apart.
REPOSITORY = "https://github.com/ZhaoZeyu1995/BenNevis"
RECIPE = "egs/yesno/asr"
TOPOS = "ctc"

#: Every topology this dispatch should train, in order. Empty means
#: `TOPOS` alone, which is what every dispatch so far has done.
#:
#: **This exists because the topology zoo is the project's distinctive
#: contribution and seven of its eight members have never been measured
#: on mini-librispeech.** `CLAUDE.md` records the reason -- "at 36
#: minutes an epoch the other seven topologies have never been trained
#: on this corpus" -- and a conformer costs about 2.0 minutes an epoch
#: on a T4, so the cost argument is gone and the measurement is a
#: campaign rather than a research project.
#:
#: One session, not one per topology: Kaggle has no cache, so each
#: dispatch re-downloads a 458MB corpus and rebuilds the language
#: directories. The preparation is shared and the per-topology work is
#: sequential, so a session killed at its 12-hour limit has **complete**
#: results for the topologies it finished -- the same reason the
#: determinisation probe writes each row as it lands rather than at the
#: end, three measurements in this project having already been lost to a
#: job that died with its results only in a log.
TOPOLOGIES: Tuple[str, ...] = ()
MAX_EPOCHS = 20

#: Which set to predict and decode, when `PREDICT` is on. Named rather
#: than read out of `run.sh`, because `recog_sets` is a shell variable in
#: a file this kernel never sources.
RECOG_SET = "test_yesno"

#: Which model the recipe trains, matching its `conf/model/<name>.yaml`
#: and the `model=` variable in its `run.sh`. Substituted at push time
#: like the constants around it.
#:
#: **It decides a path as well as a model**, which is why it is a
#: constant rather than an override: the recipe writes to
#: `exp/<model>-<topo>`, and this was the literal `rnnp` in eleven places
#: here. Training a different encoder with that literal left behind would
#: have trained the right model and then predicted, decoded and scored
#: the *previous* run's checkpoint from `exp/rnnp-ctc` -- a WER that
#: looks like a result and belongs to another model, which is the
#: wrong-rather-than-broken shape this project keeps recording.
MODEL = "rnnp"

#: Extra Hydra overrides for stage 5, one `key=value` to an entry.
#: Substituted at push time like the constants around it.
#:
#: **This exists so that tuning the recipe does not need a commit per
#: experiment.** The kernel clones a branch, so a change to
#: `conf/model/*.yaml` or `conf/opts/default.yaml` has to be pushed to
#: GitHub before a run can see it -- which makes a learning-rate sweep
#: four commits of configuration nobody wants in the history. An
#: override travels in this file instead, which *is* pushed directly to
#: Kaggle, so the repository records the settings that were adopted
#: rather than every one that was tried.
#:
#: Flags passed to **every** `run.sh` invocation, as whole tokens --
#: `("--speed_perturb", "true")`, for instance.
#:
#: **It is every invocation on purpose, and the `--lm` work is why.** This
#: kernel calls `run.sh` twice, once for stages 0 to 3 and once for stage
#: 5, because stage 4 needs OpenFST. A recipe option that reaches only one
#: of them is the defect CLAUDE.md records from run 47208675051: the flag
#: arrived for the graphs and not for the lexicon, and the run died on a
#: missing file -- loudly only by luck, since had the file existed it
#: would have decoded quietly worse. Speed perturbation has exactly that
#: shape, the perturbation happening in stage 2 and the training that
#: reads it in stage 5, so `--speed_perturb true` given to one call alone
#: would train on five hours while reporting fifteen, or on fifteen while
#: normalising against five.
#:
#: `tests/kaggle/test_train_kernel.py` asserts these reach every
#: invocation the kernel makes, rather than any one of them.
RECIPE_OPTS: Tuple[str, ...] = ()

#: Two things to know before writing one. `run.sh` interpolates
#: `${hydra_opts}` **unquoted**, so each space-separated token becomes
#: its own argument and a value may not contain a space -- write a dict
#: as `{a:1,b:2}` with none. And a key the configuration does not
#: already have needs Hydra's `+` prefix, which is how SpecAugment is
#: turned on: it ships commented out, so it is an addition rather than
#: an override.
HYDRA_OPTS: Tuple[str, ...] = ()

#: A published checkpoint to start training from, as `(url, sha256)`. Only its
#: weights are loaded: the optimiser, the schedule and the epoch count start
#: afresh. Empty trains from scratch.
INIT_CHECKPOINT: Tuple[str, ...] = ()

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

#: The exact commit to run, or empty for whatever `BRANCH` points at.
#:
#: **A dispatch clones at execution time, not at push time, and the two
#: can be hours apart.** A conformer run sat QUEUED for about four hours,
#: cloned `master` when it finally started, and got a commit merged
#: *after* it was dispatched -- one that happened to change the very
#: Hydra key the dispatch overrode, so it died in ten seconds naming it.
#: That is the lucky case. A commit landing in that window which changed
#: *behaviour* rather than a key would have produced a measurement of
#: something other than what was dispatched, and the number would have
#: looked perfectly reasonable: this project's own "wrong rather than
#: broken" shape, reaching the one lane whose whole purpose is to produce
#: readings.
#:
#: So a dispatch should pin this, and the push helper is the right place
#: to do it -- `git rev-parse HEAD` costs nothing and makes every Kaggle
#: figure reproducible against a commit rather than against a branch and
#: a timestamp. It is left empty by default so a local or Colab run still
#: works with no arguments, and `BRANCH` is still cloned first, because
#: `--depth 1` with a SHA is not a thing `git clone` does.
COMMIT = os.environ.get("BENNEVIS_COMMIT", "")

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

#: Whether to profile the training step instead of training, and at
#: which batch sizes.
#:
#: **This exists because a T4 runs this recipe's step in about 181ms
#: where a laptop CPU runs it in 326ms** -- 1.8x, on a workload an
#: accelerator should win by an order of magnitude. At
#: `max_sum_dur: 30.0` against a mean utterance of 11.85s a batch holds
#: about 2.5 utterances, so the suspicion is that the GPU is latency
#: bound rather than slow, and the way to settle it is to sweep the
#: batch and read the **per-utterance** cost. A step that costs 4.4x for
#: 4x the data is not compute scaling, which is how the CPU reading in
#: CLAUDE.md came to say raising the batch is harmful -- a statement
#: about a 16GiB runner's stored activations rather than about a 16GB
#: accelerator.
#:
#: It runs after stages 0 to 3 and instead of training, because what it
#: needs is a language directory rather than a model: the features are
#: synthetic, so the shape is controlled rather than whatever the corpus
#: happened to give.
PROBE = False

#: The batch sizes to sweep. The first is the recipe's own, so every
#: later row is a ratio against what is shipped.
PROBE_BATCHES: Tuple[int, ...] = (2, 4, 8, 16, 32)

#: Timed steps a batch size, after `PROBE_WARMUP` discarded ones.
PROBE_STEPS = 20
PROBE_WARMUP = 5

#: mini-librispeech's mean utterance at a 10ms shift, so a row is
#: directly comparable with an epoch.
PROBE_FRAMES = 1185

#: Whether the sweep also measures mixed precision: "off", "on" or
#: "both".
#:
#: **"both" is the only form that measures it**, and that is a
#: correction rather than a preference. AMP's reach was first estimated
#: at 6% of a step from the encoder's *forward* alone -- 12.3ms of 79.5
#: -- which ignored the encoder's **backward**, a pass AMP accelerates
#: equally and which is 51% to 55% of the step. The phase table does not
#: split the backward between the encoder and k2's intersection, so the
#: share cannot be read off it at any batch size; running each size
#: twice and dividing is the whole measurement.
PROBE_AMP = "off"
SWEEP_NJ = ()
SWEEP_UTTERANCES = 64

#: Whether to decode the **whole** recognition set and score it, which is
#: what makes this lane produce a WER rather than a timing. Substituted
#: at push time like the three above, and off by default for the same
#: reason: a training kernel is not meant to decode.
#:
#: **This is the measurement the GPU lane has never been able to make.**
#: Two mini-librispeech runs here trained a model 4.2x to 7.5x quicker
#: than a CI runner and verified the training equivalent to 0.0008 of
#: final validation loss -- and neither produced a WER, because
#: `run.sh`'s stage 4 builds the decoding graphs with six OpenFST
#: programs the image has not got, and stage 6 and stage 10 read the
#: directory stage 4 writes.
#:
#: They need not. `decode_k2.py` builds its graph in k2 from the lexicon
#: and the ARPA, and reads only `words.txt`, `phones.txt` and
#: `k2/tokens.txt` from the language directory -- all of which stage 3
#: writes into `data/lang_<topo>`, and all of which are byte-identical to
#: stage 4's copies, because `prepare_graph.sh` builds its own directory
#: with the same `prepare_topo.sh` from the same `phones.txt`. So the
#: whole BenNevis lane -- train, predict, decode, score -- needs no
#: OpenFST, and the sweep below has in fact been decoding this way for
#: several runs already. The only thing missing was decoding the full set
#: instead of 64 utterances and reading the WER off the end.
SCORE = False

#: How many shards the scoring decode runs. **4, not 8**, and measured:
#: the sweep on this very hardware gave 3.74x on four cores at `--nj 4`
#: against 3.57x at `--nj 8`, so eight processes on a four-core session
#: are 4% *worse* than four rather than better.
SCORE_NJ = 4

#: Train the **neural language model** instead of an acoustic model.
#:
#: A lane of its own rather than a stage of the recipe, because it shares
#: nothing with one: it reads no audio, builds no features, needs no
#: language directory and never touches k2. What it wants is
#: `librispeech-lm-norm.txt.gz` and a GPU.
TRAIN_LM = False

#: The training text's filename, and **where it is not**.
#:
#: `local/download.py` puts it in the *corpus* directory, not in
#: `--lm-dir`: every other language-model file is symlinked into the
#: latter, and `LM_LINKS` deliberately omits this one because it is
#: training data rather than a model, and a symlink beside the n-grams
#: would make it look like something `format_lm.sh` could be pointed at.
#:
#: Written out here because this kernel is one standalone file and cannot
#: import `download.py`, whose repository is cloned at run time -- so the
#: coupling is pinned by a test instead, which is the arrangement
#: `PINNED_TORCH` and the recipe's own flags already use.
LM_TEXT_NAME = "librispeech-lm-norm.txt.gz"

#: How many sentences of the corpus to read. **Not a quality knob so much
#: as a memory one**: `run/train_lm.py` holds the encoded corpus,
#: measured at 272 bytes a sentence, so a million cost 0.3GB, five
#: million 1.4GB and all forty million 10.9GB -- which does not fit
#: beside a model on a 13GB session. Two million is comfortable and
#: leaves room for the model.
LM_SENTENCES = 2000000

#: BPE merges, so a vocabulary of about this plus the alphabet. 5,000
#: pieces over 512 dimensions is 21.5M parameters, of which 12% is the
#: embedding; a word-level softmax over 206,507 words would be some 100M,
#: which is the whole reason this lane is subword.
LM_MERGES = 5000

#: The model's shape. Six layers at 512 is **21.5M parameters**, which is
#: a guess rather than a measurement -- the first reading is what says
#: whether it should be larger. 768 by 8 would be 60.6M.
LM_STATE = 512
LM_HEAD = 8
LM_LAYER = 6

#: The longest sentence in pieces. **A floor on coverage rather than a
#: tuning knob**: a hypothesis longer than this cannot be priced and its
#: utterance is left as the decode had it, so lowering it silently
#: narrows what rescoring reaches.
LM_CTX = 256

#: Optimiser updates, the batch, and the rate. The warmup is
#: `train_lm.py`'s own default and for the acoustic lane's reason: a
#: pre-norm Transformer trains without one and trains better with.
#:
#: **100,000 rather than 20,000, because the first reading had not seen
#: the corpus once.** 2,000,000 sentences at a batch of 64 is 31,250
#: updates an epoch, so 20,000 steps was **0.64 of one pass** -- and its
#: loss was still falling, 0.072 nats over the last quarter, for a
#: perplexity of 81.0 and a WER of 29.51% against the 4-gram's 28.56%.
#: 100,000 is 3.2 passes. The arithmetic that says it fits: that run
#: spent 94.6 minutes in total of which **59.7 was learning the BPE**,
#: which is paid once whatever the step count, so five times the
#: training is about 150 minutes of optimiser and some four hours in
#: all, against a 12-hour session.
#:
#: Two things this does **not** fix, both worth knowing before the next
#: reading is read. The rate is **constant after the warmup** --
#: `train_lm.py` has no decay -- so five times the steps is five times
#: at 3e-4 rather than a schedule that anneals, and a 100,000-step run
#: is the first one long enough for that to cost anything. And there is
#: **no held-out split**, so the perplexity this prints is a training
#: figure and overfitting at 3.2 passes would not show in it at all; the
#: WER is the only reading that can say.
LM_STEPS = 100000
LM_BATCH = 64
LM_LR = 3e-4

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


def checkout_commit() -> bool:
    """
    Move the shallow checkout onto `COMMIT`.

    A `--depth 1` clone holds one commit, so the pinned one has to be
    fetched before it can be checked out. GitHub serves an arbitrary
    reachable SHA to a `git fetch`, which is what makes this a fetch of
    one object rather than a full clone of the history.

    **It must be the full forty characters, and this was measured rather
    than assumed.** `git fetch --depth 1 origin d28b8da` against the real
    remote answers `couldn't find remote ref d28b8da`, where the same
    fetch of `d28b8dae0194f8992048fc1e19e55da530936935` succeeds -- the
    wire protocol asks for an object by name and an abbreviation is not
    one. So an abbreviated pin is refused *here*, with the reason, rather
    than at the fetch: git's own message reads as "that commit is not
    pushed", which is a different problem and would send the next reader
    to look for it in the wrong place.

    It is **fatal** when it fails, rather than falling back to the branch
    tip. A dispatch that asked for a commit and silently got another is
    the whole defect this exists to prevent: the run would succeed and
    the reading would belong to code nobody chose.

    Returns
    -------
    bool
        Whether the checkout is now at `COMMIT`.
    """
    if len(COMMIT) != 40 or any(c not in "0123456789abcdef" for c in COMMIT):
        report(
            "FAIL",
            f"COMMIT must be a full 40-character sha, not {COMMIT!r} -- "
            "the fetch protocol cannot resolve an abbreviation",
        )
        return False
    if run(["git", "fetch", "--depth", "1", "origin", COMMIT], cwd=CHECKOUT):
        report("FAIL", f"could not fetch {COMMIT} -- is it pushed?")
        return False
    if run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=CHECKOUT):
        report("FAIL", f"could not check out {COMMIT}")
        return False
    return True


def refuse_a_cpu_session() -> bool:
    """
    Whether this session has the accelerator the dispatch asked for.

    **A session without a GPU is the failure this exists to make
    loud.** Kaggle hands out a CPU session when the weekly GPU quota is
    spent, and nothing about it announces itself: `ranks()` returns
    `NGPU` whatever is present, deliberately, so that a CPU session
    still runs a smoke test. For a *training* dispatch that is the wrong
    kindness. A conformer costs about 2.0 minutes an epoch on a T4 and
    20 to 70 on four CPU cores, so a 60-epoch run cannot finish inside
    Kaggle's 12-hour session limit -- it would be killed partway, having
    spent a session and produced no checkpoint and no reading, with the
    only evidence a slow epoch line nobody was watching.

    **It refuses rather than falling back to one epoch or to the CPU**,
    for the reason `BenNevis.utils.platform` already gives about an
    explicitly requested device: a run that asked for CUDA and quietly
    got the CPU would waste hours before anyone noticed. `NGPU = 0`
    means "every visible device" and so asks for nothing in particular;
    it is left alone, which is what keeps a local or Colab CPU run
    working.

    Returns
    -------
    bool
        True when the dispatch may proceed.
    """
    if NGPU <= 0:
        return True
    try:
        import torch

        count = torch.cuda.device_count()
    except Exception as error:  # noqa: BLE001 -- treat any failure as none
        report("FAIL", f"could not count the GPUs: {error}")
        return False
    if count >= NGPU:
        return True
    report(
        "FAIL",
        f"NGPU={NGPU} but this session has {count} CUDA device(s) -- "
        "the GPU quota is probably spent. Refusing rather than training "
        "on the CPU, which cannot finish inside a 12-hour session.",
    )
    return False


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


def topologies() -> Tuple[str, ...]:
    """
    The topologies this dispatch runs, in order.

    `TOPOLOGIES` when it is set and `(TOPOS,)` otherwise, so a dispatch
    that names one topology behaves exactly as it did before this
    existed.
    """
    return TOPOLOGIES or (TOPOS,)


def initial_checkpoint_path() -> str:
    """Where `fetch_initial_checkpoint` leaves the starting weights."""
    return os.path.join(os.path.dirname(CHECKOUT), "init.pt")


def fetch_initial_checkpoint() -> bool:
    """
    Download `INIT_CHECKPOINT` and check its digest.

    Returns
    -------
    bool
        Whether training may start: the file is there and is the one named,
        or none was asked for.
    """
    if not INIT_CHECKPOINT:
        return True
    url, wanted = INIT_CHECKPOINT
    path = initial_checkpoint_path()
    try:
        urllib.request.urlretrieve(url, path)
    except OSError as error:
        report("FAIL", f"could not download {url}: {error}")
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != wanted:
        report("FAIL", f"{url} has sha256 {digest.hexdigest()}, not {wanted}")
        return False
    report("OK", f"training starts from {url}")
    return True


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
    start: Tuple[str, ...] = ()
    if INIT_CHECKPOINT:
        start = (f"+ckpt={initial_checkpoint_path()}", "+load_weights_only=true")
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
        "--model",
        MODEL,
        *RECIPE_OPTS,
        "--hydra_opts",
        " ".join((f"trainer.max_epochs={MAX_EPOCHS}",) + start + tuple(HYDRA_OPTS)),
    ]


def probe_command(recipe: str) -> List[str]:
    """
    How the step probe is invoked, as an argument list.

    Lifted out of `main` for the reason `training_command` was: so the
    flags reaching it can be asserted without a GPU, a corpus or an
    hour. The one that would go wrong quietly is `--lang-dir` -- a
    directory that does not exist makes the probe raise, which is loud,
    but a directory belonging to **another topology** would profile a
    different output width and read as a perfectly good measurement.

    Arguments
    ---------
    recipe: str
        The recipe directory, absolute.

    Returns
    -------
    List[str]
        The argument list, never a shell string.
    """
    return [
        sys.executable,
        os.path.join(CHECKOUT, "tools", "profile", "train_step_probe.py"),
        "--recipe",
        recipe,
        # Derived from TOPOS rather than written out: the lang directory
        # a topology prepares is the only one whose token table matches
        # the width the probe builds the model at.
        "--lang-dir",
        os.path.join(recipe, "data", f"lang_{TOPOS}"),
        "--batches",
        *[str(size) for size in PROBE_BATCHES],
        "--frames",
        str(PROBE_FRAMES),
        "--steps",
        str(PROBE_STEPS),
        "--warmup",
        str(PROBE_WARMUP),
        "--amp",
        PROBE_AMP,
        "--json",
        os.path.join(PUBLISHED, "step-cost.json"),
    ]


def preparation_command() -> List[str]:
    """
    How stages 0 to 3 are invoked.

    Lifted out of `main` for the same reason `training_command` was: so
    that the flags reaching it can be asserted without a GPU or an hour.
    This is the call that runs the **features**, so it is the one speed
    perturbation acts in -- and giving `RECIPE_OPTS` to the training call
    alone would perturb nothing while training as though it had.

    **It passes `--topos` too, and not passing it was a defect that
    confined this kernel to `ctc`.** Stage 3 is `prepare_topo.sh`, which
    writes `data/lang_<topo>`; with no flag it built whatever `run.sh`
    defaults to -- `ctc` on mini-librispeech -- while
    `training_command` asked for `data/lang_${TOPOS}`. Those coincide
    for `ctc` alone, so `TOPOS` was a setting that silently worked for
    one value: exactly run 47208675051's shape, a recipe flag reaching
    one invocation of two. It passes **every** topology of the campaign,
    because the language directories are built once and reused by each
    training call in turn.

    Returns
    -------
    List[str]
        The argument list, never a shell string.
    """
    return [
        "./run.sh",
        "--stop_stage",
        "3",
        "--topos",
        " ".join(topologies()),
        # **This lane does not decode, so it does not fetch the rescoring
        # model.** mini-librispeech's recipe now rescores by default,
        # which makes stage 0 fetch `tglarge` -- 759MB that stages 0 to 3
        # and the training never open. Kaggle has no cache, so that is
        # paid afresh on every dispatch, and openslr has been measured
        # here at 68 KB/s in the bad case: the same all-or-nothing waste
        # that `--lms` was introduced to remove, arriving from the other
        # direction as a default.
        #
        # Passed to **this** call and not to the training one, which is
        # the opposite of the `--lm` defect's shape and safe for the same
        # reason it was unsafe there: `rescore_lm` acts in stage 0 and
        # stage 10, this kernel runs neither stage 10 nor any decode, and
        # the download is what is being declined. A flag that reached one
        # call and mattered to both would be the defect; this one matters
        # to a stage that is not run.
        "--rescore_lm",
        "",
        *RECIPE_OPTS,
    ]


def lm_text_command() -> List[str]:
    """
    How the language-model text is fetched, and nothing else with it.

    **`--parts` with nothing after it takes no audio.** This lane reads no
    wave, so 458MB of flac is pure cost on a platform with no cache and
    an openslr mirror measured here at 68 KB/s in the bad case. `--lms`
    likewise asks for the smallest n-gram rather than the three Kaldi
    fetched: nothing here reads an n-gram at all, and one is the fewest
    the flag accepts.

    Returns
    -------
    List[str]
        The argument list, never a shell string.
    """
    return [
        "local/download.py",
        "--corpus",
        "corpus",
        "--data-url",
        "https://www.openslr.org/resources/31",
        "--lm-url",
        "https://www.openslr.org/resources/11",
        "--lm-dir",
        "data/local/lm",
        "--lms",
        "tgsmall",
        "--lm-text",
        "--parts",
    ]


def lm_training_command() -> List[str]:
    """
    How `run/train_lm.py` is invoked.

    Lifted out of `main` for the reason every other command builder here
    was: so the flags reaching it can be asserted in tier 1 rather than
    by a session that costs hours. The defect this prevents is the one
    `--compress` and `--position-dependent-phones` both taught -- *a flag
    read out of a script is not a flag the script passes*.

    Returns
    -------
    List[str]
        The argument list, never a shell string.
    """
    return [
        "python3",
        "-m",
        "BenNevis.run.train_lm",
        "--text",
        # **`corpus/`, not `data/local/lm/`, and that mistake cost a
        # 29-minute download.** Every *other* language-model file is
        # symlinked into `--lm-dir`, so the path looked obvious -- but
        # `LM_LINKS` deliberately omits the training text, and
        # `test_the_training_text_is_not_an_n_gram` says why: it is not a
        # model, and a symlink beside the n-grams would make it look like
        # one `format_lm.sh` could be pointed at. It is training data and
        # lives where bulk downloads live.
        #
        # So the path is derived from `download.py` rather than written
        # out again -- two spellings of one location is how the two come
        # to disagree, and this is already the disagreement.
        f"corpus/{LM_TEXT_NAME}",
        "--out",
        f"{PUBLISHED}/lm/subword-lm.pt",
        "--sentences",
        str(LM_SENTENCES),
        "--merges",
        str(LM_MERGES),
        "--n-state",
        str(LM_STATE),
        "--n-head",
        str(LM_HEAD),
        "--n-layer",
        str(LM_LAYER),
        "--n-ctx",
        str(LM_CTX),
        "--max-steps",
        str(LM_STEPS),
        "--batch-size",
        str(LM_BATCH),
        "--lr",
        str(LM_LR),
    ]


def predicted_checkpoint() -> str:
    """
    The checkpoint the recipe's own stage 6 predicts with.

    `avg<N>.pt` where the recipe averages N epochs and `best.pt` where it
    does not. `--average N` in `RECIPE_OPTS` wins, and otherwise it is the
    recipe's default, read from the clone for the reason `recipe_lm` is.

    Returns
    -------
    str
        A file name in the training's `checkpoints` directory.
    """
    options = list(RECIPE_OPTS)
    if "--average" in options:
        count = options[options.index("--average") + 1]
    else:
        path = os.path.join(CHECKOUT, RECIPE, "run.sh")
        with open(path, "r", encoding="utf-8") as handle:
            found = re.search(r"^average=(\d+)$", handle.read(), re.M)
        if not found:
            raise SystemExit(f"{path} declares no average=")
        count = found.group(1)
    return "best.pt" if count == "0" else f"avg{count}.pt"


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
        f"exp/{MODEL}-{TOPOS}/checkpoints/{predicted_checkpoint()}",
        f"exp/{MODEL}-{TOPOS}/pred_{RECOG_SET}",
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
    source = os.path.join(recipe, "exp", f"{MODEL}-{TOPOS}", "checkpoints", "best.pt")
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
    # `--average N` in RECIPE_OPTS leaves an `avgN.pt` beside it.
    folder = os.path.dirname(source)
    for name in sorted(os.listdir(folder)):
        if re.fullmatch(r"avg\d+\.pt", name):
            kept = os.path.join(PUBLISHED, f"{name[:-3]}-{TOPOS}.pt")
            shutil.copyfile(os.path.join(folder, name), kept)
            report("kept", kept)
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
    pred = os.path.join(recipe, "exp", f"{MODEL}-{TOPOS}", f"pred_{RECOG_SET}")
    subset = os.path.join(recipe, "exp", f"{MODEL}-{TOPOS}", "sweep_input")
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
        out = os.path.join(recipe, "exp", f"{MODEL}-{TOPOS}", f"sweep_nj{shards}")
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
            arpa_path(),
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


def corpus() -> str:
    """
    The corpus the recipe belongs to, which names its WER ledger.

    Derived from `RECIPE` rather than stated, so a kernel pushed for a
    different recipe cannot be compared against the wrong ledger -- the
    failure would be a plausible-looking number, which is the shape this
    project keeps meeting.
    """
    return os.path.basename(os.path.dirname(RECIPE))


def recipe_lm() -> str:
    """
    The grammar suffix the recipe decodes with, read off the recipe.

    **Not a constant here, because a constant here is a second copy of
    the recipe's own default and it has already cost a run.** #177 moved
    `egs/mini_librispeech/asr/run.sh` from `lm=tgsmall` to `lm=tgmed`,
    and stage 0 then fetched `tgmed` alone -- 40MiB instead of 815MB,
    which is the point of #176 -- while this kernel went on asking
    `decode_k2.py` for `data/local/lm/lm_tgsmall.arpa.gz`. A 60-epoch
    run trained to completion and died in its scoring decode on
    `FileNotFoundError`, with the checkpoint intact and no WER. The PR
    that moved the default claimed there was one copy of the suffix in
    the repository; there were four, and this was one of them.

    So it is derived, in this order:

    - `--lm X` in `RECIPE_OPTS`, which overrides the recipe's default
      for every `run.sh` invocation and must therefore override it
      here too;
    - otherwise the `lm=` default in the recipe's own `run.sh`, which
      is the file stage 0 reads to decide what to fetch.

    Read at runtime from the clone rather than substituted at push
    time, so a dispatch cannot pin a commit whose recipe disagrees with
    what this kernel asks for -- the two are then the same file.

    Returns
    -------
    str
        A suffix such as `tgsmall` or `tgmed`.
    """
    options = list(RECIPE_OPTS)
    if "--lm" in options:
        index = options.index("--lm")
        if index + 1 < len(options):
            return options[index + 1]
        raise SystemExit("RECIPE_OPTS ends in --lm with no value")
    # **`CHECKOUT`, not a relative path.** This kernel's cwd is
    # `/kaggle/working`, and the clone is at `CHECKOUT` -- so a
    # relative `RECIPE/run.sh` resolves against a directory that holds
    # no checkout and raises `FileNotFoundError` two hours into a run,
    # in the scoring decode, after the training has been paid for. It
    # has done so **twice**: once on the `rnnp` three-mask run, which
    # CLAUDE.md records as "died in its scoring decode on #178's
    # defect", and once on the conformer three-mask run, because the
    # first time it was worked around by decoding the checkpoint in CI
    # rather than fixed. `read_ledger` already joins `CHECKOUT`; this
    # was the one reader that did not.
    path = os.path.join(CHECKOUT, RECIPE, "run.sh")
    with open(path, "r", encoding="utf-8") as handle:
        match = re.search(r"^lm=(\S+)$", handle.read(), re.M)
    if match is None:
        raise SystemExit(f"{path} has no lm= default to decode with")
    return match.group(1)


def arpa_path() -> str:
    """Where the recipe's chosen grammar lands, relative to the recipe."""
    return f"data/local/lm/lm_{recipe_lm()}.arpa.gz"


def score_command(shards: int) -> List[str]:
    """
    How the scoring decode is invoked, as an argument list.

    Four things in it are decisions.

    **The predictions are the whole set**, `pred_<RECOG_SET>`, not the
    sweep's 64-utterance subset -- a WER on a subset is not the ledger's
    number and must not be read as one. `score_command` and the sweep's
    builder are deliberately separate functions for that reason rather
    than one with a flag.

    **The language directory is stage 3's**, `data/lang_<topo>`, which is
    what makes this lane possible at all: stage 4's directory needs
    OpenFST and carries byte-identical symbol tables.

    **`--lexicon` and `--arpa` are passed**, so the graph is built in k2
    here, and the two settings that decide the lexicon are passed
    explicitly -- `--sil_prob 0.5` and `--position_dependent_phones`,
    matching this recipe's own stage 1. Getting either wrong builds a
    graph that is **wrong rather than broken**: it composes, it decodes,
    and every transcription is quietly worse.

    **No `--closure-beam`**, so the search is the one that ships.

    Arguments
    ---------
    shards: int
        How many decoder processes to fork, `--nj`.

    Returns
    -------
    List[str]
        The argument list, to run with `cwd` at the recipe.
    """
    return [
        sys.executable,
        "-u",
        "run/decode_k2.py",
        f"data/{RECOG_SET}",
        f"data/lang_{TOPOS}",
        f"exp/{MODEL}-{TOPOS}/pred_{RECOG_SET}",
        f"exp/{MODEL}-{TOPOS}/dec_k2_{RECOG_SET}",
        "--lexicon",
        "data/local/dict_nosp/lexicon.txt",
        "--arpa",
        arpa_path(),
        "--topo",
        TOPOS,
        "--nj",
        str(shards),
        "--sil_prob",
        "0.5",
        "--position_dependent_phones",
    ]


def read_results(path: str) -> Optional[dict]:
    """
    The figures out of `decode_k2.py`'s own `results.wrd.txt`.

    Parsed from the file rather than from the log, because the file is
    what the recipe's WER gate reads and a log line can be truncated by
    the output buffer. The format is one line:

        WER 47.52%  [9570/20138 words, 5322 sub, 4085 del, 163 ins]

    Arguments
    ---------
    path: str
        Where `decode_k2.py` wrote it.

    Returns
    -------
    Optional[dict]
        The WER and the four counts, or None when the file is absent or
        does not parse -- never a partial reading, since a missing count
        read as zero would make a broken decode look perfect.
    """
    if not os.path.isfile(path):
        return None
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    # **Anchored at the start of a line**, because `WER` is now a
    # *label* rather than the only thing a results file can begin with:
    # `decode_k2.py --oracle` writes `oracle WER ...` in the same format
    # to `results.wrd.oracle.txt`, and an unanchored search would read
    # that as a reading. This lane never asks for the oracle and never
    # names that path, so nothing was wrong -- but a figure that is a
    # ceiling being parsed as a WER is the "substring matched too much"
    # family this file keeps paying for, and the anchor costs a
    # character.
    found = re.search(
        r"^WER\s+([\d.]+)%\s+\[(\d+)/(\d+) words,\s+"
        r"(\d+) sub,\s+(\d+) del,\s+(\d+) ins\]",
        text,
        re.M,
    )
    if not found:
        return None
    return {
        "wer": float(found.group(1)),
        "errors": int(found.group(2)),
        "reference_words": int(found.group(3)),
        "substitutions": int(found.group(4)),
        "deletions": int(found.group(5)),
        "insertions": int(found.group(6)),
    }


def ledger_entry() -> Optional[dict]:
    """
    This corpus and topology's entry in the committed WER ledger.

    Returns
    -------
    Optional[dict]
        The topology's entry, or None when there is no ledger for this
        corpus or no entry for this topology. **A topology absent from a
        ledger is unmeasured, not passing**, so the caller reports that
        rather than treating the absence as a pass.
    """
    path = os.path.join(CHECKOUT, "tests", "golden", "wer", f"{corpus()}.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        ledger = json.load(handle)
    return (ledger.get("topologies") or {}).get(TOPOS)


def ledger_verdict(measured: dict, world: int) -> Optional[bool]:
    """
    Whether a measured WER is inside this corpus's gate, when the
    comparison is a fair one at all.

    **A multi-rank run is not comparable and returns None.** DDP gives
    each rank its own batches, so the effective batch doubles and the
    steps an epoch halve -- mini-librispeech's 894 become about 447 --
    and the model that comes out is legitimate but is not the model the
    ledger's readings came from. The first two-rank checkpoint measured
    here scored **59.05%** on a subset where the ledger scores 46.56%,
    so comparing one against `max_wer` would report a failure that is
    the rank count rather than the pipeline. That is why this returns
    three answers rather than two.

    Arguments
    ---------
    measured: dict
        What `read_results` returned.
    world: int
        How many ranks trained the checkpoint.

    Returns
    -------
    Optional[bool]
        True inside the gate, False outside it, None when the reading
        cannot be compared -- no ledger, no entry, or more than one rank.
    """
    if world != 1:
        return None
    entry = ledger_entry()
    if not entry or entry.get("max_wer") is None:
        return None
    return measured["wer"] <= entry["max_wer"]


def publish_scores(recipe: str) -> None:
    """
    Copy the decode's hypotheses, references and result line where Kaggle
    packages a kernel's output.

    The same reason the checkpoint is copied: the session is deleted and
    a WER whose transcriptions did not survive cannot be diffed against
    the next one. Best effort -- a failure here must not fail a decode
    that has already produced the number.
    """
    produced = os.path.join(
        recipe, "exp", f"{MODEL}-{TOPOS}", f"dec_k2_{RECOG_SET}", "aw_1.0"
    )
    wanted = [
        (os.path.join(produced, "hyp.wrd.trn"), "hyp.wrd.trn"),
        (os.path.join(produced, "results.wrd.txt"), "results.wrd.txt"),
        (
            os.path.join(
                recipe, "exp", f"{MODEL}-{TOPOS}", f"pred_{RECOG_SET}", "ref.wrd.trn"
            ),
            "ref.wrd.trn",
        ),
    ]
    for source, name in wanted:
        try:
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(PUBLISHED, name))
            else:
                report("NOTE", f"{source} is absent, so it was not published")
        except OSError as problem:
            report("NOTE", f"could not publish {name}: {problem}")


def score_full(recipe: str, environment: dict, world: int) -> int:
    """
    Decode the whole recognition set and report the WER against the
    ledger.

    Arguments
    ---------
    recipe: str
        The recipe directory, which is the working directory.
    environment: dict
        The environment the recipe runs under.
    world: int
        How many ranks trained the checkpoint, which decides whether the
        reading can be compared with the ledger at all.

    Returns
    -------
    int
        0 when the decode produced a WER inside the gate, or produced one
        that cannot be compared; 1 when the decode failed, produced no
        parseable result, or came out above `max_wer`.
    """
    command = score_command(SCORE_NJ)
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
    print(completed.stdout, flush=True)
    if completed.returncode:
        report("FAIL", f"the scoring decode exited with {completed.returncode}")
        return 1

    timings = intervals(completed.stdout.splitlines())
    produced = os.path.join(
        recipe, "exp", f"{MODEL}-{TOPOS}", f"dec_k2_{RECOG_SET}", "aw_1.0"
    )
    measured = read_results(os.path.join(produced, "results.wrd.txt"))
    publish_scores(recipe)
    if measured is None:
        # Loud, because the decode succeeded: the likeliest cause is a
        # missing `ref.wrd.trn`, which `decode_k2.py` warns about and
        # carries on from -- an unscored decode reporting success is the
        # silent skip this project keeps writing gates against.
        report(
            "FAIL",
            "the decode produced no parseable results.wrd.txt; if "
            f"pred_{RECOG_SET}/ref.wrd.trn is missing, nothing was scored",
        )
        return 1

    search = timings.get("search")
    report(
        "decoded",
        f"{wall:.0f}s wall at --nj {SCORE_NJ}"
        + (f", search {search:.0f}s" if search is not None else "")
        + f", graph {timings.get('build', float('nan')):.0f}s",
    )
    report(
        "WER",
        f"{measured['wer']:.2f}%  "
        f"[{measured['errors']}/{measured['reference_words']} words, "
        f"{measured['substitutions']} sub, {measured['deletions']} del, "
        f"{measured['insertions']} ins]",
    )

    verdict = ledger_verdict(measured, world)
    entry = ledger_entry()
    if verdict is None:
        if world != 1:
            report(
                "NOTE",
                f"trained on {world} ranks, so the effective batch and the "
                f"steps an epoch differ from the ledger's single-rank "
                f"readings -- this WER is a real measurement and is not "
                f"comparable with max_wer. Set NGPU = 1 for that.",
            )
        else:
            report(
                "NOTE",
                f"no ledger entry for {corpus()}/{TOPOS}, so the WER is "
                f"unmeasured against a gate rather than passing one",
            )
        return 0
    assert entry is not None
    if verdict:
        report(
            "PASS",
            f"{measured['wer']:.2f}% is inside {corpus()}/{TOPOS}'s gate of "
            f"{entry['max_wer']}%"
            + (
                f", against a measured {entry['measured_wer']}%"
                if entry.get("measured_wer") is not None
                else ""
            ),
        )
        return 0
    report(
        "FAIL",
        f"{measured['wer']:.2f}% is outside {corpus()}/{TOPOS}'s gate of "
        f"{entry['max_wer']}%. **Do not widen the gate to admit it** -- "
        f"that is how a ledger stops meaning anything; find out why.",
    )
    return 1


def train_predict_score(recipe: str, environment: dict, world: int) -> int:
    """
    Train one topology, then predict, decode and score it.

    **One topology, and the loop is outside**, so a campaign publishes
    each result as it lands. A session killed at Kaggle's 12-hour limit
    then has complete readings for the topologies it finished rather
    than a log full of eight half-measurements -- the rule the
    determinisation probe already follows, three measurements in this
    project having been lost to a job that died with its results only in
    a log.

    It reads the module-level `TOPOS`, which `main` sets per iteration.
    That is a mutable global and it is the smaller risk: the paths this
    kernel builds are derived from `TOPOS` in two dozen places, and
    threading a parameter through all of them is the refactor whose
    mistakes look like `exp/<model>-<one topology>` holding another's
    WER -- the defect `CLAUDE.md` records from the eleven hardcoded
    `rnnp` paths, where "a WER that looks like a result belongs to
    another model".

    Arguments
    ---------
    recipe: str
        The recipe directory inside the checkout.
    environment: dict
        The environment the recipe runs under.
    world: int
        How many ranks to train with.

    Returns
    -------
    int
        Nonzero when this topology failed or missed its gate.
    """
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
        # Stage 5 averages after it trains, so there may be a good model.
        keep_checkpoint(recipe)
        return 1
    report(
        "OK",
        f"trained {TOPOS} for {MAX_EPOCHS} epochs in {elapsed:.0f}s "
        f"({elapsed / MAX_EPOCHS:.1f}s an epoch)",
    )

    # The loss curve, which is the thing worth reading: it says the model
    # learned rather than merely that the process exited zero.
    log = os.path.join(recipe, "exp", f"{MODEL}-{TOPOS}", "train.log")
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

    # The WER first and the sweep second, deliberately. The sweep decodes
    # 64 utterances four times to measure shard scaling; the score decodes
    # all of them once to produce the number. If the session is cut short
    # -- Kaggle's limit, or a lost GPU -- the thing worth having is the
    # WER, and three measurements in this project have been lost to a job
    # that died with its results still ahead of it.

    status = 0
    if SCORE:
        status = score_full(recipe, environment, world)
    if not SWEEP_NJ:
        return status
    return sweep(recipe, environment) or status


def main() -> int:
    describe_host()

    # Before k2, the dependencies and a 458MB corpus: a session without
    # the accelerator the dispatch asked for should cost seconds, not
    # the twenty minutes of preparation that precede the first epoch.
    if not refuse_a_cpu_session():
        return 1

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
        if COMMIT and not checkout_commit():
            return 1
    # Said out loud: the first run failed on code that was not the code
    # being tested, and the log named the branch nowhere. It names the
    # commit too, and that line is what diagnosed the queued-dispatch
    # hazard `COMMIT` exists for -- the branch alone could not have.
    run(["git", "log", "-1", "--format=%h %s"], cwd=CHECKOUT)
    report("branch", COMMIT or BRANCH)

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

    if not fetch_initial_checkpoint():
        return 1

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

    if TRAIN_LM:
        # **Before the recipe rather than after it, and instead of it.**
        # This lane reads no audio, builds no features and needs no
        # language directory, so running stages 0 to 3 first would fetch
        # 458MB of flac and spend minutes extracting filterbanks nothing
        # here opens. `lm_text_command` takes the text alone.
        started = time.time()
        if run(lm_text_command(), cwd=recipe, env=environment):
            report("FAIL", "the language-model text did not download")
            return 1
        report("OK", f"fetched the LM text in {time.time() - started:.0f}s")

        os.makedirs(os.path.join(PUBLISHED, "lm"), exist_ok=True)
        started = time.time()
        # Run from the **recipe**, because the text's path is relative to
        # it, exactly as `wav.scp`'s paths are -- the assumption that
        # cost run 46100161743 its capture after five and a half hours.
        status = run(lm_training_command(), cwd=recipe, env=environment)
        minutes = (time.time() - started) / 60
        if status:
            report("FAIL", f"the language model failed after {minutes:.1f} minutes")
            return 1
        report("OK", f"trained the language model in {minutes:.1f} minutes")
        checkpoint = os.path.join(PUBLISHED, "lm", "subword-lm.pt")
        # **Said out loud, because a published artefact that is not there
        # is the failure this lane can have while reporting success.** A
        # session's output is what survives it; the log does not.
        if os.path.isfile(checkpoint):
            report(
                "published", f"{checkpoint} ({os.path.getsize(checkpoint) / 1e6:.1f}MB)"
            )
        else:
            report("FAIL", f"{checkpoint} was not written")
            return 1
        return 0

    # Stages 0 to 3 and then 5. Stage 4 builds the decoding graphs with
    # OpenFST, which is absent, and the range in run.sh is contiguous --
    # so it is two calls rather than one, which is also how this was
    # verified on a developer machine with no `tools/kaldi` present.
    started = time.time()
    if run(preparation_command(), cwd=recipe, env=environment):
        report("FAIL", "stages 0 to 3 failed")
        return 1
    report("OK", f"stages 0 to 3 in {time.time() - started:.0f}s, with no Kaldi")

    if PROBE:
        # Instead of training, not before it: the probe wants the device
        # to itself, and a session that trained first would report a
        # sweep taken while the allocator held an epoch's arenas.
        environment["BENNEVIS_PROBE_STORE"] = os.path.join(CHECKOUT, "probe-store")
        environment["BENNEVIS_PROBE_EXP"] = os.path.join(CHECKOUT, "probe-exp")
        started = time.time()
        status = run(probe_command(recipe), cwd=CHECKOUT, env=environment)
        if status:
            report("FAIL", "the step probe failed")
            return 1
        report("OK", f"profiled the training step in {time.time() - started:.0f}s")
        return 0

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

    # One topology at a time, each published before the next begins.
    # `TOPOS` is rebound rather than passed because two dozen paths are
    # derived from it; see `train_predict_score`.
    global TOPOS
    planned = topologies()
    if len(planned) > 1:
        report("campaign", " ".join(planned))
    worst = 0
    for index, topo in enumerate(planned, start=1):
        TOPOS = topo
        if len(planned) > 1:
            report("topology", f"{index} of {len(planned)}: {topo}")
        outcome = train_predict_score(recipe, environment, world)
        if outcome:
            worst = outcome
            # A topology that fails does not stop the campaign: the
            # others are independent measurements and the session is the
            # scarce thing.
            report("NOTE", f"{topo} returned {outcome}; continuing")
    return worst


if __name__ == "__main__":
    sys.exit(main())
