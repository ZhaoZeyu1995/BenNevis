# A Kaggle GPU smoke test

`smoke.py` answers one question before any work is built on top of it:
**does the BenNevis stack run on a free Kaggle GPU, and does it agree with
the CPU?**

It does not train, does not read a corpus and produces no WER. It takes a
few minutes.

## Why this exists

Training mini-librispeech costs 20 to 35 minutes an epoch on a four-core
CI runner, and stage 10's k2 decode costs 6.46 seconds an utterance, which
has twice exhausted a 350-minute run before the 1,089 utterances of
`dev_clean_2` were finished. Kaggle offers about 30 GPU hours a week on two
T4s, with 12-hour sessions, and it is scriptable. If the stack runs there,
both of those costs change character.

The reason to test before building is that the stack is specific: k2 is
compiled against one exact torch version, and `docker/Dockerfile` and
`ci.yml` pin `k2==1.24.4.dev20261124+cpu.torch2.11.0`. **That pin is
Kaggle's**, adopted after this smoke test reported otherwise — see the
resolution below — so the GPU path is a wheel swap at the same k2 build
rather than a version negotiation. CUDA builds exist at it for 12.6,
12.8, 12.9 and 13.0, cp310 to cp314. `smoke.py` still reports a mismatch
rather than reinstalling torch underneath Kaggle's image, because the
alignment is a decision that can be undone and a silent reinstall is a
multi-gigabyte download that can leave CUDA inconsistent.

## What the first run found

Run of 28 November, kernel `bennevis-k2-gpu-smoke` version 1:

| | |
| --- | --- |
| accelerator | **two Tesla T4s**, 15,360 MiB each, driver 580.178.04 |
| python | 3.13.16 |
| torch | **2.11.0+cu130** |
| k2 | a CUDA wheel exists for *that* torch — three candidates; `1.24.4.dev20261124+cuda13.0.torch2.11.0` **installs** |

So the GPU path works, and it **was** a version negotiation after all:
Kaggle shipped torch 2.11.0 where CI and the image then pinned 2.15.0. A
matching k2 existed, so nothing had to be built — but it was a *different*
torch and a different k2 build from every other tier, which is why the
mismatch is reported as a FAIL rather than noted. Figures from here could
not be compared with CI's, and moving the pins to match Kaggle would mean
moving `docker/Dockerfile` and `ci.yml` together and re-establishing every
measurement that rests on them.

**That move has been made, and the direction is worth noting: CI moved to
Kaggle rather than the other way round.** Kaggle's image is not ours to
pin — it ships the torch it ships — so the only alignment available was
to adopt it, and the wheel this run installed,
`1.24.4.dev20261124+cuda13.0.torch2.11.0`, is now the same k2 build as
the CPU pin. What it buys is that the free GPU lane's absolute seconds
become comparable with CI's rather than only its ratios; what it costs is
that the WER ledger's two readings were taken on 2.15.0, for which see
CLAUDE.md's entry on the pin. `PINNED_TORCH` is 2.11.0 in both kernels
now, so a Kaggle session that ever ships a different torch still says so
loudly.

**And with that fixed, the whole thing ran: 28 passed, 2 noted.** The
four phases the crash had cost are the four that matter, and all four
came out:

| check | result |
| --- | --- |
| GPU vs CPU numerator / denominator / loss | gap **0.000e+00**, 1.0e-15, **0.000e+00** |
| GPU vs CPU gradient | 5.96e-08 against a 1e-4 tolerance |
| `intersect_dense_pruned` on CUDA | runs, and picks the **same 59 labels** as the CPU |
| an **unsorted** graph on CUDA | gap **0.000e+00** |
| two-rank NCCL `all_reduce` | works across both T4s |

So a GPU lane would not move a WER for a reason that is not the model,
which was the gate. **The arc-sorting question CLAUDE.md leaves open is
answered**: CUDA gives identical denominator scores for a graph that is
not arc-sorted, just as the CPU does. That does *not* make
`get_den_graph`'s `k2.arc_sort` removable -- `k2.intersect_dense`
documents the precondition, and undefined behaviour that happens to work
is still undefined -- but it does mean no result on this project has been
quietly wrong because of it.
The two notes are the torch pin and a 0.26x speed ratio on a batch of
two, where the kernel launch dominates. Neither is a defect, and both
were recorded as FAIL on the first full run, which is why that run's
*status* was `ERROR` with 28 of 30 phases passing -- see the `record`
docstring.

**The run before that crashed on this script's own bug**, after the wheel
had installed: it reported `k2.__version__`, which does not exist on a `.dev`
build — the attribute is `__dev_version__`, and every k2 this project uses
is a dev build, including the CPU one in `tools/venv`. So the line would
have failed on any machine and had never run anywhere. It cost the four
phases that actually matter: the loss comparison, the pruned search, the
arc-sorting question and multi-GPU. The lesson is small and general: **a
smoke test must not be able to fail while reporting**, and the phases
worth having should not sit behind a version string.

## What it checks

| Phase | Question |
| --- | --- |
| environment | what the runner is, the way the nightly's `host.log` does |
| install | does a k2 CUDA wheel exist for *this* image's torch, and install |
| import | does an FSA reach the GPU — the move, not the import |
| loss | **do the GPU and CPU agree** on numerator, denominator, loss and gradient, to 1e-4 |
| pruned search | does `intersect_dense_pruned` run, and pick the same labels |
| arc sorting | **does an unsorted graph change the denominator on CUDA?** |
| multi-GPU | are both T4s visible, and does a two-rank NCCL `all_reduce` work |

Two of those are worth more than the rest. The **loss comparison** is the
gate: a GPU lane that disagreed with the CPU would move the WER ledger for
a reason that is not the model, so a disagreement is a failure and the
speed figure is reported only after. The **arc-sorting** phase settles a
question `CLAUDE.md` has had to leave open — `k2.intersect_dense` requires
arc-sorted graphs, the denominator scores were measured identical either
way on the CPU for all eight topologies, and on CUDA an unsorted graph is
undefined rather than merely slow. No tier of CI runs on CUDA, so this is
the cheapest place that has ever been answerable.

## Running it

Locally, on a CUDA machine, with no Kaggle involved:

```bash
python tools/kaggle/smoke.py
```

On Kaggle, headlessly. Put your API token at `~/.kaggle/kaggle.json`,
replace `YOUR_KAGGLE_USERNAME` in `kernel-metadata.json`, then:

```bash
pip install kaggle
kaggle kernels push -p tools/kaggle
kaggle kernels status  YOUR_KAGGLE_USERNAME/bennevis-k2-gpu-smoke
kaggle kernels output  YOUR_KAGGLE_USERNAME/bennevis-k2-gpu-smoke -p /tmp/out
```

The accelerator must be **GPU T4 x2** for the multi-GPU phase; with one
GPU that phase skips rather than fails. Internet must be on, which needs
phone verification on the account, because the k2 wheel is downloaded at
run time.

It is a **script** kernel rather than a notebook on purpose: the source is
then a reviewable, diffable `.py` in the repository instead of JSON with
outputs baked in, and the same file runs locally.

### Two sessions at once, and no more

The free tier allows **two concurrent batch GPU sessions**. A third push
is refused outright with

```
Kernel push error: Maximum batch GPU session count of 2 reached.
```

and the kernel is *not* queued -- the push fails, so anything dispatching
more than two has to retry rather than wait. A campaign over the eight
topologies is therefore three batches of two, three and three, each
waiting for a slot: the December zoo run took about five and a half hours
of retrying at fifteen-minute intervals before the third batch started.

Two consequences worth planning around. **Pin the commit**, because the
later batches clone hours after they were dispatched -- `COMMIT` exists
for exactly this, and the entry in CLAUDE.md about a dispatch cloning
`master` four hours late is what it is for. And **set `PREDICT` and
`SCORE`** if the run is meant to produce a WER: they default to `False`,
so a batch dispatched without them trains correctly and reports no error
and no number. That is recoverable at no GPU cost -- publish `best.pt` as
a release asset and let CI decode it, which is what `checkpoint_url` in
the nightly is for -- but it costs a day of wall time.

**The decode side has its own limit, and it is not Kaggle's.** GitHub
keeps at most one *pending* run per concurrency group, and every nightly
dispatch carrying a `checkpoint_url` lands in `nightly-decode` -- so a
third decode fired while one runs and one waits **cancels the queued
second**. It shows up as `cancelled` with **zero jobs**, which is
indistinguishable from the macOS allocation fault CLAUDE.md records, so
decodes go one at a time and that signature should be read as this first.

## What the GPU is worth, measured

`train.py` runs a recipe's stages 0 to 3 and then stage 5 -- the training
half, which is the half that needs no Kaldi. Both recipes have now run.

**yesno proves the pipeline and nothing about speed.** Stages 0 to 3 in
12s and **20 epochs in 68s**, validation loss falling every epoch from
3.930 to 0.360. 31 utterances of a few seconds cannot occupy a T4, and
`smoke.py` had already measured the GPU at 0.26x the CPU on a batch of
two where the kernel launch dominates.

**mini-librispeech is where it pays**, and the figure is large:

| | |
| --- | --- |
| stages 0 to 3, including a 458MiB download | **535s** |
| 8 epochs of `ctc` | **2301s -- 4.8 minutes an epoch** |
| the same recipe on a four-core CI runner | **20 to 36 minutes an epoch** |
| so | **4.2x to 7.5x** |

`flac` was absent from the image and the kernel installed it, rather than
failing inside stage 2 with a shell error; it is the only non-Python
dependency left on the training path, because LibriSpeech ships FLAC and
`wav.scp` holds `flac -c -d -s ... |`.

**Both of those runs used one of the two T4s the session grants**, and
that is now fixed. The recipes default to `ngpu=1`, which is right for a
repository where no CI tier has a GPU and wrong for the only place that
has two, so `train.py` passes a rank count of its own: `NGPU = 0` means
every visible device, and training and prediction both get it.

**Two ranks is not the same training run.** DDP gives each rank its own
batches, so the effective batch doubles and the steps an epoch halve --
mini-librispeech's 894 become about 447 -- and the duration samplers
synchronise across ranks. The model is a legitimate model trained at a
different effective batch size; it is **not** comparable epoch for epoch
with the single-rank CI run, which is what the table below is. So set
`NGPU = 1` when the curve is the measurement and leave it at 0 when the
checkpoint is -- the decode sweep wants a checkpoint, and the figures
below want one rank.

**The result worth more than the speed is that the loss curve tracks the
CPU run.** Same recipe, same eight epochs, different device and a
different torch:

| epoch | CI, CPU | Kaggle, T4 |
| --- | --- | --- |
| 1 | 4.5318 | 4.5247 |
| 2 | 2.8998 | 2.8909 |
| 3 | 2.3510 | 2.3616 |
| 4 | 2.1049 | 2.1174 |
| 5 | 1.9717 | 1.9879 |
| 6 | 1.8920 | 1.8904 |
| 7 | 1.8555 | 1.8669 |
| 8 | **1.8279** | **1.8287** |

Worst divergence 0.016 at epoch 5 and the last epoch agreeing to
**0.0008**, which says the GPU lane trains *equivalently* rather than
merely quickly. That is the claim `smoke.py`'s loss comparison was built
to make at the level of a single batch, confirmed over a real run.

## What two ranks cost, and what the sweep measured

Run of 29 November, kernel version 2, **both T4s**: 8 epochs in **1,370s,
171.3 seconds an epoch**, against 298.0 on one T4 the same afternoon --
**1.74x** rather than 2x, which is what halving the step count at double
the batch buys on this model.

**The predicted loss cost is real and is the reason `NGPU = 1` exists.**
Two ranks ran 448 steps an epoch instead of 894 and ended at **1.9476**
where the single-rank run ended at 1.8408 and CI's at 1.8279. Same
recipe, same eight epochs, visibly worse model -- so a Kaggle curve is
comparable with CI's **only** at one rank, exactly as the constant's
comment says.

The decode sweep is what this checkpoint was for. Four cores, the same
64 utterances, `decode_k2.py` at four shard counts:

| `--nj` | search | an utterance | speedup |
| --- | --- | --- | --- |
| 1 | 163.3s | **2.55s** | 1.00x |
| 2 | 70.7s | 1.10s | 2.31x |
| 4 | 43.7s | **0.68s** | 3.74x |
| 8 | 45.7s | 0.71s | 3.57x |

Two findings, and `CLAUDE.md` carries them: the decoder's published
per-utterance figure was measured on synthetic acoustics and is
**optimistic by 2.5 to 4x**, and the parallelism scales at **94%** to the
core count, so the shards were never the problem. All four produced
byte-identical hypotheses and the same 59.05% on the subset.

The graph build cost 73 to 74 seconds every time, which is why the sweep
times the search out of the decoder's own log rather than the job's wall
clock.

**Neither of those two runs produced a WER**, because stage 4 builds the
decoding graphs with OpenFST and the image has not got it. **That is no
longer the limit of this lane**: with `SCORE = True` the kernel calls
`run/predict.sh` and `run/decode_k2.py` directly against the stage-3
language directory, so the whole BenNevis path -- train, predict,
decode, score -- runs here without Kaldi and without stage 4. Six
scored runs tuned the mini-librispeech recipe from 46.56% to **35.22%**;
see that recipe's README for the table.

## What it is not

**Not a gate.** A pull request cannot block on a Kaggle run, so this is a
measurement lane beside CI rather than part of it; tiers 1 to 4 stay where
they are.

**And "not a source of ledger numbers" has been narrowed by a
measurement.** The objection was that Kaggle runs its own image rather
than one pinned by digest, while the WER ledger's premise is that the
environment does not move underneath it. What settled it is that a
Kaggle session and a CI runner, decoding the **same published
checkpoint**, reported the *same four error counts* -- 35.22% with 4,502
substitutions, 2,335 deletions and 255 insertions, from a T4's
posteriors there and a CPU's here. The two move no word.

So the route into the ledger is: **train here, publish the checkpoint,
measure it in CI** through the nightly's `checkpoint_url` input. The
anchor is still a CI reading taken under a pinned digest, which is what
the premise requires; what has gone is the assumption that a figure from
this lane must therefore be incomparable. It also has to be this way
round now, because a CI runner can no longer train the tuned recipe at
all -- sixty epochs is 20 to 76 hours against a 330-minute ceiling.

**Kaldi cannot run here**: there is no Docker on Kaggle. That is less of an
obstacle than it looks, because it falls along the seam goal 2 has already
cut — the nightly of 26 November showed the Python and k2 path from
`lexicon.txt` and an ARPA to a scored WER needs no Kaldi binary, matching
`decode-faster` exactly on all eight topologies of yesno. A Kaggle lane
would therefore take `data/` and the graphs as a Kaggle Dataset built by
the GitHub Actions job that still has the image, and run only the Python
stages.

Quotas are a courtesy, not a contract: Kaggle's own FAQ says limits and
hardware vary, and the free accelerator changed from a P100 to two T4s in
September 2026.

## The lane produces a WER now

Everything above measured training and stopped there, and `CLAUDE.md`
recorded the reason: "stage 4 builds the decoding graphs with OpenFST and
the image has not got it -- so this establishes training, not the
end-to-end recipe." Making the lane score was named as the highest-value
next move for training time.

**It turned out not to need OpenFST at all.** `run/decode_k2.py` builds
its decoding graph in k2 from the lexicon and the ARPA, and reads only
three things from a language directory -- `words.txt`, `phones.txt` and
`k2/tokens.txt`. All three are written by **stage 3**, and all three are
byte-identical to stage 4's copies, because `prepare_graph.sh` builds its
own directory by calling the same `prepare_topo.sh` on the same
`phones.txt` that `format_lm.sh` copied unchanged. So the whole BenNevis
lane -- train, predict, decode, score -- has no OpenFST dependency, and
the `--nj` sweep documented above had in fact been decoding this way for
several runs. What was missing was decoding the **whole** recognition set
rather than 64 utterances, and reading the WER off the end.

`SCORE = True` does that. It decodes `pred_<recog set>` once at
`SCORE_NJ`, which is **4** rather than 8 because the sweep measured 3.74x
on four cores at `--nj 4` against 3.57x at `--nj 8`, and then reports the
WER against the committed ledger in `tests/golden/wer/<corpus>.json`.
`hyp.wrd.trn`, `ref.wrd.trn` and `results.wrd.txt` are copied to
`/kaggle/working`, so the transcriptions outlive the session and the next
reading can be diffed against this one.

### Set the rank count to one, or the WER is not the ledger's

**This is the trap worth knowing before reading a number out of this
lane.** DDP gives each rank its own batches, so two T4s double the
effective batch and halve the steps an epoch -- mini-librispeech's 894
become about 447. The model is legitimate and it is **not** the model the
ledger's readings came from: the first two-rank checkpoint measured here
scored **59.05%** on a subset where the ledger scores 46.56%. Comparing
that against a 48.6% gate would report a failure that is the rank count
rather than the pipeline.

So `ledger_verdict` has **three** answers rather than two, and returns
"not comparable" for any run of more than one rank, with the reason
printed. Set `NGPU = 1` when the WER is the measurement. That is also
where the 4.8 minutes an epoch came from -- both of the runs tabulated
above used one T4 -- so a single-rank eight-epoch run is about 38 minutes,
and the whole lane end to end is roughly:

| Phase | Cost |
| --- | --- |
| stages 0 to 3, including the 458MiB download | ~9 min |
| 8 epochs of `ctc` on one T4 | ~38 min |
| `run/predict.sh` over `dev_clean_2` | a few min |
| the scoring decode at `--nj 4` | ~12 min |
| **total** | **about an hour** |

against five and a half hours on a CI runner, of which four are training
and which has four times been cancelled at its ceiling with the
measurement still ahead of it.

### Running it

Set the constants at the top of `train.py` and push with the WER
kernel's metadata:

```bash
cp tools/kaggle/mini-librispeech-wer-metadata.json tools/kaggle/kernel-metadata.json
kaggle kernels push -p tools/kaggle
```

with, in `train.py`:

```python
BRANCH = "master"   # whatever holds the code the run needs -- see below
RECIPE = "egs/mini_librispeech/asr"
TOPOS = "ctc"
MODEL = "rnnp"      # must match conf/model/<name>.yaml and run.sh's model=
MAX_EPOCHS = 60
RECOG_SET = "dev_clean_2"
NGPU = 1            # one rank, or the WER is not comparable with the ledger
PREDICT = True
SCORE = True
SWEEP_NJ = ()       # the sweep is a different measurement; leave it off
HYDRA_OPTS = ()     # extra `key=value` overrides for stage 5
```

Three of those need a word.

**`BRANCH` is the one that costs a run if it is wrong.** The kernel does
`git clone --depth 1 --branch BRANCH`, so anything living in the
*repository* -- a new `conf/model/*.yaml`, a change to a model -- reaches
Kaggle only on the branch that holds it. An override passed through
`HYDRA_OPTS` travels in the pushed kernel file instead and so works on
`master`, which is why the first three tuning runs did not notice. The
transformer run died in **7 seconds** with
`Could not find 'model/transformer'`.

**`MODEL` decides a path as well as a model.** The recipe writes to
`exp/<model>-<topo>`, and this was the literal `rnnp` in eleven places
here. Training a different encoder with that literal left behind would
have trained the right model and then predicted, decoded and scored the
*previous* run's checkpoint -- a WER that looks like a result and belongs
to another model.

**`HYDRA_OPTS` exists so that tuning needs no commit per experiment.**
Each entry is one `key=value`, and the settings that took this recipe to
35.22% were found this way:

```python
MAX_EPOCHS = 60
HYDRA_OPTS = (
    "opts.0.kwargs.lr=3e-4",
    "+trainer.grad_max_norm=5.0",
    "+trainer.accum_grad_steps=4",
    "+trainer.spec_augment={num_freq_masks:2,freq_mask_width:27,"
    "num_time_masks:2,time_mask_width:100,max_time_mask_ratio:0.2}",
)
```

Two rules for writing one. `run.sh` interpolates `${hydra_opts}`
**unquoted**, so each space-separated token becomes its own argument and
a value may not contain a space -- write a dict as `{a:1,b:2}` with
none. And a key the configuration does not already have needs Hydra's
`+` prefix, which is how SpecAugment was turned on before it became a
default.

Those four overrides are now the recipe's committed defaults, so a run
of `master` needs none of them; they are kept here as the worked
example.

The kernel exits non-zero when the decode fails, when it produces no
parseable `results.wrd.txt` -- which is what an unscored decode is, and
the silent skip this repository keeps writing gates against -- or when
the WER is **outside** `max_wer`. If that last one happens, the thing to
do is find out why. Widening the gate is how a ledger stops meaning
anything.
