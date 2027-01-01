# CLAUDE.md

Conventions for working in BenNevis. Read this before making changes.

## What this project is

BenNevis is an End-to-End ASR toolkit built on Differentiable Weighted FSTs,
with flexible topology support. [PyTorch](https://github.com/pytorch/pytorch)
is the neural network backend and [k2](https://github.com/k2-fsa/k2) the DWFST
backend. Kaldi currently provides data preparation, feature extraction, graph
compilation and WFST decoding.

The distinctive contribution is the **topology zoo** in `BenNevis/topos/`:
CTC, 2-state, 3-state-skip and MMI-CTC families, each defining a different
token-level state machine. Changes must not quietly alter topology semantics.

## Layout

| Path | Contents |
| --- | --- |
| `BenNevis/core/` | `Lang`, `GraphLoss`, `Dataset`/`CollateFunc`, `Trainer` |
| `BenNevis/models/` | Encoders: rnnp, transformer, conformer, tdnnf, wav2vec2, plus the shared `subsampling.py` front ends |
| `BenNevis/samplers/` | Duration-based dynamic batch samplers (DDP-synchronised) |
| `BenNevis/topos/` | Declarative topology specs (`specs/*.yaml`) and the expander |
| `BenNevis/run/` | Training, prediction, decoding and alignment entry points |
| `BenNevis/utils/` | Kaldi-format IO and small helpers |
| `egs/<corpus>/<recipe>/` | Recipes: `run.sh` plus Hydra `conf/` |
| `tests/` | Mirrors the package layout |

## Style

- **Line length 88** (black default). Format with `black` and
  `isort --profile=black`. `.flake8` deliberately allows up to 120: black does
  not split long strings or comments, so flake8's `E501` is set higher to
  tolerate what black leaves alone. Black is the authority on layout.
- **British spelling** in code, comments and docs: "optimise", "normalise",
  "behaviour". Note that existing public API names such as `optimizers` and
  `schedulers` stay as they are — do not rename them for spelling.
- Docstrings follow the existing NumPy-ish style with `Arguments` / `Returns`
  sections. Match the surrounding density; the existing docstrings are good and
  are the reference.
- Type hints on public functions.
- Prefer `subprocess` over `os.popen` for new code.

## Commits and pull requests

- **Nothing lands on `master` directly.** Develop on a branch or a
  `git worktree`, open a PR, review it, then **squash-merge** so `master` gets
  exactly one clean commit per PR.
- **Conventional commits**: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`,
  `chore:`, `perf:`, `ci:`.
- **Every commit on `master` must be in a working state.** Kaldi stays
  functional throughout the Python migration; no PR may leave a recipe broken.
- **History is never rewritten.** The pre-refactor history is an accurate
  research record. `v0.1.0-pre-refactor` marks where the reviewed era begins.
- Long-running work (training runs) belongs in a worktree so the main checkout
  stays usable.

## Tests

Tests are tiered by what they *need*, selected with pytest markers, so CI can
run the cheap ones everywhere and the expensive ones rarely.

| Tier | Marker | Needs | When |
| --- | --- | --- | --- |
| 1 | *(none)* | the standard library, pytest and pyyaml | every push |
| 1b | `torch` | torch (CPU) | every push |
| 2 | `k2` | k2 CPU wheel | every push |
| 3 | `kaldi` | Kaldi build (Docker) | nightly |
| 4 | `gpu` | CUDA, multi-GPU | manual |

**yesno's recipe no longer needs Kaldi to train**, verified end to end
with no `tools/kaldi` present -- see the Gotchas entry. mini-librispeech
still does, for its corpus preparation alone.

`egs/mini_librispeech/asr` exists for the measurements yesno cannot make:
yesno sits at nought to two word errors, so nothing that improves a model can
be shown to improve it, and yesno's filterbank is degenerate so nothing about
features can be judged on it either. Its stages 0–4 need no training and take
minutes, which is the path for feature and graph comparison; stage 5 onward
is **about twenty minutes an epoch on a CI runner** for five hours of audio,
so twelve epochs of one topology is four hours and all eight would be days.
It is therefore **not** part of the nightly. **It does have a WER ledger
entry now**, from run 46100161743 -- see the entry below -- so it is a
gate as well as a reference corpus, for `ctc` alone.
The twenty is measured, from run 45202289714: twelve epochs of `ctc` ran
18:05 to 22:08, which is 20m09s each. It had been written here as ten, and
that estimate is what made a 300-minute ceiling look generous — the run hit
it in stage 10 having spent four hours of its five on training. **Validation
loss bottomed at epoch 8** there, 1.8028 against 1.8879 by epoch 12, so the
last four epochs cost eighty minutes and made the model worse: for a run
whose point is to compare two decoders on the same acoustics, eight epochs is
both cheaper and better.
**Twenty minutes is not a stable figure, and the second training run is why.**
Run 45293910683 took **34m30s** an epoch on the same recipe, commit range and
runner label — 71% slower — and was then **SIGKILLed in epoch 4**, exit code
`-9` out of `torchrun` after 213 minutes. Nothing between the two runs touches
training, so this is the runner rather than the code, and the two symptoms
have one likely cause: memory pressure, which both slows a job down and ends
it. Treat the epoch cost as 20 to 35 minutes, and note what that does to the
budget — eight epochs is 160 minutes at the fast end and 276 at the slow one,
so a 350-minute ceiling fits the first comfortably and the second only if
nothing else goes wrong. A run that needs the corpus downloaded as well does
not fit at all.
**The slow end is now the measured norm rather than the bad case, and the
runner's vendor predicts it.** Run 45715720923 took **34m05s** an epoch,
making eight epochs **272 minutes** of a 348-minute budget, and it was an
Intel Xeon 6975P-C; the 34m30s run was an Intel 6973P-C and both fast runs
were AMD EPYC. Two of each is not a law, but when a mini-librispeech run's
first epoch lands near 34 minutes the arithmetic for the rest of the job
should assume it will not recover.
**The vendor part of that is now refuted, and the "assume it will not
recover" part is confirmed.** Run 46100161743 took **36.6 minutes** an
epoch on an **AMD EPYC 7763** -- the same processor as both of the fast
runs, slower than either Intel one. So the heading above was wrong: the
vendor predicts nothing, three readings happened to line up, and the
only reliable figure is the first epoch of the run in front of you. It is
kept rather than deleted because the error is instructive -- four runs
sorted into two groups of two is exactly the amount of evidence that
invites a rule, and the rule was wrong the first time it was tested. The rest of that run is cheap and
stable: stages 0 to 4 cost **2.8 minutes** and stages 6 to 9 **7.8**, so
budget about eleven minutes for everything that is not training or stage
10. What does not fit is stage 10 — see the decode figures below — and
**the answer taken was fewer epochs, not a longer ceiling**: at four
epochs training is 136 minutes at the slow end, which leaves about 200 for
a stage 10 that needs 117.
**Validation loss was still falling at epoch 8, and that does not change
the conclusion.** It read 4.5234, 2.8455, 2.2957, 2.0596, 1.9322, 1.8689,
1.8364, **1.8100**, with the last three improvements 0.063, 0.032 and
0.026 — flattening rather than bottomed, and 1.8100 against the
twelve-epoch run's 1.8028 at the same epoch, so eight epochs reproduces
that run's best model. Four epochs does **not**: 2.0596 is a visibly worse
model, and a four-epoch run buys the decoder comparison at the cost of the
WER being a poor one. That is an acceptable trade only because both
decoders read the same checkpoint — the comparison is between searches,
not between models — and it would be the wrong trade for anything entered
in the WER ledger.
**And the first WER on mini-librispeech is recorded: 49.7%.** Kaldi's
`decode-faster` scored all 1,089 utterances of `dev_clean_2` at 49.7% on
the eight-epoch `ctc` model — 51.0 correct, 24.9 substitutions, **24.1
deletions**, 0.8 insertions, 98.3% sentence error. The deletion rate
thirty times the insertion rate is an undertrained CTC model preferring
blank, which is what five hours of audio and eight epochs of `rnnp` gives.
It was a baseline for the decoder comparison and not a ledger entry; the
entry exists now and came from a later run, and the two are comparable
in one respect worth noting -- **48.8% against this 49.7% is the cost of
dropping pitch on this corpus, and it is negative**. Same recipe, same
eight epochs, same topology, 80 dimensions instead of 83, and
`decode-faster` scored 0.9 points *better*. That is one run against one
run and not a measurement of pitch, but it is the second corpus to say
the tonal-language argument held.

Tier 3 runs `egs/yesno/asr` end to end inside the Kaldi image, nightly, from
`.github/workflows/nightly.yml`. It is the **only** coverage the entry points
have — `run/train.py`, `run/predict.py`, `bin/align.py` and the shell
wrappers are reachable from no other tier, which is how the regression in #5
got in. The tests do not run the recipe; the workflow does, and they inspect
what it left behind. Keeping those apart matters, because a test that both
drives and judges an hour-long recipe reports "failed" for a missing binary,
a crashed training run and a diverged WER alike. Point them at a finished run
with `BENNEVIS_YESNO_DIR`; with nothing there they skip rather than fail.

```bash
pytest tests/ -m "not torch and not k2 and not kaldi and not gpu"   # tier 1
pytest tests/ -m "torch"                                            # tier 1b
pytest tests/ -m "k2"                                               # tier 2
```

**A package `__init__` that imports a heavy dependency makes every
submodule as expensive as the heaviest one.** `BenNevis/decode/__init__.py`
imported its k2-dependent submodules eagerly, so importing
`BenNevis.decode.pipeline` to format a `.trn` line pulled in k2 and broke
tier 1 and tier 1b on **every platform at once** — nine jobs red for a
module that needs nothing but the standard library. The names now resolve
through a module-level `__getattr__`.
A machine with k2 installed cannot see this, which is why
`tests/decode/test_pipeline.py` runs the import in a subprocess with k2
made unimportable. The same trick checks a tier selection:
`pytest -m "not torch and not k2 and not kaldi and not gpu"` with k2
blocked is the only local test of what tier 1 actually does, and it is
worth running before pushing anything that adds a module.

Tier 1's rule is that it must stay **instant**, not that it must have no
dependencies: a test that needs torch belongs in tier 1b with the `torch`
marker, so the cheap tests are never held up by a 200MB wheel download.
`pyyaml` is allowed in tier 1 because the topology specs are YAML and it is a
small wheel with no transitive dependencies — testing the topologies is
exactly the cheap, high-value work this tier exists for. Judge a new tier 1
dependency by what it costs to install, and keep the list this short.

Linter versions are pinned identically in `.pre-commit-config.yaml` and
`.github/workflows/ci.yml` -- keep the two in step, and treat an upgrade as
its own PR, since black's style evolves between releases. The k2 wheel in the
tier 2 job is pinned to an exact torch version and must be bumped with it.

A test that only asserts a module imports, or that passes whether or not the
code under test raises, is not a test. Pin behaviour: exact arc sets for
topologies, numerical agreement for losses and features.

## Platforms and devices

The library runs on Linux, macOS and Windows; the **recipes do not**. `egs/`
is 53 bash scripts and 5 Perl scripts driving Kaldi and OpenFST, so recipes
are Linux and macOS only. Windows support for them is an *outcome* of the
Pythonisation (goal 2), not a separate piece of work, and is not claimed until
Kaldi has left the dependency graph.

Device selection goes through `BenNevis.utils.platform`, never through
`torch.device(rank)` or a bare `torch.cuda.is_available()` check. The
preference order is CUDA, then MPS, then the CPU, and every choice other than
CUDA warns once about what it costs. An *explicitly requested* device that is
unavailable raises instead of downgrading silently: a run that asked for CUDA
and quietly got the CPU would waste hours before anyone noticed.

These limits were measured, not assumed:

| Constraint | Consequence |
| --- | --- |
| k2 has no MPS backend (`.to("mps")` asserts) | the graph loss runs on the CPU |
| MPS has no float64, and `use_double_scores=True` must stay | likewise |
| DDP cannot wrap an MPS module (`c10d::allgather_` unimplemented) | `Trainer` skips the wrapper on MPS, so MPS is single-process only; asking for several ranks there raises |
| NCCL is CUDA-only | every other device uses gloo, the only backend on Windows |
| Windows symlinks need admin or developer mode | `best.pt` is a symlink where possible and a copy where not |
| NCCL collectives need CUDA tensors; gloo does not | `collective_device` decides where a broadcast tensor lives, which is **not** where the model lives |

Cross-device autograd does work, and `GraphLoss` relies on it: an MPS forward
pass has its loss computed on the CPU and backpropagates correctly to the MPS
parameters, agreeing with an all-CPU run to float32. MPS is for development,
not for speed -- every step copies the log probabilities across devices and
synchronises.

**The checkpoint format does not record whether DDP was used.** `MODEL_STATE`
is written from, and read into, the *unwrapped* module, so DDP's `module.`
key prefix never reaches disc and a four-GPU checkpoint loads into a
single-process CPU or MPS run and back. This is what makes skipping the DDP
wrapper safe. An earlier branch tried conditional wrapping without it,
changed the format silently, and was reverted; do not reintroduce
`self.model.state_dict()` at a save site. A legacy prefixed checkpoint is
still accepted, with the prefix recognised only when *every* key carries it.

**The macOS CI runner has no Metal GPU.** It is a VM, so
`torch.backends.mps.is_built()` is True while
`torch.backends.mps.is_available()` is False. Guard MPS tests on
`is_available()`; `is_built()` will let a test through that then fails with
"no supported Metal GPU was found". The consequence is that nothing which
needs a real MPS device runs in CI, which is why the device *logic* is tested
by faking the availability probes instead -- those tests run on every runner.
Treat the real-device tests as something only a developer on an Apple machine
executes.

**Compare a relative path with `as_posix()`, never `str()`.**
`Path.relative_to(...)` yields the platform separator, so a literal like
`"yesno/asr"` matches nothing on Windows and a manifest keyed on forward
slashes matches nothing either. This has broken tier 1 on Windows three
times: the reference manifest's file list, the recipe-name lookup in the
stage tests, and the parametrise ids that made the first two hard to read.
The same applies to anything written into a committed artefact — a captured
path must be POSIX or it is not portable.
**It is a guard now rather than a rule to remember, and writing the
guard is what showed the rule needed one.** Four fresh instances had
accumulated -- two parametrise ids and two pathspecs handed to
`git ls-files` -- none of which was a live failure: git for Windows
tolerates a backslash pathspec, and an id is cosmetic until something
matches on it. So the rule had been violated four times *without*
producing the symptom that would have announced it, which is the case
for a guard rather than against one.
**It has now happened a fifth time, in a test written the same day
the rule was quoted.** `tests/kaggle/test_train_kernel.py` asserted a
path the kernel builds with `os.path.join` by
`endswith("data/lang_mmictc")`, which matched nothing on
`windows-latest` -- the kernel is right, since it only ever runs on
Kaggle's Linux, and the *test* was the thing assuming a separator. The
form that works on both is `PurePath(...).parts`, which is
platform-native and so splits whatever `os.path.join` produced on the
same platform; it still discriminates, a wrong topology failing as
before. `test_posix_paths.py` cannot see this one, since it flags
`str(x.relative_to(...))` and this is a literal with a slash in it --
which is the limit of a detector that looks for one form, recorded in
its own docstring.
`tests/ci/test_posix_paths.py` parses every source this repository owns
and flags `str(x.relative_to(...))`. Two things about its shape are
deliberate. It is **`ast` rather than text**, because this file's
most-repeated test defect is a scan matching its own explanatory prose
and that module's docstring is full of the exact pattern it looks for
-- its paired test asserts the detector sees a real call and *not* the
same characters in a docstring. And it flags that one form and nothing
else: an f-string interpolating a relative path into an assertion
**message** is the same conversion and is left alone, because no
comparison depends on it and reporting it would need an exception list
-- which is how `test_only_kaldis_lane_reads_a_compiled_fst` came to be
deleted rather than maintained.

**`bash` exists on a Windows runner and does not work.**
`shutil.which("bash")` finds `C:\Windows\System32\bash.exe`, the WSL
launcher, which is present whether or not a distribution is installed and
exits 1 when one is not. Probing for the executable is therefore not enough:
a test that runs shell must be skipped on `os.name == "nt"`, not on `which`.
The same applies to locating any POSIX tool by name — `which` on Windows
wants a `PATHEXT` extension, and `os.access(..., os.X_OK)` is meaningless
there because there is no execute bit.

CI runs tier 2 on `ubuntu-latest`, `macos-latest` and `windows-latest`,
tier 1b on Linux and Windows, and tier 1 on Linux and Windows. **macOS is
tier 2's alone now**, and the reason is allocation rather than coverage --
see the two entries below, which record four faults in a day for tier 1
and twelve for tier 1b. k2 publishes cp312
CPU wheels for all three at the pinned torch version, so the FST tier is not
Linux-only; **check the index before bumping the pin**, since a newer build
may not cover every platform on the day. Tests must therefore not assume
POSIX: no shell pipelines, no `os.popen`, no hardcoded `/tmp`, and
`subprocess` only via `sys.executable` with an argument list.

**And tier 1b has now left macOS for the same reason, measured three
times over.** On 17 December the pool failed to assign a runner to *that
job* **twelve times in one day**, across five pull requests -- each time
`cancelled` with `runner_name: ""`, zero steps and about 15m02s of
queueing, each time costing a re-run before a green pull request could
merge. Twelve faults, twelve re-runs, some three hours of wall time, and
**no real defect found by any of them**. One macOS job did fail for real
in that stretch and it was a tolerance of mine, not a platform
difference.
**What decided which tier to give up is an asymmetry the faults
themselves showed**: on four consecutive pushes `Tier 2 tests (k2,
macos-latest)` was assigned and passed while tier 1b's runner never
arrived at all. So tier 2 keeps macOS, carrying torch **and** k2, which
is where a platform difference can actually bite -- and the one genuine
Darwin risk this file records, a k2 wheel missing for macOS at a given
torch pin, is tier 2's to catch rather than tier 1b's. Windows is not
interchangeable with either: it has found **six** real tier failures no
other platform showed -- `as_posix()`, the execute bit, the `bash` probe,
`resource`, a path compared by its slashes, and `time.monotonic`'s 15.6ms
granularity.
`tests/ci/test_platforms.py` pins the absence **and the coupling it rests
on**, because the argument is only sound while tier 2 still runs there:
drop macOS from tier 2 as well and Darwin is uncovered while `ci.yml`'s
comment says it is not, which is a gate that has stopped gating. Both
mutations fail. The tests above it could not express this -- they ask
whether each platform is tested *somewhere*, which is the right question
for coverage and silent about which tier carries it.

**Tier 1 does not run on macOS, and the reason is allocation rather than
coverage.** On 23 November the macOS pool failed to assign a runner four
times in one day — twice in a single run — each time leaving the job
`cancelled` rather than failed, with `runner_name: ""`, zero steps and
exactly 15m02s of queueing, and each time costing a re-run before a green
PR could merge. Four `macos-latest` tickets in the matrix is four chances
of that per push, and tier 1's was the cheapest to give up: it imports
nothing heavier than the standard library, pytest and pyyaml, while tiers
1b and 2 still cover macOS carrying torch and k2, which is where a
platform difference can actually bite. Windows is **not** interchangeable
with it — `as_posix()` and the `bash` probe below are three real tier 1
breakages that only Windows showed, and no other tier runs there at this
tier's cost. If the pool settles, putting it back is one line; the thing
not to do is make the macOS jobs `continue-on-error`, which would swallow
a real regression along with the allocation faults.

## Equivalence and tolerances

The Python migration is gated on reproducing current behaviour, with
tolerances chosen per layer:

- **Features**: `rtol=1e-4` against Kaldi. Bit-exactness is not achievable
  (FFT and accumulation order differ). Check `snip-edges` and `energy-floor`
  defaults too.
  **`--dither=0` is now set in every recipe's `conf/fbank.conf`, and it is a
  precondition rather than a tuning choice.** Kaldi's default of 1.0 adds
  random noise to the waveform; its own generator makes that reproducible
  *for Kaldi*, which is why two captures agreed byte for byte, but no other
  implementation can match it. Measured on yesno: two different dither draws
  differ from each other by 0.045 mean and 2.59 max in the log-mel domain,
  and undithered torchaudio differs from dithered Kaldi by 0.038 mean — the
  same size, concentrated in the quietest bins, which is the signature of
  additive waveform noise. With dither on, features cannot be replaced at
  any tolerance worth the name.
  A capture records `conf/fbank.conf` and `conf/pitch.conf`, and
  `tests/reference/test_against_reference.py` fails if they no longer match
  the recipe — because a reference taken under different settings is a record
  of something the pipeline no longer does, and nothing else would notice.
  **Removing dither cost one word error in total across all eight
  topologies**, and it moved downward, so the baseline survived the change
  intact.
- **`torchaudio.compliance.kaldi.fbank` is faithful to Kaldi, and the
  "1.2% residual" this entry used to describe was the reference's 8-bit
  compression.** `make_fbank.sh` writes compressed archives and
  `CompressedMatrix` quantises each column to 8 bits under its default
  `kSpeechFeature` scheme, so the captured features are Kaldi's output
  **put on a grid** -- and anything computed from the waveform was being
  compared against the grid rather than against Kaldi's arithmetic.
  Measured on yesno, by `tools/fbank/probe.py`, which implements Kaldi's
  filterbank from `feature-window.cc` and `mel-computations.cc` directly
  and needs no Kaldi:

  | comparison | mean | note |
  | --- | --- | --- |
  | that implementation vs `torchaudio` | **4e-6** | two independent readings of Kaldi's source agreeing |
  | either vs the capture | **0.0117** | 1.17% in linear energy: the figure that was chased |
  | the capture vs *the nearest grid point to it* | **6e-6** | float32 noise |

  and **53,428 of 53,440 entries have the captured value exactly equal to
  the nearest grid point**; the twelve that do not sit within a rounding
  tie of halfway. Half the median grid step is 0.0244, so uniform
  rounding would average 0.0122 against the 0.0117 observed.
  **The clue was in this file already.** The residual was recorded as
  *independent of the sample rate and of how many FFT bins a mel bin
  spans* -- 7.7e-2 max and 1.4e-2 mean on 16 kHz mini-librispeech against
  6.5e-2 and 1.2e-2 on 8 kHz yesno -- and that was written up as
  refuting the degenerate-filterbank hypothesis. Compression does not
  care about the sample rate or the conditioning, which is exactly why
  the two agreed; the observation was pointing at the answer and was read
  as ruling something out. **A difference that does not move when
  everything about the signal changes is a property of the measurement,
  not of the signal.**
  So the whole hypothesis table below was answering the wrong question,
  and the next step it named -- capturing `compute-spectrogram-feats` to
  localise the difference upstream or downstream of the mel projection --
  **is not needed**. There is nothing to localise. For the record, what it
  ruled out and how, since every line of it is still true of the
  *comparison* even though the comparison was against a grid:

  | Hypothesis | Verdict |
  | --- | --- |
  | Configuration | every Kaldi and torchaudio default already agrees — `use_power`, `use_log_fbank`, `htk_compat`, `raw_energy`, `low_freq`, `high_freq`, `povey`, preemphasis, `remove_dc_offset`, `round_to_power_of_two`, `snip_edges`. `energy_floor` differs but only matters with `use_energy=true` |
  | Framing offset | offset 0 agrees twice as well as ±1, so framing is right |
  | The `povey` window | the two definitions agree to 1.3e-16 |
  | Filterbank weights | a fixed weight error would bias each mel bin consistently; per-bin mean differences are ±0.0004 |
  | A normalisation factor | the mean difference of logs is −0.00007, so there is no offset to find |
  | Quiet-bin cancellation | the scatter is flat across frame energies |
  | The filterbank's conditioning | tested and refuted — and it was the clue, see above |

  **Six hypotheses, each tested properly and each correctly refuted,
  while the quantity being measured was not what anyone thought it was.**
  That is the shape of the error worth remembering, and it is why the
  table is kept rather than deleted. The paragraph that used to follow it
  -- that the per-frame spectrum path was the remaining suspect, and that
  capturing `compute-spectrogram-feats` was the next cheap step -- is
  gone, because there is nothing to localise.
  **The extractor is Python now, and it is the default.**
  `BenNevis.utils.features.fbank` wraps torchaudio's, and
  `run/make_fbank.py` writes an archive for a data directory. It was
  added beside `steps/make_fbank.sh` and left unused for a while,
  because switching changes the features -- Kaldi's are 8-bit compressed
  -- hence the CMVN statistics, hence every WER. **What made the switch
  safe is passing `--compress`**, which puts our archive on the same
  8-bit grid: the grid every number in both ledgers was measured on. So
  the switch is like for like by construction, and writing uncompressed
  is still a measured decision of the same kind as dropping pitch,
  deferred rather than taken. See the stage 2 entry under Gotchas.
  What the module owes is not arithmetic but **the settings**, because
  Kaldi's defaults and torchaudio's differ where it matters:
  `energy_floor` is 0.0 for Kaldi and **1.0** for torchaudio, which would
  floor every mel energy at 1 rather than at float epsilon, and `dither`
  is 1.0 for Kaldi and 0.0 for torchaudio. So it reads the recipe's own
  `conf/fbank.conf` -- the same file Kaldi's extractor reads, so the two
  cannot be given different settings -- takes *Kaldi's* defaults for
  anything the file omits, and **refuses** an option it does not pass on
  rather than ignoring it. A `--dither` above zero is refused outright.
  And the scale is pinned, because it is a plausible mistake with an
  implausible symptom: Kaldi reads a wav and does **not** normalise, so a
  waveform in [-1, 1] gives log energies about `log(32768**2)`, 20.8, too
  small.
  **What the gate needs is an uncompressed reference**, and the capture
  cannot give one while it reads what the recipe wrote -- the recipe must
  not store features uncompressed, because that would alter CMVN's
  inputs and hence the WERs. So the capture should extract features
  uncompressed *itself*, alongside, the same way it already has Kaldi
  rewrite the archives with `copy-feats --compress=false`. **That is now
  the only way it can be had at all**, because the recipe's stage 2 is
  Python, so what the capture reads is no longer Kaldi's output --
  `features_from` records which, and `compare_features.py` is where the
  live comparison went. Meanwhile the
  gate is built the other way round: the closest anything can get to an
  8-bit reference is half a grid step, so asserting closeness at that
  tolerance would pass for an implementation genuinely 0.01 wrong, and
  `tests/utils/test_features.py` asserts instead that **the captured
  value is the nearest grid point to ours** -- 99.97% of entries, a gate
  at roughly 7e-6 out of a reference quantised to 0.05.

- **The yesno filterbank is degenerate, and this is about the recipe rather
  than the migration.** 80 mel bins are requested over 20–4000 Hz, but a
  25 ms frame at 8 kHz is 200 samples, padded to a 256-point FFT, giving 128
  usable bins of about 31 Hz each. So **14 of the 80 mel bins span a single
  FFT bin** and 36 span two or fewer, with triangle weight sums as low as
  0.33. Kaldi's own `feature-fbank.h` says the default of 23 suits 16 kHz and
  that "for 8khz-sampled data, 15 may be better". The 16 kHz recipes are
  fine — 80 bins over 20–8000 Hz against a 512-point FFT is about three FFT
  bins per mel bin at worst. This still matters for what yesno's
  features *are* — many of its 80 dimensions carry nearly the same
  information — but **not** for the fbank comparison: the entry above shows
  16 kHz disagrees by the same amount, so the conditioning is not what the
  implementations differ over. The earlier claim that yesno was therefore the
  worst corpus on which to judge a feature reimplementation was reasonable
  and turned out to be false.
- **Losses**: agreement to ~1e-4 on a fixed batch. This is the fastest and
  most localising signal — prefer it over WER when validating a migration.
- **FSTs are compared as functions, not as bytes.** An LM or lexicon FST is a
  map from word sequences to weights, and two encodings of the same map are
  equally correct — byte equality would additionally require reproducing
  `arpa2fst`'s state numbering, which it assigns in whatever order it meets
  histories while reading the ARPA file, plus the arc order within each of
  249,532 states for mini-librispeech's 3-gram. None of that is meaningful,
  and mimicking it would make the Python harder to read for no gain. So the
  standard for `G.fst`, `L.fst` and `TLG.fst` is: the same weight for every
  word sequence, checked on sampled strings and against the real decoding
  output, with the WER ledger as the backstop.
  **`L.fst` turns out to be byte-exact anyway, and is checked that way.**
  Both choices `G` leaves arbitrary are determined for the lexicon: states
  are allocated in the order `lexicon.txt` lists its words, and
  `prepare_lang.sh` leaves the arcs sorted by output label. So the Python
  build reproduces Kaldi's bytes for yesno exactly. The functional standard
  is there because an FST's encoding is *usually* arbitrary, not because
  bytes are unwelcome where they are not — take them when they are free.
  That holds for **mini-librispeech's 33MB `L.fst` too** — 1,539,598 lines
  from a 206,510-entry lexicon, with optional silence and position-dependent
  phones, byte for byte. Four things had to be right and three were not
  guessable:
  **the script is the Python one, not the Perl.**
  `utils/lang/make_lexicon_fst.py` and `make_lexicon_fst.pl` build
  *different* FSTs: the Perl puts `silphone:<eps>` on the start arcs and
  skips the silence split after a silence word, the Python puts
  `<eps>:<eps>` and always splits. Reading the Perl first would have shipped
  the wrong shape; Kaldi's captured output is what settled it, showing
  `0 2 0 0`.
  **Weights are float32.** `BaseFloat` is single precision and `fstprint`
  writes nine significant figures, so `-log(0.5)` is `0.693147182` and not
  `0.6931471805599453`. Computing in double and writing the double is a
  correct lexicon that is not byte-identical. This could not have come up
  earlier: with `--sil_prob 0.0` every weight is zero and `fstprint` omits
  it.
  **Phones are position-dependent unless told otherwise**, and not being
  told is the default — mini-librispeech's lexicon says `AH0` while its
  `phones.txt` holds only `AH0_B`, `AH0_E`, `AH0_I`, `AH0_S`. yesno passes
  `--position-dependent-phones false`, which is exactly why a builder that
  ignored this reproduced yesno's bytes and could not build
  mini-librispeech's at all — a result that looked like success while
  covering one of two cases. The **optional-silence phone stays unsuffixed**
  while the silence *word* takes `SIL_S`.
  The payoff is that a 33MB artefact whose bytes are not committed is gated
  in tier 1 by its digest plus the inputs beside it, which is what the
  digest-only rule and the capture-the-input rule were both for.
  **`add_lex_disambig.pl` has one rule a reimplementation will drop.** The
  empty pronunciation gets a symbol **reserved to it alone**, and every
  per-pronunciation counter then steps *over* that number. Without the
  reservation the symbols still look plausible and the highest comes out too
  low, which puts the wrong symbol on `L_disambig.fst`'s silence arc — four
  stages from where it would be noticed. The algorithm also runs **after**
  position-dependent suffixing, which changes the answer: `x` and `x y` are
  prefix-related while `x_S` and `x_B y_E` are not. It is checkable from
  committed data without rebuilding any FST, because `disambig.txt` is
  `#0 .. #ndisambig` and `ndisambig` is the algorithm's answer plus one for
  silence — so the symbol *count* pins the return value. mini-librispeech's
  `disambig.int` holds 17, so the answer must be 15.
- **`fstaddselfloops` is C++ but its rule is small**, and
  `L_disambig.fst` is byte-exact too. `AddSelfLoops` in
  `fstext/pre-determinize-inl.h` loops **every final state and every state
  with a non-epsilon *output* label on at least one outgoing arc**, with
  weight One. For a lexicon FST that is a single state: every arc carrying
  a word leaves the loop state, and the loop state is the only final one,
  so mini-librispeech's 206,510 entries gain exactly one arc,
  `1 1 347 200004`. Checking that as a *count of one* is far easier than
  checking it as a structure.
  The whole chain is one call, `build_disambig_fst_text`, because the four
  steps are not separable: `make_lexicon_fst.py` needs the silence
  disambiguation symbol's number and that comes out of `add_lex_disambig`.
  A cross-check worth repeating when something here changes:
  `L_disambig` has 1,589,729 lines against `L`'s 1,539,598, and the
  difference of 50,131 is 50,129 disambiguated entries plus one self-loop
  plus the one bridge arc the silence symbol adds.
  **A large FST needs a functional fingerprint, because its digest cannot
  serve.** The two decisions above conflict: an exact artefact over a
  megabyte is recorded by digest alone, and a digest answers only the byte
  question — but `G.fst` is *known* not to be byte-equal, so its digest can
  only ever mismatch and says nothing. On mini-librispeech, the one corpus
  where a graph replacement matters, that left no usable check at all. So
  the capture also records what weights the FST gives a fixed set of word
  sequences, sampled with a fixed seed from `words.txt` so both
  implementations are asked the same questions, and
  `BenNevis.utils.fingerprint` is a few kilobytes against 61MB. This works
  for `G` because a back-off LM FST accepts every sequence of in-vocabulary
  words; `L`, `LG` and `TLG` accept only what their lexicon permits, so a
  sequence sampled from `words.txt` is rejected almost surely and a
  fingerprint of rejections compares nothing.
  **`sample_lexicon_sequences` closes that for the phone-input graphs**,
  and `LG` now has a fingerprint. It draws word sequences from the words
  the *lexicon* pronounces and expands each with the project's own
  `position_dependent`, so the suffixing cannot drift from the lexicon FST
  it probes; position dependence is read off the phone table rather than
  configured, since the two recipes differ. The first pronunciation wins,
  because a word with alternatives would otherwise make the expected phone
  sequence depend on which was picked.
  This is what the big corpus had been missing: the yesno equivalence test
  reads Kaldi's committed `LG.fst.txt` directly, which works only because
  yesno's is 20KB, while mini-librispeech's is 138MB and kept as a digest.
  Verified end to end on yesno, where both sides exist: our Python `LG`
  agrees with Kaldi's on every accepted sequence, **worst gap 0.000896
  against a delta of 0.0009766**, and perturbing our arc weights by 0.05
  fails the gate at 0.249552. Note a sequence the lexicon permits can
  still be rejected by `G` -- yesno's grammar is restrictive and about a
  third of the draws survive -- which is why only the accepted ones are
  recorded.
  **mini-librispeech's gate cannot run in tier 2**, because its ARPA is
  downloaded rather than committed, so our side cannot be rebuilt offline.
  It runs in the nightly instead, as `tests/reference/compare_graphs.py`
  from a step beside the capture: `LG` on lexicon-drawn phone sequences
  and `TLG` on word sequences, both against Kaldi's own graphs dumped
  with `fstprint`. The step is `always()`, because the graphs are built
  in stage 4 and a run that died in training still has graphs worth
  comparing -- which is the cheapest way to get this measurement.
  **The cost of `remove_epsilon` on a 43M-arc `TLG` is measured now, and
  the answer is that it does not fit.** Run 45554380456 printed
  `preparing the output probes (invert, remove epsilons)` and stopped
  there, inside a minute, with no traceback -- which is what a SIGKILL
  looks like, a Python exception having printed one the time before. So
  `--skip-tlg` is taken rather than held in reserve, and turning the TLG
  half back on wants the Dijkstra over (state, position) pairs instead of
  `remove_epsilon`; it tolerates cycles because the weights are
  non-negative. `tests/recipes/test_nightly_graph_gate.py` pins the flag
  with the reason, so restoring it is a decision.
  **That is done, and the TLG half runs again.** `compare_tlg` inverts
  with `k2.invert` and then *searches* with `weight_of_label_sequence`
  instead of inverting and removing epsilons, so nothing of the 43M-arc
  graph has to be rewritten; the flag stays as an escape, and the test
  now pins its **absence** with the same reason attached, because the
  state to notice is the half being off.
  Two things had to be settled before that was worth dispatching.
  **The probe's own memory had to come down, or it would have been the
  same SIGKILL from the other side.** `graph.arcs.values()[:, :3]
  .tolist()` is a list of three-element lists -- roughly 160 bytes an arc
  once each Python int and each inner list is counted, so about 7GiB for
  43,263,880 arcs, before Kaldi's 12.9M-arc TLG is read beside it on a
  15.6GiB runner. `_arc_arrays` packs the destinations, labels and costs
  into three `array.array`s at four bytes an element, 516MiB in total,
  and they still index to Python ints so the search loop is unchanged.
  Worth remembering as a shape: a probe that avoids an expensive k2
  operation can reintroduce the same limit in Python object overhead.
  **And the two routes are checked against each other on yesno**, where
  both fit: `TestTlgEquivalenceBySearch` asserts the searched weight
  equals the composed one exactly rather than within quantisation, since
  they are one graph's one minimum and any difference would be a defect
  in one of them. That is what licences using the cheap route on
  mini-librispeech, where the expensive one cannot be run to compare.
  The test asserts first that the inverted graphs **still have input
  epsilons**, because a probe that tolerates epsilons can only be shown
  to do so on a graph that has them -- the same lesson as the prefix
  test below.
  One property of the probe is worth knowing before editing it: its
  state space is bounded only because an epsilon arc does not advance
  the position and a label arc advances it only on a match. A mutation
  that advanced on epsilon made the positions unbounded and the search
  **hung** rather than failed, on yesno's 33-arc TLG. So a hang is one
  of this function's failure modes, and a mutation test on it wants a
  timeout.
  **And the verdict is in: our `TLG` is equivalent to Kaldi's too.** Run
  45705231089 compared all 24 word sequences on the output side and
  agreed on every one, within 0.0009765625 per arc, so the **3.36x TLG
  size difference is only a size difference** -- the same conclusion as
  `LG` and the one that closes the correctness question on the whole
  graph chain. Minimisation and epsilon-pair merging are now purely cost
  questions, on both graphs.
  The timings are the other half of what that run measured, and two of
  them are worth keeping:

  | Step | Cost |
  | --- | --- |
  | `k2.invert` on Kaldi's TLG / ours | 0.5s / 4.1s |
  | `build_graph` for our TLG | 38.6s |
  | `fstprint` and parse of Kaldi's TLG | 24.0s |
  | searching 24 sequences, both TLGs | 113.0s |
  | the whole job, `stop_stage=4` | 10m42s |

  Run 45711798591, with the pack hoisted, searched the same 24 sequences
  in **51.8s** and packed both TLG probes in 0.8s, the whole job taking
  8m21s. **That 54% is mostly a faster runner, and the hoist is worth
  about 21s of it.** Every unrelated step moved too -- our TLG built in
  28.0s against 38.6s and Kaldi's loaded in 14.4s against 24.0s -- so
  this runner is some 35% quicker, which puts the like-for-like
  baseline near 73s and the saving near the ~19s that 48 packs at 0.4s
  a graph predicts. Reading the headline as the hoist would have been
  the same error as the 20x claim above, which is only safe because the
  graphs and sequences were held identical for it. The
  `packed both TLG probes` line exists so the next run need not infer
  the pack from a total.

  **`k2.invert` was never the expensive part** -- the entire cost of
  `prepare_output_probe` was `remove_epsilon`, so the half that would
  not fit became a two-minute search by dropping one call.
  **And the memory fix turned out to be a 20x speed fix, which says
  where the old time went.** The LG half fell from 148.9s and 125.7s to
  **6.2s** on identical graphs and sequences, with nothing about the
  search changed. So the old figure was almost entirely `tolist()`
  building millions of Python ints and inner lists, paid afresh on each
  of 48 calls; `frombytes` costs milliseconds. The lesson is the one
  this file keeps relearning from the other direction: a cost attributed
  to an algorithm was in the marshalling around it, and the way to tell
  was to change only the marshalling.
  That also exposed a repeat of the same mistake one level up: the probe
  packed its arrays **per question** rather than per graph, which is 48
  repacks of graphs that do not change. `LabelProbe` holds the pack and
  `weight_of_label_sequence` is now the one-off wrapper, with the count
  pinned by monkeypatching `_arc_arrays` rather than by timing, since
  neither figure is visible on a graph small enough to test with.
  **That crash also hid the LG verdict, which is a defect in the gate
  rather than in the graph.** Mismatches were printed only after both
  halves had run, so a kill in the expensive half took the cheap half's
  result with it. Each half now reports as it finishes.
  **And the first LG verdict was `compared LG on 0 sequences`, because
  Kaldi's LG has input epsilons and ours does not.** `compare_lg` passed
  `treat_epsilons_specially=False`, under which label 0 is an ordinary
  symbol, so a single input epsilon anywhere on a path makes a linear
  probe reject it. Kaldi's LG keeps epsilons by construction --
  `fstrmepslocal` removes only what it can remove without growing the
  graph -- while `compose_lg` ends in `remove_epsilon`, so Kaldi rejected
  every drawn sequence and the gate compared nothing. **yesno could not
  have caught it**: its LG has no input epsilons on the surviving paths,
  so both settings agree there and the gate looked verified on the one
  corpus where both graphs are committed. Verified mechanically instead,
  on a three-arc pair built by hand: with the flag False the probe finds
  no path, with it True it finds one, and a 0.25 perturbation behind the
  epsilon is still caught. The gate's refusal to pass on `compared == 0`
  is what turned this from a green report into a readable one.
  **And fixing that exposed the next layer, which is why the probe is now
  a search rather than a composition.** With the epsilons matched
  properly the intersection succeeds and `k2.shortest_path` then fails
  with `dest_state > state_idx01 (17 vs. 17)`, because an n-gram
  back-off arc is an input epsilon and those form **cycles**. So all
  three obvious routes fail on Kaldi's own LG: epsilons as ordinary
  symbols rejects every path, epsilons matched gives a cyclic lattice,
  and removing them first does not fit the runner.
  `weight_of_label_sequence` is the fourth: a **Dijkstra over
  (state, position) pairs**, which tolerates the cycles because every
  arc of a graph built from `-log` probabilities costs nothing or more,
  so going round a cycle can only make a path dearer. That property is
  the one thing to check before reusing it on a graph from elsewhere.
  It also takes the epsilon label as an argument rather than assuming 0,
  because label 0 is `<blk>` and not `<eps>` on a k2 topology's input
  side -- a probe hardcoding 0 would skip blanks on one graph and
  epsilons on another while looking identical. And it is what the TLG
  half runs on now, without `remove_epsilon` -- the expensive thing
  `--skip-tlg` existed to avoid.
  One test in that set is worth knowing about because it was written
  after a mutation survived. `weight_of_label_sequence` must not accept a
  **prefix** of the sequence, and the first rejection test could not see
  it: on that graph the super-final arc was only reachable once the whole
  sequence had been read, so deleting the `position == length` check
  entirely still passed. The graph that catches it is final both after
  `A` and after `A B`. A rejection test proves nothing unless the thing
  it forbids was reachable.
  **That verdict has been re-established with a corrected probe, which
  it needed.** `weight_of_label_sequence` returned `cost + final_arc` on
  the first accepting arc it met, and Dijkstra guarantees the *popped*
  state's cost is minimal rather than that cost plus a final arc -- so a
  state reached for 0.682 whose final arc costs 0.649 was answered
  before one reached for 0.696 whose final arc costs 0.014. Measured on
  a generated graph: **1.331 reported where 0.696 was available**. Every
  LG and TLG verdict in this file was obtained with that probe, so run
  46284621450 re-ran the gate with the fix, and the verdict stands --
  **LG agreed on 24 sequences and TLG on 24, within 0.0009765625 per
  arc**, now on true minima. The defect was found by the minimisation
  tests rather than by the gate, which is worth noting: the gate
  compares two graphs through one probe, so a probe that overestimates
  both sides agrees with itself.

  **And with all that, the gate has given its verdict: our LG is
  equivalent to Kaldi's on mini-librispeech.** Run 45567166522 compared
  all 24 lexicon-drawn sequences in 148.9s and agreed on every one,
  within 0.0009765625 per arc. That is the measurement the big corpus
  was built for, and what it establishes is that the **1.36x size
  difference is only a size difference** -- the Python `LG` is the same
  function as Kaldi's, undeterminised and unminimised though it is. So
  minimisation is a cost question and nothing is owed on correctness
  here.
  The gate is **blocking** from that run on, and the second half of
  making it so is easy to miss: the command ends in `| tee`, so without
  `set -eo pipefail` the pipeline's status is tee's and removing
  `continue-on-error` alone would have left a gate that still could not
  fail. Same shape as the `G.fst` gate that skipped unconditionally and
  the nightly summary whose `grep` failed a passing run -- a shell
  detail deciding whether a check means anything.
  Run 45701197144 then repeated that verdict with the step able to fail,
  in 8m57s end to end, and it is the run that says what a graph-only
  gate costs: `stop_stage=4` with `topos=ctc` builds the graphs and
  compares them without training anything, so this is cheap enough to
  dispatch against a change to `BenNevis/decode/graph.py` rather than
  waiting for a nightly. Note the gate step is conditioned on the
  mini-librispeech recipe, and the *scheduled* nightly runs yesno -- so
  the gate only ever runs on a dispatch, and making its TLG half
  expensive cannot slow the scheduled run.
  **A stale comment is a defect, and this file's own lesson applies to
  the workflow.** When the gate became blocking, the paragraph above it
  saying "`continue-on-error` deliberately ... **Turn this into a
  blocking gate once the cost is known**" was left in place, directly
  above the new paragraph saying the opposite -- in fact the whole
  comment block was there twice, older copy first. A reader meets the
  stale one first and has no reason to doubt it.
  `test_the_comments_do_not_contradict_the_step` now pins the two claims
  that have a machine-checkable counterpart: a comment promising
  `continue-on-error` while the step carries none, and a comment asking
  for a change that has been made.
  Worth keeping in view: the gate found **three defects in its own
  machinery** before it found anything about the graphs -- the quoted
  shell, the epsilon flag, and `shortest_path` on cycles -- and reported
  `success` through the first two because of `continue-on-error` and the
  tee. A new gate's first few runs are testing the gate.
  And it
  **rebuilds the lexicon**, so `--sil-prob 0.5` and
  `--position-dependent-phones` must match the recipe's `prepare_lang.sh`
  call exactly -- the same trap as stage 10, where a mismatch compares
  the Python graph against a Kaldi graph built from a different lexicon
  and both numbers look plausible.
  `tests/recipes/test_nightly_graph_gate.py` reads those flags out of the
  workflow and out of `run.sh` and checks them against each other, so
  neither can drift; its first version compared the graph directory as a
  literal and failed, because the recipe interpolates `${topo}`.
  This is a different standard from CMVN's deliberately. There, the object is
  an array and any difference is a real difference, so byte-exactness was
  both achievable and the right test. Byte-exactness is still expected where
  it already holds — the symbol tables, `disambig.int` and the topology FSTs,
  all of which are canonical rather than arbitrary.
- **WER**: the backstop, not the primary tool. Gate on a delta, not equality.

**Every capture taken between #168 and #181 is missing its graph
digests, and the step reported success each time.** The nightly builds
`CAPTURE_ARGS` in a `case` block and writes it to `$GITHUB_ENV`, and
#168 made the graph prefix depend on the dispatch's language model --
`--graph-prefix data/lang_test_${LM:-tgsmall}_`, inside a
**single-quoted** string. So those characters were written literally,
and **a shell does not expand the contents of a variable**: `$CAPTURE_ARGS`
unquoted is word-split and globbed, not re-expanded, so `capture.py`
received `data/lang_test_${LM:-tgsmall}_` as a path. It found no graphs,
printed `capture: no prepared graphs found`, and exited 0.
The arithmetic is the evidence: run 47186493386 recorded **26** exact
artefacts, and every run from #168 onward recorded **18**. The eight
missing are the graph digests -- the thing `tests/reference/` exists to
gate.
**It is the shell-detail family again, and the worst-behaved member so
far.** `|| exit 1` that bound to an `echo`, `| tee` that made a gate
unable to fail, `grep` under `pipefail` that failed a passing run, a
comment between two `-e` flags that ran `docker` with no image --
every one a shell or string detail deciding whether something meant
anything. This one is worse because the others were loud: a missing
digest is a gate that silently stops gating, and `18` against `26` is
the only place it showed.
**And my own test for it asserted the spelling.** #179 added the same
shape for `--model ${MODEL:-rnnp}` and a test that the *string* was
present -- which is satisfied whether or not anything expands it. That
is this file's own rule, *reading a value out of a script is not
evidence that the script passes it*, arriving in a test written one
commit earlier: the same lesson `--position-dependent-phones` taught at
stage 3 and `--compress` taught in the feature gate. The replacement
**executes** the `case` block with the environment a dispatch would
give it and asserts the value, over four combinations of model and
grammar, and reverting the quotes fails four of eight.
`MODEL` lives at the workflow level beside `LM` for the same reason the
expansion does: a step-level copy is not in scope where the arguments
are built.

**One captured artefact is not byte-reproducible, and it was found by
capturing twice.** Two runs of the same commit in the same image produced
`extra_questions.txt` with the same five lines in a *different order* —
Kaldi's `prepare_dict.sh` builds it by iterating a Perl hash, and Perl has
randomised hash order per process since 5.18. Its lines are reproducible
and its bytes are not, so `capture.py` **sorts them before storing and
digesting**, which keeps the stored bytes and the recorded digest in
agreement. That is a normalisation of how the reference is read, like
having Kaldi rewrite the feature archives uncompressed — not an edit to
make a test pass, and the recipe is untouched.
Nothing depended on it: it feeds the decision-tree questions in GMM
training, not the lexicon FSTs. It was fixed anyway because the failure it
causes is a test that fails on a **re-capture** rather than on a change,
which is the hardest kind to read. **Comparing two captures is worth doing
deliberately** — it is the only check that finds this class of thing, and
everything else agreed: 20 of 21 exact digests, all 87 array statistics,
and the `G.fst` fingerprint.
Normalise narrowly. `lexicon.txt`'s order decides `L.fst`'s state
numbering, so sorting *that* would silently change the FST.

**Capture a pipeline's intermediates, not only its ends.**
`L_disambig.fst`'s digest covers four stages, so a mismatch says something
is wrong and nothing about which. With `tmp/lexiconp.txt` and
`tmp/lexiconp_disambig.txt` captured, the two stages that have inputs are
checked **separately and each on Kaldi's own input to it** — so an error in
position-dependent suffixing cannot make the disambiguation look wrong, or
hide a second error that cancels it. Both match entry for entry across
206,510 entries.
Note `tmp/lexiconp.txt` is *not* a copy of `dict/lexiconp.txt`: it is the
position-suffixed version, which is what makes it the boundary between the
two stages.
**yesno's reference predates all of this** and so skips nine checks the
mini-librispeech one runs. Re-capturing it is the cheap way to close that,
and worth doing before relying on either corpus alone.

**And the WER gate scored the wrong decoder for two runs, because a
default renamed the directory it looked in.** Stage 10 writes
`dec_k2_${x}${cb_tag}${as_tag}${rs_tag}`, so making `rescore_lm` default
to `tglarge` moved its output to `dec_k2_dev_clean_2_rstglarge` --
and `decode_outputs` named `dec_k2_dev_clean_2` exactly. It missed, fell
through to Kaldi's hypotheses, and gated **`decode-faster`'s** reading
instead of ours: passing once by luck and then failing run 49671337331
at 31.74% while our own output scored 30.03% and was never looked at.
Same family as `"G.fst" in name` matching `LG.fst.txt`, from the other
side -- there a substring matched too much, here an exact name matched
too little.
**The second half of that failure is a ceiling the decoder cannot
reach.** `max_wer` became the anchor plus an allowance over a
**rescored** figure, and `decode-faster` keeps no lattice so it cannot
rescore at all -- its reading of the same posteriors is systematically
about a point and a half worse. 31.5 was sized for 28.56%; Kaldi's
31.74% could never have cleared it. Where the anchor rescores and only
Kaldi's hypotheses are present, the allowance is now taken from
`kaldi_wer`, the quantity that reading is comparable with -- still
gated, against a figure it can be held to.
**Both defects are from #219 and both were invisible to every tier.**
The gate runs only where a recipe has left output, which is tier 3 at
best, so its *helpers* were exercised by nothing that runs on a push.
They are tier 1 now, in `tests/recipes/test_recipe_wer_helpers.py`: 20
tests over planted directories and synthetic ledgers, with five
mutations failing them.
**And the first version of that fix introduced a hazard of its own**,
which is why the tag vocabulary is matched rather than any suffix: a
bare `dec_k2_{test_set}*` glob also matches a *different* recognition
set whose name begins with this one, so gating `test` would have taken
`test_clean`'s hypotheses -- one set's WER judged on another's output.
The remainder after the set's name must be a sequence of stage 10's own
three tags, and the pattern is pinned in **both** directions, since one
matching everything satisfies the positive cases and one matching
nothing satisfies the negative ones.

**A committed reference that nothing reads is not a test.**
`tests/reference/test_corpora.py` discovers every corpus under
`tests/golden/reference/` by its manifest and runs the corpus-agnostic
checks over all of them, because `test_against_reference.py` has yesno's
path as a module constant — so committing mini-librispeech's 9.9MB would
otherwise have added data no test looked at. Discovery rather than a list,
so committing a capture is enough to put it under test.
A related trap, and one that shipped: the `G.fst` gate added in #41 built
its path as `REFERENCE_DIR / "yesno" / ...` while `REFERENCE_DIR` already
ended in `yesno`, so it skipped unconditionally — **a test that could not
fail**. It now asserts that it compared something, which is the only way a
skip-shaped bug announces itself.

**Kaldi's decoding graph weights are quantised to 1/1024, and ours are
not.** `fstminimizeencoded` rounds every weight to a multiple of OpenFST's
`kDelta`: yesno's `G.fst` carries `2.30258512` for `-log(0.1)` and its
`LG.fst` carries `2.30273438`, which is exactly `2358/1024`. So each arc of
a Kaldi-built graph loses up to `kDelta/2`, about 1.5e-4, and a path through
*n* arcs can differ by `n * kDelta / 2`. The k2 graph keeps full precision —
**Kaldi is the less precise side here**, and matching it would mean
deliberately rounding to Kaldi's grid. `QUANTISATION_DELTA` in
`BenNevis.decode.graph` exists to *bound a comparison*, never to reproduce
the rounding. This is the clearest example in the project of an equivalence
gate that would turn an accident into a requirement.

**The lexicon can be a prefix tree, and that is the fix for the flower.**
`make_lexicon_fst.py` builds a *flower* -- a fresh chain of states per
entry off the loop state, word on the first arc -- and that is the
measured cause of the decoding gap: state 0 carries 208,941 arcs over
106 distinct input labels, 1,950 parallel arcs per label, and 366 such
states hold 52.5% of the whole graph. Determinisation fixes it and
`k2.determinize` costs 56 minutes and *grows* the graph 3.4x. But we
build this FST ourselves now, so it can be built in the shape
determinisation would have produced, which is far cheaper than
determinising 43 million arcs afterwards.
`build_lexicon_arcs(..., structure="tree")` does that. Measured on
mini-librispeech's 206,510 entries at `sil_prob=0`:

| | flower | tree |
| --- | --- | --- |
| arcs | 1,333,084 | 469,947 |
| states | 1,126,575 | 263,438 |
| **worst out-degree** | **206,510** | **195** |

So 2.84x the arcs, 4.28x the states, and **no state anywhere with more
than 195 arcs**. The out-degree is the figure that matters: the decoder's
cost is the arcs leaving the states it reaches, not the graph's size.
**The arithmetic is worse than the obvious estimate and the difference is
instructive.** A fully shared tree would give 3.37x and an out-degree of
67 -- the distinct first phones. It cannot, because **the final arc
carries the word** and so cannot be shared, which costs one arc per entry
and puts the one-phone words' arcs back on the loop state: 195 rather
than 67. The first figures quoted for this were the idealised ones.
**Two consequences are forced rather than chosen.** The word rides the
*last* arc, because the first is shared -- and measured, a word becomes
unambiguous only **5.90 phones into a mean pronunciation of 6.46**, with
41% of entries never becoming unambiguous at all, so there is no earlier
placement available. That **moves alignment timing**: `bin/align.py`
reads `labels[i]` and `aux_labels[i]` together to decide which frames a
word covers, so a word's recorded position shifts by most of its own
length. WER is untouched, since the word *sequences* are identical.
And this is inherent to removing the flower rather than particular to a
tree: determinisation delays output labels the same way -- that is what
determinisation is -- so Kaldi's own determinised graph already emits
words late and ours is the odd one out. It bears on the CTM convention
left open in #62.
**The flower stays, as the oracle.** It reproduces Kaldi's `L.fst` byte
for byte on both corpora and that is worth keeping as a check on the
lexicon reader; the tree is gated against it the way CLAUDE.md says an
FST should be, on function rather than bytes.
`tests/lm/test_lexicon_tree.py` searches both with a Dijkstra over
(state, position) and requires the same weight and a permitted word for
every entry of a subset chosen to *contain* the awkward shapes -- every
homophone of a sampled entry and everything that is a prefix of or
extends one -- rather than a random slice that would miss them by luck.
Three things that test got wrong first, each worth knowing:
**comparing a single best path's word is ill-posed.** 50,129 entries
share a pronunciation with another word, and at `sil_prob=0` every path
costs zero, so "the" best path is whichever the search reaches first --
the two structures picked different homophones for JAQUELIN and a real
ambiguity was reported as a defect. The weight is well defined; the word
is only ever "one the lexicon gives that pronunciation".
**A word is not always emitted at all.** With optional silence, a word
whose pronunciation *is* the silence phone is read more cheaply by the
silence arc than by its own entry -- yesno's lexicon has exactly that,
`<SIL> <SIL>` -- so the best path emits nothing, in both structures. What
must agree is *whether* anything was emitted.
**And it took tier 1 from instant to thirteen seconds**, by indexing 1.5
million arcs four times, which is the trap `test_prepare_lang.py`
already records. Building the equivalence case from a subset and
asserting the figures at the recipe's own silence probability -- so the
builds are shared with the tests above -- brought it to three.
**It is not wired in anywhere, and measuring it is what settled that.**
`build_graph` took it as a default for one commit; the default is back to
Kaldi's flower, with `--lexicon-structure` kept so the measurement is
repeatable. The reason is one property with two consequences: **a tree
cannot say which word a path spells until its last arc.**

**Composing it with an n-gram costs time linear in the grammar's
states**, where the flower's is flat. Measured on the real lexicon
against a synthetic word-input grammar:

| G states | flower | tree |
| --- | --- | --- |
| 1 | 52ms | 113ms |
| 8 | 50ms | 1,083ms |
| 32 | 56ms | 4,691ms |
| 128 | 68ms | 25,013ms |

That is about 195ms per grammar state, and mini-librispeech's `G.fst`
has **249,532**: some thirteen hours for a graph build that takes
seconds. The resulting `LG` is slightly *smaller* from a tree, 0.9x --
the cost is entirely in building it, because every shared prefix must be
traversed once per grammar state that can reach it.

**And it destroys the training intersection.**
`compile_training_graph` intersects `L_inv` -- the lexicon inverted, so
words are its *input* labels -- with the batch's word sequence. With the
word on the first arc, one word selects one chain: **14 arcs**. With it
on the last, nothing constrains the shared prefix and the intersection
drags in the whole tree: **526,885 arcs**. A batch of eight twelve-word
utterances goes from **3ms to 15 seconds**.

**So "the word rides only the first arc" is load-bearing, not
conventional.** This file already listed it among the behaviour tests
that "say correct, not same as Kaldi"; what was missing was why. It is
what makes both the composition and the training intersection selective,
and a lexicon that gives it up pays for the sharing at every use.

**Which is why Kaldi composes first and determinises after.**
`fstdeterminizestar` produces the shared structure *once the word is
already fixed by the grammar*; building a clever lexicon instead moves
the work to where it multiplies. The idea that a trie could stand in for
determinisation was mine, it was plausible enough to be worth measuring,
and the measurement says no. The honest remainder is still
determinisation after composition, which `docs/kaldi-graph-chain.md`
describes and `--determinise-lg` now does, in the tropical semiring.

The tree is kept because the code is small, gated and now documented by
its own failure, and because a lexicon composed with **no** grammar is a
different question. `tests/decode/test_graph.py::TestWhyTheLexiconIsAFlower`
pins the default and demonstrates the intersection blow-up in one
operation on 5,000 entries -- 7 arcs against 15,057 -- so the default
cannot go back without meeting the reason.

**Neural-LM rescoring is built, end to end, and has produced no number
yet.** Six pieces, each gated on its own: `LanguageModelScorer` with
`ArpaScorer` beside it, the corpus download, `BenNevis/lm/subword.py`'s
BPE, `BenNevis/lm/neural.py`'s causal Transformer and `NeuralScorer`,
`run/train_lm.py`, and the Kaggle lane's `TRAIN_LM`. The whole chain runs
in tier 1b on a **27,000-parameter** model -- tokeniser to model to
scorer to `NbestRescorer` -- which is deliberate: this project has spent
an hour of GPU confirming a difference of 1e-7, and checking what
something would do before dispatching it is the cheap half of its own
rule.

**It is subword because a word-level softmax does not fit and an OOV is
worse than a cost.** 206,507 words at 512 dimensions is some 100M
parameters against 21.5M for 5,000 pieces; and `NbestRescorer` declines
an utterance whose hypotheses it cannot price, so one out-of-vocabulary
word in any one of twenty hypotheses would leave the *whole* utterance as
the decode had it. A subword model has no OOV.

**Training is sentence by sentence, because that is how it is scored.**
The usual recipe concatenates the corpus and cuts fixed windows, giving
every position a long left context. The scorer asks for the probability
of one sentence standing alone -- `<s>`, its pieces, `</s>`, nothing
before it -- so a window-trained model would lean on a context the
scorer never supplies, and the mismatch would read as a model excellent
by perplexity and indifferent by WER. `sequence_logprobs` is the
differentiable form and `sequence_costs` is it negated under `no_grad`,
so the quantity optimised and the quantity read **cannot** drift: the
shared token table's hazard one level up.

**The tied embedding had to be initialised at `n_state ** -0.5`, and
that was found by running the trainer rather than by reading the
model.** `nn.Embedding` initialises at a standard deviation of one, and
with tied embeddings that table *is* the output projection -- so its
scale sets the logits. Measured, the initial spread grows with the
width: 5.98, 14.45 and **42.86** at widths 32, 128 and 512, against
1.06, 1.19 and **1.65** once corrected. The trainer's loss sat at **31
nats a token** and barely moved; corrected, the same toy run reads 4.68
falling to 3.46 over 200 steps. It is also the coherent choice rather
than a tuned one: the input is multiplied by `sqrt(n_state)` precisely
so a table of that scale arrives at unit scale, and a table at scale one
defeats it from both ends.
**The wrong default was in the callee again**, which is the third time:
`F.dropout`'s `training`, `scaled_dot_product_attention`'s `dropout_p`,
and now `nn.Embedding`'s `std`. Nothing at the call site looks wrong in
any of the three, so reading the call site is not how any of them is
found.
**And the gate for it is the logit scale, not the loss at step zero**,
which I assumed should be near `log(vocabulary)` and is not, however
well-scaled: the residual stream carries the input embedding, so the
tied projection gives the **current** token a large logit on every row
and that outlier dominates the normaliser -- 17.2 nats against a uniform
8.5 at width 512 over 5,000 pieces. A gate on the loss would have gated
an artefact of tying. Both halves of the real measurement are asserted:
a bound the default exceeds by 14x, and the flatness across a 16x width
that says the growth was the fault.
**It survived five mutations before it was gated at all**, which is how
the gap was found: the trainer's own tests caught a padded width, an
absent shuffle, no length grouping, an ignored limit and an unsaved
tokeniser, and said nothing about the initialisation that had just cost
the lane its first run.

**The n-best list's ceiling can be measured now, and nothing has
measured it yet.** Every rescoring result in this file sits under a bound
nobody had put a number to: rescoring picks from the `nbest` cheapest
distinct word sequences, so a sentence outside that list cannot be chosen
however well the large model likes it. `run/decode_k2.py --oracle` scores
the candidate *closest to the reference* per utterance, which is what any
re-ranking of that list could have achieved at best -- so it answers
whether a further point is there to be won or whether the list is spent.
It costs one edit distance per hypothesis on a decode that was happening
anyway, and `nbest` is 20 by analogy with Kaldi's rather than by
measurement.
**It is deliberately not a reading, and three things keep it out of a
reading's place.** It writes `hyp.wrd.oracle.trn` and
`results.wrd.oracle.txt`, which the ledger gate reads neither of; it adds
**no tag** to the decode directory, since a suffix outside stage 10's own
`_cb`/`_as`/`_rs` vocabulary is #219's defect and would leave
`decode_outputs` gating `decode-faster`'s hypotheses instead of ours; and
the nightly's summary table keeps its exact `results.wrd.txt` glob where
the artefact collection was widened to `results.wrd*.txt`, so the figure
is collected and never tabulated as a WER. The recipe's `oracle` and the
dispatch input both default off, because it reads `ref.wrd.trn` and a
figure that knows the answer must not appear in a run that did not ask.
**And the Kaggle kernel's result parser was anchored for it.** It
searched `WER\s+([\d.]+)%...` unanchored, which `oracle WER ...` in the
same format also matches -- that lane never asks for the oracle and never
names that path, so nothing was wrong, but a ceiling parsed as a reading
is the `"G.fst" in name` family and the anchor costs a character.

**The defect in it was found by running the function, and it is the most
expensive shape this file collects: a figure that is wrong rather than
absent, supporting a conclusion to stop work worth doing.** The n-best
lists are keyed by the **raw utterance id**, as the scp and the decoder
are; `ref.wrd.trn` carries `speaker-utterance` and `read_trn` returns
that. So the first version looked one up with the other, matched
**nothing for any utterance**, left every utterance with its decoded
hypothesis, and would have reported an oracle WER *exactly equal to the
reading* -- which reads as "the list is exhausted, rescoring has nothing
left" and is a failed dictionary lookup. Nothing in the figures tells the
two apart.
Three things came out of it. The rule is `BenNevis.decode.pipeline`'s
`trn_key` now, one place, the one `format_trn` writes with -- and it is
not a prefix strip, because a LibriSpeech speaker contains hyphens
itself, so `1272-128104-0000` is written `(1272-128104-1272-128104-0000)`
and no amount of splitting recovers it. The lookup failing for *every*
utterance **raises**, naming the key it looked for, which is the guard
that would have caught this in a run rather than in a shell. And it was
only findable at all because `write_oracle` was lifted out of `main`:
nothing in tiers 1, 1b or 2 reaches an entry point's `main`, which is how
the regression in #5 got in and why `split_entries`, `shard_readers` and
`in_scp_order` were lifted before it. Five mutations fail the tests,
including that one.
**And the first oracle reading is in: 24.42% against a 28.47% reading,
so the n-best list is nowhere near exhausted.** Run 50394520910 decoded
the 60-epoch conformer `ctc` checkpoint with the 100k-step neural model
at `lm_scale` 1, `nbest` 20 and `lattice_beam` 8, and measured the bound
beside the reading in the same job:

| | WER | errors | sub | del | ins |
| --- | --- | --- | --- | --- | --- |
| rescored | **28.47%** | 5,733 | 4,021 | 1,371 | 341 |
| **oracle of the 20-best** | **24.42%** | 4,918 | 3,433 | 1,218 | 267 |
| `decode-faster`, unrescored | 30.6% | -- | 20.6% | 8.3% | 1.7% |

**733 of 1,089 utterances hold a hypothesis closer to the reference than
the one chosen**, and the bound improves all three columns. So rescoring
has recovered **0.09 points of an available 4.05** on this checkpoint,
and interpolating the two models, sweeping `lm_scale` and feeding the LM
more of its corpus are chasing something that is demonstrably there
rather than a point that does not exist. An oracle is a loose bound --
it is achieved by a chooser that knows the answer and no real model gets
near it -- but four points is not a list that has been squeezed dry, and
*that* is what nobody could say before.

**The prediction for this run was wrong, and the reason is that the
checkpoints are the other way round.** It was dispatched expecting about
28.1% from transferring the fast checkpoint's 0.47-point neural gain to
the 60-epoch one, on the reasoning that 28.56% is the better of the two
`tglarge` readings. It came out 0.17 points **worse** than the fast
checkpoint's 28.30%, flipping the order the two have under `tglarge`:

| checkpoint | `tglarge` | neural LM | gain |
| --- | --- | --- | --- |
| **fast ep56 -- the ledger's anchor** | 28.77% | **28.30%** | **0.47** |
| 60-epoch -- superseded | 28.56% | 28.47% | 0.09 |

**Which way round that is read matters more than the 0.17 points.** The
ledger anchors at 28.77% on the fast configuration -- `max_sum_dur` 120,
`accum_grad_steps` 1, `amp` true -- so the 0.47-point gain is on the
checkpoint *the recipe produces* and the 0.09 is on one it no longer
trains. The fast-configuration entry below still reads "**So the
defaults stand and the 3.3x is not taken**", which is the decision
*before* it was taken; it was taken, the anchor moved with it, and that
paragraph is corrected where it sits. So the neural model's win over the
4-gram stands where it counts and is a wash on the older checkpoint,
which is the opposite of how this run was framed when it was
dispatched. Both
differences are small against the 1.26-point training spread and neither
separates the two checkpoints.

**Neither neural reading is in the ledger, and the reason is `spread`.**
`test_the_spread_is_what_the_recorded_runs_say` derives it from the
anchor plus every `other_runs` entry, so adding a *neural*-rescored
reading to a list whose spread measures **training** variation would make
that figure a measurement of the language model instead -- which is the
dropout-on-beside-dropout-off hazard this file already records, arriving
from the grammar's direction. They live here until the recipe's own
`rescore_nn` default changes, which is the measure-then-re-anchor-then-
change-the-default order.

**Two things the counters said that the figures did not.**
**The lattice beam binds before `nbest` does.** 19,677 hypotheses over
1,089 utterances is **18.07 each**, not 20, so `lattice_beam` 8 is
already the limit for some utterances and raising `--nbest` to 50 alone
would buy almost nothing. The two have to move together, and the lattice
beam is the one that costs memory per frame.
**And 26 utterances were not rescored at all**, against 10 on the fast
checkpoint's run -- "held a word the new model does not have", which is
2.4% of the test set keeping its decoded hypothesis whole.

**That last one refutes a claim in this file, and the refutation is
narrower and more useful than the claim.** "A subword model has no OOV"
is why the LM is subword rather than word-level, and it is true of
**words**: the tokeniser's alphabet is the 27 characters
`'ABCDEFGHIJKLMNOPQRSTUVWXYZ`, and of mini-librispeech's 200,007-word
vocabulary exactly **three** hold a character outside it -- `!SIL`,
`<SPOKEN_NOISE>` and `<UNK>`, none of which is a word. `encode_for_lm`
raises for a character the alphabet lacks, so what declines an utterance
is the decoder emitting a **lexicon symbol**, not a rare word. `<UNK>`
appears in 6 of the chosen hypotheses and in **none** of the 1,089
reference transcriptions, so every one of those is a guaranteed error;
the oracle took them to 4, which says the other two had no better
candidate in their lists.
**And one such hypothesis anywhere in a list declines the whole
utterance**, by `_best`'s own design -- leaving one alternative unpriced
while its rivals are priced would compare two quantities and pick the
smaller. Excluding just that candidate instead is the obvious
alternative and is **not** obviously right: it can remove the decode's
own choice from the list, so rescoring could then land on something
worse than the decode. That is a decision rather than a defect and is
recorded here for the author rather than taken.

**`in_scp_order` had no caller, which is the same shape one level up.**
`main` held a second, inline copy of it -- the tested function existed
and nothing used it -- so the oracle would have been a third. It calls
the function now.

**The two language models can be priced as one now, and the oracle is
why it was worth building.** `--rescore-arpa` and `--rescore-lm` were
alternatives, and the refusal said interpolating them "would be a third
kind of scorer rather than both of these" -- which was right, and is now
a description of `InterpolatedScorer` rather than a reason not to have
one. The list has **4.05 points of headroom** against a reading
rescoring moved 0.09, so there is something to chase; and the two models
fail differently, which is the standing reason to mix them at all -- an
n-gram is sharp on the word pairs it has counted and blind past its
order, a neural model generalises and is vaguer locally.
**Linear and not log-linear, which is the decision in the class.** The
mixture is `lambda * P_neural + (1 - lambda) * P_ngram`, so the cost is
`-log` of that. The cheap alternative is to average the *costs*, which
is a **geometric** mixture and is not a probability distribution: it
does not sum to one over sentences, so the quantity added to the
acoustic cost stops being a log probability and the `lm_scale`
multiplying it stops meaning what it means everywhere else in this file.
Linear is also what "an interpolated language model" means in every
recipe that reports one, so the figure is comparable with the
literature's and a geometric one is not. A consequence that reads as a
defect and is the point: a hypothesis has to be rejected by **both**
models to be rejected, since a sum is at least its largest term.
**The ends are exactly the single-model lanes.** At 0 and 1 the other
model is not consulted and so cannot refuse, which is what makes a
weight sweep a superset of both existing readings rather than a third
experiment -- and the weight is untuned at the same `lm_scale` default
and for the same reason, this corpus's only test set being the one every
reading is taken on. **That sweep has been run, it is self-checking on
exactly this property, and it says the mixture never pays at any
weight** -- see the sweep entry below, which also corrects the paragraph
on `_rsmix` further down.
**Either model refusing declines the mixture**, which is
`NbestRescorer._best`'s own reasoning one level down: a missing term is
an unknown probability rather than a zero one, so falling back to the
model that answered would price some hypotheses as a mixture and others
as a single model, then compare the numbers and pick the smaller.
**The dispatch's one interaction is the `--rescore_lm ""` that makes a
plain neural run coherent.** The recipe's own default is
`rescore_lm=tglarge`, so a neural dispatch turns it off or the recipe
refuses -- and an *interpolated* dispatch needs it, because the n-gram is
half the mixture. The same line is therefore exactly what would make an
interpolated run incoherent, and it would fail **after stage 0 had
fetched a model it then would not use**. The condition says which, and
`tests/ci/test_interpolation_dispatch.py` executes the block in both
directions; four mutations fail it.
**And the tag is `_rsmix` with the weight nowhere in it.** `_rs0.5`
would put a full stop in a directory name -- which `_rs[^_]+` does admit
and which reads as a version number -- and a sweep writing one directory
per weight hands the WER gate whichever sorts last, since
`decode_outputs` takes the last match. The weight belongs in the log
line, which is why `describe()` names both models and both weights.
**A sweep does not write one directory per weight, and this paragraph
had been left describing the hazard as though it would.** It was written
before `interpolation_sweep` existed and reads as a prediction about any
sweep; the one that exists writes **one** directory and one
`results.wrd.mix<w>.txt` per weight inside it, so the gate reads
`results.wrd.txt` and nothing else and there is never a choice by sort
order. Kept and corrected rather than deleted, because a reader meets
the stale sentence first and has no reason to doubt it -- this file's
own rule about the nightly's duplicated `continue-on-error` comment.

**One claim written into it was wrong in both halves, and measuring it
is what showed that.** The log-sum-exp shift was justified here as
preventing underflow, "a sentence of twenty words underflows long before
the arithmetic matters -- 106 nats is the cost this project has already
recorded for one", with the naive form returning `inf` for every
hypothesis equally. Measured: `exp(-106)` is **9.2e-47**, nowhere near
float64's floor; underflow begins at about **746 nats**; and there the
naive form **raises** `ValueError: math domain error` rather than
returning anything at all. So it is not a live failure on this corpus
and would be loud if it ever became one. The shift is kept because it
costs one subtraction and makes the function correct for longer
sentences than this corpus has -- a reason to write it, not a defect it
repairs -- and **a mutation setting the shift to nought passed every
other test**, which is how the overstatement was caught. It is pinned
now by the one property it really has, at 800 nats where the naive form
cannot answer.

**And the weight sweep is in: interpolation does not pay at any weight,
the curve is monotone, and the best mixture is the one that does not
mix.** Run 50652974712 decoded the fast ep56 checkpoint once and priced
its 20-best list at seven weights in that one decode, with the oracle
beside it -- `tglarge` as the n-gram, the 100k-step subword model as the
neural half, `lm_scale` 1, `nbest` 20, `lattice_beam` 8:

| lambda on the neural model | WER | errors | sub | del | ins | changed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 -- `tglarge` alone | 28.77% | 5,793 | 4,039 | 1,409 | 345 | 729 |
| 0.5 | 28.62% | 5,763 | 4,022 | 1,397 | 344 | 737 |
| 0.7 | 28.63% | 5,765 | 4,017 | 1,403 | 345 | 742 |
| 0.9 | 28.57% | 5,753 | 4,002 | 1,404 | 347 | 752 |
| 0.95 | 28.56% | 5,751 | 4,000 | 1,404 | 347 | 754 |
| 0.99 | 28.45% | 5,729 | 3,981 | 1,400 | 348 | 765 |
| **1 -- the neural model alone** | **28.28%** | **5,695** | 3,940 | 1,401 | 354 | 840 |
| the oracle of the same list | 24.24% | 4,882 | 3,394 | 1,215 | 273 | -- |

**Monotone in lambda to within two word errors**, the one inversion
being 0.5 against 0.7 at 5,763 and 5,765. So there is **no interior
optimum**: every mixture is worse than the neural model alone, the gain
is strictly in giving the n-gram less, and the limit of that is not
consulting it. The hypothesis this sweep was dispatched on -- that
lambda 0.5 landing between the two single-model readings was the weight
being wrong and the useful weights were near 1 -- is **confirmed in
direction and refuted in its conclusion**. The direction was right, 0.99
beating 0.9 beating 0.7; what it predicted was a maximum somewhere near
1, and there is none.

**The self-check passed on the end that can be checked exactly, and the
other end is not a comparison.** At 0 the sweep reproduces the
`tglarge` reading on all four counts -- 28.77%, 5,793 / 4,039 / 1,409 /
345 -- and lambda 0.5 reproduces run 50415195526's reading to the digit,
5,763 / 4,022 / 1,397 / 344, which is what says the sweep machinery
changed nothing. **Lambda 1 reads 28.28% against the 28.30% on record
and those are different measurements**, not a 4-error discrepancy: the
pure-neural run 50236664808 decoded on an **Intel** Xeon 6975P-C and
priced **20,277** distinct word sequences, where this run and
50415195526 are both AMD EPYC 7763 and priced **20,284**. A different
candidate set is not a tighter or looser ranking of one list, so the two
figures are not comparable to the word -- which is this file's recorded
cross-vendor residual arriving in the **n-best list** rather than in the
one-best, and larger there for the obvious reason: a vendor difference
that flips one word of a one-best can add or remove a *candidate*, and
every re-ranking downstream then chooses from a different set.

**The mechanism is arithmetic and it is now quantified, which is worth
more than the table.** The mixture's cost is
`-log(lambda * e^-c_n + (1 - lambda) * e^-c_g)`, and a log-sum-exp of
two terms far apart is the smaller of them, so the ranking is
effectively `min(c_n - log lambda, c_g - log(1 - lambda))`: the neural
model decides a hypothesis unless the n-gram beats it by more than
`log((1 - lambda) / lambda)` nats. That handicap is **0 nats at 0.5 and
4.6 nats at 0.99** -- and 0.99 still gives up 34 word errors to not
mixing at all, so the two models' sentence costs differ by far more than
4.6 nats on a great many hypotheses. No weight short of one can equalise
a pruned 4-gram's sharpness against a 21.5M-parameter model trained on
2M of 40M sentences.
**So at sentence level linear interpolation does not blend, it
selects**, and that is the whole finding. This file already records the
consequence approvingly -- "a hypothesis has to be rejected by **both**
models to be rejected, since a sum is at least its largest term" -- as
"a consequence that reads as a defect and is the point". It is the
defect. A rule that scores each hypothesis by whichever model likes it
best **rewards whatever either model is most wrong about**, which is
exactly the wrong objective for re-ranking a list whose candidates are
already all plausible.

**And the implementation mixes sentences where the literature mixes
words, which refutes a justification written into the class.** The
argument for linear over log-linear was in part that "linear is also
what 'an interpolated language model' means in every recipe that reports
one, so the figure is comparable with the literature's". An interpolated
LM in that sense mixes **per word** --
`P(w_i | h) = lambda * P_n(w_i | h) + (1 - lambda) * P_g(w_i | h)` --
and multiplies the mixed per-word probabilities over the sentence, so
each model contributes where it is confident and the blend accumulates.
`InterpolatedScorer` mixes the two **sentence** probabilities, which is
a different quantity and is the one that degenerates into selection. So
the figures above are *not* comparable with the literature's, and the
reading to take from them is about sentence-level mixing rather than
about interpolating these two models at all.
**That is a decision for the author rather than a defect to fix in
passing**, and it is reachable: the neural model is subword and the
n-gram word-level, but a word's subword decomposition is deterministic
given the tokeniser, so summing the neural model's piece log-probs
within a word gives a per-word probability to mix against the n-gram's
back-off-rule one. What it costs is an interface -- both scorers would
have to expose per-word costs rather than a sentence total, where
`LanguageModelScorer.weight` returns one number today.
The other candidate, **log-linear** mixing of the costs, is the thing
this class refused outright, and the refusal still holds for the reason
given: `lambda * c_n + (1 - lambda) * c_g` is a geometric mixture, not a
probability distribution, so the quantity added to the acoustic cost
stops being a log probability and `lm_scale` stops meaning what it means
everywhere else in this file. Worth noting that it would **not**
degenerate the way the linear form does -- an average of costs blends
where a log-sum-exp selects -- so the two objections point in opposite
directions, and which matters more is a measurement nobody has taken.

**What the sweep cost is the thing to know before the next one.** Seven
weights in one decode: the old grammar's arc table was built once
(4,245,474 arcs over 597,975 states of `tgmed`, 28.4s), the 20,284
distinct sequences were priced against it once (1.3s), each model
priced them once, and the seven mixings took **0.5 seconds in total** --
17:31:59.68 to 17:32:00.07 for all seven rescoring passes. So a weight
is free and the decode is the whole cost, which is what makes the next
question a dispatch rather than a project.

**The oracle is unchanged at 24.24%**, identically to run 50415195526 --
20,285 hypotheses, 774 utterances holding a better candidate, the same
four counts -- which is the other half of the evidence that the two runs
decoded the same lattices. So the best of these seven choosers recovers
**0.49 points of an available 4.53**, and the list is no nearer
exhausted than it was.

**And mixing per word does what mixing sentences could not: it beats
both models, with an interior optimum.** Run 50665515456 swept the same
seven weights over the same checkpoint and the same lattices as the
sentence-level sweep above, with `--interpolate-level word`:

| lambda on the neural model | per word | errors | sub | del | ins | sentence level |
| --- | --- | --- | --- | --- | --- | --- |
| 0 -- `tglarge` alone | 28.77% | 5,793 | 4,039 | 1,409 | 345 | 28.77% |
| 0.5 | 28.05% | 5,648 | 3,932 | 1,376 | 340 | 28.62% |
| 0.7 | 28.10% | 5,659 | 3,927 | 1,385 | 347 | 28.63% |
| **0.9** | **28.01%** | **5,641** | 3,894 | 1,396 | 351 | 28.57% |
| 0.95 | 28.09% | 5,656 | 3,904 | 1,400 | 352 | 28.56% |
| 0.99 | 28.14% | 5,667 | 3,921 | 1,393 | 353 | 28.45% |
| 1 -- the neural model alone | 28.28% | 5,695 | 3,940 | 1,401 | 354 | 28.28% |
| the oracle of the same list | 24.24% | 4,882 | 3,394 | 1,215 | 273 | 24.24% |

**The shape is the finding rather than the figure.** The sentence-level
curve is monotone and its best weight is 1 -- not mixing at all. The
per-word curve **dips in the middle and rises at both ends**: 28.01% at
0.9 against 28.28% at 1 and 28.77% at 0. So a mixture beats both of its
components for the first time on this corpus, which is what a blend is
supposed to do and what a selection rule cannot: a sum of two
probabilities is at most the larger of them, so a sentence-level mixture
can never be cheaper than the cheaper model, while a product of mixed
per-word probabilities can.

**The self-check is exact, and it is what makes the attribution clean.**
At 0 and 1 the other model is not consulted, so both sweeps must agree
there -- and they do, to all four counts, 5,793 / 4,039 / 1,409 / 345
and 5,695 / 3,940 / 1,401 / 354. The oracle is identical too, 24.24%
over the same 20,285 hypotheses with the same 774 utterances holding a
better candidate. So the two sweeps share the acoustic model, the
lattices, the candidate sets and both language models, and differ in the
**mixing rule and nothing else**. That is a stronger attribution than
any decoder change in this file has had: no runner, no commit and no
checkpoint is being held still by argument, because none of them moved.
Per word beats per sentence at **every interior weight**, by 0.31 to
0.57 points.

**Three things the figure is not.**
**The optimum is flat and its location is weakly determined.** 28.01,
28.05, 28.09 and 28.10 span nine word errors across lambda 0.5 to 0.95,
so "0.9 is best" is eleven errors over 0.5. The defensible statement is
that anything in [0.5, 0.95] gives about 28.0 to 28.1% and both ends are
worse -- not that the weight is 0.9.
**It is tuned on the only test set this corpus has**, which is the
standing caveat for `lm_scale` and applies here unchanged.
**And it is 0.27 points over the best single model**, 0.76 over the
recipe's own default. Worth having, and worth keeping in proportion: the
oracle says 4.53 points sit in this list and the best chooser now takes
0.76 of them, while the oracle itself is six points worse than Kaldi's
`tri3b` GMM on the same five hours. **The language-model side is now
behaving correctly and is still the small lever.**

**A 4.34x larger conformer is about a point better once rescored, over
two runs each, and no better under `decode-faster`.** `conf/model/conformer-large.yaml`
is 8 blocks at 384 with 6 heads, 29.4M parameters against the default's
6.74M, with every other setting the recipe's. Two runs of each size on
two T4s, decoded in CI and rescored with `tglarge`:

| model | run | best epoch | valid loss | WER | sub | del | ins |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6.74M | 1, the anchor | 56 | 2.2681 | 28.77% | 4,039 | 1,409 | 345 |
| 6.74M | 2 | 56 | 2.2808 | 30.03% | 4,081 | 1,698 | 269 |
| **29.4M** | 1 | 34 | 2.2412 | **27.68%** | 4,018 | 1,168 | 389 |
| **29.4M** | 2 | 39 | 2.2562 | **28.36%** | 4,132 | 1,201 | 378 |

The means are 28.02% and 29.40%, **1.38 points** apart, and both large
runs beat both small ones. That is evidence and not proof: the worst
large run beats the best small one by only 0.41 points, and two against
two separate that cleanly by chance one time in six. The gain is
deletions, down on both runs, with substitutions level.
**`decode-faster` sees none of it.** Its unrescored readings of the same
four checkpoints are 30.6% and 31.7% for the default and 30.7% and 31.6%
for the large one, a mean of 31.15% each. So the larger model is worth
something to our lattice and the larger grammar, and nothing measurable
to a one-best search over `tgmed`. Why is not known. Our own unrescored
reading of these checkpoints would say whether it is the search or the
rescoring, and has not been taken.
The first run was misread from its curve before it was decoded. Its loss
turned over at epoch 34 and training ended 1.54 nats below validation,
which was reported as "capacity is not the binding constraint". The model
does overfit after its best epoch, and `best.pt` is still the better
model. Decode before concluding.

**And the per-word interpolation result repeats on both.** The same
sweep as above, on each large checkpoint, runs 50675751001 and
51209491992:

| lambda on the neural model | 6.74M, run 1 | 29.4M, run 1 | 29.4M, run 2 |
| --- | --- | --- | --- |
| 0 -- `tglarge` alone | 28.77% | 27.68% | 28.36% |
| **0.5** | 28.05% | **27.03%** | **27.93%** |
| 0.9 | 28.01% | 27.20% | 28.09% |
| 0.95 | 28.09% | 27.30% | 28.11% |
| 1 -- the neural model alone | 28.28% | 27.51% | 28.42% |
| oracle of the 20-best | 24.24% | 23.25% | 23.96% |

Every interior weight beats both ends on all three models. 0.5 is best or
within 0.04 of it each time, worth 0.4 to 0.7 points over `tglarge`, and
it is the untuned choice, so it is the weight to use. The best single
reading is 27.03%; the two large runs average 27.48% at that weight.
**Neither the default model nor the ledger has moved**, because of the
`decode-faster` readings above.
**Both have moved since**, on 24 December: the recipe trains
`conformer-large` at dropout 0.2 and the ledger anchors at 26.10%. What
retired the objection is the unrescored measurement two entries down --
our own search sees 1.40 points of the capacity where `decode-faster`
sees nothing -- so the flat figure belonged to the dependency being
deleted. Corrected where it sits rather than deleted, because a reader
meets this sentence first and has no reason to doubt it.

**The fourth checkpoint's sweep completes the table, and the oracle is
where the size shows.** Run 51320461129 swept the default model's second
run, the one checkpoint of the four that had only a `tglarge` reading:

| lambda | 6.74M run 1 | 6.74M run 2 | 29.4M run 1 | 29.4M run 2 |
| --- | --- | --- | --- | --- |
| 0 -- `tglarge` | 28.77% | 30.04% | 27.68% | 28.36% |
| **0.5** | 28.05% | **29.29%** | **27.03%** | **27.93%** |
| 0.9 | 28.01% | 29.40% | 27.20% | 28.09% |
| 0.95 | 28.09% | 29.52% | 27.30% | 28.11% |
| 1 -- the neural model | 28.28% | 29.73% | 27.51% | 28.42% |
| oracle of the 20-best | 24.24% | 25.22% | 23.25% | 23.96% |

At 0.5 the means are **28.67% and 27.48%, 1.19 points apart**, and 0.5 is
best or within 0.11 of best on all four. So the interpolation result
holds on every checkpoint this corpus has.
**The oracle moves with the model and `decode-faster` does not**, which
is the one new thing here. The oracle means are 24.73% and **23.61%**,
1.12 points -- so the larger model's 20-best lists genuinely hold better
candidates, while its one-best under `tgmed` is no better at all. Our
rescored gain of 1.19 to 1.38 points is therefore *in the lattice*
rather than in the chooser, and the thing that would localise it further
is our own **unrescored** reading of these four checkpoints, which does
not exist.

**And the ends of a sweep are not bit-identical to the single-model
lanes, which this file claimed they were.** The entry above says "at 0
and 1 the other model is not consulted, so both sweeps must agree
there -- and they do, to all four counts". They agreed on three
checkpoints and this one is **one word off**: 6,049 errors at lambda 0
against the 6,048 the ledger records for the same checkpoint under plain
`tglarge`, on the same AMD EPYC 7763. The cause is summation order, not
the mixing. `ArpaModel.weight` is `-(sum of base-ten logprobs) * ln(10)`
and `word_weights` multiplies each term by `ln(10)` separately, so the
sum of the parts differs from the whole by about 2e-15 -- measured, one
sequence of six on a hand-built ARPA. A 2e-15 difference flips a word
only where two hypotheses are within that of each other, which is why it
showed on the fourth checkpoint and not the first three.
The honest statement is that the ends are the single-model lanes *in
arithmetic* and agree to float rounding rather than to the bit. Nothing
is wrong with the mixing, the self-check is still worth running, and a
one-word disagreement at an end should be read as this rather than as a
defect.

**Our own search sees the capacity gain and `decode-faster` does not,
measured unrescored on both sizes.** Runs 51348725051 and 51372293598
decoded the two checkpoints with no rescoring at all -- the `none`
sentinel the dispatch gained for this -- so the graph, the search and
the posteriors are the only things in it:

| unrescored, our search | 6.74M | 29.4M | gain |
| --- | --- | --- | --- |
| WER | 30.59% | **29.19%** | **1.40** |
| sub | 4,315 | 4,277 | 38 |
| del | 1,492 | **1,206** | **286** |
| ins | 354 | 396 | -42 |

So the larger model is 1.40 points better **before any grammar helps
it**, and the gain is almost entirely deletions, which is this file's
signature for an acoustic improvement rather than a search effect. Put
beside the other three readings of the same two checkpoints:

| | 6.74M | 29.4M | gain |
| --- | --- | --- | --- |
| our search, unrescored | 30.59% | 29.19% | **1.40** |
| our search, rescored | 28.77% | 27.68% | 1.09 |
| the oracle of the 20-best | 24.24% | 23.25% | 0.99 |
| `decode-faster`, unrescored | 30.6% | 30.7% | **0.00** |

**Our unrescored search and Kaldi's read the same posteriors and
disagree completely**, 1.40 points against nothing, differing only in
the graph and the search. So the `decode-faster` tie was never evidence
that the model is no better -- only that that decoder cannot use it, and
this file's own entry on the narrowing margin says why it would be the
one to miss a better-calibrated model. **That retires the objection
recorded above against making `conformer-large` the default**, since
every reading of *our* system improves and the one flat figure belongs
to the dependency being deleted. What it does not retire is the
ledger's `kaldi_wer` gate, which would have to have its reasoning
extended rather than loosened: Kaldi's reading has stopped tracking
ours.
**That is done, and the divergence is a figure in the ledger now** --
`kaldi_tracking`, ours 4.25 points against its 0.30 over seven readings.
Two gates were extended on it, neither relaxed; see the re-anchoring
entry below.

**And raising the dropout is worth 1.83 points, where its validation
loss said it would be worse.** `conformer-large` with `dropout` and
`attention_dropout` at 0.2 rather than 0.1, 60 epochs, decoded in run
51359295744 with the same sweep:

| lambda | dropout 0.2 | 0.1 run 1 | 0.1 run 2 | speed perturbed |
| --- | --- | --- | --- | --- |
| 0 -- `tglarge` | 26.10% | 27.68% | 28.36% | 27.41% |
| 0.5 | **25.65%** | 27.03% | 27.93% | 26.84% |
| 0.9 | 25.66% | 27.20% | 28.09% | 26.83% |
| 0.95 | 25.72% | 27.30% | 28.11% | **26.81%** |
| 1 -- the neural model | 25.84% | 27.51% | 28.42% | 26.95% |
| the oracle | **22.11%** | 23.25% | 23.96% | 23.43% |
| best validation loss | 2.2835 | 2.2412 | 2.2562 | **2.2359** |
| at epoch | 50 | 34 | 39 | 20 of 30 |

At each configuration's best weight, dropout 0.2 beats the two 0.1 runs'
mean of 27.48% by **1.83 points** and the better of them by 1.38 --
both outside the 1.26-point training spread. Every column improves:
3,765 substitutions against 3,936 and 1,034 deletions against 1,124. The
oracle improves with it, 22.11% from **fewer** candidates, 19,259
against 20,144 and 19,754. **25.65% is the best figure this project has
recorded on this corpus**, 3.12 points below the ledger anchor. One run,
so the magnitude wants a repeat; the direction is well clear of the
noise.

**The repeat is in and the magnitude is 1.51 rather than 1.83, which is
what one run against a mean was always liable to be.** Run 51500826148
decoded a second dropout 0.2 training, and run 51501190346 a dropout 0.3
one, both `conformer-large` at 60 epochs pinned to `5008af0` and both
swept identically -- so the five configurations differ in the training
run and in nothing else:

| lambda | 0.1 run 1 | 0.1 run 2 | 0.2 run 1 | 0.2 run 2 | 0.3 |
| --- | --- | --- | --- | --- | --- |
| 0 -- `tglarge` | 27.68% | 28.36% | 26.10% | 27.07% | 27.60% |
| **0.5** | 27.03% | 27.93% | **25.65%** | **26.28%** | **27.11%** |
| 0.9 | 27.20% | 28.09% | 25.66% | 26.35% | 27.19% |
| 0.95 | 27.30% | 28.11% | 25.72% | 26.43% | 27.27% |
| 1 -- the neural model | 27.51% | 28.42% | 25.84% | 26.59% | 27.38% |
| the oracle | 23.25% | 23.96% | 22.11% | 22.79% | 23.19% |
| hypotheses priced | 20,144 | 19,754 | 19,259 | 19,412 | 19,857 |
| best validation loss | 2.2412 | 2.2562 | 2.2835 | 2.2481 | 2.2584 |
| at epoch | 34 | 39 | 50 | 46 | 43 |

**So the dropout curve has an interior optimum, which is what the
campaign was for.** The means at the 0.5 weight are **27.48% at 0.1,
25.97% at 0.2 and 27.11% at 0.3**: raising it past 0.2 gives the gain
back and lands inside the 0.1 range rather than below it.
**What each comparison can carry is not the same, and the spread is why.**
Within-configuration spread is measured twice now -- 0.90 points between
the two 0.1 runs and **0.63** between the two 0.2 runs -- against the
1.26 points the default conformer gave. So 0.3 against 0.1 is 0.37
points and is **nothing**; 0.3 against 0.2's mean is 1.14 and is *inside*
1.26; and the statement that survives is that **0.3 is worse than both
0.2 runs**, by 0.83 to 1.46 points, with no case for going further.
**The two-against-two comparison is the one that carries.** Both 0.2
runs beat both 0.1 runs, the worst 0.2 run bettering the best 0.1 run by
**0.75 points** -- the same shape as the capacity result, and the thing
one run could not say. 25.65% is still the best single reading on this
corpus and **25.97% is the best configuration mean**.

**A third dropout-0.2 run has landed and it takes the clean half of that
claim away: the ranges overlap now and what stands is a difference of
means.** Run 51687071909 decoded a third 60-epoch training of the same
configuration -- the figures are in the entry below, with the training
spread it widened -- and at the shared best weight it reads **27.35%**
against 0.1's 27.03% and 27.93%. So:

| at the 0.5 weight | 0.1 | 0.2 | 0.3 |
| --- | --- | --- | --- |
| runs | 27.03, 27.93 | 25.65, 26.28, **27.35** | 27.11 |
| mean | 27.48% | **26.43%** | 27.11% |
| against 0.2's mean | 1.05 | -- | 0.68 |

**"Both 0.2 runs beat both 0.1 runs" is gone** -- 27.35 is worse than
27.03 -- and so is "0.3 is worse than both 0.2 runs", since 27.11 betters
the third by 0.24. The interior optimum survives and nothing else of the
shape does: 0.2 is the best mean of the three configurations, by 1.05
points over 0.1 and 0.68 over 0.3, against a spread now measured at
**1.64**. Both gaps are inside it, so this is a direction rather than a
measurement, and the recipe trains 0.2 because it is the best mean rather
than because it is cleanly separated. The three-against-two counting is
the strongest form left, and it is weaker than the two-against-two
counting it replaces -- which is what a third observation is for.

**A fourth 0.2 run and a second 0.3 run finish the job: the interior
optimum is not there, and the dropout campaign's conclusion is
retracted.** Runs 51705394868 and 51710808699 decoded a fourth 60-epoch
training at 0.2 and a second at 0.3, identically to the four before
them:

| `tglarge` | 0.1 | 0.2 | 0.3 |
| --- | --- | --- | --- |
| readings | 27.68, 28.36 | 26.10, 27.07, 27.74, **28.32** | 27.60, **26.94** |
| mean | 28.02% | 27.31% | **27.27%** |
| range | 0.68 | **2.22** | 0.66 |
| at the 0.5 weight | 27.48% | 26.74% | **26.70%** |
| the oracle | 23.25, 23.96 | 22.11, 22.79, 23.56, 24.02 | 23.19, 22.47 |
| `decode-faster` | 30.7, 31.6 | 30.7, 30.7, 31.1, **32.7** | 31.5, 31.5 |

**0.3 is ahead of 0.2 by 0.04 points on the means, and 0.2's range
contains both of the others entirely.** So the shape the campaign was
built to find -- a maximum at 0.2 with both ends worse -- survives as
nothing more than 0.2 holding the best *single* reading, 26.10%. The
honest table is three configurations whose means span 0.75 points
against a training spread of **2.22**, which is to say they are not
separable on this corpus at all.
**The recipe keeps 0.2 and the reason is now narrow**: it holds the best
single reading and its mean is within 0.04 points of 0.3's, so moving the
default would re-anchor the ledger on a coin toss. What is no longer
claimed is that the dropout was *tuned*.
**It is the two-against-two lesson for the third time in three days, and
each time the correction went the same way.** 1.83 points became 1.51 on
a repeat, 1.51 became 1.05 on a third run, and 1.05 became 0.04 against
0.3 on a fourth -- every revision shrinking, because the first comparison
of any pair of configurations here is a comparison of two draws from a
2.22-point distribution and the extreme draws are what get reported. The
rule this yields is worth more than the dropout result it dissolved:
**on this corpus, two runs a side cannot measure anything smaller than
about two points**, and that covers almost every acoustic comparison in
this file.
**The spread itself has doubled twice while being measured** -- 0.97 over
two runs, 1.64 over three, 2.22 over four -- which is what a lower bound
on a range does as observations accumulate. The 6.74M model's 1.26 points
is two runs and should be read as the same kind of floor.
**The four 0.2 readings fall in the order they were run**, 26.10, 27.07,
27.74, 28.32, and four points in a line is not something four points can
distinguish from noise. **The data is not what drifted**: all five
trainings read **1,909,193 training frames and 730,948 validation
frames** over 85 batches an epoch and 5,100 steps, to the digit, so the
openslr mirror fallback that landed between runs 2 and 3 changed nothing
about the corpus. That was worth measuring rather than inferring from the
mirrors being byte-identical.
**And the loss is now useless at this scale in a way worth stating
once.** All six large-conformer runs' best validation losses sit between
2.248 and 2.284 -- 0.036 nats -- while their WERs span 2.22 points, and
0.3 run 2's loss lands *inside* the 0.2 cluster. Within the four 0.2 runs
the second-best loss belongs to the worst WER. So the curve orders
neither configurations nor runs of one configuration here; it chooses
`best.pt` within a run and nothing else.
**And 0.3's error shape is a failure mode new to this file.** At its
best weight it has the most substitutions of any large run, 4,054
against 0.2 run 2's 3,884, while its deletions are slightly *lower*, 959
against 978. So it is not deleting more -- it is discriminating less,
which is over-regularisation and is neither the blank-dominance every
earlier gain here corrected nor the over-emission perturbation produces.
`decode-faster` reads 31.5% against 30.7% on the 0.2 repeat, so it sees
the ordering and, as ever, none of the margin.

**It is the validation-loss trap for the seventh time and the sharpest
yet, because the two levers are ranked in exactly the reverse order by
loss and by WER.** Speed perturbation has the best loss of any
`conformer-large` run, 2.2359, and dropout 0.2 the worst, 2.2835 -- and
dropout 0.2 is 1.16 points better in WER. This file already records that
a regulariser's validation loss is not a preview of its WER here; what
is new is that the loss ordering is *inverted* across two regularisers
rather than merely uninformative.
**And the five-run table takes that further than a regulariser
comparison can: the loss is uninformative *within one configuration*.**
The two dropout 0.2 runs are the same code, the same settings and the
same commit, and the one with the **better** loss has the **worse** WER
-- 2.2481 against 2.2835 and 26.28% against 25.65%, 0.63 points. Across
all five runs the best loss belongs to 0.1 run 1, which is 1.38 points
off the best WER, and 0.3's loss sits *between* the two 0.2 runs while
its WER is worse than both. So on this corpus a validation loss does not
order two trainings of one configuration, let alone two configurations,
and the only thing it has reliably been good for is choosing `best.pt`
within a run.

**And the recipe trains `conformer-large` at dropout 0.2 now: the ledger
anchors at 26.10%, 2.67 points better, and two gates had to be extended
rather than loosened to let it.** `egs/mini_librispeech/asr/run.sh`
declares `model=conformer-large` and `conf/model/conformer-large.yaml`
carries 0.2 in both dropouts, which is the order this file prescribes --
measure, re-anchor, then change the default -- taken in that order and
in one commit.

| | the anchor until now | the anchor | gain |
| --- | --- | --- | --- |
| WER | 28.77% | **26.10%** | **2.67** |
| errors of 20,138 | 5,793 | **5,257** | 536 |
| substitutions | 4,039 | **3,847** | 192 |
| deletions | 1,409 | **1,041** | 368 |
| insertions | 345 | 369 | -24 |
| `decode-faster` | 30.6% | 30.7% | **-0.10** |
| parameters | 6.74M | 29.4M | 4.34x |
| best validation loss | 2.268073 | **2.28353** | **-0.015** |

**Both error columns improve, which only the conformer itself has done
before**, and the deletions carry two thirds of it -- the signature every
acoustic gain on this corpus has had.

**26.10% and not 25.65%, and the difference is which figure the recipe
produces.** The best reading of this checkpoint is 25.65% at a word-level
interpolation weight of 0.5, and `interpolate` is **off** by default, so
anchoring on it would gate a configuration nobody gets from `./run.sh`.
The ledger takes the lambda-0 column -- `tglarge` rescoring alone -- which
is what the recipe's own defaults decode with. The same restraint the
`lm` coupling exists for, arriving one knob along.

**The anchor takes two levers at once and is a measurement of neither.**
Capacity is worth 1.09 points rescored and 1.40 unrescored, over two runs
of each size; the dropout is worth 1.51 on the configuration means. Those
roughly add to the 2.67 and nothing here separates what goes missing, so
the honest statement is that the pair is 2.67 and each half keeps its own
reading.
**Run 2 is the other reading and it gives this configuration its own
training spread: 0.97 points.** 27.07% against 26.10%, 194 word errors,
from a **better** validation loss -- 2.248118 at epoch 46 against 2.28353
at 50. Both runs decoded on Intel runners, so neither the decode nor the
cross-vendor residual is in that figure. It replaces the 6.74M model's
1.26 points as this configuration's noise floor and does **not** replace
it as the figure to read the rest of this file against: almost every
comparison here was taken on the smaller model.

**`decode-faster` has stopped tracking us, and it is a recorded figure
now rather than an observation.** `kaldi_tracking` holds every reading in
the ledger carrying both decoders' figures on a conformer checkpoint --
seven of them, five checkpoints -- and the spans are the point: **ours
moves 4.25 points and its 0.30**, a quarter of the 6.74M spread and a
third of this one's. Through the `rnnp` era the two moved together at
every step, 46.56/48.8, 47.21/49.1, 47.52/49.7; the unrescored
measurement above says what changed, 1.40 points of capacity to us and
0.00 to it.
**So two gates rested on a tracking that no longer happens, and both were
extended rather than relaxed.**
`test_the_python_decoder_won_on_every_comparable_run` **forbade** a
rescored reading from carrying a Kaldi figure at all, which made the
anchor the one exception -- it carries one with a `kaldi_note` saying why
-- and left `other_runs` unable to record a figure that had been
measured. That is backwards: recording a measurement is never the error
and reading it as a comparison is. A rescored reading may now carry it
given its own note, and what is asserted of it is the **necessary**
condition alone, ours below Kaldi's; the deletion comparison, which is
the half that read a property of the model as a property of the search,
is still asserted wherever our reading is unrescored.
And the Kaldi half of
`test_every_superseded_reading_is_worse_than_the_anchor` required every
superseded Kaldi figure to be **at or above** the anchor's. Three of them
are now 30.6% against 30.7% -- better, on models 2.67 points worse by
every reading of ours -- so the bound is `kaldi_tracking.kaldi_points`
and nothing looser, the same shape as `superseded_tolerance` taking the
measured spread.
**The two halves interlock, which is what keeps the second from being a
hole.** The band must be *smaller* than the training spread, asserted
directly, because a bound wider than the noise would admit a real
regression in the one figure that cannot be ours; and deleting the block
fails **two** tests rather than one, since the bound falls back to nought
and the superseded check then rejects the very readings the block exists
to admit. Eleven mutations were tried and all eleven fail: a typed
figure on either side, a reading the ledger does not record, a span that
is not the arithmetic of its readings, a band at 1.50 points, the block
removed, a superseded Kaldi reading better by points, a rescored figure
with no note, and a rescored reading losing to `decode-faster`.

**The dropout is the fifth setting the anchor's coupling test reads, and
it was already in the state the fourth was found in.** The measurement
reached its run as `model.kwargs.dropout=0.2` on the dispatch, so the
recipe trained 0.1 while every figure on record was of 0.2 -- exactly
`warmup_steps`, where the anchor had 500 and the recipe declared 0. The
ledger records both dropouts and the test reads them out of
`conf/model/<model>.yaml`, which is the only file that decides what
`./run.sh` trains.

**Two tests had to change with the default rather than be satisfied, and
one of them was vacuous for a reason worth keeping.**
`tests/recipes/test_conformer_sizes.py` asserted that the two conformer
configurations differ in **capacity and nothing else**, which was the
whole point while the large one was an experiment against a control. It
is the default now and carries a different dropout, so the allowed set is
capacity plus the regulariser, each with its own reading -- and the
consequence is stated where the file can be read: a fresh comparison of
those two files is **no longer a capacity comparison**, so the capacity
readings stand where they were taken. What the test still prevents is a
*fifth* key drifting -- the frame rate, the kernel, the normalisation,
the context -- which is what would make a reading about something nobody
chose.
And the nightly's capture-fallback coupling matched
`--model \$\{MODEL:-(\w+)\}`, which **does not match a hyphen**: on the
first model whose name holds one it found neither mini-librispeech
branch and the coupling below it went vacuous for that recipe. It failed
loudly all the same, because that test counts what its pattern found --
`assert len(found) == 4` -- which is the paired half this file keeps
prescribing for a detector, working as intended on the first name it had
not anticipated.

**And the third reading of that configuration was dispatched to tighten
the gate and widened the spread instead, which is the measurement rather
than a failed run.** Run 51687071909 decoded a third 60-epoch training of
`conformer-large` at dropout 0.2, and the rule it was dispatched under
was written down before the number arrived: tighten `max_wer` only if the
reading lands inside the 26.10 to 27.07 the first two gave, because a
spread is a maximum minus a minimum and a third observation can only
widen it or leave it alone. It landed outside.

| | run 1 | run 2 | **run 3** |
| --- | --- | --- | --- |
| WER, `tglarge` | **26.10%** | 27.07% | 27.74% |
| errors of 20,138 | 5,257 | 5,451 | 5,586 |
| sub / del / ins | 3,847/1,041/369 | 4,017/1,009/425 | 3,992/1,157/437 |
| at the 0.5 weight | 25.65% | 26.28% | 27.35% |
| the oracle of the 20-best | 22.11% | 22.79% | 23.56% |
| `decode-faster` | 30.7% | 30.7% | 31.1% |
| best validation loss | 2.28353 | **2.248118** | 2.259448 |
| at epoch | 50 | 46 | **38** |
| runner | Intel 8370C | Intel 6975P-C | **AMD 9V74** |

**So the spread is 1.64 points, 329 word errors, and `max_wer` stays at
29.05.** The allowance is 2.95 over 1.64, which is no longer the
comfortable multiple it was over 0.97 -- and the finding is that **0.97
was an unlucky pair rather than a noise floor**: the two Intel readings
happened to be the closest two of three, and a gate sized to them would
have been sized to luck. That is worth more than the 0.95 points of
tightening it did not buy, and it is the second time on this corpus that
a figure taken from two runs has been revised by a third.
**The deletion column is where it moves, in the wrong direction**: 1,157
against 1,041 and 1,009, with substitutions level across all three. So
the worst of the three is the most blank-dominant, which is this file's
standing signature read backwards.
**It is the first reading of this configuration taken from the recipe's
own defaults**, which is what makes it a check as well as a reading. Runs
1 and 2 were pinned to `5008af0` with `model.kwargs.dropout=0.2` as a
Hydra override; this one is pinned to `d1f0a46` and took the dropout from
`conf/model/conformer-large.yaml`, the kernel logging
`--model conformer-large --hydra_opts trainer.max_epochs=60` and
29,417,435 parameters. So the re-anchoring commit reproduces the
configuration it anchored on, end to end, which the coupling test can
only assert one file at a time.
**And it is the first decoded on AMD**, so the cross-vendor residual is
now inside this configuration's spread. It is about one word of 20,138
and the gap is 329, so it explains none of it -- but a fourth reading
should be read knowing that the three differ in the runner as well as in
the training.
**The loss ordering is the exact reverse of the WER ordering, which is
the eighth time.** 2.248118, 2.259448 and 2.28353 order the runs 2, 3, 1;
their WERs order them 1, 2, 3. Within one configuration, one commit and
one set of overrides, the curve is not merely uninformative about which
training is better -- on these three it is anti-correlated, and the only
thing it has reliably been good for remains choosing `best.pt` inside a
run.
**`decode-faster` orders the three correctly and at a quarter of the
scale**, 30.7%, 30.7% and 31.1% against our 26.10%, 27.07% and 27.74%, so
`kaldi_tracking.kaldi_points` is 0.50 now rather than 0.30. That is the
first evidence that the divergence recorded there is one of *scale*
rather than of direction: within a configuration the two decoders agree
on which run is worst and disagree by 0.40 points against 1.64 on how
much.

**And the fourth reading retracted that block's claim outright, which is
the gate catching its own premise.** Run 51705394868 read **32.7%** on
`decode-faster` against 30.7%, 30.7% and 31.1% for the other three runs
of one configuration -- so its span over the conformer readings is
**2.10 points**, not the 0.30 the block recorded, and
`test_kaldis_reading_has_stopped_tracking_ours` failed with its own
message: *a divergence inside the training spread means the two still
track and this block should not be licencing a band at all*. The
flatness was an artefact of comparing configurations that differ by less
than their own noise, now measured at 2.22 points.
**Two spans over that set were the wrong instrument anyway**, and the
confound is the one this file complains about elsewhere: three of the
readings are unrescored on our side and all are unrescored on Kaldi's,
so the margin jumps from 0.55 points to 3.4 when rescoring becomes the
default and the span measures *that* rather than any property of a
search.
**What survives is the like-for-like pair, and it is now in the ledger
rather than only here.** Runs 51348725051 and 51372293598 decoded the two
checkpoints unrescored on both sides, holding the grammar still: our
search gains **1.40 points** for the capacity step where `decode-faster`
gains **0.10 in the wrong direction**. One checkpoint pair measured
properly is worth more than eight readings measured across a confound,
and `kaldi_tracking.unrescored` is what the two extended gates rest on
now. The test is `test_the_band_the_kaldi_gates_rest_on_is_measured` and
it asserts that pair instead of the spans; four further mutations fail
it, fifteen in all.
**The band itself is unchanged in size and changed in meaning**: it is a
*noise* band rather than a divergence band -- that decoder's readings of
one configuration span about as much as ours do -- and it is still
measured, still smaller than the training spread, and still the only
thing admitting the three superseded readings at 30.6% against this
anchor's 30.7%. **The gate extensions stand**: recording a measurement
is never the error and hiding it was, which never depended on the
flatness.

**And the decision the four readings forced is taken: the ledger
anchors on a best case, deliberately.** `measured_wer` stays at 26.10%,
the best of four readings whose spread is 2.22 points, rather than
moving to a mean or widening to the three-point cap -- the three
answers that were open. **What makes it coherent is that the allowance
is wider than the spread**: `max_wer` sits **2.95** points above the
anchor against a spread of **2.22**, so a reading anywhere within the
measured spread of the best one passes, the worst of the four doing so
by 0.73.
**The arithmetic the decision rests on is asserted in three parts, and
only one of them existed.** The allowance must cover the whole recorded
spread and every recorded reading must be inside the gate, both of
which were already checked; what nothing stated is that the anchor
really is the best reading, which is the whole content of "best case".
`test_the_anchor_is_the_best_reading_on_record` states it, and a
**coherent** re-anchoring onto the middling reading -- its WER, errors,
breakdown, run, date, runner and checkpoint all moved together, with
`max_wer` following as this ledger's convention has it -- is seen by
**that test and none of the other 45**. The incoherent version, moving
the figures without their provenance, is caught by two more, which is
worth knowing: a mutation that is easy to write can make a new gate
look redundant.
**The risk it accepts, stated rather than hedged**: a fifth reading
*below* the observed range fails, and the spread has doubled twice
while being measured, so that is a live case. When it comes the answer
is a wider spread honestly recorded -- which widens what the gate must
cover and may exhaust the three-point cap -- and **not** a `max_wer`
raised to admit the run.
**The case against a mean is what settled it.** A mean of four readings
is a figure **no run produces**, so `measured_errors`, the breakdown
and `checkpoint` would describe a run that is not the anchor, or would
have to be dropped, and a change would be judged against an average
rather than against something a dispatch can reproduce. Anchoring on
the best reading keeps the whole entry the record of one dispatch,
which is what every other field in it already assumes.
**And one line of arithmetic in the ledger was wrong and is corrected
where it sat.** The fourth reading's note said a fifth run "at the
bottom of that range fails" -- 28.32% *is* the bottom of the range and
it passes by 0.73. What fails is a reading below the range, which is a
different claim and the one the decision actually accepts.
**Four stale claims in the ledger's own `_comment` went with it**, all
of them things #263 retracted in CLAUDE.md and in `spread` while
leaving the ledger describing the campaign as it stood: "both 0.2 runs
beating both 0.1 runs", "dropout 0.2 is the top of the curve", Kaldi's
span as **0.30** over seven readings, and both readings of this
configuration being Intel. That is this file's own stale-prose rule
arriving one file along -- **a reader meets the stale sentence first
and has no reason to doubt it** -- and it is why the new gate is worth
having at all: the best case is claimed in prose, and prose is what
goes stale.

**And the fifth dropout-0.2 reading is in: the spread holds at 2.22 for
the first time, and the drift four points in a line suggested is
refuted.** Run 51810062403 decoded a fifth 60-epoch training of the same
configuration, pinned to `747aa5c`, dispatched to test the anchor
accepted above:

| | run 1 | run 2 | run 3 | run 4 | **run 5** |
| --- | --- | --- | --- | --- | --- |
| WER, `tglarge` | **26.10%** | 27.07% | 27.74% | 28.32% | **27.11%** |
| errors of 20,138 | 5,257 | 5,451 | 5,586 | 5,704 | 5,459 |
| sub | 3,847 | 4,017 | 3,992 | 4,170 | 4,061 |
| del | 1,041 | 1,009 | 1,157 | 1,111 | **939** |
| ins | 369 | 425 | 437 | 423 | **459** |
| the oracle | 22.11% | 22.79% | 23.56% | 24.02% | 23.02% |
| `decode-faster` | 30.7% | 30.7% | 31.1% | **32.7%** | 31.0% |
| best valid loss | 2.28353 | 2.248118 | 2.259448 | 2.251312 | **2.234945** |
| at epoch | 50 | 46 | 38 | 43 | 43 |
| runner | Intel 8370C | Intel 6975P-C | AMD 9V74 | Intel 6975P-C | AMD 7763 |

**27.11% lands between the second and the third readings, so the spread
stays at 2.22 points and `max_wer` is cleared by 1.94.** That is the
first of four additions not to widen it -- 0.97, 1.64, 2.22, 2.22 -- and
it is worth exactly what it is: a spread can only widen or hold, so
holding once is what *not* growing looks like and is one observation,
not a trend.
**What it does settle is the ordering, which is why it was worth
dispatching.** The first four readings fell in the order they were run,
and this file recorded that four points in a line cannot be told from
noise by four points. The fifth lands back near the second, so the
monotone appearance **was** noise -- settled by a run rather than by an
argument, which is the only way this corpus has ever settled anything.
The corpus was already exonerated by measurement: all five trainings
read 1,909,193 training frames and 730,948 validation frames over 85
batches an epoch and 5,100 steps, to the digit.
**And it makes the dropout dead heat exact.** 0.2's mean over five
readings is **27.27%** and 0.3's over two is **27.27%** -- equal to the
second decimal. The retraction in #263 said the two were not separable;
five readings against two say they are measuring the same thing.
**The error shape is the only column that moves, and it moves the way a
gain does.** 939 deletions is the fewest of the five and 459 insertions
the most, so this is the least blank-dominant run of the configuration
-- the signature every acoustic improvement on this corpus has had,
arriving here inside one configuration's noise rather than from any
change. A shape that appears without a cause is a useful reminder of how
little the shape alone carries.
**The loss is now wrong for the ninth time, and more sharply.** 2.234945
is the **best** validation loss of the five and its WER is the third of
five; all five losses sit inside 0.049 nats while the WERs span 2.22
points. The curve chooses `best.pt` within a run and orders nothing
else.
**`decode-faster` reads 31.0%, interior to its own range**, so
`kaldi_tracking`'s two spans are unchanged at 4.25 and 2.10 points and
the band still sits inside the training spread -- by 0.12, which is the
thinnest it has been and the thing to watch next, since
`test_the_band_the_kaldi_gates_rest_on_is_measured` requires it.

**Five trainings voting on each word score 23.47%, and averaging their
output probabilities scores 48.43%.** Both combine the five dropout 0.2
readings above, and which quantity is combined is the whole difference:

| five dropout 0.2 models | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| the best of them, the ledger's anchor | 26.10% | 3,847 | 1,041 | 369 |
| their mean | 27.27% | -- | -- | -- |
| probabilities averaged per frame | **48.43%** | 3,205 | **6,514** | 34 |
| **transcripts voted on per word** | **23.47%** | 3,223 | 1,210 | 293 |

**Averaging fails because CTC models do not agree on frames.** On 25
utterances of `dev_clean_2`, two of these models emitting the same token
put it on a different frame **37%** of the time, nearly always one frame
apart. Each spike is then averaged against the others' blanks, blank wins
the frame, and the averaged posteriors hold 979 tokens where each model
emits about 1,150. `decode-faster` read the same average at 51.8%, so it
was not our search. Run 51830563433 is the reading and `9d682d1` the code,
which is removed rather than left as a flag that costs twenty points.
**Voting is `BenNevis/run/vote_transcripts.py`**, ROVER with one vote a
system and no confidences, over `hyp.wrd.trn` files that already exist --
so it costs seconds and no decoding.
**The figure to quote is 23.6% rather than 23.47%.** Alignment is
sequential and a tie goes to the earliest system, so the order matters:
all 120 orders give 23.47 to 23.80%, mean **23.64%**, and the order the
models were trained in happens to be the best of them. Every order beats
the best member, by at least 2.30 points. It was also the second rule
tried, on the only test set there is.
**More systems keep helping, by less each time**, over every subset in
training order: a mean of 26.94% for two, 24.70% for three, 23.98% for
four. Two is barely a vote, a tie going to the first.
**It is not a ledger entry and does not move the anchor.** It is five
trainings and five decodes, where the ledger gates what one `./run.sh`
produces, and the readings it is built from are already recorded there.

**Averaging the weights of one training's ten best epochs is worth 2.08
points, the largest gain on this corpus since the conformer.** The sixth
dropout 0.2 training kept its ten epochs with the lowest validation loss,
and the same decode read the best one and the two means:

| run 6 | WER | sub | del | ins | at the 0.5 weight | oracle | `decode-faster` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| best epoch, 38 | 27.91% | 4,073 | 1,117 | 431 | 27.10% | 23.19% | 30.7% |
| mean of 5 epochs | 26.15% | 3,840 | 1,048 | 378 | 25.46% | 21.77% | 29.5% |
| **mean of 10 epochs** | **25.83%** | 3,826 | 981 | 394 | **25.12%** | 21.48% | **29.5%** |

**The training spread does not apply to this gap**, which is why one
training can show it: all three rows are one training, so the 2.22 points
between trainings is held still. Resampling the 26 readers puts the gain
of the ten-epoch mean at 1.42 to 2.75 points, and 22 of them improve. The
ten-epoch mean was named the main result before any of it was decoded.
What one training cannot show is that the *next* one gains as much, and
the next one gained half: see the seventh training below.
**`decode-faster` gains 1.2 points as well**, so it is the model rather
than our search. The model is the same size and costs the same to decode.
**This does not contradict the averaged posteriors above.** Epochs of one
training share an alignment; separate trainings do not, and neither their
posteriors nor their weights can be averaged.
**`--average 10` does it in the recipe, and it is the default.** Stage 5
keeps ten epochs and writes `avg10.pt`, and stage 6 predicts with it. Runs 51843213187,
51857016386 and 51850214040, in the table's order.

**The best epoch is an ordinary sixth reading: the spread holds at 2.22
points**, `max_wer` is cleared by 1.14 and the mean of the six is 27.38%.
Its validation loss, 2.222347, is the lowest of the six and its WER the
second worst.
**As a sixth voter it takes the vote from 23.64% to 23.47%**, and its
ten-epoch mean in its place to **23.22%**; both are means over 60 sampled
orders. Voting over transcripts at the 0.5 weight instead, which run 5
lacks, five systems give 23.06% and 22.83%.

**Averaging repeats on a seventh training at half the size, and speed
perturbation pays once the weights are averaged.** Two trainings of each
kind, `conformer-large` at dropout 0.2, best epoch against the mean of the
ten best:

| training | best epoch | mean of 10 | gain | 95% interval | mean of 10, 0.5 weight |
| --- | --- | --- | --- | --- | --- |
| run 6 | 27.91% | 25.83% | 2.09 | 1.44 to 2.74 | 25.12% |
| run 7 | 27.08% | 26.08% | 1.00 | 0.59 to 1.38 | 25.41% |
| perturbed, run 1 | 30.31% | **24.39%** | 5.91 | 4.96 to 7.03 | **23.84%** |
| perturbed, run 2 | 28.61% | 25.29% | 3.32 | 2.68 to 4.06 | 24.87% |

The intervals resample the 26 readers of `dev_clean_2`. They cover the
choice of test speakers and not the choice of training.
**So averaging is worth 1 to 2 points on the recipe's own training**, 1.54
pooled over the two, and every one of the four gains is clear of zero.
**With averaging, perturbation is 1.11 points better on the means**, 24.84%
against 25.95%, and both perturbed averages beat both unperturbed ones. That
is two trainings a side: the averages of the two perturbed runs differ by
0.90 points themselves, and two against two separate this cleanly by chance
one time in six. Over readers the interval is 0.22 to 1.85.
**Without averaging it is 1.96 points worse**, 29.46% against 27.50%, which
is why it was given up on. Judging it by its best epoch was the mistake: a
perturbed run's epochs are individually worse and average to something
better, so **compare augmentations on averaged weights**.
**The cost is 1.5 times the updates**, 30 epochs of three-fold data against
60 of one-fold.
**24.39% is the best single-model WER on record under the recipe's own
decoding, and 23.84% with the neural model at 0.5.** Decodes, best epoch then mean:
51872853587 and 51877786557 for run 7, 51862390384 and 51867224472 for the
first perturbed run, 51884503461 and 51889925742 for the second.
**Run 7's best epoch is an ordinary seventh reading.** The spread holds at
2.22 points and the mean of the seven is 27.33%. Its `decode-faster` figure,
30.5%, is that decoder's lowest on a best epoch, which takes
`kaldi_tracking.kaldi_points` to **2.20** -- 0.02 under the spread it is
required to stay below.

**Four trainings of each kind confirm both: averaging always helps, and
perturbation is worth 1.37 points once the weights are averaged.** Four
more trainings joined the four above:

| training | best epoch | mean of 10 | gain | 95% interval | mean of 10, 0.5 weight |
| --- | --- | --- | --- | --- | --- |
| run 8 | 27.58% | 26.96% | 0.63 | 0.11 to 1.36 | 26.09% |
| run 9 | 26.87% | 25.99% | 0.88 | 0.37 to 1.48 | 25.44% |
| perturbed, run 3 | 28.49% | 24.98% | 3.51 | 2.63 to 4.38 | 24.60% |
| perturbed, run 4 | 28.75% | 24.70% | 4.05 | 3.45 to 4.65 | 24.14% |

| means over four | best epoch | mean of 10 | mean of 10, 0.5 weight | `decode-faster`, mean of 10 |
| --- | --- | --- | --- | --- |
| unperturbed, runs 6 to 9 | 27.36% | 26.21% | 25.52% | 30.2% |
| perturbed | 29.04% | **24.84%** | **24.36%** | **28.3%** |

**Every perturbed average beats every unperturbed one**, which four against
four does by chance one time in seventy. Over readers the gain is 0.67 to
2.00 points, with 22 of 26 improving, and `decode-faster` sees it too.
Averaging is worth 1.15 points unperturbed and 4.20 perturbed. On best
epochs perturbation still loses, by 1.68.
**Runs 8 and 9 are ordinary eighth and ninth readings of the best epoch.**
The spread holds at 2.22 points and the mean of the nine is 27.31%.
Decodes, best epoch then mean: 52060093130 and 52064515197 for run 8,
52070581881 and 52075931772 for run 9, 52050361051 and 52054704722 for the
third perturbed run, 52081277153 and 52087696235 for the fourth.

**Averaged models voting on each word score 21.81% with seven voters, and
three more take it only to 21.55%.** Each figure is a mean over orders, up to 60 of them, because
the order the systems are aligned in moves a vote:

| voters | `tglarge` | range | 0.5 weight |
| --- | --- | --- | --- |
| three perturbed | 23.10% | 22.95 to 23.19 | 22.70% |
| four perturbed | 22.65% | 22.51 to 22.77 | 22.25% |
| three unperturbed, runs 6 to 8 | 24.13% | 24.04 to 24.24 | 23.41% |
| four unperturbed | 23.66% | 23.53 to 23.86 | 23.07% |
| **six, three of each** | **22.17%** | 21.99 to 22.39 | **21.68%** |
| seven, with perturbed run 4 | **21.81%** | 21.65 to 21.97 | **21.40%** |
| eight, with run 9 | 21.83% | 21.60 to 22.03 | 21.35% |
| nine, with perturbed run 5 | 21.61% | 21.50 to 21.74 | 21.19% |
| **ten, with perturbed run 6** | **21.55%** | 21.42 to 21.72 | **21.10%** |
| five perturbed | 22.13% | 22.01 to 22.26 | 21.71% |
| six perturbed | 22.02% | 21.91 to 22.14 | 21.61% |

**The six-model vote was named the main figure before any of it was
scored**; the larger ones were planned as additions to it. It is 2.22
points better than the best single model and beats the six best-epoch
systems' 23.22%.
**Mixing the two kinds helps more than adding one more of a kind**: six
systems beat four perturbed ones by 0.48 although three of the six are the
weaker kind.
**This entry first said the vote stops improving at seven, and that was one
flat step read as a limit.** The ninth voter was worth about 0.2 points and
the tenth 0.06, which is inside the range the order alone moves a vote. So
another training of the same kind is no longer worth its decode.
None of this is a ledger entry, which gates what one `./run.sh` produces.

**So the recipe perturbs and averages by default now, and the ledger
anchors at 24.39%.** `run.sh` declares `speed_perturb=true` and
`average=10`, and `max_epochs` is 30 rather than 60 because an epoch is
three times as long. The anchor is the best of the four averaged perturbed
readings, 1.71 points under the old 26.10%, and `max_wer` keeps its 2.95
points of allowance at **27.34**.
**The three settings change together or not at all.** Perturbation without
averaging is worse than what it replaced, and unperturbed data wants 60
epochs. `test_ledger.py` reads all three out of the recipe and compares
them with the anchor's.
**`spread` is 0.90 points over four readings.** The nine best-epoch
readings are in `superseded_runs`, since a spread over both kinds would
measure the change rather than the training. The old spread more than
doubled between its second reading and its fourth, so the gate was not
tightened.
**`kaldi_tracking` and its band are gone, which makes a gate stricter.**
They let a superseded reading beat the anchor's on `decode-faster`, because
that decoder read the previous model no better than the ones before it. It
reads this anchor at 27.6% against 30.5% or more for every superseded
reading, so no tolerance is needed.
**The nightly carries `avg<N>.pt` between its jobs as well as `best.pt`**,
and its `average` input reaches both. A `checkpoint_url` dispatch decodes
the file it is given, so it passes `--average 0`. The `decode` job also
passes `--speed_perturb false`: it trains nothing, and the feature gate
compares every data set with Kaldi's extractor, which cannot read
`utt2speed`.

**Two trainings from the recipe's own defaults land inside the range of the
four it was tuned on.** Runs 5 and 6 of the perturbed configuration took
every setting from `run.sh`:

| training | best epoch | mean of 10 | gain | 95% interval | mean of 10, 0.5 weight | `decode-faster`, mean of 10 |
| --- | --- | --- | --- | --- | --- | --- |
| perturbed, run 5 | 27.30% | 24.44% | 2.86 | 2.41 to 3.35 | 23.87% | 27.8% |
| perturbed, run 6 | 30.42% | 24.73% | 5.69 | 4.72 to 6.68 | 24.28% | 28.3% |
| mean over all six | 28.98% | **24.76%** | 4.22 | 3.67 to 4.79 | **24.27%** | 28.2% |

**The anchor stays at 24.39% and the spread at 0.90 points**, now over six
readings, so `max_wer` stays at 27.34 as well. The mean moved from 24.84% to
24.76%.
**Averaging also steadies the result.** The best epochs of these six
trainings span 3.12 points and their averages 0.90, and the training with
the worst best epoch has an ordinary average. So a single epoch says little
about the model this recipe predicts with.
The oracle of the 20-best is 20.41% for run 5 and 20.98% for run 6, still
above the 18.10% of Kaldi's `tri3b`, so no re-ranking of these lists reaches
it. A vote is not bound by one list and does not reach it either.
Decodes, best epoch then mean: 52135692553 and 52127982239 for run 5,
52148777004 and 52141531530 for run 6. The best-epoch decode of run 6
reports `failure` because 30.42% is over the gate, which is set for the
average.

**The recipe validates on held-out training readers now, and the ledger
anchored at 25.49% rather than 24.39%.** It is 24.68% now, on another decoding
graph; every figure in this entry is on the old one. The validation loss picks
the epochs that are averaged and sets the learning rate, and it was measured
on `dev_clean_2`, the test set. Stage 1 now holds five readers of
`train_clean_5` out for it, 137 utterances, and trains on the other 23:

| mean of 10 epochs | WER | sub | del | ins | 0.5 weight | oracle | `decode-faster` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| held out, run 1 | 26.18% | 3,957 | 887 | 428 | 25.65% | 22.05% | 28.6% |
| held out, run 2 | 26.57% | 4,026 | 846 | 478 | 26.01% | 22.46% | 28.7% |
| held out, run 3 | **25.49%** | 3,827 | 881 | 426 | 25.04% | 21.57% | 27.3% |
| validated on the test set, mean of six | 24.76% | -- | -- | -- | 24.27% | -- | 28.2% |

**That is 1.33 points worse on the means**, 0.41 to 2.85 over the 26 test
readers, and all six old readings beat all three new ones. Two things
changed at once: 9% fewer utterances to train on, and a test set that no
longer chooses the model.
Nothing here separates them.
**So the earlier WERs from this recipe may flatter it**, by an unknown part
of this. Comparisons between two of them are still like for like, since both
sides were validated alike.
**`max_wer` went up, from 27.34 to 28.44**, the same 2.95 points over the new
anchor. The quantity changed; no run was being let through.
**The third training widened the spread from 0.39 points to 1.08**, and moved
the anchor from 26.18%. Two trainings that agree say little about the third.
**The superseded readings are held to a different bar.** One validated on the
test set may beat this anchor, so `test_ledger.py` compares it with the
lowest readings of the last configuration validated that way. Every reading
records its `valid_ds`, and the anchor's must not be the test set.
**The best epoch is a worse guide than before.** Run 1's, chosen on 137
utterances, scores 32.15% on its own and its average gains 5.97 points, 5.11
to 6.85. Run 2's scores 28.70% and gains 2.13, 1.61 to 2.64.
Decodes, best epoch then mean: 52188267426 and 52177730234 for run 1,
52202249270 and 52195770446 for run 2. Run 3's mean is 52249659276, and its
best epoch is not decoded. Both best-epoch decodes report `failure`, being
over the gate.

**Intermediate CTC losses with self-conditioning are not an established gain,
so they stay off.** Losses after blocks 3 and 6 of `conformer-large`, each
prediction fed back into the next block, against the held-out trainings
above. Three trainings of each, means of ten epochs:

| | WER | 0.5 weight | oracle | `decode-faster` |
| --- | --- | --- | --- | --- |
| with, run 1 | 25.08% | 24.61% | 20.92% | 26.2% |
| with, run 2 | 25.88% | 25.48% | 21.94% | 26.9% |
| with, run 3 | 25.86% | 25.25% | 21.74% | 26.9% |
| mean with | **25.61%** | 25.11% | 21.53% | **26.7%** |
| mean without | 26.08% | 25.57% | 22.03% | 28.2% |

**The gain is 0.47 points, -0.32 to 1.07 over the test readers**, and 0.45 at
the 0.5 weight. It shrank with each comparison: 1.29 points for one training
against two, 0.89 for two against two, 0.47 for three against three.
**`decode-faster` sees more, 1.52 points**, 0.60 to 2.19, with 24 of 26
readers improving. So the acoustic model is probably better, and rescoring
with `tglarge` seems to recover many of the same errors without it.
**One reader goes against the rest.** Reader 84 gets worse in all three
trainings, 643 errors of 839 words on average against 591.
Two things were changed at once, the losses and the feedback, and nothing here
separates them. A training takes 71 to 76 minutes against 53.
To switch it on: `model.kwargs.inter_layers=[3,6]` and
`model.kwargs.self_condition=true`, with `trainer.inter_weight` at 0.5.
Decodes of the means: 52207417539, 52220681567 and 52256141840. The best epochs
of the first two score 27.85% and 28.03%, runs 52214685399 and 52227401846.

**The code for these losses stopped `rnnp` from training for a day, and the
scheduled nightly is what found it.** The trainer took any third output for
intermediate predictions, and `rnnp` has always returned its hidden states
third. yesno's recipe trains `rnnp`, so run 52280435326 died in its first
batch, and every librispeech and timit recipe on that encoder would have. The
tests passed because their models return two values. The model now has to
declare `inter_layers`, and `tests/core/test_inter_loss.py` takes a training
and a validation step with every encoder that reads features. mini-librispeech
trains the conformer, so none of its readings are affected.

**Training on the held-out readers as well is not an established gain, so the
recipe still holds them out.** `--full_data true` trains on all 28 readers and
needs `--fixed_schedule true`, which halves the learning rate after epochs 22
and 28 and averages the last ten, so no validation loss decides anything. The
control has the same schedule and the usual 23 readers:

| mean of the last 10 epochs | WER | 0.5 weight | oracle | `decode-faster` |
| --- | --- | --- | --- | --- |
| all 28 readers, run 1 | 25.78% | 25.08% | 21.49% | 28.1% |
| all 28 readers, run 2 | 25.84% | 25.31% | 21.92% | 28.7% |
| control, run 1 | 26.21% | 25.56% | 22.18% | 29.3% |
| control, run 2 | 26.14% | 25.54% | 22.30% | 28.4% |

**The readers are worth 0.37 points, -0.36 to 1.40 over the test readers**, with
12 of 26 improving, and `decode-faster` sees 0.41. Both runs beat both
controls, which two against two do by chance one time in six.
**The fixed schedule costs nothing measurable**: the controls are 0.10 points
worse than the three baselines on the means, -0.89 to 0.96.
**That leaves the 1.33 points that validating on held-out readers costs
unexplained.** 10% more utterances recover 0.37 of it as measured, and the
interval allows none or all. Against the recipe's own baselines the full data
gains 0.27 points, -0.79 to 2.16.
Decodes: 52234668168 and 52265487644, then 52241465820 and 52272405213 for the
controls.

**MMI against a phone trigram is worth 1.71 points on a trained CTC model,
and it is off by default for now.** `--mmi true` composes the denominator's
topology with an unsmoothed phone trigram of the training text, so the loss
is the transcript's share of all likely phone sequences. Each held-out
baseline's ten-epoch mean was trained for ten more epochs at a constant 1e-4,
once with MMI and once with plain CTC as the control, and the last five epochs
averaged. The schedule and the main comparison, MMI against the control at
`tglarge`, were fixed before any result:

| `tglarge` WER | baseline | CTC, 10 more epochs | MMI, 10 more epochs |
| --- | --- | --- | --- |
| from run 1 | 26.18% | 27.05% | **23.88%** |
| from run 2 | 26.57% | 28.45% | **24.95%** |
| from run 3 | 25.49% | 26.82% | **24.29%** |
| mean | 26.08% | 27.44% | **24.37%** |
| 0.5 weight, mean | 25.57% | 26.91% | **24.00%** |
| oracle, mean | 22.03% | 23.43% | **21.75%** |
| `decode-faster`, mean | 28.2% | 29.2% | **24.8%** |

**Against the control the gain is 3.07 points**, 2.23 to 3.77 over the 26 test
readers, with 24 improving. **Against the baselines it is 1.71**, 0.90 to 2.42,
with 21 improving. Quote the second: more CTC training makes the model 1.36
points worse, for all 26 readers, so the control flatters MMI. Both intervals
cover the choice of test readers and not the choice of training, but MMI wins
in all three pairs.
**`decode-faster` gains 3.4 points and the oracle 0.28.** So the lists hold
little that is new and the model ranks them better, and rescoring with
`tglarge` already recovered about half of that.
**The errors change shape.** Deletions fall from 871 to 322 a run on average
and insertions rise from 444 to 763, with substitutions down 113. A model that
inserts twice as often as it deletes may want a word insertion penalty or
another acoustic scale. Neither has been tried, and neither should be tuned on
`dev_clean_2`.
Unlike the old 24.39%, no epoch was chosen on the test set. These are on the
old decoding graph; the entry below has them on the current one.
Decodes, MMI then control: 52370549443 and 52362455892, 52392730246 and
52406308870, 52624160105 and 52634101937. The second control reports `failure`
for being 0.01 points over the gate. Commit `29de052`, releases
`models/mini-librispeech-large-conformer-{mmi,ctc}-continued-run{1,2,3}`.

**Sharing word prefixes in the decoding graph is worth 1.29 points on the MMI
conformers and 5.50 on the TDNN-F, and it is the recipe's default.** Without
determinisation every word keeps its own copy of its opening phones, and those
copies compete for the 5,000 tokens `max_active` allows a frame.
`--determinise_lg true`, the default since 30 December, merges them with
`determinize_star` before the disambiguation symbols are stripped. It runs in
the tropical semiring, so every word sequence keeps its cost. Each row decodes
one checkpoint on both graphs:

| `tglarge` WER | old graph | determinised | 0.5 weight | oracle |
| --- | --- | --- | --- | --- |
| MMI conformer, run 1 | 23.88% | **22.63%** | 23.48% to 22.19% | 21.15% to 19.72% |
| MMI conformer, run 2 | 24.95% | **23.68%** | 24.69% to 23.35% | 22.33% to 20.85% |
| MMI conformer, run 3 | 24.29% | **22.94%** | 23.82% to 22.45% | 21.76% to 20.25% |
| mean of the three | 24.37% | **23.08%** | 24.00% to 22.66% | 21.75% to 20.27% |
| TDNN-F with MMI, run 1 | 26.75% | **21.25%** | 26.23% to 20.43% | 22.93% to 17.11% |

Over the 26 test readers the conformers gain 0.99 to 1.58 points, with 24
improving, and the TDNN-F 4.49 to 6.47, with all 26. The gain is mostly
insertions and substitutions, and deletions rise a little. Why the TDNN-F
gains four times as much is not known.
**`decode-faster` is what showed it.** It read the TDNN-F at 22.9% unrescored,
better than our 26.75% rescored, and our own search on Kaldi's graph read
22.89% against 27.90% on ours, both unrescored. So the loss was in our graph.
Every eighth utterance, unrescored, at several caps:

| graph | cap 5,000 | cap 15,000 | cap 45,000 |
| --- | --- | --- | --- |
| ours | 26.46% | 23.11% | 22.25% |
| **ours, determinised** | **21.88%** | 21.73% | 21.71% |
| Kaldi's | 21.76% | 21.71% | not run |

On our old graph 91 of the 137 utterances ended on a dearer path than the
search found on Kaldi's graph at 15,000, and 6 did on the determinised one.
Raising the cap to 45,000 recovers most of the loss at 2.5 times the search
time.
Dropping spent factoring states before the cap does not: 26.38%, since they are
0.6% of the tokens.
**It is not always quicker.** The TDNN-F's whole search fell from 47 to 27
minutes, while the conformers' went from 27, 31 and 29 minutes to 36, 36 and
26. The runners differ, so neither is a clean timing. Building the graph costs
about two minutes more.
**Any comparison decoded on the old graph includes its search errors**, and they
differ between models: there the TDNN-F looked 2.4 points worse than the
MMI conformers, and here it is 1.9 better.
**The first version of this graph lost homophones, and the gate against Kaldi's
graphs found it.** A homophone is told apart only by its disambiguation symbol,
so a determinised graph puts the word on that arc. Once the symbol is an
epsilon, `k2.remove_epsilon` keeps the cheapest arc between two states whatever
word it carries, so of two homophones the grammar treats alike only one was
left. A first pass never wants the other and rescoring can. The gate rejected
2 of 24 word sequences, and `_words_onto_phones` now moves each word onto the
phone before it. The test written with the graph had a homophone that the
grammar did tell apart, so it passed.
**The fix moves no result measurably**, 0.00 to 0.08 points a model and mostly
the wrong way, but the graph is now the function it was said to be.
Decodes, in the table's order:
53133699663, 53142644366, 53151890192 and 53078187468. The probes, all taken
before that fix, were
52678341102, 52685783890 and 52694211414, and the diagnostic 52662830414.

**The recipe's own baselines gain 0.78 points from it**, 0.56 to 1.00 over the
readers, with 24 of 26 improving and all three trainings better:

| held-out CTC baseline | old graph | determinised | 0.5 weight | oracle |
| --- | --- | --- | --- | --- |
| run 1 | 26.18% | **25.51%** | 25.65% to 24.87% | 22.05% to 21.07% |
| run 2 | 26.57% | **25.69%** | 26.01% to 25.13% | 22.46% to 21.47% |
| run 3, the ledger's anchor | 25.49% | **24.68%** | 25.04% to 24.20% | 21.57% to 20.65% |
| mean | 26.08% | **25.29%** | 25.57% to 24.73% | 22.03% to 21.06% |

So all seven models decoded on both graphs are better on this one. On it MMI is
worth 2.21 points over these baselines, 1.51 to 2.86, where it was 1.71 on the
old one.
**So the ledger anchors at 24.68%**, with a spread of 1.01 points over the same
three checkpoints, and `max_wer` tightens from 28.44 to 27.63 with the same 2.95
points of allowance. The old readings are in `superseded_runs`. The nightly
compares this graph with Kaldi's, and `--determinise_lg false` gives the old
one back. `decode_k2.py` itself still defaults to the old graph, so the other
recipes are unchanged. Decodes: 53065908345, 53073344050 and 52858038008.

**The TDNN-F trained with MMI scores 21.25%, the best model from scratch here,
with 4.2M parameters against the conformer's 29.4M.** `conf/model/tdnnf.yaml`
is the network of Kaldi's `run_tdnn_1j.sh` without its i-vectors and its
cross-entropy output, trained from nothing with `--topos mmictc --mmi true`
for 30 epochs, the last ten averaged, on the held-out split. No alignments and
no GMM are involved.

| on the determinised graph | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| `tglarge` | **21.25%** | 3,325 | 282 | 673 |
| 0.5 weight | **20.43%** | 3,226 | 275 | 614 |
| oracle of the 20-best | 17.11% | 2,738 | 245 | 463 |
| `decode-faster`, `tgmed`, Kaldi's graph | 22.9% | 17.6% | 1.9% | 3.5% |

**One training, so it has no spread.** k2 cut its beam in epochs 1 to 3, which
the exact denominator below now prevents.
**It beats the ten-model vote's 21.55%**, although that vote was over
transcripts from the old graph and has not been repeated on this one. The
next entry votes over other models on it.
**Kaldi's chain models are still about 14 points ahead**: 7.43% for the 1j
recipe this copies and 6.79% for `cnn_tdnn1d`, both with `tglarge`. The oracle
is 17.11%, so most of that is the acoustic model. What Kaldi's has and this has
not: i-vectors, about 2,300 context-dependent outputs, a cross-entropy branch,
and numerators from a GMM's alignments. None has been measured here.
Commit `7430a83`, release `models/mini-librispeech-tdnnf-mmi-run1`. Decode on
the old graph 52651784437, on the determinised one 53078187468. Both
report `failure` because the ledger gate looks for `ctc`.

**Four MMI models voting on each word score 18.36%, the best figure from
scratch here.** They are the TDNN-F and the three continued conformers above,
all decoded on the determinised graph. Each figure is a mean over orders, all
of them except for the seven models, which take 60 at random:

| voters | `tglarge` | range | 0.5 weight |
| --- | --- | --- | --- |
| **TDNN-F and three conformers** | **18.36%** | 17.18 to 19.04 | **17.90%** |
| TDNN-F and conformers 1 and 3 | 18.63% | 18.22 to 18.92 | 18.03% |
| three conformers | 20.45% | 20.28 to 20.70 | 20.14% |
| all four and the three CTC baselines | 19.16% | 18.53 to 19.62 | 18.65% |

The first row at `tglarge` was named the main figure before any was scored.
**The TDNN-F is worth 2.09 points to three conformers**, being both the best of
the four and the only other architecture, which this cannot separate. Three
weaker CTC models make the vote 0.80 points worse. The order matters more than
in the votes above, 1.86 points, so quote the mean and never the best order.
It is not a ledger entry, being four trainings and four decodes.

**MMI's denominator is summed exactly, because k2's beam made the loss reward
flat outputs.** `k2.intersect_dense` cuts its beam when a lattice passes 15
million states, from 10 to about 2.5 here. A network with flat outputs makes
the largest lattice and so lost the most of its denominator, which lowers the
loss. `conformer-large` trained from scratch on `mmictc` had its beam cut in
every epoch, reached a validation loss of -4.36, and died in epoch 15 on an
illegal memory access inside k2.
`BenNevis/core/denominator.py` sums over the whole graph instead, as Kaldi's
`chain-denominator.cc` does, and is used whenever `den_lm` is set. The
numerator and every other loss still use k2.
**The readings above are not affected**: the three continued trainings never
had a beam cut. The TDNN-F had them in epochs 1 to 3 only.
Search a training log for `decreasing beam` before trusting a k2 loss.

**wav2vec 2.0 scores 5.17% on the same five transcribed hours, and it is not
comparable with anything else here.** `wav2vec2-base` starts from
torchaudio's `WAV2VEC2_BASE`, pretrained without transcripts on the audio of
LibriSpeech's 960 training hours, 190 times this recipe's own. That holds
none of `dev_clean_2`. One training, decoded as the recipe decodes:

| wav2vec 2.0 base | WER | sub | del | ins | 0.5 weight | oracle | `decode-faster` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **mean of 10 epochs** | **5.17%** | 797 | 139 | 106 | 5.13% | 4.25% | **5.0%** |
| best epoch, 4 of 30 | 6.05% | 787 | 339 | 92 | 5.85% | 4.85% | 5.9% |

**So the graph and the search are not what holds the models trained from
scratch above 20%**: the same ones reach 5.17% with a better encoder. The graph
does cost them something: 0.67 to 5.50 points, measured since.
**It is below the 7.17% of Kaldi's chain TDNN with `tglarge` and does not
beat it like for like**: that model saw five hours of audio in all. From
scratch the figure to compare is 21.25%.
**It is outside the ledger and the vote**, which are about models trained
from scratch.
**Averaging is worth 0.87 points**, 0.67 to 1.08 over the 26 readers, with
25 improving, and it is all deletions.
**Rescoring may buy nothing here**: `decode-faster` with `tgmed` alone reads
slightly lower than our rescored search on both checkpoints. Our own
unrescored reading, which would settle it, has not been taken. `lm_scale` has
never been tuned, and 1 may be too much for a model this accurate.
The training validated on five held-out readers of `train_clean_5`, so it
learnt from 1,382 utterances rather than 1,519 and no epoch was chosen on
`dev_clean_2`. All 12 layers were fine-tuned, at 5e-5 against 1e-3 for the
output layers, on three-fold perturbed audio; neither the rates nor the
masking is tuned. Validation loss was best at epoch 4 and rose from there, so
30 epochs is probably too many. It took 76 minutes on two T4s.
Commit `54557ec`, release `models/mini-librispeech-wav2vec2-base-run1-ep4`.
Decodes, best epoch then mean: 52170041954 and 52158026119. They took 64 and
100 minutes, against about an hour for the conformer.

**Speed perturbation is not an established gain on best epochs, and the
figures first written here said it was.** The entry above has what changes
once weights are averaged. They were 0.67 points over the better
unperturbed run and 1.12 over the mean; the arithmetic is **0.22 and
0.67**, the two having been swapped and one inflated. 0.22 is well
inside the 1.26-point spread and 0.67 is still inside it, so the honest
statement is that three-fold perturbation is **indistinguishable** from
the unperturbed runs at three times the data and three times the epoch
cost -- which is what it was on the default conformer too.
What does survive is the error *shape*, and it is unlike anything else
here: deletions fall to **826**, the fewest of any run on this corpus,
while insertions rise to 515, the most, and substitutions stay at 4,057.
So it moves the model from deleting to **over-emitting** -- the failure
mode this file records for `2state` -- where dropout 0.2 improves every
column at once. A shape is a weaker claim than a WER and this one is
consistent with the perturbation entry above, which found the same
direction on the conformer.

**Five Kaggle dispatches were lost to openslr, and retrying one host
harder is what failed each time.** The arithmetic of the retry is
recorded at `RETRY_ARGS`, and it was wrong by 12x where it was first
written: `--waitretry` ramps from one second rather than sleeping its
ceiling each time, so **five tries 30 seconds apart is ten seconds of
patience and not the two minutes the comment claimed**. It is `--tries=16`
now, which `_retry_seconds` computes at 120 seconds from the flags
themselves so the claim cannot drift again -- and 120 seconds was still
not the fix, because the outage that took the fifth dispatch answered 503
to every try of a file it had already served two larger ones beside.
**So the fix is a second host rather than a longer wait**, which is
recorded at `MIRRORS`: openslr publishes mirrors,
and two of the three it lists serve `application/x-gzip` with identical
leading bytes and identical totals on both the corpus and the
language-model paths, so they are copies rather than redirects and
`_size_ok` compares against the same bytes whichever answers. The
measurement mattered: a mirror serving a catch-all page for every path
would be **worse** than no mirror, since the download would succeed and
leave a corrupt archive, and a `HEAD` cannot see that -- both answer it
200 with no `content-length`.
The two dispatches those outages cost were re-dispatched once openslr
answered 206 again, and both trained and decoded -- they are the 0.2
repeat and the 0.3 run in the five-run table above.

**`--sentences` has a memory ceiling, and it is the encoded corpus
rather than the text.** The corpus is streamed, but `main` holds what it
encodes, measured at **272 bytes a sentence** -- a Python list of small
integers, the object overhead this file already records at 160 bytes an
arc and a gigabyte in the determinisation reader. So a million sentences
cost 0.3GB, five million 1.4GB, and all forty million **10.9GB**, which
does not fit beside a model on a 13GB Kaggle session. A few million is
comfortable and the whole corpus is not. Reaching it means a flat
`int32` array with offsets, some 104 bytes a sentence, and that is worth
writing **if** a first reading says a neural model beats the 4-gram it
has to beat.

**Which is the thing to know before any GPU time goes in: the bar is
28.56%, not 30.06%.** `tglarge` rescoring already took 1.50 points, so
that is the baseline rather than zero -- and against this corpus's
measured **1.26-point training spread**, a neural gain much under 1.3
points is not separable from noise on one run each. The model's shape
-- 5,000 merges, 512 wide, 6 layers, 21.5M parameters -- is a guess and
not a measurement.

**A tolerance in it was wrong in this file's own most-repeated shape,
and macOS alone showed it.** Two batchings of one sequence differ by
1.53e-05 on a cost of 106.13 nats, because a batch is padded to a
different width per batch size and float32 reduces the matmuls in a
different order -- a relative 1.4e-07, which is **two ULPs**, float32's
resolution there being 7.6e-06. The bound was absolute at 1e-5, so it
asked two summation orders to agree to 1.3 ULP. That is the feature
gate's third correction arriving in new code: *an absolute bound on a
quantity whose own resolution is coarser than the bound*. It is 1e-6
relative now, and the looser bound was shown to still discriminate
rather than argued to -- the defect it guards, a padded position priced
as real, moves the figure **57%**.

**`BenNevis/lm/__init__.py` must not import the model, and that is
pinned now rather than left to be remembered.** Four of the package's
five modules need nothing heavier than the standard library and tier 1
reads all four; `lm/neural.py` imports torch. One line in `__init__.py`
would make the cheap four as expensive as the fifth, which is
`BenNevis/decode/__init__.py`'s defect exactly -- nine jobs red at once
for a module that needs only the standard library.
**The guard's first version blocked nothing, and its paired test caught
that on the first run.** It used `find_module`/`load_module`, the
pre-3.12 finder protocol, **removed in Python 3.12** -- so every "imports
without torch" assertion passed vacuously and what they checked was that
torch is installed. `find_spec` is the modern protocol and is what
`tests/decode/test_pipeline.py` and the local tier 1 check already used.
Worth keeping for two reasons: it is the clearest instance in this file
of why a detector is written together with a sample it must flag, and
**an inline check of the same shape run minutes earlier reported a
conclusion that happened to be true on evidence that was worthless** --
which is the harder half to notice.

**Rescoring is a stated requirement, and it constrains the decoder's
shape rather than its output format.** The author has asked that the
decoding mechanism stay extensible for **RNNLM rescoring**, and the
thing to understand is that `BenNevis/decode/viterbi.py` is
`FasterDecoder`: one-best *by construction*. Kaldi keeps `FasterDecoder`
and `LatticeFasterDecoder` as separate classes for the same reason --
the difference is not how the result is written out but what the search
is allowed to forget.
**`_recombine` is the extension point**, and the only one: it keeps one
token per state, the cheapest, and the losing arcs are dropped there and
nowhere else. A lattice records them instead, so `history` becomes a
list of arcs within a lattice beam rather than one `(parent, arc)` pair
a generation. Nothing above it changes -- the frame loop, the cutoffs,
the factoring and the prefix search are all indifferent to how many arcs
survive into a state.
Three consequences are already measured and should be read before
anyone builds it. **`closure_beam` thins alternatives, not just work**:
it is sound for one-best because a residual is non-negative, and a
lattice keeps near-misses deliberately, so it wants setting relative to
a lattice beam rather than the one-best beam -- which is why Kaldi tunes
`lattice_beam` separately. **The lattice's weights would be max-based
rather than sum-based**, because `compose_lg` skips determinisation and
so keeps the cheapest path where `fstdeterminizestar --use-log=true`
log-adds the ones sharing an input string; one-best picks the same path
either way, a lattice does not, so a rescoring lane compares against
Kaldi's lattices rather than reproducing them. And **an arc carries its
words already**, through `words_of`, including the ragged case
`remove_epsilon` produces.

**And pricing a hypothesis against the old grammar was the whole
remaining cost of a rescoring run, because the index was by source
state rather than by `(source, label)`.** The first measurement of the
lane spent **38 minutes** of its 59 pricing 19,677 hypotheses against
`tgmed`, which is about 100ms each for a search that visits a few dozen
states. The cause is the one this file keeps arriving at: a back-off
grammar's out-degree is wildly uneven, mini-librispeech's `G` carries
**200,002** arcs on the unigram state -- one per word -- and *every*
back-off path ends there, so each visit rescanned the vocabulary for the
one or two arcs it could use. What the search needs from a state is only
ever the arc labelled the next word and the back-off arc, so each
state's arcs are sorted by input label once and found by bisection:
some 18 comparisons against 200,002 iterations. Measured locally on a
synthetic 20,000-word unigram state, **709x with the answers identical
on all 200 sentences** -- and the real state is ten times fatter, where
the scan's cost scales with the vocabulary and the bisection's with its
logarithm.
**This is the fourth time this file weighs a bound against the work it
skips, and the first time the bound is unambiguously worth it.**
`closure_beam` is a scalar comparison against an array the search would
touch anyway and wins 2.36x; the decoder's emitting prefix added a
155MiB random-access array and won nothing; bounding the non-emitting
`searchsorted` per state was measured *slower* than the global one and
so was never written. A bisection over a list the search already holds
allocates nothing, which is what puts it in `closure_beam`'s company
rather than the other two's.
**One decision in it would be wrong rather than broken.** Nothing
forbids two arcs sharing a source and an input label, so the bisection
expands the whole **run** and not its first or cheapest member --
taking the cheapest alone is wrong wherever the dearer arc leads
somewhere the cheaper cannot. `build_arcs` cannot produce such a pair,
one entry per `(history, word)`, but `total_weight` is a public
function over an arbitrary arc table and the one `tests/reference`
hands it is Kaldi's. Pinned on a three-arc graph where the cheap arc is
a dead end, and mutation-verified: one arc per `(state, label)` fails
two tests and reinstating the scan fails the count.
**The speed is counted rather than timed**, which is this file's own
rule for a claim no small graph can show: a 2,000-arc state is handed to
both searches through a sequence that counts every element read, the
bisection reads four and the scan 2,001, and the scan's own count is
asserted too so a counter that recorded nothing could not make the test
pass.
**And the log now times the read and the pricing apart**, because they
scale with different things -- the read with the model, the pricing with
the hypothesis count -- and that first 38-minute reading was the two
together, so nothing in it could say whether a fix for one had worked.
The same rule as everywhere else here, that a ratio is not attributable
until something is held still, arriving in a log line.

**And this corpus has a training spread at last: 1.26 points.** Two
runs of one configuration, the same commit `ee06246`, the same
overrides, the same 60 epochs on two T4s, with the kernel files diffed
and differing only in two comments: **28.77% and 30.03%**, 255 word
errors apart, from validation losses 0.013 nats apart and almost all of
it deletions, 1,409 against 1,698.
**It is the number every comparison in this file has been missing**,
and three conclusions have been amended where they are made rather than
only noted here:

| comparison | gap | status |
| --- | --- | --- |
| a third time mask on the conformer | 0.08 | **demoted**, amended at its entry |
| the large-batch configuration vs its predecessor | 0.21 | inside the noise, and said so in the ledger |
| speed perturbation on the conformer | 0.24 | **demoted**, amended at its entry |
| 60 against 100 epochs | 0.30 | **demoted**, amended at its entry |
| rescoring | 1.50 | marginal |
| the conformer over `rnnp` | 3.60 | sound |

Each demoted entry keeps its reasoning and its error shape, which are
weaker claims than a WER and survive; what goes is the magnitude. Two of
the three keep their *conclusion* for a reason that never needed a WER
-- forty extra epochs cost 80 minutes of GPU, and perturbation costs
three times the data -- which is worth noticing: a decision can be right
while the number offered for it was noise. **Two runs give one observation of the gap rather than an
estimate of its distribution**, so 1.26 is a lower bound on the noise
and not a confidence interval -- and separating a 0.21-point effect
against it would need many runs rather than one more.
**`spread` has therefore changed meaning, which the field says rather
than leaves to be inferred.** It was two decode-only readings of one
fixed `best.pt`, 0.01 points apart, and said the *decode* repeats; it is
now two separately trained runs of one configuration. A reader comparing
1.26 with the 0.01 that preceded it is comparing two different
quantities. This file already warned that "a derived check can stop
meaning anything when the thing it derives from changes meaning", and
this is that, taken deliberately.

**And the recipe trains the fast configuration now: `max_sum_dur: 120`,
`accum_grad_steps: 1`, `amp: true`, anchored at 28.77%.** 24.6 seconds
an epoch against about 81, which is **3.3x**, with the same effective
batch -- ten utterances an update either way -- so the model is
comparable rather than merely cheaper. It is **not** a WER improvement
and the ledger does not pretend otherwise: 28.77% against 28.56%, which
is a fifth of the spread above.
**That forced a gate to be narrowed, and the narrowing is the
interesting part.** `superseded_runs` required every reading in it to be
at or above the anchor, on the reasoning that one which beats the anchor
means either the anchor or the reason is wrong. True for every earlier
generation -- the dropout fix, the 60-epoch schedule, rescoring -- each
of which *improved*. False for a change taken for **speed at parity**,
which leaves a better superseded reading behind by construction. The
gate now admits a reading better by less than the recorded spread and
nothing beyond it, so 0.21 passes and two points still fails.
**The bound is only principled because the spread was measured**, and
that is the difference between this and widening a gate to make a run
pass: without a spread the tolerance is nought and the old rule stands,
which is what yesno still gets.
**A mutation replacing that tolerance with 99.0 passed every test**, the
relaxation having been exercised while its *limit* lived in a comment.
It is `superseded_tolerance` now, asserted directly -- that it follows
the recorded spread, that a ledger without one admits nothing, and that
it is not a constant.
**Two couplings came out of it.** The anchor must record the
`max_sum_dur`, `accum_grad_steps` and `amp` it was measured at, and they
must equal what the recipe declares -- the grammar's coupling extended
to what the recipe *trains* with, so a default changed without
re-anchoring fails rather than leaving the gate describing a
configuration nothing produces. And `amp` may be on only where the
corpus's ledger anchor was measured with it, which replaces the flat
"off in every recipe" that #218 added: a prohibition that was right
until the measurement existed, and would then have forbidden the
measured default rather than protecting it. Both fail the mutation that
switches `amp` off without re-anchoring.
**One bug in writing those**: the corpus was derived as `parents[2]`,
which is the *recipe* -- and both `egs/yesno/asr` and
`egs/mini_librispeech/asr` yield "asr", so one corpus's ledger would
have been looked up for the other's recipe. It is `parents[3]`, and the
test failed loudly rather than passing on the wrong file.

**And the ledger anchors on the rescored reading now: 28.56%.**
`rescore_lm` is `tglarge` by default, which is the third step of the
order this file prescribes -- measure, re-anchor, then change the
default -- after two decode-only readings of the published 60-epoch
checkpoint gave **28.56%** on an Intel Xeon Platinum 8573C and
**28.57%** on an AMD EPYC 9V45 against 30.05% and 30.06% unrescored.
One deletion of 20,138 between them, substitutions and insertions
identical to the error, which is the cross-vendor residual already on
record rather than anything about the grammar. `max_wer` goes 33.0 to
**31.5**, the same 2.95 points of allowance over a better anchor.

| | WER | errors | sub | del | ins |
| --- | --- | --- | --- | --- | --- |
| `tgmed` graph | 30.06% | 6,053 | 4,256 | 1,450 | 347 |
| **+ `tglarge` rescoring** | **28.56%** | 5,752 | 4,025 | 1,390 | 337 |

**231 of the 300 errors recovered are substitutions**, where every
previous improvement on this corpus won by deleting less -- SpecAugment,
the conformer, the third time mask, our search over `decode-faster`. A
larger grammar fixes word choice instead, so it stacks with the acoustic
work rather than competing with it, and it is the first result here that
does.
**`lm_scale` stays at 1 and has never been swept**, deliberately: the
only test set this corpus has is the one every reading is taken on, and
tuning a scale on it is exactly what the acoustic-scale sweep was
refused for. The anchor is therefore an untuned figure.
**Three consequences, and the first is a gate that had to be narrowed
rather than satisfied.** `decode-faster` is `FasterDecoder` and keeps no
lattice, so it cannot produce an n-best list and **cannot be rescored at
all** -- there is no counterpart figure for a rescored reading, and
comparing our rescored WER with its unrescored one would credit the
search with a larger grammar, the error this file already refused when
it kept the cross-toolkit table on `tgsmall`. So
`test_the_python_decoder_won_on_every_recorded_run` became
`..._on_every_comparable_run`: it skips a rescored entry, **requires**
the figure on an unrescored one so the skip cannot quietly cover
everything, and requires the ledger to say why where no comparison
exists. That is the per-stage retirement this file prescribes, taken
because the comparison stopped existing rather than because it became
inconvenient. The asymmetry is worth stating plainly: **the anchor now
does something the dependency being removed cannot do.**
**The second is that the coupling is machine-checked for the first
time.** "A ledger anchors on what the recipe produces by default" has
been applied by hand four times -- `--lm`, SpecAugment, the third time
mask, speed perturbation -- and nothing compared the recipe's declared
default with the anchor's configuration.
`test_the_anchor_was_measured_at_the_recipes_own_grammar` reads `lm` and
`rescore_lm` out of `run.sh` and requires them to equal what `measured`
records, so a default changed without re-anchoring fails rather than
leaving the gate describing a configuration the recipe no longer
produces -- the quiet half of that failure, since the gate still passes.
**The third is a download the training lane declines.** Stage 0 fetches
exactly the models `--lms` names, so `tglarge` as a default adds 759MB
to every preparation -- including `tools/kaggle/train.py`, which runs
stages 0 to 3 and stage 5 and never opens it, on a platform with no
cache and an openslr mirror measured here at 68 KB/s in the bad case.
That is the all-or-nothing waste `--lms` was introduced to remove,
arriving from the other direction as a default. The kernel passes
`--rescore_lm ""` on its preparation call alone, which is the opposite
of the `--lm` defect's shape and safe for the same reason it was unsafe
there: the flag acts in stage 0 and stage 10, and that lane runs neither
stage 10 nor any decode.

**`TLG` is now gated as a function, and the probe runs on the output
side.** The question a decoder asks is what it costs to recognise a word
sequence, which under a CTC topology is a **minimum over every token
realisation** of those words -- blanks anywhere, labels repeated. So
`prepare_output_probe` inverts the graph and `weight_of_word_sequence`
intersects with the words. Probing one hand-picked token sequence instead
would compare an alignment no decoder need take, and two graphs could
agree on it while differing on the paths that matter. It also sidesteps
the token tables entirely, since `words.txt` is the same on both sides.
Two traps in that, both hit: **`k2.invert`, never `Fsa.invert`**, because
`compose_lg` ends in `remove_epsilon` and the method refuses a ragged
`aux_labels`; and the epsilons must be **removed before intersecting**,
because most of a token graph's arcs emit no word (20 of 29 in yesno's
`TLG`) and as input labels those form cycles, including blank self-loops
-- `k2.shortest_path` requires an acyclic FSA and fails with
`dest_state > state_idx01`, which says nothing about epsilons.
Measured on yesno, where Kaldi's `TLG` is committed: **ours is 11 states
and 33 arcs against Kaldi's 10 and 29**, and the weights agree on every
word sequence, worst gap 0.000746 against a delta of 0.0009766.
Mutation-verified at 0.249701. The cost of `remove_epsilon` on
mini-librispeech's 43,263,880-arc `TLG` is **not yet measured** and may be
the thing that forces a Dijkstra over (state, position) pairs instead,
which tolerates cycles because the weights are non-negative.

**`TLG.fst`'s only consumer is Kaldi's `decode-faster`.** Training never
reads it — that path goes through `k2/topo.yaml` and is already Python. So
porting the graph alone buys nothing: a Python-built text FST still needs
`fstcompile` to become the binary the decoder wants, and Kaldi and OpenFST
both stay. The graph and the decoder have to go together, and doing so drops
`fsttablecompose`, `fstdeterminizestar`, `fstminimizeencoded`,
`fstrmsymbols`, `fstrmepslocal`, `fstarcsort`, `fstcompile` and
`decode-faster` at once, along with the 334MB artefact. `int2sym.pl` and
`sclite` fall out too, because `BenNevis.utils.scoring` is already Python.

**What that chain does is written down in `docs/kaldi-graph-chain.md`, read
off the Kaldi and OpenFST sources rather than inferred.** Read it before
touching `BenNevis/decode/graph.py`. Four things in it are not guessable
from the shell, and the Python currently differs on all four:
`fstdeterminizestar --use-log=true` determinizes **in the log semiring**, so
merged paths are log-added where k2's tropical `determinize` keeps the
cheapest; the *star* is epsilon removal folded into the subset
construction, which k2's has no equivalent for; `fstminimizeencoded`
minimises *and* is where the 1/1024 quantisation enters, and we do not
minimise at all; and the **disambiguation symbols are carried through the
T composition and dropped afterwards**, because they are what makes T∘LG
determinisable — `compose_lg` strips them from LG first.
**Log-semiring determinisation through k2 is closed, and the closing
argument is measured.** `fstdeterminizestar --use-log=true` is the step
the Python skips, and the recorded 56-minute/3.4x figure for
`k2.determinize` was doubted on a specific ground: it had been measured
*between* the composition and the cleanup, so on a graph still carrying
input epsilons -- and k2's own documentation says it "expects to be
epsilon-free" and otherwise treats epsilon "as a normal symbol", while
Kaldi's version folds epsilon removal **into** the subset construction.
That hypothesis was wrong. Re-measured in Kaldi's order -- epsilon-free,
disambiguation symbols retained, `kLogWeightPushing`, strip afterwards --
against the real 3-gram and the real lexicon, it still grows the graph by
a ratio that grows with the vocabulary: **1.30x at 2,000 words, 2.15x at
8,000, 2.97x at 32,000**, in 0.2s, 4.0s and 70.8s. Stripping the symbols
first is worse again, 22,533 arcs to 444,789, which is precisely what the
symbols exist to prevent.
So no ordering turns `k2.determinize` into `determinizestar`: Kaldi's
folds in the epsilon removal *and* is followed by `fstminimizeencoded`,
and k2 has neither. Both would have to be written over a 43-million-arc
graph.
**The ceiling is the other half of the argument.** Of the 2.90x gap --
20m38s against 7m07s at `--nj 8` -- only **1.76x** is arcs evaluated a
frame, 32,294 against 18,300; the other **1.64x** is per-arc cost, torch
against C++, which no graph change reaches. Determinisation would retire
the label factoring and take us to ~13,382 arcs, *below* Kaldi's, so the
floor is near **1.2x** rather than parity. A research project for 2.4x of
a 2.9x gap, with the remaining 1.64x untouched, is the trade to weigh
before anyone opens this again.
Worth noting what *did* come out of the attempt: the real 3-gram and
lexicon now reproduce the production graph exactly on a developer
machine -- 5,447,106 composed arcs and 6,111,314 cleaned, matching the
figures above to the arc -- so graph questions no longer need a nightly
to ask. The ARPA is a download, not a commit.

**`fstdeterminizestar` is written in Python now, read off the source
rather than reconstructed.** `BenNevis/decode/determinize.py` is the one
stage of Kaldi's chain the pipeline skips, and the whole of the remaining
decoding gap. **`--determinise-lg` runs it on the real graph now**, which
mini-librispeech's recipe does by default, and it is worth 0.67 to 5.50 points
of WER: see the entry on sharing word prefixes. The algorithm is verified
against an exhaustive enumeration in both semirings.
Four things in `src/fstext/determinize-star-inl.h` decide the answer and
none is guessable from the shell. They are recorded because reading them
is what made this tractable, after a first design that got two of the
four wrong.
**The epsilon closure is a generic shortest-distance, not a Dijkstra.**
Each element carries an *unprocessed* weight and only that increment is
propagated, with the state re-queued when the total moves by more than
`kDelta`. A Dijkstra that settled each state once is correct in the
tropical semiring and **wrong in the log one**, where a state's weight is
the sum over every epsilon path to it rather than the cheapest -- and
`--use-log=true` is what `prepare_graph.sh` passes.
**A subset holds one element per state, and two routes to one state must
carry the same output string.** Every element of a subset was reached by
the same input string, so differing strings mean one input with two
outputs: Kaldi stops with "FST was not functional -> not
determinizable", and so does this. **That is what the disambiguation
symbols are for**, and it is why `prepare_graph.sh` strips them *after*
determinising -- stripping first makes the input non-functional and this
raises rather than producing a smaller wrong graph. Measured on random
draws: 96 of 150 untied transducers are non-functional, so the refusal is
the common path rather than the exotic one.
**Normalisation divides out the common weight and the common output
prefix**, both onto the arc *into* the subset. The common weight is
`Plus` over the subset -- the minimum in tropical, the log-sum in log --
and that is the entire effect of `--use-log=true`. Residuals are
non-negative either way, since `Plus` is never dearer than the cheapest
member.
**The hash key is the subset *before* its closure.** Closure happens when
a subset is popped, not when it is created. Keying on the closed subset
would merge states Kaldi keeps apart, and is a different algorithm.
**And one place this deliberately differs from Kaldi, with a consequence
worth having.** Kaldi's `Output` writes a multi-label output string as a
**chain of states joined by input epsilons**, because an OpenFST arc
carries one output label -- that is why its determinised graphs have
input epsilons at all and why `fstrmepslocal` follows. A k2 `aux_labels`
may be **ragged**, so the string rides its own arc and no state is
invented: the result is input-epsilon-free by construction. So a graph
determinised here needs no `epsilon` passed to `SearchGraph.from_fsa`,
and the non-emitting closure -- 23.8 million arcs, the measured cost of
*not* determinising -- is **gone rather than replaced**.
The correctness standard is an oracle, as it was for the factoring. On a
graph small enough to enumerate, every input string's answer is known:
the semiring sum of its paths' weights, and the one output string a
functional transducer gives it. 150 functional draws, 713 input strings,
both semirings, plus 96 refusals -- and the determinised graphs are
smaller, 1,554 arcs to 1,075. A second draw style ties each arc's output
to its input label, making the transducer functional by construction,
because the untied draws exercise the refusal well and the construction
badly.
Two tolerances in it were got wrong first and both for the same reason
this file keeps recording: **a k2 arc weight is float32**, as Kaldi's
`BaseFloat` is, so a construction that computes in double and stores
single reads back 1.769 as 1.76900008. That is the storage's resolution
rather than accumulated error and it does not grow with the path.
**The scaling measurement is a dispatchable workflow now**, which is
what will answer whether it fits: `.github/workflows/determinize.yml`
runs `tools/graph/determinize_probe.py` at 2,000, 8,000 and 32,000 words
on the real lexicon and the real 3-gram, in both semirings, and reports
arcs, time and peak memory per size against the graph `compose_lg`
builds today.
**And the historical table it is meant to sit beside is not
reproducible.** The 1.30x/2.15x/2.97x figures record arc counts without
saying *which* words they were measured on, so nobody can rebuild the
inputs. That is a gap in the record rather than in the result, and the
probe closes it by writing the rule down -- the N most probable unigrams
the lexicon can also pronounce, excluding the sentence boundaries -- and
by printing its own baseline column, so the ratio stands whatever the
old selection was.
Four things about the job are decisions.
**It fetches no audio.** The probe reads no features and trains nothing,
so `--parts` with nothing after it takes the language model and the
lexicon alone, 21MB against the corpus's 458MB. That needed
`download.py`'s `--parts` to become `nargs="*"`, which is a one-word
change and the same kind of arithmetic as fetching one n-gram instead of
three.
**Each row is printed and the JSON rewritten as it finishes**, not at the
end. The largest size is the one that may not fit, and three
measurements in this project have already been lost to a job that died
with its results only in a log; the upload is `always()` for the same
reason.
**A size that fails stops the larger ones in that semiring**, because the
next one up is dearer and a probe that spends an hour confirming it also
does not fit has learned nothing.
**And the equivalence check only runs in the tropical semiring**, which
is not laziness: with `--use-log=true` the weights change *by design*,
since paths sharing an input string are log-added rather than minimised,
so there is nothing for the baseline to be equal to. Tropical
determinisation leaves the weights alone, so there the graph is checked
as a function on phone sequences drawn from the restricted lexicon --
and on the synthetic smoke run the worst gap was 4.77e-07, which is
float32 again.
Two faults in the probe were mine and both are worth the entry.
`read_lexicon` returns a **list of `(word, phones)` pairs**, not a
mapping, so `set(entries)` was a set of tuples and keying it by word was
wrong. And `build_disambig_fst_text` takes `(lexicon, words, phones)`
where I passed `(lexicon, phones, words)` -- **a graph that is wrong
rather than one that fails**, in the family this file keeps recording,
and it failed loudly here only by luck. Every call in the probe is by
keyword now.

**It fits the real graph: 11,662,740 arcs in and 12,737,200 out, in about
100 seconds plus 15 to write out, on a 15.6GiB runner.** What follows was
written before that was tried.
**What it cannot do yet is the real graph, and the obstacle is this
file's own lesson.** `_read_fsa` calls `.tolist()` on every arc, which is
some 160 bytes an arc -- a gigabyte for 6.1 million arcs before the
construction starts, the same overhead that made the graph probe need
`array.array`s and that turned out to be a 20x speed cost as well as a
memory one. The order is therefore: get it right, measure it on the
sub-vocabularies the `k2.determinize` figures were taken at -- 2,000,
8,000 and 32,000 words -- then decide what has to be rewritten. The
comparison to beat is `k2.determinize`'s 1.30x, 2.15x and 2.97x *growth*
at those sizes; Kaldi's whole first pipeline is 19s.

**Minimisation does not need a deterministic input, which is the opposite
of what the pipeline suggests.** OpenFST's `AcceptorMinimize` uses Revuz
only for `kAcyclic | kIDeterministic` and otherwise falls back to
Hopcroft, which its own comment says "also works for non-deterministic
FSTs"; `Minimize` allows it in any **idempotent** semiring, and tropical
is one. So dropping determinization did *not* put minimisation out of
reach -- the two are separable, and `fstminimizeencoded` is applicable to
the undeterminised LG we ship. It is still not implemented, but **the
arithmetic has changed now that the counts are measured, and the figure
this entry used to give was wrong.** Run 45501684352 recorded Kaldi's
graphs: `LG` 1,383,213 states and **4,367,485 arcs**, `TLG` 3,469,109 and
**12,711,953** -- not the "about 5%" claimed here before, which came from
dividing `LG.fst.txt`'s 138,155,979 bytes by a guessed line length and
was **33% too high**. `shapes` was added for exactly this reason and
caught exactly this.
**Those arc counts are not comparable with k2's as they stand, and the
ratio printed here was wrong for a second time because of it.** A k2 FSA
represents a final state as an arc labelled **-1** into a single
super-final state; OpenFST's text format writes a final state as a line
of its own and counts no arc for it. So the capture's `arcs` for Kaldi
exclude what k2's `num_arcs` includes, and the two must be put on one
footing before being divided. The gate's own output is the arithmetic:
it reported Kaldi's LG as 4,481,905 arcs against the capture's
4,367,485, and the difference is exactly the capture's 114,420
`finals`; the TLG pair is 12,878,151 against 12,711,953, a difference of
exactly its 166,198. Like for like, then, we are **1.36x on LG and 3.36x
on TLG**, not the 1.40x and 3.40x this entry gave. The error is small
and the lesson is not: two numbers for the same graph differing by 2.6%
is a counting convention, not noise, and the way it was caught was by
having both counts in front of each other rather than by either looking
implausible.
So minimisation buys about **27% on LG** and more on TLG. It remains a
*cost* question rather than a correctness one, since
`intersect_dense_pruned` needs the graph neither deterministic nor
minimal -- but it is a real cost on the graph the decoder loads, and the
1.36x against 3.36x split puts most of it in the **topology
composition** rather than in the lexicon and grammar, which points at the
second pipeline's epsilon-pair merging and minimisation rather than at
determinization. `L_disambig` agrees with Kaldi to the arc, which checks
the counting itself. `fstminimizeencoded` also deliberately avoids the
weight pushing that OpenFST's public `Minimize` does; a replacement must
inherit that. Its quantisation rule is
`floor(w / delta + 0.5) * delta` in float32, which is what puts weights
on the 1/1024 grid and reproduces yesno's 2358/1024 exactly from
-log(0.1).
**That cost has now been paid in full once, and it is large enough to
change the priority.** Run 45511013199 reached stage 10 and decoded
mini-librispeech's `dev_clean_2` with k2 against the 43,263,880-arc
`TLG`: **900 of 1,089 utterances in 4h16m48s**, which is 17.1 seconds an
utterance, and the run was cancelled at the 350-minute ceiling before it
finished. Kaldi's stage 7 did the whole 1,089 with `decode-faster` at
`nj=8`, and stages 6 to 9 together fit in the twelve minutes between the
end of training and the start of stage 10. Building the graph is not the
problem -- `build_decoding_graph` takes 12.2s and the whole stage-10
chain from lexicon to graph takes 35s. The *search* is, and it is being
run against a graph 3.36x the size of the one Kaldi's decoder loads.
So minimisation stops being a tidiness question: **mini-librispeech
cannot be decoded with k2 inside a CI run as things stand**, and that
blocks the comparison stage 10 exists to make. Two things are worth
separating before anything is optimised, because they are not the same
fix: the graph is larger than it needs to be (minimisation, epsilon-pair
merging), and the search is run one utterance at a time where Kaldi's
runs eight jobs. The second is the cheaper to try, and it is already
half done: `decode` takes a batch `(N, T, C)` and
`intersect_dense_pruned` is built for one, but `decode_archive` called
it with `scores.unsqueeze(0)` per utterance, so the batch dimension was
always 1. (It is `decode_archive`, not `decode_many`, which this entry
named for a while.) Neither is measured against the other yet, and the
order to measure them in is batching first, since it needs no new graph
operation.
**The batching is done now, and what it cannot yet claim is the
speedup.** `decode_archive` takes a `batch_size`, pads each batch to its
longest utterance and gives k2 one call per batch; `run/decode_k2.py`
defaults it to **8**, which is both what makes stage 10 plausible and
what `decode_faster.sh` runs at `nj=8`, so the two decoders stay
comparable. The padding is **not searched** -- each utterance carries
its own frame count into k2's segments -- so mixing lengths in a batch
costs tensor memory and no search time. What it costs is the isolation
that was the original reason for one at a time: an utterance exhausting
memory now takes its batch with it, though the shape and token-count
checks still name the offending utterance, because they run before
anything is batched.
The tests pin what a batch can get *wrong*, not what it saves: that the
answers do not depend on how the utterances were grouped, that a short
utterance's padding is not decoded as audio -- mutation-verified by
passing the padded length, which breaks exactly those two tests -- and
that the search is called once per batch rather than once per utterance,
counted rather than timed. **None of that is the measurement, and the
measurement needs a trained model**: stage 10 runs only after stage 5
onward, so the 17.1s an utterance can be compared with a batched figure
only by a full mini-librispeech run of three to five hours. Until that
run exists, treat this as a change of the right shape with an unmeasured
effect -- and note that CI decodes on the **CPU**, where k2's gain from
a batch is a question rather than a given.
**That question is answered now, and the answer is 2.65x.** Run
45715720923 decoded with `batch_size=8` against the same 43,263,880-arc
`TLG` on the same runner class and the same CPU: **600 utterances in
1h04m35s, which is 6.46 seconds each**, against the unbatched 17.1. So a
full 1,089 would take 1h57m where it had taken an extrapolated five
hours, and batching is the cheaper of the two fixes by a wide margin.
Three things it does not settle. **The rate is not flat** — the six
progress lines give 5.12, 4.93, 5.98, 5.81, 9.67 and 7.13 seconds an
utterance, so the last third cost nearly twice the first, and whether
that is utterance length or something accumulating is unmeasured.
**Kaldi is still 19x faster**: its stage 7 did the whole 1,089 in
**6m10s** at `nj=8`, against a graph 3.36x smaller, so minimisation and
epsilon-pair merging remain on the table rather than discharged by this.
And **the comparison stage 10 exists for is still not made** — that run
was cancelled at the ceiling having reached 600 of 1,089, so there is a
Kaldi WER and no k2 WER, which is the second time in a row that the
measurement was lost to training rather than to decoding.
**It was lost a third time, and that is what settled the diagnosis.** Run
45918000128 ran four epochs instead of eight and was **SIGKILLed in stage
10 with 1,000 of 1,089 utterances decoded**, 321 minutes into a 350-minute
budget — so it had the time and not the memory. The decoder's resident size
over the whole stage does **not** trend upward: 354 samples, min 4,236MiB,
median 7,468, p90 10,347, max **14,988**, oscillating between about 5 and
10GiB from the first minute. So that was a per-batch peak rather than a
leak, it came within **231MiB** of death at 05:04 and survived, and at
06:03 it did not. Kaldi scored the same four-epoch checkpoint at **68.1%**
(32.2 correct, 25.1 sub, **42.6 del**, 0.4 ins), against 49.7% at eight
epochs; neither is a ledger entry.

**The 19x was never k2's CPU implementation. It was the graph, and the
answer is a decoder rather than a smaller graph.** Three measurements in
sequence, each of which killed a plausible fix:

- **The two pruning knobs do nothing.** `output_beam` 8 to 2 is worth
  **-0.7%** and `max_active` 10000 to 5000 is worth **9%**, on the real
  43,263,880-arc `TLG` at 1,100 frames. There is no setting of them that
  closes a factor of nineteen, and `output_beam` was the one with a
  reason to work, being k2's lattice beam where `decode-faster` keeps no
  lattice at all.
- **Keeping the language model's back-off arcs as epsilons does nothing
  either.** That was the hypothesis with the best story — `decode-faster`
  has `ProcessNonemitting` and ours cannot, so `compose_lg` must call
  `remove_epsilon`, which expands a back-off arc into one arc per
  reachable word. Built and measured: **43,611,556 arcs against
  43,263,880**, with 352 states still holding 51.5% of them. Costs 12%,
  not 8x. The entry below already said as much and it was still worth
  building to be sure.
- **The out-degree the search actually meets is 168.** Not the graph's own
  mean of 9.31, and not Kaldi's 3.66. Profiling one utterance: a mean of
  2,012 active states a frame and **338,909 candidate arcs**, peaking at
  4.2 million. State 0 carries **208,941 arcs over 106 distinct input
  labels** — 1,950 parallel arcs per label — and **366 states like it hold
  52.5% of the whole graph**. They are the word-boundary states, and the
  cause is `make_lexicon_fst.py`'s flower: a chain per pronunciation, so
  the loop state has one arc per entry. `L_disambig` has a max out-degree
  of 206,525 and `G` of 200,002 before anything is composed. Only
  determinisation fixes that, and `k2.determinize` costs 56 minutes and
  returns 3.4x the arcs. Distinct `(state, label)` pairs number
  **13,846,519 of 43,263,880**, so a determinised graph would be about
  32% of this one — which is Kaldi's 12.88M, confirming the diagnosis from
  the other side.

So `BenNevis/decode/viterbi.py` is Kaldi's `FasterDecoder` written in torch
tensor operations, and **label factoring** gets most of what
determinisation would without a subset construction: where a state has
*k* > 1 arcs sharing an input label, they become one emitting arc into a
new state carrying the group's minimum, plus *k* non-emitting arcs
carrying the residuals. Exact, because `min + (w - min) == w`, and the
surviving token set is identical — a token at the new state costs the
group's minimum, so it survives exactly when a member would have, and the
non-emitting pass then prices each member under the same cutoff. What it
buys is that those *k* arcs are reached only once the label has survived
the beam **with its acoustic score applied**, and at a word boundary a
handful of 106 first phones are acoustically plausible in a given frame.

| search | ms a frame | WER |
| --- | --- | --- |
| `intersect_dense_pruned`, search 20 / output 8 | 8.60 | 41.0% |
| the same, `output_beam` 2 | 8.66 | 41.0% |
| the same, `max_active` 5000 | 7.86 | 39.5% |
| token passing, **no** factoring, beam 16 | 4.90 | 45.0% |
| token passing, factored, beam 20 / max_active 7000 | **0.98** | 41.0% |
| token passing, factored, beam 32 / max_active 5000 | 3.38 | 38.0% |

Candidate arcs a frame: **338,909 before, 12,737 emitting plus 10,742
non-emitting after** — against Kaldi's own ~18,300. So at equal WER this
is **6.4x** k2's search, and at Kaldi's own beam of 32 it is 2.4x faster
*and* more accurate. Memory is the other half: the `SearchGraph` holds
**934MiB** against the source FSA's 1,101, and the only thing allocated
per utterance is the back-pointer table, 91MiB at 1,500 frames and
`max_active` 7000 — where `intersect_dense_pruned` wanted 14,988.

Four things are worth keeping in view.
**The factoring threshold is a memory knob and nothing else.** Thresholds
2, 4, 8 and 16 gave the same WER and the same substitution, deletion and
insertion counts to the error on the real graph; 8 is the default because
at 8 only 100,141 new states cover 55.2% of the arcs and the arc count
grows 0.2%, where at 2 it takes 2,848,972 states to cover 74.9% and costs
6.6%.
**The correctness standard here is an oracle, not an agreement.**
`k2.intersect_dense` is exhaustive and `k2.shortest_path` exact, so on a
graph small enough to intersect the best path is known: 293 random graphs
at three thresholds each agree on **both the cost and the word sequence**.
That is a stronger standard than `test_decoder.py` holds
`intersect_dense_pruned` to, which is only fair, since that module is
being compared with itself.
**`--nj` matters and threads do not.** Four torch threads against one was
measured at **1.44x** on tensors of ten thousand elements, where four
processes are 3.3x — so `decode_shards` forks, which also means the
children share the 934MiB graph by copy-on-write. `share_memory_()` would
work and is deliberately not used: it needs `/dev/shm`, 64MB inside
Docker by default, and the nightly runs the recipe inside Docker. Every
`nj` from 1 to 8 gave byte-identical hypotheses, which is what makes the
flag safe.
**The remaining gap is still the graph, and the next cheap step is
measured.** At beam 32 the non-emitting pass **evaluates 58,234 arcs a
frame and keeps 15,358** — 26.4%. Each group's residuals are
non-negative and already sorted, so a `searchsorted` against
`cutoff - cost` would expand only the prefix within the beam and cut that
3.8x. After that the honest remainder is determinisation: Kaldi evaluates
~18,300 arcs a frame where this evaluates 56,416 at the same beam, which
is the 3x the flower still costs.

**And the comparison stage 10 exists for is finally made.** Run
46049745072, four epochs of `ctc` on master, all stages, success:

| | Kaldi `decode-faster` | Python + token passing |
| --- | --- | --- |
| WER | 67.6% | **65.96%** |
| sub / del / ins | 25.2 / 42.2 / 0.3 | 26.1 / **39.7** / 0.15 |
| utterances | 1,089 | **1,089** |
| wall time at nj=8 | **8m46s** | 29m21s |
| peak decoder RSS | — | **1,818 MiB** |

So on the same checkpoint the Python lane is **1.6 points better**, and
the shape of the difference is the interesting part: it **deletes less**
— 39.7 against 42.2 — and substitutes slightly more. Two plausible
causes, neither measured: our graph keeps full precision where
`fstminimizeencoded` quantises every arc to 1/1024, and the two searches
prune differently. It is **3.35x slower** rather than the 29x the k2
route was, and it peaks at **1,818 MiB against the 14,988 that SIGKILLed
k2** — which is why this run finished at all.
Four things to hold onto. The run was **slow throughout**, 35.5 minutes
an epoch, so the 8m46s is this runner's `decode-faster` and not the
6m10s recorded earlier on a faster one; the ratio is the comparable
figure, not either absolute. **Neither WER is a ledger entry** — four
epochs is a deliberately undertrained model, 42% deletions, and
`tests/golden/wer/` still has no mini-librispeech file. The 67.6% here
against 68.1% on run 45918000128 is the same configuration twice, which
is a useful consistency check on the Kaldi side. And the remaining 3.35x
is still the flower: Kaldi evaluates some 18,300 arcs a frame where this
evaluates more, which only determinisation closes.

**All of that is done, and one of the three was a defect rather than an
optimisation.** Profiling the shipped decoder rather than theorising about
it found, in order of what it was worth:

- **`max_active` was being applied to the wrong set.** `GetCutoff` runs on
  `toks_` at the *start* of a frame, so Kaldi's cap bounds the token list
  **after** `ProcessNonemitting` has added to it. This capped the emitting
  candidates instead, and with factoring that is not a detail: the
  emitting pass left 3,837 tokens, the closure took that to **18,038**,
  and nothing capped them — so `--max-active 5000` was admitting 3.6
  times its own limit. Fixing it took the emitting arcs from 56,984 a
  frame to **13,382**. It also means `max_active` now means what Kaldi's
  does, which matters more than the speed.
- **`GetCutoff` returns two numbers and only one was being used.** The
  other is `adaptive_beam`, which `ProcessEmitting` prunes the next
  frame's candidates with, at `best_new + adaptive_beam`: tighter by
  `beam_delta` when `max_active` bound, looser when `min_active` did.
  Splitting them makes `min_active` inert, which is how this was found.
- **The closure expanded every member of every group it reached.** The
  residuals are non-negative and now stored *sorted*, so one
  `searchsorted` against a state-major quantised key gives the prefix that
  can be within the cutoff: 162,533 arcs a frame became **18,912**. The
  key is quantised coarsely and rounded outwards so the prefix is a
  superset, and the exact float comparison still decides.
- **The second non-emitting round could never add anything.** The states
  factoring introduces stay active, so re-expanding the whole token list
  repeated work guaranteed to lose recombination — 1,670 expansions for
  1,092 frames, of which 578 found nothing. A frontier of what improved
  fixes it, which is what `ProcessNonemitting`'s `queue_` is.
- Two of three `repeat_interleave`s in the ragged expansion are a gather,
  since `base - offset` is one value per token. Worth 10%.

| beam | max_active | ms a frame | s an utterance | WER |
| --- | --- | --- | --- | --- |
| 32 | 5000 | 1.70 | 1.02 | 38.0% |
| **24** | 5000 | **1.00** | 0.60 | **38.0%** |
| 20 | 7000 | 0.69 | 0.41 | 41.0% |
| 16 | 7000 | 0.47 | 0.28 | 46.5% |

So **beam 32 went from 3.38 to 1.70 ms a frame with the WER unchanged**,
and `--nj 8` does the full 1,089 utterances in **six minutes** against
Kaldi's 6m10s on a CI runner — which is the first time the two are the
same order of magnitude. Against the original k2 search it is 8.60 ms a
frame to 1.70 at a better WER.
**Beam 24 looks free and the default has not been changed to it.** It
gives the same WER as 32 at 1.7x the speed and lands at 14,012 candidate
arcs a frame, *below* Kaldi's ~18,300 — but that is measured on
calibrated synthetic acoustics, and tuning a default on those is the
thing this file warns about everywhere else. The real run decides it.
**And the profile says where that extra work goes: the non-emitting
closure.** With the posteriors in hand the decoder was profiled on the
real 43,263,880-arc graph against synthetic acoustics *peaked on a path
the graph really accepts* -- peaking on a random token per frame is not a
calibrated model but noise, and measures 69,689 active tokens at
`max_active` 5000, which is how that mistake announces itself. Sweeping
how confident the acoustics are, at beam 32 and `max_active` 5000:

| lead over the runner-up | ms a frame | closure tokens | capped | non-emitting arcs |
| --- | --- | --- | --- | --- |
| 13.1 nats | 2.17 | 36,088 | 2,841 | 39,406 |
| 9.1 | **1.91** | 29,490 | 2,753 | 34,401 |
| 5.1 | 5.44 | 67,845 | 4,678 | 150,912 |
| 3.1 | 9.55 | 74,413 | 4,478 | 358,832 |
| 1.2 | **21.76** | 75,240 | 4,554 | **992,128** |
| 0.4 | 22.09 | 59,263 | 4,766 | 1,009,490 |

So **11x in time as the posteriors flatten**, and the non-emitting pass
grows **30x** where the emitting pass grows 7x. The capped token count
barely moves, which is the finding: `max_active` works on the closure's
*output* and nothing bounds the closure that produces it. The closure
grows the token list to some 74,000 and the frame's own cap then keeps
4,570, so **94% of what it expands dies in the same frame**.
That is our regime rather than a corner. A 46% to 66% WER model has flat
posteriors by construction, so the recipe decodes at the bottom of that
table and the beam figures above were taken near the top.
**`ProcessNonemitting` is handed the emitting cutoff in Kaldi too**, and
it does not blow up there because a determinised graph has few epsilon
arcs. Ours has **23.8 million**, because label factoring puts a
non-emitting arc behind every group it makes -- which is the flower's
out-degree arriving in a second place once determinisation is skipped.
**So the closure wants its own beam, and pruning it is sound rather than
a trick**: a residual is non-negative, so nothing a token reaches is
cheaper than the token, and a token already dearer than
`best + closure_beam` cannot produce anything that is not. Measured on
the same synthetic acoustics, over twelve utterances at three sharpness
levels:

| | shipped | closure beam 24 | closure beam 16 |
| --- | --- | --- | --- |
| lead 9.1 | 3.35 ms | 2.04 ms | 0.80 ms |
| lead 3.1 | 10.78 | 4.28 | 2.27 |
| lead 1.2 | 18.50 | 8.30 | 3.09 |
| identical words | -- | **12 of 12** | 11 of 12 |

Those are synthetic acoustics and twelve utterances. **Beam 24 is the
shipped default now**, on 1,089 real ones that agree to the byte -- see
the entry further down, which also says why the class's default stays
unbounded.

**The decode of a fixed checkpoint is not reproducible across runs,
and that invalidates an assumption every WER comparison in this file
rests on.** Four decodes of **one** checkpoint -- the released
`models/mini-librispeech-ctc-ep8`, epoch 8, validation 1.8480612204191 --
on the same corpus, the same 43,263,880-arc graph and the same closure
beam of 24:

| run | code | CPU | search | WER |
| --- | --- | --- | --- | --- |
| 46313131471 | pre-#142 | Intel Xeon 6975P-C | 658.7s | 47.52% |
| 46766812327 | master | AMD EPYC 9V74 | **265.2s** | 47.38% |
| 46771339464 | master less #157 | AMD EPYC 7763 | -- | 47.29% |
| 46794600071 | **master** | **AMD EPYC 9V74** | **261.0s** | 47.47% |

**The last two are the same code on the same processor model and differ
by 17 word errors.** So the spread is not the microarchitecture, not the
commit and not `--nj`: the decode simply does not repeat. Four readings
span **0.23 points**, 46 word errors of 20,138.
**What this file already said is true and narrower than it reads.**
"the decode is deterministic given a checkpoint -- every `nj` from 1 to 8
gives byte-identical hypotheses" holds *within* a run, and that is how it
was measured. It was then relied on *across* runs, which is a different
claim and is false.
**The cause is not established and the candidates are known.** The
features are deterministic under `--dither=0`, CMVN is bit-exact, and
`OMP_NUM_THREADS=1` in the decode job, so the obvious sources are
excluded. What is left, in the order worth testing: **the graph's arc
order**, since `_recombine` breaks a tie by smallest arc index and this
file already records that 50,129 of mini-librispeech's entries share a
pronunciation -- so a different arc order spells a different word at
equal cost, which is exactly a handful of substitutions and no change in
the path's cost; and the posteriors, if any kernel in the encoder's
forward pass reduces in a non-deterministic order. The arc counts are
identical across all four runs, which rules out a different graph but
not a differently *ordered* one.
**Two consequences, and the second is the one that matters.** A decoder
change can no longer be validated by WER equality across runs -- only by
timing, or by decoding twice in one job as stage 10's closure-beam sweep
already does, which is the only comparison in this project that was ever
immune to this. And **the mini-librispeech ledger's 0.96-point spread
has part of its explanation back**: 46.56, 47.21 and 47.52 were read as
training variation, then training turned out bit-reproducible and the
spread lost its cause; 0.23 points of it is the decode, measured here,
and the rest is still open.
**This is also what exonerated #157.** Its 1.70x was claimed
bit-identical, and the first real-graph run came out 0.14 points from
the figure on record -- which looked like the claim failing at scale. The
experiment that settled it was repeating **master unchanged**, not
reasoning about the diff: identical code moved further than the change
had. The lesson is the one this file keeps paying for from the other
direction -- *a difference between two runs is not evidence about what
changed between them until the same run has been repeated.*

**And the cause is found: it is not the arc order, it is that dropout
was on at decode time.** `BenNevis/models/rnnp.py` called
`F.dropout(xs_pad, p=self.dropout)` between its projection layers, and
`torch.nn.functional.dropout`'s signature is
`(input, p=0.5, training=True, inplace=False)` -- the functional form
**never consults the calling module's mode**, so `training` defaults to
True and stays True. `Trainer._predict_batch` does the right thing
twice, `model.eval()` and `torch.inference_mode()`, and neither has any
bearing on it. So every prediction this project has ever made ran with
10% of the encoder's inter-layer activations zeroed and the rest scaled
by 1/0.9, drawn afresh each run. Measured on a three-layer encoder: two
identical eval-mode forwards of one utterance differ by **0.0185**, and
are bit-identical once `training=self.training` is passed. It is the
only `F.dropout` in the package.
**The arc order was ruled out for free, and `decode-faster` is what did
it.** Its hypotheses move across runs too and it reads Kaldi's
`TLG.fst`, never our k2 graph -- so whatever moves cannot be our arc
order. The capture manifests for the two runs on the same processor
model then agree on **37,220 of 37,222 leaves**: every feature
statistic, every raw statistic, every FST and graph digest, every lang
table. The two that differ are the capture date and `hyp.wrd.trn`.
Identical features, identical graph, a deterministic C++ decoder,
different words -- which leaves only the posteriors, and no graph
hypothesis can survive that.
**The spread was near-total cancellation, which is why it looked small.**
Between those two runs `decode-faster` changes its words on **766 of
1,089** utterances, and of the 323 that keep their words **all 323**
shift their per-utterance likelihood -- min 3.50e-05, median 6.71e-03,
max 4.03e-02 nats a frame. Its overall figure reads -0.538362,
-0.537909 and -0.537174 over an identical 37,597 frames. So 46 word
errors of 20,138 was the residue of three quarters of the test set
moving.
**And "training is bit-reproducible across runners" was really
"training is seeded".** `run/train.py:234` calls `setup_seed(1368)` and
`run/predict.py` seeds **nothing** -- so training and validation
repeated their dropout draws across runs and runners, which is the
six-decimal validation-loss agreement recorded above, while every
prediction drew fresh masks. The one lane with no seed is the one whose
output moved, and the entry that read the agreement as reproducibility
was reading a seed.
**What it does to the record, which is the expensive part.** Every WER
in both ledgers was measured with dropout on, so the fix should
*improve* every reading: gates are ceilings and nothing fails, but
`measured_wer`, the 0.96-point mini-librispeech spread and the
three-reading rule behind yesno's two tightened gates are all anchored
to a quantity that no longer exists. Every validation loss on record is
a dropout-on figure too, including the epoch-8 turnover that chose
eight epochs and `best.pt` -- self-consistent because seeded, so it was
a usable selection signal, but not the quantity it was read as. The
re-anchoring is a fresh reading rather than an edit to the old numbers,
which is this file's own rule.
**`_valid_batch` and `_test_batch` are affected identically**, and the
SpecAugment entry above argues that being "a no-op outside `training`
is what keeps the validation loss comparable across epochs" -- the
exact property dropout was violating next door, in the same
`_compute_loss` path, while that reasoning was being written down.
**The test is the shape the defect demanded.**
`tests/models/test_rnnp_dropout.py` asserts that two eval-mode forwards
are bit-identical and that two *training*-mode forwards are not, so a
fix that deletes the call rather than conditioning it fails; three of
its five fail against the shipped code. Nothing could have caught this
by reading the call site, because the call site looks correct -- the
default is in the callee.

**And the fix is measured on both decoders, on one checkpoint, with the
decode now byte-reproducible.** Two identical decode-only dispatches of
the released `models/mini-librispeech-ctc-ep8` -- runs **46875712189**
and **46875768300**, the first on an AMD EPYC 7763 and the second on an
AMD EPYC **9V74**:

| | dropout on | dropout off | gain |
| --- | --- | --- | --- |
| our search | 47.52% | **46.56%** | 0.96 points |
| sub / del / ins | 5,322 / 4,085 / 163 | 5,295 / **3,913** / 168 | |
| `decode-faster` | 49.7% | **48.5%** | 1.2 points |

That is the cleanest statement of what the defect cost, because the
47.52% reading is **the same `best.pt`** -- run 46313131471's, which is
what was published -- so nothing but the dropout differs. 194 word
errors of 20,138 recovered by passing one argument, and the deletions
are again where it moves. **`decode-faster` improving by 1.2 points is
the independent half**: it reads the posteriors and never sees our
graph, so that gain cannot be anything of ours.
**The reproducibility claim passed a stronger test than was set.** The
plan was one machine twice; the two runs landed on different processor
models and **both decoders' hypotheses are byte-identical** -- md5
`642d4cc7…` for our search and `eb9dfbeb…` for `decode-faster`, in both
runs -- where before the fix two runs on the *same* processor model
differed on 766 of 1,089 utterances.
**The residual is the known cross-microarchitecture feature noise and
not dropout**, and it is worth recording because it is what honest
success looks like here: of the 1,089 per-utterance likelihoods
`decode-faster` prints, **100 still differ**, at a median of 1e-6 --
the printing resolution -- and a maximum of 9.2e-05, against *all* 323
comparable utterances shifting at a median of 6.71e-03 before. Two
orders of magnitude smaller, and **within one vendor** it moves no
word. The overall figure is -0.537919 over an identical 37,597 frames
in both.
**That claim is narrowed now, and crossing the vendors moves exactly
one word.** Both runs above were AMD -- an EPYC 7763 and an EPYC 9V74
-- so "it moves no word" was established within one vendor and read as
though it held across processors generally. Three decode-only readings
of the 60-epoch conformer, one published checkpoint, the same `tgmed`
grammar and the same decoder:

| run | code | CPU | WER | errors | sub / del / ins |
| --- | --- | --- | --- | --- | --- |
| 48480845413 | pre-#208, two invocations | **Intel** Xeon 6973P-C | 30.05% | 6,052 | 4,255 / 1,450 / 347 |
| 48913923284 | master, **one invocation** | AMD EPYC 9V74 | 30.06% | 6,053 | 4,256 / 1,450 / 347 |
| 48919620730 | pre-#208, two invocations | AMD EPYC 9V74 | **30.06%** | 6,053 | 4,256 / 1,450 / 347 |

So one substitution of 20,138 moves between Intel and AMD, with the
deletions and insertions untouched -- which is the residual above, a
median of 1e-6 and a maximum of 9.2e-05, shown to be just able to flip
a word. **The honest statement is "it moves no word within one
vendor", and across vendors a reading carries about plus or minus one.**
**The third run is a control and is the reason any of this is
attributable.** #208 collapsed the decode job's two `run.sh`
invocations into one, and the first reading of the collapsed job came
out one word from the figure on record -- so the refactor was the
obvious suspect. Holding the code old and the processor the same
reproduces the collapsed job's four numbers to the digit, which
exonerates the collapse outright. That is this file's own rule twice
over: *a difference between two runs is not evidence about what
changed between them until the same run has been repeated*, and a
ratio or a residual is only attributable once something is held still.
**It bears on the topology zoo's eight readings**, which were each
taken on whichever runner the dispatch landed on, so each carries that
same plus or minus one word. It changes no conclusion there -- the gaps
are 9.9 to 23.8 points and the ends are 23.8 apart -- but the `ctc`
row's 30.05% is an Intel reading rather than a constant, and the two
AMD readings of that same checkpoint are 30.06%.
**A decode-only pair cannot measure what the old readings measured, and
the ledger says so rather than papering over it.** `measured_wer` is
re-anchored to 46.56% and the three dropout-on readings move to
`superseded_runs` -- *not* into `other_runs`, because `spread` is
derived from that list and mixing a dropout-on with a dropout-off
reading would make the spread a measurement of the fix. So `spread` is
now 0.00 points over two runs, which is the statement that **the decode
repeats**, and is not the 0.96 points the old field described, which
included training. Training variation under the fix is **unmeasured**.
**`max_wer` was therefore deliberately not tightened**, and this is the
decision in the re-anchoring most likely to look like laziness. A gate
sized to a 0.00 decode spread would fail the first nightly that trains
its own checkpoint. What tightens it is two end-to-end runs on master,
which measure the quantity the gate actually gates. Note also that
`test_the_gate_covers_the_spread_it_recorded` is satisfied **trivially**
while the spread is 0.00, so it is not protecting the gate at present --
a derived check can stop meaning anything when the thing it derives
from changes meaning, which is this file's stale-assertion shape arriving
in a ledger rather than in a test.
**Two coincidences to refuse.** The new anchor's 9,376 word errors are
*exactly* the superseded first reading's, from run 46100161743 -- a
different checkpoint, and the splits differ, 5,295/3,913 against
5,359/3,849. Reading that as a reproduction would be the `9376` version
of the vendor rule. And 46.56% is likewise that reading's WER to two
decimals, for the same reason and no other.
**The schema had to change, because a decode-only reading has no loss
curve**, and the alternative was worse than extending it: an entry that
copied the checkpoint's curve would read as that run's own measurement.
A `decode_only` run in `other_runs` is now **required** to name its
`checkpoint` and **forbidden** to carry a `valid_loss`, the anchor's
`checkpoint` must be a release URL rather than a seven-day artefact, and
`superseded_runs` is gated rather than left as data nothing reads: every
reading in it must be at or above the anchor on *both* decoders, which
is the claim the re-anchoring rests on, asserted instead of written
down. All four are mutation-verified. The `training` block is now
explicitly the **checkpoint's** curve, and every loss in it is a
dropout-on figure, `_valid_batch` having been affected identically -- a
usable signal for choosing `best.pt`, training being seeded, but not the
quantity it was read as. A dropout-off curve needs a fresh training run.

**And the recipe is tuned now: 46.56% to 35.22%, measured in CI on a
published checkpoint.** Six GPU experiments on Kaggle, one change each
where it could be isolated:

| | change | WER |
| --- | --- | --- |
| baseline | the shipped recipe, 8 epochs | 46.56% |
| 1 | lr 1e-3, unstabilised | **94.83%** |
| 2a | 30 epochs, lr 1e-4 | 44.10% |
| 2b | lr 3e-4 + `grad_max_norm` 5.0 + `accum_grad_steps` 4 | 43.43% |
| 5 | 2b with dropout 0.3 | 44.08% |
| 3 | 2b with **SpecAugment** | 37.76% |
| 6 | 3 with 60 epochs | **35.22%** |
| 7 | 6 decoded with `tgmed` | **33.95%** |
| 8 | **the conformer**, 60 epochs, warmup 500 | **31.77%** |
| 9 | 7 with a **third time mask**, `rnnp` | **32.87%** |
| 4b | the transformer encoder | 95.71% |
| -- | 6 with three-fold speed perturbation | 40.50% |

**The first hypothesis was wrong and wrong in the opposite direction,
which is the useful part.** `lr: 1e-4` with 894 steps an epoch looked an
order of magnitude too low; raising it to 1e-3 **collapsed the model to
near-all-blank**, its validation loss bottoming at 4.18 in epoch 4 and
diverging where the lower rate reached 1.85. The reasoning had ignored
the setup: batches hold about 2.5 utterances and the recipe set no
`grad_max_norm` at all. With a norm cap of 5 and four accumulation steps
the rate *is* worth something -- 43.43% against 44.10% -- so **the rate
and the stabilisers are inseparable and the configuration says so.**

**SpecAugment is the lever, it was already written, and nothing had ever
measured it.** Its own config comment predicted this -- "the regulariser
most likely to move a 66% WER on five hours of audio" -- and switching
it on is worth **5.67 points** in one change. Two things about it matter
more than the number.
**It changed the regime rather than the score.** Without it the
validation minimum is epoch 7 and the next 23 epochs make the model
worse; with it the minimum is epoch 47 of 60. So "more epochs" went from
harmful to useful, and the two readings that look like they disagree --
30 epochs at 37.76% and 60 at 35.22% -- are the same finding.
**Its validation loss is worse and its WER is far better**: 2.4141
against 1.767, for 5.67 points less error. SpecAugment is a no-op
outside `training`, so this is not a masked measurement -- the model is
genuinely less peaked and less blank-dominant, which is what the WFST
decode rewards, and deletions fall from 3,600 to 2,574. **Selecting on
validation loss would have discarded the best model this recipe has
produced**, which is the sharpest instance yet of this file's own
warning that the two do not move together.
**Dropout is not a substitute, and it was measured rather than
assumed**: 0.1 to 0.3 scored 44.08% against the 43.43% it was meant to
improve, moving the validation minimum by one epoch where SpecAugment
moved it by eighteen. There is no case for stacking them.

**And the widths *were* worth tuning after all: a third time mask is
1.08 points.** The entry above records the settings as untuned -- "the
first setting tried is the one that gave 37.76%" -- and the obvious
thing to raise was `max_time_mask_ratio`, 0.2 against the paper's
p=1.0. **Checking first saved the run**: 0.2 of this corpus's mean
1,185 frames is 237, so `time_mask_width: 100` is what binds on a
typical utterance and the ratio only acts below 500 frames. We were
already *exactly* at the paper's most aggressive published policy for
LibriSpeech -- LD, F=27, mF=2, T=100, mT=2 -- which was tuned for 100
to 960 hours against this corpus's five.
So the axis pushed was the one the paper itself varies between LB and
LD, the mask **count**, and `num_time_masks: 3` gives:

| `rnnp`, tgmed | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| 2 time masks | 33.95% | 4,329 | 2,257 | 250 |
| **3 time masks** | **32.87%** | 4,518 | **1,771** | 331 |

Deletions down 486, substitutions up 189 -- the same signature as the
conformer's win and as every comparison where our search beats
`decode-faster`.
**Its validation loss is 2.5006 against the anchor's 2.4141, and that
is the SpecAugment lesson reproducing itself.** This file already says
selecting on validation loss would have discarded the best model the
recipe had produced; here the same trap, in the same direction, on the
same knob, for 1.08 points. **A regulariser's validation loss is not a
preview of its WER on this corpus** -- it is close to anti-correlated,
and the ledger gating WER is what makes that safe.
**The default is unchanged for now, and deliberately.** The conformer
beats `rnnp` by 3.45 points and the two levers look additive, so
changing `num_time_masks` here would re-anchor the ledger on an
encoder about to stop being the default -- two re-anchorings where one
will do. The reading is recorded; the change waits for a run that
measures both.
Measured for free, which is worth noting as a method: the run died in
its scoring decode on #178's defect, so the checkpoint was published as
a release asset and **CI decoded it at no GPU cost**. That is the lane
`checkpoint_url` was built for, used in anger for the first time.

**That run exists now, and the two levers are not additive: on the
conformer the third time mask is worth nothing.** CI run 48498839956
decoded the 60-epoch conformer with `num_time_masks: 3` against the
60-epoch conformer with 2, same grammar, same decoder, same epoch
count:

| conformer, 60 epochs, tgmed | WER | sub | del | ins | best valid |
| --- | --- | --- | --- | --- | --- |
| 2 time masks | **30.05%** | 4,255 | 1,450 | 347 | 2.3407 |
| 3 time masks | 30.13% | 4,278 | **1,410** | 380 | 2.4771 |

**16 word errors of 20,138 apart**, in the wrong direction, where on
`rnnp` the same change was worth 1.08 points.
**That is 0.08 points against a training spread measured at 1.26, so it
is not a reading at all** -- see the spread entry above. The paragraph
below hedged this as "16 errors is far inside any spread this corpus has
measured" while the spread was unmeasured, which was the right caution
with nothing behind it; there is something behind it now, and the
honest statement is **no measurable difference** rather than 0.08 points
worse. The *conclusion* stands for a different reason: `num_time_masks`
stays at 2 because nothing argues for changing it, not because 3 was
shown to be worse. So `num_time_masks`
stays at 2 and the question is closed rather than deferred -- and the
entry above, which recorded the reading and said the change "waits for
a run that measures both", was right to wait: had the default been
changed on the `rnnp` reading it would now have to be changed back.
**The reason is the one this file keeps arriving at from different
directions.** The third mask bought 486 deletions on `rnnp`, taking
2,257 to 1,771 -- and the conformer's are **1,450 before the mask is
added**. There is no blank preference left for a regulariser to
correct, so it corrects nothing and costs a little in substitutions
and insertions. Identical in shape to our search's margin over
`decode-faster` narrowing from 2.65 points to 0.55 on the same
encoder change, and to the acoustic-scale sweep being "a symptom
rather than a knob": **a lever that only helps a blank-dominant model
stops being a lever once the model is not one.** That is now three
separate knobs with the same story, which is a property of this
corpus's regime rather than of any one of them.
Two honest limits on it. **16 errors is far inside any spread this
corpus has measured**, and mini-librispeech's training spread under
the dropout fix is unmeasured, so the finding is "nothing measurable"
rather than "0.08 points worse". And the two runs are different
commits -- the 3-mask run predates #200 -- though nothing between them
touches training, which is the same argument the GPU lane's
equivalence claim rests on.
**The validation losses are 2.4771 against 2.3407 for the same WER**,
which is the regulariser-loss lesson a third time: 0.136 nats of
difference and 16 word errors. On this corpus a validation loss is not
a preview of a WER even when the WERs are the same.

**The attention encoder lost badly, and the honest reading is narrower
than the number.** 95.71%, with its best model at 2.807 nats against
rnnp's 1.767. But it ran under the BLSTM's optimiser settings and
**`Trainer` has no warmup scheduler**, which a transformer effectively
requires -- so this measures "attention under settings tuned for an
LSTM", not attention. Writing a conformer would meet the same wall for
the same reason, which is the argument for doing the cheap
configuration-only test first: an hour of GPU answered what a few
hundred lines of new encoder would have answered no better.
Worth knowing: **`BenNevis/models/conformer.py` was an empty file** when
that experiment was run, and the layout table at the top of this document
claimed a conformer existed for however long it had been there. Nothing
imported it and no recipe configured it. **It is an implementation now --
see the conformer entry below.**

**Whisper is gone, and it is a decision by the author rather than a
consequence of the tuning above.** `BenNevis/models/whisper.py`, the
`whisper` extra in `pyproject.toml`, the `pip install openai-whisper`
in `tools/create_env.sh` and the README, and
`egs/librispeech/asr1/conf/{model/whisper.*.yaml,opts/whisper.yaml}` are
all deleted: finetuning a pretrained Whisper encoder is not a direction
this project will take again, and the encoders it does want -- the
transformer and the conformer -- are to be implemented on their own
terms rather than against that one's internals.
Three things it takes with it, and the second is the one worth
remembering.
**The input-width exemption closes by subtraction.**
`tests/utils/test_input_width.py` exempted `WhisperModel` from naming a
width and recorded, in the exemption itself, that this was a real gap --
the model read a feature archive while declaring neither `idim` nor
`n_mels`, so an 83-dimensional corpus would have failed inside its
convolution rather than at a check. The gap is closed because the model
is gone, which is not the same as having been fixed, and the remaining
exemption is `Wav2Vec2Model` alone -- a model that takes the waveform
and so genuinely has no feature width.
**The pitch entry's claim that `whisper` "never touches fbank at all"
was wrong**, and the two entries were in the same file contradicting
each other for as long as both existed: one said the encoder read a
feature archive like anything else, the other used it as an example of
an encoder that does not. The surviving half, `wav2vec2`, is true.
**And `tests/utils/test_nets.py`'s import test changes meaning rather
than retiring.** It was written to pin a *fix* -- `sinusoids` moved out
of `whisper.py` so that `models/transformer.py` need not import a
package it has no relationship to -- and with the package no longer an
extra of this project it becomes the guard against the dependency
returning. That is the shape this file prescribes for retiring a gate
per stage: the test is kept because it still means something, and what
it means is written down.
What is **not** in this change is the transformer's own debt to
Whisper's code: its docstrings say "mostly copied from the whisper
implementation" and its `Linear`, `LayerNorm` and `Conv1d` subclasses
exist for Whisper's fp16 handling. Nothing imports `whisper` to get
them, so they are a reimplementation question rather than a dependency
one, and they belong with the conformer work.

**And that debt is paid: the transformer is implemented on its own terms
now.** Five things the copying had left behind, each a property of a
pretrained fp16 checkpoint rather than of a Transformer:
the `Linear`, `LayerNorm` and `Conv1d` subclasses that cast weights to
the input's dtype -- the `LayerNorm` computing in float32 and casting
back **unconditionally**, which silently overrides `torch.autocast` on
the one forward pass this file says autocast is for; the attention scale
applied as `d_head ** -0.25` to *both* the query and the key, which is
Whisper's way of staying inside fp16's range where the standard form is
one `1/sqrt(d_head)`; the attention matrix materialised in full with its
logits returned and discarded by every caller, so the fused kernels
could not be used; and **no dropout anywhere**, in a configuration of 24
layers at 1024 wide.
**The missing piece was not a Whisper property at all, and it is the one
most likely to explain the 95.71%.** "Attention Is All You Need" scales
the input by **`sqrt(d_model)`** before adding the positional embedding.
Whisper omits it because its convolutional front end is trained
alongside its own learned embedding; here the front end's output is of
order one and the sinusoids are *exactly* of order one, so without the
scale the position swamps the content in the early layers. The reading
on record was written up as "attention under settings tuned for an
LSTM", which was true and was not the whole of it: it was also an
encoder with no regularisation, no input scale and -- at the time -- no
warmup. **So 95.71% is not a baseline for the encoder that exists now**,
and the ledger's `other_runs` does not hold it; it is a reading of a
different model and the table above says which.
Four things about the replacement are decisions.
**The positional encoding is absolute, and the conformer's will be
relative.** That is faithful to both papers and costs two attention
paths; making both relative would share one path at the price of this
encoder no longer being the standard architecture, which is exactly what
makes it the baseline worth judging a conformer against. Taken as the
default on the author's agreement.
**Pre-norm is kept.** It was already pre-norm, which is the stable
choice at depth, and it is why the thing trained at all without a
warmup. The warmup exists now, so the two are not alternatives.
**The mask is boolean and per key, not additive and quadratic.**
`lens2mask` built a `(B, 1, T, T)` float mask filled with
`torch.finfo.min` -- 2.25M floats an utterance at 1,500 frames, and
*arithmetic on the logits* rather than exclusion from them, so under
autocast adding -3.4e38 to a finite score overflows to NaN rather than
to a zero weight. A `(B, 1, 1, T)` boolean mask states the same thing
and lets the fused kernel skip the block. The padded **query** rows are
deliberately *not* masked: masking a query's whole row leaves the
softmax nothing to normalise and yields NaN, and those rows' outputs go
nowhere because the loss and the decoder both read `xlens`.
`lens2mask` is kept, with its docstring now recording that nothing calls
it and why.
**`scaled_dot_product_attention`'s `dropout_p` is the `F.dropout` trap
again**, and this is the entry to remember. It is not mode-aware: it
drops whatever it is given, exactly as `F.dropout`'s `training` defaults
to True and never consults the module. That defect cost this project
0.96 points of WER and made a fixed checkpoint's decode irreproducible
across runs. Every other dropout in the encoder is an `nn.Dropout`
module, which cannot have the problem; this one is an argument and is
conditioned by hand, with the test asserting two eval forwards are
**bit-identical** and two training forwards are **not** -- the second
half being what stops a "fix" that deletes the dropout instead of
conditioning it. Reinstating the defect fails 17 of 29 tests.
**And the five subsampling front ends are one class in
`BenNevis/models/subsampling.py` now, because the conformer needs the
same front end.** Each used to be its own class with its output length
written out beside the convolution that produced it -- `(xlens + 1) // 2`
next to a kernel of 3, a stride of 2 and a padding of 1 -- two
statements of one fact kept in step by hand. A disagreement there does
not fail: the attention mask is built at one width while the frames
arrive at another, so either a query attends to padding or real frames
are dropped, and both are a slightly worse model and no error.
`out_lens` applies `Conv1d`'s own formula, and the test that matters
compares it against the frames the convolutions really produce.
**It subsamples exactly as it did**, checked against the five old
expressions as an oracle over lengths 1 to 4,000 -- all five agree on
every length, which is what makes this change unable to move a WER.
Two things that came out of writing it. The convolution **raises** on an
utterance shorter than its kernel, and the floor differs per front end
-- the two with a kernel of 5 need five frames where the others take
one. That is unreachable from a recipe, since `Dataset` filters on
`min_duration` and the worst floor is 50ms, and it is pinned rather than
fixed because a loud refusal beats padding an utterance up to the kernel
and training on invented frames. And a `(B, 1, 1, T)` mask makes the
decode **bit-identical** under changes to the padding at realistic
magnitudes on all five front ends; at a *hundred* times the features'
spread the two kernel-of-5 front ends move a valid row by one float32
ULP, 1.2e-07, which is the fused kernel's block-wise rescaling and not
the mask -- removing the mask moves it by 2.2e-02 to 1.1e-01, five
orders larger. The honest statement of the property is "exact at
realistic magnitudes, one ULP at absurd ones", and both halves are
tested.

**And the conformer exists.** `BenNevis/models/conformer.py` was an empty
file; it is the architecture now -- macaron blocks, relative positional
encoding, and the convolution module -- with
`egs/mini_librispeech/asr/conf/model/conformer.yaml` configuring it at
**6.74M parameters against the transformer's 6.72M**. A conformer block is
roughly twice a transformer layer in both parameters and compute, holding
two half-step feed-forwards, attention and a convolution, so **4 blocks
against 8 layers is the capacity-matched pairing rather than a shallower
model**. Same width, same heads, same `ConvSub2` frame rate: the three
encoders differ in architecture and in very little else.

**And it wins: 31.77% against the rnnp's 35.22%, on the same grammar.**
60 epochs on one T4, `trainer.warmup_steps=500`, 6,817,883 parameters,
decoded with `tgsmall` from commit f1dcac6 -- so the comparison is like
for like with the anchor of the day:

| | rnnp, tgsmall | conformer, tgsmall |
| --- | --- | --- |
| WER | 35.22% | **31.77%** |
| sub / del / ins | 4,502 / 2,335 / 255 | 4,512 / **1,537** / 349 |
| best validation | 2.4141, epoch 47 of 60 | **2.3030, epoch 58 of 60** |
| minutes an epoch, one T4 | ~3.7 | **~2.0** |

Three things about that are worth more than the 3.45 points.

**It is cheaper as well as better, which is not the trade-off anyone
expects.** 121 minutes for 60 epochs against the BLSTM's ~220s an
epoch: attention is parallel over time where a BLSTM is sequential, so
the architecture that scores better also trains **1.8x faster on the
same card**. Every argument in this file for keeping `rnnp` as the
default on cost grounds is therefore void.

**The shape of the win is deletions, and that is the ninth time.**
2,335 to 1,537 with substitutions level -- 4,502 against 4,512 -- and
insertions up 255 to 349. So the conformer is far less blank-dominant;
better calibrated, which is what the WFST decode rewards. Identical
signature to SpecAugment's 5.67 points and to every comparison in which
our search beats `decode-faster`. **On this corpus, a model that
deletes less is the whole of what progress looks like**, and a change
that moves substitutions instead should be read with suspicion.
**That holds for every comparison it was measured on and is not a rule
about topologies** -- the completed zoo has `2state` deleting less than
`ctc` and scoring 23.8 points worse. See the zoo entry below: these nine
comparisons all hold the output alphabet still, and a topology does not.

**It had not finished improving**, where the perturbation run's minimum
was epoch 12 of 20 and rising. The first four epochs barely move --
4.618, 4.595, 4.583, 4.504 -- and then break to 3.601 at epoch 5, which
is the warmup ending: 500 updates at `accum_grad_steps: 4` is 2,000
batches, 2.24 epochs here. **That reading was impossible before #173**,
which found the warmup unreachable from every recipe.

So the transformer's 95.71% is now doubly superseded: it was a reading
of a different model, *and* the architecture it stood in for scores
31.77% once given a warmup.

**And it is the default now, on a second reading of 30.35%.** A
100-epoch run of the same configuration, decoded with `tgmed` in CI run
47586225689, scores **30.35%** against the `rnnp`'s 33.95% on the same
grammar -- 3.60 points, where the 60-epoch run gave 3.45 on `tgsmall`.
**The two agree on the size of the win to 0.15 points while sharing no
decode and no grammar**, which is what made this a re-anchoring rather
than a third experiment. `measured_wer` became 30.35, `model`
`conformer`, and `max_wer` tightened 36.9 to 33.3. **Both numbers are
superseded by the 60-epoch re-anchoring below** -- 30.05 and 33.0 --
and this reading is in `superseded_runs`; what stands is the 3.60
points, which is the encoder and is why the default moved.

| | rnnp, tgmed | conformer, tgmed |
| --- | --- | --- |
| WER | 33.95% | **30.35%** |
| sub / del / ins | 4,329 / 2,257 / 250 | **4,196** / **1,579** / 337 |
| `decode-faster`, same posteriors | 36.6% | 30.9% |
| our margin over it | 2.65 points | **0.55 points** |

**That narrowing margin is the finding, and it revises a claim this file
has made eight times.** Every comparison here where our search beats
`decode-faster` beats it *by deleting less*, and on the `rnnp` that was
worth 2.24 to 2.68 points. On the conformer it is 0.55, with the
deletion gap down from 2.9 points to 1.3 -- because the advantage was
always "we delete less", and a well-calibrated model deletes less
anyway. **So part of what read as a property of the search was a
property of a blank-dominant model.** The search is still ahead on the
eighth checkpoint running, and the honest statement of its advantage is
now *largest where the acoustic model is worst*, which is the opposite
of a reason to keep it.
Note also the conformer improves **substitutions** as well, 4,329 to
4,196, where at `tgsmall` they were level. This is the first change in
the project's record to move both columns.

**60 epochs is nearly as good as 100, in loss.** The checkpoint is
epoch 80 of 100 at 2.2800, against the 60-epoch run's 2.3030 at epoch
58: forty extra epochs for 0.023 nats, with the curve oscillating
without trend from about epoch 65. At ~2.0 minutes an epoch that is
80 minutes for nothing measurable -- but it is a statement about the
*loss*, and this corpus has twice shown a configuration's validation
loss moving opposite to its WER, so the cheaper schedule wants its own
reading before it is adopted.
**That reading is in, and 60 epochs is not merely nearly as good -- it
is better.** The topology zoo's `ctc` batch is the same configuration
at 60 epochs, decoded with `tgmed` in CI run 48480845413:
**30.05% [6052/20138, 4255 sub, 1450 del, 347 ins]** against the
anchor's 30.35% [6112/20138, 4196 sub, 1579 del, 337 ins]. So forty
extra epochs moved 60 word errors and cost 80 minutes of GPU -- and the
deletion column is again where it moves, 1,450 against 1,579, with
substitutions slightly up.
**The 0.30 points is below this corpus's measured training spread of
1.26 and is therefore not a difference**, which is the opposite of how
this entry first read: it said "60 epochs is not merely nearly as good
-- it is better". It is not better and it is not worse; the two
schedules are indistinguishable on one run each. What survives is the
part that never needed a WER: **forty epochs cost 80 minutes of GPU for
nothing demonstrable**, so the cheaper schedule is right on cost alone,
and that is why the 100-epoch default went.
**And the ledger anchors on it now, on the author's decision rather
than on new evidence.** This entry read "the anchor is deliberately not
re-anchored on it", on the grounds that 0.30 points is inside nothing
this corpus has measured as its own training spread and that a cheaper
schedule adopted on one reading is the shape yesno's fourth reading
refused. **That reasoning is unchanged and the decision went the other
way**, because a ledger anchors on what the recipe produces and the
recipe's schedule is 60 epochs: the argument for waiting was an
argument about evidence, and what the anchor is *for* is not a
question evidence settles. So `measured_wer` is 30.05, `max_wer`
tightens 33.3 to **33.0** -- the same 2.95 points of allowance over a
better anchor, not a gate sized to a spread -- and the two 30.35%
readings move to `superseded_runs`, which is where a reading goes when
it is superseded by a schedule rather than by a defect.
**What did arrive with it is a spread, and it is one word.** Two
further decode-only readings of this same checkpoint, runs 48913923284
and 48919620730, both read **30.06%** on an AMD EPYC 9V74 against this
30.05% on an Intel Xeon 6973P-C -- so three readings of one `best.pt`
span 0.01 points, and the old `spread` of 0.00 was itself two AMD
readings. Training variation on the conformer is still **unmeasured**,
every conformer reading in that file being a decode of a fixed
checkpoint, and that is the thing that could tighten `max_wer`
honestly.

**And the topology zoo's first three readings are in, with the
validation losses in exactly the opposite order.** Conformer, 60
epochs, `warmup_steps=500`, `tgmed`, both T4s, all pinned to
`3970a23`, each decoded in CI from a published release asset:

| topology | WER | sub | del | ins | best valid |
| --- | --- | --- | --- | --- | --- |
| **ctc** | **30.05%** | 4,255 | 1,450 | 347 | 2.3407 |
| `mmictc-1` | 40.75% | 4,810 | 2,678 | 718 | 1.9058 |
| `mmictc` | 43.87% | 4,704 | 3,485 | 645 | 1.8915 |

**`ctc` wins by 10.7 points while having the worst loss of the three,
and that ordering is not the lesson this file has recorded twice
before.** SpecAugment and the third time mask each scored better on
WER with a worse validation loss, and those compared a *regulariser
against its own baseline* -- same alphabet, same denominator, so the
loss was a comparable quantity being read in the wrong direction.
Here the three topologies have **different output alphabets and
different denominator graphs**, so their losses were never comparable
at all. Reading the ordering as "the loss is anti-correlated with WER
again" would be reading a number that does not exist, and the only
safe statement is the one already in this file: a validation loss
means nothing across topologies.
What the figures *do* say is that MMI-CTC's two variants are
**blank-dominant where plain `ctc` is not** -- 3,485 and 2,678
deletions against 1,450, with substitutions within 555 of each other
across all three. On this corpus that is the whole of the gap, which
is the tenth checkpoint set on which a deletion count is what
separates two systems.
**Neither MMI figure is a ledger candidate and the ledger is right to
have refused them**: `max_wer` is 33.0 and both runs report `failure`
for that reason, which is the gate working. `tests/golden/wer/` holds
`ctc` alone, and a topology absent from it is **unmeasured rather than
passing** -- these three readings are recorded here precisely so that
remains true while the numbers exist.

**And the zoo is complete: eight topologies, one model, one grammar, one
commit -- and they span 23.8 points.** Conformer, 60 epochs,
`warmup_steps=500`, `tgmed`, both T4s, all pinned to `3970a23`, each
decoded in CI from a published release asset:

| topology | WER | sub | del | ins | best valid |
| --- | --- | --- | --- | --- | --- |
| **ctc** | **30.05%** | 4,255 | 1,450 | 347 | 2.3407 |
| `2state-1` | 39.98% | 5,786 | **1,264** | 1,001 | 1.9578 |
| `mmictc-1` | 40.75% | 4,810 | 2,678 | 718 | 1.9058 |
| `mmictc` | 43.87% | 4,704 | 3,485 | 645 | 1.8915 |
| `3state-skip-2` | 44.98% | 4,020 | 4,623 | 415 | 1.8922 |
| `3state-skip` | 50.83% | **3,323** | 6,646 | **268** | 1.8767 |
| `3state-skip-1` | 52.45% | 3,761 | 6,428 | 374 | **1.8668** |
| `2state` | 53.88% | 8,353 | **1,169** | 1,328 | 1.9992 |

**`ctc` wins by 9.9 points and has the worst validation loss of the
eight, and across the other seven the loss ordering is the WER
ordering reversed.** Spearman between WER and loss is **-0.96 over the
seven** and -0.48 over all eight, `2state` being the one that breaks
it -- second-worst loss and worst WER. That is a curiosity and **not a
measurement**, for the reason the three-reading entry above gives:
eight topologies have eight different output alphabets and eight
different denominator graphs, so their losses were never one
comparable quantity. A rank correlation computed over incomparable
numbers is arithmetic on a quantity that does not exist. It is
recorded because the *shape* is worth knowing before anyone selects a
topology on a loss curve -- which, on this corpus, would have picked
`3state-skip-1` and given up 22.4 points.

**And it refutes a claim this file makes about this corpus, which is
the finding rather than the table.** "On this corpus, a model that
deletes less is the whole of what progress looks like" was written on
nine checkpoint sets and held on all of them. `2state` has the
**fewest deletions of all eight** -- 1,169 against `ctc`'s 1,450 --
and the worst WER, because it substitutes 8,353 words where `ctc`
substitutes 4,255 and inserts 1,328 against 347. So there are **two**
failure modes here and the deletion count only separates one of them:

| failure | topologies | sub | del | ins |
| --- | --- | --- | --- | --- |
| blank-dominant | 3 skips, 2 MMIs | 3,323--4,810 | **2,678--6,646** | 268--718 |
| over-emitting | `2state`, `2state-1` | 5,786--8,353 | **1,169--1,264** | 1,001--1,328 |
| neither | `ctc` | 4,255 | 1,450 | 347 |

The deletion rule stands for everything it was measured on -- every
one of those nine comparisons was two systems differing in a
regulariser, an encoder or a search, with the alphabet held still --
and it is **not** a rule about topologies. A topology changes what the
model is allowed to emit, so it can fail in either direction, and
`ctc` is the only one of the eight that does neither.

**The sharpest thing the zoo says is about yesno.** All eight
topologies score between **0.00% and 0.86%** there -- nought to two
word errors of 1,856 -- and between **30.05% and 53.88%** here. So
yesno cannot order the topologies *at all*, and the ordering it
suggests is not merely coarse but wrong: `3state-skip` ties `ctc` at
**zero** errors on yesno and is **20.8 points worse** on
mini-librispeech. This file's standing justification for the second
corpus -- "yesno sits at nought to two word errors, so nothing that
improves a model can be shown to improve it" -- is confirmed on the
one axis the whole project is named after.
**Which is also why the yesno ledger's eight gates are not evidence
that the eight topologies work.** They gate eight models at the
resolution of one word error on a corpus whose grammar admits eight
words; they say the topologies are *implemented*, which is what they
were written for, and nothing about which is any good.
**None of the seven is a ledger candidate, and all seven runs report
`failure` correctly**: `max_wer` is 33.0 and every one is above it.
`tests/golden/wer/` holds `ctc` alone and should, since a topology
absent from it is unmeasured rather than passing -- these readings
live here so that stays true while the numbers exist.
Two limits on the campaign. **Each topology is one run**, so none of
these figures has a spread, and mini-librispeech's training spread
under the dropout fix is unmeasured -- so a gap of a point or two
between neighbours in that table is not a reading, while the 9.9 to
23.8 points at the ends is. And they were trained in three batches
across about thirty hours on the same pinned commit, which is what
makes the comparison like for like; nothing between the batches
touches training because nothing was merged into the pin.

**Two operational limits bound how a zoo campaign can be run, and both
were found by hitting them.** Kaggle's free tier allows **two
concurrent batch GPU sessions** and refuses the third with
`Maximum batch GPU session count of 2 reached` -- so eight topologies
are three batches queued behind each other, which is what
`tools/kaggle/` dispatches against with a retry loop rather than
assuming. And GitHub keeps **at most one *pending* run per concurrency
group**, so a third dispatch into `nightly-decode` *cancels the queued
second*: it appears as `cancelled` with **zero jobs**, which is
indistinguishable from the macOS allocation fault this file records
elsewhere. Decodes therefore go one at a time, and a `cancelled` run
with no jobs should be read as this before it is read as a lost
runner.
Four things in it are decisions, and two of them were found by writing the
code rather than by reading the paper.
**The relative-position shift is gated against a naive `O(T^2)` gather.**
The trick that turns a `(T, 2T-1)` matrix of per-distance scores into the
`(T, T)` matrix attention wants is a pad and a reshape, and an off-by-one
in it buys a model that trains to a slightly worse score with nothing to
read. The oracle is the explicit gather, and the mutation that slices one
column over fails **13 tests**. The table's own convention -- row `k` is
the distance `length - 1 - k`, which is what the shift assumes -- is
pinned in exactly one place, `relative_sinusoids`, because that is where
it lives; reversing it fails one test and should.
**The convolution module masks its input, and the attention mask next door
does nothing about that.** The depthwise convolution spans `conv_kernel`
frames, 15 by default, so unmasked it carries padding into the last seven
real frames of every utterance -- silently, since nothing downstream reads
those positions and nothing raises. Removing the masking fails 12 tests.
Note the padding has to be re-zeroed **after** the gated pointwise
expansion as well, because the pointwise convolutions have a bias and a
zeroed frame does not stay zero through them.
**BatchNorm over a padded batch is wrong in a way masking does not fix,
and this is the entry worth keeping.** The paper's norm inside the
convolution module is BatchNorm, and a padded batch's zeros are still
*samples* -- so its statistics depend on how ragged the batch happened to
be. Measured on a three-block encoder with dropout off: one utterance of
40 frames padded to 120 instead of 40 moved **its own valid outputs by
1.1e-01** in training mode, against 2.4e-07 -- float32 -- with
`LayerNorm`. A training signal that depends on an utterance's neighbours
is a property of the sampler and not of the audio, and the duration
samplers group *similar* lengths rather than identical ones, so every
batch is somewhat ragged. `MaskedBatchNorm1d` takes the statistics over
the real frames and is gated against stock `nn.BatchNorm1d` applied to the
valid frames alone -- the running statistics and the normalised values
both, since a decode reads the former. With it the same comparison is
1.2e-07. **This is a defect in the obvious implementation of a widely used
architecture**, not in anything of ours, and the reason it is worth
writing down is that zeroing the padding before the convolution looks like
the fix and is not.
**The default is still `LayerNorm`, and that is about this corpus rather
than the architecture.** What survives the masking fix is the sample
count: a batch holds about 2.5 utterances, and under DDP each rank
normalises with its **own** statistics with nothing syncing them, so on
Kaggle's two GPUs that is a little over one utterance per estimate.
`conv_norm: batch` is there, is correct, and is what a corpus with large
batches should use.
Two smaller things. `conv_kernel` is **15** rather than the paper's 31,
because the paper's frame rate is 40ms and ours is 20 -- 15 at 20ms is
300ms of audio, the same order as the paper's 1.24 seconds is at its own
rate, and a wider kernel on five hours is parameters spent on context the
data cannot support. And the kernel must be **odd**, so that
`padding=(kernel - 1) // 2` keeps the frame count and each frame's context
is symmetric about it; an even one is refused, and the receptive-field test
-- which pins that the context is exactly `kernel` wide and centred --
fails 18 tests against a wrong padding.
One trap for whoever writes the next test here. A perturbation that adds
the same constant to **every channel** of a frame measures nothing, because
the convolution module begins with a `LayerNorm` and the mean subtraction
removes it exactly; the first version of the receptive-field test did that
and reported a field of one frame at every kernel width. Perturb across
channels.

**A CI runner can no longer train this recipe, and that is a deliberate
consequence.** 60 epochs is **20 to 76 hours** at the CPU epoch costs
recorded above, against the `train` job's 330-minute ceiling; eight
epochs have taken 160 to 288 minutes. Training is a GPU-lane job now --
220 seconds an epoch on one T4 -- and what CI keeps is the decoder
comparison, the equivalence gates and **decode-only** readings of
published checkpoints. Lowering the epoch count to fit CI would be
choosing a worse model to suit a budget that no longer trains the model.

**So the ledger is re-anchored from a decode-only CI run, and the
confound that forced that turns out to be nil.** Run 47186493386 decoded
`models/mini-librispeech-ctc-tuned-ep47` on an Intel Xeon Platinum
8573C and reported **35.22%, with 4,502 substitutions, 2,335 deletions
and 255 insertions** -- the same four numbers the Kaggle session
reported for the same checkpoint. The posteriors came from a T4 there
and from a CPU here, and the two move no word, so **a Kaggle figure for
a published checkpoint is comparable with a CI one**, which this file
had treated as an open question. `decode-faster` scored 37.9% on the
same checkpoint, so our search wins by 2.68 points and by deleting less
again -- 11.6% against 14.5%, the seventh checkpoint on which that
holds.
`max_wer` is **38.2**, which is the anchor plus three points, the cap
`test_ledger.py` already enforces. It had been 48.6 and leaving it there
would have been a 13-point allowance -- the opposite failure from
widening a gate to admit a run, and just as empty.

**The acoustic-scale sweep is a symptom rather than a knob, and the
sweep is what showed it.** On the untuned checkpoint 1.4 beat 1.0 by
0.88 points, deletions falling 19.4% to 13.3%; on the tuned one the
order reverses -- 35.22% at 1.0, 35.30% at 1.2, 35.67% at 1.4 -- because
this model deletes 11.6% and needs no compensation. **The default stays
at 1.0.** A knob that helps only a broken model is a diagnostic, and the
0.88 points it bought were never available to a good one.

**And here is how 35.22% compares with other toolkits on this corpus,
which this file had never recorded.** Kaldi's own `egs/mini_librispeech/s5`
trains on the same `train_clean_5` and scores the same `dev_clean_2`,
20,138 reference words, so the comparison is like for like on the data
even where it is not on the method:

| system | WER, tgsmall | errors |
| --- | --- | --- |
| Kaldi `mono` | 49.18% | 9,903 |
| **BenNevis `ctc` + rnnp, tuned** | **35.22%** | **7,092** |
| the same, `tgmed` | **33.95%** | **6,836** |
| **the conformer**, `tgmed` -- **the default now** | **30.05%** | **6,052** |
| Kaldi `tri3b`, LDA+MLLT+SAT with fMLLR | 18.10% | 3,645 |
| Kaldi `chain` TDNN 1j/1k | 10.6 to 10.8% | ~2,160 |
| Kaldi `chain` TDNN 1k, `tglarge` | 7.17% | -- |

**The row to read against Kaldi's is still the 35.22% one, and that is
why the column heading stays `tgsmall` although the recipe no longer
defaults to it.** Kaldi's `mono`, `tri3b` and chain figures are all
`tgsmall`, so putting our `tgmed` reading beside them would claim 1.27
points of progress that is a larger grammar rather than a better
acoustic model. The ledger anchors at 30.05% because that is what the
recipe now produces -- 60 epochs of the conformer, decoded with
`tgmed`; this table compares methods, and the two wants differ.

Kaldi's figures are from its recipes' own comment blocks and may lag its
master, but they are the right order. **So we beat the monophone GMM by
14 points and lose to the triphone SAT GMM by 17 and to the chain TDNN
by 24.5.** That is worth writing down plainly, because every other
comparison in this file is against `decode-faster` *on our own
checkpoint*, where we win by 2.68 points -- which says the decoder and
the graph are in good shape and says nothing about the model.
**What the gap is made of**, in the order I would attack it: Kaldi's
chain recipes train on **three-fold speed perturbation**, 15 hours
against our 5; they bootstrap from `tri3b` alignments and train with
LF-MMI where we train CTC from scratch with no alignment; they adapt to
the speaker, fMLLR for `tri3b` and i-vectors for the chain, where we
have per-chapter CMVN and nothing else; our `rnnp` is 3x320 where
librispeech's own is 3x1024; and `tglarge`, which their best numbers
quote, exceeds a 16GiB runner for Kaldi's `fstdeterminizestar` and for
our graph build alike. The second of those is a *deliberate* gap -- the
GMM is what goal 2 exists to delete -- and the first is not.

**So three-fold speed perturbation is implemented, and it was off by
default until 27 December.** Ko et al. (2015): resample each utterance at 0.9, 1.0 and
1.1, which trebles five hours into fifteen and is the standard first
move on a corpus this small. Off by default for the reason `--lm` is:
the ledger anchors at 35.22% on the unperturbed recipe, so a default
that changes the model is a re-anchoring and not a knob -- measure,
re-anchor, then change the default, in that order.
**It is not done Kaldi's way, and the reason is goal 2.**
`utils/data/perturb_data_dir_speed.sh` rewrites `wav.scp` to pipe each
utterance through **sox**, and this file records that `flac` is the only
non-Python dependency left on the training path. So
`run/perturb_speed.py` records the factor *in the data directory* as
`utt2speed` and `run/make_fbank.py` resamples in Python where the
waveform is already being read. Nothing is written to disc, so
three-fold perturbation costs **no corpus storage** -- which matters on
a runner with a 10GB cache budget and on a Kaggle session with none.
**What it is equivalent to, stated rather than implied.** `sox speed X`
reinterprets the sample rate as `X * rate` and resamples back, so
duration and pitch change **together** -- that is the augmentation
rather than a side effect, and a tempo-style change preserving pitch
would be a different experiment. The sample counts agree with that
definition to the sample. It is **not** bit-equivalent to Kaldi's output
and cannot be: sox's resampler and torchaudio's are different filter
designs, the same situation as the filterbank, where this file's rule is
to state the tolerance rather than chase bits. What *is* exact is the
identity -- factor 1.0 returns the waveform unchanged, bit for bit, so
the unperturbed third is the original audio and the baseline cannot move
for free.
**Two defects in it were found by running the chain and by nothing
else**, which is this file's own lesson about stage-level tests arriving
for the third time. `run/compute_cmvn_stats.py` requires `spk2utt` and
runs **before** `fix_data_dir.py`, which is what would otherwise have
derived it -- so a perturbed copy without one failed stage 2 outright,
and the copy now derives it from its own prefixed `utt2spk`, as Kaldi's
`copy_data_dir.sh` does. And `utt2speed` was left **unfiltered** by
`fix_data_dir`: it is in `UTTERANCE_FILES` now and deliberately not in
`INTERSECT_FILES`, which is the `vad.scp` case from the other direction
-- it is written *before* the features exist, so it is ahead of the
other files rather than behind them and must not decide which
utterances survive them.
Three properties of the rewriting are load-bearing. **The speakers are
prefixed as well as the utterances**, because CMVN is per speaker: the
statistics are per `(speaker, factor)` and pooling the three speeds
would normalise away part of the variation the perturbation exists to
add. **`utt2dur` is scaled by `1 / factor`** rather than copied, because
the samplers batch on it and `Dataset` filters on it, and `make_fbank`
then overwrites it with the measured duration, which is exact. And
**nothing describing features is copied** -- `feats.scp`,
`feats.cmvn.scp`, `cmvn.scp`, `utt2num_frames` -- since they would
describe audio this directory does not have.
**One consequence to read off a run rather than reason about.** The 0.9
copy lengthens every utterance, so one near the recipe's `max_dur: 30.0`
falls outside the window and is filtered. That is **not silent** --
`Dataset` logs how many each filter removes, and the training log is
where to read it -- but it does mean the perturbed set is a little under
three times the unperturbed one.
**And `tools/kaggle/train.py` gained `RECIPE_OPTS`, forwarded to every
`run.sh` invocation rather than one.** The kernel calls the recipe twice
because stage 4 needs OpenFST, and a recipe flag reaching one call is
precisely run 47208675051's defect. Here it would be *silent* rather
than loud: the perturbation happens in stage 2 and the training that
reads it in stage 5, so one call alone would train on five hours while
its durations said fifteen, or on fifteen while normalising against
five. Both halves are mutation-verified, and the test asks the module
for its invocations rather than listing them, because a list goes stale
the moment a third call is added.

**And it is measured now, and it loses: 40.50% against 35.22%.** The
Kaggle run gave the tuned recipe `--speed_perturb true` at 20 epochs
over three times the data, which is **53,720 optimiser updates against
the anchor's 53,640** -- equal compute, equal updates, the same
SpecAugment, the same `tgsmall` and the same decoder, so the data is
what differs.

| | anchor | perturbed |
| --- | --- | --- |
| WER | **35.22%** | **40.50%** |
| sub / del / ins | 4,502 / 2,335 / 255 | 5,140 / 2,795 / 221 |
| best validation | 2.4141, epoch 47 of 60 | 2.4576, epoch **12 of 20** |

Worse by 5.28 points, and worse on substitutions *and* deletions -- so
it is not the blank-preference failure a WER rise on this corpus usually
is. The kernel's status reads `ERROR` because the ledger gate refused
40.50% against the 38.2% ceiling, which is the gate working.

**More epochs of it is not the experiment to run next, and this run is
why.** The curve turned up at epoch 12 and never recovered through eight
further epochs -- four of them after `ReduceLROnPlateau`'s patience of 4
had cut the rate, over which the train loss fell 1.047 to **0.899**
while the validation loss rose. It memorised harder without
generalising, on three times the data, which is the opposite of what an
augmentation is for. That argument is what saves the eleven GPU-hours a
60-epoch perturbed run would cost.
**The confound to state rather than bury**: 20 epochs gives the plateau
scheduler a third of the anchor's decay opportunities, so this is equal
*updates* and not an equal *schedule*. What makes the conclusion survive
it is that the rate did fall, with four epochs left to use it, and
nothing came back.

**Two predictions in the entry above were wrong, and one was a number
this file had recorded.** No utterance was dropped: 4,557 is exactly
three times 1,519 and both duration filters removed **zero**, so the
warning that the 0.9 copy would push an utterance past `max_dur: 30.0`
does not bite on this corpus -- the perturbed set is three times the
unperturbed one and not "a little under". And the frame count is
**5,765,457**, which is 3.22x the 1.79M this file gives for
`train_clean_5`, where the resampler's own definition predicts 3.02x --
`1/0.9 + 1 + 1/1.1`. The resampler is tested to the sample, so the
suspect figure is the 1.79M rather than the code, and it is worth
re-reading before anything is computed from it.

**And on the conformer it is indistinguishable, which was never
recorded here and is the third conclusion the spread demotes.** The
60-epoch unperturbed anchor against the 40-epoch perturbed conformer,
both decoded from published checkpoints under the recipe's own defaults
with `tglarge` rescoring:

| conformer, rescored | WER | errors | sub | del | ins |
| --- | --- | --- | --- | --- | --- |
| unperturbed | **28.77%** | 5,793 | 4,039 | 1,409 | 345 |
| + 3-fold perturbation | **29.01%** | 5,843 | 4,120 | **1,295** | 428 |

**50 word errors, 0.24 points, against a spread of 1.26** -- a fifth of
the noise. The first reading of this pair was taken before rescoring
became the default and gave 30.48% against 30.06%, which was like for
like at the time and is not comparable with the anchor now; the decode
was repeated rather than left as a figure measuring something else.
**So the recommendation is unchanged and its reason is not.**
Perturbation is not *worse* on the conformer -- that cannot be shown --
it buys nothing demonstrable at three times the data and three times the
epoch cost. On `rnnp` it lost **5.28 points**, four times the floor, and
that reading stands.
The error shape survives the demotion even though the magnitude does
not: deletions fall 1,409 to 1,295 while substitutions and insertions
rise, which is the over-emitting direction rather than the
blank-dominant one. A shape is a weaker claim than a WER and this one is
consistent across both encoders.
**Rescoring was worth 1.47 points on this checkpoint against 1.50 on the
anchor's**, which is an incidental confirmation worth keeping: the
grammar's gain is a property of the grammar rather than of one model.

**Speed perturbation was the first item in this file's own account of
what the 17-point gap to `tri3b` is made of, and it is now the first one
discharged -- negatively.** Kaldi's chain recipes do train on three-fold
perturbation and get 10.6%, so the honest reading is not "perturbation
does not work" but "perturbation does not work *here*": they bootstrap
from `tri3b` alignments and train LF-MMI where this trains CTC from
scratch, and an augmentation that triples the data helps a model that
can use the data. Ours is already memorising five hours. That points the
remaining budget at the model rather than at the corpus.

**And no recipe could reach the warmup, which is what the next
experiment found.** `Trainer` has had a linear per-update warmup since
the transformer work -- implemented, documented, tested -- and
`run/train.py` splats `cfg.trainer` into it, so the setting has to come
from the recipe's trainer config. None of the seven declared it, and
Hydra's struct mode refuses `trainer.warmup_steps=500` for a key the
config does not hold. So a complete, tested setting was unreachable from
every recipe: **"a replacement nothing calls is not a replacement",
arriving in a config rather than at a call site**, which is the form
this file has recorded for `run/make_fbank.py`, for
`BenNevis.lm.lexicon` and for `MaskedBatchNorm1d` in turn. All five
distinct trainer configs declare `warmup_steps: 0` now -- five and not
seven, `egs/librispeech/asr{2,3}/conf` being symlinks to asr1's. Zero
changes nothing, because the 35.22% anchor was measured without a
warmup and a non-zero default would re-anchor the ledger; an attention
encoder sets it per run. The tests pin the coupling in both directions,
the second half -- that `Trainer` takes the key -- being what stops the
first from being satisfied by declaring a key nothing reads.

**A Kaggle dispatch clones at execution time, not at push time, and the
two can be hours apart.** That cost the conformer's first two dispatches
and is the more useful of the two findings. A dispatch sat `QUEUED` for
about four hours, cloned `master` when it finally started, and got a
commit merged *after* it was dispatched -- the one that declared
`warmup_steps`, so the `+` form it had been given was refused and it
died in ten seconds naming it. The kernel's own
`git log -1 --format=%h %s` line is what diagnosed it; the branch it
reported was `master` either way, which is the whole reason that line
exists.
**The lucky case is the one that happened.** A commit landing in that
window which changed *behaviour* rather than a key would have produced a
measurement of something other than what was dispatched, succeeded, and
read perfectly reasonably -- the "wrong rather than broken" shape
reaching the one lane whose entire purpose is to produce readings. So
**every Kaggle figure recorded before this is a reading against a branch
and a timestamp rather than against a commit**, this entry's 40.50%
included, and the GPU lane's own equivalence claim -- that a Kaggle
figure for a published checkpoint is comparable with a CI one -- rested
on a clone nobody pinned.
`COMMIT` pins it, and the push helper resolves `git rev-parse HEAD` by
default. Empty keeps the plain branch clone, so a local or Colab run
still takes no arguments. **The full forty characters are required and
that was measured rather than assumed**: `git fetch --depth 1 origin
d28b8da` against the real remote answers `couldn't find remote ref
d28b8da` where the same fetch of the full sha succeeds, because the wire
protocol asks for an object by name and an abbreviation is not one. An
abbreviated pin is refused in the kernel with its own message, since
git's reads as "that commit is not pushed" -- a different problem, and
one that would send the next reader looking in the wrong place. A failed
fetch is **fatal** rather than a fall back to the branch tip, a dispatch
that asked for a commit and silently got another being the defect
itself.
One test in that set is the one the others do not reach: deleting
`checkout_commit`'s single call from `main` leaves every direct test
green while `COMMIT` is read nowhere and every dispatch runs the branch
tip. It is checked by parsing `main` and searching its tree rather than
its text, so reformatting cannot break it.

**`assert_the_curve_falls_to_its_minimum` has now been wrong twice in
the same way.** It began as a plain monotone fall, which held only
while no recorded run had reached its minimum; it then required a
*strict* fall up to the minimum, which held only while no recorded run
was regularised. The 60-epoch curve wanders up to **0.0769 nats** above
its running minimum on the way down, and truncating the record at the
first wobble would hide the plateau -- which is the thing that says 60
epochs is where the gain stops. What survives both corrections is the
check the original was really making, that **the numbers were copied
rather than typed**; that is a claim about transcription and it had
twice been written as a claim about optimisation. The replacement is
stronger on transcription than either predecessor -- it rejects a
repeated value anywhere rather than only before the minimum, and
requires the first epoch to be the worst, which neither earlier version
checked -- and weaker only about monotonicity, which was never true.
The band is 0.15 nats, measured at roughly twice the worst observed
wobble rather than chosen.

**Three defects were found on the way, all in code the tuning had to
depend on.**
**`TransformerModel.forward` asserted a tautology.** It compared
`x.size(2)` with `positional_embedding.size(1)` -- the feature dimension
against itself, which `Conv1dSubsampling*` guarantees by construction
since it is built with `odim=n_state` -- so the condition could not
fire, and its message referred to `self.rank` and `self.whisper_enc`,
**neither of which exists on the class**, so had it fired it would have
raised `AttributeError` while formatting. The limit that can fail,
length against `n_ctx`, was unchecked and gave a broadcast error naming
two shapes and no setting.
**The input-width guard only recognised `idim`.** `TransformerModel` and
the whisper models took `n_mels` for the same quantity, so those
configurations carried an unchecked literal 80 -- the defect that guard
exists to prevent, under a second name. It is
`BenNevis.utils.data.resolve_input_width` now, keyed on whichever alias
the model declares. `WhisperModel` named neither and its width came
from the pretrained checkpoint, which left a real gap recorded in the
test's exemption: it read a feature archive like anything else, so an
83-dimensional corpus would have failed inside its convolution rather
than at a check. **Deleting Whisper closed that gap by removing the
model it was about** -- see the Whisper entry below -- so the exemption
list is `Wav2Vec2Model` alone, which takes the waveform and so has no
feature width at all.
**The Kaggle kernel had `rnnp` as a literal in eleven paths** while the
recipe takes `--model`, so training another encoder would have trained
the right model and then predicted, decoded and scored
`exp/rnnp-ctc` -- the *previous* run's checkpoint. A WER that looks like
a result and belongs to another model.

**And four tests had to change rather than be satisfied, every one of
them because it pinned a spelling instead of an answer.** The
closure-beam test matched the literal
`out="exp/${model}-${topo}/dec_k2_${x}"` and broke when the path was
assembled from parts while the property held; it runs the shell now.
Two feature-dimension tests read `run/train.py` as text and broke when
the code was generalised. And a Kaggle test hardcoded a 47.52% reading
that sat inside the 48.6% gate of the day, so re-anchoring the ledger
failed two assertions about a change that was entirely correct -- it
derives its reading from the committed gate now. **A test that restates
a value living elsewhere is a second copy of it**, and this project has
now paid for that four times in one piece of work.

**And the search is 1.70x quicker with every answer bit-identical,
because 42% of it was resolving the same boolean mask over and over.**
This is the first decoder win in this file that is not a change of
algorithm, and it was found by profiling rather than by reasoning.
`tensor[mask]` resolves the mask afresh for **every tensor it is applied
to**, and this search applies each of its four masks -- `alive`,
`is_best`, `chosen` and `keep` -- to three or four:

| | before | after |
| --- | --- | --- |
| `aten::nonzero` | **42.1%**, 12.5 calls a frame | 16.1%, 6.9 |
| `aten::index` | 28.3% | 21.7% |
| a frame, flat posteriors | 1.4774 ms | **0.8770 ms** |

Resolving each mask once with `torch.nonzero(..., as_tuple=True)[0]` and
gathering with `index_select` gives **1.70x**, and `_recombine` returns
positions rather than a mask for the same reason -- a mask returned there
cost six `nonzero` calls where one does.
**`index_select` is not a style preference either**: advanced indexing
takes a slower iterator for the same gather, measured at **8.9us a call
against 3.6us**, so ten gathers on the frame loop moved across and that
is the second half of the 1.70x.
Two things in `_close` got *cheaper* rather than merely different,
because `nonzero` returns ascending positions: the frontier is now a
slice after one `searchsorted` where it was a cloned mask with its first
`held` entries zeroed, and the next round's parent indices are an
`arange` where they were a `cumsum` over the whole merged array.
**The arrays and their order are identical either way, so this cannot
move a word -- and that is asserted rather than argued.** Every best
cost, word sequence and arc counter matched to the digit across three
acoustic sharpnesses, and the 293-graph oracle passes unchanged. That is
what makes it unlike every other entry here: no WER question to settle,
because there is no arithmetic in it.
**What it does to the standing comparison.** 1.70x of the 615.9s search
is 362s against `decode-faster`'s 491.9s whole stage, so the Python lane
would be **quicker than Kaldi's** rather than 1.25x of it -- which is the
first time that has been true. **That is a local measurement and not a
reading**: it is arm64 against CI's x86-64, torch 2.15 against 2.11, and
a 210,000-arc graph against 43 million. The ratio is what transfers and
the seconds are not, so the figure to quote is 1.70x on the probe until a
dispatch says otherwise.

**A dispatch has said otherwise, and the crossover is a reading now.**
Three decode-only runs of the released `mini-librispeech-ctc-ep8`
against the real 43,263,880-arc graph, **whole stage against whole
stage** -- our stage 10 including its 55s graph build, Kaldi's stage 7
including its scoring -- at `--nj 8`:

| run | CPU | our stage 10 | `decode-faster` | ratio |
| --- | --- | --- | --- | --- |
| 46771339464, master **less** #157 | EPYC 7763 | 766.3s | 574.7s | 1.33x slower |
| 46875712189, master | EPYC 7763 | **383.2s** | 426.5s | **1.11x quicker** |
| 46875768300, master | EPYC **9V74** | **314.4s** | 411.6s | **1.31x quicker** |

So the Python lane is quicker than Kaldi's on CI, measured twice on two
processor models, and this is no longer the search alone against a whole
stage -- the comparison that used to flatter us is not needed.
**And #157 is worth 2.15x raw and about 1.60x like for like, so the
1.70x was slightly optimistic rather than conservative.** The search
went 703.4s to 326.9s on the same processor model, which is 2.15x --
but `decode-faster` ran that second runner 1.35x quicker too, 574.7s
against 426.5s, so normalising by Kaldi's own stage gives 1.224 of it
down to 0.766, which is **1.60x**. Quoting the 2.15x would be the
hoist reading and the 20x reading over again: *this file's own rule is
that a ratio between two runs is not a measurement of what changed
between them until something held still is divided out*, and Kaldi's
stage is the thing held still.
**The dropout fix costs the search nothing, which closes the confound
that arithmetic would otherwise have.** Run 46766812327 searched in
265.2s with dropout on and 46875768300 in 263.7s with it off, same
processor model and same checkpoint -- so the 2.15x is #157's and not
sharper posteriors', *despite* the search being 11x sensitive to
posterior sharpness and the fix moving every posterior. That is the
one measurement that had to exist before #157 could be credited with
any of it.
**Two hypotheses were killed on the way, and the first is the
instructive one.** Storing the hot arrays in the dtype the search wants,
so the per-frame `.double()` and `.long()` conversions vanish, is
**0.71x -- 41% worse**: gathering from a 155MB float64 array costs more
in cache misses than converting a cache-resident 40,000-element slice
saves. The conversions looked like pure waste and were the cheap half.
That is `closure_beam` versus the emitting prefix again, stated the other
way round: **a conversion removed from the hot path only pays if the
wider array it needs is not dearer to gather from.** The second: the same
gather with uniform-random indices costs **2.97x** what it costs with the
contiguous runs `row_splits` produces, so the layout was already giving
the good case and there was nothing to win there.
**The profile after both changes says the mechanical work is done.**
`aten::index` has left the top fourteen entirely; what is left is
`index_select` at 22.6% in 47.5 calls a frame, which is the gathers
themselves, `nonzero` at 18.0% in 6.9, which is one per mask,
`searchsorted` at 12.5% in two and `kthvalue` at 10.3% in two.
**And the obvious next idea is measured dead, prospectively this time.**
`_prefix_limits` searches the **whole** non-emitting key array, 23.8
million entries on the real graph, so its share is badly understated by
a probe two orders of magnitude smaller -- and `searchsorted` does get
dearer with size, measured at 176us for 5,000 queries against 100,000
keys and **543.5us against 23.8 million**, 3.08x. Bounding the search to
each state's own arc range would cut the depth from log2(23.8M) = 25
probes to log2(2000) = 11 and keep them inside a cache-resident window,
which looked obviously right. Vectorised, those 11 steps measure
**588.4us** -- *slower* than the global search it replaces, because 11
iterations of four tensor operations cost more dispatch than the extra
depth costs memory. So it was not written.
That is the third time this file records the same rule and the first
time it was applied before the work rather than after: **a bound only
pays if it is cheaper than the thing it skips.** `closure_beam` is a
scalar comparison against an array the search would touch anyway and
wins 2.36x; the emitting prefix added a 155MiB random-access array and
won nothing; pre-converting the hot arrays was 0.71x; and this would
have traded one memory-bound kernel for forty-four dispatches.
What is left is therefore either irreducible or algorithmic.
`kthvalue` is Kaldi's own `GetCutoff` semantics and `searchsorted` is
the cheapest form of the prefix bound that exists; moving either can
move an answer, which the 1.70x could not.
`tools/profile/decoder_probe.py` is the instrument, and it is a gate
rather than a stopwatch: it prints a fingerprint beside the timing and
its `--compare` **exits 1** when any cost, word sequence or arc counter
moved, because a decoder change that moves an answer is a different
change from the one being measured. **Its graph's shape is the whole
design** -- hubs carrying many arcs over *few* labels, because that is
what factoring turns into groups, and the first version spread them over
every label, produced no non-emitting arcs at all and measured half the
search while looking right.
**And it broke tier 1 on five jobs, by way of the check this file
prescribes and I did not run.** The probe imported torch and k2 at module
level, and the test that drives its `--compare` as a subprocess therefore
needed both -- which tier 1 installs neither of. Locally it passed
because a developer venv has them, which is exactly what the entry above
says: *"`pytest -m 'not torch and not k2 and not kaldi and not gpu'` with
k2 blocked is the only local test of what tier 1 actually does, and it is
worth running before pushing anything that adds a module."* Two new
modules, and it was not run.
The fix is the better design anyway: **`--compare` is arithmetic over two
JSON files and has no business needing torch**, so the heavy imports are
behind a function and all ten of the probe's tests run in tier 1 rather
than being marked into tier 2 for a code path that reads two dicts.
One practical note for the next time that check is run: **block with
`ModuleNotFoundError`, not `ImportError`.** pytest 8's `importorskip`
re-raises a plain `ImportError`, on the reasoning that one coming *from*
a module means a broken install rather than an absent module -- so a stub
raising `ImportError` turns every `importorskip` in the suite into a
collection error and the run says nothing about tier 1. With
`ModuleNotFoundError` the suite reads 1,588 passed and 34 skipped.

**And the test that pins this could not fail at first, for a reason
worth adding to the collection.** It counted a replaced
`torch.nonzero`, and `tensor[mask]` never calls that -- it reaches
`aten::nonzero` inside the C++ indexing kernel. So the counter read
**identically** under two mutations that reinstated mask indexing, and
the old code, which made no explicit call at all, would have scored
*lower* and passed the budget trivially. Counted with the profiler the
same mutations read 12.88 and 8.88 a frame against 6.88, and all three
reinstatements now fail the test.

**Two more levers were tried and neither pays, and between them they
say what the next one has to look like.**

**The emitting prefix: 40% fewer arcs, no speed, 222MiB.** Only **32% to
36%** of the emitting arcs gathered survive the beam, in every acoustic
condition tried, so two thirds of that gather is waste -- and an
admissible bound exists, by the same argument the non-emitting prefix
rests on. A candidate costs `token + arc + acoustic[label]`, no label
scores better than the frame's best, and the cutoff can be bounded from
above by any *achievable* candidate, which the cheapest arc of the
cheapest token gives for one lookup -- which is exactly what
`next_weight_cutoff` is for in `FasterDecoder`. Built, with the arcs
cost-ordered per state and the surviving set provably identical: the
293-graph oracle passed with it on by default, and on the real graph it
cut 40,258 emitting arcs a frame to 25,322 with the words identical on
every utterance. **It measured 0.96x to 1.00x.** The bound's own
`searchsorted` makes some 4,570 random lookups a frame into a 155MiB
key, which costs about what the 18,000 arcs it skips cost. Reverted.

**And the cost is not a fixed overhead, which was the next hypothesis
and is also wrong.** Sweeping `max_active` from 1 to 5,000 on the real
graph: 0.134 ms a frame at 159 arcs, 3.247 at 60,116, so **52
nanoseconds an arc marginal and 4% of a frame fixed**. The time is
proportional to arcs after all.
So arc count is the right target, and the lesson is about the
*mechanism*: **a bound only pays if it is cheaper than the arcs it
skips.** `closure_beam` is a scalar comparison against an array the
search was going to touch anyway and wins 2.5x; the emitting prefix adds
a 155MiB random-access array and wins nothing. That is the test to apply
to the next idea before building it.

**The parameter-free form was tried first and does nothing**, which is
worth recording because it looked obviously right. `_cutoff` is faithful
to Kaldi's `GetCutoff` -- an exact `kthvalue`, not an easing loop -- so
the adaptive beam *would* tighten the closure the moment `max_active`
bound, and it never binds: the frame's cap leaves about 4,570 tokens of
an allowed 5,000, so `adaptive` stays at the full beam. Applying
`max_active` **inside** the closure, by tightening the cutoff between
rounds, therefore seemed free. Measured: 18.61 ms a frame against 19.92,
with the closure population identical to the token. The counters say
why -- `rounds` is **0.7 to 0.9 a frame**, so most frames do a *single*
closure round and there is no second round for a tightened cutoff to
act on. A knob that does nothing was not shipped.

**And the per-arc penalty this file has quoted for months is not what
binds today.** The 1.64x came from the k2-search era, where we evaluated
32,294 arcs a frame against Kaldi's 18,300 and were 2.9x slower overall.
Measured on the real graph now: 837,311 candidate arcs a frame at 19.92
ms is **23.8 nanoseconds an arc**, and with the closure beam 338,356 at
8.93 ms is 26.4. So the vectorised search is *cheap* per arc and we are
evaluating **46x more arcs than Kaldi**, not paying 1.64x for each. That
inverts the conclusion the floor rested on: parity is an arc-count
problem rather than a language problem, and it does not require
determinisation.

**The search can now be run on Kaldi's own graph, and that is the
measurement the parity question actually rests on.** Every comparison
between the two lanes has moved two things at once: the search is Kaldi's
`FasterDecoder` either way, and the graph is **43,263,880 arcs against
12,878,151**, because Kaldi determinises in the log semiring and minimises
and k2 has neither. So the 2.9x has been attributed to the graph by
*elimination* -- the knobs do nothing, the back-off arcs do nothing, the
out-degree is the flower -- and the arithmetic that says parity is
reachable, 23.8 nanoseconds an arc against 46x as many arcs a frame, rests
on that attribution rather than on a reading.
`BenNevis/decode/kaldi_graph.py` reads `fstprint`'s output for `TLG.fst`
and `run/decode_k2.py --kaldi-graph` decodes with it, so the graph can be
held identical and the search measured alone. Stage 11 of both recipes
does that on the same posteriors stage 10 decodes, under
`--kaldi_graph true`, and the nightly takes it as a dispatch input. **If
the search is then at least as quick as `decode-faster`, the whole
remaining gap is the graph and writing `DeterminizeStar` in Python is
worth what it costs; if it is not, the gap is in the search and no amount
of graph work would have found that out.**

**That measurement is in, and the answer is the second one: the gap is
in the search.** Run 46330125788 decoded the same posteriors against
both graphs, both with the closure unbounded -- it predates the beam
becoming the default, so it is apples to apples -- and `decode-faster`
read the same checkpoint on the same machine at `--nj 8`:

| | graph | arcs (emitting + non-emitting) | search | WER |
| --- | --- | --- | --- | --- |
| `decode-faster` | Kaldi's `TLG` | 12,878,151 total | **561.6s** | 69.6% |
| our search | **Kaldi's `TLG`** | 11,817,758 + **894,195** | 1,193.5s | 69.64% |
| our search | our `TLG` | 19,374,996 + 23,781,692 | 1,453.4s | **68.32%** |

So **2.13x on an identical graph**, and four things follow.

**The attribution by elimination was wrong.** Every earlier comparison
moved the search and the graph together, so the 2.9x had been assigned
to the graph by ruling other things out -- the knobs do nothing, the
back-off arcs do nothing, the out-degree is the flower -- and the
arithmetic above that says parity is an arc-count problem rather than a
language problem, 23.8 nanoseconds an arc against 46x as many arcs,
rests on that assignment rather than on a reading. Held still, the graph
accounts for 1.22x of the 2.59x and the search for the other 2.13x. The
per-arc penalty this file retired as belonging to "the k2-search era" is
therefore real and is **larger** than the 1.64x that was retired, not
smaller.

**Determinisation is worth 1.22x, and the closure beam was worth 1.63x
for nothing.** Kaldi's graph has 894,195 non-emitting arcs against our
23,781,692 -- a **26.6x** cut, 3.4x on the total -- and that buys 1,453.4s
down to 1,193.5s. The two attack the same cost and the cheap one got
most of it first: our undeterminised graph at beam 24 extrapolated to
about 890s against Kaldi's determinised graph at 1,193.5s, so **our
43-million-arc graph looked as though it would be the faster of the
two**. That crossed checkpoints and was a hypothesis rather than a
measurement, and it was cheap to settle, because stage 11 inherits the
default and the next dispatch measures it directly.

**That dispatch is in, and determinisation is not worth 1.22x. It is
worth -1.48x.** Run 46547870718 decoded one checkpoint's posteriors
against both graphs in one job, both lanes at the shipped closure beam
of 24 -- neither stage passes `--closure-beam`, so the two differ in the
graph and in nothing else -- at `--nj 8` on one AMD EPYC 9V74:

| | graph | emitting + non-emitting arcs | search | WER | del |
| --- | --- | --- | --- | --- | --- |
| `decode-faster` | Kaldi's | 12,878,151 total | 491.9s | 69.5% | 44.4 |
| our search | Kaldi's | 11,817,758 + 894,195 | 913.6s | 69.48% | 44.1 |
| our search | **ours** | 19,374,996 + 23,781,692 | **615.9s** | **68.27%** | **42.2** |

Full counts of 20,138 reference words: ours on our graph 5,223 sub,
8,493 del, 32 ins; ours on Kaldi's 5,090 sub, 8,884 del, 17 ins;
`decode-faster` 24.8 / 44.4 / 0.3 per cent at 99.4% sentence error.

So our undeterminised graph is **1.48x quicker and 1.21 points better**
than Kaldi's determinised one under the same search, where the
extrapolation predicted 1.34x -- it was right in direction and
conservative in size. The reason is in the arc counts and the beam acts
on exactly the column that differs: the closure beam took our lane from
1,453.4s to 615.9s, **2.36x**, and Kaldi's from 1,193.5s to 913.6s,
only 1.31x, because it bounds the non-emitting pass and Kaldi's graph
has 894,195 of those arcs against our 23,781,692. A graph operation
that would cut the same cost is therefore competing with a scalar
comparison that has already taken most of it, and loses.

**The conclusion below is wrong, and it is kept because of how.** It judged
determinisation by its speed, on a model at 68% WER. On the models trained
since, sharing word prefixes is worth 0.67 to 5.50 points, because the
undeterminised graph loses the right path to `max_active`. The 1.21 points our
graph won by here did not carry over to better models.
**So wiring `DeterminizeStar` in is discharged rather than shelved.**
The module, its oracle and the scaling probe all stay -- the algorithm
is correct, it was read off the source properly and the record of that
is worth keeping -- but there is no longer a speed argument for the
call site. Determinising would hand us Kaldi's graph, and Kaldi's graph
is the slower and the less accurate of the two on this corpus. What is
*not* discharged is the second half of Kaldi's chain: minimisation and
epsilon-pair merging act on the graph we already ship, and nothing here
measures them.

**And our search agrees with `decode-faster` to 0.02 points**, 69.48%
against 69.5%, closer than the 0.04 the previous run gave and on a
different checkpoint. Our lane on our own graph is **1.25x** of
`decode-faster`'s stage -- an upper bound, since 491.9s is the whole
Kaldi stage including its scoring where 615.9s is our search alone.
**That 1.25x is superseded**: with #157 in, the same comparison on the
same graph reads 1.11x and 1.31x the *other* way, whole stage against
whole stage -- see the crossover table above.
The sixth checkpoint on which the Python search wins by deleting less,
and the second on which a graph effect is isolated.
Neither WER is a ledger reading: `train` was cancelled at its ceiling
after **four epochs at 75.7 minutes each**, and the gate correctly
rejected 68.27% against the 48.6% ceiling.

**75.7 minutes is the new worst epoch, and it was an AMD EPYC 9V74** --
so the spread on nominally identical hosted hardware is **3.8x**, 20.1
to 75.7. The run predates the two-thread change, and the arithmetic is
worth stating because it is not a rescue: 1.57x of 75.7 is 48.2
minutes, so eight epochs would be 386 minutes against a 330-minute
ceiling. **On the slow end of the runner distribution two threads is
still not enough to fit eight epochs**, which is the standing argument
for the GPU lane rather than for a wider budget.

**Training is bit-reproducible across runners, which this file had
assumed it was not.** This run's four validation losses are 4.531771,
2.900877, 2.353923, 2.107230 -- **identical to six decimals** to run
46330125788's, five commits earlier and on an AMD EPYC 7763 rather than
a 9V74. Neither run had reached #148, so both average the validation
loss the old way, and mini-librispeech's `val_batch_size` was 1 either
way, where the two averages are arithmetically the same. So the entry
above that explains a WER spread by training "not bit-reproducible
across runners" is wrong about *this* recipe on the CPU: the 46.56,
47.21 and 47.52 readings have to be explained by something else, and
the image digest each run carries is the first place to look.

**#147's fix is confirmed by a live run.** `decode` logged
`decoding under the image train used: ...bennevis-kaldi@sha256:495c5a3e`
and emitted no `::warning::`, and both jobs ran on that one digest --
the first mini-librispeech run whose two halves are known to be the
same image rather than assumed to be.

**Our search and `decode-faster` agree to 0.04 points on one graph**, 69.64%
against 69.6%, with deletions at 8,983 of 20,138 against 44.8%. Two
independent implementations of `FasterDecoder`, the same graph and the
same posteriors -- the strongest evidence yet that `viterbi.py` is
faithful, and it took holding the graph still to get it. Every WER
agreement before this one was between two searches on two graphs.

**And our graph is 1.32 points better than Kaldi's under one search**,
68.32% against 69.64%, deleting less again -- 8,561 against 8,983. That
isolates a graph effect for the first time, in the direction this file
predicts: ours keeps float32 where `fstminimizeencoded` quantises every
arc to 1/1024. It is also the fifth checkpoint on which the deletion
rate is what moves.
Neither WER is a ledger candidate. `train` was cancelled at its ceiling
after **four epochs at 70.4 minutes each** -- validation 4.531771,
2.900877, 2.353923, 2.107230 -- and the `decode and compare` job reports
`failure` because the ledger gate correctly rejected 68.32% against the
48.6% ceiling on a four-epoch model. **70.4 minutes an epoch was an AMD
EPYC 7763**, the same processor model that has given 20.1, 34.5, 36.6 and
36.8: a **3.5x** spread on nominally identical hardware, which buries the
vendor rule more thoroughly than the entry above already had.

Four things in it are not guessable, and two were defects.
**`InitDecoding` closes the initial token set, and this search did not.**
Kaldi inserts the start state and then calls `ProcessNonemitting` with
`max()` before any frame, so a path leaving the start state on an epsilon
is available to the first frame. It was invisible here for as long as the
only non-emitting arcs were factoring's own, because those leave the
states factoring *invented* and nothing reaches one except through an
emitting arc -- so the start state never had one. A graph OpenFST built
does. The oracle caught it as **a different word**, not as a crash, which
is the shape to expect from a missing initialisation. It is pinned in both
directions: that factoring makes non-emitting arcs at all, that none of
them leaves the start state, and that the decode is unchanged -- so the
change cannot move the WER ledger and the argument for that is
machine-checked rather than written down.
**A negative non-emitting cost is refused rather than tolerated.** The
closure is sound because a non-emitting arc can only make a path dearer,
and `_residual_key` clamps at zero so a negative cost would sort into the
first bucket and the prefix would stop being a superset. Left to run it
does not fail -- a negative epsilon cycle makes the search **loop**, which
is the same failure mode the graph probe has and the same cause: k2 reads
the last column of a text FST as a *score*, the negative of a cost, and a
fixture written with positive weights builds negative ones.
**The streaming reader exists because `from_openfst` cannot be used, and
it is gated against it anyway.** mini-librispeech's `TLG.fst` is 334MB as
text, and holding it as one string, splitting it into 12.9 million line
objects and joining it again costs several times that -- the same Python
object overhead that made the graph probe need `array.array`s. So
`load_openfst_graph` streams into numpy arrays, and `k2.Fsa.from_openfst`
is the oracle for it on every graph small enough for both: seven shapes
including a start state that is not 0, several weighted final states and a
weight `fstprint` omitted, each required to agree **arc for arc**. Same
argument as the TLG probe's two routes checked against each other on
yesno.
**And the token tables are resolved by name, which the test asserts as a
shift rather than as a mapping.** `<blk>` is 1 in Kaldi's table and 0 in
ours all the way down, so the test that catches a loader passing integers
through is the one asserting the map is *not* the identity. `<eps>` has no
id in our table at all, so it is given one above every real token and
declared to the search as its `epsilon`; the token count is read off the
emitting arcs, so that cannot inflate the output layer. The output side
needs none of this, because `words.txt` is the same file for both.
**And the first thing the new oracle found was a defect of mine that only
x86 has: `float('inf')` cast to an integer.** `decode` passes an infinite
cutoff for the initial closure, as `InitDecoding` passes `BaseFloat`'s
max, and `_prefix_limits` read
`clamp((budget * _KEY_SCALE).ceil().long(), 0, ...)` -- **the cast before
the clamp**. A float-to-integer conversion that does not fit is undefined
in C and the two architectures disagree: **arm64 saturates to INT64_MAX**,
which clamped to the ceiling and selected every arc, while **x86-64
returns INT64_MIN**, which clamped to zero and selected none. So the
initial closure expanded everything on macOS and **nothing** on Linux and
Windows, and the only symptom was a decoded path **1.33 nats dearer than
the oracle's** on x86 alone.
The clamp is in float now, before the cast, in both `_residual_key` and
`_prefix_limits` -- `torch.clamp` of an infinity in floating point is the
bound, so the order is the whole fix. Three things about this are worth
keeping.
**The test for it is a test of `_prefix_limits`, not of a decode.** The
decode-level assertion passes on arm64 whether the bug is there or not,
so a test written on a developer's Apple machine could not have been made
to fail; the architecture-independent statement is "an infinite budget
selects every arc", and it is paired with "a finite one still selects a
prefix" so a fix that always returned the full count would not pass.
**A green suite on a developer's machine is not evidence about CI, and
this is the sharpest instance of that in the project.** Tiers 1, 1b and 2
all passed locally, and 3,386 random graphs over 40 seeds gave a worst
cost gap of 6.37e-07 -- while CI was failing on two of three platforms.
**And it was reproducible only by capturing the draw**, because torch's
RNG does not agree across versions, so the same seed draws different
graphs on CI's torch 2.11.0 than on a 2.15 venv. The technique that
settled it was pushing a commit whose assertion message prints the
failing graph and its log probabilities; a CI-only failure in a
randomised test wants that before it wants a theory. The first theory was
wrong, and said so with some confidence: the gap was read as a tie
between two equal-cost paths, which the cost comparison then refuted at
1.33 nats.

**And the oracle for it was ill-posed in a way that took two platforms to
show.** The first version compared word sequences alone, and it **passed on
macOS and failed on Linux and Windows** -- on a draw where two paths of
equal cost spell different words, so the two implementations broke a tie
differently and one platform's float arithmetic happened to agree with
k2's. That is the same ill-posedness this file already records from the
lexicon tree, where 50,129 entries share a pronunciation and "the" best
path is whichever the search reached first; what is new is that it can be
a *platform* difference rather than a visible ambiguity, so a suite can be
green on a developer's machine and red in CI for a reason that is nobody's
defect.
`ViterbiDecoder.best_cost` exists for this: the cost is the well-defined
quantity and a word sequence is only ever "one the graph gives that cost".
Both oracles compare it now, at **1e-5 absolute** -- measured worst gap
**6.85e-07** over 143 comparable draws, which is float32 accumulation
noise because both sides sum float32 arc weights and acoustic scores in
double and do it in a different order. It still discriminates by four
orders of magnitude, since a path genuinely lost costs a whole arc and the
smallest weight those graphs draw is about 0.03. Word disagreements are
counted and bounded at a tenth, so the test cannot pass by calling every
disagreement a tie.
**The 293-graph oracle in `test_viterbi.py` had the same latent flaw** and
has been changed with it, because it had been green everywhere only by
luck of which ties its seed happened to draw.

One deliberate refusal: `--kaldi-graph` with `--lexicon` or `--arpa` is an
error rather than ignoring them, because accepting them would invite the
reading that this decode is against a graph built from them. It is also
refused with `--search k2`, since `intersect_dense_pruned` has no
non-emitting pass and would read the epsilons as a token the network
emits.

**`closure_beam` was implemented and off by default**, which was not
timidity: the words were identical on every utterance tried at 24, and
"every utterance tried" was twelve synthetic ones. A default that
changes the search wants a WER on real posteriors, which was the next
measurement rather than a conclusion. The factoring threshold was swept
first and is *not* the lever -- 2, 8, 32 and 128 all land within 4% of
each other on flat acoustics, trading 20,289 emitting arcs for 138,626
while the non-emitting count stays near 820,000.

**That measurement is in, and `--closure-beam` defaults to 24 now.** Run
46313131471 decoded mini-librispeech's 1,089 `dev_clean_2` utterances
twice from one checkpoint and the same posteriors -- stage 10's sweep
exists so that a comparison is of two searches rather than of two
training runs -- and the two `hyp.wrd.trn` files are **byte-identical**,
md5 `b8fc955f3dc73660a51f0fff5ad273a2` either way:

| | closure beam unbounded | closure beam 24 |
| --- | --- | --- |
| WER | 47.52% | **47.52%** |
| sub / del / ins | 5,322 / 4,085 / 163 | identical |
| search, `--nj 8` | 1,073.2s | **658.7s** |
| an utterance | 0.985s | **0.605s** |
| the whole stage | 18m49s | 11m54s |

So **1.63x for nothing**, and the twelve synthetic utterances had been
telling the truth. Three things about it are worth keeping.
**It puts the search within 13% of `decode-faster`.** Kaldi's stage 7
took **584.6s** on that runner, so the same posteriors and the same
`--nj 8` give 1.84x unbounded and **1.13x** at beam 24 -- against the
2.9x this file records for the two previous mini-librispeech runs. That
is a different regime from the one the determinisation argument was
built in: the remaining gap is small enough that a graph 3.36x the size
of Kaldi's is no longer evidently what binds, and the next thing to
measure is which of the two it is rather than how to shrink the graph.
**The default is the CLI's and not the class's**, deliberately.
`ViterbiDecoder` still defaults to `None`, which takes the emitting
pass's own cutoff and is the exactly equivalent search -- the one the
293-graph oracle compares against exhaustive intersection, and the
reason that oracle still means what it says. `run/decode_k2.py` carries
the tuning, the way it already carries `batch_size=8`, and `inf` is the
escape that gets the unbounded closure back from a recipe. **The beam is
lossy in principle and was only ever going to be settled empirically**:
`closure_cutoff` is `min(cutoff, best + closure_beam)`, so with
`--beam 32` a token between `best + 24` and `best + 32` is not expanded
and *can* be lost. Soundness is the weaker claim -- nothing a pruned
token reaches is cheaper than the token -- and it is not the claim the
default rests on. 1,089 utterances agreeing to the byte is.
**And the recipes' sentinel is `default` rather than `none` now**, which
is a renaming with a reason: `none` passed no flag, so once the flag had
a value the label said "unbounded" while meaning "24". The same stale
comment problem one level down, and this file's own rule about it.

**The real run has decided it, and the table above is optimistic by 2.5
to 4x.** The figures in it -- 1.70 ms a frame, 1.02 seconds an utterance,
and the claim that `--nj 8` does all 1,089 in six minutes -- were
measured on calibrated synthetic acoustics, and the Kaggle sweep of 29
November measured the same search on **real** log probabilities. Two T4s
trained a checkpoint, `run/predict.sh` produced the posteriors, and
`decode_k2.py` then decoded the **same 64 utterances** at four shard
counts on a four-core session:

| `--nj` | search | an utterance | speedup |
| --- | --- | --- | --- |
| 1 | 163.3s | **2.55s** | 1.00x |
| 2 | 70.7s | 1.10s | 2.31x |
| 4 | 43.7s | **0.68s** | 3.74x |
| 8 | 45.7s | 0.71s | 3.57x |

So **2.55 seconds an utterance single-process against the profile's
1.02**, and the gap is wider on the better model: run 46166589174's
1,216 seconds for 1,089 utterances at `--nj 8`, divided by the 3.57x
these figures give, is about **4 seconds an utterance** on a CI runner.
A worse model decodes *dearer* rather than cheaper -- this checkpoint is
two-rank and scores 59.05% on the subset where the ledger's scores
46.56% -- so the real cost sits somewhere in 2.5 to 4 seconds and the
synthetic figure is the outlier either way.
**And the parallelism was never the problem, which is what the sweep was
really for.** The reading that prompted it was that eight shards had
bought nothing -- 1,216s where four cores at the profiled rate should
have taken 278 -- and the arithmetic closes the moment the per-utterance
cost is right. Scaling is **3.74x on four cores**, 94% efficient, and
`--nj 8` on a four-core box is 4% *worse* than `--nj 4` rather than
catastrophically so. So neither cache contention over the 934MiB graph
nor process oversubscription is worth attacking, and
`tools/kaggle/train.py`'s sweep is the instrument that says so.
The remaining 2.9x against `decode-faster` is therefore **per-frame
work**, which is where this file already puts it: the flower's
out-degree and the 1.64x of per-arc torch overhead that no graph change
reaches. Nothing above needs revising except the six-minute claim, which
should be read as twenty.
Two things to keep attached to those numbers. The sweep ran on Kaggle,
whose torch was 2.11.0 against CI's 2.15.0 at the time and whose four
cores are not the runner's, so the **ratios** transfer and the absolute
seconds do not. **The torch half of that is closed** -- CI and the image
pin 2.11.0 now, see the pin entry below -- and the cores half is not, so
a re-run of this sweep would make the seconds comparable for the first
time. And all four shard counts produced **byte-identical hypotheses**
and the same 59.05%, which is the first time that documented property
has been checked on real acoustics rather than on a contiguous split's
accident.
**And a mutation survived the suite here, which is worth recording.**
Rounding the prefix's quantised budget inwards loses arcs on the cutoff,
and every test plus the 293-graph oracle passed with it, because they all
used a beam wide enough that a one-step error was invisible. The test
that catches it sets the beam to *exactly* a member's residual. Same
lesson as the prefix rejection test in the graph probe: a boundary is only
tested at the boundary.
**`compose_lg` skips determinization by default, and that is measured
rather than conceded**: `k2.determinize` costs 3358s on mini-librispeech
and returns 3.4 times the arcs, against 19s for Kaldi's whole first
pipeline, which determinises in the log semiring *and* minimises. Skipping
it costs 1.5s, and `compose_lg` runs in 2.9s.
`intersect_dense_pruned` needs no deterministic graph, so the cost is in
the weights and not the search: Kaldi log-adds paths sharing an input
string, we keep the cheapest. One-best picks the same path; a lattice
would not. That holds for an exhaustive search and not for a pruned one, as
the entry on sharing word prefixes measures. Also worth
knowing: `fstrmepslocal` removes *some* epsilons under a guarantee never to
grow the graph, while `k2.remove_epsilon` removes all and can -- and
`fstrmepslocal` is **not only epsilon removal**: it also merges
`(x:eps)(eps:y)` arc pairs into `(x:y)`, which k2 has no counterpart for
and which is part of how the stage shrinks a graph with few input
epsilons to remove. With no flags it is `RemoveEpsLocalSpecial`, which
keeps equivalence in the tropical semiring and stochasticity in the log
sense; the header says this cannot be had by casting, because combining
identical arcs would then break equivalence in the original semiring.
`fsttablecompose` is the one stage that is only an optimisation, so
`k2.compose` is a faithful replacement for it — and at 1.9s on
mini-librispeech it was never the problem.

**An FsaVec's arcs are three levels deep, not two.** `fsa.arcs.shape()` is
FSA, then state, then arc, so `row_splits(1)` gives *state* boundaries per
FSA and `row_splits(2)` gives arc boundaries per state. Slicing per-arc data
such as `aux_labels` with `row_splits(1)` runs one utterance's labels into
the next: a batch of two decoded as `[[1, 2], [2]]` where the answer was
`[[1], [2]]`. A batch of one never shows it, which is why the decoder's
tests batch two.
`aux_labels` is also a plain tensor on some graphs and a `RaggedTensor`
once composition has put several output labels on an arc, and which one
depends on how the graph was built rather than on anything the caller
chose — so both have to be handled.

**The equivalence gates are scaffolding, and retiring them is a decision.**
Everything that compares against `tests/golden/reference/` exists to answer
one question — *does the Python do what Kaldi did?* — and that question
stops being asked, per stage, the moment Kaldi no longer owns that stage.
Keeping those gates past that point is not caution, it is harmful: they pin
the Python to reproducing Kaldi's accidents. `format_weight` narrows to
float32 **only** because Kaldi's `BaseFloat` is single precision; once
nothing compares against Kaldi, computing in double is strictly better and
the byte-exact test would forbid it. The same goes for `arpa2fst`'s state
numbering and `fstprint`'s formatting.

So retirement is per stage, deliberate, and recorded in the PR that does it
— never by deleting a test that has become inconvenient, which is the same
failure as raising `max_wer` to make a run pass. Three things survive the
migration and must not be swept up with the rest:

- **The WER ledger.** It is not an equivalence check against Kaldi's
  *implementation*; it is a regression gate on the system's output. It stays
  permanently, with `reference_wer` re-anchored to the Python baseline once
  that is the baseline.
- **Behaviour tests that happen to have been validated against Kaldi.** The
  back-off rule, "the word rides only the first arc", "`</s>` is a final
  weight and not an arc" — these say *correct*, not *same as Kaldi*, and
  they keep their value when Kaldi is gone. The test to apply is whether a
  test would still mean something if Kaldi had never existed.
- **The captured reference data itself.** Deleting a test is cheap and
  reversible; the capture is not reproducible once the image stops
  building, and Kaldi is bit-rotting. It is the only record of what the
  pre-migration system did, and it costs nothing to keep.

**Kaldi's output is recorded, not re-derived.** `tests/golden/reference/`
holds what Kaldi produced from a real `yesno` run inside the pinned image,
captured by `tests/reference/capture.py` and described by a `manifest.json`
that names the image digest. Each Kaldi stage that moves to Python is
compared against that, in `tests/reference/test_against_reference.py`, at the
tolerance the manifest records for it — so a migration PR is gated in tiers 1
and 2, with no Kaldi installed anywhere.

Recording rather than comparing live is not a convenience. **Kaldi is
bit-rotting**: recent commits cannot fetch the OpenFST version their own
source needs, and the OpenBLAS they pin no longer compiles on current
hardware. The image that works is pinned by digest, and its output is worth
capturing while it can still be produced.

The capture is **never written by hand**. It comes from a nightly run and is
committed from the uploaded artefact. Fabricated reference data is worse than
none: every comparison against it would pass while meaning nothing. Likewise,
a reference edited to make a test pass is no longer a reference — re-capture
instead, and say in the PR what moved.

The WER ledger is `tests/golden/wer/yesno.json`: one `reference_wer` per
topology, taken from `egs/yesno/asr/README.md` and so from the author's own
pre-refactor CUDA runs, and one `max_wer` that is the gate. **Raising
`max_wer` to make a run pass is how a ledger stops meaning anything** — judge
a change against `reference_wer` and tighten `max_wer` deliberately.
`test_set` has 232 reference words, so one word error is 0.43%, which is
also this corpus's resolution limit: it cannot distinguish a change worth
less than one error, and that is why mini-librispeech exists.

**It is re-anchored to the Python pipeline now.** Every `measured_wer`
had been from run 44962562909, taken on 83-dimensional features with
Kaldi doing the data preparation, the language directory, the features
and CMVN — none of which is true any more. They come from run
46155782177, the first yesno run of the pipeline as it now is, so
`features.measured_at` equals `features.current` for the first time
since pitch was dropped, and every entry carries a
`measured_breakdown`.
**`max_wer` was deliberately not touched in the re-anchoring**, which
leaves some gates a little wider relative to their topology and some a
little narrower, because they were `measured + 3 errors` against the
*old* measurement. Tightening wants more than two runs: the spread
between the last Kaldi-pipeline run and the first Python one is one word
error in 1,856 across eight topologies, **moving in both directions**,
and that is the whole of the evidence about run-to-run variation on this
corpus. Two runs would make a band that was a guess written down.
`reference_wer` is **not** re-anchored and should not be: it is the
historical record, and the comparison against it is what showed that
dropping pitch cost three word errors in total.

**yesno has a third reading, and two of its eight gates are tightened
on it.** Run 46750079044 scored **eight word errors of 1,856** -- level
with the last Kaldi-pipeline run and one better than the first
Python-pipeline one -- with all eight topologies inside their gates and
`sclite` agreeing with `BenNevis.utils.scoring` on every one. Both jobs
ran the single digest `495c5a3e`, so #147's fix has now held on two
consecutive runs.
The three readings per topology, in run order -- 46139958942,
46155782177 and 46750079044:

| topology | | | | |
| --- | --- | --- | --- | --- |
| `2state` | 0.43 | 0.43 | 0.43 | identical |
| `2state-1` | 0.43 | 0.43 | 0.43 | identical |
| `3state-skip` | 0.00 | 0.43 | 0.00 | moved |
| `3state-skip-1` | 0.43 | 0.00 | 0.43 | moved |
| `3state-skip-2` | 0.86 | 0.86 | 0.86 | identical |
| `ctc` | 0.00 | 0.00 | 0.00 | identical |
| `mmictc` | 0.43 | 0.86 | 0.86 | moved |
| `mmictc-1` | 0.86 | 0.86 | 0.43 | moved |

**Four moved by exactly one error and in both directions**, which is the
training variation this corpus has shown since the first re-capture and
not a pipeline difference.
The rule is written into the ledger so the next reading applies the same
one: the worst of the three readings plus **two** errors where all three
agree, plus **three** where any moved, never widening, and **only when
the move is worth at least one word error**. That last clause is what
stopped `mmictc-1` moving 2.16 to 2.15 -- a change of 0.01 on a corpus
whose resolution is 0.43 is rounding dressed up as a decision, and it
would have read in the diff as a tightening. So `2state` goes 1.72 to
1.29, `ctc` goes 1.29 to 0.86, and the other six stand: four are already
at or below what the rule gives, which is itself worth knowing, since the
old gates were measured-plus-three against the *83-dimensional*
measurement and some were tighter than anyone had checked.
**What was deliberately not done is add `other_runs` and `spread` to this
ledger.** Those fields were designed for mini-librispeech, which has one
topology, and `test_the_gate_covers_the_spread_it_recorded` requires
*every* topology's allowance to exceed `spread["points"]`. On eight
topologies the "spread" would be the difference between the best and
worst *topology* -- 0.86 points, nothing to do with run-to-run variation
-- and every gate would be coupled to it. A field whose meaning changes
with the corpus is worse than no field, so the readings are recorded in
the ledger's own comment and here instead, and extending the schema is a
decision rather than something done in passing.

**yesno has a fourth reading, it is the best on record, and it is the
first one taken with dropout off.** Run 48401941273 scored **seven
word errors of 1,856** against the three previous readings' eight,
nine and eight, with all eight topologies inside their gates and both
decoders agreeing. The four readings, in run order -- 46139958942,
46155782177, 46750079044, 48401941273:

| topology | | | | |
| --- | --- | --- | --- | --- |
| `2state` | 0.43 | 0.43 | 0.43 | 0.43 |
| `2state-1` | 0.43 | 0.43 | 0.43 | 0.43 |
| `3state-skip` | 0.00 | 0.43 | 0.00 | 0.00 |
| `3state-skip-1` | 0.43 | 0.00 | 0.43 | 0.43 |
| `3state-skip-2` | 0.86 | 0.86 | 0.86 | 0.86 |
| `ctc` | 0.00 | 0.00 | 0.00 | 0.00 |
| `mmictc` | 0.43 | 0.86 | 0.86 | **0.43** |
| `mmictc-1` | 0.86 | 0.86 | 0.43 | **0.43** |

**The dating is the point.** #161 -- dropout was on at decode time,
`F.dropout`'s `training` defaulting to True and never consulting the
module -- merged on 2 December, and all three earlier readings predate
it. So yesno's ledger is still anchored to a quantity that no longer
exists, exactly as mini-librispeech's was before it was re-anchored,
and this is the first reading of the quantity the gates now describe.
It improves, which is the direction the fix predicts: `mmictc` and
`mmictc-1` each recover an error and nothing gets worse.
**What has deliberately not been done is re-anchor it.** One reading
cannot separate the fix from this corpus's own variation -- four
topologies have moved by exactly one error in both directions across
the three dropout-on runs -- and 232 reference words make one error
0.43%, so this corpus cannot resolve anything finer than the movement
it already shows. `measured_wer` stays where it is until a second
dropout-off reading agrees, which is the rule this ledger already
applies to tightening and the same restraint mini-librispeech's
re-anchoring recorded when it set `spread` to 0.00 over two runs
rather than claiming the gate could narrow.

**The fifth reading agrees with the fourth topology for topology, so the
ledger is re-anchored -- and the agreement is the finding, not the
total.** Run 51560291939, the scheduled nightly of 24 December on
`2eb526d`, scored **seven word errors of 1,856**, level with the fourth
reading. The five readings, in run order -- 46139958942, 46155782177,
46750079044, 48401941273, 51560291939:

| topology | | | | | | |
| --- | --- | --- | --- | --- | --- | --- |
| `2state` | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | stable |
| `2state-1` | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 | stable |
| `3state-skip` | 0.00 | 0.43 | 0.00 | 0.00 | 0.00 | moved |
| `3state-skip-1` | 0.43 | 0.00 | 0.43 | 0.43 | 0.43 | moved |
| `3state-skip-2` | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 | stable |
| `ctc` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | stable |
| `mmictc` | 0.43 | 0.86 | 0.86 | 0.43 | 0.43 | moved |
| `mmictc-1` | 0.86 | 0.86 | 0.43 | 0.43 | 0.43 | moved |

**Four of the eight moved across the three dropout-on readings and none
moved across the two dropout-off ones**, which is the first time two
consecutive yesno readings have agreed on every topology. The entry
above said `measured_wer` stays "until a second dropout-off reading
agrees"; this is that reading, and it agrees to the error rather than to
the total, so the re-anchoring is the rule being applied rather than a
decision taken. Nine errors become **seven**, with `mmictc`, `mmictc-1`
and `3state-skip` each recovering one.
**`3state-skip-1` moves the other way, 0.00 to 0.43, and that is an
anchor moving upward.** This file calls that the way a ledger stops
meaning anything -- when it is done to admit a run. It is not that here:
its gate is unchanged, so nothing is relaxed, and the 0.00 it replaces
is a dropout-on figure for a quantity that no longer exists. Keeping one
topology on the old era while the other seven move would be the worse
answer.
**And the gates tighten by exactly one, which is less than "tighten the
gates" suggests and is what the rule gives.** The rule is the one this
file stated at the third reading, extended from three readings to five:
the worst dropout-off reading plus two errors where every reading
agrees, plus three where any moved, never widening, and never moving for
less than one word error. `mmictc-1` goes **2.16 to 1.72**; the other
seven are already at or inside what that gives, and `3state-skip-2` is
the one the rule would *widen*, 1.29 to 1.72, so it keeps 1.29.
**Two readings agreeing is not evidence that a topology cannot move**,
which is why the four that have moved keep three errors of headroom
rather than two. The two whose movement the fix predicts -- `mmictc` and
`mmictc-1`, which each recovered an error and kept it -- would gate at
1.29 if that attribution were taken as established, and it is not: two
readings cannot separate the fix from the noise, which is the same
reasoning that refused to re-anchor on the fourth reading alone.
The run's other gates passed with nothing to report, and two figures in
them are worth keeping as the shape of a healthy nightly: the filterbank
and the normalised features differ from Kaldi's on **0 of 1,412,080 and
0 of 1,519,680 elements** past 1.5 local grid steps with a worst case of
exactly **1.00 steps** -- the boundary-flip signature -- and all eight
topologies' language directories match on seven tables each.

**There are two ledgers now, and they are discovered rather than listed.**
`tests/recipes/test_ledger.py` had yesno's path as a module constant, which
is the shape that left mini-librispeech's captured reference unread until
`tests/reference/test_corpora.py` was written — so committing a second
ledger would have added a file no test looked at. It globs
`tests/golden/wer/*.json`, asserts it found some, and runs the checks that
are true of any ledger over all of them; what is true of one corpus alone —
yesno's eight-words-per-utterance arithmetic, mini-librispeech's absent
reference — lives in its own class.

**`tests/golden/wer/mini_librispeech.json` is the first ledger entry this
project has had from a run whose point was the model.** Run 46100161743,
eight epochs of `ctc`, all stages, success in 5h34m of a 5h50m ceiling:

| | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| BenNevis's search | **46.56%** | 26.6 | 19.1 | 0.8 |
| Kaldi `decode-faster` | 48.8% | 25.7 | 22.2 | 0.9 |

on all 1,089 utterances of `dev_clean_2`, 20,138 reference words, from the
same checkpoint — so **2.24 points** apart on the search alone, and the
difference is mostly deletions, 19.1 against 22.2. That is the third time
the Python search has come out ahead of `decode-faster` by deleting less,
on three different checkpoints, which makes it a property of the two
searches rather than of one model. Wall time was 20m38s at `--nj 8` after
a 55s graph build, against `decode-faster`'s 7m07s: **2.9x**, and peak
memory across all eight shards was 5,321MiB on a 16GiB runner.

Four things about that entry are decisions rather than records.
**The gate is `measured_wer` plus two points, which is wider than the
evidence justifies.** One run gives no estimate of run-to-run spread: the
decode is deterministic given a checkpoint — every `nj` from 1 to 8 gives
byte-identical hypotheses — but the training that produces it is not
bit-reproducible across runners, and this model is undertrained and on a
steep part of its curve. Two points is 403 word errors of 20,138, which
catches a broken feature pipeline or a decoder that deletes everything and
nothing subtler. The second recorded run is what should tighten it, and
`test_ledger.py` caps any gate's allowance at three points so the
widening cannot continue quietly.
**The second run is recorded now and the gate was deliberately not
tightened.** Run 46166589174 -- the run whose silent skip is what put this
ledger under test at all -- trained the same eight epochs of the same
recipe on the same processor model and scored **47.21%** against 46.56%,
with `decode-faster` at **49.1%** against 48.8%. So the spread this corpus
has shown is **0.65 points**, 132 word errors of 20,138, and the gate's
two points is about three times it rather than an unestimated allowance.
Tightening on a sample of two would still be "a band that was a guess
written down", which is what yesno's re-anchoring refused to do on the
same evidence, so what the second reading buys is the spread and what
tightens the gate is a third reading that agrees with it. It lives in
`other_runs` with its own provenance and loss curve, and
`measured_wer` stays the first run's, because `max_wer` was set from it
and an anchor that moves to whichever run was last is not an anchor.
**Recording it is a gate rather than a note**, which is the only reason
it belongs in the ledger: `test_ledger.py` requires every recorded run to
be inside `max_wer`, requires `spread` to agree with the runs it is
derived from, and now **fails a gate narrower than the recorded spread**
-- so the two-point band cannot be tightened past the evidence without a
test saying so. The second run also repeats the search property: 20.3%
deletions against `decode-faster`'s 22.9%, the fourth checkpoint on which
the Python search wins by deleting less. It cost 36.8 minutes an epoch on
an AMD EPYC 7763, and decoded in 20m16s against 6m55s -- 2.9x again, the
same ratio as the first run on a different machine.
**The third reading agrees, the gate was still not tightened, and the
reason is a defect in the nightly rather than in the number.** Run
46313131471 scored **47.52%**, so the three readings are 46.56, 47.21
and 47.52 and the spread is **0.96 points** against a gate that allows
2.04. The ledger's own comment had said a third reading agreeing with
the spread is what tightens it, and two things about this one argue the
other way.
**Its two jobs ran different images.** `train` and `decode and compare`
each resolve `ghcr.io/<owner>/bennevis-kaldi:latest` in their own `Work
out the image name` step, and the torch pin's rebuild landed between
them -- so the checkpoint was trained under **torch 2.15.0** and decoded
under **2.11.0**, logged as such by both jobs, on digests `a96f6c57` and
`495c5a3e`. So it is not the clean first reading on 2.11.0 it appeared
to be: the training half matches the two readings above and the decoding
half does not, and a gate tightened on it would be tightened on a
straddle. **This is the split nightly's one unguarded seam.** The base
image is pinned by digest precisely so that "an image that moved
underneath the WER ledger would turn it into noise", and the two halves
of a six-hour run resolving our *own* image independently reintroduces
exactly that, one level up. What makes it worth fixing is that this run
found it by accident, and a run that straddled a rebuild with a real
behaviour change in it would have been read as a WER movement.
**It is fixed now, and the seam is closed.** `train` declares an `image`
output carrying the digest its own `Pull the Kaldi image` step resolved,
and `decode` takes that as its `IMAGE` instead of resolving the tag a
second time. The pull step stays one copy in both jobs -- it writes the
digest to `$GITHUB_OUTPUT` either way and only `train` declares it --
because a drifted pull is how the two would come to record different
digests in the capture manifest; the resolution step is now the one that
deliberately differs, so it is out of `test_nightly_split.py`'s
identical-preamble list and pinned by a coupling test instead.
**The fallback is reachable rather than defensive, and it warns.**
`decode` is `always()`, so it runs when `train` was lost before it pulled
anything, and the output is then empty -- so the tag has to stay as the
escape. What it must not be is silent, because a straddle nobody is told
about is the whole defect, so that branch emits a `::warning::` naming
it. All three properties are mutation-verified: resolving the tag
unconditionally, `train` dropping the output, and the pull step drifting
each fail a test.
**And three strictly increasing readings are as consistent with a trend
as with noise.** 46.56 → 47.21 → 47.52 is monotone, and the anchor is
both the smallest and the oldest, so a tighter band would be asserting
that it is the centre. A spread is the right summary of a sample this
size.
**What the third reading does buy is the thing the first two could not
show: the validation loss turned over.** 4.5315, 2.9019, 2.3509,
2.1000, 1.9750, 1.8894, 1.8517, **1.8481**, 1.8612 -- epoch 8 is the
minimum and epoch 9 is worse, so eight epochs is where this recipe and
this model stop improving, and the first entry's prediction that "a
ninth epoch would buy something" is **refuted**. The deeper model was
the right thing to name. The run reached nine epochs only because it was
dispatched with no `max_epochs` and took the config's 20, then hit the
330-minute ceiling at 34.5 minutes an epoch on an Intel Xeon 6975P-C;
`best.pt` is epoch 8's either way, and the checkpoint is comparable
because `ReduceLROnPlateau` does not depend on the epoch count.
**That turnover broke a test, and the test was wrong rather than the
data.** `test_ledger.py` asserted `losses == sorted(losses,
reverse=True)` -- a plain monotone fall -- which held only for as long as
no recorded run had reached its minimum. Asserting it would have forced
the entry to drop the ninth reading and so to hide the one epoch that
carries information. It now asserts the curve falls **strictly to its
minimum**, that the minimum is not the first epoch, and that a new
`best_epoch` field names it, which is also what says which epoch the WER
came from. The sanity check the old assertion was really making -- that
the numbers were copied rather than typed -- survives, and is
mutation-verified three ways: a wrong `best_epoch`, two swapped losses
and a flat stretch each fail it. **Relaxing an assertion to admit data
is the shape this file warns about everywhere**, so the distinction
matters: this one was a proxy for transcription errors that had been
written as a claim about optimisation, and the replacement is strictly
stronger about the thing it was for.

**`measured_wer` is the Python search, not Kaldi's.** The ledger is a
regression gate on the system's output, and gating on `decode-faster`
would make it depend on a dependency being deleted. Kaldi's number is
recorded beside it as a cross-check on the whole graph and search chain.
**Only `ctc` is in it**, because at 36 minutes an epoch the other seven
topologies have never been trained on this corpus. A topology absent from
`topologies` is unmeasured, not passing, and the test that the ledger
covers exactly what `run.sh` trains is what keeps those two facts the
same fact.
**The validation loss was still falling** — 4.5318, 2.8998, 2.3510,
2.1049, 1.9717, 1.8920, 1.8555, **1.8279**, improving by 0.080, 0.036 and
0.028 over the last three — so this is a flattening curve rather than a
bottomed one, and the ledger records the whole curve for the next run to
be read against. The thing to change is the model, not the epoch count:
`conf/model/rnnp.yaml` is 3 × 320 where librispeech's is 3 × 1024.
The per-epoch loss is also 0.018 *worse* than the 83-dimensional run's
1.8100 at the same epoch, while the WER came out 0.9 points better — a
reminder that the two do not move together and that the ledger gates the
one that matters.
**That easy win is taken.** The eight shards had finished across a
**five-minute spread**, 08:16:59 to 08:22:03, because `decode_k2.py`
block-split an `output.scp` that is sorted by duration, so the last shard
got every one of the longest utterances and seven shards sat idle at the
end. `split_entries` interleaves now -- `entries[start::count]` -- which
makes each shard a near-uniform sample of the length distribution.
**The reason it had not been done is a comment that was wrong.** The old
`shards` docstring said contiguous blocks were needed "because the blocks
are concatenated in order afterwards and the recipe merges the result
against `ref.wrd.trn` by position". They are not merged by position:
`read_trn` returns a mapping from utterance id and `score` looks every
reference utterance up by id, so the order affects nothing that is
scored. A justification nobody checked had made a free change look
unsafe -- the same shape as the stale `continue-on-error` comment, and
worth the same suspicion.
What the order *does* decide is the bytes of `hyp.wrd.trn`, and the claim
that "every `nj` from 1 to 8 gave byte-identical hypotheses" was true only
by the accident of splitting contiguously. `in_scp_order` restores the
scp's order explicitly before writing, so that property now holds **by
construction**, and the tests assert it across every `nj` rather than at
one. An utterance the decoder returned that is not in the scp is appended
rather than dropped, because `score` fails loudly on a mismatch and an
unexpected extra has to survive to be seen.
The three helpers were lifted out of `main` to be testable at all: nested
in a function that needs k2, a graph and a trained model, the split could
only ever have been exercised by a five-hour run. The balance test is
paired with a **counter-example** that fails for a contiguous split, so
it is known to discriminate rather than merely to pass.

The error rate itself is computed by `BenNevis.utils.scoring`, in Python, not
read out of `sclite`. That keeps sctk off the measurement path and makes the
number testable in tier 1. `sclite` is then the *independent oracle*: tier 3
asserts the two agree on real output, which is a stronger check than either
alone and avoids pinning a parser against a hand-made fixture.

## Environment

Locally a venv in `tools/venv` created by `tools/create_env.sh`.

For anything that needs Kaldi there is an image, `docker/Dockerfile`,
published as `ghcr.io/zhaozeyu1995/bennevis-kaldi`. It derives from the Kaldi
project's own CPU image and adds CPU torch and k2 at the same versions as
CI's tier 2 — but **not BenNevis**, which is reached through a mounted
working tree so that the image tests the commit in front of it. The
entrypoint creates the `tools/kaldi` and `tools/venv` links the recipes
expect. `docker/README.md` has the detail; `docker/smoke.sh` checks an image
has everything a recipe invokes.

**Kaldi is borrowed, not built, and deliberately so.** Building it here was
tried and abandoned, and the knot is worth knowing before anyone tries
again: Kaldi fetches OpenFST 1.8.4 from openfst.org, which refuses a CI
runner's egress on both schemes, and falls back to OpenSLR, whose mirror
stops at 1.8.1 — dead for everyone on recent Kaldi. Taking 1.8.1 instead
builds `tools` and then fails in `src`, where `fstext/lattice-weight.h`
compares a pointer with a character, valid only from OpenFST 1.8.2 on. And
OpenBLAS 0.3.13, which Kaldi pins, needs `TARGET` forced to compile on a
current CPU at all. Maintaining that is maintenance of the dependency goal 2
exists to delete; the prebuilt image is the right level of investment for
something on its way out.

The base is pinned by **digest**, not tag: an image that moved underneath the
WER ledger would turn it into noise.

The image is linux/amd64 only, which is what the base publishes. Its Python
is Debian 12's 3.11 rather than the 3.12 the other tiers use, so a failure
seen only in tier 3 may be an interpreter difference — check that early.

torch and k2 appear in both `docker/Dockerfile` and `ci.yml`'s tier 2 job,
and `tests/docker/test_pins.py` fails if the two disagree — a mismatch would
surface as a k2 import error inside a nightly job, a long way from its
cause. The image's dependency list is derived from `pyproject.toml` by
`docker/deps.py` rather than written into the Dockerfile, for the same
reason. The image is built only when `docker/`, `pyproject.toml` or its
workflow changes.

**The pin is torch 2.11.0 and `k2==1.24.4.dev20261124+cpu.torch2.11.0`,
and it was moved to Kaggle's torch rather than the other way round.**
The free GPU lane runs Kaggle's own image, which ships what it ships, so
adopting it was the only alignment available -- and the wheel
`tools/kaggle/smoke.py` found and installed there,
`1.24.4.dev20261124+cuda13.0.torch2.11.0`, is the *same k2 build* as the
CPU pin, compiled for CUDA. What it buys is that a Kaggle figure's
absolute seconds become comparable with CI's instead of only its ratios,
which is what the `nj` sweep could not claim.
Three things had to be checked before the pin moved, and one of them
decided the build.
**The k2 build had to move too, because `dev20261112` has no macOS wheel
at torch 2.11.0.** It publishes `manylinux` x86_64 and aarch64 and
`win_amd64` for cp311 and cp312 and nothing for Darwin, so keeping the
old build date would have silently dropped tier 2's macOS leg -- not by
failing, but by `--find-links` finding no candidate on one of three
runners. `dev20261124` publishes `macosx_11_0_arm64` alongside the other
three for both interpreters, which is why the pin names it. **Check the
index per platform, not per version**: the tier 2 matrix is three
operating systems and the Docker image is a fourth interpreter, cp311
against their cp312, and a wheel set can be complete for one and not the
other.
**torchaudio is still unpinned and still resolves.** 2.11.1 is the
latest release and requires `torch>=2.11`, so `pip install torch==2.11.0
torchaudio` gives 2.11.1 -- which is the torchaudio Kaggle has, so that
half aligned for free. Worth knowing that 2.11.0 declares **no** torch
requirement at all, so a resolver's freedom here is wider than it looks.
**And the WER ledger's two mini-librispeech readings were taken on
2.15.0.** 46.56% and 47.21% are both pre-pin, so the next reading is the
first on 2.11.0 and a difference between it and them has two candidate
causes rather than one. The provenance is already recorded -- each run
carries the image digest it ran under, and the Dockerfile's pin is inside
that digest -- so this is a confound to name when the third reading is
read, **not** a reason to widen `max_wer`. The same applies to yesno's
eight entries, where one word error is 0.43% and the corpus cannot
resolve a version difference anyway.

**The build keeps no layer cache, and the arithmetic is why.** Measured on
the 21 November build: the layers a cache could save are apt at 16.4s, the
venv at 2.6s, torch and k2 at 27.6s and the remaining dependencies at
11.1s — 58 seconds in total — while `cache-to: type=gha,mode=max` spent
**209.9s** exporting and held **5.22GiB**, which was 88% of everything
cached for this repository against a 10GB budget the nightly's corpus
caches now want. The Dockerfile is single stage, so `mode=max` bought
nothing over `mode=min` and the export covered the whole image including
the 2.1GiB Kaldi base — a base pinned by digest that comes from Docker Hub
in 67.6s with or without a cache. The Actions cache is **scoped per
branch** as well, so a pull request touching `docker/` exported its own
2.61GiB copy that master could never read; that is how two identical
copies came to exist. Dropping it took the build from 6m09s to about
2m39s. `tests/docker/test_build_cache.py` pins it, because an eviction
caused by this would show up as a nightly quietly re-downloading 1.2GiB
rather than as a failure. A registry cache is not forbidden — it does not
touch the Actions budget — but 58 seconds is the number to beat.

**SpecAugment exists now, and it is off by default.**
`BenNevis.core.augment.SpecAugment` masks bands of frequency and spans of
time in a padded batch, and `Trainer` applies it in `_compute_loss` --
which is reached from both `_train_batch` and `_valid_batch`, so the
module being a no-op outside `training` is what keeps the validation loss
comparable across epochs. A validation loss computed on masked features
would wander with the mask draw rather than with the model, and both the
mid-epoch save schedule and the ledger read that loss.
Four decisions in it are not defaults, and each is a failure that would
produce a slightly worse WER and no other symptom:
**time masks are placed inside each utterance's own length**, because a
batch is padded to its longest member and a mask in the padding does
nothing -- the duration samplers group *similar* lengths, not identical
ones, so masking over the padded width weakens the augmentation in
proportion to how ragged each batch is; **the width is capped at a
fraction of the utterance**, since a 100-frame mask removes a sixth of a
600-frame yesno utterance and all of a 60-frame one, and the cap is what
lets one setting serve corpora whose lengths differ by an order of
magnitude; **the mask value is zero because CMVN has already made each
dimension zero-mean**, so zero is the mean and masking to it is masking
to no information -- which also means this only belongs *after*
normalisation; and it **does not write in place**, because the batch it
is handed is the one the DataLoader still owns.
Time warping, the paper's third transform, is deliberately absent: it
needs an interpolation per utterance, it is the smallest of the three
contributions, and espnet leaves it off too.
**None of it is measured on this project yet.** It is off in every
recipe, with the settings written out and commented in
`conf/trainer/default.yaml`, and the WER ledger is how it gets judged --
a 66% WER on five hours of audio is what it exists to move. The tests
pin the four failure modes above rather than the WER, because a WER
cannot be asserted in tier 1b and the failure modes can.

## Gotchas

- **The dynamic batch samplers had three bugs and no tests.** The first real
  tier 3 training run found them in sequence, and `tests/samplers/test_dynamic.py`
  now pins all three. They are worth knowing because two are the kind that
  recur: `num_batches` is only created inside `__iter__`, where the batches
  are formed, so a caller must read it *after* iteration has begun — and
  declaring it alone is not enough, because the count then stays `None` and
  the mid-epoch save schedule silently stops firing. The sampler also called
  `torch.cuda.current_device()` unconditionally, making dynamic batching
  unusable without CUDA. And an utterance longer than `max_sum_dur` **looped
  forever**: the batch was reset but the pointer never advanced. Note
  `max_dur` can exceed `max_sum_dur` in the shipped configs, so that one was
  reachable with real data.
- **The mini-librispeech trainer does not leak. glibc was holding the
  heap, and the whole 8GiB came back from one `malloc_trim(0)`.** Three
  `ctc` runs were SIGKILLed on a 15.6GiB runner -- epoch 4, epoch 4 and
  epoch 7, so the epoch was never the pattern, the race between growth
  and the epoch count was -- and the trainer was seen climbing to 7.4GiB
  in epoch 1, plateauing four epochs, then rising to 9.3GiB and dying
  with 9MiB of the host left. Two readings settled it, in this order,
  and the order is the lesson: measure the composition before theorising
  about the cause.
  **First, no Python type is growing.** Run 45511013199, two epochs:
  resident 808MiB, 7894MiB, 9130MiB, against live tensor storage of
  130MiB, 169MiB, 169MiB and a tracked object count of 960,770, 961,347,
  961,127 -- flat within four hundred across 8.3GiB. The named growers
  are three-figure instance counts. So `gc.get_objects()` had answered
  the question it was built for in the negative, and `tracemalloc` would
  have been the same instrument again: both see only what Python
  allocated.
  **Second, the memory was free all along.** Run 45554764613 ended epoch
  1 at 6030MiB and epoch 2 at 6645MiB, and `trim_malloc` took both back
  to the *same* **1058MiB**, releasing 4972MiB and 5588MiB. Identical
  post-trim sizes two epochs apart is the whole proof: there is nothing
  accumulating, and each epoch simply leaves about 5.5GiB of free heap
  that glibc will not return to the kernel on its own -- which it never
  does for a block in a secondary arena, and a workload that allocates
  and frees large arrays across threads, as k2's intersection and torch's
  CPU kernels both do, is what fills those arenas.
  So `fit` now trims once an epoch, which **bounds** the resident size at
  one epoch's allocation instead of letting it accumulate towards the
  runner's limit. Two properties of that are pinned in
  `tests/core/test_training_logs.py` and each is mutation-verified
  separately: the trim happens once an epoch, and it happens on **every
  rank**, because only rank 0 logs and a four-rank run where three never
  gave the heap back would be the same failure with three quarters of the
  evidence missing. The baseline reading before training deliberately
  does not trim -- there is nothing to give back yet, and trimming there
  would make the first epoch's growth unreadable.
  **Eight full epochs have now exercised it, and the bound holds.** Run
  45715720923 read 5054, 8161, 7649, 7596, 7449, 7282, 7113 and 7315MiB
  resident and **1077, 1076, 1074, 1073, 1072, 1073, 1072 and 1072MiB
  after the trim** -- the same figure to within 5MiB across all eight,
  releasing up to 7085MiB at once, with tracked objects flat at 961,478
  from epoch 2 on. The three runs before this fix were SIGKILLed in
  epochs 4, 4 and 7; this one finished training and was cancelled for
  time in stage 10 instead, which is the failure mode it was meant to
  trade down to.
  Three things not to mislearn from this.
  **The loss path was measured clean and that was correct**: 2,000 steps
  of `GraphLoss` with the real `compile_training_graph`, fixed and varying
  batch shapes, flat at about 400MiB; `k2.Fsa.to()` returns `self` on the
  same device; `k2.arc_sort` on a sorted topology is a no-op; `kaldiio`'s
  `LazyLoader` caches no arrays. None of it explained the growth because
  none of it was the growth.
  **The absolute numbers are runner-dependent and the trim's are not.**
  The 8.3GiB run was an Intel Xeon 6973P-C and the 5.5GiB one an AMD EPYC
  7763, both 4 cores and 15.6GiB; the post-trim size was the same twice
  on the one runner, which is the figure that carries the argument.
  **`trim_malloc` returns None off Linux**, because macOS, Windows and
  musl have no `malloc_trim`. A probe answering False there would read as
  "the memory is in use" on a platform where the question was never put.
  If this ever needs to go further, `MALLOC_ARENA_MAX` attacks the cause
  rather than the symptom, but it has to be set before the allocator
  initialises, so it belongs in the launcher and not in `fit`.
- **Where a training epoch's time goes is measured now, and the answer
  is that the encoder is nearly all of it.** mini-librispeech costs 20
  to 70.4 minutes an epoch with no predictor, and nothing in this file
  said what that time *was*. `tools/profile/encoder_probe.py` builds the
  recipe's own encoder -- read from its `conf/model/*.yaml`, so the
  shape measured cannot drift from the shape trained -- and times a
  forward and backward on a 1,185-frame utterance, which is this
  corpus's mean at a 10ms shift. Run 46555326663, on a 4-vCPU AMD EPYC
  9V45:

  | | batch 1 | batch 2 | batch 8 | batch 16 |
  | --- | --- | --- | --- | --- |
  | **1 thread** | 1,575.6 | 1,416.2 | 6,289.5 | 8,546.3 |
  | **2 threads** | 1,181.8 | **899.4** | 1,288.7 | 5,489.7 |
  | **4 threads** | 1,476.0 | 1,013.1 | 1,298.1 | 4,898.1 |

  milliseconds an utterance. 1,519 utterances at 1,416 ms is 35.9
  minutes, which **is** the observed epoch -- so the graph loss, the
  data loader and the optimiser are rounding error, and anything that
  does not touch the encoder cannot move a training run.
  **`OMP_NUM_THREADS=1` was costing 1.57x**, and that is the whole of
  what this measurement bought back. It was set as a control while the
  20-versus-34-minute variance was being diagnosed and never revisited;
  the training job passes **2** now. Two is also torch's own default
  here -- it reported `2 default threads` on a box whose `nproc` is 4 --
  so this is explicit agreement with it rather than a tuning guess, and
  it is stated rather than omitted so a runner with a different core
  count cannot quietly change the arithmetic. **Four is worse than
  two**, because a 4-vCPU runner is two physical cores and the rest is
  oversubscription.
  **The decode job keeps 1, and the asymmetry is measured on both
  sides.** `decode_shards` forks because four processes were 3.3x where
  four threads were 1.44x, and `viterbi.py` pins each shard with
  `torch.set_num_threads(1)`, so threads there contend with `--nj`
  rather than helping. `tests/ci/test_train_probe.py` pins the two
  jobs' values separately, which it has to: the test that used to say
  "the nightly still passes one thread" went on passing after training
  moved to two, because *decode* still passes one -- green while
  checking something it did not claim, which is the stale-assertion
  shape this file keeps recording.
  **And raising the training batch is measured harmful, which kills the
  obvious idea.** `max_sum_dur` is 30 seconds against a mean utterance
  of 11.85, so batches hold one or two, and widening it looked like the
  large free win. Per utterance the cost **rises** beyond batch 2 --
  6,289.5 ms at batch 8 on one thread against 1,416.2 at batch 2, which
  is 4.4x for 4x the data and so not compute scaling at all.
  **The probe's two lanes localise the cause between them.** The
  validation lane is the same encoder under `no_grad` and it does *not*
  blow up: 171.8, 150.8, 101.4, 90.6 ms an utterance at batches 1 to 16,
  improving throughout. So what breaks the training lane is the backward
  pass's stored activations -- a BLSTM keeps its gates for every one of
  1,185 timesteps across three layers and two directions -- and the
  limit is memory on a 16GiB runner, which is the same wall that
  SIGKILLed three runs.
  **The probe samples peak resident size now, so that stops being an
  inference.** `BenNevis.utils.memory.PeakRss` is a sampling thread
  keeping the maximum, and each configuration reports its peak both
  absolutely and over a baseline taken **after** a `malloc_trim` --
  without the trim a row inherits the previous row's freed arenas and
  the absolute peaks climb across the sweep whatever the encoder does,
  which is this file's own glibc entry arriving in an instrument. The
  summary prints the train-against-valid gap at the widest shared batch,
  which is the activations figure directly: the two lanes are the same
  encoder on the same batch and differ in the backward pass alone.
  Four things about it are decisions rather than details.
  **`ru_maxrss` cannot do this job and is still read once.** It is a
  high-water mark for the whole process that never decreases, so it can
  bound what the sampling missed between reads and can never attribute a
  peak to one configuration of several. `max_rss_bytes` is there for the
  cross-check alone, and its unit is **kilobytes on Linux and bytes on
  macOS** -- converted in one place because that difference has been
  misreported here before.
  **The interval is per platform, because the reader is not.** On Linux
  `rss_bytes` reads `/proc/self/statm` and 10ms is cheap; on macOS it
  forks `ps`, so the default is 200ms and sampling a fork every 10ms
  would perturb the measurement it is taking.
  **`tracemalloc` would have been the wrong instrument**, for the reason
  the trainer entry above records: it and `gc.get_objects` see only what
  *Python* allocated, and a BLSTM's stored activations are torch's. The
  same mistake twice would have been the instructive one.
  **And it broke tier 1 on Windows, by patching a module Windows has
  not got.** The unit conversion was pinned with
  `monkeypatch.setattr("resource.getrusage", ...)`, and that form
  resolves its target by **importing** `resource` -- so on Windows the
  patch itself raises and the test fails on the one platform whose
  branch it was checking. A stub in `sys.modules` has no such problem
  and covers all three branches everywhere, Windows's `None` included.
  Reproduced locally by making `resource` unimportable, which is the
  same technique `tests/decode/test_pipeline.py` uses for k2 and the
  only way to test a platform one is not on. This is the third Windows
  tier 1 breakage of the same shape as `as_posix()` and the executable
  bit, and the rule they share now has a second half: **a property one
  platform cannot represent should be asserted where it is stored -- and
  a test for a platform's own branch must not need that platform's
  modules to exist.**
  The same test also asserted `sys.platform == "win32"` where the figure
  is None, which names the platform we expect it on rather than the
  condition it depends on; it requires `import resource` to fail
  instead, so a Linux build that silently lost `resource` cannot pass.
  **What it cannot see is a peak shorter than the interval**, so the
  sample count is reported per row -- a row with one sample has been
  glanced at rather than measured, and nothing else would distinguish it
  from a row with four hundred.
  **And a mutation survived these tests twice before the design was
  right.** `PeakRss` reads once on entry so that a block shorter than one
  interval still yields a figure, and deleting that read went on passing,
  because the sampling thread's first action was also a read and it
  happened to be scheduled in time. The thread waits *before* its first
  read now, which makes the entry read the only one such a block gets and
  turns a race into a test. The test that pins it is the one where memory
  is high at the start and lower at the end -- the probe's own case,
  since it allocates the batch's input tensor before the sampler starts.
  Two consequences for the recipes. `val_batch_size` is **16** on
  mini-librispeech, which validates 1,089 utterances and was doing so
  one at a time -- more steps than its 894 training steps -- worth 3.0x
  of a three-minute lane; that is only safe because `_valid_epoch`
  weights by utterance count now, so the number is invariant to the
  batching. And the training batch is left where it is, deliberately,
  with the measurement recorded here so the idea is not had twice.
  **What this does not reach is the 3.5x runner spread.** These are
  ratios on one machine; the absolute minutes are not a promise, and the
  same processor model has given 20.1 and 70.4 minutes an epoch. The
  measurement to prefer over all of this remains the GPU lane, where
  Kaggle's two T4s did 4.8 minutes an epoch against 20 to 36 on four CPU
  cores, verified equivalent to 0.0008 of final validation loss.
  **And the probe was measuring the wrong encoder, so the figures
  above describe a model this recipe no longer trains.**
  `egs/mini_librispeech/asr/run.sh` declares `model=conformer` and
  passes it as a Hydra override, while `conf/config.yaml`'s `defaults:`
  still names `rnnp` -- and `read_model_conf` took Hydra's. So the probe
  built a **BLSTM** and reported it as "the recipe's own encoder", which
  is the one thing its own docstring promised it could not do: "a probe
  measuring a shape the recipe does not train would be worse than no
  probe", defeated by reading the wrong authority rather than by
  hardcoding anything. Measured after the fix on one machine at the same
  1,185 frames, batch 2: the conformer's whole step is **325.8ms**
  against the `rnnp`'s **2,825.6ms**, which is **8.7x**.
  **The test that should have caught it re-derived Hydra's default and
  checked the probe agreed with it**, so it confirmed the probe was
  consistent with the wrong authority -- *reading a value out of a
  script is not evidence that the script uses it*, this file's own
  most-repeated lesson, arriving in the test written to prevent exactly
  this. The replacement compares the two authorities against each other,
  and two mutations fail it.
  **What that does to the arithmetic is large and not yet remeasured.**
  Every CPU epoch cost in this file -- 20.1 to 76 minutes, the 3.8x
  runner spread, "a CI runner can no longer train this recipe", the
  conclusion that 60 epochs is 20 to 76 hours -- is an `rnnp` reading.
  At 8.7x the conformer's epoch would be 2.3 to 8.7 minutes on those
  same runners, so sixty epochs is 2.3 to 8.7 hours against a
  330-minute ceiling: it might fit at the fast end and not at the slow
  one. **That is arithmetic from one laptop's ratio and not a reading**,
  and `train-probe.yml` now measures the right encoder, so the thing to
  do is dispatch it rather than believe this paragraph.
  **And fixing it broke tier 1 on five jobs, by the check this file
  prescribes and I did not run.** The coupling tests load the probe to
  ask it which model it builds, and `encoder_probe.py` imported torch at
  module scope -- so three tests that need nothing but `yaml` and a
  regular expression pulled in a 200MB wheel tier 1 does not install.
  That is `decoder_probe.py`'s entry word for word, one probe along:
  "`--compare` is arithmetic over two JSON files and has no business
  needing torch, so the heavy imports are behind a function". The import
  is behind a function here now, and the three config tests run in tier
  1 where they belong -- verified by running the suite with torch, k2,
  kaldiio and numba made unimportable, which reports 1,908 passed and 57
  skipped and is the **only** local check of what tier 1 does. Running
  `pytest -m "not torch and not k2 ..."` in a developer venv passes
  either way, which is exactly what this file says that check cannot
  tell you, and it is the second time in two days the warning was read
  and not applied.

  **The feature width's name is the model's to choose**, which is the
  second half of the fix: `rnnp` calls it `idim` and the conformer
  `n_mels`, so setting `idim` unconditionally hands the conformer an
  argument it does not take -- the same aliasing that made the
  input-width guard become `resolve_input_width` after
  `TransformerModel` carried an unchecked literal 80 under the second
  name.

  **And that whole measurement is a CPU measurement, which is worth
  stating because the conclusion drawn from it does not transfer.**
  "The encoder is nearly all of it, so anything that does not touch the
  encoder cannot move a training run" was measured where a forward and
  backward cost **1,416 ms**; on one T4 the same recipe's whole step
  costs about **134 ms** -- 894 batches in the ~2.0 minutes an epoch the
  conformer takes -- so everything the probe called rounding error is
  two orders of magnitude bigger *relative to the step* there. The same
  applies to "raising the training batch is measured harmful", which was
  a 16GiB runner running out of memory for stored activations, not a
  statement about a 16GB accelerator. **A per-step cost measured on the
  CPU says nothing about the lane that now does the training.**

- **Three things the training step was paying for and reading nobody,
  all exact, and the arithmetic of the first is the largest.**
  **DDP was reducing the gradient on every micro-batch of an
  accumulation group.** The reducer runs over the gradient buffers as
  the backward produces them and those buffers hold the running
  accumulation, so with `accum_grad_steps: 4` every parameter crossed
  the interconnect four times an update and three of those results were
  overwritten unread. `torch.nn.parallel.DistributedDataParallel.no_sync`
  is torch's own documented form of the fix and the gradients it leaves
  are the ones syncing every time leaves.
  **The exactness cannot be shown on one rank, and the test says so
  rather than implying otherwise.** A single-process group reduces with
  one participant, which is the identity, so `no_sync` cannot change a
  gradient in any tier this project has -- the claim rests on DDP's
  contract, and what the tests pin is the regression (the shipped path
  leaves bit-identically what the old path left) and **when** the sync
  is held, counted: entered for micro-batches 0, 1 and 2 of a group of
  four and not for the third, and never at `accum_grad_steps: 1`. Two
  mutations fail it. Writing "verified" here for a two-rank property
  checked on one rank would be the invented-reassurance shape this file
  has caught three times.
  **The denominator graph was rebuilt once a batch from a topology that
  never changes.** Measured on `ctc` over mini-librispeech's 364 phones,
  which is 366 states and **133,590 arcs**: `k2.arc_sort` 1.78ms and
  `k2.create_fsa_vec` of three copies 2.85ms, so **4.3ms a batch at
  batch three** -- 3.9 seconds an epoch, about four minutes over the
  recipe's sixty, and 53,640 identical rebuilds over a run. It is cached
  per `(batch_size, device)`, and reuse is exact rather than close: the
  scores carry no gradient, which the function has always asserted, and
  `k2.intersect_dense` reads the graph without writing to it -- the
  gradient flows into the dense FSA vector the log probabilities make.
  Asserted **bit for bit** on real batches, loss and gradient, against a
  `GraphLoss` whose cache is disabled, rather than at a tolerance that
  would hide exactly the difference that shows up as a worse model three
  hours later.
  **The cache is capped at eight**, because a batch size is data rather
  than a constant: the duration samplers group similar lengths so this
  corpus takes a handful of sizes, and a corpus with wider variation
  would otherwise accumulate one FsaVec per size it ever met at some 2MB
  a copy -- a leak with a cache's name on it. Past the cap the graph is
  built as before, so the only thing lost is the saving.
  **And a one-rank collective is the identity, so it is not performed.**
  All three of `_train_batch`, `_valid_batch` and `_test_batch` wrote
  `dist.all_reduce` then `.item()` to average one number over the world;
  on a single rank that is a collective and the device synchronisation
  it implies, per batch, for a sum over one process. The guard is one
  method now rather than three copies, which is how two of three come to
  differ.
  **What is deliberately not done is defer the multi-rank reduction.**
  It would be a real saving and it would change the arithmetic of the
  loss an epoch reports -- and a validation loss is the ledger's own
  `training` curve, recorded to six decimals and the signal `best.pt` is
  chosen by. A speed change that moves it is a re-anchoring and not an
  optimisation, which is the same line `--lm` and SpecAugment were taken
  on.
  **All three were measured on the hardware and bought nothing.**
  Three epochs of the conformer on two T4s, pinned either side of the
  change -- `4201588` against `587bdf2`, same settings, both GPUs:

  | | epoch 1 to 2 | epoch 2 to 3 |
  | --- | --- | --- |
  | before | 81s | 79s |
  | after | 84s | 82s |
  | a third run, **same commit as after** | 82s | 80s |

  So the spread between runs is about 5% and the change is inside it,
  in the wrong direction. **The denominator cache alone should have been
  2.4% of a step by its own measurement and is invisible**, which means
  the step is dominated by something none of the three touched. The
  changes are free, exact and leave the code smaller; they are not a
  speedup, and the entry above that called the first of them "the
  largest" was arithmetic written before a measurement.
  **The third run is a control and it is what makes the losses
  readable.** `after` and `before` differ in their epoch-1 train loss by
  about 1e-5, which looked like `no_sync` changing a reduction order --
  reduce-then-accumulate against accumulate-then-reduce, mathematically
  equal and not bit-equal in float32. The same-commit control differs
  from `after` by the same magnitude, so **GPU training is not
  bit-reproducible run to run** and the residual is not attributable to
  the change. That also narrows a claim this file makes: "training is
  bit-reproducible across runners" was measured on the **CPU**, where
  the losses agreed to six decimals; on two T4s two runs of one commit
  do not. The decode's reproducibility is unaffected -- that is a fixed
  checkpoint on a CPU.
  **And the honest statement of the `no_sync` claim is narrower than
  the PR's.** The tests assert bit-identical gradients on **one rank**,
  where DDP's reduction is the identity and `no_sync` cannot change
  anything; across ranks it is mathematically equivalent rather than
  bit-identical, and this project has no tier with two accelerators to
  check it on. "Exact" was the wrong word for the multi-rank case.
  **`tools/profile/train_step_probe.py` is the instrument that argument
  needed**, and it exists because two predictions from the CPU profile
  were wrong on the same day. It instruments the **shipped**
  `Trainer._train_batch` by wrapping the methods a step calls --
  `_compute_loss`, the encoder's forward, `get_num_graph`,
  `get_den_graph`, `get_dense_fsa`, `compute`, the optimiser's step,
  `clip_grad_norm_`, `_mean_over_ranks`, and `Tensor.backward`, which
  has no seam on the trainer at all -- and prints the phases beside the
  step with the **unaccounted residual stated**. A phase table that does
  not add up to the step is a probe lying about the step, which is what
  the first version did: it listed `backward` and `optimiser` as phases
  and wrapped neither, and reported 74% unaccounted on its first run.
  It now accounts for 99.8%. `forward` contains the five phases nested
  under it, so only the top-level ones are summed -- adding a nested
  phase would make the residual negative, which is a subtler way of
  lying about a step than leaving one out.
  The conformer's step on one laptop CPU at 1,185 frames and batch 2:
  **325.8ms total, 174.7 forward of which 173.6 is the encoder, 147.9
  backward, 2.4 optimiser, and 1.1ms for the whole graph and loss
  path** -- `num_graph` 0.345, `dense_fsa` 0.125, `intersect` 0.584. So
  on the CPU the loss really is rounding error, and the thing to notice
  is the comparison with the accelerator: a T4 runs this step in about
  181ms, which is **1.8x a laptop CPU** on a workload a T4 should win by
  an order of magnitude. At 2.5 utterances a batch the GPU is latency
  bound rather than compute bound, which is the first direct evidence
  that `max_sum_dur` rather than any arithmetic in the step is what
  binds the training lane.

  **And the sweep settled where a GPU step really goes, which is not
  where this file said.** `tools/profile/train_step_probe.py` on a Tesla
  T4, the conformer at 1,185 frames, twenty timed steps a size:

  | batch | step | per utterance | speedup | peak |
  | --- | --- | --- | --- | --- |
  | **2**, the recipe's own | 106.6 ms | **53.3 ms** | 1.00x | 491 MiB |
  | 4 | 156.9 | 39.2 | 1.36x | 795 |
  | 8 | 265.4 | 33.2 | **1.61x** | 1,404 |
  | 16 | 482.1 | 30.1 | 1.77x | 2,606 |
  | 32 | 920.4 | 28.8 | 1.85x | 5,004 |

  **Raising the batch is worth about 1.6x at eight and flattens**, not
  the 3 to 4x predicted here before it was measured -- and **nothing ran
  out of memory**, batch 32 peaking at 5,004MiB of 15,360, which
  confirms that "raising the training batch is measured harmful" was
  about a 16GiB CI runner's stored activations and nothing about an
  accelerator.
  **The phase table is the finding.** At the recipe's own batch the step
  divides as `num_graph` **29.2ms**, `intersect` **21.5ms**, backward
  40.1ms, **encoder forward 12.1ms**, and 1.4ms for the optimiser, the
  clip and the reduction together. So the encoder is **11%** of a GPU
  step and the graph work is about half -- where this file says "the
  graph loss, the data loader and the optimiser are rounding error, and
  anything that does not touch the encoder cannot move a training run".
  That sentence is true of the CPU it was measured on and false of the
  device that now trains.
  **Mixed precision is measured now, and it is worth nothing at this
  recipe's batch and 1.6x at a larger one.** Each batch size run twice
  on one T4, master with the numerator cache in:

  | batch | fp32 step | fp16 step | **step** | encoder fwd | backward |
  | --- | --- | --- | --- | --- | --- |
  | **2**, the recipe's own | 78.7ms | 73.3ms | **1.07x** | **0.90x** | 1.14x |
  | 8 | 244.2 | 156.8 | **1.56x** | 1.77x | 1.72x |
  | 32 | 890.4 | 551.9 | **1.61x** | 1.85x | 1.82x |

  **At batch 2 the encoder's forward gets *slower*** -- 12.4ms to 13.8,
  0.90x -- because the casts cost more than Turing's tensor cores
  return on a tensor that small, and the whole step moves 7%. At batch 8
  the same encoder is 1.77x quicker. So AMP is not a share of the step
  that can be quoted at all: it is a function of how much arithmetic the
  GPU has to do.
  **And that makes AMP and a larger batch complements, where the cache
  and a larger batch were substitutes.** The cache removes a fixed cost
  that a bigger batch would have amortised anyway, so the two do not
  stack; AMP needs the device busy before faster arithmetic helps, so it
  only pays once the batch has made it busy. Per utterance against the
  53.3ms this recipe ships: batch 8 with fp16 and the cache is **19.6ms,
  2.72x**, and batch 32 with fp16 **17.2ms, 3.10x**. That is the honest
  ceiling for this lane, and it is reached by two changes that must be
  made **together** -- either alone is worth about 1.6x and the pair is
  worth 3.
  **The estimate this replaced was wrong about where rather than about
  the mechanism.** It put AMP's reach at 47% of the step at batch 2 and
  65% at 32, from the encoder's forward plus a presumed 2x backward --
  and the backward figures above are 1.72x and 1.82x, so the mechanism
  was right and the *conclusion* for batch 2 was wrong by a factor of
  eight, because nothing in the estimate knew that a small tensor's
  casts cost more than its tensor cores save. **Three estimates in two
  days, each off by more than a factor of two, every one corrected by a
  measurement that took ten minutes of GPU time.**
  **One column of that sweep is invalid and the probe has been fixed.**
  `torch.cuda.max_memory_allocated` is a high-water mark for the process
  and never falls, and the probe did not reset it between
  configurations -- so six rows reported 491/491/1402/1402/5003/5003
  MiB, each fp16 row exactly equal to the fp32 row before it. That reads
  as "mixed precision changed nothing" and is in fact the previous row's
  number. `reset_peak_memory_stats` now runs before each configuration's
  timed steps; **the memory column of the 14 December AMP sweep should
  be ignored**, and whether fp16 lets a larger batch fit is unmeasured.

  **The paragraph that used to sit here priced AMP at 6% of a step and
  was wrong, in the same shape as everything else this file records
  about partial measurements.** It reasoned from the encoder's
  **forward** alone -- 12.3ms of 79.5 -- and ignored the encoder's
  **backward**, which mixed precision accelerates equally. The backward
  is **51% of the step at batch 2 and 55% at batch 32**, and the phase
  table does **not** split it between the encoder and k2's
  intersection, so the share AMP reaches cannot be read off it at any
  batch size. If the encoder's backward is the usual twice its forward,
  the reach is 47% of the step at batch 2 rising to 65% at 32 -- an
  estimate, and the third estimate in two days to be off by more than a
  factor of two, which is the argument for measuring rather than for a
  better estimate.
  So `train_step_probe.py` takes `--amp off|on|both` and the Kaggle
  kernel `PROBE_AMP`, and `both` runs each batch size twice and divides.
  **Until that dispatch lands, AMP's value is unmeasured and no figure
  for it in this file should be trusted**, this paragraph's included.

- **The numerator graph is compiled once per transcript now, and it was
  once per epoch.** `compile_training_graph` is the 29.2ms above, nearly
  batch-independent -- 29.2 to 37.4ms from batch 2 to 32 -- so some 28ms
  of it is fixed: seven k2 operations launching on a graph of a few
  hundred arcs. A transcript's numerator never changes, and
  mini-librispeech's 1,519 of them were each compiled on all sixty
  epochs.
  **The assembly is exact, and that was checked before anything was
  built.** A batch compiled in one call and the same utterances compiled
  singly and joined with `k2.create_fsa_vec` agree **arc for arc and on
  `aux_labels`** -- composition acts per element of an FsaVec, so
  nothing about a batch is shared between its members. The gate is
  equality rather than a tolerance, because a numerator decides what the
  loss *is*: a graph differing by one arc would train a slightly
  different model and nothing would say so.
  Three properties are pinned and each fails a mutation. The key carries
  the **device**, since handing a CUDA step a CPU graph fails inside k2
  rather than anywhere informative. A batch's misses are built in **one**
  batched call and **deduplicated**, because a batch can hold one
  transcript twice and building it twice costs exactly what the cache
  saves. And the pieces are assembled in **the batch's order**, not the
  cache's -- a mutation sorting them passes five tests and silently pairs
  every utterance with another's graph.
  **Capped at 8,192 per device**, for the reason the denominator cache
  is: a transcript count is data. This corpus has 1,519, or 4,557
  perturbed, which the cap covers whole; librispeech-960 has some
  280,000, and an unbounded dictionary of graphs on an accelerator is a
  leak with a cache's name on it. Past the cap a transcript is rebuilt
  exactly as before, so a larger corpus degrades to the old behaviour
  for the excess rather than failing.
  **It is measured now, and it is worth 1.34x at the recipe's own batch
  and almost nothing at a large one.** The same probe, same T4 class,
  same 1,185 frames, master before and after the cache:

  | batch | step before | after | gain | `num_graph` | per utterance |
  | --- | --- | --- | --- | --- | --- |
  | **2**, the recipe's own | 106.6ms | **79.5** | **1.34x** | 29.2 -> **0.68** | 39.7ms |
  | 4 | 156.9 | 132.6 | 1.18x | 29.6 -> 0.76 | 33.1 |
  | 8 | 265.4 | 245.9 | 1.08x | 30.4 -> 0.88 | 30.7 |
  | 16 | 482.1 | 461.2 | 1.05x | 33.4 -> 0.94 | 28.8 |
  | 32 | 920.4 | 900.6 | 1.02x | 37.4 -> 1.09 | 28.1 |

  `compile_training_graph` fell **43x**, 29.2ms to 0.68, and the
  predicted "about 79ms" at batch 2 came out at 79.5 -- which is the
  one prediction in this stretch of work that held.
  **The finding is that the cache and a larger batch are substitutes
  rather than complements**, and nothing in this file said so before it
  was measured. They attack one cost from two directions: a fixed 28ms
  is either removed or spread, and doing both does not remove it twice.
  Per utterance against the shipped configuration, the batch alone at 32
  is **1.85x**, the batch and the cache together **1.89x** -- so once
  the batch is raised the cache contributes about 2%, and at the
  recipe's own batch it is the whole of what is available.
  It is kept because it is exact, costs nothing, and helps most exactly
  where the recipe is today and where a memory-constrained run would
  stay. But **the two training changes of 13 December do not
  compound**, and reading the 1.34x and the 1.85x as 2.5x would be the
  arithmetic this file keeps warning about -- a ratio is not a
  measurement of what changed until something is held still, and here
  the thing held still is the fixed cost both levers aim at.
  **So the honest ceiling for the training lane is about 1.9x**, of
  which the batch is nearly all, and that is the figure to plan
  against rather than the 3 to 4x this file reached for before any of it
  was measured.
  **That ceiling was itself too low, and the end-to-end run is 3.3x.**
  60 epochs at `max_sum_dur=120`, `accum_grad_steps=1` and `amp=true`
  took **1,474 seconds, 24.6 an epoch**, against about 81 for the
  shipped configuration at the same two ranks. The per-*utterance*
  prediction held -- 20.6ms measured against 19.6 predicted -- and the
  epoch beat it because the optimiser updates fall fourfold as well,
  which a per-utterance figure does not see. The pairing is deliberate:
  `max_sum_dur=120` with `accum_grad_steps=1` gives the **same effective
  batch** as the anchor's 2.5 at four accumulation steps, about ten
  utterances an update, so the model is comparable rather than merely
  cheaper.

- **An epoch's 40% gap is not the dataloader, and the prediction that it
  was is the fourth of this stretch to be wrong.** The new timing line
  on the fast run reads `15.6s computing, 0.3s waiting on data, 5.7s
  validating, over 85 batches` -- so the wait is **1%**, and
  `num_workers: 4` with `pin_memory` was already doing its job. What the
  gap is instead: **validation is now 23% of an epoch**, because the
  training half got 3.3x faster and the validation pass did not. That is
  the next lever if one is wanted -- validating every second epoch saves
  about 12% -- and it trades model-selection granularity, so it is a
  decision rather than a free win.

- **And the fast configuration is 0.21 points worse, so the ledger was
  not re-anchored.** Decoded from the published
  `mini-librispeech-fast-conformer-ep56` under the recipe's own
  defaults, which now rescore:

  | | anchor | fast |
  | --- | --- | --- |
  | WER | **28.56%** | **28.77%** |
  | errors | 5,752 | 5,793 |
  | sub / del / ins | 4,025 / 1,390 / 337 | 4,039 / 1,409 / 345 |
  | best valid loss | 2.340747 | **2.268073** |
  | epoch | ~81s | **24.6s** |

  41 word errors of 20,138, spread across all three columns rather than
  concentrated in one, so it is a slightly worse model and not a
  failure mode. The run succeeded and 28.77% is well inside the 31.5
  gate -- but an anchor moved *upward* to admit a run is the gate being
  raised to make a run pass, which this file calls the way a ledger
  stops meaning anything. **So the defaults stand and the 3.3x is not
  taken.**
  **That decision was reversed, and this paragraph had been left saying
  otherwise.** The ledger anchors at **28.77%** on exactly this
  configuration now -- `conf/trainer/default.yaml` declares
  `accum_grad_steps: 1` and `amp: true`, `data.max_sum_dur` is 120, and
  `measured.note` reads "re-anchored to the configuration the recipe now
  trains" -- so the 3.3x *was* taken, on the author's decision, and the
  60-epoch reading of 28.56% is the superseded one. The reasoning above
  stands as the argument against moving an anchor upward; what it no
  longer describes is the recipe. It is kept and corrected rather than
  deleted because **a reader meets the stale sentence first and has no
  reason to doubt it** -- this file's own rule about the nightly's
  duplicated `continue-on-error` comment.
  `test_the_anchor_was_measured_at_the_recipes_own_grammar` could not
  catch it: it couples the anchor to the recipe's grammar and training
  settings, which agree, and nothing couples a paragraph of prose to
  either.
  It cost something concrete. Run 50394520910 was dispatched on the
  strength of this sentence, to rescore "the better checkpoint" -- and
  the better checkpoint by WER is the superseded one, so the run
  measured the neural model against a configuration the recipe does not
  train. See the oracle entry above: the reading is sound and the frame
  it was dispatched in was wrong.
  **This is the validation-loss trap for the fifth time and the first
  from something that is not a regulariser.** The fast model's loss is
  **0.073 nats better** and its WER 0.21 points worse. SpecAugment, the
  third time mask, the eight topologies and speed perturbation were all
  regularisers or objectives, where a loss moving against a WER has at
  least a story; a batch size and a precision have no business touching
  that relationship at all, and they do.
  **What the 0.21 points is remains unknown, and the reading cannot
  settle it.** mini-librispeech's **training** spread has never been
  measured -- the 0.01-point spread on record is a *decode* spread of
  one fixed checkpoint -- and 41 errors is well inside what a second run
  of the same configuration might differ by. So this does not establish
  that the fast configuration is worse; it fails to establish that it is
  as good, which is weaker. Repeating it is now cheap, 25 minutes rather
  than 121, and would give this corpus the training spread it has wanted
  since the first ledger entry.

  **`persistent_workers` was considered and refused**, which is worth
  recording because it is the obvious next line in the dataloader and it
  is not free here. The workers would keep their own glibc heaps across
  epochs and `fit`'s per-epoch `malloc_trim` runs in the main process
  only -- so it reintroduces, in four child processes, precisely the
  arena growth that SIGKILLed three mini-librispeech runs. Worth having
  only together with a trim in a worker, which is a different change.

- **Mixed precision exists now, and this file had stated its rule for
  months before the machinery was written.** "Do not put the k2 graph
  loss inside `torch.autocast`. FST intersection and score accumulation
  are numerically delicate; autocast the encoder forward and compute the
  loss in fp32" described a lane nothing could enter: there was no
  `autocast` and no `GradScaler` anywhere in the package. That is "a
  replacement nothing calls is not a replacement" with the replacement
  missing too, and it is the second thing found this way in two days
  after `warmup_steps` was unreachable from every recipe.
  **It is off in all five trainer configs**, and declared at zero effect
  for the reason the warmup is: Hydra's struct mode refuses
  `trainer.amp=true` for a key the config does not hold, so a setting
  absent from the configs cannot be switched on however well it is
  implemented. Five and not seven, `egs/librispeech/asr{2,3}/conf` being
  symlinks to asr1's. Off because every figure in both ledgers was
  measured without it: measure, re-anchor, then change the default.
  Four decisions in it are not defaults.
  **The fp32 boundary is an explicit `.float()` rather than a hope about
  autocast's own fp32 list**, because whether an encoder's last
  operation upcasts depends on the encoder -- a `log_softmax` does and a
  bare linear does not -- so relying on it would make the boundary a
  property of the model rather than of one line. Tested by a model that
  returns fp16 on any device, which is how a CUDA-only feature's
  boundary gets checked on a CPU tier at all.
  **`_predict_batch` is deliberately not autocast.** It writes the
  posteriors the decoder reads, so fp16 there would move every WER in
  both ledgers -- and this project has already paid once for a
  prediction path that silently differed from what was intended, when
  `F.dropout` left dropout on at decode time for 0.96 points. Inference
  precision is its own decision at `run/predict.py`. Pinned in both
  directions: that `_predict_batch` does not autocast and that
  `_compute_loss` does, because a test that only forbids something
  passes once the thing it guards has been deleted.
  **The gradient is unscaled before it is clipped**, which is the one
  ordering here that fails silently: a clip applied to a scaled gradient
  compares against a threshold thousands of times the configured one and
  simply never fires. On this recipe `grad_max_norm` is what makes its
  learning rate usable at all -- unclipped at 1e-3 the model collapsed to
  near-all-blank at 94.83% WER -- so a `grad_max_norm` that stopped
  binding would read as a tuning failure. `unscale_` is therefore called
  **only** when there is a clip, since `scaler.step` unscales for itself
  and a second one raises.
  **fp16 and not bfloat16**, because the free GPU this project measures
  on is a T4: Turing has fp16 tensor cores and no native bfloat16, so
  bf16 there is emulated and slower than the fp32 it would replace. That
  makes `GradScaler` necessary rather than optional. And **CUDA only**:
  `Trainer` raises on another device rather than running bfloat16 on the
  CPU, which is slower than fp32, or silently doing nothing on MPS --
  the explicitly-requested-device rule applied to precision.
  **The speed is unmeasured and unmeasurable in CI**, no tier having a
  CUDA device, so what is gated is the wiring: the fp32 boundary, the
  unscale-then-clip order, one scale update per accumulation group rather
  than per micro-batch, and the refusal off CUDA. Four mutations fail it.
  What it is worth on a T4 wants a dispatch, and should be read together
  with the batch sweep -- a step that is latency bound has little for
  faster arithmetic to win, so the two measurements are not independent.

- **An epoch says where its time went now, because the arithmetic did
  not close.** `train_step_probe.py` puts a training step at 106.6ms on
  a T4 at this recipe's batch, and 448 of those is **48 seconds against
  epochs measured at 81** -- so about 40% of an epoch was outside the
  thing every optimisation of this lane has aimed at, and nothing
  measured it. `_train_epoch` keeps two counters, the time the loop sits
  on the dataloader and the time inside `_train_batch`, `fit` times the
  validation pass, and a second line an epoch reports all three with the
  milliseconds a step and the share spent waiting.
  **Beside the loss line and not in it.** `tools/kaggle/train.py` selects
  on "valid loss" and the ledger's `training` curve is read out of that
  line, so widening it would be a change to a format two things depend
  on; a second line costs nothing. Pinned in both directions -- the
  timing line must carry the three figures, and the loss line must not.
  **And the test that counted lines is now a test that names them.** It
  asserted exactly one line an epoch, which was the whole contract until
  there were two, and a count is the loosest way to say "the log is
  readable and the loss line is parseable". It counts losses as losses
  and timings as timings and fails on anything else beginning `Epoch `,
  which is stronger than what it replaced: a third kind of line added
  without a decision is what the `tqdm` entry above exists to prevent.
  **And it broke tier 1b on Windows, by the clock.** `time.monotonic` has
  about **15.6ms of granularity** there, and these intervals are shorter
  than that -- so `computing` measured **exactly 0.0** on
  `windows-latest` against a toy model whose step is under a
  millisecond, and positive on every other platform. `perf_counter` is
  the highest-resolution clock available everywhere and is what
  `train_step_probe.py` already used; the trainer did not. It is pinned
  as a rule about the module rather than about one call, since the next
  timer added here would have the same defect and the same
  single-platform symptom, and the detector is paired with a sample it
  must flag so a scan matching nothing cannot make it vacuous. **That is
  the sixth Windows-only tier failure in this file's collection**, after
  `as_posix()`, the executable bit, the `bash` probe, `resource` and a
  path compared by its slashes -- and the first about a clock.
  **One of these tests could not fail at first**, in the shape this file
  collects: it asserted `waiting >= 0`, which a counter that is never
  advanced satisfies. The fixture's dataset is in memory, so the real
  wait is microseconds and indistinguishable from zero. The replacement
  wraps the loader to stall 50ms a batch and requires the wait to exceed
  the compute -- three orders of magnitude on a four-dimensional toy
  model, so a discrimination rather than a race. **A test of a timer has
  to make the thing it times take time.**

- **Progress bars are off when stderr is not a terminal, and every epoch
  logs a line.** `tqdm` writes a fresh line per update off-terminal, so a
  nightly run produced thousands of near-identical lines with no epoch
  boundaries, and a healthy run was indistinguishable from a hung one — the
  author checked on a run and reported it stuck when it was at epoch 68 of 79
  and converging. Every `tqdm` call passes `disable=None`, which is its
  documented "off unless interactive", and `fit` logs one line per epoch with
  both losses and the step. `tests/core/test_training_logs.py` pins both,
  because neither fails anything when lost.
- **`opt.nickname` is optional now.** `run/train.py`'s `get_opt` attaches it
  via `setattr`, and `Trainer` used to require it, so a `Trainer` built
  anywhere else — a test, a script, a notebook — crashed inside `wandb`
  logging rather than anywhere informative. It falls back to the optimiser's
  class name.
- **Give training and validation separate samplers in a test.** `fit` runs a
  validation sanity check before the first epoch, so a shared sampler is
  already iterated by the time training starts — which hides whether the
  trainer learns the batch count for itself. That masked a real bug until the
  two were separated.
- **The denominator graph is off for `ctc` and on for every other
  topology, and that is arithmetic rather than a tuning choice.**
  `egs/mini_librispeech/asr/run.sh` stage 5 passes
  `loss.kwargs.use_den=false` for `ctc` alone, overriding the
  `use_den: true` every recipe's `conf/loss/graph.yaml` has carried
  since #30 -- with no comment, and with `use_den` appearing nowhere in
  this file, so it read as an inconsistency to tidy away.
  **A free topology's denominator is identically zero.** The CTC
  topology accepts every token sequence, so the sum over its paths is
  the whole probability mass a per-frame softmax already normalises to
  one, and the log of that is nought. Measured on a four-token fixture
  at 30 frames: `ctc` **-2.2e-07**, which is float noise, against
  `2state` 26.34, `mmictc` 10.52 and `3state-skip` 41.93. So for `ctc`
  the subtraction is `num - 0`, and computing it would not be cheap
  waste either -- the denominator graph over this corpus's 364 phones is
  **133,590 arcs**, intersected against the dense scores every batch.
  **What the denominator is for here, in the author's words, and it is
  not what this entry first said.** It is a **normalisation** term: it
  makes the probability of all the paths a topology *allows* sum to one.
  Under CTC every path is allowed, so a per-frame softmax has already
  normalised the total and the term is nought; under every other
  topology the permitted paths are a strict subset, their mass is less
  than one, and without dividing by it the objective is not a
  likelihood. That normalisation is **known to be necessary for
  convergence** -- without it training may not converge at all.
  So the measurement above is the author's explanation seen from the
  other side rather than a separate finding: `ctc` reads -2.2e-07
  *because* its topology constrains nothing, and 26.34, 10.52 and 41.93
  are the masses the other three topologies exclude.
  **This entry first called it a discriminative term and framed the gap
  to Kaldi's LF-MMI as a missing denominator. That was wrong.** A
  normaliser and a sequence-discriminative criterion are different
  things that happen to share the shape `num - den`, and reading one for
  the other had the project's own loss doing something it is not. The
  mechanical half of what was written -- that an informative denominator
  must *constrain*, and that Kaldi's is a 4-gram phone language model --
  is true and is why a phone-LM denominator is a plausible way to put
  *more* in the term than normalisation needs. Whether that is worth
  doing is open and has no concrete design behind it yet.
  **Two things do follow from the measurement.** The topology zoo's
  eight readings **are** like for like on the objective, which looked
  doubtful the moment the override was found: `num - den` is `num` for
  `ctc` to float32, so nothing in that table is confounded. And the
  obvious experiment is now cheap enough to be worth running -- **train
  a constrained topology with the normalisation off and see whether it
  converges at all**, which is the claim the flag rests on and which
  nothing in this repository has tested.
  **The flag is pinned now**, in
  `tests/recipes/test_denominator_is_where_it_matters.py`, together with
  the arithmetic it rests on -- that `ctc` scores nought *and* that a
  constrained topology does not, because if both were nought the flag
  would be vacuous everywhere and the first assertion would prove
  nothing. Deleting the override fails two tests.
  **This is also what an hour of GPU time looks like when it is not
  spent.** The experiment proposed was to train `ctc` with the
  denominator on and compare; a thirty-second local measurement shows it
  would have measured a difference of 1e-7. *Check what an experiment
  would measure before dispatching it* is the cheaper half of this
  file's standing rule about measuring before theorising.

- **Keep `use_double_scores=True`** in `k2` `get_tot_scores`. With `False`,
  NaNs have occurred, particularly in the denominator computation.
- **k2 and torch define the CTC gradient differently with respect to log
  probabilities.** k2 returns the true `d(loss)/d(log_probs)`, which is
  `-gamma` and sums to `-1` per frame. `torch.nn.functional.ctc_loss` returns
  `(p - gamma)`, the gradient with respect to the pre-softmax logits, which
  sums to `0`. Both are invariant under the log_softmax Jacobian, so they
  agree exactly once the log_softmax is in the graph -- which it always is in
  training. Compare the two at the logits, never at the log probabilities, or
  a correct implementation will look broken.
- Do not put the k2 graph loss inside `torch.autocast`. FST intersection and
  score accumulation are numerically delicate; autocast the encoder forward
  and compute the loss in fp32.
- `Trainer` requires an initialised process group, since it reads the rank and
  world size in `__init__` and all-reduces losses. It can be constructed on
  CPU: the tests run it against a real one-rank gloo group backed by a
  `FileStore`, provided by the `process_group` fixture in
  `tests/core/conftest.py`.
- `Trainer` places the model on its own `device`; callers need not, though
  the entry points still do. A `Trainer` whose `device` disagreed with where
  its model lived used to raise a device mismatch from inside the first
  linear layer, far from the cause.
- The **global** rank decides which process writes checkpoints and logs; the
  **device index** is `LOCAL_RANK`, the rank within the node. They coincide on
  one node and diverge across several, so never select a device by global
  rank.
- **The decoding graph's token table is read, never recomputed — and
  getting that wrong is what the first real k2 decoding run failed on.**
  `prepare_topo.sh` writes `k2/tokens.txt` with **neither `<eps>` nor the
  disambiguation symbols**, and `Lang` takes the network's output size and
  indices from it. Deriving the table instead with `build_tokens`' defaults
  gave ten labels for yesno's CTC topology where the network emits seven,
  **every one shifted by one**: the decoder read `<blk>` as `<eps>` and `Y`
  as `<UNK>`. k2 then failed inside `intersect_dense_pruned` with
  `num_states_final_t <= 1 (2 vs. 1)`, which says nothing about labels.
  The k2 variant's *output* side is `k2/phones.txt`, phones without the
  disambiguation symbols, which is right because `compose_lg` strips them
  from LG before the topology is composed on.
  **The two token tables are not interchangeable, and the ids differ by
  one.** `prepare_topo.sh` writes `tokens.txt` *with* `<eps>` for Kaldi's
  `T.fst` and `k2/tokens.txt` with neither `<eps>` nor the disambiguation
  symbols for ours. Measured on mini-librispeech: `<blk>` is **1** in
  Kaldi's table and **0** in ours, `SIL` 2 and 1, and so on all the way
  down. So **any comparison of `TLG` must resolve token names through each
  side's own table** -- comparing raw ids would line `<blk>` up against
  `SIL` and measure nothing while looking fine. This is the same shift
  described above, approached from the other direction, and all three
  tables are now in the capture so a comparison need not rebuild them.
  **The test could not have caught it**: it generated its own log
  probabilities from the same derived table, so the graph and the acoustics
  were wrong together and agreed. A test that derives its inputs from the
  code under test proves only that the code is self-consistent. The fixture
  now builds a language directory the way `prepare_topo.sh` does and reads
  the table off disc, and one test asserts
  `graph.labels.max() == len(tokens) - 1`, which is the invariant that
  would have failed immediately.
- **`bin/align.py` crashed on every real corpus, and the reduction of
  `aux_labels` is why.** `best_path.aux_labels.numpy()` works while
  `aux_labels` is a plain tensor and raises `AttributeError` once it is a
  `RaggedTensor`, which took out stages 8 and 9 of the first real
  mini-librispeech run, all eight jobs, both before and after decoding.
  yesno's four-word lexicon leaves it dense, so tier 3 — **the only tier
  that reaches `bin/align.py` at all** — stayed green through it.
  **`k2.remove_epsilon` is what makes it ragged, not `k2.compose`**, which
  was measured after assuming otherwise: composing two transducers returns
  a plain tensor, while removing an epsilon-input arc that carries a word
  has to put that word on a surviving arc. A test named for the
  composition had been standing in for this and asserted nothing of the
  kind.
  There are **two** reductions and they are not interchangeable.
  `words_from_best_path` flattens, which answers *which words were said*.
  An alignment reads `labels[i]` and `aux_labels[i]` together to decide
  which frames a word covers, so it needs exactly one entry per arc and a
  length matching `labels` — that is `aux_labels_per_arc`. Two words on
  one arc raises there rather than dropping one, because dropping one
  shifts every word after it and the result looks plausible.
  One asymmetry is left in deliberately: `remove_epsilon` empties the
  final arc's row instead of leaving `-1`, so the ragged path reports `0`
  where the dense path reports `-1`. Normalising would change the ark
  yesno already writes, so both conventions stand and **the CTM from the
  next real run is what should settle it**.
- Topology FSTs and `tokens.txt` must stay consistent — the topology
  determines the neural network's output vocabulary. Both now come from the
  same spec, and `TopologySpec.validate` rejects a spec whose arcs use a token
  its inventory does not list, so the two cannot drift apart silently.
- **`prepare_topo.sh` copies the spec into the language directory** as
  `k2/topo.yaml`, and `Lang.load_topo` expands *that*, not the bundled spec of
  the same name. A language directory therefore stays reproducible when the
  bundled specs change, and the training path needs no OpenFST. The symbol
  tables are read from the directory too, never recomputed: `k2/tokens.txt`
  fixes the network's output indices, and a checkpoint is only valid while
  those indices stay put. `k2/T.fst` is still compiled, but nothing in
  training reads it.
- **The topology FSA is not arc-sorted, and `get_den_graph` now sorts it.**
  Fixed, with the premise and the consequence both pinned: one test asserts
  the topology is *not* `ARC_SORTED` on its own, so the fix cannot become
  silently redundant, and one asserts the denominator scores are **exactly**
  unchanged by sorting, so the WER ledger cannot move. **CUDA is still
  unchecked** — there an unsorted graph is undefined rather than merely
  slow, and these tests run on the CPU. The original note follows.
- **The topology FSA is not arc-sorted, and `k2.intersect_dense` documents
  that its graphs must be.** `fstarcsort --sort_type=olabel` in
  `prepare_topo.sh` sorted by *output* label, which does not make a k2 FSA
  `ARC_SORTED` — measured False for all eight topologies, before and after
  the spec rewrite. `k2.compose` arc-sorts its first argument itself, so the
  numerator is fine; `GraphLoss.get_den_graph` passes the topology straight to
  `intersect_dense`, which is the violation. On CPU the denominator scores are
  identical either way (measured on all eight), so this has not been biting,
  but `k2.arc_sort` there would make the precondition hold and wants checking
  on CUDA.
- **A topology's golden file is its specification, not a cache.** The files in
  `tests/golden/topos/` were produced by the fifteen `get_token_fst_*.py`
  scripts that used to define the topologies, and the YAML specs were written
  to reproduce them byte for byte. That provenance is what makes them an
  independent check, and regenerating them from the specs gives it up. Add
  goldens for new topologies; think hard before regenerating existing ones.
- The `k2` variant of every topology must be **epsilon-free on the input
  side**, because its input alphabet is the network's output layer and a
  network cannot emit `<eps>`. This is checked at spec load time.
- **Pitch is gone, and the features are 80 dimensions.**
  `steps/make_fbank_pitch.sh` appended the three dimensions
  `process-kaldi-pitch-feats` produces, making every recipe's input 83
  wide. It was dropped deliberately: pitch is a GMM-era addition for
  **tonal** languages, where F0 carries lexical information, and these
  corpora are English and Hebrew; every modern end-to-end recipe uses
  plain filterbank or the waveform, and this project's own `wav2vec2`
  encoder never touches fbank at all. **This entry used to name the
  `whisper` encoder beside it and that half was wrong**: `WhisperModel`
  read a feature archive like any other model, which is precisely the gap
  its input-width exemption recorded. It has since been deleted, so the
  sentence is now true of the one encoder left in it.
  **The practical reason it had to go is that nothing can replace it.**
  `torchaudio.functional.compute_kaldi_pitch` was **removed in torchaudio
  2.1** -- checked against the installed 2.11.1, where it is absent and
  `detect_pitch_frequency` is a different algorithm producing a different
  thing. So a Python feature extractor would have had to reimplement
  `feat/pitch-functions.cc`, NCCF over lag candidates plus a Viterbi,
  with no prospect of bit-exactness. Dropping it is what makes a Python
  fbank the last feature problem rather than the first of two.
  **What this costs is the WER ledger's comparability**, and it is
  recorded rather than absorbed. Every number in
  `tests/golden/wer/yesno.json` and in `egs/yesno/asr/README.md` was
  measured at 83 dimensions; both now say so, and a `features` block
  names which era each belongs to. **`max_wer` was deliberately not
  widened.** If an 80-dimensional run exceeds the gate, that is a real
  finding about pitch and the thing to do is find out why -- widening it
  is how a ledger stops meaning anything.
  **Both captures are re-taken and the cost of dropping pitch is three
  word errors.** Runs 46075407888 (yesno, all stages) and 46092683476
  (mini-librispeech, stages 0 to 4) produced 80-dimensional references.
  Against the 83-dimensional ledger, six of the eight topologies are
  unchanged, `3state-skip-2` is two errors worse and `mmictc` one --
  three in 1,856 reference words, and **every topology stayed inside the
  gate that was deliberately not widened**. That is the measurement the
  decision rested on, and it came out the way the tonal-language argument
  predicted.
  The same run also settles what was still owed on the decoder: all eight
  topologies agree **error for error and error type for error type**
  between `decode-faster` and the Python search, this time on master's
  corrected `max_active` rather than #93's.
  **A fresh capture fired a latent test defect, which is the second
  substring-matching bug of the day.**
  `TestFunctionalEquivalenceOfG` selected its fingerprints with
  `"G.fst" in name` -- and `graph/<topo>/LG.fst.txt` contains `G.fst`, so
  a test for the word-level *grammar* was comparing the Python `G` build
  against every topology's *decoding graph* fingerprint. It passed only
  because yesno is built with `--sil_prob 0.0`, which makes every lexicon
  weight zero, so LG's weights equal G's up to `fstminimizeencoded`'s
  1/1024 rounding -- 6.907755 against a recorded 6.908203, which is
  7074/1024 exactly. The old capture had no LG fingerprints, so nothing
  fired until a new one recorded them. It matches the basename now.
  Together with `--compile-fsts` reading as a binary called `fsts`, that
  is twice in one day: **a filter over names wants the whole name, not a
  substring of it.**
  **The waveforms are in yesno's capture now, and the gate is live.**
  Run 46139958942 -- the scheduled nightly on `ff0088f`, the last run
  before stage 2 became Python, so a **Kaldi** capture -- recorded
  `audio/`, and committing it activated
  `tests/utils/test_features.py`'s filterbank gate. It reports **505,600
  entries compared with 121, or 0.024%, not exactly the nearest grid
  point**: the same rate as the 12-of-53,440 above, on ten times the
  data, and the measurement feature extraction had been waiting several
  captures for. Kaldi's filterbank and `torchaudio`'s agree to within
  the reference's own 8-bit quantisation on real audio.
  Two things came out of re-capturing, and both are worth keeping.
  **A re-capture differs on exactly two of 85 exact artefacts, and both
  are decoded hypotheses** -- `transcriptions/2state-1/hyp.wrd.trn` and
  `transcriptions/mmictc/hyp.wrd.trn`. All 83 *pipeline* artefacts, the
  lang tables and dict and every FST and graph, are byte-identical
  across two runs in different image builds. So the irreproducible part
  is the model, not the preparation: training is not bit-reproducible
  across runs, which is already recorded, and those two entries are a
  record for a human to diff rather than a gate -- nothing compares
  them, and `test_the_decoded_output_is_captured` only asserts that one
  exists.
  **And the gate had never run in CI, which is the more useful finding.**
  Everything below `importorskip("torch")` in that file needs torch, so
  tier 1 -- pytest and pyyaml only -- skipped it, while tier 1b selects
  `-m torch` and **deselected the whole file** because nothing in it
  carried the marker. `TestFbank` and `TestAgainstTheCapture` therefore
  ran only on a machine that happened to have torch *and* used the tier-1
  selection: a developer's laptop. One file of eighteen that
  importorskips a heavy dependency was unmarked; the other seventeen were
  fine.
  **A test that never runs is harder to notice than one that cannot
  fail**, because the suite does not even report a skip -- `-m torch`
  deselects it silently and the deselected count is a number nobody
  reads. `tests/ci/test_tier_markers.py` now fails when a module reaches
  for torch, k2, numpy, kaldiio or numba and carries no tier marker, and
  it is paired with a test that the detector finds the fifteen-odd
  modules that do, so a regex matching nothing cannot make it vacuous.
  **The next capture did not provide them either, and the reason is a
  bug that cost a whole run.** `wav.scp` holds paths relative to the
  *recipe* directory — mini-librispeech's entries are
  `flac -c -d -s ./corpus/LibriSpeech/... |` — because every stage of a
  Kaldi recipe runs from there, while `capture.py` is invoked from the
  repository root. So run 46100161743's capture step died on
  `FLAC__STREAM_DECODER_INIT_STATUS_ERROR_OPENING_FILE` after five and a
  half hours of recipe, having been the only new code in the step.
  `capture_waveforms` now takes the recipe directory and reads inside
  it, which is reproducing the recipe's own assumption rather than
  guessing at a path, and one unreadable utterance is logged and skipped
  rather than ending the capture — a gap in a reference is not worth
  losing the rest of a run that has already cost hours.
  **What let it ship is the test fixture, not the review.**
  `tests/reference/test_capture.py`'s synthetic recipe has no `wav.scp`
  at all, so the waveform branch skipped in every one of its ninety-nine
  tests and the suite was green over a function that could not run — the
  same shape as the `G.fst` gate that could not fail and the `idim`
  reader that stopped matching. The fixture writes one now, relative and
  in both the plain and the piped form, and four of the six new tests
  fail if the working directory is taken away. **A capture step is the
  last thing in a five-hour job, so its own tests have to be the kind
  that run in a second.**
  **And it invalidates the captured reference, which is the gate working
  rather than a problem.** The capture records `conf/pitch.conf`, and
  `test_against_reference.py` fails with "recipe/conf/pitch.conf no
  longer exists in the recipe" -- which is exactly what that check is for:
  a reference taken under different settings is a record of something the
  pipeline no longer does. The fix is its own error message's: re-run the
  recipe, re-capture, commit the result. **Not** an edit to the test or
  to the manifest.
- **Three recipes configured an input width their own features did not
  have, and nothing caught it.** `egs/librispeech/asr{1,2,3}` call
  `steps/make_fbank.sh`, which writes 80 filterbank coefficients, while
  their model configuration said `idim: 83` -- a shape mismatch at the
  first forward pass. The only reason nobody met it is that those recipes
  have never run in CI. Note `conf` in asr2 and asr3 is a **symlink** to
  asr1's, so the three share one file and shared one mistake; a loop that
  patches all three double-patches.
  **A model's `idim` is derived from the features, not written out.**
  `odim` was always `null` and filled in from the language directory, so
  a topology change could not desynchronise it, while `idim` was a number
  per recipe. `run/train.py` now measures it with
  `BenNevis.utils.data.feature_dim`, which reads one utterance of
  `feats.cmvn.scp` -- lazily, so a five-hour corpus costs a seek -- and
  every recipe says `idim: null`. An explicit number is still honoured
  and still **checked** against the data, raising rather than failing in
  the first forward pass, so pinning a dimension stays possible and
  cannot be silently wrong.
  Two things about the archive it measures. It is `feats.cmvn.scp`, the
  one `Dataset` reads, not `feats.scp`: those happen to be the same width
  today and would stop being so the moment normalisation changed it. And
  it is skipped entirely when `load_feats` is false, because
  `Wav2Vec2Model` takes the waveform and asking for a feature archive
  would fail a perfectly good run.
  **The test for this skipped everywhere for one commit and passed.** The
  reader matched `idim:\s*(\d+)`, which stopped matching the moment the
  configs became `idim: null`, so all seven parametrised cases skipped
  and the suite was green while checking nothing -- the `G.fst` gate's
  failure in #41, reproduced exactly. There is now a test that the reader
  read something, which is the only shape of assertion that catches it.
- **`prepare_lang.sh`'s tables are Python now, and all nine recorded ones
  are byte-exact first time.** `python3 -m BenNevis.lm prepare-lang` builds
  `phones.txt`, `words.txt`, `oov.{txt,int}`,
  `phones/{silence,disambig,optional_silence,wdisambig_phones,
  wdisambig_words}.int` and `phones/align_lexicon.{txt,int}` from a Kaldi
  dictionary, plus the two lexicon FSTs through the existing builders.
  Checked against mini-librispeech's capture: **nine files identical,
  364 phones and 200,007 words**, and both FSTs still matching their
  recorded digests -- which matters because they are now built against
  *these* tables, so a wrong table would show up as a wrong FST.
  Four of `prepare_lang.sh`'s decisions are not guessable from the shell
  and three of them decide the integers.
  **A silence phone keeps its bare form and a non-silence phone does
  not.** The suffix lists are `"" "" "_B" "_E" "_I" "_S"` for silence and
  `"" "_B" "_E" "_I" "_S"` for non-silence, and the *first field is the
  map's key* -- so silence expands to five versions including the
  unsuffixed one and non-silence to four. That is why
  mini-librispeech's `phones.txt` reads `SIL SIL_B SIL_E SIL_I SIL_S` and
  has no bare `AA`.
  **The order is silence, then non-silence, then disambiguation**, each
  flattened by input line and then by field -- and
  `nonsilence_phones.txt` groups a phone with its stress variants on one
  line, `AA AA0 AA1 AA2`, so the grouping is part of the answer.
  **`words.txt` reserves `#0`, `<s>` and `</s>` after the last word**, and
  `prepare_lang.sh` *exits* if `<s>` or `</s>` is in the lexicon rather
  than renumbering.
  And `align_lexicon.txt` is built from the **position-suffixed** lexicon,
  each line `word word phones...` with the word repeated, plus an
  `<eps> <eps> <silphone>` entry.
  **What is not produced is everything only GMM training reads** --
  `phones/sets.txt`, `roots.txt`, `extra_questions.txt`, `word_boundary.*`
  and `topo`. BenNevis trains no GMM, and writing files nothing reads
  would be four more things to keep correct.
  **Two gaps in the capture, not in the code, and they meet badly.**
  yesno's capture predates the dictionary being recorded, so there is no
  input to rebuild its tables from; mini-librispeech's has the dictionary
  but **not `phones/align_lexicon.int`**. So the one file the *training*
  path reads is ungated on the one corpus that could gate it. Its
  structure is checked instead -- the word repeated, every integer
  resolving through the two byte-exact tables -- and it belongs on the
  list with `utt2spk` for the next capture.
  One test-cost note worth keeping: the first version of the gate ran
  `prepare_lang` in a function-scoped fixture, so mini-librispeech's
  206,510 entries were rebuilt four times and **tier 1 went from ten
  seconds to twenty-six**. It is memoised per corpus now, and skips the
  FSTs because `tests/reference/test_corpora.py` already gates both by
  digest. Memoised rather than a class-scoped fixture, which cannot
  depend on a function-scoped parameter.

- **yesno trains with no Kaldi at all, and that was verified by doing
  it.** Stages 1, 2, 3 and 5 ran end to end against a synthetic
  sixty-wave corpus with no `tools/kaldi` present: two epochs of `ctc`,
  train loss 5.19 to 3.00 and validation 3.64 to 2.26, checkpoints
  written, exit 0. That is the goal-2 milestone for the training half,
  and **running it is what found the three things still in the way** --
  none of which any test had caught, because every test either read a
  script as text or ran one stage in isolation.
  **`utt2dur` was missing, and it is a regression this migration
  introduced.** `BenNevis.core.Dataset` *requires* it -- it filters on
  `min_duration` and `max_duration`, sorts by it, and the duration
  samplers batch on it -- and `make_fbank.sh` wrote it by default,
  through `compute-fbank-feats --write-utt2dur`. `run/make_fbank.py`
  wrote only `utt2num_frames`, so from the stage-2 conversion until this
  fix **the recipes could not start training**, and the suite was green
  throughout: `tests/recipes/test_stage2.py` checked the archive and the
  frame counts, and nothing constructed a `Dataset` from what the stage
  produced. It is written unconditionally now, with no flag, because a
  flag to turn it off is a flag to stop training. Note it is the
  **waveform's** duration: `utils/data/get_utt2dur.sh` has a different
  rule for when there is no audio to measure, `(frames + 1.5) *
  frame_shift`, and the two disagree -- 3.995 against 4.000 on the
  fixture -- so a test asserts the value is *not* the derived one.
  `BenNevis.utils.datadir` had also listed `utt2dur` as a file it
  refuses, which would have made `fix_data_dir.py` reject every real
  data directory the moment the file existed; it is filtered like the
  rest now, and its `$2 > 0` test parses a **float**, because `1.5` is
  not a digit string and `isdigit` would have dropped every utterance.
  **`path.sh` exited when Kaldi was absent, and `exit` in a sourced file
  exits the caller.** So `. ./path.sh` at the top of every `run.sh` made
  the *whole recipe* unrunnable without a Kaldi checkout, including the
  stages that no longer need one. It warns now and sets everything that
  does not need Kaldi; the Kaldi-present behaviour is unchanged, PATH
  order included. The pattern is the one `prepare_graph.sh` and
  `prepare_topo.py` already follow: **the stage that cannot proceed
  complains, not the environment refusing to be set up.**
  **And `run.sh` sourced Kaldi's `utils/parse_options.sh` to read its own
  flags** -- `utils/` being a symlink into the checkout -- so a recipe
  could not parse `--stage` without Kaldi, which is *exactly* the defect
  `prepare_topo.sh` had and was fixed for. `BenNevis/run/parse_options.sh`
  is a replacement with Kaldi's semantics, because seven recipes and four
  `run/*.sh` are written against them: `--name value` with dashes
  becoming underscores, **an unknown option fatal** rather than ignored,
  `--name=value` refused, and a variable currently `true` or `false`
  settable only to `true` or `false`. All nine call sites are converted.
  The unknown-option rule is the one that earns the file: `--stop_stge 4`
  must not quietly run every stage, and a parser that ignored it would
  pass every other test.
  **yesno's data preparation is Python, and the Perl is kept as the
  oracle.** `local/prepare_data.py` replaces `prepare_data.sh` and the
  three Perl scripts beside it, plus `utils/utt2spk_to_spk2utt.pl` --
  which was the last thing stage 1 took from the checkout.
  `tests/recipes/test_yesno_prepare_data.py` drives
  `create_yesno_wav_scp.pl` and `create_yesno_txt.pl` and requires the
  Python to agree **byte for byte** on `wav.scp` and `text` for both
  halves, which is a stronger standard than restating the 31/29 split in
  a constant and asserting the constant. The Perl therefore has no caller
  and is not dead; a test asserts it is still there, with the reason.
  `prepare_data.sh` itself is gone -- its two other outputs,
  `data/local/waves_all.list` and a copy of `task.arpabo`, were read by
  nothing.
  **A recipe can hold Python now, and `egs/` cannot simply be handed to
  the linters.** A recipe directory is full of symlinks: `run` points
  into `BenNevis/`, which isort is deliberately not run over, and
  `utils`, `steps` and `local` point into a Kaldi checkout, whose own
  Python would be linted on any machine that has one. Measured:
  `isort egs/` reports three `BenNevis/run` files and `black egs/` walks
  sixty-four. So the linters name each recipe file, and
  `tests/recipes/test_linted_recipes.py` fails when a recipe gains one
  that is not listed -- the same shape as `test_run_stages.py` asserting
  its own membership.
  Two checks moved rather than being deleted: `test_yesno_split.py` read
  `prepare_data.sh` as text for the `.wav` filter and the stated split
  count, and both are now asserted by **running** the code.
  **What is left of Kaldi on the training path is mini-librispeech's
  corpus preparation and nothing else**: `local/data_prep.sh`,
  `local/prepare_dict.sh` and the two download scripts, all of which are
  Kaldi's own and live in the checkout. yesno's `local/prepare_dict.sh`
  is in-repo and is pure `cp` and `grep`.
  **Those four are gone now — see the stage 0 and 1 entry at the end of
  this section.**

- **Stage 1's language directory is Python too, on the two recipes whose
  settings have been checked.** `utils/prepare_lang.sh` is gone from
  yesno and mini-librispeech, replaced by
  `python3 -m BenNevis.lm prepare-lang`, which has been byte-exact on
  nine files since it was written and was waiting only for a call site --
  the same state `run/make_fbank.py` was in.
  **Only those two convert, and that is the point rather than an
  omission.** `prepare-lang` must be given the same `--sil-prob` and
  `--position-dependent-phones` the shell script was, and getting them
  wrong builds a lexicon that is *wrong rather than broken*: the tables
  come out, the FSTs compose, every transcription is quietly worse.
  `egs/librispeech/asr{1,2,3}` and `egs/timit/asr_{char,phn}` have never
  had theirs checked and keep Kaldi's script.
  `tests/recipes/test_stage1_wiring.py` pins the coupling rather than the
  list: **a recipe converted at stage 1 is exactly a recipe converted at
  stage 3**, because both rebuild a lexicon from the dictionary and both
  need those two settings, so converting one end without the other fails.
  **Both settings are now stated explicitly, and that is a real
  improvement rather than tidiness.** While stage 1 was
  `prepare_lang.sh`, mini-librispeech passed neither and got 0.5 and
  position-dependent from Kaldi's defaults -- so its silence probability
  lived in Kaldi rather than in its own recipe, and
  `tests/recipes/test_lexicon_settings.py` had to encode that default to
  check the three stages agreed. The implicit default was the whole shape
  of the trap; the tests now require the values to be present and compare
  them directly.
  **The language model left stage 1, which is what makes the stage
  Kaldi-free at all.** `local/prepare_lm.sh` and `local/format_lms.sh`
  ran there and need `arpa2fst`, `fstcompile`, `fstcompose` and
  `fstinfo` -- for `G.fst`, which **only decoding reads**. So stage 1
  wanted OpenFST for an artefact training never touches. They run at the
  top of stage 4 now, beside the graphs they feed, and the test pins both
  halves: not in stage 1, and *present in stage 4* before
  `prepare_graph.sh`, which is the difference between moving a step and
  deleting it.
  **`prepare-lang` compiles the binary lexicon FSTs when it can, and the
  three-way flag is the established pattern.** `--compile-fsts auto|true|
  false` is `run/prepare_topo.py`'s, for the same reason: nothing in
  BenNevis's lane reads a binary FST -- training reads `k2/L.fst.txt` and
  `run/decode_k2.py` builds its graph in k2 -- while Kaldi's
  `prepare_graph.sh` composes `L_disambig.fst`. So a tree with no OpenFST
  gets a language directory it can train from, and the decoding lane
  fails pointing here. The compiling itself moved into
  `BenNevis.utils.openfst`, shared with `prepare_topo.py`, because two
  implementations of one thing are how the two come to disagree and what
  they would disagree about is the **arc order** of a graph the decoder
  loads -- which composes either way and decodes differently.
  Compiling **our text** rather than rebuilding is safe and is why this
  is cheap: `BenNevis.lm.lexicon` writes *numeric* text that is
  byte-identical to `fstprint`'s output for both corpora, so it compiles
  without symbol tables and gives the same binary as Kaldi's symbolic
  text compiled with them.
  **`prepare_graph.sh`'s input guard could not fail, and that was found
  by reading it.** It said
  `echo "$0: $src/$file is missing!" || exit 1`, where `||` binds to
  `echo`, `echo` always succeeds and the `exit` is unreachable -- so the
  script announced the missing input and carried on to fail inside
  `fsttablecompose` with something unrelated. Same family as the
  nightly's `grep | awk` under `pipefail`, the `| tee` that made a gate
  unable to fail, and the `G.fst` gate that skipped unconditionally.
  It matters more now than it did: a missing `L_disambig.fst` is a
  *reachable* state once stage 1 may skip it, so the guard now exits and
  names the flag that makes it loud.
  `tests/recipes/test_prepare_graph_guard.py` lifts the loop out of the
  script and runs it, five of its seven tests failing against the old
  form.
  **And the capture's `lang/` retires the same way its features did.**
  `produced_by` replaced `features_from` and is a **map from stage to
  implementation** rather than a flag, because the stages convert one at
  a time: `"features"` covers `raw/`, `features/` and `cmvn/`, `"lang"`
  covers `lang/` and `dict/`. `tests/lm/test_prepare_lang.py`'s
  nine-files-byte-exact class skips when the capture's `lang` is ours,
  and `tests/reference/compare_lang.py` is the live replacement: it runs
  Kaldi's `utils/prepare_lang.sh` into a scratch directory with the
  settings **read out of the recipe's own stage-1 call** -- not out of the
  workflow, which would be a copy that drifts -- and compares the tables
  as bytes and both lexicon FSTs against `fstprint`. Equality, since both
  were byte-exact first time.
  The two `tmp/` entries need no such handling and that is worth knowing:
  the Python needs no temporary directory, so a fresh capture simply has
  no `tmp/lexiconp.txt`, and the suffixing and disambiguation tests in
  `tests/reference/test_corpora.py` already skip on absence. **A gate
  that disappears by absence is safer than one that disappears by
  silence.**
  **What is left on the training path is the corpus-specific preparation
  and nothing else**: yesno's `local/prepare_data.sh` with its three Perl
  scripts and Kaldi's `utils/utt2spk_to_spk2utt.pl`, and
  mini-librispeech's `local/data_prep.sh`, `local/prepare_dict.sh` and
  two download scripts, all four of which are Kaldi's own and live in the
  checkout. `local/prepare_dict.sh` for yesno is already pure `cp` and
  `grep`.
  **All of those are gone now — see the stage 0 and 1 entry at the end of
  this section.**

- **And then stage 4 failed for the same reason one stage along, which
  makes it a pattern rather than an incident.** With `spk2gender` fixed,
  run 46165159785 reached stage 4 and died in `local/format_lms.sh`,
  whose last step is `utils/validate_lang.pl`. That validates a **GMM**
  language directory and printed nine `fail to open` lines:
  `phones/context_indep.txt`, four `.csl` lists, `phones/roots.txt`,
  `phones/sets.txt`, `phones/extra_questions.{txt,int}` and `topo` --
  every one of which only a decision-tree build or an HMM topology
  reads. `prepare-lang` deliberately does not write them, and that
  reasoning was right about BenNevis and wrong about the **recipe**.
  So the rule from `spk2gender` generalises, and it is worth stating
  once properly: **"nothing in BenNevis reads it" is not "nothing in the
  recipe reads it"**, and the recipe that runs nightly is the one least
  able to tell the difference. yesno's `local/prepare_lm.sh` runs
  `arpa2fst` and some `fstinfo` diagnostics and never validates, so
  yesno was green through both of these. Two dispatches went on them.
  **The fix is `run/format_lm.sh`, ours**, doing what Kaldi's script does
  -- copy the language directory, `arpa2fst` with `--disambig-symbol=#0`
  and `--read-symbol-table`, `fstarcsort --sort_type=ilabel` -- and not
  validating. Its header lists what the validator checked and where each
  of those checks actually lives: the lexicon FSTs' olabel sorting in
  `BenNevis.utils.openfst`, the symbol tables byte-exact in
  `tests/lm/test_prepare_lang.py`, `G.fst`'s *function* in
  `compare_graphs.py`, and the graphs' inputs in `prepare_graph.sh`.
  **Dropping a validator is only safe if its useful checks live
  somewhere, and the header has to say where** -- otherwise the next
  reader cannot tell a considered omission from an oversight. It also
  builds `tgsmall` alone where Kaldi's built `tgmed` too, which was a
  graph nothing read.
  **A test passed because of a comment, and that is the third
  substring-matching bug in this file's history.**
  `test_it_moved_rather_than_vanished` asserts the LM formatting is
  still in stage 4, and it matched `local/format_lms.sh` inside the
  *comment* explaining why that script is no longer called -- so it
  passed for a stage that no longer ran it. `stage()` strips comment
  lines now, and the mutation that deletes the command fails it. After
  `"G.fst" in name` matching `LG.fst.txt` and `--compile-fsts` reading
  as a binary called `fsts`, the rule is plain: **a scan for a command
  name must look at the commands.** My own new test for the replacement
  made the identical mistake on its first run, which is how firmly the
  habit sits.

- **mini-librispeech's stage 2 was broken from the stage-2 conversion
  until this fix, and the hazard had been written down before it bit.**
  `fix_data_dir.py` listed `spk2gender` among the files it **refuses**,
  on the reasoning that nothing in BenNevis reads it -- and Kaldi's
  `local/data_prep.sh` *writes* it, one entry per chapter-speaker from
  `SPEAKERS.TXT`. So `fix` refused every mini-librispeech data directory
  and stage 2 exited 1 on every run. Run 46164030031 died there after
  three minutes, having been dispatched for five and a half hours.
  **yesno's nightly could not see it**, because yesno's own preparation
  writes no `spk2gender`, and yesno is the recipe that runs on a
  schedule. A recipe-specific input that one corpus has and the other
  does not is invisible to whichever corpus runs more often.
  The rule that generalises: **refusing a file nothing reads is only
  safe if nothing writes it either**, and the writers here are Kaldi's
  own corpus-preparation scripts, which are exactly the part of the
  pipeline not yet ported. `spk2gender`, `utt2uniq`, `vad.scp` and
  `utt2lang` are all handled now, the way Kaldi handles them --
  `spk2gender` like `cmvn.scp`, in both directions, so a speaker missing
  from it loses its utterances. Only `segments` and the two `reco2*`
  files are still refused, and those genuinely change what `wav.scp` is
  indexed by.
  **`tests/recipes/test_stages_compose.py` did not catch it because its
  fixture wrote only the files the Python stages need.** It writes
  `spk2gender` now, and reinstating the refusal fails all seventeen of
  its tests. That is the same shape as `test_capture.py`'s synthetic
  recipe having no `wav.scp` and the `idim` reader that stopped
  matching: **a fixture that omits an input makes a whole code path
  untestable while the suite stays green**, and this is the third time it
  has cost a run. A fixture for a stage should hold what the *previous*
  stage really writes, not what the stage under test happens to read.

- **The first nightly on the Python pipeline: the recipe passed, the WERs
  did not move, and the new feature gate failed on its own bug.** Run
  46155782177, yesno, all stages, against run 46139958942 on `ff0088f`
  three hours earlier as the Kaldi-pipeline baseline:

  | | 2state | 2state-1 | 3s-skip | 3s-skip-1 | 3s-skip-2 | ctc | mmictc | mmictc-1 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Kaldi prep | 0.43 | 0.43 | 0.00 | 0.43 | 0.86 | 0.00 | 0.43 | 0.86 |
  | Python prep | 0.43 | 0.43 | 0.43 | 0.00 | 0.86 | 0.00 | 0.86 | 0.86 |

  **Eight word errors became nine, of 1,856**, and the movements go in
  *both* directions -- one topology better, two worse. That is the
  signature of run-to-run training variation rather than of a pipeline
  difference, and it is corroborated independently: two consecutive
  *Kaldi*-pipeline runs already differed on two topologies' hypotheses,
  which is how the re-capture came to have two differing digests. Every
  topology stayed inside the gate that was deliberately never widened,
  and both decoders agreed error for error on all eight -- the fourth
  checkpoint set on which that holds.
  So the answer to "did Pythonising the preparation cost accuracy" is
  **no, within the noise the corpus can resolve**. yesno's 232 reference
  words make one error 0.43%, so this corpus cannot say anything finer
  than one error; mini-librispeech's 20,138 words can, and that
  measurement is the one still owed.
  **The feature gate failed, and it was the gate rather than the
  features.** `compute-fbank-feats` has **no `--compress` option** --
  compression is `copy-feats`' job, which is why `make_fbank.sh` pipes
  one into the other -- and the harness put the flag on the extractor,
  written from assumption rather than from the script. It exits 255 with
  `Invalid option --compress=true`. Because the gate is `always()` and
  blocking, a run whose recipe had succeeded and whose
  language-directory gate had *passed* was reported as a failure.
  **A new gate's first few runs are testing the gate**, for the third
  time here: the graph gate found three defects in its own machinery
  before it found anything about the graphs, and reported success through
  two of them.
  The lesson that generalises is narrower and sharper: **this one was
  checkable in tier 1 and was not checked there.** The argument lists are
  built in Python, so recording them under a replaced `subprocess.Popen`
  pins the pipeline's shape without Kaldi -- `--compress` on
  `copy-feats` and not on the extractor, `ark:-` between them,
  `--spk2utt` on the statistics, `--norm-vars=true` on the
  normalisation. Those tests exist now and the mutation that reinstates
  the bug fails one of them. A harness that drives an external tool
  should have its argv asserted wherever the mistake is made, not only
  in the nightly that pays for it.

- **The stages are tested as a chain now, because testing them one at a
  time let a regression through.** `tests/recipes/test_stages_compose.py`
  runs the real entry points over a synthetic three-utterance corpus --
  `prepare-lang`, `prepare_topo.py`, `make_fbank.py`,
  `compute_cmvn_stats.py`, `fix_data_dir.py`, `apply_cmvn.py` -- and then
  **constructs a `Dataset` from the result** and takes a sample from it.
  Two seconds, tier 2, every push.
  It exists because `make_fbank.py` not writing `utt2dur` left master
  unable to train for two commits with the whole suite green: four test
  files covered stage 2's archive, frame counts, normalisation and
  compression, and not one of them built the thing that reads them.
  **Mutation-verified against that exact regression**: removing the
  `utt2dur` write fails two tests and errors six.
  It deliberately asserts no *value*. The WERs, the feature arithmetic
  and the table bytes are gated elsewhere and far more precisely; what
  this adds is that the files a stage writes are the files the next stage
  and the trainer look for, under the names they look for them under. The
  general lesson is the one worth keeping: **a green suite of
  stage-level tests says nothing about whether the pipeline runs**, and
  the only thing that does is running it.

- **Stage 2 is Python now, and the whole of it went in one change.**
  `steps/make_fbank.sh`, `steps/compute_cmvn_stats.sh`,
  `utils/fix_data_dir.sh` and the `apply-cmvn` inside
  `run/apply_cmvn.sh` are gone from all **seven** recipes, and with
  `apply_cmvn.sh` reduced to a shim that drops `utils/split_data.sh`,
  `run.pl` and `utils/parse_options.sh` as well. The arithmetic needed
  nothing: `BenNevis.utils.cmvn` has been bit-exact with `apply-cmvn`
  since the first stage of the migration and `run/make_fbank.py` has
  existed since #102. **What was missing was the call site**, which is
  the state this project keeps rediscovering -- a replacement nothing
  calls is not a replacement, and the way that state persists is by
  nobody asserting the call site. `tests/recipes/test_stage2_wiring.py`
  asserts it now, over recipes it discovers rather than lists, and it
  found a defect on its first run: **`run/make_fbank.py` had no execute
  bit**, so every converted recipe would have died in stage 2 after
  downloading the corpus.
  **`--compress` is passed deliberately and is the reason this change
  moves no WER.** `make_fbank.sh` wrote compressed archives, so Kaldi's
  `CompressedMatrix` quantised every feature to 8 bits, and every number
  in both ledgers was measured on quantised features. Writing
  uncompressed would change CMVN's inputs, hence the statistics, hence
  every WER -- a measured decision of the same kind as dropping pitch,
  and not one to take by deleting a flag. So the switch is like for like
  and the uncompressed question stays separate, one variable at a time.
  **`--nj` is gone rather than ignored, and that is measured.** The shell
  split the data by speaker purely so that eight `apply-cmvn` processes
  could run at once. In Python the whole of mini-librispeech's
  `train_clean_5` -- 1,519 utterances, 1.79M frames, 80 dimensions --
  takes **1.2s** to accumulate statistics over and **0.8s** to normalise
  and write, against 3.9s merely to write the compressed archive; the
  filterbank itself is **1ms** for a twelve-second utterance at four
  torch threads. A flag whose best case is a second can only go wrong, so
  a recipe still passing it gets an argument error rather than a silent
  no-op. What is *not* measured is the `flac` decode, which is the real
  cost of stage 2 on mini-librispeech and is where Kaldi's `nj=8` helped;
  expect stage 2 to cost a minute or two more than its 2.8 and read the
  next run for the figure.
  **`fix_data_dir.sh` was read rather than inferred, and two of its rules
  are not guessable.** A speaker absent from `cmvn.scp` loses **all of
  its utterances**, because `filter_speakers` calls its helper with the
  arguments the other way round -- filtering the *speaker list* by
  `cmvn.scp` -- and then rebuilds `utt2spk` from the surviving `spk2utt`.
  And `wav.scp` is utterance-indexed **only when there is no `segments`
  file**; with one it is recording-indexed and filtering it against an
  utterance list would empty it, so `BenNevis.utils.datadir` refuses a
  directory holding `segments`, `vad.scp`, `utt2dur` or the other files
  it does not filter rather than leaving one stale. The third rule is the
  one Kaldi separates into two lists and a reimplementation will merge:
  `vad.scp` is **rewritten but never intersected**, so a stale copy
  cannot delete utterances -- and `feats.cmvn.scp` is ours and is exactly
  that case, written by the next stage and therefore behind the others on
  a re-run. All five of those are mutation-verified.
  `make_fbank.py` also had to learn Kaldi's tolerance: one unreadable
  utterance is logged and skipped, left out of `feats.scp`, and dropped
  from the rest of the directory by `fix_data_dir` afterwards. The first
  version died on it -- the same defect that cost run 46100161743's
  capture, one stage along, and the second time that shape has been
  shipped in a month.
  **The consequence worth understanding is what it does to the captured
  reference.** `raw/`, `features/` and `cmvn/` are stage 2's input,
  output and statistics, so from this change on a fresh capture records
  **ours**, and `tests/utils/test_cmvn.py`'s equivalence class would
  become `apply(raw, stats) == apply(raw, stats)` -- a test that cannot
  fail, which is this repository's most-repeated defect and the exact
  failure the decoding graph's token table had. The manifest now records
  `features_from`, read off the recipe's own `run.sh` so a converted
  recipe cannot be captured as though it had not; the equivalence tests
  skip with that reason when it is not Kaldi's, and
  `tests/reference/test_corpora.py` fails when a committed capture stops
  being Kaldi's. That is the per-stage retirement this file prescribes,
  taken deliberately rather than by deleting a test.
  **So the comparison moved into the nightly**, as
  `tests/reference/compare_features.py`, which runs Kaldi's own
  `compute-fbank-feats`, `compute-cmvn-stats` and `apply-cmvn` into a
  scratch directory on the same `wav.scp` and the same `conf/fbank.conf`
  and compares four things. The one to read first is **the float32 scale
  and offset**, gated at exact equality: the double statistics are *not*
  expected to agree to the bit, because numpy pairwise-sums a matrix
  where Kaldi accumulates frame by frame -- which carries less error, not
  more -- and the normaliser is what decides whether that last-bit
  difference can reach a feature at all. It is `always()` and blocking,
  with `set -eo pipefail` before the `| tee` for the reason the graph
  gate had to learn twice, and it discovers its data sets rather than
  having yesno's and mini-librispeech's names written into the workflow.
  **What is left on the training path is stage 1 and nothing else.**
  `local/data_prep.sh`, `local/prepare_dict.sh`, `utils/prepare_lang.sh`
  and -- for mini-librispeech -- the download scripts, all of which live
  in the Kaldi checkout. **All of that is now done; the last of it is the
  stage 0 and 1 entry at the end of this section.** `prepare_lang.sh` is the easy one: nine files
  byte-exact and already written, needing only the call site, which is
  the same shape as this change. `local/data_prep.sh` is the one with no
  counterpart.

- **Stage 3 needed Kaldi for an argument parser and an artefact, and does
  not any more.** `prepare_topo.sh` sourced **Kaldi's
  `utils/parse_options.sh`** to read its own flags, and `utils/` is a
  symlink into `tools/kaldi`, so the script could not parse `--topo`
  without a Kaldi checkout; and it ran `fstcompile` unconditionally for
  `T.fst` and `k2/T.fst`, which **nothing in the Python lane reads** --
  `T.fst` is for Kaldi's `prepare_graph.sh`, and `k2/T.fst` only for
  `Lang.load_topo`'s legacy fallback. So a stage whose every output had
  become Python still failed without Kaldi. It is `run/prepare_topo.py`
  now, with the shell file reduced to a shim that `exec`s it and sources
  neither `path.sh` nor `parse_options.sh`; `--compile-fsts auto` writes
  the two FSTs when OpenFST is on PATH and says what it skipped when it is
  not, `true` requires it, and `prepare_graph.sh` passes `true` and fails
  pointing here when `T.fst` is missing.
  **Four of `BenNevis/run/*.sh` still source `utils/parse_options.sh` and
  five source `path.sh`** -- `align.sh`, `decode_faster.sh`,
  `predict.sh` and `prepare_graph.sh`, plus `prepare_nolm.sh` for
  `path.sh` alone. It was six and seven when this entry was written;
  `prepare_topo.sh` and then `apply_cmvn.sh` became shims, and the
  pattern for the rest is set: a Python entry point plus a shim, which
  also makes the thing testable in tier 1 rather than only in tier 3.
  Two things that came out of doing it. The symbol tables are now written
  by two entry points -- this and `python3 -m BenNevis.topos` -- which is
  exactly how two implementations of one thing come to disagree, and what
  they would disagree about is **the network's output indices**, which a
  checkpoint is only valid while they stay put. So
  `tests/recipes/test_prepare_topo.py` asserts every table is
  **byte-identical** to the other CLI's, for five topologies. And the
  graph-chain document's test began demanding that the document explain a
  binary called `fsts`: its extractor matched `fst[a-z]+` anywhere, so the
  flag `--compile-fsts` read as an invocation. A test that scrapes a
  script for command names has to exclude flags.

- **The remaining POSIX-only sites.** `Lang.load_lexicon` **no longer
  shells out, and that was the last thing on the training path that did.**
  This entry used to say that getting off `fstprint` "needs the
  dictionary at preparation time, so it is a larger piece of goal 2". It
  stopped being larger the moment `build_lexicon_fst_text` became
  byte-exact, which it now is for both corpora -- the blocker had been
  discharged by other work and the entry had not noticed. `prepare_topo.sh --lexicon` writes
  `k2/L.fst.txt` with `python3 -m BenNevis.lm lexicon-fst`, and
  `load_lexicon` reads it, falling back to `fstprint` with a warning for a
  directory prepared before this — the same arrangement `load_topo` has
  for `k2/topo.yaml`. Measured on mini-librispeech's 206,510-entry
  lexicon: **1,539,598 lines in 1.3 seconds, byte-identical to the digest
  the capture recorded for Kaldi's `L.fst`**, and 1.2 seconds to read back
  into k2 at 649MiB, once, before it is cached as `k2/L_inv.pt`.
  Three things about it are worth knowing.
  **The flag is optional, and that is a deliberate gap rather than an
  oversight.** Seven recipes call `prepare_topo.sh` and only yesno and
  mini-librispeech have had their settings checked against their own
  `prepare_lang.sh` call; the other five keep the fallback.
  `tests/recipes/test_lexicon_settings.py` pins which recipes are in which
  group, so converting one without listing it fails.
  **Its defaults are the conservative ones, not Kaldi's.**
  `prepare_topo.sh` defaults `--sil-prob` to 0.0 and position-dependence
  to false where `prepare_lang.sh` defaults to 0.5 and true, so a recipe
  that forgets to pass them gets a loud mismatch against its `phones.txt`
  rather than a quietly different lexicon — this is the stage-10 settings
  trap one stage earlier, and with a worse blast radius, since stage 3
  feeds every **training** run rather than one decode.
  **A mutation that dropped the flag from the shell command survived the
  first version of those tests.** Checking that the recipe passes
  `--position-dependent-phones true` says nothing about whether the script
  forwards it, so the test now reads the `BenNevis.lm lexicon-fst`
  invocation itself. Same shape as every other "wrong rather than broken"
  entry here: the recipe looked right from both ends and the middle was
  dropping it.
  `run/predict.py`'s `cat | awk` merge **is now Python**
  (`BenNevis.utils.merge`, fifteen tier 1 tests), and replacing it fixed a
  latent bug rather than only porting one: a shell glob is lexicographic, so
  eleven ranks merged as 1, 10, 11, 2, 3 ... Nothing downstream depended on
  it, because both files are keyed by utterance, but it was wrong.
  `bin/align.py`'s `gzip -c` pipe is **still shell**, and deliberately: a
  tested replacement would need `kaldiio`, which tier 1 does not install
  (it installs `pytest` and `pyyaml` only), so the check would be tier 3 —
  and changing it lands in the *next* nightly rather than the one in
  flight. `Lang.load_topo` keeps a `fstprint`
  *fallback* for a language directory prepared before `k2/topo.yaml` existed;
  it warns, and no new directory takes that path.
- **Recipe configs rot against torch.** `ReduceLROnPlateau` lost `verbose`,
  and all four recipes passed it, so every one was broken against current
  torch while every test passed — the first real tier 3 run died there.
  `tests/recipes/test_recipe_configs.py` now compares each configured
  optimiser and scheduler against the installed signature, in under a second,
  so this class of rot is caught without a recipe run. It checks that an
  argument *exists*, not that its value is sensible: a nonexistent argument is
  a defect, a wrong learning rate is a research decision.
- **`egs/yesno/asr` assigns every utterance one speaker.** `prepare_data.sh`
  writes `global` for all of them, and Kaldi's `split_scp.pl` refuses to split
  data into more parts than there are speakers, so the recipe could not get
  past feature extraction with its own default of `nj=4`. It is `nj=1` now.
  `run/apply_cmvn.sh` already handled this by clamping `nj` to the speaker
  count; anything new that splits by speaker should do the same.
- **An empty hypothesis used to be scored as its own utterance id.**
  `run/decode_faster.sh` stripped the id with
  `substr($0, index($0, $2))`, which is correct until the decoder emits
  nothing: `$2` is then unset, `index($0, "")` is 0, and `substr($0, 0)`
  returns the whole line. The error *count* is the same either way — one
  substitution plus N−1 deletions against N deletions — so the WER looked
  plausible while the transcription was a file name, and anything reading
  `hyp.wrd.txt` saw a word never spoken. Found by the first complete recipe
  run, whose undertrained model decoded nothing at all.
  `tests/recipes/test_decode_faster.py` extracts the awk from the script and
  runs it, so the test is about the code that ships.
- **The stage-guard convention predates this work.** `egs/timit/*` and
  `egs/librispeech/asr3` already used `stage`/`stop_stage` with the same
  `if [ ${stage} -le N ] && [ ${stop_stage} -ge N ]` form, and asr3 uses
  **stage -1** for an optional download, so a recipe's first stage is not
  necessarily zero. What yesno and mini_librispeech add on top is announcing
  each stage, refusing an inverted range and stopping on a failing one;
  `tests/recipes/test_run_stages.py` holds the list of converted recipes and
  asserts its own membership, so the gap is visible rather than unasserted.
- **Stage 10 rebuilds the lexicon, so its settings must match the
  recipe's `prepare_lang.sh` call — and the two recipes differ on both.**
  yesno passes `--position-dependent-phones false --sil_prob 0.0`;
  mini_librispeech passes neither, so `prepare_lang.sh`'s defaults apply
  and stage 10 has to say `--sil_prob 0.5 --position_dependent_phones`
  explicitly. Getting either wrong builds a lexicon that is **wrong rather
  than broken**: the graph composes, the decoder runs, and the
  transcriptions are quietly worse.
  `tests/recipes/test_decode_k2_settings.py` reads both the stage-10 flags
  and the `prepare_lang.sh` line out of each `run.sh` and checks they
  agree, so the table is pinned against the source of truth rather than
  against itself; it also asserts its own list of recipes matches what is
  on disc, so a recipe gaining stage 10 cannot go unchecked.
  Rebuild from **the dictionary `prepare_lang.sh` read**, not from the
  recipe's input copy: yesno's `prepare_dict.sh` copies
  `input/lexicon.txt` to `data/local/dict/lexicon.txt`, so the two agree
  today and would diverge silently the moment a preparation step
  transformed the lexicon.
- **We strip the disambiguation symbols by threshold where Kaldi uses a
  list, and that is an assumption with a silent failure.** `fstrmsymbols`
  takes the explicit `disambig.int` and, with no options, replaces those
  labels with `<eps>` on the **input** side -- a relabelling, not a
  deletion, since `--remove-arcs=true` is a different graph. `compose_lg`
  instead zeroes every label at or above `first_disambig`, which agrees
  only while the `#` symbols are a contiguous suffix of `phones.txt`.
  They are: yesno 8..9 of 10, mini-librispeech 347..363 of 364. Were an
  ordinary phone ever numbered above them it would be mapped to epsilon,
  and the graph would still compose, the decoder would still run and the
  transcriptions would be quietly wrong -- the same "wrong rather than
  broken" shape as the stage-10 lexicon settings. `build_graph` refuses
  such a directory now, and the test is pinned in both directions,
  because a guard that rejected every language directory would also pass
  a one-sided test.
- **Recipes have `--stage` and `--stop_stage`**, numbered 0 to 9 in
  `egs/yesno/asr/run.sh` and announced as they run. Each stage reads what the
  ones before it wrote, so resuming is only safe where the earlier output
  survives — true for a local tree after a completed run, false on a fresh CI
  runner, which is why the scheduled nightly runs everything. A `stage` past
  `stop_stage` is refused rather than exiting 0 having done nothing, which in
  CI is indistinguishable from success.
  `tests/recipes/test_run_stages.py` extracts the guard expressions and
  executes them with the bodies replaced by an echo, so the selection is
  tested without Kaldi.
- **Recipes stop on a failing stage.** `egs/yesno/asr/run.sh` has
  `set -eo pipefail` and an explicit check per stage. Most stages had neither
  while a few had `|| exit 1`, which is why Kaldi printing *"Probably a
  serious error"* went unnoticed — the recipe simply continued. `pipefail`
  matters as much as `errexit`, because nearly everything in a Kaldi recipe
  is a pipeline.
- **`grep` in a `pipefail` step fails the step when it matches nothing.**
  The nightly's summary ran `grep -E '\| *Sum/Avg' "$f" | awk ...`, which
  was fine while every results file was sclite's. The k2 decoder's are not —
  they come from `BenNevis.utils.scoring` — so the grep matched nothing, the
  pipeline failed, `bash -e` aborted, and **a successful recipe reported
  failure twice, including a scheduled run**. `awk '/pattern/ {...}'` treats
  no-match as empty output rather than as an error, which is what a
  best-effort parser wants. The step now also says how many files it
  summarised and how many it could not parse, for the same reason the file
  count exists.
  `tests/recipes/test_nightly_scores.py` lifts both parsers out of the YAML
  and runs them under `set -eo pipefail`, the way
  `tests/recipes/test_decode_faster.py` does with `decode_faster.sh`'s awk —
  a parser reimplemented in the test would have passed while the shipped one
  failed.
  **sclite's last three fields are Err, S.Err and a bar**, so `NF-2` is the
  word error rate and `NF-1` is the *sentence* error rate. Reading the wrong
  one gives 3.4 where the answer is 0.4 — a plausible-looking number, and a
  mistake made once while comparing the two decoders by hand.
- **A comment explaining a measured decision broke the command the
  decision was in, and the nightly died 90 seconds in.** #151 moved the
  training container to `OMP_NUM_THREADS=2` and wrote the measurement up
  beside it -- *between two `-e` flags of the backslash-continued
  `docker run`*. Bash joins a continued line to the next one, so
  `-e WANDB_MODE=disabled \` plus a `#` line is one line whose remainder
  is a comment: the image and `./run.sh` were never passed, docker said
  `'docker run' requires at least 1 argument`, and `bash -e` took the
  step down. Run 46739439399, the scheduled nightly of 1 December, failed
  in **3m44s**, and `decode and compare` then failed its ledger gate
  correctly, having been handed no `exp/` at all -- so two failing jobs,
  one cause, and **neither of them where the cause was**.
  Three things about it are worth more than the backslash.
  **It got through thirteen green checks, because no tier runs the
  nightly's shell.** Tiers 1, 1b and 2 read the workflow as YAML and as
  text; the only thing that executes that `run:` block is the nightly
  itself, which is the job the checks exist to protect and the one they
  cannot reach. A PR can be green and leave `master` unable to run a
  recipe, which is the standing argument for reading a workflow's shell
  in tier 1 rather than trusting a dispatch to find it.
  **The test that read the setting was green throughout, and it is the
  test that exists for exactly this setting.**
  `test_the_two_jobs_differ_on_threads_for_a_measured_reason`, in
  `tests/ci/test_train_probe.py`,
  asserts `OMP_NUM_THREADS=2` by searching the step's **text** -- and the
  text was still there, still a flag away from being a flag. That entry
  already records this test going green while checking something it did
  not claim, when training moved to two threads and the assertion was
  satisfied by the *decode* job; this is the same test failing the same
  way twice, for a different reason. **Reading a value out of a script is
  not evidence that the script passes it**, which is the lesson
  `--position-dependent-phones` taught one stage down and `--compress`
  taught in the feature gate.
  **And the mechanism is the one this file keeps collecting.** `|| exit 1`
  that bound to the `echo`, `| tee` that made a gate unable to fail,
  `grep` under `pipefail` that failed a passing run, `"G.fst" in name`
  matching `LG.fst.txt`, `--compile-fsts` reading as a binary called
  `fsts` -- every one a shell or string detail deciding whether something
  meant anything, and this is the first of them to stop a command
  running at all.
  `tests/ci/test_workflow_shell.py` pins the property the defect broke,
  over every `run:` block of every workflow: **a line ending in a
  backslash must be continued by a command and not by a comment.** The
  detector's two answers are pinned on text written inside the test, so a
  matcher that found nothing could not make it vacuous -- the shape the
  `G.fst` gate needed -- and a paired assertion requires
  `OMP_NUM_THREADS` to appear only as an `-e` flag or inside a comment,
  which is the distinction the text search could not make. Verified both
  ways: reverting the fix fails it at the exact line, and the step run
  against a `docker` stub now receives **20 arguments including the image
  and `./run.sh`** against none before.
  The comment itself is kept, above the command, and says why it lives
  there.
- **A container writing into the workspace writes as root.** The nightly's
  capture step runs in Docker, and anything it creates is root-owned, after
  which a later host-side step cannot write there. That is how the scores
  artefact uploaded empty while the job reported success — the `tar` failed
  with permission denied and a `|| true` swallowed it. Create a directory on
  the runner *before* any container touches it, and do not let a collection
  step hide its own failure: report what it collected, including zero.
- **`make_fbank_pitch.sh` writes compressed archives.** Kaldi's
  `CompressedMatrix` quantises each column to 8 bits under its default
  `kSpeechFeature` scheme, so a 633-frame utterance comes back with under 256
  distinct values per dimension. `kaldiio` decompresses faithfully enough for
  any tolerance comparison, but **not** bit-identically to Kaldi's own
  decompression — which is why the Python CMVN first agreed with
  `apply-cmvn` to 4e-6 rather than exactly, even with Kaldi's algorithm
  reproduced operation for operation. The capture therefore has **Kaldi
  rewrite each archive uncompressed with its own
  `copy-feats --compress=false`** and reads that, so the values are the ones
  Kaldi worked with rather than another decompression of them.
  The **recipe is deliberately unchanged**: making it store features
  uncompressed would alter the inputs to CMVN, hence the statistics, hence
  the WERs, and would invalidate the committed baseline. The round trip is an
  artefact of how the reference is *read*, so the fix belongs in the capture.
  CMVN statistics are read directly, because they are double and never
  compressed — putting them through `copy-feats` would narrow them to float
  and lose the precision the whole normaliser rests on.
  With that in place the Python CMVN is **bit-exact** with `apply-cmvn`, and
  the re-captured features turned out to differ from the old ones by at most
  3.8e-6 — precisely the residual that had been showing up in the output.
- **Bit-exact arithmetic is not the same as a bit-exact pipeline.** The CMVN
  equivalence holds *given identical inputs*. In the live recipe, a Python
  stage would read the compressed `feats.scp` through `kaldiio` and so start
  from values up to 3.8e-6 away from the ones Kaldi used. Replacing a stage
  therefore moves the decompression boundary rather than removing it, and
  the boundary only disappears once feature extraction is Python too and
  owns the storage format. Until then, swapping CMVN into the recipe costs
  about 4e-6 on its inputs — which is inside the documented feature
  tolerance but is **not** nothing, and is a decision rather than a
  detail.
- **Reproduce Kaldi's order of operations, not just its formula.**
  `ApplyCmvn` computes the moments and scale in double, rounds scale and
  offset to float32 as it stores them, then applies them as two separate
  float32 passes rather than one fused affine. Writing the obvious
  `(x - mean) / sqrt(var)` in float64 instead agrees only to about 4e-6.
  Following the original costs nothing and removes a needless source of
  divergence, so there is no reason not to.
- **An exact artefact over a megabyte records its digest and not its bytes.**
  mini-librispeech's `TLG.fst` is **334MB** as text against yesno's 20KB,
  because it carries a 200k-word lexicon and a real 3-gram model; the first
  capture of it came to 606MB, almost all FSTs. Since an exact artefact is
  compared *by digest*, the content is not needed to answer whether a
  replacement reproduces it — only to see how it differs when it does not.
  Those entries are listed in the manifest's `large`, so a deliberately
  absent file can be told from a lost one.
  **It had been written here that the uploaded workflow artefact keeps
  the bytes for ninety days. It does not.** `store_exact` returns before
  writing the file, so a `large` artefact's content is never put on disc
  at all and the uploaded artefact has no more of it than the committed
  capture does -- the digest and the shape are the whole record. This was
  found by downloading a reference artefact to inspect Kaldi's `LG.fst`
  and finding `graph/ctc/` held only `tokens.txt` and `k2/`. It is the
  third invented reassurance found in this file, after the cache example
  and the lost-runner log buffer, and the pattern in all three is the
  same: the claim was the part of the entry nobody would check. If the
  bytes are wanted, `fstprint` them in the job that has them.
  Content is only ever needed for a
  *tolerance* comparison, which is why the feature matrices are stored whole
  and the FSTs are not.
  A **symbol table is kept whole however large it is**, because it is an
  *input* to a replacement rather than an output of one: `words.txt` fixes
  the integer labels every FST in the directory is written against, so a
  Python `arpa2fst` cannot be driven at all without it. mini-librispeech's
  is 3.0MB — over the threshold and nothing like the 334MB the threshold
  exists for. Same rule as recording both sides of CMVN.
  **`utt2spk` is still missing, which is the fourth time.** Comparing CMVN
  *values* on a corpus needs to know which speaker's statistics apply to
  which utterance, and the capture records the statistics without the
  mapping. mini-librispeech's speaker happens to be the utterance id minus
  its last hyphen-separated field, but that is a LibriSpeech convention
  rather than a guarantee — yesno's is `global` for all sixty. So the
  committed mini-librispeech reference gates its *structure* and its
  digests, not its CMVN arithmetic; that arithmetic is already bit-exact on
  yesno and is independent of the sample rate, so the gap is a confirmation
  deferred rather than a question open. Add `utt2spk` to the next capture.
  The same rule puts **`prepare_lang.sh`'s dictionary in the capture**, under
  `dict/` so an input cannot be mistaken for an output. That gap was found
  by writing a Python `L.fst` and discovering the only lexicon available to
  check it against was yesno's four words.
- **The capture records both sides of CMVN.** `raw/` is `feats.scp` as the
  feature extractor wrote it; `features/` is `feats.cmvn.scp` after
  normalisation. The first captures held only the second, which was no use
  for verifying a replacement for either stage — there was no input to drive
  it with. **Any stage being replaced needs its input captured as well as its
  output**, and that is worth checking before writing the replacement rather
  than after.
- **The reference capture needs `fstprint`, and will not pretend otherwise.**
  It is in the image but only on the PATH a recipe's `path.sh` builds, and
  `tests/reference/capture.py` is invoked directly — so the first two real
  captures contained no FSTs at all and said nothing about it. It now looks
  under `$KALDI_ROOT/tools/openfst/bin` as well, and **fails** rather than
  producing a capture without the lexicon and graph FSTs, since those are
  what a Python `prepare_lang.sh` would be compared against.
  `--allow-no-fstprint` is the deliberate escape.
- **The yesno split is 31/29 on purpose, not 30/30.** The corpus tarball
  holds `README` and `README~` beside the sixty waves, and `prepare_data.sh`
  used to list the directory unfiltered. Under `LC_ALL=C` digits sort before
  `R`, so both landed in the test half of a 62-entry list; feature extraction
  failed on them, Kaldi warned *"Probably a serious error"*, `fix_data_dir.sh`
  dropped them, and the test set was 29 while claiming 31. **A real audio
  failure would have looked identical.** The list is filtered now, and the
  split count is stated as 31 rather than left to halving, because halving 60
  gives 30/30 and moves one utterance across — which would make the published
  WERs in the recipe's README no longer comparable. `tests/golden/wer/yesno.json`
  records the counts and tier 3 asserts them, so the split cannot drift
  unnoticed.
- **A back-off FST's shortest path can be cheaper than the ARPA back-off
  score, and `arpa2fst`'s output does this too.** Backing off early can cost
  less than the correct higher-order arc plus the price of leaving the state
  it leads to. Measured on mini-librispeech's own 3-gram: Kaldi's committed
  `G.fst` scores *OR APPEARED MONGS* at 37.7573 against the back-off rule's
  39.8078, and the Python construction reproduces that same 37.7573. So the
  rule in `BenNevis.lm.arpa` is the oracle for **arc weights**, not for
  **path totals**, and `G.fst` is checked against Kaldi's FST rather than
  against the rule. The one-sided bound does hold unconditionally — the rule
  describes a real path, so the cheapest path cannot cost more. Where the
  two agree is *not* characterisable: on a small model `A B` agrees while
  `A B C` does not, and it turns on the whole path's arithmetic rather than
  on which n-grams are present. Two hypotheses were wrong before this was
  understood: that it needed unrealistic back-off weights (it happens on the
  real pruned 3-gram), and that proper discounting prevents it (it does not).
- **Give an n-gram history a state only if something extends it.** The
  obvious rule — a state per entry below the highest order — gives
  **1,162,307** states for mini-librispeech's 3-gram against `arpa2fst`'s
  249,532. The FST is functionally the same, since the extra states carry
  nothing but a back-off arc, but it is 4.7 times the size and gets composed
  and determinised into a `TLG` that is already 334MB. With the pruning the
  Python build comes to 249,863 states and the same 68,639 final states.
- **OpenFST's text format takes the start state from the first line's
  source.** Kaldi's `G.fst` for mini-librispeech begins at state **2**, not
  0, so reading it as though it began at 0 adds that state's back-off weight
  — 2.2265 nats — to every sentence and makes a correct FST look wrong.
  The same trap in reverse: the *lowest numbered* state is the unigram
  state, so inferring a start state from the arcs silently scores every
  sentence as though it had no beginning. A unigram model cannot tell the
  difference, so yesno agrees either way and every higher order does not.
- **ARPA files mix tabs and spaces within a line.** LibriSpeech's 3-gram
  writes a tab after the log probability and *spaces* between the words, so
  splitting on tab when a tab is present reads `-1.486134\t<UNK> </s>` as a
  malformed two-field bigram. Split on any whitespace: ARPA words cannot
  contain it. Found by the real 13MB model and by nothing smaller.
- **Shell text processing is dialect-dependent, and was relied on.**
  `prepare_topo.sh` selected disambiguation symbols with `grep "#[^\d]"`,
  which picks out `#0` only where `\d` inside a bracket expression means the
  literal characters `\` and `d`. That is POSIX, but under `ugrep` or
  `grep -P` it is a digit class, the pattern stops matching, and the token
  table silently comes out as `#0_0`, `#0_1`. Prefer Python for anything that
  parses a symbol table.
- **`actions/cache` does not save when the job fails.** Its post step is
  `post-if: success()`, so the combined action caches nothing from a run
  that got the corpus and then died in training — and the retry pays for
  the download again, which is the one case a corpus cache is for. The
  split `actions/cache/restore` and `actions/cache/save` pair with
  `if: always()` on the save is the way round it, at the cost of a path
  list and a key written twice; `tests/recipes/test_nightly_cache.py`
  checks the two copies agree, since a pair that drifts restores one set of
  files and stores another and looks exactly like a cache that keeps
  missing. Nothing saves when the runner itself is lost, which is a limit
  of the mechanism rather than something the split pair fixes.
  **It had been written here that this is how run 45202289714 lost 1.2GiB
  of mini-librispeech download. That is wrong**: #57 added these steps at
  18:52 on 23 November and that run was created at 15:10, so it had no
  cache steps at all and there was nothing for a lost runner to take with
  it. The limit is real and the example was invented to illustrate it —
  which is the more useful lesson, since an illustration is exactly the
  part of an entry nobody checks.
  The first run that could use the cache was 45293910683, and it **missed**,
  paying 73 minutes to re-download at 68 KB/s from openslr before saving
  1,647MiB under `mini-librispeech-corpus-v1`. That miss was unavoidable —
  there was no entry yet — but the step still reported **success**, because
  `actions/cache/restore` succeeds on a miss and only `cache-hit` says
  otherwise. So a green restore step is not evidence the corpus came from
  the cache, and the download in the log is the only thing that settles
  it.
- **"The hosted runner lost communication with the server" is an
  annotation, not a log line.** `gh run view --log` does not contain it at
  all; the only place it appears is the check-run's annotations, which is
  the first thing to read when a job fails with nothing in its log —
  `gh api repos/<owner>/<repo>/check-runs/<job-id>/annotations`. The job
  carries the same story in its shape: a lost runner leaves `Run the
  recipe` with `completed_at: null`, every later step never started, and a
  `conclusion` the steps themselves do not account for.
  **A ceiling cancellation has the opposite shape, and that is the cheap
  way to tell them apart.** Run 45715720923 shows it: `Run the recipe`
  `cancelled` with a real `completed_at`, the elapsed time within two
  minutes of the configured ceiling, and **every later step run and
  succeeded** -- the capture, the graph comparison and both uploads. So
  `gh run view --json jobs` settles which of the two happened without
  reading a log or an annotation, and a ceiling cancellation still yields
  its artefacts while a lost runner yields nothing.
- **It is the *live* job log that is limited to about 2MB, not the finished
  one — and `wget`'s progress dots will spend that limit before a recipe
  starts.** This was recorded wrongly here twice before it was measured
  properly, so the measurements are the entry:

  | Log | Bytes | Lines | Ends at |
  | --- | --- | --- | --- |
  | run 45202289714 attempt 1, runner lost | 2,117,576 | 20,397 | mid-download, 56% |
  | attempt 2 while in progress | 2,117,517 | 20,293 | mid-download, 55% |
  | attempt 2 once completed (cancelled) | 3,009,128 | 28,812 | the end of the job |

  The first two agree to 59 bytes because both are the live buffer. A
  **completed** job — cancelled at its timeout included — serves the
  whole log: that 3MB one holds every stage, all twelve epoch lines and
  24,879 dot lines.

  **A lost runner does not reliably leave even the buffer, and this entry
  used to claim it did.** Run 45474590201 was lost at 3h36m and serves
  *nothing*: `gh run view --log` says `log not
  found` and the job log API returns `BlobNotFound`. An in-progress job
  can be the same — that run returned `BlobNotFound` while it was
  running, where 45202289714 served 2.1MB. So log availability is **not
  guaranteed at any point before a job completes**, and the claim that
  "the buffer is all that survives" was read here as a guarantee and
  acted on. That run cost three and a half hours and produced no readings
  at all, because the memory lines go to the job log and to the tee'd
  artefact and a lost runner takes both. **Anything a run must yield has
  to survive the runner being lost, which in practice means a shorter
  run**, not a better log.

  Two consequences, and the second is the one that was got wrong.
  **A log that stops mid-step says nothing about when the job stopped**, so
  reading that silence as a hang is a mistake — it was offered here as a
  symptom of the lost runner when the sufficient evidence was always the
  annotation, and it also meant that for three hours "still training" could
  not be told from "hung" while a run was in flight. And **the fix for that
  is the meter, not the tee**: `WGETRC` pointing at `.github/wgetrc`
  coarsens the dots to `dot:giga`, a line per 50MiB rather than per 50KiB,
  which turns 24,879 lines into about 25 and so fits a whole recipe inside
  the live buffer, keeping the transfer rate that showed openslr taking 25
  minutes over what usually takes 4. The tee to `artefacts/recipe.log` is
  worth its two lines but was oversold when it landed: a completed log
  already has everything, and a lost runner takes the tee'd file with it.
  What it actually buys is a searchable 90-day artefact that outlives log
  retention.
  Neither `quiet = on` nor `verbose = off` belongs in that file — the first
  drops the errors, the second drops the rate — and
  `tests/recipes/test_nightly_logging.py` forbids both, checks the tee
  lands under `artefacts/`, and checks an `always()` upload collects it.

- **mini-librispeech's stages 0 and 1 are Python, and with them no recipe
  on the training path needs Kaldi at all.** The four scripts it still
  took from the checkout are replaced, and
  `egs/mini_librispeech/asr/local` is a **real directory** rather than a
  symlink into `tools/kaldi/egs/mini_librispeech/s5/local` -- which is
  the change that makes the rest reachable, since two of the four were
  themselves symlinks on to `egs/librispeech/s5/local/`.
  `local/download.py` replaces `download_and_untar.sh` and
  `download_lm.sh`, `local/data_prep.py` replaces `data_prep.sh` and with
  it `utils/utt2spk_to_spk2utt.pl` and `utils/validate_data_dir.sh`, and
  `local/prepare_dict.py` replaces stages 3 and 4 of `prepare_dict.sh` --
  which is all the recipe ever ran, `--stage 3` having always skipped the
  Sequitur and Subversion half.
  Verified by **running the chain** rather than by reasoning about it: a
  synthetic LibriSpeech-shaped part through `data_prep.py`,
  `prepare_dict.py` and `prepare-lang` to a valid language directory,
  with no Kaldi, which is `TestTheChainReachesALanguageDirectory`.
  **It downloads 21MB of language model where Kaldi downloaded 815MB, and
  that is the point rather than a liberty.** Kaldi fetches three n-grams
  and symlinks them to `lm_tglarge`, `lm_tgmed` and `lm_tgsmall`; this
  recipe reads **`tgsmall` alone**, `run/format_lm.sh --suffix tgsmall`
  being the only consumer -- and `format_lm.sh` had already dropped the
  `tgmed` graph `format_lms.sh` built because nothing read it. So 793MB
  of the 815MB was fetched, cached and never opened: over three hours at
  the 68 KB/s openslr has been measured at, and 793MB of a 10GB Actions
  cache budget the corpus caches already compete for. `--all-lms`
  restores Kaldi's behaviour. The test asserts the premise against
  `run.sh` rather than restating it, so a stage that ever reads `tgmed`
  fails it.
  Four of the rules it reproduces decide numbers and none is guessable
  from the output.
  **The speaker is the chapter, not the reader.** Kaldi's own comment
  says why -- "we want e.g. the CMVN to be calculated per-chapter" -- so
  a per-reader `utt2spk` would pool statistics across chapters and move
  every WER, while producing a data directory that looks perfectly well
  formed. `spk2gender` is per-chapter for the same reason.
  **Readers and chapters sort as bytes.** Under `LC_ALL=C` that is 1034,
  1272, 19 and chapter 100 before chapter 2 -- lexicographic, not
  numeric, on names that are all digits. The fixture uses exactly those
  readers so the two orders differ; one that could not tell them apart
  would be the same defect as a fixture with no `spk2gender`.
  **`utt2spk` comes from the transcript and `wav.scp` from the audio**,
  so a `.flac` with no transcript line lands in one and not the other.
  That asymmetry is reproduced rather than tidied, because the mismatch
  is *meant* to be resolved by `fix_data_dir.py`, and resolving it
  earlier would hide a corpus problem Kaldi surfaces.
  **`nonsilence_phones.txt` lists a base phone no pronunciation uses.**
  Kaldi's awk prints each phone *and* its digit-stripped form, so the
  grouped set holds a bare `AA` that appears in no entry, and the file
  reads `AA AA0 AA1 AA2`. Emitting only the phones that occur gives a
  `phones.txt` shorter by one entry per stressed base, which **renumbers
  every phone** and invalidates every checkpoint and FST built against
  it. Each line also ends in a space, because the Perl appends `"$_ "`
  per member, and that reaches `phones.txt` through `prepare-lang`.
  One file is deliberately *not* faithful. `extra_questions.txt` is
  sorted here and is not in Kaldi, which prints `values %q` from a Perl
  hash -- the irreproducibility `capture.py` already works around by
  sorting before storing and digesting. Nothing in this project reads it,
  so it changes no number; it is written at all because the dictionary
  directory is both a captured artefact and an input to `prepare-lang`,
  and sorting at the source is better than a reader that tolerates
  disorder.
  **What is left of Kaldi is the decoding lane alone**: `prepare_graph.sh`
  with `fsttablecompose` and the rest, `decode_faster.sh`, and the
  `utils/` and `steps/` symlinks those use. Training reads none of it.
  The one non-Python dependency that remains on the training path is the
  **`flac` binary**, because `wav.scp` holds `flac -c -d -s ... |` as
  Kaldi wrote it. Decoding FLAC natively would remove it -- `libsndfile`
  handles the format -- but that rewrites `wav.scp`, so it is a separate
  measured decision of the same kind as writing features uncompressed.
  **And it broke tier 1 on Windows, with the reason already written in
  this file.** `test_the_scripts_are_executable` read
  `st_mode & S_IXUSR` off the working tree, and a Windows checkout
  reports mode 100666 for every file -- so all three cases failed there
  and passed everywhere else. The `bash` probe entry above already says
  `os.access(..., os.X_OK)` "is meaningless there because there is no
  execute bit", which is the same fact about the same platform, and the
  test was written against the working tree regardless. That is the
  second time this session a hazard recorded in this file was not applied
  when it mattered, after `spk2gender`.
  The fix is also the better test: the mode is read from **git's index**
  with `git ls-files -s`, because what decides whether a recipe runs is
  the mode a fresh clone gets on the Linux or macOS machine that runs it,
  and that is what git records rather than what any one checkout
  reports. **A property that one platform cannot represent should be
  asserted where it is stored, not where it is used.**
  And a mutation survived the first version of these tests, in the
  familiar shape: the test asserted that `NEEDED_LM_FILES` holds the
  three files the recipe reads, which says nothing about whether `main`
  *uses* it. A `main` that fetched all five passed every other test in
  the class. **Same lesson as checking a recipe passes a flag without
  checking the script forwards it** -- the test that catches it drives
  `main` and records which names it asked for.

- **The nightly feature gate failed on a healthy run, and the gate was
  wrong rather than the features.** Run 46166589174's first numbers --
  the `--compress` fix having finally let it compute any -- were a
  **0.471 maximum with an 8.1e-05 mean over 58 million values** against a
  0.06 tolerance. A mean four orders of magnitude below the maximum is a
  handful of outliers, not arithmetic, and the gate's own comment named
  the premise: "both sides are quantised to the same 8-bit grid … a step
  is about 0.05".
  **Kaldi's grid is piecewise linear, not uniform.** From
  `compressed-matrix.cc`, `kSpeechFeature` stores four per-column
  percentiles and `FloatToChar` maps `[p0, p25)` to codes 0..64,
  `[p25, p75)` to 64..192 and `[p75, p100]` to 192..255 -- 128 codes for
  the middle half and 64 for each tail. So the step is
  `(p75 - p25) / 128` in the middle, which **is** about 0.05 for a
  log-mel column and is where that tolerance came from, and
  `(p25 - p0) / 64` at the bottom. Simulated on a log-mel-shaped column,
  one column's steps run from **0.011 to 12.6** -- a thousandfold spread,
  so no single tolerance can express "one grid step".
  So the gate now measures the difference **in local steps**, recovering
  the grid from the data because the header is not in the archive: the
  distinct values of a column are the grid points it used. It counts
  elements differing by more than 1.5 local steps and fails on the
  **rate**, not the value. The margin over one step is for the estimator
  rather than the physics -- each side's header comes from its own
  percentiles -- and it is not delicate: a genuine single-code flip
  measures **1.01 steps** where a systematic 0.3-nat error measures
  **26.7**.
  **The statistics comparison was confounded and is now decoupled.** It
  compared our statistics-from-our-archive against Kaldi's-from-Kaldi's
  at 1e-12 relative, so it measured the filterbank's tail quantisation a
  second time and reported 1.4e-05 as a CMVN failure. Both accumulators
  are driven by **Kaldi's own feature archive** now, which isolates the
  arithmetic that is documented bit-exact, so the bound stays tight
  instead of being widened to accommodate a difference that was never
  CMVN's. **Widening a tolerance to accommodate a confound is the same
  error as raising `max_wer` to make a run pass**; the fix is to remove
  the confound.
  What the gate cannot see is stated in its docstring and asserted by a
  test, because it is a real limit: an error **smaller than one local
  step**. A systematic 0.01-nat shift measures 0.89 steps and passes.
  That is inherent to comparing two 8-bit archives, and it is the
  standing argument for the uncompressed reference this file already
  names as owed.
  The lesson is one this file has recorded from the other direction and
  then repeated: the "1.2% residual" was chased through six properly
  refuted hypotheses before turning out to be 8-bit compression, and the
  gate written afterwards was built on a description of that same
  compression that said "uniform". **Reading the scheme's source is what
  settled it both times**, and `tests/reference/test_compare_features.py`
  now reimplements `FloatToChar` and `CharToFloat` from it rather than
  trusting a description, which is what makes a code flip and a real
  error distinguishable at all.

- **`tests/golden/wer/mini_librispeech.json` was a gate no run had ever
  read, which is the third time a corpus path as a module constant has
  left committed data unread.** `tests/recipes/test_yesno.py` resolves
  its recipe from `BENNEVIS_YESNO_DIR` defaulting to `egs/yesno/asr`, and
  its ledger path is a module constant -- so on a mini-librispeech
  nightly every one of its tests skipped. Run 46166589174 reported
  **196 skipped, 1961 deselected** and a 47.21% WER that nothing
  compared with the 48.6% its ledger allows.
  The same shape as `test_against_reference.py`, which needed
  `test_corpora.py` written beside it to discover captures, and
  `test_ledger.py`, which had to glob `tests/golden/wer/*.json` for the
  same reason. So `tests/recipes/test_recipe_wer.py` discovers ledgers
  rather than listing them, and committing one is enough to gate a
  corpus.
  **A skip is a failure when the workflow says it ran that recipe.** The
  defect being fixed is a silent skip, so the nightly passes
  `BENNEVIS_RECIPE` into the container and the matching ledger becomes
  mandatory; without the variable every ledger is optional, which is
  what a developer running one corpus wants. The wiring is pinned in
  tier 1 and mutation-verified, because an unasserted call site is how
  the original defect persisted -- the same reason
  `test_stage2_wiring.py` exists, which found `run/make_fbank.py` had no
  execute bit on its first run.
  Verified against the real artefact rather than reasoned about: the
  run's own `exp/` tree copied in, the gate scores 47.21% against the
  48.6% ceiling and passes. **That is also how a defect in the new test
  was found** -- `read_trn` returns a list of words per utterance and the
  word-count check called `.split()` on it, which no amount of reading
  would have shown and one run against real output did.

- **Decoding no longer costs a training run, and the checkpoint is a
  release asset.** Every decoding measurement in this file had to be
  bought with training first, and four of those runs were cancelled at
  the ceiling *after* paying for it: 45202289714 with only stage 10
  outstanding, 45511013199 with 900 of 1,089 utterances decoded,
  45715720923 with 600, and 46547870718 after four epochs at 75.7
  minutes each. A mini-librispeech epoch is 20 to 76 minutes and the
  spread is the runner's, so **whether the decode fits is decided by
  which machine GitHub hands out** -- which is not a property any amount
  of decoder work can improve.
  `models/mini-librispeech-ctc-ep8` hosts run 46313131471's `best.pt`:
  epoch 8 of 9, step 7,152, validation **1.8480612204191**, the **47.52%**
  reading in the ledger, sha256 `7848d063…`. Verified to download
  unauthenticated with a matching digest, so CI and Kaggle both reach it
  with a plain `curl`. The CI artefact it came from expired six days
  later, which is the reason a release and not an artefact: `checkpoints`
  is retained for **seven days**, not ninety.
  The nightly takes `checkpoint_url` and `checkpoint_exp`. With a URL the
  `train` job is skipped **at the job** rather than by an early `exit 0`
  in a step -- that would still pay for the image pull and the 458MiB
  corpus download, measured at 68 KB/s from openslr, so a decode-only run
  would cost most of an hour before decoding anything. `decode` is
  `always()`, so it runs regardless, and its image falls back to the tag,
  which is sound here because there is no training half to straddle.
  **Three guards on the download, and each catches what the others
  cannot**, because the failure to defend against is not a dead URL but a
  live one serving the wrong thing. Without `--fail`, curl writes the
  error page to `best.pt` and **exits 0**; the placement step copies it
  and torch fails minutes later inside stage 6 with an unpickling error
  that names nothing. So: `--fail` for the status, a size floor for a
  small 200, and `zipfile.is_zipfile` for a body of the right size that
  is not a checkpoint -- `is_zipfile` because a torch checkpoint is a zip
  archive and that job has no torch outside the container. All three were
  exercised against real servers rather than reasoned about: a 404 on
  github.com exits 56, a 200 serving 16 bytes trips the floor, and a 200
  serving 2MB of non-zip trips the zip check.
  **And the lane's own first dispatch never started**, which is the
  gate testing the gate for the fourth time in this file. One
  concurrency group for the whole workflow serialises every dispatch
  behind whatever is running, and a training run holds it for hours -- so
  run 46765622704 sat `pending` with **no jobs at all** behind a yesno
  nightly, which is exactly the wait this lane exists to remove. The
  group is now `<workflow>-decode` or `<workflow>-train` on whether
  `checkpoint_url` is set, and the two do not compete for anything: a
  decode-only run skips `train`, finishes in about twenty minutes, and
  reads the corpus cache rather than writing it. `cancel-in-progress`
  stays false in both, because a decode twenty minutes in has already
  paid for the corpus and the graphs.
  Two details of that are worth keeping. **A folded YAML scalar keeps
  the newline when its continuation line is *more* indented**, and an
  expression with a newline in it is not one GitHub will evaluate -- the
  first attempt at this had exactly that and `yaml.safe_load` is what
  showed it, before a push would have. And **a regression here fails
  nothing**: the run still succeeds, it just waits, which is
  indistinguishable from a busy runner pool, so it is pinned by a test
  rather than left to be noticed.
  **What this buys is not speed but comparability.** The model does not
  move between runs, so two decoder measurements differ in the decoder --
  which is the thing every entry above had to argue for instead of
  construct. It also pins the acoustic regime: a 47.52% model has flat
  posteriors, the search costs 11x more as posteriors flatten, and the
  figures taken on calibrated synthetic acoustics were optimistic by 2.5
  to 4x for exactly that reason.
  `tests/recipes/test_decode_from_a_checkpoint.py` pins the four ways it
  could silently decode the wrong thing, all six mutations caught --
  including the two that would decode *nothing* and report success: a
  `continue-on-error` on the download, and a layout the placement step's
  `artefacts/checkpoints/*/best.pt` glob does not match.
- **The recipe needs no OpenFST in any stage, and that is a run rather
  than an argument.** Run 48415011492 decoded mini-librispeech with
  **22 OpenFST binaries and `decode-faster` replaced by stubs that log
  and exit 1**, at the paths `readlink -f` resolves inside the image,
  and scored **30.35%** -- the ledger anchor of the day to the digit,
  since superseded by the 60-epoch reading at 30.05%, 4,196
  substitutions, 1,579 deletions, 337 insertions -- then aligned all
  1,089 utterances. `.github/shadow-openfst.sh` refuses if it shadowed
  nothing, so a run that found no binaries cannot read as a pass, and
  the verdict step fails on any stub's log line rather than on the
  recipe's exit code.
  **One invocation covers every stage**, `--skip_stages 5` taking the
  training out of the middle; it was two, `--stop_stage 4` and
  `--stage 6`, because a range cannot skip the middle -- see the
  `--skip_stages` entry below. The ordinary decode step stands aside
  for a proof run, or the preparation would have happened earlier with
  the real binaries and the proof would have covered stages it had not
  run.
  **`PATH` shadowing would have proved nothing, and that is measured.**
  `path.sh` *prepends* `$KALDI_ROOT/tools/openfst/bin`, so a stub ahead
  on `PATH` is overridden the moment a recipe sources it. Replacing the
  files is therefore the only honest form. Two false starts are worth
  recording because each showed the stub winning and would have been
  read as "`PATH` is fine": `KALDI_ROOT` is assigned **unconditionally
  inside** `path.sh`, so exporting it beforehand does nothing, and
  without `tools/config/common_path.sh` the script takes its no-Kaldi
  branch and never prepends at all. The test builds a tree satisfying
  the real condition and sources the real file.
  **What made the preparation reachable was ours rather than Kaldi's.**
  Stages 1 and 3 took `--compile-fsts auto`, which decides by
  `shutil.which` -- so a stub read as "OpenFST is available" and `auto`
  would try to compile and be refused, failing the run on the detection
  rather than on the claim. But `L.fst`, `L_disambig.fst` and `T.fst`
  have **exactly one consumer**, `run/prepare_graph.sh`, which *is*
  Kaldi's lane: training reads `k2/L.fst.txt`, the decode builds its
  graph in k2, and `Lang`'s `fstprint` fallback is reached only when
  `k2/L.fst.txt` is absent, which stage 3's `--lexicon` prevents. So
  `auto` was compiling work nothing reads whenever the binaries
  happened to be installed. `compile_fsts` follows `kaldi_decode` now.
  **The proof found two defects before it found anything about
  OpenFST, and neither was findable by a test.** Stage 9 aligned a
  directory stage 10 writes, so it ran before its input existed; and
  `decode_k2.py` wrote only `hyp.wrd.trn` while `run/align.sh` reads
  `hyp.wrd.txt`, so **our decode's output had never been alignable** --
  which is the real reason stage 9 pointed at Kaldi's hypothesis from
  the start. Every test of this recipe reads shell as *text*, and the
  text says neither which stage writes a directory nor which files a
  stage consumes. Two runs were needed, one for each. That is the
  argument for a proof that **runs** the recipe over one that reads it,
  and it is the fourth time in this file that a new gate's first runs
  tested the gate.
  **What is left of Kaldi is its own lane, off by default**:
  `prepare_graph.sh`, `decode_faster.sh`, and stages 4, 7 and 11, each
  of which announces itself skipped. The one non-Python dependency on
  the training path is the **`flac` binary**, because `wav.scp` holds
  `flac -c -d -s ... |` as Kaldi wrote it.

- **The nightly is two jobs now, and the reason is arithmetic rather than
  tidiness.** One job with a 350-minute ceiling covered data preparation,
  training, decoding and alignment, and that ceiling was reached or nearly
  reached four times: run 45202289714 cancelled with only stage 10
  outstanding, 45511013199 with 900 of 1,089 utterances decoded,
  45715720923 with 600, and 46166589174 finished with **25 minutes to
  spare**. Two of those lost the decoder comparison the run existed to
  make, *after* paying for the training that produced it.
  The cause is structural. A mini-librispeech epoch costs 20 to 36
  minutes with no predictor -- the vendor theory above was tested and
  refuted -- so eight epochs is 160 to 288 minutes and whether the decode
  fits afterwards depends on which machine GitHub hands out. **A longer
  ceiling cannot fix that**, because a hosted runner stops at six hours.
  So `train` runs stages 0 to 5 and `decode` picks up from the
  checkpoint, each with its own budget: 330 minutes and 120.
  **`decode` rebuilds stages 0 to 4 for itself**, which costs about five
  minutes, rather than having the features and the 43-million-arc graph
  shipped between jobs. One artefact crosses the boundary --
  `exp/<model>-<topo>/checkpoints/best.pt`, which is the only thing
  stages 6 onward read from training. It is copied with `cp -L`, because
  `best.pt` is a symlink where the platform allows one and a link would
  arrive dangling on a path that looks right.
  **What makes the rebuild sound is `--dither=0`.** The filterbank and
  the CMVN statistics are then deterministic, so the features `decode`
  computes are the ones training saw. With Kaldi's default dither of 1.0
  they are not -- two draws differ by 0.045 mean and 2.59 max in the
  log-mel domain on yesno -- and the decode would normalise against
  different statistics than training, quietly, with no symptom but a
  worse WER. This file already called that setting "a precondition rather
  than a tuning choice" for the feature comparison; the split is a second
  reason, and `test_nightly_split.py` fails if either recipe turns it on.
  **`decode` is `always()`, and that is the point rather than a detail.**
  The three comparison gates need only stages 0 to 4, and each is
  `always()` "because the graphs are built in stage 4 and a run that died
  in training still has graphs worth comparing" -- which was only half
  true while they lived in the job that trains, since a job cancelled at
  its ceiling never reached them. They now run in a job that takes well
  under an hour and runs whatever training did, so a lost training run
  costs the WER and keeps the lexicon, feature and graph comparisons. The
  checkpoint download is `continue-on-error` and stages 6 to 10 are
  skipped when nothing arrived.
  Two things the split broke that are worth knowing about.
  **Six test files navigated the workflow by a job name or by there being
  one job**, four of them with `(job,) = workflow["jobs"].values()` and
  two with `jobs["recipe"]`, and 49 tests failed at once. That is the
  **loud** way for a hardcoded job name to fail, and the better of the
  two: the quiet way is the one `test_recipe_wer.py` exists for, still
  finding something and checking less than before. They flatten every
  job's steps now, since each finds its step by name and which job holds
  it is not its subject.
  **A dispatch with `stage: 6` would have handed `run.sh`
  `--stage 6 --stop_stage 5`**, which it refuses -- correctly, because an
  inverted range that exited 0 having done nothing is indistinguishable
  from success in CI. The refusal is right and the job must not ask the
  question, so `train` exits 0 with a message when `STAGE` is past 5.
  The preamble is shared by duplication rather than by a composite
  action, so `test_nightly_split.py` asserts the eight shared steps are
  **identical** between the jobs and `test_nightly_cache.py` does the
  same for the cache steps -- a drifted copy would have one job pulling a
  different image from the other, and the comparison would then be
  against the wrong Kaldi. The memory sampler *is* shared, as
  `.github/sample-memory.sh`, because both halves have been SIGKILLed and
  two inline copies is how the two come to record different things.

- **And the `decode` job invokes the recipe once now, which retires a
  defect class rather than another instance of it.** It invoked it
  twice -- `--stop_stage 4` to prepare the data, the lexicon, the
  language directories and Kaldi's graphs, then `--stage 6` to predict,
  decode, align and score -- because `--stage`/`--stop_stage` is a
  **range** and stage 5 is the training this job exists not to do. So
  every flag had to reach both calls, and three did not, each one
  landing past the comment the previous fix had left above the command:
  `--lm` built the tgsmall graph while the decode asked for the tgmed
  one (run 47206266867, dead on `data/lang_test_tgmed_ctc/words.txt`),
  `--kaldi_decode` gates stage 4 and reached the decode alone (dead on
  that directory's `TLG.fst`), and `--topos` gates stages 3 and 4 and
  reached the decode alone (runs 48484539289 and 48487050836, dead on
  `data/lang_mmictc/words.txt`).
  **`BenNevis/run/stage.sh` is what makes one call possible**:
  `--skip_stages`, a list taken out of the range, and `want_stage`, the
  predicate every stage guard of the two converted recipes is written
  against in place of the two comparisons. `--skip_stages 5` is then
  "every stage but the training", which a range cannot say. It is
  sourced rather than copied per recipe, because two implementations of
  one selector is how the two come to disagree -- and the inverted-range
  refusal moved into it with them.
  Three decisions in it.
  **An entry that would skip nothing is refused rather than ignored**,
  because the failure to protect against is a typo: `--skip_stages 50`
  for 5 skips nothing, and what it does not skip is hours of training.
  Non-numeric is refused for the same reason, and a refusal runs no
  stage at all.
  **The one thing still allowed to branch is the range**, on one
  condition: with no checkpoint the job passes `--stop_stage 4` and
  stops, because the comparison gates read what stage 4 builds and are
  the whole reason the job is `always()`. That is the branch the old
  arrangement expressed by skipping its second step.
  **And the derived test that caught the shape is gone, deliberately.**
  It read each flag's gated stages out of `run.sh` and required a flag
  gating stage 4 or earlier to reach both calls -- a good gate, and the
  third instance went past it anyway, because its own exemption list
  named `--topos`. What replaces it is structural: the decode job
  invokes `run.sh` **exactly once**, asserted in two files, so the split
  cannot come back silently. Retiring a gate because the structure it
  checked is gone is this file's own rule; retiring one because it has
  become inconvenient is the thing that rule forbids.
  One coupling is worth the test it has:
  `--skip_stages 5` is a stage *number*, so it is only the training
  while 5 is what the recipes number training.
  `test_the_stage_it_skips_is_the_training_stage` reads the number out
  of the workflow and the label out of both recipes, because a
  renumbering would otherwise leave the nightly skipping a preparation
  stage and training for hours.
  The same collapse applies to `.github/no-openfst-run.sh`, which had
  the two calls for the same reason and now has one.

- **The split nightly's first run worked, and the one failure was the
  feature gate's remaining premise.** Run 46199807254, yesno, two jobs:
  `train` succeeded, `decode and compare` ran as its own job, the
  checkpoint crossed between them and the decode half did its work. So
  the split is confirmed by a run rather than only by tests.
  **The grid-step rewrite is vindicated by the same run.** Both feature
  comparisons passed with **0 of 1,412,080 elements** past 1.5 local
  steps and a worst case of **exactly 1.00 steps** -- the boundary-flip
  signature -- while the raw absolute maxima were **0.267** and 0.111,
  either of which the old flat 0.06 tolerance would have failed. And
  `our archive is exactly BenNevis.utils.cmvn.apply of our own features
  (0.000e+00)`, so the features `decode` rebuilds are sound.
  What failed was the pair of tolerances left tight on the premise that
  **identical inputs give bit-identical statistics**: 3.555e-08 relative
  against 1e-12, and 9.537e-07 against exact. That premise is wrong, and
  the number says so before the source does -- 3.6e-08 is float32
  epsilon territory (1.19e-07), not float64's (2.22e-16).
  **Kaldi squares in float32.** From `transform/cmvn.cc`:

  ```c++
  const BaseFloat *__restrict__ feats_ptr = feats.Data();
  *mean_ptr += *feats_ptr * weight;
  *var_ptr  += *feats_ptr * *feats_ptr * weight;
  ```

  `feats_ptr` and `weight` are both `BaseFloat`, so the square is
  computed in single precision and the **rounded** product is added to a
  double, where `BenNevis.utils.cmvn._as_matrix` upcasts to float64
  first. Two consequences follow exactly: the **mean is unaffected**,
  because multiplying by `1.0f` is exact, and only the **second moment**
  differs -- which is precisely where the variance and hence the scale
  come from, amplified on the way through `1/sqrt(var)` by the
  cancellation in `E[x^2] - E[x]^2`.
  **Ours is the more accurate side, and it stays that way.** Matching
  Kaldi bit for bit would mean rounding our squares to float32, which is
  the kind of accident the retirement rule above exists to stop us
  pinning -- "they pin the Python to reproducing Kaldi's accidents". So
  the bound states the float32 difference instead of hiding it, at 1e-6
  relative and 1e-5 on the normaliser, both still orders tighter than the
  1e-4 the features themselves are gated at. **That is a reason and not
  an accommodation**, and the difference between the two is now
  machine-checkable: `TestWhyTheStatisticsAreNotBitIdentical`
  reimplements Kaldi's accumulator in numpy and asserts the effect is
  float32-sized, that it does **not** reach the mean, and that our error
  against an exact reference is no larger than Kaldi's. A difference
  bigger than float32 epsilon, or one that moves the mean, still fails.
  **It has now been wrong a third time, and the number said so before
  the arithmetic did.** Run 46284621450 failed the normaliser line at
  **1.907e-05** against a 1e-5 bound -- and 1.907e-05 is exactly **five
  float32 ULPs** of a value in [32, 64), while `dev_clean_2`'s worst
  offset is **42.5**. `train_clean_5` passed the same run at 9.537e-07,
  which is **one ULP** at its own worst offset of 14.5. So the bound was
  absolute where the quantity is a float32 of magnitude tens: it was
  asking two different arithmetic paths to agree to better than the
  representation's own resolution, and which data set it fitted was
  decided by how loud the speakers were.
  The bound is **relative at 1e-4** now, and it comes from the mechanism
  rather than from the failure. The statistics agree to 7.1e-08
  relative; the cancellation in `E[x^2] - E[x]^2` amplifies that by
  `E[x^2] / var`, measured at **1,811** on `dev_clean_2` and 210 on
  `train_clean_5`; and the square root halves it into the scale -- so the
  arithmetic permits **6.4e-05** and 1e-4 is that with a margin of 1.6.
  `tests/reference/test_compare_features.py` asserts that product rather
  than restating the number, so a corpus with a worse cancellation fails
  a tier 1 test rather than a nightly. An 0.01-nat shift in a mean is
  still caught at 5x the bound, which is the half of a widening that is
  easy to forget.
  **And a test that loads code by path can be reading a cached copy of
  it.** Both of this gate's tests and the Kaggle kernel's load a script
  with `spec_from_file_location`, and `SourceFileLoader` validates
  `__pycache__` on the source's **size and modification time** -- while
  the mutations that matter here, `1e-4` to `1e-5` and `NGPU = 0` to
  `NGPU = 1`, change neither. A restored file was served from stale
  bytecode twice in one day, so the suite failed against code that was
  no longer there and would equally have passed against a mutation that
  was. Both loaders compile the source text now. This belongs with the
  other tests that could not fail.
  Worth keeping in view: this gate has now been wrong three times and
  the code under it right every time. The first was a uniform-grid assumption
  about an 8-bit scheme that is piecewise; the second was a
  bit-exactness assumption about an accumulator that rounds; the third
  was an absolute bound on a quantity whose own resolution is coarser
  than the bound. **All three were settled by reading the arithmetic
  rather than by adjusting a number**, which is the only reason any of
  the corrections is a finding rather than a widening -- and the shape
  they share is that each wrong premise was about the *measurement*
  rather than about the pipeline.

- **A free Kaggle GPU trains mini-librispeech 4.2x to 7.5x faster than a
  CI runner, and trains it equivalently.** `tools/kaggle/train.py` runs a
  recipe's stages 0 to 3 and then stage 5 -- the training half, the half
  that needs no Kaldi -- and both recipes have run on two Tesla T4s.
  yesno proves the pipeline and nothing about speed: stages 0 to 3 in 12s
  and 20 epochs in 68s, with 31 utterances of a few seconds unable to
  occupy a T4 at all. mini-librispeech is where it pays: stages 0 to 3 in
  **535s** including a 458MiB download, then 8 epochs of `ctc` in
  **2301s, which is 4.8 minutes an epoch** against the 20 to 36 minutes
  recorded above for the same recipe on four CPU cores.
  **The figure worth more than the speed is the loss curve.** Same
  recipe, same eight epochs, different device and a different torch:
  4.5247, 2.8909, 2.3616, 2.1174, 1.9879, 1.8904, 1.8669, **1.8287**
  against run 46100161743's 4.5318, 2.8998, 2.3510, 2.1049, 1.9717,
  1.8920, 1.8555, **1.8279**. Worst divergence 0.016 at epoch 5, and the
  last epoch agreeing to **0.0008**. So the GPU lane trains
  *equivalently* rather than merely quickly, which is what `smoke.py`'s
  single-batch loss comparison was built to claim and this confirms over
  a real run.
  Three things to keep attached to those numbers. **They were not ledger
  entries**: Kaggle ran its own image on torch 2.11.0 against CI's
  then-pinned 2.15.0, so nothing measured there was comparable with
  `tests/golden/wer/`. That reason has since been removed rather than
  worked around -- the pins are 2.11.0 now, see the entry below -- so the
  bar a Kaggle figure has to clear to enter the ledger is the recipe
  being complete, not the versions agreeing. **Neither run produced a WER
  at all**, because
  stage 4 builds the decoding graphs with OpenFST and the image has not
  got it -- so this establishes training, not the end-to-end recipe. And
  the 458MiB rather than 1215MiB is the download change paying off where
  it was not aimed: it was made for the Actions cache budget, and Kaggle
  has no cache, so there it is the difference between minutes and most of
  an hour.
  **Both of those runs used one of the two T4s the session grants**, and
  the reason is a default that is right everywhere else: the recipes set
  `ngpu=1` because no CI tier has a GPU at all, and the kernel inherited
  it, so half a scarce free resource sat idle for 38 minutes with
  nothing failing. `tools/kaggle/train.py` passes its own rank count now
  -- `NGPU = 0` meaning every visible device -- and
  `tests/kaggle/test_train_kernel.py` asserts the flag **where it is
  built**, which is the lesson `--compress` left: a harness that drives
  an external tool should have its argv checked in tier 1 rather than in
  the run that pays for it.
  **Two ranks is not the same training run, and the loss table above is
  single-rank.** DDP gives each rank its own batches, so the effective
  batch doubles and the steps an epoch halve -- 894 become about 447 --
  and the duration samplers synchronise across ranks. The model is
  legitimate and is **not** comparable epoch for epoch with the CI run,
  so `NGPU = 1` is the setting when the curve is the measurement and 0
  when the checkpoint is.
  **And the fixture that tests this was briefly unable to see a
  mutation.** The kernel is a single file by necessity, so its tests load
  it by path -- and `SourceFileLoader` validates `__pycache__` on the
  source's size and modification time, while the mutation here changes
  `NGPU = 0` to `NGPU = 1`, which is the same length. A restored file was
  served from stale bytecode, so the suite failed against code that was
  no longer there and would equally have passed against a mutation that
  was. `tests/kaggle/conftest.py` compiles the text instead. **A test
  that loads code by path can be reading a cached copy of it**, which is
  a new member of this file's collection of tests that could not fail.
  `flac` was absent from the image and the kernel installs it, rather
  than failing inside stage 2 with a shell error. It is **the only
  non-Python dependency left on the training path**, because LibriSpeech
  ships FLAC and `wav.scp` holds `flac -c -d -s ... |`.
  Two traps in the harness, both sprung before being written down.
  **A kernel that can only clone `master` cannot test the change it is
  written alongside**: the first yesno run died on the old `env.sh` while
  the fix sat on a branch, with everything else about the run working,
  and the log named the branch nowhere. The ref is a constant now and the
  run prints the commit it got. **And Kaggle derives a kernel's slug from
  its title, ignoring a mismatched `id`** -- it created the kernel at the
  title's slug and a status call on the intended id failed with
  `Permission 'kernels.get' was denied`, which reads like a private
  notebook rather than a wrong name.
