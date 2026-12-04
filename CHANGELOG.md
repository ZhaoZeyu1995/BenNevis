# Changelog

Notable changes to BenNevis. This project follows
[Conventional Commits](https://www.conventionalcommits.org/) and, from
`v0.1.0-pre-refactor` onwards, every change lands via a reviewed pull request.

## Unreleased

### Fixed

- **Dropout was active at prediction time.** `BenNevis/models/rnnp.py` called
  `F.dropout(xs_pad, p=self.dropout)`, and the functional form's `training`
  argument defaults to True and never consults the calling module's mode --
  so `model.eval()` and `torch.inference_mode()` had no bearing on it and
  every prediction ran with 10% of the encoder's inter-layer activations
  zeroed, redrawn each run. Worth 0.96 points on our search and 1.2 on
  `decode-faster`, and it is what made a fixed checkpoint's decode
  irreproducible across runs.
- **`TransformerModel.forward` asserted a tautology.** It compared
  `x.size(2)` with `positional_embedding.size(1)` -- the feature dimension
  against itself, which `Conv1dSubsampling*` guarantees by construction --
  and its failure message referred to `self.rank` and `self.whisper_enc`,
  neither of which exists on the class. The limit that can fail, sequence
  length against `n_ctx`, was unchecked and gave a broadcast error naming two
  shapes and no setting.
- `Trainer.epoch` and `Trainer.step` existed only once `fit` had run, so
  anything touching them beforehand raised `AttributeError` -- the shape the
  dynamic samplers already cost this project.
- `tools/kaggle/train.py` had `rnnp` as a literal in eleven paths while the
  recipe takes `--model`, so training another encoder would have scored the
  previous run's checkpoint under the new model's name.

- **`BenNevis/run/predict.py` was broken by the checkpoint change.** Storing
  the configuration as YAML meant `ckpt["CONFIG"]` became a string, but
  predict.py used it directly as a config object. It now parses it with
  `OmegaConf.create` and loads the checkpoint with `weights_only=True`. The
  entry-point scripts have no test coverage, so nothing caught this.
- **Device selection no longer uses the global rank.** `torch.cuda.set_device`
  and `torch.device` were given `RANK`, the rank across all nodes, where the
  device index is the rank within a node (`LOCAL_RANK`). The two coincide on a
  single node, so single-node training was unaffected, but a multi-node run
  would select a device that does not exist. `Trainer` now keeps both: the
  global rank for deciding which process writes checkpoints and logs, and the
  local rank for placing tensors.
- `Trainer` no longer selects its device with `torch.device(rank)`, which
  resolves to whichever accelerator torch treats as default -- CUDA on a
  training node but MPS on an Apple machine. It is now chosen explicitly, and
  can be overridden with a new `device` argument.

- **Checkpoint loading was broken on torch 2.6 and later.** `torch.load`
  defaults to `weights_only=True` there, which refuses to unpickle arbitrary
  objects, and the checkpoint stored the live Hydra configuration object. Both
  `_load_checkpoint` and `_load_weights` therefore raised `UnpicklingError`,
  breaking resuming from a checkpoint and prediction. The configuration is now
  stored as a YAML string, so the safe loading path is sufficient and is used
  explicitly; everything else in the checkpoint was already safe-loadable. A
  checkpoint that cannot be loaded safely now reports why instead of surfacing
  a bare `UnpicklingError`.
- `_load_checkpoint` no longer overwrites `self.config` with the
  configuration found in the checkpoint, which silently discarded changes made
  when resuming, such as a different `max_epochs`. The checkpoint's
  configuration is kept as `self.ckpt_config` for provenance.
- `BenNevis/core/trainer.py` no longer requires `k2` to be imported. It
  referred to `GraphLoss` only in a type annotation, but imported it eagerly,
  so `BenNevis.core.losses` -- and therefore k2 -- was pulled in just to
  import the trainer. The import is now guarded by `TYPE_CHECKING`. This
  matters beyond tidiness: the k2 wheel is tied to an exact torch version, so
  needing it to import the trainer made the trainer untestable anywhere k2 is
  not installed.
- `BenNevis/models/transformer.py` no longer requires `openai-whisper`. It
  imported `sinusoids` from `BenNevis/models/whisper.py`, which imports the
  `whisper` package at module scope, so the Transformer model could not be
  used without Whisper installed. `sinusoids` now lives in
  `BenNevis/utils/nets.py`, where a generic positional embedding belongs, and
  is verified bit-identical to the previous implementation.

- `Trainer._test_epoch` and `Trainer._exit` referenced `self.progress_bar`,
  which was never assigned, so both raised `AttributeError` on rank 0. Testing
  now builds its own progress bar and `_exit` shuts down cleanly.
- Gradient accumulation did not scale the loss by `accum_grad_steps`, which
  inflated the effective learning rate in proportion to the accumulation
  factor. No recipe sets `accum_grad_steps`, so published results are
  unaffected.
- Epoch-based checkpointing raised `TypeError` when saving was driven by
  `save_every_n_steps`, because `save_every_n_epochs` is `None` in that case.
- Removed an `if`/`else` in `fit` whose branches were identical.

### Added

- **A learning-rate warmup**, as `Trainer.warmup_steps`, raising the rate
  linearly over the first optimiser *updates*. It is a mechanism rather than
  an entry in `conf/opts/*.yaml` because `fit` steps every scheduler once an
  epoch and hands it the validation loss, which is `ReduceLROnPlateau`'s
  signature: a warmup acts per update and torch's schedulers take
  `step(epoch=None)`, so neither the cadence nor the argument fits. It counts
  updates rather than batches, because `accum_grad_steps` makes those differ
  by its own factor; it stops writing once warm, so `ReduceLROnPlateau` can
  own the rate afterwards; and it scales the rates captured at construction
  rather than the live ones. No recipe turns it on. It exists because the
  transformer encoder scored 95.71% on mini-librispeech under settings tuned
  for a BLSTM, and until there is a warmup that is a statement about the
  optimiser rather than about the architecture.
- **`--acoustic_scales` on the recipes' stage 10**, and as a dispatch input
  to the nightly, decoding the *same posteriors* again at each scale so a
  comparison is of two weightings rather than of two training runs. It is
  worth having because 1.0 was inherited from `decode_faster.sh` and had
  never been examined -- and what it established is that the scale is a
  diagnostic rather than a knob: 1.4 beat 1.0 by 0.88 points on the untuned
  model, which deleted 19.4% of the reference words, and loses on the tuned
  one, which deletes 11.6%.
- **`BenNevis.utils.memory.PeakRss` and `max_rss_bytes`**, and peak resident
  size per configuration in `tools/profile/encoder_probe.py`. The claim that
  the training lane's blow-up beyond batch 2 is the backward pass's stored
  activations was an inference from the two lanes' timing; it is a reading
  now.
- **`BenNevis.utils.data.resolve_input_width`**, which fills or checks a
  model's input width under whichever name it declares. The guard recognised
  only `idim`, so the `n_mels` configurations carried an unchecked literal 80
  -- the defect that guard exists to prevent, under a second name.
- `MODEL` and `HYDRA_OPTS` in `tools/kaggle/train.py`, so the lane can train
  an encoder other than `rnnp` and a sweep needs no commit per experiment.

- Tier 2 tests (39), covering `GraphLoss` and `Lang` with k2. The central one
  is equivalence with `torch.nn.functional.ctc_loss`: under a CTC topology and
  a one-to-one lexicon the graph loss computes exactly the CTC loss, so
  torch's implementation is an independent oracle for the forward value, the
  per-utterance values, the gradients and both reductions. Also establishes
  that the project's own CTC generator is behaviourally identical to
  `k2.ctc_topo`, which is the oracle the declarative topology rewrite will
  have to satisfy.
- A tier 2 CI job installing the k2 CPU wheel, pinned together with the exact
  torch version it is built against.
- Test fixtures building a complete lang directory without Kaldi or OpenFST,
  by writing `k2/L_inv.pt` directly and assigning `lang.topo` rather than
  loading it. `Lang.load_topo` shells out to `fstprint`, so a topology cannot
  otherwise be loaded without OpenFST on PATH.
- `CLAUDE.md` records that k2 and torch define the CTC gradient differently
  with respect to log probabilities, and that the two must be compared at the
  logits.
- `CLAUDE.md` recording project conventions: style, commit and pull request
  flow, test tiers, equivalence tolerances and known gotchas.
- This changelog.
- A real test suite. Golden-file and structural-invariant tests for all 15
  topology generators, which pin every topology's arc set exactly and assert
  properties that hold for any phone table: hub connectivity, reachability,
  every phone emittable, blank self-loop present, disambiguation symbols
  preserved in the decoding-graph variants, and no epsilon input labels in the
  `_k2` variants. Plus edge-case tests for the Kaldi-format readers in
  `BenNevis.utils.data`.
- `tests/regenerate_topo_golden.py` to refresh the golden files deliberately.
- `pyproject.toml`: packaging metadata, black and isort configuration, and
  pytest marker definitions for the four test tiers. `k2` is deliberately not
  declared as a dependency, since it ships from its own index against exact
  torch and CUDA versions.
- `.pre-commit-config.yaml`, scoped to the paths under active maintenance.
- GitHub Actions CI: lint, tier-1 tests across Python 3.10 to 3.13, and a
  package build check. Linters are pinned to exact versions matching the
  pre-commit revisions, so a new release cannot turn CI red without a code
  change.

- `BenNevis/models/subsampling.py`, one `Conv1dSubsampling` class behind the
  five named front ends, because the conformer needs the same front end. Each
  used to be its own class with its output length written out beside the
  convolution that produced it -- two statements of one fact kept in step by
  hand, and a disagreement does not fail: the attention mask is built at one
  width while the frames arrive at another, so either a query attends to
  padding or real frames are dropped. `out_lens` applies `Conv1d`'s own
  formula, and the tests compare it against the frames the convolutions really
  produce. **It subsamples exactly as it did**, checked against the five old
  expressions as an oracle over lengths 1 to 4,000.
- **Three-fold speed perturbation of the training set, off by default.** Ko
  et al. (2015) -- resample each utterance at 0.9, 1.0 and 1.1, trebling five
  hours into fifteen. It is the largest single thing Kaldi's own recipes on
  this corpus have that this one does not: they score **18.10%** at `tri3b`
  and **10.7%** at the chain TDNN on the same five hours and the same 20,138
  reference words, against our 35.22%. Off by default because the WER ledger
  anchors on the unperturbed recipe, so a default that changes the model is a
  re-anchoring and not a knob -- `--speed_perturb true` writes
  `data/${train_set}_sp` and stage 5 trains on that, leaving `${train_set}`
  alone so the two can be compared without re-running the preparation. The dev
  set is never perturbed.
- `BenNevis/utils/perturb.py` and `BenNevis/run/perturb_speed.py`. **Not
  Kaldi's way, and the reason is goal 2**:
  `utils/data/perturb_data_dir_speed.sh` rewrites `wav.scp` to pipe each
  utterance through **sox**, where `flac` is the only non-Python dependency
  left on the training path. So the factor is recorded in the data directory
  as `utt2speed` and `run/make_fbank.py` resamples in Python where the
  waveform is already being read -- which also means three-fold perturbation
  costs **no corpus storage**, on a runner with a 10GB cache budget and a
  Kaggle session with none. `sox speed X` reinterprets the sample rate as
  `X * rate` and resamples back, so duration and pitch change together; the
  sample counts agree with that definition to the sample, bit-equivalence with
  sox's resampler is neither claimed nor achievable, and factor 1.0 is exact
  so the unperturbed third is the original audio.
- `tools/kaggle/train.py` takes `RECIPE_OPTS`, forwarded to **every** `run.sh`
  invocation. The kernel calls the recipe twice because stage 4 needs OpenFST,
  and a flag reaching one call is run 47208675051's defect -- silent here
  rather than loud, since the perturbation happens in stage 2 and the training
  that reads it in stage 5. Both halves mutation-verified, and the test asks
  the module for its invocations rather than listing them.
- `tests/utils/test_perturb.py`, `tests/utils/test_speed_perturb_waveform.py`,
  `tests/recipes/test_speed_perturb_wiring.py`, and a perturbed run of the
  whole chain in `tests/recipes/test_stages_compose.py` -- which is where
  **two defects were found that no unit test could see**: `spk2utt` was not
  written, and `compute_cmvn_stats.py` requires it and runs *before* the
  `fix_data_dir.py` that would otherwise derive it, so stage 2 failed
  outright; and `utt2speed` was left unfiltered by `fix_data_dir`. Three
  mutations verified, the `spk2utt` one reproducing the real failure.
- **A Conformer encoder.** `BenNevis/models/conformer.py` was an **empty
  file** and CLAUDE.md's layout table claimed a conformer among the encoders
  for as long as it existed; it is the architecture now -- macaron blocks with
  two half-step feed-forward networks, Transformer-XL relative positional
  encoding, and the convolution module. `conf/model/conformer.yaml` for
  mini-librispeech configures it at **6.74M parameters against the
  transformer's 6.72M**: a conformer block is roughly twice a transformer
  layer, so 4 blocks against 8 layers is the capacity-matched pairing rather
  than a shallower model, at the same width, heads and `ConvSub2` frame rate.
  **Nothing is measured yet.**
- `MaskedBatchNorm1d`, because the paper's norm is wrong over a padded batch
  in a way that zeroing the padding does not fix: the zeros are still
  *samples*, so the statistics depend on how ragged the batch happened to be.
  Measured on a three-block encoder with dropout off, one utterance of 40
  frames padded to 120 instead of 40 moved **its own valid outputs by
  1.1e-01** in training mode, against float32 noise with `LayerNorm`. It takes
  the statistics over the real frames and is gated against stock
  `nn.BatchNorm1d` applied to the valid frames alone -- the running statistics
  and the normalised values both, since a decode reads the former. The default
  stays `conv_norm: layer` on this corpus, because what survives the fix is
  the sample count: batches hold about 2.5 utterances and DDP does not sync
  per-rank statistics.
- `BenNevis.utils.nets.relative_sinusoids`, the signed-distance table the
  conformer's attention reads. Row `k` is the distance `length - 1 - k`, which
  is the convention the shift assumes rather than a free choice, and it is
  pinned in one place because that is where it lives.
- `tests/models/test_conformer.py`, 44 tests. The relative-position shift is
  gated against a naive `O(T^2)` gather, because an off-by-one in a pad and a
  reshape buys a model that trains to a slightly worse score with nothing to
  read; the convolution module's masking is pinned the way the transformer's
  attention mask is; the receptive field is required to be exactly
  `conv_kernel` wide and centred. Seven mutations verified, the widest failing
  18 tests.
- `tests/models/test_transformer.py` and `tests/models/test_subsampling.py`.
  The first pins the four things that can be wrong without failing: dropout
  off outside `training` -- `scaled_dot_product_attention`'s `dropout_p` is
  the `F.dropout` trap again, not mode-aware, and reinstating it fails 17 of
  29 tests -- padding unable to reach a real frame, the `sqrt(n_state)` scale,
  and every parameter belonging to an optimiser group the recipe names, read
  out of `conf/opts/transformer.yaml` rather than restated. Six mutations
  verified.

### Changed

- **`egs/mini_librispeech/asr` is tuned: 46.56% to 35.22%**, measured in CI
  on a published checkpoint against `decode-faster`'s 37.9%. lr 3e-4 with
  `grad_max_norm` 5.0 and `accum_grad_steps` 4, SpecAugment on, dropout left
  at 0.1, 60 epochs. Two negative results are recorded beside the values they
  rule out: lr 1e-3 *without* the stabilisers collapsed the model to
  near-all-blank at 94.83%, and dropout 0.3 scored slightly worse than the
  0.1 it was meant to improve. SpecAugment is the largest single win at 5.67
  points and it changed the regime -- the validation minimum moved from epoch
  7 to 47, so more epochs went from harmful to useful. Its validation loss is
  *worse* than the model it beats, 2.414 against 1.767, so selecting on loss
  would have discarded it.
- **A CI runner can no longer train that recipe**, which is a consequence
  stated rather than left to be found: 60 epochs is 20 to 76 hours at CPU
  epoch costs against the nightly `train` job's 330-minute ceiling. Training
  is a GPU-lane job; CI keeps the decoder comparison, the equivalence gates
  and decode-only readings of a published checkpoint.
- **`tests/golden/wer/mini_librispeech.json` is re-anchored** to 35.22% with
  `max_wer` 38.2 -- the anchor plus the three points `test_ledger.py` caps any
  gate at. It was 48.6, which against the new anchor would have been a
  13-point allowance: the opposite failure from widening a gate to admit a
  run, and just as empty. Every earlier reading moves to `superseded_runs`
  with its reason.
- `assert_the_curve_falls_to_its_minimum` no longer requires a *strict* fall
  to the minimum, which held only while no recorded run was regularised: the
  60-epoch curve wanders up to 0.0769 nats above its running minimum. What
  survives is the check the original was really making -- that the numbers
  were copied rather than typed -- and the replacement is stronger on that,
  rejecting a repeated value anywhere and requiring the first epoch to be the
  worst.

- `Trainer` can now be constructed and run on CPU, which was previously
  impossible: it passed `device_ids` to DDP unconditionally and a CPU module
  rejects that. The model is still wrapped in DDP in every configuration,
  including at world size 1, so checkpoint keys keep their `module.` prefix
  and stay interchangeable between single- and multi-process runs.
- Tests are now split into tier 1 (standard library and pytest only) and
  tier 1b (`torch` marker), each with its own CI job, so the
  dependency-free tests stay instant rather than waiting on a wheel download.
  `CLAUDE.md`'s tier table previously claimed tier 1 had torch available while
  CI installed only pytest; the two now agree.
- `.flake8` now carries narrow, documented per-file exemptions for legacy
  files instead of leaving the whole package ungated. New code is fully
  gated; each exemption records what has to happen before it can be removed.
- Removed five unused imports flagged by flake8 (`BenNevis/core/losses.py`,
  `BenNevis/core/lang.py`, `BenNevis/bin/topos/get_token_fst_mmictc.py`).
- `BenNevis/utils/nets.py` and the `with` statement in `BenNevis/bin/align.py`
  reformatted by black, the latter into parenthesised context managers now
  that the supported floor is Python 3.9 (verified to parse on 3.9.6).
  Whitespace in `README.md` tidied by pre-commit's first run. No other
  formatting changes.
- Minimum supported Python is now 3.10. 3.8 and 3.9 are both end-of-life and
  no longer available on current GitHub runners; the floor tracks what torch
  and k2 publish wheels for.

- `utt2speed` joins `BenNevis.utils.datadir`'s `UTTERANCE_FILES` and
  deliberately **not** its `INTERSECT_FILES` -- the `vad.scp` case from the
  other direction, since it is written before the features exist and so is
  ahead of the other files rather than behind them. Intersecting on it would
  let it decide which utterances survive feature extraction.
- **The Transformer encoder is implemented on its own terms rather than copied
  from Whisper's.** Five things the copying had left behind, each a property of
  a pretrained fp16 checkpoint rather than of a Transformer: the `Linear`,
  `LayerNorm` and `Conv1d` subclasses that cast weights to the input's dtype,
  the `LayerNorm` doing so **unconditionally** and so overriding
  `torch.autocast`; the attention scale applied as `d_head ** -0.25` to *both*
  the query and the key, where the standard form is one `1/sqrt(d_head)`; the
  attention matrix materialised in full with its logits returned and discarded
  by every caller, so the fused kernels could not be used; and **no dropout
  anywhere**, in a configuration of 24 layers at 1024 wide. It is stock
  `nn.Linear`, `nn.LayerNorm` and `nn.Conv1d` now, with
  `F.scaled_dot_product_attention` and a boolean key-padding mask.
- **The input is scaled by `sqrt(n_state)` before the positional embedding is
  added**, which the original paper is explicit about and the copy omitted.
  The sinusoids are of order one and so is the front end's output, so without
  it position swamps content in the early layers. Together with the absent
  dropout this means the **95.71%** reading on record is not a baseline for
  this encoder -- it is a reading of a different model, and it stays in
  CLAUDE.md's table as the reading it was rather than moving into the ledger.
- **The positional encoding is absolute and the conformer's will be relative**,
  which is faithful to both papers at the cost of two attention paths. Making
  both relative would share one path and stop this encoder being the standard
  architecture, which is what makes it the baseline worth judging a conformer
  against.
- **The attention mask is boolean and per key rather than additive and
  quadratic.** `lens2mask` built a `(B, 1, T, T)` float mask filled with
  `torch.finfo.min` -- 2.25M floats an utterance at 1,500 frames, and
  arithmetic on the logits rather than exclusion from them, so under autocast
  adding -3.4e38 to a finite score overflows to NaN rather than to a zero
  weight. `lens2mask` is kept, with its docstring now recording that nothing
  calls it and why a caller wanting padding should prefer `make_pad_mask`.
- The transformer's dropout rates are **named in both recipes** rather than
  left to the model's defaults, because a regularisation setting living in a
  library default is one the recipe does not record -- the same trap as
  mini-librispeech's silence probability having lived in Kaldi's
  `prepare_lang.sh` defaults. 0.1 throughout, the paper's, and unmeasured on
  either corpus.

### Removed

- **The Whisper encoder, and with it `openai-whisper` as a dependency of this
  project in any form.** Deleted: `BenNevis/models/whisper.py`, the `whisper`
  extra in `pyproject.toml`, the `pip install openai-whisper` in
  `tools/create_env.sh` and in `README.md`, and
  `egs/librispeech/asr1/conf/model/whisper.{base,small,medium}.yaml` with
  `conf/opts/whisper.yaml` beside them (asr2 and asr3 symlink asr1's `conf`,
  so the three recipes shared those four files). Finetuning a pretrained
  Whisper encoder is not a direction this project will take again, and the
  encoders it does want are to be implemented on their own terms.
- **`WhisperModel`'s input-width exemption**, which closes a gap by
  subtraction rather than by a fix: `tests/utils/test_input_width.py` recorded
  in the exemption itself that the model read a feature archive while
  declaring neither `idim` nor `n_mels`, so an 83-dimensional corpus would
  have failed inside its convolution rather than at a check naming the cause.
  `Wav2Vec2Model` is the only exemption left, and it takes the waveform, so it
  genuinely has no feature width.
- `tests/utils/test_nets.py`'s import test is **kept and changes meaning**: it
  pinned a fix -- `sinusoids` moved out of `whisper.py` so `models/
  transformer.py` need not import a package it has no relationship to -- and
  is now the guard against that dependency returning. `sinusoids` itself stays
  where it is; it is a positional embedding and belongs to no one encoder.
  What this change does *not* touch is `models/transformer.py`'s debt to
  Whisper's **code** -- the "mostly copied from the whisper implementation"
  docstrings and the `Linear`, `LayerNorm` and `Conv1d` subclasses that exist
  for Whisper's fp16 handling. Nothing imports `whisper` to get them, so they
  are a reimplementation question rather than a dependency one.
- The `whisper.AdamW` optimiser nickname in
  `egs/librispeech/asr1/conf/opts/transformer.yaml` is now `encoder.AdamW`.
  Its `param: ["conv", "blocks", "ln_post"]` already named `TransformerModel`'s
  own submodules; only the WandB label was Whisper's.

## v0.1.0-pre-refactor

Snapshot of the hand-written, Kaldi-backed toolkit as used for the topology
experiments, tagged to mark where the reviewed era begins. Developed between
2023 and 2026 by Zeyu Zhao without the use of AI tools.

Highlights of that era, reconstructed from the commit history rather than
written at the time:

- **Topology zoo** — CTC, 2-state, 3-state-skip and MMI-CTC families, each
  with an OpenFST variant for decoding graphs and an epsilon-free variant for
  training with k2.
- **Core** — `Lang` for lexicon and FST handling, `GraphLoss` for numerator and
  denominator computation in k2, Kaldi-format `Dataset`/`CollateFunc`, and a
  `Trainer` supporting DDP, Weights & Biases logging and top-k checkpointing.
- **Models** — RNN-P, Transformer, Conformer, and finetuning paths for
  wav2vec 2.0 and Whisper encoders.
- **Samplers** — duration-based dynamic batching, synchronised across ranks.
- **Recipes** — `yesno`, TIMIT (phone and character units), and LibriSpeech
  (`asr1` phone, `asr2` BPE, `asr3`).
- **Alignment** — forced alignment against transcripts or decoding results,
  moved to `k2.intersect_dense` to avoid the empty lattices that pruned
  intersection could produce.
