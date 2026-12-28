# mini-librispeech

Five hours of training audio and two of development, at 16 kHz, from
[OpenSLR 31](https://www.openslr.org/31/). About 500 MB of downloads
including the language model.

Added for two reasons, both about measurement rather than about the corpus.

**yesno cannot measure improvement.** It sits at nought to two word errors,
which makes it a good regression gate and a useless instrument: nothing that
improves a model can be shown to improve it on yesno.

**yesno's filterbank is degenerate.** Eighty mel bins are asked of 20–4000 Hz
against a 256-point FFT, so fourteen of them span a single FFT bin. That is
the worst possible setting in which to judge a feature reimplementation,
because an ill-conditioned filterbank is exactly where two implementations
disagree most. At 16 kHz the same eighty bins see about three FFT bins each
at worst.

## Two ways to use it

**Stages 0–4 need no training and take minutes.** Download, data preparation,
features, topologies, decoding graphs. This is the path that produces a
16 kHz reference for the Kaldi migration, and it is what the feature and
graph comparisons should be measured against from now on.

```bash
./run.sh --stage 0 --stop_stage 4
```

**Stage 5 onward is hours.** At the throughput a CPU runner manages — about
32× real time for this model — five hours of audio is roughly ten minutes an
epoch, so the twenty epochs configured here take a little over three hours
for one topology. Eighty, as yesno uses, would exceed the six-hour job
ceiling, and all eight topologies would take a day. So this is run
deliberately, one topology at a time, and it is **not** part of the nightly.

```bash
./run.sh --topos ctc --stage 5
```

## What is Kaldi's and what is ours

Data preparation is Kaldi's own, through the `local` symlink into
`egs/mini_librispeech/s5/local`: `download_and_untar.sh`, `download_lm.sh`,
`data_prep.sh`, `prepare_dict.sh` and `format_lms.sh`. There is no reason to
reimplement what Kaldi already does correctly, and doing so would add a
difference nobody asked for to a reference corpus.

Everything from the topologies onward is BenNevis's, exactly as in
`egs/yesno/asr`.

## What it trains now

`conformer-large` at dropout 0.2, 30 epochs of three-fold speed-perturbed
data, predicting with the mean of the weights of its ten best epochs. That
scores **25.49%** to 26.57% over three trainings, with the recipe's own
`tglarge` rescoring. One training takes about an hour on
two Kaggle T4s.

`--full_data true --fixed_schedule true` trains on the validation readers too,
with the learning rate cut at set epochs. It scores 25.78% and 25.84%, which is
not an established gain, so both are off.

`--speed_perturb` and `--average` go together: perturbation helps averaged
weights and hurts a best epoch. The previous recipe is
`--speed_perturb false --average 0 --hydra_opts trainer.max_epochs=60`.
Re-running stage 5 over an earlier training is refused, because its epochs
would be averaged in.

`--model wav2vec2-base --hydra_opts "opts=wav2vec2 trainer.max_epochs=30"`
fine-tunes a pretrained wav2vec 2.0 instead and scores **5.17%** over one
training. It was pretrained on 960 hours of LibriSpeech audio, so it is not
comparable with the figures here and is not in the ledger. That training
validated on five held-out training readers rather than on `dev_clean_2`.

Validation is five readers held out of `train_clean_5`, so the model trains
on the other 23. Until 28 December the recipe validated on `dev_clean_2`,
its test set, and trained on all 28. That scored 24.39% at best and 24.76%
on average over six trainings, with the test set choosing the epochs.

The two sections below are the record of tuning the first model, `rnnp`.

## How `rnnp` was tuned

`conf/model/rnnp.yaml` is still 3 × 320 where the librispeech recipe
uses 3 × 1024, and **widening it is the obvious untried lever** -- more
so now than before, because the overfitting that would have punished
extra capacity is under control. What *has* been tuned is everything
around it, and the configuration files carry the arithmetic for each
value rather than just the value.

| | WER |
| --- | --- |
| the recipe as it first ran, 8 epochs | 46.56% |
| lr 1e-3 with no gradient clipping | **94.83%** |
| 30 epochs at lr 1e-4 | 44.10% |
| lr 3e-4 + `grad_max_norm` 5.0 + `accum_grad_steps` 4 | 43.43% |
| the same with dropout 0.3 | 44.08% |
| the same with **SpecAugment** | 37.76% |
| the same at **60 epochs** | **35.22%** |

Four things in that table are worth more than the ordering.

**The learning rate needed stabilising, not just raising.** 1e-4 looked
an order of magnitude too low, and 1e-3 collapsed the model to
near-all-blank -- its validation loss bottoming at 4.18 in epoch 4 and
diverging. Batches here hold about 2.5 utterances, so the gradient noise
at that rate is more than the model survives. With a norm cap and four
accumulation steps the higher rate pays. **Do not raise one without the
other.**

**SpecAugment is the single largest win and it was already written.**
Switching it on is worth 5.67 points, and it changes the *regime*:
without it the validation minimum is epoch 7 and the next 23 epochs make
the model worse, so more epochs was harmful; with it the minimum is
epoch 47 of 60. The epoch count and that block are therefore tied --
turning SpecAugment off without lowering `max_epochs` would train well
past the point of harm.

**Its validation loss is worse and its WER is far better**: 2.414
against 1.767, for 5.67 points less error. SpecAugment is a no-op
outside `training`, so this is not a masked measurement -- the model is
genuinely less peaked and less blank-dominant, which is what the WFST
decode rewards, and deletions fall from 3,600 to 2,574. **Selecting on
validation loss would have discarded the best model this recipe has
produced.**

**Dropout is not a substitute.** 0.1 to 0.3 scored slightly worse and
moved the validation minimum by one epoch where SpecAugment moved it by
eighteen. `conf/model/rnnp.yaml` keeps 0.1.

## A CI runner can no longer train this

Sixty epochs is **20 to 76 hours** at the CPU epoch costs this recipe
has shown -- a 3.8x spread on nominally identical runners -- against the
nightly `train` job's 330-minute ceiling; eight epochs have taken 160 to
288 minutes. Training is a **GPU-lane** job now, about 220 seconds an
epoch on one Kaggle T4, so sixty epochs is under four hours. See
`tools/kaggle/README.md`.

What CI keeps is the decoder comparison, the equivalence gates, and
**decode-only** readings of a published checkpoint through the nightly's
`checkpoint_url` input. That is also how a figure from the GPU lane
enters the ledger: train there, publish the checkpoint, measure it on a
CI runner. Lowering the epoch count to fit CI would be choosing a worse
model to suit a budget that no longer trains the model at all.

## The WER ledger

`tests/golden/wer/mini_librispeech.json` anchors on the best of the three
averaged trainings, decoded in CI from its published checkpoint:

| | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| BenNevis's search, rescored | **25.49%** | 3,827 | 881 | 426 |
| Kaldi `decode-faster`, which cannot rescore | 27.3% | 19.4% | 5.9% | 2.0% |

`max_wer` is 28.44 and the three trainings span 1.08 points. Only `ctc` is
recorded, so a topology absent from the ledger is unmeasured rather than
passing.

## The acoustic scale was a symptom, not a knob

Stage 10 takes `--acoustic_scales` and the sweep is worth knowing about
for what it refutes. On the **untuned** checkpoint a scale of 1.4 beat
the shipped 1.0 by 0.88 points, with deletions falling from 19.4% to
13.3%. On the tuned one the order reverses -- 35.22% at 1.0, 35.30% at
1.2, 35.67% at 1.4 -- because this model deletes 11.6% and needs no
compensation. **The default stays at 1.0.** A knob that helps only a
broken model is a diagnostic, and the points it bought were never
available to a good one.
