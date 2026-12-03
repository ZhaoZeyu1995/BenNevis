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

## The recipe is tuned; the model is not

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

`tests/golden/wer/mini_librispeech.json` is anchored to run
47186493386, a decode-only CI run of
`models/mini-librispeech-ctc-tuned-ep47`:

| | WER | sub | del | ins |
| --- | --- | --- | --- | --- |
| BenNevis's search | **35.22%** | 4,502 | 2,335 | 255 |
| Kaldi `decode-faster` | 37.9% | 22.2% | 14.5% | 1.2% |

Both read the same checkpoint, so that is a comparison of searches and
not of models: ours is **2.68 points better** and the difference is
again mostly **deletions**, 11.6% against 14.5%. That is the seventh
checkpoint on which the Python search wins by deleting less.

Three things to know before judging a change against it.

**`max_wer` is 38.2**, the anchor plus the three points
`tests/recipes/test_ledger.py` caps any gate at. It was 48.6 against a
46.56% anchor, and leaving it there would have been a 13-point allowance
-- the opposite failure from widening a gate to admit a run, and just as
empty.

**`spread` is 0.0 over one reading, and says so** rather than implying
stability. A second decode-only run of the same checkpoint would make it
mean something; the two decodes beside the anchor in that run were
acoustic-scale variants of the same posteriors, which measure a
weighting rather than run-to-run variation.

**Only `ctc` is recorded.** The other seven topologies have never been
trained on this corpus, so a topology absent from the ledger is
unmeasured rather than passing.

## The acoustic scale was a symptom, not a knob

Stage 10 takes `--acoustic_scales` and the sweep is worth knowing about
for what it refutes. On the **untuned** checkpoint a scale of 1.4 beat
the shipped 1.0 by 0.88 points, with deletions falling from 19.4% to
13.3%. On the tuned one the order reverses -- 35.22% at 1.0, 35.30% at
1.2, 35.67% at 1.4 -- because this model deletes 11.6% and needs no
compensation. **The default stays at 1.0.** A knob that helps only a
broken model is a diagnostic, and the points it bought were never
available to a good one.
