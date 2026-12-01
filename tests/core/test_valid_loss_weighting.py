"""
The validation loss is the mean over utterances, whatever the batching.

Tier 1b: it needs torch and builds a real `Trainer`, with a stub loss
shaped exactly like `GraphLoss`'s `mean` reduction so no k2 is required.

**This pins a defect rather than a preference.** `GraphLoss` with
`reduction="mean"` returns the mean over the *batch's* utterances, and
`_valid_epoch` used to average those batch means over batches. That is
the mean over utterances only while every batch is full, and the last
batch almost never is: `egs/yesno/asr` validates 29 utterances at
`val_batch_size: 2`, so the final single utterance was counted for 1/15
of the epoch where it is 1/29 of the data.

The property asserted here is the one that matters and is stronger than
"the arithmetic was corrected": the epoch's loss is **invariant to
`val_batch_size`**. That is what licenses validating in batches, which
is worth having because `egs/mini_librispeech/asr` validates 1,089
utterances one at a time -- more steps than its 894 training steps.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

# `importorskip` rather than a plain import, and before anything uses
# torch. The marker below deselects this module from tier 1 but does not
# stop pytest *collecting* it, and tier 1 installs the standard library,
# pytest and pyyaml alone -- so a module-level `import torch` fails at
# collection on every tier 1 runner while passing on any developer
# machine. That is the trap CLAUDE.md records as "a green suite on a
# developer's machine is not evidence about CI", and it is the shape
# `tests/core/test_augment.py` already avoids this way. The classes
# below subclass `torch.nn.Module` at import time, so torch has to be
# bound here rather than inside each test.
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


class PerUtteranceMean:
    """
    `GraphLoss`'s `mean` reduction and nothing else.

    `GraphLoss` computes one score per utterance, divides each by its own
    target length and returns `.mean()` over the batch -- so the batch
    mean is what `_valid_epoch` receives. Reproduced exactly, because a
    stub that reduced differently would not exercise the weighting.
    """

    reduction = "mean"

    def __call__(self, log_probs, log_prob_lens, word_ids, target_lengths):
        per_utterance = -log_probs.sum(dim=(1, 2))
        return (per_utterance / target_lengths).mean()


class Identity(torch.nn.Module):
    """
    Returns its input, so each utterance's loss is its own features.

    It carries one unused parameter because `trainer_factory` builds an
    SGD over `model.parameters()` and torch refuses an empty list. The
    validation path never steps the optimiser, so the parameter stays
    irrelevant to what is measured.
    """

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, inputs, input_lens):
        return inputs, input_lens


#: Coprime with every batch size tried below, so no batching divides it
#: evenly and the tail is always short -- which is the only case where
#: the mean of batch means differs from the mean over utterances.
UTTERANCES = 7
FRAMES = 3
DIM = 2


def loader(batch_size):
    """A validation loader of `UTTERANCES` deliberately unequal items."""

    class Distinct(torch.utils.data.Dataset):
        def __len__(self):
            return UTTERANCES

        def __getitem__(self, index):
            # A different constant per utterance, so one utterance
            # carrying the wrong weight moves the epoch's mean visibly
            # rather than within float noise.
            return torch.full((FRAMES, DIM), float(index + 1))

    def collate(items):
        feats = torch.stack(items)
        size = len(items)
        return {
            "feats": feats,
            "feats_lens": torch.full((size,), FRAMES, dtype=torch.int32),
            "target_lengths": torch.full((size,), 1, dtype=torch.int32),
            "word_ids": [[1]] * size,
            "batch_size": size,
        }

    return torch.utils.data.DataLoader(
        Distinct(),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )


def valid_loss_at(trainer_factory, batch_size):
    trainer = trainer_factory(loss_func=PerUtteranceMean(), model=Identity())
    trainer.valid_dl = loader(batch_size)
    # Both are set by `fit`, which these tests deliberately do not run:
    # the subject is one epoch's arithmetic, not the training loop.
    trainer.num_val_samples = UTTERANCES
    trainer.metrics_dict = {}
    return trainer._valid_epoch()


def expected():
    """
    The mean over utterances, computed without the Trainer.

    Each utterance's loss is `-sum(feats) / target_length`, which is
    `-(index + 1) * FRAMES * DIM / 1`.
    """
    per_utterance = [-(i + 1) * FRAMES * DIM for i in range(UTTERANCES)]
    return sum(per_utterance) / UTTERANCES


class TestTheValidationLossIsTheMeanOverUtterances:
    @pytest.mark.parametrize("batch_size", (1, 2, 3, 4, 7, 8))
    def test_it_does_not_depend_on_the_batch_size(self, trainer_factory, batch_size):
        measured = valid_loss_at(trainer_factory, batch_size)
        assert measured == pytest.approx(expected(), rel=1e-6), (
            f"at val_batch_size {batch_size} the epoch loss is "
            f"{measured} where the mean over utterances is {expected()}; "
            f"averaging batch means weights an utterance by the "
            f"reciprocal of its batch's size"
        )

    def test_every_batch_size_agrees_with_every_other(self, trainer_factory):
        """
        The invariance stated directly, so a change that broke all of
        them consistently would still fail.
        """
        losses = {bs: valid_loss_at(trainer_factory, bs) for bs in (1, 2, 3, 4)}
        assert max(losses.values()) == pytest.approx(
            min(losses.values()), rel=1e-6
        ), f"the validation loss depends on the batching: {losses}"

    def test_the_short_tail_is_not_overweighted(self, trainer_factory):
        """
        The defect's signature, isolated. With seven utterances in
        batches of two the last utterance is alone, and the mean of
        batch means gives it 1/4 of the epoch rather than 1/7 -- so the
        two differ by a known amount and this says which one is right.
        """
        per_utterance = [-(i + 1) * FRAMES * DIM for i in range(UTTERANCES)]
        batches = [per_utterance[i : i + 2] for i in range(0, UTTERANCES, 2)]
        mean_of_means = sum(sum(b) / len(b) for b in batches) / len(batches)
        assert mean_of_means != pytest.approx(expected(), rel=1e-6), (
            "this fixture cannot tell the two averages apart, so it "
            "would pass with the defect reinstated"
        )
        assert valid_loss_at(trainer_factory, 2) == pytest.approx(
            expected(), rel=1e-6
        ), "the epoch loss is the mean of batch means, not of utterances"

    def test_the_mini_librispeech_setting_is_unchanged(self, trainer_factory):
        """
        `val_batch_size: 1` must be arithmetically identical to what the
        old code did, because that recipe's validation curves are in the
        WER ledger and `best_epoch` is read off them. At batch 1 every
        batch is full, so the two averages coincide -- this asserts that
        the correction did not move the one recipe whose numbers are
        recorded.
        """
        at_one = valid_loss_at(trainer_factory, 1)
        per_utterance = [-(i + 1) * FRAMES * DIM for i in range(UTTERANCES)]
        old_arithmetic = sum(per_utterance) / UTTERANCES  # one utterance a batch
        assert at_one == pytest.approx(old_arithmetic, rel=1e-9)
