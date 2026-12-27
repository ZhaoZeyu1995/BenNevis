"""
The trainer's share for a model's intermediate losses.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


class Inter(torch.nn.Module):
    """Returns two intermediate predictions in training, half precision."""

    def __init__(self):
        super().__init__()
        self.final = torch.nn.Linear(4, 3)
        self.inter = torch.nn.ModuleList([torch.nn.Linear(4, 3) for _ in range(2)])

    def forward(self, x, xlens):
        out = self.final(x).log_softmax(-1)
        if not self.training:
            return out, xlens
        return out, xlens, [each(x).log_softmax(-1).half() for each in self.inter]


class RecordingLoss:
    """Returns 1, 2, 3 ... in the order it is called."""

    reduction = "mean"

    def __init__(self):
        self.dtypes = []

    def __call__(self, log_probs, log_prob_lens, word_ids, target_lengths):
        self.dtypes.append(log_probs.dtype)
        return log_probs.sum() * 0 + float(len(self.dtypes))


def test_the_intermediate_losses_are_averaged_and_weighted(trainer_factory, make_batch):
    loss = RecordingLoss()
    trainer = trainer_factory(model=Inter(), loss_func=loss, inter_weight=0.2)
    trainer.model.train()
    # 0.8 * 1 + 0.2 * (2 + 3) / 2
    assert trainer._compute_loss(make_batch()).item() == pytest.approx(1.3)
    assert loss.dtypes == [torch.float32] * 3


def test_the_validation_loss_is_the_final_layers_alone(trainer_factory, make_batch):
    loss = RecordingLoss()
    trainer = trainer_factory(model=Inter(), loss_func=loss, inter_weight=0.2)
    assert trainer._valid_batch(make_batch()) == 1.0
    assert len(loss.dtypes) == 1


def test_a_plain_model_is_unaffected_by_the_weight(trainer_factory, make_batch):
    loss = RecordingLoss()
    trainer = trainer_factory(loss_func=loss, inter_weight=0.9)
    trainer.model.train()
    assert trainer._compute_loss(make_batch()).item() == 1.0


@pytest.mark.parametrize("weight", [-0.1, 1.0, 2.0])
def test_a_weight_that_drops_the_final_loss_is_refused(trainer_factory, weight):
    with pytest.raises(ValueError, match="inter_weight"):
        trainer_factory(inter_weight=weight)
