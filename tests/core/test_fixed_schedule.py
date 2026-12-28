"""
A scheduler with set epochs, stepped by the real `Trainer.fit`.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


@pytest.mark.parametrize("warmup_steps", [None, 3])
def test_the_rate_falls_at_the_milestones(
    process_group, dataset_for_logs, tmp_path, monkeypatch, warmup_steps
):
    """It must not be handed the loss, which it would take for an epoch."""
    from omegaconf import OmegaConf

    monkeypatch.setenv("WANDB_MODE", "disabled")
    trainer, loader, valid = dataset_for_logs(
        tmp_path,
        max_epochs=6,
        warmup_steps=warmup_steps,
        config=OmegaConf.create({"logger": {"project": None, "name": "t"}}),
    )
    (optimiser,) = trainer.optimizers
    trainer.schedulers = [
        torch.optim.lr_scheduler.MultiStepLR(optimiser, milestones=[3, 5], gamma=0.5)
    ]
    rates = []
    epoch = trainer._train_epoch

    def recorded():
        loss = epoch()
        rates.append(optimiser.param_groups[0]["lr"])
        return loss

    monkeypatch.setattr(trainer, "_train_epoch", recorded)
    trainer.fit(loader, valid)
    assert rates[2:] == pytest.approx([0.01, 0.005, 0.005, 0.0025])
