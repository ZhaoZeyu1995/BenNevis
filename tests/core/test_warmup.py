"""
The learning-rate warmup.

**Why it exists.** The transformer encoder scored 95.71% on
mini-librispeech under settings tuned for a BLSTM, and the first thing
to suspect is the one piece of machinery it needs and this project did
not have: attention models effectively require a learning-rate warmup.
Until there is one, "attention loses here" is a statement about the
optimiser rather than about the architecture, and a conformer would
meet the same wall.

**Why it is not a scheduler in the configuration.** `fit` steps every
entry of `self.schedulers` once an epoch and hands it the validation
loss, which is `ReduceLROnPlateau`'s signature. A warmup acts per
optimiser *update* -- it is over within an epoch or two of 894 batches
-- and torch's schedulers take `step(epoch=None)`, so passing a loss
would set `last_epoch` to a float. Neither the cadence nor the argument
fits.

What these pin is mostly the arithmetic, and one interaction that is
easy to get wrong and silent when wrong: a warmup that keeps writing a
scale of 1.0 after it finishes would overwrite every reduction
`ReduceLROnPlateau` makes, and the only symptom would be a learning
rate that never falls.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


def rates(trainer):
    return [g["lr"] for opt in trainer.optimizers for g in opt.param_groups]


def advance(trainer, batches):
    """Drive `_warm_up` the way `_train_batch` does, without a batch."""
    for _ in range(batches):
        if (trainer.step + 1) % trainer.accum_grad_steps == 0:
            trainer._warm_up()
        trainer.step += 1


class TestTheRateRises:
    def test_it_climbs_linearly_and_lands_on_the_configured_rate(self, trainer_factory):
        trainer = trainer_factory(warmup_steps=4)
        seen = []
        for _ in range(4):
            advance(trainer, 1)
            seen.append(rates(trainer)[0])
        assert seen == pytest.approx([0.025, 0.05, 0.075, 0.1])

    def test_it_never_exceeds_the_configured_rate(self, trainer_factory):
        # The failure that would make warmup actively harmful rather
        # than merely absent.
        trainer = trainer_factory(warmup_steps=3)
        advance(trainer, 30)
        assert rates(trainer)[0] <= 0.1

    def test_the_first_update_is_already_warmed(self, trainer_factory):
        """
        `_warm_up` runs before `opt.step()`, not after. Applied
        afterwards, the first update -- the one most likely to wreck an
        attention model -- would take the full rate, which is the whole
        thing a warmup exists to prevent.
        """
        trainer = trainer_factory(warmup_steps=10)
        advance(trainer, 1)
        assert rates(trainer)[0] == pytest.approx(0.01)

    def test_no_warmup_leaves_the_rate_alone(self, trainer_factory):
        # The default has to be exactly what every run before this did.
        trainer = trainer_factory()
        advance(trainer, 5)
        assert rates(trainer)[0] == pytest.approx(0.1)


class TestItCountsUpdatesRatherThanBatches:
    """
    `accum_grad_steps` makes the two different: at four accumulation
    steps a 500-update warmup spans 2,000 batches. Counting batches
    would shorten every warmup by that factor -- an off-by-a-constant
    that looks like a tuning failure rather than a bug.
    """

    def test_accumulation_stretches_the_warmup(self, trainer_factory):
        trainer = trainer_factory(warmup_steps=3, accum_grad_steps=2)
        advance(trainer, 2)  # one update
        assert rates(trainer)[0] == pytest.approx(0.1 / 3)
        advance(trainer, 2)  # two updates
        assert rates(trainer)[0] == pytest.approx(0.2 / 3)
        advance(trainer, 2)  # three: warm
        assert rates(trainer)[0] == pytest.approx(0.1)

    def test_a_batch_that_is_not_an_update_changes_nothing(self, trainer_factory):
        trainer = trainer_factory(warmup_steps=3, accum_grad_steps=2)
        advance(trainer, 1)
        assert rates(trainer)[0] == pytest.approx(
            0.1
        ), "the rate moved on a batch that did not step the optimiser"


class TestItHandsTheRateBack:
    """
    The interaction, and the one failure here that is silent.
    """

    def test_a_later_reduction_is_not_overwritten(self, trainer_factory):
        """
        Once warm, nothing may write a parameter group again --
        otherwise the next batch restores the configured rate over
        every `ReduceLROnPlateau` reduction, and the only symptom is a
        learning rate that never falls.
        """
        trainer = trainer_factory(warmup_steps=2)
        advance(trainer, 2)
        assert rates(trainer)[0] == pytest.approx(0.1)
        # The plateau scheduler's effect, applied the way it applies it.
        for opt in trainer.optimizers:
            for group in opt.param_groups:
                group["lr"] = 0.05
        advance(trainer, 10)
        assert rates(trainer)[0] == pytest.approx(
            0.05
        ), "the warmup overwrote a reduced learning rate"

    def test_the_base_rates_are_captured_before_training(self, trainer_factory):
        """
        The scale multiplies the *configured* rate rather than the live
        one. Reading the live rate would compound the scale every update
        and warm up to a fraction of the rate asked for -- 0.1 would
        reach 0.0039 over four updates rather than 0.1.
        """
        trainer = trainer_factory(warmup_steps=4)
        advance(trainer, 4)
        assert rates(trainer)[0] == pytest.approx(0.1)

    def test_every_parameter_group_is_warmed(self, trainer_factory):
        # An optimiser with per-group rates is how this project
        # configures the transformer -- conf/opts/transformer.yaml gives
        # the encoder and the output layer different optimisers, and a
        # warmup that reached only the first group would warm half a
        # model.
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.SGD(
            [
                {"params": [model.weight], "lr": 0.2},
                {"params": [model.bias], "lr": 0.4},
            ]
        )
        trainer = trainer_factory(model=model, optimizers=[opt], warmup_steps=2)
        advance(trainer, 1)
        assert rates(trainer) == pytest.approx([0.1, 0.2])
        advance(trainer, 1)
        assert rates(trainer) == pytest.approx([0.2, 0.4])
