"""
Mixed precision for the encoder's forward pass.

**CLAUDE.md stated the rule for this before the machinery existed.** "Do
not put the k2 graph loss inside `torch.autocast`. FST intersection and
score accumulation are numerically delicate; autocast the encoder
forward and compute the loss in fp32" has been in the file for months,
and there was no `autocast` and no `GradScaler` anywhere in the package
-- so the rule described a lane nothing could enter. That is the
"a replacement nothing calls is not a replacement" shape with the
replacement missing as well as the call.

**What these tests can and cannot reach.** No tier of this project has a
CUDA device, and autocast is CUDA-only here by construction, so the
*speed* is unmeasurable in CI and the *numerics* of an fp16 forward are
unreachable. What is reachable, and is what goes wrong silently, is the
wiring: that the loss is handed fp32 whatever the encoder returns, that
the gradient is unscaled before it is clipped, that the prediction path
is untouched, and that a request for it on a device that cannot do it is
refused rather than ignored.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import contextlib

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


class HalfModel(torch.nn.Module):
    """
    An encoder that returns fp16, as one under autocast would.

    This is what makes the fp32 boundary testable without a GPU: the
    cast in `_compute_loss` is what must bring it back, and a model
    returning half precision exercises that line on any device.
    """

    def __init__(self, idim=4, odim=3):
        super().__init__()
        self.proj = torch.nn.Linear(idim, odim)

    def forward(self, inputs, input_lens):
        return self.proj(inputs).log_softmax(-1).half(), input_lens


class TestItIsOffUnlessAskedFor:
    def test_the_default_is_off(self, trainer_factory):
        assert trainer_factory().amp is False

    def test_the_context_is_null_when_off(self, trainer_factory):
        trainer = trainer_factory()
        held = trainer._autocast()
        assert isinstance(held, contextlib.nullcontext)

    def test_asking_for_it_off_cuda_raises_rather_than_downgrading(
        self, trainer_factory
    ):
        """
        The explicitly-requested-device rule, applied to precision: a run
        that asked for mixed precision and quietly got fp32 would waste
        hours before anyone noticed, and on the CPU autocast is bfloat16
        and *slower* than the fp32 it would replace.
        """
        with pytest.raises(ValueError) as raised:
            trainer_factory(amp=True)
        assert "cuda" in str(raised.value).lower()

    def test_the_scaler_exists_and_is_disabled(self, trainer_factory):
        # Present rather than None, so `_train_batch` needs no branch.
        trainer = trainer_factory()
        assert trainer.scaler is not None
        assert trainer.scaler.is_enabled() is False


class TestTheLossIsHandedFloat32:
    """
    The boundary that makes this safe, tested where it can be tested.
    """

    def test_a_half_precision_encoder_still_feeds_the_loss_fp32(
        self, trainer_factory, make_batch
    ):
        seen = {}

        def spy(log_probs, log_prob_lens, word_ids, target_lengths):
            seen["dtype"] = log_probs.dtype
            return log_probs.float().sum() * 0

        trainer = trainer_factory(model=HalfModel())
        trainer.loss_func.__call__ = spy
        trainer.loss_func = _Callable(spy, reduction="mean")
        trainer.step = 0
        trainer._train_batch(make_batch())
        assert seen["dtype"] == torch.float32, (
            f"the graph loss was handed {seen['dtype']}, and k2's "
            f"intersection and score accumulation are fp32 by rule"
        )

    def test_the_cast_is_a_no_op_for_an_fp32_encoder(self, trainer_factory, make_batch):
        # Nothing may change for a run that did not ask for this, which
        # is what lets the ledger stand.
        seen = {}

        def spy(log_probs, log_prob_lens, word_ids, target_lengths):
            seen["dtype"] = log_probs.dtype
            return log_probs.sum() * 0

        trainer = trainer_factory()
        trainer.loss_func = _Callable(spy, reduction="mean")
        trainer.step = 0
        trainer._train_batch(make_batch())
        assert seen["dtype"] == torch.float32


class TestTheScalerIsUsedInTheRightOrder:
    """
    `unscale_` before the clip, or `grad_max_norm` stops binding.

    Not an error -- a clip applied to a scaled gradient simply compares
    against a threshold thousands of times the configured one and never
    fires. On this recipe that is the setting which makes its learning
    rate usable at all: unclipped at 1e-3 the model collapsed to
    near-all-blank, 94.83% WER.
    """

    def test_the_gradient_is_unscaled_before_it_is_clipped(
        self, trainer_factory, make_batch, monkeypatch
    ):
        order = []
        trainer = trainer_factory(accum_grad_steps=1, grad_max_norm=5.0)

        real_unscale = trainer.scaler.unscale_

        def unscale(optimizer):
            order.append("unscale")
            # The real one raises when the scaler is disabled, which is
            # the case on every CPU tier, so the call is recorded and
            # not forwarded. The *order* is the property under test.
            return None

        monkeypatch.setattr(trainer.scaler, "unscale_", unscale)
        monkeypatch.setattr(
            torch.nn.utils,
            "clip_grad_norm_",
            lambda *a, **k: order.append("clip"),
        )
        trainer.step = 0
        trainer._train_batch(make_batch())
        assert order == ["unscale", "clip"], order
        assert real_unscale is not None

    def test_no_clip_means_no_unscale(self, trainer_factory, make_batch, monkeypatch):
        # `scaler.step` unscales for itself, so an unconditional
        # `unscale_` would be a second one and raise.
        order = []
        trainer = trainer_factory(accum_grad_steps=1, grad_max_norm=None)
        monkeypatch.setattr(
            trainer.scaler, "unscale_", lambda opt: order.append("unscale")
        )
        trainer.step = 0
        trainer._train_batch(make_batch())
        assert order == []

    def test_the_scale_is_updated_once_a_group(
        self, trainer_factory, make_batch, monkeypatch
    ):
        updates = []
        trainer = trainer_factory(accum_grad_steps=3)
        monkeypatch.setattr(trainer.scaler, "update", lambda *a: updates.append(1))
        batch = make_batch()
        for step in range(6):
            trainer.step = step
            trainer._train_batch(batch)
        assert len(updates) == 2, (
            f"the scale was updated {len(updates)} times in two groups; "
            f"updating per micro-batch lowers it on gradients that were "
            f"never applied"
        )


class TestThePredictionPathIsUntouched:
    def test_predict_does_not_autocast(self, trainer_factory, monkeypatch):
        """
        `_predict_batch` writes the posteriors the decoder reads, so fp16
        there would move every WER in both ledgers. This project has
        already paid once for a prediction path that silently differed
        from what was intended -- `F.dropout` left dropout on at decode
        time, for 0.96 points.
        """
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent.parent.parent
            / "BenNevis"
            / "core"
            / "trainer.py"
        ).read_text()
        tree = ast.parse(source)
        predict = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_predict_batch"
        )
        names = [
            node.attr for node in ast.walk(predict) if isinstance(node, ast.Attribute)
        ]
        assert "_autocast" not in names, (
            "_predict_batch autocasts, so the posteriors the decoder "
            "reads would be computed in fp16 and every WER would move"
        )

    def test_compute_loss_does_autocast(self):
        """
        The paired half: a test that only forbids something passes when
        the thing it guards has been deleted.
        """
        import ast
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent.parent.parent
            / "BenNevis"
            / "core"
            / "trainer.py"
        ).read_text()
        tree = ast.parse(source)
        compute = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_compute_loss"
        )
        names = [
            node.attr for node in ast.walk(compute) if isinstance(node, ast.Attribute)
        ]
        assert "_autocast" in names


class _Callable:
    """A loss stand-in with the `reduction` attribute Trainer asserts."""

    def __init__(self, func, reduction):
        self._func = func
        self.reduction = reduction

    def __call__(self, *args, **kwargs):
        return self._func(*args, **kwargs)
