"""
`RNNP` must not drop activations once it is in `eval()`.

Tier 1b: it builds a real encoder, so it carries the `torch` marker.

**The defect this file exists for.**
`torch.nn.functional.dropout`'s signature is
`(input, p=0.5, training=True, inplace=False)`, so the *functional* form
never consults the calling module's mode -- `training` defaults to
**True**. `RNNP.forward` called `F.dropout(xs_pad, p=self.dropout)`
between its projection layers, which meant 10% of the encoder's
inter-layer activations were zeroed and the rest scaled by 1/0.9 at
**prediction** time, through `Trainer._predict_batch`'s `model.eval()`
and `torch.inference_mode()` alike. Neither has any bearing on it.

**How it was found, which is why the assertions are shaped as they
are.** Four decodes of one fixed checkpoint read 47.52%, 47.38%, 47.29%
and 47.47%, two of them identical code on the same processor model and
17 word errors apart. The arc order was the hypothesis;
`decode-faster` refuted it, since it reads Kaldi's `TLG.fst` and never
sees our graph, and its hypotheses moved too. The capture manifests for
the same-processor pair agree on **37,220 of 37,222 leaves** -- every
feature statistic, every FST digest, every lang table -- and differ on
the capture date and `hyp.wrd.trn`. Identical features, identical
graph, a deterministic C++ decoder, different words: the posteriors
were not a function of the checkpoint.

**Why nothing caught it.** `run/train.py` calls `setup_seed(1368)` and
`run/predict.py` seeds nothing, so training and validation repeated
their dropout draws across runs and runners -- which is the
six-decimal validation-loss agreement on record -- while every
prediction drew fresh masks. So "training is bit-reproducible" was
really "training is seeded", and the one lane without a seed was the
one whose output moved.

The property asserted here is the one that cannot be had by inspection:
**two eval-mode forwards of the same input are bit-identical**, and a
training-mode pair is not. The second half is what stops a fix that
disables dropout everywhere from passing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

from BenNevis.models.rnnp import RNNP  # noqa: E402


def encoder(dropout=0.5):
    """
    A small `RNNP` with the recipe's shape and a loud dropout rate.

    Three layers, because the dropout sits between layers and a
    one-layer encoder has none -- `if layer < self.elayers - 1`. The
    rate is 0.5 rather than the recipe's 0.1 so a surviving mask is
    obvious rather than marginal, and the weights are seeded so the
    numbers below are the module's and not the draw's.
    """
    torch.manual_seed(1368)
    return RNNP(idim=8, elayers=3, cdim=6, hdim=5, subsample=[1, 1, 1], dropout=dropout)


@pytest.fixture
def batch():
    torch.manual_seed(7)
    return torch.randn(2, 11, 8), torch.tensor([11, 9])


@pytest.mark.torch
class TestEvalIsDeterministic:
    def test_two_eval_forwards_agree_to_the_bit(self, batch):
        """
        The whole defect, stated as the user sees it: a fixed checkpoint
        and a fixed utterance give one answer. Measured at 0.0185 of
        disagreement on the shipped code.
        """
        xs, ilens = batch
        model = encoder()
        model.eval()
        with torch.no_grad():
            first, _, _ = model(xs, ilens)
            second, _, _ = model(xs, ilens)
        assert torch.equal(first, second), (
            f"two eval-mode forwards of one input differ by "
            f"{(first - second).abs().max().item():.6g}; dropout is "
            f"ignoring eval(), which is F.dropout's training=True default"
        )

    def test_inference_mode_does_not_rescue_it(self, batch):
        """
        `Trainer._predict_batch` runs under `torch.inference_mode()`, and
        that was read as covering this. It does not: inference mode
        governs autograd recording, not a module's choice of mask.
        """
        xs, ilens = batch
        model = encoder()
        model.eval()
        with torch.inference_mode():
            first, _, _ = model(xs, ilens)
            second, _, _ = model(xs, ilens)
        assert torch.equal(first, second)

    def test_the_scale_is_not_applied_either(self, batch):
        """
        Dropout does two things, and a fix that only stopped the zeroing
        would leave the 1/(1-p) scaling. Compared against a module built
        with no dropout at all, which is the same arithmetic the mask
        should be absent from.
        """
        xs, ilens = batch
        with torch.no_grad():
            dropping = encoder(dropout=0.5).eval()(xs, ilens)[0]
            none = encoder(dropout=0.0).eval()(xs, ilens)[0]
        assert torch.allclose(dropping, none, atol=0.0, rtol=0.0), (
            f"eval() with p=0.5 disagrees with p=0.0 by "
            f"{(dropping - none).abs().max().item():.6g}, so the mask or "
            f"its 1/(1-p) scaling is still being applied"
        )


@pytest.mark.torch
class TestTrainingStillDrops:
    """
    The other side, which is what stops this being passed by a fix that
    removes the dropout rather than conditioning it. Training is seeded,
    so two forwards agree only because the seed is reset -- here it is
    deliberately not.
    """

    def test_two_training_forwards_differ(self, batch):
        xs, ilens = batch
        model = encoder()
        model.train()
        first, _, _ = model(xs, ilens)
        second, _, _ = model(xs, ilens)
        assert not torch.equal(first, second), (
            "two training-mode forwards agree, so dropout is not being "
            "applied in training either -- the fix is conditioning on "
            "self.training, not deleting the call"
        )

    def test_the_mode_is_what_decides(self, batch):
        """
        `self.training` is the only thing between the two behaviours, so
        flipping it on one module must move the answer. Asserted on one
        instance rather than two, so no weight difference can stand in.
        """
        xs, ilens = batch
        model = encoder()
        model.eval()
        with torch.no_grad():
            quiet = model(xs, ilens)[0]
        model.train()
        with torch.no_grad():
            noisy = model(xs, ilens)[0]
        assert not torch.equal(quiet, noisy)
