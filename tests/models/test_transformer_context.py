"""
The transformer's positional-embedding bound.

**Why this exists.** `TransformerModel.forward` carried an assert that
could not fail and did not check the thing that can. It compared
`x.size(2)` with `positional_embedding.size(1)` -- the feature dimension
against itself, which `Conv1dSubsampling*` guarantees by construction
because it is built with `odim=n_state` -- so the condition was
vacuously true. Its failure message referred to `self.rank` and
`self.whisper_enc`, neither of which exists on the class, so had it ever
fired it would have raised `AttributeError` while formatting the message
and reported nothing about the cause.

Meanwhile the real limit went unchecked. `positional_embedding[:T]` with
`T` above `n_ctx` yields `n_ctx` rows rather than `T`, and the addition
then fails as a broadcast error naming two shapes and no setting -- met
on a corpus's longest utterance, hours into a training run.

So this pins the bound in both directions: that a sequence inside
`n_ctx` is accepted, and that one outside it is refused by a message
naming the frame count, the limit and what to change. The second is the
one the old code could not do; the first is what stops a fix that
refuses everything.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

from BenNevis.models.transformer import TransformerModel  # noqa: E402

pytestmark = pytest.mark.torch


def model(n_ctx, input_layer="ConvSub4"):
    torch.manual_seed(1368)
    return TransformerModel(
        n_mels=8,
        n_ctx=n_ctx,
        n_state=16,
        n_head=2,
        n_layer=1,
        odim=5,
        input_layer=input_layer,
    )


class TestTheContextBound:
    def test_a_sequence_inside_the_bound_runs(self):
        # Paired with the refusal below so that a bound which rejected
        # everything could not pass: a guard is only as good as the case
        # it lets through.
        net = model(n_ctx=64)
        frames = 100  # 100 -> 25 after ConvSub4, inside 64
        out, lens = net(torch.randn(2, frames, 8), torch.tensor([frames, frames]))
        assert out.shape[0] == 2
        assert out.shape[2] == 5
        assert int(lens[0]) == 25

    def test_a_sequence_past_the_bound_is_refused_clearly(self):
        net = model(n_ctx=8)
        frames = 200  # 200 -> 50 after ConvSub4, past 8
        with pytest.raises(ValueError) as caught:
            net(torch.randn(1, frames, 8), torch.tensor([frames]))
        message = str(caught.value)
        assert "50" in message, "the message must name the frame count"
        assert "8" in message, "the message must name the limit"
        assert "n_ctx" in message, "the message must name what to change"

    def test_the_refusal_is_not_an_attribute_error(self):
        """
        The old message formatted `self.rank` and `self.whisper_enc`, so
        the error path itself was broken. Asserted as the *type*, because
        an `AttributeError` here would be raised from inside the guard
        and would look like a missing feature rather than a long input.
        """
        net = model(n_ctx=8)
        frames = 200
        with pytest.raises(ValueError):
            net(torch.randn(1, frames, 8), torch.tensor([frames]))
        assert not hasattr(net, "rank")
        assert not hasattr(net, "whisper_enc")

    def test_exactly_the_bound_is_accepted(self):
        # The boundary, because this project's own lesson is that a
        # boundary is only tested at the boundary -- an off-by-one here
        # would waste the last row of the embedding or reject a sequence
        # that fits.
        net = model(n_ctx=25)
        frames = 100  # exactly 25 after ConvSub4
        out, _ = net(torch.randn(1, frames, 8), torch.tensor([frames]))
        assert out.shape[1] == 25
