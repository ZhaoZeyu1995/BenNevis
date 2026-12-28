"""
Every encoder type `rnnp.Encoder` documents can be built and run.

`gru` and `grup` could not be built, and the types without the final `p`
failed in `forward` unless `eprojs` happened to equal the recurrent width.

Tier 1b: it builds real encoders.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import itertools

import pytest

torch = pytest.importorskip("torch")

from BenNevis.models.rnnp import RNN, RNNP, VGG2L, Encoder  # noqa: E402

pytestmark = pytest.mark.torch

ETYPES = [
    "".join(parts)
    for parts in itertools.product(["", "vgg"], ["", "b"], ["lstm", "gru"], ["", "p"])
]


@pytest.mark.parametrize("etype", ETYPES)
def test_every_documented_type_runs(etype):
    # Three widths that all differ, with eprojs unlike both eunits and
    # 2 * eunits, so that no mismatch can cancel out.
    encoder = Encoder(etype, 8, 2, 6, 5, 3, [1, 1], 0.0)
    log_probs, lens, _ = encoder(torch.randn(2, 12, 8), torch.tensor([12, 9]))

    frames = 3 if etype.startswith("vgg") else 12
    assert log_probs.shape == (2, frames, 3)
    assert max(int(n) for n in lens) == frames
    assert torch.allclose(log_probs[0].exp().sum(-1), torch.ones(frames))

    rnn = encoder.enc[-1]
    assert isinstance(rnn, RNNP if etype.endswith("p") else RNN)
    assert rnn.typ == etype.replace("vgg", "").rstrip("p")
    assert isinstance(encoder.enc[0], VGG2L) == etype.startswith("vgg")


@pytest.mark.parametrize("etype", ["rnn", "gru2", "vgg", "ggru", "pgru"])
def test_an_unknown_type_is_refused(etype):
    with pytest.raises(AssertionError, match=etype):
        Encoder(etype, 8, 2, 6, 5, 3, [1, 1], 0.0)
