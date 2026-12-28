"""
The factorised TDNN, against Kaldi's recipe and against its own definition.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from BenNevis.models.tdnnf import TdnnfModel, constrain_orthonormal  # noqa: E402

pytestmark = pytest.mark.torch

CONF = (
    Path(__file__).resolve().parents[2]
    / "egs/mini_librispeech/asr/conf/model/tdnnf.yaml"
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = TdnnfModel(n_mels=8, odim=5, dim=32, bottleneck=8, prefinal_dim=12)
    # The output layer starts at nought, which would hide every difference.
    torch.nn.init.normal_(model.olayer.weight)
    return model


def test_the_recipe_has_as_many_parameters_as_kaldis():
    """
    Kaldi reports 5,210,944 for run_tdnn_1j.sh. The i-vector's 100 inputs to
    the first layer and the cross-entropy branch are what this leaves out.
    """
    kwargs = yaml.safe_load(CONF.read_text())["kwargs"]
    model = TdnnfModel(**{**kwargs, "n_mels": 40, "odim": 2336})
    ivector = 100 * 768
    branch = (192 * 768 + 768) + 768 * 192 + (192 * 2336 + 2336)
    count = sum(p.numel() for p in model.parameters())
    assert count == 5_210_944 - ivector - branch


@pytest.mark.parametrize("frames", [1, 2, 3, 4, 29, 30, 31])
def test_a_third_of_the_frames_come_out(model, frames):
    out, lens = model(torch.randn(1, frames, 8), torch.tensor([frames]))
    assert out.shape == (1, (frames + 2) // 3, 5)
    assert lens.tolist() == [out.size(1)]
    assert torch.allclose(out.exp().sum(-1), torch.ones(out.shape[:2]))


@pytest.mark.parametrize("training", [True, False])
def test_padding_changes_nothing(model, training):
    # Fourteen batch norms amplify float32's rounding to about 1e-3. In float64
    # the gap is 9e-12, and leaving a bottleneck unmasked makes it 15.
    model.train(training)
    x = torch.randn(2, 40, 8)
    lens = torch.tensor([40, 31])
    x[1, 31:] = 0
    short, short_lens = model(x, lens)
    padded = torch.full((2, 70, 8), 50.0)
    padded[:, :40] = x
    padded[1, 31:] = -50.0
    long, long_lens = model(padded, lens)
    assert short_lens.tolist() == long_lens.tolist() == [14, 11]
    for row, length in enumerate(short_lens.tolist()):
        assert torch.allclose(
            short[row, :length], long[row, :length], rtol=0, atol=1e-2
        )


def test_the_context_is_the_strides(model):
    """
    The deltas see 1 frame a side, the layers before the subsampling 1 + 1 + 1
    and the eight after it 3 each: 28 frames a side of the output's centre.
    """
    model.eval()
    x = torch.randn(1, 121, 8, requires_grad=True)
    out, _ = model(x, torch.tensor([121]))
    out[0, 20, 0].backward()
    seen = x.grad[0].abs().sum(-1).nonzero().flatten()
    assert (seen.min().item(), seen.max().item()) == (60 - 28, 60 + 28)


def test_every_parameter_is_trained(model):
    out, _ = model(torch.randn(2, 40, 8), torch.tensor([40, 31]))
    out[..., 0].sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


class TestTheConstraint:
    @staticmethod
    def error(weight):
        rows = weight.reshape(weight.size(0), -1)
        gram = rows @ rows.T
        gram = gram / gram.diagonal().mean()
        return (gram - torch.eye(len(gram))).norm().item()

    def test_it_converges_and_keeps_the_scale(self):
        torch.manual_seed(1)
        weight = 3 * torch.randn(8, 20, 2)
        before = weight.norm().item()
        assert self.error(weight) > 0.5
        for _ in range(100):
            constrain_orthonormal(weight)
        assert self.error(weight) < 1e-4
        # Each step is orthogonal to the matrix, so its size hardly moves.
        assert weight.norm().item() == pytest.approx(before, rel=0.2)

    def test_a_semi_orthogonal_matrix_stays_put(self):
        weight = 2.5 * torch.linalg.qr(torch.randn(20, 8)).Q.T
        after = weight.clone()
        constrain_orthonormal(after)
        assert torch.allclose(after, weight, atol=1e-5)

    def test_more_rows_than_columns_is_refused(self):
        with pytest.raises(ValueError, match="no more rows"):
            constrain_orthonormal(torch.randn(5, 4))

    def test_it_runs_every_fourth_update_on_every_bottleneck(self, model):
        weights = model.constrained()
        # Twelve layers and the two around the last hidden one.
        assert len(weights) == 14
        before = [w.clone() for w in weights]
        for _ in range(3):
            model.after_update()
        assert all(torch.equal(a, b) for a, b in zip(before, weights))
        model.after_update()
        assert not any(torch.equal(a, b) for a, b in zip(before, weights))
