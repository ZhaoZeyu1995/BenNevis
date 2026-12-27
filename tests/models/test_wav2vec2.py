"""
The wav2vec 2.0 encoder, on a tiny randomly initialised model.

Nothing is downloaded: the torchaudio bundle is replaced by a stub.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import types

import pytest

torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")

from BenNevis.models.wav2vec2 import Wav2Vec2Model  # noqa: E402

pytestmark = pytest.mark.torch


@pytest.fixture(params=["group_norm", "layer_norm"])
def build(request, monkeypatch, tmp_path):
    """`group_norm` is the base models' extractor and `layer_norm` the large's."""
    monkeypatch.chdir(tmp_path)

    def get_model(dl_kwargs=None):
        torch.manual_seed(0)
        return torchaudio.models.wav2vec2_model(
            extractor_mode=request.param,
            extractor_conv_layer_config=[(16, 10, 5), (16, 3, 2)],
            extractor_conv_bias=False,
            encoder_embed_dim=16,
            encoder_projection_dropout=0.0,
            encoder_pos_conv_kernel=4,
            encoder_pos_conv_groups=2,
            encoder_num_layers=2,
            encoder_num_heads=2,
            encoder_attention_dropout=0.0,
            encoder_ff_interm_features=32,
            encoder_ff_interm_dropout=0.0,
            encoder_dropout=0.0,
            encoder_layer_norm_first=request.param == "layer_norm",
            encoder_layer_drop=0.9,
            aux_num_out=None,
        )

    bundle = types.SimpleNamespace(get_model=get_model)
    monkeypatch.setattr(torchaudio.pipelines, "TINY", bundle, raising=False)

    def make(**kwargs):
        return Wav2Vec2Model("TINY", 16, 2, odim=5, **kwargs)

    return make


def waves(*lengths):
    torch.manual_seed(1)
    batch = torch.zeros(len(lengths), max(lengths))
    for row, length in enumerate(lengths):
        # A different level in each row, so batch-wide statistics would show.
        batch[row, :length] = torch.randn(length) * (1 + 4 * row)
    return batch, torch.tensor(lengths)


def test_an_utterance_does_not_depend_on_its_batch(build):
    net = build().eval()
    x, xlens = waves(800, 2000)
    with torch.no_grad():
        together, lens = net(x, xlens)
        alone, one = net(x[:1, :800], xlens[:1])
    assert lens[0] == one[0] == alone.size(1)
    assert torch.allclose(together[0, : lens[0]], alone[0], atol=1e-5)


def test_without_padding_the_features_are_torchaudios(build):
    net = build().eval()
    x, xlens = waves(1000, 1000)
    with torch.no_grad():
        ours, lens = net.extract(x, xlens)
        theirs, their_lens = net.wav2vec2.model.feature_extractor(x, xlens)
        assert torch.equal(lens, their_lens)
        assert torch.allclose(ours, theirs, atol=1e-5)
        encoded = net.wav2vec2.model.encoder(theirs, their_lens)
        assert torch.allclose(net.encode(ours, lens), encoded, atol=1e-4)


def test_every_trainable_parameter_gets_a_gradient(build):
    """LayerDrop is 0.9 in the stub, and DDP refuses a layer it skipped."""
    net = build().train()
    net(*waves(800, 1000))[0].sum().backward()
    missing = [
        n for n, p in net.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not missing


def test_masking_is_for_training_only(build):
    mask = dict(num_freq_masks=0, num_time_masks=4, time_mask_width=20)
    net = build(mask=mask)
    x, xlens = waves(2000, 2000)
    with torch.no_grad():
        net.eval()
        plain = net(x, xlens)[0]
        assert torch.equal(plain, net(x, xlens)[0])
        net.train()
        assert not torch.allclose(plain, net(x, xlens)[0])


def test_no_masking_by_default(build):
    net = build()
    x, xlens = waves(1000, 1000)
    with torch.no_grad():
        assert torch.equal(net.eval()(x, xlens)[0], net.train()(x, xlens)[0])
