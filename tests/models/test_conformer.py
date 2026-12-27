"""
The Conformer encoder.

`BenNevis/models/conformer.py` was an **empty file** and CLAUDE.md's layout
table claimed a conformer among the encoders for as long as it existed. What
these tests pin is the four places where this architecture can be wrong
without failing:

**The relative-position shift.** The trick that turns a `(T, 2T-1)` matrix of
per-distance scores into the `(T, T)` matrix attention wants is a pad and a
reshape, and an off-by-one in it is worth a slightly worse model and nothing
to read. So there is an explicit `O(T^2)` gather here as the oracle, which is
the standard this project holds its FST probes and its decoder to.

**The convolution module's masking.** The depthwise convolution spans
`conv_kernel` frames, so without masking, padding reaches up to
`(conv_kernel - 1) // 2` real frames at the end of every utterance -- 7 by
default, 70ms -- and the attention mask next door does nothing about it. The
test is the transformer's: change what is *in* the padding and require every
valid frame to be bit-identical, paired with an assertion that the padded
frames did move.

**BatchNorm over a padded batch.** The paper's norm takes the padding as
samples, so its statistics depend on how ragged the batch happened to be.
`MaskedBatchNorm1d` is gated against stock `nn.BatchNorm1d` applied to the
valid frames alone, which is exactly what it claims to be.

**Dropout outside `training`.** `scaled_dot_product_attention`'s `dropout_p`
is not mode-aware, the same trap as `torch.nn.functional.dropout`'s
`training`, which cost this project 0.96 points of WER.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from BenNevis.models.conformer import (  # noqa: E402
    ConformerBlock,
    ConformerModel,
    ConformerRelativeAttention,
    ConvolutionModule,
    MaskedBatchNorm1d,
    RelativePositionalEncoding,
)
from BenNevis.utils.nets import relative_sinusoids  # noqa: E402

pytestmark = pytest.mark.torch

LAYERS = ["ConvSub2", "ConvSub3", "ConvSub4", "ConvSub6", "ConvSub8"]
NORMS = ["layer", "batch"]


def model(input_layer="ConvSub2", n_layer=2, **kwargs):
    torch.manual_seed(1368)
    settings = dict(
        n_mels=8,
        n_ctx=256,
        n_state=16,
        n_head=2,
        n_layer=n_layer,
        odim=5,
        input_layer=input_layer,
    )
    settings.update(kwargs)
    return ConformerModel(**settings)


def naive_shift(scores):
    """
    The oracle for `ConformerRelativeAttention.shift`, written out.

    `scores[..., i, k]` holds the query at `i` against the distance in row
    `k`, which for a `T`-frame batch is `T - 1 - k`. Attention wants the
    query at `i` against the key at `j`, whose distance is `i - j`, so the
    entry wanted at `(i, j)` sits at `k = T - 1 - i + j`.
    """
    batch, heads, frames, _ = scores.shape
    out = scores.new_zeros(batch, heads, frames, frames)
    for i in range(frames):
        for j in range(frames):
            out[:, :, i, j] = scores[:, :, i, frames - 1 - i + j]
    return out


class TestTheRelativePositionShift:
    @pytest.mark.parametrize("frames", [1, 2, 3, 5, 8, 17])
    def test_against_the_naive_gather(self, frames):
        torch.manual_seed(frames)
        scores = torch.randn(2, 3, frames, 2 * frames - 1)
        assert torch.equal(
            ConformerRelativeAttention.shift(scores),
            naive_shift(scores),
        )

    def test_the_oracle_is_not_the_identity(self):
        # So that a `shift` which simply sliced the first `T` columns could
        # not pass by agreeing with an oracle that did the same.
        scores = torch.randn(1, 1, 5, 9)
        assert not torch.equal(naive_shift(scores), scores[..., :5])

    def test_it_reads_the_column_the_distance_names(self):
        """
        The index mapping on its own, which is where an off-by-one would
        live. Filling each row with its own column indices makes the shift's
        choice readable: the entry at `(i, j)` must be the index
        `T - 1 - i + j`, the row of the table holding the distance `i - j`.

        Stated about the **indices** rather than about the values, because
        the values at one distance are not equal across queries -- they are
        `(q_i + v) . r_{i-j}` and differ with `q_i`. An earlier version of
        this test asserted that equality and was simply wrong about the
        architecture.
        """
        frames = 6
        columns = torch.arange(2 * frames - 1, dtype=torch.float32)
        scores = columns.expand(1, 1, frames, 2 * frames - 1).contiguous()
        shifted = ConformerRelativeAttention.shift(scores)
        for i in range(frames):
            for j in range(frames):
                assert int(shifted[0, 0, i, j]) == frames - 1 - i + j

    def test_the_distance_is_zero_on_the_diagonal(self):
        # The sanity check that catches a mapping shifted as a whole: a
        # query attending to itself is at distance 0, which the table holds
        # in its middle row, `T - 1`.
        frames = 7
        columns = torch.arange(2 * frames - 1, dtype=torch.float32)
        scores = columns.expand(1, 1, frames, 2 * frames - 1).contiguous()
        shifted = ConformerRelativeAttention.shift(scores)
        for i in range(frames):
            assert int(shifted[0, 0, i, i]) == frames - 1


class TestThePositionsHandedToAttention:
    def test_the_window_is_exactly_the_batch_s_own_table(self):
        """
        The other place an off-by-one hides: the slice out of the `n_ctx`
        table. For a `T`-frame batch it must be the `T`-frame table itself,
        which is the complete statement of the property rather than a
        check on its shape.
        """
        pos = RelativePositionalEncoding(n_state=16, n_ctx=64, dropout=0.0).eval()
        x = torch.randn(1, 10, 16)
        _, positions = pos(x)
        assert torch.equal(positions, relative_sinusoids(10, 16))

    def test_the_positions_are_not_added_to_the_input(self):
        """
        What makes this encoding *relative*: the input is scaled and left
        alone, and the distances go to the attention instead. An absolute
        encoding adds them here, and the two are easy to conflate when the
        same class name appears in both files.
        """
        pos = RelativePositionalEncoding(n_state=16, n_ctx=64, dropout=0.0).eval()
        x = torch.randn(1, 10, 16)
        scaled, _ = pos(x)
        assert torch.allclose(scaled, x * math.sqrt(16), atol=1e-6)

    def test_a_sequence_past_the_table_is_refused_clearly(self):
        net = model(n_ctx=8, input_layer="ConvSub4")
        frames = 200  # 50 after ConvSub4, past 8
        with pytest.raises(ValueError) as caught:
            net(torch.randn(1, frames, 8), torch.tensor([frames]))
        message = str(caught.value)
        assert "50" in message, "the message must name the frame count"
        assert "8" in message, "the message must name the limit"
        assert "n_ctx" in message, "the message must name what to change"

    def test_a_sequence_inside_it_runs(self):
        # Paired, so a bound that refused everything could not pass.
        net = model(n_ctx=64, input_layer="ConvSub4")
        frames = 100
        out, lens = net(torch.randn(2, frames, 8), torch.tensor([frames, frames]))
        assert out.shape == (2, 25, 5)
        assert int(lens[0]) == 25


class TestTheConvolutionModule:
    @pytest.mark.parametrize("kernel", [3, 15, 31])
    def test_the_receptive_field_is_the_kernel_and_is_centred(self, kernel):
        """
        A frame's context must be `kernel` wide and symmetric about it. The
        kernel and the padding are two numbers that have to agree for that,
        and a mismatch shifts every frame's context without failing --
        which would move the alignment and not the WER, so nothing would
        notice.

        The perturbation varies *across* channels on purpose: the module
        begins with a `LayerNorm`, which removes a constant added to every
        channel of a frame, so a uniform perturbation measures nothing.
        """
        torch.manual_seed(1368)
        module = ConvolutionModule(16, kernel=kernel, norm="layer", dropout=0.0)
        module.eval()
        quiet = torch.randn(1, 81, 16)
        loud = quiet.clone()
        loud[0, 40] = 3.0 * torch.randn(16)
        with torch.no_grad():
            gap = (module(quiet) - module(loud)).abs().max(dim=-1).values[0]
        touched = (gap > 1e-5).nonzero().flatten().tolist()
        half = (kernel - 1) // 2
        assert touched == list(range(40 - half, 40 + half + 1))

    @pytest.mark.parametrize("norm", NORMS)
    def test_the_padding_cannot_reach_a_real_frame(self, norm):
        """
        The module on its own, so a failure here is not confused with the
        attention mask next door.
        """
        torch.manual_seed(1368)
        module = ConvolutionModule(16, kernel=15, norm=norm, dropout=0.0).eval()
        length = 30
        keep = torch.zeros(1, 60, dtype=torch.bool)
        keep[0, :length] = True
        quiet = torch.zeros(1, 60, 16)
        quiet[0, :length] = torch.randn(length, 16)
        loud = quiet.clone()
        loud[0, length:] = 5.0 * torch.randn(60 - length, 16)
        with torch.no_grad():
            from_quiet = module(quiet, keep=keep)
            from_loud = module(loud, keep=keep)
            unmasked_quiet = module(quiet)
            unmasked_loud = module(loud)
        assert torch.equal(from_quiet[0, :length], from_loud[0, :length])

        # The paired half, and **not** the one the model-level test uses.
        # With the mask in place the padded frames are zeroed on the way in,
        # so their outputs are identical too -- there is nothing left of the
        # garbage to differ. What shows this test discriminates is that
        # *without* the mask the valid frames do move, which is the defect
        # being guarded against.
        drift = (
            (unmasked_quiet[0, :length] - unmasked_loud[0, :length]).abs().max().item()
        )
        assert drift > 1e-3, (
            "the padding did not reach a valid frame even unmasked, so this "
            f"batch cannot show the mask doing anything (drift {drift})"
        )

    def test_an_even_kernel_is_refused(self):
        # An even kernel cannot be centred, so `padding=(k-1)//2` would
        # both change the frame count and skew every frame's context.
        with pytest.raises(ValueError) as caught:
            ConvolutionModule(16, kernel=16)
        assert "odd" in str(caught.value)

    def test_an_unknown_norm_is_refused(self):
        with pytest.raises(ValueError) as caught:
            ConvolutionModule(16, norm="instance")
        assert "conv_norm" in str(caught.value)


class TestMaskedBatchNorm:
    def test_it_is_stock_batchnorm_over_the_valid_frames(self):
        """
        The oracle: stock `nn.BatchNorm1d` applied to the real frames with
        the padding removed altogether. Both the normalised values and the
        running statistics, because a decode reads the latter.
        """
        torch.manual_seed(5)
        x = torch.randn(2, 4, 10)
        keep = torch.zeros(2, 10, dtype=torch.bool)
        keep[0, :10] = True
        keep[1, :6] = True
        packed = torch.cat([x[0, :, :10], x[1, :, :6]], dim=-1).unsqueeze(0)

        masked = MaskedBatchNorm1d(4).train()
        stock = nn.BatchNorm1d(4).train()
        ours = masked(x, keep=keep)
        theirs = stock(packed)

        assert torch.allclose(masked.running_mean, stock.running_mean, atol=1e-6)
        assert torch.allclose(masked.running_var, stock.running_var, atol=1e-6)
        assert torch.allclose(ours[0, :, :10], theirs[0, :, :10], atol=1e-5)
        assert torch.allclose(ours[1, :, :6], theirs[0, :, 10:], atol=1e-5)

    def test_without_a_mask_it_is_exactly_stock(self):
        torch.manual_seed(5)
        x = torch.randn(2, 4, 10)
        masked = MaskedBatchNorm1d(4).train()
        stock = nn.BatchNorm1d(4).train()
        assert torch.equal(masked(x), stock(x))

    def test_evaluation_ignores_the_mask_entirely(self):
        """
        Outside training it reads the running statistics, so the mask has
        nothing to do -- and passing one must not change the answer, or a
        decode would depend on the batching.
        """
        torch.manual_seed(5)
        x = torch.randn(2, 4, 10)
        keep = torch.zeros(2, 10, dtype=torch.bool)
        keep[:, :6] = True
        masked = MaskedBatchNorm1d(4)
        masked.train()
        masked(x, keep=keep)  # so the running statistics are not the defaults
        masked.eval()
        assert torch.equal(masked(x, keep=keep), masked(x))


class TestRaggednessDoesNotReachTheModel:
    @pytest.mark.parametrize("norm", NORMS)
    @pytest.mark.parametrize("mode", ["train", "eval"])
    def test_the_same_utterance_in_a_wider_batch(self, norm, mode):
        """
        **The measurement that chose the default norm, and the one
        `MaskedBatchNorm1d` exists for.** Before masking its statistics,
        `conv_norm="batch"` moved this utterance's own valid outputs by
        1.1e-01 in training mode -- a training signal that depended on how
        much padding its neighbours happened to need. It is float32 now,
        and the same in both modes.

        Dropout is off so that the comparison is of the norms rather than
        of two mask draws.
        """
        net = model(conv_norm=norm, n_layer=3, dropout=0.0, attention_dropout=0.0)
        getattr(net, mode)()
        torch.manual_seed(7)
        utterance = torch.randn(1, 40, 8)
        wide = torch.zeros(1, 120, 8)
        wide[0, :40] = utterance[0]
        xlens = torch.tensor([40])
        with torch.no_grad():
            tight, _ = net(utterance, xlens)
            spread, _ = net(wide, xlens)
        rows = int(net.conv.out_lens(xlens)[0])
        gap = (tight[0, :rows] - spread[0, :rows]).abs().max().item()
        assert gap < 1e-5, f"the same utterance moved {gap} on a wider batch"


class TestPaddingDoesNotReachARealFrame:
    @pytest.mark.parametrize("input_layer", LAYERS)
    def test_changing_the_padding_cannot_move_a_valid_row(self, input_layer):
        net = model(input_layer=input_layer, n_layer=3).eval()
        length = 40
        quiet = torch.zeros(1, 80, 8)
        torch.manual_seed(3)
        quiet[0, :length] = torch.randn(length, 8)
        loud = quiet.clone()
        loud[0, length + 8 :] = 5.0 * torch.randn(32, 8)
        xlens = torch.tensor([length])
        with torch.no_grad():
            from_quiet, _ = net(quiet, xlens)
            from_loud, _ = net(loud, xlens)
        rows = int(net.conv.out_lens(xlens)[0])
        assert torch.equal(from_quiet[0, :rows], from_loud[0, :rows]), (
            "a valid frame moved when only the padding changed, so either "
            "the attention mask or the convolution's mask is not holding"
        )
        assert not torch.equal(from_quiet[0, rows:], from_loud[0, rows:]), (
            "the padded frames did not move either, so this batch's "
            "padding was harmless and the test proved nothing"
        )

    def test_a_batch_of_several_lengths_agrees_with_each_alone(self):
        net = model(n_layer=3).eval()
        torch.manual_seed(11)
        lengths = [90, 60, 30]
        wide = torch.zeros(3, 90, 8)
        alone = []
        for i, length in enumerate(lengths):
            one = torch.randn(1, length, 8)
            wide[i, :length] = one[0]
            alone.append(one)
        with torch.no_grad():
            together, _ = net(wide, torch.tensor(lengths))
            for i, (one, length) in enumerate(zip(alone, lengths)):
                single, _ = net(one, torch.tensor([length]))
                rows = int(net.conv.out_lens(torch.tensor([length]))[0])
                gap = (together[i, :rows] - single[0, :rows]).abs().max().item()
                assert gap < 1e-5, f"utterance {i} decoded {gap} apart"


class TestDropoutIsOffOutsideTraining:
    def test_two_eval_forwards_are_bit_identical(self):
        net = model(n_layer=3).eval()
        torch.manual_seed(2)
        x = torch.randn(2, 60, 8)
        xlens = torch.tensor([60, 40])
        with torch.no_grad():
            assert torch.equal(net(x, xlens)[0], net(x, xlens)[0])

    def test_two_training_forwards_differ(self):
        # The half that stops a "fix" deleting the dropout rather than
        # conditioning it.
        net = model(n_layer=3).train()
        torch.manual_seed(2)
        x = torch.randn(2, 60, 8)
        xlens = torch.tensor([60, 40])
        assert not torch.equal(net(x, xlens)[0], net(x, xlens)[0])

    def test_the_attention_itself_is_the_hard_case(self):
        """
        Isolated, because the attention's dropout is an *argument* rather
        than an `nn.Dropout` module and so is the one that can go wrong.
        """
        torch.manual_seed(1368)
        attn = ConformerRelativeAttention(16, 2, dropout=0.5)
        pos = RelativePositionalEncoding(16, 64, dropout=0.0).eval()
        x, positions = pos(torch.randn(2, 12, 16))
        attn.eval()
        assert torch.equal(attn(x, positions), attn(x, positions))
        attn.train()
        assert not torch.equal(attn(x, positions), attn(x, positions))


class TestTheBlockIsAMacaron:
    def test_the_half_step_is_named_and_is_a_half(self):
        # The paper's coefficient. Named rather than written inline so it
        # reads as the architecture it is, and asserted so that a block
        # using full-step feed-forwards is a visible change.
        assert ConformerBlock.HALF_STEP == 0.5

    def test_both_feed_forwards_are_there_and_the_convolution_between(self):
        """
        The structural claim: two feed-forward networks per block rather
        than the Transformer's one, with the attention and the convolution
        between them. A block missing one would train and score worse and
        nothing else.
        """
        block = ConformerBlock(16, 2)
        assert hasattr(block, "ffn_in") and hasattr(block, "ffn_out")
        assert isinstance(block.conv, ConvolutionModule)
        assert isinstance(block.attn, ConformerRelativeAttention)

    def test_the_convolution_module_normalises_its_own_input(self):
        # So that the block does not add a second LayerNorm in front of it,
        # which would be two normalisations in a row.
        block = ConformerBlock(16, 2)
        assert isinstance(block.conv.layer_norm, nn.LayerNorm)
        assert not hasattr(block, "conv_ln")


class TestTheOptimiserGroupSurface:
    def test_every_parameter_lives_under_a_nameable_attribute(self):
        """
        `run/train.py`'s `get_opt` resolves a configured optimiser group
        with `getattr(model, name)`, so a parameter outside the top-level
        attributes a recipe could name is one that would never be trained
        if the recipe named groups at all. mini-librispeech's
        `conf/opts/default.yaml` passes `param: null` and so trains
        everything -- this is about what a *grouped* configuration could
        reach.
        """
        net = model()
        groups = ["conv", "blocks", "olayer"]
        claimed = set()
        for group in groups:
            for name, _ in getattr(net, group).named_parameters():
                claimed.add(f"{group}.{name}")
        everything = {name for name, _ in net.named_parameters()}
        assert not everything - claimed, (
            "these parameters are not reachable from "
            + ", ".join(groups)
            + ": "
            + "; ".join(sorted(everything - claimed))
        )

    def test_the_positional_encoding_holds_no_parameters(self):
        # It is a buffer and a dropout, which is why it needs no group.
        net = model()
        assert not list(net.pos.parameters())


class TestItRefusesWhatItCannotBuild:
    def test_heads_that_do_not_divide_the_width(self):
        with pytest.raises(ValueError) as caught:
            ConformerRelativeAttention(n_state=18, n_head=4)
        assert "n_head" in str(caught.value)

    def test_the_model_refuses_it_too(self):
        with pytest.raises(ValueError):
            model(n_state=18, n_head=4)

    def test_an_even_conv_kernel_through_the_model(self):
        with pytest.raises(ValueError):
            model(conv_kernel=16)


class TestIntermediatePredictions:
    """`inter_layers` and `self_condition`, which are off by default."""

    @staticmethod
    def batch():
        torch.manual_seed(0)
        return torch.randn(2, 40, 8), torch.tensor([40, 30])

    def test_off_by_default_and_adds_no_parameters(self):
        net = model().train()
        assert len(net(*self.batch())) == 2
        assert not any(name.startswith("condition") for name in net.state_dict())

    def test_training_returns_one_normalised_prediction_a_layer(self):
        net = model(n_layer=4, inter_layers=[1, 3]).train()
        x, xlens, inter = net(*self.batch())
        assert len(inter) == 2
        for each in inter:
            assert each.shape == x.shape
            total = each.exp().sum(-1)
            assert torch.allclose(total, torch.ones_like(total))

    @pytest.mark.parametrize("self_condition", [False, True])
    def test_evaluation_returns_the_final_prediction_alone(self, self_condition):
        net = model(n_layer=4, inter_layers=[2], self_condition=self_condition)
        assert len(net.eval()(*self.batch())) == 2

    def test_without_conditioning_the_output_is_the_plain_encoders(self):
        plain = model(n_layer=4).eval()
        inter = model(n_layer=4, inter_layers=[2]).eval()
        inter.load_state_dict(plain.state_dict())
        with torch.no_grad():
            assert torch.equal(plain(*self.batch())[0], inter(*self.batch())[0])

    def test_the_condition_is_applied_in_evaluation_too(self):
        # A model trained with the feedback must also predict with it.
        net = model(n_layer=4, inter_layers=[2], self_condition=True).eval()
        with torch.no_grad():
            before = net(*self.batch())[0]
            net.condition.weight.mul_(5.0)
            assert not torch.allclose(before, net(*self.batch())[0])

    def test_it_is_applied_after_the_layer_named(self):
        net = model(n_layer=4, inter_layers=[3]).train()
        for module in net.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
        for block in net.blocks:
            block.attn.dropout = 0.0
        seen = []
        net.blocks[2].register_forward_hook(lambda m, i, o: seen.append(o))
        inter = net(*self.batch())[2]
        assert torch.equal(inter[0], net.olayer(seen[0]).log_softmax(-1))

    @pytest.mark.parametrize("layers", [[0], [4], [2, 9]])
    def test_a_layer_that_is_not_intermediate_is_refused(self, layers):
        with pytest.raises(ValueError, match="inter_layers"):
            model(n_layer=4, inter_layers=layers)

    def test_conditioning_on_nothing_is_refused(self):
        with pytest.raises(ValueError, match="self_condition"):
            model(self_condition=True)
