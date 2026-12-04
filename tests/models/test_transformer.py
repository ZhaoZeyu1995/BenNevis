"""
The Transformer encoder's load-bearing properties.

The encoder was a copy of Whisper's and is implemented on its own terms now,
so what these tests pin is not "the same numbers as before" -- the numbers
move, deliberately -- but the four things that can be wrong without failing:

**Dropout must be off outside `training`.** This project has already paid 0.96
points of WER for `torch.nn.functional.dropout`'s `training` argument
defaulting to True, and `scaled_dot_product_attention`'s `dropout_p` is the
same trap wearing different clothes: it drops whatever it is given and never
consults the module's mode. So two eval forwards must be **bit-identical** and
two training forwards must not be -- the second half is what stops a "fix"
that deletes the dropout instead of conditioning it, which is exactly the
shape `tests/models/test_rnnp_dropout.py` needed.

**Padding must not reach a real frame.** The mask is the only thing that
stops it, and a missing or wrong mask gives a slightly worse model and no
error. The sharp form of the test is to change what is *in* the padding and
require every valid row to be bit-identical, paired with an assertion that
the padded rows did move -- otherwise the test passes on a batch whose
padding happened to be harmless.

**The input must be scaled by `sqrt(n_state)` before the positional embedding
is added.** The copied implementation omitted it; the sinusoids are of order
one and so is the front end's output, so without the scale position swamps
content in the early layers.

**Every parameter must belong to an optimiser group the recipe names.**
`run/train.py`'s `get_opt` resolves a group with `getattr(model, name)`, so a
parameter outside those attributes is never optimised and nothing says so.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
nn = torch.nn

from BenNevis.models.transformer import (  # noqa: E402
    MultiHeadSelfAttention,
    PositionalEncoding,
    TransformerModel,
)

pytestmark = pytest.mark.torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LAYERS = ["ConvSub2", "ConvSub3", "ConvSub4", "ConvSub6", "ConvSub8"]


def model(input_layer="ConvSub4", n_layer=2, **kwargs):
    torch.manual_seed(1368)
    settings = dict(
        n_mels=8,
        n_ctx=128,
        n_state=16,
        n_head=2,
        n_layer=n_layer,
        odim=5,
        input_layer=input_layer,
    )
    settings.update(kwargs)
    return TransformerModel(**settings)


def batch(lengths, width=8, pad=0.0):
    """A zero-padded batch, as `CollateFunc` produces one."""
    longest = max(lengths)
    padded = torch.full((len(lengths), longest, width), pad)
    for i, length in enumerate(lengths):
        padded[i, :length] = torch.randn(length, width)
    return padded, torch.tensor(lengths)


class TestDropoutIsOffOutsideTraining:
    def test_two_eval_forwards_are_bit_identical(self):
        net = model().eval()
        x, xlens = batch([60, 40])
        first, _ = net(x, xlens)
        second, _ = net(x, xlens)
        assert torch.equal(first, second), (
            "a second eval forward differs, so something is still dropping "
            "activations outside training"
        )

    def test_two_training_forwards_differ(self):
        """
        The other half. A fix that deleted the dropout rather than
        conditioning it would pass the test above and fail this one.
        """
        net = model().train()
        x, xlens = batch([60, 40])
        first, _ = net(x, xlens)
        second, _ = net(x, xlens)
        assert not torch.equal(
            first, second
        ), "two training forwards agree, so no dropout is active at all"

    def test_the_attention_itself_is_the_hard_case(self):
        """
        Isolated, because the attention's dropout is an *argument* rather
        than an `nn.Dropout` module and so is the one that can go wrong.
        Every other dropout here is a module and cannot.
        """
        torch.manual_seed(1368)
        attn = MultiHeadSelfAttention(16, 2, dropout=0.5)
        x = torch.randn(2, 12, 16)
        attn.eval()
        assert torch.equal(attn(x), attn(x))
        attn.train()
        assert not torch.equal(attn(x), attn(x))

    def test_a_rate_of_zero_is_deterministic_in_training_too(self):
        # So that a run which switches dropout off gets a reproducible
        # model rather than one that merely looks configured.
        net = model(dropout=0.0, attention_dropout=0.0).train()
        x, xlens = batch([60, 40])
        assert torch.equal(net(x, xlens)[0], net(x, xlens)[0])


class TestPaddingDoesNotReachARealFrame:
    @pytest.mark.parametrize("input_layer", LAYERS)
    def test_changing_the_padding_cannot_move_a_valid_row(self, input_layer):
        """
        The mask's whole job, and the strongest form the property takes:
        the valid rows must be **bit**-identical, not merely close.

        The padding is changed only well to the right of the real frames,
        so the front end's own receptive field cannot reach it -- otherwise
        this would be testing the convolution's edge behaviour rather than
        the attention mask.

        The injected values are of the same order as the features, five
        times their spread, which is what mis-padding really looks like and
        is enough to move every padded row by 0.08 to 0.16. The extreme
        case is its own test below, because it stops being bit-exact for a
        reason that is not the mask.
        """
        net = model(input_layer=input_layer, n_layer=3).eval()
        length = 40
        quiet, xlens = batch([length], pad=0.0)
        quiet = torch.cat([quiet, torch.zeros(1, 40, 8)], dim=1)
        loud = quiet.clone()
        loud[0, length + 8 :] = 5.0 * torch.randn(32, 8)

        from_quiet, _ = net(quiet, xlens)
        from_loud, _ = net(loud, xlens)
        rows = int(net.conv.out_lens(xlens)[0])

        assert torch.equal(from_quiet[0, :rows], from_loud[0, :rows]), (
            "a valid frame moved when only the padding changed, so the "
            "attention mask is not holding"
        )
        assert not torch.equal(from_quiet[0, rows:], from_loud[0, rows:]), (
            "the padded rows did not move either, so this batch's padding "
            "was harmless and the test proved nothing"
        )

    @pytest.mark.parametrize("input_layer", LAYERS)
    def test_absurd_padding_costs_one_ulp_and_not_a_word(self, input_layer):
        """
        **Where the bit-exact claim stops, measured rather than assumed.**
        With the padding at a hundred times the features' spread, three of
        the five front ends are still exact and the two with a kernel of 5
        move a valid row by 1.2e-07 and 2.4e-07 -- one float32 ULP on a log
        probability of order 1.5.

        That is the fused attention kernel rather than the mask: the masked
        logits become enormous, and a flash-style kernel's block-wise
        rescaling is exact in exact arithmetic and not in float32. The mask
        is doing its job -- removing it moves a valid row by **2.2e-02 to
        1.1e-01** across the five front ends, five orders larger than this,
        so the gate below discriminates by a wide margin.

        It is tested rather than left out because an encoder is handed
        whatever `CollateFunc` pads with, and the honest statement of this
        property is "exact at realistic magnitudes, one ULP at absurd
        ones", not "exact".
        """
        net = model(input_layer=input_layer, n_layer=3).eval()
        length = 40
        quiet, xlens = batch([length], pad=0.0)
        quiet = torch.cat([quiet, torch.zeros(1, 40, 8)], dim=1)
        loud = quiet.clone()
        loud[0, length + 8 :] = 99.0 * torch.randn(32, 8)

        from_quiet, _ = net(quiet, xlens)
        from_loud, _ = net(loud, xlens)
        rows = int(net.conv.out_lens(xlens)[0])
        gap = (from_quiet[0, :rows] - from_loud[0, :rows]).abs().max().item()
        assert gap < 1e-5, f"a valid frame moved by {gap}, which is not float32"

    @pytest.mark.parametrize("input_layer", LAYERS)
    def test_an_utterance_decodes_the_same_whatever_it_is_batched_with(
        self, input_layer
    ):
        """
        The same property from the outside, and the one a recipe depends on:
        a batch is formed by duration, so an utterance meets different
        neighbours in training and in prediction.

        Not bit-exact, and the reason is float32 rather than the mask: the
        softmax reduces over a different number of columns, so the sum's
        order differs. Measured at **1.2e-07 to 2.4e-07** with the mask in
        place and **2.2e-02 to 1.1e-01** with it removed -- five orders
        apart, so 1e-5 discriminates with a wide margin either way.
        """
        net = model(input_layer=input_layer, n_layer=3).eval()
        torch.manual_seed(7)
        short = torch.randn(1, 40, 8)
        wide = torch.zeros(2, 90, 8)
        wide[0] = torch.randn(1, 90, 8)
        wide[1, :40] = short[0]

        together, _ = net(wide, torch.tensor([90, 40]))
        alone, _ = net(short, torch.tensor([40]))
        rows = int(net.conv.out_lens(torch.tensor([40]))[0])
        gap = (together[1, :rows] - alone[0, :rows]).abs().max().item()
        assert gap < 1e-5, f"the same utterance decoded {gap} apart"


class TestThePositionalEncoding:
    def test_the_input_is_scaled_by_the_root_of_the_model_dimension(self):
        """
        The paper's rule, and the copied implementation did not have it. A
        direct comparison rather than an indirect one, because the symptom
        of its absence is a worse model and nothing else.
        """
        pos = PositionalEncoding(n_state=64, n_ctx=32, dropout=0.0).eval()
        x = torch.randn(2, 10, 64)
        expected = x * math.sqrt(64) + pos.table[:10]
        assert torch.allclose(pos(x), expected, atol=1e-6)

    def test_the_table_is_not_in_the_checkpoint(self):
        """
        It is derived from `n_ctx` and `n_state`, both of which the
        configuration names, so storing it would make a checkpoint refuse to
        load into a model whose `n_ctx` had been raised -- which is what a
        recipe does when it meets a longer utterance.
        """
        net = model()
        assert "pos.table" not in net.state_dict()
        assert net.pos.table.size(0) == 128, "but the table must still be there"

    def test_raising_n_ctx_leaves_a_short_sequence_alone(self):
        # The property that makes the previous test safe: a longer table
        # extends rather than rescales, so a model rebuilt with a larger
        # `n_ctx` positions the frames it already had identically.
        narrow = PositionalEncoding(n_state=32, n_ctx=16, dropout=0.0).eval()
        wide = PositionalEncoding(n_state=32, n_ctx=4096, dropout=0.0).eval()
        x = torch.randn(1, 12, 32)
        assert torch.equal(narrow(x), wide(x))


class TestTheOptimiserGroupsCoverEveryParameter:
    """
    `conf/opts/transformer.yaml` names the groups and `get_opt` resolves each
    with `getattr(model, name)`, so this reads the names out of the recipe
    rather than restating them -- a test that listed them itself would be a
    second copy of the configuration, which this project has paid for four
    times in one piece of work.
    """

    @staticmethod
    def groups():
        path = REPO_ROOT / "egs/librispeech/asr1/conf/opts/transformer.yaml"
        names = []
        for entry in yaml.safe_load(path.read_text(encoding="utf-8")):
            param = entry.get("param")
            if isinstance(param, str):
                names.append(param)
            elif isinstance(param, list):
                names.extend(param)
        return names

    def test_the_recipe_names_some(self):
        assert self.groups(), "the recipe's optimiser groups could not be read"

    def test_no_parameter_is_left_unoptimised(self):
        net = model()
        claimed = set()
        for group in self.groups():
            module = getattr(net, group, None)
            assert module is not None, (
                f"the recipe optimises {group!r}, which the model has not "
                f"got, so `get_opt` would assert at the top of a run"
            )
            for name, _ in module.named_parameters():
                claimed.add(f"{group}.{name}")
        everything = {name for name, _ in net.named_parameters()}
        assert not everything - claimed, (
            "these parameters belong to no optimiser group the recipe "
            "names, so they would never be trained: "
            + "; ".join(sorted(everything - claimed))
        )


class TestNothingCastsDtypeBehindAutocast:
    """
    The three subclasses this encoder inherited from Whisper -- `Linear`,
    `LayerNorm` and `Conv1d` -- existed to cast weights to the input's dtype
    for a half-precision checkpoint, and the `LayerNorm` computed in float32
    and cast back **unconditionally**, which silently overrides
    `torch.autocast`. CLAUDE.md's rule is that the encoder's forward pass is
    what autocast is for, so a layer deciding its own precision is a
    behaviour nobody configured.
    """

    @pytest.mark.parametrize(
        "stock",
        [nn.Linear, nn.LayerNorm, nn.Conv1d],
    )
    def test_the_layers_are_the_stock_classes(self, stock):
        net = model()
        found = [m for m in net.modules() if isinstance(m, stock)]
        assert found, f"the model has no {stock.__name__} to check"
        offenders = [type(m).__name__ for m in found if type(m) is not stock]
        assert not offenders, (
            f"these are subclasses of {stock.__name__} rather than the "
            f"class itself: {'; '.join(sorted(set(offenders)))}"
        )


class TestItRefusesWhatItCannotBuild:
    def test_heads_that_do_not_divide_the_width(self):
        with pytest.raises(ValueError) as caught:
            MultiHeadSelfAttention(n_state=18, n_head=4)
        assert "n_head" in str(caught.value)

    def test_the_model_refuses_it_too(self):
        # Through the constructor a recipe actually uses, since that is
        # where the mistake is made.
        with pytest.raises(ValueError):
            model(n_state=18, n_head=4)
