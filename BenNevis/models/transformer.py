"""
A Transformer encoder, implemented on its own terms.

**What this used to be.** The file said so itself: "based on the whisper
implementation, which means there are many parts of the code that are copied
from the whisper implementation". That inheritance cost it four things, each of
which is a property of a pretrained fp16 checkpoint rather than of a
Transformer, and none of which belongs in an encoder this project trains from
scratch:

- `Linear`, `LayerNorm` and `Conv1d` subclasses whose only purpose was to cast
  weights to the input's dtype, for loading half-precision Whisper weights.
  `LayerNorm` also computed in float32 and cast back unconditionally, which
  silently overrides `torch.autocast`.
- the attention scale applied as `(d_head ** -0.25)` to **both** the query and
  the key, which is Whisper's way of keeping the product inside fp16's range.
  The standard form is one `1 / sqrt(d_head)`, which is what
  `scaled_dot_product_attention` applies.
- the attention matrix materialised in full, and its logits returned and then
  discarded by every caller, so the fused kernels could not be used.
- **no dropout at all**, anywhere: a 24-layer, 1024-wide encoder with no
  regularisation, which is not a Whisper property so much as something lost in
  the copying.

And one thing it was missing that the original paper is explicit about: the
input is **scaled by `sqrt(d_model)`** before the positional embedding is
added. Whisper's encoder omits it because its convolutional front end is
trained alongside its own embedding; here the front end's output is of order
one while the sinusoids are exactly of order one, so without the scale the
position swamps the content in the first layers. That is the single most
likely reason the attention encoder scored **95.71%** where `rnnp` scored
35.22% -- recorded in CLAUDE.md as "attention under settings tuned for an
LSTM", which was true and was not the whole of it.

**The positional encoding here is absolute**, and that is a decision rather
than an inheritance: the conformer's is relative, after its own paper, so the
two encoders keep two attention paths. Making both relative would share one
path at the cost of this encoder no longer being the standard architecture --
which is what makes it the useful baseline to judge the conformer against.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2024, 2026
"""

import math
from typing import Optional, Tuple

import torch.nn.functional as F
from torch import Tensor, nn

from BenNevis.models.subsampling import build_subsampling
from BenNevis.utils.nets import make_pad_mask, sinusoids


class PositionalEncoding(nn.Module):
    """
    Absolute sinusoidal positional encoding, as in "Attention Is All You
    Need" -- the input scaled by `sqrt(n_state)`, the table added, dropout
    applied to the sum.

    The table is a buffer rather than a parameter and is **not** persistent:
    it is a pure function of `n_ctx` and `n_state`, both of which the
    configuration names, so storing it in a checkpoint would be storing a
    derived quantity and would make a checkpoint refuse to load into a model
    whose `n_ctx` had been raised -- which is a thing a recipe does when it
    meets a longer utterance.

    Arguments
    ---------
    n_state: int
        The model dimension.
    n_ctx: int
        The number of positions the table holds, which is the longest
        sequence the encoder accepts *after* subsampling.
    dropout: float
        The dropout rate applied to the sum.
    """

    def __init__(self, n_state: int, n_ctx: int, dropout: float = 0.1):
        super().__init__()
        self.register_buffer(
            "table",
            sinusoids(n_ctx, n_state),
            persistent=False,
        )
        self.scale = math.sqrt(n_state)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.

        Returns
        -------
        x: torch.Tensor
            The input scaled, positioned and dropped out, same shape.
        """
        # The check that can fail is the **length** against `n_ctx`.
        # `table[:T]` with `T` above `n_ctx` yields `n_ctx` rows rather than
        # `T`, and the addition then fails as a broadcast error naming two
        # shapes and no setting -- met on a corpus's longest utterance,
        # hours into a training run. A raise rather than an assert, because
        # `python -O` strips asserts and this is a configuration error
        # rather than an invariant.
        frames, n_ctx = x.size(1), self.table.size(0)
        if frames > n_ctx:
            raise ValueError(
                f"the batch is {frames} frames after subsampling but the "
                f"positional embedding holds {n_ctx}: raise the model's "
                f"n_ctx to at least {frames}, or subsample harder with a "
                f"larger input_layer"
            )
        return self.dropout(x * self.scale + self.table[:frames].to(x.dtype))


class MultiHeadSelfAttention(nn.Module):
    """
    Scaled dot-product self-attention over `n_head` heads.

    Arguments
    ---------
    n_state: int
        The model dimension, which must divide by `n_head`.
    n_head: int
        The number of heads.
    dropout: float
        The dropout rate applied to the attention weights.
    """

    def __init__(self, n_state: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        if n_state % n_head != 0:
            raise ValueError(
                f"n_state {n_state} does not divide by n_head {n_head}, so "
                f"the heads cannot be of equal width"
            )
        self.n_head = n_head
        self.d_head = n_state // n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        self.dropout = dropout

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.
        mask: Optional[torch.Tensor]
            A boolean mask broadcastable to `(B, n_head, T, T)`, True where
            a query may attend to a key. `(B, 1, 1, T)` is the padding case,
            which is what `TransformerModel` passes.

        Returns
        -------
        x: torch.Tensor
            The output of shape `(B, T, n_state)`.
        """
        batch, frames, _ = x.shape

        def heads(projected: Tensor) -> Tensor:
            return projected.view(batch, frames, self.n_head, self.d_head).transpose(
                1, 2
            )

        # `dropout_p` is **not** mode-aware, exactly as
        # `torch.nn.functional.dropout`'s `training` is not: it drops
        # whatever it is given, so passing `self.dropout` unconditionally
        # would put dropout back into every prediction. That is the defect
        # this project already paid for in `models/rnnp.py`, where it made a
        # fixed checkpoint's decode irreproducible and cost 0.96 points of
        # WER. Every other dropout here is an `nn.Dropout` module, which
        # cannot have the problem; this one is an argument and so is
        # conditioned by hand.
        out = F.scaled_dot_product_attention(
            heads(self.query(x)),
            heads(self.key(x)),
            heads(self.value(x)),
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch, frames, -1)
        return self.out(out)


class FeedForward(nn.Module):
    """
    The position-wise feed-forward network: one widening projection, a GELU,
    one narrowing projection, with dropout after each.

    Arguments
    ---------
    n_state: int
        The model dimension.
    expansion: int
        The hidden width as a multiple of `n_state`, 4 in the paper.
    dropout: float
        The dropout rate.
    """

    def __init__(self, n_state: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_state, n_state * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_state * expansion, n_state),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.

        Returns
        -------
        x: torch.Tensor
            The output, same shape.
        """
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    """
    One pre-norm encoder layer: attention and feed-forward, each normalised
    on the way in and added to the residual on the way out.

    Pre-norm rather than the paper's post-norm, deliberately. Post-norm needs
    a learning-rate warmup to train at all at depth, because the residual
    branch is normalised *after* the addition and the early gradients are
    large; pre-norm leaves an unobstructed residual path and trains without
    one. `Trainer` has a warmup now, so this is no longer forced -- but the
    two are not alternatives, and a warmup is cheaper to keep than depth is
    to lose.

    Arguments
    ---------
    n_state: int
        The model dimension.
    n_head: int
        The number of attention heads.
    expansion: int
        The feed-forward hidden width as a multiple of `n_state`.
    dropout: float
        The rate for the residual branches and the feed-forward.
    attention_dropout: float
        The rate for the attention weights.
    """

    def __init__(
        self,
        n_state: int,
        n_head: int,
        expansion: int = 4,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        self.attn_ln = nn.LayerNorm(n_state)
        self.attn = MultiHeadSelfAttention(n_state, n_head, attention_dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_ln = nn.LayerNorm(n_state)
        self.ffn = FeedForward(n_state, expansion, dropout)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.
        mask: Optional[torch.Tensor]
            A boolean attention mask, True where attention is permitted.

        Returns
        -------
        x: torch.Tensor
            The output, same shape.
        """
        x = x + self.attn_dropout(self.attn(self.attn_ln(x), mask=mask))
        x = x + self.ffn(self.ffn_ln(x))
        return x


class TransformerModel(nn.Module):
    """
    A Transformer encoder for a BenNevis topology: convolutional
    subsampling, absolute positional encoding, `n_layer` pre-norm encoder
    layers, and the project's output layer over the topology's token
    inventory.

    Arguments
    ---------
    n_mels: int
        The width of one input frame. Left `null` in a recipe and filled in
        from the data by `BenNevis.utils.data.resolve_input_width`.
    n_ctx: int
        The longest sequence accepted after subsampling, which is the size
        of the positional table.
    n_state: int
        The model dimension.
    n_head: int
        The number of attention heads.
    n_layer: int
        The number of encoder layers.
    odim: int
        The number of output tokens. Left `null` in a recipe and filled in
        from the language directory.
    input_layer: str
        The subsampling front end, one of `BenNevis.models.subsampling`'s
        `SUBSAMPLING` keys.
    dropout: float
        The rate for the positional encoding, the residual branches and the
        feed-forward networks.
    attention_dropout: float
        The rate for the attention weights.
    ffn_expansion: int
        The feed-forward hidden width as a multiple of `n_state`.
    """

    def __init__(
        self,
        n_mels: int,
        n_ctx: int,
        n_state: int,
        n_head: int,
        n_layer: int,
        odim: int,
        input_layer: str,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        ffn_expansion: int = 4,
    ):
        super().__init__()
        # The attribute names are the recipes' optimiser groups:
        # `conf/opts/transformer.yaml` names `conv`, `blocks` and `ln_post`,
        # and `get_opt` resolves each with `getattr(model, name)`. A
        # parameter that lives outside those names is **never optimised**
        # and nothing says so, which is why `pos` holds no parameters -- its
        # table is a buffer -- and why `olayer` keeps its own group.
        self.conv = build_subsampling(input_layer, n_mels, n_state)
        self.pos = PositionalEncoding(n_state, n_ctx, dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    n_state,
                    n_head,
                    expansion=ffn_expansion,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_post = nn.LayerNorm(n_state)
        self.olayer = nn.Sequential(
            nn.Linear(n_state, n_state),
            nn.LeakyReLU(),
            nn.Linear(n_state, n_state),
            nn.LeakyReLU(),
            nn.Linear(n_state, odim),
        )

    def forward(self, x: Tensor, xlens: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_mels)`.
        xlens: torch.Tensor
            The input lengths, of shape `(B,)`.

        Returns
        -------
        x: torch.Tensor
            Log probabilities of shape `(B, T*, odim)`, where `T*` is the
            subsampled length.
        xlens: torch.Tensor
            The output lengths, of shape `(B,)`.
        """
        x, xlens = self.conv(x, xlens)
        x = self.pos(x)

        # A **boolean key-padding** mask of shape (B, 1, 1, T*), True where a
        # key is real, broadcast over the heads and the queries by
        # `scaled_dot_product_attention` itself.
        #
        # Not `lens2mask`, which builds an additive (B, 1, T, T) float mask
        # filled with `torch.finfo.min` and so is both quadratic in memory
        # and arithmetic on the logits -- adding -3.4e38 to a finite score
        # overflows in fp16 and gives NaN rather than zero probability. A
        # boolean mask states the same thing and lets the fused kernel skip
        # the block instead of scoring it.
        #
        # Note the padded **query** rows are not masked, and must not be:
        # masking a query's whole row leaves the softmax with nothing to
        # normalise and yields NaN. Their outputs are meaningless and go
        # nowhere -- the loss and the decoder both read `xlens` -- which is
        # why the padding-invariance test compares only the first `xlens`
        # rows of each utterance.
        keys = (~make_pad_mask(xlens, x.size(1))).unsqueeze(1).unsqueeze(1)
        for block in self.blocks:
            x = block(x, mask=keys)

        x = self.ln_post(x)
        x = self.olayer(x)
        return F.log_softmax(x, dim=-1), xlens
