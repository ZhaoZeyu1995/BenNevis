"""
A Conformer encoder, after Gulati et al., "Conformer: Convolution-augmented
Transformer for Speech Recognition" (2020).

**This file was empty.** It had been empty for as long as it existed, and
CLAUDE.md's layout table claimed a conformer among the encoders for all of
that time -- nothing imported it and no recipe configured it. The name is an
implementation now.

What a conformer is, and what each piece of it is for:

- **A macaron block.** Two half-step feed-forward networks sandwich the
  attention and the convolution, rather than the Transformer's one full-step
  network after the attention. The halves are the paper's and are not
  cosmetic: two half-weight residual branches around the pair compose
  differently from one full branch after them.
- **A convolution module between them**, which is the architecture's whole
  point: self-attention is good at long-range structure and indifferent to
  locality, while a depthwise convolution over 15 frames captures exactly the
  local structure phonetics is made of. On five hours of audio that locality
  is the part a model can actually learn.
- **Relative positional encoding**, Transformer-XL style. Absolute positions
  tell a frame where it sits in the utterance, which is not a thing speech
  depends on; relative positions tell it how far a neighbour is, which is.
  `BenNevis/models/transformer.py` stays absolute, after its own paper, so the
  two encoders have two attention paths -- that is deliberate, and the
  alternative was sharing one path at the cost of the transformer no longer
  being the standard architecture it is kept as a baseline for.

Three things in it are decisions rather than transcription, and each is a
place where the paper's setting meets this project's constraints.

**The norm inside the convolution module is `LayerNorm`, where the paper uses
BatchNorm** -- and the paper's choice is available, correctly, as
`conv_norm="batch"`.

Writing that option is what turned up the reason to default away from it.
BatchNorm over a **padded** batch takes the padding as samples, so its
statistics depend on how ragged the batch happened to be: one utterance of 40
frames padded to 120 instead of 40 moved its own valid outputs by **1.1e-01**
in training mode, against float32 noise with `LayerNorm`. Zeroing the padding
before the convolution does not fix that, because the zeros are still
samples. `MaskedBatchNorm1d` does fix it, by taking the statistics over the
real frames, and that is what `conv_norm="batch"` uses.

What survives the fix is the sample count. A batch here holds about **2.5
utterances** -- `max_sum_dur` is 30 seconds against a mean utterance of 11.85
-- and under DDP each rank normalises with its **own** statistics, nothing
syncing them, so on Kaggle's two GPUs that is a little over one utterance per
estimate. `LayerNorm` is per frame and indifferent to all of it. The default
is therefore this corpus's rather than the architecture's, and on a corpus
with large batches the paper's is the one to reach for.

**The convolution module masks its input.** The depthwise convolution spans
`conv_kernel` frames -- 15 by default, 150ms -- so without masking, padding
reaches up to seven real frames at the end of every utterance, and the
attention mask next door does nothing about it. That is a *silent* defect of
the kind this project keeps paying for: the model trains, nothing raises, and
the last tenth of a second of every utterance is contaminated in proportion to
how ragged the batch was. `tests/models/test_conformer.py` pins it the way the
transformer's attention mask is pinned -- by changing what is in the padding
and requiring every valid frame to be bit-identical.

**The relative-position shift is checked against a naive oracle.** The trick
that turns a `(T, 2T-1)` matrix of distance scores into the `(T, T)` matrix
attention wants is a pad-and-reshape, and an off-by-one in it produces a model
that trains to a slightly worse score with nothing to read. So the tests carry
an explicit `O(T^2)` gather as the oracle, which is the standard this project
holds its FST probes and its decoder to.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from BenNevis.models.subsampling import build_subsampling
from BenNevis.utils.nets import make_pad_mask, relative_sinusoids


class MaskedBatchNorm1d(nn.BatchNorm1d):
    """
    `nn.BatchNorm1d` whose statistics are taken over the **real** frames of a
    padded batch.

    **Why this exists, measured rather than argued.** The convolution module
    zeroes its padded frames so that the depthwise convolution cannot read
    them, and that is not enough for BatchNorm: the zeros are still *samples*,
    so the mean and variance depend on how much padding the batch happened to
    carry. Measured on a three-block encoder with dropout off, one utterance
    of 40 frames padded to 120 instead of 40 moved its own valid outputs by
    **1.1e-01** in training mode -- against 2.4e-07, which is float32, with
    `LayerNorm`. A training signal that depends on an utterance's neighbours
    is not a property of the audio but of the sampler, and the duration
    samplers group *similar* lengths rather than identical ones, so every
    batch is somewhat ragged.

    With the statistics taken over the real frames the same comparison is
    float32 noise, which is what makes `conv_norm="batch"` a setting rather
    than a trap. Evaluation is unchanged either way -- it reads the running
    statistics and never the batch's.
    """

    def forward(self, x: Tensor, keep: Optional[Tensor] = None) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, C, T)`.
        keep: Optional[torch.Tensor]
            A boolean mask of shape `(B, T)`, True on a real frame. With
            `None`, or outside `training`, this is exactly
            `nn.BatchNorm1d.forward`.

        Returns
        -------
        x: torch.Tensor
            The normalised input, same shape.
        """
        if keep is None or not self.training:
            return super().forward(x)

        mask = keep.unsqueeze(1).to(x.dtype)
        count = keep.sum().clamp(min=1).to(x.dtype)
        mean = (x * mask).sum(dim=(0, 2)) / count
        centred = (x - mean[None, :, None]) * mask
        var = (centred**2).sum(dim=(0, 2)) / count

        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked += 1
                if self.momentum is None:
                    momentum = 1.0 / float(self.num_batches_tracked)
                else:
                    momentum = self.momentum
                # The running variance is the **unbiased** estimate, as
                # `nn.BatchNorm1d` records it, while the batch is normalised
                # by the biased one. Following torch here rather than
                # tidying it is the point: a decode reads the running
                # statistics, so a different convention would make training
                # and evaluation disagree by 1/count.
                unbiased = var * count / (count - 1) if count > 1 else var
                self.running_mean.mul_(1 - momentum).add_(momentum * mean)
                self.running_var.mul_(1 - momentum).add_(momentum * unbiased)

        x = (x - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        if self.affine:
            x = x * self.weight[None, :, None] + self.bias[None, :, None]
        return x


class RelativePositionalEncoding(nn.Module):
    """
    The table of signed relative distances an attention layer reads, scaled
    and dropped out alongside the input.

    Arguments
    ---------
    n_state: int
        The model dimension.
    n_ctx: int
        The longest sequence the table serves, after subsampling. The table
        holds `2 * n_ctx - 1` rows, one per distance.
    dropout: float
        The dropout rate applied to the input, as the absolute encoding
        applies it to the sum.
    """

    def __init__(self, n_state: int, n_ctx: int, dropout: float = 0.1):
        super().__init__()
        self.n_ctx = n_ctx
        self.register_buffer(
            "table",
            relative_sinusoids(n_ctx, n_state),
            persistent=False,
        )
        self.scale = math.sqrt(n_state)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.

        Returns
        -------
        x: torch.Tensor
            The input scaled and dropped out, same shape. The positions are
            **not** added to it -- that is what makes this encoding relative,
            and they go to the attention instead.
        positions: torch.Tensor
            The distances this batch can hold, of shape `(2T - 1, n_state)`,
            ordered from `T - 1` down to `-(T - 1)`.
        """
        frames = x.size(1)
        if frames > self.n_ctx:
            raise ValueError(
                f"the batch is {frames} frames after subsampling but the "
                f"relative positional table holds {self.n_ctx}: raise the "
                f"model's n_ctx to at least {frames}, or subsample harder "
                f"with a larger input_layer"
            )
        # The centred window of the table: distances T-1 .. -(T-1) sit
        # around row n_ctx - 1, which is distance 0.
        middle = self.n_ctx - 1
        positions = self.table[middle - frames + 1 : middle + frames]
        return self.dropout(x * self.scale), positions.to(x.dtype)


class ConformerRelativeAttention(nn.Module):
    """
    Multi-head self-attention with Transformer-XL relative positions.

    The score between a query at `i` and a key at `j` decomposes into a
    content term and a position term,

        (q_i + u) . k_j     +     (q_i + v) . W_r r_{i-j}

    where `u` and `v` are learned per head and `r` is the distance's
    embedding. The first is ordinary attention with a learned bias; the
    second is what makes the layer care about *how far* a neighbour is
    rather than *where* it is.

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
        self.pos = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state)
        # One bias per head, added to the query before the content and the
        # position products respectively. Zero-initialised: at the first step
        # the layer is ordinary content attention plus an unbiased position
        # term, which is the behaviour to start from rather than a random
        # preference for some distance.
        self.bias_content = nn.Parameter(torch.zeros(n_head, self.d_head))
        self.bias_position = nn.Parameter(torch.zeros(n_head, self.d_head))
        self.dropout = dropout

    @staticmethod
    def shift(scores: Tensor) -> Tensor:
        """
        Turn per-distance scores into per-key scores.

        `scores[..., i, k]` is the query at `i` against the distance that row
        `k` of the table holds, which for a `T`-frame batch is `T - 1 - k`.
        Attention wants `[..., i, j]`, the query at `i` against the key at
        `j`, and the distance between them is `i - j` -- so the entry wanted
        at `(i, j)` is at `k = T - 1 - i + j`. Each row is therefore the
        previous row shifted by one, which a pad and a reshape achieve
        without building an index.

        Verified against an explicit gather in
        `tests/models/test_conformer.py`, because an off-by-one here is worth
        a slightly worse model and no error at all.

        Arguments
        ---------
        scores: torch.Tensor
            Of shape `(B, n_head, T, 2T - 1)`.

        Returns
        -------
        scores: torch.Tensor
            Of shape `(B, n_head, T, T)`.
        """
        batch, heads, frames, _ = scores.shape
        zero = scores.new_zeros(batch, heads, frames, 1)
        padded = torch.cat([zero, scores], dim=-1)
        # `reshape` rather than `view`: the slice below leaves a tensor whose
        # layout a `view` happens to accept today, and a copy here is cheap
        # beside the matrix multiplication that produced it.
        padded = padded.reshape(batch, heads, 2 * frames, frames)
        return padded[:, :, 1:].reshape(batch, heads, frames, 2 * frames - 1)[
            ..., :frames
        ]

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.
        positions: torch.Tensor
            The distance table for this batch, of shape `(2T - 1, n_state)`.
        mask: Optional[torch.Tensor]
            A boolean mask broadcastable to `(B, n_head, T, T)`, True where a
            query may attend to a key.

        Returns
        -------
        x: torch.Tensor
            The output of shape `(B, T, n_state)`.
        """
        batch, frames, _ = x.shape

        def heads(projected: Tensor, length: int) -> Tensor:
            return projected.view(-1, length, self.n_head, self.d_head).transpose(1, 2)

        q = heads(self.query(x), frames)
        k = heads(self.key(x), frames)
        v = heads(self.value(x), frames)
        p = heads(self.pos(positions).unsqueeze(0), 2 * frames - 1)

        # The position term, computed here and handed to
        # `scaled_dot_product_attention` as an **additive** mask, which is
        # what lets the fused kernel do the content term: it scales the
        # content product by 1/sqrt(d_head) and adds the mask unscaled, so
        # the position term is scaled here to match.
        bias = (q + self.bias_position.unsqueeze(1)) @ p.transpose(-2, -1)
        bias = self.shift(bias) / math.sqrt(self.d_head)
        if mask is not None:
            bias = bias.masked_fill(~mask, float("-inf"))

        # `dropout_p` is **not** mode-aware -- it drops whatever it is given,
        # exactly as `torch.nn.functional.dropout`'s `training` defaults to
        # True and never consults the module. That is the defect this project
        # paid 0.96 points of WER for in `models/rnnp.py`, and it is
        # conditioned by hand here for the same reason it is in the
        # transformer.
        out = F.scaled_dot_product_attention(
            q + self.bias_content.unsqueeze(1),
            k,
            v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch, frames, -1)
        return self.out(out)


class ConvolutionModule(nn.Module):
    """
    The conformer's convolution module: a gated pointwise expansion, a
    depthwise convolution over `kernel` frames, a norm, a Swish and a
    pointwise projection back.

    Arguments
    ---------
    n_state: int
        The model dimension.
    kernel: int
        The depthwise convolution's width in frames. Must be **odd**, so
        that the padding keeps the frame count and a frame's context is
        symmetric about it.
    norm: str
        `"layer"` or `"batch"`. See the module docstring for why the default
        is not the paper's.
    dropout: float
        The dropout rate applied to the output.
    """

    def __init__(
        self,
        n_state: int,
        kernel: int = 15,
        norm: str = "layer",
        dropout: float = 0.1,
    ):
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError(
                f"conv_kernel must be odd so the convolution keeps the frame "
                f"count and each frame's context is symmetric, but got {kernel}"
            )
        if norm not in ("layer", "batch"):
            raise ValueError(f"conv_norm must be 'layer' or 'batch', not {norm!r}")
        self.kernel = kernel
        self.norm_kind = norm
        self.layer_norm = nn.LayerNorm(n_state)
        self.pointwise_in = nn.Conv1d(n_state, 2 * n_state, kernel_size=1)
        self.depthwise = nn.Conv1d(
            n_state,
            n_state,
            kernel_size=kernel,
            padding=(kernel - 1) // 2,
            groups=n_state,
        )
        self.norm = (
            nn.LayerNorm(n_state) if norm == "layer" else MaskedBatchNorm1d(n_state)
        )
        self.pointwise_out = nn.Conv1d(n_state, n_state, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, keep: Optional[Tensor] = None) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.
        keep: Optional[torch.Tensor]
            A boolean mask of shape `(B, T)`, True on a real frame. The
            padded frames are zeroed **before** the depthwise convolution,
            because its receptive field is `kernel` wide and would otherwise
            carry padding into the last `(kernel - 1) // 2` real frames of
            every utterance -- silently, since nothing downstream reads those
            positions and nothing raises.

        Returns
        -------
        x: torch.Tensor
            The output, same shape.
        """
        x = self.layer_norm(x).transpose(1, 2)
        if keep is not None:
            x = x.masked_fill(~keep.unsqueeze(1), 0.0)
        x = F.glu(self.pointwise_in(x), dim=1)
        if keep is not None:
            # Again after the gate: the pointwise convolutions have a bias,
            # so a zeroed frame does not stay zero through them.
            x = x.masked_fill(~keep.unsqueeze(1), 0.0)
        x = self.depthwise(x)
        if self.norm_kind == "batch":
            x = self.norm(x, keep=keep)
        else:
            x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        x = self.pointwise_out(x)
        return self.dropout(x.transpose(1, 2))


class FeedForward(nn.Module):
    """
    The position-wise feed-forward network, Swish rather than the
    Transformer's GELU, as the conformer paper has it.

    Arguments
    ---------
    n_state: int
        The model dimension.
    expansion: int
        The hidden width as a multiple of `n_state`.
    dropout: float
        The dropout rate.
    """

    def __init__(self, n_state: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_state, n_state * expansion),
            nn.SiLU(),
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


class ConformerBlock(nn.Module):
    """
    One conformer block: a half-step feed-forward network, relative
    attention, the convolution module, a second half-step feed-forward
    network, and a LayerNorm over the result.

    The halves are the paper's, and `HALF_STEP` is named rather than written
    inline so that it reads as the architecture it is rather than as a
    coefficient somebody chose.

    Arguments
    ---------
    n_state: int
        The model dimension.
    n_head: int
        The number of attention heads.
    conv_kernel: int
        The depthwise convolution's width in frames.
    conv_norm: str
        `"layer"` or `"batch"`.
    expansion: int
        The feed-forward hidden width as a multiple of `n_state`.
    dropout: float
        The rate for the residual branches, the feed-forwards and the
        convolution module.
    attention_dropout: float
        The rate for the attention weights.
    """

    #: The macaron coefficient, from the paper.
    HALF_STEP = 0.5

    def __init__(
        self,
        n_state: int,
        n_head: int,
        conv_kernel: int = 15,
        conv_norm: str = "layer",
        expansion: int = 4,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn_in_ln = nn.LayerNorm(n_state)
        self.ffn_in = FeedForward(n_state, expansion, dropout)
        self.attn_ln = nn.LayerNorm(n_state)
        self.attn = ConformerRelativeAttention(n_state, n_head, attention_dropout)
        self.attn_dropout = nn.Dropout(dropout)
        # No LayerNorm beside it: the convolution module normalises its own
        # input, which is where the paper puts it.
        self.conv = ConvolutionModule(n_state, conv_kernel, conv_norm, dropout)
        self.ffn_out_ln = nn.LayerNorm(n_state)
        self.ffn_out = FeedForward(n_state, expansion, dropout)
        self.ln_post = nn.LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        mask: Optional[Tensor] = None,
        keep: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, n_state)`.
        positions: torch.Tensor
            The distance table for this batch.
        mask: Optional[torch.Tensor]
            The boolean attention mask, True where attention is permitted.
        keep: Optional[torch.Tensor]
            The boolean frame mask of shape `(B, T)`, True on a real frame.

        Returns
        -------
        x: torch.Tensor
            The output, same shape.
        """
        x = x + self.HALF_STEP * self.ffn_in(self.ffn_in_ln(x))
        x = x + self.attn_dropout(self.attn(self.attn_ln(x), positions, mask=mask))
        x = x + self.conv(x, keep=keep)
        x = x + self.HALF_STEP * self.ffn_out(self.ffn_out_ln(x))
        return self.ln_post(x)


class ConformerModel(nn.Module):
    """
    A Conformer encoder for a BenNevis topology.

    Arguments
    ---------
    n_mels: int
        The width of one input frame. Left `null` in a recipe and filled in
        from the data by `BenNevis.utils.data.resolve_input_width`.
    n_ctx: int
        The longest sequence accepted after subsampling.
    n_state: int
        The model dimension.
    n_head: int
        The number of attention heads.
    n_layer: int
        The number of conformer blocks.
    odim: int
        The number of output tokens. Left `null` in a recipe and filled in
        from the language directory.
    input_layer: str
        The subsampling front end, one of `BenNevis.models.subsampling`'s
        `SUBSAMPLING` keys.
    conv_kernel: int
        The depthwise convolution's width in frames, odd.
    conv_norm: str
        `"layer"` or `"batch"`; see the module docstring.
    dropout: float
        The rate for the positional encoding, the residual branches, the
        feed-forwards and the convolution module.
    attention_dropout: float
        The rate for the attention weights.
    ffn_expansion: int
        The feed-forward hidden width as a multiple of `n_state`.
    inter_layers: Sequence[int]
        The blocks, counted from 1, after which the output layer is also
        applied, for an intermediate loss (Lee and Watanabe, 2021). Empty
        by default, which is the plain encoder.
    self_condition: bool
        Whether each intermediate prediction is projected and added to the
        next block's input (Nozaki and Komatsu, 2021). Needs `inter_layers`.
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
        conv_kernel: int = 15,
        conv_norm: str = "layer",
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        ffn_expansion: int = 4,
        inter_layers: Sequence[int] = (),
        self_condition: bool = False,
    ):
        super().__init__()
        self.inter_layers = frozenset(inter_layers)
        # The last block is excluded: its prediction is the output itself.
        if not self.inter_layers <= set(range(1, n_layer)):
            raise ValueError(
                f"inter_layers must lie in 1..{n_layer - 1}, got {list(inter_layers)}"
            )
        if self_condition and not self.inter_layers:
            raise ValueError("self_condition needs inter_layers")
        # The attribute names are an optimiser group's surface: `get_opt`
        # resolves a configured group with `getattr(model, name)`, so a
        # parameter outside the named attributes is never optimised and
        # nothing says so. Everything with a parameter lives under `conv`,
        # `blocks`, `olayer` or `condition`; `pos` holds a buffer and no parameter.
        self.conv = build_subsampling(input_layer, n_mels, n_state)
        self.pos = RelativePositionalEncoding(n_state, n_ctx, dropout)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    n_state,
                    n_head,
                    conv_kernel=conv_kernel,
                    conv_norm=conv_norm,
                    expansion=ffn_expansion,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                )
                for _ in range(n_layer)
            ]
        )
        self.olayer = nn.Sequential(
            nn.Linear(n_state, n_state),
            nn.LeakyReLU(),
            nn.Linear(n_state, n_state),
            nn.LeakyReLU(),
            nn.Linear(n_state, odim),
        )
        self.condition = nn.Linear(odim, n_state) if self_condition else None

    def forward(
        self, x: Tensor, xlens: Tensor
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, List[Tensor]]]:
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
        inter: List[torch.Tensor]
            The intermediate log probabilities, each shaped like `x`. Only in
            training and only with `inter_layers`, so the validation loss and
            the predictions are the final layer's alone.
        """
        x, xlens = self.conv(x, xlens)
        x, positions = self.pos(x)

        # `keep` is per frame and `mask` is per key. The convolution needs the
        # first because its receptive field is wide; the attention needs the
        # second, broadcast over the heads and the queries.
        #
        # The padded **query** rows are deliberately not masked: masking a
        # query's whole row leaves the softmax nothing to normalise and
        # yields NaN. Their outputs are meaningless and go nowhere, since the
        # loss and the decoder both read `xlens`.
        keep = ~make_pad_mask(xlens, x.size(1))
        mask = keep.unsqueeze(1).unsqueeze(1)
        inter = []
        for number, block in enumerate(self.blocks, 1):
            x = block(x, positions, mask=mask, keep=keep)
            # Without conditioning an intermediate prediction reaches nothing
            # but its own loss, so evaluation skips it.
            if number in self.inter_layers and (
                self.training or self.condition is not None
            ):
                log_probs = F.log_softmax(self.olayer(x), dim=-1)
                inter.append(log_probs)
                if self.condition is not None:
                    x = x + self.condition(log_probs.exp())

        x = F.log_softmax(self.olayer(x), dim=-1)
        if self.training and inter:
            return x, xlens, inter
        return x, xlens
