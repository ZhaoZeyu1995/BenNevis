"""
A factorised TDNN encoder (TDNN-F), after Povey et al., "Semi-Orthogonal
Low-Rank Matrix Factorization for Deep Neural Networks" (2018).

The layers are those of Kaldi's mini-librispeech chain recipe,
`local/chain/tuning/run_tdnn_1j.sh`. Four things differ from it:

- There are no i-vectors, which need a separately trained extractor.
- There is no cross-entropy output, which needs a frame-level target.
- The outputs are normalised by a softmax. A constant added to a frame's
  scores cancels between the numerator and the denominator of `GraphLoss`, so
  with `use_den` this changes neither the loss nor its gradient.
- The input is this project's filterbank rather than 40 cepstra turned back
  into one, and SpecAugment is the trainer's.

Kaldi evaluates its network at every third frame only. From the sixth layer on
every offset is a multiple of three, so that is the same as dropping two frames
in three after the fifth, which is what happens here.

Frames past an utterance's end are zeroed before every convolution, so an
output does not depend on how much padding the batch needed.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from BenNevis.models.conformer import MaskedBatchNorm1d
from BenNevis.utils.nets import make_pad_mask


@torch.no_grad()
def constrain_orthonormal(weight: Tensor) -> None:
    """
    Move a matrix one step towards a multiple of a semi-orthogonal one.

    This is `ConstrainOrthonormalInternal` of Kaldi's `nnet3/nnet-utils.cc`
    with a floating scale, including its slower step far from convergence.

    Arguments
    ---------
    weight: torch.Tensor
        A matrix with no more rows than columns, or a convolution's kernel,
        whose first dimension is the rows. Updated in place.
    """
    matrix = weight.reshape(weight.size(0), -1)
    rows, columns = matrix.shape
    if rows > columns:
        raise ValueError(f"expected no more rows than columns, got {rows}x{columns}")
    gram = matrix @ matrix.T
    trace = gram.trace()
    if trace < 1e-15:
        return
    square = (gram * gram).sum()
    scale2 = square / trace
    # 1 when the rows are orthogonal and equally long, and larger otherwise.
    ratio = square * rows / trace**2
    speed = 0.125
    if ratio > 1.02:
        speed *= 0.5
    if ratio > 1.1:
        speed *= 0.5
    gram.diagonal().sub_(scale2)
    matrix = matrix - 4 * speed / scale2 * (gram @ matrix)
    weight.copy_(matrix.view_as(weight))


class ReluBatchNorm(nn.Module):
    """
    A ReLU and a batch norm without a scale or an offset, as Kaldi's has none.

    Arguments
    ---------
    dim: int
        The number of channels.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm = MaskedBatchNorm1d(dim, affine=False)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, C, T)`.
        keep: torch.Tensor
            A boolean mask of shape `(B, T)`, True on a real frame.

        Returns
        -------
        x: torch.Tensor
            The output, same shape, in single precision and nought where
            `keep` is False.
        """
        return masked(self.norm(F.relu(x).float(), keep), keep)


def masked(x: Tensor, keep: Tensor) -> Tensor:
    """Zero the frames of `x`, `(B, C, T)`, where `keep`, `(B, T)`, is False."""
    return x.masked_fill(~keep.unsqueeze(1), 0.0)


class TdnnfLayer(nn.Module):
    """
    One factorised layer with a scaled residual connection.

    A linear map of the frames `(-stride, 0)` to the bottleneck, then an affine
    map of its frames `(0, stride)` back up. A stride of nought looks at the
    current frame alone.

    Arguments
    ---------
    dim: int
        The number of channels in and out.
    bottleneck: int
        The number of channels between the two maps.
    stride: int
        The frame offset of both maps.
    bypass_scale: float
        What the input is multiplied by before it is added to the output.
    """

    def __init__(self, dim: int, bottleneck: int, stride: int, bypass_scale: float):
        super().__init__()
        self.stride = stride
        self.bypass_scale = bypass_scale
        shape = {"kernel_size": 2 if stride else 1, "dilation": stride or 1}
        self.linear = nn.Conv1d(dim, bottleneck, bias=False, **shape)
        self.affine = nn.Conv1d(bottleneck, dim, **shape)
        self.activation = ReluBatchNorm(dim)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, C, T)`, nought where `keep` is False.
        keep: torch.Tensor
            A boolean mask of shape `(B, T)`, True on a real frame.

        Returns
        -------
        x: torch.Tensor
            The output, same shape, and nought where `keep` is False.
        """
        out = masked(self.linear(F.pad(x, (self.stride, 0))), keep)
        out = self.affine(F.pad(out, (0, self.stride)))
        return self.activation(out, keep) + self.bypass_scale * x


class TdnnfModel(nn.Module):
    """
    A TDNN-F encoder for a BenNevis topology, at a third of the frame rate.

    Arguments
    ---------
    n_mels: int
        The width of one input frame. Left `null` in a recipe and filled in
        from the data by `BenNevis.utils.data.resolve_input_width`.
    odim: int
        The number of output tokens. Left `null` in a recipe and filled in
        from the language directory.
    dim: int
        The number of channels of every layer.
    bottleneck: int
        The bottleneck of every factorised layer.
    strides: Sequence[int]
        The offset of each factorised layer before the subsampling, in input
        frames.
    subsampled_strides: Sequence[int]
        The same after it, in output frames.
    prefinal_dim: int
        The width of the two linear bottlenecks around the last hidden layer.
    bypass_scale: float
        The scale of the residual connections.
    constrain_every: int
        How many updates pass between two applications of the constraint.
    """

    #: One output frame for this many input frames.
    SUBSAMPLING = 3

    def __init__(
        self,
        n_mels: int,
        odim: int,
        dim: int = 768,
        bottleneck: int = 96,
        strides: Sequence[int] = (1, 1, 1, 0),
        subsampled_strides: Sequence[int] = (1,) * 8,
        prefinal_dim: int = 192,
        bypass_scale: float = 0.66,
        constrain_every: int = 4,
    ):
        super().__init__()
        self.input_norm = MaskedBatchNorm1d(n_mels, affine=False)
        self.first = nn.Conv1d(3 * n_mels, dim, 1)
        self.first_activation = ReluBatchNorm(dim)
        self.layers = nn.ModuleList(
            TdnnfLayer(dim, bottleneck, stride, bypass_scale) for stride in strides
        )
        self.subsampled_layers = nn.ModuleList(
            TdnnfLayer(dim, bottleneck, stride, bypass_scale)
            for stride in subsampled_strides
        )
        self.prefinal_in = nn.Conv1d(dim, prefinal_dim, 1, bias=False)
        self.prefinal = nn.Conv1d(prefinal_dim, dim, 1)
        self.prefinal_activation = ReluBatchNorm(dim)
        self.prefinal_out = nn.Conv1d(dim, prefinal_dim, 1, bias=False)
        self.prefinal_norm = MaskedBatchNorm1d(prefinal_dim, affine=False)
        self.olayer = nn.Conv1d(prefinal_dim, odim, 1)
        self.constrain_every = constrain_every
        self.updates = 0
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                fan_in = module.weight[0].numel()
                nn.init.normal_(module.weight, std=fan_in**-0.5)
                if module.bias is not None:
                    nn.init.normal_(module.bias)
        # Kaldi's output layer starts at nought, so every token starts equal.
        nn.init.zeros_(self.olayer.weight)
        nn.init.zeros_(self.olayer.bias)

    def constrained(self) -> Tuple[Tensor, ...]:
        """The weights that are kept close to semi-orthogonal."""
        layers = (*self.layers, *self.subsampled_layers)
        return (
            *(layer.linear.weight for layer in layers),
            self.prefinal_in.weight,
            self.prefinal_out.weight,
        )

    def after_update(self) -> None:
        """
        Apply the constraint, every `constrain_every` calls.

        `Trainer` calls this after each optimiser update. Kaldi draws at random
        whether to apply it. Counting instead keeps every rank's copy the same.
        """
        self.updates += 1
        if self.updates % self.constrain_every == 0:
            for weight in self.constrained():
                constrain_orthonormal(weight)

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
            Log probabilities of shape `(B, T*, odim)`, where `T*` is a third
            of `T`, rounded up.
        xlens: torch.Tensor
            The output lengths, of shape `(B,)`.
        """
        x = x.transpose(1, 2)
        keep = ~make_pad_mask(xlens, x.size(2)).to(x.device)
        x = masked(self.input_norm(x.float(), keep), keep)
        before, after = F.pad(x, (1, 0))[..., :-1], F.pad(x, (0, 1))[..., 1:]
        x = torch.cat([x, after - before, after + before - 2 * x], dim=1)
        x = self.first_activation(self.first(x), keep)
        for layer in self.layers:
            x = layer(x, keep)

        x, keep = x[..., :: self.SUBSAMPLING], keep[:, :: self.SUBSAMPLING]
        xlens = torch.div(
            xlens + self.SUBSAMPLING - 1, self.SUBSAMPLING, rounding_mode="floor"
        )
        for layer in self.subsampled_layers:
            x = layer(x, keep)
        x = self.prefinal_activation(self.prefinal(self.prefinal_in(x)), keep)
        x = self.prefinal_norm(self.prefinal_out(x).float(), keep)
        return F.log_softmax(self.olayer(x).transpose(1, 2), dim=-1), xlens
