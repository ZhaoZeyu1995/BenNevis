"""
Convolutional subsampling front ends, shared by the attention encoders.

An attention encoder's cost is quadratic in the sequence length, and a
filterbank at a 10ms shift gives 100 frames a second -- so every encoder here
reduces the frame rate before the first attention layer. `rnnp` does it inside
the recurrence with its `subsample` list; the transformer and the conformer do
it in front, with strided convolutions, which is where this module lives.

**The length arithmetic is derived rather than written down**, and that is the
point of the file. Each of the five front ends used to be its own class with
its output length spelled out as an expression -- `(xlens + 1) // 2` beside a
kernel of 3, a stride of 2 and a padding of 1 -- so the convolution and the
count of what it produces were two statements of one fact, kept in step by
hand. A mismatch there does not fail: the attention mask is built at one width
and the frames arrive at another, so either the mask is short, which lets a
query attend to padding, or it is long, which silently drops real frames. Both
are a slightly worse model and no error. `out_lens` now applies the
convolution's own formula, so the two cannot disagree.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

#: The named front ends, as `(kernel, stride, padding)` per convolution.
#: The names are the recipes' `input_layer` values and the numbers are the
#: total subsampling factor each achieves, so `ConvSub4` takes 100 frames a
#: second down to 25.
#:
#: These are the shapes the project already had; they are kept exactly,
#: because the factor decides the frame rate every topology's timing is
#: written against and `ConvSub2`'s 20ms is what `rnnp` produces.
SUBSAMPLING: dict = {
    "ConvSub2": ((3, 1, 1), (3, 2, 1)),
    "ConvSub3": ((3, 1, 1), (5, 3, 1)),
    "ConvSub4": ((3, 2, 1), (3, 2, 1)),
    "ConvSub6": ((3, 2, 1), (5, 3, 1)),
    "ConvSub8": ((3, 2, 1), (3, 2, 1), (3, 2, 1)),
}


class Conv1dSubsampling(nn.Module):
    """
    A stack of strided 1-D convolutions over the feature axis.

    Arguments
    ---------
    idim: int
        The width of one input frame.
    odim: int
        The width of one output frame, which is the encoder's model
        dimension: every convolution after the first both reads and writes
        it.
    layers: Sequence[Tuple[int, int, int]]
        One `(kernel, stride, padding)` triple per convolution, as
        `SUBSAMPLING` holds them.
    """

    def __init__(
        self,
        idim: int,
        odim: int,
        layers: Sequence[Tuple[int, int, int]],
    ):
        super().__init__()
        if not layers:
            raise ValueError("a subsampling front end needs at least one layer")
        self.layers = tuple(tuple(layer) for layer in layers)
        convs = []
        width = idim
        for kernel, stride, padding in self.layers:
            convs.append(
                nn.Conv1d(
                    width,
                    odim,
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                )
            )
            width = odim
        self.convs = nn.ModuleList(convs)

    @property
    def factor(self) -> int:
        """The total subsampling factor, as the product of the strides."""
        factor = 1
        for _, stride, _ in self.layers:
            factor *= stride
        return factor

    def out_lens(self, xlens: Tensor) -> Tensor:
        """
        The frame count each convolution leaves, by `torch.nn.Conv1d`'s own
        rule: `floor((L + 2 * padding - kernel) / stride) + 1`.

        Clamped at zero, because an utterance shorter than the kernel gives
        a negative count by that formula -- which would reach the attention
        mask as a negative width rather than as an empty utterance.

        Arguments
        ---------
        xlens: torch.Tensor
            The input lengths, of shape `(B,)`.

        Returns
        -------
        xlens: torch.Tensor
            The output lengths, of shape `(B,)`.
        """
        for kernel, stride, padding in self.layers:
            xlens = torch.div(
                xlens + 2 * padding - kernel,
                stride,
                rounding_mode="floor",
            )
            xlens = xlens + 1
        return xlens.clamp(min=0)

    def forward(self, x: Tensor, xlens: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Arguments
        ---------
        x: torch.Tensor
            The input of shape `(B, T, idim)`.
        xlens: torch.Tensor
            The input lengths, of shape `(B,)`.

        Returns
        -------
        x: torch.Tensor
            The output of shape `(B, T*, odim)`.
        xlens: torch.Tensor
            The output lengths, of shape `(B,)`, agreeing with `T*` for an
            utterance that fills the batch.
        """
        x = x.permute(0, 2, 1)
        for conv in self.convs:
            x = F.gelu(conv(x))
        return x.permute(0, 2, 1), self.out_lens(xlens)


def build_subsampling(name: str, idim: int, odim: int) -> Conv1dSubsampling:
    """
    Build one of the named front ends.

    Arguments
    ---------
    name: str
        A key of `SUBSAMPLING`, which is what a recipe's `input_layer`
        holds.
    idim: int
        The width of one input frame.
    odim: int
        The encoder's model dimension.

    Returns
    -------
    front_end: Conv1dSubsampling
        The front end.
    """
    if name not in SUBSAMPLING:
        raise ValueError(
            f"unknown input_layer {name!r}: expected one of "
            f"{', '.join(sorted(SUBSAMPLING))}"
        )
    return Conv1dSubsampling(idim, odim, SUBSAMPLING[name])
