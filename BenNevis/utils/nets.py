"""
Network related utility functions.
Authors:
    Zeyu Zhao (The University of Edinburgh) 2024
"""

import math
from typing import Optional

import torch


def sinusoids(
    length: int,
    channels: int,
    max_timescale: int = 10000,
) -> torch.Tensor:
    """
    Build a sinusoidal positional embedding table.

    The timescales are spaced logarithmically rather than by the original
    Transformer's fixed geometric progression. That is the form Whisper's
    encoder used, and where this function came from -- it was lifted out of
    `BenNevis/models/whisper.py` before that module was deleted. It lives
    in `utils` because a positional embedding belongs to no one encoder:
    `TransformerModel` reads it, and so will the conformer.

    Arguments
    ---------
    length: int
        The number of positions, i.e. the maximum sequence length.
    channels: int
        The embedding dimension. Must be even, as half the channels carry
        sines and half cosines.
    max_timescale: int
        The longest wavelength represented, by default 10000.

    Returns
    -------
    embedding: torch.Tensor
        The positional embedding, of shape `(length, channels)`.
    """
    assert channels % 2 == 0, f"channels must be even, but got {channels}"
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    scaled_time = torch.arange(length)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


def relative_sinusoids(
    length: int,
    channels: int,
    max_timescale: int = 10000,
) -> torch.Tensor:
    """
    Build a sinusoidal table over **signed** relative distances, for the
    Transformer-XL style attention the conformer uses.

    Where `sinusoids` indexes absolute positions `0 .. length - 1`, this
    indexes the distances a sequence of `length` frames can hold, which run
    from `length - 1` down to `-(length - 1)` -- so the table has `2 * length
    - 1` rows and **row `k` is the distance `length - 1 - k`**. That ordering
    is not a convention anyone is free to choose: it is what the shift trick
    in `ConformerRelativeAttention` reads, and getting it backwards gives a
    model that trains to a slightly worse score with no error anywhere.

    The basis is `sinusoids`', so the two agree on timescales: half the
    channels carry sines and half cosines, spaced logarithmically. The sine
    half is what makes a negative distance distinguishable from a positive
    one -- it is odd where the cosine half is even -- so a layout dropping
    either half would make the encoder unable to tell past from future.

    Arguments
    ---------
    length: int
        The longest sequence the table must serve, in frames.
    channels: int
        The embedding dimension. Must be even.
    max_timescale: int
        The longest wavelength represented, by default 10000.

    Returns
    -------
    embedding: torch.Tensor
        The table, of shape `(2 * length - 1, channels)`.
    """
    assert channels % 2 == 0, f"channels must be even, but got {channels}"
    assert length >= 1, f"length must be positive, but got {length}"
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
    distances = torch.arange(length - 1, -length, -1, dtype=torch.float32)
    scaled_time = distances[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


def make_pad_mask(
    lengths: torch.Tensor,
    maxlen: Optional[int] = None,
) -> torch.Tensor:
    """
    Function to transform a list of lengths to a mask tensor.
    The output mask tensor has a shape of (B, maxlen) and dtype of bool,
    where B is the batch size and maxlen is the maximum length of the
    sequences in the batch. The mask tensor is True for padded elements
    and False for non-padded elements. This is useful for applying torch.masked_fill() to sequences,
    but broadcastability has to be dealt with manually.

    Arguments
    ---------
    lengths: torch.Tensor
        Batch of lengths (B,).
    maxlen: Optional[int]
        Maximum length of the tensor. If None, it will be automatically
        decided by the max value of lengths.

    Returns
    -------
    masks: torch.Tensor
        Mask tensor of shape (B, maxlen).
        Note that the dtype is bool.
    """
    if maxlen is None:
        maxlen = lengths.max().item()

    # Create a range tensor that matches the shape we need
    # torch.arange creates a tensor [0, 1, ..., max_length-1]
    # We then compare this range tensor to each sequence length
    range_tensor = (
        torch.arange(maxlen, device=lengths.device)
        .unsqueeze(0)
        .expand(len(lengths), maxlen)
    )

    # Create the mask by comparing each sequence length to the range tensor
    # The comparison is broadcasted across the batch dimension
    masks = range_tensor >= lengths.unsqueeze(1)

    return masks


def lens2mask(
    lengths: torch.Tensor,
    maxlen: int = None,
    dtype=torch.float32,
):
    """
    This function transforms a length tensor to a mask tensor.

    Arguments
    ---------
    lengths: torch.Tensor
        The length tensor of shape (B,).
    maxlen: int
        The maximum length of the sequences in the batch, defaults to None.
    dtype: torch.dtype
        The dtype of the mask tensor, defaults to torch.float32.

    Returns
    -------
    mask: torch.Tensor
        The mask tensor of shape (B, 1, maxlen, maxlen), where B is the batch size
        and maxlen is the maximum length of the sequences in the batch.
        For the i-th sequence, the value mask[i, 0, j, k] is 0. if j < lengths[i],
        and -inf otherwise.

    Notes
    -----
    **Nothing calls this any more**, and the reason is worth knowing before
    anything calls it again. `TransformerModel` used to, and now builds a
    *boolean* key-padding mask from `make_pad_mask` instead, which
    `torch.nn.functional.scaled_dot_product_attention` takes directly. Two
    properties of the additive form decided that: it is quadratic in the
    sequence length where the boolean form is linear and broadcast -- 1,500
    frames is 2.25M floats an utterance -- and it fills the masked entries
    with `torch.finfo(dtype).min`, which is arithmetic on the logits rather
    than exclusion from them, so under `torch.autocast` adding -3.4e38 to a
    finite score overflows and the softmax returns NaN rather than a zero
    weight.

    It is kept because it is a correct and documented utility and because an
    additive mask is the right shape for a mask that is not a simple padding
    one -- a future decoder's causal mask, for instance. A caller wanting
    padding alone should prefer `make_pad_mask`.
    """
    if maxlen is None:
        maxlen = lengths.max().item()
    mask = torch.arange(maxlen, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(
        1
    )
    mask = mask.float()
    mask[mask == 0] = torch.finfo(dtype).min
    mask[mask == 1] = 0.0
    mask = mask.unsqueeze(1).unsqueeze(1).expand(-1, 1, maxlen, maxlen)
    return mask
