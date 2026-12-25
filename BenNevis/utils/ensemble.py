"""
Combining several models' output probabilities into one.

An ensemble of acoustic models is decoded as one model: their per-frame
distributions are averaged and the search reads the average, so nothing
downstream of prediction knows how many models there were.

**The average is of probabilities and not of log probabilities**, which
is the decision here. The mean of several distributions is a
distribution, so what comes out still sums to one over the tokens and
the acoustic scale multiplying it keeps its meaning; the mean of the logs
is a geometric mixture and does not. It also matters for CTC in
particular, whose models spike: two models emitting one token a frame
apart each put blank where the other spikes, and a geometric mean
suppresses the token in both frames where this keeps half of each.

Functions
---------
average_log_probs
    One utterance's average over several models.
combine
    A whole recognition set, utterance by utterance.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

from typing import Iterator, Mapping, Sequence, Tuple

import numpy as np

__all__ = ["average_log_probs", "combine"]


def average_log_probs(members: Sequence[np.ndarray]) -> np.ndarray:
    """
    The log of the mean of several models' probabilities.

    Arguments
    ---------
    members: Sequence[np.ndarray]
        Log probabilities, one `(frames, tokens)` array per model.

    Returns
    -------
    np.ndarray
        The same shape, in float32.

    Raises
    ------
    ValueError
        When there are none, or their shapes differ. Different frame
        counts mean different subsampling and different widths mean
        different token tables; neither can be averaged, and broadcasting
        could make some of them look as though they could.
    """
    if not members:
        raise ValueError("there are no log probabilities to average")
    shapes = {np.shape(member) for member in members}
    if len(shapes) > 1:
        raise ValueError(f"the models' outputs differ in shape: {sorted(shapes)}")
    # Accumulated in double: float32 holds the inputs exactly and the
    # result is rounded once, on the way out.
    total = np.array(members[0], dtype=np.float64)
    for member in members[1:]:
        np.logaddexp(total, member, out=total)
    return (total - np.log(len(members))).astype(np.float32)


def combine(
    members: Sequence[Mapping[str, np.ndarray]],
) -> Iterator[Tuple[str, np.ndarray]]:
    """
    Average several models over every utterance, in the first one's order.

    Arguments
    ---------
    members: Sequence[Mapping[str, np.ndarray]]
        Utterance id to log probabilities, one mapping per model. A lazy
        `kaldiio.load_scp` loader is what the entry point passes, so one
        utterance is held at a time.

    Yields
    ------
    Tuple[str, np.ndarray]
        The utterance id and its average.

    Raises
    ------
    ValueError
        When the models did not predict the same utterances, since an
        average over whichever happened to be present would be a different
        model for different utterances.
    """
    if not members:
        raise ValueError("there are no models to combine")
    first = set(members[0])
    for number, member in enumerate(members[1:], start=2):
        different = first.symmetric_difference(member)
        if different:
            raise ValueError(
                f"model {number} and model 1 disagree on {len(different)} "
                f"utterances, {min(different)} among them"
            )
    for uttid in members[0]:
        try:
            yield uttid, average_log_probs([member[uttid] for member in members])
        except ValueError as failure:
            raise ValueError(f"{uttid}: {failure}") from failure
