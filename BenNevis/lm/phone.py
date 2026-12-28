"""
A phone n-gram for the denominator of MMI training.

The training criterion normalises a transcript's score by the score of every
phone sequence the denominator graph accepts. With a bare CTC topology that is
every sequence there is, which a softmax has already normalised, so the term
is nought. An n-gram over the training transcripts' phones makes it the
sequences that are plausible, which is what turns the difference into MMI.

Three things follow Kaldi's `chain-est-phone-lm`. The model is **unsmoothed**,
so the graph holds only the n-grams that occur; it has **no epsilon arcs**, a
history always being one that was seen; and it is estimated on the same data
that is trained on. Unlike Kaldi's there are no alignments to read the phones
from, so the counts are expectations over every pronunciation and optional
silence that the lexicon allows for a transcript. That is also what guarantees
that whatever the numerator accepts, the denominator accepts too. Without it
the loss would have no lower bound.

Standard library only, as `BenNevis.lm` is tier 1.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from BenNevis.lm.lexicon import Lexicon, position_dependent

#: The start of a sentence, which appears only at the front of a history.
BOS = "<s>"

#: The end of a sentence, which is counted like a phone and becomes a
#: state's final weight rather than an arc.
EOS = "</s>"

History = Tuple[str, ...]
Counts = Dict[History, Dict[str, float]]


def pronunciations(
    lexicon: Lexicon, position_dependent_phones: bool
) -> Dict[str, List[Tuple[str, ...]]]:
    """
    Every pronunciation of every word, suffixed as `phones.txt` has them.

    Arguments
    ---------
    lexicon: Lexicon
        The entries, from `read_lexicon`.
    position_dependent_phones: bool
        What the language directory was prepared with.

    Returns
    -------
    Dict[str, List[Tuple[str, ...]]]
        A word to its pronunciations.
    """
    table: Dict[str, List[Tuple[str, ...]]] = defaultdict(list)
    for word, phones in lexicon:
        table[word].append(
            position_dependent(phones) if position_dependent_phones else phones
        )
    return dict(table)


def expected_counts(
    transcripts: Iterable[Sequence[str]],
    prons: Mapping[str, Sequence[Tuple[str, ...]]],
    order: int,
    sil_prob: float,
    sil_phone: str,
    oov_word: str,
) -> Counts:
    """
    Expected n-gram counts over the phone sequences of some transcripts.

    A word's pronunciations are equally likely, and the optional silence comes
    at the start and after every word with probability `sil_prob`, which is
    what the lexicon FST says. The expectation is exact: the only thing the
    next count depends on is the history, so it is enough to carry the
    probability of each history from one word to the next.

    Arguments
    ---------
    transcripts: Iterable[Sequence[str]]
        The words of each utterance.
    prons: Mapping[str, Sequence[Tuple[str, ...]]]
        From `pronunciations`.
    order: int
        The n of the n-gram, at least 2.
    sil_prob: float
        The probability of the optional silence.
    sil_phone: str
        The optional-silence phone, which takes no position suffix.
    oov_word: str
        What a word missing from the lexicon is read as.

    Returns
    -------
    Counts
        History to next phone, or `EOS`, to expected count.
    """
    if order < 2:
        raise ValueError(f"order must be at least 2, not {order}")
    counts: Counts = defaultdict(lambda: defaultdict(float))
    keep = order - 1

    def extend(state, options):
        after: Dict[History, float] = defaultdict(float)
        for history, prob in state.items():
            for phones, share in options:
                now, weight = history, prob * share
                for phone in phones:
                    counts[now][phone] += weight
                    now = (now + (phone,))[-keep:]
                after[now] += weight
        return after

    silence = [((), 1.0 - sil_prob), ((sil_phone,), sil_prob)]
    silence = [option for option in silence if option[1] > 0]
    for words in transcripts:
        state = extend({(BOS,): 1.0}, silence)
        for word in words:
            options = prons[word] if word in prons else prons[oov_word]
            state = extend(state, [(phones, 1 / len(options)) for phones in options])
            state = extend(state, silence)
        extend(state, [((EOS,), 1.0)])
    return {history: dict(nexts) for history, nexts in counts.items()}


def build_phone_lm_text(counts: Counts, phones: Mapping[str, int]) -> str:
    """
    The n-gram as an acceptor in OpenFST text, with costs as weights.

    Arguments
    ---------
    counts: Counts
        From `expected_counts`.
    phones: Mapping[str, int]
        The phone table the labels are written against, `k2/phones.txt`.

    Returns
    -------
    str
        One arc a line, `source destination label cost`, and one final state
        a line, `state cost`. The start state is 0.
    """
    keep = max(len(history) for history in counts)
    order = sorted(counts, key=lambda history: (history != (BOS,), history))
    states = {history: index for index, history in enumerate(order)}
    lines = []
    for history in order:
        nexts = counts[history]
        total = sum(nexts.values())
        for phone in sorted(nexts):
            cost = -math.log(nexts[phone] / total)
            if phone == EOS:
                lines.append(f"{states[history]}\t{cost:.9g}")
            else:
                target = states[(history + (phone,))[-keep:]]
                lines.append(
                    f"{states[history]}\t{target}\t{phones[phone]}\t{cost:.9g}"
                )
    return "\n".join(lines) + "\n"
