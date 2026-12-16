"""
Byte-pair encoding, for the neural language model that rescores n-best
lists.

**Why subwords and not words.** Rescoring prices a word sequence, and a
word-level model over this corpus's lexicon would need a softmax across
**206,507 words** -- some 100M parameters at a width of 512, before any
of the model proper, which does not fit a free T4 with a useful batch.
Restricting the vocabulary reintroduces unknown words, and in this lane
an unknown word is not a small error: `NbestRescorer` cannot price that
hypothesis, so it declines **the whole utterance** and keeps whatever the
decode chose. A rare word in any one of twenty alternatives would
silently stop rescoring exactly the utterances most likely to be wrong.
A subword vocabulary of a few thousand has a cheap softmax and **no
unknown words at all**, and still prices the word string correctly:
the segmentation is deterministic, so the subword probabilities multiply
to a probability of the words.

**Why it is written here rather than taken from a library.**
`sentencepiece` is what icefall uses and would do this well. It is also a
compiled dependency on the training path of a project whose stated
direction is to have fewer of those -- the same argument that removed
OpenFST from training and is removing Kaldi. BPE's *training* is the only
expensive part and it does not run on sentences: it runs on a table of
**word types with frequencies**, which for 40 million sentences is a few
hundred thousand entries whatever the corpus size. A few thousand merges
over that is seconds of Python, so the dependency buys nothing here.

**The one decision that is not a default.** A character this tokeniser
has never seen is **refused**, not mapped to an unknown symbol. The
alphabet is closed and small -- measured on this corpus's own 206,507
words, it is the 26 letters and an apostrophe, nothing else -- so an
unseen character means the text is not what the model was trained on. A
silent mapping would let two different words encode identically and so
score identically, which is the "wrong rather than broken" shape this
project collects.

Functions
---------
learn_bpe
    The merge list, from a word-frequency table.
BpeTokeniser
    Applies a merge list; encodes, decodes, saves and loads.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

__all__ = ["BpeTokeniser", "learn_bpe", "word_frequencies"]

#: Marks where a word ends, so a segmentation can be decoded back to
#: words without a separate word-boundary convention. Chosen to be
#: impossible as a corpus character, which the alphabet measurement makes
#: safe: this corpus's words are letters and apostrophes alone.
END = "</w>"


def word_frequencies(lines: Iterable[str]) -> Dict[str, int]:
    """
    Count word types, which is what BPE is trained on.

    **Types rather than tokens, and that is what makes pure Python
    enough.** Merging operates on each distinct word once, weighted by
    how often it occurs, so a corpus of 40 million sentences and one of
    one million produce tables of a similar size -- a few hundred
    thousand entries -- and the merge loop's cost follows the table
    rather than the corpus.

    Arguments
    ---------
    lines: Iterable[str]
        The corpus, one sentence a line. Read lazily, so a 1.4GiB file
        need not be held.

    Returns
    -------
    Dict[str, int]
        Each word and how often it occurred.
    """
    counts: Counter = Counter()
    for line in lines:
        counts.update(line.split())
    return dict(counts)


def _split(word: str) -> Tuple[str, ...]:
    """One word as its starting symbols: characters, then the end mark."""
    return tuple(word) + (END,)


def learn_bpe(
    frequencies: Mapping[str, int],
    merges: int,
    minimum_frequency: int = 2,
) -> List[Tuple[str, str]]:
    """
    The merge list, most frequent pair first.

    Arguments
    ---------
    frequencies: Mapping[str, int]
        Word types and their counts, as `word_frequencies` gives them.
    merges: int
        How many merges to learn. The vocabulary ends up at roughly this
        plus the alphabet plus one, so 5,000 merges is a vocabulary of
        about 5,030 -- a softmax two orders of magnitude cheaper than the
        206,507-word one this exists to avoid.
    minimum_frequency: int
        Pairs rarer than this are not merged. Two, because a merge that
        fires once describes a typo rather than the language, and the
        vocabulary is better spent elsewhere.

    Returns
    -------
    List[Tuple[str, str]]
        The pairs to merge, **in the order learned** -- which is the
        order they must be applied in, since a later merge may consume a
        symbol an earlier one created.

    Raises
    ------
    ValueError
        If `merges` is negative.
    """
    if merges < 0:
        raise ValueError(f"merges must not be negative, got {merges}")

    # The working set: each word as a symbol tuple, with its count.
    words: Dict[Tuple[str, ...], int] = {}
    for word, count in frequencies.items():
        if word:
            words[_split(word)] = words.get(_split(word), 0) + count

    learned: List[Tuple[str, str]] = []
    for _ in range(merges):
        pairs: Counter = Counter()
        for symbols, count in words.items():
            for left, right in zip(symbols, symbols[1:]):
                pairs[(left, right)] += count
        if not pairs:
            break
        pair, count = pairs.most_common(1)[0]
        if count < minimum_frequency:
            # **Stop rather than continue.** Everything rarer is rarer
            # still, so the remaining merges would all describe noise,
            # and a short list is the honest answer to "learn 5,000" on
            # a corpus that does not contain 5,000 worthwhile merges.
            break
        learned.append(pair)
        joined = pair[0] + pair[1]
        rebuilt: Dict[Tuple[str, ...], int] = {}
        for symbols, number in words.items():
            merged: List[str] = []
            index = 0
            while index < len(symbols):
                if (
                    index + 1 < len(symbols)
                    and symbols[index] == pair[0]
                    and symbols[index + 1] == pair[1]
                ):
                    merged.append(joined)
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            key = tuple(merged)
            rebuilt[key] = rebuilt.get(key, 0) + number
        words = rebuilt
    return learned


class BpeTokeniser:
    """
    A learned merge list, applied.

    Arguments
    ---------
    merges: Sequence[Tuple[str, str]]
        The pairs, in the order `learn_bpe` returned them.
    alphabet: Iterable[str]
        Every character the corpus contained. Held so that an unseen
        character can be **refused**: see the module docstring.
    """

    def __init__(
        self,
        merges: Sequence[Tuple[str, str]],
        alphabet: Iterable[str],
    ) -> None:
        self.merges = [tuple(pair) for pair in merges]
        self.alphabet = frozenset(alphabet)
        #: Rank by pair, so applying the list is a lookup rather than a
        #: scan: a word of n symbols otherwise costs n times the list's
        #: length, and the list has thousands of entries.
        self._rank = {pair: index for index, pair in enumerate(self.merges)}
        self._cache: Dict[str, Tuple[str, ...]] = {}
        pieces = set(self.alphabet) | {END}
        for left, right in self.merges:
            pieces.add(left + right)
        #: Sorted, so two tokenisers learned from the same merges number
        #: their vocabulary identically -- a model's weights are only
        #: valid while the indices stay put.
        self.vocabulary = sorted(pieces)
        self.index = {piece: number for number, piece in enumerate(self.vocabulary)}

    def encode_word(self, word: str) -> Tuple[str, ...]:
        """
        One word as subword pieces.

        Raises
        ------
        KeyError
            If the word holds a character the alphabet does not. The
            scorer turns that into "this sequence cannot be priced",
            which leaves an utterance alone rather than scoring it wrong.
        """
        if word in self._cache:
            return self._cache[word]
        unknown = sorted(set(word) - self.alphabet)
        if unknown:
            raise KeyError(
                f"{word!r} holds {unknown} which the tokeniser's alphabet "
                f"does not; the text is not what this model was trained on"
            )
        symbols = list(_split(word))
        while len(symbols) > 1:
            ranked = [
                (self._rank[pair], position)
                for position, pair in enumerate(zip(symbols, symbols[1:]))
                if pair in self._rank
            ]
            if not ranked:
                break
            _, position = min(ranked)
            symbols[position : position + 2] = [
                symbols[position] + symbols[position + 1]
            ]
        pieces = tuple(symbols)
        self._cache[word] = pieces
        return pieces

    def encode(self, words: Sequence[str]) -> List[str]:
        """A word sequence as one flat list of pieces."""
        return [piece for word in words for piece in self.encode_word(word)]

    def encode_ids(self, words: Sequence[str]) -> List[int]:
        """The same, as vocabulary indices."""
        return [self.index[piece] for piece in self.encode(words)]

    def decode(self, pieces: Iterable[str]) -> List[str]:
        """
        Pieces back to words, which is what makes the encoding checkable.

        A tokeniser that cannot be inverted cannot be tested against
        anything but itself.
        """
        words: List[str] = []
        current = ""
        for piece in pieces:
            if piece.endswith(END):
                words.append(current + piece[: -len(END)])
                current = ""
            else:
                current += piece
        if current:
            words.append(current)
        return words

    def save(self, path: Path) -> None:
        """
        Write the merges and the alphabet as JSON.

        The *vocabulary* is derived rather than stored, so a model's
        indices cannot disagree with the merges they were built from --
        the same reason `k2/tokens.txt` is read rather than recomputed.
        """
        Path(path).write_text(
            json.dumps(
                {
                    "merges": [list(pair) for pair in self.merges],
                    "alphabet": sorted(self.alphabet),
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BpeTokeniser":
        """Read one back."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            merges=[tuple(pair) for pair in data["merges"]],
            alphabet=data["alphabet"],
        )
