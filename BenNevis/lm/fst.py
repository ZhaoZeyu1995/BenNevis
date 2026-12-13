"""
Turning an ARPA back-off model into a weighted FST.

This is the other half of replacing Kaldi's `arpa2fst`. The construction is
the standard one, and worth stating because the code is short enough to look
like it is doing less than it is:

* **A state per history.** The empty history is the unigram state; `<s>` is
  the start. A state exists for every n-gram that can *be* a history, which
  is every entry below the highest order.
* **An arc per n-gram.** The entry `h w` becomes an arc from `state(h)` to
  `state((h + w) truncated to order - 1)`, labelled `w:w`, weighted
  `-logprob * ln(10)`.
* **A back-off arc per history**, from `state(h)` to `state(h[1:])`,
  labelled `disambig:<eps>` and weighted by the back-off. The disambiguation
  symbol rather than `<eps>` on the input side is what keeps the composed
  graph determinisable -- two paths differing only in how far they backed
  off would otherwise be indistinguishable.
* **`</s>` is a final weight, not an arc.** This is what makes the FST
  finite: without it every path could be extended for ever.

The result is not byte-identical to `arpa2fst`'s and is not meant to be --
see the equivalence standard in CLAUDE.md. It is checked by assigning the
same weight to the same word sequences, against the back-off rule in
`BenNevis.lm.arpa` and against the `G.fst` Kaldi actually produced.

Functions
---------
build_fst_text
    The OpenFST text form, with integer labels.
total_weight
    Walk a built FST and total a word sequence's weight; the checking tool.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import bisect
import heapq
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from BenNevis.lm.arpa import BOS, EOS, LOG10_TO_NAT, ArpaModel

__all__ = ["build_fst_text", "build_arcs", "start_state", "total_weight", "Arc"]

#: One arc: source, destination, input label, output label, weight.
Arc = Tuple[int, int, int, int, float]

#: Kaldi's default, and what `prepare_lang.sh` puts in `words.txt`.
DISAMBIG = "#0"


def _weight(logprob: float) -> float:
    """An ARPA base-ten log probability as an FST weight."""
    return -logprob * LOG10_TO_NAT


def build_arcs(
    model: ArpaModel,
    symbols: Dict[str, int],
    disambig: str = DISAMBIG,
) -> Tuple[List[Arc], Dict[int, float], Dict[Tuple[str, ...], int]]:
    """
    The arcs, final weights and state numbering of the model's FST.

    Arguments
    ---------
    model: ArpaModel
        The parsed model.
    symbols: Dict[str, int]
        The word symbol table, mapping a word to its integer id. Every word
        the model scores must be in it.
    disambig: str
        The symbol labelling back-off arcs on the input side.

    Returns
    -------
    Tuple[List[Arc], Dict[int, float], Dict[Tuple[str, ...], int]]
        The arcs, the final weights by state, and the history-to-state map.
        The last is returned for the tests rather than used here: it is the
        only way to say anything about the *structure* of a construction
        whose state numbering is deliberately not Kaldi's.

    Raises
    ------
    KeyError
        If a word the model scores is absent from the symbol table, or the
        disambiguation symbol is. Both mean the lexicon and the model were
        prepared from different vocabularies, which is a mistake that would
        otherwise show up as a bad WER.
    """
    if disambig not in symbols:
        raise KeyError(
            f"the symbol table has no {disambig!r}; prepare_lang.sh adds it, "
            f"and the back-off arcs cannot be labelled without it"
        )
    disambig_id = symbols[disambig]

    # A history needs a state only if some n-gram actually extends it.
    # Giving one to every entry below the highest order instead produces
    # 1,162,307 states for mini-librispeech's 3-gram against arpa2fst's
    # 249,532 -- functionally the same FST, since the extra states carry
    # nothing but a back-off arc, but 4.7 times the states, and G is
    # composed and determinised into a TLG that is already 334MB.
    histories = {()}
    if (BOS,) in model.entries:
        # Only where the model has one. Adding it unconditionally gives a
        # model with no sentence boundary a start state reachable by
        # nothing, whose only arc is a free back-off to the unigram state --
        # harmless but a lie about the model's shape.
        histories.add((BOS,))
    for words in model.entries:
        if len(words) > 1:
            histories.add(words[:-1])
    # A history must be a state before an arc can point at it, and the
    # longest-suffix search below relies on every suffix of a state also
    # being one.
    for history in list(histories):
        for cut in range(1, len(history)):
            histories.add(history[cut:])

    # The numbering is this construction's own. Sorted, so it is at least
    # deterministic across runs and platforms -- which byte-comparing two
    # *Python* captures still needs, even though Kaldi's numbering is not
    # being reproduced.
    ordered = sorted(histories, key=lambda h: (len(h), h))
    state_of = {history: index for index, history in enumerate(ordered)}

    def truncate(history: Tuple[str, ...]) -> Tuple[int, Tuple[str, ...]]:
        """The longest suffix of `history` that is a state."""
        candidate = history
        while candidate not in state_of:
            candidate = candidate[1:]
        return state_of[candidate], candidate

    arcs: List[Arc] = []
    finals: Dict[int, float] = {}

    for words, entry in sorted(
        model.entries.items(), key=lambda kv: (len(kv[0]), kv[0])
    ):
        history, word = words[:-1], words[-1]
        if history not in state_of:
            # A history the model gives probabilities for but that cannot be
            # reached -- it exists only at the highest order. Nothing to
            # hang the arc on, and backing off reaches the same weight.
            continue
        source = state_of[history]

        if word == EOS:
            # Not an arc: the sentence ends here.
            finals[source] = _weight(entry.logprob)
            continue
        if word == BOS:
            # <s> is a history, never a prediction. arpa2fst drops it too.
            continue

        if word not in symbols:
            raise KeyError(
                f"{word!r} is in the language model but not in the symbol "
                f"table; the lexicon and the model disagree"
            )
        destination, _ = truncate(words)
        arcs.append(
            (source, destination, symbols[word], symbols[word], _weight(entry.logprob))
        )

    # Back-off arcs. Every state but the unigram one backs off to its
    # suffix; the unigram state has nothing shorter to fall back to.
    for history in ordered:
        if not history:
            continue
        source = state_of[history]
        destination, _ = truncate(history[1:])
        arcs.append(
            (source, destination, disambig_id, 0, _weight(model.backoff_of(history)))
        )

    # The unigram state must be final, or a sentence whose last history has
    # no </s> entry has nowhere to end. Its weight is </s>'s unigram.
    unigram = state_of[()]
    if unigram not in finals and (EOS,) in model.entries:
        finals[unigram] = _weight(model.entries[(EOS,)].logprob)

    return arcs, finals, state_of


def start_state(state_of: Dict[Tuple[str, ...], int]) -> int:
    """
    The state a sentence starts from.

    `<s>`'s history, falling back to the unigram state for a model that has
    no `<s>` at all. Named rather than inlined because getting it wrong is
    invisible on a unigram model and wrong on every other -- the lowest
    numbered state is the unigram one, and starting there scores every
    sentence as though it had no beginning.

    Arguments
    ---------
    state_of: Dict[Tuple[str, ...], int]
        The history-to-state map from `build_arcs`.

    Returns
    -------
    int
        The start state.
    """
    return state_of.get((BOS,), state_of[()])


def build_fst_text(
    model: ArpaModel,
    symbols: Dict[str, int],
    disambig: str = DISAMBIG,
) -> str:
    """
    The model as OpenFST text, with integer labels.

    The start state is whichever state `<s>` is, because OpenFST's text
    format takes the source of the first line as the start -- so the arcs
    out of `<s>` are written first.

    Arguments
    ---------
    model: ArpaModel
        The parsed model.
    symbols: Dict[str, int]
        The word symbol table.
    disambig: str
        The symbol labelling back-off arcs.

    Returns
    -------
    str
        Text suitable for `fstcompile`, or for `k2.Fsa.from_openfst`.
    """
    arcs, finals, state_of = build_arcs(model, symbols, disambig)
    start = start_state(state_of)

    lines: List[str] = []
    # The start state's arcs first, so OpenFST reads the right start state.
    for arc in sorted(arcs, key=lambda a: (a[0] != start, a[0], a[2], a[1])):
        lines.append(f"{arc[0]}\t{arc[1]}\t{arc[2]}\t{arc[3]}\t{arc[4]:.8g}")
    for state in sorted(finals):
        lines.append(f"{state}\t{finals[state]:.8g}")
    return "\n".join(lines) + "\n"


#: What a state with no outgoing arcs indexes to. A module constant so
#: the search's `get` has nothing to allocate per visit.
_NO_ARCS: Tuple[List[int], List[Arc]] = ([], [])


class SentenceProbe:
    """
    The arc table indexed once, so many sentences can be priced.

    `total_weight` groups the arcs by source state on every call, which
    is O(arcs) -- 5 million of them for mini-librispeech's `tgmed` -- for
    a search that then visits a few dozen. One question is a reasonable
    thing to ask that way; **rescoring asks twenty thousand**, one per
    hypothesis of a thousand utterances, and paying the grouping per
    question is the shape `LabelProbe` already exists to avoid one level
    up: "the pack is per graph, not per question".

    **The index is by `(source, input label)` and not by source alone,
    which is the difference between pricing a hypothesis in
    milliseconds and in a tenth of a second.** Grouping by source made
    each visit to a state scan all of its arcs, and a back-off grammar's
    out-degree is not uniform: mini-librispeech's `G` has **200,002**
    arcs on the unigram state, one per word, and *every* back-off path
    ends there -- so the search rescanned two hundred thousand arcs for
    the one or two it could use, on every back-off, of every position, of
    every hypothesis. Measured in CI: 19,677 hypotheses took **38
    minutes** to price that way, which was the whole remaining cost of a
    rescoring run.
    What the search needs from a state is only ever two things: the arc
    labelled the next word, and the back-off arc. So the arcs of each
    state are sorted by input label once and found by bisection, which
    is some 18 comparisons against 200,002 iterations.
    Note this is the project's own rule about bounds arriving for the
    fourth time, and the first in which the bound is unambiguously worth
    it: `closure_beam` is a scalar comparison against an array the
    search would touch anyway and wins 2.36x, the decoder's emitting
    prefix added a 155MiB random-access array and won nothing, and
    bounding the non-emitting `searchsorted` per state was measured
    *slower* than the global one. A bisection over a list the search
    already holds allocates nothing and skips work proportional to the
    vocabulary.

    The search itself is `total_weight`'s, which is also the oracle the
    FST construction is checked against -- so this is an index in front
    of a tested function rather than a second implementation of it.

    Arguments
    ---------
    arcs: Sequence[Arc]
        The arcs, as `build_arcs` returns them.
    finals: Dict[int, float]
        The final weights.
    symbols: Dict[str, int]
        The word symbol table.
    start: int
        `<s>`'s state. Not inferred, for the reason `total_weight`
        gives: the lowest numbered state is the *unigram* state, and
        starting there scores every sentence as though it had no
        beginning -- which a unigram model cannot tell apart, so it
        would agree on yesno and be wrong everywhere else.
    disambig: str
        The symbol labelling back-off arcs, which consume no word.
    """

    def __init__(
        self,
        arcs: Sequence[Arc],
        finals: Dict[int, float],
        symbols: Dict[str, int],
        start: int = 0,
        disambig: str = DISAMBIG,
    ) -> None:
        grouped: Dict[int, List[Arc]] = {}
        for arc in arcs:
            grouped.setdefault(arc[0], []).append(arc)
        #: Each state's arcs sorted by input label, beside the labels on
        #: their own so the bisection compares integers in C rather than
        #: calling a key function per probe.
        self.by_source: Dict[int, Tuple[List[int], List[Arc]]] = {}
        for source, outgoing in grouped.items():
            outgoing.sort(key=lambda arc: arc[2])
            self.by_source[source] = ([arc[2] for arc in outgoing], outgoing)
        self.finals = finals
        self.symbols = symbols
        self.start = start
        self.disambig_id = symbols[disambig]

    def weight(self, sentence: Iterable[str]) -> Optional[float]:
        """
        The least weight the FST gives one word sequence.

        Returns
        -------
        Optional[float]
            The cheapest total, or None if the sentence has no accepting
            path -- which includes a word the table does not have.
        """
        try:
            words = [self.symbols[word] for word in sentence]
        except KeyError:
            return None
        return _search(
            self.by_source,
            self.finals,
            words,
            self.start,
            self.disambig_id,
        )


def _search(
    by_source: Dict[int, Tuple[List[int], List[Arc]]],
    finals: Dict[int, float],
    words: Sequence[int],
    start: int,
    disambig_id: int,
) -> Optional[float]:
    """
    Dijkstra over (state, words consumed), shared by both entry points.

    Back-off arcs consume nothing, so the search has to allow them
    without advancing the position -- which is why this is a search
    rather than a walk, and why a back-off FST can give a sentence a
    total cheaper than the back-off rule's.

    Each state's arcs arrive sorted by input label, so the two kinds the
    search can use are found by bisection rather than by a scan -- see
    `SentenceProbe`. **Both are expanded as a run and not as a single
    arc**, because nothing forbids two arcs sharing a source and a
    label: taking the cheaper of them alone would be wrong wherever the
    dearer one leads somewhere the cheaper cannot.
    """
    length = len(words)
    best: Dict[Tuple[int, int], float] = {}
    queue: List[Tuple[float, int, int]] = [(0.0, start, 0)]
    answer: Optional[float] = None

    while queue:
        cost, state, position = heapq.heappop(queue)
        key = (state, position)
        if key in best and best[key] <= cost:
            continue
        best[key] = cost

        if position == length and state in finals:
            total = cost + finals[state]
            answer = total if answer is None else min(answer, total)

        labels, outgoing = by_source.get(state, _NO_ARCS)
        count = len(labels)

        # The back-off arcs, which consume no word.
        index = bisect.bisect_left(labels, disambig_id)
        while index < count and labels[index] == disambig_id:
            weight = outgoing[index][4]
            heapq.heappush(queue, (cost + weight, outgoing[index][1], position))
            index += 1

        # The arcs labelled the next word. Skipped when that word *is* the
        # disambiguation symbol, so a table where the two collide keeps the
        # back-off reading it had when this was a scan with an `elif`.
        if position < length and words[position] != disambig_id:
            label = words[position]
            index = bisect.bisect_left(labels, label)
            while index < count and labels[index] == label:
                weight = outgoing[index][4]
                heapq.heappush(queue, (cost + weight, outgoing[index][1], position + 1))
                index += 1

    return answer


def total_weight(
    arcs: Sequence[Arc],
    finals: Dict[int, float],
    symbols: Dict[str, int],
    sentence: Iterable[str],
    start: int = 0,
    disambig: str = DISAMBIG,
) -> Optional[float]:
    """
    The least weight the FST gives a word sequence.

    A shortest-path search rather than a single walk, because a back-off FST
    has several paths for one sentence -- taking a back-off arc or not -- and
    the semiring's answer is the cheapest. That is the whole reason the
    construction needs checking: an arc weighted wrong makes some *other*
    path the cheapest, and the total silently changes.

    Arguments
    ---------
    arcs: Sequence[Arc]
        The arcs, as `build_arcs` returns them.
    finals: Dict[int, float]
        The final weights.
    symbols: Dict[str, int]
        The word symbol table.
    sentence: Iterable[str]
        The words, without boundaries.
    start: int
        The state to start from, which must be `<s>`'s state for the total
        to mean the same as the back-off rule's. Not inferred: the lowest
        numbered state is the *unigram* state, and starting there silently
        scores every sentence as though it had no beginning -- which a
        unigram model cannot tell apart, so it would agree on yesno and be
        wrong everywhere else.
    disambig: str
        The symbol labelling back-off arcs, which consume no word.

    Returns
    -------
    Optional[float]
        The cheapest total, or None if the sentence has no accepting path.
    """
    # One question, so the grouping is paid here; `SentenceProbe` is the
    # form to use for many, and both run the same search.
    return SentenceProbe(arcs, finals, symbols, start, disambig).weight(sentence)
