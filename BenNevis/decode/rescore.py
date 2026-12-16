"""
Rescoring a short list of hypotheses against a larger language model.

**The arithmetic that makes this worth building.** Kaldi's own chain
figures on mini-librispeech go **10.64% with `tgsmall` to 7.17% with
`tglarge`** -- a third of its errors, from the grammar alone and with the
acoustic model untouched. Our decode is composed against `tgmed`, because
the unpruned 3-gram is 2.2GB of ARPA text and exceeds a 16GiB runner for
`fstdeterminizestar` and for `compose_lg` alike. That wall is about
*composing* the model into a graph, and rescoring does not have to:

    rescored = decoded_cost - G_small(words) + lm_scale * LM_large(words)

Every term is a number per hypothesis, so the large model is **read**
rather than built -- and read sparsely at that, since a fixed set of
hypotheses can only consult a few n-grams per word. See
`BenNevis.lm.arpa.needed_ngrams`.

## Why the subtraction uses the FST and not the back-off rule

`decoded_cost` carries the small model's contribution as the decoding
graph charged it, and **that is not the back-off rule's answer.** This
project measured the difference: on mini-librispeech's own 3-gram,
Kaldi's `G.fst` scores *OR APPEARED MONGS* at 37.7573 where the rule
gives 39.8078, because an FST may back off early when doing so is
cheaper than the correct higher-order arc plus the price of leaving the
state it leads to. Our own construction reproduces the 37.7573.

So subtracting `rule_small(words)` would leave each hypothesis carrying
its own early-back-off saving, which varies between hypotheses and would
perturb the ranking by about the size of the thing being measured -- 2
nats on the sentence above. `G_small` here is therefore the **least
weight of that word sequence in the small `G` itself**, found with
`LabelProbe`, and what comes out is exactly

    acoustic + lexicon + lm_scale * LM_large(words)

**And rescoring with the same model is therefore not the identity**,
which is worth stating because it looks like a defect and is the
arithmetic being correct. With one model on both sides the result is
`cost + (rule(words) - G(words))`, and that difference is each
hypothesis's own early-back-off saving: zero for most sequences and 0.46
nats for one in this module's own test fixture. The quantity that comes
out is well defined -- the acoustic and lexicon cost of the path plus the
new model's back-off-rule score of the words -- and the quantity that
would be *mixed* is what (b) below gives.

For the record, the alternative and why it was not taken. Subtracting
`rule_small` instead would make the same-model case an exact identity,
and would leave every rescored hypothesis carrying `-delta(words)`: a
bonus equal to how much the small model's FST encoding happened to let
that sentence back off early. A gate that looks tidier, over a score
with an artefact of the *old* grammar in it.

**One approximation remains and it is in the conservative direction.** A
decode that actually composed the large model would charge
`G_large(words)`, which is never dearer than the rule and is sometimes
cheaper; this charges the rule. So no hypothesis is credited with a path
cheaper than its back-off score, and a measured gain here is a floor on
what composing the model would give rather than a flattering estimate of
it.

## What it is not

Not lattice rescoring. Kaldi's `lattice-lmrescore` composes the whole
lattice with the new model, which considers every path the lattice holds;
this considers the `nbest` cheapest **distinct word sequences**, which is
what `Lattice.nbest` enumerates. The difference is real and is a cost
question: a word sequence outside the list cannot be chosen however well
the large model likes it.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ArpaScorer",
    "LanguageModelScorer",
    "NbestRescorer",
    "graph_weights",
]

#: What `BenNevis.lm.fst` puts on a back-off arc, and so the label that
#: consumes no word when `G` is probed. Not 0: `<eps>` is the *output*
#: side of those arcs, and a probe told to skip label 0 would walk the
#: word arcs' outputs instead and measure nothing.
DISAMBIG = "#0"


def graph_weights(
    arpa: Path,
    lang_dir: Path,
    sequences: Sequence[Tuple[str, ...]],
) -> Dict[Tuple[str, ...], Optional[float]]:
    """
    Each word sequence's least weight in the grammar FST.

    This is the quantity the decoding graph charged for the language
    model, as opposed to what the back-off rule would charge -- see the
    module docstring. For a fixed word sequence the lexicon's cost does
    not depend on which `G` path is taken, so the path the decoder chose
    carries the *cheapest* `G` weight for those words, which is what this
    returns.

    Arguments
    ---------
    arpa: Path
        The ARPA the decoding graph was built from.
    lang_dir: Path
        The language directory, for `words.txt`.
    sequences: Sequence[Tuple[str, ...]]
        The word sequences, as words rather than ids.

    Returns
    -------
    Dict[Tuple[str, ...], Optional[float]]
        The weight per sequence, None where `G` accepts no path for it --
        which should not happen for a hypothesis the graph itself
        produced, so a None is reported rather than treated as zero.
    """
    from BenNevis.decode.pipeline import read_symbol_table
    from BenNevis.lm import read_arpa
    from BenNevis.lm.fst import SentenceProbe, build_arcs, start_state

    words = read_symbol_table(Path(lang_dir) / "words.txt")
    if DISAMBIG not in words:
        raise ValueError(
            f"{lang_dir}/words.txt has no {DISAMBIG!r}, so the grammar's "
            f"back-off arcs cannot be told from its word arcs"
        )
    logging.info("reading %s to price the hypotheses", arpa)
    # **The arc table rather than a compiled FST, which is the same
    # grammar and far cheaper to ask.** `build_arcs` is what
    # `build_fst_text` writes and so what the decoding graph was built
    # from, and `SentenceProbe` runs `total_weight`'s own search over it
    # -- the search that is the oracle for the construction. The first
    # version compiled the text into a k2 `Fsa` and used `LabelProbe`,
    # which is the probe meant for a 43-million-arc token graph: it
    # packs three arrays over the whole graph and then searches it, and
    # CLAUDE.md records it at 0.26s a sequence on `LG`. Twenty thousand
    # hypotheses at that rate is an hour and a half, in the parent,
    # after the decode -- so the measurement this module exists for
    # could not be taken at all.
    #
    # **The two halves are timed apart because they scale with different
    # things, and one run's log could not tell them apart.** The read and
    # the arc build are proportional to the *model*, the pricing to the
    # number of hypotheses, and the first measurement of this lane
    # reported 38 minutes for the two together -- which left no way to
    # say whether the fix for the pricing had worked. CLAUDE.md's own
    # rule, a ratio is not attributable until something is held still,
    # applied to a log line.
    started = time.monotonic()
    arcs, finals, state_of = build_arcs(read_arpa(Path(arpa)), words)
    probe = SentenceProbe(arcs, finals, words, start_state(state_of))
    logging.info(
        "indexed %d arcs over %d states of %s in %.1fs",
        len(arcs),
        len(state_of),
        arpa,
        time.monotonic() - started,
    )
    started = time.monotonic()
    answers: Dict[Tuple[str, ...], Optional[float]] = {}
    for sequence in sequences:
        if sequence in answers:
            continue
        # A word outside the table comes back None rather than raising:
        # it cannot be priced, and cannot have come from this graph
        # either, so it is reported instead of scored as though the
        # grammar allowed it.
        answers[sequence] = probe.weight(sequence)
    logging.info(
        "priced %d distinct word sequences against %s in %.1fs",
        len(answers),
        arpa,
        time.monotonic() - started,
    )
    return answers


class LanguageModelScorer:
    """
    What a rescorer needs of a language model, and nothing more.

    **This exists so that the n-best lane is not an ARPA lane.** Rescoring
    against a larger n-gram was the first thing it did, and the author's
    standing requirement is RNNLM rescoring -- a neural model prices a
    word sequence exactly as an n-gram does and shares none of its
    machinery, so the thing to abstract is the pricing and not the model.
    `BenNevis/decode/viterbi.py`'s whole shape was decided by keeping
    that requirement reachable; this is the point where it arrives.

    Two methods, and the split between them is the load-bearing part.
    `prepare` is given **every** sequence the shard will ask about,
    before any of them is priced, because the cheap way to use a 2.2GB
    model is to read only the n-grams those sequences need -- 89,036 of
    them in 82 seconds, against a composition that exceeds a 16GiB
    runner. A neural model will use it differently, to batch what would
    otherwise be twenty thousand forward passes of one sentence each.
    Either way the work belongs **in the shard**: a scorer is built in
    the parent, inherited across a fork as a path and a scale, and
    prepares itself once it knows what it is being asked.

    `weight` returns a cost in nats, positive, as every weight in this
    project is -- and **raises `KeyError` for a sequence it cannot
    price**, which is a vocabulary disagreement rather than a rare event
    and is counted and reported rather than scored as zero.
    """

    def describe(self) -> str:
        """What to call this model in a log line."""
        raise NotImplementedError

    def prepare(self, sequences: Sequence[Tuple[str, ...]]) -> None:
        """
        Load whatever pricing these sequences will need.

        Arguments
        ---------
        sequences: Sequence[Tuple[str, ...]]
            Every word sequence that will be priced, deduplicated by the
            caller.
        """
        raise NotImplementedError

    def weight(self, words: Sequence[str]) -> float:
        """
        One sequence's cost in nats.

        Raises
        ------
        KeyError
            If the model cannot price it at all.
        """
        raise NotImplementedError


@dataclass
class ArpaScorer(LanguageModelScorer):
    """
    An ARPA n-gram, read sparsely for the sequences it is asked about.

    This is `NbestRescorer`'s original body, lifted behind the interface
    unchanged -- the same header read, the same `needed_ngrams`, the same
    `read_arpa_subset`, so the exact-value tests that pinned the
    rescored figures still pin them. The refactor is meant to add a lane,
    not to move a number.

    Attributes
    ----------
    path: Path
        The model, which is read rather than composed: the unpruned
        3-gram exceeds a 16GiB runner for Kaldi's `fstdeterminizestar`
        and for our graph build alike.
    """

    path: Path
    _model: Optional[object] = field(default=None, repr=False)

    def describe(self) -> str:
        return str(self.path)

    def prepare(self, sequences: Sequence[Tuple[str, ...]]) -> None:
        from BenNevis.lm import needed_ngrams, read_arpa_header, read_arpa_subset

        order = max(read_arpa_header(Path(self.path)))
        wanted = needed_ngrams(sequences, order)
        logging.info(
            "reading %s for %d of its n-grams, asked by %d hypotheses",
            self.path,
            len(wanted),
            len(sequences),
        )
        self._model = read_arpa_subset(Path(self.path), wanted)

    def weight(self, words: Sequence[str]) -> float:
        if self._model is None:
            raise RuntimeError(
                "ArpaScorer.weight was called before prepare; the sparse "
                "read needs to know which n-grams to keep"
            )
        return self._model.weight(words)


@dataclass
class NbestRescorer:
    """
    Pick the hypothesis a larger language model prefers.

    Built in the parent and called in whichever process decoded, which is
    why the heavy work is in `__call__` rather than in `__init__`: a
    forked shard inherits a few paths and a scale, and reads the large
    model itself with only its own hypotheses to look up. Eight shards
    therefore hold eight sparse slices rather than eight copies of a
    2.2GB model, and the parent holds none.

    Attributes
    ----------
    scorer: LanguageModelScorer
        The model the hypotheses are re-ranked by. An `ArpaScorer` reads
        an n-gram sparsely; a neural scorer prices the same sequences and
        shares none of that machinery, which is why this is an interface
        rather than a path.
    old_arpa: Path
        The model the decoding graph was built from, whose contribution
        is subtracted.
    lang_dir: Path
        The language directory, for `words.txt`.
    lm_scale: float
        What the new model's weight is multiplied by. Kaldi tunes the
        equivalent (`lmwt`) on a development set; 1.0 keeps the operating
        point the decode was run at, and this corpus has no held-out set
        to tune on -- `dev_clean_2` is the thing being measured.
    counters: Dict[str, int]
        What happened, for the log: how many utterances were rescored,
        how many changed their words, and how many could not be priced.
    """

    scorer: LanguageModelScorer
    old_arpa: Path
    lang_dir: Path
    lm_scale: float = 1.0
    counters: Dict[str, int] = field(default_factory=dict)

    def __call__(
        self, alternatives: Sequence[Tuple[str, List[Tuple[float, List[str]]]]]
    ) -> List[Tuple[str, List[str]]]:
        """
        Re-rank each utterance's n-best list.

        Arguments
        ---------
        alternatives: Sequence[Tuple[str, List[Tuple[float, List[str]]]]]
            Per utterance, its id and its `(cost, words)` list, cheapest
            first, as `Lattice.nbest` gives it.

        Returns
        -------
        List[Tuple[str, List[str]]]
            One hypothesis per utterance, in the order given.
        """
        sequences = [tuple(words) for _, nbest in alternatives for _, words in nbest]
        self.counters = dict(
            utterances=len(alternatives),
            hypotheses=len(sequences),
            rescored=0,
            changed=0,
            unpriced=0,
            unscorable=0,
        )
        if not sequences:
            # Nothing to choose between, but the caller still wants one
            # hypothesis per utterance: an empty list here would drop
            # every utterance of a shard whose decode found nothing.
            return [
                (uttid, nbest[0][1] if nbest else []) for uttid, nbest in alternatives
            ]
        old = graph_weights(self.old_arpa, self.lang_dir, sequences)
        # **Deduplicated before the scorer sees them.** An n-best list
        # holds one sentence many times across utterances -- 20,285
        # hypotheses came to 20,284 distinct sequences on the last run,
        # and on a corpus with more repetition the gap is larger -- and a
        # neural scorer that batched the duplicates would pay for them.
        self.scorer.prepare(sorted(set(sequences)))

        chosen: List[Tuple[str, List[str]]] = []
        for uttid, nbest in alternatives:
            if not nbest:
                chosen.append((uttid, []))
                continue
            best = self._best(nbest, old)
            if best is None:
                # **The whole utterance keeps its decoded hypothesis, not
                # just the hypothesis that could not be priced.** Leaving
                # one alternative unrescored while its rivals are
                # rescored would compare two different quantities and
                # pick the smaller, which is a ranking with no meaning.
                chosen.append((uttid, nbest[0][1]))
                continue
            self.counters["rescored"] += 1
            if best != nbest[0][1]:
                self.counters["changed"] += 1
            chosen.append((uttid, best))
        logging.info(
            "rescored %d of %d utterances against %s at lm_scale %g: "
            "%d changed their words, %d could not be priced by the old "
            "grammar, %d held a word the new model does not have",
            self.counters["rescored"],
            self.counters["utterances"],
            self.scorer.describe(),
            self.lm_scale,
            self.counters["changed"],
            self.counters["unpriced"],
            self.counters["unscorable"],
        )
        return chosen

    def _best(
        self,
        nbest: List[Tuple[float, List[str]]],
        old: Dict[Tuple[str, ...], Optional[float]],
    ) -> Optional[List[str]]:
        """
        The cheapest hypothesis under the new model, or None.

        None means this utterance cannot be rescored at all -- some
        hypothesis of it has no price under the old grammar or holds a
        word the new model has never seen -- and the caller then keeps
        what the decode chose.
        """
        scored = []
        for cost, words in nbest:
            key = tuple(words)
            was = old.get(key)
            if was is None:
                self.counters["unpriced"] += 1
                return None
            try:
                now = self.scorer.weight(words)
            except KeyError:
                # `ArpaModel.logprob` raises for a word that is not even
                # a unigram, which is a lexicon and a model disagreeing
                # about the vocabulary rather than a rare event; a neural
                # scorer raises the same way for a word outside its
                # vocabulary. Loud in the summary, and the utterance is
                # left alone.
                self.counters["unscorable"] += 1
                return None
            scored.append((cost - was + self.lm_scale * now, words))
        return min(scored, key=lambda pair: pair[0])[1]
