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
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

__all__ = [
    "ArpaScorer",
    "CachedScorer",
    "InterpolatedScorer",
    "LanguageModelScorer",
    "NbestRescorer",
    "WordInterpolatedScorer",
    "graph_weights",
    "interpolation_sweep",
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

    def word_costs(self, words: Sequence[str]) -> List[float]:
        """
        The same cost, one term per predicted symbol.

        **`weight` must be this summed**, and that is a requirement on
        the implementation rather than a remark: `WordInterpolatedScorer`
        mixes two models position by position and every reading in
        CLAUDE.md was taken against `weight`, so a decomposition that
        does not add up would price a sentence differently from the
        lane it is being compared with and nothing else would notice.
        Both implementations here get it by construction -- `ArpaModel`
        already accumulates one term per position and `sequence_logprobs`
        is `token_logprobs` summed -- and `tests/decode/` asserts it.

        Returns
        -------
        List[float]
            `len(words) + 1` costs in nats: one per word given the words
            before it, and a last for the end of the sentence. The end
            is its own term rather than folded into the final word
            because two models are lined up position for position and
            both predict an end of their own.

        Raises
        ------
        KeyError
            If the model cannot price the sequence at all.
        NotImplementedError
            If this model has no per-word decomposition, which is not a
            defect -- a scorer may be usable for sentence-level
            rescoring and not for per-word interpolation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no per-word decomposition, so it "
            f"cannot be interpolated per word"
        )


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

    def word_costs(self, words: Sequence[str]) -> List[float]:
        if self._model is None:
            raise RuntimeError(
                "ArpaScorer.word_costs was called before prepare; the sparse "
                "read needs to know which n-grams to keep"
            )
        return self._model.word_weights(words)


@dataclass
class CachedScorer(LanguageModelScorer):
    """
    One model's costs, computed once and reused.

    **This exists so that a weight sweep is one measurement rather than
    several.** A mixture's weight does not change what either model
    thinks of a hypothesis, so sweeping `lambda` over the same n-best
    list re-reads a 2.2GB ARPA and re-runs a batched forward pass for
    answers it already had -- and the forward pass is the expensive half
    of a rescoring run on a GPU-less runner. With both models wrapped in
    this, `interpolation_sweep` pays for the pricing once and the mixing
    per weight, and the mixing is a log-sum-exp over two floats.

    **A repeated `prepare` is a no-op rather than a second read**, which
    is the whole mechanism: `ArpaScorer.prepare` keeps a sparse slice of
    the model keyed to the sequences it was given, so calling it again
    with the same ones would read the file again and arrive at the same
    numbers. Only sequences this has not already answered are passed on.

    **It prices eagerly, in `prepare`, and that is a change of when
    rather than of how much.** `NbestRescorer._best` stops at the first
    hypothesis it cannot price, so a lazy cache would leave some
    sequences unpriced on the first weight and price them on a later
    one -- which is the same arithmetic and a log that reads as though
    the models had changed between weights. A neural scorer's `prepare`
    already runs the forward pass over every sequence it is given, so
    eager pricing is a dictionary fill rather than new work.

    Attributes
    ----------
    inner: LanguageModelScorer
        The model whose answers are cached. Its `describe` is this
        one's, because a log line naming a cache rather than a model
        would say nothing about what the figure was measured against.
    costs: Dict[Tuple[str, ...], float]
        What `inner` charged each sequence, in nats.
    unscorable: Set[Tuple[str, ...]]
        The sequences `inner` refused, kept so that the refusal is
        reproduced on every later weight rather than retried. An
        utterance declined at one weight and rescored at the next would
        make the sweep's weights incomparable, which is the one thing a
        sweep has to get right.
    """

    inner: LanguageModelScorer
    costs: Dict[Tuple[str, ...], float] = field(default_factory=dict)
    unscorable: Set[Tuple[str, ...]] = field(default_factory=set)
    #: The per-word decomposition, filled **lazily** where `costs` is
    #: filled eagerly. Two reasons: a scorer need not have one at all,
    #: so pricing it in `prepare` would turn an optional capability into
    #: a requirement and break the sentence-level lane for any model
    #: without it; and nothing asks for it unless a weight sweep is
    #: per-word, in which case the first weight fills the cache and the
    #: rest read it, which is the saving either way.
    word_cost_cache: Dict[Tuple[str, ...], List[float]] = field(default_factory=dict)

    def describe(self) -> str:
        return self.inner.describe()

    def prepare(self, sequences: Sequence[Tuple[str, ...]]) -> None:
        fresh = [
            sequence
            for sequence in sequences
            if sequence not in self.costs and sequence not in self.unscorable
        ]
        if not fresh:
            return
        self.inner.prepare(fresh)
        for sequence in fresh:
            try:
                self.costs[sequence] = self.inner.weight(sequence)
            except KeyError:
                self.unscorable.add(sequence)

    def weight(self, words: Sequence[str]) -> float:
        key = tuple(words)
        if key in self.unscorable:
            raise KeyError(f"{self.inner.describe()} cannot price {' '.join(key)!r}")
        if key not in self.costs:
            raise RuntimeError(
                f"CachedScorer.weight was asked for {' '.join(key)!r}, which "
                f"was not among the sequences it prepared; the cache answers "
                f"what it was given and does not read the model again"
            )
        return self.costs[key]

    def word_costs(self, words: Sequence[str]) -> List[float]:
        key = tuple(words)
        if key in self.unscorable:
            raise KeyError(f"{self.inner.describe()} cannot price {' '.join(key)!r}")
        if key not in self.word_cost_cache:
            if key not in self.costs:
                raise RuntimeError(
                    f"CachedScorer.word_costs was asked for "
                    f"{' '.join(key)!r}, which was not among the sequences "
                    f"it prepared; the cache answers what it was given and "
                    f"does not read the model again"
                )
            self.word_cost_cache[key] = list(self.inner.word_costs(words))
        return list(self.word_cost_cache[key])


@dataclass
class InterpolatedScorer(LanguageModelScorer):
    """
    Two models priced as one, interpolated in the probability domain.

    **This is the "third kind of scorer" the refusal next door names.**
    `--rescore-arpa` and `--rescore-lm` were alternatives because the
    n-best list is rescored once and two models would mean subtracting
    one grammar contribution and adding two -- which is not any model's
    score of anything. The way to have both is not to add them but to
    *be* one model whose probability is theirs mixed, which is what this
    is, and the measurement that made it worth building is the oracle:
    the 20-best list has 4.05 points of headroom against a reading that
    rescoring moved 0.09, so the list is nowhere near exhausted.
    The two also fail differently, which is the standing reason to
    interpolate at all -- an n-gram is sharp on the word pairs it has
    counted and blind past its order, and a neural model generalises and
    is vaguer locally.

    **Linear, not log-linear, and that is the decision in this class.**
    The mixture is

        P(w) = lambda * P_neural(w) + (1 - lambda) * P_ngram(w)

    so the cost is `-log` of that, computed as a log-sum-exp over the two
    scorers' own costs. The cheaper alternative is to average the costs,
    `lambda * c_a + (1 - lambda) * c_b`, which is a *geometric* mixture
    and **is not a probability distribution** -- it does not sum to one
    over sentences, so the quantity being added to the acoustic cost
    stops being a log probability and the `lm_scale` that multiplies it
    stops meaning what it means everywhere else in this file. Linear
    interpolation is also what "an interpolated language model" means in
    every recipe that reports one, so a figure from it is comparable with
    the literature's and a geometric one is not.
    One consequence worth stating because it reads as a defect: the
    mixture is **never dearer than the cheaper of the two by more than
    `-log` of its own weight**, since a sum is at least its largest term.
    So a hypothesis that either model likes stays cheap, which is the
    point -- a sentence has to be rejected by *both* to be rejected.

    **Computed by shifting on the smaller cost**, which is the standard
    stable form -- and the reason is weaker than the one first written
    here, which was wrong in both halves and is worth recording as such.
    It said that a twenty-word sentence underflows, citing the 106 nats
    this project has measured for one, and that the naive form then
    returns `inf` for every hypothesis equally. Measured: `exp(-106)` is
    **9.2e-47**, nowhere near float64's floor, and underflow begins at
    about **746 nats**, where the naive form raises `ValueError: math
    domain error` rather than returning anything. So it is not a live
    failure on this corpus, and if it ever became one it would be loud.
    The shift is kept because it costs one subtraction, keeps precision
    where the two costs are far apart, and makes the function correct for
    a corpus with longer sentences than this one -- which is a reason to
    write it and not a defect it repairs.

    Attributes
    ----------
    neural: LanguageModelScorer
        The model `weight` is `lambda`-weighted. Named for the pairing
        this was built for rather than restricted to it: any two scorers
        in nats interpolate.
    ngram: LanguageModelScorer
        The other one, weighted `1 - lambda`.
    weight_neural: float
        `lambda`, in [0, 1]. **Untuned, like `lm_scale`**: this corpus's
        only test set is the one every reading is taken on, so a swept
        weight is the thing the acoustic-scale sweep was refused for. 0.5
        is the uninformative choice rather than a measured one, and the
        two ends are exactly the single-model lanes -- which is what
        makes a sweep, if one is ever run, a superset of both readings
        rather than a third experiment.
    """

    neural: LanguageModelScorer
    ngram: LanguageModelScorer
    weight_neural: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight_neural <= 1.0:
            raise ValueError(
                f"the interpolation weight is a probability and must be in "
                f"[0, 1], not {self.weight_neural}"
            )

    def describe(self) -> str:
        return (
            f"{self.weight_neural:g} * [{self.neural.describe()}] + "
            f"{1.0 - self.weight_neural:g} * [{self.ngram.describe()}]"
        )

    def prepare(self, sequences: Sequence[Tuple[str, ...]]) -> None:
        """
        Prepare **both**, with the same sequences.

        The two do entirely different work here -- a sparse read of an
        ARPA against a batched forward pass -- and both of them need the
        whole list, so there is nothing to divide between them.
        """
        self.neural.prepare(sequences)
        self.ngram.prepare(sequences)

    def weight(self, words: Sequence[str]) -> float:
        """
        The mixture's cost in nats.

        Raises
        ------
        KeyError
            If **either** model cannot price the sequence. Not the
            cheaper of the two and not the one that can: a mixture is
            `lambda * P_a + (1 - lambda) * P_b` and a missing term is not
            zero probability, it is an unknown one -- falling back to the
            model that answered would price some hypotheses as a mixture
            and others as a single model, then compare the numbers and
            pick the smaller, which is a ranking with no meaning. That is
            `NbestRescorer._best`'s own reasoning one level down.
            At `lambda` 0 or 1 the mixture *is* a single model, so the
            other is not consulted and cannot refuse -- which is what
            makes the ends exactly the single-model lanes.
        """
        if self.weight_neural >= 1.0:
            return self.neural.weight(words)
        if self.weight_neural <= 0.0:
            return self.ngram.weight(words)
        costs = (self.neural.weight(words), self.ngram.weight(words))
        logs = (math.log(self.weight_neural), math.log1p(-self.weight_neural))
        # log(w_a * exp(-c_a) + w_b * exp(-c_b)), shifted on the smaller
        # cost so the larger term is exp(0) and the other is in [0, 1].
        shift = min(costs)
        total = sum(
            math.exp(log_weight - (cost - shift))
            for log_weight, cost in zip(logs, costs)
        )
        return shift - math.log(total)


@dataclass
class WordInterpolatedScorer(LanguageModelScorer):
    """
    Two models mixed **per word**, which is what an interpolated
    language model means.

    **This exists because the sentence-level form was measured and is a
    degenerate rule.** `InterpolatedScorer` mixes the two *sentence*
    probabilities, and a sweep of seven weights over one n-best list
    came out monotone with no interior optimum -- every mixture worse
    than the neural model alone. The arithmetic says why: a log-sum-exp
    of two terms far apart is the smaller of them, so that ranking is
    effectively `min(c_n - log lambda, c_g - log(1 - lambda))` and the
    mixture *selects* a model per hypothesis rather than blending two
    opinions. Selecting whichever model likes a hypothesis best rewards
    whatever either model is most wrong about, which is the wrong
    objective for re-ranking candidates that are all already plausible.

    **Mixing per word blends instead, and that is a different quantity
    rather than a tuning of the same one.** The literature's
    interpolated LM is

        P(w_i | h) = lambda * P_n(w_i | h) + (1 - lambda) * P_g(w_i | h)

    with the sentence probability the **product** of the mixed per-word
    probabilities. So each model contributes where it is confident, the
    blend accumulates over positions, and one model being globally
    sharper no longer decides the whole sentence: it decides the
    positions where it is sharper. The degeneracy above is precisely
    what the product prevents, because a model has to win *every*
    position to win the sentence outright.

    **It is exact on both sides, which is the thing that had to be
    checked before this was worth building.** The n-gram gives a
    per-word conditional directly -- `ArpaModel.score` already
    accumulates one term per position, so `word_weights` is its
    summand. The neural model is **subword**, which looks like an
    obstacle and is not: `BpeTokeniser.encode` concatenates
    `encode_word` over the words, so a word's pieces are a contiguous
    block and the product of their conditional probabilities *is* that
    word's probability given the words before it. Nothing is
    apportioned, smoothed or redistributed.

    **The end of the sentence is its own position.** Both models predict
    an end -- the n-gram scores `</s>` and the neural model `</s>` after
    the last piece -- so both decompositions are `len(words) + 1` terms
    and the last pair is mixed like any other. Folding it into the final
    word would mix a word against a word-and-an-end.

    **The ends are still exactly the single-model lanes**, and now that
    is an identity rather than a special case: at 1 the mixture is the
    neural model's own per-word costs summed, which is its sentence
    cost by construction, and at 0 the n-gram's. So a per-word sweep is
    a superset of the two single-model readings for the same reason the
    sentence-level one was.

    **And it is measured now: it beats both models, where the
    sentence-level form beat neither.** Seven weights over one n-best
    list, the same checkpoint and the same lattices as the sentence-level
    sweep -- **28.01% at lambda 0.9** against 28.28% for the neural model
    alone and 28.77% for the n-gram alone, and better than the
    sentence-level mixture at every interior weight by 0.31 to 0.57
    points. The curve dips in the middle and rises at both ends where
    the sentence-level one is monotone, which is the blend showing up as
    a shape rather than as a number.
    The paragraph here used to read "what is not claimed is that this is
    better ... whether mixing these two models helps at all on this
    corpus is a measurement". It was the right caution to write and the
    measurement has been taken.
    **The ends are what makes that attribution clean**: at 0 and 1 both
    sweeps must agree, and they do to all four error counts, so the two
    differ in the mixing rule and in nothing else -- no runner, no
    commit and no checkpoint is being held still by argument, because
    none of them moved.
    Two things the figure is not. **The optimum is flat**: 28.01, 28.05,
    28.09 and 28.10 span nine word errors across lambda 0.5 to 0.95, so
    the defensible claim is that anything in [0.5, 0.95] gives about
    28.0 to 28.1% rather than that the weight is 0.9. And it is **tuned
    on the only test set this corpus has**, which is the standing caveat
    for `lm_scale`.

    Attributes
    ----------
    neural: LanguageModelScorer
        The model weighted `lambda`. Must implement `word_costs`.
    ngram: LanguageModelScorer
        The other one, weighted `1 - lambda`. Likewise.
    weight_neural: float
        `lambda`, in [0, 1]. Untuned, like `lm_scale` and for the same
        reason: this corpus's only test set is the one every reading is
        taken on.
    """

    neural: LanguageModelScorer
    ngram: LanguageModelScorer
    weight_neural: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight_neural <= 1.0:
            raise ValueError(
                f"the interpolation weight is a probability and must be in "
                f"[0, 1], not {self.weight_neural}"
            )

    def describe(self) -> str:
        return (
            f"{self.weight_neural:g} * [{self.neural.describe()}] + "
            f"{1.0 - self.weight_neural:g} * [{self.ngram.describe()}], "
            f"mixed per word"
        )

    def prepare(self, sequences: Sequence[Tuple[str, ...]]) -> None:
        self.neural.prepare(sequences)
        self.ngram.prepare(sequences)

    def word_costs(self, words: Sequence[str]) -> List[float]:
        """
        The mixed cost at each position.

        Raises
        ------
        KeyError
            If **either** model cannot price the sequence, for
            `InterpolatedScorer`'s reason: a missing term is an unknown
            probability rather than a zero one, and falling back to the
            model that answered would price some hypotheses as a mixture
            and others as a single model, then compare the numbers.
        ValueError
            If the two decompositions have different lengths, which
            would mean they disagree about how many symbols the sentence
            has. Loud, because mixing them position by position after
            that would pair a word with the wrong word -- quietly, and
            with a plausible figure out the other end.
        """
        if self.weight_neural >= 1.0:
            return list(self.neural.word_costs(words))
        if self.weight_neural <= 0.0:
            return list(self.ngram.word_costs(words))
        neural = self.neural.word_costs(words)
        ngram = self.ngram.word_costs(words)
        if len(neural) != len(ngram):
            raise ValueError(
                f"the two models decompose {' '.join(words)!r} into "
                f"{len(neural)} and {len(ngram)} terms, so they cannot be "
                f"mixed position by position"
            )
        logs = (math.log(self.weight_neural), math.log1p(-self.weight_neural))
        mixed = []
        for costs in zip(neural, ngram):
            # Shifted on the smaller cost, as the sentence-level form
            # is: the larger term becomes exp(0) and the other is in
            # [0, 1]. It matters more here, since a *position* can be
            # arbitrarily expensive under one model and cheap under the
            # other -- a word the n-gram has never seen is the usual
            # case -- and the gap at one position is not bounded by the
            # sentence's own cost.
            shift = min(costs)
            total = sum(
                math.exp(log_weight - (cost - shift))
                for log_weight, cost in zip(logs, costs)
            )
            mixed.append(shift - math.log(total))
        return mixed

    def weight(self, words: Sequence[str]) -> float:
        """
        The mixture's sentence cost: the mixed positions, summed.

        A **product** of mixed per-word probabilities, which is the
        whole difference from `InterpolatedScorer`'s mixture of two
        sentence probabilities.
        """
        return sum(self.word_costs(words))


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
    graph_costs: Optional[Dict[Tuple[str, ...], Optional[float]]]
        The old grammar's weights, if a caller has them already. None
        means read them, which is what a single rescoring run does. A
        weight sweep prices the same hypotheses against the same `G` at
        every weight, and that read is proportional to the *model* --
        249,532 states for mini-librispeech's 3-gram -- so passing them
        in is the difference between reading it once and once a weight.
        Every sequence must be present: a dictionary missing one would
        make `_best` read it as unpriced and decline the whole
        utterance, which is a quieter version of the failed-lookup bug
        the oracle lane already paid for.
    """

    scorer: LanguageModelScorer
    old_arpa: Path
    lang_dir: Path
    lm_scale: float = 1.0
    counters: Dict[str, int] = field(default_factory=dict)
    graph_costs: Optional[Dict[Tuple[str, ...], Optional[float]]] = None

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
        if self.graph_costs is None:
            old = graph_weights(self.old_arpa, self.lang_dir, sequences)
        else:
            old = self.graph_costs
            absent = {sequence for sequence in sequences if sequence not in old}
            if absent:
                raise KeyError(
                    f"graph_costs was given but is missing {len(absent)} of "
                    f"{len(set(sequences))} word sequences, the first being "
                    f"{' '.join(sorted(absent)[0])!r}; a missing entry reads "
                    f"as unpriced and would silently decline the utterance"
                )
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


def interpolation_sweep(
    weights: Sequence[float],
    neural: LanguageModelScorer,
    ngram: LanguageModelScorer,
    old_arpa: Path,
    lang_dir: Path,
    alternatives: Sequence[Tuple[str, List[Tuple[float, List[str]]]]],
    lm_scale: float = 1.0,
    per_word: bool = False,
) -> List[Tuple[float, List[Tuple[str, List[str]]], Dict[str, int]]]:
    """
    Re-rank one n-best list at several interpolation weights.

    **A sweep is one measurement rather than several, and that is the
    reason this function exists rather than a loop over dispatches.**
    Nothing a weight changes is anything either model computes: the
    neural forward pass, the sparse ARPA read and the old grammar's
    weights all depend on the hypotheses alone, so a sweep over *k*
    weights done naively pays for them *k* times -- and on this corpus
    that is *k* forward passes over some twenty thousand sequences on a
    runner with no GPU. Both models are therefore wrapped in
    `CachedScorer` and the grammar is priced once, leaving a log-sum-exp
    over two floats per hypothesis per weight.

    **It also keeps a sweep comparable, which a loop over dispatches
    cannot.** CLAUDE.md records that the decode of a fixed checkpoint
    was not reproducible across runs until the dropout defect was fixed,
    and that a ratio is not attributable until something is held still;
    here every weight reads the *same* lattices, the same hypotheses and
    the same two models, so a difference between two weights is the
    weight. Separate runs would hold none of that still by construction.

    **The ends are the single-model lanes exactly.** At 0 and 1
    `InterpolatedScorer` does not consult the other model, so a sweep
    including them reproduces the two readings already on record -- 0
    the n-gram's and 1 the neural model's -- which makes it
    self-checking: a sweep whose ends disagree with those readings is
    measuring something other than the weight.

    Arguments
    ---------
    weights: Sequence[float]
        The weights on the neural model, in the order they are to be
        reported. Each must be in [0, 1]; a repeat is refused, since two
        identical weights would decode twice and write one file.
    neural: LanguageModelScorer
        The model weighted `lambda`.
    ngram: LanguageModelScorer
        The model weighted `1 - lambda`.
    old_arpa: Path
        The model the decoding graph was built from, priced once.
    lang_dir: Path
        The language directory, for `words.txt`.
    alternatives: Sequence[Tuple[str, List[Tuple[float, List[str]]]]]
        Per utterance, its id and its `(cost, words)` list.
    lm_scale: float
        What the mixture's weight is multiplied by, as elsewhere.
    per_word: bool
        Mix per word rather than per sentence -- `WordInterpolatedScorer`
        rather than `InterpolatedScorer`. **Two different quantities
        rather than two settings of one**, which is why it is a flag
        here and a separate class there: the sentence-level form was
        swept and is a degenerate selection rule, and the per-word form
        is what the literature's interpolated LM means. False is the
        sentence-level one, because every reading in CLAUDE.md was taken
        with it and a default that silently changed the quantity would
        re-interpret them.

    Returns
    -------
    List[Tuple[float, List[Tuple[str, List[str]]], Dict[str, int]]]
        Per weight, in the order given: the weight, one hypothesis per
        utterance in the order the alternatives were given, and the
        counters that weight's run recorded.
    """
    if not weights:
        raise ValueError("interpolation_sweep needs at least one weight")
    if len(set(weights)) != len(weights):
        raise ValueError(
            f"interpolation_sweep was given a repeated weight in {list(weights)}: "
            f"two identical weights decode twice and write one file"
        )
    cached_neural = CachedScorer(inner=neural)
    cached_ngram = CachedScorer(inner=ngram)
    sequences = sorted(
        {tuple(words) for _, nbest in alternatives for _, words in nbest}
    )
    # Priced before the loop and handed to every weight, which is the
    # read this function exists to do once. Empty only when the decode
    # found nothing, and `NbestRescorer` handles that itself.
    graph_costs = graph_weights(old_arpa, lang_dir, sequences) if sequences else {}
    mixture = WordInterpolatedScorer if per_word else InterpolatedScorer
    swept = []
    for weight in weights:
        rescorer = NbestRescorer(
            scorer=mixture(
                neural=cached_neural, ngram=cached_ngram, weight_neural=weight
            ),
            old_arpa=old_arpa,
            lang_dir=lang_dir,
            lm_scale=lm_scale,
            graph_costs=graph_costs,
        )
        swept.append((weight, rescorer(alternatives), dict(rescorer.counters)))
    return swept
