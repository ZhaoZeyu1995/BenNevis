"""
Building a decoding graph with k2.

`egs/*/asr/run.sh` builds `TLG.fst` with six OpenFST and Kaldi programs --
`fsttablecompose`, `fstdeterminizestar`, `fstminimizeencoded`,
`fstrmsymbols`, `fstrmepslocal` and `fstarcsort` -- and the result exists
only to be fed to `decode-faster`. Replacing the graph alone would buy
nothing, because a Python-built text FST still needs `fstcompile` to become
the binary that decoder wants. Replacing both together drops all eight
programs and the 334MB artefact with them.

The inputs are no longer Kaldi's either: `BenNevis.lm.lexicon` builds
`L_disambig` from the dictionary and `BenNevis.lm.fst` builds `G` from the
ARPA model, both byte-exactly, so the whole decoding path can run without
OpenFST.

**This is where byte equality stops being the standard, and it is not a
compromise.** k2's `determinize` is not Kaldi's `DeterminizeStar`, and k2
has no equivalent of `fstminimizeencoded`, so the graph differs in its
states and arcs while accepting the same language.

It also differs in its weights, and **the Kaldi side is the less precise
one**. `fstminimizeencoded` quantises every weight to a multiple of
OpenFST's `kDelta`, which is 1/1024: yesno's `G.fst` carries
`2.30258512` for `-log(0.1)` and its `LG.fst` carries `2.30273438`, which
is `2358/1024`. Each arc therefore loses up to `kDelta/2`, about 1.5e-4.
Matching that would mean deliberately rounding the graph to Kaldi's grid,
which is a clear case of an equivalence gate turning an accident into a
requirement. So `QUANTISATION_DELTA` is here to *bound the comparison*,
not to reproduce.

The check that counts is the WER ledger: a graph that decodes the same
transcriptions is the same graph for every purpose this project has, and
1.5e-4 per arc against acoustic scores is nothing.

Functions
---------
load_openfst_text
    Read an OpenFST text FST as a k2 FSA.
compose_lg
    Compose the lexicon and the grammar, determinise, drop disambiguation
    symbols.
build_decoding_graph
    The whole thing, topology included.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import array
import logging
from typing import Dict, List, Optional, Tuple

import k2
import torch

__all__ = [
    "QUANTISATION_DELTA",
    "load_openfst_text",
    "compose_lg",
    "build_decoding_graph",
    "prepare_output_probe",
    "weight_of_word_sequence",
    "weight_of_label_sequence",
    "LabelProbe",
]

#: OpenFST's `kDelta`, the grid `fstminimizeencoded` rounds weights to. A
#: path through `n` arcs of a Kaldi-built graph can therefore differ from
#: the same path through an unquantised one by `n * kDelta / 2`. Used to
#: bound a comparison, never to reproduce the rounding.
QUANTISATION_DELTA = 1.0 / 1024


def load_openfst_text(text: str, acceptor: bool = False) -> k2.Fsa:
    """
    Read an OpenFST text FST as a k2 FSA.

    `fstprint`, and `BenNevis.lm`'s builders after it, omit the weight when
    it is the semiring One -- so an all-zero-weight FST has four fields per
    arc and k2 wants five. The missing weight is filled in here rather than
    by an `awk` in a shell pipeline, which is what `Lang.load_lexicon` has
    been doing and is one of the project's remaining POSIX-only sites.

    Arguments
    ---------
    text: str
        The FST in OpenFST text form, with integer labels.
    acceptor: bool
        Whether it is an acceptor. `L` and `G` as built here are
        transducers, so the default is False.

    Returns
    -------
    k2.Fsa
        The FSA, arc-sorted.
    """
    lines = []
    for line in text.splitlines():
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) == 4:
            # An arc whose weight fstprint omitted.
            fields = fields + ["0.0"]
        elif len(fields) == 1:
            # A final state whose weight it omitted.
            fields = fields + ["0.0"]
        lines.append("\t".join(fields))
    return k2.arc_sort(k2.Fsa.from_openfst("\n".join(lines) + "\n", acceptor=acceptor))


def _words_onto_phones(graph: k2.Fsa) -> k2.Fsa:
    """
    Move each word off an epsilon arc and onto the phone arcs before it.

    In a determinised graph a homophone is told apart only by its
    disambiguation symbol, so that arc carries the word. Once the symbol is
    an epsilon, `k2.remove_epsilon` keeps the cheapest of the epsilon arcs
    between two states and drops the rest, whatever word they carry. Two
    homophones the grammar treats alike would then become one, and
    rescoring could never choose the other.

    Arguments
    ---------
    graph: k2.Fsa
        The determinised graph, its disambiguation symbols already epsilons,
        with a ragged `aux_labels`.

    Returns
    -------
    k2.Fsa
        The same function, with no word on an epsilon arc.
    """
    arcs = graph.arcs.values()
    source, target, label = arcs[:, 0].long(), arcs[:, 1].long(), arcs[:, 2]
    scores = graph.scores.detach()
    splits = graph.aux_labels.shape.row_splits(1).long()
    has_word = splits[1:] > splits[:-1]

    moving = (label == 0) & has_word
    # `arcs` are grouped by state, so each state's moving arcs are one run.
    words = moving.nonzero(as_tuple=True)[0]
    per_state = torch.bincount(source[words], minlength=graph.shape[0])
    first = torch.cumsum(per_state, 0) - per_state

    before = (per_state[target] > 0).nonzero(as_tuple=True)[0]
    if per_state[0] or (label[before] == 0).any() or has_word[before].any():
        raise ValueError(
            "a word on an epsilon arc has no plain phone arc before it to "
            "move onto; is this a determinised LG?"
        )
    copies = per_state[target[before]]
    phone = torch.repeat_interleave(before, copies)
    offset = torch.arange(len(phone)) - torch.repeat_interleave(
        torch.cumsum(copies, 0) - copies, copies
    )
    word = words[first[target[phone]] + offset]

    kept = (~moving).nonzero(as_tuple=True)[0]
    start = torch.cat([source[kept], source[phone]])
    end = torch.cat([target[kept], target[word]])
    labels = torch.cat([label[kept], label[phone]])
    costs = torch.cat([scores[kept], scores[phone] + scores[word]])
    origin = torch.cat([kept, word])
    order = torch.argsort(start, stable=True)
    columns = [start.int(), end.int(), labels.int(), costs.float().view(torch.int32)]
    aux_labels, _ = graph.aux_labels.index(origin[order].int(), axis=0)
    return k2.Fsa(torch.stack(columns, dim=1)[order], aux_labels=aux_labels)


def compose_lg(
    lexicon: k2.Fsa,
    grammar: k2.Fsa,
    first_disambig: int,
    determinise: bool = False,
) -> k2.Fsa:
    """
    Compose the lexicon with the grammar and clean up after it.

    Composes, connects, then **removes the disambiguation symbols and the
    epsilons they leave behind**. The symbols exist only to make the
    composition determinisable, and leaving them in would have the decoder
    consume a `#1` that no acoustic model ever emits.

    **Not determinised by default, which is a departure from both
    Kaldi's recipe and k2's own HLG construction.** Measured on
    mini-librispeech's 206,510-word lexicon and its pruned 3-gram:

    ======================================  ==========  ============
    step                                          time          arcs
    ======================================  ==========  ============
    k2 compose + connect                          1.9s     5,447,106
    k2 determinize                             3358.0s    18,732,970
    strip disambig + remove_epsilon               1.5s     6,111,314
    Kaldi: compose, determinizestar, minimise    19.0s    ~5,800,000
    ======================================  ==========  ============

    So `k2.determinize` costs **56 minutes** against the 19 seconds Kaldi
    spends doing more -- it determinises in the log semiring *and*
    minimises -- and it makes the graph 3.4 times larger rather than
    smaller, because the minimisation that would compact it afterwards has
    no equivalent here. Skipping it costs 1.5 seconds and yields a graph
    three times smaller than the determinised one, 12% above the raw
    composition. `intersect_dense_pruned` does not require a deterministic
    graph, so nothing downstream needs it.

    **That figure was doubted and is confirmed.** The 56 minutes were
    measured with `k2.determinize` called *between* the composition and
    the cleanup -- so on a graph that still had input epsilons, which k2's
    own documentation says it "expects to be epsilon-free" and otherwise
    treats epsilon "as a normal symbol". That looked like it might be the
    whole explanation, since Kaldi's `determinizestar` folds epsilon
    removal *into* the subset construction. It is not. Re-measured in
    Kaldi's actual order -- epsilon-free, **disambiguation symbols
    retained**, `kLogWeightPushing`, strip afterwards -- against the real
    3-gram and the real 206,510-entry lexicon:

    ==========  ==============  ==============  =======  ========
      words      our cleaned LG   determinised    ratio      time
    ==========  ==============  ==============  =======  ========
         2,000          22,533          29,186    1.30x      0.2s
         8,000          99,944         215,236    2.15x      4.0s
        32,000         411,927       1,225,123    2.97x     70.8s
    ==========  ==============  ==============  =======  ========

    It still **grows** the graph, by a ratio that itself grows with the
    vocabulary, in time that is roughly quadratic. Stripping the symbols
    *before* determinising is worse again -- 22,533 arcs become 444,789,
    a 19.7x blow-up -- which is exactly what those symbols exist to
    prevent, so that order is not an option either.

    So `k2.determinize` is not `fstdeterminizestar`, and no ordering makes
    it one: Kaldi's folds epsilon removal into the subset construction
    *and* is followed by `fstminimizeencoded`, which compacts the result.
    k2 has neither. Getting Kaldi's 4,481,905-arc `LG` would mean writing
    both ourselves over a 43-million-arc graph.
    **And the ceiling is modest.** Of the 2.90x gap against
    `decode-faster` -- 20m38s against 7m07s at `--nj 8` -- only **1.76x**
    is arcs evaluated a frame, 32,294 against 18,300. The other **1.64x**
    is per-arc cost, torch operations against C++ loops, which no graph
    change touches. Determinisation would remove the need for the label
    factoring in `viterbi.py`, taking the 18,912 non-emitting residuals
    out and leaving ~13,382 arcs, *below* Kaldi's -- so the floor is near
    1.2x rather than parity. That is the arithmetic to weigh before anyone
    takes this on again.

    What this gives up is real and is not a tolerance: Kaldi's
    `--use-log=true` merges paths that share an input string by **adding
    their probabilities**, so its arc weights can be lower than any single
    path's. Without determinization the cheapest path stands alone. For
    one-best Viterbi output the winning path is the same, which is what
    the decoder asks for; a lattice or any sum over paths would differ.
    `docs/kaldi-graph-chain.md` has the rest of the chain.

    Arguments
    ---------
    lexicon: k2.Fsa
        `L_disambig`, mapping phones to words.
    grammar: k2.Fsa
        `G`, over words.
    first_disambig: int
        The lowest disambiguation symbol id on the input side. Every label
        at or above it is dropped -- these are `#0` upwards in
        `phones.txt`, which `prepare_lang.sh` writes contiguously at the
        end for exactly this reason.
    determinise: bool
        Run `BenNevis.decode.determinize.determinize_star` on the
        composition while the disambiguation symbols are still on it, so
        that words sharing a prefix share its states. Without it every
        word holds its own copy of each phone it begins with, and those
        copies compete for the decoder's `max_active` places. The
        semiring is tropical, so the graph gives every word sequence the
        same cost either way.

    Returns
    -------
    k2.Fsa
        The composed, cleaned graph, arc-sorted.
    """
    logging.info("composing L with G")
    composed = k2.compose(lexicon, grammar)
    composed = k2.connect(composed)

    if determinise:
        # Never `k2.determinize`: see the docstring. This has to come
        # before the symbols are stripped, because they are what makes
        # the composition determinisable.
        from BenNevis.decode.determinize import determinize_star

        logging.info("determinising LG, %d arcs", composed.num_arcs)
        composed = determinize_star(composed, use_log=False, epsilon=0)
        logging.info("determinised LG has %d arcs", composed.num_arcs)

    logging.info("removing disambiguation symbols")
    labels = composed.labels.clone()
    labels[labels >= first_disambig] = 0
    composed.labels = labels

    if determinise:
        composed = _words_onto_phones(composed)
        logging.info("%d arcs with every word on a phone", composed.num_arcs)

    composed = k2.remove_epsilon(composed)
    composed = k2.connect(composed)
    return k2.arc_sort(composed)


def prepare_output_probe(graph: k2.Fsa) -> k2.Fsa:
    """
    Put a decoding graph in a form its output labels can be searched by.

    A decoding graph is compared as a *function*, and the function a
    decoder cares about is: what does it cost to recognise this word
    sequence? That is a minimum over every token realisation of those
    words -- under a CTC topology a phone sequence has many, with blanks
    anywhere and labels repeated -- so the search runs on the **output**
    side. Probing one hand-picked token sequence instead would compare an
    alignment that no decoder need ever take, and two graphs could agree
    on it while differing on the paths that matter.

    Two steps, and each is a trap worth knowing.

    `k2.invert`, never `Fsa.invert`: `compose_lg` ends in
    `k2.remove_epsilon`, which leaves `aux_labels` a `RaggedTensor`, and
    the method refuses one -- "current invert_ method only supports case
    where aux_labels is a tensor". The module-level function handles it.

    Then the epsilons have to go. Most of a token graph's arcs emit no
    word at all -- 20 of 29 in yesno's `TLG` -- and once those are the
    *input* side they form cycles, a blank self-loop being the obvious
    one. `k2.shortest_path` requires an acyclic FSA and fails on a cyclic
    lattice with `dest_state > state_idx01`, which says nothing about
    epsilons. Removing them first makes every arc consume a word, so
    intersecting with a finite word sequence can only give an acyclic
    lattice.

    **The cost of that removal is not yet measured on a real corpus.**
    `k2.remove_epsilon` removes all epsilons and can grow a graph, and
    mini-librispeech's `TLG` has 43,263,880 arcs against yesno's 33. Call
    this once per graph and reuse it across sequences; if it proves
    unaffordable there, the alternative is a Dijkstra over
    (state, position) pairs, which tolerates cycles because the weights
    are non-negative.

    Arguments
    ---------
    graph: k2.Fsa
        A decoding graph, as `build_decoding_graph` returns.

    Returns
    -------
    k2.Fsa
        The graph inverted so words are its input labels, epsilon-free
        and arc-sorted, ready for `weight_of_word_sequence`.
    """
    inverted = k2.invert(graph)
    inverted = k2.remove_epsilon(inverted)
    return k2.arc_sort(k2.connect(inverted))


def weight_of_word_sequence(
    prepared: k2.Fsa,
    word_ids: List[int],
) -> Optional[float]:
    """
    The least weight the graph gives any path outputting these words.

    Arguments
    ---------
    prepared: k2.Fsa
        A graph from `prepare_output_probe`, not a raw decoding graph.
    word_ids: List[int]
        The word sequence, as ids in the graph's output symbol table.
        `words.txt` is the same table on both sides of a Kaldi comparison,
        which is why this probe is unaffected by the token tables' ids
        differing by one.

    Returns
    -------
    Optional[float]
        The weight, or None if the graph does not accept the sequence --
        which is a fact about the lexicon and grammar rather than about
        the weights, so callers record it as absent rather than as
        infinity.
    """
    linear = k2.arc_sort(k2.linear_fsa(list(word_ids)))
    lattice = k2.connect(k2.intersect(prepared, linear))
    if lattice.num_arcs == 0:
        return None
    best = k2.shortest_path(k2.create_fsa_vec([lattice]), use_double_scores=True)
    # k2's scores are negated costs, so the weight is their negative sum.
    return -float(best.scores.sum())


def _arc_arrays(graph: k2.Fsa) -> Tuple["array.array", "array.array", "array.array"]:
    """
    A graph's destinations, input labels and costs as compact arrays.

    Pulled out of `weight_of_label_sequence` because it is where that
    probe's memory goes, and the size it has to survive is
    mini-librispeech's `TLG`. Each array holds four bytes an element and
    still indexes to a Python int or float, so the search loop reads them
    exactly as it would read a list.

    Arguments
    ---------
    graph: k2.Fsa
        The graph, on the CPU or elsewhere; its arcs are copied.

    Returns
    -------
    Tuple[array.array, array.array, array.array]
        The destination state, the input label and the **cost** of each
        arc, in arc order. k2's scores are negated costs, so the third is
        the negative of `graph.scores`.
    """
    code = "i" if array.array("i").itemsize == 4 else "l"
    if array.array(code).itemsize != 4:
        raise RuntimeError("no four-byte integer typecode on this platform")
    values = graph.arcs.values()
    arrays = []
    for column in (1, 2):
        packed = array.array(code)
        packed.frombytes(values[:, column].contiguous().cpu().numpy().tobytes())
        arrays.append(packed)
    costs = array.array("f")
    costs.frombytes((-graph.scores).contiguous().cpu().numpy().tobytes())
    arrays.append(costs)
    return arrays[0], arrays[1], arrays[2]


class LabelProbe:
    """
    A graph packed so the weight of a label sequence can be searched for.

    A Dijkstra over (state, position) pairs rather than a composition
    followed by `k2.shortest_path`, and the reason is that the obvious
    route does not survive a real graph. `k2.intersect` with
    `treat_epsilons_specially=False` refuses a graph with input epsilons
    at all, since label 0 is then an ordinary symbol that the linear
    probe has no counterpart for; with it True the epsilons are matched
    properly, but Kaldi's `LG` has **epsilon self-loops and cycles** --
    an n-gram back-off arc is epsilon on the input side -- so the
    intersection is cyclic and `k2.shortest_path` fails with
    `dest_state > state_idx01`, which says nothing about epsilons.
    Removing the epsilons first is the third route and the most
    expensive: `k2.remove_epsilon` on a 43M-arc `TLG` does not fit a
    16GiB runner.

    This tolerates cycles because the weights are non-negative. Every
    arc of a graph built from `-log` probabilities costs nothing or
    more, so a cycle can only make a path dearer and Dijkstra's
    settled-set argument holds. That is the one property to check before
    reusing this on a graph from somewhere else.

    **Packed once, searched many times**, which is what this being a
    class is for. The arrays cost milliseconds to build and the gate
    asks 24 sequences of four graphs, so rebuilding them per question
    was 48 repacks of graphs that never change: measured at about 15s of
    the TLG half's 113s on run 45705231089, and the whole of the LG
    half's old 125.7s back when the pack was a `tolist()`.
    `weight_of_label_sequence` is the one-off form and builds one of
    these for a single question.

    Arguments
    ---------
    graph: k2.Fsa
        The graph to search, with the sequence on its **input** side. A
        word-sequence probe therefore passes `k2.invert(graph)`.
    epsilon: int
        The label that consumes no position, 0 by default. Note label 0
        is `<blk>` rather than `<eps>` on a k2 topology's input side, so
        a probe of a token graph must say which it means.
    """

    def __init__(self, graph: k2.Fsa, epsilon: int = 0) -> None:
        # Three flat `array.array`s rather than `tolist()`, because the
        # graph this has to survive is mini-librispeech's `TLG` at
        # 43,263,880 arcs. `arcs.values()[:, :3].tolist()` is a list of
        # three-element lists: about 160 bytes an arc once each Python
        # int and each inner list is counted, so some 7GiB for that
        # graph before Kaldi's 12.9M-arc one is read beside it -- which
        # on a 15.6GiB runner is the same SIGKILL `remove_epsilon`
        # already earned, arrived at from the other side. An
        # `array.array` stores four bytes an element and still indexes
        # to a Python int, so the three together are 516MiB.
        self.destinations, self.labels, self.costs = _arc_arrays(graph)
        self.splits = graph.arcs.row_splits(1).tolist()
        self.epsilon = epsilon

    def weight(self, labels: List[int]) -> Optional[float]:
        """
        The least weight of a path reading these input labels.

        Arguments
        ---------
        labels: List[int]
            The label sequence, as ids in the graph's input symbol
            table.

        Returns
        -------
        Optional[float]
            The weight, or None if no path reads the sequence -- a fact
            about the lexicon and grammar rather than about the weights,
            so callers record it as absent rather than as infinity.
        """
        import heapq

        destinations = self.destinations
        out_labels = self.labels
        costs = self.costs
        splits = self.splits
        epsilon = self.epsilon
        target = list(labels)
        length = len(target)

        best: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
        queue: List[Tuple[float, int, int]] = [(0.0, 0, 0)]
        # **The cheapest accepting arc is not the first one found**, and
        # returning on sight was a defect this probe shipped with. Dijkstra
        # guarantees the *popped* state's cost is minimal; it says nothing
        # about that cost plus a final arc, so a state reached for 0.682
        # whose final arc costs 0.649 was answered before a state reached
        # for 0.696 whose final arc costs 0.014. Measured on a graph this
        # module's own tests generate: 1.331 reported where 0.696 was
        # available. So acceptance is recorded and the search continues
        # until nothing left in the queue could beat it.
        accepted = float("inf")
        while queue:
            cost, state, position = heapq.heappop(queue)
            if cost >= accepted:
                # Every remaining entry costs at least this much, so no
                # path can better what has been accepted -- which is the
                # bound that keeps the fix from costing anything.
                break
            if cost > best.get((state, position), float("inf")):
                continue
            for index in range(splits[state], splits[state + 1]):
                label = out_labels[index]
                if label == -1:
                    # The arc into the super-final state, which accepts
                    # only once the whole sequence has been read.
                    if position == length:
                        accepted = min(accepted, cost + costs[index])
                    continue
                if label == epsilon:
                    advanced = position
                elif position < length and label == target[position]:
                    advanced = position + 1
                else:
                    continue
                key = (destinations[index], advanced)
                through = cost + costs[index]
                if through < best.get(key, float("inf")):
                    best[key] = through
                    heapq.heappush(queue, (through, key[0], advanced))
        return None if accepted == float("inf") else accepted


def weight_of_label_sequence(
    graph: k2.Fsa,
    labels: List[int],
    epsilon: int = 0,
) -> Optional[float]:
    """
    One label sequence's least weight, packing the graph for the once.

    The one-off form of `LabelProbe`, kept because a single question is
    a reasonable thing to ask and the packing is a detail. **Anything
    asking more than one question of the same graph should build a
    `LabelProbe` and keep it**: the pack is per graph, not per question,
    and paying it per question is what made the gate's LG half 125.7s
    where it is now 6.2s.

    Arguments
    ---------
    graph: k2.Fsa
        The graph to search, with the sequence on its **input** side.
    labels: List[int]
        The label sequence, as ids in the graph's input symbol table.
    epsilon: int
        The label that consumes no position, 0 by default.

    Returns
    -------
    Optional[float]
        The weight, or None if no path reads the sequence.
    """
    return LabelProbe(graph, epsilon=epsilon).weight(labels)


def build_decoding_graph(
    topology: k2.Fsa,
    lexicon: k2.Fsa,
    grammar: k2.Fsa,
    first_disambig: int,
    device: Optional[torch.device] = None,
    minimise_lg: bool = False,
    determinise_lg: bool = False,
) -> k2.Fsa:
    """
    The decoding graph: the topology composed with the lexicon and grammar.

    The topology is what makes this a *token* graph rather than a phone
    one: it maps the network's output labels to phones, so composing it on
    the left gives an FSA whose input alphabet is the output layer. That is
    the same object `TLG.fst` was, built from the same three parts, by
    different algorithms.

    Arguments
    ---------
    topology: k2.Fsa
        `T`, from `BenNevis.topos`. Already Python, and the only one of the
        three inputs that never came from Kaldi.
    lexicon: k2.Fsa
        `L_disambig`.
    grammar: k2.Fsa
        `G`.
    first_disambig: int
        The lowest disambiguation symbol id on the lexicon's input side.
    device: Optional[torch.device]
        Where to put the result. The graph loss runs on the CPU because k2
        has no MPS backend, and the same applies here, so this is left to
        the caller rather than guessed.
    minimise_lg: bool
        Merge the states that behave alike before composing the
        topology, which `BenNevis.decode.minimise` does. **Off by
        default, and measured rather than assumed**: it takes
        mini-librispeech's `TLG` from 43,263,880 arcs to 40,540,732 --
        6.3% -- and from 4,646,729 states to 3,730,254, for 68 seconds
        on top of a 7-second build. Kaldi's `TLG` is 3.36x smaller than
        ours, so this closes 6% of a gap of 236%: the rest is
        determinisation, which `compose_lg` records as costing 56
        minutes in k2 for 3.4x the arcs. The out-degree the search meets
        is **unchanged** by it -- that is the flower, not the state
        count -- so expect less than 6% of the search back, and keep the
        flag for measuring that rather than as a default.
    determinise_lg: bool
        Share the prefixes words have in common. See `compose_lg`.

    Returns
    -------
    k2.Fsa
        The decoding graph, arc-sorted, ready for `intersect_dense_pruned`.
    """
    composed = compose_lg(lexicon, grammar, first_disambig, determinise=determinise_lg)

    if minimise_lg:
        # **On LG, not on TLG**, and the two are not a choice between
        # cheap and thorough -- they give the *same graph*. Measured on
        # mini-librispeech's real lexicon and 3-gram:
        #
        #   TLG as built                4,646,729 states  43,263,880 arcs
        #   TLG minimised directly      3,730,254 states  40,540,732 arcs  356s
        #   LG minimised, then composed 3,730,254 states  40,540,732 arcs   73s
        #
        # identical to the state and the arc, and minimising the result
        # again changes nothing. So composing the topology onto a
        # minimised LG already yields the minimal TLG, at a fifth of the
        # cost, and there is no reason to ever do it the other way.
        from BenNevis.decode.minimise import minimise

        composed = minimise(composed)

    logging.info("composing T with LG")
    graph = k2.compose(k2.arc_sort(topology), composed)
    graph = k2.connect(graph)
    graph = k2.arc_sort(graph)
    if device is not None:
        graph = graph.to(device)
    return graph
