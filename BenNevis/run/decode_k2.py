#!/usr/bin/env python3
"""
Decode with k2 instead of Kaldi's `decode-faster`.

Deliberately thin: everything it does lives in `BenNevis.decode.pipeline`,
`BenNevis.decode.decoder` and `BenNevis.utils.scoring`, all of which are
tested in tiers 1 and 2. An entry-point script is reachable from no tier but
3, which is how the regression in #5 got in, so there is as little here as
possible.

Added *beside* `decode_faster.sh` rather than in place of it. One nightly
then decodes the same models both ways and the WER ledger can compare them
directly, which is the only check that can tell whether two differently
pruned searches agree -- and it is how this gets judged, since nothing in
tier 1 or 2 can.

**Two searches live behind `--search`, and the default is no longer k2's.**
`intersect_dense_pruned` could not decode mini-librispeech inside a CI run:
three attempts in a row lost the measurement, the last SIGKILLed at 14,988
MiB with 1,000 of 1,089 utterances done. `--search viterbi` is Kaldi's own
token passing written in torch -- see `BenNevis.decode.viterbi` for why
that was the fix and what was measured on the way -- and it decodes the
same graph in under a gigabyte at Kaldi's own beam. `--search k2` keeps the
older route, because it is the one the yesno equivalence was established
with and two searches checking each other is the only comparison either of
them has.

Usage
-----
    python3 run/decode_k2.py <data_dir> <lang_dir> <predict_dir> <decode_dir> \
        --lexicon <lexicon.txt> --arpa <lm.arpa> --topo <topo>

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def read_scp(path) -> List[Tuple[str, str]]:
    """
    An scp as `(uttid, location)` pairs, in the file's own order.

    Arguments
    ---------
    path: Path
        The scp to read.

    Returns
    -------
    List[Tuple[str, str]]
        One pair per usable line. A line that is not two fields is
        skipped, which is what `kaldiio` does with it too.
    """
    entries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split(None, 1)
            if len(fields) == 2:
                entries.append((fields[0], fields[1].strip()))
    return entries


def split_entries(
    entries: Sequence[Tuple[str, str]], count: int
) -> List[List[Tuple[str, str]]]:
    """
    Divide the scp's entries between `count` shards, round-robin.

    **Round-robin rather than contiguous, because `output.scp` is sorted
    by duration.** A block-wise split gives the last shard every one of
    the longest utterances: on run 46100161743's 1,089 utterances the
    eight shards finished across a five-minute spread, 08:16:59 to
    08:22:03, with seven of them idle at the end. Interleaving makes each
    shard a near-uniform sample of the length distribution.

    The previous version justified contiguous blocks by saying the recipe
    merges the result against `ref.wrd.trn` by position. **That was
    wrong**: `read_trn` returns a mapping from utterance id and `score`
    looks every reference utterance up by id, so the order affects
    nothing that is scored. What it does affect is the bytes of
    `hyp.wrd.trn`, which `in_scp_order` restores explicitly -- making
    "byte-identical for every `nj`" true by construction rather than by
    the accident of splitting contiguously.

    Arguments
    ---------
    entries: Sequence[Tuple[str, str]]
        From `read_scp`.
    count: int
        How many shards, clamped to between one and the entry count: a
        shard yielding nothing would fork a process to do nothing.

    Returns
    -------
    List[List[Tuple[str, str]]]
        The shards. Their sizes differ by at most one.
    """
    count = max(1, min(count, len(entries))) if entries else 1
    return [list(entries[start::count]) for start in range(count)]


def shard_readers(entries: Sequence[Tuple[str, str]], count: int):
    """
    One callable per shard, each reading its own features.

    The parent only ever holds the scp's lines: mini-librispeech's 1,089
    utterances are 1.6GB of log probabilities, which is not something to
    materialise in order to hand to a child.

    Arguments
    ---------
    entries: Sequence[Tuple[str, str]]
        From `read_scp`.
    count: int
        How many shards.

    Returns
    -------
    list
        Callables, each yielding `(uttid, tensor)` pairs.
    """
    import kaldiio
    import torch

    def reader(block):
        def read():
            for uttid, location in block:
                # Copied because kaldiio hands back a read-only view and
                # torch warns once per process about non-writable tensors.
                yield uttid, torch.from_numpy(kaldiio.load_mat(location).copy())

        return read

    return [reader(block) for block in split_entries(entries, count)]


def in_scp_order(hypotheses, entries: Sequence[Tuple[str, str]]) -> list:
    """
    Put decoded hypotheses back into the scp's order.

    The WER does not depend on this -- `score` looks every utterance up
    by id -- but the bytes of `hyp.wrd.trn` do, and keeping them
    independent of `--nj` is what makes that flag safe to change.

    Arguments
    ---------
    hypotheses: Iterable[Tuple[str, Sequence[str]]]
        As the shards returned them.
    entries: Sequence[Tuple[str, str]]
        From `read_scp`.

    Returns
    -------
    list
        Sorted by the scp's position. An utterance the decoder returned
        that is **not** in the scp is appended rather than dropped --
        losing one silently is the failure this project keeps meeting --
        and several such keep the order they arrived in.
    """
    order = {uttid: position for position, (uttid, _) in enumerate(entries)}
    missing = len(order)
    return [
        hypothesis
        for _arrival, hypothesis in sorted(
            enumerate(hypotheses),
            key=lambda pair: (order.get(pair[1][0], missing), pair[0]),
        )
    ]


def report(counts, path: Path, label: str) -> str:
    """
    Write one reading and log it.

    **One formatter for both readings rather than two.** The oracle's
    figure is compared with the decode's by eye and by diff, so the two
    lines have to be the same line with a different label -- a second
    copy of this format string is how the two come to differ in a decimal
    place and make a comparison unreadable. This project has paid four
    times for a value living in two places.

    Arguments
    ---------
    counts: BenNevis.utils.scoring.Counts
        What was scored.
    path: Path
        Where to write the line.
    label: str
        What the figure is. `"WER"` for the decode's own reading and
        `"oracle WER"` for the bound, which is **not** a reading: it is
        what the n-best list would have given to a re-ranking that knew
        the answer.

    Returns
    -------
    str
        The line written, without its newline.
    """
    text = (
        f"{label} {counts.wer:.2f}%  "
        f"[{counts.errors}/{counts.reference_words} words, "
        f"{counts.substitutions} sub, {counts.deletions} del, "
        f"{counts.insertions} ins]"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    logging.info(text)
    return text


def write_oracle(alternatives, references, entries, utt2spk, output) -> str:
    """
    Write the n-best list's oracle hypotheses and score them.

    **Lifted out of `main` so that it can be exercised at all.** Nothing
    in tiers 1, 1b or 2 reaches an entry point's `main` -- that is how
    the regression in #5 got in, and it is why `split_entries`,
    `shard_readers` and `in_scp_order` were lifted before it -- and this
    composes five pieces in an order where getting any of them wrong is
    quiet: hypotheses out of the scp's order change nothing that is
    scored and every byte of the file, and a figure written to the wrong
    name is a measurement lost rather than a failure.

    Arguments
    ---------
    alternatives: Sequence[Tuple[str, List[Tuple[float, List[str]]]]]
        The n-best lists, as `decode_shards` returned them.
    references: Dict[str, List[str]]
        The reference words per utterance, from `ref.wrd.trn`.
    entries: Sequence[Tuple[str, str]]
        The scp's lines, which fix the output order.
    utt2spk: Dict[str, str]
        Utterance id to speaker, for the `.trn`'s parenthesised field.
    output: Path
        The decode directory this run's reading was written to. The
        oracle goes *beside* it, under `hyp.wrd.oracle.trn` and
        `results.wrd.oracle.txt`: an oracle WER is a bound rather than a
        transcription of anything, and entered where a reading is
        expected it would clear every gate while measuring nothing.

    Returns
    -------
    str
        The line written, which is what the caller's log carries.
    """
    # Imported here rather than at the top, as everything else in this
    # module is: `BenNevis.decode.pipeline` resolves its k2-dependent
    # submodules through a module-level `__getattr__` precisely so that
    # formatting a `.trn` line costs nothing, and `BenNevis.utils.scoring`
    # is standard library throughout -- so this function runs in tier 1,
    # which is the whole reason it was lifted out of `main`.
    from BenNevis.decode.pipeline import trn_key, write_trn
    from BenNevis.utils.scoring import oracle_choice, read_trn, score

    # **Translated, because the two sides are keyed differently.** The
    # scp, the decoder and its n-best lists all use the raw utterance id;
    # `ref.wrd.trn` carries `speaker-utterance` and `read_trn` returns
    # that. Looking one up with the other finds nothing for *any*
    # utterance, so every utterance keeps its decoded hypothesis and the
    # oracle WER comes out exactly equal to the reading -- which reads as
    # "the list is exhausted, rescoring has nothing left" and is a failed
    # dictionary lookup. `trn_key` is the rule `format_trn` writes with.
    keyed = {
        uttid: references[key]
        for uttid, _ in alternatives
        if (key := trn_key(uttid, utt2spk)) in references
    }
    if alternatives and not keyed:
        # The guard that would have caught the above in a run rather than
        # in a developer's shell. A bound equal to the reading is a
        # legitimate finding and an empty lookup is not, and nothing in
        # the figures tells them apart -- so the lookup failing *for
        # every utterance* is refused here instead of reported.
        raise KeyError(
            f"none of the {len(alternatives)} decoded utterances has a "
            f"reference under its `.trn` id -- the first was looked up as "
            f"{trn_key(alternatives[0][0], utt2spk)!r} -- so an oracle "
            f"would be a failed lookup reported as an exhausted n-best list"
        )

    chosen, counters = oracle_choice(alternatives, keyed)
    logging.info(
        "the oracle examined %d hypotheses over %d utterances: %d held one "
        "closer to the reference than the decode chose, %d had no reference "
        "and %d no hypothesis at all",
        counters["hypotheses"],
        counters["utterances"],
        counters["improved"],
        counters["unreferenced"],
        counters["empty"],
    )
    output = Path(output)
    hypotheses = output / "hyp.wrd.oracle.trn"
    write_trn(in_scp_order(chosen, entries), utt2spk, hypotheses)
    # Scored by reading back what was written rather than from `chosen`,
    # which is what the ordinary reading does too: the file is the thing
    # a human diffs and a later job uploads, so a figure derived from
    # anything else could disagree with it.
    return report(
        # Scored strictly, like the reading beside it: the oracle writes
        # one line per decoded utterance, which is the same set
        # `hyp.wrd.trn` holds, so a missing one is a defect rather than
        # a shape. `require_all=False` here would let a dropped
        # utterance flatter the bound, which is the most flattering
        # possible way to fail.
        score(references, read_trn(hypotheses)),
        output / "results.wrd.oracle.txt",
        "oracle WER",
    )


def interpolation_weights(text: str) -> List[float]:
    """
    The weights `--interpolate` was given, as floats.

    **One flag for one weight and for a sweep of them**, rather than a
    second flag beside it: a sweep is the same measurement at several
    mixing weights and nothing about the decode differs, so two flags
    would be two spellings of one thing and could be given together.
    The first weight is the reading -- `hyp.wrd.trn` and
    `results.wrd.txt` -- and the rest go beside it, which is the oracle
    lane's arrangement and is what keeps the WER gate reading exactly
    the figure it would have read.

    **Validated here and nowhere else**, so that `rescoring_complaint`
    can report the problem with the rest of the n-best flags rather than
    argparse exiting 2 from a `type=` callable with a message of its
    own -- and so that `main` can parse the same string again and be
    certain of getting the same answer.

    Arguments
    ---------
    text: str
        The flag's value: one weight, or several comma-separated.

    Returns
    -------
    List[float]
        The weights, in the order given, which is the order they are
        reported in.

    Raises
    ------
    ValueError
        If any field is not a number in [0, 1], or if a weight repeats.
        A repeat is refused rather than deduplicated because two
        identical weights would decode twice and write one file, and the
        reader of the log could not tell which had won.
    """
    fields = [field.strip() for field in str(text).split(",")]
    weights: List[float] = []
    for field_text in fields:
        if not field_text:
            raise ValueError(
                f"--interpolate has an empty weight in {text!r}; the "
                f"separator is a comma and there is nothing between two of "
                f"them"
            )
        try:
            weight = float(field_text)
        except ValueError:
            raise ValueError(
                f"--interpolate takes probability weights and {field_text!r} "
                f"is not a number"
            ) from None
        if not 0.0 <= weight <= 1.0:
            raise ValueError(
                f"--interpolate is a probability weight and must be in "
                f"[0, 1], not {weight}"
            )
        weights.append(weight)
    if len(set(weights)) != len(weights):
        raise ValueError(
            f"--interpolate repeats a weight in {text!r}: two identical "
            f"weights decode twice and write one file"
        )
    return weights


def write_mixture(
    weight, chosen, counters, references, entries, utt2spk, output
) -> str:
    """
    Write one swept weight's hypotheses and score them, beside the
    reading.

    **Beside, never instead, which is the oracle lane's arrangement and
    is taken for the same reason.** A sweep's first weight is the
    decode's own reading -- `hyp.wrd.trn` and `results.wrd.txt`, the
    files the WER gate reads -- and every other weight is a second
    measurement of the same lattices. Writing them into the decode
    directory's name instead, `_rs0.9` and the rest, would hand
    `decode_outputs` several directories and it takes whichever sorts
    last; and a full stop in a directory name is admitted by stage 10's
    `_rs[^_]+` while reading as a version number. So the weight rides
    the **file** name, which no gate globs: the nightly's summary table
    matches `results.wrd.txt` exactly and the artefact collection
    matches `results.wrd*.txt`, so these are kept and never tabulated as
    a reading.

    **Lifted out of `main` for the reason `write_oracle` was**: nothing
    in tiers 1, 1b or 2 reaches an entry point's `main`, and this
    composes an ordering, a name and a score where getting any of them
    wrong is quiet rather than loud.

    Arguments
    ---------
    weight: float
        The weight on the neural model, which names the files. Formatted
        with `%g`, so 0.9 is `mix0.9` and 1 is `mix1`.
    chosen: Sequence[Tuple[str, List[str]]]
        What that weight picked, one hypothesis per utterance.
    counters: Dict[str, int]
        What that weight's run recorded, for the log line beside the
        figure -- a weight that declined more utterances than its
        neighbour is the first thing to look at in a sweep that does not
        move monotonically.
    references: Dict[str, List[str]]
        The reference words per utterance, already read by the caller
        for the reading beside this one. Passed rather than re-read so
        that every figure a run reports is scored against one copy.
    entries: Sequence[Tuple[str, str]]
        The scp's entries, for the output order.
    utt2spk: Dict[str, str]
        The speaker map, for the `.trn` key.
    output: Path
        The decode's output directory.

    Returns
    -------
    str
        The line written, without its newline.
    """
    from BenNevis.decode.pipeline import write_trn
    from BenNevis.utils.scoring import read_trn, score

    output = Path(output)
    tag = f"mix{weight:g}"
    hypotheses = output / f"hyp.wrd.{tag}.trn"
    write_trn(in_scp_order(list(chosen), entries), utt2spk, hypotheses)
    logging.info(
        "at weight %g: %d of %d utterances rescored, %d changed their words, "
        "%d held a word a model does not have",
        weight,
        counters.get("rescored", 0),
        counters.get("utterances", 0),
        counters.get("changed", 0),
        counters.get("unscorable", 0),
    )
    return report(
        score(references, read_trn(hypotheses)),
        output / f"results.wrd.{tag}.txt",
        f"WER at interpolation weight {weight:g}",
    )


def rescoring_complaint(args) -> Optional[str]:
    """
    What is wrong with the n-best flags, or None.

    **Lifted out of `main` so that it can be asserted without a language
    directory, a graph or a trained model.** Almost every check here is
    about the *n-best list* rather than about what consumes it -- a
    neural model needs a list to re-rank and a lattice to draw it from
    exactly as an n-gram does, and so does the oracle -- so they are
    shared, and a check that reached one consumer and not another would
    be this project's most-repeated defect in a new place.

    The one check that is **not** shared is `--arpa`, and the asymmetry
    is the point rather than an oversight: rescoring subtracts the old
    grammar's contribution and so cannot proceed without it, while the
    oracle compares words with words and consults no model at all.
    Requiring it of the oracle would demand a 13MB download for a
    measurement that never opens it.

    Arguments
    ---------
    args: argparse.Namespace
        The parsed arguments.

    Returns
    -------
    Optional[str]
        The message to fail with, or None if the flags are coherent.
    """
    if args.rescore_arpa and args.rescore_lm and args.interpolate is None:
        # **Alternatives, not an addition.** `NbestRescorer` replaces the
        # graph's own grammar contribution with the new model's, once; two
        # models would mean subtracting one contribution and adding two,
        # which is not any model's score of anything. Interpolating them
        # *is* the third kind of scorer this names, and `--interpolate`
        # builds it -- so the refusal now says which flag turns two
        # models into one rather than refusing the pair outright.
        return (
            "--rescore-arpa and --rescore-lm are alternatives; the n-best "
            "list is rescored once, and two models applied twice is not "
            "any model's score of anything. To use both, pass "
            "--interpolate LAMBDA, which prices them as one mixed model"
        )
    if args.interpolate is not None:
        if not (args.rescore_arpa and args.rescore_lm):
            # **Both, or it interpolates one model with nothing.** A
            # lambda with a single model would silently scale that
            # model's own cost and read as a tuned rescoring, which is
            # wrong rather than broken -- so it is refused, and the ends
            # 0 and 1 remain the way to get a single model exactly.
            return (
                "--interpolate needs both --rescore-arpa and --rescore-lm: "
                "it mixes two models into one, and with a single model "
                "there is nothing to mix it with"
            )
        try:
            interpolation_weights(args.interpolate)
        except ValueError as problem:
            return str(problem)
    if args.interpolate is None and args.interpolate_level != "sentence":
        # **Refused rather than ignored.** A dispatch that asked for
        # per-word mixing and did not ask for mixing at all would decode
        # the single-model lane and report it, which is a reading of
        # something other than what was requested -- the "wrong rather
        # than broken" shape this project keeps paying for.
        return (
            "--interpolate-level says how --interpolate mixes and nothing "
            "is being mixed; pass --interpolate too, or leave the level at "
            "its default"
        )
    rescoring = args.rescore_arpa or args.rescore_lm
    if not (rescoring or args.oracle):
        return None
    if args.rescore_arpa:
        flag = "--rescore-arpa"
    elif args.rescore_lm:
        flag = "--rescore-lm"
    else:
        flag = "--oracle"
    if rescoring and not args.arpa:
        return (
            f"{flag} needs --arpa, the model the graph was built from, "
            f"whose contribution is subtracted"
        )
    if args.nbest < 2:
        return f"{flag} needs --nbest 2 or more"
    if args.lattice_beam is None:
        return f"{flag} needs --lattice-beam"
    if args.search != "viterbi":
        return (
            f"{flag} needs --search viterbi; "
            f"`intersect_dense_pruned` keeps no lattice of ours"
        )
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Decode with k2 rather than Kaldi's decode-faster."
    )
    parser.add_argument("data_dir", help="the data directory, for utt2spk")
    parser.add_argument("lang_dir", help="for words.txt and phones.txt")
    parser.add_argument("predict_dir", help="holding output.scp and ref.wrd.trn")
    parser.add_argument("decode_dir", help="where to write the hypotheses")
    # Not `required`, because `--kaldi-graph` builds no graph and so reads
    # neither. Checked below instead, so the message can say which of the
    # two modes is missing an input rather than argparse saying only that
    # a flag is absent.
    parser.add_argument(
        "--lexicon",
        default=None,
        help="the recipe's lexicon.txt; unused with --kaldi-graph",
    )
    parser.add_argument(
        "--arpa",
        default=None,
        help="the ARPA language model; unused with --kaldi-graph",
    )
    parser.add_argument("--topo", required=True, help="which topology")
    parser.add_argument("--variant", default="k2")
    parser.add_argument("--sil_prob", type=float, default=0.0)
    parser.add_argument(
        "--position_dependent_phones", action="store_true", default=False
    )
    parser.add_argument("--acoustic_scale", type=float, default=1.0)
    parser.add_argument(
        "--search",
        choices=("viterbi", "k2"),
        default="viterbi",
        help="which search. `viterbi` is Kaldi's token passing written in "
        "torch, which decodes mini-librispeech's dev_clean_2 in about "
        "0.6 to 2.0 seconds an utterance against "
        "`intersect_dense_pruned`'s 5.2, at the same WER or better, and "
        "in under a gigabyte rather than fifteen. `k2` is the older route, "
        "kept because it is what the yesno equivalence was established "
        "with and because the two searches checking each other is the "
        "only comparison either of them has",
    )
    # Kaldi's token passing. The defaults are `run/decode_faster.sh`'s own,
    # not this file's preference, so stage 10 and stage 7 differ in their
    # *search* and in nothing else -- which is the whole point of having
    # both. `tests/recipes/test_decode_k2_settings.py` reads them out of
    # both files and fails if they drift apart.
    parser.add_argument(
        "--lexicon-structure",
        choices=("flower", "tree"),
        default="flower",
        help="how to build the lexicon FST the graph is composed from. "
        "`flower` is Kaldi's shape and the default. `tree` shares common "
        "prefixes, which takes the word-boundary state's out-degree from "
        "206,510 to 195 -- but it cannot resolve which word a path "
        "spells until its last arc, so composing it with an n-gram "
        "carries the grammar's state through every shared prefix and the "
        "build time grows with the grammar's state count. Measured: flat "
        "for the flower, 9.8s at 64 grammar states for the tree, against "
        "mini-librispeech's 249,532. Kept so the measurement is "
        "repeatable, not because it is usable there",
    )
    parser.add_argument(
        "--minimise-lg",
        action="store_true",
        default=False,
        help="merge the states that behave alike before composing the "
        "topology on. Measured on mini-librispeech: the decoding graph "
        "goes from 43,263,880 arcs to 40,540,732 and from 4,646,729 "
        "states to 3,730,254, for 68s on top of a 7s build -- and this "
        "order gives the *identical* graph that minimising the finished "
        "TLG gives, in a fifth of the time. It is off by default because "
        # Doubled, because argparse %-formats a help string and a bare
        # `% o` reads as an octal conversion -- which made `--help`
        # itself raise `TypeError: %o format: an integer is required`.
        "6.3%% of the arcs is not 6.3%% of the search: the out-degree the "
        "search meets is the lexicon's flower, which this does not "
        "touch. Kept so the measurement is repeatable",
    )
    parser.add_argument(
        "--determinise-lg",
        action="store_true",
        default=False,
        help="determinise the lexicon composed with the grammar, so that "
        "words sharing a prefix share its states instead of each taking a "
        "place under --max-active. Every word sequence keeps its cost",
    )
    parser.add_argument(
        "--kaldi-graph",
        dest="kaldi_graph",
        default=None,
        help=(
            "decode with Kaldi's own TLG instead of building one: the path "
            "to fstprint's output for it. The point is to hold the graph "
            "identical and measure the search alone, since ours is 43.3M "
            "arcs against Kaldi's 12.9M and every comparison so far has "
            "moved both at once. Needs --kaldi-tokens."
        ),
    )
    parser.add_argument(
        "--kaldi-tokens",
        dest="kaldi_tokens",
        default=None,
        help=(
            "the tokens.txt beside Kaldi's T.fst, the one WITH <eps>. The "
            "two token tables differ by one -- <blk> is 1 there and 0 in "
            "k2/tokens.txt -- so the input labels are resolved by name "
            "through both, and passing the integers through would line "
            "<blk> up against SIL and decode quietly wrongly."
        ),
    )
    parser.add_argument("--beam", type=float, default=32.0)
    parser.add_argument(
        "--closure-beam",
        type=float,
        default=24.0,
        help="a separate, tighter beam for the non-emitting closure. The "
        "closure is handed the emitting pass's cutoff, as Kaldi hands "
        "`ProcessNonemitting` its own, and that does not blow up for "
        "Kaldi because a determinised graph has few epsilon arcs -- ours "
        "has 23.8 million, because label factoring puts one behind every "
        "group it makes. Profiled on the real graph the closure grows the "
        "token list to some 74,000 and the frame's cap then keeps 4,570, "
        "so 94%% dies in the same frame. Pruning it is sound because a "
        "residual is non-negative: nothing a token reaches is cheaper "
        "than the token. The default of 24 is measured on real "
        "posteriors: run 46313131471 decoded mini-librispeech's 1,089 "
        "utterances twice from one checkpoint and the hypothesis files "
        "are byte-identical, at 658.7s of search against 1,073.2s. Pass "
        "`inf` for the unbounded closure, which is what the class "
        "defaults to -- it is the exactly equivalent search and the one "
        "the oracle tests compare against",
    )
    parser.add_argument("--max_active", type=int, default=5000)
    parser.add_argument("--min_active", type=int, default=20)
    parser.add_argument(
        "--lattice-beam",
        type=float,
        default=None,
        help="keep the losing arcs within this much of each generation's "
        "best, so the alternatives survive the search. Off by default, "
        "which is the shipped one-best decoder exactly; required by "
        "`--nbest`. Kaldi sets its own well below `--beam` -- 8 against "
        "13 -- because this bounds what the search must remember rather "
        "than what it must consider, and it is the one that costs memory "
        "per frame",
    )
    parser.add_argument(
        "--nbest",
        type=int,
        default=0,
        help="how many distinct word sequences to keep per utterance for "
        "rescoring. Distinct *sequences* rather than paths: under a CTC "
        "topology one sentence is spelled by astronomically many token "
        "paths, so a list of paths would hold one sentence many times",
    )
    parser.add_argument(
        "--interpolate",
        default=None,
        help="price the n-best list against **both** models mixed, as "
        "lambda * P(neural) + (1 - lambda) * P(n-gram), with this as "
        "lambda. Requires --rescore-arpa and --rescore-lm together, "
        "which are otherwise alternatives: one interpolated model is a "
        "third kind of scorer rather than two models applied twice. "
        "Untuned, like --lm-scale, and the ends 0 and 1 are exactly the "
        "two single-model lanes. Several weights may be given, "
        "comma-separated, and are then swept in one decode: the first "
        "is the reading and the rest go beside it as "
        "`results.wrd.mixLAMBDA.txt`, the way --oracle does",
    )
    parser.add_argument(
        "--interpolate-level",
        choices=("sentence", "word"),
        default="sentence",
        help="whether --interpolate mixes the two models' SENTENCE "
        "probabilities or their per-WORD ones. Two different quantities "
        "rather than two settings of one: per-word is what an "
        "interpolated language model means in the literature -- the "
        "mixed per-word probabilities multiplied over the sentence -- "
        "while the sentence-level form was swept over seven weights and "
        "is a degenerate selection rule, monotone with no interior "
        "optimum. `sentence` is the default because every reading in "
        "CLAUDE.md was taken with it and a default that changed the "
        "quantity would re-interpret them",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="also write the n-best list's oracle hypotheses, which pick "
        "the closest candidate to the reference and so measure the "
        "ceiling every rescoring result sits under: a sequence outside "
        "the list cannot be chosen however well a model likes it. Needs "
        "`--nbest` and `--lattice-beam`, and reads the reference, so it "
        "goes to its own files and is never the reading",
    )
    parser.add_argument(
        "--rescore-arpa",
        default=None,
        help="an ARPA model to rescore the n-best list against, larger "
        "than the one the graph was built from. The model is read rather "
        "than composed, and sparsely -- only the n-grams the hypotheses "
        "ask for -- which is what makes a 2.2GB model affordable where "
        "composing it exceeds a 16GiB runner. Needs `--nbest` and "
        "`--lattice-beam`",
    )
    parser.add_argument(
        "--rescore-lm",
        default=None,
        help="a neural language model to rescore the n-best list "
        "against, as `run/train_lm.py` wrote it. An alternative to "
        "--rescore-arpa rather than an addition: both price the same "
        "sequences and the n-best list is rescored once. The checkpoint "
        "carries its own tokeniser, so nothing here need be told how it "
        "was built. Needs `--nbest` and `--lattice-beam`",
    )
    parser.add_argument(
        "--rescore-lm-batch",
        type=int,
        default=64,
        help="how many sequences the neural model prices in one forward "
        "pass. Batched because twenty thousand sequences priced one at a "
        "time is twenty thousand kernel launches for tensors of a few "
        "dozen tokens",
    )
    parser.add_argument(
        "--lm-scale",
        type=float,
        default=1.0,
        help="what the rescoring model's weight is multiplied by. One "
        "keeps the operating point the decode was run at. Kaldi tunes "
        "the equivalent on a development set, and this corpus has none "
        "to spare: dev_clean_2 is the thing being measured",
    )
    parser.add_argument(
        "--nj",
        type=int,
        default=1,
        help="how many processes to decode in, for `--search viterbi`. "
        "The recipe passes its own ${nj}, which is what decode_faster.sh "
        "gets, so the two stages are given the same machine. Forked, so "
        "the children share the prepared graph by copy-on-write rather "
        "than each holding a gigabyte of their own",
    )
    parser.add_argument(
        "--factor_threshold",
        type=int,
        default=8,
        help="the smallest group of arcs sharing an input label that is "
        "worth factoring into a non-emitting group; see "
        "BenNevis.decode.viterbi. A number larger than any group turns "
        "factoring off, which is 9x slower and gives the same answer",
    )
    # `intersect_dense_pruned`. Kept for `--search k2`.
    parser.add_argument("--search_beam", type=float, default=20.0)
    parser.add_argument("--output_beam", type=float, default=8.0)
    parser.add_argument("--min_active_states", type=int, default=30)
    parser.add_argument("--max_active_states", type=int, default=10000)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="how many utterances to decode at once, for `--search k2` "
        "only: the token-passing search is frame synchronous over one "
        "utterance's own active set, so a batch buys it nothing. 8 rather "
        "than 1 because run 45511013199 spent 4h16m48s on 900 of 1,089 "
        "utterances with a batch of one, and run 45715720923 measured the "
        "batch at 2.65x; 8 is also what decode_faster.sh runs at nj=8",
    )
    args = parser.parse_args(argv)

    # **Before the language directory is read, let alone a graph built.**
    # The failure to avoid is a run that decodes for twenty minutes and
    # then reports a rescoring it could not do, so this is the first
    # thing after parsing.
    complaint = rescoring_complaint(args)
    if complaint is not None:
        parser.error(complaint)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    import kaldiio
    import torch

    from BenNevis.decode.pipeline import (
        build_graph,
        read_symbol_table,
        read_utt2spk,
        write_hyp_text,
        write_trn,
    )
    from BenNevis.utils.scoring import read_trn, score

    lang_dir = Path(args.lang_dir)
    predict_dir = Path(args.predict_dir)
    decode_dir = Path(args.decode_dir)

    scp = predict_dir / "output.scp"
    if not scp.is_file():
        logging.error("no %s; run predict first", scp)
        return 1

    epsilon = None
    if args.kaldi_graph:
        if not args.kaldi_tokens:
            logging.error("--kaldi-graph needs --kaldi-tokens")
            return 1
        if args.lexicon or args.arpa:
            # Refused rather than ignored. The lexicon and the ARPA decide
            # what a built graph *is*, so accepting them here would invite
            # the reading that this decode is against a graph made from
            # them -- and the whole point of the flag is that it is not.
            logging.error(
                "--kaldi-graph decodes against a graph that is already "
                "built, so --lexicon and --arpa have nothing to do; drop "
                "them rather than leave them looking as though they applied"
            )
            return 1
        if args.search != "viterbi":
            # `intersect_dense_pruned` has no `ProcessNonemitting`, which
            # is the whole reason `compose_lg` removes epsilons at all, so
            # it cannot be given a graph that keeps them. Refusing says so
            # rather than decoding a graph whose epsilons are read as a
            # token the network emits.
            logging.error(
                "--kaldi-graph needs --search viterbi; the k2 search has no "
                "non-emitting pass and Kaldi's graph keeps its input epsilons"
            )
            return 1
        from BenNevis.decode.kaldi_graph import load_kaldi_decoding_graph

        graph, epsilon = load_kaldi_decoding_graph(
            Path(args.kaldi_graph),
            Path(args.kaldi_tokens),
            lang_dir / args.variant / "tokens.txt",
        )
    else:
        if not args.lexicon or not args.arpa:
            logging.error(
                "building a decoding graph needs --lexicon and --arpa; pass "
                "--kaldi-graph instead to decode against one Kaldi built"
            )
            return 1
        graph = build_graph(
            lang_dir,
            Path(args.lexicon),
            Path(args.arpa),
            args.topo,
            variant=args.variant,
            sil_prob=args.sil_prob,
            position_dependent_phones=args.position_dependent_phones,
            lexicon_structure=args.lexicon_structure,
            minimise_lg=args.minimise_lg,
            determinise_lg=args.determinise_lg,
        )
    logging.info("decoding graph: %d states, %d arcs", graph.shape[0], graph.num_arcs)

    words = read_symbol_table(lang_dir / "words.txt")
    idx2word = {index: word for word, index in words.items()}
    utt2spk = read_utt2spk(Path(args.data_dir) / "utt2spk")

    def utterances():
        for uttid, array in kaldiio.load_scp_sequential(str(scp)):
            # Copied because kaldiio hands back a read-only view and
            # torch warns once per process about non-writable tensors.
            yield uttid, torch.from_numpy(array.copy())

    # Read once: both the shard split and the output order are derived
    # from it, and they must agree.
    entries = read_scp(scp)
    if not entries:
        logging.error("%s has no usable entries", scp)
        return 1

    # **One flag for "the search must keep a list", because two
    # consumers now want one.** The oracle reads the same alternatives
    # rescoring re-ranks, and a condition written out twice is how the
    # two come to disagree -- here by asking for a lattice and then
    # decoding without one, which `decode_many` refuses loudly, or by
    # keeping a list nothing reads, which it does not.
    wants_nbest = bool(args.rescore_arpa or args.rescore_lm or args.oracle)
    alternatives: List[Tuple[str, List[Tuple[float, List[str]]]]] = []
    # Per interpolation weight, what it chose and what it counted. Empty
    # unless `--interpolate` was given; one entry for a single weight,
    # several for a sweep, and the **first** is the reading.
    swept: List[Tuple[float, List[Tuple[str, List[str]]], dict]] = []

    rescorer = None
    sweep = None
    if args.rescore_arpa or args.rescore_lm:
        from BenNevis.decode.rescore import ArpaScorer, NbestRescorer

        # **The scorer is built here and prepares itself in the shard.**
        # `NbestRescorer` takes a model rather than a path so that the
        # n-best lane is not an ARPA lane -- a neural model prices the
        # same sequences and shares none of an n-gram's machinery, and
        # RNNLM rescoring is the requirement this decoder's shape was
        # chosen to keep reachable. What crosses the fork is a path and a
        # scale; the 2.2GB model is read once per shard, sparsely, for
        # the hypotheses that shard produced.
        neural = None
        if args.rescore_lm:
            from BenNevis.lm.neural import load_scorer

            neural = load_scorer(
                Path(args.rescore_lm), batch_size=args.rescore_lm_batch
            )
        if args.interpolate is not None:
            # **One scorer, not two.** `NbestRescorer` prices each
            # hypothesis once and subtracts the graph's grammar once, so
            # the mixture has to *be* a model rather than be applied
            # beside another. Both halves still prepare themselves in the
            # shard, which is what keeps a 2.2GB ARPA affordable beside a
            # batched forward pass.
            #
            # **And one weight goes through the sweep too**, rather than
            # down a path of its own: a sweep of one is the same
            # measurement, so a second code path for it would be a
            # second thing to keep correct and the common case would be
            # the one nothing exercised.
            sweep = (
                interpolation_weights(args.interpolate),
                neural,
                ArpaScorer(path=Path(args.rescore_arpa)),
                args.interpolate_level == "word",
            )
        elif neural is not None:
            scorer = neural
        else:
            scorer = ArpaScorer(path=Path(args.rescore_arpa))
        if sweep is None:
            rescorer = NbestRescorer(
                scorer=scorer,
                old_arpa=Path(args.arpa),
                lang_dir=lang_dir,
                lm_scale=args.lm_scale,
            )

    if args.search == "viterbi":
        import gc

        from BenNevis.decode.viterbi import SearchGraph, decode_shards
        from BenNevis.utils.memory import trim_malloc

        search_graph = SearchGraph.from_fsa(
            graph, factor_threshold=args.factor_threshold, epsilon=epsilon
        )
        logging.info(
            "prepared for token passing: %d states, %d emitting and %d "
            "non-emitting arcs",
            search_graph.num_states,
            search_graph.num_emitting_arcs,
            search_graph.num_non_emitting_arcs,
        )
        # The composed FSA is a gigabyte and nothing reads it again; the
        # trim is there because preparing the graph leaves several times
        # that in free heap glibc does not hand back on its own, which is
        # the same lesson the trainer learned in #84.
        del graph
        gc.collect()
        trim_malloc()
        hypotheses = decode_shards(
            search_graph,
            shard_readers(entries, args.nj),
            idx2word,
            acoustic_scale=args.acoustic_scale,
            beam=args.beam,
            closure_beam=args.closure_beam,
            max_active=args.max_active,
            min_active=args.min_active,
            lattice_beam=args.lattice_beam,
            nbest=args.nbest if wants_nbest else 0,
        )
        if wants_nbest:
            # **Kept before anything collapses it.** `decode_shards`
            # returns the lists themselves when `nbest` is asked for, and
            # both consumers reduce them to one hypothesis an utterance --
            # so the alternatives have to be held here or the oracle
            # would have nothing left to bound.
            #
            # **And the one-best written is then the lattice's cheapest
            # path.** That is the hypothesis the rescoring lane already
            # calls "unchanged" and counts against, so an `--oracle` run
            # with no rescorer reports the same quantity a rescoring run
            # reports for an utterance it left alone -- not necessarily
            # the token-passing one-best, which `decode_many` returns
            # when no list is asked for and which this project has never
            # compared with it.
            alternatives = hypotheses
            hypotheses = [
                (uttid, nbest[0][1] if nbest else []) for uttid, nbest in alternatives
            ]
        if sweep is not None:
            # **Every weight over one list, in one process.** Nothing a
            # weight changes is anything either model computes, so the
            # forward pass, the sparse ARPA read and the old grammar's
            # weights are paid once between them -- and every weight then
            # reads the same hypotheses, which is what makes a difference
            # between two of them the weight rather than the run.
            from BenNevis.decode.rescore import interpolation_sweep

            weights, neural_scorer, ngram_scorer, per_word = sweep
            swept = interpolation_sweep(
                weights,
                neural=neural_scorer,
                ngram=ngram_scorer,
                old_arpa=Path(args.arpa),
                lang_dir=lang_dir,
                alternatives=alternatives,
                lm_scale=args.lm_scale,
                per_word=per_word,
            )
            hypotheses = swept[0][1]
        elif rescorer is not None:
            # **In the parent, once.** Each shard could have rescored its
            # own hypotheses, and that would read the large model eight
            # times and hold eight slices of it beside eight copies of
            # the grammar the subtraction needs. The sparse read is the
            # thing that makes a 2.2GB model affordable at all, and
            # affordable once is not affordable eight times.
            hypotheses = rescorer(alternatives)
    else:
        from BenNevis.decode.decoder import decode_archive

        hypotheses = decode_archive(
            graph,
            utterances(),
            idx2word,
            acoustic_scale=args.acoustic_scale,
            batch_size=args.batch_size,
            search_beam=args.search_beam,
            output_beam=args.output_beam,
            min_active_states=args.min_active_states,
            max_active_states=args.max_active_states,
        )
    logging.info("decoded %d utterances", len(hypotheses))

    output = decode_dir / f"aw_{args.acoustic_scale}"
    # In the scp's order, whatever order the shards returned them in. The
    # WER does not depend on this -- `score` looks every utterance up by
    # id -- but the file's bytes do, and keeping them independent of
    # `--nj` is what makes the flag safe to change. Any utterance the
    # decoder returned that is not in the scp is appended rather than
    # dropped, because losing one silently is the failure this project
    # keeps meeting.
    hypotheses = in_scp_order(hypotheses, entries)
    write_trn(hypotheses, utt2spk, output / "hyp.wrd.trn")
    # **And Kaldi's own form, because that is what the aligner reads.**
    # `run/align.sh` takes `<decode_dir>/hyp.wrd.txt`, so writing only
    # the `.trn` left this decode's output unalignable -- the reason
    # stage 9 could align Kaldi's hypothesis and not ours. Found by the
    # no-OpenFST proof run, which decoded to 30.35% and then could not
    # align what it had just produced.
    write_hyp_text(hypotheses, output / "hyp.wrd.txt")

    reference = predict_dir / "ref.wrd.trn"
    if not reference.is_file():
        logging.warning("no %s, so nothing was scored", reference)
        if args.oracle:
            # **Loud rather than skipped.** The oracle is a comparison
            # against the reference and there is none, so the one thing
            # the run was dispatched to measure cannot be measured. A
            # decode that quietly produced no oracle would read as a
            # success, which is the silent-skip failure this project
            # keeps paying for.
            logging.error(
                "--oracle needs %s, and the whole measurement is that "
                "comparison, so there is nothing to fall back to",
                reference,
            )
            return 1
        return 0

    references = read_trn(reference)
    report(
        score(references, read_trn(output / "hyp.wrd.trn")),
        output / "results.wrd.txt",
        "WER",
    )

    # **The first weight is already the reading, so the rest go here.**
    # `swept[0]` wrote `hyp.wrd.trn` and was scored above; every other
    # weight is a second reading of the same lattices and goes beside it
    # under its own name. A sweep of one therefore writes nothing extra,
    # which is what keeps the single-weight lane exactly what it was.
    for weight, chosen, counters in swept[1:]:
        write_mixture(weight, chosen, counters, references, entries, utt2spk, output)

    if args.oracle:
        write_oracle(alternatives, references, entries, utt2spk, output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
