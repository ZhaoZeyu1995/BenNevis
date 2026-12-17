#!/usr/bin/env python3
"""
Train the subword language model that rescores n-best lists.

**Sentence by sentence, because that is how it is scored.** The usual way
to train a language model is to concatenate the corpus and cut it into
fixed windows, which gives every position a long left context. This model
is asked, at rescoring time, for the probability of **one sentence
standing alone** -- `<s>`, its pieces, `</s>` -- and nothing before it.
Training on concatenated windows would teach it to rely on a context the
scorer never supplies, and the mismatch would show up as a model that is
excellent by perplexity and indifferent by WER. So a batch here is a
batch of sentences, padded, exactly as `NeuralScorer` builds one.

**The corpus is streamed and never held.** `librispeech-lm-norm.txt.gz`
is 1,437MiB compressed and some 40 million sentences; `--sentences` caps
what is read, which is what makes a short run on a laptop and a long run
on a T4 the same code path.

**The *encoded* corpus is held, though, and that is the real ceiling on
`--sentences`.** Measured at 272 bytes a sentence of 25 pieces -- a
Python list of small integers, the same object overhead this project has
paid twice elsewhere -- so a million sentences cost 0.3GB, five million
1.4GB, and all forty million **10.9GB**, which does not fit beside a
model on a 13GB Kaggle session. A few million is comfortable and the
whole corpus is not.

That is a deliberate stopping point rather than an oversight. Reaching
the full corpus means caching token ids as a flat `int32` array with
offsets, which is some 104 bytes a sentence and 4.2GB, or re-encoding
each epoch from disc; both are worth doing *if* a first reading says a
neural model beats the 4-gram it has to beat. Writing it first would be
optimising a lane that has produced no number yet.

**The tokeniser is learned from a sample and then frozen into the
checkpoint.** BPE trains on a table of word *types*, so a sample of a
million sentences gives essentially the table forty million would -- and
once learned it must never move, because a piece's index is a row of the
embedding. The checkpoint therefore carries the merges and the alphabet
beside the weights: one artefact, so a model and its tokeniser cannot be
paired wrongly. That is the `k2/tokens.txt` lesson -- the table is read,
never recomputed.

Usage
-----
    python3 -m BenNevis.run.train_lm \\
        --text data/local/lm/librispeech-lm-norm.txt.gz \\
        --out exp/lm/subword-lm.pt \\
        --merges 5000 --sentences 2000000 --max-steps 20000

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import gzip
import logging
import math
import random
import time
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

__all__ = ["batches", "main", "stream_sentences"]


def stream_sentences(path: Path, limit: Optional[int] = None) -> Iterator[str]:
    """
    The corpus, a sentence at a time, gzipped or not.

    **Never held.** A 1,437MiB gzip is some 4GiB of text and a list of
    its lines is several times that again -- the Python object overhead
    this project has already measured twice, at 160 bytes an arc in the
    graph probe and a gigabyte in the determinisation reader.

    Arguments
    ---------
    path: Path
        The corpus. `.gz` is decompressed on the fly.
    limit: Optional[int]
        Stop after this many sentences. None reads all of them.

    Yields
    ------
    str
        One sentence, stripped, skipping blank lines.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle):
            if limit is not None and number >= limit:
                return
            text = line.strip()
            if text:
                yield text


def batches(
    sequences: Sequence[List[int]],
    batch_size: int,
    padding: int,
    shuffle: bool = True,
    seed: int = 0,
):
    """
    Pad sentences into batches, grouped by length.

    **Sorted into buckets before batching**, so a batch of sixty-four
    does not pay for its longest member sixty-four times: LM sentences
    differ in length by an order of magnitude, where an n-best list's
    alternatives differ by a word. The *order of the batches* is then
    shuffled, so grouping by length does not also order the training.

    Arguments
    ---------
    sequences: Sequence[List[int]]
        Token sequences, boundaries included.
    batch_size: int
        Sentences a batch.
    padding: int
        The index to pad with.
    shuffle: bool
        Whether to shuffle the batch order.
    seed: int
        For that shuffle.

    Yields
    ------
    Tuple[List[List[int]], int]
        A batch and its padded width.
    """
    import torch

    ordered = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    grouped = [
        ordered[start : start + batch_size]
        for start in range(0, len(ordered), batch_size)
    ]
    if shuffle:
        random.Random(seed).shuffle(grouped)
    for group in grouped:
        rows = [sequences[index] for index in group]
        width = max(len(row) for row in rows)
        tokens = torch.full((len(rows), width), padding, dtype=torch.long)
        lengths = torch.empty(len(rows), dtype=torch.long)
        for number, row in enumerate(rows):
            tokens[number, : len(row)] = torch.tensor(row, dtype=torch.long)
            lengths[number] = len(row)
        yield tokens, lengths


def learn_tokeniser(
    text: Path,
    merges: int,
    sentences: Optional[int],
    alphabet: Optional[Iterable[str]] = None,
):
    """
    A tokeniser from a sample of the corpus.

    The alphabet is taken from what the sample contained unless given, so
    a character the corpus never shows is not in it -- which is what makes
    `BpeTokeniser` able to refuse one later rather than mapping it.
    """
    from BenNevis.lm.subword import BpeTokeniser, learn_bpe, word_frequencies

    logging.info("counting word types in %s", text)
    started = time.perf_counter()
    frequencies = word_frequencies(stream_sentences(text, sentences))
    logging.info(
        "%d word types from %s sentences in %.1fs",
        len(frequencies),
        sentences if sentences is not None else "all",
        time.perf_counter() - started,
    )
    started = time.perf_counter()
    learned = learn_bpe(frequencies, merges=merges)
    logging.info(
        "learned %d of %d merges in %.1fs",
        len(learned),
        merges,
        time.perf_counter() - started,
    )
    if alphabet is None:
        alphabet = {character for word in frequencies for character in word}
    return BpeTokeniser(learned, alphabet=alphabet)


def build_parser() -> argparse.ArgumentParser:
    """The arguments, lifted out so they can be asserted without torch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sentences",
        type=int,
        default=None,
        help="read at most this many sentences; the corpus holds some 40 "
        "million and a short run on a laptop is the same code path",
    )
    parser.add_argument("--merges", type=int, default=5000)
    parser.add_argument("--n-state", type=int, default=512)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=256,
        help="the longest sentence in pieces. A hypothesis longer than "
        "this cannot be priced and its utterance is left alone, so this "
        "is a floor on coverage rather than a tuning knob.",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=500,
        help="linear, in optimiser updates -- the same mechanism and the "
        "same default the acoustic models use, for the same reason: a "
        "pre-norm Transformer trains without one and trains better with",
    )
    parser.add_argument("--grad-max-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1368)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="steps between log lines. One a step off a terminal is the "
        "`tqdm` defect this project already fixed once.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    import torch

    from BenNevis.lm.neural import (
        PAD,
        SubwordLanguageModel,
        encode_for_lm,
        vocabulary_size,
    )
    from BenNevis.utils.platform import resolve_device

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # **The corpus is checked before the device is chosen**, because
    # `resolve_device` warns about what a non-CUDA device costs and a run
    # that is about to fail on a missing file should say so rather than
    # first explain MPS.
    if not args.text.is_file():
        logging.error("%s does not exist", args.text)
        return 1

    device = (
        torch.device(args.device) if args.device else resolve_device(None, warn=True)
    )

    tokeniser = learn_tokeniser(args.text, args.merges, args.sentences)

    logging.info("encoding the sentences")
    started = time.perf_counter()
    encoded: List[List[int]] = []
    refused = 0
    for sentence in stream_sentences(args.text, args.sentences):
        try:
            tokens = encode_for_lm(tokeniser, sentence.split())
        except KeyError:
            # The alphabet came from this same sample, so this is a
            # sentence the *cap* excluded a character of. Counted rather
            # than fatal: one unencodable line must not end a run that
            # has read a million.
            refused += 1
            continue
        if len(tokens) <= args.n_ctx:
            encoded.append(tokens)
        else:
            refused += 1
    logging.info(
        "%d sentences encoded, %d refused as unencodable or longer than "
        "n_ctx=%d, in %.1fs",
        len(encoded),
        refused,
        args.n_ctx,
        time.perf_counter() - started,
    )
    if not encoded:
        logging.error("nothing to train on")
        return 1

    model = SubwordLanguageModel(
        vocabulary=vocabulary_size(tokeniser),
        n_state=args.n_state,
        n_head=args.n_head,
        n_layer=args.n_layer,
        n_ctx=args.n_ctx,
        dropout=args.dropout,
    ).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    logging.info(
        "%d parameters over a vocabulary of %d",
        parameters,
        vocabulary_size(tokeniser),
    )

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    step = 0
    running = torch.zeros((), device=device)
    tokens_seen = 0
    started = time.perf_counter()
    while step < args.max_steps:
        for tokens, lengths in batches(
            encoded, args.batch_size, PAD, seed=args.seed + step
        ):
            if step >= args.max_steps:
                break
            tokens = tokens.to(device)
            lengths = lengths.to(device)
            # **Maximise the same quantity the scorer reads.** Per token
            # rather than per sentence, so a batch of long sentences does
            # not dominate: the figure logged is then a per-token
            # cross-entropy and comparable across runs and batch sizes.
            logprobs = model.sequence_logprobs(tokens, lengths)
            predicted = (lengths - 1).sum()
            loss = -logprobs.sum() / predicted
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_max_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_max_norm)
            if args.warmup_steps and step < args.warmup_steps:
                scale = (step + 1) / args.warmup_steps
                for group in optimiser.param_groups:
                    group["lr"] = args.lr * scale
            optimiser.step()
            # `.detach()` rather than `float(loss)`, which warns -- and
            # accumulated on the device, so the only synchronisation is
            # one per log line rather than one a step. The same reason
            # `Trainer` stopped all-reducing a single number per batch.
            running += loss.detach()
            tokens_seen += int(predicted)
            step += 1
            if step % args.log_every == 0:
                mean = float(running) / args.log_every
                logging.info(
                    "step %d/%d: %.4f nats a token, perplexity %.1f, "
                    "%d tokens, %.0fs",
                    step,
                    args.max_steps,
                    mean,
                    math.exp(min(mean, 20.0)),
                    tokens_seen,
                    time.perf_counter() - started,
                )
                running = torch.zeros((), device=device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # **The tokeniser travels with the weights.** A piece's index is a row
    # of the embedding, so a model paired with a tokeniser learned from a
    # different sample would read one piece as another -- silently, and
    # with a plausible-looking perplexity.
    torch.save(
        {
            "MODEL_STATE": model.state_dict(),
            "SHAPE": {
                "vocabulary": vocabulary_size(tokeniser),
                "n_state": args.n_state,
                "n_head": args.n_head,
                "n_layer": args.n_layer,
                "n_ctx": args.n_ctx,
            },
            "TOKENISER": {
                "merges": [list(pair) for pair in tokeniser.merges],
                "alphabet": sorted(tokeniser.alphabet),
            },
            "STEPS": step,
        },
        args.out,
    )
    logging.info("wrote %s after %d steps", args.out, step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
