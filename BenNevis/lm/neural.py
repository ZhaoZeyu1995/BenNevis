"""
A causal language model over subwords, for rescoring n-best lists.

**Why this is its own module and not `models/transformer.py` with a
flag.** That class is an *encoder*: a convolutional front end that
subsamples by two, absolute positions added to frames, and a boolean
per-key mask that excludes padding. A language model shares none of it.
It reads tokens rather than filterbank frames, must not subsample at all,
and needs a **causal** mask -- every position attending only to what
precedes it -- which is a different thing from a padding mask and cannot
be expressed by one. Forcing a single class to be both is exactly how
this project came to carry Whisper's fp16 casts, its `d_head ** -0.25`
scale and its missing dropout for months: a model written to be two
things is a model whose every line has to be read twice.

What *is* shared is shared: `sinusoids` already lives in
`BenNevis.utils.nets` precisely because a positional embedding belongs to
no one encoder.

Four decisions are not defaults.

**The embeddings are tied.** The output projection is the input table
transposed, so a vocabulary of 5,000 at a width of 512 costs 2.6M
parameters once rather than twice. That is a saving worth having here for
a specific reason: the whole argument for subwords over words was that a
206,507-way softmax does not fit a free T4, and untied embeddings would
spend a third of the savings back.

**The input is scaled by `sqrt(n_state)`** before the positions are
added. "Attention Is All You Need" does this and Whisper does not, and
this file's own history records what omitting it cost: the encoder's
first reading of 95.71% was, among other things, a model whose positions
swamped its content in the early layers. An embedding table initialised
at unit scale and sinusoids of unit amplitude are the same case.

**The mask is causal and built once.** A `(T, T)` upper triangle of
`-inf` is the standard form, and `is_causal=True` on
`scaled_dot_product_attention` lets the fused kernel skip the blocked
half rather than compute and discard it. The padding is handled by the
*loss* rather than by a second mask: a token after the end of a sequence
is excluded from the sum, so what it attended to cannot matter.

**Dropout is `nn.Dropout` modules and one conditioned argument.**
`scaled_dot_product_attention`'s `dropout_p` is not mode-aware -- it
drops whatever it is given, exactly as `F.dropout`'s `training` defaults
to True and never consults the module. That defect cost this project
0.96 points of WER and made a fixed checkpoint's decode irreproducible
across runs; it is conditioned by hand here and tested in both
directions.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import torch
from torch import nn

from BenNevis.decode.rescore import LanguageModelScorer
from BenNevis.utils.nets import sinusoids

__all__ = [
    "BOS",
    "EOS",
    "NeuralScorer",
    "PAD",
    "PIECE_OFFSET",
    "SubwordLanguageModel",
    "encode_for_lm",
    "load_scorer",
    "vocabulary_size",
]

#: **The language model's token table, defined once because two things
#: must agree on it.** The training script and the scorer both turn a
#: word sequence into indices, and an index that meant one piece at
#: training and another at scoring would produce a model that prices
#: fluent English badly and says nothing about why -- the same failure
#: the decoding graph's token table already carries a warning about: it
#: is *read, never recomputed*, because a shift of one reads `<blk>` as
#: `<eps>`.
#:
#: Padding is index 0 and is never scored; `<s>` and `</s>` follow; the
#: tokeniser's own pieces are offset past them.
PAD = 0
BOS = 1
EOS = 2
PIECE_OFFSET = 3


def vocabulary_size(tokeniser) -> int:
    """
    How wide the model's softmax must be for this tokeniser.

    Arguments
    ---------
    tokeniser: BpeTokeniser
        The tokeniser the model will be trained with.

    Returns
    -------
    int
        The piece count plus the three reserved indices.
    """
    return len(tokeniser.vocabulary) + PIECE_OFFSET


def encode_for_lm(tokeniser, words) -> list:
    """
    One word sequence as model indices, boundaries included.

    `<s>` then the pieces then `</s>`, which is what `sequence_costs`
    expects: every token after `<s>` is predicted, `</s>` among them, so
    a model that never predicted an end cannot prefer the longest
    hypothesis.

    Arguments
    ---------
    tokeniser: BpeTokeniser
        The tokeniser.
    words: Sequence[str]
        The word sequence.

    Returns
    -------
    List[int]
        Indices into the model's vocabulary.

    Raises
    ------
    KeyError
        If a word holds a character the tokeniser's alphabet does not.
    """
    pieces = tokeniser.encode(words)
    return [BOS] + [tokeniser.index[piece] + PIECE_OFFSET for piece in pieces] + [EOS]


def encode_for_lm_spans(tokeniser, words) -> Tuple[list, list]:
    """
    The same indices, with how many pieces each word contributed.

    **This is what makes per-word interpolation exact rather than an
    approximation**, and the reason is that `BpeTokeniser.encode` is a
    flat concatenation of `encode_word` over the words -- so a word's
    pieces are a *contiguous block*, and the product of their
    conditional probabilities is exactly that word's probability given
    the words before it. Nothing is being approximated or
    redistributed; a subword model has a per-word probability and this
    says where to find it.

    Arguments
    ---------
    tokeniser: BpeTokeniser
        The tokeniser.
    words: Sequence[str]
        The word sequence.

    Returns
    -------
    Tuple[List[int], List[int]]
        The indices as `encode_for_lm` gives them, and one piece count
        per word, in order. The counts sum to the number of pieces, so
        `</s>` is not in them -- it is a predicted symbol of its own and
        the caller gives it its own term.

    Raises
    ------
    KeyError
        If a word holds a character the tokeniser's alphabet does not,
        exactly as `encode_for_lm` does.
    """
    spans = []
    pieces = []
    for word in words:
        encoded = tokeniser.encode_word(word)
        spans.append(len(encoded))
        pieces.extend(encoded)
    tokens = [BOS] + [tokeniser.index[piece] + PIECE_OFFSET for piece in pieces] + [EOS]
    return tokens, spans


class CausalBlock(nn.Module):
    """
    One pre-norm decoder block: causal attention, then a feed-forward.

    Arguments
    ---------
    n_state: int
        The width.
    n_head: int
        How many attention heads. Must divide `n_state`.
    ffn_expansion: int
        The feed-forward's inner width, as a multiple of `n_state`.
    dropout: float
        Applied to each sublayer's output.
    attention_dropout: float
        Applied to the attention weights. Conditioned on `self.training`
        by hand, for the reason the module docstring gives.
    """

    def __init__(
        self,
        n_state: int,
        n_head: int,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_state % n_head:
            raise ValueError(
                f"n_state={n_state} is not divisible by n_head={n_head}, so "
                f"the heads would not partition the width"
            )
        self.n_head = n_head
        self.attention_dropout = attention_dropout
        self.attention_norm = nn.LayerNorm(n_state)
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        self.ffn_norm = nn.LayerNorm(n_state)
        self.ffn = nn.Sequential(
            nn.Linear(n_state, ffn_expansion * n_state),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_expansion * n_state, n_state),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        """
        Arguments
        ---------
        xs: torch.Tensor
            `(batch, time, n_state)`.

        Returns
        -------
        torch.Tensor
            The same shape.
        """
        batch, time, width = xs.shape
        normed = self.attention_norm(xs)
        shape = (batch, time, self.n_head, width // self.n_head)
        query = self.query(normed).view(shape).transpose(1, 2)
        key = self.key(normed).view(shape).transpose(1, 2)
        value = self.value(normed).view(shape).transpose(1, 2)
        attended = nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            # **`is_causal` rather than an explicit mask**: the fused
            # kernel skips the blocked half instead of computing it and
            # throwing it away, and a `(T, T)` float mask of `-inf` is
            # 2.25M floats at 1,500 positions -- the shape this project
            # already removed once from `lens2mask`.
            is_causal=True,
            # Not mode-aware: it drops whatever it is given. See the
            # module docstring.
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, time, width)
        xs = xs + self.dropout(self.out(attended))
        return xs + self.dropout(self.ffn(self.ffn_norm(xs)))


class SubwordLanguageModel(nn.Module):
    """
    A decoder-only Transformer over subword pieces.

    Arguments
    ---------
    vocabulary: int
        How many pieces, including the boundary symbols. Taken from the
        tokeniser rather than configured, the way `odim` is taken from
        the topology: a checkpoint is valid only while the indices stay
        put.
    n_state: int
        The width.
    n_head: int
        Attention heads.
    n_layer: int
        Blocks.
    n_ctx: int
        The longest sequence the positional table covers. A sequence
        longer than this **raises** rather than being truncated: a
        truncated hypothesis would be priced as a different sentence and
        the rescorer would rank it against ones priced whole.
    ffn_expansion: int
        The feed-forward's inner width, as a multiple of `n_state`.
    dropout: float
        Sublayer dropout.
    attention_dropout: float
        Attention-weight dropout.
    """

    def __init__(
        self,
        vocabulary: int,
        n_state: int = 512,
        n_head: int = 8,
        n_layer: int = 6,
        n_ctx: int = 256,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocabulary = vocabulary
        self.n_state = n_state
        self.n_ctx = n_ctx
        self.embedding = nn.Embedding(vocabulary, n_state)
        # **Initialised at `n_state ** -0.5`, not at torch's default of
        # one, and with tied embeddings that is not a nicety.** The input
        # is multiplied by `sqrt(n_state)`, so a table of this scale
        # arrives at unit scale -- which is the whole reason that
        # multiplication exists. The same table is the output
        # projection, so the scale decides the logits too: at the
        # default the initial logits have a standard deviation of
        # **7.18** and a maximum near 37, and at this one **1.03**. An
        # untrained model is therefore wildly overconfident about a
        # vocabulary it has never seen, and spends its first thousand
        # steps undoing that rather than learning anything.
        #
        # **Found by running the trainer, not by reading it.** The loss
        # sat at 31 nats a token and barely moved. Nothing about the
        # code looks wrong -- the default is in `nn.Embedding`, as the
        # dropout defect's was in `F.dropout`.
        #
        # One thing not to conclude from it: an untrained model's
        # cross-entropy is **not** near `log(vocabulary)` however well
        # this is scaled, because the residual stream carries the input
        # embedding and the tied projection therefore gives the *current*
        # token a large logit on every row. That outlier dominates the
        # normaliser -- 17.2 nats against a uniform 8.5 at width 512 over
        # 5,000 pieces -- so the scale of the logits is the gate and the
        # loss at step zero is not.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=n_state**-0.5)
        self.register_buffer("positions", sinusoids(n_ctx, n_state), persistent=False)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            CausalBlock(
                n_state=n_state,
                n_head=n_head,
                ffn_expansion=ffn_expansion,
                dropout=dropout,
                attention_dropout=attention_dropout,
            )
            for _ in range(n_layer)
        )
        self.norm = nn.LayerNorm(n_state)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Logits for the token after each position.

        Arguments
        ---------
        tokens: torch.Tensor
            `(batch, time)` of vocabulary indices.

        Returns
        -------
        torch.Tensor
            `(batch, time, vocabulary)`.

        Raises
        ------
        ValueError
            If the sequence is longer than `n_ctx`. Truncating would
            price a different sentence, and the rescorer compares this
            figure with ones priced whole.
        """
        if tokens.shape[1] > self.n_ctx:
            raise ValueError(
                f"a sequence of {tokens.shape[1]} pieces exceeds n_ctx="
                f"{self.n_ctx}; truncating it would price a different "
                f"sentence than the one being rescored"
            )
        # **Scaled before the positions are added.** See the module
        # docstring: an unscaled embedding is swamped by unit-amplitude
        # sinusoids in the early layers, which is part of what an earlier
        # attention reading of 95.71% was measuring.
        xs = self.embedding(tokens) * math.sqrt(self.n_state)
        xs = self.input_dropout(xs + self.positions[: tokens.shape[1]])
        for block in self.blocks:
            xs = block(xs)
        # **Tied**: the output projection is the input table transposed,
        # so the softmax costs no parameters of its own.
        return self.norm(xs) @ self.embedding.weight.transpose(0, 1)

    def sequence_logprobs(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        The log probability of each sequence, in nats, differentiably.

        **One definition, used by training and by scoring.** The two must
        agree exactly or a model is optimised for one quantity and read
        for another -- the same hazard the shared token table exists to
        prevent, one level up. `sequence_costs` is this negated under
        `no_grad`, and `run/train_lm.py` maximises this directly, so
        neither can drift from the other.

        **Padding is excluded by the sum rather than by a mask**, which
        is what makes a batch's answer independent of how it was batched.

        Arguments
        ---------
        tokens: torch.Tensor
            `(batch, time)`, each row `<s>` then the pieces then `</s>`.
        lengths: torch.Tensor
            `(batch,)`, how many positions are real, both boundary
            symbols counted.

        Returns
        -------
        torch.Tensor
            `(batch,)` of log probabilities, negative.
        """
        return self.token_logprobs(tokens, lengths).sum(dim=1)

    def token_logprobs(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        The log probability of each predicted token, in nats.

        **`sequence_logprobs` is this summed**, which is the whole design
        rather than a convenience: per-word interpolation needs the
        sentence cost broken into one term per word, and a decomposition
        computed separately from the total could drift from the figure
        every reading in CLAUDE.md was taken with. Here the total is
        defined as this one's row sum, so they cannot.

        Arguments
        ---------
        tokens: torch.Tensor
            `(batch, time)`, each row `<s>` then the pieces then `</s>`.
        lengths: torch.Tensor
            `(batch,)`, how many positions are real, both boundary
            symbols counted.

        Returns
        -------
        torch.Tensor
            `(batch, time - 1)`, column `t` being the log probability of
            token `t + 1`, and **nought past each row's own length** --
            so a row may be summed or sliced without consulting
            `lengths` again, which is what keeps a batch's answer
            independent of how it was batched.
        """
        logits = self(tokens)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        # Position t predicts token t+1, so the last position predicts
        # nothing and the targets are the input shifted left.
        targets = tokens[:, 1:]
        picked = logprobs[:, :-1].gather(2, targets.unsqueeze(2)).squeeze(2)
        steps = torch.arange(targets.shape[1], device=tokens.device)
        # `lengths - 1` predictions are real: one per token after `<s>`.
        keep = steps.unsqueeze(0) < (lengths - 1).unsqueeze(1)
        return picked * keep

    @torch.no_grad()
    def sequence_costs(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        eos: int,
        padding: int = 0,
    ) -> torch.Tensor:
        """
        The negative log probability of each sequence, in nats.

        **Padding is excluded by the sum rather than by a mask**, which
        is what makes a batch's answer independent of how it was batched
        -- the property `decode_archive` had to establish for the decoder
        and that nothing else here would notice if it broke.

        Arguments
        ---------
        tokens: torch.Tensor
            `(batch, time)`, each row `<s>` then the pieces then `</s>`,
            padded with `padding`.
        lengths: torch.Tensor
            `(batch,)`, how many of those positions are real, counting
            both boundary symbols.
        eos: int
            The index of `</s>`, scored like any other token: a model
            that never predicted an end would otherwise prefer the
            longest hypothesis.
        padding: int
            The index padding was written with. Never scored.

        Returns
        -------
        torch.Tensor
            `(batch,)` of costs in nats, positive.
        """
        del eos, padding  # Both are accounted for by `lengths`.
        # Negated `sequence_logprobs`, so training and scoring cannot
        # compute two different things.
        return -self.sequence_logprobs(tokens, lengths)


class NeuralScorer(LanguageModelScorer):
    """
    Prices n-best hypotheses with a subword language model.

    **`prepare` does the work and `weight` is a lookup**, which is the
    shape the interface was written for. An n-gram uses `prepare` to read
    only the n-grams the shard asked about; a neural model uses it to run
    one batched forward pass over all of them, because twenty thousand
    sequences priced one at a time is twenty thousand kernel launches for
    tensors of a few dozen tokens -- the same latency-bound regime the
    training step turned out to be in at batch 2.5.

    Arguments
    ---------
    model: SubwordLanguageModel
        Already loaded and in eval mode. Put in eval mode here too,
        rather than trusted: this project has paid 0.96 points of WER for
        a prediction path that silently trained.
    tokeniser: BpeTokeniser
        The one the model was trained with. Its vocabulary decides the
        indices and a checkpoint is valid only while they stay put.
    device: torch.device
        Where to score. The CPU is the default because a decode shard is
        a forked process and eight of them cannot each hold a CUDA
        context.
    batch_size: int
        Sequences a forward pass.
    name: str
        What to call the model in a log line.
    """

    def __init__(
        self,
        model: "SubwordLanguageModel",
        tokeniser,
        device: Optional["torch.device"] = None,
        batch_size: int = 64,
        name: str = "a subword language model",
    ) -> None:
        self.model = model
        self.tokeniser = tokeniser
        self.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.batch_size = batch_size
        self.name = name
        self._costs: dict = {}
        self._word_costs: dict = {}
        self._refused: set = set()

    def describe(self) -> str:
        return self.name

    def prepare(self, sequences) -> None:
        """
        Price every sequence in batches, longest-first within a batch.

        **Sorted by length so the padding is cheap**: a batch holding one
        long sequence and sixty-three short ones pays for the long one
        sixty-four times, and the n-best lists of one utterance differ in
        length by a word or two while those of different utterances
        differ by a factor of ten.
        """
        self.model.eval()
        self.model.to(self.device)
        self._costs = {}
        self._word_costs = {}
        self._refused = set()

        encoded = []
        for sequence in sequences:
            try:
                tokens, spans = encode_for_lm_spans(self.tokeniser, sequence)
            except KeyError:
                # A character outside the alphabet. Recorded rather than
                # raised here, so one impossible hypothesis does not stop
                # the shard: `weight` raises for this sequence alone and
                # the rescorer leaves that utterance as the decode had
                # it.
                self._refused.add(tuple(sequence))
                continue
            if len(tokens) > self.model.n_ctx:
                # **Too long to price, rather than priced wrong.**
                # Truncating would price a different sentence and the
                # rescorer would rank it against ones priced whole.
                self._refused.add(tuple(sequence))
                continue
            encoded.append((tuple(sequence), tokens, spans))

        encoded.sort(key=lambda triple: len(triple[1]))
        for start in range(0, len(encoded), self.batch_size):
            chunk = encoded[start : start + self.batch_size]
            width = max(len(tokens) for _, tokens, _ in chunk)
            batch = torch.full(
                (len(chunk), width), PAD, dtype=torch.long, device=self.device
            )
            lengths = torch.empty(len(chunk), dtype=torch.long, device=self.device)
            for row, (_, tokens, _) in enumerate(chunk):
                batch[row, : len(tokens)] = torch.tensor(
                    tokens, dtype=torch.long, device=self.device
                )
                lengths[row] = len(tokens)
            # **The per-token costs, with the sentence cost as their
            # sum.** `sequence_costs` is `token_logprobs` summed and
            # negated, so taking the row sum here is that figure rather
            # than something close to it -- which is what lets the
            # per-word decomposition be gated against every sentence
            # reading already on record.
            with torch.no_grad():
                per_token = -self.model.token_logprobs(batch, lengths)
            totals = per_token.sum(dim=1).tolist()
            per_token = per_token.tolist()
            for (sequence, _, spans), cost, row in zip(chunk, totals, per_token):
                self._costs[sequence] = cost
                self._word_costs[sequence] = _group_by_word(row, spans)

        if self._refused:
            logging.info(
                "%s cannot price %d of %d sequences: a character outside "
                "its alphabet, or more pieces than its %d-position context",
                self.name,
                len(self._refused),
                len(sequences),
                self.model.n_ctx,
            )

    def weight(self, words) -> float:
        """
        The prepared cost.

        Raises
        ------
        KeyError
            For a sequence the model cannot price, and for one `prepare`
            was never told about -- the second being a caller error
            rather than a vocabulary one, and loud for that reason.
        """
        key = tuple(words)
        if key in self._refused:
            raise KeyError(f"{key!r} cannot be priced by {self.name}")
        if key not in self._costs:
            raise KeyError(
                f"{key!r} was not given to prepare, so it has no price; "
                f"a neural scorer batches what it is asked about in "
                f"advance and cannot answer for anything else"
            )
        return self._costs[key]

    def word_costs(self, words) -> List[float]:
        """
        The prepared cost, one term per word plus `</s>`.

        **Exact rather than apportioned.** A word's pieces are a
        contiguous block of `encode`'s output, so the product of their
        conditional probabilities *is* the word's probability given the
        words before it -- see `encode_for_lm_spans`. The terms sum to
        `weight`'s answer by construction, since both come from one
        `token_logprobs` call.

        Raises
        ------
        KeyError
            On the same two conditions `weight` raises on, and for the
            same reasons.
        """
        key = tuple(words)
        if key in self._refused:
            raise KeyError(f"{key!r} cannot be priced by {self.name}")
        if key not in self._word_costs:
            raise KeyError(
                f"{key!r} was not given to prepare, so it has no price; "
                f"a neural scorer batches what it is asked about in "
                f"advance and cannot answer for anything else"
            )
        return list(self._word_costs[key])


def _group_by_word(costs: List[float], spans: List[int]) -> List[float]:
    """
    Per-token costs as one per word, with `</s>` its own last term.

    Arguments
    ---------
    costs: List[float]
        One row of `token_logprobs`, negated: position `t` is the cost
        of token `t + 1`, so the pieces come first and `</s>` after
        them, with nought past the sequence's own length.
    spans: List[int]
        How many pieces each word contributed, in order.

    Returns
    -------
    List[float]
        `len(spans) + 1` costs. The last is `</s>`'s alone, because the
        model it is mixed against predicts an end of its own and the two
        must line up position for position -- folding it into the final
        word would mix a word against a word-and-an-end.
    """
    grouped = []
    at = 0
    for span in spans:
        grouped.append(sum(costs[at : at + span]))
        at += span
    # `at` is now the piece count, and the next position is `</s>`.
    grouped.append(costs[at])
    return grouped


def load_scorer(
    path,
    device: Optional["torch.device"] = None,
    batch_size: int = 64,
) -> NeuralScorer:
    """
    Rebuild a scorer from a checkpoint `run/train_lm.py` wrote.

    **The checkpoint is self-contained, and that is the point.** It
    carries the tokeniser's merges and alphabet beside the weights and
    the shape, so nothing here has to be told how the model was built or
    which text it was learned from. A piece's index is a row of the
    embedding: a model paired with a tokeniser learned from a different
    sample reads one piece as another, silently, and reports a plausible
    perplexity for nothing. The same reason `k2/tokens.txt` is read and
    never recomputed.

    Arguments
    ---------
    path: Path or str
        The checkpoint.
    device: Optional[torch.device]
        Where to score. The CPU by default, because a decode shard is a
        forked process.
    batch_size: int
        Sequences a forward pass.

    Returns
    -------
    NeuralScorer
        Ready to `prepare`.

    Raises
    ------
    KeyError
        If the checkpoint is missing a section, which is what a model
        saved by something else looks like.
    """
    from BenNevis.lm.subword import BpeTokeniser

    saved = torch.load(str(path), map_location="cpu", weights_only=False)
    for section in ("MODEL_STATE", "SHAPE", "TOKENISER"):
        if section not in saved:
            raise KeyError(
                f"{path} has no {section!r}; it does not look like a "
                f"language model this project wrote"
            )
    tokeniser = BpeTokeniser(
        [tuple(pair) for pair in saved["TOKENISER"]["merges"]],
        alphabet=set(saved["TOKENISER"]["alphabet"]),
    )
    model = SubwordLanguageModel(**saved["SHAPE"])
    model.load_state_dict(saved["MODEL_STATE"])
    steps = saved.get("STEPS")
    return NeuralScorer(
        model=model,
        tokeniser=tokeniser,
        device=device,
        batch_size=batch_size,
        # Named so a log line says which model priced a WER, the way the
        # ledger records which grammar an anchor was measured at.
        name=(
            f"a subword language model from {path}"
            + (f", {steps} steps" if steps is not None else "")
        ),
    )
