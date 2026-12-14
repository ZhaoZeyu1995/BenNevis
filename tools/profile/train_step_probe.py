#!/usr/bin/env python3
"""
Where a *training step* goes, phase by phase, on the device that trains.

**This exists because two predictions made from `encoder_probe.py`'s
figures were wrong, in the same way and on the same day.** That probe
measured a forward and backward at **1,416 ms** on four CPU cores and
the conclusion drawn from it -- recorded in CLAUDE.md -- was that "the
encoder is nearly all of it, so anything that does not touch the encoder
cannot move a training run". On one T4 the same recipe's whole step
costs about **181 ms**, so everything that probe called rounding error
is an order of magnitude larger relative to the step in the lane that
now does the training. Two changes argued from that reading --
`no_sync` during accumulation and caching the denominator graph -- were
measured at **no speedup at all** against the commit before them, three
epochs each on two T4s.

So this probe does not time a component and reason about the rest. It
instruments the **shipped** `Trainer._train_batch` -- the real trainer,
the real `GraphLoss`, the real graph compilation -- by wrapping the
methods it calls, and reports the phases beside the step they came from
**with the unaccounted residual stated**. A phase table that does not
add up to the step is a probe that is lying about the step, which is
the failure mode `decoder_probe.py`'s fingerprint exists to prevent one
level down.

Phases, in the order a step meets them:

===================  ====================================================
`to_device`          the feature and length copies, `non_blocking`
`spec_augment`       the masks, when the recipe has them
`encoder`            the model's forward
`num_graph`          `Lang.compile_training_graph`, per batch by nature
`den_graph`          `GraphLoss.get_den_graph`, cached since #215
`intersect`          the dense FSA vector and `k2.intersect_dense`
`backward`           the backward pass, inside `no_sync` where it applies
`optimiser`          gradient clipping and the step, once a group
`reduce`             `all_reduce` plus `.item()`, a full device sync
===================  ====================================================

**Every phase is timed with the device synchronised on both sides**, or
on an accelerator the numbers would be the queue depth rather than the
work -- which is the same trap as reading a CUDA timing without an
event. The whole-step figure is taken the same way, so the residual is
honest.

What it will not tell you is a WER, and it changes no arithmetic: the
wrappers only time.

Usage
-----
    python3 tools/profile/train_step_probe.py \
        --recipe egs/mini_librispeech/asr \
        --lang-dir egs/mini_librispeech/asr/data/lang_ctc \
        --steps 30 --json step-cost.json

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# So the probe runs from anywhere without PYTHONPATH being set, which is
# what the recipes and the nightly rely on and a developer invoking this
# by path does not have.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.profile.encoder_probe import (  # noqa: E402
    build_encoder,
    mib,
    read_model_conf,
)

#: mini-librispeech's mean utterance is 11.85s, which at a 10ms frame
#: shift is this many frames. The same default as `encoder_probe.py`, so
#: one probe's rows are comparable with the other's.
DEFAULT_FRAMES = 1185

#: The recipe's `max_sum_dur` of 30 seconds against that mean utterance
#: gives about this many utterances a batch -- which is the number the
#: GPU is starved by, and so the one worth profiling at.
DEFAULT_BATCH = 2


def synchronise(device: torch.device) -> None:
    """
    Wait for the device, so a timing is work rather than queue depth.

    Arguments
    ---------
    device: torch.device
        The device the step runs on.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Phases:
    """
    Accumulated seconds per phase, and the wrappers that collect them.

    A dictionary rather than a class per phase, because what the caller
    does with these is print them in a table and divide by a step count.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def wrap(self, name: str, func):
        """
        Return `func` with its own elapsed time accumulated under `name`.

        Arguments
        ---------
        name: str
            The phase's name.
        func: Callable
            The method to time. Called with whatever it was called with.

        Returns
        -------
        wrapped: Callable
            The same function, timed.
        """

        def wrapped(*args, **kwargs):
            synchronise(self.device)
            started = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                synchronise(self.device)
                self.add(name, time.perf_counter() - started)

        return wrapped

    def add(self, name: str, seconds: float) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()


def instrument(trainer, loss_func, phases: Phases) -> None:
    """
    Wrap the methods one step calls, on the objects the step uses.

    **The shipped path, not a copy of it.** Timing a reimplementation
    would measure the reimplementation, which is how
    `tests/recipes/test_nightly_scores.py` came to lift the parsers out
    of the YAML rather than restate them.

    Arguments
    ---------
    trainer: Trainer
        The real trainer, already constructed.
    loss_func: GraphLoss
        Its loss, whose internals carry the graph work.
    phases: Phases
        Where the seconds go.
    """
    model = trainer.model
    trainer._compute_loss = phases.wrap("forward", trainer._compute_loss)
    trainer._mean_over_ranks = phases.wrap("reduce", trainer._mean_over_ranks)
    model.forward = phases.wrap("encoder", model.forward)
    if getattr(trainer, "spec_augment", None) is not None:
        trainer.spec_augment = phases.wrap("spec_augment", trainer.spec_augment)

    loss_func.get_num_graph = phases.wrap("num_graph", loss_func.get_num_graph)
    loss_func.get_den_graph = phases.wrap("den_graph", loss_func.get_den_graph)
    loss_func.get_dense_fsa = phases.wrap("dense_fsa", loss_func.get_dense_fsa)
    loss_func.compute = phases.wrap("intersect", loss_func.compute)

    for opt in trainer.optimizers:
        opt.step = phases.wrap("optimiser", opt.step)
    torch.nn.utils.clip_grad_norm_ = phases.wrap(
        "clip_grad", torch.nn.utils.clip_grad_norm_
    )


def timed_backward(phases: Phases):
    """
    `Tensor.backward` timed, as a context manager that puts it back.

    **The backward pass is most of a training step and there is no
    method on the trainer to wrap for it**: `_train_batch` calls
    `.backward()` on the loss, so the only seam is the tensor method
    itself. Patching it is acceptable in a probe and nowhere else, and
    it is restored on the way out -- without that, a probe imported
    into a test session would leave every later backward timed.

    Arguments
    ---------
    phases: Phases
        Where the seconds go.
    """
    import contextlib

    @contextlib.contextmanager
    def patched():
        original = torch.Tensor.backward

        def wrapper(self, *args, **kwargs):
            synchronise(phases.device)
            started = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                synchronise(phases.device)
                phases.add("backward", time.perf_counter() - started)

        torch.Tensor.backward = wrapper
        try:
            yield
        finally:
            torch.Tensor.backward = original

    return patched()


def make_batch(
    batch: int, frames: int, idim: int, word_ids: List[List[int]]
) -> Dict[str, Any]:
    """
    A batch shaped as `CollateFunc` produces one.

    Synthetic features rather than a corpus, because the shape is what
    decides the cost and a probe that needed 458MiB of audio could not
    be run on a developer machine at all. The *word ids* are real --
    they index the recipe's own lexicon -- because the numerator graph's
    size depends on them.
    """
    torch.manual_seed(0)
    return {
        "feats": torch.randn(batch, frames, idim),
        "feats_lens": torch.full((batch,), frames, dtype=torch.int32),
        "target_lengths": torch.tensor(
            [len(w) for w in word_ids[:batch]], dtype=torch.int32
        ),
        "word_ids": word_ids[:batch],
        "batch_size": batch,
    }


def real_word_ids(lang_dir: Path, batch: int, words: int) -> List[List[int]]:
    """
    Word ids the recipe's lexicon really pronounces.

    Taken from `words.txt`, skipping `<eps>`, the disambiguation symbol
    and the sentence boundaries -- an id the lexicon cannot pronounce
    makes `compile_training_graph` return an empty intersection, which
    would measure the graph work at zero and look like a fast probe.
    """
    table: List[int] = []
    skip = {"<eps>", "#0", "<s>", "</s>", "<UNK>"}
    for line in (lang_dir / "words.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] not in skip and not fields[0].startswith("#"):
            table.append(int(fields[1]))
    if not table:
        raise SystemExit(f"{lang_dir}/words.txt holds no usable words")
    # Deterministic and spread through the table, so the pronunciations
    # are a mix of lengths rather than the first N words of the alphabet.
    stride = max(1, len(table) // (batch * words))
    picked = table[::stride][: batch * words]
    return [picked[i * words : (i + 1) * words] for i in range(batch)]


def profile(
    recipe: Path,
    lang_dir: Path,
    device: torch.device,
    batch: int,
    frames: int,
    steps: int,
    warmup: int,
    accum: int,
    amp: bool = False,
) -> Dict[str, Any]:
    """
    Run `steps` shipped training steps and return the phase table.

    Returns
    -------
    row: Dict[str, Any]
        Milliseconds a step per phase, the whole step, and the residual.
    """
    import torch.distributed as dist

    from BenNevis.core.lang import Lang
    from BenNevis.core.losses import GraphLoss
    from BenNevis.core.trainer import Trainer

    # A real one-rank group, as `tests/core/conftest.py` builds: Trainer
    # reads the rank and world size in `__init__` and reduces losses.
    if not dist.is_initialized():
        store = dist.FileStore(str(Path(os.environ["BENNEVIS_PROBE_STORE"])), 1)
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)

    lang = Lang(str(lang_dir), load_topo=True, load_lexicon=True)
    conf = read_model_conf(recipe)
    # `num_nn_output` is the network's output width by definition --
    # the count of `k2/tokens.txt`, which is what a checkpoint is only
    # valid while it stays put.
    odim = lang.num_nn_output
    model = build_encoder(conf, idim=80, odim=odim)
    loss_func = GraphLoss(lang, use_den=False, reduction="mean")
    trainer = Trainer(
        model=model,
        optimizers=[torch.optim.AdamW(model.parameters(), lr=3e-4)],
        schedulers=[],
        loss_func=loss_func,
        exp_dir=str(Path(os.environ.get("BENNEVIS_PROBE_EXP", "/tmp/probe-exp"))),
        device=device,
        accum_grad_steps=accum,
        grad_max_norm=5.0,
        amp=amp,
    )

    word_ids = real_word_ids(lang_dir, batch, words=12)
    batch_dict = make_batch(batch, frames, 80, word_ids)

    phases = Phases(device)
    clip_before = torch.nn.utils.clip_grad_norm_
    instrument(trainer, loss_func, phases)
    try:
        with timed_backward(phases):
            for step in range(warmup):
                trainer.step = step
                trainer._train_batch(batch_dict)
            phases.reset()
            # **The peak is reset here, or a row inherits the largest
            # configuration run before it.**
            # `max_memory_allocated` is a high-water mark for the
            # process and never falls, so a sweep reported
            # 491/491/1402/1402/5003/5003 MiB over six
            # configurations -- each fp16 row exactly equal to the
            # fp32 row before it, which reads as 'mixed precision
            # changed nothing' and is in fact the previous row's
            # number. The AMP sweep of 14 December carries that
            # defect and its memory column should be ignored.
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            synchronise(device)
            started = time.perf_counter()
            for step in range(steps):
                trainer.step = step
                trainer._train_batch(batch_dict)
            synchronise(device)
            whole = time.perf_counter() - started
    finally:
        torch.nn.utils.clip_grad_norm_ = clip_before

    row: Dict[str, Any] = {
        "device": str(device),
        "amp": amp,
        "batch": batch,
        "frames": frames,
        "steps": steps,
        "accum_grad_steps": accum,
        "step_ms": round(1000 * whole / steps, 3),
    }
    # **`forward` contains the five phases below it**, so only the
    # top-level ones are summed -- adding a nested phase to the total
    # would make the table account for more than the step and the
    # residual come out negative, which is a subtler way of lying about
    # a step than leaving a phase out.
    top_level = ("forward", "backward", "optimiser", "clip_grad", "reduce")
    nested = (
        "spec_augment",
        "encoder",
        "num_graph",
        "den_graph",
        "dense_fsa",
        "intersect",
    )
    accounted = 0.0
    for name in top_level:
        if name in phases.totals:
            row[f"{name}_ms"] = round(1000 * phases.totals[name] / steps, 3)
            accounted += phases.totals[name]
    for name in nested:
        if name in phases.totals:
            row[f"{name}_ms"] = round(1000 * phases.totals[name] / steps, 3)
    row["unaccounted_ms"] = round(1000 * (whole - accounted) / steps, 3)
    row["unaccounted_share"] = round((whole - accounted) / whole, 3)
    if device.type == "cuda":
        row["peak_mib"] = mib(torch.cuda.max_memory_allocated(device))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        type=Path,
        default=REPO_ROOT / "egs" / "mini_librispeech" / "asr",
        help="the recipe whose model configuration to build",
    )
    parser.add_argument(
        "--lang-dir",
        type=Path,
        required=True,
        help="a prepared language directory, for the topology and lexicon",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, cuda:0, mps")
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[DEFAULT_BATCH],
        help="utterances a batch; the recipe's budget gives about 2",
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="steps run and discarded, so one-off allocation is not timed",
    )
    parser.add_argument("--accum-grad-steps", type=int, default=4)
    parser.add_argument(
        "--amp",
        choices=("off", "on", "both"),
        default="off",
        help=(
            "mixed precision for the encoder's forward pass. `both` runs "
            "each batch size twice and reports the ratio, which is the "
            "only form that measures it: the phase table does not split "
            "the backward between the encoder and k2, so what AMP reaches "
            "cannot be read off it -- an estimate from the forward alone "
            "understated it by a factor of several"
        ),
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    store = Path(os.environ.get("BENNEVIS_PROBE_STORE", "/tmp/bennevis-probe-store"))
    os.environ["BENNEVIS_PROBE_STORE"] = str(store)
    if store.exists():
        store.unlink()

    print(f"host: {platform.platform()}")
    print(f"torch {torch.__version__}, device {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(device)}")

    settings = {"off": [False], "on": [True], "both": [False, True]}[args.amp]
    plan = [(batch, amp) for batch in args.batches for amp in settings]

    rows: List[Dict[str, Any]] = []
    skip_above = None
    for batch, amp in plan:
        if skip_above is not None and batch > skip_above:
            continue
        try:
            row = profile(
                recipe=args.recipe,
                lang_dir=args.lang_dir,
                device=device,
                batch=batch,
                frames=args.frames,
                steps=args.steps,
                warmup=args.warmup,
                accum=args.accum_grad_steps,
                amp=amp,
            )
        except RuntimeError as error:
            # **A batch that does not fit is a reading, not a crash**, and
            # the larger ones are not attempted: the next size up is
            # dearer and a probe that spends its session confirming that
            # it also does not fit has learned nothing. The same rule
            # `tools/graph/determinize_probe.py` follows per semiring.
            # Recorded per setting rather than per size, because mixed
            # precision changes what fits -- a batch that fails in fp32
            # may succeed in fp16, which is itself worth knowing.
            if "out of memory" not in str(error).lower():
                raise
            rows.append({"batch": batch, "amp": amp, "error": "out of memory"})
            print(json.dumps(rows[-1]), flush=True)
            if args.json:
                args.json.write_text(json.dumps(rows, indent=2))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            skip_above = batch
            continue
        rows.append(row)
        # Printed and written as each finishes rather than at the end:
        # three measurements in this project have been lost to a job
        # that died with its results only in a log.
        print(json.dumps(row), flush=True)
        if args.json:
            args.json.write_text(json.dumps(rows, indent=2))

    if args.amp == "both":
        print("\nbatch   step off    step on   amp speedup")
        for batch in args.batches:
            pair = [r for r in rows if r.get("batch") == batch and "step_ms" in r]
            if len(pair) == 2:
                off = next(r for r in pair if not r["amp"])["step_ms"]
                on = next(r for r in pair if r["amp"])["step_ms"]
                print(f"{batch:>5}  {off:>9.1f}  {on:>9.1f}  {off / on:>11.2f}x")

    # The per-utterance cost is what decides whether a bigger batch is
    # worth having, and dividing the step by the batch in one's head is
    # how a 4.4x-for-4x reading gets mistaken for compute scaling.
    usable = [r for r in rows if "step_ms" in r and not r.get("amp")]
    if len(usable) > 1:
        print("\nbatch  step_ms  per_utterance_ms  speedup_per_utterance")
        base = usable[0]["step_ms"] / usable[0]["batch"]
        for r in usable:
            each = r["step_ms"] / r["batch"]
            print(
                f"{r['batch']:>5}  {r['step_ms']:>7.1f}  {each:>16.1f}  "
                f"{base / each:>21.2f}x"
            )


if __name__ == "__main__":
    main()
