"""
Where a decoding frame's time goes, and whether a change moved it.

**Why this exists.** Every figure in `CLAUDE.md` for this search came
either from a five-hour recipe run or from calibrated synthetic
acoustics, and the synthetic ones were optimistic by 2.5 to 4x. What was
missing was something between: an instrument that runs the real
`ViterbiDecoder` over a graph with the real one's *shape*, in seconds, on
a developer machine, and prints both a timing and a **fingerprint** -- the
best cost and the word sequence -- so that a change can be shown to have
moved the time and not the answer.

It is what found the thing it was written for. Profiling the shipped
search put `aten::nonzero` at **42.1% of the whole decode**, more than
any arithmetic in it, because `tensor[mask]` resolves the mask afresh for
every tensor it is applied to and this search applies each of its four
masks to three or four. Resolving each once gave **1.70x** with the costs,
the words and the arc counters bit-identical.

**The graph's shape is the whole design.** mini-librispeech's `TLG` has
366 word-boundary states holding 52.5% of its 43 million arcs, state 0
carrying 208,941 arcs over 106 distinct labels. That is the flower, and
it is what label factoring turns into one emitting arc plus a group of
non-emitting residuals -- so a generator that spreads a hub's arcs over
*every* label produces no groups, no non-emitting arcs at all, and leaves
the closure entirely unexercised. The first version of this probe did
exactly that and measured half the search while looking right.

**Read the ratio, never the absolute.** This runs on whatever machine
invokes it, at a graph two orders of magnitude smaller than the real one,
on synthetic posteriors. What transfers is the proportion between two
runs of the same probe; the seconds do not. The flat sharpness is the
regime that matters, because a 47% WER model has flat posteriors by
construction and the search costs 11x more as they flatten.

Usage
-----
    PYTHONPATH=. python3 tools/profile/decoder_probe.py > before.json
    # make a change
    PYTHONPATH=. python3 tools/profile/decoder_probe.py > after.json
    PYTHONPATH=. python3 tools/profile/decoder_probe.py --compare \
        before.json after.json

The comparison is what should be read: it reports the speedup per regime
and **fails** when any best cost, word sequence or arc counter moved,
because a decoder change that moves an answer is a different change from
the one being measured.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import json
import random
import sys
import time


def _torch():
    """
    torch, with one thread, imported on use rather than at the top.

    **`--compare` is pure arithmetic over two JSON files and must not
    need torch or k2 to run.** Importing them here made the comparison
    unusable in tier 1 -- which installs neither -- and so made the
    tests of it tier 2, for a code path that reads two dicts. It also
    broke tier 1 outright, by way of a test that drives this file as a
    subprocess: the module-level import failed before `--compare` was
    reached.

    One thread, because a timing taken with torch free to choose its own
    count is not comparable between runs, and `viterbi.py` pins one
    thread per shard in production for the same reason -- four threads
    measured 1.44x where four processes were 3.3x.
    """
    import torch

    torch.set_num_threads(1)
    return torch


def build(seed=7, states=30_000, tokens=364, hub_every=100):
    """
    A graph with the real one's *shape*, which is what decides the cost.

    mini-librispeech's `TLG` has 366 word-boundary states holding 52.5%
    of its 43 million arcs, state 0 carrying 208,941 arcs over 106
    distinct labels -- 1,950 parallel arcs a label. That is the flower,
    and it is what label factoring turns into one emitting arc plus a
    group of non-emitting residuals. A generator that spreads a hub's
    arcs over *all* the labels produces no groups at all and so no
    non-emitting arcs, which leaves `_close` -- the pass the closure beam
    exists for -- entirely unexercised.

    So hubs here carry many arcs over **few** labels.
    """
    import k2

    rng = random.Random(seed)
    lines = []
    hub_labels = list(range(1, 25))
    for s in range(states - 1):
        if s % hub_every == 0:
            for _ in range(400):
                lines.append(
                    f"{s} {rng.randrange(states - 1)} {rng.choice(hub_labels)} "
                    f"{rng.randrange(1, 200)} {round(rng.random() * 3, 3)}"
                )
        else:
            for _ in range(3):
                lines.append(
                    f"{s} {rng.randrange(states - 1)} {rng.randrange(tokens)} "
                    f"{rng.randrange(1, 200)} {round(rng.random() * 3, 3)}"
                )
        if s % 50 == 0:
            lines.append(f"{s} {round(rng.random() * 2, 3)}")
    lines.append(f"{states-1} 0.0")
    return (
        k2.arc_sort(k2.Fsa.from_openfst("\n".join(lines) + "\n", acceptor=False)),
        tokens,
    )


def profile_ops(graph, tokens, frames=150, sharpness=0.6, top=14):
    """
    The op-level breakdown, which is what says *where* a frame goes.

    Printed to stderr rather than into the JSON, because it is a reading
    for a person and the JSON is for the comparison.
    """
    import torch.profiler as profiler

    torch = _torch()
    from BenNevis.decode.viterbi import ViterbiDecoder

    torch.manual_seed(11)
    log_probs = (torch.randn(frames, tokens + 1) * sharpness).log_softmax(-1)
    ViterbiDecoder(graph, beam=24.0, max_active=5000, closure_beam=24.0).decode(
        log_probs[:5]
    )
    decoder = ViterbiDecoder(graph, beam=24.0, max_active=5000, closure_beam=24.0)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU]) as recorded:
        decoder.decode(log_probs)
    events = recorded.key_averages()
    total = sum(event.self_cpu_time_total for event in events) or 1
    seen = max(decoder.counters["frames"], 1)
    print(f"\nop breakdown, {total / 1000:.0f} ms over {seen} frames:", file=sys.stderr)
    for event in sorted(events, key=lambda e: -e.self_cpu_time_total)[:top]:
        print(
            f"  {event.key:<28} {event.self_cpu_time_total / 1000:7.1f} ms "
            f"{event.count / seen:6.1f}/frame "
            f"{event.self_cpu_time_total / total * 100:5.1f}%",
            file=sys.stderr,
        )


def compare(before_path, after_path):
    """
    Report the speedup and refuse a change that moved an answer.

    Returns
    -------
    int
        0 when every fingerprint matched, 1 otherwise.
    """
    with open(before_path, "r", encoding="utf-8") as handle:
        before = json.load(handle)
    with open(after_path, "r", encoding="utf-8") as handle:
        after = json.load(handle)
    moved = []
    for old, new in zip(before["runs"], after["runs"]):
        for field in ("best_cost", "words", "emitting", "non_emitting", "frames"):
            if old[field] != new[field]:
                moved.append(f"sharpness {old['sharpness']}: {field} moved")
        print(
            f"sharpness {old['sharpness']}: "
            f"{old['ms_per_frame']:.4f} -> {new['ms_per_frame']:.4f} ms a frame "
            f"= {old['ms_per_frame'] / max(new['ms_per_frame'], 1e-9):.3f}x"
        )
    total_before = sum(run["ms"] for run in before["runs"])
    total_after = sum(run["ms"] for run in after["runs"])
    print(
        f"TOTAL {total_before:.1f} -> {total_after:.1f} ms = "
        f"{total_before / max(total_after, 1e-9):.3f}x"
    )
    if moved:
        print("\nthe answer MOVED, so this is not a like-for-like timing:")
        for line in moved:
            print(f"  {line}")
        return 1
    print("bit-identical: every cost, word sequence and arc counter matched")
    return 0


def main():
    if "--compare" in sys.argv:
        at = sys.argv.index("--compare")
        return compare(sys.argv[at + 1], sys.argv[at + 2])
    torch = _torch()
    from BenNevis.decode.viterbi import SearchGraph, ViterbiDecoder

    fsa, tokens = build()
    g = SearchGraph.from_fsa(fsa, factor_threshold=8)
    out = {
        "arcs": int(fsa.num_arcs),
        "emitting": g.num_emitting_arcs,
        "non_emitting": g.num_non_emitting_arcs,
        "runs": [],
    }

    # several utterances at several sharpnesses: flat posteriors are our
    # real regime, peaked ones exercise the closure differently
    for sharp in (0.6, 2.0, 6.0):
        torch.manual_seed(11)
        lp = (torch.randn(150, tokens + 1) * sharp).log_softmax(-1)
        d = ViterbiDecoder(g, beam=24.0, max_active=5000, closure_beam=24.0)
        d.decode(lp[:5])  # warm
        d = ViterbiDecoder(g, beam=24.0, max_active=5000, closure_beam=24.0)
        t = time.perf_counter()
        words = d.decode(lp)
        wall = time.perf_counter() - t
        out["runs"].append(
            {
                "sharpness": sharp,
                "ms": round(wall * 1000, 1),
                "frames": d.counters["frames"],
                "ms_per_frame": round(wall / max(d.counters["frames"], 1) * 1000, 4),
                "emitting": d.counters["emitting"],
                "non_emitting": d.counters["non_emitting"],
                "rounds": d.counters["rounds"],
                "best_cost": None if d.best_cost is None else round(d.best_cost, 10),
                "words": words,
            }
        )
    json.dump(out, sys.stdout, indent=1)
    print()
    if "--ops" in sys.argv:
        profile_ops(g, tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
