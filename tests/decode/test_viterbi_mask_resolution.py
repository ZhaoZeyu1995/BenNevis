"""
How many times the search resolves a boolean mask.

**Why this is a test and not a note.** Profiling the shipped decoder on a
graph with the real one's shape put `aten::nonzero` at **42.1% of the
whole decode**, more than any arithmetic in it, at 12.5 calls a frame.
The cause is that `tensor[mask]` resolves the mask afresh for every
tensor it is applied to, and this search applies each of its four masks
-- `alive`, `is_best`, `chosen` and `keep` -- to three or four tensors.
Resolving each once and gathering with `index_select` took the search to
**1.70x** with the costs, the words and the arc counters bit-identical.

Correctness is already gated, by the 293-graph oracle in
`test_viterbi.py`: the arrays and their order are the same either way, so
this change cannot move a word. What is *not* otherwise gated is the
property that pays for it, and a regression would be silent -- a
`tensor[mask]` reintroduced anywhere on the frame loop costs time and
changes no answer, so every other test would stay green.

So this counts the calls during a real decode rather than reading the
source. A textual test would pass against a mask resolved through a
different spelling, and would fail against a rewrite that is faster.

**It counts them with the profiler, and the first version of this test
could not fail because it did not.** `tensor[mask]` does not call
`torch.nonzero`; it reaches `aten::nonzero` inside the C++ indexing
kernel, which a Python replacement of `torch.nonzero` never sees. So a
monkeypatched counter measured only the *explicit* calls -- it read
identically under two mutations that reinstated mask indexing, and the
old code, which made no explicit call at all, would have scored **lower**
and passed the budget trivially. Measured with the profiler the same
mutations read 12.88 and 8.88 a frame against 6.88. One more for
CLAUDE.md's collection of tests that could not fail.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import random

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")

pytestmark = pytest.mark.k2

from BenNevis.decode.viterbi import SearchGraph, ViterbiDecoder  # noqa: E402

#: Calls a frame the search is allowed. Measured on this graph at
#: **6.88** as it stands; reinstating mask indexing on `alive` reads
#: **12.88** and on `_close`'s `chosen` **8.88**. So the bound sits above
#: what the search does and below both regressions -- a rewrite that
#: resolves fewer masks still passes, and one that resolves each mask per
#: tensor does not.
BUDGET = 8.0


def flower(seed=11, states=900, tokens=40, hub_every=30, fan=60):
    """
    A graph whose hub states carry many arcs over **few** labels.

    That is what makes label factoring produce groups, and so what makes
    the search have any non-emitting arcs at all -- on mini-librispeech
    366 word-boundary states hold 52.5% of 43 million arcs. A generator
    spreading a hub's arcs over every label produces no groups, and then
    `_close` never runs and half of what this test measures is absent.
    """
    rng = random.Random(seed)
    hub_labels = list(range(1, 5))
    lines = []
    for state in range(states - 1):
        if state % hub_every == 0:
            for _ in range(fan):
                lines.append(
                    f"{state} {rng.randrange(states - 1)} "
                    f"{rng.choice(hub_labels)} {rng.randrange(1, 20)} "
                    f"{round(rng.random() * 3, 3)}"
                )
        else:
            for _ in range(3):
                lines.append(
                    f"{state} {rng.randrange(states - 1)} "
                    f"{rng.randrange(tokens)} {rng.randrange(1, 20)} "
                    f"{round(rng.random() * 3, 3)}"
                )
        if state % 20 == 0:
            lines.append(f"{state} {round(rng.random() * 2, 3)}")
    lines.append(f"{states - 1} 0.0")
    return (
        k2.arc_sort(k2.Fsa.from_openfst("\n".join(lines) + "\n", acceptor=False)),
        tokens,
    )


@pytest.fixture(scope="module")
def graph_and_tokens():
    fsa, tokens = flower()
    return SearchGraph.from_fsa(fsa, factor_threshold=8), tokens


def decode_counting(graph, tokens, frames=40):
    """
    Decode once under the profiler, and return how many `aten::nonzero`
    calls it made along with the decoder -- so a caller can assert both
    that the search was cheap and that it still answered.

    The profiler rather than a replaced `torch.nonzero`: see the module
    docstring for why the latter cannot see what this is about.
    """
    import torch.profiler as profiler

    torch.manual_seed(3)
    log_probs = (torch.randn(frames, tokens + 1) * 0.6).log_softmax(-1)
    decoder = ViterbiDecoder(graph, beam=24.0, max_active=500, closure_beam=24.0)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU]) as recorded:
        words = decoder.decode(log_probs)
    calls = sum(
        event.count for event in recorded.key_averages() if event.key == "aten::nonzero"
    )
    return calls, decoder, words


class TestTheSearchResolvesEachMaskOnce:
    def test_the_graph_exercises_both_passes(self, graph_and_tokens):
        """
        The premise, asserted so it cannot quietly stop holding. With no
        non-emitting arcs `_close` never runs, and a budget met by a
        search doing half the work would mean nothing -- the same reason
        the prefix rejection test had to make its prefix reachable.
        """
        graph, _ = graph_and_tokens
        assert graph.num_emitting_arcs > 0
        assert graph.num_non_emitting_arcs > 0, (
            "label factoring produced no groups, so this graph has no "
            "non-emitting arcs and does not exercise the closure"
        )

    def test_it_decodes_the_graph_at_all(self, graph_and_tokens):
        """
        A search that broke early would resolve very few masks and pass
        the budget below for the wrong reason.
        """
        graph, tokens = graph_and_tokens
        _, decoder, _ = decode_counting(graph, tokens)
        assert decoder.counters["frames"] >= 30, (
            "the search stopped early, so the call count below is not "
            "about a full decode"
        )
        assert decoder.counters["non_emitting"] > 0
        assert decoder.best_cost is not None

    def test_it_stays_within_the_mask_budget(self, graph_and_tokens):
        """
        **The property that is worth 1.70x.** Each of the four masks is
        resolved once and gathered with `index_select`; applying one to
        three or four tensors instead would roughly double this.
        """
        graph, tokens = graph_and_tokens
        calls, decoder, _ = decode_counting(graph, tokens)
        frames = decoder.counters["frames"]
        per_frame = calls / frames
        assert per_frame <= BUDGET, (
            f"the search resolved {per_frame:.1f} boolean masks a frame "
            f"against a budget of {BUDGET}; `tensor[mask]` resolves the "
            f"mask once per tensor, so this is what a reintroduced mask "
            f"index costs -- and it changes no answer, so nothing else "
            f"fails"
        )

    def test_the_budget_would_catch_the_old_shape(self, graph_and_tokens):
        """
        A budget no implementation could exceed is not a budget. The
        two mutations that reinstate mask indexing read 12.88 and 8.88 a
        frame, so the bound has to sit below the smaller of them -- this
        asserts the arithmetic rather than trusting the comment.
        """
        assert BUDGET < 8.88
        graph, tokens = graph_and_tokens
        calls, decoder, _ = decode_counting(graph, tokens)
        assert calls > 0, "nothing was counted, so the budget is vacuous"
