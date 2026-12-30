"""
The denominator with a phone n-gram, against an exhaustive sum.

Tier 2.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import itertools
import math

import pytest

torch = pytest.importorskip("torch")
k2 = pytest.importorskip("k2")

from BenNevis.core.losses import GraphLoss  # noqa: E402
from BenNevis.lm.phone import build_phone_lm_text, expected_counts  # noqa: E402

pytestmark = pytest.mark.k2

FRAMES = 6
WORD_IDS = [[1, 2], [2, 2], [3]]
PHONES = {"<eps>": 0, "a": 1, "b": 2, "c": 3}
PRONS = {"A": [("a",)], "B": [("b",)], "C": [("c",)]}
TEXT = [["A", "B"], ["B", "B"], ["C"], ["B", "A", "C"]]


@pytest.fixture
def den_lm(tmp_path):
    counts = expected_counts(TEXT, PRONS, 3, 0.0, "SIL", "A")
    path = tmp_path / "phone_lm.txt"
    path.write_text(build_phone_lm_text(counts, PHONES))
    return str(path)


def inputs():
    torch.manual_seed(0)
    logits = torch.randn(3, FRAMES, 4, dtype=torch.float32, requires_grad=True)
    lens = torch.tensor([FRAMES, FRAMES - 1, FRAMES - 2], dtype=torch.int32)
    return logits, lens


def lm_cost(path, phones):
    """The n-gram's cost of a phone sequence, or None if it has none."""
    arcs, finals = {}, {}
    for line in open(path):
        fields = line.split()
        if len(fields) == 2:
            finals[int(fields[0])] = float(fields[1])
        else:
            arcs[int(fields[0]), int(fields[2])] = int(fields[1]), float(fields[3])
    state, total = 0, 0.0
    for phone in phones:
        if (state, phone) not in arcs:
            return None
        state, cost = arcs[state, phone]
        total += cost
    return total + finals[state] if state in finals else None


def exhaustive_denominator(path, log_probs):
    """-log of the summed probability over every token sequence."""
    terms = []
    for tokens in itertools.product(range(4), repeat=len(log_probs)):
        phones = [t for t, _ in itertools.groupby(tokens) if t != 0]
        cost = lm_cost(path, phones)
        if cost is not None:
            terms.append(sum(log_probs[i, t] for i, t in enumerate(tokens)) - cost)
    return -torch.stack(terms).logsumexp(0)


def test_the_denominator_is_the_sum_over_every_token_sequence(lang, den_lm):
    logits, lens = inputs()
    log_probs = logits.log_softmax(-1)
    mmi = GraphLoss(lang, reduction="none", output_beam=100.0, den_lm=den_lm)
    ctc = GraphLoss(lang, reduction="none", output_beam=100.0, use_den=False)
    got = mmi(log_probs, lens, WORD_IDS)

    dens = [
        exhaustive_denominator(den_lm, log_probs[i, :n])
        for i, n in enumerate(lens.tolist())
    ]
    want = ctc(log_probs, lens, WORD_IDS) - torch.stack(dens)
    assert torch.allclose(got, want, atol=1e-4)

    # And the gradient, which is what training uses.
    got_grad = torch.autograd.grad(got.sum(), logits, retain_graph=True)[0]
    want_grad = torch.autograd.grad(want.sum(), logits)[0]
    assert torch.allclose(got_grad, want_grad, atol=1e-4)
    assert got_grad.abs().max() > 1e-2


def test_the_loss_is_bounded_below_by_the_transcripts_lm_cost(lang, den_lm):
    """
    The numerator is one path of the denominator, so the loss is at least
    minus the n-gram's cost of it, and reaches that when the network is sure.
    """
    tokens = [[1, 1, 0, 2, 2, 0], [2, 0, 0, 2, 0, 0], [0, 3, 3, 0, 0, 0]]
    logits = 30.0 * torch.nn.functional.one_hot(torch.tensor(tokens), 4).float()
    lens = torch.full((3,), FRAMES, dtype=torch.int32)
    loss = GraphLoss(lang, reduction="none", den_lm=den_lm)
    floor = [-lm_cost(den_lm, phones) for phones in WORD_IDS]
    assert loss(logits.log_softmax(-1), lens, WORD_IDS).tolist() == pytest.approx(
        floor, abs=1e-3
    )
    noise, lens = inputs()
    noisy = loss(noise.log_softmax(-1), lens, WORD_IDS)
    assert all(a > b for a, b in zip(noisy.tolist(), floor))


def test_an_unseen_transcript_still_has_a_finite_loss(lang, den_lm):
    """Held-out validation readers say n-grams the training text lacks."""
    logits, lens = inputs()
    assert lm_cost(den_lm, [3, 3]) is None
    loss = GraphLoss(lang, reduction="none", den_lm=den_lm)
    values = loss(logits.log_softmax(-1), lens, [[3, 3], [1], [2]])
    assert all(math.isfinite(value) for value in values.tolist())


@pytest.mark.parametrize("name", ["2state", "3state-skip", "mmictc"])
def test_other_topologies_compose_with_it(lang_dir, den_lm, name):
    from BenNevis.core.lang import Lang
    from BenNevis.topos import build, spec

    tokens = build.build_tokens(
        spec.load(name), ["a", "b", "c"], with_eps=False, with_disambig=False
    )
    (lang_dir / "k2" / "tokens.txt").write_text(build.write_symbol_table(tokens))
    (lang_dir / "k2" / "topo.yaml").write_text(spec.spec_path(name).read_text())
    lang = Lang(str(lang_dir), load_topo=True, load_lexicon=True)
    log_probs = torch.randn(1, 20, lang.num_nn_output).log_softmax(-1)
    lens = torch.tensor([20], dtype=torch.int32)
    plain = GraphLoss(lang, reduction="none")(log_probs, lens, [[1, 2]])
    mmi = GraphLoss(lang, reduction="none", den_lm=den_lm)(log_probs, lens, [[1, 2]])
    # Fewer sequences, each dearer, so a smaller sum to divide by.
    assert mmi.item() < plain.item()


def test_it_is_refused_without_a_denominator(lang, den_lm):
    with pytest.raises(ValueError, match="denominator"):
        GraphLoss(lang, use_den=False, den_lm=den_lm)


def test_the_factorised_tdnn_learns_the_chain_topology(lang_dir, den_lm):
    """
    Kaldi's chain model in this project's parts: `TdnnfModel`, `mmictc`, which
    is one frame of a phone's first token and then any number of its second,
    and the n-gram denominator. It should reach the loss's lower bound on
    three utterances, with the constraint applied as `Trainer` does.
    """
    from BenNevis.core.lang import Lang
    from BenNevis.models.tdnnf import TdnnfModel
    from BenNevis.topos import spec

    tokens = ["<blk>"] + [f"{phone}_{half}" for phone in "abc" for half in (0, 1)]
    (lang_dir / "k2" / "tokens.txt").write_text(
        "".join(f"{token} {i}\n" for i, token in enumerate(tokens))
    )
    (lang_dir / "k2" / "topo.yaml").write_text(spec.spec_path("mmictc").read_text())
    lang = Lang(str(lang_dir), load_topo=True, load_lexicon=True)

    torch.manual_seed(0)
    model = TdnnfModel(8, len(tokens), dim=32, bottleneck=8, prefinal_dim=12)
    loss = GraphLoss(lang, reduction="none", den_lm=den_lm)
    feats, lens = torch.randn(3, 45, 8), torch.tensor([45, 40, 31])
    floor = torch.tensor([-lm_cost(den_lm, phones) for phones in WORD_IDS])
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gaps = []
    for _ in range(80):
        gap = (loss(*model(feats, lens), WORD_IDS) - floor).mean()
        optimiser.zero_grad()
        gap.backward()
        optimiser.step()
        model.after_update()
        gaps.append(gap.item())
    assert gaps[0] > 1.0
    assert -1e-3 < gaps[-1] < 0.05


def test_the_denominator_has_no_beam(lang, den_lm):
    """
    k2 cuts its beam when a lattice is too large, which flat outputs make, and
    a denominator that has lost paths rewards them for it. The first training
    from scratch failed so. A tiny beam is that failure on a small graph.
    """
    logits = torch.zeros(3, FRAMES, 4)
    lens = torch.full((3,), FRAMES, dtype=torch.int32)
    log_probs = logits.log_softmax(-1)
    want = exhaustive_denominator(den_lm, log_probs[0]).item()
    loss = GraphLoss(lang, reduction="none", output_beam=0.01, den_lm=den_lm)
    got = loss.compute_den(log_probs, lens, None)
    assert got.tolist() == pytest.approx([want] * 3, abs=1e-4)
