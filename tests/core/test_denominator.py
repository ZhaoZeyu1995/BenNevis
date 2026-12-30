"""
The exact denominator on its own. `test_mmi_loss.py` checks it as a loss,
against a sum over every token sequence.

Tier 1b.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import math

import pytest

torch = pytest.importorskip("torch")

from BenNevis.core.denominator import DenominatorGraph, total_score  # noqa: E402

pytestmark = pytest.mark.torch


def graph():
    """Labels 0 and 1 between two states, final only after a 1."""
    arcs = [[0, 0, 0], [0, 1, 1], [0, 1, 1], [1, 0, 0], [1, 2, -1]]
    probs = [0.5, 0.2, 0.3, 0.4, 0.7]
    return DenominatorGraph(torch.tensor(arcs), torch.tensor(probs).log(), 3)


def test_a_total_worked_by_hand():
    log_probs = torch.tensor([[[0.6, 0.4], [0.1, 0.9]]]).log()
    # 0 then 1 is the only sequence: a 1 has to be followed by a 0 or the end.
    want = 0.6 * 0.5 * 0.9 * (0.2 + 0.3) * 0.7
    got = total_score(log_probs, torch.tensor([2]), graph())
    assert got.item() == pytest.approx(math.log(want))


def test_the_gradient_is_the_true_one_with_mixed_lengths():
    torch.manual_seed(0)
    log_probs = torch.randn(3, 7, 2, dtype=torch.float64, requires_grad=True)
    lens = torch.tensor([7, 3, 5])
    assert torch.autograd.gradcheck(
        lambda x: total_score(x, lens, graph()), log_probs, atol=1e-6
    )


def test_padding_changes_nothing_and_gets_no_gradient():
    torch.manual_seed(0)
    log_probs = torch.randn(2, 9, 2, requires_grad=True)
    lens = torch.tensor([6, 4])
    total = total_score(log_probs, lens, graph())
    total.sum().backward()
    # One label a frame, so the occupancies of a real frame sum to one.
    real = torch.arange(9) < lens.unsqueeze(1)
    assert torch.allclose(log_probs.grad.sum(-1), real.float())
    for i, n in enumerate(lens.tolist()):
        alone = total_score(log_probs[i : i + 1, :n], lens[i : i + 1], graph())
        assert alone.item() == pytest.approx(total[i].item())


def test_a_long_confident_utterance_does_not_underflow():
    """2,000 frames at a probability near exp(-50) each is far below 1e-308."""
    log_probs = torch.full((1, 2000, 2), -50.0)
    got = total_score(log_probs, torch.tensor([2000]), graph())
    assert -110000 < got.item() < -100000


def test_an_impossible_utterance_has_no_gradient():
    log_probs = torch.zeros(1, 1, 2, requires_grad=True)
    only_zero = DenominatorGraph(
        torch.tensor([[0, 0, 0], [0, 1, 1], [1, 2, 1], [2, 3, -1]]), torch.zeros(4), 4
    )
    total = total_score(log_probs, torch.tensor([1]), only_zero)
    total.sum().backward()
    assert total.item() == -math.inf
    assert log_probs.grad.abs().sum() == 0


def test_an_arc_with_a_strange_label_is_refused():
    with pytest.raises(ValueError, match="final"):
        DenominatorGraph(torch.tensor([[0, 1, -2]]), torch.zeros(1), 2)
