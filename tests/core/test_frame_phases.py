"""
Starting training utterances at a random frame.

Tier 1b.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2027
"""

import pytest

torch = pytest.importorskip("torch")

from BenNevis.core.augment import shift_phase  # noqa: E402

pytestmark = pytest.mark.torch

LENGTHS = [7, 4, 1]


def batch():
    """Frame `t` of utterance `u` holds `100 * u + t`, and the padding -1."""
    x = torch.full((3, 7, 2), -1.0)
    for u, length in enumerate(LENGTHS):
        x[u, :length] = (100.0 * u + torch.arange(length))[:, None]
    return x


def test_every_phase_is_drawn_and_nothing_else_changes():
    torch.manual_seed(0)
    x, seen = batch(), set()
    for _ in range(60):
        y = shift_phase(x, torch.tensor(LENGTHS), 3)
        shifts = []
        for u, length in enumerate(LENGTHS):
            shift = int(y[u, 0, 0]) - 100 * u
            want = (torch.arange(length) + shift).clamp(max=length - 1) + 100.0 * u
            assert torch.equal(y[u, :length, 0], want)
            assert torch.equal(y[u, :length, 1], want)
            assert (y[u, length:] == -1).all()
            shifts.append(shift)
        seen.add(tuple(shifts))
    assert seen == {(a, b, 0) for a in range(3) for b in range(3)}
    assert torch.equal(x, batch())


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, x, lengths):
        self.seen.append(x.detach().clone())
        return (x * self.weight).log_softmax(-1), lengths


@pytest.mark.parametrize("phases", [1, 3])
def test_only_training_is_shifted(trainer_factory, make_batch, phases):
    model = Recorder()
    trainer = trainer_factory(model=model, frame_phases=phases)
    data = make_batch()
    for _ in range(10):
        trainer._train_batch(data)
    trained = model.seen[:]
    trainer._valid_batch(data)
    moved = [not torch.equal(x, data["feats"]) for x in trained]
    assert any(moved) == (phases > 1)
    assert torch.equal(model.seen[-1], data["feats"])


def test_no_phase_at_all_is_refused(trainer_factory):
    with pytest.raises(ValueError, match="frame_phases"):
        trainer_factory(frame_phases=0)
