"""
Tests for BenNevis.utils.nets.

`sinusoids` used to live in BenNevis/models/whisper.py, which imported the
`whisper` package at module scope. models/transformer.py imported it from
there, so the Transformer model could not be used without openai-whisper
installed -- for the sake of one positional-embedding function that has
nothing to do with Whisper. It lives here instead.

**That module is gone now**, so the import test below has stopped being a
record of a fixed defect and become a guard against the dependency coming
back: nothing in the package may import `whisper`, and an encoder that
reached for it would fail here rather than on a machine that happens not
to have it installed.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

torch = pytest.importorskip("torch")

from BenNevis.utils.nets import relative_sinusoids, sinusoids  # noqa: E402

pytestmark = pytest.mark.torch


class TestSinusoids:
    """Shape and value properties of the positional embedding table."""

    @pytest.mark.parametrize(
        "length,channels",
        [(4, 8), (1500, 512), (3000, 1024), (10000, 768)],
    )
    def test_shape(self, length, channels):
        assert sinusoids(length, channels).shape == (length, channels)

    def test_odd_channels_rejected(self):
        """Half the channels carry sines and half cosines, so even is required."""
        with pytest.raises(AssertionError):
            sinusoids(10, 7)

    def test_values_are_bounded(self):
        out = sinusoids(100, 64)
        assert out.min() >= -1.0
        assert out.max() <= 1.0

    def test_first_position_is_sin0_then_cos0(self):
        """At position 0 every sine is 0 and every cosine is 1."""
        out = sinusoids(8, 16)
        assert torch.allclose(out[0, :8], torch.zeros(8))
        assert torch.allclose(out[0, 8:], torch.ones(8))

    def test_halves_are_sin_and_cos_of_the_same_argument(self):
        """sin^2 + cos^2 == 1 channel-wise, which pins the layout convention."""
        out = sinusoids(32, 32)
        half = out.shape[1] // 2
        total = out[:, :half] ** 2 + out[:, half:] ** 2
        assert torch.allclose(total, torch.ones_like(total), atol=1e-6)

    def test_positions_are_distinct(self):
        """A positional embedding that repeats cannot encode position."""
        out = sinusoids(64, 64)
        assert len({tuple(row.tolist()) for row in out}) == 64

    def test_deterministic(self):
        assert torch.equal(sinusoids(16, 16), sinusoids(16, 16))

    def test_longer_table_extends_rather_than_rescales(self):
        """
        An encoder asking for a longer table to accept longer inputs gets the
        same embedding for the positions it already had, which only holds if
        row i does not depend on `length`. `TransformerModel`'s `n_ctx` is
        exactly that knob, so this is the property that makes raising it safe.
        """
        short, long = sinusoids(100, 64), sinusoids(10000, 64)
        assert torch.equal(short, long[:100])


class TestRelativeSinusoids:
    """
    The table the conformer's attention reads, over **signed** distances.

    The ordering is the part that matters and it is not a free choice:
    `ConformerRelativeAttention.shift` reads row `k` as the distance
    `length - 1 - k`, so a table built the other way round gives an encoder
    that has learned to look forwards where it means backwards -- a model
    that trains, scores a little worse, and raises nothing. These tests pin
    the convention at the table so that the shift's tests can be about the
    shift.
    """

    @pytest.mark.parametrize("length,channels", [(1, 4), (2, 8), (5, 16), (1600, 256)])
    def test_shape_is_two_sided(self, length, channels):
        # `2 * length - 1` distances: `length - 1` forwards, `length - 1`
        # backwards, and zero.
        assert relative_sinusoids(length, channels).shape == (
            2 * length - 1,
            channels,
        )

    def test_the_middle_row_is_distance_zero(self):
        """
        And distance zero must be `sinusoids`' own first row, because the
        two tables are the same basis -- a conformer and a transformer
        disagreeing about what "no displacement" encodes would be a
        difference nobody chose.
        """
        table = relative_sinusoids(5, 8)
        assert torch.equal(table[4], sinusoids(1, 8)[0])

    def test_row_k_is_the_distance_length_minus_one_minus_k(self):
        """
        The convention, stated as the shift reads it. Checked through the
        sine half, which is odd in the distance and so identifies its sign;
        the cosine half cannot, being even.
        """
        length, channels = 6, 8
        table = relative_sinusoids(length, channels)
        half = channels // 2
        for k in range(2 * length - 1):
            distance = length - 1 - k
            # The same row, built from a one-sided table at |distance| and
            # negated in the sine half when the distance is negative.
            one_sided = sinusoids(abs(distance) + 1, channels)[abs(distance)]
            expected_sin = one_sided[:half] * (1.0 if distance >= 0 else -1.0)
            assert torch.allclose(table[k, :half], expected_sin, atol=1e-6)
            assert torch.allclose(table[k, half:], one_sided[half:], atol=1e-6)

    def test_forwards_and_backwards_are_distinguishable(self):
        # Without this the encoder could not tell a neighbour before from a
        # neighbour after, which is most of what relative positions are for.
        table = relative_sinusoids(5, 8)
        assert not torch.allclose(table[3], table[5])

    def test_the_sine_half_is_odd_and_the_cosine_half_even(self):
        table = relative_sinusoids(5, 8)
        half = 4
        assert torch.allclose(table[3, :half], -table[5, :half], atol=1e-6)
        assert torch.allclose(table[3, half:], table[5, half:], atol=1e-6)

    def test_a_longer_table_extends_rather_than_rescales(self):
        """
        What makes `n_ctx` safe to raise, and what
        `RelativePositionalEncoding` relies on when it slices a batch's
        window out of the middle of the table.
        """
        narrow = relative_sinusoids(10, 16)
        wide = relative_sinusoids(100, 16)
        middle = 99
        assert torch.equal(narrow, wide[middle - 9 : middle + 10])

    def test_odd_channels_rejected(self):
        with pytest.raises(AssertionError):
            relative_sinusoids(4, 7)

    def test_a_zero_length_table_is_refused(self):
        # It would otherwise return an empty table and the attention would
        # fail far from here.
        with pytest.raises(AssertionError):
            relative_sinusoids(0, 8)

    def test_deterministic(self):
        assert torch.equal(relative_sinusoids(8, 8), relative_sinusoids(8, 8))


def test_transformer_does_not_require_the_whisper_package(import_without):
    """
    The Transformer model has no relationship to Whisper and must not inherit
    a dependency on it for the sake of one positional-embedding function.

    `openai-whisper` is no longer an extra of this project at all, so this is
    now the check that it does not come back by way of an import.
    """
    import_without("BenNevis.models.transformer", "whisper")
