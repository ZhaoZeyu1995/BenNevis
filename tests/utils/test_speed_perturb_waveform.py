"""
The resampling itself, which is the half that needs torch.

`sox speed X` reinterprets the sample rate as `X * rate` and resamples
back, so the audio changes duration **and pitch** together -- that is the
augmentation of Ko et al. (2015) rather than a side effect, and a
"tempo"-style change that preserved pitch would be a different experiment.
These tests pin that arithmetic, the identity case, and the scale.

**Bit-equivalence with Kaldi is not claimed and is not achievable**: sox's
resampler and torchaudio's are different filter designs, the same situation
as the filterbank, where CLAUDE.md's rule is to state the tolerance rather
than chase bits. What is checked is the definition -- the sample counts --
and the identity, which must be exact or the unperturbed third of the data
would go through a filter and move the baseline for nothing.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from BenNevis.utils.perturb import PerturbError, speed_perturb  # noqa: E402

pytestmark = pytest.mark.torch

RATE = 16000


def waveform(seconds=1.0, rate=RATE, dtype=torch.int16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    samples = torch.randn(int(rate * seconds), generator=generator) * 3000
    return samples.to(dtype) if dtype != torch.float32 else samples


class TestItMatchesSoxDefinition:
    @pytest.mark.parametrize("factor", [0.9, 1.1, 0.5, 2.0])
    def test_the_sample_count_is_the_duration_divided_by_the_factor(self, factor):
        # Slower means longer: at 0.9 the audio takes 1/0.9 as long.
        x = waveform()
        y = speed_perturb(x, RATE, factor)
        assert y.shape[-1] == pytest.approx(round(RATE / factor), abs=1)

    def test_above_one_is_shorter_and_below_one_is_longer(self):
        x = waveform()
        assert speed_perturb(x, RATE, 1.1).shape[-1] < x.shape[-1]
        assert speed_perturb(x, RATE, 0.9).shape[-1] > x.shape[-1]

    def test_the_rate_is_not_changed(self):
        """
        The resampled waveform is still at the original rate -- that is
        what makes it *speed* rather than a relabelled sample rate, and
        the filterbank is given the same `--sample-frequency` for all
        three copies.
        """
        x = waveform(seconds=0.5)
        y = speed_perturb(x, RATE, 0.9)
        # Duration at the unchanged rate is what moved.
        assert y.shape[-1] / RATE == pytest.approx(0.5 / 0.9, abs=1e-3)


class TestTheIdentity:
    def test_factor_one_is_bit_exact(self):
        """
        Exact rather than a resample by 1.0. Two thirds of a perturbed
        set is new audio and one third must be **the original**, or the
        baseline moves for free and the comparison measures a filter.
        """
        x = waveform()
        assert torch.equal(speed_perturb(x, RATE, 1.0), x)

    def test_it_is_the_same_object_class_and_dtype(self):
        x = waveform()
        y = speed_perturb(x, RATE, 1.0)
        assert y.dtype == x.dtype


class TestTheScaleIsPreserved:
    def test_an_integer_waveform_stays_integer_and_in_range(self):
        """
        Kaldi reads a wav and does **not** normalise, so samples are in
        int16 range and the log mel energies are about `log(32768 ** 2)`
        larger than they would be for a waveform in [-1, 1]. CLAUDE.md
        records that as a pinned property with an implausible symptom, so
        a resampler that returned floats in [-1, 1] would move every
        feature by 20.8 and look like a model problem.
        """
        x = waveform()
        y = speed_perturb(x, RATE, 0.9)
        assert y.dtype == torch.int16
        assert y.abs().max() > 100, "the scale collapsed towards [-1, 1]"

    def test_the_amplitude_is_of_the_same_order(self):
        x = waveform()
        y = speed_perturb(x, RATE, 0.9)
        ratio = y.float().std() / x.float().std()
        assert 0.8 < ratio < 1.25, f"the amplitude moved by {ratio}"

    def test_a_float_waveform_keeps_its_dtype(self):
        x = waveform(dtype=torch.float32)
        assert speed_perturb(x, RATE, 1.1).dtype == torch.float32

    def test_an_overshoot_cannot_wrap_to_the_opposite_extreme(self):
        """
        A resampler rings at a transient and can overshoot the input's
        range. Cast without clamping, an int16 overshoot **wraps** -- a
        full-scale positive sample becomes a full-scale negative one,
        which is a click in the training data and nothing in the logs.
        """
        x = torch.full((2000,), 32000, dtype=torch.int16)
        x[1000:] = -32000  # a step, which is what makes a resampler ring
        y = speed_perturb(x, RATE, 0.9)
        # Any wrap would put a large positive sample inside the negative
        # half, or the reverse.
        assert y[:900].min() > 0, "a positive region went negative"
        assert y[-900:].max() < 0, "a negative region went positive"


class TestTheShapesItAccepts:
    def test_a_one_dimensional_waveform_stays_one_dimensional(self):
        y = speed_perturb(waveform(), RATE, 0.9)
        assert y.dim() == 1

    def test_a_channel_first_waveform_keeps_its_channel(self):
        x = waveform().unsqueeze(0)
        y = speed_perturb(x, RATE, 0.9)
        assert y.dim() == 2 and y.shape[0] == 1

    def test_a_numpy_array_is_accepted(self):
        # `kaldiio` hands back numpy, and a **read-only** array at that,
        # which `torch.as_tensor` warns about.
        x = np.ascontiguousarray((np.random.randn(8000) * 3000).astype("int16"))
        x.setflags(write=False)
        y = speed_perturb(x, RATE, 0.9)
        assert y.shape[-1] == pytest.approx(round(8000 / 0.9), abs=1)


class TestItRefusesWhatItCannotDo:
    @pytest.mark.parametrize("factor", [0.0, -0.9])
    def test_a_non_positive_factor(self, factor):
        with pytest.raises(PerturbError, match="positive"):
            speed_perturb(waveform(), RATE, factor)
