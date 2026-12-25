"""
Tests for averaging several models' output probabilities.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from BenNevis.utils.ensemble import average_log_probs, combine  # noqa: E402

pytestmark = pytest.mark.torch

SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "BenNevis"
    / "run"
    / "combine_predictions.py"
)


def distribution(seed, frames=7, tokens=5):
    logits = np.random.default_rng(seed).normal(size=(frames, tokens)) * 5
    logits -= np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return logits.astype(np.float32)


class TestTheAverage:
    def test_it_is_the_mean_of_the_probabilities(self):
        members = [distribution(seed) for seed in range(3)]
        expected = np.mean([np.exp(m.astype(np.float64)) for m in members], axis=0)
        got = average_log_probs(members)
        assert got.dtype == np.float32
        np.testing.assert_allclose(np.exp(got), expected, rtol=1e-6)

    def test_it_is_not_the_mean_of_the_logs(self):
        """
        Two CTC models spiking one frame apart keep half of each spike.
        The geometric mean, which is the easy thing to write instead,
        would leave a tenth of it.
        """
        sharp, flat = np.log([[0.99, 0.01]]), np.log([[0.01, 0.99]])
        np.testing.assert_allclose(np.exp(average_log_probs([sharp, flat])), 0.5)

    def test_it_stays_a_distribution(self):
        got = average_log_probs([distribution(seed) for seed in range(5)])
        np.testing.assert_allclose(np.exp(got).sum(axis=1), 1.0, rtol=1e-6)

    def test_one_model_is_itself(self):
        only = distribution(0)
        np.testing.assert_array_equal(average_log_probs([only]), only)

    def test_the_inputs_are_left_alone(self):
        first, second = distribution(0), distribution(1)
        before = first.copy()
        average_log_probs([first, second])
        np.testing.assert_array_equal(first, before)

    @pytest.mark.parametrize("shape", ((1, 5), (7, 4)))
    def test_a_different_shape_is_refused(self, shape):
        """`(1, 5)` would broadcast over the seven frames and look fine."""
        with pytest.raises(ValueError, match="shape"):
            average_log_probs([distribution(0), np.zeros(shape)])

    def test_nothing_is_refused(self):
        with pytest.raises(ValueError):
            average_log_probs([])


class TestCombining:
    def test_utterances_are_matched_by_name_and_not_by_position(self):
        a, b, c, d = (distribution(seed) for seed in range(4))
        got = dict(combine([{"x": a, "y": b}, {"y": d, "x": c}]))
        assert list(got) == ["x", "y"]
        np.testing.assert_array_equal(got["x"], average_log_probs([a, c]))
        np.testing.assert_array_equal(got["y"], average_log_probs([b, d]))

    @pytest.mark.parametrize("missing_from", (0, 1))
    def test_a_missing_utterance_is_refused(self, missing_from):
        members = [{"x": distribution(0), "y": distribution(1)} for _ in range(2)]
        del members[missing_from]["y"]
        with pytest.raises(ValueError, match="y"):
            list(combine(members))


class TestTheEntryPoint:
    @pytest.fixture
    def main(self):
        pytest.importorskip("kaldiio")
        spec = importlib.util.spec_from_file_location("combine_predictions", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.main

    @staticmethod
    def prediction(directory, arrays, reference="A B (s-x)\nC (s-y)\n"):
        import kaldiio

        directory.mkdir(parents=True)
        ark, scp = directory / "output.ark", directory / "output.scp"
        with kaldiio.WriteHelper(f"ark,scp:{ark},{scp}") as writer:
            for uttid, array in arrays.items():
                writer(uttid, array)
        (directory / "ref.wrd.trn").write_text(reference, encoding="utf-8")
        return str(directory)

    def test_it_writes_what_a_single_prediction_would(self, main, tmp_path):
        import kaldiio

        a, b, c, d = (distribution(seed) for seed in range(4))
        out = tmp_path / "pred"
        one = self.prediction(out / "member1", {"x": a, "y": b})
        two = self.prediction(out / "member2", {"x": c, "y": d})
        assert main([one, two, str(out)]) == 0
        got = kaldiio.load_scp(str(out / "output.scp"))
        np.testing.assert_array_equal(got["x"], average_log_probs([a, c]))
        np.testing.assert_array_equal(got["y"], average_log_probs([b, d]))
        assert (out / "ref.wrd.trn").read_text() == "A B (s-x)\nC (s-y)\n"

    def test_a_refusal_leaves_nothing_to_decode(self, main, tmp_path):
        out = tmp_path / "pred"
        one = self.prediction(
            out / "member1", {"x": distribution(0), "y": distribution(1)}
        )
        two = self.prediction(
            out / "member2", {"x": distribution(2), "y": distribution(3, frames=6)}
        )
        assert main([one, two, str(out)]) == 1
        assert not (out / "output.scp").exists()

    def test_predictions_of_another_set_are_refused(self, main, tmp_path):
        one = self.prediction(tmp_path / "1", {"x": distribution(0)})
        two = self.prediction(tmp_path / "2", {"x": distribution(1)}, "Z (s-x)\n")
        assert main([one, two, str(tmp_path / "out")]) == 1
