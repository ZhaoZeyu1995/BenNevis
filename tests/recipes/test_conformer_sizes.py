"""
The large conformer differs from the default in capacity and nothing else.

**Why that has to be asserted rather than read.** `conformer.yaml` was
sized to be capacity-matched with the transformer and `rnnp` so that the
architecture comparison would be about the architecture -- it is a
control, and it became the default once it won. This file's subject is
the one experiment that has never been run on this corpus: whether that
control is big enough. The reading is only about capacity if *only*
capacity changed, and the two files are long enough that a fourth key
drifting apart would not be noticed by eye.

**The head width is the key most likely to drift unnoticed.** 384 over 6
heads is 64 dimensions a head, the same as 256 over 4, so attention's
own arithmetic is unchanged; a step to 384 over 4 heads would be 96 and
would make the comparison about the shape of attention as well as its
size, while looking like a wider model.

The parameter count is tier 1b, since counting it means building the
model; the configuration comparison is tier 1 and runs everywhere.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

CONF = (
    Path(__file__).resolve().parents[2]
    / "egs"
    / "mini_librispeech"
    / "asr"
    / "conf"
    / "model"
)

#: The three keys this experiment is allowed to move. Everything else
#: being equal is what makes a difference in the reading the capacity.
CAPACITY = {"n_state", "n_head", "n_layer"}


def kwargs(name):
    return yaml.safe_load((CONF / f"{name}.yaml").read_text(encoding="utf-8"))["kwargs"]


@pytest.fixture(scope="module")
def default():
    return kwargs("conformer")


@pytest.fixture(scope="module")
def large():
    return kwargs("conformer-large")


class TestOnlyTheCapacityMoves:
    def test_the_two_declare_the_same_keys(self, default, large):
        assert set(default) == set(large)

    def test_nothing_but_the_capacity_differs(self, default, large):
        differ = {key for key in default if default[key] != large[key]}
        assert differ == CAPACITY, differ

    def test_all_three_capacity_keys_really_do_differ(self, default, large):
        """
        **The paired half, so the test above cannot pass vacuously.**
        `differ == CAPACITY` would also hold for a file that changed
        only some of them if the others happened to be absent, and a
        deeper-but-not-wider model is 1.94x rather than 4.34x -- inside
        this corpus's 1.26-point training spread, which is the whole
        reason the step is large.
        """
        for key in CAPACITY:
            assert large[key] > default[key], key

    def test_the_head_width_is_unchanged(self, default, large):
        assert large["n_state"] % large["n_head"] == 0
        assert (
            large["n_state"] // large["n_head"]
            == default["n_state"] // default["n_head"]
        )

    def test_the_same_module_and_class(self):
        for name in ("conformer", "conformer-large"):
            spec = yaml.safe_load((CONF / f"{name}.yaml").read_text(encoding="utf-8"))
            assert spec["module"] == "BenNevis.models.conformer"
            assert spec["name"] == "ConformerModel"

    def test_the_convolution_kernel_is_still_odd(self, large):
        """
        The module refuses an even kernel, since `padding=(k - 1) // 2`
        would otherwise change the frame count -- and this file's whole
        claim is that the frame rate is the default's.
        """
        assert large["conv_kernel"] % 2 == 1


@pytest.mark.torch
class TestTheSizeIsWhatTheCommentSays:
    """
    Built rather than arithmetic, because a parameter count written into
    a comment is a second copy of a number living elsewhere -- which this
    project has paid for four times.
    """

    def built(self, settings):
        from BenNevis.models.conformer import ConformerModel

        settings = dict(settings)
        # The two the recipe fills in from the data and the language
        # directory, at this corpus's own values.
        settings["n_mels"] = 80
        settings["odim"] = 365
        model = ConformerModel(**settings)
        return sum(p.numel() for p in model.parameters())

    def test_the_default_is_about_seven_million(self, default):
        assert 6.5e6 < self.built(default) < 7.0e6

    def test_the_large_one_is_about_thirty_million(self, large):
        assert 28e6 < self.built(large) < 31e6

    def test_the_step_clears_the_training_spread_argument(self, default, large):
        """
        **The reason the step is large rather than careful.** This
        corpus's measured training spread is 1.26 points, so two sizes a
        point apart would be two noisy readings; the step is taken at
        over four times the parameters so that an effect can exceed the
        noise, and under eight so that a 60-epoch run still costs about
        two hours on two T4s rather than most of a day.
        """
        ratio = self.built(large) / self.built(default)
        assert 4.0 < ratio < 8.0, ratio
