"""
The large conformer differs from the default in capacity and the dropout.

**Why that has to be asserted rather than read.** `conformer.yaml` was
sized to be capacity-matched with the transformer and `rnnp` so that the
architecture comparison would be about the architecture -- it is a
control, and it became the default once it won. This file's subject was
the one experiment that had never been run on this corpus: whether that
control is big enough. The reading is only about capacity if *only*
capacity changed, and the two files are long enough that a fourth key
drifting apart would not be noticed by eye.

**That experiment is over and `conformer-large.yaml` has moved on, so
the set of keys allowed to differ has grown by two.** The capacity
reading was taken with both files at dropout 0.1 -- 27.68% and 28.36%
against 28.77% and 30.03%, all rescored -- and the larger model then
overfitted, which made the dropout the next question and 0.2 the answer,
worth 1.51 points. So the large file carries 0.2 and the default 0.1.

**The consequence is worth stating because it is a gate that has stopped
gating what it used to.** A fresh comparison of these two files is no
longer a capacity comparison: it would move the capacity and the
regulariser together, exactly the confound this module was written to
prevent. What it prevents now is a *fifth* key drifting -- the frame
rate, the kernel, the normalisation, the context -- and that is still
worth having, because those are the keys that would make a reading of
the default against the large one about something nobody chose. The
capacity readings stand where they were taken; the two names for what
this file checks are kept apart below so the distinction survives.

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

#: The three keys the capacity experiment moved. Everything else being
#: equal is what made a difference in that reading the capacity.
CAPACITY = {"n_state", "n_head", "n_layer"}

#: The two keys the dropout experiment moved afterwards, each with a
#: reading of its own: 0.2 beats 0.1 by 1.51 points on the large model's
#: configuration means, and 0.3 is worse than both 0.2 runs.
REGULARISER = {"dropout", "attention_dropout"}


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

    def test_nothing_but_the_capacity_and_the_dropout_differs(self, default, large):
        differ = {key for key in default if default[key] != large[key]}
        assert differ == CAPACITY | REGULARISER, differ

    def test_the_dropouts_move_together(self, default, large):
        """
        The measurement moved both at once and nothing has measured them
        apart, so a file that split them would carry a setting with no
        reading behind it.
        """
        assert large["dropout"] == large["attention_dropout"]
        assert large["dropout"] > default["dropout"], (
            "the large model carries no more dropout than the control, "
            "which is the 1.51 points this file records given back"
        )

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
