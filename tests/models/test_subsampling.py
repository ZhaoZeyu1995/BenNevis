"""
The convolutional front ends, and chiefly the length arithmetic.

**Why this exists.** Each front end used to be its own class with its output
length written out as an expression beside the convolution that produced it --
`(xlens + 1) // 2` next to a kernel of 3, a stride of 2 and a padding of 1.
Two statements of one fact, kept in step by hand, and a disagreement between
them does not fail: the attention mask is built at one width while the frames
arrive at another, so either a query attends to padding or real frames are
dropped. Both give a slightly worse model and no error, which is the
"wrong rather than broken" shape this project keeps paying for.

`out_lens` applies `torch.nn.Conv1d`'s own formula now, so the two cannot
disagree -- and the test that matters is the one comparing it against the
frames the convolutions really produce, which is `TestTheCountMatchesTheFrames`
below.

**The old expressions are kept here as an oracle**, in `OLD_ARITHMETIC`, and
that is the standard this project holds a refactor to: the rewrite is gated
against the thing it replaced rather than against itself. They are an
independent reading -- written per class, from the kernels -- so agreeing with
them over four thousand lengths says the five front ends still subsample
exactly as they did, which is what makes this change unable to move a WER.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from BenNevis.models.subsampling import (  # noqa: E402
    SUBSAMPLING,
    Conv1dSubsampling,
    build_subsampling,
)

pytestmark = pytest.mark.torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: The length rule each front end carried before they were unified, read off
#: the five classes as they stood. The oracle, not the implementation.
OLD_ARITHMETIC = {
    "ConvSub2": lambda t: (t + 1) // 2,
    "ConvSub3": lambda t: t // 3,
    "ConvSub4": lambda t: ((t + 1) // 2 + 1) // 2,
    "ConvSub6": lambda t: ((t + 1) // 2) // 3,
    "ConvSub8": lambda t: (((t + 1) // 2 + 1) // 2 + 1) // 2,
}

NAMES = sorted(SUBSAMPLING)


def test_the_oracle_covers_every_front_end():
    # The shape of assertion that catches an oracle which has stopped
    # covering what it is the oracle for: a front end added without a rule
    # here would otherwise be checked against nothing.
    assert set(OLD_ARITHMETIC) == set(SUBSAMPLING)


class TestTheCountMatchesTheFrames:
    """
    The coupling the unification exists to make unbreakable: what `out_lens`
    says and what the convolutions produce.
    """

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize("frames", [8, 9, 16, 17, 100, 101, 1185])
    def test_a_full_length_utterance(self, name, frames):
        front = build_subsampling(name, 4, 6)
        out, lens = front(
            torch.zeros(1, frames, 4),
            torch.tensor([frames]),
        )
        assert int(lens[0]) == out.size(1), (
            f"{name} on {frames} frames produced {out.size(1)} frames and "
            f"reported {int(lens[0])}"
        )

    @pytest.mark.parametrize("name", NAMES)
    def test_a_short_utterance_is_never_negative(self, name):
        """
        An utterance shorter than the kernel gives a negative count by the
        convolution's formula, and a negative width would reach the
        attention mask rather than reading as an empty utterance.

        This is about `out_lens` asked on its own, which is how the
        conformer will ask it when it sizes a mask before running the front
        end. `forward` does not get that far on such an input -- see
        `TestTheShortestUtteranceItAccepts`.
        """
        front = build_subsampling(name, 4, 6)
        lens = front.out_lens(torch.tensor([0, 1, 2]))
        assert int(lens.min()) >= 0


class TestTheShortestUtteranceItAccepts:
    """
    A front end whose kernel is wider than the padded input makes
    `torch.nn.Conv1d` raise, so there is a floor on utterance length and it
    differs per front end -- the two with a kernel of 5 need more frames
    than the three without.

    That floor is **not** reachable from a recipe: `BenNevis.core.Dataset`
    filters on `min_duration`, and the largest floor here is a handful of
    frames, which at a 10ms shift is under a tenth of a second. It is pinned
    rather than fixed because the behaviour to want is this one -- a loud
    refusal naming the kernel beats padding an utterance up to the kernel
    and training on frames that were invented.
    """

    @staticmethod
    def floor(front):
        for frames in range(1, 33):
            try:
                front(torch.zeros(1, frames, 4), torch.tensor([frames]))
            except RuntimeError:
                continue
            return frames
        raise AssertionError("no length under 33 frames was accepted")

    @pytest.mark.parametrize("name", NAMES)
    def test_the_floor_is_a_fraction_of_a_second(self, name):
        front = build_subsampling(name, 4, 6)
        frames = self.floor(front)
        assert frames <= 8, (
            f"{name} refuses anything under {frames} frames, which at a "
            f"10ms shift is {frames * 10}ms of audio"
        )

    @pytest.mark.parametrize("name", NAMES)
    def test_below_it_the_refusal_is_loud(self, name):
        """
        The half that matters: an input under the floor must raise rather
        than return zero frames, because an utterance silently reduced to
        nothing reaches the loss as an empty sequence and CTC's own error
        for that says nothing about the front end.
        """
        front = build_subsampling(name, 4, 6)
        frames = self.floor(front)
        if frames == 1:
            pytest.skip(f"{name} accepts a single frame, so there is no floor")
        with pytest.raises(RuntimeError, match="[Kk]ernel size"):
            front(torch.zeros(1, frames - 1, 4), torch.tensor([frames - 1]))


class TestItSubsamplesExactlyAsItDid:
    @pytest.mark.parametrize("name", NAMES)
    def test_against_the_old_arithmetic(self, name):
        front = build_subsampling(name, 4, 6)
        lengths = torch.arange(1, 4001)
        expected = OLD_ARITHMETIC[name](lengths)
        assert torch.equal(front.out_lens(lengths), expected), (
            f"{name} no longer subsamples as it did, so this change can " f"move a WER"
        )

    @pytest.mark.parametrize("name", NAMES)
    def test_the_factor_is_the_name(self, name):
        # The name is a promise about the frame rate -- `ConvSub2` is what
        # holds the transformer at rnnp's 20ms -- so a stride edited without
        # the name is a different recipe wearing the same label.
        front = build_subsampling(name, 4, 6)
        assert front.factor == int(name.removeprefix("ConvSub"))


class TestTheRecipesNameSomethingThatExists:
    """
    Every `input_layer` a recipe configures must be a key here. The failure
    without this is late and loud rather than quiet, but it is late: the
    model is built at the top of a training run that has already downloaded
    a corpus and extracted its features.
    """

    @staticmethod
    def configured():
        for path in sorted(REPO_ROOT.glob("egs/*/*/conf/model/*.yaml")):
            conf = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            layer = (conf.get("kwargs") or {}).get("input_layer")
            if layer is not None:
                yield path.relative_to(REPO_ROOT).as_posix(), layer

    def test_it_found_some(self):
        assert list(self.configured()), "no recipe configures an input_layer"

    def test_every_configured_layer_is_known(self):
        offenders = [
            f"{name} ({layer})"
            for name, layer in self.configured()
            if layer not in SUBSAMPLING
        ]
        assert not offenders, "unknown input_layer: " + "; ".join(offenders)


class TestItRefusesWhatItCannotBuild:
    def test_an_unknown_name_names_the_alternatives(self):
        with pytest.raises(ValueError) as caught:
            build_subsampling("ConvSub5", 4, 6)
        message = str(caught.value)
        assert "ConvSub5" in message
        assert "ConvSub4" in message, "the message must list what is on offer"

    def test_no_layers_at_all_is_refused(self):
        # A front end with no convolutions would pass its input through at
        # the full frame rate while being configured as a subsampler.
        with pytest.raises(ValueError):
            Conv1dSubsampling(4, 6, [])
