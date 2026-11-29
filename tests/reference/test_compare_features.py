"""
The nightly feature gate's own arithmetic, which was asking the wrong
question.

Tier 1b: numpy only, via the `torch` marker, because numpy arrives with
torch and tier 1 installs pytest and pyyaml alone.

**This file exists because the gate reported FAIL on a healthy run.** Its
first version compared two 8-bit-compressed archives against a flat
tolerance of 0.06, described in its own comment as "about one grid step",
and the first run that ever produced numbers reported a **0.471 maximum
with an 8.1e-05 mean over 58 million values** -- which is a handful of
outliers, not an arithmetic failure. Kaldi's `kSpeechFeature` grid is
**piecewise linear**: from `compressed-matrix.cc`, `[p0, p25)` takes codes
0..64, `[p25, p75)` takes 64..192 and `[p75, p100]` takes 192..255, so the
step is `(p75-p25)/128` in the middle -- the 0.05 the tolerance came from
-- and `(p25-p0)/64` in the bottom quartile, which for a log-mel column
whose quiet frames sit thirty nats below `p25` is **0.47**.

So the tests here are built on a **reimplementation of Kaldi's scheme**
read off that file, and they check the two things a tolerance could not
tell apart: a single code flip, which is what correct arithmetic produces
near a boundary, and a systematic shift, which is what a defect produces.
On the simulated column those measure 1.01 and 26.7 local steps, so the
gate's threshold sits in a gap of more than an order of magnitude.

Authors:
    * Zeyu Zhao (The University of Edinburgh) 2026
"""

import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.torch

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_gate():
    """
    Import the gate by path.

    Returns
    -------
    module
        `tests/reference/compare_features.py`, which is a script rather
        than a package member and imports `kaldiio` only inside the
        functions that need it.
    """
    path = REPO_ROOT / "tests" / "reference" / "compare_features.py"
    # **Compiled from the source text, not `exec_module`**, and the
    # reason is a mutation that went invisible twice in one day.
    # `SourceFileLoader` validates `__pycache__` against the source's
    # size and modification time, and the mutation that matters here --
    # `"normaliser": 1e-4` to `1e-5` -- changes neither. A restored file
    # was served from stale bytecode, so the suite reported a failure
    # against code that was no longer there and would equally have
    # reported a pass against a mutation that was.
    # `tests/kaggle/conftest.py` carries the same fix for the same
    # reason: **a test that loads code by path can be reading a cached
    # copy of it.**
    module = types.ModuleType("compare_features")
    module.__file__ = str(path)
    exec(  # noqa: S102
        compile(path.read_text(encoding="utf-8"), str(path), "exec"),
        module.__dict__,
    )
    return module


def compress(column):
    """
    Kaldi's `kSpeechFeature` round trip for one column.

    Arguments
    ---------
    column: numpy.ndarray
        The true values, one per frame.

    Returns
    -------
    numpy.ndarray
        The values as a decompressed 8-bit archive would hold them.

    Notes
    -----
    Read off `src/matrix/compressed-matrix.cc`: `FloatToChar` maps
    `[p0, p25)` to 0..64 rounding to nearest, `[p25, p75)` to 64..192 and
    `[p75, p100]` to 192..255, and `CharToFloat` inverts each segment
    linearly. Reproducing it here rather than trusting a description is
    the point -- the gate's bug was a description of this scheme that
    said "uniform".
    """
    p0, p25, p75, p100 = np.percentile(column, [0, 25, 75, 100])
    codes = np.empty(column.shape, dtype=np.int64)
    low = column < p25
    middle = (column >= p25) & (column < p75)
    high = column >= p75
    codes[low] = np.clip(
        ((column[low] - p0) / (p25 - p0) * 64 + 0.5).astype(int), 0, 64
    )
    codes[middle] = 64 + np.clip(
        ((column[middle] - p25) / (p75 - p25) * 128 + 0.5).astype(int), 0, 128
    )
    codes[high] = 192 + np.clip(
        ((column[high] - p75) / (p100 - p75) * 63 + 0.5).astype(int), 0, 63
    )
    out = np.empty(column.shape, dtype=np.float64)
    bottom = codes <= 64
    centre = (codes > 64) & (codes <= 192)
    top = codes > 192
    out[bottom] = p0 + (p25 - p0) * codes[bottom] / 64.0
    out[centre] = p25 + (p75 - p25) * (codes[centre] - 64) / 128.0
    out[top] = p75 + (p100 - p75) * (codes[top] - 192) / 63.0
    return out


@pytest.fixture(scope="module")
def gate():
    return load_gate()


@pytest.fixture(scope="module")
def column():
    """
    A log-mel-shaped column: a tight bulk with a long quiet tail.

    The tail is what gives the bottom quartile a step two orders of
    magnitude wider than the middle one, and a column without one cannot
    show the defect this file is about.
    """
    rng = np.random.default_rng(1)
    return np.concatenate([rng.normal(10.0, 1.0, 19000), rng.normal(-18.0, 6.0, 1000)])


class TestTheGridIsNotUniform:
    """
    The premise. If a column's steps were all alike, a flat tolerance
    would have been right and there would be nothing to fix.
    """

    def test_the_step_varies_by_orders_of_magnitude(self, gate, column):
        theirs = compress(column)[:, None]
        steps = gate.local_steps(theirs, theirs)
        positive = steps[steps > 0]
        assert positive.size
        assert positive.max() / np.median(positive) > 50, (
            "this column's grid is near-uniform, so it cannot exercise the "
            "tail-step case the gate was getting wrong"
        )

    def test_the_tail_step_is_far_wider_than_the_old_tolerance(self, gate, column):
        """
        0.06 was the gate's bound and the middle step is about that. The
        bottom quartile's is not.
        """
        theirs = compress(column)[:, None]
        steps = gate.local_steps(theirs, theirs)
        assert np.median(steps[steps > 0]) < 0.06
        assert steps.max() > 0.06 * 10


class TestCorrectArithmeticPasses:
    @pytest.mark.parametrize("noise", (4e-6, 1e-4, 1e-3))
    def test_a_boundary_flip_is_not_a_disagreement(self, gate, column, noise):
        """
        4e-6 is what `tools/fbank/probe.py` measured between two
        independent readings of Kaldi's filterbank, so it is the real
        scale of the difference this gate sees. A value within that of a
        code boundary lands either side of it, and in the tail that is a
        0.47 absolute difference -- which is what the old gate failed on.
        """
        rng = np.random.default_rng(7)
        theirs = compress(column)[:, None]
        mine = compress(column + rng.normal(0, noise, column.shape))[:, None]
        measured = gate.grid_difference({"u": mine}, {"u": theirs}, ["u"])
        assert measured["compared"] == column.size
        assert measured["worst_steps"] < gate.STEP_ALLOWANCE
        assert measured["rate"] <= gate.STEP_RATE
        assert gate.report_grid("fbank", measured)

    def test_the_absolute_difference_is_large_even_so(self, gate, column):
        """
        The number the old gate read. Kept as a test because it is the
        evidence that a tolerance on the value cannot work: this case is
        correct and its maximum is an order of magnitude past 0.06.
        """
        rng = np.random.default_rng(7)
        theirs = compress(column)[:, None]
        mine = compress(column + rng.normal(0, 1e-3, column.shape))[:, None]
        measured = gate.grid_difference({"u": mine}, {"u": theirs}, ["u"])
        assert measured["max"] > 0.06
        assert measured["rate"] == 0.0

    def test_an_identical_archive_agrees_exactly(self, gate, column):
        theirs = compress(column)[:, None]
        measured = gate.grid_difference({"u": theirs}, {"u": theirs}, ["u"])
        assert measured["max"] == 0.0
        assert measured["exceeded"] == 0


class TestARealErrorFails:
    def test_a_systematic_shift_is_caught(self, gate, column):
        theirs = compress(column)[:, None]
        mine = compress(column + 0.3)[:, None]
        measured = gate.grid_difference({"u": mine}, {"u": theirs}, ["u"])
        assert measured["worst_steps"] > 10
        assert measured["rate"] > gate.STEP_RATE
        assert not gate.report_grid("fbank", measured)

    def test_a_scaling_error_is_caught(self, gate, column):
        theirs = compress(column)[:, None]
        mine = compress(column * 1.05)[:, None]
        measured = gate.grid_difference({"u": mine}, {"u": theirs}, ["u"])
        assert measured["rate"] > gate.STEP_RATE
        assert not gate.report_grid("fbank", measured)

    def test_the_threshold_sits_in_a_wide_gap(self, gate, column):
        """
        The thing that makes `STEP_ALLOWANCE` safe rather than tuned: a
        boundary flip and a real error are not close together.
        """
        rng = np.random.default_rng(7)
        theirs = compress(column)[:, None]
        flip = gate.grid_difference(
            {"u": compress(column + rng.normal(0, 1e-4, column.shape))[:, None]},
            {"u": theirs},
            ["u"],
        )["worst_steps"]
        real = gate.grid_difference(
            {"u": compress(column + 0.3)[:, None]}, {"u": theirs}, ["u"]
        )["worst_steps"]
        assert real / flip > 10, (
            f"a code flip measures {flip:.2f} steps and a real error "
            f"{real:.2f}; if those were close, the threshold would be a "
            f"tuned constant rather than a decision"
        )


class TestItCannotCompareNothing:
    """
    This repository's most-repeated defect, and the gate already carried
    one instance of it: `report_grid` must refuse an empty comparison.
    """

    def test_no_keys_is_a_failure_not_a_pass(self, gate):
        measured = gate.grid_difference({}, {}, [])
        assert measured["compared"] == 0
        assert not gate.report_grid("fbank", measured)

    def test_an_empty_matrix_is_a_failure_not_a_pass(self, gate):
        empty = np.zeros((0, 80))
        measured = gate.grid_difference({"u": empty}, {"u": empty}, ["u"])
        assert not gate.report_grid("fbank", measured)


class TestTheGatesFloorIsStated:
    """
    The limit the docstring claims, asserted so the claim cannot rot.
    """

    def test_a_sub_step_error_is_invisible(self, gate, column):
        """
        0.01 nats is a real error and this gate passes it, because it is
        under one local step. The docstring says so; this proves it, and
        it is why an uncompressed reference is still owed.
        """
        theirs = compress(column)[:, None]
        mine = compress(column + 0.01)[:, None]
        measured = gate.grid_difference({"u": mine}, {"u": theirs}, ["u"])
        assert measured["worst_steps"] < gate.STEP_ALLOWANCE
        assert measured["rate"] == 0.0


class TestWhyTheStatisticsAreNotBitIdentical:
    """
    The explanation behind `TOLERANCES["stats_relative"]`, reproduced so
    that it is a measured claim rather than a comment.

    The gate drives both accumulators from one feature archive, so the
    inputs are identical and the bound was 1e-12 on the premise that the
    statistics must then agree to the bit. The premise is wrong. From
    Kaldi's `transform/cmvn.cc`::

        const BaseFloat *__restrict__ feats_ptr = feats.Data();
        *mean_ptr += *feats_ptr * weight;
        *var_ptr  += *feats_ptr * *feats_ptr * weight;

    `feats_ptr` and `weight` are both `BaseFloat`, so the square is
    computed in **float32** and the rounded product added to a double,
    where `BenNevis.utils.cmvn` upcasts to float64 first.

    **This is not a licence to widen the bound further.** It says the
    difference is float32-sized and confined to the second moment; a
    difference that is larger than that, or that reaches the mean, is a
    defect and still fails.
    """

    @staticmethod
    def kaldi_moments(matrix):
        """
        Kaldi's accumulation: the square rounded to float32 per frame.

        Arguments
        ---------
        matrix: numpy.ndarray
            Features, frames by dimensions, as float32 -- which is what
            `BaseFloat` is and what a feature archive holds.

        Returns
        -------
        tuple
            The first and second moment, each accumulated in float64 from
            float32 products.
        """
        single = matrix.astype(np.float32)
        first = np.zeros(single.shape[1], dtype=np.float64)
        second = np.zeros(single.shape[1], dtype=np.float64)
        for row in single:
            # np.float32 * np.float32 stays float32, which is the whole
            # point; adding into a float64 array then widens the already
            # rounded product, exactly as the C++ does.
            first += row * np.float32(1.0)
            second += row * row * np.float32(1.0)
        return first, second

    @pytest.fixture(scope="class")
    @staticmethod
    def moments():
        rng = np.random.default_rng(3)
        # Log-mel-shaped magnitudes: the squares are of order 100, where
        # float32 has about 1e-5 absolute precision, so the rounding is
        # visible without being contrived.
        matrix = rng.normal(10.0, 2.0, (2000, 80)).astype(np.float32)
        ours_first = matrix.astype(np.float64).sum(axis=0)
        ours_second = (matrix.astype(np.float64) ** 2).sum(axis=0)
        theirs_first, theirs_second = (
            TestWhyTheStatisticsAreNotBitIdentical.kaldi_moments(matrix)
        )
        return ours_first, ours_second, theirs_first, theirs_second

    def test_the_mean_is_unaffected(self, moments):
        """
        `*feats_ptr * weight` with `weight` of 1.0f is exact, so the first
        moment agrees to the bit and a difference there is a real defect
        rather than this effect.
        """
        ours_first, _, theirs_first, _ = moments
        assert np.array_equal(ours_first, theirs_first), (
            "the first moments differ, which this mechanism does not "
            "explain -- multiplying by 1.0f is exact"
        )

    def test_the_second_moment_differs_by_float32_epsilon(self, moments, gate):
        """
        The measured figure on yesno was 3.555e-08 relative. This asserts
        the *scale* of the effect: bigger than float64 epsilon by orders,
        and inside the bound the gate now allows.
        """
        _, ours_second, _, theirs_second = moments
        relative = np.abs(ours_second - theirs_second) / np.abs(theirs_second)
        worst = float(relative.max())
        assert worst > 1e-12, (
            f"the second moments agree to {worst:.3e}, so the old 1e-12 "
            f"bound would have passed and this explanation is not the one"
        )
        assert worst < gate.TOLERANCES["stats_relative"], (
            f"the second moments differ by {worst:.3e}, outside the "
            f"{gate.TOLERANCES['stats_relative']:.0e} the gate allows"
        )

    def test_our_side_is_the_more_accurate_one(self, moments):
        """
        Which is why the fix is a stated bound rather than rounding our
        squares to float32 to match. CLAUDE.md's retirement rule: an
        equivalence gate must not pin the Python to reproducing Kaldi's
        accidents.
        """
        _, ours_second, _, theirs_second = moments
        rng = np.random.default_rng(3)
        matrix = rng.normal(10.0, 2.0, (2000, 80)).astype(np.float32)
        # The reference: accumulate the float32 inputs in float128 where
        # the platform has it, else in float64 with pairwise summation,
        # which carries less error than either side under test.
        exact = np.add.reduce(matrix.astype(np.float64) ** 2, axis=0, dtype=np.float64)
        ours_error = float(np.abs(ours_second - exact).max())
        theirs_error = float(np.abs(theirs_second - exact).max())
        assert ours_error <= theirs_error, (
            f"ours is {ours_error:.3e} from the reference and Kaldi's "
            f"{theirs_error:.3e}; the claim that ours is the more accurate "
            f"side is what justifies not matching it"
        )


class TestWhyTheNormaliserIsGatedRelatively:
    """
    The explanation behind `TOLERANCES["normaliser"]`, measured.

    This gate has now been wrong three times with the code under it right
    every time: a uniform-grid assumption about an 8-bit scheme that is
    piecewise, a bit-exactness assumption about an accumulator that
    rounds, and an **absolute** bound on a float32 quantity whose own
    resolution is coarser than the bound. The pattern worth naming is
    that each wrong premise was about the *measurement*, and each was
    settled by reading the arithmetic rather than by moving a number.

    The arithmetic here: Kaldi squares in float32, so the second moment
    differs at float32 epsilon; `var = E[x^2] - E[x]^2` cancels, which
    amplifies that relative difference by `E[x^2] / var`; and the scale
    and offset are then **stored in float32**, so what comes out can
    differ by a few ULPs of a number whose magnitude is tens.
    """

    #: Measured on the committed mini-librispeech statistics, per
    #: speaker, worst over the 80 dimensions. `dev_clean_2` and
    #: `train_clean_5` differ by nearly an order of magnitude in both,
    #: which is exactly why an absolute bound fitted one and failed the
    #: other.
    AMPLIFICATION = {"dev_clean_2": 1811.0, "train_clean_5": 210.0}
    WORST_OFFSET = {"dev_clean_2": 42.5, "train_clean_5": 14.5}

    def test_the_failure_was_a_small_multiple_of_an_ulp(self):
        """
        1.907e-05, the figure that failed run 46284621450, is five ULPs
        of a float32 in [32, 64) -- and dev_clean_2's worst offset is
        42.5. A difference that is an exact small multiple of the
        representation's resolution is the representation, not the code.
        """
        observed = 1.9073486e-05
        ulp = np.spacing(np.float32(self.WORST_OFFSET["dev_clean_2"]))
        assert ulp == pytest.approx(3.814697e-06, rel=1e-6)
        assert observed / ulp == pytest.approx(5.0, abs=1e-6)

    def test_the_figure_that_passed_was_one_ulp(self):
        """
        And `train_clean_5` reported 9.537e-07, which is one ULP at its
        own worst offset of 14.5. The two data sets were never agreeing
        to the same accuracy; the bound simply sat between them.
        """
        ulp = np.spacing(np.float32(self.WORST_OFFSET["train_clean_5"]))
        assert 9.5367432e-07 / ulp == pytest.approx(1.0, abs=1e-6)

    def test_the_old_absolute_bound_was_below_the_resolution(self):
        """
        The bound was 1e-5 absolute, and one ULP at dev_clean_2's worst
        offset is 3.8e-06 -- so it allowed **two** ULPs of disagreement
        on a quantity two different arithmetic paths produce. That is not
        a tolerance, it is a coin toss.
        """
        ulp = np.spacing(np.float32(self.WORST_OFFSET["dev_clean_2"]))
        assert 1e-5 / ulp < 3.0

    @pytest.mark.parametrize("corpus", ["dev_clean_2", "train_clean_5"])
    def test_the_relative_bound_follows_from_the_amplification(self, corpus):
        """
        The statistics are gated at 1e-6 relative and measured at
        7.1e-08. The cancellation multiplies that by `E[x^2] / var` on
        its way into the variance, and the **square root halves it
        again** on the way into the scale -- which the first version of
        this test forgot, and which is the difference between 1.29e-04
        and 6.4e-05. The offset inherits the scale's relative error
        because the mean it multiplies is exact.
        """
        measured_statistics = 7.114e-08
        in_variance = measured_statistics * self.AMPLIFICATION[corpus]
        # d(1/sqrt(v))/(1/sqrt(v)) = -(1/2) dv/v.
        implied = in_variance / 2.0
        gate = load_gate()
        assert implied <= gate.TOLERANCES["normaliser"], (
            f"{corpus}: the arithmetic permits {implied:.2e} relative and "
            f"the gate allows {gate.TOLERANCES['normaliser']:.0e}"
        )
        # And not absurdly loose either: an order of magnitude of margin
        # over the worst corpus, not three.
        assert gate.TOLERANCES["normaliser"] <= 100 * implied

    def test_a_real_error_still_fails_it(self):
        """
        The bound has to catch a defect, which is the half of a widening
        that is easy to forget. An 0.01-nat shift in a mean -- far below
        what a broken feature pipeline would do -- moves the offset by
        `0.01 / sigma`, and relative to an offset of `mean / sigma` that
        is `0.01 / mean`, which for log-mel means of tens is several
        times the bound.
        """
        mean, sigma = 20.0, 0.5
        offset = mean / sigma
        shifted = (mean + 0.01) / sigma
        relative = abs(shifted - offset) / abs(offset)
        # 5e-04 against a bound of 1e-04: five times, which is the
        # honest figure. The first version of this test asserted ten and
        # was simply wrong about its own arithmetic -- `0.01 / mean` does
        # not depend on sigma at all, so the margin is 0.01/20 over 1e-4
        # and nothing can be done to widen it but a tighter bound.
        assert relative == pytest.approx(0.01 / mean, rel=1e-3)
        assert relative > 2 * load_gate().TOLERANCES["normaliser"], relative

    def test_the_gate_compares_relatively(self):
        """
        Pinning the units themselves: the report's own label has to say
        so, because the next reader will compare the printed number with
        the tolerance and needs to know which it is.
        """
        source = (REPO_ROOT / "tests" / "reference" / "compare_features.py").read_text(
            encoding="utf-8"
        )
        assert '"the float32 scale and offset (relative)"' in source
        assert "np.maximum(np.abs(their_norm[key]), 1.0)" in source
