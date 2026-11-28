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

import importlib.util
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
    spec = importlib.util.spec_from_file_location("compare_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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
