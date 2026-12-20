"""The seis._seis.waveform bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pytest
import scipy.signal
import seis._seis.waveform as rs
import shared
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from obspy.signal.interpolation import lanczos_interpolation
from shared import SAMPLE_SEED, run_with_threads

from seis.test import assert_runs_on_seis_pool

DTYPES = ("float64", "float32", "int64", "int32", "int16")


def address(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def arrays(dtype="float64", n=3, length=200):
    rng = np.random.default_rng(1)
    return [(rng.standard_normal(length + i) * 100).astype(dtype) for i in range(n)]


def moved(a: np.ndarray) -> bool:
    """Owned by a Rust allocation moved into numpy (not copied)."""
    return a.flags.owndata is False and a.base is not None


# Each element-wise entry point: (name, call(arrays, **kw)).
KERNELS = {
    "detrend": lambda xs, **kw: rs.detrend_arrays(xs, "linear", **kw),
    "taper": lambda xs, **kw: rs.taper_arrays(
        xs, np.full(len(xs), 100.0), max_percentage=0.1, **kw
    ),
    "filter": lambda xs, **kw: rs.filter_arrays(
        xs, np.full(len(xs), 100.0), "bandpass", freqmin=1.0, freqmax=10.0, **kw
    ),
    "calculus": lambda xs, **kw: rs.calculus_arrays(
        xs, np.full(len(xs), 0.01), "integrate", **kw
    ),
    "normalize": lambda xs, **kw: rs.normalize_arrays(xs, **kw),
}


@pytest.mark.parametrize("name", sorted(KERNELS))
@pytest.mark.parametrize("dtype", DTYPES)
def test_inputs_reach_rust_without_copies(name, dtype):
    xs = arrays(dtype)
    out = KERNELS[name](xs, _debug_input_addresses=True)
    assert out["_input_addresses"] == [address(x) for x in xs]
    for a in out["arrays"]:
        assert moved(a)
        # float32 stays float32, as in ObsPy (filter: SciPy returns float64).
        f32 = dtype == "float32" and name != "filter"
        assert a.dtype == (np.float32 if f32 else np.float64)


@pytest.mark.parametrize("name", sorted(KERNELS))
@pytest.mark.parametrize("dtype", DTYPES)
def test_inputs_are_read_only_and_never_written(name, dtype):
    # Trace data is read-only: the kernels take read-only arrays and never
    # write to their inputs (no in-place mode).
    xs = arrays(dtype)
    before = [x.copy() for x in xs]
    for x in xs:
        x.flags.writeable = False
    out = KERNELS[name](xs)["arrays"]
    for x, b, a in zip(xs, before, out, strict=True):
        np.testing.assert_array_equal(x, b)
        assert not np.shares_memory(a, x)
    with pytest.raises(TypeError, match="inplace"):
        KERNELS[name](xs, inplace=True)


def test_keep_float32():
    x = np.arange(10, dtype=np.float32)
    assert rs.detrend_arrays([x], "demean")["arrays"][0].dtype == np.float32
    assert (
        rs.detrend_arrays([x], "demean", keep_float32=False)["arrays"][0].dtype
        == np.float64
    )


def test_sums_of_integers_do_not_overflow():
    x = np.full(1000, 2**30, dtype=np.int32)
    (out,) = rs.calculus_arrays([x], np.ones(1), "integrate")["arrays"]
    np.testing.assert_array_equal(out, np.arange(1000) * 2.0**30)


def test_other_outputs_are_moved():
    sos, _ = rs.butterworth_sos("lowpass", 100.0, freq=5.0)
    assert moved(sos)
    assert moved(rs.window_values("hann", 11))
    values, index = rs.max_arrays(arrays())
    assert moved(values) and moved(index)
    plan = rs.trim_plans(
        np.array([0, 5]),
        np.array([10, 10]),
        np.array([1.0, 1.0]),
        np.array([False, True]),
    )
    assert all(moved(plan[k]) for k in ("start", "offsets", "kind", "a", "b"))
    out = rs.merge_arrays(
        [np.arange(5.0), np.arange(5.0, 10.0)],
        [None, None],
        [False, False],
        np.array([0, 5_000_000_000]),
        np.array([1.0, 1.0]),
        np.array([0, 0]),
    )
    assert moved(out["data"][0]) and out["mask"] == [None]
    np.testing.assert_array_equal(out["data"][0], np.arange(10.0))


VALIDATION = [
    (lambda: rs.detrend_arrays([np.ones(5, np.uint8)], "simple"), "dtype uint8"),
    (lambda: rs.detrend_arrays([np.ones((2, 2))], "simple"), "one-dimensional"),
    (lambda: rs.detrend_arrays([[1.0, 2.0]], "simple"), "numpy array"),
    (lambda: rs.detrend_arrays([np.ones(3)], "foo"), "unknown detrend"),
    (lambda: rs.detrend_arrays([np.ones(3)], "polynomial"), "order"),
    (lambda: rs.detrend_arrays([np.ones(3)], "linear", breakpoints=[-1]), "reakpoint"),
    (lambda: rs.taper_arrays([np.ones(3)], np.ones(2), max_percentage=0.1), "2 values"),
    (
        lambda: rs.taper_arrays([np.ones(3)], np.ones(1), max_percentage=np.inf),
        "finite",
    ),
    (
        lambda: rs.taper_arrays(
            [np.ones(3)], np.ones(1), max_percentage=0.1, side="up"
        ),
        "side",
    ),
    (
        lambda: rs.taper_arrays(
            [np.ones(3)], np.ones(1), max_percentage=0.1, window="kaiser"
        ),
        "beta",
    ),
    (
        lambda: rs.filter_arrays([np.ones(3)], np.array([-1.0]), "lowpass", freq=1.0),
        "sampling",
    ),
    (lambda: rs.filter_arrays([np.ones(3)], np.ones(1), "notch", freq=0.1), "filter"),
    (lambda: rs.filter_arrays([np.ones(3)], np.ones(1), "lowpass"), "freq"),
    (
        lambda: rs.filter_arrays([np.ones(3)], np.ones(1), "bandpass", freq=0.1),
        "freqmin",
    ),
    (lambda: rs.calculus_arrays([np.ones(3)], np.ones(1), "spline"), "method"),
    (
        lambda: rs.calculus_arrays([np.ones(1)], np.ones(1), "differentiate"),
        "too small",
    ),
    (lambda: rs.normalize_arrays([np.ones(3)], masks=[np.zeros(2, bool)]), "length"),
    (lambda: rs.normalize_arrays([np.ones(3)], norms=np.ones(2)), "2 values"),
    (lambda: rs.window_values("nope", 5), "unknown taper"),
    (lambda: rs.window_values("hann", -1), "non-negative"),
    (
        lambda: rs.trim_plans(
            np.array([0]),
            np.array([3]),
            np.array([1.0]),
            np.array([False]),
            start_kind=2,
            start_seconds=np.inf,
        ),
        "finite",
    ),
    (
        lambda: rs.trim_plans(
            np.array([0]), np.array([3]), np.array([1.0, 2.0]), np.array([False])
        ),
        "differ in length",
    ),
    (
        lambda: rs.merge_arrays(
            [np.ones(3)],
            [None],
            [False],
            np.array([0]),
            np.array([1.0]),
            np.array([0]),
            method=5,
        ),
        "merge method",
    ),
    (
        lambda: rs.merge_arrays(
            [np.ones(3), np.ones(3, np.float32)],
            [None, None],
            [False, False],
            np.array([0, 0]),
            np.array([1.0, 1.0]),
            np.array([0, 0]),
        ),
        "dtype",
    ),
    (
        lambda: rs.merge_arrays(
            [np.ones(3)], [None], [False], np.array([0]), np.array([0.0]), np.array([0])
        ),
        "sampling",
    ),
    (
        lambda: rs.merge_arrays(
            [np.ones(3)],
            [None],
            [False],
            np.array([0]),
            np.array([1.0]),
            np.array([0]),
            fill_kind="nope",
        ),
        "fill",
    ),
]


@pytest.mark.parametrize(("call", "match"), VALIDATION)
def test_validation(call, match):
    with pytest.raises(ValueError, match=match):
        call()


# --------------------------------------------------------------------------
# fuzzing: every call succeeds or raises ValueError, never crashes
# --------------------------------------------------------------------------

FUZZ = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
SPECIAL = [0.0, -0.0, np.nan, np.inf, -np.inf, 1e308, -1e308, 5e-324]


def data_arrays(draw_int, draw_float, draw_choice):
    out = []
    for _ in range(draw_int(0, 4)):
        n = draw_int(0, 40)
        dtype = draw_choice(DTYPES)
        x = np.array([draw_float() for _ in range(n)], dtype=np.float64)
        if np.dtype(dtype).kind == "i":
            info = np.iinfo(dtype)
            x = np.nan_to_num(x, nan=0.0, posinf=info.max, neginf=info.min)
            with np.errstate(invalid="ignore"):  # int64 max rounds up as a float
                x = np.clip(x, info.min, info.max).astype(dtype)
        else:
            with np.errstate(over="ignore"):
                x = x.astype(dtype)
        out.append(x)
    return out


class Draws(shared.Draws):
    """:class:`shared.Draws` (choices for a fuzz case: from hypothesis, or
    from a seeded numpy generator for the success-fraction test) with any
    floats."""

    def float(self):
        if self.draw is not None:
            return self.draw(
                st.one_of(st.sampled_from(SPECIAL), st.floats(-1e6, 1e6), st.floats())
            )
        r = self.rng.random()
        if r < 0.05:
            return float(self.rng.choice(SPECIAL))
        return float(self.rng.normal(0, 100))

    def maybe(self, value):
        return value if self.integer(0, 1) else None


def fuzz_case(d: Draws, outcomes: Counter):
    xs = data_arrays(d.integer, d.float, d.choice)
    n = len(xs)
    rates = np.array(
        [d.choice([d.float(), 100.0, 1.0, 20.0]) for _ in range(n)], dtype=float
    )
    entry = d.choice(
        [
            "detrend",
            "taper",
            "filter",
            "calculus",
            "normalize",
            "max",
            "trim",
            "merge",
            "sos",
        ]
    )
    if entry == "detrend":
        method = d.choice(["simple", "linear", "constant", "demean", "polynomial", "x"])
        call = lambda: rs.detrend_arrays(  # noqa: E731
            xs,
            method,
            order=d.choice([None, 0, 1, 3, 50, -1]),
            breakpoints=d.choice([None, [0], [3, 1], [100], [-2]]),
            legacy_obspy=bool(d.integer(0, 1)),
        )
    elif entry == "taper":
        window = d.choice(
            ["hann", "cosine", "kaiser", "gaussian", "general_gaussian", "bad"]
        )
        call = lambda: rs.taper_arrays(  # noqa: E731
            xs,
            rates,
            max_percentage=d.maybe(d.float()),
            max_length=d.maybe(d.float()),
            window=window,
            side=d.choice(["both", "left", "right", "x"]),
            beta=d.maybe(d.float()),
            std=d.maybe(d.float()),
            p=d.maybe(d.float()),
            sig=d.maybe(d.float()),
            masks=[d.maybe(np.zeros(len(x), bool)) for x in xs],
        )
    elif entry == "filter":
        kind = d.choice(["lowpass", "highpass", "bandpass", "bandstop"])
        call = lambda: rs.filter_arrays(  # noqa: E731
            xs,
            rates,
            kind,
            freq=d.float(),
            freqmin=d.float(),
            freqmax=d.float(),
            corners=d.integer(0, 12),
            zerophase=bool(d.integer(0, 1)),
        )
    elif entry == "sos":
        call = lambda: rs.butterworth_sos(  # noqa: E731
            d.choice(["lowpass", "highpass", "bandpass", "bandstop"]),
            d.float(),
            freq=d.float(),
            freqmin=d.float(),
            freqmax=d.float(),
            corners=d.integer(0, 30),
        )
    elif entry == "calculus":
        call = lambda: rs.calculus_arrays(  # noqa: E731
            xs,
            np.array([d.float() for _ in xs], dtype=float),
            d.choice(["differentiate", "integrate"]),
        )
    elif entry == "normalize":
        call = lambda: rs.normalize_arrays(  # noqa: E731
            xs,
            norms=d.maybe(np.array([d.float() for _ in xs], dtype=float)),
            masks=[d.maybe(np.arange(len(x)) % 3 == 0) for x in xs],
        )
    elif entry == "max":

        def call():
            return rs.max_arrays(
                xs, masks=[d.maybe(np.arange(len(x)) % 2 == 0) for x in xs]
            )
    elif entry == "trim":
        starts = np.array([d.integer(-(2**62), 2**62) for _ in xs], dtype=np.int64)
        call = lambda: rs.trim_plans(  # noqa: E731
            starts,
            np.array([len(x) for x in xs], dtype=np.int64),
            rates,
            np.array([bool(d.integer(0, 1)) for _ in xs], dtype=bool),
            start_kind=d.integer(0, 2),
            start_ns=d.integer(-(2**62), 2**62),
            start_seconds=d.float(),
            end_kind=d.integer(0, 2),
            end_ns=d.integer(-(2**62), 2**62),
            end_seconds=d.float(),
            pad=bool(d.integer(0, 1)),
            nearest_sample=bool(d.integer(0, 1)),
        )
    else:
        dtype = d.choice(DTYPES)
        with np.errstate(over="ignore"):  # float64 beyond float32's range
            ys = [
                np.nan_to_num(x, posinf=0.0, neginf=0.0).clip(-1e4, 1e4).astype(dtype)
                if dtype[0] == "i"
                else x.astype(dtype)
                for x in xs
            ]
        rate = d.choice([1.0, 100.0, d.float()])
        call = lambda: rs.merge_arrays(  # noqa: E731
            ys,
            [d.maybe(np.arange(len(y)) % 4 == 0) for y in ys],
            [bool(d.integer(0, 1)) for _ in ys],
            np.array(
                [d.integer(0, 50) * 10**9 + d.integer(-5, 5) * 10**7 for _ in ys],
                dtype=np.int64,
            ),
            np.full(len(ys), rate),
            np.array([d.integer(0, 1) for _ in ys], dtype=np.int64),
            method=d.choice([-1, 0, 1, 2]),
            fill_kind=d.choice(["masked", "latest", "interpolate", "value"]),
            fill_value=d.choice([None, 0, 3]),
            interpolation_samples=d.choice([0, 1, 5, -1, -3]),
            misalignment_threshold=d.choice([0.01, 0.0, 0.5, d.float()]),
        )
    try:
        with np.errstate(all="ignore"):
            call()
    except ValueError:
        outcomes["error"] += 1
    else:
        outcomes["ok"] += 1
    outcomes[entry] += 1


@FUZZ
@given(st.data())
def test_fuzz_bindings(data):
    fuzz_case(Draws(draw=data.draw), Counter())


def test_fuzz_inputs_reach_the_success_path():
    """Over a fixed, seeded sample of fuzz cases, every entry point is
    reached and most calls succeed (``pytest -s`` prints the counts)."""
    outcomes: Counter = Counter()
    rng = np.random.default_rng(SAMPLE_SEED)
    for _ in range(600):
        fuzz_case(Draws(rng=rng), outcomes)
    print(dict(outcomes))
    assert outcomes["ok"] + outcomes["error"] == 600
    assert outcomes["ok"] >= 0.5 * 600
    assert outcomes["error"] >= 0.05 * 600
    for entry in (
        "detrend",
        "taper",
        "filter",
        "calculus",
        "normalize",
        "max",
        "trim",
        "merge",
    ):
        assert outcomes[entry] >= 30, entry


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------

SCRIPT = """
import pickle, sys
import numpy as np
import seis._seis.waveform as rs
rng = np.random.default_rng(0)
def walks(count, npts):
    steps = rng.normal(size=(count, npts))
    return [x[: npts - 13 * k] for k, x in enumerate(np.cumsum(steps, axis=1))]
def kernels(xs):
    rates = np.full(len(xs), 100.0)
    yield rs.detrend_arrays(xs, "linear")
    yield rs.detrend_arrays(xs, "polynomial", order=3)
    yield rs.taper_arrays(xs, rates, max_percentage=0.2, window="kaiser", beta=4.0)
    yield rs.filter_arrays(xs, rates, "bandpass", freqmin=1.0, freqmax=8.0)
    yield rs.calculus_arrays(xs, 1 / rates, "integrate")
    yield rs.normalize_arrays(xs)
inputs = walks(40, 3000), walks(2, 300_000)  # (long ones go in parallel pieces)
rows = [out["arrays"] for xs in inputs for out in kernels(xs)]
pickle.dump(rows, sys.stdout.buffer)
"""


def test_thread_count_does_not_change_results():
    one, _ = run_with_threads(SCRIPT)
    assert [len(rows) for rows in one] == [40] * 6 + [2] * 6


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "import seis._seis.waveform as rs\n"
        "xs = list(np.random.default_rng(0).normal(size=(40, 3000)))\n"
        "rates = np.full(40, 100.0)\n"
        "rs.filter_arrays(xs, rates, 'bandpass', freqmin=1.0, freqmax=5.0)\n"
        "rs.detrend_arrays(xs, 'linear')\n",
        threads=3,
    )


@pytest.mark.parametrize("step", [1.0, 1.25, 2.0, 10 / 3, 7.77])
def test_lanczos_resample_is_obspys(step):
    """ObsPy's ``lanczos_interpolation`` with ``a=20``, also at the ends of
    the trace, where its kernel reaches outside the samples."""
    x = np.random.default_rng(3).standard_normal(1000)
    n = int((len(x) - 1) / step) + 1
    want = lanczos_interpolation(x, 0.0, 1.0, 0.0, step, n, a=20)
    for data in (x, np.repeat(x, 2)[::2]):  # (contiguous, strided)
        got = rs.lanczos_resample(data, step, n)
        assert moved(got)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    # 31 samples at 100 Hz hold 25 at 80 Hz: the last falls on the trace's
    # end but for rounding, where ObsPy's function raises
    with pytest.raises(ValueError):
        lanczos_interpolation(x[:31], 0.0, 1 / 100, 0.0, 1 / 80, 25, a=20)
    short = rs.lanczos_resample(x[:31], (1 / 80) / (1 / 100), 25)
    np.testing.assert_allclose(short[-1], x[30], rtol=0, atol=1e-10)
    for bad in ((x, 0.5, 2), (x, np.nan, 2), (x, step, len(x) + 1), (x, step, -1)):
        with pytest.raises(ValueError):
            rs.lanczos_resample(*bad)


WINDOWS = [
    *((name, {}) for name in ("hann", "hamming", "boxcar", "triang", "bartlett")),
    ("blackman", {}),
    ("blackmanharris", {}),
    ("nuttall", {}),
    ("flattop", {}),
    ("barthann", {}),
    ("bohman", {}),
    ("parzen", {}),
    ("kaiser", {"beta": 6.0}),
    ("gaussian", {"std": 7.5}),
    ("general_gaussian", {"p": 1.5, "sig": 9.0}),
]


@pytest.mark.parametrize(("name", "kwargs"), WINDOWS)
def test_window_values_match_scipy(name, kwargs):
    for m in (0, 1, 2, 3, 10, 51):
        for sym in (True, False):
            ours = rs.window_values(name, m, sym=sym, **kwargs)
            ref = getattr(scipy.signal.windows, name)(m, sym=sym, **kwargs)
            np.testing.assert_allclose(ours, ref, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("corners", [0, 1, 2, 4, 8, 10, 13])
@pytest.mark.parametrize("kind", ["lowpass", "highpass", "bandpass", "bandstop"])
@pytest.mark.parametrize("sr", [1.0, 100.0, 1000.0])
def test_butterworth_sections_match_scipy(corners, kind, sr):
    fe = sr / 2
    if kind in ("lowpass", "highpass"):
        sos, _ = rs.butterworth_sos(kind, sr, freq=0.11 * fe, corners=corners)
        ref = scipy.signal.iirfilter(
            corners, 0.11, btype=kind, ftype="butter", output="sos"
        )
    else:
        sos, _ = rs.butterworth_sos(
            kind, sr, freqmin=0.02 * fe, freqmax=0.4 * fe, corners=corners
        )
        ref = scipy.signal.iirfilter(
            corners, [0.02, 0.4], btype=kind, ftype="butter", output="sos"
        )
    assert sos.shape == ref.shape
    np.testing.assert_allclose(sos, ref, rtol=4e-15, atol=1e-300)
