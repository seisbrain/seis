"""The aseis._aseis.waveform bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections import Counter

import aseis._aseis.waveform as rs
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aseis.testing import assert_runs_on_aseis_pool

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
def test_inplace_writes_into_the_input(name):
    xs = arrays()
    copies = [x.copy() for x in xs]
    out = KERNELS[name](xs, inplace=True, _debug_input_addresses=True)
    assert out["arrays"] == [None] * len(xs)
    assert out["_input_addresses"] == [address(x) for x in xs]
    ref = KERNELS[name](copies)["arrays"]
    for x, r in zip(xs, ref, strict=True):
        np.testing.assert_array_equal(x, r)


def test_inplace_falls_back_to_new_arrays():
    # Read-only, strided, float32 and integer inputs cannot be written in
    # place: a new array comes back and the input is unchanged.
    ro = np.arange(10.0)
    ro.flags.writeable = False
    for x in (ro, np.arange(20.0)[::2], np.arange(10, dtype=np.float32), np.arange(10)):
        before = x.copy()
        out = rs.detrend_arrays([x], "demean", inplace=True)["arrays"][0]
        assert out is not None
        np.testing.assert_array_equal(x, before)


def test_inplace_aliasing_is_rejected():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="shares memory"):
        rs.detrend_arrays([x, x], "demean", inplace=True)
    np.testing.assert_array_equal(x, np.arange(10.0))


def test_keep_float32():
    x = np.arange(10, dtype=np.float32)
    assert rs.detrend_arrays([x], "demean")["arrays"][0].dtype == np.float32
    assert (
        rs.detrend_arrays([x], "demean", keep_float32=False)["arrays"][0].dtype
        == np.float64
    )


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


class Draws:
    """Choices for a fuzz case: from hypothesis, or from a seeded numpy
    generator for the success-fraction test."""

    def __init__(self, data=None, rng=None):
        self.data, self.rng = data, rng

    def int(self, lo, hi):
        if self.data is not None:
            return self.data.draw(st.integers(lo, hi))
        return int(self.rng.integers(lo, hi + 1))

    def float(self):
        if self.data is not None:
            return self.data.draw(
                st.one_of(st.sampled_from(SPECIAL), st.floats(-1e6, 1e6), st.floats())
            )
        r = self.rng.random()
        if r < 0.05:
            return float(self.rng.choice(SPECIAL))
        return float(self.rng.normal(0, 100))

    def choice(self, options):
        if self.data is not None:
            return self.data.draw(st.sampled_from(options))
        return options[int(self.rng.integers(len(options)))]

    def maybe(self, value):
        return value if self.int(0, 1) else None


def fuzz_case(d: Draws, outcomes: Counter):
    xs = data_arrays(d.int, d.float, d.choice)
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
    inplace = bool(d.int(0, 1))
    if entry == "detrend":
        method = d.choice(["simple", "linear", "constant", "demean", "polynomial", "x"])
        call = lambda: rs.detrend_arrays(  # noqa: E731
            xs,
            method,
            order=d.choice([None, 0, 1, 3, 50, -1]),
            breakpoints=d.choice([None, [0], [3, 1], [100], [-2]]),
            legacy_obspy=bool(d.int(0, 1)),
            inplace=inplace,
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
            inplace=inplace,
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
            corners=d.int(0, 12),
            zerophase=bool(d.int(0, 1)),
            inplace=inplace,
        )
    elif entry == "sos":
        call = lambda: rs.butterworth_sos(  # noqa: E731
            d.choice(["lowpass", "highpass", "bandpass", "bandstop"]),
            d.float(),
            freq=d.float(),
            freqmin=d.float(),
            freqmax=d.float(),
            corners=d.int(0, 30),
        )
    elif entry == "calculus":
        call = lambda: rs.calculus_arrays(  # noqa: E731
            xs,
            np.array([d.float() for _ in xs], dtype=float),
            d.choice(["differentiate", "integrate"]),
            inplace=inplace,
        )
    elif entry == "normalize":
        call = lambda: rs.normalize_arrays(  # noqa: E731
            xs,
            norms=d.maybe(np.array([d.float() for _ in xs], dtype=float)),
            masks=[d.maybe(np.arange(len(x)) % 3 == 0) for x in xs],
            inplace=inplace,
        )
    elif entry == "max":

        def call():
            return rs.max_arrays(
                xs, masks=[d.maybe(np.arange(len(x)) % 2 == 0) for x in xs]
            )
    elif entry == "trim":
        starts = np.array([d.int(-(2**62), 2**62) for _ in xs], dtype=np.int64)
        call = lambda: rs.trim_plans(  # noqa: E731
            starts,
            np.array([len(x) for x in xs], dtype=np.int64),
            rates,
            np.array([bool(d.int(0, 1)) for _ in xs], dtype=bool),
            start_kind=d.int(0, 2),
            start_ns=d.int(-(2**62), 2**62),
            start_seconds=d.float(),
            end_kind=d.int(0, 2),
            end_ns=d.int(-(2**62), 2**62),
            end_seconds=d.float(),
            pad=bool(d.int(0, 1)),
            nearest_sample=bool(d.int(0, 1)),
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
            [bool(d.int(0, 1)) for _ in ys],
            np.array(
                [d.int(0, 50) * 10**9 + d.int(-5, 5) * 10**7 for _ in ys],
                dtype=np.int64,
            ),
            np.full(len(ys), rate),
            np.array([d.int(0, 1) for _ in ys], dtype=np.int64),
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
    fuzz_case(Draws(data=data), Counter())


def test_fuzz_inputs_reach_the_success_path():
    """Over a fixed, seeded sample of fuzz cases, every entry point is
    reached and most calls succeed (``pytest -s`` prints the counts)."""
    outcomes: Counter = Counter()
    rng = np.random.default_rng(20261214)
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
sys.path.insert(0, {here!r})
from waveform_helpers import stream
from aseis.waveform import from_obspy
st = from_obspy(stream(40, 3000))
out = []
out.append(st.detrend("linear"))
out.append(st.detrend("polynomial", order=3))
out.append(st.taper(0.2, type="kaiser", beta=4.0))
out.append(st.filter("bandpass", freqmin=1.0, freqmax=8.0, zerophase=True))
out.append(st.differentiate())
out.append(st.integrate())
out.append(st.normalize(global_max=True))
t = st[0].stats.starttime
out.append(st.trim(t - 1, t + 5, pad=True, fill_value=0.0))
pieces = st.slice(t, t + 3) + st.slice(t + 2.5, t + 6) + st.slice(t + 7, t + 9)
out.append(pieces.merge(method=1, fill_value="interpolate",
                        interpolation_samples=3))
long = from_obspy(stream(2, 300_000))  # processed in parallel pieces
out.append(long.normalize())
out.append(long.copy().normalize(inplace=True))
out.append(long.taper(0.5))
out.append(long.copy().taper(0.5, inplace=True))
out.append(long.detrend("demean"))
rows = [[(tr.id, tr.stats.starttime.ns, np.asarray(tr.data)) for tr in s] for s in out]
pickle.dump(rows, sys.stdout.buffer)
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    results = []
    for threads in ("1", "4"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, "-c", SCRIPT.format(here=here)],
            env=env,
            capture_output=True,
            check=True,
        )
        results.append(pickle.loads(proc.stdout))
    for one, four in zip(*results, strict=True):
        assert len(one) == len(four) > 0
        for a, b in zip(one, four, strict=True):
            assert a[:2] == b[:2]
            np.testing.assert_array_equal(a[2], b[2])


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_aseis_pool():
    assert_runs_on_aseis_pool(
        "import aseis\n"
        "st = aseis.read()\n"
        "st.filter('bandpass', freqmin=1.0, freqmax=5.0)\n"
        "st.detrend('linear').taper(0.1).integrate().normalize()\n"
        "st.merge()\n",
        threads=3,
    )
