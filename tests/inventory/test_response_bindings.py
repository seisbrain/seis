"""The aseis._aseis.response bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections import Counter

import aseis._aseis.response as rs
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from inventory_helpers import (
    coefficients,
    dec,
    digital_pz,
    digitizer,
    fir,
    gain,
    polynomial,
    pz,
    response,
    response_list,
    seismometer,
)
from obspy.core.inventory import Response

from aseis.inventory import fft_frequencies
from aseis.inventory._compile import compile_responses
from aseis.testing import assert_runs_on_aseis_pool

DTYPES = ("float64", "float32", "int64", "int32", "int16")


def address(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def moved(a: np.ndarray) -> bool:
    """Owned by a Rust allocation moved into numpy (not copied)."""
    return a.flags.owndata is False and a.base is not None


def columns(n: int = 2) -> dict:
    return compile_responses([seismometer(1500.0 + i) for i in range(n)])


def data(n: int = 3, length: int = 2000, dtype: str = "float64") -> list:
    rng = np.random.default_rng(2)
    return [(rng.standard_normal(length + 7 * i) * 1e4).astype(dtype) for i in range(n)]


def remove(xs, cols=None, **kw):
    cols = columns() if cols is None else cols
    n = len(cols["response_offsets"]) - 1
    return rs.remove_response_arrays(
        xs,
        cols,
        np.arange(len(xs), dtype=np.int64) % max(n, 1),
        np.full(len(xs), 0.005),
        **kw,
    )


# --------------------------------------------------------------------------
# zero copy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_inputs_reach_rust_without_copies(dtype):
    xs = data(dtype=dtype)
    out = remove(xs, _debug_input_addresses=True)
    assert out["_input_addresses"] == [address(x) for x in xs]
    for a in out["arrays"]:
        assert moved(a) and a.dtype == np.float64
    out = rs.divide_arrays(xs, np.full(len(xs), 3.0), _debug_input_addresses=True)
    assert out["_input_addresses"] == [address(x) for x in xs]
    for a in out["arrays"]:
        assert moved(a)
        assert a.dtype == (np.float32 if dtype == "float32" else np.float64)


def test_spectra_read_the_frequencies_in_place():
    f = fft_frequencies(0.01, 4000)
    out = rs.response_spectra(columns(), f, _debug_input_addresses=True)
    assert out["_input_addresses"] == [address(f)]
    for key in (
        "spectra",
        "sensitivity_mismatch",
        "list_extrapolated",
        "polynomial_offset",
    ):
        assert moved(out[key])
    assert out["spectra"].shape == (2, len(f))
    # A strided view is read as it is (copied once inside, same result).
    strided = np.repeat(f, 2)[::2]
    np.testing.assert_array_equal(
        rs.response_spectra(columns(), strided)["spectra"], out["spectra"]
    )


def test_inplace_writes_into_the_input():
    xs = data()
    copies = [x.copy() for x in xs]
    out = remove(xs, inplace=True, _debug_input_addresses=True)
    assert out["arrays"] == [None] * len(xs)
    assert out["_input_addresses"] == [address(x) for x in xs]
    for x, r in zip(xs, remove(copies)["arrays"], strict=True):
        np.testing.assert_array_equal(x, r)
    ys = data()
    before = [y.copy() for y in ys]
    assert rs.divide_arrays(ys, np.full(3, 4.0), inplace=True)["arrays"] == [None] * 3
    for y, b in zip(ys, before, strict=True):
        np.testing.assert_array_equal(y, b / 4.0)


def test_inplace_falls_back_to_new_arrays():
    ro = data(1)[0]
    ro.flags.writeable = False
    for x in (
        ro,
        data(1, 4001)[0][::2],
        data(1, dtype="float32")[0],
        data(1, dtype="int32")[0],
    ):
        before = x.copy()
        out = remove([x], inplace=True)["arrays"][0]
        assert out is not None and out.dtype == np.float64
        np.testing.assert_array_equal(x, before)


def test_inplace_aliasing_is_rejected():
    x = data(1)[0]
    before = x.copy()
    for call in (
        lambda: remove([x, x], inplace=True),
        lambda: rs.divide_arrays([x, x], np.ones(2), inplace=True),
    ):
        with pytest.raises(ValueError, match="shares memory"):
            call()
    np.testing.assert_array_equal(x, before)


def test_float32_division_rounds_like_numpy():
    x = (np.random.default_rng(3).standard_normal(10_000) * 1e5).astype(np.float32)
    for d in (3.0, 1e-7, 1234.5678, 1 / 3):
        out = rs.divide_arrays([x], np.array([d]))["arrays"][0]
        np.testing.assert_array_equal(out, x / d)
        assert out.dtype == np.float32


def test_results_are_ordered_like_the_inputs():
    """Traces are processed grouped by response and length; the outputs
    come back in input order."""
    cols = columns(3)
    xs = data(9)
    index = np.array([2, 0, 1, 2, 0, 1, 1, 1, 0], dtype=np.int64)
    deltas = np.array([0.005, 0.01] * 4 + [0.005])
    out = rs.remove_response_arrays(
        xs, cols, index, deltas, _debug_input_addresses=True
    )
    assert out["_input_addresses"] == [address(x) for x in xs]
    for i, x in enumerate(xs):
        one = rs.remove_response_arrays([x], cols, index[i : i + 1], deltas[i : i + 1])
        np.testing.assert_array_equal(out["arrays"][i], one["arrays"][0])


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def broken(**changes):
    cols = columns()
    for k, v in changes.items():
        if v is None:
            del cols[k]
        else:
            cols[k] = v
    return cols


BAD_COLUMNS = [
    (broken(kind=None), "lacks the column"),
    (broken(input_units=None), "lacks the column"),
    (broken(sequence=np.zeros(1, np.int64)), "sequence has 1 values"),
    (broken(gain=np.zeros(1)), "gain has 1 values"),
    (broken(input_units=["M/S"]), "input_units has 1 values"),
    (broken(input_units=[1, 2, 3, 4, 5, 6]), "input_units"),
    (broken(response_offsets=np.array([0, 9, 6], np.int64)), "offsets"),
    (broken(response_offsets=np.array([1, 3, 6], np.int64)), "offsets"),
    (broken(coefficient_offsets=np.zeros(3, np.int64)), "coefficient_offsets"),
    (broken(kind=np.array([1, 6, 7, 1, 6, 99], np.int64)), "not a stage kind"),
    (broken(kind=np.zeros(6, np.float64)), "kind"),
    (broken(zeros=np.zeros(4)), "zeros"),
    (broken(list_amplitude=np.zeros(3)), "list_amplitude has 3 values"),
]


@pytest.mark.parametrize("cols, match", BAD_COLUMNS)
def test_bad_columns(cols, match):
    for call in (
        lambda: rs.response_spectra(cols, np.ones(3)),
        lambda: remove(data(2), cols),
    ):
        with pytest.raises(ValueError, match=match):
            call()


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"output": "SPEED"}, "output"),
        ({"water_level": np.nan}, "water_level"),
        ({"pre_filt": [1.0, 2.0, 3.0]}, "pre_filt"),
        ({"pre_filt": [4.0, 3.0, 2.0, 1.0]}, "pre_filt"),
        ({"taper_fraction": -0.5}, "taper_fraction"),
        ({"start_stage": 9}, "no stages"),
    ],
)
def test_bad_removal_options(kw, match):
    xs = data(2)
    before = [x.copy() for x in xs]
    with pytest.raises(ValueError, match=match):
        remove(xs, inplace=True, **kw)
    for x, b in zip(xs, before, strict=True):
        np.testing.assert_array_equal(x, b)


def test_bad_traces():
    cols = columns()
    xs = data(2)
    one = np.zeros(1, np.int64)

    def call(arrays=None, index=None, delta=None, **kw):
        arrays = xs if arrays is None else arrays
        index = np.zeros(2, np.int64) if index is None else index
        delta = np.full(2, 0.01) if delta is None else delta
        return rs.remove_response_arrays(arrays, cols, index, delta, **kw)

    for kw, match in (
        ({"index": one}, "response_index has 1 values"),
        ({"delta": np.ones(3)}, "delta has 3 values"),
        ({"index": np.array([0, 5], np.int64)}, "out of range"),
        ({"index": np.array([0, -1], np.int64)}, "out of range"),
        ({"delta": np.array([0.01, 0.0])}, "sample interval"),
        ({"delta": np.array([0.01, np.nan])}, "sample interval"),
        ({"arrays": [xs[0], np.zeros(0)]}, "no samples"),
        ({"arrays": [xs[0], np.zeros(3, np.uint8)]}, "dtype"),
        ({"arrays": [xs[0], np.zeros((2, 2))]}, "dimension"),
        ({"arrays": [xs[0], "x"]}, ""),
    ):
        with pytest.raises((ValueError, TypeError), match=match):
            call(**kw)
    with pytest.raises(ValueError, match=r"^S1\.HHZ: .*sample interval"):
        call(delta=np.array([0.01, -1.0]), names=["S0.HHZ", "S1.HHZ"])
    with pytest.raises(ValueError, match="divisors has 1 values"):
        rs.divide_arrays(xs, np.ones(1))
    # (A view of one value: nothing is allocated before the check.)
    with pytest.raises(ValueError, match="exceed"):
        rs.response_spectra(columns(3), np.broadcast_to(1.0, 2**29))


def test_errors_name_the_response():
    cols = compile_responses([seismometer(), response([pz(1)], 1.0)])
    with pytest.raises(ValueError, match=r"^second: no stages"):
        rs.response_spectra(cols, np.ones(2), start_stage=2, names=["first", "second"])
    with pytest.raises(ValueError, match=r"^response 1: no stages"):
        rs.response_spectra(cols, np.ones(2), start_stage=2)
    # (Fewer names than responses: the position.)
    with pytest.raises(ValueError, match=r"^response 1: no stages"):
        rs.response_spectra(cols, np.ones(2), start_stage=2, names=["first"])


# --------------------------------------------------------------------------
# fuzzing: every call succeeds or raises ValueError, never crashes
# --------------------------------------------------------------------------

FUZZ = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
SPECIAL = [0.0, -0.0, np.nan, np.inf, -np.inf, 1e308, -1e308, 5e-324, 1e-300]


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
                st.one_of(st.sampled_from(SPECIAL), st.floats(-1e3, 1e3), st.floats())
            )
        if self.rng.random() < 0.05:
            return float(self.rng.choice(SPECIAL))
        return float(self.rng.normal(0, 30))

    def finite(self):
        """A float ObsPy's types accept (they refuse NaN and infinities)."""
        x = self.float()
        return x if np.isfinite(x) else 1e300

    def choice(self, options):
        if self.data is not None:
            return self.data.draw(st.sampled_from(options))
        return options[int(self.rng.integers(len(options)))]

    def rare(self, usual, odd):
        """``odd`` one time in twelve, else ``usual`` (so that most calls
        get past validation)."""
        return odd if self.int(0, 11) == 0 else usual


STAGES = (
    lambda d, q: pz(
        q, d.choice([3.0, None, d.finite()]), d.choice([1.0, 0.0, d.finite()])
    ),
    lambda d, q: pz(
        q, 3.0, 1.0, hz=True, zeros=d.choice([(), (0j,), (d.finite() + 0j,)])
    ),
    lambda d, q: digital_pz(
        q, 2.0, d.choice([1.0, 5.0]), correction=d.choice([0.0, 0.3])
    ),
    lambda d, q: coefficients(
        q, 1.0, 1.0, (0.2, d.finite()), d.choice([(), (1.0, -0.5)])
    ),
    lambda d, q: coefficients(
        q, 1.0, 1.0, (1.0, d.finite()), (1.0, 2.0), kind="ANALOG (HERTZ)", **dec()
    ),
    lambda d, q: fir(q, 1.0, 1.0, [d.finite() for _ in range(d.int(0, 70))]),
    lambda d, q: fir(q, 1.0, 1.0, (0.1, 0.4), symmetry=d.choice(["ODD", "EVEN"])),
    lambda d, q: fir(q, 1.0, 1.0, (0.5, 0.5), **dec(rate=d.rare(100.0, d.finite()))),
    lambda d, q: digitizer(q, d.choice([1000.0, d.finite()])),
    lambda d, q: gain(q, d.finite(), d.choice([1.0, d.finite()])),
    lambda d, q: response_list(q),
    lambda d, q: polynomial(
        q,
        d.rare(d.choice([(1.0,), (0.5, 2.0)]), d.choice([(1.0, 0.0), (1.0, 2.0, 3.0)])),
    ),
)


def fuzz_response(d: Draws):
    n = d.choice([1, 2, 3, 4, 0])
    seq = [d.rare(q + 1, d.choice([q, 0])) for q in range(n)]
    stages = [d.choice(STAGES)(d, q) for q in seq]
    if not stages:
        return Response(response_stages=[])
    units = d.rare(d.choice(["M/S", "M", "M/S**2"]), d.choice(["PA", "FOO", None]))
    stages[0].input_units = units
    sens = d.choice([None, 1500.0, d.finite()])
    return response(stages, sens, d.choice([1.0, 0.0, d.finite()]))


FLOAT_COLUMNS = (
    "sensitivity",
    "sensitivity_frequency",
    "gain",
    "gain_frequency",
    "a0",
    "normalization_frequency",
    "input_rate",
    "correction",
    "coefficients",
    "denominators",
    "list_frequency",
    "list_amplitude",
    "list_phase",
)


def fuzz_case(d: Draws, outcomes: Counter):
    responses = [fuzz_response(d) for _ in range(d.int(0, 3))]
    try:
        cols = compile_responses(responses)
    except ValueError:
        outcomes["compile"] += 1
        return
    # Non-finite and odd values straight into the columns.
    for _ in range(d.rare(0, d.int(1, 3))):
        name = d.choice(FLOAT_COLUMNS)
        if len(cols[name]):
            cols[name][d.int(0, len(cols[name]) - 1)] = d.float()
    if len(cols["kind"]) and not d.int(0, 9):
        cols["kind"][d.int(0, len(cols["kind"]) - 1)] = d.int(-1, 12)
    output = d.rare(d.choice(["VEL", "DISP", "ACC", "DEF"]), "x")
    stages = {
        "start_stage": d.rare(None, d.choice([1, 2, -3])),
        "end_stage": d.rare(None, d.choice([1, 3])),
    }
    entry = d.choice(["spectra", "remove"])
    if entry == "spectra":
        f = np.array([d.choice([d.float(), 1.0, 10.0]) for _ in range(d.int(0, 30))])
        if d.int(0, 1):
            f = fft_frequencies(d.choice([0.01, 0.005, 1.0]), d.int(0, 3000))

        def call():
            return rs.response_spectra(cols, f, output=output, **stages)
    else:
        n = d.int(0, 4)
        xs = []
        for _ in range(n):
            length = d.rare(d.choice([1, 2, 3, 100, d.int(1, 3000)]), 0)
            x = np.array([d.choice([d.float(), 1.0]) for _ in range(min(length, 20))])
            xs.append(np.resize(x, length).astype(d.choice(DTYPES[:2])))
        last = max(len(responses) - 1, 0)
        picks = [d.rare(d.int(0, last), d.choice([-1, last + 1])) for _ in range(n)]
        index = np.array(picks, dtype=np.int64)
        delta = np.array([d.rare(d.choice([0.01, 0.005]), d.float()) for _ in range(n)])
        pre = d.rare(
            d.choice([None, [0.01, 0.02, 10.0, 20.0]]), [d.float() for _ in range(4)]
        )

        def call():
            return rs.remove_response_arrays(
                xs,
                cols,
                index,
                delta,
                output=output,
                water_level=d.choice([None, 0.0, 60.0, d.float()]),
                pre_filt=pre,
                zero_mean=bool(d.int(0, 1)),
                taper=bool(d.int(0, 1)),
                taper_fraction=d.rare(d.choice([0.05, 1.0]), d.float()),
                inplace=bool(d.int(0, 1)),
                **stages,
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
    """Over a fixed, seeded sample of fuzz cases, both entry points are
    reached and many calls succeed (``pytest -s`` prints the counts)."""
    outcomes: Counter = Counter()
    rng = np.random.default_rng(20261215)
    for _ in range(600):
        fuzz_case(Draws(rng=rng), outcomes)
    print(dict(outcomes))
    calls = outcomes["ok"] + outcomes["error"]
    assert calls + outcomes["compile"] == 600
    assert outcomes["ok"] >= 0.3 * calls
    assert outcomes["error"] >= 0.05 * calls
    assert outcomes["spectra"] >= 150 and outcomes["remove"] >= 150


def test_compile_rejects_partial_decimations():
    st_ = fir(2)
    st_.decimation_factor = None
    with pytest.raises(ValueError, match="response 0: If a decimation is given"):
        compile_responses([response([pz(1), st_], 1.0)])


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------

SCRIPT = """
import pickle, sys, warnings
import numpy as np
sys.path[:0] = [{tests!r}, {here!r}]
warnings.simplefilter("ignore")
from inventory_helpers import seismometer, response, response_list, gain
from aseis.inventory import response_spectrum, fft_frequencies
import aseis._aseis.response as rs
from aseis.inventory._compile import compile_responses
responses = [seismometer(1500.0 + i, fir_taps=64 + 50 * (i % 3)) for i in range(12)]
responses.append(response([response_list(1), gain(2)], None))
out = [response_spectrum(responses, fft_frequencies(0.005, 30000))]
cols = compile_responses(responses)
rng = np.random.default_rng(1)
xs = [rng.standard_normal(500 + 997 * (i % 7)) for i in range(60)]
index = np.arange(60, dtype=np.int64) % len(responses)
delta = np.where(np.arange(60) % 2, 0.005, 0.01)
res = rs.remove_response_arrays(xs, cols, index, delta, pre_filt=[0.1, 0.2, 20.0, 40.0])
out.extend(res["arrays"])
long = [rng.standard_normal(2_000_000) for _ in range(3)]
res = rs.remove_response_arrays(long, cols, np.zeros(3, np.int64), np.full(3, 0.005))
out.extend(res["arrays"])
pickle.dump(out, sys.stdout.buffer)
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    script = SCRIPT.format(tests=os.path.dirname(here), here=here)
    results = []
    for threads in ("1", "4"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, check=True
        )
        results.append(pickle.loads(proc.stdout))
    assert len(results[0]) == len(results[1]) == 64
    for a, b in zip(*results, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_aseis_pool():
    here = os.path.dirname(os.path.abspath(__file__))
    assert_runs_on_aseis_pool(
        f"import sys\nsys.path[:0] = [{os.path.dirname(here)!r}, {here!r}]\n"
        "import numpy as np\n"
        "from inventory_helpers import seismometer, stream_like\n"
        "import aseis.waveform\n"
        "from aseis.inventory import response_spectrum, fft_frequencies\n"
        "response_spectrum([seismometer()] * 8, fft_frequencies(0.005, 100000))\n"
        "st, inv = stream_like(40)\n"
        "aseis.waveform.from_obspy(st).remove_response(inv)\n"
        "aseis.waveform.from_obspy(st).remove_sensitivity(inv)\n",
        threads=3,
    )
