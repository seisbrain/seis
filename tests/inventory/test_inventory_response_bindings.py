"""The seis._seis.response bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import os
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import seis._seis.response as rs
import shared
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
    response_columns,
    response_list,
    seismometer,
    stream_like,
)
from obspy.core.inventory import Response
from shared import run_with_threads

import seis
from seis._patch import _response
from seis.test import assert_runs_on_seis_pool

DTYPES = ("float64", "float32", "int64", "int32", "int16")


def address(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def moved(a: np.ndarray) -> bool:
    """Owned by a Rust allocation moved into numpy (not copied)."""
    return a.flags.owndata is False and a.base is not None


def columns(n: int = 2) -> dict:
    return response_columns([seismometer(1500.0 + i) for i in range(n)])


def data(n: int = 3, length: int = 2000, dtype: str = "float64", step=7) -> list:
    rng = np.random.default_rng(2)
    made = (rng.standard_normal(length + step * i) * 1e4 for i in range(n))
    return [x.astype(dtype) for x in made]


def remove(xs, cols=None, index=None, delta=None, **kw) -> list:
    """The arrays without their responses, those of ``cols`` in turn."""
    cols = columns() if cols is None else cols
    if index is None:
        n = len(cols["response_offsets"]) - 1
        index = np.arange(len(xs), dtype=np.int64) % max(n, 1)
    delta = np.full(len(xs), 0.005) if delta is None else delta
    removal = rs.Removal([len(x) for x in xs], [cols], index, delta, **kw)
    return removal.process(0, xs)


# --------------------------------------------------------------------------
# zero copy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_samples_reach_rust_without_copies(dtype, monkeypatch):
    """Rust is given those of a patch as they are in it (and borrows them)."""
    seen, removed = [], _response._removed

    def noted(removal, first, rows):
        def process(first, arrays):
            seen.append((arrays, removal.process(first, arrays)))
            return seen[-1][1]

        return removed(SimpleNamespace(process=process), first, rows)

    monkeypatch.setattr(_response, "_removed", noted)
    stream, inventory = stream_like(3)
    for trace, samples in zip(stream, data(dtype=dtype, step=0), strict=True):
        trace.data = samples
    patch = seis.Patch.from_obspy(stream)
    patch.remove_response(inventory)
    ((arrays, made),) = seen
    assert [address(a) for a in arrays] == [address(row) for row in patch.data]
    assert {a.dtype for a in arrays} == {np.dtype(dtype)}
    for a in made:
        assert moved(a) and a.dtype == np.float64


def test_spectra_read_the_frequencies_in_place():
    f = np.linspace(0.0, 50.0, 2001)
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


def test_inputs_are_read_only_and_never_written():
    # Trace data is read-only: the kernels take read-only arrays, never
    # write to them and return new float64 arrays.
    for dtype in ("float64", "float32", "int32"):
        xs = data(dtype=dtype)
        before = [x.copy() for x in xs]
        for x in xs:
            x.flags.writeable = False
        for x, b, a in zip(xs, before, remove(xs), strict=True):
            np.testing.assert_array_equal(x, b)
            assert moved(a) and not np.shares_memory(a, x)


def test_results_are_ordered_like_the_inputs():
    """Each as alone, whatever the others have in common with it."""
    cols = columns(3)
    xs = data(9)
    index = np.array([2, 0, 1, 2, 0, 1, 1, 1, 0], dtype=np.int64)
    deltas = np.array([0.005, 0.01] * 4 + [0.005])
    out = remove(xs, cols, index, deltas)
    for i, x in enumerate(xs):
        (one,) = remove([x], cols, index[i : i + 1], deltas[i : i + 1])
        np.testing.assert_array_equal(out[i], one)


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
        remove(xs, **kw)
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
        return remove(arrays, cols, index, delta, **kw)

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
    # (A view of one value: nothing is allocated before the check.)
    with pytest.raises(ValueError, match="exceed"):
        rs.response_spectra(columns(3), np.broadcast_to(1.0, 2**29))


def test_several_sets_of_responses():
    """As one set with all of them: the same diagnostics, the same results in
    any order, again and again, and the same errors before any sample."""
    barometer = response([polynomial(1, (3.0, 0.5))])
    sets = [seismometer(), barometer], [response([pz(1)], 1.0)]
    cols = response_columns([*sets[0], *sets[1]])
    parts = list(map(response_columns, sets))
    index, delta = np.array([0, 1, 2], np.int64), np.full(3, 0.005)
    xs = data(3)
    npts = [len(x) for x in xs]
    for kw in ({}, {"output": "DEF"}, {"end_stage": 1, "pre_filt": [1.0, 2, 30, 40]}):
        one = rs.Removal(npts, [cols], index, delta, **kw)
        kept = rs.Removal(npts, parts, index, delta, **kw)
        assert kept.report.keys() == one.report.keys()
        for name, values in kept.report.items():
            np.testing.assert_array_equal(values, one.report[name])
        done = one.process(0, xs)
        for first, stop in ((2, 3), (0, 3), (1, 3), (0, 1), (1, 1)):
            made = kept.process(first, xs[first:stop])
            for a, b in zip(made, done[first:stop], strict=True):
                assert a.tobytes() == b.tobytes()
        for first, arrays in ((0, [xs[0][1:]]), (3, xs[:1]), (2, xs[1:]), (9, xs)):
            with pytest.raises(ValueError, match="another length than was stated"):
                kept.process(first, arrays)
    for lengths, wrong, kw in (
        (npts, (index[:1], delta), {}),
        (npts, (index + 1, delta), {}),
        (npts, (index, np.zeros(3)), {"names": ["a", "b", "c"]}),
        ([5, 0, 5], (index, delta), {}),
        (npts, (index, delta), {"start_stage": 2}),
        (npts, (index, delta), {"taper_fraction": 2.0}),
    ):
        with pytest.raises(ValueError) as one:
            rs.Removal(lengths, [cols], *wrong, **kw)
        with pytest.raises(ValueError) as found:
            rs.Removal(lengths, parts, *wrong, **kw)
        assert str(found.value) == str(one.value)


def test_errors_name_the_response():
    cols = response_columns([seismometer(), response([pz(1)], 1.0)])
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


class Draws(shared.Draws):
    """:class:`shared.Draws` (choices for a fuzz case: from hypothesis, or
    from a seeded numpy generator for the success-fraction test) with any
    floats."""

    def float(self):
        if self.draw is not None:
            return self.draw(
                st.one_of(st.sampled_from(SPECIAL), st.floats(-1e3, 1e3), st.floats())
            )
        if self.rng.random() < 0.05:
            return float(self.rng.choice(SPECIAL))
        return float(self.rng.normal(0, 30))

    def finite(self):
        """A float ObsPy's types accept (they refuse NaN and infinities)."""
        x = self.float()
        return x if np.isfinite(x) else 1e300

    def rare(self, usual, odd):
        """``odd`` one time in twelve, else ``usual`` (so that most calls
        get past validation)."""
        return odd if self.integer(0, 11) == 0 else usual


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
    lambda d, q: fir(q, 1.0, 1.0, [d.finite() for _ in range(d.integer(0, 70))]),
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
    responses = [fuzz_response(d) for _ in range(d.integer(0, 3))]
    try:
        cols = response_columns(responses)
    except ValueError:
        outcomes["compile"] += 1
        return
    # Non-finite and odd values straight into the columns.
    for _ in range(d.rare(0, d.integer(1, 3))):
        name = d.choice(FLOAT_COLUMNS)
        if len(cols[name]):
            cols[name][d.integer(0, len(cols[name]) - 1)] = d.float()
    if len(cols["kind"]) and not d.integer(0, 9):
        cols["kind"][d.integer(0, len(cols["kind"]) - 1)] = d.integer(-1, 12)
    output = d.rare(d.choice(["VEL", "DISP", "ACC", "DEF"]), "x")
    stages = {
        "start_stage": d.rare(None, d.choice([1, 2, -3])),
        "end_stage": d.rare(None, d.choice([1, 3])),
    }
    entry = d.choice(["spectra", "remove"])
    if entry == "spectra":
        f = np.array(
            [d.choice([d.float(), 1.0, 10.0]) for _ in range(d.integer(0, 30))]
        )
        if d.integer(0, 1):
            f = np.fft.rfftfreq(2 * d.integer(1, 1500), d.choice([0.01, 0.005, 1.0]))

        def call():
            return rs.response_spectra(cols, f, output=output, **stages)
    else:
        n = d.integer(0, 4)
        xs = []
        for _ in range(n):
            length = d.rare(d.choice([1, 2, 3, 100, d.integer(1, 3000)]), 0)
            x = np.array([d.choice([d.float(), 1.0]) for _ in range(min(length, 20))])
            xs.append(np.resize(x, length).astype(d.choice(DTYPES[:2])))
        last = max(len(responses) - 1, 0)
        picks = [d.rare(d.integer(0, last), d.choice([-1, last + 1])) for _ in range(n)]
        index = np.array(picks, dtype=np.int64)
        delta = np.array([d.rare(d.choice([0.01, 0.005]), d.float()) for _ in range(n)])
        pre = d.rare(
            d.choice([None, [0.01, 0.02, 10.0, 20.0]]), [d.float() for _ in range(4)]
        )

        def call():
            return remove(
                xs,
                cols,
                index,
                delta,
                output=output,
                water_level=d.choice([None, 0.0, 60.0, d.float()]),
                pre_filt=pre,
                zero_mean=bool(d.integer(0, 1)),
                taper=bool(d.integer(0, 1)),
                taper_fraction=d.rare(d.choice([0.05, 1.0]), d.float()),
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
    fuzz_case(Draws(draw=data.draw), Counter())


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


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------

SCRIPT = """
import pickle, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from inventory_helpers import (
    gain, response, response_columns, response_list, seismometer
)
import seis._seis.response as rs
responses = [seismometer(1500.0 + i, fir_taps=64 + 50 * (i % 3)) for i in range(12)]
responses.append(response([response_list(1), gain(2)], None))
cols = response_columns(responses)
out = [rs.response_spectra(cols, np.linspace(0.0, 100.0, 15001))["spectra"]]
rng = np.random.default_rng(1)
xs = [rng.standard_normal(500 + 997 * (i % 7)) for i in range(60)]
index = np.arange(60, dtype=np.int64) % len(responses)
delta = np.where(np.arange(60) % 2, 0.005, 0.01)
def remove(xs, *args, **options):
    removal = rs.Removal([len(x) for x in xs], [cols], *args, **options)
    out.extend(removal.process(0, xs))
remove(xs, index, delta, pre_filt=[0.1, 0.2, 20.0, 40.0])
long = [rng.standard_normal(2_000_000) for _ in range(3)]
remove(long, np.zeros(3, np.int64), np.full(3, 0.005))
pickle.dump(out, sys.stdout.buffer)
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[os.path.dirname(here), here])
    assert len(one) == 64


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    here = os.path.dirname(os.path.abspath(__file__))
    assert_runs_on_seis_pool(
        f"import sys\nsys.path[:0] = [{os.path.dirname(here)!r}, {here!r}]\n"
        "import numpy as np\n"
        "from inventory_helpers import response_columns, seismometer, stream_like\n"
        "import seis\n"
        "import seis._seis.response as rs\n"
        "cols = response_columns([seismometer()] * 8)\n"
        "rs.response_spectra(cols, np.linspace(0.0, 100.0, 50001))\n"
        "st, inv = stream_like(40)\n"
        "seis.spool(st).remove_response(inv)\n",
        threads=3,
    )
