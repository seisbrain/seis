"""Differential tests of aseis.waveform against ObsPy 1.5.2 and SciPy.

Each test runs the same method with the same arguments on an aseis object
and on a plain ObsPy copy, and compares data, dtype, masks, start time,
length and ``stats.processing`` (``assert_same``).

Tolerances (relative to the largest absolute reference sample):

- exact (0): ``detrend`` simple/constant/demean, ``differentiate``,
  ``integrate``, ``normalize``, ``trim``, ``slice`` and ``merge``.
- 1e-15: ``taper`` with the window types whose values are rational or
  use only ``cos`` (numpy's SIMD ``cos`` can differ from the C
  library's by one ulp).
- 1e-11: Butterworth ``filter``. The design repeats SciPy's operations in
  SciPy's order, but numpy evaluates ``tan`` (the frequency pre-warping)
  with its own SIMD code, which can differ from the C library's by one
  ulp; the sections then differ by a few ulps (4e-15 relative, checked
  directly against ``scipy.signal.iirfilter``) and the recursive filter
  carries that into the output: measured at most 1.5e-13 for orders up
  to 10.
- 1e-12: ``detrend`` linear (a closed-form least-squares line against
  LAPACK's ``gelsd`` in ``scipy.signal.detrend``; both are backward
  stable, measured differences 2e-16).
- 1e-9: ``detrend`` polynomial up to order 5 (aseis projects on
  orthonormal discrete polynomials, numpy's ``polyfit`` solves a scaled
  Vandermonde system whose condition number grows like ``n**order``;
  measured differences up to 1e-11 at order 5 on 10^4 samples).
- 1e-13: tapers whose windows use ``exp``, ``sin``, ``pow`` or the Bessel
  ``i0`` (libm versus numpy's SIMD functions, and a power series for
  ``i0`` against Cephes: a few ulp).
- float32 data: 8 float32 ulps (9.5e-7): ObsPy keeps float32 data in
  float32 and computes some steps (SciPy's ``lstsq``, numpy's float32
  sums) in float32, aseis computes in float64 and rounds once.
"""

from __future__ import annotations

import warnings

import aseis._aseis.waveform as rs
import numpy as np
import obspy
import pytest
import scipy.signal
from obspy import UTCDateTime
from waveform_helpers import (
    DTYPES,
    LENGTHS,
    T0,
    assert_same,
    real_stream,
    stream,
    tolerance,
    trace,
)

from aseis.waveform import Stream, Trace, from_obspy


def both(obj):
    """(aseis copy, ObsPy copy) of an ObsPy object."""
    return from_obspy(obj.copy()), obj.copy()


def run(obj, name, /, *args, **kwargs):
    """Apply method ``name`` to an aseis and an ObsPy copy; returns both
    results (ObsPy's methods return ``self`` or, ``slice``, a new
    object)."""
    ours, ref = both(obj)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = getattr(ours, name)(*args, **kwargs)
        ref_out = getattr(ref, name)(*args, **kwargs)
    return out, ref if ref_out is None else ref_out


# --------------------------------------------------------------------------
# detrend
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("kind", ["simple", "constant", "demean", "linear"])
def test_detrend(kind, n, dtype):
    if kind == "simple" and n == 1:
        pytest.skip("deviation: tested in test_detrend_simple_single_sample")
    tr = trace(n, n, dtype)
    out, ref = run(tr, "detrend", kind)
    assert_same(out, ref, **tolerance(tr, 1e-12 if kind == "linear" else 0.0))


@pytest.mark.parametrize("bp", [0, 3, [5, 100], [200, 7, 7, 0], 256])
def test_detrend_linear_breakpoints(bp):
    tr = trace(256, 3)
    out, ref = run(tr, "detrend", "linear", bp=bp)
    assert_same(out, ref, **tolerance(tr, 1e-12))


def test_detrend_linear_breakpoint_beyond_data():
    tr = Trace(np.arange(5.0))
    with pytest.raises(ValueError, match="Breakpoints"):
        tr.detrend("linear", bp=6)
    with pytest.raises(ValueError, match="Breakpoints"):
        obspy.Trace(np.arange(5.0)).detrend("linear", bp=6)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("n", [3, 17, 1001, 10_000])
def test_detrend_polynomial(order, n):
    tr = trace(n, order)
    out, ref = run(tr, "detrend", "polynomial", order=order)
    assert_same(out, ref, **tolerance(tr, 1e-9))


@pytest.mark.parametrize("dtype", DTYPES)
def test_detrend_polynomial_dtypes(dtype):
    tr = trace(300, 1, dtype)
    out, ref = run(tr, "detrend", "polynomial", order=2)
    assert_same(out, ref, **tolerance(tr, 1e-9))


def test_detrend_polynomial_interpolating_orders():
    # Orders >= n - 1 fit exactly: the result is zero (numpy warns, rank
    # deficient, and leaves rounding noise).
    out, ref = run(trace(4, 0), "detrend", "polynomial", order=6)
    np.testing.assert_allclose(out.data, 0.0, atol=1e-9)
    np.testing.assert_allclose(ref.data, 0.0, atol=1e-6)


def test_detrend_real_stream():
    for kind in ("simple", "linear", "constant"):
        out, ref = run(real_stream(), "detrend", kind)
        assert_same(out, ref, 1e-12)


# --------------------------------------------------------------------------
# taper
# --------------------------------------------------------------------------

EXACT_WINDOWS = ["hann", "hamming", "boxcar", "triang", "bartlett", "cosine"]
CLOSE_WINDOWS = [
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


@pytest.mark.parametrize("window", EXACT_WINDOWS)
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("pct", [0.0, 0.05, 0.2, 0.5, 0.7])
def test_taper_windows(window, n, pct):
    out, ref = run(trace(n, 2), "taper", pct, type=window)
    assert_same(out, ref, 1e-15)


@pytest.mark.parametrize(("window", "kwargs"), CLOSE_WINDOWS)
@pytest.mark.parametrize("n", [1, 2, 3, 30, 1001])
def test_taper_parametrized_windows(window, kwargs, n):
    out, ref = run(trace(n, 2), "taper", 0.25, type=window, **kwargs)
    assert_same(out, ref, 1e-13)


@pytest.mark.parametrize("side", ["both", "left", "right", "LEFT"])
@pytest.mark.parametrize(
    ("pct", "length"), [(0.1, None), (None, 0.3), (0.3, 0.05), (None, None)]
)
def test_taper_lengths_and_sides(side, pct, length):
    out, ref = run(trace(200, 3), "taper", pct, max_length=length, side=side)
    assert_same(out, ref, 1e-15)


@pytest.mark.parametrize("sym", [True, False])
def test_taper_periodic_window(sym):
    out, ref = run(trace(101, 4), "taper", 0.3, type="hamming", sym=sym)
    assert_same(out, ref, 1e-15)


@pytest.mark.parametrize(
    "kwargs", [{"halfcosine": False}, {"sactaper": True}, {"p": 0.3}]
)
def test_taper_cosine_options(kwargs):
    out, ref = run(trace(100, 4), "taper", 0.2, type="cosine", **kwargs)
    assert_same(out, ref, 1e-15)


@pytest.mark.parametrize("dtype", DTYPES)
def test_taper_dtypes(dtype):
    out, ref = run(trace(300, 5, dtype), "taper", 0.1)
    assert_same(out, ref, 0.0)


def test_taper_masked():
    tr = trace(100, 6)
    tr.data = np.ma.masked_array(tr.data, mask=np.arange(100) % 7 == 0)
    out, ref = run(tr, "taper", 0.2)
    assert_same(out, ref, 0.0)


def test_window_values_match_scipy():
    for name, kwargs in [
        (w, {}) for w in EXACT_WINDOWS if w != "cosine"
    ] + CLOSE_WINDOWS:
        for m in (0, 1, 2, 3, 10, 51):
            for sym in (True, False):
                ours = rs.window_values(name, m, sym=sym, **kwargs)
                ref = getattr(scipy.signal.windows, name)(m, sym=sym, **kwargs)
                np.testing.assert_allclose(ours, ref, rtol=1e-13, atol=1e-15)


# --------------------------------------------------------------------------
# filter
# --------------------------------------------------------------------------

FILTERS = [
    ("bandpass", {"freqmin": 1.0, "freqmax": 8.0}),
    ("bandpass", {"freqmin": 0.05, "freqmax": 0.5}),
    ("bandstop", {"freqmin": 2.0, "freqmax": 5.0}),
    ("lowpass", {"freq": 3.0}),
    ("lowpass", {"freq": 0.1}),
    ("highpass", {"freq": 0.5}),
    ("highpass", {"freq": 9.0}),
]


@pytest.mark.parametrize(("kind", "freqs"), FILTERS)
@pytest.mark.parametrize("corners", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("zerophase", [False, True])
def test_filter(kind, freqs, corners, zerophase):
    st = stream(4, 700)
    out, ref = run(st, "filter", kind, corners=corners, zerophase=zerophase, **freqs)
    assert_same(out, ref, 1e-11)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 3, 50])
def test_filter_dtypes_and_short_traces(dtype, n):
    tr = trace(n, 7, dtype)
    out, ref = run(tr, "filter", "bandpass", freqmin=1, freqmax=10)
    assert_same(out, ref, **tolerance(tr, 1e-11))


def test_filter_real_stream():
    out, ref = run(
        real_stream(), "filter", "highpass", freq=1.0, corners=2, zerophase=True
    )
    assert_same(out, ref, 1e-11)


def test_filter_empty_trace():
    # Deviation: SciPy's sosfilt fails on empty data inside ObsPy; aseis
    # returns the empty trace.
    tr = trace(0, 0)
    with pytest.raises(ValueError, match="cannot reshape"):
        tr.copy().filter("lowpass", freq=1.0)
    out = from_obspy(tr).filter("lowpass", freq=1.0)
    assert out.stats.npts == 0 and out.data.dtype == np.float64
    assert len(out.stats.processing) == 1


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


def test_bandpass_at_nyquist_is_highpass():
    tr = trace(400, 8)
    ours, ref = both(tr)
    with pytest.warns(UserWarning, match="Applying a high-pass instead"):
        out = ours.filter("bandpass", freqmin=2.0, freqmax=50.0)
    with pytest.warns(UserWarning, match="Applying a high-pass instead"):
        ref.filter("bandpass", freqmin=2.0, freqmax=50.0)
    assert_same(out, ref, 1e-11)


@pytest.mark.parametrize(
    ("kind", "freqs"),
    [
        ("bandpass", {"freqmin": 60.0, "freqmax": 70.0}),
        ("bandpass", {"freqmin": 0.0, "freqmax": 7.0}),
        ("bandpass", {"freqmin": 9.0, "freqmax": 7.0}),
        ("bandstop", {"freqmin": 60.0, "freqmax": 70.0}),
        ("bandstop", {"freqmin": 1.0, "freqmax": 60.0}),
        ("lowpass", {"freq": 50.0}),
        ("lowpass", {"freq": 0.0}),
        ("highpass", {"freq": 50.0}),
        ("highpass", {"freq": 70.0}),
    ],
)
def test_filter_invalid_corners_raise_like_obspy(kind, freqs):
    ours, ref = both(trace(100, 9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            ref.filter(kind, **freqs)
        with pytest.raises(ValueError):
            ours.filter(kind, **freqs)


# --------------------------------------------------------------------------
# differentiate, integrate, normalize
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [2, 3, 17, 1001])
def test_differentiate(dtype, n):
    tr = trace(n, 11, dtype, sr=40.0)
    out, ref = run(tr, "differentiate")
    assert_same(out, ref, **tolerance(tr))


def test_differentiate_single_sample_raises_like_numpy():
    with pytest.raises(ValueError, match="too small"):
        obspy.Trace(np.ones(1)).differentiate()
    with pytest.raises(ValueError, match="too small"):
        Trace(np.ones(1)).differentiate()


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int16"])
@pytest.mark.parametrize("n", [1, 2, 3, 17, 1001])
def test_integrate(dtype, n):
    tr = trace(n, 12, dtype, sr=40.0)
    out, ref = run(tr, "integrate")
    assert_same(out, ref, **tolerance(tr))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("norm", [None, 3.5, -2.0])
def test_normalize(dtype, norm):
    out, ref = run(trace(300, 13, dtype), "normalize", norm)
    assert_same(out, ref, 0.0)


@pytest.mark.parametrize("global_max", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "int32"])
def test_stream_normalize(global_max, dtype):
    out, ref = run(stream(3, 200, dtype), "normalize", global_max=global_max)
    assert_same(out, ref, 0.0)


LONG = 300_000  # above two pieces of a split trace (aseis_waveform::par)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    ("name", "args", "kwargs", "rtol"),
    [
        ("normalize", (), {}, 0.0),
        ("taper", (0.5,), {}, 1e-15),
        ("taper", (0.4,), {"side": "left", "type": "hamming"}, 1e-15),
        ("detrend", ("demean",), {}, 0.0),
        ("differentiate", (), {}, 0.0),
    ],
)
def test_long_trace(name, args, kwargs, rtol, inplace):
    """Traces long enough to be processed in parallel pieces: alone, two
    in a stream (one task each), masked, and int32 converted in pieces."""
    tr = trace(LONG, 16)
    masked = tr.copy()
    masked.data = np.ma.masked_array(masked.data, mask=np.arange(LONG) % 7 == 0)
    two = obspy.Stream([tr.copy(), trace(LONG, 18)])
    for obj in (tr, two, masked, trace(LONG, 17, "int32")):
        if name in ("detrend", "differentiate") and obj is masked:
            continue
        ours, ref = both(obj)
        out = getattr(ours, name)(*args, inplace=inplace, **kwargs)
        getattr(ref, name)(*args, **kwargs)
        assert_same(out, ref, rtol)


def test_normalize_masked_and_zero():
    tr = trace(50, 14)
    tr.data = np.ma.masked_array(tr.data, mask=np.arange(50) % 5 == 0)
    out, ref = run(tr, "normalize")
    assert_same(out, ref, 0.0)
    out, ref = run(obspy.Trace(np.zeros(5, dtype=np.int32)), "normalize")
    assert_same(out, ref, 0.0)
    out, ref = run(obspy.Trace(np.arange(5.0)), "normalize", 0)
    assert_same(out, ref, 0.0)
    out, ref = run(
        obspy.Stream([obspy.Trace(np.zeros(4))]), "normalize", global_max=True
    )
    assert_same(out, ref, 0.0)


def test_nan_data():
    tr = trace(100, 15)
    tr.data[[3, 50]] = np.nan
    for method, args, kwargs in [
        ("detrend", ("demean",), {}),
        ("taper", (0.1,), {}),
        ("filter", ("lowpass",), {"freq": 5.0}),
        ("differentiate", (), {}),
        ("integrate", (), {}),
        ("normalize", (), {}),
    ]:
        out, ref = run(tr, method, *args, **kwargs)
        assert_same(out, ref, 0.0)


# --------------------------------------------------------------------------
# trim and slice
# --------------------------------------------------------------------------

BOUNDS = [
    (T0 + 0.123, T0 + 2.5),
    (T0 + 0.0049, T0 + 0.0051),
    (T0 + 0.005, T0 + 0.015),
    (T0 - 1.237, T0 + 9.999),
    (T0 + 4.0, None),
    (None, T0 + 0.5),
    (T0 + 100.0, None),
    (None, T0 - 3.0),
    (T0 + 1.0, T0 + 1.0),
    (2.5, 1.25),
    (0.0, 0),
]


@pytest.mark.parametrize(("start", "end"), BOUNDS)
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("nearest_sample", [True, False])
@pytest.mark.parametrize("fill_value", [None, 0])
def test_trim(start, end, pad, nearest_sample, fill_value):
    out, ref = run(trace(400, 16), "trim", start, end, pad, nearest_sample, fill_value)
    assert_same(out, ref, 0.0)


@pytest.mark.parametrize("dtype", (*DTYPES, "uint8", "complex128", ">f8"))
@pytest.mark.parametrize("fill_value", [None, 7])
def test_trim_dtypes(dtype, fill_value):
    tr = obspy.Trace(
        np.arange(50).astype(dtype), header={"starttime": T0, "sampling_rate": 10.0}
    )
    out, ref = run(tr, "trim", T0 - 0.55, T0 + 6.04, True, True, fill_value)
    assert_same(out, ref, 0.0)


def test_trim_masked_input():
    tr = trace(100, 17)
    tr.data = np.ma.masked_array(tr.data, mask=np.arange(100) % 9 == 0)
    for args in [
        (T0 + 5.0, T0 + 6.0),
        (T0 + 0.2, T0 + 0.7),
        (T0 - 0.2, T0 + 1.7, True),
        (T0 - 0.2, T0 + 1.7, True, True, 1.0),
    ]:
        out, ref = run(tr, "trim", *args)
        assert_same(out, ref, 0.0)
    tr.data = np.ma.masked_array(tr.data.data)  # masked array, nothing masked
    out, ref = run(tr, "trim", T0 + 0.2, T0 + 0.7)
    assert_same(out, ref, 0.0)


def test_trim_odd_sampling_rates():
    rng = np.random.default_rng(18)
    for k in range(200):
        sr = float(rng.choice([1 / 3, 0.7, 3.0, 19.9, 100.0, 333.3, 1000.0]))
        tr = obspy.Trace(
            np.arange(37.0),
            header={"starttime": T0 + float(rng.uniform(-1, 1)), "sampling_rate": sr},
        )
        span = 37 / sr
        a = T0 + float(rng.uniform(-span, span))
        b = a + float(rng.uniform(0, 1.5 * span))
        out, ref = run(tr, "trim", a, b, bool(k % 2), bool(k % 3), None)
        assert_same(out, ref, 0.0)


@pytest.mark.parametrize(("start", "end"), BOUNDS[:9])
@pytest.mark.parametrize("keep_empty", [False, True])
@pytest.mark.parametrize("nearest_sample", [True, False])
def test_stream_trim_and_slice(start, end, keep_empty, nearest_sample):
    st = stream(4, 300)
    if any(not isinstance(t, UTCDateTime | None) for t in (start, end)):
        pytest.skip("Stream.trim takes times")
    out, ref = run(
        st,
        "trim",
        start,
        end,
        keep_empty_traces=keep_empty,
        nearest_sample=nearest_sample,
    )
    assert_same(out, ref, 0.0)
    out, ref = run(
        st,
        "slice",
        start,
        end,
        keep_empty_traces=keep_empty,
        nearest_sample=nearest_sample,
    )
    assert_same(out, ref, 0.0)


def test_stream_trim_pad_and_errors():
    st = stream(3, 300)
    out, ref = run(st, "trim", T0 - 1, T0 + 9, pad=True, fill_value=0)
    assert_same(out, ref, 0.0)
    out, ref = run(obspy.Stream(), "trim", T0, T0 + 1)
    assert len(out) == len(ref) == 0
    with pytest.raises(TypeError, match="must be UTCDateTime"):
        from_obspy(st).trim(1.0, 2.0)
    with pytest.raises(ValueError, match="startime is larger"):
        from_obspy(st).trim(T0 + 2, T0 + 1)


@pytest.mark.parametrize(("start", "end"), BOUNDS[:8])
def test_slice(start, end):
    out, ref = run(trace(300, 19), "slice", start, end)
    assert_same(out, ref, 0.0)
    if len(out.data):
        assert np.shares_memory(out.data, ref.data) is False  # separate copies
    ours = Trace(np.arange(300.0), header={"starttime": T0, "sampling_rate": 100.0})
    view = ours.slice(start, end)
    if len(view.data) and isinstance(start, UTCDateTime):
        assert np.shares_memory(view.data, ours.data)


def test_trim_bad_bound_type():
    with pytest.raises(TypeError):
        obspy.Trace(np.ones(3)).trim("2020")
    with pytest.raises(TypeError):
        Trace(np.ones(3)).trim("2020")


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------


def segments(dtype="float64", sr=10.0, seed=0):
    """Pieces of one random walk with gaps, overlaps (equal and differing),
    a contained piece and a misaligned one, in random order, plus a second
    id."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(400)) * (1000 if dtype[0] == "i" else 1)
    x = x.astype(dtype)

    def seg(a, b, shift=0.0, change=False):
        d = x[a:b].copy()
        if change:
            d[: max(1, len(d) // 3)] += 1
        return obspy.Trace(
            d,
            header={
                "station": "A",
                "sampling_rate": sr,
                "starttime": T0 + a / sr + shift,
            },
        )

    traces = [
        seg(0, 100),
        seg(90, 150),  # equal overlap
        seg(160, 200),  # gap
        seg(195, 230, change=True),  # differing overlap
        seg(205, 215),  # contained
        seg(240, 300, shift=0.003 / sr),  # misaligned within the threshold
        seg(300, 340, shift=0.3 / sr),  # misaligned beyond it
        seg(350, 351),  # one sample
    ]
    other = obspy.Trace(
        x[:50].copy(), header={"station": "B", "sampling_rate": sr, "starttime": T0}
    )
    other2 = obspy.Trace(
        x[60:80].copy(),
        header={"station": "B", "sampling_rate": sr, "starttime": T0 + 6 / sr},
    )
    traces += [other, other2, obspy.Trace(x[:0].copy(), header={"station": "C"})]
    order = rng.permutation(len(traces))
    return obspy.Stream([traces[i] for i in order])


def merged(st):
    """Merge output in a fixed order. ObsPy restores the input order with
    ``id()`` of the input traces, and CPython reuses the ids of traces
    freed while merging, so where ObsPy puts merged traces varies from
    run to run (aseis puts them first, as ObsPy intends; see
    ``test_merge_order``)."""
    return obspy.Stream(
        sorted(st, key=lambda t: (t.id, t.stats.starttime.ns, t.stats.npts))
    )


def run_merge(st, **options):
    out, ref = run(st, "merge", **options)
    return merged(out), merged(ref)


MERGE_OPTIONS = [
    {"method": 0},
    {"method": 0, "fill_value": 0},
    {"method": 0, "fill_value": "latest"},
    {"method": 0, "fill_value": "interpolate"},
    {"method": 1},
    {"method": 1, "fill_value": "interpolate"},
    {"method": 1, "interpolation_samples": 3},
    {"method": 1, "interpolation_samples": -1},
    {"method": 1, "interpolation_samples": 1000, "fill_value": 5},
    {"method": -1},
    {"method": 0, "misalignment_threshold": 0.0},
    {"method": 1, "misalignment_threshold": 0.4},
]


@pytest.mark.parametrize("options", MERGE_OPTIONS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_merge(options, dtype, seed):
    out, ref = run_merge(segments(dtype, seed=seed), **options)
    assert_same(out, ref, 0.0)


def test_merge_order():
    # Traces joined by the merge come first, in id order, then the others
    # (here ObsPy's order is not disturbed by reused ids).
    def tr(sta, t, n=5):
        return obspy.Trace(np.ones(n), header={"station": sta, "starttime": T0 + t})

    for gap, stations in [(5, "ABCD"), (7, "ACBD")]:
        st = obspy.Stream(
            [tr("D", 0), tr("C", 0), tr("C", gap), tr("B", 0), tr("A", 0), tr("A", gap)]
        )
        out, ref = run(st, "merge")
        assert "".join(t.stats.station for t in out) == stations
        assert_same(out, ref)


def test_merge_masked_inputs():
    st = segments(seed=3)
    pre = st.copy().merge()  # masked gaps
    other = segments(seed=3)
    for tr in other:
        if tr.stats.station == "A":
            tr.stats.starttime += 50.0
    both_st = pre + other
    for options in MERGE_OPTIONS[:6]:
        out, ref = run_merge(both_st, **options)
        assert_same(out, ref, 0.0)


def test_merge_contained_masked():
    # A masked trace containing another: masked samples take the other's.
    a = obspy.Trace(
        np.ma.masked_array(np.arange(10.0), mask=[0, 0, 1, 1, 0, 0, 0, 1, 0, 0]),
        header={"starttime": T0},
    )
    b = obspy.Trace(np.array([2.0, 3.0, 4.0]), header={"starttime": T0 + 2})
    c = obspy.Trace(
        np.ma.masked_array([9.0, 9.0], mask=[1, 1]), header={"starttime": T0 + 7}
    )
    for st in (obspy.Stream([a, b]), obspy.Stream([a, c])):
        for method in (0, 1):
            out, ref = run_merge(st, method=method)
            assert_same(out, ref, 0.0)


def test_merge_many_segments():
    x = np.arange(20_000.0)
    traces = [
        obspy.Trace(
            x[i : i + 100].copy(),
            header={"starttime": T0 + i / 50.0, "sampling_rate": 50.0},
        )
        for i in range(0, 20_000, 100)
    ]
    out, ref = run_merge(obspy.Stream(traces[::-1]))
    assert_same(out, ref, 0.0)
    np.testing.assert_array_equal(out[0].data, x)


def test_merge_incompatible_raises_like_obspy():
    a = obspy.Trace(np.ones(5), header={"sampling_rate": 10.0})
    b = obspy.Trace(np.ones(5), header={"sampling_rate": 20.0})
    with pytest.raises(Exception, match="differing sampling rates"):
        obspy.Stream([a, b]).merge()
    with pytest.raises(Exception, match="differing sampling rates"):
        Stream([a, b]).merge()
    c = obspy.Trace(np.ones(5, dtype=np.int32))
    with pytest.raises(Exception, match="differing data types"):
        Stream([obspy.Trace(np.ones(5)), c]).merge()
    # method -1 (clean-up only) runs ObsPy's code: no check there.
    for st in (obspy.Stream([a, b]), obspy.Stream([obspy.Trace(np.ones(5)), c])):
        try:
            ref = st.copy().merge(method=-1)
        except Exception as exc:
            with pytest.raises(type(exc)):
                from_obspy(st).merge(method=-1)
        else:
            assert_same(from_obspy(st).merge(method=-1), ref)


def test_merge_unsupported_dtype_uses_obspy():
    tr = [
        obspy.Trace(np.arange(5, dtype=np.uint8), header={"starttime": T0 + 5 * i})
        for i in range(3)
    ]
    out, ref = run_merge(obspy.Stream(tr), fill_value=1)
    assert_same(out, ref, 0.0)
    out, ref = run_merge(obspy.Stream(tr), fill_value=(1, 3))
    assert_same(out, ref, 0.0)


def test_merge_real_stream_pieces():
    st = real_stream()
    t0 = st[0].stats.starttime
    pieces = obspy.Stream()
    for tr in st:
        pieces += (
            tr.slice(t0, t0 + 10)
            + tr.slice(t0 + 9.5, t0 + 20)
            + tr.slice(t0 + 22, t0 + 30)
        )
    for options in MERGE_OPTIONS:
        out, ref = run_merge(pieces, **options)
        assert_same(out, ref, 0.0)


# --------------------------------------------------------------------------
# deviations from ObsPy (see crates/aseis-waveform/PORTING.md)
# --------------------------------------------------------------------------


def test_detrend_simple_single_sample():
    # ObsPy divides by n - 1 = 0 and returns NaN; the line through one
    # sample is the sample itself, so aseis returns 0.
    tr = obspy.Trace(np.array([3.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(tr.copy().detrend("simple").data[0])
        legacy = from_obspy(tr).detrend("simple", legacy_obspy=True)
    assert np.isnan(legacy.data[0])
    out = from_obspy(tr).detrend("simple")
    assert out.data.tolist() == [0.0]
    assert out.stats.processing == legacy.stats.processing


def test_integrate_integers_do_not_overflow():
    # ObsPy integrates int32 data with an int32 cumulative sum that wraps
    # around; aseis sums in float64.
    tr = obspy.Trace(np.full(1000, 2**30, dtype=np.int32))
    ref = tr.copy().integrate()
    out = from_obspy(tr).integrate()
    legacy = from_obspy(tr).integrate(legacy_obspy=True)
    expected = np.arange(1000) * float(2**30)
    np.testing.assert_array_equal(out.data, expected)
    assert out.data.dtype == np.float64
    assert np.abs(ref.data - expected).max() > 1e9  # ObsPy wraps around
    assert_same(legacy, ref)


# --------------------------------------------------------------------------
# cases from the counterpart review
# --------------------------------------------------------------------------


def _tr(data, t, mask=None, sr=1.0):
    data = np.array(data, dtype=float)
    if mask is not None:
        data = np.ma.masked_array(data, mask=mask)
    return obspy.Trace(data, header={"starttime": T0 + t, "sampling_rate": sr})


@pytest.mark.parametrize("interpolation_samples", [0, 2, -1])
def test_merge_interpolation_from_masked_samples_is_masked(interpolation_samples):
    for traces in (
        [_tr([1, 2, 3], 0), _tr([10, 11], 5), _tr([20, 21, 22, 23], 5)],
        [_tr([1, 2, 3, 4], 0, [0, 0, 1, 1]), _tr([30, 31, 32, 33], 2)],
        [_tr([1, 2, 3, 4], 0), _tr([30, 31, 32, 33], 2, [0, 0, 1, 0])],
    ):
        out, ref = run_merge(
            obspy.Stream(traces), method=1, interpolation_samples=interpolation_samples
        )
        assert_same(out, ref)


@pytest.mark.parametrize("fill_value", [(0, 10), [5.0, -5.0]])
def test_trim_two_value_fill_interpolates(fill_value):
    tr = _tr(np.arange(10.0), 0)
    out, ref = run(tr, "trim", T0 - 3, T0 + 12, True, True, fill_value)
    assert_same(out, ref)


def test_trim_object_data():
    tr = obspy.Trace(np.array(list("abcdef"), dtype=object))
    t0 = tr.stats.starttime
    for args in [(t0 + 1, t0 + 3), (t0 - 2, t0 + 7, True)]:
        out, ref = run(tr, "trim", *args)
        assert out.data.tolist() == ref.data.tolist()
        assert out.stats.starttime == ref.stats.starttime


def test_non_default_precision_runs_obspy():
    tr = _tr(np.arange(20.0), 10.0, sr=100.0)
    t = UTCDateTime(ns=10_004_999_999, precision=9)
    out, ref = run(tr, "slice", t, None)
    assert_same(out, ref)
    out, ref = run(tr, "trim", t, None)
    assert_same(out, ref)
    out, ref = run(obspy.Stream([tr]), "slice", t, None)
    assert_same(out, ref)
    out, ref = run(obspy.Stream([tr]), "trim", t, None)
    assert_same(out, ref)


@pytest.mark.parametrize("norm", [None, np.inf, 1e-310, 2.0])
def test_masked_normalize_masks_like_numpy(norm):
    tr = _tr([1.0, np.inf, 3.0, 1e10, 5.0], 0, [0, 0, 0, 0, 1])
    out, ref = run(tr, "normalize", norm)
    assert_same(out, ref)
    st = obspy.Stream([tr, _tr([1.0, 2.0], 0)])
    for global_max in (False, True):
        out, ref = run(st, "normalize", global_max=global_max)
        assert_same(out, ref)


@pytest.mark.parametrize("dtype", ["uint8", "float16", "complex128", ">f8"])
@pytest.mark.parametrize("global_max", [False, True])
def test_stream_normalize_other_dtypes(dtype, global_max):
    st = obspy.Stream([obspy.Trace((np.arange(1, 8) % 5 + 1).astype(dtype))])
    out, ref = run(st, "normalize", global_max=global_max)
    assert_same(out, ref)
