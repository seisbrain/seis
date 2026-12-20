"""seis.Trace/Stream.remove_response and remove_sensitivity against
ObsPy: bundled data, every parameter, the polynomial paths, response
lookup, warnings, fallbacks and the deliberate differences."""

from __future__ import annotations

import copy
import itertools
import pickle
import warnings

import numpy as np
import obspy
import pytest
from inventory_helpers import (
    T0,
    _require_data,
    corpus_files,
    digitizer,
    fir,
    gain,
    inventory_of,
    obspy_data,
    polynomial,
    pz,
    response,
    response_list,
    seismometer,
    stream_of,
)
from obspy import UTCDateTime, read, read_inventory

import seis
import seis.waveform as aw
from seis.warnings import ResponseWarning
from seis.waveform import _core

PAIRS = {
    "IU.ULN LH1": (
        "core/tests/data/IU_ULN_00_LH1_2015-07-18T02.mseed",
        "core/tests/data/IU_ULN_00_LH1.xml",
    ),
    "IM.I59H1 BDF (pressure)": (
        "signal/tests/data/IM.I59H1..BDF_2020_10_31.mseed",
        "signal/tests/data/IM.I59H1..BDF_2020_10_31.xml",
    ),
    "NZ.CRLZ HHZ (SAC, RESP)": (
        "signal/tests/data/CRLZ.HHZ.10.NZ.SAC",
        "signal/tests/data/RESP.NZ.CRLZ.10.HHZ",
    ),
    "ObsPy's example (3 traces)": (None, None),
}


@pytest.fixture(scope="module")
def pairs():
    _require_data()
    out = {}
    for name, (wf, xml) in PAIRS.items():
        inv = read_inventory(obspy_data(xml)) if xml else read_inventory()
        st = (read(obspy_data(wf)) if wf else read()).split()
        st.traces = [tr for tr in st if _has_response(inv, tr)]
        assert len(st)
        out[name] = (st, inv)
    return out


def _has_response(inv, tr) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inv.get_response(tr.id, tr.stats.starttime)
    except Exception:
        return False
    return True


def configs(fs: float):
    """A deterministic spread of the parameter grid."""
    grid = itertools.product(
        ["VEL", "DISP", "ACC", "DEF"],
        [None, 0, 60, 200],
        [None, (0.001, 0.005, fs * 0.3, fs * 0.45)],
        [True, False],
        [True, False],
        [0.05, 0.3],
    )
    keys = ("output", "water_level", "pre_filt", "zero_mean", "taper", "taper_fraction")
    return [dict(zip(keys, c, strict=True)) for c in list(grid)[::7]]


def obspy_result(st, *args, method="remove_response", **kw):
    ref = st.copy()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(ref, method)(*args, **kw)
    except Exception as e:
        return e
    return ref


def assert_like_obspy(ours, ref, rtol=1e-9):
    """Same traces, dtypes and processing; data within ``rtol`` of each
    trace's largest absolute value, non-finite values in the same places."""
    traces = ours if isinstance(ours, obspy.Stream) else [ours]
    refs = ref if isinstance(ref, obspy.Stream) else [ref]
    assert len(traces) == len(refs)
    for a, b in zip(traces, refs, strict=True):
        assert isinstance(a, aw.Trace)
        assert a.id == b.id and a.stats.starttime == b.stats.starttime
        assert a.data.dtype == b.data.dtype, (a.data.dtype, b.data.dtype)
        assert a.stats.processing == b.stats.processing
        np.testing.assert_array_equal(np.isfinite(a.data), np.isfinite(b.data))
        ok = np.isfinite(b.data)
        if ok.any():
            peak = np.abs(b.data[ok]).max()
            err = np.abs(a.data[ok] - b.data[ok]).max()
            assert err <= rtol * peak, (a.id, err / peak if peak else err)


def test_bundled_data_like_obspy(pairs):
    compared = rejected = 0
    for name, (st, inv) in pairs.items():
        fs = st[0].stats.sampling_rate
        for cfg in configs(fs):
            ref = obspy_result(st, inv, **cfg)
            ours_in = aw.from_obspy(st.copy())
            pressure = "pressure" in name and cfg["output"] in ("DISP", "ACC")
            if pressure:
                # D2: ObsPy converts pascals as if they were velocity.
                with pytest.raises(ValueError, match="cannot be converted"):
                    ours_in.remove_response(inv, **cfg)
                legacy = ours_in.remove_response(inv, legacy_obspy=True, **cfg)
                assert_like_obspy(legacy, ref, rtol=0.0)
                rejected += 1
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResponseWarning)
                ours = ours_in.remove_response(inv, **cfg)
            assert_like_obspy(ours, ref)
            compared += 1
    assert compared > 100 and rejected > 10


def test_patches_like_obspy(pairs):
    """The same through `seis.Spool`."""
    compared = 0
    for name, (st, inv) in pairs.items():
        spool = seis.Spool.from_obspy(st)
        for cfg in configs(st[0].stats.sampling_rate):
            ref = obspy_result(st, inv, **cfg)
            if "pressure" in name and cfg["output"] in ("DISP", "ACC"):
                with pytest.raises(ValueError, match="cannot be converted"):
                    spool.remove_response(inv, **cfg)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResponseWarning)
                ours = spool.remove_response(inv, **cfg)
            for patch, tr in zip(ours, ref, strict=True):
                rows = patch.data
                assert rows.shape == (1, len(tr)) and patch.dtype == tr.data.dtype
                (same,) = patch.to_obspy()
                assert same.id == tr.id and same.stats.starttime == tr.stats.starttime
                peak = np.abs(tr.data).max()
                assert np.abs(rows[0] - tr.data).max() <= 1e-9 * peak, tr.id
            compared += 1
    assert compared > 100


def test_trace_and_stream_agree():
    st = aw.from_obspy(stream_of([seismometer(1500.0), seismometer(1600.0)]))
    out = st.remove_response(
        inventory_of(st, [seismometer(1500.0), seismometer(1600.0)])
    )
    for tr, one in zip(st, out, strict=True):
        alone = tr.remove_response(
            inventory_of(st, [seismometer(1500.0), seismometer(1600.0)])
        )
        np.testing.assert_array_equal(alone.data, one.data)


# --------------------------------------------------------------------------
# synthetic data and inventories
# --------------------------------------------------------------------------


def both(st, inv, method="remove_response", **kw):
    """seis's and ObsPy's results (or their exceptions)."""
    ref = obspy_result(st, inv, method=method, **kw)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResponseWarning)
            ours = getattr(aw.from_obspy(st.copy()), method)(inv, **kw)
    except Exception as e:
        ours = e
    return ours, ref


def assert_same_outcome(ours, ref):
    """The same exception type, or the same result to the bit."""
    if isinstance(ref, Exception):
        assert type(ours) is type(ref), (ours, ref)
    else:
        assert not isinstance(ours, Exception), ours
        assert_like_obspy(ours, ref, rtol=0.0)


@pytest.mark.parametrize("value", [None, 1500.0, np.float32(1500.0)])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int32", "int64", "int16", "uint8", "uint16"]
)
def test_dtypes_like_obspy(dtype, value):
    """Data types as ObsPy's: float64 from remove_response, numpy's
    promotion of data / sensitivity from remove_sensitivity (which
    depends on the sensitivity's type too)."""
    rs = [seismometer(1500.0), seismometer(1600.0)]
    if value is not None:
        rs[0].instrument_sensitivity.value = value
    st = stream_of(rs, dtype=dtype)
    if dtype in ("int16", "uint8", "uint16"):
        for tr in st:
            tr.data = (tr.data % 100).astype(dtype)
    inv = inventory_of(st, rs)
    for method in ("remove_response", "remove_sensitivity"):
        ours, ref = both(st, inv, method)
        assert_like_obspy(
            ours, ref, rtol=1e-12 if method == "remove_sensitivity" else 1e-9
        )


def test_stats_response_and_lookup():
    rs = [seismometer(1500.0), seismometer(1600.0), seismometer(1700.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    ref = obspy_result(st, inv)
    attached = st.copy()
    for tr, r in zip(attached, rs, strict=True):
        tr.stats.response = r
    ours = aw.from_obspy(attached).remove_response()
    assert_like_obspy(ours, obspy_result(attached))
    np.testing.assert_allclose(
        np.concatenate([t.data for t in ours]), np.concatenate([t.data for t in ref])
    )
    # A list of inventories and networks, and a file.
    split = [inventory_of(st[:1], rs[:1]), inventory_of(st[1:], rs[1:])[0], "skipped"]
    ours, ref = both(st, split)
    assert_like_obspy(ours, ref)


def test_inventory_file_is_read_first(tmp_path):
    """A file name is not an inventory: ``TypeError`` points to
    ``seis.read_inventory``, with which the result matches ObsPy's."""
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    path = tmp_path / "inv.xml"
    inventory_of(st, rs).write(str(path), format="STATIONXML")
    s = aw.from_obspy(st)
    for inventory in (str(path), path, bytes(path)):
        for method in (s.remove_response, s.remove_sensitivity):
            with pytest.raises(TypeError, match=r"seis\.read_inventory\(path\)"):
                method(inventory)
            with pytest.raises(TypeError, match="read it first"):
                getattr(s[0], method.__name__)(inventory, legacy_obspy=True)
    ours, ref = both(st, read_inventory(str(path)))
    assert_like_obspy(ours, ref)


def test_missing_and_wrong_responses():
    rs = [seismometer(1500.0), seismometer(1600.0)]
    st = stream_of(rs)
    inv = inventory_of(st[:1], rs[:1])
    s = aw.from_obspy(st)
    before = [tr.data.copy() for tr in s]
    with pytest.raises(
        ValueError, match=r"No matching response information found for XX\.S1"
    ):
        s.remove_response(inv)
    with pytest.raises(ValueError, match="No matching response"):
        s.remove_sensitivity(inv)
    with pytest.raises(ValueError, match="No response information found"):
        s.remove_response()
    with pytest.raises(TypeError, match="must be of type"):
        s[0].replace_stats(response="not a response").remove_response()
    # Nothing changed before the errors.
    for tr, b in zip(s, before, strict=True):
        np.testing.assert_array_equal(tr.data, b)
    # Odd ids never match; outside the epoch either.
    odd = s[1].replace_stats(location="A.B")
    with pytest.raises(ValueError, match="No matching response"):
        odd.remove_response(inventory_of(st, rs))
    late = inventory_of(st, rs, start=T0 + 10)
    with pytest.raises(ValueError, match="No matching response"):
        s[1].remove_response(late)


def test_missing_responses_are_all_named():
    """One error names every channel without a response, each once (Green
    River case study: fixing them one error at a time), with the way out."""
    rs = [seismometer(1500.0), seismometer(1600.0), seismometer(1700.0)]
    st = stream_of(rs)
    inv = inventory_of(st[:1], rs[:1])
    s = aw.from_obspy(st + st[1:2].copy())
    with pytest.raises(ValueError) as err:
        s.remove_response(inv)
    message = str(err.value)
    assert message.startswith(
        f"No matching response information found for 2 channels ({s[1].id} at "
    )
    assert message.count(s[1].id) == 1 and s[2].id in message
    assert "inventory.select(...)" in message
    with pytest.raises(ValueError, match=r"^3 channels \(.*\): No response"):
        s.remove_response()


def test_several_matches_use_the_first():
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    second = seismometer(3000.0)
    inv = inventory_of(st, rs, extra=[("S0", second, None, None)])
    ref = obspy_result(st, inv)
    several = r"more than one matching response; using the first: XX\.S0\.\.HHZ"
    with pytest.warns(ResponseWarning, match=several) as w:
        ours = aw.from_obspy(st).remove_response(inv)
    assert w[0].filename == __file__
    with pytest.warns(ResponseWarning, match=several) as w:
        aw.from_obspy(st)[0].remove_sensitivity(inv)
    assert w[0].filename == __file__
    assert_like_obspy(ours, ref)
    # Channels outside the trace's time do not count.
    inv = inventory_of(st, rs, extra=[("S0", second, T0 + 100, None)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aw.from_obspy(st).remove_response(inv, hide_sensitivity_mismatch_warning=True)


def test_inventories_are_not_modified():
    rs = [seismometer(1500.0), response([polynomial(1), digitizer(2)], 3.0)]
    st = stream_of(rs)
    inventories = [inventory_of(st, rs)]
    if corpus_files():
        # ObsPy stores a recalculated sensitivity in this one.
        inventories.append(
            read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
        )
    for inv, traces in zip(inventories, [st, polynomial_stream()], strict=False):
        before = pickle.dumps(inv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResponseWarning)
            aw.from_obspy(traces).remove_response(inv)
            aw.from_obspy(traces).remove_sensitivity(inv)
        assert pickle.dumps(inv) == before
        obspy_result(traces, inv)
        if inv is not inventories[0]:
            assert pickle.dumps(inv) != before  # (ObsPy does modify it)


def test_traces_sharing_data():
    """Traces sharing one array are each processed from it, as ObsPy
    processes one trace after the other into a new array."""
    rs = [seismometer(1500.0), response([polynomial(1, (0.0, 4.0), 1.0)], None)]
    st = stream_of(rs)
    st[1].data = st[0].data
    inv = inventory_of(st, rs)
    ref = obspy.Stream([obspy_result(obspy.Stream([tr]), inv)[0] for tr in st])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResponseWarning)
        ours = aw.from_obspy(st).remove_response(inv)
    assert_like_obspy(ours, ref)


def test_fallbacks_do_not_modify_the_inventory():
    """ObsPy stores a recalculated sensitivity in a polynomial response;
    seis restores it after running ObsPy's code (masked data,
    legacy_obspy=True)."""
    _require_data()
    inv = read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
    before = pickle.dumps(inv)
    st = aw.from_obspy(polynomial_stream())
    masked = aw.Stream([aw.Trace(np.ma.masked_array(st[0].data), st[0].stats), *st[1:]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kw, s in (({}, masked), ({"legacy_obspy": True}, st)):
            for method in ("remove_response", "remove_sensitivity"):
                getattr(s, method)(inv, **kw)
                getattr(s[0], method)(inv, **kw)
                assert pickle.dumps(inv) == before, (kw, method)
    obspy_result(polynomial_stream(), inv)
    assert pickle.dumps(inv) != before  # (ObsPy does modify it)


def test_a_failing_fallback_does_not_modify_the_inventory():
    """ObsPy's code changes the first trace's response before failing on a
    trace without one; seis restores it all the same."""
    _require_data()
    inv = read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
    before = pickle.dumps(inv)
    st = aw.from_obspy(polynomial_stream())
    other = st[0].replace_stats(station="NONE")
    st = st.append(other)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("remove_response", "remove_sensitivity"):
            with pytest.raises(ValueError):
                getattr(st, method)(inv, legacy_obspy=True)
            assert pickle.dumps(inv) == before, method


def test_errors_name_the_trace_and_skip_unselected_stages():
    """A stage ObsPy cannot use fails only when it is selected, and the
    error names the trace."""
    broken = fir(3)
    broken.decimation_factor = None
    rs = [response([pz(1, decimation_correction=0.0), digitizer(2), broken], 7.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    ours, ref = both(st, inv)
    assert isinstance(ref, ValueError), ref
    assert isinstance(ours, ValueError) and "XX.S0..HHZ: " in str(ours), ours
    ours, ref = both(st, inv, end_stage=2)
    assert_like_obspy(ours, ref)


def test_one_sample_traces():
    """ObsPy's taper fails on one sample (numpy broadcasting); seis
    tapers it to 0."""
    rs = [seismometer(1500.0)]
    st = stream_of(rs, n=1)
    inv = inventory_of(st, rs)
    assert isinstance(obspy_result(st, inv), ValueError)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResponseWarning)
        out = aw.from_obspy(st).remove_response(inv)
    assert out[0].data.tolist() == [0.0]
    ref = obspy_result(st, inv, taper=False)
    assert_like_obspy(aw.from_obspy(st).remove_response(inv, taper=False), ref)


def polynomial_stream():
    tr = obspy.Trace(
        np.linspace(100.0, 2000.0, 500),
        {"network": "NZ", "station": "CHIT", "location": "41", "channel": "LTZ"},
    )
    tr.stats.starttime = UTCDateTime(2022, 1, 1)
    return obspy.Stream([tr])


def test_input_unchanged_and_output_read_only():
    rs = [seismometer(1500.0), seismometer(1600.0)]
    for dtype in ("float64", "int32"):
        st = aw.from_obspy(stream_of(rs, dtype=dtype))
        inv = inventory_of(st, rs)
        data = [tr.data.copy() for tr in st]
        for method in ("remove_response", "remove_sensitivity"):
            for obj in (st, st[0]):
                out = getattr(obj, method)(inv)
                assert out is not obj
                for tr in out if obj is st else [out]:
                    assert tr.data.dtype == np.float64
                    assert not tr.data.flags.writeable
                with pytest.raises(TypeError, match="inplace"):
                    getattr(obj, method)(inv, inplace=True)
        for tr, d in zip(st, data, strict=True):
            np.testing.assert_array_equal(tr.data, d)
            assert "processing" not in tr.stats


# --------------------------------------------------------------------------
# polynomial responses (ObsPy's paths, in Python)
# --------------------------------------------------------------------------


def test_polynomial_responses_like_obspy():
    _require_data()
    inv = read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
    st = polynomial_stream()
    for output in ("VEL", "DEF"):
        ours, ref = both(st, inv, output=output)
        assert_like_obspy(ours, ref, rtol=1e-14)
    ours, ref = both(st, inv, method="remove_sensitivity")
    assert_like_obspy(ours, ref, rtol=1e-14)


def test_synthetic_polynomial_paths():
    rs = [
        response([polynomial(1, (0.5, 2.0), 4.0)], None),
        response([polynomial(1, (0.0, 2.0), None)], None),
        response([polynomial(1, (0.5, 2.0)), digitizer(2)], 3.0),
        seismometer(1500.0),
    ]
    rs.append(copy.deepcopy(rs[0]))
    rs[-1].response_stages = []
    rs[-1].instrument_polynomial = rs[0].response_stages[0]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    ours, ref = both(st, inv)
    assert_like_obspy(ours, ref, rtol=1e-12)
    with pytest.warns(ResponseWarning, match=r"no gain; using 1\.0: XX\.S1"):
        aw.from_obspy(st).remove_response(inv)
    # Checked before any trace is touched, also on these paths.
    with pytest.raises(ValueError, match="output"):
        aw.from_obspy(st).remove_response(inv, output="SPEED")
    empty = copy.deepcopy(rs[0])
    empty.response_stages = []
    with pytest.raises(ValueError, match="no stages"):
        aw.from_obspy(st[:1]).remove_response(inventory_of(st[:1], [empty]))
    no_sens = inventory_of(st[:1], [response([polynomial(1), digitizer(2)], None)])
    ours, ref = both(st[:1], no_sens)
    assert_same_outcome(ours, ref)
    with pytest.raises(ValueError, match="Could not find an instrument sensitivity"):
        raise ours
    plain = inventory_of(st[:1], [response([pz(1), digitizer(2)], None)])
    with pytest.raises(ValueError, match="no instrument sensitivity"):
        aw.from_obspy(st[:1]).remove_sensitivity(plain)


# --------------------------------------------------------------------------
# parameters, warnings and fallbacks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, error, match",
    [
        ({"output": "SPEED"}, ValueError, "requested output"),
        ({"output": 3}, ValueError, "requested output"),
        ({"water_level": np.inf}, ValueError, "water_level"),
        ({"pre_filt": (1, 2)}, ValueError, "pre_filt"),
        ({"pre_filt": (3, 2, 1, 0)}, ValueError, "pre_filt"),
        ({"pre_filt": (1, 2, 3, np.nan)}, ValueError, "pre_filt"),
        ({"taper_fraction": 1.5}, ValueError, "taper_fraction"),
        ({"bogus": 1}, TypeError, "bogus"),
        ({"start_stage": "1"}, TypeError, "start_stage"),
        ({"start_stage": True}, TypeError, "start_stage"),
        ({"start_stage": 7}, ValueError, "no stages"),
    ],
)
def test_bad_parameters_change_nothing(kw, error, match):
    rs = [seismometer(1500.0)]
    st = aw.from_obspy(stream_of(rs))
    before = st[0].data.copy()
    with pytest.raises(error, match=match):
        st.remove_response(inventory_of(st, rs), **kw)
    np.testing.assert_array_equal(st[0].data, before)
    assert "processing" not in st[0].stats


def test_parameter_forms_like_obspy():
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    for kw in (
        {"output": "disp", "pre_filt": [0.01, 0.02, 30, 40]},
        {"pre_filt": ()},
        {"water_level": 10, "taper": False, "taper_fraction": 7},
        {"start_stage": 1, "end_stage": 2.0, "hide_sensitivity_mismatch_warning": True},
        {"zero_mean": 0, "taper_fraction": 1},
    ):
        ours, ref = both(st, inv, **kw)
        assert_like_obspy(ours, ref)


def test_warnings_are_aggregated():
    mismatched = response([pz(1), gain(2)], 1.0)
    listed = response([response_list(1), gain(2)], None)
    rs = [mismatched, mismatched, listed, response([polynomial(1)], None)]
    st = stream_of(rs, sr=200.0)
    inv = inventory_of(st, rs)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        aw.from_obspy(st).remove_response(inv, pre_filt=(0.5, 1, 30, 35))
    ours = [x for x in w if x.category is ResponseWarning]
    # Attributed to the code that called remove_response.
    assert {x.filename for x in ours} == {__file__}
    texts = sorted(str(x.message) for x in ours)
    assert len(texts) == 2, texts
    assert "extrapolated" in texts[0] and texts[0].endswith("XX.S2..HHZ.")
    assert "differ by more than 5 percent: XX.S0..HHZ, XX.S1..HHZ." in texts[1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        aw.from_obspy(st).remove_response(inv, hide_sensitivity_mismatch_warning=True)
    assert not any("percent" in str(x.message) for x in w)
    poly = polynomial(2, (0.5, 2.0))
    poly.input_units = "V"
    offset = response([pz(1), poly], None)
    with pytest.warns(ResponseWarning, match="DC offset"):
        aw.from_obspy(st[:1]).remove_response(
            inventory_of(st[:1], [offset]), output="DEF"
        )


def test_fallbacks_run_obspy(tmp_path):
    """Masked or complex data, legacy_obspy=True, plots and arguments seis
    does not handle run ObsPy's code: the same results or exceptions."""
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    masked = st.copy()
    masked[0].data = np.ma.masked_greater(masked[0].data, masked[0].data.mean())
    cplx = st.copy()
    cplx[0].data = cplx[0].data.astype(complex)
    for data in (masked, cplx):
        for method in ("remove_response", "remove_sensitivity"):
            assert_same_outcome(*both(data, inv, method))
    for kw in (
        {"water_level": "60"},
        {"pre_filt": ("a", "b", "c", "d")},
        {"taper_fraction": "x"},
        {"start_stage": 1.5},
    ):
        assert_same_outcome(*both(st, inv, **kw))
    for method in ("remove_response", "remove_sensitivity"):
        assert_same_outcome(*both(st, [_Lookup(inv)], method))
        assert_same_outcome(*both(st, 7, method))
        ref = obspy_result(st, inv, method=method)
        legacy = getattr(aw.from_obspy(st.copy()), method)(inv, legacy_obspy=True)
        assert_same_outcome(legacy, ref)
        one = getattr(aw.from_obspy(st.copy())[0], method)(inv, legacy_obspy=True)
        assert_same_outcome(one, ref[0])
    # Sensitivities whose division is neither float32 nor float64.
    for value in (np.longdouble(1500.0), 1500.0 + 0j):
        odd = copy.deepcopy(inv)
        odd[0][0][0].response.instrument_sensitivity.value = value
        assert_same_outcome(*both(st, odd, "remove_sensitivity"))
    import matplotlib

    matplotlib.use("Agg")
    path = str(tmp_path / "r.png")
    out = aw.from_obspy(st.copy()).remove_response(inv, plot=path)
    assert (tmp_path / "r.png").exists()
    assert_same_outcome(out, obspy_result(st, inv, plot=path))


class _Lookup:
    """Not an inventory, but with ``get_response`` (ObsPy calls it)."""

    def __init__(self, inv):
        self.inv = inv

    def get_response(self, *args):
        return self.inv.get_response(*args)


def test_called_from_obspy_works_in_place():
    """ObsPy's own code calls remove_response for its effect in place."""
    rs = [seismometer(1500.0)]
    st = aw.from_obspy(stream_of(rs))
    inv = inventory_of(st, rs)
    expected = st.remove_response(inv)
    namespace = {"__name__": "obspy.fake", "st": st, "inv": inv}
    exec("st[0].remove_response(inv)\nst[0].remove_sensitivity(inv)", namespace)
    sens = expected.remove_sensitivity(inv)
    np.testing.assert_allclose(st[0].data, sens[0].data, rtol=1e-15)


def test_debug_addresses_record_the_inputs():
    rs = [seismometer(1500.0), seismometer(1600.0)]
    st = aw.from_obspy(stream_of(rs))
    inv = inventory_of(st, rs)
    _core._debug_addresses = []
    try:
        st.remove_response(inv)
        st.remove_sensitivity(inv)
        got = list(_core._debug_addresses)
    finally:
        _core._debug_addresses = None
    want = [tr.data.ctypes.data for tr in st] * 2
    assert got == want
