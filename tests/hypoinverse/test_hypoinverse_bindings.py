"""The ``seis._seis.hypoinverse`` bindings: zero copy, validation, file
formats, fuzzing and thread-count determinism."""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shared
from hypoinverse_helpers import EVENTS, TIGHT, exact_picks, layered
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from obspy import UTCDateTime
from seis._seis import common
from seis._seis import hypoinverse as _hyp
from shared import run_with_threads, slow, written

import seis.locate.hypoinverse as hp
from seis.io._source import text_arrays
from seis.locate.hypoinverse import CrustModel, locate_arrays
from seis.test import assert_runs_on_seis_pool

TESTONE = Path(__file__).parents[2] / "vendor" / "hypoinverse" / "testone"


def test_layered_model_reaches_rust_without_a_copy(monkeypatch):
    """``layered_model`` gives Rust the vp and vs buffers of the checked model
    (its layer tops below the model top are a new array)."""
    from types import SimpleNamespace

    from seis.core import velocity
    from seis.core.velocity import layered_model
    from seis.locate.hypoinverse import _catalog

    vp, vs = [5000.0, 6000.0, 6600.0], [2900.0, 3500.0, 3800.0]
    model = layered_model([-1000.0, 4000.0, 15000.0], vp, vs)
    seen = []

    def layered(velocity, top):
        seen.append((common._data_address(velocity), common._data_address(top)))
        return _hyp.CrustModel.layered(velocity, top)

    proxy = SimpleNamespace(CrustModel=SimpleNamespace(layered=layered))
    monkeypatch.setattr(_catalog, "_hyp", proxy)
    monkeypatch.setattr(velocity, "check_layered_model", lambda model: model)
    p, s = hp.layered_model(model, "P"), hp.layered_model(model, "S")
    assert p.parameters()["velocity"].tolist() == vp
    assert s.parameters()["velocity"].tolist() == vs
    (vp, top_p), (vs, top_s) = seen
    assert vp == common._data_address(model["vp"].to_numpy())
    assert vs == common._data_address(model["vs"].to_numpy())
    assert common._data_address(model["depth"].to_numpy()) not in (top_p, top_s)


def table_model(v0=4000.0, k=0.05, redv=0.000125):
    """A CRT table of a linear-gradient model, from the CRL model's rays."""
    dd1, nd1, dd2, nd2 = 2000.0, 20, 4000.0, 21
    dz1, nz1, dz2, nz2 = 1000.0, 10, 2000.0, 17
    dist = np.concatenate(
        [np.arange(nd1 + 1) * dd1, nd1 * dd1 + np.arange(1, nd2 + 1) * dd2]
    )
    depth = np.concatenate(
        [np.arange(nz1 + 1) * dz1, nz1 * dz1 + np.arange(1, nz2 + 1) * dz2]
    )
    crl = CrustModel.linear_gradient(v0, k)
    x, z = np.meshgrid(dist, depth)
    ray = crl.ray(x.ravel(), z.ravel(), np.zeros(x.size))
    assert ray["valid"].all()
    kt = np.round((ray["time"].reshape(x.shape) - x * redv) * 2000.0 - 32000.0).astype(
        np.int64
    )
    vz = v0 + k * depth
    # in units of 100 m, as in the file
    kdhr = np.round(np.sqrt(vz * vz - v0 * v0) / k / 100.0).astype(np.int64)
    zmax = 60000.0
    return CrustModel.table(
        "GRADIENT TABLE",
        redv,
        np.array([0.0, zmax]),
        np.array([v0, v0 + k * zmax]),
        (dd1, nd1, dd2, nd2, dz1, nz1, dz2, nz2),
        kdhr,
        kt,
    ), crl


# Zero copy.


def test_inputs_are_not_copied():
    # Through the real entry point: the arrays Rust located from are the
    # caller's, for every input column, and the models are shared.
    model = layered()
    n = len(EVENTS)
    data = exact_picks(model, EVENTS)
    data.update(
        station_p_delay=np.zeros(12),
        station_s_delay=np.zeros(12),
        station_weight=np.ones(12),
        station_site=np.arange(12),
        trial_latitude=np.full(n, np.nan),
        trial_longitude=np.full(n, np.nan),
        trial_model_depth=np.full(n, np.nan),
        trial_origin_time=np.full(n, np.nan),
        trial_fix=np.zeros(n, dtype=np.int64),
    )
    s_model = layered()
    out = locate_arrays(
        **data, p_model=model, s_model=s_model, _debug_input_addresses=True
    )
    seen = out.pop("_input_addresses")
    assert set(seen) == set(data) | {"p_model", "s_model"}
    for key, a in data.items():
        assert seen[key] == a.ctypes.data, key
    assert (out["status"] == 0).all()
    # A copied model would have a new address on every call.
    again = locate_arrays(
        **data, p_model=model, s_model=s_model, _debug_input_addresses=True
    )["_input_addresses"]
    assert (again["p_model"], again["s_model"]) == (seen["p_model"], seen["s_model"])
    assert seen["p_model"] != seen["s_model"]
    ratio = _hyp.locate(
        **exact_picks(model, EVENTS), p_model=model, _debug_input_addresses=True
    )
    assert ratio["_input_addresses"]["p_model"] == seen["p_model"]
    assert "s_model" not in ratio["_input_addresses"]


def test_misaligned_and_odd_strides_are_rejected():
    model = layered()
    data = exact_picks(model, EVENTS)
    packed = np.zeros(len(data["pick_time"]), dtype=[("a", "i1"), ("t", "f8")])
    packed["t"] = data["pick_time"]
    assert packed["t"].strides[0] % 8 != 0
    with pytest.raises(ValueError, match="ascontiguousarray"):
        _hyp.locate(**dict(data, pick_time=packed["t"]), p_model=model)
    raw = np.zeros(8 * 12 + 1, dtype=np.uint8)
    unaligned = raw[1:].view(np.float64)
    assert not unaligned.flags.aligned
    with pytest.raises(ValueError, match="ascontiguousarray"):
        _hyp.locate(**dict(data, station_elevation=unaligned), p_model=model)
    with pytest.raises(ValueError, match="ascontiguousarray"):
        model.ray(unaligned, unaligned, unaligned)
    # Broadcast inputs are views without memory; their counts are bounded.
    huge = np.broadcast_to(np.float64(1.0), (10**8,))
    with pytest.raises(ValueError, match=r"broadcast inputs: .*, got 100000000"):
        model.ray(huge, huge, huge)
    with pytest.raises(ValueError, match="must be at most"):
        _hyp.distance_azimuth(huge, huge, huge, huge)
    offsets = np.broadcast_to(np.int64(0), (10**8,))
    with pytest.raises(ValueError, match="must be at most"):
        _hyp.locate(**dict(data, event_offsets=offsets), p_model=model)
    with pytest.raises(ValueError, match="must be at most"):
        _hyp.write_delays(["A"], ["B"], huge)
    # The km copies of metre inputs are bounded before they are made.
    points = np.broadcast_to(np.float64(1000.0), (100_001,))
    with pytest.raises(ValueError, match=r"number of layers: .*, got 100001"):
        CrustModel.layered(points, points)
    with pytest.raises(ValueError, match=r"CRT model points: .*, got 100001"):
        CrustModel.table(
            "T",
            0.0,
            points,
            points,
            (1000.0, 1, 1000.0, 1, 1000.0, 1, 1000.0, 1),
            np.zeros(1, np.int64),
            np.zeros((1, 1), np.int64),
        )
    with pytest.raises(
        ValueError, match=r"length of trial_model_depth: must be at most"
    ):
        _hyp.locate(**dict(data, trial_model_depth=huge), p_model=model)


def test_real_arrays_are_not_limited():
    # Only broadcast inputs are limited (common.MAX_ROWS): real arrays
    # already hold memory in proportion to the outputs. 10 000 001 rows
    # were refused before the migration (the pick limit).
    n = 10_000_001
    x = np.full(n, 38.0)
    dist, az = _hyp.distance_azimuth(x, x, x, x)
    assert len(dist) == n and not dist.any() and not az.any()
    # A broadcast input of the same length is within common.MAX_ROWS.
    one = np.broadcast_to(np.float64(38.0), (n,))
    assert len(_hyp.distance_azimuth(x, one, x, one)[0]) == n


@slow  # needs 0.8 GB
def test_real_arrays_beyond_max_rows_are_accepted():
    # common.rows_checked limits the rows only when no input stores them: a
    # real array of MAX_ROWS + 1 rows is accepted, alone or with broadcast
    # inputs, and only broadcast inputs of that length are refused.
    n = common.MAX_ROWS + 1
    x = np.full(n, 38.0)
    dist, az = _hyp.distance_azimuth(x, x, x, x)
    assert len(dist) == len(az) == n
    del dist, az
    one = np.broadcast_to(np.float64(38.0), (n,))
    assert len(_hyp.distance_azimuth(x, one, one, one)[0]) == n
    with pytest.raises(ValueError, match=f"broadcast inputs: .*, got {n}"):
        _hyp.distance_azimuth(one, one, one, one)


def test_offset_errors_name_the_argument():
    model = layered()
    data = exact_picks(model, EVENTS[:1])
    n = len(data["pick_time"])
    with pytest.raises(
        ValueError,
        match=rf"event_offsets\[\d+\]: must be the number of rows {n}, got {n + 1}",
    ):
        _hyp.locate(**dict(data, event_offsets=np.array([0, n + 1])), p_model=model)


def owns_nothing(out: dict):
    for key, arr in out.items():
        if isinstance(arr, np.ndarray):
            assert arr.flags.owndata is False, key
            assert arr.base is not None, key
        else:
            # Text: pyarrow large_string, imported from Rust's buffers.
            assert isinstance(arr, pa.LargeStringArray), key


def test_text_is_arrow_and_round_trips():
    # Conventions item 14: binding text is pyarrow large_string (compare
    # with .to_pylist() or as_py(): a pyarrow scalar never equals a str);
    # the public readers wrap it as pandas str without a copy; every writer
    # takes it back, as it takes lists, numpy U arrays and pandas Series.
    text = (TESTONE / "allseed.sta").read_text()
    raw = _hyp.read_stations(text)
    station = raw["station"]
    assert station.type == pa.large_string() and station[0] != station[0].as_py()
    public = hp.io.read_stations(text=text)["station"]
    assert isinstance(public.dtype, pd.StringDtype) and isinstance(public[0], str)
    assert public.tolist() == station.to_pylist()
    # read_stations wraps the binding's array in place.
    wrapped = text_arrays(raw)["station"]
    data = lambda a: a.buffers()[2].address  # noqa: E731
    assert data(wrapped._pa_array.chunks[0]) == data(station)
    cols = ["station", "network", "channel", "location"]
    nums = [raw[k] for k in ("latitude", "longitude", "elevation")]
    want = _hyp.write_stations(*(raw[k] for k in cols), *nums)
    for convert in (
        lambda a: a,
        lambda a: a.to_pylist(),
        lambda a: np.array(a.to_pylist(), dtype=str),
        lambda a: pd.Series(pd.array(a, dtype="str")),
        lambda a: pa.array(a.to_pylist(), pa.string()),
        lambda a: pa.chunked_array([a]),
    ):
        assert _hyp.write_stations(*(convert(raw[k]) for k in cols), *nums) == want
    with pytest.raises(ValueError, match="station: must not hold missing values"):
        _hyp.write_stations(
            pa.array([None], pa.large_string()), ["B"], ["C"], [""], *[np.ones(1)] * 3
        )


def test_outputs_are_moved_not_copied():
    model = layered()
    data = exact_picks(model, EVENTS)
    out = _hyp.locate(**data, p_model=model)
    assert len(out) == 37
    owns_nothing(out)
    owns_nothing(model.ray(np.ones(3), np.ones(3), np.zeros(3)))
    owns_nothing(dict(enumerate(_hyp.distance_azimuth(*[np.zeros(2)] * 4))))
    owns_nothing(_hyp.read_archive((TESTONE / "testone.arc").read_text()))
    assert out["quality"].type == pa.large_string()
    low = locate_arrays(**data, p_model=model)
    # The binding's letters, passed on as its pyarrow strings.
    assert low["quality"].type == pa.large_string()
    residual = low["pick_residual"]
    assert residual.flags.owndata is False and residual.base is not None


def test_strided_inputs_match_contiguous():
    model = layered()
    data = exact_picks(model, EVENTS)
    strided = {}
    for key, a in data.items():
        doubled = np.repeat(a, 2)
        strided[key] = doubled[::2]
        assert not strided[key].flags.c_contiguous or len(a) < 2
    a = _hyp.locate(**data, p_model=model, **TIGHT)
    b = _hyp.locate(**strided, p_model=model, **TIGHT)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


# Models and rays.


def test_models():
    m = layered()
    assert m.kind == "layered" and m.min_depth == 0.0 and "layered" in repr(m)
    crl = CrustModel.linear_gradient(5000.0, 0.1, reference_elevation=1000.0)
    assert crl.kind == "linear_gradient" and crl.min_depth == -1000.0
    assert crl.parameters()["reference_elevation"] == 1000.0
    crv = CrustModel.gradient_over_halfspace(
        5000.0, 0.05, 20000.0, 7000.0, use_station_elevation=True
    )
    assert crv.kind == "gradient_over_halfspace"
    assert crv.parameters()["use_station_elevation"] is True
    table, gradient = table_model()
    assert table.kind == "table"
    p = table.parameters()
    assert p["kt"].shape == (28, 42) and p["kt"].dtype == np.int64
    again = CrustModel.table(
        p["name"],
        p["redv"],
        p["depths"],
        p["velocities"],
        p["grid"],
        p["kdhr"],
        p["kt"],
    )
    assert again.parameters()["grid"] == p["grid"]
    # The table reproduces the gradient model's times.
    x, z = np.array([5000.0, 33000.0, 101000.0]), np.array([2500.0, 7000.0, 31000.0])
    t, g = table.ray(x, z, np.zeros(3)), gradient.ray(x, z, np.zeros(3))
    np.testing.assert_allclose(t["time"], g["time"], atol=0.01)
    for bad in (
        lambda: CrustModel.layered(np.array([5000.0, 6000.0]), np.array([0.0])),
        lambda: CrustModel.linear_gradient(-1000.0, 0.1),
        lambda: CrustModel.gradient_over_halfspace(5000.0, 0.05, 20000.0, 5500.0),
        lambda: CrustModel.table(
            "X",
            1e-4,
            p["depths"],
            p["velocities"],
            p["grid"],
            p["kdhr"],
            p["kt"][:, :3],
        ),
        lambda: CrustModel.table(
            "X",
            1e-4,
            p["depths"],
            p["velocities"],
            p["grid"],
            np.full(28, 2**40),
            p["kt"],
        ),
    ):
        with pytest.raises(ValueError):
            bad()


def test_rays():
    m = layered()
    r = m.ray(np.array([10000.0, -1000.0, np.nan]), np.full(3, 5000.0), np.zeros(3))
    np.testing.assert_array_equal(r["valid"], [True, False, False])
    assert np.isnan(r["time"][1:]).all() and np.isnan(r["takeoff"][1:]).all()
    assert r["time"][0] > 10000.0 / 6000.0
    # the derivatives are s/m: dt/dr at most the slowness of the fastest layer
    # passed, here the source layer's
    assert 0.0 < r["dtdr"][0] < 1.0 / 6000.0 + 1e-12
    crl = CrustModel.linear_gradient(5000.0, 0.1, reference_elevation=1000.0)
    one = np.ones(1)
    legacy = crl.ray(one * 10000, one * 3000, one * 0, legacy_hypoinverse141=True)
    shifted = crl.ray(one * 10000, one * 2000, one * 0)
    assert legacy["time"][0] == shifted["time"][0]
    with pytest.raises(ValueError, match="depth has 3 elements but distance has 2"):
        m.ray(np.ones(2), np.ones(3), np.ones(2))
    d, az = _hyp.distance_azimuth(
        np.array([38.0]), np.array([-122.0]), np.array([38.1]), np.array([-122.0])
    )
    assert d[0] == pytest.approx(11100.0, abs=50.0) and az[0] == pytest.approx(
        0.0, abs=1e-6
    )
    with pytest.raises(ValueError, match="longitude has 2 elements"):
        _hyp.distance_azimuth(np.ones(1), np.ones(2), np.ones(1), np.ones(1))


def test_model_errors_state_si_units():
    """Model and trial-depth errors give the limits in m and m/s (and the
    files' km where a file can hold the value)."""
    for make, match in (
        (
            lambda: CrustModel.layered(np.array([0.5]), np.array([0.0])),
            r"at least 1 m/s \(0.001 km/s in a CRH file\)",
        ),
        (
            lambda: CrustModel.linear_gradient(0.5, 0.1),
            "CRL model needs finite values, velocity >= 1 m/s, gradient > 0",
        ),
        (
            lambda: CrustModel.gradient_over_halfspace(5000.0, 0.05, 20000.0, 5500.0),
            "reference elevation of at least 1 m/s, positive",
        ),
        (
            lambda: table_model(redv=2.0),
            r"at most 1 s/m in size \(1000 s/km in a CRT file\)",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            make()
    model = layered()
    for depths, match in (
        (
            [2.0e6],
            r"trial_depths\[0\]: must be finite and at most 1000000 m, got 2000000",
        ),
        (
            [-1500.0],
            r"trial_depths\[0\]: must not be above the model top \(0 m\), got -1500",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _hyp.check_params(p_model=model, trial_depths=depths)


# Configuration.


def test_settings():
    c = _hyp.defaults()
    h = _hyp.defaults(hypoinverse=True)
    assert c["reading_error"] == 0.1 and h["reading_error"] == 0.15
    assert c["distance_weighting"] == (4, 50000.0, 1.0, 3.0)
    assert c["trial_depths"] == [5000.0] and c["dxfix"] == 7000.0
    assert c["min_adjustment"] == 40.0 and c["d2far"] == 250000.0
    assert {"dxfix", "d2far", "residual_weighting"} <= set(c)
    model = layered()
    data = exact_picks(model, EVENTS[:1])
    # Every setting round-trips; None means the default.
    out = _hyp.locate(**data, p_model=model, **c)
    assert out["status"][0] == 0
    out = _hyp.locate(**data, p_model=model, min_picks=None)
    assert out["status"][0] == 0
    out = _hyp.locate(**data, p_model=model, hypoinverse_defaults=True)
    assert out["trial_depth"][0] == 7000.0
    # The public preset, passed as keywords, is the binding's switch.
    own = locate_arrays(**data, p_model=model, **hp.HYPOINVERSE_DEFAULTS)
    assert set(own) == set(out)
    for key in out:
        np.testing.assert_array_equal(np.asarray(own[key]), np.asarray(out[key]))
    for settings_, match in (
        ({"damping": 3}, "unexpected keyword argument 'damping'"),
        ({"config": {}}, "unexpected keyword argument 'config'"),
    ):
        with pytest.raises(TypeError, match=match):
            _hyp.locate(**data, p_model=model, **settings_)
    for settings_, match in (
        ({"min_picks": "four"}, "min_picks"),
        ({"min_picks": 3}, "min_picks"),
        ({"residual_weighting": (1, 2.0)}, "residual_weighting"),
        ({"trial_depths": [1000.0, 2000.0], "fix_depth": True}, "fix"),
        ({"max_iterations": 2**62}, "iteration"),
        ({"trial_depths": 5000.0}, "trial_depths"),
        ({"trial_depths": range(10**12)}, "more than 100 depths"),
    ):
        with pytest.raises(ValueError, match=match):
            _hyp.locate(**data, p_model=model, **settings_)
    # check_params checks the models and the S model choice with p_model.
    _hyp.check_params(p_model=model, s_model=model, min_picks=4)
    for kw, match in (
        ({"s_model": model, "vp_vs_ratio": 1.7}, "either s_model or vp_vs_ratio"),
        ({"trial_depths": [-1000.0]}, "above the model top"),
        ({"vp_vs_ratio": -1.0}, "vp_vs_ratio"),
    ):
        with pytest.raises(ValueError, match=match):
            _hyp.check_params(p_model=model, **kw)
        with pytest.raises(ValueError, match=match):
            _hyp.locate(**data, p_model=model, **kw)
    with pytest.raises(ValueError, match="need p_model"):
        _hyp.check_params(vp_vs_ratio=1.7)


# Files.


def test_testone_files_round_trip():
    # Through the public readers and writers.
    stations = hp.io.read_stations(TESTONE / "allseed.sta")
    assert len(stations["station"]) == 9325
    assert stations["latitude"].dtype == np.float64
    text = written(
        hp.io.write_stations,
        stations["station"],
        stations["network"],
        stations["channel"],
        stations["location"],
        stations["latitude"],
        stations["longitude"],
        stations["elevation"],
        weight=stations["weight"],
        component=stations["component"],
    )
    again = hp.io.read_stations(text=text)
    for key in stations:
        if stations[key].dtype == np.float64:
            np.testing.assert_allclose(
                again[key], stations[key], atol=1e-4, err_msg=key
            )
        else:
            assert isinstance(stations[key].dtype, pd.StringDtype), key
            assert again[key].tolist() == stations[key].tolist(), key
    delays = hp.io.read_delays(TESTONE / "gey4.del")
    assert len(delays["delay"]) > 300
    # The file has no header (hydel.for): its first line is CML's delay.
    assert (delays["station"][0], delays["delay"][0]) == ("CML", 0.11)
    text = written(
        hp.io.write_delays, delays["station"], delays["network"], delays["delay"]
    )
    assert np.array_equal(hp.io.read_delays(text=text)["delay"], delays["delay"])
    name, crh = hp.io.read_crh(TESTONE / "gey.crh")
    assert crh.kind == "layered" and name
    assert hp.io.read_crh(text=written(hp.io.write_crh, name, crh))[1].parameters()[
        "top"
    ].tolist() == (crh.parameters()["top"].tolist())
    table, _ = table_model()
    text = written(hp.io.write_crt, table)
    np.testing.assert_array_equal(
        hp.io.read_crt(text=text).parameters()["kt"], table.parameters()["kt"]
    )
    with pytest.raises(ValueError, match="layered"):
        written(hp.io.write_crh, "X", table)
    with pytest.raises(ValueError, match="table"):
        written(hp.io.write_crt, crh)


def test_writers_take_padded_codes():
    # Trailing blanks of a code are the field's padding: a blank component
    # and SEED location, the 3-column remark "IP " and a padded model name
    # are written and read back trimmed (2026-12-14 review: a rule against
    # trailing whitespace refused them all).
    one = np.ones(1)
    text = _hyp.write_stations(
        ["S1 "],
        ["XX"],
        ["HHZ"],
        ["  "],
        one * 38,
        one * -122,
        one * 10,
        component=[" "],
    )
    back = hp.io.read_stations(text=text)
    assert (back["station"][0], back["location"][0], back["component"][0]) == (
        "S1",
        "",
        "",
    )
    assert (
        hp.io.read_delays(text=_hyp.write_delays(["S1 "], ["XX"], one))["station"][0]
        == "S1"
    )
    _, crh = _hyp.read_crh((TESTONE / "gey.crh").read_text())
    assert _hyp.read_crh(_hyp.write_crh("GEY model ", crh))[0] == "GEY model"
    arc = hp.io.read_archive(TESTONE / "testone.arc")
    k = int(np.flatnonzero(arc["has_p"])[0])
    remark = arc["p_remark"].astype(object)
    remark[k] = remark[k][:2] + " "
    padded = dict(arc, p_remark=remark.astype(str))
    assert padded["p_remark"][k].endswith(" ")
    again = hp.io.read_archive(text=_hyp.write_archive(padded))
    assert again["p_remark"][k] == padded["p_remark"][k].rstrip()


def test_writers_refuse_control_characters():
    # A CR or LF in a code would end its fixed-column record early: "S1\n"
    # wrote two lines, which read_stations refused (2026-12-14 review).
    one = np.ones(1)
    for bad in ("S1\n", "S1\r", "\tS1", "S\x001"):
        with pytest.raises(ValueError, match="contains a control character"):
            _hyp.write_stations([bad], ["XX"], ["HHZ"], [""], one, one, one)
        with pytest.raises(ValueError, match="contains a control character"):
            _hyp.write_delays([bad], ["XX"], one)
    _, crh = _hyp.read_crh((TESTONE / "gey.crh").read_text())
    with pytest.raises(ValueError, match=r"model name .* control character"):
        _hyp.write_crh("GEY\r\n", crh)
    arc = hp.io.read_archive(TESTONE / "testone.arc")
    k = int(np.flatnonzero(arc["has_p"])[0])
    remark = arc["p_remark"].astype(object)
    remark[k] = "I\nP"
    with pytest.raises(ValueError, match=r"remark .* control character"):
        _hyp.write_archive(dict(arc, p_remark=remark.astype(str)))


@pytest.mark.parametrize("code", ["", "    A", "$ABC"])
def test_write_archive_refuses_codes_that_do_not_read_back(code, tmp_path):
    # Blank columns 1-4 end the event, and a line starting with $ is skipped.
    arc = hp.io.read_archive(TESTONE / "testone.arc")
    station = arc["phase_station"].astype(object)
    station[1] = code
    with pytest.raises(ValueError, match=r"station .* starts with"):
        hp.io.write_archive(
            dict(arc, phase_station=station.astype(str)), tmp_path / "x.arc"
        )
    assert not (tmp_path / "x.arc").exists()


def test_archive_round_trip():
    arc = hp.io.read_archive(TESTONE / "testone.arc")
    assert len(arc["header_minute"]) == 1
    assert len(arc["phase_station"]) == 126
    assert arc["header_error_length"].shape == (1, 3)
    text = written(hp.io.write_archive, arc)
    again = hp.io.read_archive(text=text)
    assert again.keys() == arc.keys()
    # The writer writes input fields only (not the location results).
    inputs = [
        k
        for k in arc
        if k.startswith(("terminator_", "has_", "phase_"))
        or k.endswith(("_remark", "_weight_code", "_time"))
        or k
        in (
            "header_minute",
            "header_seconds",
            "header_latitude",
            "header_longitude",
            "header_depth",
            "header_event_id",
        )
    ]
    inputs = [
        k
        for k in inputs
        if k
        not in (
            "phase_line",
            "phase_distance",
            "phase_takeoff",
            "phase_azimuth",
            "header_remark",
        )
    ]
    assert len(inputs) == 30
    for key in inputs:
        a, b = arc[key], again[key]
        if isinstance(a.dtype, pd.StringDtype):
            assert b.tolist() == a.tolist(), key
        elif a.dtype == np.float64:
            np.testing.assert_allclose(b, a, atol=1e-6, equal_nan=True, err_msg=key)
        else:
            assert a.dtype.kind in "ib", key
            np.testing.assert_array_equal(b, a, err_msg=key)
    broken = dict(arc, phase_event=np.array([1] * 126, dtype=np.int64))
    with pytest.raises(ValueError, match="phase_event"):
        _hyp.write_archive(broken)
    for key, value in (
        ("header_seconds", np.zeros(2)),
        ("header_error_dip", np.zeros((1, 2))),
        ("header_remark", ["ab"]),
        ("has_p", np.zeros(126)),
    ):
        with pytest.raises(ValueError, match=key):
            _hyp.write_archive(dict(arc, **{key: value}))
    missing = dict(arc)
    del missing["p_time"]
    with pytest.raises(ValueError, match="missing archive column"):
        _hyp.write_archive(missing)
    # An error-axis column broadcast to far more rows than events (2**40,
    # terabytes if copied) is refused by its row count, before any copy.
    huge = np.broadcast_to(np.zeros(3), (2**40, 3))
    with pytest.raises(ValueError, match="header_error_azimuth"):
        _hyp.write_archive(dict(arc, header_error_azimuth=huge))


def test_dataset_locates_testone():
    data, lines = hp.io.read_inputs(
        TESTONE / "allseed.sta",
        TESTONE / "testone.phs",
        delays=TESTONE / "gey4.del",
    )
    assert len(data["event_offsets"]) == 2
    _, crh = hp.io.read_crh(TESTONE / "gey.crh")
    # The location inputs pass directly; the line bookkeeping is apart.
    assert set(lines) == {"pick_line", "skipped_event", "skipped_line"}
    assert not set(lines) & set(data)
    assert len(lines["pick_line"]) == len(data["pick_time"])
    assert len(lines["skipped_event"]) == len(lines["skipped_line"])
    out = locate_arrays(**data, p_model=crh, vp_vs_ratio=1.78)
    assert out["status"].tolist() == [0]
    # the two dicts split the binding's columns, values unchanged
    flat = _hyp.read_dataset(
        (TESTONE / "allseed.sta").read_text(),
        (TESTONE / "testone.phs").read_text(),
        delays=(TESTONE / "gey4.del").read_text(),
    )
    assert set(flat) == set(data) | set(lines)
    for key, value in flat.items():
        np.testing.assert_array_equal((lines if key in lines else data)[key], value)
    # with stations missing, lines are skipped; pick_line and skipped_line
    # index the archive's station lines of each event
    arc_text = (TESTONE / "testone.arc").read_text()
    some, some_lines = hp.io.read_inputs(
        "\n".join(STA_LINES).encode(), arc_text.encode()
    )
    arc = hp.io.read_archive(text=arc_text)
    known = set(hp.io.read_stations(text="\n".join(STA_LINES))["station"])
    first = np.searchsorted(arc["phase_event"], np.arange(len(arc["header_minute"])))
    n = np.diff(some["event_offsets"])
    event = np.repeat(np.arange(len(n)), n)
    picked = arc["phase_station"][first[event] + some_lines["pick_line"]]
    skipped = arc["phase_station"][
        first[some_lines["skipped_event"]] + some_lines["skipped_line"]
    ]
    assert (
        len(picked)
        and len(skipped)
        and len(picked) + len(skipped) == len(arc["phase_station"])
    )
    assert set(picked) <= known and not set(skipped) & known
    for key in lines:
        with pytest.raises(TypeError, match=key):
            locate_arrays(**data, **{key: lines[key]}, p_model=crh)
    arc = hp.io.read_archive(TESTONE / "testone.arc2")
    assert out["latitude"][0] == pytest.approx(arc["header_latitude"][0], abs=0.01)
    for trials in ("none", "header"):
        assert len(hp.io.read_inputs(b"", b"", trials=trials)[0]["event_offsets"]) == 1
    with pytest.raises(ValueError, match="trials"):
        hp.io.read_inputs(b"", b"", trials="x")
    with pytest.raises(ValueError, match="letters"):
        hp.io.read_inputs(b"", b"", letters=(6, 2, 3, 2))


def test_read_archive_known_values():
    # Columns of the first lines of the archive written by the original:
    # 201001030833077538 4882122W4897  245  0 78 19  1   623776  13 ...
    # SQK  BG  DPE    4201001030833    0   0  0  896ES 3  27 ...
    # SQK  BG  DPZ IPU0201001030833  831   3211 ...
    arc = hp.io.read_archive(TESTONE / "testone.arc2")
    minute = UTCDateTime(2010, 1, 3, 8, 33).timestamp
    assert arc["header_minute"][0] == minute
    expected = dict(
        header_seconds=7.75,
        header_latitude=38 + 48.82 / 60,
        header_longitude=-(122 + 48.97 / 60),
        header_depth=2450.0,  # lengths in m (km in the file)
        header_geoid_depth=1740.0,
        header_datum=710.0,
        header_rms=0.06,
        header_gap=19.0,
        header_min_distance=1000.0,
        header_erh=90.0,
        header_erz=130.0,
    )
    # the lengths converted from the file's km (1e-9 km is 1e-6 m)
    lengths = {"header_depth", "header_geoid_depth", "header_min_distance"}
    lengths |= {"header_erh", "header_erz"}
    for key, value in expected.items():
        atol = 1e-6 if key in lengths else 1e-9
        assert arc[key][0] == pytest.approx(value, abs=atol), key
    assert arc["header_n_weighted"][0] == 78
    assert arc["header_event_id"][0] == arc["terminator_event_id"][0] == 71329580
    assert arc["header_crust_model"][0] == "GEY"
    assert arc["phase_station"][:2].tolist() == ["SQK", "SQK"]
    assert arc["phase_channel"][:2].tolist() == ["DPE", "DPZ"]
    assert arc["has_p"][:2].tolist() == [False, True]
    assert arc["has_s"][:2].tolist() == [True, False]
    assert arc["p_time"][1] == pytest.approx(minute + 8.31, abs=1e-6)
    assert arc["p_remark"][1] == "IPU"
    assert arc["p_weight_code"][:2].tolist() == [-1, 0]
    assert (arc["p_residual"][1], arc["p_weight"][1]) == (0.03, 2.11)
    assert np.isnan(arc["p_time"][0]) and np.isnan(arc["s_time"][1])
    assert arc["s_time"][0] == pytest.approx(minute + 8.96, abs=1e-6)
    assert (arc["s_remark"][0], arc["s_weight_code"][0]) == ("ES", 3)
    assert (arc["s_residual"][0], arc["s_weight"][0]) == (0.27, 0.02)
    assert arc["phase_distance"][1] == pytest.approx(1200.0, abs=1e-6)
    assert (arc["phase_takeoff"][1], arc["phase_azimuth"][1]) == (151.0, 26.0)


def test_card_field_endpoints():
    # An S at either end of its P's card field (-99.99 and 999.99 s after
    # the P's minute) stays on the card, one centisecond beyond it is a
    # card of its own and out of the window (the reference minute is the
    # P's, or 6 after it for the early S).
    base = float(UTCDateTime(2020, 1, 1).timestamp)
    ends = [999.99, 1000.0, -99.99, -100.0]
    late = base + 6 * 60 + 1
    data = exact_picks(layered(), EVENTS[:1])
    out = _hyp.locate(
        station_latitude=data["station_latitude"],
        station_longitude=data["station_longitude"],
        station_elevation=data["station_elevation"],
        event_offsets=np.arange(0, 9, 2, dtype=np.int64),
        pick_station=np.zeros(8, dtype=np.int64),
        pick_phase=np.tile([0, 1], 4).astype(np.int64),
        pick_time=np.array([t for s in ends for t in (base + 10, base + s)]),
        pick_weight_code=np.zeros(8, dtype=np.int64),
        p_model=layered(),
        trial_latitude=np.full(4, np.nan),
        trial_longitude=np.full(4, np.nan),
        trial_model_depth=np.full(4, np.nan),
        trial_origin_time=np.array([np.nan, np.nan, late, late]),
        trial_fix=np.zeros(4, dtype=np.int64),
    )
    assert out["pick_skipped"].tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    assert _hyp.CARD_CENTISECONDS == (-9999, 99999)


def test_trial_datums_and_skipped_picks():
    model = layered()
    data = exact_picks(model, EVENTS)
    data["station_elevation"] = np.arange(12) * 100.0
    out = _hyp.locate(**data, p_model=model, **TIGHT)
    assert not out["pick_skipped"].any()
    trials = dict(
        trial_latitude=out["latitude"],
        trial_longitude=out["longitude"].copy(),
        trial_origin_time=out["origin_time"],
    )
    trials["trial_longitude"][2] = np.nan
    datum = _hyp.trial_datums(
        **data, p_model=model, **trials, station_site=np.arange(12)
    )
    np.testing.assert_array_equal(datum[:2], out["depth_datum"][:2])
    assert np.isnan(datum[2])
    crl = CrustModel.linear_gradient(5.0, 0.1)
    assert (_hyp.trial_datums(**data, p_model=crl, **trials) == 0).all()
    with pytest.raises(ValueError, match="trial"):
        _hyp.trial_datums(
            **data, p_model=model, **dict(trials, trial_latitude=np.zeros(1))
        )
    # Pick 5 is an S listed after the P of its station, on that P's phase
    # card: 10 minutes late it keeps the card's minute and is used, 20
    # minutes late it does not fit the card and is skipped.
    assert data["pick_phase"][4:6].tolist() == [0, 1]
    assert data["pick_station"][4] == data["pick_station"][5]
    data["pick_time"][5] += 600.0
    out = _hyp.locate(**data, p_model=model, **TIGHT)
    assert not out["pick_skipped"].any()
    data["pick_time"][5] += 600.0
    out = _hyp.locate(**data, p_model=model, **TIGHT)
    assert np.flatnonzero(out["pick_skipped"]).tolist() == [5]
    assert np.isnan(out["pick_residual"][5])
    assert (out["status"] == 0).all()


def test_writer_validation():
    one = np.ones(1)
    with pytest.raises(ValueError, match="elevation has 2 elements"):
        _hyp.write_stations(["A"], ["B"], ["C"], ["D"], one, one, np.ones(2))
    with pytest.raises(ValueError):
        _hyp.write_stations(["TOOLONG"], ["B"], ["C"], ["D"], one, one, one)
    with pytest.raises(ValueError, match="network: must have length 1"):
        _hyp.write_delays(["A"], [], one)
    with pytest.raises(ValueError, match="station: must be an Arrow string array"):
        _hyp.write_stations([1], ["B"], ["C"], ["D"], one, one, one)
    with pytest.raises(ValueError, match="station"):
        _hyp.write_delays(3, ["B"], one)
    with pytest.raises(ValueError):
        _hyp.write_delays(["A"], ["B"], np.array([np.nan]))


# Fuzzing: every binding raises ValueError (or TypeError) or succeeds.
#
# Each fuzz case is built by a function of a Draws, which takes its choices
# either from hypothesis, for the robustness properties ("hypothesis":
# random examples, asserting only "ValueError, TypeError or success, never
# a crash"), or from a seeded numpy generator, for the statistics
# ("sampled": a fixed sample, the same in every run, install and test
# selection, whose success fraction is asserted with a measured margin).
# hypothesis's example sequence cannot carry statistics, even derandomized:
# it mixes in constants from the local modules imported, so it differs
# between an editable install and a wheel, and with the tests collected.

FUZZ_MODES = pytest.mark.parametrize(
    "sampled", [True, False], ids=["sampled", "hypothesis"]
)

floats = st.floats(allow_nan=True, allow_infinity=True, width=64)

#: Floats that are not ordinary numbers, for the sampled ``Draws.wild``.
WILD = [
    np.nan,
    np.inf,
    -np.inf,
    0.0,
    -0.0,
    1e300,
    -1e300,
    1.7976931348623157e308,
    -1.7976931348623157e308,
    5e-324,
    2.2250738585072014e-308,
]

#: Characters of the sampled ``Draws.text``: printable ASCII, controls and
#: a few non-ASCII letters.
TEXT_CHARS = [chr(c) for c in range(32, 127)] + list("\t\r\n\x00\x85\x7féß€\U0001f600")


class Draws(shared.Draws):
    """:class:`shared.Draws` with any floats, arrays and text."""

    def wild(self) -> float:
        """Any float: NaN, infinite, huge, tiny or ordinary."""
        if self.draw is not None:
            return self.draw(floats)
        if self.boolean():
            return self.choice(WILD)
        return float(self.rng.normal() * 10.0 ** self.integer(-30, 30))

    def real_or_wild(self, lo: float, hi: float) -> float:
        if self.draw is not None:
            return self.draw(st.floats(lo, hi) | floats)
        return self.real(lo, hi) if self.boolean() else self.wild()

    def reals(self, n: int, lo: float, hi: float, wild=False) -> np.ndarray:
        """``n`` floats in ``[lo, hi]``, with ``wild`` sometimes any float."""
        if self.draw is not None:
            elements = st.floats(lo, hi) | floats if wild else st.floats(lo, hi)
            return self.draw(arrays(np.float64, n, elements=elements))
        draw = (
            (lambda: self.real_or_wild(lo, hi)) if wild else lambda: self.real(lo, hi)
        )
        return np.array([draw() for _ in range(n)], dtype=np.float64)

    def wilds(self, n: int) -> np.ndarray:
        if self.draw is not None:
            return self.draw(arrays(np.float64, n, elements=floats))
        return np.array([self.wild() for _ in range(n)], dtype=np.float64)

    def integers(self, n: int, lo: int, hi: int) -> np.ndarray:
        if self.draw is not None:
            return self.draw(arrays(np.int64, n, elements=st.integers(lo, hi)))
        return self.rng.integers(lo, hi, size=n, endpoint=True).astype(np.int64)

    def text(self, max_size: int, alphabet: str | None = None) -> str:
        """Up to ``max_size`` characters, often only a few (as hypothesis's
        text often is)."""
        if self.draw is not None:
            if alphabet is None:
                return self.draw(st.text(max_size=max_size))
            return self.draw(st.text(alphabet=alphabet, max_size=max_size))
        chars = list(alphabet) if alphabet is not None else TEXT_CHARS
        size = self.integer(0, max_size if self.boolean() else min(max_size, 3))
        return "".join(self.choice(chars) for _ in range(size))


#: :func:`shared.run_fuzz` with the draws above.
run_fuzz = partial(shared.run_fuzz, draws=Draws)


PERTURBATIONS = [
    "none",
    "none",
    "none",
    "none",
    "offsets",
    "station",
    "phase",
    "code",
    "time",
    "coordinates",
    "length",
    "trials",
    "vp_vs_ratio",
    "settings",
    "site",
    "weight",
]


def pick_sets(d: Draws):
    """Valid noisy picks of a few events, with one aspect perturbed."""
    n_sta = d.integer(4, 12)
    n_ev = d.integer(0, 4)
    events = [
        (
            d.real(38.3, 38.7),
            d.real(-122.7, -122.3),
            d.real(0.5, 25.0),
            1.6e9 + 100.0 * k,
        )
        for k in range(n_ev)
    ]
    model = layered()
    kw = exact_picks(model, events, n=n_sta)
    n = len(kw["pick_time"])
    kw["pick_time"] = kw["pick_time"] + d.reals(n, -0.1, 0.1)
    kw["pick_weight_code"] = d.integers(n, 0, 4)
    how = d.choice(PERTURBATIONS)
    pick = d.integer(0, max(n - 1, 0))
    bad = d.choice([np.nan, np.inf, -np.inf, 1e300, -1e300])
    if how == "offsets":
        kw["event_offsets"] = d.integers(n_ev + 1, -2, n + 2)
    elif how == "station" and n:
        kw["pick_station"][pick] = d.choice([-1, n_sta, 2**62])
    elif how == "phase" and n:
        kw["pick_phase"][pick] = d.choice([-1, 2, 7])
    elif how == "code" and n:
        kw["pick_weight_code"][pick] = d.choice([-1, 9, 10, 99])
    elif how == "time" and n:
        kw["pick_time"][pick] = bad
    elif how == "coordinates":
        key = d.choice(["station_latitude", "station_longitude", "station_elevation"])
        kw[key][d.integer(0, n_sta - 1)] = bad
    elif how == "length":
        key = d.choice(sorted(kw))
        kw[key] = kw[key][:-1] if len(kw[key]) else kw[key]
    elif how == "trials":
        m = n_ev + d.choice([0, 0, 0, 1])
        kw.update(
            trial_latitude=d.reals(m, 38, 39, wild=True),
            trial_longitude=d.reals(m, -123, -122),
            trial_model_depth=d.reals(m, -5000, 50000, wild=True),
            trial_origin_time=1.6e9 + d.wilds(m),
            trial_fix=d.integers(m, -1, 4),
        )
    elif how == "vp_vs_ratio":
        kw["vp_vs_ratio"] = d.choice([0.0, -1.0, np.nan, 1.0, 3.0])
    elif how == "settings":
        kw.update(
            d.choice(
                [
                    {"legacy_hypoinverse141": True},
                    {"max_iterations": 0},
                    {"keep_weak_events": True},
                    {"min_picks": 20},
                    {"trial_depths": [0.0, 10000.0, 30000.0]},
                    {"reading_error": -1.0},
                ]
            )
        )
    elif how == "site":
        kw["station_site"] = d.integers(n_sta, -1, 3)
    elif how == "weight":
        kw["station_weight"] = d.reals(n_sta, -0.5, 1.5, wild=True)
    return kw


@FUZZ_MODES
def test_fuzz_locate(sampled):
    def check(kw):
        out = _hyp.locate(**kw, p_model=layered())
        n_ev = len(kw["event_offsets"]) - 1
        assert len(out["status"]) == n_ev
        assert len(out["pick_residual"]) == len(kw["pick_time"])
        assert len(out["pick_skipped"]) == len(kw["pick_time"])
        assert set(np.unique(out["status"])) <= {0, 1, 2, 3, 4}
        located = out["status"] == 0
        assert np.isfinite(out["latitude"][located]).all()
        assert np.isfinite(out["rms"][located]).all()
        return located.any()

    # Sampled success measured at 60 of 150 (0.40).
    run_fuzz(pick_sets, check, (0.3, 0.55), sampled=sampled)


def model_parameters(d: Draws):
    """Valid model parameters (m, m/s), sometimes with one value made invalid."""
    n = d.integer(1, 6)
    velocity = np.sort(d.reals(n, 1000.0, 9000.0))
    top = np.concatenate([[0.0], np.cumsum(d.reals(n - 1, 100.0, 20000.0))])
    params = [
        d.real(3000.0, 6000.0),
        d.real(0.01, 0.1),
        d.real(1000.0, 30000.0),
        9000.0,
        d.real(0.0, 1000.0),
    ]
    if d.boolean():
        which = d.integer(0, 6)
        value = d.wild()
        if which < 5:
            params[which] = value
        elif which == 5:
            velocity[d.integer(0, n - 1)] = value
        else:
            top[d.integer(0, n - 1)] = value
    x = d.reals(4, 0, 300000, wild=True)
    z = d.reals(4, -2000, 60000, wild=True)
    e = d.reals(4, -500, 3000)
    return velocity, top, params, (x, z, e), d.boolean()


@FUZZ_MODES
def test_fuzz_models_and_rays(sampled):
    def check(example):
        velocity, top, params, (x, z, e), legacy = example
        models = []
        for build in (
            lambda: CrustModel.layered(velocity, top),
            lambda: CrustModel.linear_gradient(
                params[0], params[1], reference_elevation=params[4]
            ),
            lambda: CrustModel.gradient_over_halfspace(
                *params[:4], reference_elevation=params[4]
            ),
        ):
            with suppress(ValueError):
                models.append(build())
        valid = 0
        for m in models:
            r = m.ray(x, z, e, legacy_hypoinverse141=legacy)
            assert np.isnan(r["time"][~r["valid"]]).all()
            ok = r["valid"]
            assert np.isfinite(r["time"][ok]).all() and (r["time"][ok] >= 0).all()
            assert ((r["takeoff"][ok] >= 0) & (r["takeoff"][ok] <= 180)).all()
            valid += ok.sum()
        return valid > 0

    # Sampled success measured at 147 of 150 (0.98).
    run_fuzz(model_parameters, check, (0.85, 1.0), sampled=sampled)


def tables(d: Draws):
    """The gradient table with its grid, counts or values perturbed."""
    table, _ = table_model()
    p = table.parameters()
    grid, kdhr, kt = list(p["grid"]), p["kdhr"].copy(), p["kt"].copy()
    how = d.choice(["none", "none", "grid", "kt", "shape"])
    if how == "grid":
        k = d.integer(0, 7)
        grid[k] = d.wild() if k % 2 == 0 else d.integer(-3, 2**40)
    elif how == "kt":
        kt[d.integer(0, 27), d.integer(0, 41)] = d.integer(-(2**40), 2**40)
    elif how == "shape":
        kt = kt[:, : d.integer(0, 41)]
    x = d.reals(3, 0, 400000, wild=True)
    z = d.reals(3, -1000, 80000, wild=True)
    return tuple(grid), kdhr, kt, x, z


@FUZZ_MODES
def test_fuzz_table(sampled):
    def check(example):
        grid, kdhr, kt, x, z = example
        m = CrustModel.table(
            "F",
            0.000125,
            np.array([0.0, 60000.0]),
            np.array([4000.0, 7000.0]),
            grid,
            kdhr,
            kt,
        )
        r = m.ray(x, z, np.zeros(3))
        return r["valid"].any()

    # Sampled success measured at 29 of 80 (0.36).
    run_fuzz(tables, check, (0.25, 0.5), sampled=sampled, max_examples=80)


ARC_LINES = (TESTONE / "testone.arc").read_text().splitlines()
STA_LINES = (TESTONE / "allseed.sta").read_text().splitlines()[:40]


def mutated(d: Draws, lines):
    """Lines of a real file with a few characters replaced, or cut short."""
    out = list(lines)
    for _ in range(d.integer(0, 3)):
        i = d.integer(0, len(out) - 1)
        line = out[i]
        j = d.integer(0, max(len(line), 1))
        char = d.choice([*" 0123456789-+.ENSWXO*\t\r", "", "é"])
        out[i] = line[:j] + char + line[j + 1 :]
    if d.integer(0, 4) == 0:
        out = out[: d.integer(0, len(out))]
    return "\n".join(out)


@FUZZ_MODES
def test_fuzz_archive(sampled):
    def check(text):
        arc = _hyp.read_archive(text)
        try:
            out = _hyp.write_archive(arc)
        except ValueError:
            return False
        # What the writer accepts reads back, with every station line.
        try:
            again = _hyp.read_archive(out)
        except ValueError as err:
            raise AssertionError(f"not read back: {out!r}") from err
        assert len(again["header_minute"]) == len(arc["header_minute"])
        np.testing.assert_array_equal(again["phase_event"], arc["phase_event"])
        return len(arc["phase_station"]) > 0

    def build(d):
        return mutated(d, ARC_LINES) if d.boolean() else d.text(300)

    # Sampled success measured at 56 of 150 (0.37).
    run_fuzz(build, check, (0.28, 0.5), sampled=sampled)


@FUZZ_MODES
def test_fuzz_station_files(sampled):
    def check(example):
        text, other = example
        ok = []
        for read in (
            _hyp.read_stations,
            _hyp.read_delays,
            _hyp.read_crh,
            _hyp.read_crt,
        ):
            for t in (text, other):
                with suppress(ValueError):
                    read(t)
        with suppress(ValueError):
            stations = _hyp.read_stations(text)
            ok.append(len(stations["station"]) > 0)
            data = _hyp.read_dataset(text, "\n".join(ARC_LINES), delays=other)
            ok.append(len(data["pick_time"]) > 0)
        return all(ok) and len(ok) == 2

    def build(d):
        return mutated(d, STA_LINES), d.text(100)

    # Sampled success measured at 77 of 150 (0.51).
    run_fuzz(build, check, (0.4, 0.65), sampled=sampled)


def station_columns(d: Draws):
    """One valid station row, sometimes with a value or code made invalid."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    codes = [
        d.text(2, alphabet) + "S",
        d.text(2, alphabet)[:2],
        d.text(2, alphabet) + "Z",
        d.text(2, alphabet)[:2],
    ]
    values = [
        d.real(-89.9, 89.9),
        d.real(-179.9, 179.9),
        float(d.integer(-999, 9999)),
        d.integer(0, 10) / 10,
    ]
    if d.integer(0, 3) == 0:
        if d.boolean():
            codes[d.integer(0, 3)] = (
                d.text(7) if d.boolean() else d.choice(["S1\n", "\rS", "A\x00", "\x85"])
            )
        else:
            values[d.integer(0, 3)] = d.wild()
    return codes, values


@FUZZ_MODES
def test_fuzz_writers(sampled):
    one = lambda x: np.array([x])  # noqa: E731
    arc = _hyp.read_archive((TESTONE / "testone.arc").read_text())

    def check(example):
        codes, values = example
        text = _hyp.write_stations(
            [codes[0]],
            [codes[1]],
            [codes[2]],
            [codes[3]],
            one(values[0]),
            one(values[1]),
            one(values[2]),
            weight=one(values[3]),
        )
        # What the writers accept reads back.
        back = hp.io.read_stations(text=text)
        assert len(back["station"]) == 1
        assert back["latitude"][0] == pytest.approx(values[0], abs=1e-4)
        assert abs(back["elevation"][0] - values[2]) <= 0.5
        # Fixed-column fields are blank-padded: trailing blanks read back
        # trimmed (the hypothesis run found " ").
        assert back["station"][0] == codes[0].rstrip()
        text = _hyp.write_delays([codes[0]], [codes[1]], one(values[3]))
        assert _hyp.read_delays(text)["delay"][0] == pytest.approx(values[3], abs=0.006)
        changed = dict(
            arc, header_depth=one(abs(values[2]) * 10), header_latitude=one(values[0])
        )
        changed["header_remark"] = [codes[0][:1]]
        assert len(_hyp.read_archive(_hyp.write_archive(changed))["header_minute"]) == 1
        return True

    # Sampled success measured at 133 of 150 (0.89).
    run_fuzz(station_columns, check, (0.75, 0.97), sampled=sampled)


def value_like(d: Draws, v):
    """A value of the type of ``v``: usually within a factor of 2 of it,
    sometimes anything of that type (negative, NaN, infinite, huge)."""
    wild = d.integer(0, 3) == 0
    if isinstance(v, bool):
        return d.boolean()
    if isinstance(v, int):
        if wild:
            return d.integer(-(2**63), 2**63 - 1)
        return d.integer(max(v // 2, 0), 2 * v + 1)
    if isinstance(v, float):
        if wild:
            return d.wild()
        return d.real(min(v / 2, 2 * v), max(v / 2, 2 * v))
    if isinstance(v, (list, tuple)):
        values = [value_like(d, x) for x in v]
        return type(v)(values[: len(v) - (wild and d.boolean())])
    return d.wild()


def setting_sets(d: Draws):
    """Up to two settings changed from their defaults, sometimes to the
    wrong type."""
    defaults = _hyp.defaults()
    out = {}
    for _ in range(d.integer(0, 2)):
        key = d.choice(sorted(defaults))
        if d.integer(0, 5) == 0:
            out[key] = d.text(2) if d.boolean() else d.wild()
        else:
            out[key] = value_like(d, defaults[key])
    return out


@FUZZ_MODES
def test_fuzz_settings(sampled):
    model = layered()
    data = exact_picks(model, EVENTS[:1])

    def check(settings_):
        out = _hyp.locate(**data, p_model=model, **settings_)
        assert len(out["status"]) == 1
        return out["status"][0] == 0

    # Sampled success measured at 104 of 150 (0.69).
    run_fuzz(setting_sets, check, (0.55, 0.85), sampled=sampled)


# Threads.

SCRIPT = """
import pickle, sys
import numpy as np
from hypoinverse_helpers import exact_picks, layered
from seis.locate.hypoinverse import locate_arrays
rng = np.random.default_rng(3)
events = [(38.5 + rng.uniform(-0.2, 0.2), -122.5 + rng.uniform(-0.2, 0.2),
           rng.uniform(2, 20), 1.6e9 + 100 * i) for i in range(40)]
model = layered()
data = exact_picks(model, events)
data["pick_time"] = data["pick_time"] + rng.normal(0, 0.05, len(data["pick_time"]))
out = [locate_arrays(**data, p_model=model, legacy_hypoinverse141=legacy)
       for legacy in (False, True)]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here])
    for run in one:
        assert (run["status"] == 0).sum() == 40


POOL_CODE = """
import sys
import numpy as np
sys.path[:0] = [{here!r}, {here!r} + "/.."]
from hypoinverse_helpers import EVENTS, exact_picks, layered
from seis._seis import hypoinverse as _hyp
import seis.locate.hypoinverse as hp
from shared import make_synthetic
model = layered()
data = exact_picks(model, EVENTS)
out = _hyp.locate(**data, p_model=model)
trials = {{"trial_" + k: out[k] for k in ("latitude", "longitude", "origin_time")}}
_hyp.trial_datums(**data, p_model=model, **trials)
model.ray(np.linspace(0, 50, 100), np.full(100, 5.0), np.zeros(100))
x = np.full(100, 38.0)
_hyp.distance_azimuth(x, x, x, x)
d = make_synthetic()
hp.locate(d.catalog, d.inventory, d.model)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
@pytest.mark.parametrize("threads", [1, 3])
def test_parallel_work_runs_on_the_seis_pool(threads):
    # Every rayon entry point (locate, trial_datums, CrustModel.ray,
    # distance_azimuth, and the catalog API) runs on seis's pool
    # (common::detach): the process ends with `threads` seis-<i> threads
    # and no new unnamed ones (rayon's global pool would leave them).
    here = os.path.dirname(os.path.abspath(__file__))
    assert_runs_on_seis_pool(POOL_CODE.format(here=here), threads=threads)
