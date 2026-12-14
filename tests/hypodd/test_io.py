"""Reading and writing the HypoDD files (:mod:`aseis.hypodd.io`)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import synthetic_arrays

import aseis.hypodd as hypodd
from aseis.hypodd import io


@pytest.fixture
def arrays():
    return synthetic_arrays()


def examples() -> Path | None:
    """The HypoDD example data (data only), if available."""
    candidates = []
    if os.environ.get("ASEIS_HYPODD_EXAMPLES"):
        candidates.append(Path(os.environ["ASEIS_HYPODD_EXAMPLES"]))
    if os.environ.get("ASEIS_BIN_DIR"):
        candidates.append(
            Path(os.environ["ASEIS_BIN_DIR"]).parents[1]
            / "cmake/_deps/hypodd_upstream-src/examples"
        )
    for c in candidates:
        if (c / "example1").is_dir():
            return c
    # The shared rule of tests/conftest.py (not imported: tests/core has a
    # conftest of its own, which shadows it when both directories run).
    if os.environ.get("ASEIS_REQUIRE_REFERENCE", "") not in ("", "0"):
        raise RuntimeError(
            "ASEIS_REQUIRE_REFERENCE is set but the HypoDD examples are missing"
        )
    return None


EXAMPLES = examples()
needs_examples = pytest.mark.skipif(
    EXAMPLES is None, reason="HypoDD example data not found (set ASEIS_HYPODD_EXAMPLES)"
)


@needs_examples
def test_read_the_example_files(tmp_path):
    ex = EXAMPLES / "example1"
    stations = io.read_stations(ex / "station.dat")
    assert len(stations) > 10 and stations["code"].str.len().max() <= 7
    events = io.read_events(ex / "event.dat")
    assert len(events) > 10 and events["id"].is_unique
    phase_events, picks = io.read_phase(ex / "El16.pha", stations)
    assert set(picks["phase"]) <= {"P", "S"} and len(picks) > 100
    assert picks["event_id"].isin(phase_events["id"]).all()
    ct = io.read_dt_ct(ex / "dt.ct", events, stations)
    cc = io.read_dt_cc(ex / "dt.cc", events, stations)
    assert len(ct) > 1000 and len(cc) > 1000
    assert ct["id_1"].isin(events["id"]).all()
    assert not cc["origin_time_correction"].isna().all()
    inp = io.read_hypodd_inp(ex / "hypoDD.inp")
    assert inp["data"] == "both" and inp["solver"] == "svd"
    assert inp["files"]["dt_cc"] == "dt.cc" and inp["iterations"].shape == (5, 10)
    p2 = io.read_ph2dt_inp(ex / "ph2dt.inp")
    assert p2["station_file"] == "station.dat" and p2["max_separation"] > 0
    reloc = io.read_reloc(ex / "hypoDD.reloc")
    loc = io.read_reloc(ex / "hypoDD.loc")
    assert len(reloc) and len(loc) and reloc["cluster"].min() >= 1
    res = io.read_res(ex / "hypoDD.res")
    assert set(res["kind"]) <= {1, 2, 3, 4} and len(res) > 100
    sta = io.read_sta(ex / "hypoDD.sta")
    assert sta["station"].isin(stations["code"]).all()
    # Round trips through the writers.
    for name, read, write, args in (
        ("s.dat", io.read_stations, io.write_stations, (stations,)),
        ("e.dat", io.read_events, io.write_events, (events,)),
    ):
        write(tmp_path / name, *args)
        again = read(tmp_path / name)
        pd.testing.assert_frame_equal(
            again, args[0], check_exact=False, atol=1e-5, rtol=0
        )
    io.write_phase(tmp_path / "p.dat", phase_events, picks)
    e2, p2_ = io.read_phase(tmp_path / "p.dat", stations)
    pd.testing.assert_frame_equal(p2_, picks, check_exact=False, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(e2["id"], phase_events["id"])
    io.write_dt_ct(tmp_path / "dt.ct", ct)
    again = io.read_dt_ct(tmp_path / "dt.ct", events, stations)
    pd.testing.assert_frame_equal(again, ct, check_exact=False, atol=1e-6, rtol=0)
    io.write_dt_cc(tmp_path / "dt.cc", cc)
    again = io.read_dt_cc(tmp_path / "dt.cc", events, stations)
    pd.testing.assert_frame_equal(again, cc, check_exact=False, atol=1e-6, rtol=0)
    io.write_hypodd_inp(
        tmp_path / "h.inp",
        inp.pop("files"),
        inp.pop("model_top"),
        inp.pop("model_vp"),
        inp.pop("model_vs"),
        **inp,
    )
    again = io.read_hypodd_inp(tmp_path / "h.inp")
    np.testing.assert_allclose(
        again["iterations"], io.read_hypodd_inp(ex / "hypoDD.inp")["iterations"]
    )
    io.write_ph2dt_inp(
        tmp_path / "p.inp",
        "station.dat",
        "phase.dat",
        max_separation=p2["max_separation"],
    )
    assert (
        io.read_ph2dt_inp(tmp_path / "p.inp")["max_separation"] == p2["max_separation"]
    )


def test_relocation_outputs_round_trip(tmp_path, arrays):
    inputs, picks, _ = arrays
    p = hypodd.ph2dt(
        inputs.events,
        inputs.stations,
        picks,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    ct = {k: v for k, v in p["dt"].items() if k not in ("pick_1", "pick_2")}
    r = hypodd.relocate_arrays(
        inputs.events,
        inputs.stations,
        _model(),
        catalog_dt=ct,
        min_obs_ct=4,
        solver="svd",
    )
    io.write_reloc(tmp_path / "r", r["events"], inputs.events)
    reloc = io.read_reloc(tmp_path / "r")
    ev = r["events"]
    assert len(reloc) == len(ev["status"])
    np.testing.assert_allclose(reloc["latitude"], ev["latitude"], atol=1e-6)
    np.testing.assert_allclose(reloc["z_error"], ev["z_error"], atol=0.05)
    np.testing.assert_allclose(reloc["time"], ev["time"], atol=5e-4)
    io.write_loc(tmp_path / "l", r["events"], inputs.events)
    assert len(io.read_reloc(tmp_path / "l")) == len(reloc)
    io.write_res(tmp_path / "res", r["residuals"], inputs.events["id"], inputs.codes)
    res = io.read_res(tmp_path / "res")
    assert len(res) == len(r["residuals"]["kind"])
    np.testing.assert_allclose(res["residual"], r["residuals"]["residual"], atol=1e-9)
    io.write_sta(tmp_path / "sta", r["stations"], inputs.codes, inputs.stations)
    sta = io.read_sta(tmp_path / "sta")
    assert list(sta["station"]) == [inputs.codes[k] for k in r["stations"]["station"]]


def _model():
    from aseis.core.velocity import VelocityModel

    return VelocityModel(
        [0.0, 4.0, 15.0, 30.0],
        [5.0, 6.0, 6.6, 8.0],
        np.array([5.0, 6.0, 6.6, 8.0]) / 1.75,
    )


def test_writer_and_reader_errors(tmp_path):
    bad = tmp_path / "bad"
    bad.write_text("AAA 1.0\n")
    with pytest.raises(ValueError, match="station"):
        io.read_stations(bad)
    with pytest.raises(ValueError, match="missing columns"):
        io.write_stations(tmp_path / "s", pd.DataFrame({"code": ["A"]}))
    with pytest.raises(ValueError, match="missing columns"):
        io.write_stations(
            tmp_path / "s",
            pd.DataFrame({"latitude": [1.0], "longitude": [1.0], "elevation": [0.0]}),
        )
    events = pd.DataFrame(
        {
            "id": [1],
            "time": [0.0],
            "latitude": [1.0],
            "longitude": [1.0],
            "depth": [1.0],
        }
    )
    picks = pd.DataFrame(
        {
            "event_id": [2],
            "station": ["A"],
            "time": [1.0],
            "weight": [1.0],
            "phase": ["P"],
        }
    )
    with pytest.raises(ValueError, match="unknown event id 2"):
        io.write_phase(tmp_path / "p", events, picks)
    with pytest.raises(ValueError, match="'P' or 'S'"):
        io.write_phase(tmp_path / "p", events, picks.assign(event_id=1, phase="X"))
    with pytest.raises(ValueError, match="at least two characters"):
        io.write_ph2dt_inp(tmp_path / "p", "s", "phase.dat")
    with pytest.raises(ValueError, match="unknown file key"):
        io.write_hypodd_inp(
            tmp_path / "h", {"nope": "x.dat"}, [0.0], [5.0], [3.0], data="ct"
        )
    with pytest.raises(ValueError, match="data must be"):
        io.write_hypodd_inp(tmp_path / "h", {}, [0.0], [5.0], [3.0], data="xx")
    with pytest.raises(ValueError, match="must be a str"):
        io.write_hypodd_inp(
            tmp_path / "h", {"events": 3}, [0.0], [5.0], [3.0], data="ct"
        )
    io.write_hypodd_inp(
        tmp_path / "h",
        {"events": "event.dat"},
        [0.0],
        [5.0],
        [3.0],
        data="ct",
        event_ids=[3, 4],
        iterations=[[1] + [1.0] * 9],
    )
    inp = io.read_hypodd_inp(tmp_path / "h")
    assert list(inp["event_ids"]) == [3, 4] and inp["files"]["dt_ct"] is None
    dt = pd.DataFrame(
        {
            "id_1": [1],
            "id_2": [2],
            "station": ["A"],
            "dt": [0.1],
            "weight": [1.0],
            "phase": ["S"],
        }
    )
    io.write_dt_cc(tmp_path / "cc", dt)
    assert (tmp_path / "cc").read_text().startswith("#")
