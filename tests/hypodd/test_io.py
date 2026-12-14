"""Reading and writing the HypoDD files (:mod:`aseis.hypodd.io`)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import (
    OTC,
    file_arrays,
    relocate_in_file_frame,
    synthetic_arrays,
    write_hypodd_files,
)
from obspy import UTCDateTime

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


#: Small input files written from the format descriptions of the user
#: guide (Waldhauser, 2001, OFR 01-113, and its 2012 update), so that the
#: readers and writers are covered without the HypoDD example data.
#: phase.dat, dt.ct and dt.cc each have a line the readers drop (station
#: XYZ and event 9 are not listed).
FORMATS = {
    "station.dat": "ABC 35.50000 -122.33333 320\nDEF 35.60000 -122.20000 0\n",
    "event.dat": (
        "19970613  13443733   49.2424  -123.6192    3.42   1.5   0.03   0.05"
        "   0.10        1\n"
        "19970613  13450000   49.2500  -123.6000    3.50   0.0   0.00   0.00"
        "   0.00        2\n"
        "19970614  01020304   49.2600  -123.5900    4.00   2.0   0.10   0.20"
        "   0.05        3\n"
    ),
    "phase.dat": (
        "# 1997 6 13 13 44 37.33 49.2424 -123.6192 3.42 1.5 0.03 0.05 0.10 1\n"
        "ABC 4.871 1 P\nDEF 7.043 0.5 S\nXYZ 5.0 1 P\n"
        "# 1997 6 13 13 45 0.00 49.25 -123.60 3.50 0 0 0 0 2\n"
        "ABC 4.9 -0.2 P\n"
    ),
    "dt.ct": (
        "#  1  2\nABC 4.871 4.900 1.0 P\nDEF 7.043 7.100 0.5 S\n"
        "#  2  9\nABC 1.0 2.0 1.0 P\n"
    ),
    "dt.cc": (
        "# 1 2 0.0\nABC -0.029 0.9 P\n# 1 3 -999\nDEF -0.057 0.8 S\nXYZ 0.1 0.8 P\n"
    ),
    "ph2dt.inp": (
        "* ph2dt.inp\n*--- I/O FILES:\n* filename of station input:\n"
        "station.dat\n* filename of phase data input:\nphase.dat\n"
        "*--- DATA SELECTION PARAMETERS:\n"
        "* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n"
        "     0      500     10     10     8      8      50\n"
    ),
}


@pytest.fixture
def formats(tmp_path):
    for name, text in FORMATS.items():
        (tmp_path / name).write_text(text)
    return tmp_path


def _frames_equal(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-6, rtol=0)


def test_read_files_of_the_published_formats(formats):
    """The readers on files written from the user guide's descriptions."""
    stations = io.read_stations(formats / "station.dat")
    assert list(stations["code"]) == ["ABC", "DEF"]
    np.testing.assert_array_equal(stations["elevation"], [320.0, 0.0])
    np.testing.assert_allclose(stations["longitude"], [-122.33333, -122.2])
    events = io.read_events(formats / "event.dat")
    assert list(events["id"]) == [1, 2, 3]
    times = [
        UTCDateTime(t).timestamp
        for t in (
            "1997-06-13T13:44:37.33",
            "1997-06-13T13:45:00",
            "1997-06-14T01:02:03.04",
        )
    ]
    np.testing.assert_allclose(events["time"], times, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(events["magnitude"], [1.5, 0.0, 2.0])
    np.testing.assert_array_equal(events["depth_error"], [0.05, 0.0, 0.2])
    phase_events, picks = io.read_phase(formats / "phase.dat", stations)
    _frames_equal(phase_events, events.iloc[:2])
    expected = pd.DataFrame(
        {
            "event_id": [1, 1, 2],
            "station": ["ABC", "DEF", "ABC"],
            "time": [4.871, 7.043, 4.9],
            "weight": [1.0, 0.5, -0.2],
            "phase": ["P", "S", "P"],
        }
    )
    _frames_equal(picks.astype({"station": "str", "phase": "str"}), expected)
    ct = io.read_dt_ct(formats / "dt.ct", events, stations)
    _frames_equal(
        ct.astype({"station": "str", "phase": "str"}),
        pd.DataFrame(
            {
                "id_1": [1, 1],
                "id_2": [2, 2],
                "station": ["ABC", "DEF"],
                "travel_time_1": [4.871, 7.043],
                "travel_time_2": [4.9, 7.1],
                "weight": [1.0, 0.5],
                "phase": ["P", "S"],
            }
        ),
    )
    cc = io.read_dt_cc(formats / "dt.cc", events, stations)
    _frames_equal(
        cc.astype({"station": "str", "phase": "str"}),
        pd.DataFrame(
            {
                "id_1": [1, 1],
                "id_2": [2, 3],
                "station": ["ABC", "DEF"],
                "dt": [-0.029, -0.057],
                "weight": [0.9, 0.8],
                "phase": ["P", "S"],
                "origin_time_correction": [0.0, np.nan],
            }
        ),
    )
    assert io.read_ph2dt_inp(formats / "ph2dt.inp") == {
        "station_file": "station.dat",
        "phase_file": "phase.dat",
        "min_weight": 0.0,
        "max_distance": 500.0,
        "max_separation": 10.0,
        "max_neighbors": 10,
        "min_links": 8,
        "min_observations": 8,
        "max_observations": 50,
    }


def test_published_formats_round_trip(formats, tmp_path):
    """Each writer's file reads back to the table it was given."""
    stations = io.read_stations(formats / "station.dat")
    events = io.read_events(formats / "event.dat")
    out = tmp_path / "out"
    out.mkdir()
    io.write_stations(out / "station.dat", stations)
    _frames_equal(io.read_stations(out / "station.dat"), stations)
    io.write_events(out / "event.dat", events)
    _frames_equal(io.read_events(out / "event.dat"), events)
    phase_events, picks = io.read_phase(formats / "phase.dat", stations)
    io.write_phase(out / "phase.dat", phase_events, picks)
    again_events, again_picks = io.read_phase(out / "phase.dat", stations)
    _frames_equal(again_events, phase_events)
    _frames_equal(again_picks, picks)
    for name, read, write in (
        ("dt.ct", io.read_dt_ct, io.write_dt_ct),
        ("dt.cc", io.read_dt_cc, io.write_dt_cc),
    ):
        dt = read(formats / name, events, stations)
        write(out / name, dt)
        _frames_equal(read(out / name, events, stations), dt)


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


#: hypoDD.inp parameters of the read_inputs tests: SVD, and links of 4
#: observations, as the small synthetic catalog needs.
INP = dict(solver="svd", min_obs_ct=4, min_obs_cc=4)


def test_read_inputs_relocates_as_relocate_arrays(tmp_path):
    """relocate_df on read_inputs gives what relocate_arrays gives on the
    file contents: the names, units, origin time corrections and hypoDD.inp
    parameters all carry over. File names are read from the directory of
    hypoDD.inp, not the working directory."""
    write_hypodd_files(tmp_path, **INP)
    with pytest.warns(hypodd.DataDroppedWarning, match=r"OTC -999\) dropped"):
        inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    out = hypodd.relocate_df(**inputs)
    expected = hypodd.relocate_arrays(**file_arrays(tmp_path))["events"]
    assert out["relocated"].all() and (expected["status"] == 0).all()
    assert list(out["event_id"].astype(int)) == list(range(1, len(out) + 1))
    for column in ("latitude", "longitude"):
        np.testing.assert_allclose(out[column], expected[column], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["depth"], expected["depth"] * 1000, atol=1e-6)
    for column in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"):
        np.testing.assert_array_equal(out[column], expected[column])
    assert out["n_cc_p"].sum() > 0 and out["n_ct_p"].sum() > 0


def test_read_inputs_by_data_selection(tmp_path):
    """IDAT selects the tables; a cross-correlation time is DT - OTC, and
    those of unknown OTC are dropped (with a warning) whatever the data."""
    write_hypodd_files(tmp_path, data="ct", **INP)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ct = io.read_inputs(tmp_path / "hypoDD.inp")
    assert ct["use_catalog"] and "cross_dt" not in ct and ct["solver"] == "svd"
    assert set(ct["stations"]["network"]) == {""}
    catalog_dt = ct["catalog_dt"]
    np.testing.assert_allclose(
        catalog_dt["dt"],
        catalog_dt["travel_time_1"] - catalog_dt["travel_time_2"],
    )
    write_hypodd_files(tmp_path, data="cc", **INP)
    with pytest.warns(hypodd.DataDroppedWarning, match="time\\(s\\) of"):
        cc = io.read_inputs(tmp_path / "hypoDD.inp")
    assert not cc["use_catalog"] and "catalog_dt" not in cc
    events, stations = (
        io.read_events(tmp_path / "event.dat"),
        io.read_stations(tmp_path / "station.dat"),
    )
    raw = io.read_dt_cc(tmp_path / "dt.cc", events, stations)
    known = raw["origin_time_correction"].notna().to_numpy()
    assert 0 < known.sum() < len(raw) and np.isnan(OTC).any()
    np.testing.assert_allclose(
        cc["cross_dt"]["dt"],
        (raw["dt"] - raw["origin_time_correction"])[known],
    )
    # The same as relocate_arrays on the files, unknown OTCs included.
    out = hypodd.relocate_df(**cc)
    arrays = file_arrays(tmp_path)
    del arrays["catalog_dt"]
    expected = hypodd.relocate_arrays(**arrays)["events"]
    assert out["relocated"].all()
    np.testing.assert_allclose(out["latitude"], expected["latitude"], atol=1e-9)
    np.testing.assert_array_equal(out["n_cc_p"], expected["n_cc_p"])


def test_read_inputs_errors(tmp_path):
    """A cluster or event selection, which relocate_df does not take, and a
    data file hypoDD.inp does not name are ValueErrors."""
    write_hypodd_files(tmp_path, data="ct", cluster=1, **INP)
    with pytest.raises(ValueError, match=r"cluster \(CID\) or events \(ID\)"):
        io.read_inputs(tmp_path / "hypoDD.inp")
    write_hypodd_files(tmp_path, data="ct", event_ids=[1, 2], **INP)
    with pytest.raises(ValueError, match="relocate_arrays"):
        io.read_inputs(tmp_path / "hypoDD.inp")
    io.write_hypodd_inp(
        tmp_path / "hypoDD.inp",
        {"events": "event.dat", "stations": "station.dat"},
        [0.0],
        [5.0],
        [3.0],
        data="cc",
    )
    with pytest.raises(ValueError, match="names no dt_cc file"):
        io.read_inputs(tmp_path / "hypoDD.inp")


@pytest.mark.parametrize("top_shift", [-1.5, 1.5])
def test_read_inputs_keeps_the_frame_of_the_files(tmp_path, top_shift):
    """
    hypoDD reads depths, layer tops and elevations in one frame whose surface
    is depth 0, and does not use its first layer top. relocate_df on
    read_inputs therefore equals the crate run on the raw file values (the
    frame of the Rust oracle tests) with the layer tops moved by
    ``top_shift`` km, and a different first top changes nothing. With the
    first top taken as the surface (as before), stations at elevation 0
    under a top of -1.5 km went onto the top.
    """
    write_hypodd_files(tmp_path, data="ct", top_shift=top_shift, **INP)
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    inp = io.read_hypodd_inp(tmp_path / "hypoDD.inp")
    np.testing.assert_array_equal(
        inputs["velocity_model"].depth, [0.0, *inp["model_top"][1:]]
    )
    out = hypodd.relocate_df(**inputs)
    raw = relocate_in_file_frame(tmp_path, kinds=("ct",))
    assert out["relocated"].all()
    for column in ("latitude", "longitude"):
        np.testing.assert_allclose(out[column], raw[column], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["depth"], raw["depth"] * 1000, atol=1e-6)
    # Another first top: the same inputs.
    files = inp.pop("files")
    top, vp, vs = inp.pop("model_top"), inp.pop("model_vp"), inp.pop("model_vs")
    top[0] = -7.0
    io.write_hypodd_inp(tmp_path / "hypoDD.inp", files, top, vp, vs, **inp)
    again = io.read_inputs(tmp_path / "hypoDD.inp")
    np.testing.assert_array_equal(
        again["velocity_model"].depth, inputs["velocity_model"].depth
    )


def test_read_inputs_rejects_layers_above_the_surface(tmp_path):
    """A second layer top at or above depth 0 has no place in relocate_df,
    whose model top is hypoDD's surface."""
    write_hypodd_files(tmp_path, data="ct", top_shift=-4.0, **INP)
    with pytest.raises(ValueError, match=r"layer top other than the first"):
        io.read_inputs(tmp_path / "hypoDD.inp")
