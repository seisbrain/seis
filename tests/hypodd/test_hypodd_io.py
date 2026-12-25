"""Reading and writing the HypoDD files (:mod:`seis.locate.hypodd.io`)."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import (
    OTC,
    exact_dataset,
    file_arrays,
    relocate_in_file_frame,
    sets,
    table,
    write_hypodd_files,
)
from obspy import UTCDateTime
from obspy.core.event import Magnitude
from seis._seis import hypodd as _hypodd
from shared import assert_same_model

import seis.io as sio
import seis.locate.hypodd as hypodd
from seis import LayeredModel
from seis.core import to_catalog, to_tables
from seis.core._relative import travel_time_differences
from seis.locate.hypodd import io
from seis.warnings import (
    DataSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
)

#: A model for a hypoDD.inp whose model does not matter.
HALF_SPACE = LayeredModel(depth_min=0.0, vp=5000.0, vs=3000.0)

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
    # (the file's km in m: within a rounding of the product)
    np.testing.assert_allclose(events["depth_error"], [50.0, 0.0, 200.0], rtol=1e-15)
    # The pick at XYZ, which station.dat does not list, is dropped and named.
    with pytest.warns(
        MissingStationWarning,
        match=r"^1 pick\(s\) at 1 station\(s\) without coordinates left out: XYZ$",
    ):
        phase_events, picks = io.read_phase(formats / "phase.dat", stations=stations)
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
    ct = io.read_dt_ct(formats / "dt.ct", events=events, stations=stations)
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
    cc = io.read_dt_cc(formats / "dt.cc", events=events, stations=stations)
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
        "max_separation": 10000.0,
        "max_neighbors": 10,
        "min_obs": 8,
        "max_obs": 50,
        "settings": {"minwght": 0.0, "maxdist": 500000.0, "minlnk": 8},
    }


def test_published_formats_round_trip(formats, tmp_path):
    """Each writer's file reads back to the table it was given."""
    stations = io.read_stations(formats / "station.dat")
    events = io.read_events(formats / "event.dat")
    out = tmp_path / "out"
    out.mkdir()
    io.write_stations(stations, out / "station.dat")
    _frames_equal(io.read_stations(out / "station.dat"), stations)
    io.write_events(events, out / "event.dat")
    _frames_equal(io.read_events(out / "event.dat"), events)
    phase_events, picks = io.read_phase(formats / "phase.dat", stations=stations)
    io.write_phase(phase_events, picks, out / "phase.dat")
    again_events, again_picks = io.read_phase(out / "phase.dat", stations=stations)
    _frames_equal(again_events, phase_events)
    _frames_equal(again_picks, picks)
    for name, read, write in (
        ("dt.ct", io.read_dt_ct, io.write_dt_ct),
        ("dt.cc", io.read_dt_cc, io.write_dt_cc),
    ):
        dt = read(formats / name, events=events, stations=stations)
        write(dt, out / name)
        _frames_equal(read(out / name, events=events, stations=stations), dt)


def test_writer_and_reader_errors(tmp_path):
    bad = tmp_path / "bad"
    bad.write_text("AAA 1.0\n")
    with pytest.raises(ValueError, match="station"):
        io.read_stations(bad)
    with pytest.raises(ValueError, match="stations: there is no column latitude, "):
        io.write_stations(pd.DataFrame({"code": ["A"]}), tmp_path / "s")
    with pytest.raises(ValueError, match="stations: there is no column network, st"):
        io.write_stations(
            pd.DataFrame({"latitude": [1.0], "longitude": [1.0], "elevation": [0.0]}),
            tmp_path / "s",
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
        io.write_phase(events, picks, tmp_path / "p")
    with pytest.raises(ValueError, match="'P' or 'S'"):
        io.write_phase(events, picks.assign(event_id=1, phase="X"), tmp_path / "p")
    with pytest.raises(ValueError, match="at least two characters"):
        io.write_ph2dt_inp("s", "phase.dat", tmp_path / "p")
    with pytest.raises(ValueError, match="unknown file key"):
        io.write_hypodd_inp({"nope": "x.dat"}, HALF_SPACE, tmp_path / "h", data="ct")
    with pytest.raises(ValueError, match="data: must be"):
        io.write_hypodd_inp({}, HALF_SPACE, tmp_path / "h", data="xx")
    with pytest.raises(ValueError, match="must be a str"):
        io.write_hypodd_inp({"events": 3}, HALF_SPACE, tmp_path / "h", data="ct")
    io.write_hypodd_inp(
        {"events": "event.dat"},
        HALF_SPACE,
        tmp_path / "h",
        data="ct",
        event_ids=[3, 4],
        schedule=sets([1] + [1.0] * 9),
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
    io.write_dt_cc(dt, tmp_path / "cc")
    assert (tmp_path / "cc").read_text().startswith("#")


#: hypoDD.inp parameters of the read_inputs tests: SVD, and links of 4
#: observations, as the small synthetic catalog needs.
INP = dict(solver="svd", min_obs=4)


def test_impossible_dates_are_errors():
    # The hypoDD binary rolls 1985-02-31 over to 1985-03-03 (PORTING.md).
    line = "19850231 2195871 37.8832 -122.2415 9.8 1.4 0.15 0.51 0.02 38542\n"
    with pytest.raises(
        ValueError, match=r"invalid date 1985-02-31: day 31 is outside 1\.\.=28"
    ):
        io.read_events(text=line)
    assert len(io.read_events(text=line.replace("19850231", "20000229"))) == 1
    phase = "# 1985 2 31 2 19 58.71 37.8832 -122.2415 9.8 1.4 0.15 0.51 0.02 38542\n"
    stations = io.read_stations(text="AAA 37.0 -122.0\n")
    with pytest.raises(ValueError, match="invalid date"):
        io.read_phase(text=phase, stations=stations)


def test_impossible_dates_in_hypodd_loc_name_the_file(tmp_path):
    # The original writes event.dat's impossible dates into hypoDD.loc
    # unchanged (PORTING.md); reading it fails, naming the file, the line
    # and the date.
    loc = (
        "    38542  37.883202 -122.241501     9.800      215.8      568.4      491.9"
        "    150.0    150.0    510.0 2024  4 31  2 19 58.71  1.4   1\n"
    )
    path = tmp_path / "hypoDD.loc"
    path.write_text(loc.replace("2024  4 31", "2024  4 30") + loc)
    message = (
        f"{path}: hypoDD.loc, line 2: invalid date 2024-04-31: "
        "day 31 is outside 1..=30 for 2024-04"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        io.read_reloc(path)
    # Text has no file name to give.
    with pytest.raises(ValueError, match=r"^hypoDD\.loc, line 1: invalid date"):
        io.read_reloc(text=loc)


def test_read_inputs_relocates_as_the_files(tmp_path):
    """relocate on read_inputs gives what the binding gives on the file
    contents: the names, units, origin time corrections and hypoDD.inp
    parameters all carry over. File names are read from the directory of
    hypoDD.inp, not the working directory."""
    write_hypodd_files(tmp_path, **INP)
    with pytest.warns(DataSkippedWarning, match=r"OTC -999\) left out"):
        inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    out = table(hypodd.relocate(**inputs).catalog)
    expected = _hypodd.relocate(**file_arrays(tmp_path))["events"]
    assert out["relocated"].all() and (expected["status"] == 0).all()
    assert list(out["event_id"].astype(int)) == list(range(1, len(out) + 1))
    for column in ("latitude", "longitude"):
        np.testing.assert_allclose(out[column], expected[column], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["depth"], expected["depth"], atol=1e-6)
    for column in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"):
        np.testing.assert_array_equal(out[column], expected[column])
    assert out["n_cc_p"].sum() > 0 and out["n_ct_p"].sum() > 0


def test_read_inputs_without_elevations(tmp_path):
    """A station.dat without elevations puts its stations at sea level."""
    write_hypodd_files(tmp_path, data="ct", **INP)
    path = tmp_path / "station.dat"
    lines = [" ".join(line.split()[:3]) for line in path.read_text().splitlines()]
    path.write_text("\n".join(lines) + "\n")
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    assert (inputs["stations"]["elevation"] == 0.0).all()
    assert table(hypodd.relocate(**inputs).catalog)["relocated"].all()


def test_read_inputs_numbers_equal_clusters_as_the_files(tmp_path):
    """Two clusters of one size in an event.dat that is not in the order of
    its ids: relocate numbers them as the binding does with the files' ids, so
    the CID of hypoDD.inp is that of the same events either way. (relocate
    numbers events by row, so read_inputs sorts them.)"""
    write_hypodd_files(tmp_path, data="ct", **INP)
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    dt = io.read_dt_ct(tmp_path / "dt.ct", events=events, stations=stations)
    half = len(events) // 2
    number = pd.Series(
        [100 + i if i < half else i - half + 1 for i in range(2 * half)],
        index=events["id"][: 2 * half],
    )
    first = dt["id_1"].map(number) >= 100
    dt = dt[first == (dt["id_2"].map(number) >= 100)]
    dt = dt.assign(id_1=dt["id_1"].map(number), id_2=dt["id_2"].map(number))
    events = events[: 2 * half].assign(id=number.to_numpy())
    io.write_events(events, tmp_path / "event.dat")
    io.write_dt_ct(dt, tmp_path / "dt.ct")
    arrays = file_arrays(tmp_path)
    result = _hypodd.relocate(**{**arrays, "cross_dt": None})
    expected = pd.Series(result["events"]["cluster"], index=events["id"])
    assert (expected == np.repeat([1, 2], half)).all()
    out = table(hypodd.relocate(**io.read_inputs(tmp_path / "hypoDD.inp")).catalog)
    cluster = out.set_index(out["event_id"].astype(int))["cluster"]
    assert (cluster.sort_index() == expected.sort_index()).all()


def test_read_inputs_by_data_selection(tmp_path):
    """IDAT selects the tables; a cross-correlation time is DT - OTC, and
    those of unknown OTC are dropped (with a warning) whatever the data."""
    write_hypodd_files(tmp_path, data="ct", **INP)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ct = io.read_inputs(tmp_path / "hypoDD.inp")
    assert ct["solver"] == "svd"
    assert set(ct["stations"]["network"]) == {""}
    catalog_dt = ct["differential_times"]
    assert set(catalog_dt["kind"]) == {"ct"} and catalog_dt["cc"].isna().all()
    np.testing.assert_allclose(
        catalog_dt["dt"],
        catalog_dt["travel_time_1"] - catalog_dt["travel_time_2"],
    )
    write_hypodd_files(tmp_path, data="cc", **INP)
    with pytest.warns(DataSkippedWarning, match="time\\(s\\) of"):
        cc = io.read_inputs(tmp_path / "hypoDD.inp")
    assert set(cc["differential_times"]["kind"]) == {"cc"}
    assert "travel_time_1" not in cc["differential_times"]
    events, stations = (
        io.read_events(tmp_path / "event.dat"),
        io.read_stations(tmp_path / "station.dat"),
    )
    raw = io.read_dt_cc(tmp_path / "dt.cc", events=events, stations=stations)
    known = raw["origin_time_correction"].notna().to_numpy()
    assert 0 < known.sum() < len(raw) and np.isnan(OTC).any()
    # dt as measured and the OTC beside it, as in every differential-time
    # table; consumers subtract it once (before: dt held DT - OTC and the
    # OTC was dropped).
    got = cc["differential_times"]
    np.testing.assert_array_equal(got["dt"], raw["dt"][known])
    np.testing.assert_array_equal(
        got["origin_time_correction"], raw["origin_time_correction"][known]
    )
    np.testing.assert_allclose(
        travel_time_differences(got),
        (raw["dt"] - raw["origin_time_correction"])[known],
    )
    assert (got["origin_time_correction"] != 0).any()
    # The table of the shared schema, ids as text with the catalog's, so it
    # round trips through CSV and Parquet unchanged.
    assert got["event_id_1"].dtype == cc["catalog"].events["event_id"].dtype
    assert set(got["event_id_1"]) <= set(cc["catalog"].events["event_id"])
    for name in ("dt.csv", "dt.parquet"):
        sio.write_differential_times(got, tmp_path / name)
        pd.testing.assert_frame_equal(sio.read_differential_times(tmp_path / name), got)
    # The same as the binding on the files, unknown OTCs included.
    out = table(hypodd.relocate(**cc).catalog)
    arrays = file_arrays(tmp_path)
    del arrays["catalog_dt"]
    expected = _hypodd.relocate(**arrays)["events"]
    assert out["relocated"].all()
    np.testing.assert_allclose(out["latitude"], expected["latitude"], atol=1e-9)
    np.testing.assert_array_equal(out["n_cc_p"], expected["n_cc_p"])


def test_read_inputs_errors(tmp_path):
    """An event selection, which relocate does not take, and a data file
    hypoDD.inp does not name are ValueErrors."""
    write_hypodd_files(tmp_path, data="ct", event_ids=[1, 2], **INP)
    with pytest.raises(ValueError, match=r"2 event\(s\) \(ID lines\).*event_id_1"):
        io.read_inputs(tmp_path / "hypoDD.inp")
    io.write_hypodd_inp(
        {"events": "event.dat", "stations": "station.dat"},
        HALF_SPACE,
        tmp_path / "hypoDD.inp",
        data="cc",
    )
    with pytest.raises(ValueError, match="names no dt_cc file"):
        io.read_inputs(tmp_path / "hypoDD.inp")


def test_a_cluster_selection_reads_all(tmp_path):
    """CID says which cluster to relocate; the inputs hold every one."""
    write_hypodd_files(tmp_path, data="ct", **INP)
    every = io.read_inputs(tmp_path / "hypoDD.inp")
    write_hypodd_files(tmp_path, data="ct", cluster=7, **INP)
    assert io.read_hypodd_inp(tmp_path / "hypoDD.inp")["cluster"] == 7
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    pd.testing.assert_frame_equal(inputs["catalog"].origins, every["catalog"].origins)
    pd.testing.assert_frame_equal(
        inputs["differential_times"], every["differential_times"]
    )


def test_the_alternative_to_an_event_selection(tmp_path):
    """What the error of ID lines says, only those events and their differential
    times, relocates them as the binding does with the selection of the file."""
    write_hypodd_files(tmp_path, data="ct", **INP)
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    ids = inputs["catalog"].events["event_id"][::2].tolist()
    dt = inputs["differential_times"]
    pairs = dt["event_id_1"].isin(ids) & dt["event_id_2"].isin(ids)
    inputs |= dict(catalog=inputs["catalog"].select(ids), differential_times=dt[pairs])
    out = table(hypodd.relocate(**inputs).catalog)
    assert out["relocated"].all() and out["event_id"].tolist() == ids
    # The file's selection: the rows of the other events are not given either.
    arrays = file_arrays(tmp_path)
    keep = np.isin(arrays["events"]["id"], np.array(ids, np.int64))
    ct = arrays["catalog_dt"]
    rows = keep[ct["event_1"]] & keep[ct["event_2"]]
    row = np.cumsum(keep) - 1
    arrays["events"] = {k: v[keep] for k, v in arrays["events"].items()}
    ct = {k: v[rows] for k, v in ct.items()}
    arrays["catalog_dt"] = ct | {k: row[ct[k]] for k in ("event_1", "event_2")}
    del arrays["cross_dt"]
    expected = _hypodd.relocate(**arrays)["events"]
    for name in ("latitude", "longitude"):
        np.testing.assert_array_equal(out[name], expected[name])


def test_no_time_of_the_selected_phase(tmp_path):
    """IPHA leaves no row: nothing is relocated, and a warning says why."""
    write_hypodd_files(tmp_path, data="ct", phases="P", **INP)
    path = tmp_path / "dt.ct"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(x for x in lines if not x.rstrip().endswith("P")))
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    with pytest.warns(LocationFailedWarning, match="the table has no rows"):
        out = hypodd.relocate(**inputs).catalog
    pd.testing.assert_frame_equal(out.origins, inputs["catalog"].origins)


def exported(directory, catalog, stations, model, dt, **options) -> dict:
    """The arguments of relocate written as HypoDD's files and read again."""
    io.write_events(catalog, directory / "event.dat")
    io.write_stations(stations, directory / "station.dat")
    files = {"events": "event.dat", "stations": "station.dat"}
    for kind, write in (("ct", io.write_dt_ct), ("cc", io.write_dt_cc)):
        if (dt["kind"] == kind).any():
            write(dt, directory / f"dt.{kind}")
            files[f"dt_{kind}"] = f"dt.{kind}"
    data = {3: "ct", 4: "both"}[len(files)]
    io.write_hypodd_inp(files, model, directory / "hypoDD.inp", data=data, **options)
    return io.read_inputs(directory / "hypoDD.inp")


def test_the_writers_take_what_relocate_takes(tmp_path):
    """A catalog of numbered events, an inventory, differential times of both
    kinds with an origin time correction, a schedule and settings."""
    ds = exact_dataset()
    given = to_catalog(ds.catalog)
    for k, event in enumerate(given):
        event.magnitudes = [Magnitude(mag=1.0 + 0.1 * k)]
    catalog, numbers = sio.number_events(to_tables(given))
    ct = hypodd.ph2dt_differential_times(catalog, ds.inventory, min_obs=4)
    ct["origin_time_correction"] = np.where(np.arange(len(ct)) % 2, 0.25, np.nan)
    cc = ct.assign(kind="cc", weight=0.5, origin_time_correction=0.5)
    options = dict(
        max_station_distance=2e5,
        min_obs=4,
        schedule=hypodd.SCHEDULE.iloc[:1].assign(weight_cc_p=1.0),
        solver="lsqr",
        start_from="centroid",
        settings={"maxgap": 300.0},
    )
    dt = pd.concat([ct, cc])
    inputs = exported(tmp_path, catalog, ds.inventory, ds.model, dt, **options)
    pd.testing.assert_frame_equal(inputs["schedule"], options.pop("schedule"))
    given = options.pop("settings")
    assert given.items() <= inputs["settings"].items()
    assert options == {k: inputs[k] for k in options}
    assert inputs["catalog"].events["event_id"].tolist() == list(
        map(str, numbers.values())
    )
    origins = inputs["catalog"].origins
    for name, atol in (("latitude", 5.1e-5), ("longitude", 5.1e-5), ("depth", 0.51)):
        np.testing.assert_allclose(origins[name], catalog.origins[name], atol=atol)
    magnitudes = io.read_events(tmp_path / "event.dat")["magnitude"]
    np.testing.assert_allclose(magnitudes, catalog.magnitudes["magnitude"], atol=0.051)
    assert set(inputs["stations"]["station"]) == set(ct["station"])
    back = inputs["differential_times"]
    assert len(back) == len(dt)
    np.testing.assert_allclose(
        travel_time_differences(back)[: len(ct)],
        travel_time_differences(ct),
        atol=1.01e-3,
    )
    np.testing.assert_allclose(
        travel_time_differences(back)[len(ct) :], travel_time_differences(cc), atol=1e-6
    )
    # What the files cannot hold.
    with pytest.raises(ValueError, match="number_events"):
        io.write_events(ds.catalog, tmp_path / "event.dat")
    with pytest.raises(ValueError, match="no row is of the kind 'cc'"):
        io.write_dt_cc(ct, tmp_path / "dt.cc")
    two = ct.assign(network=np.where(np.arange(len(ct)) % 2, "XX", "YY"))
    stations = two[["network", "station"]].assign(
        latitude=40.0, longitude=-120.0, elevation=0.0
    )
    # (also where the two networks are of different kinds of data)
    kinds = pd.concat([ct.assign(network="XX"), cc.assign(network="YY")])
    for write, twice in (
        (io.write_dt_ct, two),
        (io.write_dt_ct, kinds),
        (io.write_dt_cc, kinds),
        (io.write_stations, stations),
    ):
        with pytest.raises(ValueError, match="in several networks"):
            write(twice, tmp_path / "x")


def test_ph2dt_inp_says_what_the_function_does(tmp_path):
    """MINLNK is MINOBS, unless it is given."""
    path = tmp_path / "ph2dt.inp"
    for given, written in ((None, 6), ({"minlnk": 1}, 1), ({"minlnk": 9}, 9)):
        io.write_ph2dt_inp("s.dat", "p.dat", path, min_obs=6, settings=given)
        inp = io.read_ph2dt_inp(path)
        assert inp["settings"]["minlnk"] == written
        text = path.read_text()
        io.write_ph2dt_inp(path=path, **inp)
        assert path.read_text() == text


def test_the_numbers_given_are_written(tmp_path):
    """Not the event ids, also where these are numbers."""
    ds = exact_dataset()
    catalog, _ = sio.number_events(to_tables(ds.catalog))
    ct = hypodd.ph2dt_differential_times(catalog, ds.inventory, min_obs=4)
    given = ct.assign(
        id_1=ct["event_id_1"].astype(int) + 100, id_2=ct["event_id_2"].astype(int) + 100
    )
    events = pd.DataFrame({"id": np.unique(given[["id_1", "id_2"]])})
    stations = pd.DataFrame({"code": ct["station"].unique(), "network": "XX"})
    path = tmp_path / "dt"
    for kind, write, read in (
        ("ct", io.write_dt_ct, io.read_dt_ct),
        ("cc", io.write_dt_cc, io.read_dt_cc),
    ):
        write(given.assign(kind=kind), path)
        back = read(path, events=events, stations=stations)
        assert len(back) == len(ct)
        for name in ("id_1", "id_2"):
            np.testing.assert_array_equal(back[name], given[name])
    # (nor does a network keep a table of codes from being written as it is)
    stations = stations.assign(latitude=1.0, longitude=2.0, elevation=3.0)
    io.write_stations(stations, path)
    assert io.read_stations(path)["code"].tolist() == stations["code"].tolist()


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(settings={"maxds": -1.0}), "maxds: must be above 0"),
        (dict(max_station_distance=0.0), "max_station_distance: must be above 0"),
        (dict(schedule=hypodd.SCHEDULE.assign(max_residual_ct=0.0)), "set 1: max_res"),
    ],
)
def test_the_writers_check_the_limits(tmp_path, kw, match):
    model = exact_dataset().model
    with pytest.raises(ValueError, match=match):
        io.write_hypodd_inp({}, model, tmp_path / "x", data="ct", **kw)
    with pytest.raises(ValueError, match="max_obs: must be at least 1"):
        io.write_ph2dt_inp("s.dat", "p.dat", tmp_path / "x", max_obs=0)


def test_both_kinds_selected_one_without_rows(tmp_path):
    """IDAT selects both kinds, and every dt.cc time has an unknown OTC: the
    table holds catalog rows only, and min_obs is the sum of OBSCC and OBSCT
    all the same, so that it relocates as the binding with both."""
    write_hypodd_files(tmp_path, min_obs=7, solver="svd")
    path = tmp_path / "hypoDD.inp"
    assert "\n0 7 -9" in path.read_text()
    path.write_text(path.read_text().replace("\n0 7 -9", "\n3 4 -9"))
    cc = tmp_path / "dt.cc"
    cc.write_text(re.sub(r"(?m)^(#\s+\S+\s+\S+)\s+\S+", r"\1 -999", cc.read_text()))
    with pytest.warns(DataSkippedWarning, match="OTC -999"):
        inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    assert set(inputs["differential_times"]["kind"]) == {"ct"}
    assert inputs["min_obs"] == 7
    out = table(hypodd.relocate(**inputs).catalog)
    expected = _hypodd.relocate(**file_arrays(tmp_path))["events"]
    np.testing.assert_array_equal(out["relocated"], expected["status"] == 0)
    np.testing.assert_allclose(out["latitude"], expected["latitude"], atol=1e-9)


def test_a_phase_selection_is_of_the_times(tmp_path):
    """IPHA 1 (P) leaves the S times out of the table."""
    write_hypodd_files(tmp_path, data="ct", phases="P", **INP)
    dt = io.read_inputs(tmp_path / "hypoDD.inp")["differential_times"]
    assert set(dt["phase"]) == {"P"}
    write_hypodd_files(tmp_path, data="ct", **INP)
    both = io.read_inputs(tmp_path / "hypoDD.inp")["differential_times"]
    assert len(dt) == (both["phase"] == "P").sum() < len(both)


@pytest.mark.parametrize("top_shift", [-1500.0, 1500.0])
def test_read_inputs_keeps_the_frame_of_the_files(tmp_path, top_shift):
    """
    hypoDD reads depths, layer tops and elevations in one frame whose surface
    is depth 0, and does not use its first layer top. relocate on
    read_inputs therefore equals the crate run on the raw file values (the
    frame of the Rust oracle tests) with the layer tops moved by
    ``top_shift`` m, and a different first top changes nothing. With the
    first top taken as the surface (as before), stations at elevation 0
    under a top of -1500 m went onto the top.
    """
    write_hypodd_files(tmp_path, data="ct", top_shift=top_shift, **INP)
    inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    inp = io.read_hypodd_inp(tmp_path / "hypoDD.inp")
    model = inp.pop("velocity_model")
    tops = model.to_frame()["depth_min"]
    assert_same_model(
        inputs["velocity_model"], model.replace(depth_min=[0.0, *tops[1:]])
    )
    out = table(hypodd.relocate(**inputs).catalog)
    raw = relocate_in_file_frame(tmp_path, kinds=("ct",))
    assert out["relocated"].all()
    for column in ("latitude", "longitude"):
        np.testing.assert_allclose(out[column], raw[column], rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["depth"], raw["depth"], atol=1e-6)
    # Another first top: the same inputs.
    files = inp.pop("files")
    model = model.replace(depth_min=[-7000.0, *tops[1:]])
    io.write_hypodd_inp(files, model, tmp_path / "hypoDD.inp", **inp)
    again = io.read_inputs(tmp_path / "hypoDD.inp")
    assert_same_model(again["velocity_model"], inputs["velocity_model"])


def test_read_inputs_rejects_layers_above_the_surface(tmp_path):
    """A second layer top at or above depth 0 has no place in relocate,
    whose model top is hypoDD's surface."""
    write_hypodd_files(tmp_path, data="ct", top_shift=-4000.0, **INP)
    with pytest.raises(ValueError, match=r"layer top other than the first"):
        io.read_inputs(tmp_path / "hypoDD.inp")


def test_write_hypodd_inp_distance_cutoffs(tmp_path):
    """WDCC and WDCT are m in seis and km in hypoDD.inp; an infinite cutoff is
    written as hypoDD's -9 and reads back as infinite."""
    schedule = sets([4, 0, 0, np.inf, np.inf, 1, 0.5, np.inf, 10000.0, 70])
    path = tmp_path / "hypoDD.inp"
    io.write_hypodd_inp({}, HALF_SPACE, path, data="ct", schedule=schedule)
    row = next(line for line in path.read_text().splitlines() if line.startswith("4 "))
    assert row.split()[4] == "-9" and float(row.split()[8]) == 10.0
    pd.testing.assert_frame_equal(io.read_hypodd_inp(path)["schedule"], schedule)
