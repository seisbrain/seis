"""Format names, detection (explicit format, then extension, then first bytes),
the format table, and the ObsPy fallback of seis.io."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import pytest
from io_helpers import (
    differential_times,
    model_1d,
    model_3d,
    needs_zarr,
    stations,
    time_grid,
)
from shared import assert_same_grids

import seis.io as sio
from seis.core import to_tables
from seis.core.stations import channel_table
from seis.exceptions import FormatError
from seis.io import _netcdf, _obspy, _registry
from seis.io._format import KINDS
from seis.io._grid import _header_path
from seis.warnings import DataSkippedWarning

VENDOR = Path(__file__).parents[2] / "vendor"
#: Program files of vendor/: (format, file, kind).
VENDOR_SAMPLES = (
    ("hash.fpfit_phase", "hash/north1.phase", "events"),
    ("hash.scedc_phase", "hash/north2.phase", "events"),
    ("hash.stations", "hash/scsn.stations", "stations"),
    ("hash.stations_5char", "hash/scsn.stations_5char", "stations"),
    *(
        ("hash.velocity", f"hash/vz.{name}", "velocity_model")
        for name in ("socal", "north", "lab1", "sgm1", "vb1")
    ),
)


def _samples(tmp_path, synthetic) -> list:
    """A file of each format with a signature: (format, path, kind)."""
    out = {}
    sio.write_stations(stations(), tmp_path / "s.parquet")
    out["parquet"] = (tmp_path / "s.parquet", "stations")
    sio.write_velocity_model(model_3d(), tmp_path / "m.nc")
    out["netcdf"] = (tmp_path / "m.nc", "velocity_model")
    if _netcdf._installed("zarr"):
        sio.write_velocity_model(model_3d(), tmp_path / "m.zarr")
        out["zarr"] = (tmp_path / "m.zarr", "velocity_model")
    sio.write_grid(time_grid(), tmp_path / "g", file_format="nonlinloc.grid")
    out["nonlinloc.grid"] = (tmp_path / "g", "grid")
    sio.write_stations(stations(), tmp_path / "s.xml")
    out["stationxml"] = (tmp_path / "s.xml", "stations")
    sio.write_events(synthetic.catalog, tmp_path / "c.xml")
    out["quakeml"] = (tmp_path / "c.xml", "events")
    return [(name, path, kind) for name, (path, kind) in out.items()]


def test_formats_are_detected_by_extension_and_by_signature(tmp_path, synthetic):
    """Every sample is its own format and no other's, named or not."""
    signatures = [f for f in _registry.all_formats() if f.sniff is not None]
    for name, path, kind in _samples(tmp_path, synthetic):
        assert sio.detect_format(path) == name
        assert sio.detect_format(path, kind) == name
        if path.is_file() and path.suffix != "":
            # without its extension: the first bytes alone
            data = path.read_bytes()
            assert sio.detect_format(data) == name
            assert sio.detect_format(io.BytesIO(data), kind) == name
        src = sio._api._source(path, None)
        assert [f.name for f in signatures if f.sniff(src)] == [name]


@pytest.mark.parametrize(("name", "file", "kind"), VENDOR_SAMPLES)
def test_files_of_programs_are_read_by_name(name, file, kind):
    read = getattr(sio, f"read_{kind}")
    message = (
        rf"^no format of {kind} recognized in .*{Path(file).name}; give file_format "
        rf"to seis\.io\.read_{kind}\(\), one of \[.*'{name}'"
    )
    with pytest.raises(FormatError, match=message):
        read(VENDOR / file)
    options = {}
    if kind == "velocity_model":
        options = {"vp_vs_ratio": 1.73, "gradient_step": 1000.0}
    got = read(VENDOR / file, name, **options)
    assert len(got.picks if kind == "events" else got) > 0


def test_explicit_format_wins(tmp_path):
    # Parquet content in a file named .csv, read with file_format
    sio.write_stations(stations(), tmp_path / "s.parquet")
    (tmp_path / "s.csv").write_bytes((tmp_path / "s.parquet").read_bytes())
    want = channel_table(stations())
    pd.testing.assert_frame_equal(
        sio.read_stations(tmp_path / "s.csv", "PARQUET"), want
    )
    # the extension wins over the content: a .csv file is read as CSV
    with pytest.raises(ValueError, match=r"not a CSV table|needs columns"):
        sio.read_stations(tmp_path / "s.csv")
    # names are case-insensitive
    sio.write_grid(time_grid(), tmp_path / "g.nc", file_format="NETCDF")
    [g] = sio.read_grid(tmp_path / "g.nc", "NetCDF")
    assert g.attrs["grid_type"] == "TIME"


def test_unknown_and_wrong_formats():
    with pytest.raises(FormatError, match=r"unknown format 'nope'.*csv.*ObsPy"):
        sio.read_stations(text="x", file_format="nope")
    with pytest.raises(FormatError, match="unknown format 'nope'") as e:
        sio.read_differential_times(text="x", file_format="nope")
    assert "ObsPy" not in str(e.value)
    with pytest.raises(FormatError, match="'netcdf' does not read stations"):
        sio.read_stations(text="x", file_format="netcdf")
    with pytest.raises(FormatError, match="'stationxml' does not write differential"):
        sio.write_differential_times(
            differential_times(), "x.xml", file_format="stationxml"
        )
    with pytest.raises(TypeError, match="file_format: must be a str"):
        sio.read_stations(text="x", file_format=3)
    assert isinstance(FormatError("x"), ValueError)


def test_undetected_content(tmp_path):
    with pytest.raises(FormatError, match="no format of differential_times"):
        sio.read_differential_times(b"\x00\x01binary")
    with pytest.raises(FormatError, match="no format recognized"):
        sio.detect_format(b"\x00\x01binary")
    with pytest.raises(FormatError, match="ObsPy did not read it either"):
        sio.read_events(b"\x00\x01binary")
    # (CSV has no first bytes of its own)
    sio.write_stations(stations(), tmp_path / "s.csv")
    data = (tmp_path / "s.csv").read_bytes()
    with pytest.raises(FormatError, match=r"\['csv', .*ObsPy did not read it either"):
        sio.read_stations(data)
    assert len(sio.read_stations(data, "csv")) == len(channel_table(stations()))


#: Three events, the last without an origin, and a pick, whose codes pandas takes
#: for numbers and a missing value.
EVENTS = pd.DataFrame(
    {
        "event_id": ["01", "02", "03"],
        "time": pd.to_datetime(["2020-01-01T00:00:05", "2020-01-01T00:01:05", None]),
        "latitude": [35.0, 35.5, np.nan],
        "longitude": [-117.0, -117.5, np.nan],
        "depth": [8000.0, 9000.0, np.nan],
        "magnitude": [2.5, np.nan, 1.5],
    }
)
PICKS = pd.DataFrame(
    {
        "event_id": ["01"],
        "resource_id": "smi:local/pick/1",
        "network": "NA",
        "station": "001",
        "location": "00",
        "phase_hint": "P",
        "time": pd.to_datetime(["2020-01-01T00:00:07.123456789"]),
        "uncertainty": 0.05,
    }
)


@pytest.mark.parametrize("table", [EVENTS, PICKS], ids=["events", "picks"])
def test_a_file_of_events_or_picks(tmp_path, table):
    """It gives what its table gives."""
    names = ("t.csv.gz", "t.parquet", "text.parquet")
    csv, parquet, texts = (tmp_path / name for name in names)
    table.to_csv(csv, index=False)
    table.to_parquet(parquet)
    # (the second as the io guide reads a table with codes)
    text = pd.read_csv(csv, dtype=str, na_filter=False)
    text.to_parquet(texts)
    for got, rows in (
        *((read(csv), table) for read in (sio.read_events, to_tables)),
        (to_tables(text), table),
        *((to_tables(path), table) for path in (parquet, texts)),
    ):
        want = to_tables(rows)
        assert len(want.origins) == (2 if table is EVENTS else 0)
        for name, frame in want.as_dict().items():
            pd.testing.assert_frame_equal(getattr(got, name), frame)


def test_a_parquet_file_of_origins(tmp_path):
    """With its lists, which come back as arrays."""
    origins = to_tables(EVENTS).origins
    origins.assign(remarks=[["a", "b"]] * 2).to_parquet(tmp_path / "t.parquet")
    with pytest.warns(DataSkippedWarning, match=r"\['remarks'\]"):
        got = to_tables(tmp_path / "t.parquet").origins
    pd.testing.assert_frame_equal(got, origins)


def test_events_whose_ids_are_the_index(tmp_path):
    """They would be lost, as the rows of a table without ids are numbered."""
    table = EVENTS.set_index("event_id")
    table.to_parquet(tmp_path / "t.parquet")
    for given in (table, {"events": table}, tmp_path / "t.parquet"):
        with pytest.raises(ValueError, match=r"events: event_id is the index: call re"):
            to_tables(given)
    table.to_csv(tmp_path / "t.csv")  # (which has its index as a column)
    assert list(to_tables(tmp_path / "t.csv").events["event_id"]) == ["01", "02", "03"]


def test_a_file_of_events_with_a_wrong_column(tmp_path):
    EVENTS.rename(columns={"latitude": "lat"}).to_csv(tmp_path / "t.csv", index=False)
    message = r"t\.csv: events: there is no column latitude; is it `lat`\?$"
    with pytest.raises(ValueError, match=message):
        to_tables(tmp_path / "t.csv")
    # seis writes no CSV files of events, nor does ObsPy by that name
    names = r".* \['quakeml'\] or a format name of ObsPy$"
    with pytest.raises(FormatError, match=f"^format 'csv' does not write ev{names}"):
        sio.write_events(EVENTS, tmp_path / "again.csv", "csv")
    with pytest.raises(FormatError, match=f"^cannot tell the format to write{names}"):
        sio.write_events(EVENTS, tmp_path / "again.csv")


@needs_zarr
def test_a_zarr_store_next_to_a_grid_of_its_name(tmp_path):
    """The path is the store's; that of the grid is one of its files."""
    for file_format in ("zarr", "nonlinloc.grid"):
        sio.write_grid(time_grid(), tmp_path / "g", file_format)
    assert sio.detect_format(tmp_path / "g") == "zarr"
    assert sio.detect_format(tmp_path / "g.hdr") == "nonlinloc.grid"


def test_an_extension_shared_by_formats(tmp_path):
    # .xml is StationXML and QuakeML: the root element decides
    sio.write_stations(stations(), tmp_path / "x.xml")
    assert sio.detect_format(tmp_path / "x.xml") == "stationxml"
    # for events, the extension names QuakeML alone
    assert sio.detect_format(tmp_path / "x.xml", "events") == "quakeml"


def test_options_are_checked(tmp_path):
    sio.write_grid(time_grid(), tmp_path / "g.nc")
    with pytest.raises(
        TypeError, match=r"g\.nc is read as netcdf, which takes no phase"
    ):
        sio.read_grid(tmp_path / "g.nc", phase="S")


def test_writer_formats_from_the_extension(tmp_path):
    with pytest.raises(FormatError, match=r"cannot tell the format.*csv"):
        sio.write_stations(stations(), tmp_path / "s.txt")
    with pytest.raises(FormatError, match="cannot tell the format"):
        sio.write_stations(stations(), tmp_path / "noext")
    with pytest.raises(FormatError, match="cannot tell the format"):
        sio.write_stations(stations(), io.BytesIO())
    sio.write_velocity_model(model_1d(), tmp_path / "m.PQ")
    assert sio.detect_format(tmp_path / "m.PQ") == "parquet"


def test_header_path():
    assert _header_path(Path("a.P.mod.buf")) == Path("a.P.mod.hdr")


def test_formats_table():
    df = sio.formats()
    assert list(df.columns) == [
        "name",
        "reads",
        "writes",
        "extensions",
        "detect",
        "description",
    ]
    assert df["name"].tolist() == [f.name for f in _registry.all_formats()]
    assert set(sio.formats("events")["name"]) == {
        "csv",
        "parquet",
        "quakeml",
        "nonlinloc.obs",
        "hash.fpfit_phase",
        "hash.scedc_phase",
    }
    assert set(sio.formats("grid")["name"]) == {"netcdf", "zarr", "nonlinloc.grid"}
    assert df.loc[df["detect"], "name"].tolist() == [
        "parquet",
        "netcdf",
        "zarr",
        "nonlinloc.grid",
        "stationxml",
        "quakeml",
    ]
    assert set(KINDS) == {k for kinds in df["reads"] for k in kinds}
    with pytest.raises(ValueError, match="kind: must be one of"):
        sio.formats("catalog")
    with pytest.raises(ValueError, match="kind: must be one of"):
        sio.detect_format(b"x", "catalog")
    _registry.check_kind("grid", allow_none=False)
    with pytest.raises(ValueError, match="kind: must be one of"):
        _registry.check_kind(None, allow_none=False)


# ------------------------------------------------------------------ ObsPy


def test_obspy_event_formats_by_name_and_by_content(tmp_path, synthetic):
    cat = synthetic.catalog
    sio.write_events(cat, tmp_path / "c.zmap", file_format="zmap")
    got = sio.read_events(tmp_path / "c.zmap", file_format="ZMAP")
    assert len(got.events) == len(cat) and len(got.picks) == 0
    # detected by ObsPy when no seis format recognizes the content
    detected = sio.read_events((tmp_path / "c.zmap").read_bytes())
    assert len(detected.events) == len(cat)
    with pytest.raises(ValueError, match="not readable as QuakeML"):
        sio.read_events(text="<quakeml><broken", file_format="quakeml")
    with pytest.raises(ValueError, match="cannot write the events as SHAPEFILE"):
        sio.write_events(cat, tmp_path / "c.shp", file_format="shapefile")
    with pytest.raises(TypeError):
        sio.write_events(["not a catalog"], tmp_path / "c.xml")
    # writers that take only a file name (NORDIC), or write several files
    sio.write_events(cat, tmp_path / "c.nordic", file_format="nordic")
    nordic = sio.read_events(tmp_path / "c.nordic", file_format="nordic")
    assert len(nordic.events) == len(cat)

    class TwoFiles:
        def write(self, target, format):
            if not isinstance(target, str):
                raise TypeError("expected str, not a file object")
            for name in (target, target + ".idx"):
                with open(name, "w") as f:
                    f.write("x")

    with pytest.raises(ValueError, match="writes 2 files, not one"):
        _obspy.obspy_bytes(TwoFiles(), "TWO", "events")


def test_obspy_inventory_formats(tmp_path, synthetic):
    inv = synthetic.inventory.copy()
    for channel in (c for n in inv for s in n for c in s):
        channel.start_date = obspy.UTCDateTime(2020, 1, 1)  # (ObsPy's reader needs it)
    sio.write_stations(inv, tmp_path / "s.txt", file_format="stationtxt")
    want = sio.read_stations(tmp_path / "s.txt", file_format="STATIONTXT")
    assert len(want) == len(channel_table(inv))
    # detected by ObsPy
    pd.testing.assert_frame_equal(
        sio.read_stations((tmp_path / "s.txt").read_bytes()), want
    )
    with pytest.raises(ValueError, match="cannot write the stations as SHAPEFILE"):
        sio.write_stations(inv, tmp_path / "s.shp", file_format="shapefile")
    with pytest.raises(ValueError, match="not readable as SCML"):
        sio.read_stations(b"<seiscomp><broken", file_format="scml")


def test_errors_without_obspy(monkeypatch, tmp_path):
    """(`tests/core/test_without_obspy.py` runs these with ObsPy blocked.)"""
    monkeypatch.setattr(_registry._obspy, "installed", lambda: False)
    more = r"ObsPy, which is not installed, .* more: pip install 'seis\[obspy\]'"
    with pytest.raises(FormatError, match=f"csv.*{more}"):
        sio.read_stations(b"no station file")
    with pytest.raises(FormatError, match=f"unknown format 'zmap'.*{more}"):
        sio.write_events(None, tmp_path / "x", file_format="zmap")


def test_obspy_names_of_other_kinds_are_unknown():
    assert _registry._obspy.fallback("ZMAP", "grid", "read") is None
    with pytest.raises(FormatError, match="unknown format 'zmap'"):
        sio.read_grid(b"x", file_format="zmap")


@needs_zarr
def test_a_model_file_is_a_file_of_grids(tmp_path):
    """The grids of a 3D model file, read as a model or as grids."""
    sio.write_velocity_model(model_3d(), tmp_path / "m.zarr")
    assert_same_grids(sio.read_grid(tmp_path / "m.zarr"), model_3d())
    sio.write_velocity_model(model_3d()[:1], tmp_path / "vp.zarr")
    for read in (sio.read_velocity_model, sio.read_grid):
        assert_same_grids(read(tmp_path / "vp.zarr"), model_3d()[:1])
