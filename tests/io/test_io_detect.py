"""Format names, detection (explicit format, then extension, then content),
the format table, and the ObsPy fallback of seis.io."""

from __future__ import annotations

import io
from pathlib import Path

import obspy
import pandas as pd
import pytest
import xarray as xr
from io_helpers import (
    differential_times,
    model_1d,
    model_3d,
    needs_zarr,
    stations,
    time_grid,
)

import seis.io as sio
from seis.core.stations import channel_table
from seis.exceptions import FormatError
from seis.io import _obspy, _registry, table
from seis.io import grid as agrid
from seis.io import xarray as axr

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
    ("growclust.vzmodel", "growclust/EXAMPLE/IN/vzmodel.txt", "velocity_model"),
    ("growclust.vzmodel", "growclust/EXAMPLE/TT/vzfine.txt", "velocity_model"),
)


def _samples(tmp_path, synthetic) -> list:
    """A file of each format: (format, path, kind)."""
    out = {}
    for fmt in ("csv", "parquet"):
        sio.write_stations(stations(), tmp_path / f"s.{fmt}")
        out[fmt] = (tmp_path / f"s.{fmt}", "stations")
    sio.write_velocity_model(model_3d(), tmp_path / "m.nc")
    out["netcdf"] = (tmp_path / "m.nc", "velocity_model")
    if axr._installed("zarr"):
        sio.write_velocity_model(model_3d(), tmp_path / "m.zarr")
        out["zarr"] = (tmp_path / "m.zarr", "velocity_model")
    sio.write_grid(time_grid(), tmp_path / "g", format="nonlinloc.grid")
    out["nonlinloc.grid"] = (tmp_path / "g", "grid")
    sio.write_stations(stations(), tmp_path / "s.xml")
    out["stationxml"] = (tmp_path / "s.xml", "stations")
    sio.write_events(synthetic.catalog, tmp_path / "c.xml")
    out["quakeml"] = (tmp_path / "c.xml", "events")
    return [(name, path, kind) for name, (path, kind) in out.items()] + [
        (name, VENDOR / file, kind) for name, file, kind in VENDOR_SAMPLES
    ]


def test_each_format_is_detected_by_extension_and_by_content(tmp_path, synthetic):
    """A confusion matrix: every sample is its own format and no other's,
    named or not."""
    for name, path, kind in _samples(tmp_path, synthetic):
        assert sio.detect_format(path) == name
        assert sio.detect_format(path, kind) == name
        if path.is_file() and path.suffix != "":
            # without its extension: content alone
            data = path.read_bytes()
            assert sio.detect_format(data) == name
            assert sio.detect_format(io.BytesIO(data), kind) == name
        for other in _registry.all_formats():
            if other.name != name and other.sniff is not None:
                src = sio._api._source(path, None)
                assert not other.sniff(src, kind), (name, other.name)


def test_explicit_format_wins(tmp_path):
    # Parquet content in a file named .csv, read with format=
    sio.write_stations(stations(), tmp_path / "s.parquet")
    (tmp_path / "s.csv").write_bytes((tmp_path / "s.parquet").read_bytes())
    want = channel_table(stations())
    pd.testing.assert_frame_equal(
        sio.read_stations(tmp_path / "s.csv", "PARQUET"), want
    )
    # the extension wins over the content: a .csv file is read as CSV
    with pytest.raises(ValueError, match=r"not a CSV table|needs columns"):
        sio.read_stations(tmp_path / "s.csv")
    # names and aliases are case-insensitive
    sio.write_grid(time_grid(), tmp_path / "g.nc", format="NC")
    with sio.read_grid(tmp_path / "g.nc", "NetCDF") as g:
        assert g.attrs["grid_type"] == "TIME"


def test_unknown_and_wrong_formats():
    with pytest.raises(FormatError, match=r"unknown format 'nope'.*csv.*ObsPy"):
        sio.read_stations(text="x", format="nope")
    with pytest.raises(FormatError, match="unknown format 'nope'") as e:
        sio.read_differential_times(text="x", format="nope")
    assert "ObsPy" not in str(e.value)
    with pytest.raises(FormatError, match="'netcdf' does not read stations"):
        sio.read_stations(text="x", format="netcdf")
    with pytest.raises(FormatError, match="'stationxml' does not write differential"):
        sio.write_differential_times(differential_times(), "x.xml", format="stationxml")
    with pytest.raises(TypeError, match="format must be a str"):
        sio.read_stations(text="x", format=3)
    assert isinstance(FormatError("x"), ValueError)


def test_undetected_content(tmp_path):
    with pytest.raises(FormatError, match="no format of differential_times"):
        sio.read_differential_times(b"\x00\x01binary")
    with pytest.raises(FormatError, match="no format recognized"):
        sio.detect_format(b"\x00\x01binary")
    with pytest.raises(FormatError, match="ObsPy did not read it either"):
        sio.read_events(b"\x00\x01binary")
    with pytest.raises(FormatError, match="ObsPy did not read it either"):
        sio.read_stations(text="neither,stations\n1,2\n")
    with pytest.raises(TypeError, match="unexpected keyword argument 'level'"):
        sio.read_stations(b"\x00", level="station")


def test_ambiguous_content(tmp_path):
    """A zarr store next to a grid header of the same name is both."""
    if not axr._installed("zarr"):
        pytest.skip("needs seis[io] (zarr)")
    sio.write_grid(time_grid(), tmp_path / "g", format="zarr")
    sio.write_grid(time_grid(), tmp_path / "g", format="nonlinloc.grid")
    with pytest.raises(
        FormatError, match=r"several formats.*\['zarr', 'nonlinloc.grid'\]"
    ):
        sio.read_grid(tmp_path / "g")
    with sio.read_grid(tmp_path / "g", format="zarr") as g:
        assert g.attrs["grid_type"] == "TIME"


def test_extension_shared_by_formats_falls_back_to_content(tmp_path):
    # .xml is StationXML and QuakeML: the content decides
    sio.write_stations(stations(), tmp_path / "x.xml")
    assert sio.detect_format(tmp_path / "x.xml") == "stationxml"
    # for events, the extension names QuakeML alone
    assert sio.detect_format(tmp_path / "x.xml", "events") == "quakeml"


def test_options_are_checked(tmp_path):
    with pytest.raises(TypeError, match=r"read_stations\(\) got an unexpected keyword"):
        sio.read_stations(text=table._REQUIRED["stations"][0], format="csv", sep=";")
    with pytest.raises(TypeError, match="unexpected keyword argument 'mmap'"):
        sio.read_grid(tmp_path, format="netcdf", mmap=False)
    with pytest.raises(TypeError, match=r"write_grid\(\) got an unexpected"):
        sio.write_grid(time_grid(), tmp_path / "g", format="nonlinloc.grid", x=1)
    with pytest.raises(TypeError, match="unexpected keyword argument 'sep'"):
        sio.read_stations(b"network,station,latitude,longitude,elevation\n", sep=";")


def test_writer_formats_from_the_extension(tmp_path):
    with pytest.raises(FormatError, match=r"cannot tell the format.*csv"):
        sio.write_stations(stations(), tmp_path / "s.txt")
    with pytest.raises(FormatError, match="cannot tell the format"):
        sio.write_stations(stations(), tmp_path / "noext")
    with pytest.raises(FormatError, match="cannot tell the format"):
        sio.write_stations(stations(), io.BytesIO())
    sio.write_velocity_model(model_1d(), tmp_path / "m.PQ")
    assert sio.detect_format(tmp_path / "m.PQ") == "parquet"


def test_large_csv_is_detected_from_its_start(tmp_path):
    rows = "".join(f"XX,S{i},{i % 90}.5,1.0,2.0\n" for i in range(4000))
    data = f"network,station,latitude,longitude,elevation\n{rows}".encode()
    assert len(data) > 64 << 10
    assert sio.detect_format(data, "stations") == "csv"
    assert len(sio.read_stations(data)) == 4000
    assert agrid._header_path(Path("a.P.mod.buf")) == Path("a.P.mod.hdr")


def test_formats_table():
    df = sio.formats()
    assert list(df.columns) == [
        "name",
        "aliases",
        "reads",
        "writes",
        "extensions",
        "detect",
        "module",
        "description",
    ]
    assert df["name"].tolist() == [f.name for f in _registry.all_formats()]
    assert set(sio.formats("events")["name"]) == {
        "quakeml",
        "hash.fpfit_phase",
        "hash.scedc_phase",
    }
    assert set(sio.formats("grid")["name"]) == {"netcdf", "zarr", "nonlinloc.grid"}
    # (hypoDD.inp only with format=: its model section is not a model file;
    # TauP's models by extension: their rows of numbers read as other models)
    assert df.loc[~df["detect"], "name"].tolist() == [
        "hypodd.inp",
        "taup.nd",
        "taup.tvel",
    ]
    assert set(sio.KINDS) == {k for kinds in df["reads"] for k in kinds}
    with pytest.raises(ValueError, match="kind must be one of"):
        sio.formats("catalog")
    with pytest.raises(ValueError, match="kind must be one of"):
        sio.detect_format(b"x", "catalog")
    _registry.check_kind("grid", allow_none=False)
    with pytest.raises(ValueError, match="kind must be one of"):
        _registry.check_kind(None, allow_none=False)


# ------------------------------------------------------------------ ObsPy


def test_obspy_event_formats_by_name_and_by_content(tmp_path, synthetic):
    cat = synthetic.catalog
    sio.write_events(cat, tmp_path / "c.zmap", format="zmap")
    got = sio.read_events(tmp_path / "c.zmap", format="ZMAP")
    assert len(got.events) == len(cat) and len(got.picks) == 0
    # detected by ObsPy when no seis format recognizes the content
    detected = sio.read_events((tmp_path / "c.zmap").read_bytes())
    assert len(detected.events) == len(cat)
    # ObsPy's CSV event format, by name, though seis has a csv format
    with pytest.warns(UserWarning, match="No magnitude"):
        sio.write_events(cat, tmp_path / "c.csv", format="csv")
    assert len(sio.read_events(tmp_path / "c.csv", format="CSV").events) == len(cat)
    with pytest.raises(ValueError, match="not readable as QuakeML"):
        sio.read_events(text="<quakeml><broken", format="quakeml")
    with pytest.raises(ValueError, match="cannot write the events as SHAPEFILE"):
        sio.write_events(cat, tmp_path / "c.shp", format="shapefile", bogus=1)
    with pytest.raises(TypeError):
        sio.write_events("not a catalog", tmp_path / "c.xml")
    # writers that take only a file name (NORDIC), or write several files
    sio.write_events(cat, tmp_path / "c.nordic", format="nordic")
    nordic = sio.read_events(tmp_path / "c.nordic", format="nordic")
    assert len(nordic.events) == len(cat)

    class TwoFiles:
        def write(self, target, format):
            if not isinstance(target, str):
                raise TypeError("expected str, not a file object")
            for name in (target, target + ".idx"):
                with open(name, "w") as f:
                    f.write("x")

    with pytest.raises(ValueError, match="writes 2 files, not one"):
        _obspy.obspy_bytes(TwoFiles(), "TWO", "events", {})
    # ObsPy's own keyword errors stay TypeErrors
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        sio.write_events(cat, tmp_path / "c.txt", format="nordic", bogus=1)


def test_obspy_inventory_formats(tmp_path, synthetic):
    inv = synthetic.inventory.copy()
    for channel in (c for n in inv for s in n for c in s):
        channel.start_date = obspy.UTCDateTime(2020, 1, 1)  # (ObsPy's reader needs it)
    sio.write_stations(inv, tmp_path / "s.txt", format="stationtxt")
    want = sio.read_stations(tmp_path / "s.txt", format="STATIONTXT")
    assert len(want) == len(channel_table(inv))
    # detected by ObsPy
    pd.testing.assert_frame_equal(
        sio.read_stations((tmp_path / "s.txt").read_bytes()), want
    )
    with pytest.raises(ValueError, match="cannot write the stations as SHAPEFILE"):
        sio.write_stations(inv, tmp_path / "s.shp", format="shapefile", bogus=1)
    with pytest.raises(ValueError, match="not readable as SCML"):
        sio.read_stations(b"<seiscomp><broken", format="scml")


def test_errors_without_obspy(monkeypatch, tmp_path):
    """(`tests/core/test_without_obspy.py` runs these with ObsPy blocked.)"""
    monkeypatch.setattr(_registry._obspy, "installed", lambda: False)
    more = r"ObsPy, which is not installed, .* more: pip install 'seis\[obspy\]'"
    with pytest.raises(FormatError, match=f"csv.*{more}"):
        sio.read_stations(b"no station file")
    with pytest.raises(FormatError, match=f"unknown format 'zmap'.*{more}"):
        sio.write_events(None, tmp_path / "x", format="zmap")


def test_obspy_names_of_other_kinds_are_unknown():
    assert _registry._obspy.fallback("ZMAP", None, "read") is None
    assert _registry._obspy.fallback("ZMAP", "grid", "read") is None
    with pytest.raises(FormatError, match="unknown format 'zmap'"):
        sio.read_grid(b"x", format="zmap")


@needs_zarr
def test_kind_types_of_grid_files(tmp_path):
    """One grid reads as a DataArray, several as a Dataset; a velocity model
    always as a Dataset (the file decides, not a keyword)."""
    sio.write_velocity_model(model_3d(), tmp_path / "m.zarr")
    with sio.read_grid(tmp_path / "m.zarr") as g:
        assert isinstance(g, xr.Dataset)
    only_vp = model_3d()[["vp"]]
    sio.write_velocity_model(only_vp, tmp_path / "vp.zarr")
    with sio.read_velocity_model(tmp_path / "vp.zarr") as m:
        assert isinstance(m, xr.Dataset)
    with sio.read_grid(tmp_path / "vp.zarr") as g:
        assert isinstance(g, xr.DataArray) and g.name == "vp"


def test_velocity_points_of_two_programs():
    """A HASH vz file has two numbers a line (depth, vp), a GrowClust
    vzmodel three or more (depth, vp, vs): the count tells them apart."""
    two = b"0.0 4.7\n1.0 4.99\n2.0 5.28\n"
    three = b"0.0 4.7 2.7\n1.0 4.99 2.88\n2.0 5.28 3.05\n"
    assert sio.detect_format(two, "velocity_model") == "hash.velocity"
    assert sio.detect_format(three, "velocity_model") == "growclust.vzmodel"
    with pytest.raises(FormatError, match="no format of velocity_model"):
        sio.detect_format(two[:-1] + b" 2.0\n0 1\n", "velocity_model")
