"""Round trips of every seis.io format, at the kind level and through the
format modules."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from io_helpers import (
    differential_times,
    model_1d,
    model_3d,
    needs_hdf5,
    needs_zarr,
    same_bits,
    stations,
    time_grid,
)
from obspy import read_inventory
from shared import assert_same_layers, layers_dataset

import seis
import seis.io as sio
from seis.core import to_obspy
from seis.core._relative import DT_PROVENANCE, check_differential_times
from seis.core.grid import check_grid
from seis.core.stations import channel_table
from seis.core.tables import to_tables
from seis.core.velocity import check_velocity_grid
from seis.io import _source, stationxml, table
from seis.io import grid as agrid
from seis.io import xarray as axr

COMPRESSED = ["", ".gz", ".bz2", ".xz", *([".zst"] if _source._zstd() else [])]


# ----------------------------------------------------------------- tables


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
@pytest.mark.parametrize("compression", COMPRESSED)
def test_stations_round_trip(tmp_path, fmt, compression):
    path = tmp_path / f"stations.{fmt}{compression}"
    sio.write_stations(stations(), path)
    got = sio.read_stations(path)
    pd.testing.assert_frame_equal(got, channel_table(stations()))
    # codes pandas would turn into numbers or NaN stay text
    assert got["network"][0] == "NA" and got["location"][0] == "00"
    assert got["station"][2] == "NaN"


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_differential_times_round_trip(tmp_path, fmt):
    path = tmp_path / f"dt.{fmt}"
    sio.write_differential_times(differential_times(), path)
    got = sio.read_differential_times(path)
    want = check_differential_times(differential_times())
    pd.testing.assert_frame_equal(got, want)
    assert got["event_id_1"].tolist() == ["1", "smi:x/e1", "007"]


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_1d_velocity_model_round_trip(tmp_path, fmt):
    path = tmp_path / f"model.{fmt}"
    model = model_1d().assign(
        density=[2600.0, 2800.0, 3300.0], qs=[100.0, 200.0, np.inf]
    )
    model.attrs["name"] = "crust"
    sio.write_velocity_model(model.assign(rock="granite"), path)
    got = sio.read_velocity_model(path)
    model.attrs["name"] = "seis" if fmt == "csv" else "crust"  # CSV has no names
    assert_same_layers(got, model)


@pytest.mark.parametrize("fmt", ["nc", pytest.param("zarr", marks=needs_zarr)])
def test_old_1d_files_are_read_and_no_new_ones_written(tmp_path, fmt):
    """1D models were Datasets, written as NetCDF or zarr."""
    path = tmp_path / f"model.{fmt}"
    model = model_1d().assign(qs=[100.0, 200.0, np.inf])
    model.attrs["name"] = "crust"
    old = layers_dataset(model).assign_coords(x=2000.0)  # a column of a 3D model
    old.to_netcdf(path, engine="scipy") if fmt == "nc" else old.to_zarr(path)
    assert_same_layers(sio.read_velocity_model(path), model)
    with pytest.raises(ValueError, match="a table, written as csv or parquet"):
        sio.write_velocity_model(model, tmp_path / f"new.{fmt}")
    assert not (tmp_path / f"new.{fmt}").exists()


def test_a_table_of_layers_may_call_the_depth_top():
    text = "top,vp,vs,density\n0,5000,2900,2600\n4000,6000,3500,2700\n"
    got = sio.read_velocity_model(text=text, format="csv")
    assert got["depth"].values.tolist() == [0.0, 4000.0]
    assert got["density"].values.tolist() == [2600.0, 2700.0]
    with pytest.raises(ValueError, match="density must be positive"):
        sio.read_velocity_model(text=text.replace("2700", "0"), format="csv")
    with pytest.raises(ValueError, match="depth or top, not both"):
        sio.read_velocity_model(text=text.replace("density", "depth"), format="csv")


def test_1d_velocity_models_are_written_as_float64(tmp_path):
    model = model_1d().assign(vs=model_1d().vs.astype(np.float32))
    sio.write_velocity_model(model, tmp_path / "m.parquet")
    assert table.read_parquet(tmp_path / "m.parquet")["vs"].dtype == np.float64


def test_bad_1d_velocity_model_file(tmp_path):
    bad = model_1d().rename(columns={"vp": "vs", "vs": "vp"})
    axr.write_netcdf(layers_dataset(bad), tmp_path / "bad.nc")
    with pytest.raises(ValueError, match="not a 1D velocity model: vs must be"):
        sio.read_velocity_model(tmp_path / "bad.nc")
    (tmp_path / "profile.csv").write_text(
        "depth,vp,vs,discontinuity\n0,5000,2900,\n30000,6000,3500,moho\n"
    )
    with pytest.raises(ValueError, match=r"profile\.csv: .* TauP profile"):
        sio.read_velocity_model(tmp_path / "profile.csv")


def test_csv_reads_every_column_as_text():
    df = table.read_csv(text="a,b,c\n00,1.5,\nNA,,x\n")
    assert all(df[c].dtype == "str" for c in df.columns)
    assert df.to_dict("list") == {"a": ["00", "NA"], "b": ["1.5", ""], "c": ["", "x"]}


def test_csv_numbers_read_back_exactly():
    values = [0.1 + 0.2, 1e-300, -1.0 / 3.0, 123456789.123456789]
    out = io.BytesIO()
    table.write_csv(pd.DataFrame({"x": values}), out)
    back = table.read_csv(out.getvalue())
    assert [float(v) for v in back["x"]] == values


def test_parquet_module_keeps_types(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "t": pd.to_datetime([0, 1])})
    table.write_parquet(df, tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(table.read_parquet(tmp_path / "t.parquet"), df)
    buf = io.BytesIO()
    table.write_parquet(df, buf)
    pd.testing.assert_frame_equal(table.read_parquet(buf.getvalue()), df)


def test_table_writers_refuse_non_frames(tmp_path):
    with pytest.raises(TypeError, match="DataFrame"):
        table.write_csv([1], tmp_path / "x.csv")
    with pytest.raises(TypeError, match="DataFrame"):
        table.write_parquet([1], tmp_path / "x.parquet")


def test_table_kind_errors(tmp_path):
    with pytest.raises(ValueError, match="write 3D models as netcdf or zarr"):
        sio.write_velocity_model(model_3d(), tmp_path / "m.csv")
    with pytest.raises(ValueError, match=r"needs columns \['vs'\]"):
        sio.read_velocity_model(text="depth,vp\n0,5\n", format="csv")
    with pytest.raises(ValueError, match="column 'vp'"):
        sio.read_velocity_model(text="depth,vp,vs\n0,fast,3\n", format="csv")
    with pytest.raises(ValueError, match="strictly increasing"):
        sio.read_velocity_model(text="depth,vp,vs\n1,5,3\n0,6,3\n", format="csv")
    with pytest.raises(ValueError, match="not a Parquet table"):
        table.read_parquet(b"PAR1 but not parquet")
    with pytest.raises(ValueError, match="not a CSV table"):
        table.read_csv(text='a,b\n"unterminated')
    with pytest.raises(TypeError, match=r"1D velocity model is a table \(pandas"):
        sio.write_velocity_model(layers_dataset(model_1d()), tmp_path / "m.csv")


# ------------------------------------------------------------------- xarray


def _engines():
    engines = ["scipy"]
    if axr._installed("h5netcdf", "h5py"):
        engines.append("h5netcdf")
    return engines


@pytest.mark.parametrize("engine", _engines())
def test_3d_velocity_model_netcdf_round_trip(tmp_path, engine):
    path = tmp_path / "model.nc"
    sio.write_velocity_model(model_3d(), path, engine=engine)
    with sio.read_velocity_model(path) as got:
        assert isinstance(got, xr.Dataset)
        # lazy until loaded
        assert not isinstance(got["vp"].variable._data, np.ndarray)
        got.load()
        xr.testing.assert_identical(got, model_3d())
        check_velocity_grid(got)


@needs_zarr
def test_3d_velocity_model_zarr_round_trip(tmp_path):
    path = tmp_path / "model.zarr"
    sio.write_velocity_model(model_3d(), path)
    with sio.read_velocity_model(path) as got:
        got.load()
        xr.testing.assert_identical(got, model_3d())
    # an existing store is not replaced (that cannot be done in one step)
    with pytest.raises(FileExistsError, match="remove it"):
        sio.write_velocity_model(model_3d() + 0.5, path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.zarr"]


@pytest.mark.parametrize("fmt", ["nc", "zarr"])
def test_grid_round_trip_keeps_every_bit(tmp_path, fmt):
    if fmt == "zarr" and not axr._installed("zarr"):
        pytest.skip("needs seis[io] (zarr)")
    path = tmp_path / f"t.{fmt}"
    sio.write_grid(time_grid(), path)
    with sio.read_grid(path) as got:
        assert isinstance(got, xr.DataArray)
        got.load()
        xr.testing.assert_identical(got, time_grid())
        assert same_bits(got.values, time_grid().values)
        assert got.attrs["spacing"] == (1000.0, 1000.0, 500.0)
        check_grid(got)
    # an unnamed grid stays unnamed; a Dataset of two grids stays a Dataset
    unnamed = time_grid().rename(None)
    sio.write_grid(unnamed, tmp_path / f"u.{fmt}")
    with sio.read_grid(tmp_path / f"u.{fmt}") as got:
        assert got.name is None
    both = xr.Dataset({"a": time_grid(), "b": time_grid()})
    sio.write_grid(both, tmp_path / f"b.{fmt}")
    with sio.read_grid(tmp_path / f"b.{fmt}") as got:
        assert isinstance(got, xr.Dataset) and set(got.data_vars) == {"a", "b"}


def test_netcdf_module_round_trip(tmp_path):
    ds = model_3d().assign_attrs(dropped=None, count=np.int64(3))
    axr.write_netcdf(ds, tmp_path / "m.nc")
    with axr.read_netcdf(tmp_path / "m.nc") as got:
        assert "dropped" not in got.attrs and got.attrs["count"] == 3
        assert type(got.attrs["count"]) is int
    # from bytes and from compressed files
    data = (tmp_path / "m.nc").read_bytes()
    with axr.read_netcdf(data) as got:
        assert got.attrs["projection"] == model_3d().attrs["projection"]
    (tmp_path / "m.nc.gz").write_bytes(gzip.compress(data))
    with sio.read_velocity_model(tmp_path / "m.nc.gz") as got:
        xr.testing.assert_identical(got.load(), model_3d().assign_attrs(count=3))


@needs_hdf5
def test_netcdf4_from_bytes(tmp_path):
    axr.write_netcdf(model_3d(), tmp_path / "m.nc", engine="h5netcdf")
    data = (tmp_path / "m.nc").read_bytes()
    assert data.startswith(b"\x89HDF")
    with sio.read_velocity_model(data) as got:
        xr.testing.assert_identical(got.load(), model_3d())


def test_xarray_writer_errors(tmp_path):
    with pytest.raises(ValueError, match="uncompressed"):
        axr.write_netcdf(model_3d(), tmp_path / "m.nc.gz")
    with pytest.raises(TypeError, match="DataArray or Dataset"):
        axr.write_netcdf([1.0], tmp_path / "m.nc")
    with pytest.raises(TypeError, match="written to a path"):
        axr.write_netcdf(model_3d(), io.BytesIO())
    with pytest.raises(TypeError, match=r"layered_model\(\)"):
        sio.write_velocity_model(layers_dataset(model_1d()), tmp_path / "m.nc")
    with pytest.raises(ValueError, match="not a readable"):
        axr.read_netcdf(b"CDF\x01garbage")
    assert not list(tmp_path.iterdir())


@needs_zarr
def test_zarr_module_errors(tmp_path):
    with pytest.raises(ValueError, match="a zarr store is a directory"):
        axr.read_zarr(b"zarr bytes")
    with pytest.raises(TypeError, match=r"layered_model\(\)"):
        sio.write_velocity_model(layers_dataset(model_1d()), tmp_path / "m.zarr")
    axr.write_zarr(time_grid(), tmp_path / "g.zarr")
    with axr.read_zarr(tmp_path / "g.zarr") as ds:
        assert list(ds.data_vars) == ["time"]


def test_missing_extras_name_the_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(axr, "_installed", lambda *m: False)
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        axr.read_netcdf(b"\x89HDF\r\n\x1a\n" + bytes(100))
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        axr.read_zarr(tmp_path)
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        axr.write_zarr(time_grid(), tmp_path / "g.zarr")


# -------------------------------------------------------------- NonLinLoc


def test_nonlinloc_grid_round_trip(tmp_path):
    root = tmp_path / "layer.P.mod"
    model = model_3d()["vp"].astype(np.float32)
    sio.write_grid(
        model.assign_attrs(grid_type="VELOCITY_METERS"), root, format="nonlinloc.grid"
    )
    # the root, either file, by name or detected
    for path in (root, root.with_name("layer.P.mod.hdr"), str(root) + ".buf"):
        got = sio.read_grid(path)
        assert same_bits(got.values, model.values)
    got = sio.read_grid(root, format="NLLOC_GRID", mmap=False)
    assert isinstance(got.variable._data, np.ndarray)
    assert sio.detect_format(root, "grid") == "nonlinloc.grid"
    # travel times with angles read as a Dataset; the module functions
    time = time_grid()
    agrid.write_grid(time, tmp_path / "m.P.XX.time")
    assert agrid.read_grid(tmp_path / "m.P.XX.time", phase="S").attrs["phase"] == "S"
    assert agrid.grid_header(time).startswith("2 3 4")


def test_nonlinloc_buffers_are_never_decompressed(tmp_path):
    """A .buf whose first sample's bytes look like gzip (5.01698... as
    float32 is 1f 8b a0 40) reads as samples, and a header with a byte
    order mark is still detected."""
    root = tmp_path / "g.P.mod"
    model = model_3d()["vp"].astype(np.float32)
    model = model.assign_attrs(grid_type="VELOCITY_METERS")
    model[0, 0, 0] = np.float32(5.016982555389404)
    sio.write_grid(model, root, format="nonlinloc.grid")
    buf = root.with_name("g.P.mod.buf")
    assert buf.read_bytes()[:2] == b"\x1f\x8b"
    for path in (buf, root.with_name("g.P.mod.hdr"), root):
        for fmt in (None, "nonlinloc.grid"):
            assert same_bits(sio.read_grid(path, fmt).values, model.values)
    hdr = root.with_name("g.P.mod.hdr")
    hdr.write_bytes(b"\xef\xbb\xbf" + hdr.read_bytes())
    assert sio.detect_format(root) == "nonlinloc.grid"


def test_nonlinloc_grid_needs_a_path():
    with pytest.raises(ValueError, match="needs a path"):
        sio.read_grid(b"bytes", format="nonlinloc.grid")
    with pytest.raises(TypeError, match="written to a path"):
        agrid.write_grid(time_grid(), io.BytesIO())


# ----------------------------------------------------- StationXML, QuakeML


@pytest.mark.parametrize("compression", ["", ".gz"])
def test_stationxml_round_trip(tmp_path, compression):
    path = tmp_path / f"stations.xml{compression}"
    sio.write_stations(stations(), path)
    got = sio.read_stations(path)
    want = channel_table(stations())
    pd.testing.assert_frame_equal(got, want)
    # ObsPy reads what seis writes
    if not compression:
        inv = read_inventory(str(path))
        assert len(inv.get_contents()["channels"]) == 2


def test_stationxml_of_a_station_without_channels(tmp_path):
    df = stations().iloc[[1]]
    stationxml.write_stationxml(df, tmp_path / "s.xml")
    got = sio.read_stations(tmp_path / "s.xml")
    assert got[["network", "station", "channel"]].values.tolist() == [["XX", "B", ""]]


@pytest.mark.parametrize("name", ["s.xml", "s.csv", "s.parquet"])
def test_epochs_round_trip(tmp_path, name):
    """Channel epochs, and the epochs of a station without channels, are
    kept (finding 11)."""
    split = pd.Timestamp("2010-01-01")
    df = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A", "A", "B", "B"],
            "channel": ["HHZ", "HHZ", "", ""],
            "latitude": [1.0, 2.0, 3.0, 4.0],
            "longitude": 0.0,
            "elevation": 0.0,
            "start_date": [pd.NaT, split, pd.Timestamp("2000-01-01"), split],
            "end_date": [split, pd.NaT, split, pd.NaT],
        }
    )
    sio.write_stations(df, tmp_path / name)
    got = sio.read_stations(tmp_path / name)
    want = channel_table(df)
    pd.testing.assert_frame_equal(got, want)


def test_inventories_write_as_they_are(tmp_path, synthetic):
    inv = synthetic.inventory
    sio.write_stations(inv, tmp_path / "inv.xml")
    got = sio.read_stations(tmp_path / "inv.xml")
    pd.testing.assert_frame_equal(got, channel_table(inv))
    read = seis.read_inventory(tmp_path / "inv.xml")
    assert read.to_obspy().networks == inv.networks


def test_stationxml_errors(tmp_path):
    for name, value, rule in (
        ("elevation", np.nan, "must be finite, got NaN"),
        ("depth", np.inf, "must be finite, got inf"),
        ("latitude", 91.0, "must be from -90 to 90, got 91"),
    ):
        bad = stations().assign(**{name: value})
        with pytest.raises(ValueError, match=f"stations: the {name} of .*: {rule}"):
            sio.write_stations(bad, tmp_path / "s.xml")
    bad = stations().assign(station="A\x01")
    with pytest.raises(ValueError, match="cannot be written in XML"):
        sio.write_stations(bad, tmp_path / "s.xml")
    with pytest.raises(ValueError, match="<bytes>: not StationXML: "):
        sio.read_stations(b"<FDSNStationXML><broken", format="stationxml")
    assert not list(tmp_path.iterdir())


def _tables_equal(a, b) -> None:
    """Equal tables, times within the microsecond QuakeML (ObsPy) writes."""
    for name in ("events", "origins", "picks", "arrivals", "magnitudes"):
        left, right = getattr(a, name).copy(), getattr(b, name).copy()
        for col in left.columns:
            if left[col].dtype.kind == "M":
                gap = (left[col] - right[col]).abs().max()
                assert pd.isna(gap) or gap <= pd.Timedelta(1, "us"), (name, col)
                left[col] = right[col]
        pd.testing.assert_frame_equal(left, right)


@pytest.mark.parametrize("compression", ["", ".xz"])
def test_quakeml_round_trip(tmp_path, synthetic, compression):
    path = tmp_path / f"catalog.xml{compression}"
    sio.write_events(synthetic.catalog, path)
    got = sio.read_events(path)
    _tables_equal(got, to_tables(synthetic.catalog))
    # the same from tables
    sio.write_events(got, tmp_path / "again.qml")
    _tables_equal(sio.read_events(tmp_path / "again.qml"), got)


def test_events_without_origins_are_kept(synthetic):
    cat = to_obspy(synthetic.catalog)
    for event in cat:
        event.origins = []
        event.preferred_origin_id = None
    buf = io.BytesIO()
    sio.write_events(cat, buf, format="quakeml")
    got = sio.read_events(buf.getvalue())
    assert len(got.events) == len(cat) and len(got.origins) == 0
    assert len(got.picks) == sum(len(e.picks) for e in cat)


@pytest.mark.parametrize("text", ["a,b\nx,1,2\n", "a,b\n1,2\n3,4,5\n"])
def test_csv_rows_longer_than_the_header_are_errors(text):
    with pytest.raises(ValueError, match="not a CSV table"):
        table.read_csv(text=text)


def test_differential_time_extra_columns_are_kept(tmp_path):
    # The optional and provenance columns of the schema round trip (pick ids
    # of the catalog selectors, lag and n_components of cross-correlation),
    # also with missing values (a catalog table joined to a correlation
    # one); other columns are not written.
    counts = pd.array([1, None, 2], dtype="Int64")
    dt = differential_times().assign(other=1.0, n_components=counts)
    for name in ("dt.csv", "dt.parquet"):
        sio.write_differential_times(dt, tmp_path / name)
        got = sio.read_differential_times(tmp_path / name)
        # The same table, dtypes included, from either format.
        pd.testing.assert_frame_equal(got, check_differential_times(dt))
        assert "other" not in got.columns
        for col in (*DT_PROVENANCE, "origin_time_correction"):
            np.testing.assert_array_equal(got[col], dt[col].astype(got[col].dtype))
        assert got["pick_id_2"].tolist() == ["smi:x/p2", "smi:x/p4", ""]


def test_csv_refuses_carriage_returns_in_fields(tmp_path):
    for bad in (
        pd.DataFrame({"a": ["x\ry"]}),
        pd.DataFrame({"a": ["x\r\ny"]}),
        pd.DataFrame({"a\rb": [1]}),
    ):
        with pytest.raises(ValueError, match="carriage return"):
            table.write_csv(bad, tmp_path / "t.csv")
    assert not list(tmp_path.iterdir())
    # a newline in a quoted field round trips
    ok = pd.DataFrame({"a": ["x\ny", "z"]})
    table.write_csv(ok, tmp_path / "t.csv")
    pd.testing.assert_frame_equal(table.read_csv(tmp_path / "t.csv"), ok)


def test_parquet_with_bad_pandas_metadata_is_a_value_error():
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pa.table({"a": [1, 2]}).replace_schema_metadata({b"pandas": b"{}"})
    buf = io.BytesIO()
    pq.write_table(t, buf)
    with pytest.raises(ValueError, match="not a Parquet table"):
        table.read_parquet(buf.getvalue())


def test_velocity_models_are_checked(tmp_path):
    other = xr.Dataset({"temperature": ("x", np.arange(3.0))})
    other.to_netcdf(tmp_path / "t.nc", engine="scipy")
    with pytest.raises(ValueError, match="not a 3D velocity model: its variables"):
        sio.read_velocity_model(tmp_path / "t.nc")
    no_projection = model_3d()
    no_projection.attrs = {}
    axr.write_netcdf(no_projection, tmp_path / "p.nc")
    with pytest.raises(ValueError, match="no projection"):
        sio.read_velocity_model(tmp_path / "p.nc")
    flat = model_3d().isel(depth=0)
    axr.write_netcdf(flat, tmp_path / "f.nc")
    with pytest.raises(ValueError, match="3D grids"):
        sio.read_velocity_model(tmp_path / "f.nc")
    # the files were closed: they can be replaced (also on Windows)
    for name in ("t.nc", "p.nc", "f.nc"):
        axr.write_netcdf(model_3d(), tmp_path / name)
    with pytest.raises(ValueError, match="needs a 'vp' variable"):
        sio.write_velocity_model(other, tmp_path / "o.nc")
    assert not (tmp_path / "o.nc").exists()


def test_text_tuple_attrs_are_kept_and_failed_reads_close(tmp_path, monkeypatch):
    ds = xr.Dataset({"a": ("x", np.arange(3.0))}, attrs={"source": "S1"})
    ds.to_netcdf(tmp_path / "a.nc", engine="scipy")
    with axr.read_netcdf(tmp_path / "a.nc") as got:
        assert got.attrs["source"] == "S1"
    closed = []

    def failing(ds):
        close = ds._close
        ds.set_close(lambda: (closed.append(True), close and close()))
        raise RuntimeError("bad attrs")

    monkeypatch.setattr(axr, "_normalized", failing)
    with pytest.raises(RuntimeError, match="bad attrs"):
        axr.read_netcdf(tmp_path / "a.nc")
    assert closed == [True]
