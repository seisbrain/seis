"""Round trips of every seis.io format, at the kind level and through the
format modules."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd
import pytest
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
from shared import (
    assert_same_grids,
    assert_same_layers,
    grids_dataset,
    layers_dataset,
)

import seis
import seis.io as sio
from seis import Patch, Spool
from seis.core import to_catalog, velocity
from seis.core._relative import DT_PROVENANCE, check_differential_times
from seis.core.grid import geometry, make_grid
from seis.core.stations import channel_table
from seis.core.tables import to_tables
from seis.core.velocity import check_velocity_grid
from seis.io import _netcdf, _source, _table

COMPRESSED = ["", ".gz", ".bz2", ".xz", ".zst"]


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


def test_1d_velocity_models_are_written_as_float64(tmp_path):
    model = model_1d().assign(vs=model_1d().vs.astype(np.float32))
    sio.write_velocity_model(model, tmp_path / "m.parquet")
    assert pd.read_parquet(tmp_path / "m.parquet")["vs"].dtype == np.float64


def test_bad_1d_velocity_model_file(tmp_path):
    bad = model_1d().rename(columns={"vp": "vs", "vs": "vp"})
    layers_dataset(bad).to_netcdf(tmp_path / "bad.nc", engine="scipy")
    with pytest.raises(ValueError, match="not a 1D velocity model: vs: must be"):
        sio.read_velocity_model(tmp_path / "bad.nc")
    (tmp_path / "profile.csv").write_text(
        "depth,vp,vs,discontinuity\n0,5000,2900,\n30000,6000,3500,moho\n"
    )
    with pytest.raises(ValueError, match=r"profile\.csv: .* TauP profile"):
        sio.read_velocity_model(tmp_path / "profile.csv")


def read_csv(data) -> pd.DataFrame:
    """A CSV table as it is, before it becomes one of its kind."""
    return _table._csv(_source.open_source(data))


def test_csv_reads_every_column_as_text():
    df = read_csv(b"a,b,c\n00,1.5,\nNA,,x\n")
    assert all(df[c].dtype == "str" for c in df.columns)
    assert df.to_dict("list") == {"a": ["00", "NA"], "b": ["1.5", ""], "c": ["", "x"]}


def test_csv_with_spaces_after_the_commas():
    """They count neither in the header nor in codes, and a field of spaces is
    empty."""
    header = "network, station, latitude, longitude, elevation, depth"
    table = sio.read_stations(
        text=f"{header}\nXX, 001, 35 ,-117, , \n", file_format="csv"
    )
    assert table["station"].tolist() == ["001"]
    numbers = table[["latitude", "longitude", "elevation", "depth"]]
    np.testing.assert_array_equal(numbers, [[35.0, -117.0, np.nan, 0.0]])
    model = sio.read_velocity_model(b"depth, vp, vs\n0, 5000, 3000 \n", "csv")
    assert model.values.tolist() == [[0.0, 5000.0, 3000.0]]


def test_csv_numbers_read_back_exactly():
    depth = [-1.0 / 3.0, 1e-300, 0.1 + 0.2, 123456789.123456789]
    model = velocity.layered_model(depth, np.full(4, 5000.0), np.full(4, 2900.0))
    out = io.BytesIO()
    sio.write_velocity_model(model, out, "csv")
    assert [float(v) for v in read_csv(out.getvalue())["depth"]] == depth


def test_table_kind_errors(tmp_path):
    with pytest.raises(ValueError, match="write 3D models as netcdf or zarr"):
        sio.write_velocity_model(model_3d(), tmp_path / "m.csv")
    with pytest.raises(ValueError, match=r"no vs: give vp_vs_ratio"):
        sio.read_velocity_model(text="depth,vp\n0,5000\n", file_format="csv")
    p_only = sio.read_velocity_model(b"depth,vp\n0,5000\n", "csv", vp_vs_ratio=2.0)
    assert p_only.values.tolist() == [[0.0, 5000.0, 2500.0]]
    with pytest.raises(
        ValueError, match="<text>: velocity_model: there is no column vp"
    ):
        sio.read_velocity_model(text="depth,vs\n0,5\n", file_format="csv")
    with pytest.raises(ValueError, match="column 'vp'"):
        sio.read_velocity_model(text="depth,vp,vs\n0,fast,3\n", file_format="csv")
    # (as of a table in memory)
    header = "network,station,latitude,longitude,elevation"
    with pytest.raises(ValueError, match=r"^<text>: stations\.latitude: must be num"):
        sio.read_stations(text=f"{header}\nXX,A,35N,-117,0\n", file_format="csv")
    with pytest.raises(ValueError, match=r"^<text>: events\.latitude: must be numbers"):
        sio.read_events(text="latitude,longitude\n35N,-117\n", file_format="csv")
    with pytest.raises(ValueError, match="strictly increasing"):
        sio.read_velocity_model(text="depth,vp,vs\n1,5,3\n0,6,3\n", file_format="csv")
    with pytest.raises(ValueError, match="not a Parquet table"):
        sio.read_stations(b"PAR1 but not parquet", "parquet")
    with pytest.raises(ValueError, match="not a CSV table"):
        sio.read_stations(text='a,b\n"unterminated', file_format="csv")
    with pytest.raises(TypeError, match=r"1D velocity model is a table \(pandas"):
        sio.write_velocity_model(layers_dataset(model_1d()), tmp_path / "m.csv")


# ------------------------------------------------------- NetCDF and zarr


def test_3d_velocity_models_of_netcdf3_are_read(tmp_path):
    """Without the optional packages: a file, its bytes, and a compressed one."""
    path, packed = tmp_path / "model.nc", tmp_path / "model.nc.gz"
    grids_dataset(model_3d()).to_netcdf(path, engine="scipy")
    data = path.read_bytes()
    assert data.startswith(b"CDF")
    packed.write_bytes(gzip.compress(data))
    for source in (path, data, packed):
        assert_same_grids(sio.read_velocity_model(source), model_3d())


@needs_hdf5
def test_3d_velocity_model_netcdf_round_trip(tmp_path):
    path = tmp_path / "model.nc"
    sio.write_velocity_model(model_3d(), path)
    got = sio.read_velocity_model(path)
    assert_same_grids(got, model_3d())
    assert check_velocity_grid(got) is got
    # from bytes and from compressed files
    data = path.read_bytes()
    assert data.startswith(b"\x89HDF")
    assert_same_grids(sio.read_velocity_model(data), model_3d())
    (tmp_path / "m.nc.gz").write_bytes(gzip.compress(data))
    assert_same_grids(sio.read_velocity_model(tmp_path / "m.nc.gz"), model_3d())
    with pytest.raises(IsADirectoryError):
        sio.write_velocity_model(model_3d(), tmp_path, "netcdf")


@needs_zarr
def test_3d_velocity_model_zarr_round_trip(tmp_path):
    path = tmp_path / "model.zarr"
    sio.write_velocity_model(model_3d(), path)
    assert_same_grids(sio.read_velocity_model(path), model_3d())
    # an existing store is not replaced (that cannot be done in one step)
    with pytest.raises(FileExistsError, match="remove it"):
        sio.write_velocity_model(model_3d()[:1], path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.zarr"]


@pytest.mark.parametrize(
    "fmt",
    [pytest.param("nc", marks=needs_hdf5), pytest.param("zarr", marks=needs_zarr)],
)
def test_grid_round_trip_keeps_every_bit(tmp_path, fmt):
    path = tmp_path / f"t.{fmt}"
    sio.write_grid(time_grid(), path)
    assert_same_grids(sio.read_grid(path), [time_grid()])
    # a grid of another type, one node long: its spacing is kept
    slab = make_grid(
        np.ones((1, 2, 3)),
        origin=(7.0, 0.0, -1.0),
        grid_spacing=(5.0, 1.0, 0.1),
        grid_type="MISFIT",
    )
    sio.write_grid(slab, tmp_path / f"u.{fmt}")
    assert_same_grids(sio.read_grid(tmp_path / f"u.{fmt}"), [slab])
    unnamed = model_3d()[0].update_attrs(quantity=None, projection=None)
    sio.write_grid(unnamed, tmp_path / f"n.{fmt}")
    [got] = sio.read_grid(tmp_path / f"n.{fmt}")
    assert got == unnamed and not {"quantity", "projection"} & set(got.attrs)
    # a travel-time grid and its angles, and no more than one of a kind
    times = time_grid().update(np.ones(time_grid().shape, np.float32))
    angles = {k: v for k, v in times.attrs.items() if k != "data_units"}
    angles |= {"grid_type": "ANGLE"}
    pair = [times, Patch(times.data, times.coords, times.dims, angles)]
    sio.write_grid(pair, tmp_path / f"b.{fmt}")
    assert_same_grids(sio.read_grid(tmp_path / f"b.{fmt}"), pair)
    with pytest.raises(ValueError, match="a file holds one grid"):
        sio.write_grid([times, times], tmp_path / f"c.{fmt}")


@needs_hdf5
def test_grids_that_xarray_reads(tmp_path):
    """The files are xarray's, in the layout they always had: the attrs of
    all grids are the file's too, and each states its spacing."""
    xr = pytest.importorskip("xarray")
    sio.write_velocity_model(model_3d(), tmp_path / "m.nc")
    ds = xr.load_dataset(tmp_path / "m.nc")
    vp = model_3d()[0]
    assert list(ds.data_vars) == ["vp", "vs"] and ds["vp"].dims == vp.dims
    assert ds.attrs["projection"] == ds["vs"].attrs["projection"]
    assert ds["vp"].attrs["spacing"].tolist() == list(geometry(vp)[1])
    assert ds["vp"].attrs["units"] == "m/s"
    np.testing.assert_array_equal(ds["vp"].values, vp.data)
    # a model without the attrs of a grid but for the projection
    del ds["vp"].attrs["grid_type"], ds["vs"].attrs["spacing"]
    ds.to_netcdf(tmp_path / "bare.nc", engine="scipy")
    assert_same_grids(sio.read_velocity_model(tmp_path / "bare.nc"), model_3d())


def test_netcdf_and_zarr_errors(tmp_path):
    with pytest.raises(ValueError, match="uncompressed"):
        sio.write_grid(time_grid(), tmp_path / "m.nc.gz", file_format="netcdf")
    with pytest.raises(TypeError, match=r"a seis.Patch or a seis.Spool, not int"):
        sio.write_grid(1, tmp_path / "m.nc")
    with pytest.raises(TypeError, match="written to a path"):
        sio.write_grid(time_grid(), io.BytesIO(), file_format="netcdf")
    for name in ("m.nc", "m.zarr"):
        with pytest.raises(TypeError, match=r"layered_model\(\)"):
            sio.write_velocity_model(layers_dataset(model_1d()), tmp_path / name)
        with pytest.raises(ValueError, match="written as csv or parquet"):
            sio.write_velocity_model(model_1d(), tmp_path / name)
    with pytest.raises(ValueError, match="not a readable"):
        sio.read_grid(b"CDF\x01garbage", "netcdf")
    assert not list(tmp_path.iterdir())


@needs_zarr
def test_a_zarr_store_is_a_directory():
    with pytest.raises(ValueError, match="a zarr store is a directory"):
        sio.read_grid(b"zarr bytes", "zarr")


def test_missing_extras_name_the_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(_netcdf, "_installed", lambda *m: False)
    with pytest.raises(ImportError, match=r"^writing NetCDF needs .*seis\[io\]"):
        sio.write_grid(time_grid(), tmp_path / "g.nc")
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        sio.read_grid(b"\x89HDF\r\n\x1a\n" + bytes(100))
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        sio.read_grid(tmp_path, "zarr")
    with pytest.raises(ImportError, match=r"seis\[io\]"):
        sio.write_grid(time_grid(), tmp_path / "g.zarr")


# -------------------------------------------------------------- NonLinLoc


def test_nonlinloc_grid_round_trip(tmp_path):
    root = tmp_path / "layer.P.mod"
    vp = model_3d()[0]
    model = vp.update(vp.data.astype(np.float32))
    sio.write_grid(model, root, file_format="nonlinloc.grid")
    # the root, either file, by name or detected
    for path in (root, root.with_name("layer.P.mod.hdr"), str(root) + ".buf"):
        [got] = sio.read_grid(path)
        assert same_bits(got.data, model.data)
    [got] = sio.read_grid(root, file_format="NONLINLOC.GRID")
    assert same_bits(got.data, model.data)
    assert sio.detect_format(root, "grid") == "nonlinloc.grid"
    # the phase that the name says, or that of the call
    sio.write_grid(time_grid(), tmp_path / "m.P.XX.time", "nonlinloc.grid")
    for phase in (None, "S"):
        [got] = sio.read_grid(tmp_path / "m.P.XX.time", phase=phase)
        assert got.attrs["phase"] == (phase or "P")


def test_nonlinloc_buffers_are_never_decompressed(tmp_path):
    """A .buf whose first sample's bytes look like gzip (5.01698... as
    float32 is 1f 8b a0 40) reads as samples, and a header with a byte
    order mark is still detected."""
    root = tmp_path / "g.P.mod"
    vp = model_3d()[0]
    values = vp.data.astype(np.float32)
    values[0, 0, 0] = np.float32(5.016982555389404)
    model = vp.update(values)
    sio.write_grid(model, root, file_format="nonlinloc.grid")
    buf = root.with_name("g.P.mod.buf")
    assert buf.read_bytes()[:2] == b"\x1f\x8b"
    for path in (buf, root.with_name("g.P.mod.hdr"), root):
        for fmt in (None, "nonlinloc.grid"):
            assert same_bits(sio.read_grid(path, fmt)[0].data, model.data)
    hdr = root.with_name("g.P.mod.hdr")
    hdr.write_bytes(b"\xef\xbb\xbf" + hdr.read_bytes())
    assert sio.detect_format(root) == "nonlinloc.grid"


def test_nonlinloc_grid_needs_a_path():
    with pytest.raises(ValueError, match="needs a path"):
        sio.read_grid(b"bytes", file_format="nonlinloc.grid")
    with pytest.raises(TypeError, match="written to a path"):
        sio.write_grid(time_grid(), io.BytesIO(), "nonlinloc.grid")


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
    sio.write_stations(df, tmp_path / "s.xml")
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
            "time_min": [pd.NaT, split, pd.Timestamp("2000-01-01"), split],
            "time_max": [split, pd.NaT, split, pd.NaT],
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
    ):
        bad = stations().assign(**{name: value})
        with pytest.raises(ValueError, match=f"stations: the {name} of .*: {rule}"):
            sio.write_stations(bad, tmp_path / "s.xml")
    bad = stations().assign(station="A\x01")
    with pytest.raises(ValueError, match="cannot be written in XML"):
        sio.write_stations(bad, tmp_path / "s.xml")
    with pytest.raises(ValueError, match="<bytes>: not StationXML: "):
        sio.read_stations(b"<FDSNStationXML><broken", file_format="stationxml")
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
    cat = to_catalog(synthetic.catalog)
    for event in cat:
        event.origins = []
        event.preferred_origin_id = None
    buf = io.BytesIO()
    sio.write_events(cat, buf, file_format="quakeml")
    got = sio.read_events(buf.getvalue())
    assert len(got.events) == len(cat) and len(got.origins) == 0
    assert len(got.picks) == sum(len(e.picks) for e in cat)


@pytest.mark.parametrize("text", ["a,b\nx,1,2\n", "a,b\n1,2\n3,4,5\n"])
def test_csv_rows_longer_than_the_header_are_errors(text):
    with pytest.raises(ValueError, match="not a CSV table"):
        read_csv(text.encode())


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
    path = tmp_path / "s.csv"
    for code in ("x\ry", "x\r\ny"):
        with pytest.raises(ValueError, match="carriage return"):
            sio.write_stations(stations().assign(station=code), path)
    assert not list(tmp_path.iterdir())
    # a newline in a quoted field round trips
    sio.write_stations(stations().assign(station="x\ny"), path)
    assert set(sio.read_stations(path)["station"]) == {"x\ny"}


def test_parquet_with_bad_pandas_metadata_is_a_value_error():
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pa.table({"a": [1, 2]}).replace_schema_metadata({b"pandas": b"{}"})
    buf = io.BytesIO()
    pq.write_table(t, buf)
    with pytest.raises(ValueError, match="not a Parquet table"):
        sio.read_stations(buf.getvalue(), "parquet")


@needs_hdf5
def test_velocity_models_are_checked(tmp_path):
    vp, vs = model_3d()

    def write(name, *grids, **attrs):
        """A file of grids that no model has."""
        named = dict(zip(("vp", "vs", "rho"), grids, strict=False))
        _netcdf.write_netcdf(named, tmp_path / name, attrs=attrs)
        return tmp_path / name

    files = [
        (write("t.nc", *[vp] * 3), "named by their attr quantity"),
        (write("p.nc", vp.update_attrs(projection=None)), "need one projection"),
        (write("f.nc", vp.select(depth=(0, 0), samples=True)), "no nodes"),
    ]
    for path, match in files:
        match = f"{path.name}: not a 3D velocity model: .*{match}"
        with pytest.raises(ValueError, match=match):
            sio.read_velocity_model(path)
    with pytest.raises(ValueError, match="named by their attr quantity"):
        sio.write_velocity_model(Spool([vs]), tmp_path / "o.nc")
    assert not (tmp_path / "o.nc").exists()
