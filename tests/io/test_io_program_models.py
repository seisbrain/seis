"""
Every program's ``velocity_model`` (HASH's ``velocity_models``) takes a
path: the same result as the model read from it, bit for bit.
"""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shared import layers_dataset

import seis.associate.octo as octo
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
from seis.core import to_tables, velocity
from seis.core._relative import catalog_differential_times
from seis.examples import make_synthetic
from seis.exceptions import FormatError
from seis.io import grid as agrid
from seis.locate.hypoinverse import io as hpf

#: A Hypoinverse CRH file of P layers (tops from 0, two decimals).
CRH = "model\n 5.00 0.00\n 6.00 4.00\n 6.60 15.0\n 8.00 30.0\n"
S_CRH = "model S\n 2.90 0.00\n 3.40 4.00\n 3.80 15.0\n 4.60 30.0\n"


@cache
def dataset():
    return make_synthetic(n_events=4, n_stations=10, seed=2)


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    """The dataset's model as a CSV table and an old NetCDF file, and a 3D model."""
    folder = tmp_path_factory.mktemp("models")
    model = dataset().model
    out = {"csv": folder / "model.csv", "nc": folder / "model.nc"}
    sio.write_velocity_model(model, out["csv"])
    layers_dataset(model).to_netcdf(out["nc"], engine="scipy")
    out["3d"] = folder / "model3d.nc"
    sio.write_velocity_model(_model_3d(model), out["3d"])
    return out


def _model_3d(model: pd.DataFrame) -> xr.Dataset:
    x = np.arange(-80000.0, 81000.0, 4000.0)
    depth = np.arange(-2000.0, 41000.0, 4000.0)
    return velocity.layered_to_grid(
        model, x, x, depth, "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
    )


def same_tables(a, b) -> None:
    """Equal event tables but for the resource ids and creation times each
    call makes anew."""
    for name, frame in a.as_dict().items():
        ids = [
            c
            for c in frame.columns
            if c in ("resource_id", "creation_time") or c.endswith("_id")
        ]
        pd.testing.assert_frame_equal(
            frame.drop(columns=ids), b.as_dict()[name].drop(columns=ids), obj=name
        )


def test_the_files_hold_the_model(files):
    for path in (files["csv"], files["nc"]):
        # (CSV keeps no model name)
        got = sio.as_velocity_model(path, program="X")
        pd.testing.assert_frame_equal(got, dataset().model, check_exact=True)


# --------------------------------------------------------------------- HASH


def test_hash(files):
    ds = dataset()
    tables = to_tables(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = hash.focal_mechanisms(tables, ds.inventory, ds.model, n_trials=5)
        for models in (files["csv"], str(files["nc"]), [files["csv"], ds.model]):
            got = hash.focal_mechanisms(tables, ds.inventory, models, n_trials=5)
            if isinstance(models, list):
                twice = hash.focal_mechanisms(
                    tables, ds.inventory, [ds.model, ds.model], n_trials=5
                )
                same_tables(got, twice)
            else:
                same_tables(got, want)
    assert len(want.focal_mechanisms)
    table = hash.takeoff_table(files["csv"], n_rays=500)
    np.testing.assert_array_equal(
        table.angles, hash.takeoff_table(ds.model, n_rays=500).angles
    )
    with pytest.raises(ValueError, match="HASH supports 1D velocity models only"):
        hash.focal_mechanisms(tables, ds.inventory, files["3d"])
    with pytest.raises(ValueError, match="HASH supports 1D velocity models only"):
        hash.takeoff_table(files["3d"])


# -------------------------------------------------------------- Hypoinverse


def test_hypoinverse(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = hypo.locate(tables, ds.inventory, ds.model)
        same_tables(hypo.locate(tables, ds.inventory, files["csv"]), want)
        # a CRH file: P layers, S from vp_vs_ratio or an S CRH file
        (tmp_path / "p.crh").write_text(CRH)
        (tmp_path / "s.crh").write_text(S_CRH)
        for kw in ({"vp_vs_ratio": 1.75}, {"s_source": tmp_path / "s.crh"}):
            model = sio.read_velocity_model(tmp_path / "p.crh", **kw)
            mine = {
                "vp_vs_ratio": kw.get("vp_vs_ratio"),
                "s_velocity_model": kw.get("s_source"),
            }
            got = hypo.locate(tables, ds.inventory, tmp_path / "p.crh", **mine)
            same_tables(got, hypo.locate(tables, ds.inventory, model))
    with pytest.raises(ValueError, match="one wave; give vp_vs_ratio="):
        hypo.locate(tables, ds.inventory, tmp_path / "p.crh")
    with pytest.raises(TypeError, match="read as csv, which takes no vp_vs_ratio="):
        hypo.locate(tables, ds.inventory, files["csv"], vp_vs_ratio=1.7)
    with pytest.raises(ValueError, match="s_offset apply to CrustModel"):
        hypo.locate(
            tables, ds.inventory, tmp_path / "p.crh", vp_vs_ratio=1.7, s_offset=1.0
        )
    with pytest.raises(ValueError, match="only with a path velocity_model"):
        _, crust = hpf.read_crh(text=CRH)
        hypo.locate(tables, ds.inventory, crust, s_velocity_model=tmp_path / "s.crh")
    with pytest.raises(ValueError, match="Hypoinverse supports 1D velocity models"):
        hypo.locate(tables, ds.inventory, files["3d"])


def test_hypoinverse_layered_model(files):
    want = hypo.layered_model(dataset().model, "S").parameters()
    for key, value in hypo.layered_model(files["csv"], "S").parameters().items():
        np.testing.assert_array_equal(value, want[key])


def test_hypoinverse_crh_path_is_the_crust_model(tmp_path):
    """The P layers of a CRH path are the CrustModel Hypoinverse reads from
    it, bit for bit."""
    from seis.locate.hypoinverse._catalog import layered_model

    (tmp_path / "p.crh").write_text(CRH)
    _, crust = hpf.read_crh(text=CRH)
    model = sio.read_velocity_model(tmp_path / "p.crh", vp_vs_ratio=1.75)
    for key, value in layered_model(model, "P").parameters().items():
        np.testing.assert_array_equal(value, crust.parameters()[key])


# ---------------------------------------------------------------- NonLinLoc


def test_nonlinloc(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    kw = dict(search_spacing=2000.0, grid_spacing=2000.0, max_depth=30000.0)
    # the model as a control file's LAYER statements (km, km/s)
    km = (ds.model[n].values / 1000 for n in ("depth", "vp", "vs"))
    layers = "\n".join(
        f"LAYER {float(d)!r} {float(p)!r} 0.0 {float(s)!r} 0.0 2.7 0.0"
        for d, p, s in zip(*km, strict=True)
    )
    (tmp_path / "nlloc.in").write_text(f"CONTROL 1 54321\n{layers}\nLOCSIG x\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = nll.locate(tables, ds.inventory, ds.model, **kw)
        for path in (files["csv"], tmp_path / "nlloc.in"):
            same_tables(nll.locate(tables, ds.inventory, path, **kw), want)
        grids = nll.travel_time_grids(ds.inventory, files["csv"], grid_spacing=2000.0)
        again = nll.travel_time_grids(ds.inventory, ds.model, grid_spacing=2000.0)
        for key, grid in grids.items():
            xr.testing.assert_identical(grid, again[key])


def test_nonlinloc_model_grids(files, tmp_path):
    """A 3D model from NetCDF or from NonLinLoc model grids."""
    ds = dataset()
    model = sio.read_velocity_model(files["3d"]).load()
    agrid.write_grid(model["vp"], tmp_path / "m.P.mod")
    agrid.write_grid(model["vs"], tmp_path / "m.S.mod")
    stations = ds.inventory.select(station="S00*")
    for path in (files["3d"], tmp_path / "m"):
        got = nll.travel_time_grids(stations, path)
        want = nll.travel_time_grids(stations, model)
        assert got.keys() == want.keys()
        for key, grid in got.items():
            xr.testing.assert_identical(grid, want[key])


# ------------------------------------------------------------------- HypoDD


def test_hypodd(files):
    ds = dataset()
    tables = to_tables(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = hdd.ph2dt_differential_times(tables, ds.inventory)
        kw = dict(differential_times=dt, max_centroid_distance=200000.0, solver="svd")
        want = hdd.relocate(tables, ds.inventory, ds.model, **kw)
        same_tables(hdd.relocate(tables, ds.inventory, files["csv"], **kw), want)
        # relocate_tables takes a path too (its Raises section says so)
        pd.testing.assert_frame_equal(
            hdd.relocate_tables(tables, ds.inventory, files["csv"], **kw),
            hdd.relocate_tables(tables, ds.inventory, ds.model, **kw),
        )
    args = ("P", [0.0], [0.0], [5000.0], [10000.0], [0.0], [0.0])
    got = hdd.travel_times(files["csv"], *args)
    for key, value in hdd.travel_times(ds.model, *args).items():
        np.testing.assert_array_equal(got[key], value)
    with pytest.raises(ValueError, match="HypoDD supports 1D velocity models only"):
        hdd.relocate(tables, ds.inventory, files["3d"], **kw)
    with pytest.raises(ValueError, match="HypoDD supports 1D velocity models only"):
        hdd.travel_times(files["3d"], *args)


# ---------------------------------------------------------------- GrowClust


def test_growclust(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    dts = catalog_differential_times(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = grow.relocate(tables, ds.inventory, ds.model, differential_times=dts)
        same_tables(
            grow.relocate(tables, ds.inventory, files["csv"], differential_times=dts),
            want,
        )
        # GrowClust's own model file, read as its reader reads it
        (tmp_path / "vz.txt").write_text("0.0 5.0 2.9\n10.0 6.0 3.5\n10.0 6.6 3.8\n")
        model = sio.read_velocity_model(tmp_path / "vz.txt", format="growclust.vzmodel")
        same_tables(
            grow.relocate(
                tables, ds.inventory, tmp_path / "vz.txt", differential_times=dts
            ),
            grow.relocate(tables, ds.inventory, model, differential_times=dts),
        )
    a = grow.travel_time_tables(files["csv"], 20.0, 100.0)
    b = grow.travel_time_tables(ds.model, 20.0, 100.0)
    for name in ("p", "s", "depth", "distance"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


# ------------------------------------------------------------------- PyOcto


def test_octo(files, tmp_path):
    ds = dataset()
    picks = to_tables(ds.catalog).picks.drop(columns="event_id")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = octo.associate(picks, ds.inventory, ds.model, depth_range=(0, 30000.0))
        got = octo.associate(
            picks,
            ds.inventory,
            files["csv"],
            location_model=files["nc"],
            depth_range=(0, 30000.0),
        )
    same_tables(got, want)
    assert len(want.events)
    with pytest.raises(ValueError, match="Octo supports 1D velocity models only"):
        octo.associate(picks, ds.inventory, files["3d"], depth_range=(0, 30000.0))
    a = octo.travel_time_table(files["csv"], max_distance=50000.0, max_depth=20000.0)
    b = octo.travel_time_table(ds.model, max_distance=50000.0, max_depth=20000.0)
    np.testing.assert_array_equal(a.p_times, b.p_times)
    # a path is a velocity model file; a PyOcto table is not read as one
    (tmp_path / "junk").write_bytes(b"\x00" * 20)
    octo.TravelTimeTable.homogeneous(6000.0, 3500.0, 1000.0, 10, 10).write(
        tmp_path / "table"
    )
    for path in ("junk", "table"):
        with pytest.raises(FormatError, match=r"TravelTimeTable\.read"):
            octo.associate(
                picks, ds.inventory, tmp_path / path, depth_range=(0, 30000.0)
            )
