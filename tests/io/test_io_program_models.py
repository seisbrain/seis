"""
Every program's ``velocity_model`` takes a
path: the same result as the model read from it, bit for bit.
"""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shared import assert_same_grids, grids_dataset, layers_dataset, make_synthetic

import seis.associate.octo as octo
import seis.associate.real as real
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
from seis import Spool, taup
from seis.associate.octo.models import TravelTimeTable
from seis.core import to_tables, velocity
from seis.core._relative import catalog_differential_times
from seis.exceptions import FormatError
from seis.locate.hypoinverse import io as hpf

#: A Hypoinverse CRH file of P layers (tops from 0, two decimals).
CRH = "model\n 5.00 0.00\n 6.00 4.00\n 6.60 15.0\n 8.00 30.0\n"
S_CRH = "model S\n 2.90 0.00\n 3.40 4.00\n 3.80 15.0\n 4.60 30.0\n"


@cache
def dataset():
    return make_synthetic(n_events=4, n_stations=10, seed=2)


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    """The dataset's model as a CSV table and as an old NetCDF file."""
    folder = tmp_path_factory.mktemp("models")
    model = dataset().model
    out = {"csv": folder / "model.csv", "nc": folder / "model.nc"}
    sio.write_velocity_model(model, out["csv"])
    layers_dataset(model).to_netcdf(out["nc"], engine="scipy")
    return out


def _model_3d() -> Spool:
    """The dataset's model on a grid."""
    x = np.arange(-80000.0, 81000.0, 4000.0)
    depth = np.arange(-2000.0, 41000.0, 4000.0)
    return velocity.layered_to_grid(
        dataset().model, x, x, depth, "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
    )


def test_the_file_of_a_3d_model_is_refused(tmp_path):
    """Every program that takes layers only says so."""
    ds = dataset()
    tables = to_tables(ds.catalog)
    picks = tables.picks.drop(columns="event_id")
    dts = catalog_differential_times(ds.catalog).assign(cc=1.0)
    path = tmp_path / "m.nc"
    grids_dataset(_model_3d()).to_netcdf(path, engine="scipy")
    for program, call, first, needs in (
        ("HASH", hash.focal_mechanisms, tables, {}),
        ("Hypoinverse", hypo.locate, tables, {}),
        ("HypoDD", hdd.relocate, tables, {"differential_times": dts}),
        ("GrowClust", grow.relocate, tables, {"differential_times": dts}),
        ("TauP", taup.travel_times, tables, {}),
        ("Octo", octo.associate, picks, {}),
        ("REAL", real.associate, picks, {"search_radius": 4e4}),
    ):
        match = f"^{program} supports 1D velocity models only; "
        with pytest.raises(ValueError, match=match):
            call(first, ds.inventory, path, **needs)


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
        want = hash.focal_mechanisms(tables, ds.inventory, ds.model, n_trials=5).catalog
        for models in (files["csv"], str(files["nc"]), [files["csv"], ds.model]):
            got = hash.focal_mechanisms(
                tables, ds.inventory, models, n_trials=5
            ).catalog
            if isinstance(models, list):
                twice = hash.focal_mechanisms(
                    tables, ds.inventory, [ds.model, ds.model], n_trials=5
                ).catalog
                same_tables(got, twice)
            else:
                same_tables(got, want)
    assert len(want.focal_mechanisms)


# -------------------------------------------------------------- Hypoinverse


def test_hypoinverse(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = hypo.locate(tables, ds.inventory, ds.model).catalog
        same_tables(hypo.locate(tables, ds.inventory, files["csv"]).catalog, want)
        # a CRH file: P layers, S from vp_vs_ratio or an S CRH file
        (tmp_path / "p.crh").write_text(CRH)
        (tmp_path / "s.crh").write_text(S_CRH)
        for kw in ({"vp_vs_ratio": 1.75}, {"s_source": tmp_path / "s.crh"}):
            model = sio.read_velocity_model(tmp_path / "p.crh", **kw)
            mine = {
                "vp_vs_ratio": kw.get("vp_vs_ratio"),
                "s_velocity_model": kw.get("s_source"),
            }
            got = hypo.locate(tables, ds.inventory, tmp_path / "p.crh", **mine).catalog
            same_tables(got, hypo.locate(tables, ds.inventory, model).catalog)
    with pytest.raises(ValueError, match="one wave; give vp_vs_ratio "):
        hypo.locate(tables, ds.inventory, tmp_path / "p.crh")
    with pytest.raises(ValueError, match=r"own S velocities \(vs\)"):
        hypo.locate(tables, ds.inventory, files["csv"], vp_vs_ratio=1.7)
    with pytest.raises(ValueError, match="posb"):
        hypo.locate(
            tables,
            ds.inventory,
            tmp_path / "p.crh",
            vp_vs_ratio=1.7,
            settings={"posb": 1.0},
        )
    with pytest.raises(TypeError, match=r"s_velocity_model: got .* a table"):
        crust = hpf.read_crh(text=CRH)
        hypo.locate(tables, ds.inventory, crust, s_velocity_model=tmp_path / "s.crh")


def test_hypoinverse_crh_path_is_the_crust_model(tmp_path):
    """The P layers of a CRH path are the CrustModel Hypoinverse reads from
    it, bit for bit."""
    from seis.locate.hypoinverse._catalog import crust_model

    (tmp_path / "p.crh").write_text(CRH)
    crust = hpf.read_crh(text=CRH)
    model = sio.read_velocity_model(tmp_path / "p.crh", vp_vs_ratio=1.75)
    for key, value in crust_model(model, "P").parameters().items():
        np.testing.assert_array_equal(value, crust.parameters()[key])


# ---------------------------------------------------------------- NonLinLoc


def test_nonlinloc(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    kw = dict(grid_spacing=2000.0, depth_max=30000.0)
    # the model as a control file's LAYER statements (km, km/s)
    km = (ds.model[n].values / 1000 for n in ("depth", "vp", "vs"))
    layers = "\n".join(
        f"LAYER {float(d)!r} {float(p)!r} 0.0 {float(s)!r} 0.0 2.7 0.0"
        for d, p, s in zip(*km, strict=True)
    )
    (tmp_path / "nlloc.in").write_text(f"CONTROL 1 54321\n{layers}\nLOCSIG x\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = nll.locate(tables, ds.inventory, ds.model, **kw).catalog
        layers = sio.read_velocity_model(tmp_path / "nlloc.in", "nonlinloc.layer")
        for model in (files["csv"], layers):
            same_tables(nll.locate(tables, ds.inventory, model, **kw).catalog, want)
        grids = nll.travel_time_grids(ds.inventory, files["csv"], grid_spacing=2000.0)
        again = nll.travel_time_grids(ds.inventory, ds.model, grid_spacing=2000.0)
        assert len(grids)
        assert_same_grids(grids, again)


def test_nonlinloc_model_grids(tmp_path):
    """A 3D model from NetCDF or from NonLinLoc model grids."""
    model = _model_3d()
    grids_dataset(model).to_netcdf(tmp_path / "m.nc", engine="scipy")
    for wave, grid in zip("PS", model, strict=True):
        sio.write_grid(grid, tmp_path / f"m.{wave}.mod", "nonlinloc.grid")
    grids = sio.read_velocity_model(tmp_path / "m", "nonlinloc.model")
    stations = dataset().inventory.select(station="S00*")
    want = nll.travel_time_grids(stations, model)
    for source in (tmp_path / "m.nc", grids):
        got = nll.travel_time_grids(stations, source)
        assert len(got)
        assert_same_grids(got, want)


# ------------------------------------------------------------------- HypoDD


def test_hypodd(files):
    ds = dataset()
    tables = to_tables(ds.catalog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = hdd.ph2dt_differential_times(tables, ds.inventory)
        kw = dict(differential_times=dt, max_station_distance=200000.0)
        want = hdd.relocate(tables, ds.inventory, ds.model, **kw).catalog
        same_tables(
            hdd.relocate(tables, ds.inventory, files["csv"], **kw).catalog, want
        )


# ---------------------------------------------------------------- GrowClust


def test_growclust(files, tmp_path):
    ds = dataset()
    tables = to_tables(ds.catalog)
    dts = catalog_differential_times(ds.catalog).assign(cc=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = grow.relocate(
            tables, ds.inventory, ds.model, differential_times=dts
        ).catalog
        same_tables(
            grow.relocate(
                tables, ds.inventory, files["csv"], differential_times=dts
            ).catalog,
            want,
        )


# --------------------------------------------------------------- associators


@pytest.mark.parametrize("name", ["octo", "real"])
def test_associators(files, tmp_path, name):
    program, needs = {"octo": (octo, {}), "real": (real, {"search_radius": 4e4})}[name]
    ds = dataset()
    picks = to_tables(ds.catalog).picks.drop(columns="event_id")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = program.associate(picks, ds.inventory, ds.model, **needs).catalog
        got = program.associate(picks, ds.inventory, files["csv"], **needs).catalog
    same_tables(got, want)
    assert len(want.events)
    # a PyOcto table is no velocity model file
    ones = np.ones(9)
    table = TravelTimeTable.from_velocities(6000 * ones, 3500 * ones, 1000.0, 10, 10)
    table.write(tmp_path / "t")
    with pytest.raises(FormatError):
        program.associate(picks, ds.inventory, tmp_path / "t", **needs)
