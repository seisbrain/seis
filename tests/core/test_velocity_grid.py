"""3D velocity models (``seis.core.velocity``)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from seis._seis import nonlinloc as _nll

from seis.core import grid as G
from seis.core.proj import Projection
from seis.core.velocity import (
    check_velocity_grid,
    layered_model,
    layered_to_grid,
    velocity_at,
    velocity_grid,
)
from seis.locate.nonlinloc.core import _layers

FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
# interfaces off the nodes and on them
VP = np.array([4500.0, 5800.0, 6300.0, 7900.0])
MODEL = layered_model([0.0, 3300.0, 12700.0, 25000.0], VP, VP / 1.73)


@pytest.mark.parametrize("spacing", [700.0, 1000.0, 250.0])
def test_to_grid_is_vel2grid(spacing):
    """R1: cell-centre sampling gives NonLinLoc's Vel2Grid model, bit for
    bit, for both waves (Vel2Grid's km/s, of the m/s divided by 1000 as the
    binding converts them) and as SLOW_LEN (to rounding: the binding divides
    the km spacing by km/s)."""
    x = -3000.0 + spacing * np.arange(5)
    y = 1000.0 + spacing * np.arange(3)
    z = -1000.0 + spacing * np.arange(int(30000 / spacing))
    ds = layered_to_grid(MODEL, x, y, z, FRAME, spacing=spacing)
    origin, sp, shape = G.geometry(ds)
    assert sp == (spacing,) * 3 and shape == (5, 3, len(z))
    layers = _layers(MODEL, z[0])
    for var, wave in (("vp", "P"), ("vs", "S")):
        for kind, values in (
            ("VELOCITY", ds[var].values / 1000),
            ("SLOW_LEN", spacing / ds[var].values),
        ):
            ref = _nll.vel2grid(
                layers, list(shape), list(origin), list(sp), wave=wave, grid_type=kind
            )
            if kind == "VELOCITY":
                np.testing.assert_array_equal(values, ref)
            else:
                np.testing.assert_allclose(values, ref, rtol=1e-15, atol=0)
    # an independent conversion: the layer of each cell centre
    for k in range(len(z)):
        centre = z[k] + spacing / 2
        layer = max(np.searchsorted(MODEL.depth, centre, side="right") - 1, 0)
        assert ds["vp"].values[0, 0, k] == MODEL.vp[layer]
    assert ds.attrs["projection"] == Projection.from_trans(FRAME).to_string()
    assert G.projection_of(ds) == Projection.from_trans(FRAME)


def test_to_grid_infers_the_spacing():
    ds = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(0.0, 10.0, 2.0), FRAME
    )
    assert G.geometry(ds)[1] == (1.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="one node"):
        layered_to_grid(MODEL, [0.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    one = layered_to_grid(MODEL, [0.0], [0.0], [5.0], FRAME, spacing=(1.0, 1.0, 2.0))
    assert one["vp"].values[0, 0, 0] == velocity_at(MODEL, 6.0)
    with pytest.raises(ValueError, match="evenly"):
        layered_to_grid(MODEL, [0.0, 1.0, 3.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="increase"):
        layered_to_grid(MODEL, [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="finite"):
        layered_to_grid(MODEL, [0.0, np.nan], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="three"):
        layered_to_grid(
            MODEL, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], FRAME, spacing=(1.0, 1.0)
        )
    with pytest.raises(ValueError, match="projection"):
        layered_to_grid(MODEL, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], None)


def test_velocity_grid():
    x, y, z = np.arange(4.0), np.arange(3.0), np.arange(5.0)
    vp = np.full((4, 3, 5), 6.0)
    ds = velocity_grid(vp, 1.75, x=x, y=y, depth=z, projection=FRAME)
    assert np.shares_memory(ds["vp"].data, vp) and not ds["vp"].data.flags.writeable
    np.testing.assert_array_equal(ds["vs"].values, vp / 1.75)
    assert ds["vp"].attrs["grid_type"] == "VELOCITY_METERS"
    assert set(velocity_grid(vp, x=x, y=y, depth=z, projection=FRAME).data_vars) == {
        "vp"
    }
    vs = vp / 2
    got = velocity_grid(vp, vs, x=x, y=y, depth=z, projection=FRAME)["vs"].data
    assert np.shares_memory(got, vs)
    with pytest.raises(ValueError, match="ratio"):
        velocity_grid(vp, 0.5, x=x, y=y, depth=z, projection=FRAME)
    with pytest.raises(ValueError, match="shape"):
        velocity_grid(vp[:2], x=x, y=y, depth=z, projection=FRAME)
    with pytest.raises(ValueError, match="positive"):
        velocity_grid(-vp, x=x, y=y, depth=z, projection=FRAME)
    with pytest.raises(ValueError, match="smaller"):
        velocity_grid(vp, vp, x=x, y=y, depth=z, projection=FRAME)
    with pytest.raises(ValueError, match="projection"):
        velocity_grid(vp, x=x, y=y, depth=z, projection=None)


def test_check_velocity_grid():
    ds = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(0.0, 10.0, 2.0), FRAME
    )
    assert check_velocity_grid(ds) is ds
    # NonLinLoc's other velocity type is m/s in memory too, not in km/s
    km = ds.assign(vp=ds["vp"].assign_attrs(grid_type="VELOCITY"))
    assert check_velocity_grid(km) is km
    with pytest.raises(ValueError, match="VELOCITY grids are in m/s"):
        check_velocity_grid(
            ds.assign(vp=ds["vp"].assign_attrs(grid_type="VELOCITY", units="km/s"))
        )
    with pytest.raises(ValueError, match="equal spacings"):
        check_velocity_grid(ds, cubic=True)
    with pytest.raises(ValueError, match="Dataset"):
        check_velocity_grid(ds["vp"])
    with pytest.raises(ValueError, match="'vp'"):
        check_velocity_grid(ds[["vs"]])
    with pytest.raises(ValueError, match="unknown"):
        check_velocity_grid(ds.assign(rho=ds["vp"]))
    with pytest.raises(ValueError, match="projection"):
        check_velocity_grid(ds.drop_attrs(deep=False))
    with pytest.raises(ValueError, match="VELOCITY"):
        check_velocity_grid(ds.assign(vp=ds["vp"].assign_attrs(grid_type="SLOW_LEN")))
    bare = ds.assign(vp=ds["vp"].drop_attrs())
    with pytest.raises(ValueError, match="spacing"):
        check_velocity_grid(bare)
    nan = ds.copy(deep=True)
    nan["vp"].values[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        check_velocity_grid(nan)
    # spacings that agree with the shared coordinates but not exactly
    sp = ds["vs"].attrs["spacing"]
    other = ds.assign(vs=ds["vs"].assign_attrs(spacing=(sp[0] * (1 + 1e-12), *sp[1:])))
    with pytest.raises(ValueError, match="same geometry"):
        check_velocity_grid(other)
    cubic = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(4.0), FRAME
    )
    assert check_velocity_grid(cubic, cubic=True) is cubic
    assert isinstance(cubic, xr.Dataset)


def test_models_hold_read_only_arrays():
    depth, vp = np.array([0.0, 4000.0]), np.array([5000.0, 6000.0])
    model = layered_model(depth, vp, vp / 1.73)
    assert np.shares_memory(model.vp.values, vp) and vp.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        model.vp.values[0] = 1.0
    data = np.ones((2, 2, 2))
    grid = G.make_grid(data, origin=(0, 0, 0), spacing=(1e3,) * 3, grid_type="VELOCITY")
    assert not grid.values.flags.writeable and data.flags.writeable
