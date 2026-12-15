"""3D velocity models (``aseis.core.velocity``)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from aseis._aseis import nonlinloc as _nll

from aseis.core import grid as G
from aseis.core.proj import Projection
from aseis.core.velocity import (
    check_velocity_grid,
    layered_model_from_vp_vs,
    layered_to_grid,
    velocity_at,
    velocity_grid,
)
from aseis.nonlinloc.core import _layers

FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
# interfaces off the nodes and on them
MODEL = layered_model_from_vp_vs([0.0, 3.3, 12.7, 25.0], [4.5, 5.8, 6.3, 7.9])


@pytest.mark.parametrize("spacing", [0.7, 1.0, 0.25])
def test_to_grid_is_vel2grid(spacing):
    """R1: cell-centre sampling gives NonLinLoc's Vel2Grid model, bit for
    bit, for both waves and as SLOW_LEN."""
    x = -3.0 + spacing * np.arange(5)
    y = 1.0 + spacing * np.arange(3)
    z = -1.0 + spacing * np.arange(int(30 / spacing))
    ds = layered_to_grid(MODEL, x, y, z, FRAME, spacing=spacing)
    origin, sp, shape = G.geometry(ds)
    assert sp == (spacing,) * 3 and shape == (5, 3, len(z))
    layers = _layers(MODEL, z[0])
    for var, wave in (("vp", "P"), ("vs", "S")):
        for kind, values in (
            ("VELOCITY", ds[var].values),
            ("SLOW_LEN", spacing / ds[var].values),
        ):
            ref = _nll.vel2grid(
                layers, list(shape), list(origin), list(sp), wave=wave, grid_type=kind
            )
            np.testing.assert_array_equal(values, ref)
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
    assert ds["vp"].data is vp
    np.testing.assert_array_equal(ds["vs"].values, vp / 1.75)
    assert ds["vp"].attrs["grid_type"] == "VELOCITY"
    assert set(velocity_grid(vp, x=x, y=y, depth=z, projection=FRAME).data_vars) == {
        "vp"
    }
    vs = vp / 2
    assert velocity_grid(vp, vs, x=x, y=y, depth=z, projection=FRAME)["vs"].data is vs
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
