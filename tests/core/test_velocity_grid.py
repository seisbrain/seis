"""3D velocity models (``seis.core.velocity``)."""

from __future__ import annotations

import numpy as np
import pytest
from seis._seis import nonlinloc as _nll

import seis
from seis.core import grid as G
from seis.core.proj import Projection
from seis.core.velocity import (
    check_velocity_grid,
    grids_of,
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
    grids = grids_of(layered_to_grid(MODEL, x, y, z, FRAME, grid_spacing=spacing))
    origin, sp, shape = G.geometry(grids["vp"])
    assert sp == (spacing,) * 3 and shape == (5, 3, len(z))
    layers = _layers(MODEL, z[0])
    for var, wave in (("vp", "P"), ("vs", "S")):
        for kind, values in (
            ("VELOCITY", grids[var].data / 1000),
            ("SLOW_LEN", spacing / grids[var].data),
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
        assert grids["vp"].data[0, 0, k] == MODEL.vp[layer]
    for grid in grids.values():
        assert G.projection_of(grid) == Projection.from_trans(FRAME)


def test_to_grid_infers_the_spacing():
    ds = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(0.0, 10.0, 2.0), FRAME
    )
    assert G.geometry(ds[0])[1] == (1.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="one node"):
        layered_to_grid(MODEL, [0.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    one = layered_to_grid(
        MODEL, [0.0], [0.0], [5.0], FRAME, grid_spacing=(1.0, 1.0, 2.0)
    )
    assert one[0].data[0, 0, 0] == velocity_at(MODEL, 6.0)
    with pytest.raises(ValueError, match="evenly"):
        layered_to_grid(MODEL, [0.0, 1.0, 3.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="increase"):
        layered_to_grid(MODEL, [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="finite"):
        layered_to_grid(MODEL, [0.0, np.nan], [0.0, 1.0], [0.0, 1.0], FRAME)
    with pytest.raises(ValueError, match="three"):
        layered_to_grid(
            MODEL, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], FRAME, grid_spacing=(1.0, 1.0)
        )
    with pytest.raises(ValueError, match="projection"):
        layered_to_grid(MODEL, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], None)


def test_velocity_grid():
    x, y, z = np.arange(4.0), np.arange(3.0), np.arange(5.0)
    vp = np.full((4, 3, 5), 6000.0)
    model = velocity_grid(vp, 1.75, x=x, y=y, depth=z, projection=FRAME)
    assert [grid.attrs["quantity"] for grid in model] == ["vp", "vs"]
    p, s = model
    assert np.shares_memory(p.data, vp) and not p.data.flags.writeable
    np.testing.assert_array_equal(s.data, vp / 1.75)
    assert p.attrs["grid_type"] == "VELOCITY_METERS"
    [only] = velocity_grid(vp, x=x, y=y, depth=z, projection=FRAME)
    assert only == p
    # one selection cuts both
    assert [g.shape for g in model.select(depth=(None, 2.0))] == [(4, 3, 3)] * 2
    vs = vp / 2
    got = velocity_grid(vp, vs, x=x, y=y, depth=z, projection=FRAME)[1].data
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
    model = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(0.0, 10.0, 2.0), FRAME
    )
    assert check_velocity_grid(model) is model
    vp, vs = model

    def refused(match, *grids, **kw):
        with pytest.raises(ValueError, match=match):
            check_velocity_grid(seis.Spool(grids), **kw)

    # NonLinLoc's other velocity type is m/s in memory too, not in km/s
    km = vp.update_attrs(grid_type="VELOCITY")
    check_velocity_grid(seis.Spool([km, vs]))
    refused("VELOCITY grids are in m/s", km.update_attrs(data_units="km/s"), vs)
    refused("equal spacings", vp, vs, cubic=True)
    with pytest.raises(ValueError, match=r"seis\.Spool of vp"):
        check_velocity_grid(vp)
    refused("named by their attr quantity", vs)
    refused("named by their attr quantity", vp, vs, vp.update_attrs(quantity="rho"))
    refused("named by their attr quantity", vp, vp.update(2 * vp.data))
    refused("need one projection", vp.update_attrs(projection=None))
    other = Projection.from_trans("SIMPLE 40 -120 0").to_string()
    refused("need one projection", vp, vs.update_attrs(projection=other))
    refused("VELOCITY", vp.update_attrs(grid_type="SLOW_LEN"))
    refused("VELOCITY", vp.update_attrs(grid_type=None))
    values = vp.data.copy()
    values[0, 0, 0] = np.nan
    refused("finite", vp.update(values))
    # spacings that differ in the last bits are two geometries
    x = seis.get_coord(start=0.0, step=1.0 + 1e-12, shape=3, units="m")
    coords = {dim: vs.get_coord(dim) for dim in vs.dims} | {"x": x}
    other = seis.Patch(vs.data, coords, vs.dims, vs.attrs)
    refused("the same geometry", vp, other)
    cubic = layered_to_grid(
        MODEL, np.arange(3.0), np.arange(2.0), np.arange(4.0), FRAME
    )
    assert check_velocity_grid(cubic, cubic=True) is cubic


def test_grids_hold_read_only_arrays():
    data = np.ones((2, 2, 2))
    grid = G.make_grid(
        data, origin=(0, 0, 0), grid_spacing=(1e3,) * 3, grid_type="VELOCITY"
    )
    assert not grid.data.flags.writeable and data.flags.writeable
