"""
`seis.simulate.specfem2d` against SPECFEM2D 8.1.0 on the same meshes with the
same time steps (`seis.test.reference.specfem2d`).

Both do the same sums, in another order, so in double precision they differ
by rounding alone. That grows with the number of steps; it is 1e-14 to 1e-13
of the largest value in these runs, and `TOLERANCE` leaves it a factor of ten.
SPECFEM2D must be built with ``--enable-double-precision``
(``scripts/build_reference.sh`` does): in single precision it is 1e-6 off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shared import requires_reference

import seis.simulate.specfem2d as sf2
from seis.core import velocity
from seis.test.reference import specfem2d as reference

pytestmark = requires_reference("xmeshfem2D", "xspecfem2D")

TOLERANCE = 1e-12
FREQUENCY = 4.0

LAYERED = velocity.layered_model(
    [0.0, 400.0, 1100.0],
    [1800.0, 3000.0, 4000.0],
    [900.0, 1700.0, 2300.0],
    density=[1900.0, 2300.0, 2600.0],
)


def layered(max_frequency=10.0) -> sf2.Mesh:
    section = sf2.section(LAYERED, x=(-500.0, 3500.0), bottom=2000.0)
    return sf2.mesh(section, max_frequency=max_frequency)


def bent(mesh: sf2.Mesh, by: float) -> sf2.Mesh:
    """The mesh with the corners inside and those of the surface moved."""
    x, depth = mesh.x.copy(), mesh.depth.copy()
    rng = np.random.default_rng(3)
    x[:-1, 1:-1] += by * rng.uniform(-1, 1, x[:-1, 1:-1].shape)
    depth[:-1] += by * rng.uniform(-1, 1, depth[:-1].shape)
    return sf2.Mesh(x, depth, mesh.material, mesh.materials, mesh.max_frequency)


def compare(mesh, sources, *, waves="P-SV", quantity="velocity", **more):
    """The largest difference of a channel over the largest value, and the
    channels of seis."""
    receivers = pd.DataFrame(
        {"x": [-450.0, 700.0, 1510.0, 3333.0], "depth": [30.0, 420.0, 990.0, 1900.0]}
    )
    keys = {"duration": 2.0, "sampling_rate": 100.0, "waves": waves}
    ours = [
        sf2.source(s["x"], s["depth"], frequency=FREQUENCY, **_push(s, waves))
        for s in sources
    ]
    needs = sf2.requirements(mesh, ours, receivers, **keys)
    patch = sf2.simulate(mesh, ours, receivers, quantity=quantity, **keys, **more)
    start = patch.get_array("time")[0] - np.datetime64(0, "ns")
    theirs = reference.seismograms(
        mesh,
        sources,
        receivers["x"],
        receivers["depth"],
        frequency=FREQUENCY,
        step=needs["time_step"],
        n_steps=needs["steps"],
        lead=-start / np.timedelta64(1, "s"),
        waves=waves,
        quantity=quantity,
        **more,
    )
    every = (needs["steps"] - 1) // (needs["samples"] - 1)
    names = ("y",) if waves == "SH" else ("z", "x")
    want = np.stack([theirs[n][:, ::every] for n in names], axis=1)
    want = want.reshape(patch.shape)
    assert np.abs(want).max(axis=1).min() > 0
    return float(np.abs(patch.data - want).max() / np.abs(want).max())


def _push(s: dict, waves: str) -> dict:
    if waves == "SH":
        return {"force": [0.0, s["force"], 0.0]}
    if "force" in s:
        return {"force": [s["force"][0], 0.0, s["force"][1]]}
    xx, zz, xz = s["moment"]
    return {"moment_tensor": [zz, 0.0, xx, 0.0, xz, 0.0]}


FORCE = {"x": 1111.0, "depth": 333.0, "force": (0.6, -0.8)}
EXPLOSION = {"x": 1111.0, "depth": 333.0, "moment": (1.0, 1.0, 0.0)}
COUPLE = {"x": 1900.0, "depth": 1234.0, "moment": (0.3, -0.7, 0.5)}


@pytest.mark.parametrize("quantity", ["displacement", "velocity", "acceleration"])
def test_quantities(quantity):
    assert compare(layered(), [FORCE], quantity=quantity) < TOLERANCE


@pytest.mark.parametrize(
    "sources",
    [[EXPLOSION], [COUPLE], [FORCE, COUPLE]],
    ids=["explosion", "couple", "two"],
)
def test_sources(sources):
    assert compare(layered(), sources) < TOLERANCE


def test_bent_elements():
    mesh = bent(layered(), 12.0)
    # the middle of an element, a point of its grid
    x, depth = (a[20:22, 30:32].mean() for a in (mesh.x, mesh.depth))
    assert compare(mesh, [FORCE, COUPLE | {"x": x, "depth": depth}]) < TOLERANCE


def test_a_moment_anywhere_in_a_bent_element():
    """SPECFEM2D interpolates the derivatives of the element's coordinates
    from its points to the source, seis computes them there. In a bent element
    they are no polynomials, and the interpolation is off by 1e-5 here."""
    off = compare(bent(layered(), 12.0), [EXPLOSION])
    assert TOLERANCE < off < 1e-4


@pytest.mark.parametrize("absorbing", [(), ("left", "top"), sf2.core.EDGES])
def test_edges(absorbing):
    assert compare(layered(), [FORCE], absorbing=absorbing) < TOLERANCE


@pytest.mark.parametrize("absorbing", [("top",), sf2.core.EDGES])
@pytest.mark.parametrize("waves", ["P-SV", "SH"])
def test_a_top_that_absorbs_and_is_not_flat(absorbing, waves):
    source = {"x": 1111.0, "depth": 333.0, "force": 2.0} if waves == "SH" else FORCE
    mesh = bent(layered(), 12.0)
    assert compare(mesh, [source], waves=waves, absorbing=absorbing) < TOLERANCE


def test_sh_waves():
    source = {"x": 1111.0, "depth": 333.0, "force": 2.0}
    assert compare(layered(), [source], waves="SH") < TOLERANCE
