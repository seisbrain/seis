"""
`seis.simulate.specfem2d` against SPECFEM2D 8.1.0 on the same meshes with the
same time steps (`seis.test.reference.specfem2d`).

Both do the same sums, in another order, so in double precision they differ
by rounding alone. That grows with the number of steps; it is 1e-14 to 1e-13
of the largest value in these runs, and `TOLERANCE` leaves it a factor of ten.
SPECFEM2D must be built with ``--enable-double-precision``
(``scripts/build_reference.sh`` does): in single precision it differs much more.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline
from shared import requires_reference

import seis.simulate.specfem2d as sf2
from seis.core import velocity
from seis.exceptions import ProgramError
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


def compare(
    mesh, sources, *, waves="P-SV", quantity="velocity", receivers=None, **more
):
    """The largest difference of a channel over the largest value, and the
    channels of seis."""
    if receivers is None:
        receivers = pd.DataFrame(
            {
                "x": [-450.0, 700.0, 1510.0, 3333.0],
                "depth": [30.0, 420.0, 990.0, 1900.0],
            }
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
    if quantity == "pressure":
        names = ("p",)
    want = np.stack([theirs[n][:, ::every] for n in names], axis=1)
    want = want.reshape(patch.shape)
    assert np.abs(want).max(axis=1).min() > 0
    return float(np.abs(patch.data - want).max() / np.abs(want).max())


def _push(s: dict, waves: str) -> dict:
    if waves == "SH":
        return {"force": [0.0, s["force"], 0.0]}
    if "explosion" in s:
        return {"moment_tensor": [s["explosion"]] * 3 + [0.0] * 3}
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


def sea(**quality) -> sf2.Mesh:
    """400 m of water over two layers of rock."""
    model = pd.DataFrame(
        {
            "depth": [0.0, 400.0, 1100.0],
            "vp": [1500.0, 3000.0, 4000.0],
            "vs": [0.0, 1700.0, 2300.0],
            "density": [1000.0, 2300.0, 2600.0],
            **quality,
        }
    )
    section = sf2.section(model, x=(-500.0, 3500.0), bottom=2000.0)
    return sf2.mesh(section, max_frequency=10.0)


SHOT = {"x": 1111.0, "depth": 133.0, "explosion": 1.0}
IN_WATER = pd.DataFrame({"x": [-450.0, 700.0, 1510.0], "depth": [30.0, 220.0, 390.0]})


@pytest.mark.parametrize("quantity", ["displacement", "velocity", "acceleration"])
@pytest.mark.parametrize(
    "source", [SHOT, FORCE | {"depth": 633.0}], ids=["shot", "force"]
)
def test_water_over_rock(source, quantity):
    assert compare(sea(), [source], quantity=quantity) < TOLERANCE


def test_pressure():
    off = compare(sea(), [SHOT], quantity="pressure", receivers=IN_WATER)
    assert off < TOLERANCE


def test_an_uneven_sea_floor():
    mesh = bent(sea(), 12.0)
    # (the surface of the water stays level)
    depth = np.vstack([0 * mesh.depth[:1], mesh.depth[1:]])
    mesh = sf2.Mesh(mesh.x, depth, mesh.material, mesh.materials, mesh.max_frequency)
    sources = [SHOT, FORCE | {"depth": 633.0}]
    in_rock = pd.DataFrame(
        {"x": [700.0, 1510.0, 3333.0], "depth": [520.0, 990.0, 1900.0]}
    )
    assert compare(mesh, sources, receivers=in_rock) < TOLERANCE
    off = compare(mesh, sources, receivers=IN_WATER, quantity="pressure")
    assert off < TOLERANCE
    # the motion of water is a gradient, for which SPECFEM2D interpolates the
    # derivatives of the coordinates, as for a moment tensor
    assert TOLERANCE < compare(mesh, sources, receivers=IN_WATER) < 2e-4


LOSS = {"qp": [np.inf, 60.0, 90.0], "qs": [np.inf, 30.0, 50.0]}


@pytest.mark.parametrize(
    "source", [FORCE | {"depth": 633.0}, SHOT], ids=["force", "shot"]
)
def test_attenuation_in_rock(source):
    assert compare(sea(**LOSS), [source]) < TOLERANCE


def test_the_original_has_no_attenuation_of_sh_waves():
    model = LAYERED.assign(qp=[80.0, 90.0, 100.0], qs=[30.0, 40.0, 50.0])
    section = sf2.section(model, x=(-500.0, 3500.0), bottom=2000.0)
    mesh = sf2.mesh(section, max_frequency=10.0)
    source = {"x": 1111.0, "depth": 333.0, "force": 2.0}
    with pytest.raises(ProgramError, match="P_SV flag"):
        compare(mesh, [source], waves="SH")


def test_attenuation_in_water(monkeypatch):
    """In water SPECFEM2D's attenuation has an error that falls with the time
    step, that of seis with its square (`test_pressure_in_water` compares
    with the exact solution). So the difference halves with the step."""
    mesh = sea(qp=[40.0, 60.0, 90.0], qs=[np.inf, 30.0, 50.0])
    off = []
    for courant in (0.2, 0.1, 0.05):
        monkeypatch.setattr(sf2.core, "COURANT", courant)
        off.append(compare(mesh, [SHOT], quantity="pressure", receivers=IN_WATER))
    assert 0.4 < off[1] / off[0] < 0.6 and 0.4 < off[2] / off[1] < 0.6


def test_topography_basin_and_tunnel():
    """The mesh of a hill, a slanted interface, a basin and a tunnel."""
    x = np.linspace(-500.0, 3500.0, 100)
    hill = pd.DataFrame(
        {"x": x, "depth": -90.0 * np.exp(-(((x - 900.0) / 300.0) ** 2))}
    )
    dip = pd.DataFrame({"x": [-500.0, 3500.0], "depth": [300.0, 600.0]})
    turn = np.linspace(0.0, 2 * np.pi, 60, endpoint=False)
    section = sf2.section(
        LAYERED, x=(-500.0, 3500.0), bottom=2000.0, surface=hill, interfaces={1: dip},
        bodies=[
            sf2.body([1500, 2000, 2400, 2900], [-10, 180, 150, -10], vp=1500, vs=800,
                     density=1800),
            sf2.body(1300 + 150 * np.cos(turn), 800 + 150 * np.sin(turn)),
        ],
    )  # fmt: skip
    mesh = sf2.mesh(section, max_frequency=10.0)
    assert set(np.unique(mesh.material)) == {-1, 0, 1, 2, 3}
    receivers = pd.DataFrame({"x": [-450.0, 900.0, 2200.0, 3333.0]})
    receivers["depth"] = mesh.surface(receivers["x"])
    receivers.loc[3, "depth"] += 700.0
    assert compare(mesh, [FORCE], receivers=receivers) < TOLERANCE
    source = {"x": 1111.0, "depth": 333.0, "force": 2.0}
    off = compare(mesh, [source], waves="SH", receivers=receivers)
    assert off < TOLERANCE


def test_an_example_of_the_original():
    """The model of ``simple_topography_and_also_a_simple_fluid_layer``, an
    example of SPECFEM2D: hills, a layer of water between rocks and a block of
    rock in it. Here each program has a mesh of its own, SPECFEM2D that of the
    example with elements half as wide and high, so they agree to the error of
    the two meshes."""
    lines = [
        [(0, 3000), (500, 3000), (1000, 3100), (1500, 3350), (2000, 3250),
         (2500, 3180), (3000, 3090), (5000, 3000)],
        [(0, 2000), (500, 2000), (1000, 1900), (1500, 1847), (2000, 1900),
         (2500, 2000), (3000, 2090), (3500, 2020), (5000, 2000)],
        [(0, 1000), (1500, 1100), (2000, 1180), (2500, 1200), (3000, 1220),
         (3500, 1170), (5000, 1100)],
    ]  # fmt: skip
    curves = []
    for line in lines:
        x, z = np.array(line, dtype=float).T
        slope = np.diff(z) / np.diff(x)
        ends = ((1, slope[0]), (1, slope[-1]))
        curves.append(CubicSpline(x, -z, bc_type=ends))
    rocks = pd.DataFrame(
        {
            "vp": [2500.0, 2700.0, 3000.0],
            "vs": [1443.375, 0.0, 1732.051],
            "density": [2200.0, 2500.0, 2700.0],
        }
    )
    soft = {"vp": 2200.0, "vs": 1343.375, "density": 2200.0}

    # the example's mesh: 160 columns, 40 rows in each layer
    x = np.linspace(0.0, 4000.0, 161)
    edges = np.array([*(c(x) for c in curves), 0 * x])
    part = np.arange(40)[:, None] / 40
    rows = [a + part * (b - a) for a, b in itertools.pairwise(edges)]
    material = np.repeat([0, 1, 2], 40)[:, None] * np.ones(160, dtype=int)
    material[40:80, 118:140] = 3  # x = 2950 to 3500 m
    table = pd.concat([rocks, pd.DataFrame([soft])], ignore_index=True)
    table = table.assign(qp=np.inf, qs=np.inf)
    depth = np.vstack([*rows, edges[-1:]])
    theirs = sf2.Mesh(np.tile(x, (121, 1)), depth, material, table, 20.0)

    fine = np.linspace(0.0, 4000.0, 801)
    top, *inner = (pd.DataFrame({"x": fine, "depth": c(fine)}) for c in curves)
    wall = np.linspace(2950.0, 3500.0, 111)
    outline = [*curves[1](wall), *curves[2](wall[::-1])]
    section = sf2.section(
        rocks.assign(depth=[-3000.0, -2000.0, -1100.0]),
        x=(0.0, 4000.0),
        bottom=0.0,
        surface=top,
        interfaces=dict(enumerate(inner, 1)),
        bodies=[sf2.body([*wall, *wall[::-1]], outline, **soft)],
    )
    ours = sf2.mesh(section, max_frequency=25.0)
    # on the ground, and down a hole but for the source and the water's edge
    receivers = pd.DataFrame({"x": [*np.linspace(300.0, 3700.0, 11), *[2500.0] * 7]})
    hole = [-2250.0, -1750.0, -1500.0, -1000.0, -750.0, -500.0, -250.0]
    ground = receivers["x"][:11]
    receivers["depth"] = [*ours.surface(ground), *hole]
    shot = sf2.source(2500.0, -2500.0, force=[0, 0, 1e10], frequency=10.0)
    patch = sf2.simulate(
        ours, shot, receivers, duration=1.5, quantity="displacement", sampling_rate=1000
    )
    start = patch.get_array("time")[0] - np.datetime64(0, "ns")
    want = reference.seismograms(
        theirs,
        [{"x": 2500.0, "depth": -2500.0, "force": (0.0, 1e10)}],
        receivers["x"],
        [*theirs.surface(ground), *hole],
        frequency=10.0,
        step=5e-4,
        n_steps=2 * patch.shape[1] - 1,
        lead=-start / np.timedelta64(1, "s"),
    )
    want = np.stack([want["z"], want["x"]], axis=1)[:, :, ::2]
    off = np.linalg.norm(patch.data.reshape(want.shape) - want, axis=(1, 2))
    off /= np.linalg.norm(want, axis=(1, 2))
    # 0.12 to 0.43 %, about what the guide states for one mesh at this distance
    assert off.max() < 0.01
