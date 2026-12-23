"""
`seis.simulate.specfem2d` against exact solutions of a half-space
(`seis.test.line_source`), each before the first wave from an edge arrives.

The tolerances are errors of the method, for elements of two thirds of a
wavelength at the highest frequency: they fall when the elements shrink, which
`test_smaller_elements_are_better` checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import seis.simulate.specfem2d as sf2
from seis.core import velocity
from seis.test import line_source

VP, VS, RHO = 3464.0, 2000.0, 2300.0
FMAX, F0 = 10.0, 4.0
SOURCE = 3500.0
OFFSETS = np.array([500.0, 1000.0, 1500.0])
#: The first wave an edge sends back reaches a receiver after this time (s).
CLEAN = 1.6

MOMENT = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def simulated(source, receivers, *, per=1.5, **more):
    model = velocity.layered_model([0.0], [VP], [VS], density=[RHO])
    section = sf2.section(model, x=(0.0, 8000.0), bottom=4000.0)
    mesh = sf2.mesh(section, max_frequency=FMAX, elements_per_wavelength=per)
    return sf2.simulate(mesh, source, receivers, duration=CLEAN, **more)


def relative_times(patch) -> np.ndarray:
    time = patch.get_array("time")
    return (time - np.datetime64(0, "ns")) / np.timedelta64(1, "s")


def exact(patch, explosion, depth=0.0, pulse=line_source.ricker, source_depth=300.0):
    t = relative_times(patch)
    return line_source.half_space(
        OFFSETS,
        source_depth,
        depth,
        vp=VP,
        vs=VS,
        density=RHO,
        series=pulse(t, F0),
        step=t[1] - t[0],
        explosion=explosion,
        max_frequency=2.5 * FMAX,
    )


def misfit(got, want) -> float:
    """The largest relative difference (L2) of a receiver."""
    off = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    return float(off.max())


def table(depth=0.0) -> pd.DataFrame:
    return pd.DataFrame({"x": SOURCE + OFFSETS, "depth": depth})


def split(patch):
    """The channels up and along the section, one row for each receiver."""
    return patch.data[0::2], patch.data[1::2]


def test_the_sum_over_wavenumbers_is_garvins_solution():
    t = np.arange(-0.4, 1.6, 4e-3)
    keys = {"vp": VP, "vs": VS, "density": RHO}
    series = line_source.ricker(t, F0)
    ours = line_source.half_space(
        [800.0], 300.0, 0.0, **keys, series=series, step=4e-3, explosion=True,
        max_frequency=30.0,
    )  # fmt: skip
    closed = line_source.garvin(t, 800.0, 300.0, **keys, frequency=F0)
    for name in ("x", "up"):
        assert misfit(ours[name], closed[name][None]) < 1e-7


def test_garvins_solution_under_a_shallow_source():
    """Cagniard's path then passes close to the pole of the surface wave."""
    keys = {"vp": VP, "vs": VS, "density": RHO}
    t = np.arange(-0.4, 1.0, 4e-3)
    closed = line_source.garvin(t, 1000.0, 10.0, **keys, frequency=F0)
    ours = line_source.half_space(
        [1000.0], 10.0, 0.0, **keys, series=line_source.ricker(t, F0), step=4e-3,
        explosion=True, max_frequency=30.0,
    )  # fmt: skip
    for name in ("x", "up"):
        assert misfit(ours[name], closed[name][None]) < 1e-7
    # 1 m deep: the value of Gauss' rule with 6400 points
    shallow = line_source.garvin([0.58], 1000.0, 1.0, **keys, frequency=F0)["up"]
    np.testing.assert_allclose(shallow, 1.14468e-13, rtol=1e-5)


def test_an_integral_that_does_not_converge_is_an_error(monkeypatch):
    monkeypatch.setattr(line_source, "_CLOSE", 0.0)
    keys = {"vp": VP, "vs": VS, "density": RHO}
    with pytest.raises(ArithmeticError, match=r"the integral at 0.58 s has an error"):
        line_source.garvin([0.58], 1000.0, 1.0, **keys, frequency=F0)


@pytest.mark.parametrize("depth", [20.0, 300.0])
def test_lambs_solution_is_reciprocal_to_garvins(depth):
    """What an explosion moves the surface up is the change of volume that an
    upward force on the surface makes where the explosion was."""
    t = np.arange(-0.4, 1.6, 4e-3)
    keys = {
        "vp": VP, "vs": VS, "density": RHO, "series": line_source.ricker(t, F0),
        "step": 4e-3, "explosion": False, "max_frequency": 30.0,
    }  # fmt: skip
    x, h = [200.0, 1000.0], 0.5
    here, above, below = (
        line_source.half_space(x, 0.0, depth + by, **keys) for by in (0.0, -h, h)
    )
    volume = here["strain"] + (above["up"] - below["up"]) / (2 * h)
    for k in range(len(x)):
        up = line_source.garvin(
            t, x[k], depth, vp=VP, vs=VS, density=RHO, frequency=F0
        )["up"]
        assert misfit(volume[k][None], up[None]) < 1e-4


@pytest.mark.parametrize("depth", [1.0, 300.0])
def test_the_exact_sh_wave_is_a_sum_over_the_line(depth):
    """The waves of all points of the line, one after the other, and those of
    its mirror image."""
    t = np.arange(-0.4, 1.6, 4e-3)
    got = line_source.sh_half_space(
        [30.0, 1000.0], depth, 0.0, vs=VS, density=RHO,
        series=line_source.ricker(t, F0), step=4e-3,
    )  # fmt: skip
    # (the distance of a point is r times the cosh of this)
    at = np.linspace(0.0, 6.0, 40001)
    for k, x in enumerate((30.0, 1000.0)):
        late = t[::10, None] - np.hypot(x, depth) / VS * np.cosh(at)
        points = np.trapezoid(line_source.ricker(late, F0), at, axis=1)
        assert misfit(got[k][None, ::10], points[None] / (np.pi * RHO * VS**2)) < 1e-6


@pytest.mark.parametrize("depth", [0.0, 700.0])
@pytest.mark.parametrize("explosion", [True, False], ids=["garvin", "lamb"])
def test_p_sv_waves(explosion, depth):
    push = {"moment_tensor": MOMENT} if explosion else {"force": [0.0, 0.0, 1.0]}
    source = sf2.source(SOURCE, 300.0, frequency=F0, **push)
    patch = simulated(source, table(depth), quantity="displacement")
    up, along = split(patch)
    want = exact(patch, explosion, depth)
    both = np.concatenate([up, along], axis=1)
    assert misfit(both, np.concatenate([want["up"], want["x"]], axis=1)) < 0.02


def test_sh_waves():
    # x points east, so that y, across the section, is north
    source = sf2.source(SOURCE, 300.0, frequency=F0, force=[0.0, 1.0, 0.0])
    patch = simulated(source, table(), quantity="displacement", waves="SH")
    t = relative_times(patch)
    want = line_source.sh_half_space(
        OFFSETS, 300.0, 0.0, vs=VS, density=RHO, series=line_source.ricker(t, F0),
        step=t[1] - t[0],
    )  # fmt: skip
    assert misfit(patch.data, want) < 0.01


def test_smaller_elements_are_better():
    source = sf2.source(SOURCE, 300.0, frequency=F0, force=[0.0, 0.0, 1.0])
    errors = []
    for per in (1.0, 1.5, 3.0):
        patch = simulated(source, table(), per=per, quantity="displacement")
        errors.append(misfit(split(patch)[0], exact(patch, False)["up"]))
    assert errors[0] > 3 * errors[1] > 9 * errors[2]


def test_quantities_are_derivatives():
    source = sf2.source(SOURCE, 300.0, frequency=F0, force=[1.0, 0.0, 0.0])
    u, v, a = (
        simulated(source, table(), quantity=q, sampling_rate=200.0).data
        for q in ("displacement", "velocity", "acceleration")
    )
    assert misfit(np.gradient(u, 5e-3, axis=-1), v) < 0.01
    assert misfit(np.gradient(v, 5e-3, axis=-1), a) < 0.015


def test_strain_along_a_cable():
    source = sf2.source(SOURCE, 300.0, frequency=F0, moment_tensor=MOMENT)
    # each gauge has its middle at a receiver
    fibre = sf2.cable(
        [SOURCE + 495.0, SOURCE + 1510.0], 40.0, spacing=500.0, gauge_length=10.0
    )
    patch = simulated(source, fibre, quantity="strain")
    np.testing.assert_allclose(patch.get_array("x"), SOURCE + OFFSETS)
    assert misfit(patch.data, exact(patch, True, 40.0)["strain"]) < 0.03


def symmetric(rr, tt, pp, rt, rp, tp) -> np.ndarray:
    """A moment tensor's matrix for east, north and up."""
    return np.array([[pp, -tp, rp], [-tp, tt, -rt], [rp, -rt, rr]])


def test_a_moment_tensor_is_turned_into_the_section():
    """A section towards any azimuth sees what one towards east sees of the
    source turned the same way."""
    given = [1.0, 0.2, 0.7, 0.3, 0.4, -0.6]
    push = np.array([0.8, -0.5, 0.4])
    for azimuth in (0.0, 30.0, 205.0):
        a = np.radians(azimuth)
        # the parts along the section, 90 degrees anticlockwise of it, and up
        turn = np.array(
            [[np.sin(a), np.cos(a), 0], [-np.cos(a), np.sin(a), 0], [0, 0, 1.0]]
        )
        m = turn @ symmetric(*given) @ turn.T
        there = [m[2, 2], m[1, 1], m[0, 0], -m[1, 2], m[0, 2], -m[0, 1]]
        for waves in ("P-SV", "SH"):
            for here, east in (
                ({"moment_tensor": given}, {"moment_tensor": there}),
                ({"force": push}, {"force": turn @ push}),
            ):
                one = sf2.source(SOURCE, 300.0, **here)
                two = sf2.source(SOURCE, 300.0, **east)
                got = simulated(one, table(), azimuth=azimuth, waves=waves, per=1.0)
                want = simulated(two, table(), azimuth=90.0, waves=waves, per=1.0)
                assert misfit(got.data, want.data) < 1e-12


@pytest.mark.parametrize("part", range(6), ids=["rr", "tt", "pp", "rt", "rp", "tp"])
def test_a_moment_tensor_is_pairs_of_forces(part):
    """The original has no moment tensors for SH waves. In the matrix of
    `symmetric`, the part of row i and column j is a force along i with an arm
    along j."""
    tensor = np.eye(6)[part]
    if part == 1:
        with pytest.raises(ValueError, match="makes no"):  # nothing moves along x
            simulated(sf2.source(SOURCE, 300.0, moment_tensor=tensor), table())
        return
    arm = 1.0  # m
    pairs = []
    for i, j in np.argwhere(symmetric(*tensor)):
        if j != 1:  # (an arm across the section does nothing)
            for side in (0.5, -0.5):
                force = np.zeros(3)
                force[i] = np.sign(side) / arm * symmetric(*tensor)[i, j]
                x, up = side * arm * np.eye(3)[j][[0, 2]]
                # (well inside an element)
                pairs.append(sf2.source(SOURCE + 20 + x, 300.0 - up, force=force))
    waves = "SH" if part in (3, 5) else "P-SV"
    one = sf2.source(SOURCE + 20, 300.0, moment_tensor=tensor)
    got = simulated(one, table(), waves=waves).data
    assert misfit(got, simulated(pairs, table(), waves=waves).data) < 2e-4


@pytest.mark.parametrize("edge", ["left", "right", "bottom", "top"])
def test_each_edge_absorbs_and_the_others_reflect(edge):
    """Head-on waves: next to a section without the edge, one that absorbs
    changes the record by less than 5 % of what a free one does."""

    def record(far, absorbing, force):
        model = velocity.layered_model([-far], [VP], [VS], density=[RHO])
        section = sf2.section(model, x=(-far, 3000.0 + far), bottom=3000.0 + far)
        mesh = sf2.mesh(section, max_frequency=FMAX)
        source = sf2.source(1500.0, 1500.0, frequency=F0, force=force)
        way = {"left": (-1, 0), "right": (1, 0), "bottom": (0, 1), "top": (0, -1)}
        x, depth = (1500.0 + 900.0 * w for w in way[edge])
        receiver = pd.DataFrame({"x": [x], "depth": [depth]})
        keys = {"duration": 1.3, "absorbing": absorbing, "sampling_rate": 100.0}
        return sf2.simulate(mesh, source, receiver, **keys).data

    others = [e for e in sf2.core.EDGES if e != edge]
    for force in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        on = record(1500.0, sf2.core.EDGES, force)
        absorbed, free = (
            np.abs(record(0.0, edges, force) - on).max()
            for edges in (sf2.core.EDGES, others)
        )
        assert absorbed < 0.05 * free


def test_slanted_elements_get_shorter_steps():
    """Every second column of corners lies lower, so that elements 50 m wide are
    slanted by up to 73 degrees, though none of their sides is short."""
    x, depth = np.meshgrid(50.0 * np.arange(25), 50.0 * np.arange(17))
    by = np.linspace(163.0, 0.0, 17) * (np.arange(25) % 2)[:, None]
    depth = depth + by.T
    rock = pd.DataFrame({"vp": [3000.0], "vs": [1700.0], "density": [2300.0]})
    mesh = sf2.Mesh(x, depth, np.zeros((16, 24), int), rock, max_frequency=8.0)
    level = sf2.Mesh(
        *np.meshgrid(x[0], np.linspace(0, 800, 17)), mesh.material, rock, 8
    )
    assert mesh.check()["crossing_time"] < 0.5 * level.check()["crossing_time"]
    source = sf2.source(610.0, 500.0, force=[0.3, 0.0, 1.0])
    receivers = pd.DataFrame({"x": [260.0, 900.0], "depth": [400.0, 700.0]})
    peaks = [
        np.abs(sf2.simulate(m, source, receivers, duration=3.0).data).max()
        for m in (mesh, level)
    ]
    assert 0.3 < peaks[0] / peaks[1] < 3.0


def test_a_line_is_a_sum_of_points():
    """The point sources with which the about page compares a line."""
    t = np.arange(-0.4, 0.8, 4e-3)
    keys = {"vp": VP, "vs": VS, "density": RHO, "step": 4e-3, "max_frequency": 20.0}
    keys["series"] = line_source.ricker(t, F0)
    # points along the line up to where nothing arrives in time
    y = np.arange(-4500.0, 4500.0, 25.0)
    away = np.hypot(500.0, y)
    for explosion in (True, False):
        line = line_source.half_space([500.0], 300.0, 0.0, explosion=explosion, **keys)
        points = line_source.half_space(
            away, 300.0, 0.0, explosion=explosion, point=True, **keys
        )
        assert "strain" not in points
        up = 25.0 * points["up"].sum(axis=0)
        along = 25.0 * (points["x"] * (500.0 / away)[:, None]).sum(axis=0)
        assert misfit(up[None], line["up"]) < 1e-3
        assert misfit(along[None], line["x"]) < 1e-3
