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


def test_a_moment_tensor_is_turned_into_the_section():
    """The same couple, along sections in two directions."""
    here = sf2.source(SOURCE, 300.0, moment_tensor=[1.0, 0.2, 0.7, 0.0, 0.4, 0.0])
    # north takes the part of east (t is south), and north-up that of east-up
    there = sf2.source(SOURCE, 300.0, moment_tensor=[1.0, 0.7, 0.2, -0.4, 0.0, 0.0])
    a = simulated(here, table(), azimuth=90.0).data
    b = simulated(there, table(), azimuth=0.0).data
    assert misfit(b, a) < 1e-12
