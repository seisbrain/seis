"""Waves in a vertical section: `seis.simulate.specfem2d` against SPECFEM2D
on the same mesh with the same time steps: P-SV waves until 1 s after an explosion,
for sections of 10 to 60 rows of elements and twice as many columns."""

from __future__ import annotations

import numpy as np
import pandas as pd

import seis.simulate.specfem2d as sf2
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data
from seis.core import velocity
from seis.test.reference import specfem2d as reference
from seis.test.reference.specfem2d import core

TITLE = "Waves in a vertical section"
SHORT = "SPECFEM2D"
ORIGINAL = "SPECFEM2D 8.1.0 (Fortran), in double precision on one core"
CASES = {
    "simulate": Case("rows of elements", (10, 30, 60), quick=(10, 30), realistic=30)
}
DURATION = 1.0
FREQUENCY = 4.0
#: That of the time steps, so that seis records every step, as SPECFEM2D does.
SAMPLING_RATE = 700.0


def missing() -> str | None:
    return _data.missing_programs("xmeshfem2D", "xspecfem2D")


def setup(case, size):
    """Elements of 100 m, an explosion and 100 receivers at the surface."""
    model = velocity.layered_model([0.0], [3464.0], [2000.0], density=[2300.0])
    width = 200.0 * size
    section = sf2.section(model, x_min=0.0, x_max=width, depth_max=width / 2)
    mesh = sf2.mesh(section, frequency_max=10.0, elements_per_wavelength=2.0)
    source = sf2.source(
        width / 2, 300.0, moment_tensor=[1, 1, 1, 0, 0, 0], frequency=FREQUENCY
    )
    receivers = pd.DataFrame({"x": np.linspace(0.0, width, 100), "depth": 0.0})
    return mesh, source, receivers


def run_seis(case, inputs, threads):
    with timed((sf2.core._specfem2d, "simulate")) as engine:
        sf2.simulate(*inputs, duration=DURATION, sampling_rate=SAMPLING_RATE)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    mesh, source, receivers = inputs
    needs = sf2.requirements(*inputs, duration=DURATION, sampling_rate=SAMPLING_RATE)
    push = {"x": source.x, "depth": source.depth, "moment": (1.0, 1.0, 0.0)}
    with timed((core, "run_program")) as native:
        reference.seismograms(
            mesh,
            [push],
            receivers["x"],
            receivers["depth"],
            frequency=FREQUENCY,
            step=needs["time_step"],
            n_steps=needs["steps"],
            lead=(needs["steps"] - 1) * needs["time_step"] - DURATION,
            quantity="velocity",
        )
    return {"native": native[0]}
