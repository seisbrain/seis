"""Surface waves: `seis.surface` against srfdis96 and srfdrr96 of Computer
Programs in Seismology: up to 5 modes of Rayleigh waves at 50 periods from 2 to 60
s, in crusts of 5 to 50 layers.

``dispersion`` is the phase velocities (seis gives the group velocities with
them), ``sensitivity`` both velocities with their derivatives to each layer,
which the originals take from two searches at periods 1 % apart."""

from __future__ import annotations

import numpy as np
import pandas as pd

import seis.test.reference.surface.core as reference
from seis import surface
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data
from seis.test.reference._workdir import working_directory

TITLE = "Surface-wave dispersion"
SHORT = "srfdis96"
SHORT_BY_CASE = {"sensitivity": "srfdis96 + srfdrr96"}
ORIGINAL = "Computer Programs in Seismology 3.30 srfdis96, srfdrr96 (Fortran)"
CASES = {
    "dispersion": Case(
        "layers", (5, 20, 50), quick=(5, 20), realistic=20, label="velocities"
    ),
    "sensitivity": Case(
        "layers", (5, 20, 50), quick=(5, 20), realistic=20, label="derivatives"
    ),
}
MODES = 5
PERIODS = np.geomspace(2.0, 60.0, 50)


def missing() -> str | None:
    return _data.missing_programs("srfdis96", "srfdrr96")


def setup(case, size):
    """A crust and upper mantle whose velocities rise with depth."""
    top = 1000.0 * np.linspace(0.0, 60.0, size)
    vs = 2500.0 + 2000.0 * (top / top[-1]) ** 0.5
    return pd.DataFrame(
        {"depth_min": top, "vp": 1.75 * vs, "vs": vs, "density": 1700.0 + 0.35 * vs}
    )


def run_seis(case, inputs, threads):
    with timed((surface.core._surface, case)) as engine:
        getattr(surface, case)(inputs, PERIODS, n_modes=MODES)
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    # (the public wrapper of the derivatives makes a second run, for phase
    # velocities at the periods themselves)
    group = case == "sensitivity"
    args = (inputs, PERIODS, "rayleigh", MODES, False, (5.0, 0.005), group, None)
    with timed((reference, "run_program")) as native, working_directory(None) as wd:
        n_layers, modes = reference._modes(wd, *args)
        if group:
            shape = (MODES, len(PERIODS))
            reference._partials(wd, "rayleigh", n_layers, modes, shape, True, None)
    return {"native": native[0]}
