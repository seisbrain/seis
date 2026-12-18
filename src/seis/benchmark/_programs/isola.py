"""ISOLA: `moment_tensors_arrays` against ``isola_nocova`` of ISOLA-BaBoo
2024 on the same records and elementary seismograms: 12 stations of 1024
samples, a deviatoric tensor, 15 time shifts, no uncertainty, more and
more trial sources (ISOLA reads at most 51)."""

from __future__ import annotations

import numpy as np

import seis.source.isola as isola
import seis.test.reference.isola.core as reference
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data

TITLE = "ISOLA"
SHORT = "ISOLA"
ORIGINAL = "ISOLA-BaBoo 2024 isola_nocova (Fortran)"
CASES = {
    "moment_tensors": Case("trial sources", (5, 20, 51), quick=(5, 20), realistic=20),
}
N_STATIONS = 12
SAMPLES = 1024
DT = 0.3
SHIFTS = 7
BAND = (0.03, 0.08)


def missing() -> str | None:
    return _data.missing_programs("isola_nocova")


def setup(case, size):
    """Elementary seismograms of Gaussian pulses at ``size`` trial
    sources, and the noisy records of a tensor at the middle one."""
    rng = np.random.default_rng(0)
    t = np.arange(SAMPLES)
    shape = (size, N_STATIONS, 3, 6, 1)
    centre = rng.uniform(0.2, 0.6, shape) * SAMPLES
    width = rng.uniform(8.0, 30.0, shape)
    g = rng.normal(size=shape) * np.exp(-0.5 * ((t - centre) / width) ** 2) * 1e-15
    m = 1e15 * np.array([0.8, -0.3, -0.5, 0.4, -0.2, 0.6])
    data = np.einsum("scet,e->sct", g[size // 2], m)
    data = data + 0.05 * np.abs(data).max() * rng.standard_normal(data.shape)
    return data, g


def run_seis(case, inputs, threads):
    data, g = inputs
    with timed((isola.core._isola, "moment_tensors")) as engine:
        isola.moment_tensors_arrays(
            data,
            g,
            sampling_rate=1 / DT,
            freq_min=BAND[0],
            freq_max=BAND[1],
            mode="deviatoric",
            time_shift_min=-SHIFTS * DT,
            time_shift_max=SHIFTS * DT,
            n_samples=0,
            n_bootstrap=0,
        )
    return {"engine": engine[0]}


def run_original(case, inputs, threads):
    data, g = inputs
    with timed((reference, "run_program")) as native:
        reference.invert(
            data,
            g,
            dt=DT,
            freq_min=BAND[0],
            freq_max=BAND[1],
            mode="deviatoric",
            shift_first=-SHIFTS,
            shift_last=SHIFTS,
        )
    return {"native": native[0]}
