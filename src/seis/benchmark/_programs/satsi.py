"""Stress inversion: `stress_tensor` of one group and `stress_field` of a grid
of cells against the bootstrap, averages, SHmax and misfits of pySATSI 0.2.6,
on the same mechanisms, cells, damping and number of samples. Both draw the
samples from random numbers of their own. pySATSI runs in an environment of its
own (`VARIABLE`) and is timed there, with a process for each thread."""

from __future__ import annotations

import numpy as np
import pandas as pd

import seis.source.satsi as satsi
from seis._seis import common
from seis.benchmark._harness import Case
from seis.benchmark._programs import _python

TITLE = "Stress inversion"
SHORT = "pySATSI"
ORIGINAL = "pySATSI 0.2.6 (Python: NumPy, SciPy)"
ORIGINAL_THREADED = True
VARIABLE = "SEIS_PYSATSI_PYTHON"
VERSION = "0.2.6"
CASES = {
    "tensor": Case(
        "mechanisms", (30, 100, 300), quick=(30,), realistic=100, label="one stress"
    ),
    "field": Case("cells", (9, 25, 100), quick=(9,), realistic=25, label="cells"),
}
#: Samples, the one of the mechanisms as given included.
SAMPLES = {"tensor": 1000, "field": 100}
MECHANISMS_PER_CELL = 20
#: Of the squared differences between neighbours (pySATSI: its fourth root).
DAMPING = 1.0
PHI, NOISE = 0.5, 10.0
KEYS = ("strike", "dip", "rake")

_SCRIPT = """
import pandas as pd
import pySATSI  # puts its folder on the path
from functions import bootmech, fun, stress
from functions.default_params import p_dict as defaults


def prepare(given):
    table = pd.DataFrame(
        {
            "ddir": (given["strike"] + 90) % 360,
            "dip": given["dip"],
            "rake": given["rake"],
            "fault_plane_uncertainty": 0.0,
            "fault_probability": float(defaults["fracplane"]),
            "cluster_id": given["cell"],
        }
    )
    pairs = pd.DataFrame(given["pairs"], columns=["cluster_id1", "cluster_id2"])
    return table, pairs, {**defaults, **given["parameters"]}


def run(given):
    table, pairs, parameters = given
    samples, _ = bootmech.compute_boot(table.copy(), pairs, dict(parameters))
    mean = bootmech.uncert(samples, parameters)
    fun.calc_shmax_uncert(samples, mean, parameters)
    damping = parameters["damp_param"]
    stress.slickenside(table, pairs, damping, parameters, case="mech_misfit")
"""


def missing() -> str | None:
    return _python.missing(VARIABLE, "pySATSI", VERSION)


def mechanisms(rng, turn: float, n: int) -> list[np.ndarray]:
    """Strike, dip and rake of ``n`` random faults that slip along the shear
    traction of one stress, S1 north and S3 east turned by ``turn`` degrees
    about the vertical. `NOISE` (degrees) is on each angle."""
    a = np.radians(turn)
    s1, s2 = np.array([np.cos(a), np.sin(a), 0]), np.array([0.0, 0.0, 1.0])
    strike, dip = rng.uniform(0, 2 * np.pi, n), np.arccos(rng.uniform(0, 1, n))
    sin, cos, zero = np.sin, np.cos, np.zeros(n)
    # (Aki and Richards, 2002, equations 4.88 and 4.89: north, east, down)
    normal = np.stack([-sin(dip) * sin(strike), sin(dip) * cos(strike), -cos(dip)], 1)
    along = np.stack([cos(strike), sin(strike), zero], 1)
    up = np.stack([cos(dip) * sin(strike), -cos(dip) * cos(strike), -sin(dip)], 1)
    tensor = -(np.outer(s1, s1) + PHI * np.outer(s2, s2))  # tension positive
    traction = normal @ tensor
    rake = np.arctan2((traction * up).sum(1), (traction * along).sum(1))
    noise = rng.normal(0, NOISE, (3, n))
    return [
        (np.degrees(strike) + noise[0]) % 360,
        np.clip(np.degrees(dip) + noise[1], 1, 89),
        (np.degrees(rake) + noise[2] + 180) % 360 - 180,
    ]


def setup(case, size):
    """Strike, dip and rake, the cell of each mechanism, and the pairs of
    neighbours: a square of cells whose stress turns by 5 degrees from each
    to the next."""
    rng = np.random.default_rng(size)
    if case == "tensor":
        planes = mechanisms(rng, 30.0, size)
        return planes, np.zeros(size, dtype=int), np.empty((0, 2), dtype=int)
    side = round(size**0.5)
    number = np.arange(size).reshape(side, side)
    turns = 5.0 * np.add(*np.indices((side, side))).ravel()
    parts = [mechanisms(rng, turn, MECHANISMS_PER_CELL) for turn in turns]
    planes = [np.concatenate(p) for p in zip(*parts, strict=True)]
    rows = np.stack([number[:, :-1].ravel(), number[:, 1:].ravel()], 1)
    columns = np.stack([number[:-1].ravel(), number[1:].ravel()], 1)
    pairs = np.concatenate([rows, columns])
    return planes, np.repeat(np.arange(size), MECHANISMS_PER_CELL), pairs


def prepare(case, inputs, impl):
    """seis takes tables of events, which are made before the clock starts."""
    planes, cell, pairs = inputs
    ids = [f"event/{i}" for i in range(len(cell))]
    columns = {"event_id": ids, "resource_id": [f"mechanism/{i}" for i in ids]}
    both = (planes, common.auxiliary_plane(*planes))
    for k, angles in enumerate(both, 1):
        columns |= {f"{n}_{k}": a for n, a in zip(KEYS, angles, strict=True)}
    tables = {
        "events": pd.DataFrame({"event_id": ids}),
        "focal_mechanisms": pd.DataFrame(columns),
    }
    groups = dict(zip(ids, cell.tolist(), strict=True))
    return tables, groups, [tuple(p) for p in pairs.tolist()]


def run_seis(case, inputs, threads):
    tables, groups, pairs = inputs
    n_bootstrap = SAMPLES[case] - 1
    if case == "tensor":
        satsi.stress_tensor(tables, n_bootstrap=n_bootstrap)
    else:
        satsi.stress_field(
            tables,
            groups=groups,
            neighbors=pairs,
            damping=DAMPING,
            n_bootstrap=n_bootstrap,
        )


def original_inputs(case, inputs, threads) -> tuple[dict, dict]:
    """The arrays and the settings that pySATSI gets."""
    planes, cell, pairs = inputs
    arrays = dict(zip(KEYS, planes, strict=True)) | {"cell": cell, "pairs": pairs}
    parameters = {
        "nboot": SAMPLES[case],
        "damp_param": DAMPING**0.25 if case == "field" else 0.0,
        "num_cpus": threads,
    }
    return arrays, {"parameters": parameters}


def run_original_batch(case, inputs, threads, reps):
    arrays = original_inputs(case, inputs, threads)
    return _python.seconds(VARIABLE, _SCRIPT, *arrays, reps)
