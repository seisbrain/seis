"""Mechanisms of a known stress, and pySATSI in an environment of its own."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from seis._seis import common
from seis._seis import satsi as _satsi
from shared import Draws

from seis.core import EventTables

#: The environment variable naming the Python that has pySATSI, which needs
#: numpy below 2.
PYSATSI_VARIABLE = "SEIS_PYSATSI_PYTHON"
PYSATSI_VERSION = "0.2.6"


class SatsiDraws(Draws):
    def column(self, n, low, high):
        values = [self.real(low, high) for _ in range(n)]
        if n and self.integer(0, 9) == 0:
            values[0] = self.choice([np.nan, np.inf, -1e300])
        return np.array(values)


def directions(azimuth, plunge) -> np.ndarray:
    """Unit vectors (north, east, down) of axes, one per row."""
    a, p = np.radians(azimuth), np.radians(plunge)
    return np.stack([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)], -1)


def apart(a, b) -> np.ndarray:
    """The angles (degrees) between axes, given as unit vectors."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def random_axes(rng) -> np.ndarray:
    """S1, S2 and S3 (rows) in random directions."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q.T


def _turned(rng, vectors, degrees):
    """Pairs of vectors (n, 2, 3), each pair turned at random."""
    w = np.radians(degrees) * rng.normal(size=(len(vectors), 1, 3))
    angle = np.linalg.norm(w, axis=-1, keepdims=True)
    axis = np.divide(w, angle, out=np.zeros_like(w), where=angle > 0)
    along = (axis * vectors).sum(-1, keepdims=True)
    return (
        vectors * np.cos(angle)
        + np.cross(axis, vectors) * np.sin(angle)
        + axis * along * (1 - np.cos(angle))
    )


def _planes(normal, slip):
    """Strike, dip and rake of unit normals and slips (Aki & Richards, 2002,
    equations 4.83 to 4.89)."""
    sign = np.where(normal[:, 2:] > 0, -1.0, 1.0)
    normal, slip = normal * sign, slip * sign
    strike = np.arctan2(-normal[:, 0], normal[:, 1])
    dip = np.arccos(np.clip(-normal[:, 2], -1, 1))
    along = slip[:, 0] * np.cos(strike) + slip[:, 1] * np.sin(strike)
    rake = np.arctan2(-slip[:, 2] / np.sin(dip), along)
    return np.degrees(strike) % 360, np.degrees(dip), np.degrees(rake)


def instability(axes, phi, normals, friction=0.6):
    """Vavryčuk's (2014) fault instability, by his equations 16 to 18: a
    stress of 1, ``1 - 2 R`` and -1 (``R = 1 - phi``) along ``axes``."""
    n = normals @ axes.T
    middle = 2 * phi - 1
    sigma = n[:, 0] ** 2 + middle * n[:, 1] ** 2 - n[:, 2] ** 2
    total = n[:, 0] ** 2 + middle**2 * n[:, 1] ** 2 + n[:, 2] ** 2
    tau = np.sqrt(np.maximum(total - sigma**2, 0))
    return (tau - friction * (sigma - 1)) / (friction + np.hypot(1, friction))


def mechanisms(
    rng, axes, phi, n, *, noise=5.0, swap=0.0, min_instability=0.0, normals=None
):
    """
    ``n`` faults that slip along the shear traction of the stress with these
    ``axes`` (rows S1, S2, S3) and ``phi``: strike, dip and rake of a nodal
    plane, and which are the auxiliary plane (a share ``swap``). The planes
    are random ones of at least ``min_instability``, or ``normals``; each
    mechanism is then turned at random by ``noise`` degrees about each axis.
    """
    while normals is None or len(normals) < n:
        new = rng.normal(size=(10 * n, 3))
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        new = new[instability(axes, phi, new) >= min_instability]
        normals = new if normals is None else np.vstack([normals, new])
    normals = normals[:n]
    tensor = -axes.T @ np.diag([1.0, phi, 0.0]) @ axes  # tension positive
    traction = normals @ tensor
    shear = traction - (traction * normals).sum(1, keepdims=True) * normals
    slip = shear / np.linalg.norm(shear, axis=1, keepdims=True)
    pairs = _turned(rng, np.stack([normals, slip], axis=1), noise)
    strike, dip, rake = _planes(pairs[:, 0], pairs[:, 1])
    swapped = rng.random(n) < swap
    other = common.auxiliary_plane(strike, dip, rake)
    first = np.stack([strike, dip, rake])
    given = np.where(swapped, np.stack(other), first)
    return *given, swapped


def tables(strike, dip, rake, **columns) -> EventTables:
    """Event tables with one focal mechanism per event."""
    ids = [f"event/{i}" for i in range(len(strike))]
    second = common.auxiliary_plane(strike, dip, rake)
    rows = {
        "event_id": ids,
        "resource_id": [f"mechanism/{i}" for i in range(len(strike))],
        "strike_1": strike,
        "dip_1": dip,
        "rake_1": rake,
        "strike_2": second[0],
        "dip_2": second[1],
        "rake_2": second[2],
    }
    return EventTables(
        events=pd.DataFrame({"event_id": ids}),
        focal_mechanisms=pd.DataFrame(rows | columns),
    )


def stress(strike, dip, rake, **params) -> dict:
    """The stress of arrays, with the ``planes`` and the ``samples``."""
    return _satsi.stress_tensor(strike, dip, rake, samples=True, **params)


def turned(axes, degrees):
    """Axes turned about the vertical, clockwise seen from above."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return axes @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def field(sizes, turn, *, seed=0, phi=0.5, normals=None, **kwargs):
    """
    ``sizes`` mechanisms in groups whose stress is turned by ``turn`` degrees
    from each to the next: the axes of each group, the planes, and the group
    of each mechanism. The faults of the groups in ``normals`` have that
    normal.
    """
    rng = np.random.default_rng(seed)
    first = random_axes(rng)
    truth = [turned(first, turn * g) for g in range(len(sizes))]
    options, parts = {"noise": 10.0, "swap": 0.5} | kwargs, []
    for g, (axes, n) in enumerate(zip(truth, sizes, strict=True)):
        known = np.tile(normals[g], (n, 1)) if g in (normals or {}) else None
        if n:
            parts.append(mechanisms(rng, axes, phi, n, normals=known, **options)[:3])
    planes = [np.concatenate(p) for p in zip(*parts, strict=True)]
    return np.array(truth), planes, np.repeat(np.arange(len(sizes)), sizes)


def labels(group) -> dict:
    """The groups of the events of `tables()`, by event id."""
    return {f"event/{i}": g for i, g in enumerate(group)}


def chain(n) -> list:
    """Groups one after the other as neighbours."""
    return [(g, g + 1) for g in range(n - 1)]


def have_pysatsi() -> bool:
    """Whether ``SEIS_PYSATSI_PYTHON`` runs pySATSI of the version compared."""
    python = os.environ.get(PYSATSI_VARIABLE)
    if not python:
        return False
    code = "import importlib.metadata as m; print(m.version('pysatsi'))"
    run = subprocess.run([python, "-c", code], capture_output=True, text=True)
    return run.stdout.strip() == PYSATSI_VERSION


#: Runs pySATSI on the jobs of `pysatsi()`, with the Python of its own
#: environment. It takes the steps of pySATSI's main program after the
#: mechanisms are read: the bootstrap (and the iterations over the nodal
#: planes), the averages with their uncertainties, SHmax, and the misfit of
#: the mechanisms. A job with a ``cell`` for each mechanism is one inversion
#: of a damped field: pySATSI's (``own``), and with two changes
#: (``frobenius``): seis's squared differences between the ``pairs`` of cells,
#: which pySATSI takes as the matrix ``D`` (the six elements of the tensor, the
#: three beside the diagonal twice), and its solver LSMR run to the end, which
#: it stops at a relative error of 1e-6.
_PYSATSI = """
import contextlib
import functools
import io
import json
import sys

import numpy as np
import pandas as pd
import pySATSI  # puts its folder on the path
from functions import bootmech, fun, stress
from functions.default_params import p_dict as defaults
from scipy import sparse

#: Decimals of pySATSI's results, which it rounds to 1 (angles) and 6.
PRECISION = 13


def job(given):
    parameters = {
        **defaults,
        "angle_precision": PRECISION,
        "vector_precision": PRECISION,
        "damp_param": 0.0,
        **json.loads(str(given["parameters"])),
    }
    parameters["friction"] = np.asarray(parameters["friction"])
    table = pd.DataFrame(
        {
            "ddir": (given["strike"] + 90) % 360,
            "dip": given["dip"],
            "rake": given["rake"],
            "fault_plane_uncertainty": 0.0,
            "fault_probability": float(parameters["fracplane"]),
            "cluster_id": 0,
        }
    )
    damp = pd.DataFrame(columns=["cluster_id1", "cluster_id2"])
    samples, _ = bootmech.compute_boot(table, damp, parameters)
    mean = bootmech.uncert(samples, parameters)
    mean = fun.calc_shmax_uncert(samples, mean, parameters)
    # without cluster_id, as it sorts by it, which reorders equal values
    given = table.drop(columns="cluster_id")
    misfit, _ = stress.slickenside(given, damp, 0.0, parameters, case="mech_misfit")
    out = {f"samples_{c}": samples[c] for c in samples if c != "cluster_id"}
    out |= {f"mean_{c}": mean[c] for c in mean if c != "cluster_id"}
    return out | {
        "misfit_angle": misfit,
        "fault_probability": table["fault_probability"],
    }


def field(given):
    parameters = {**defaults, "vector_precision": PRECISION}
    parameters["report_empty_clusters"] = True
    damping = float(json.loads(str(given["parameters"]))["damp_param"])
    planes = {name: given[name] for name in ("dip", "rake")}
    planes |= {"ddir": (given["strike"] + 90) % 360, "cluster_id": given["cell"]}
    pairs = given["pairs"]
    damp = pd.DataFrame(pairs, columns=["cluster_id1", "cluster_id2"])
    job = pd.DataFrame(planes), damp, damping, parameters
    own = stress.slickenside(*job)
    G, D, slick = stress.slickenside(*job, case="slick")
    rows = np.arange(len(pairs))
    apart = np.zeros((len(pairs), pairs.max() + 1))
    apart[rows, pairs[:, 0]], apart[rows, pairs[:, 1]] = 1, -1
    r = np.sqrt(2)  # the unknowns are xx, xy, xz, yy, yz; zz is -(xx + yy)
    size = np.diag([1, r, r, 1, r])
    size = np.vstack([size, [1, 0, 0, 1, 0]])
    D = sparse.csr_array(np.kron(apart, size))
    lsmr = sparse.linalg.lsmr
    options = {"atol": 1e-14, "btol": 1e-14, "conlim": 0, "maxiter": 100_000}
    sparse.linalg.lsmr = functools.partial(lsmr, **options)
    frobenius = stress.slickenside(*job, G=G, D=D, slick=slick)
    sparse.linalg.lsmr = lsmr
    names = ["st00", "st01", "st02", "st11", "st12", "st22"]
    return {"own": own[names], "frobenius": frobenius[names]}


folder, count = sys.argv[1], int(sys.argv[2])
for k in range(count):
    with (
        np.load(f"{folder}/in{k}.npz") as given,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        result = field(given) if "cell" in given else job(given)
    arrays = {name: np.asarray(v, dtype=float) for name, v in result.items()}
    np.savez(f"{folder}/out{k}.npz", **arrays)
"""


def pysatsi(jobs) -> list[dict]:
    """
    Run pySATSI on ``jobs``, each a dict of ``strike``, ``dip``, ``rake`` and
    pySATSI's parameters by its own names, without its rounding, and for a
    damped field ``cell`` and ``pairs``. Returns, per job, the arrays that
    `_PYSATSI` lists.
    """
    with tempfile.TemporaryDirectory(prefix="seis-pysatsi-") as tmp:
        root = Path(tmp)
        for k, job in enumerate(jobs):
            names = ("strike", "dip", "rake", "cell", "pairs")
            planes = {key: job[key] for key in names if key in job}
            parameters = {k: v for k, v in job.items() if k not in planes}
            np.savez(root / f"in{k}.npz", **planes, parameters=json.dumps(parameters))
        python = os.environ[PYSATSI_VARIABLE]
        command = [python, "-c", _PYSATSI, str(root), str(len(jobs))]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"pySATSI failed:\n{run.stderr[-3000:]}")
        out = []
        for k in range(len(jobs)):
            with np.load(root / f"out{k}.npz") as arrays:
                out.append({name: arrays[name] for name in arrays.files})
        return out
