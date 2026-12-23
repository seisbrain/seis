"""Helpers of the ``seis.catalog`` tests: catalogs of known b-value, known
sequences and known faults, and the reference implementations SeismoStats,
CLUSTER2000, bruces, hypo_fault_imaging and FaultNVC."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from seis.test.reference._programs import run_program

#: The variable that names the Python of an environment with SeismoStats 1.0.1.
SEISMOSTATS_VARIABLE = "SEIS_SEISMOSTATS_PYTHON"
#: The variable that names the Python of an environment with bruces 0.5.0 and
#: scikit-learn.
BRUCES_VARIABLE = "SEIS_BRUCES_PYTHON"
#: The variable that names the Python of an environment for hypo_fault_imaging
#: 0.1.1, whose release is unpacked in the environment's folder.
FAULT_IMAGING_VARIABLE = "SEIS_FAULT_IMAGING_PYTHON"
#: The variable that names the Python of an environment for FaultNVC 0.2.0,
#: whose release is unpacked in the environment's folder.
FAULTNVC_VARIABLE = "SEIS_FAULTNVC_PYTHON"

LN10 = np.log(10.0)


def sample(rng, n: int, b: float = 1.0, lowest: float = 0.95) -> np.ndarray:
    """``n`` magnitudes from ``lowest`` up that follow the
    Gutenberg-Richter law of slope ``b``."""
    return lowest + rng.exponential(1 / (b * LN10), n)


def rounded(magnitudes, magnitude_bin: float) -> np.ndarray:
    """The magnitudes rounded to ``magnitude_bin`` (0: as they are)."""
    if not magnitude_bin:
        return magnitudes
    return np.round(np.round(magnitudes / magnitude_bin) * magnitude_bin, 9)


def event_table(magnitudes, minutes=None) -> dict[str, pd.DataFrame]:
    """A catalog (a mapping of tables) of events ``minutes`` after 2024
    begins, one a minute by default."""
    n = len(magnitudes)
    minutes = np.arange(n) if minutes is None else minutes
    columns = {
        "event_id": [f"event {i}" for i in range(n)],
        "time": pd.Timestamp("2024-01-01") + pd.to_timedelta(minutes, "min"),
        "latitude": np.zeros(n),
        "longitude": np.zeros(n),
        "magnitude": magnitudes,
    }
    return {"events": pd.DataFrame(columns)}


def sequences(seed: int, n_mainshocks: int = 600, days: float = 3000.0):
    """An event table of main shocks at random places and times and their
    aftershocks, and the main shock (a row) each event belongs to. Rows are
    in the order of time, and no two magnitudes are equal."""
    rng = np.random.default_rng(seed)
    n = n_mainshocks
    main = {
        "day": rng.uniform(0, days, n),
        "north": rng.uniform(-200, 200, n),  # km
        "east": rng.uniform(-200, 200, n),
        "magnitude": 2.0 + rng.exponential(1 / LN10, n),
        "of": np.arange(n),
    }
    of = np.repeat(np.arange(n), rng.poisson(0.5 * 10 ** (main["magnitude"] - 2.5)))
    size = 0.02 * 10 ** (0.45 * main["magnitude"][of])  # km
    away = size * rng.exponential(1.0, len(of))
    angle = rng.uniform(0, 2 * np.pi, len(of))
    # Omori's law, from 15 minutes to 30 days
    day = main["day"][of] + 0.01 * (3000 ** rng.uniform(0, 1, len(of)))
    after = {
        "day": day,
        "north": main["north"][of] + away * np.cos(angle),
        "east": main["east"][of] + away * np.sin(angle),
        "magnitude": 2.0 + (main["magnitude"][of] - 2.0) * rng.uniform(0, 0.8, len(of)),
        "of": of,
    }
    rows = pd.concat([pd.DataFrame(main), pd.DataFrame(after)], ignore_index=True)
    order = np.argsort(rows["day"].to_numpy())
    rank = np.argsort(order)
    rows = rows.iloc[order].reset_index(drop=True)
    kilometres = 111.19
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(len(rows))],
            "time": pd.Timestamp("2001-02-03") + pd.to_timedelta(rows["day"], "D"),
            "latitude": rows["north"] / kilometres,
            "longitude": (rows["east"] / kilometres) % 360 - 180,
            "depth": 1000.0 * rng.uniform(3, 9, len(rows)),
            "magnitude": rows["magnitude"],
        }
    )
    return events, rank[rows["of"].to_numpy()]


def normal(strike, dip) -> np.ndarray:
    """The upward normals (north, east, up) of planes, shape ``(n, 3)``."""
    strike, dip = np.radians(strike), np.radians(dip)
    level = [-np.sin(dip) * np.sin(strike), np.sin(dip) * np.cos(strike)]
    return np.stack([*level, np.broadcast_to(np.cos(dip), strike.shape)], axis=-1)


def angle(one, other) -> np.ndarray:
    """The angles (degrees) between planes given by their unit normals."""
    away = np.linalg.norm(np.cross(one, other), axis=-1)
    return np.degrees(np.arctan2(away, np.abs(np.sum(one * other, axis=-1))))


def on_fault(rng, n: int, strike: float, dip: float, half: float) -> np.ndarray:
    """``n`` random points (north, east, up, in m) of a fault, up to ``half``
    from its middle along the strike and the dip."""
    s, d = np.radians(strike), np.radians(dip)
    along = np.array([np.cos(s), np.sin(s), 0.0])
    down = np.array([-np.sin(s) * np.cos(d), np.cos(s) * np.cos(d), -np.sin(d)])
    a, b = rng.uniform(-half, half, (2, n, 1))
    return a * along + b * down


def located(offsets, latitude=46.0, longitude=7.4, depth=5000.0, **columns):
    """An event table with a row for each of ``offsets`` (north, east, up, in
    m) from a place, a second apart. Lengths are those of WGS84."""
    north, east, up = np.transpose(offsets)
    sin, cos = np.sin(np.radians(latitude)), np.cos(np.radians(latitude))
    w = 1 - 0.00669437999014 * sin**2
    meridian = 6378137.0 * (1 - 0.00669437999014) / w**1.5 - depth
    parallel = (6378137.0 / np.sqrt(w) - depth) * cos
    n = len(north)
    return pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(n)],
            "time": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), "s"),
            "latitude": latitude + np.degrees(north / meridian),
            "longitude": longitude + np.degrees(east / parallel),
            "depth": depth - up,
            **columns,
        }
    )


def have_python(variable: str) -> bool:
    """Whether the environment variable names a file."""
    return Path(os.environ.get(variable, "")).is_file()


#: SeismoStats is AGPL-3, so it runs in a process of its own.
_SEISMOSTATS = """
import json, sys, warnings
sys.tracebacklimit = 0
import numpy as np
from seismostats.analysis import (
    BPositiveBValueEstimator, ClassicAValueEstimator, ClassicBValueEstimator,
    estimate_mc_b_stability, estimate_mc_maxc)

warnings.simplefilter("ignore")
out = []
for case in json.load(sys.stdin):
    m, bin_, mc = np.array(case["magnitudes"]), case["magnitude_bin"], case["mc"]
    b, a, plus = (
        ClassicBValueEstimator(), ClassicAValueEstimator(), BPositiveBValueEstimator()
    )
    b.calculate(m, mc=mc, delta_m=bin_)
    result = {"b": float(b.b_value), "b_std": float(b.std), "n": int(b.n)}
    a.calculate(m, mc=mc, delta_m=bin_, m_ref=0.0, b_value=b.b_value)
    result["a"] = float(a.a_value)
    plus.calculate(m, mc=float(m.min()), delta_m=bin_, dmc=case["dmc"])
    result |= {"plus": float(plus.b_value), "plus_std": float(plus.std)}
    result["plus_n"] = int(plus.n)
    if bin_:
        result["maxc"] = float(estimate_mc_maxc(m, fmd_bin=bin_)[0])
    if 0 < bin_ <= 0.2:  # (at least two cutoffs in its range of 0.5)
        mc, info = estimate_mc_b_stability(m, delta_m=bin_, stop_when_passed=False)
        result["stability"] = None if mc is None else float(mc)
        result["cutoffs"] = [float(x) for x in info["mcs_tested"]]
        result["instability"] = [float(x) for x in info["diff_bs"]]
    out.append(result)
print(json.dumps(out))
"""


def seismostats(cases: list[dict]) -> list[dict]:
    """SeismoStats's results for ``cases`` of ``magnitudes``,
    ``magnitude_bin``, ``mc`` and ``dmc`` (its smallest difference)."""
    given = [{**c, "magnitudes": list(c["magnitudes"])} for c in cases]
    return _run_elsewhere(SEISMOSTATS_VARIABLE, _SEISMOSTATS, given)


def _run_elsewhere(variable: str, script: str, given):
    """What ``script`` prints last, read as JSON, after the Python that
    ``variable`` names has run it on ``given``."""
    run = subprocess.run(
        [os.environ[variable], "-c", script],
        input=json.dumps(given),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    return json.loads(run.stdout.splitlines()[-1])  # (it prints lines of its own)


def cluster2000(events: pd.DataFrame, radius_factor: int) -> np.ndarray:
    """The cluster of each event (0: none) by CLUSTER2000 without location
    errors. It reads whole minutes of one year, hundredths of a minute of
    northern latitude and western longitude, and hundredths of a kilometre
    and of a magnitude, all of which ``events`` must have."""
    lines = []
    for e in events.itertuples():
        north, west = round(e.latitude * 6000), round(-e.longitude * 6000)
        line = f"{e.time:%Y%m%d%H%M}   0"
        line += (
            f"{north // 6000:2d}N{north % 6000:4d}{west // 6000:3d} {west % 6000:4d}"
        )
        line += f"{round(e.depth / 10):5d}"
        lines.append(f"{line:85}   0   0".ljust(147) + f"{round(e.magnitude * 100):3d}")
    # HYPOINVERSE-2000 format, all years, magnitudes from 0 on
    answers = ["events.arc", "2", "0 99", "0", str(radius_factor), "1"]
    with tempfile.TemporaryDirectory() as cwd:
        Path(cwd, "events.arc").write_text("\n".join(lines) + "\n")
        run_program("cluster2000x", cwd=cwd, stdin="\n".join(answers) + "\n")
        lines = Path(cwd, "cluster.ano").read_text(errors="replace").splitlines()
    assert len(lines) == len(events)
    return np.array([int(line[136:-4]) for line in lines])


_BRUCES = """
import json, sys, warnings
sys.tracebacklimit = 0
import numpy as np
import bruces
from sklearn.mixture import GaussianMixture

warnings.simplefilter("ignore")
given = json.load(sys.stdin)
d, w = given.pop("fractal_dimension"), given.pop("b_value")
time = np.array(given.pop("time"), dtype="datetime64[ms]")
catalog = bruces.Catalog(time, **{k: np.array(v) for k, v in given.items()})
time, distance = catalog.time_space_distances(d=d, w=w, return_logs=False)
x = np.log10(time * distance)[1:, None]
mixture = GaussianMixture(2, tol=1e-9, max_iter=10_000, random_state=0).fit(x)
low, high = sorted(mixture.means_[:, 0])
between = np.linspace(low, high, 100_001)
of = mixture.predict(between[:, None])
print(json.dumps({
    "threshold": 10 ** between[np.argmax(of != of[0])],
    "rescaled_time": np.asarray(time, float).tolist(),
    "rescaled_distance": np.asarray(distance, float).tolist(),
    "mainshocks": np.asarray(
        catalog.decluster("gardner-knopoff", return_indices=True)).tolist(),
}))
"""


def bruces(events: pd.DataFrame, fractal_dimension: float, b_value: float) -> dict:
    """The rescaled times and distances of bruces, the threshold where the
    two groups of a Gaussian mixture of scikit-learn meet, and the rows of
    the main shocks by bruces's windows of Gardner and Knopoff."""
    given = {
        "time": events["time"].to_numpy().astype("datetime64[ms]").astype(str).tolist(),
        "latitudes": events["latitude"].tolist(),
        "longitudes": events["longitude"].tolist(),
        "depths": [0.0] * len(events),
        "magnitudes": events["magnitude"].tolist(),
        "fractal_dimension": fractal_dimension,
        "b_value": b_value,
    }
    return _run_elsewhere(BRUCES_VARIABLE, _BRUCES, given)


def fault_imaging_release() -> Path:
    """The folder of the release of hypo_fault_imaging."""
    python = Path(os.environ[FAULT_IMAGING_VARIABLE])
    return python.parents[1] / "hypo_fault_imaging-0.1.1"


_FAULT_IMAGING = """
import contextlib, io, json, os, sys, tempfile
sys.tracebacklimit = 0
os.environ["OMP_NUM_THREADS"] = "1"  # (scikit-learn is 200 times slower with many)
given = json.load(sys.stdin)
sys.path.insert(0, given.pop("source"))
import numba, numpy as np, pandas as pd
import fault_network

@numba.njit
def seed():
    np.random.seed(1)

seed()
with tempfile.TemporaryDirectory() as folder:
    name = os.path.join(folder, "events.csv")
    pd.DataFrame(given.pop("events")).to_csv(name, sep=";", index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        _, table, *_ = fault_network.faultnetwork3D(
            {"hypo_file": name, "hypo_sep": ";", "mag_type": "ML", **given})
columns = table[["nor_x_mean", "nor_y_mean", "nor_z_mean", "nr_fits"]]
print(json.dumps(columns.to_numpy(float).tolist()))
"""


def fault_imaging(events: pd.DataFrame, **parameters) -> tuple[np.ndarray, np.ndarray]:
    """The mean normals (north, east, up; NaN without a plane) and the parts of
    the samples with a plane of ``events``, which have the columns of the
    release's catalogs."""
    source = str(fault_imaging_release() / "src")
    given = {"events": events.to_dict("list"), "source": source, **parameters}
    result = np.array(_run_elsewhere(FAULT_IMAGING_VARIABLE, _FAULT_IMAGING, given))
    return result[:, [1, 0, 2]], np.nan_to_num(result[:, 3])


def faultnvc_release() -> Path:
    """The folder of the release of FaultNVC."""
    python = Path(os.environ[FAULTNVC_VARIABLE])
    return python.parents[1] / "FaultNVC_v0.2.0" / "FaultNVC"


_FAULTNVC = """
import contextlib, io, json, os, sys
sys.tracebacklimit = 0
os.environ["MPLBACKEND"] = "agg"
given = json.load(sys.stdin)
sys.path.insert(0, given["source"])
import pandas as pd
from fnvc import FaultHDBSCAN

events, least = pd.DataFrame(given["events"]), given["min_events"]
with contextlib.redirect_stdout(io.StringIO()):
    faults = FaultHDBSCAN(
        max_neighbors_normal_vector=given["max_neighbors"],
        min_neighbors_normal_vector=least,
        max_dist_neighbors=given["max_separation"],
        min_planarity=1.25,
    )
    faults.calc_normal_vector(events, id_points=events.index.values, max_workers=1)
    labels = faults.fit_predict(
        min_cluster_size=least, min_samples=least, cluster_selection_epsilon=0.0)
    planes, events = faults.output_planes(labels)
events = events.reset_index().sort_values("id")
print(json.dumps({
    "planes": planes.reset_index().to_dict("list"),
    "cluster": events["index_cluster"].tolist(),
}))
"""


def faultnvc(events: pd.DataFrame, **parameters) -> tuple[pd.DataFrame, np.ndarray]:
    """The planes of FaultNVC, and the plane of each event (negative: none), of
    events at ``E``, ``N`` and ``D`` (km). Distances are in km."""
    given = {"events": events.to_dict("list"), "source": str(faultnvc_release())}
    result = _run_elsewhere(FAULTNVC_VARIABLE, _FAULTNVC, given | parameters)
    return pd.DataFrame(result["planes"]), np.array(result["cluster"])
