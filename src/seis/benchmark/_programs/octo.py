"""Octo: the drop-in `OctoAssociator` of seis (`seis.associate.octo.compat`)
against ``pyocto==0.2.2`` on the same synthetic picks, both through
PyOcto's API.

The synthetic catalogs follow PyOcto's benchmark generator
(``benchmark/benchmark/synthetics.py`` of the sdist; Münchmeyer 2024): a
grid of stations, events at random places and times over one day with
Gutenberg-Richter magnitudes, picks detected with a probability that falls
off with hypocentral distance (P and S correlated), Gaussian travel-time
errors of ``max(1% of the time, 0.4 s)`` and false picks at random
stations and times (``noise_factor`` times the true picks). Travel times
come from a 2D eikonal table of a layered model (seis's, not pyrocko's).
Two networks: "shallow" (10 x 10 stations over 2 x 2 degrees, depths
0-30 km, PyOcto's ``shallow`` configuration; the one benchmarked) and
"deep" (8 x 20 stations over 3 x 8 degrees, depths 0-200 km, like its
``chile`` one, used by ``crates/seis-octo/benches/compare.py``), each with
the 0D and the 1D model of PyOcto's benchmark configurations."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import seis.associate.octo as octo
import seis.test.reference.pyocto as reference
from seis.associate.octo import compat
from seis.benchmark._harness import Case
from seis.benchmark._programs import _data
from seis.core import velocity
from seis.core.proj import Projection

TITLE = "Octo"
SHORT = "PyOcto"
ORIGINAL = "pyocto 0.2.2 (C++, threaded)"
ORIGINAL_THREADED = True
CASES = {
    "0d": Case(
        "events", (250, 1000, 4000), quick=(250,), realistic=1000, label="0D model"
    ),
    "1d": Case(
        "events", (250, 1000, 4000), quick=(250,), realistic=1000, label="1D model"
    ),
}
NETWORK = "shallow"
NOISE = 0.5

# The layered model (m, m/s). Everything else here is in PyOcto's km.
MODEL = {
    "depth": [0.0, 10e3, 20e3, 35e3, 70e3],
    "vp": [5.8e3, 6.2e3, 6.6e3, 8.0e3, 8.2e3],
    "vs": [3.4e3, 3.6e3, 3.8e3, 4.5e3, 4.6e3],
}
KM = 1000.0
NETWORKS = {
    # lat range, lon range, grid, depth range, search padding (km)
    "shallow": ((-22.0, -20.0), (-70.0, -68.0), (10, 10), (0.0, 30.0)),
    "deep": ((-24.0, -16.0), (-71.0, -68.0), (20, 8), (0.0, 200.0)),
}
CONFIG = {
    "shallow": dict(
        zlim=(0.0, 30.0),
        time_before=300.0,
        n_picks=10,
        n_p_picks=2,
        n_s_picks=2,
        n_p_and_s_picks=4,
    ),
    "deep": dict(
        zlim=(0.0, 250.0),
        time_before=300.0,
        n_picks=10,
        n_p_picks=2,
        n_s_picks=2,
        n_p_and_s_picks=4,
    ),
}
MODEL_0D = {
    "shallow": dict(p_velocity=6.3, s_velocity=3.7, tolerance=2.0, cutoff=100.0),
    "deep": dict(p_velocity=7.0, s_velocity=4.0, tolerance=2.0, cutoff=250.0),
}
MODEL_1D = {
    "shallow": dict(tolerance=1.5, cutoff=100.0),
    "deep": dict(tolerance=1.5, cutoff=250.0),
}


def make_table(delta=1.0, xdist=1200.0, zdist=300.0):
    """The travel-time table of `MODEL`; the arguments in km."""
    model = velocity.layered_model(MODEL["depth"], MODEL["vp"], MODEL["vs"])
    return octo.travel_time_table(
        model, grid_spacing=delta * KM, max_distance=xdist * KM, max_depth=zdist * KM
    )


def generate(name: str, n_events: int, noise_factor: float, seed: int, table):
    """Stations (id, x, y, z) and picks (station, phase, time, event)."""
    rng = np.random.default_rng(seed)
    (lat0, lat1), (lon0, lon1), (nx, ny), (z0, z1) = NETWORKS[name]
    proj = Projection.from_proj("tmerc", "WGS84", (lat0 + lat1) / 2, (lon0 + lon1) / 2)
    la, lo = np.meshgrid(np.linspace(lat0, lat1, ny), np.linspace(lon0, lon1, nx))
    sx, sy = (v / KM for v in proj.to_xy(la.ravel(), lo.ravel()))
    stations = pd.DataFrame(
        {"id": [f"S{i:04d}" for i in range(nx * ny)], "x": sx, "y": sy, "z": 0.0}
    )
    # Gutenberg-Richter magnitudes (b = 1) from -0.5 up
    mags = -0.5 - np.log10(rng.random(4 * n_events))
    duration = 24 * 3600.0
    picks, n = [], 0
    while n < n_events:
        lat = rng.uniform(lat0, lat1)
        lon = rng.uniform(lon0, lon1)
        depth = rng.uniform(z0, z1)
        mag = rng.choice(mags)
        r = 120 * mag + 80
        ex, ey = (v / KM for v in proj.to_xy(lat, lon))
        dist = np.hypot(sx - ex, sy - ey)
        hypo = np.hypot(dist, depth)
        w = max(0.1 * r, 30)
        p = (1 - 1 / (1 + np.exp(-(hypo - r) / w))) * 0.8
        has_p = rng.random(len(sx)) < p
        u = rng.random(len(sx))
        has_s = np.where(has_p, u < 0.5 * (1 - p) + p, u < p - 0.5 * p)
        if (has_p & has_s).sum() < 4 or has_p.sum() + has_s.sum() < 10:
            continue
        t0 = rng.random() * duration
        for phase, has in (("P", has_p), ("S", has_s)):
            k = np.flatnonzero(has)
            tt = table.interpolate(dist[k] * KM, np.full(len(k), depth * KM), phase)
            tt += rng.normal(size=len(k)) * np.maximum(0.01 * tt, 0.4)
            picks.append(
                pd.DataFrame(
                    {
                        "station": stations["id"].to_numpy()[k],
                        "phase": phase,
                        "time": t0 + tt,
                        "event": n,
                    }
                )
            )
        n += 1
    picks = pd.concat(picks, ignore_index=True)
    m = int(noise_factor * len(picks))
    false = pd.DataFrame(
        {
            "station": rng.choice(stations["id"].to_numpy(), m),
            "phase": rng.choice(["P", "S"], m),
            "time": rng.random(m) * duration,
            "event": -1,
        }
    )
    picks = pd.concat([picks, false], ignore_index=True)
    picks = picks[np.isfinite(picks["time"])].sort_values("time", ignore_index=True)
    return stations, picks


def limits(stations, pad=20.0):
    return (
        (stations["x"].min() - pad, stations["x"].max() + pad),
        (stations["y"].min() - pad, stations["y"].max() + pad),
    )


def missing() -> str | None:
    if reference.available():
        return None
    version = reference.VERSION
    return f"pyocto {version} is not installed (pip install pyocto=={version})"


def _inputs(size):
    tt = make_table()
    path = os.path.join(os.environ.get("SEIS_BENCH_CACHE", "."), "table.pyocto")
    tt.write(path)
    stations, picks = generate(NETWORK, size, NOISE, seed=size, table=tt)
    return stations, picks[["station", "phase", "time"]], path


def setup(case, size):
    return _data.cached(f"pyocto-{size}", lambda: _inputs(size))


def prepare(case, inputs, impl):
    """The velocity model, made untimed; the associator is built in the
    timed call."""
    stations, picks, path = inputs
    module = compat if impl == "seis" else reference.load()
    assert module is not None  # (`missing` said the original is installed)
    xlim, ylim = limits(stations)
    config = dict(CONFIG[NETWORK], xlim=xlim, ylim=ylim)
    if case == "0d":
        m = MODEL_0D[NETWORK]
        model = module.VelocityModel0D(
            m["p_velocity"], m["s_velocity"], m["tolerance"], m["cutoff"]
        )
    else:
        m = MODEL_1D[NETWORK]
        model = module.VelocityModel1D(path, m["tolerance"], m["cutoff"])
    return config, model, module, stations, picks


def run_seis(case, inputs, threads):
    config, model, module, stations, picks = inputs
    module.OctoAssociator(velocity_model=model, **config).associate(picks, stations)


def run_original(case, inputs, threads):
    config, model, module, stations, picks = inputs
    associator = module.OctoAssociator(
        velocity_model=model, n_threads=threads, **config
    )
    associator.associate(picks, stations)
