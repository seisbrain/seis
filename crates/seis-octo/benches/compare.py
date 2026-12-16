"""
Timings and agreement of the PyOcto port against the original
(PORTING.md, Performance).

    python crates/seis-octo/benches/compare.py OUT_DIR [--events 2000 8000]
        [--reps 3] [--threads 1 16]

The synthetic catalogs follow PyOcto's benchmark generator
(``benchmark/benchmark/synthetics.py`` of the sdist; Münchmeyer 2024): a
grid of stations, events at random places and times over one day with
Gutenberg-Richter magnitudes, picks detected with a probability that falls
off with hypocentral distance (P and S correlated), Gaussian travel-time
errors of ``max(1% of the time, 0.4 s)`` and false picks at random
stations and times (``noise_factor`` times the true picks). Travel times
come from a 2D eikonal table of a layered model (seis's, not pyrocko's).
Two networks: "shallow" (10 x 10 stations over 2 x 2 degrees, depths
0-30 km, PyOcto's ``shallow`` configuration) and "deep" (8 x 20 stations
over 3 x 8 degrees, depths 0-200 km, like its ``chile`` one), each with
the 0D and the 1D model of PyOcto's benchmark configurations.

Each run is a subprocess (rayon's pool size is fixed per process): the
original ``pyocto`` with ``n_threads``, the port with
``RAYON_NUM_THREADS``. Reported: the minimum wall time of the
``associate`` call over the repeats, and the events and picks found. The
original must be installed (``pip install pyocto==0.2.2``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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


def _table(delta=1.0, xdist=1200.0, zdist=300.0):
    """The travel-time table of `MODEL`; the arguments in km."""
    from seis.core import velocity
    from seis.associate.octo import travel_time_table

    model = velocity.layered_model(**MODEL)
    return travel_time_table(
        model, delta=delta * KM, xdist=xdist * KM, zdist=zdist * KM
    )


def generate(name: str, n_events: int, noise_factor: float, seed: int, table):
    """Stations (id, x, y, z) and picks (station, phase, time, event)."""
    from seis.core.proj import Projection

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


def _limits(stations, pad=20.0):
    return (
        (stations["x"].min() - pad, stations["x"].max() + pad),
        (stations["y"].min() - pad, stations["y"].max() + pad),
    )


def run_one(
    case_dir: Path, impl: str, model: str, threads: int, reps: int, extra: dict
):
    stations = pd.read_parquet(case_dir / "stations.parquet")
    picks = pd.read_parquet(case_dir / "picks.parquet")
    name = json.loads((case_dir / "case.json").read_text())["network"]
    xlim, ylim = _limits(stations)
    cfg = dict(CONFIG[name], xlim=xlim, ylim=ylim, **extra)
    table_path = case_dir.parent / "table.pyocto"
    if impl == "orig":
        import pyocto

        cfg["n_threads"] = threads
    else:
        import seis.associate.octo.compat as pyocto
    if model == "0d":
        m = MODEL_0D[name]
        vm = pyocto.VelocityModel0D(
            m["p_velocity"], m["s_velocity"], m["tolerance"], m["cutoff"]
        )
    else:
        m = MODEL_1D[name]
        vm = pyocto.VelocityModel1D(str(table_path), m["tolerance"], m["cutoff"])
    assoc = pyocto.OctoAssociator(velocity_model=vm, **cfg)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        events, assignments = assoc.associate(
            picks[["station", "phase", "time"]], stations
        )
        times.append(time.perf_counter() - t)
    true = picks["event"].to_numpy()[assignments["pick_idx"].to_numpy()] >= 0
    return {
        "wall": min(times),
        "events": len(events),
        "assignments": len(assignments),
        "true_assignments": int(true.sum()),
        "events_table": {c: events[c].tolist() for c in ("time", "x", "y", "z")},
        "pairs": sorted(
            zip(
                assignments["event_idx"].tolist(),
                assignments["pick_idx"].tolist(),
                strict=True,
            )
        ),
    }


def agreement(res: dict, ref: dict) -> tuple[float, float]:
    """The fraction of events with the same set of picks in both results,
    and the largest difference of those events' time, x, y or z (s, km)."""

    def groups(r):
        picks: dict[int, list[int]] = {}
        for e, p in r["pairs"]:
            picks.setdefault(e, []).append(p)
        t = r["events_table"]
        return {
            tuple(sorted(v)): np.array([t[c][e] for c in ("time", "x", "y", "z")])
            for e, v in picks.items()
        }

    a, b = groups(res), groups(ref)
    shared = a.keys() & b.keys()
    diff = max((float(np.max(np.abs(a[k] - b[k]))) for k in shared), default=0.0)
    return len(shared) / max(len(a), len(b), 1), diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--events", type=int, nargs="+", default=[2000])
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS))
    ap.add_argument("--models", nargs="+", default=["0d", "1d"])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count()])
    ap.add_argument("--impls", nargs="+", default=["orig", "port", "legacy"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--_run", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._run:
        case_dir, impl, model, threads = args._run
        extra = {"legacy_pyocto": True} if impl == "legacy" else {}
        impl = "orig" if impl == "orig" else "port"
        res = run_one(Path(case_dir), impl, model, int(threads), args.reps, extra)
        name = f"run_{args._run[1]}_{model}_{threads}.json"
        (Path(case_dir) / name).write_text(json.dumps(res))
        print(json.dumps(res))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    table_path = args.out / "table.pyocto"
    table = _table()
    table.write(table_path)
    rows = []
    for name in args.networks:
        for n in args.events:
            case = args.out / f"{name}_{n}"
            if not (case / "picks.parquet").exists():
                case.mkdir(exist_ok=True)
                stations, picks = generate(name, n, args.noise, seed=n, table=table)
                stations.to_parquet(case / "stations.parquet")
                picks.to_parquet(case / "picks.parquet")
                (case / "case.json").write_text(json.dumps({"network": name}))
            n_picks = len(pd.read_parquet(case / "picks.parquet"))
            for model in args.models:
                results = {}
                for impl in args.impls:
                    for threads in args.threads:
                        env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
                        cmd = [
                            sys.executable,
                            __file__,
                            str(args.out),
                            "--reps",
                            str(args.reps),
                            "--_run",
                            str(case),
                            impl,
                            model,
                            str(threads),
                        ]
                        out = subprocess.run(
                            cmd, env=env, capture_output=True, text=True, check=True
                        )
                        res = json.loads(out.stdout.strip().splitlines()[-1])
                        results[(impl, threads)] = res
                        ref = results.get(("orig", threads)) or results.get(("orig", 1))
                        same, dloc = "-", "-"
                        if ref is not None and impl != "orig":
                            same, dloc = agreement(res, ref)
                        row = dict(
                            network=name,
                            events=n,
                            picks=n_picks,
                            model=model,
                            impl=impl,
                            threads=threads,
                            wall=round(res["wall"], 3),
                            found=res["events"],
                            assignments=res["assignments"],
                            true_assignments=res["true_assignments"],
                            same_events=same if same == "-" else round(same, 4),
                            max_diff_txyz=dloc,
                        )
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "results.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
