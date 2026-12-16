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

# The generator of `seis benchmark --program octo`.
from seis.benchmark._programs.octo import (
    CONFIG,
    MODEL_0D,
    MODEL_1D,
    NETWORKS,
    generate,
)
from seis.benchmark._programs.octo import limits as _limits
from seis.benchmark._programs.octo import make_table as _table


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
