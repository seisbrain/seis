"""
Run the benchmarks of seis against the original programs and write the
raw timings to ``docs/benchmarks/data/<program>.csv`` and the machine
description to ``docs/benchmarks/data/machine.json``.

    python -I benchmarks/run.py [--program NAME ...] [--quick] [--reps 5]

Each measurement (program, case, size, implementation, thread count) runs
in a fresh worker process (this script with ``--worker``), with
``RAYON_NUM_THREADS`` set for seis. One CSV row per timed repetition and
scope; see ``benchmarks/harness.py`` for the timing rules. Needs a release
build of seis, the reference binaries in ``SEIS_BIN_DIR``, the PyPI
oracles (``pyocto==0.2.2``, ``filterpicker==1.1.0``, ``sourcespec==1.8``,
``six``), and for dv/v Julia with ``SEIS_SEISDVV_PROJECT``; a missing
original is recorded as such and its comparison skipped.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    # `python -I benchmarks/run.py`: -I leaves the script's directory off
    # sys.path, so the harness is imported from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import harness
from benchmarks.programs import PROGRAMS

COLUMNS = [
    "program",
    "case",
    "size",
    "unit",
    "implementation",
    "scope",
    "threads",
    "repeat",
    "seconds",
    "status",
    "load_start",
    "load_end",
]

#: The thread counts of the strong-scaling curve (at the realistic size).
CURVE = (1, 2, 4, 8, 16)

#: Seconds the timed repetitions of one measurement may take before the
#: count drops (to `MIN_REPS` at least).
BUDGET = 180.0
MIN_REPS = 3

#: Seconds one worker may run before it is stopped and recorded as failed.
TIMEOUT = 3600.0

PACKAGES = (
    "numpy",
    "scipy",
    "obspy",
    "pandas",
    "pyocto",
    "filterpicker",
    "sourcespec",
)


def module(name: str):
    return importlib.import_module(f"benchmarks.programs.{name}")


def worker(args) -> None:
    name, case, size, impl, threads, reps, budget, min_reps = args.worker
    rows = harness.measure(
        module(name),
        case,
        int(size),
        impl,
        int(threads),
        int(reps),
        float(budget),
        int(min_reps),
    )
    print(json.dumps(rows))


#: Thread-count variables of the libraries both sides may use (BLAS and
#: OpenMP under NumPy and SciPy, Julia), set to the measurement's threads,
#: so an original measured on one thread does not use more through them.
THREAD_VARIABLES = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "JULIA_NUM_THREADS",
)


def load() -> float | None:
    """The 1-minute load average, where the system reports one."""
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


def run_one(name, case, size, impl, threads, reps, budget, min_reps) -> list[dict]:
    """One measurement in a worker process; a failure becomes one row with
    its status."""
    env = dict(os.environ, **dict.fromkeys(THREAD_VARIABLES, str(threads)))
    command = [
        sys.executable,
        "-I",
        __file__,
        "--worker",
        name,
        case,
        str(size),
        impl,
        str(threads),
        str(reps),
        str(budget),
        str(min_reps),
    ]
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return [{"status": f"failed: over {TIMEOUT:.0f} s"}]
    if done.returncode:
        tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
        print(done.stderr[-3000:], file=sys.stderr)
        return [{"status": f"failed (exit {done.returncode}): {tail[:200]}"}]
    rows = json.loads(done.stdout.strip().splitlines()[-1])
    return [dict(r, status="ok") for r in rows]


def plan(mod, quick: bool, ncpu: int):
    """(case, size, implementation, threads) of every measurement."""
    every = sorted({1, ncpu})
    curve = sorted({t for t in CURVE if t <= ncpu} | {ncpu})
    for case, spec in mod.CASES.items():
        sizes = spec.quick if quick else spec.sizes
        for size in sizes:
            parallel = getattr(mod, "PARALLEL", True)
            at = max(sizes) if quick else spec.realistic
            ours = curve if parallel and size == at else every
            if not parallel:
                ours = [1]
            for threads in ours:
                yield case, spec, size, "seis", threads
            if getattr(mod, "ORIGINAL", None) is None:
                continue
            theirs = [1]
            if getattr(mod, "ORIGINAL_THREADED", False):
                theirs = ours
            for threads in theirs:
                yield case, spec, size, "original", threads


def run_program(name: str, args, ncpu: int) -> dict:
    mod = module(name)
    missing = mod.missing() if hasattr(mod, "missing") else None
    reps = args.reps or (2 if args.quick else 5)
    min_reps = reps if args.quick else min(MIN_REPS, reps)
    budget = 20.0 if args.quick else BUDGET
    rows: list[dict] = []
    start = load()
    for case, spec, size, impl, threads in plan(mod, args.quick, ncpu):
        base = dict(
            program=name,
            case=case,
            size=size,
            unit=spec.unit,
            implementation=impl,
            threads=threads,
        )
        absent = missing
        if impl == "original" and hasattr(mod, "missing_case"):
            absent = absent or mod.missing_case(case)
        # A program whose inputs come from a run of the original (its
        # control file) cannot measure seis without it either.
        needs = impl == "original" or getattr(mod, "NEEDS_ORIGINAL", False)
        if needs and absent:
            rows.append(dict(base, status=f"missing: {absent}"))
            continue
        print(f"{name} {case} {size} {impl} {threads}", flush=True)
        for r in run_one(name, case, size, impl, threads, reps, budget, min_reps):
            rows.append(dict(base, **r))
    end = load()
    path = args.out / f"{name}.csv"
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        out.writeheader()
        for r in rows:
            r = dict(r, load_start=_load_text(start), load_end=_load_text(end))
            if isinstance(r.get("seconds"), float):
                r["seconds"] = f"{r['seconds']:.6g}"
            out.writerow({c: r.get(c, "") for c in COLUMNS})
    print(f"wrote {path} ({len(rows)} rows)", flush=True)
    return {
        "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "quick": args.quick,
        "load_start": None if start is None else round(start, 2),
        "load_end": None if end is None else round(end, 2),
        "under_load": args.under_load,
        **code_version(),
        "machine": machine(ncpu),
    }


def _load_text(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _first_line(command: list[str]) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (done.stdout or done.stderr).strip().splitlines()
    return lines[0] if lines else None


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _memory_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        return None


def code_version() -> dict:
    """The commit measured, and whether the code had uncommitted changes
    (the run's own data do not count)."""
    commit = _first_line(["git", "-C", str(harness.ROOT), "rev-parse", "HEAD"])
    # The data this run writes do not count as a change of the code.
    dirty = _first_line(
        [
            "git",
            "-C",
            str(harness.ROOT),
            "status",
            "--porcelain",
            "--",
            ".",
            ":!docs/benchmarks/data",
        ]
    )
    return {"commit": commit, "dirty": bool(dirty), "package": "seis"}


def machine(ncpu: int) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "cpu": _cpu_model(),
        "logical_cpus": ncpu,
        "memory_gb": _memory_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "rust": _first_line(["rustc", "--version"]),
        "gfortran": _first_line(["gfortran", "--version"]),
        "julia": _first_line([os.environ.get("SEIS_JULIA", "julia"), "--version"]),
        "packages": versions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--program", nargs="+", choices=PROGRAMS, default=None)
    ap.add_argument("--quick", action="store_true", help="small sizes, 2 repeats")
    ap.add_argument("--reps", type=int, default=None, help="timed repetitions")
    ap.add_argument("--out", type=Path, default=harness.DATA)
    ap.add_argument(
        "--under-load",
        action="store_true",
        help="record that the machine was busy (the page says so)",
    )
    ap.add_argument("--worker", nargs=8, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    ncpu = harness.cpu_count()
    meta_path = args.out / "machine.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    # Each program's entry records the machine it ran on, so a partial
    # rerun elsewhere is not attributed to this one.
    meta.pop("machine", None)
    meta.setdefault("programs", {})
    with tempfile.TemporaryDirectory(prefix="seis-bench-") as cache:
        # Inputs made once and shared by the workers (`programs._data`).
        os.environ.setdefault("SEIS_BENCH_CACHE", cache)
        for name in args.program or PROGRAMS:
            meta["programs"][name] = run_program(name, args, ncpu)
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
