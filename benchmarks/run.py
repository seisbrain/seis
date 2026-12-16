"""
Run the benchmarks of seis against the original programs.

    python -m benchmarks [--program NAME ...] [--quick | --sizes N,N] [--threads 1,16]
                         [--seis-only] [--out DIR]

(``python -I benchmarks/run.py`` takes the same options.) From the root of
a source checkout. Writes one CSV per program (``<program>.csv``, one row
per timed repetition and scope) and ``machine.json`` (the commit, hardware
and software of each program's run) to ``--out``, by default
``docs/benchmarks/data``, from which the Benchmarks pages draw; then prints
a summary table.

Each measurement (program, case, size, implementation, thread count) runs
in a fresh worker process, with ``RAYON_NUM_THREADS`` and the BLAS,
OpenMP and Julia thread counts set to its threads; see
``benchmarks/harness.py`` for the timing rules. Needs a release build of
seis; for the originals also the reference binaries in ``SEIS_BIN_DIR``
(``scripts/build_reference.sh``), the PyPI oracles (``pyocto==0.2.2``,
``filterpicker==1.1.0``, ``sourcespec==1.8``, ``six``) and, for dv/v, Julia
with ``SEIS_SEISDVV_PROJECT``. A missing original is recorded as such and
its comparison skipped; ``--seis-only`` skips them all.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    # `python -I benchmarks/run.py`: -I leaves the script's directory off
    # sys.path, so the harness is imported from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import harness, versions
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


def plan(mod, args, ncpu: int):
    """(case, spec, size, implementation, threads) of every measurement:
    seis on 1 and all CPUs at every size and on the `CURVE` at the
    realistic size (or ``--threads`` everywhere); the original on one
    thread (a threaded one as seis), unless ``--seis-only``."""
    quick = args.quick
    every = sorted({1, ncpu})
    curve = sorted({t for t in CURVE if t <= ncpu} | {ncpu})
    for case, spec in mod.CASES.items():
        sizes = spec.quick if quick else spec.sizes
        if args.sizes:
            sizes, quick = tuple(args.sizes), True
        for size in sizes:
            parallel = getattr(mod, "PARALLEL", True)
            at = max(sizes) if quick else spec.realistic
            ours = curve if parallel and size == at else every
            if args.threads:
                ours = args.threads
            if not parallel:
                ours = [1]
            for threads in ours:
                yield case, spec, size, "seis", threads
            if getattr(mod, "ORIGINAL", None) is None or args.seis_only:
                continue
            theirs = [1]
            if getattr(mod, "ORIGINAL_THREADED", False):
                theirs = ours
            for threads in theirs:
                yield case, spec, size, "original", threads


def run_program(name: str, args, ncpu: int, software: dict) -> tuple[list, dict]:
    mod = module(name)
    missing = mod.missing() if hasattr(mod, "missing") else None
    reps = args.reps or (2 if args.quick else 5)
    min_reps = reps if args.quick else min(MIN_REPS, reps)
    budget = 20.0 if args.quick else BUDGET
    rows: list[dict] = []
    start = load()
    for case, spec, size, impl, threads in plan(mod, args, ncpu):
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
        if needs and args.seis_only and impl == "seis":
            absent = "it needs the original program (run without --seis-only)"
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
    return rows, {
        "date": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "quick": bool(args.quick or args.sizes),
        "load_start": None if start is None else round(start, 2),
        "load_end": None if end is None else round(end, 2),
        "under_load": args.under_load,
        **code_version(),
        "machine": versions.hardware(ncpu),
        "software": software,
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


def _median(rows, **match) -> float | None:
    values = sorted(
        r["seconds"]
        for r in rows
        if r.get("status") == "ok" and all(r.get(k) == v for k, v in match.items())
    )
    if not values:
        return None
    k = len(values) // 2
    return values[k] if len(values) % 2 else (values[k - 1] + values[k]) / 2


def summary_table(rows: list[dict]) -> str:
    """Program, case, size, seis's time on its most threads, the
    original's (its own run where measured, else its Python call; on as
    many threads if it is threaded, else one) and the speed-up."""

    def fmt(x):
        if x is None:
            return "-"
        return f"{x:.3g} s" if x >= 1 else f"{x * 1e3:.3g} ms"

    keys = dict.fromkeys(
        (r["program"], r["case"], r["size"]) for r in rows if r.get("status") == "ok"
    )
    lines = [("program", "case", "size", "threads", "seis", "original", "speed-up")]
    for program, case, size in keys:
        here = [
            r
            for r in rows
            if (r["program"], r["case"], r["size"]) == (program, case, size)
        ]
        ours = [r["threads"] for r in here if r["implementation"] == "seis"]
        if not ours:
            continue
        n = max(ours)
        seis_s = _median(here, implementation="seis", scope="call", threads=n)
        theirs = [r for r in here if r["implementation"] == "original"]
        scope = "native" if any(r.get("scope") == "native" for r in theirs) else "call"
        threaded = getattr(module(program), "ORIGINAL_THREADED", False)
        orig_s = _median(theirs, scope=scope, threads=n if threaded else 1)
        ratio = f"{orig_s / seis_s:.3g}x" if orig_s and seis_s else "-"
        unit = here[0]["unit"]
        lines.append(
            (program, case, f"{size:,} {unit}", str(n), fmt(seis_s), fmt(orig_s), ratio)
        )
    widths = [max(len(line[k]) for line in lines) for k in range(len(lines[0]))]
    return "\n".join(
        "  ".join(
            c.ljust(w) if k < 3 else c.rjust(w)
            for k, (c, w) in enumerate(zip(line, widths, strict=True))
        )
        for line in lines
    )


def _ints(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.replace(",", " ").split()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of integers: {text!r}") from None
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"positive integers needed: {text!r}")
    return sorted(set(values))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Time seis against the programs it rewrites and print a "
        "summary. Run from the root of a source checkout.",
    )
    ap.add_argument(
        "--program",
        nargs="+",
        choices=PROGRAMS,
        metavar="NAME",
        default=None,
        help=f"programs to run (default: all): {', '.join(PROGRAMS)}",
    )
    sizes = ap.add_mutually_exclusive_group()
    sizes.add_argument(
        "--quick", action="store_true", help="the small sizes, 2 repetitions"
    )
    sizes.add_argument(
        "--sizes",
        type=_ints,
        metavar="N,N",
        help="these input sizes for every case (in each case's unit)",
    )
    ap.add_argument(
        "--threads",
        type=_ints,
        metavar="N,N",
        help="seis thread counts (default: 1 and all CPUs, and 1, 2, 4, 8, 16 "
        "at the realistic size)",
    )
    ap.add_argument(
        "--seis-only",
        action="store_true",
        help="skip the originals: needs only seis, no reference programs",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=harness.DATA,
        metavar="DIR",
        help="where to write the CSVs and machine.json (default: "
        "docs/benchmarks/data, which the docs draw from)",
    )
    ap.add_argument("--reps", type=int, default=None, help="timed repetitions")
    ap.add_argument(
        "--under-load",
        action="store_true",
        help="record that the machine was busy (the page says so)",
    )
    ap.add_argument("--worker", nargs=8, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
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
    # Recorded once, when the run starts.
    software = versions.software()
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="seis-bench-") as cache:
        # Inputs made once and shared by the workers (`programs._data`).
        os.environ.setdefault("SEIS_BENCH_CACHE", cache)
        for name in args.program or PROGRAMS:
            done, meta["programs"][name] = run_program(name, args, ncpu, software)
            rows += done
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print()
    print(summary_table(rows))


if __name__ == "__main__":
    main()
