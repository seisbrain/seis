"""
Run the benchmarks of seis against the programs it rewrites
(``seis benchmark``).

Writes one CSV per program (``<program>.csv``, one row per timed
repetition and scope) and ``machine.json`` (the commit or version,
hardware and software of each program's run) to the output folder, then
prints a summary table.

Each measurement (program, case, size, implementation, thread count) runs
in a fresh worker process, with ``RAYON_NUM_THREADS`` and the BLAS,
OpenMP and Julia thread counts set to its threads; see `_harness` for the
timing rules. The originals are found as `seis.test.reference` finds them:
the reference binaries in ``SEIS_BIN_DIR``, the PyPI packages
``pyocto==0.2.2``, ``filterpicker==1.1.0`` and ``sourcespec==1.8`` (with
``six``), Julia with ``SEIS_SEISDVV_PROJECT`` for SeisDvv.jl, and the Pythons
that ``SEIS_PYSATSI_PYTHON`` and ``SEIS_ETAS_PYTHON`` name. A missing
original's rows say so, with the reason, and seis is measured alone; the
programs whose inputs or original need ObsPy are not run without it.
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

from seis.benchmark import _harness, _versions
from seis.benchmark._programs import PROGRAMS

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

#: The status of the rows of an original that cannot run, before the reason.
NOT_AVAILABLE = "original not available"

#: Why a program is not run whose inputs or original need ObsPy.
NO_OBSPY = "ObsPy is not installed (pip install 'seis[obspy]')"

#: The code a worker process runs (`worker`), with the measurement's
#: arguments after it.
WORKER = "from seis.benchmark._run import worker; worker()"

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


def module(name: str) -> ModuleType:
    return importlib.import_module(f"seis.benchmark._programs.{name}")


def worker(argv: list[str] | None = None) -> None:
    """One measurement in this process; prints its rows as JSON. ``argv``
    (default ``sys.argv[1:]``): program, case, size, implementation,
    threads, repetitions, budget and minimum repetitions."""
    name, case, size, impl, threads, reps, budget, min_reps = (
        sys.argv[1:] if argv is None else argv
    )
    rows = _harness.measure(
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


def load() -> float | None:
    """The 1-minute load average, where the system reports one."""
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


def run_one(
    name, case, size, impl, threads, reps, budget, min_reps, cache
) -> list[dict]:
    """One measurement in a worker process; a failure becomes one row with
    its status. ``cache`` is the run's folder of shared inputs."""
    env = dict(
        os.environ,
        SEIS_BENCH_CACHE=str(cache),
        **dict.fromkeys(THREAD_VARIABLES, str(threads)),
    )
    arguments = (name, case, size, impl, threads, reps, budget, min_reps)
    # -P: not the current folder (a checkout's src/ would shadow the
    # installed seis), but the same site-packages as this process.
    command = [sys.executable, "-P", "-c", WORKER, *map(str, arguments)]
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return [{"status": f"failed: over {TIMEOUT:g} s"}]
    if done.returncode:
        tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
        print(done.stderr[-3000:], file=sys.stderr)
        return [{"status": f"failed (exit {done.returncode}): {tail[:200]}"}]
    try:
        rows = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return [{"status": "failed: no timings from the worker"}]
    return [dict(r, status="ok") for r in rows]


def plan(mod, options, ncpu: int):
    """(case, spec, size, implementation, threads) of every measurement:
    seis on 1 and all CPUs at every size and on the `CURVE` at the
    realistic size (or ``options.threads`` everywhere); the original on
    one thread (a threaded one as seis), unless ``options.seis_only``."""
    every = sorted({1, ncpu})
    curve = sorted({t for t in CURVE if t <= ncpu} | {ncpu})
    parallel = getattr(mod, "PARALLEL", True)
    for case, spec in mod.CASES.items():
        sizes, quick = (spec.quick, True) if options.quick else (spec.sizes, False)
        if options.sizes:
            sizes, quick = tuple(options.sizes), True
        for size in sizes:
            at = max(sizes) if quick else spec.realistic
            ours = curve if parallel and size == at else every
            if options.threads:
                ours = options.threads
            if not parallel:
                ours = [1]
            for threads in ours:
                yield case, spec, size, "seis", threads
            if mod.ORIGINAL is None or options.seis_only:
                continue
            theirs = ours if getattr(mod, "ORIGINAL_THREADED", False) else [1]
            for threads in theirs:
                yield case, spec, size, "original", threads


def _why_missing(mod, case: str) -> str | None:
    """Why the original of ``mod`` cannot run ``case``, else None."""
    if hasattr(mod, "missing") and (why := mod.missing()):
        return why
    if hasattr(mod, "missing_case"):
        return mod.missing_case(case)
    return None


def run_program(name: str, options, ncpu: int, cache) -> tuple[list, dict]:
    """The rows of program ``name``, written to its CSV, and its entry of
    ``machine.json``."""
    mod = module(name)
    reps = options.reps or (2 if options.quick else 5)
    min_reps = reps if options.quick else min(MIN_REPS, reps)
    budget = 20.0 if options.quick else BUDGET
    rows: list[dict] = []
    start = load()
    for case, spec, size, impl, threads in plan(mod, options, ncpu):
        base = dict(
            program=name,
            case=case,
            size=size,
            unit=spec.unit,
            implementation=impl,
            threads=threads,
        )
        if impl == "original" and (why := _why_missing(mod, case)):
            rows.append(dict(base, status=f"{NOT_AVAILABLE}: {why}"))
            continue
        print(f"{name} {case} {size} {impl} {threads}", flush=True)
        measured = run_one(
            name, case, size, impl, threads, reps, budget, min_reps, cache
        )
        rows += [dict(base, **r) for r in measured]
    end = load()
    path = options.out / f"{name}.csv"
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
        "quick": bool(options.quick or options.sizes),
        "load_start": None if start is None else round(start, 2),
        "load_end": None if end is None else round(end, 2),
        "under_load": options.under_load,
        **code_version(options.out),
        "machine": _versions.hardware(ncpu),
        "software": options.software,
    }


def _load_text(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _stdout(command: list[str]) -> str | None:
    """What ``command`` prints, None where it fails (its errors can name
    private paths)."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def code_version(out: Path) -> dict:
    """The version of seis measured; from a source checkout (an editable
    install) also the commit, and whether the code had uncommitted changes
    (the run's own output in ``out`` does not count)."""
    from seis import __version__

    found = {"commit": None, "dirty": None, "package": "seis", "version": __version__}
    root = _versions.checkout()
    if root is None:
        return found
    git = ["git", "-C", str(root)]
    commit = (_stdout([*git, "rev-parse", "HEAD"]) or "").strip()
    found["commit"] = commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None
    status = [*git, "status", "--porcelain", "--untracked-files=all", "--", "."]
    out = Path(out).resolve()
    if out.is_relative_to(root):
        # The files a run writes, not the folder (it may hold the code).
        folder = out.relative_to(root).as_posix()
        prefix = "" if folder == "." else f"{glob.escape(folder)}/"
        status += [f":(exclude,glob){prefix}{f}" for f in ("*.csv", "machine.json")]
    changes = _stdout(status)
    found["dirty"] = None if changes is None else bool(changes.strip())
    return found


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


def _time(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.3g} s" if x >= 1 else f"{x * 1e3:.3g} ms"


def summary_table(rows: list[dict]) -> str:
    """Program, case, size, seis's time on its most threads, the
    original's (its own run where measured, else its Python call; on as
    many threads if it is threaded, else one) and the speed-up; then the
    originals not available, with the reasons, and the failures."""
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
        ours = [
            r["threads"]
            for r in here
            if r["implementation"] == "seis" and r["status"] == "ok"
        ]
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
            (
                program,
                case,
                f"{size:,} {unit}",
                str(n),
                _time(seis_s),
                _time(orig_s),
                ratio,
            )
        )
    widths = [max(len(line[k]) for line in lines) for k in range(len(lines[0]))]
    table = [
        "  ".join(
            c.ljust(w) if k < 3 else c.rjust(w)
            for k, (c, w) in enumerate(zip(line, widths, strict=True))
        )
        for line in lines
    ]
    notes = dict.fromkeys(
        f"{r['program']} {r['case']} ({r['implementation']}): {r['status']}"
        if r["status"].startswith("failed")
        else f"{r['program']}: {r['status']}"
        for r in rows
        if r["status"] != "ok"
    )
    return "\n".join([*table, *(["", *notes] if notes else [])])


def _new_folder(base: Path) -> Path:
    """Make and return ``base``, or ``base-2``, ``base-3``... where it
    exists (also when another run makes it at the same time)."""
    path, k = base, 1
    while True:
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            k += 1
            path = base.with_name(f"{base.name}-{k}")


def _positive(name: str, values) -> None:
    if values is not None and (
        not values
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in values)
        or min(values) < 1
    ):
        raise ValueError(f"{name}: positive integers needed, not {values!r}")


def run(
    programs=None,
    *,
    quick: bool = False,
    sizes=None,
    threads=None,
    seis_only: bool = False,
    reps: int | None = None,
    out=None,
    under_load: bool = False,
) -> Path:
    """
    Time seis against the programs it rewrites, write the CSVs and
    ``machine.json`` to ``out`` and print a summary table.

    Parameters
    ----------
    programs : list of str, optional
        The programs to run (`PROGRAMS`); default all.
    quick : bool, default False
        The small sizes of each case, 2 repetitions.
    sizes : list of int, optional
        These input sizes for every case (in each case's unit).
    threads : list of int, optional
        seis's thread counts; default 1 and all CPUs, and 1, 2, 4, 8 and
        16 at the realistic size.
    seis_only : bool, default False
        Skip the originals, even where they are available.
    reps : int, optional
        Timed repetitions of each measurement (default 5, 2 with
        ``quick``).
    out : str or os.PathLike, optional
        The output folder; default a new folder
        ``seis-benchmark-<date>`` in the current directory. The CSVs of
        the programs run replace those there; ``machine.json`` keeps the
        entries of the other programs.
    under_load : bool, default False
        Record that the machine was busy.

    Returns
    -------
    pathlib.Path
        The output folder.
    """
    programs = list(dict.fromkeys(PROGRAMS if programs is None else programs))
    unknown = [p for p in programs if p not in PROGRAMS]
    if unknown or not programs:
        raise ValueError(
            f"programs: {unknown or programs} not among {', '.join(PROGRAMS)}"
        )
    _positive("sizes", sizes)
    _positive("threads", threads)
    _positive("reps", None if reps is None else [reps])
    sizes = None if sizes is None else sorted(set(sizes))
    threads = None if threads is None else sorted(set(threads))
    if out is None:
        out = _new_folder(Path(f"seis-benchmark-{dt.date.today().isoformat()}"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing to {out}", flush=True)
    options = SimpleNamespace(
        quick=quick,
        sizes=sizes,
        threads=threads,
        seis_only=seis_only,
        reps=reps,
        out=out,
        under_load=under_load,
        # Recorded once, when the run starts.
        software=_versions.software(originals=not seis_only),
    )
    ncpu = _harness.cpu_count()
    meta_path = out / "machine.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    # Each program's entry records the machine it ran on, so a partial
    # rerun elsewhere is not attributed to this one.
    meta.pop("machine", None)
    meta.setdefault("programs", {})
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="seis-bench-") as cache:
        # Inputs made once and shared by the workers (`_programs._data`).
        for name in programs:
            try:
                module(name)
            except ModuleNotFoundError as e:
                if e.name != "obspy":
                    raise
                print(f"{name}: not run, as {NO_OBSPY}", flush=True)
                continue
            done, meta["programs"][name] = run_program(name, options, ncpu, cache)
            rows += done
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print()
    print(summary_table(rows))
    return out
