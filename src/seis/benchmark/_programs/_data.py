"""Inputs shared by the programs' benchmarks, cached on disk between the
worker processes of one run (``SEIS_BENCH_CACHE``, set by
`seis.benchmark.run`)."""

from __future__ import annotations

import os
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

from seis.examples import make_synthetic


def cached(key: str, make: Callable[[], Any]) -> Any:
    """``make()``, pickled under ``key`` in the run's cache directory."""
    root = os.environ.get("SEIS_BENCH_CACHE")
    if not root:
        return make()
    path = Path(root) / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = make()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(value))
    tmp.replace(path)
    return value


def events(n_events: int, n_stations: int = 16, *, cluster: bool = False):
    """
    `seis.examples.make_synthetic` with ``n_events`` events
    (0.01 s of pick noise). With ``cluster`` the events spread over a
    horizontal radius that grows with the cube root of their number
    (170 m times it, as the HypoDD oracle test's 500 events), in the
    generator's fixed depth range, so that relocation finds neighbours at
    every size.
    """
    kw = {"event_radius": 170.0 * n_events ** (1 / 3)} if cluster else {}

    def make():
        return make_synthetic(
            n_events=n_events, n_stations=n_stations, pick_noise=0.01, seed=3, **kw
        )

    return cached(f"events-{n_events}-{n_stations}-{int(cluster)}", make)


def missing_programs(*names: str) -> str | None:
    """Why the reference programs ``names`` cannot run, else None."""
    from seis.exceptions import ProgramNotFoundError
    from seis.test.reference._programs import program_path

    absent = []
    for name in names:
        try:
            program_path(name)
        except ProgramNotFoundError:
            absent.append(name)
    if absent:
        return f"{', '.join(absent)} not found (set SEIS_BIN_DIR)"
    return None


def read_samples(spool) -> None:
    """Compute the samples of every patch and hold them, on all threads: read patch
    by patch, a spool computes one patch at a time."""
    for patch in spool.load():
        assert patch.data is not None
