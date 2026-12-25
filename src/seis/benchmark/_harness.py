"""
The timing machinery shared by every comparison.

A program module (``seis.benchmark._programs.<name>``) describes one
comparison: its cases (`Case`), how to make the inputs of a case at a size
(``setup``), and how to run seis and the original on them
(``run_seis``, ``run_original``). `measure` times one implementation at
one size and thread count in the current process; ``_run`` calls it in a
fresh worker process per measurement, because seis's thread pool is sized
once per process (``RAYON_NUM_THREADS``).

Every measurement runs once untimed (the warm-up: imports, first-touch
allocation, file caches), then ``reps`` timed repetitions. A run function
returns ``None`` or a dict of extra scopes (``{"native": seconds}``); the
harness records the wall time of the whole call as the scope ``call``
unless the dict sets ``call`` to ``None``.
"""

from __future__ import annotations

import contextlib
import os
import time
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass
from types import ModuleType

# The scopes of a timing: ``call``, the end-to-end Python call (inputs in
# memory to results in memory); ``engine``, the part of a seis call spent
# in its array-level functions; ``native``, an original's own run: its
# processes on its native input files (process start and its own file
# reading and writing included), or for SeisDvv.jl the time inside Julia
# after compilation.


@dataclass(frozen=True)
class Case:
    """
    One comparison of a program.

    ``sizes`` are the input sizes of a full run (``unit`` each),
    ``quick`` those of ``--quick``; ``realistic`` is the size of the
    speedup summary and of the thread-scaling curve.
    """

    unit: str
    sizes: tuple[int, ...]
    quick: tuple[int, ...]
    realistic: int
    label: str = ""


@contextlib.contextmanager
def timed(*targets: tuple[object, str]) -> Generator[list[float]]:
    """
    Sum the wall time of the calls of the functions ``getattr(obj, name)``
    for each ``(obj, name)`` of ``targets`` into the one-element list
    yielded. The functions must not call each other.

    With a reference wrapper's ``run_program`` this is the time of the
    original's processes (scope ``native``); with the functions of a seis
    program's binding that of the work in Rust behind the Python API (scope
    ``engine``).
    """
    spent = [0.0]
    saved = [getattr(obj, name) for obj, name in targets]

    def wrap(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                spent[0] += time.perf_counter() - start

        return wrapper

    for (obj, name), func in zip(targets, saved, strict=True):
        setattr(obj, name, wrap(func))
    try:
        yield spent
    finally:
        for (obj, name), func in zip(targets, saved, strict=True):
            setattr(obj, name, func)


@contextlib.contextmanager
def quiet() -> Generator[None]:
    """Ignore warnings (the benchmarks time, they do not check)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def measure(
    module: ModuleType,
    case: str,
    size: int,
    impl: str,
    threads: int,
    reps: int,
    budget: float,
    min_reps: int,
) -> list[dict]:
    """
    Time ``impl`` (``"seis"`` or ``"original"``) of ``module``'s
    ``case`` at ``size``: one warm-up call, then ``reps`` repetitions, or
    fewer (not below ``min_reps``) when the warm-up shows they would take
    longer than ``budget`` seconds. Returns one row per repetition and
    scope.
    """
    with quiet():
        inputs = module.setup(case, size)
    # Busy, not asleep: NumPy's threads spin on for some 0.1 s after setup, and
    # a processor that slept is slow for the first milliseconds.
    end = time.perf_counter() + 0.5
    while time.perf_counter() < end:
        pass
    prepare = getattr(module, "prepare", None)
    batch = getattr(module, "run_original_batch", None)
    if impl == "original" and batch is not None:
        with quiet():
            scopes = batch(case, inputs, threads, reps)
        return [
            {"repeat": r, "scope": s, "seconds": t}
            for r, row in enumerate(scopes)
            for s, t in row.items()
        ]
    func = module.run_seis if impl == "seis" else module.run_original

    def once() -> tuple[float, dict]:
        """The wall time of one call, and its scopes."""
        arg = prepare(case, inputs, impl) if prepare else inputs
        with quiet():
            start = time.perf_counter()
            extra = func(case, arg, threads) or {}
            wall = time.perf_counter() - start
        return wall, {"call": wall, **extra}

    warm, _ = once()
    n = reps if warm * reps <= budget else max(min_reps, int(budget // warm))
    rows = []
    for r in range(n):
        for scope, seconds in once()[1].items():
            if seconds is not None:
                rows.append({"repeat": r, "scope": scope, "seconds": seconds})
    return rows


def cpu_count() -> int:
    """Logical CPUs this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
