"""Run the original REAL on REAL's files."""

from __future__ import annotations

import os
from pathlib import Path

from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: REAL's output files.
FILES = ("catalog_sel.txt", "phase_sel.txt", "hypolocSA.dat", "hypophase.dat")

#: The default cap of REAL's address space (bytes). REAL allocates its
#: event slots for every station and pick up front (``REAL.c`` 467-475):
#: the bundled demo day takes about 4 GB.
MEMORY_LIMIT = 6 << 30


def run(
    station,
    pickdir,
    ttime=None,
    *,
    D: str,
    R: str,
    V: str,
    S: str,
    G: str | None = None,
    directory=None,
    threads: int = 1,
    memory_limit: int | None = MEMORY_LIMIT,
    timeout: float | None = None,
) -> dict[str, str]:
    """
    Run REAL with its options on its files and return its outputs.

    Parameters
    ----------
    station, pickdir, ttime
        REAL's station list, pick directory and travel-time table (paths).
    D, R, V, S, G : str
        REAL's options without the leading ``-D`` etc.
    directory : str or os.PathLike, optional
        Where REAL runs and writes its files (kept); default a temporary
        directory.
    threads : int, default 1
        ``OMP_NUM_THREADS`` of the run.
    memory_limit : int or None, default `MEMORY_LIMIT`
        Cap of REAL's address space (bytes; POSIX), None for none.
    timeout : float, optional
        Seconds before the run is stopped.

    Returns
    -------
    dict
        The text of each file of `FILES`, by name.
    """
    args: list[str | os.PathLike] = [f"-D{D}", f"-R{R}"]
    if G is not None:
        args.append(f"-G{G}")
    args += [f"-S{S}", f"-V{V}", Path(station).absolute(), Path(pickdir).absolute()]
    if ttime is not None:
        args.append(Path(ttime).absolute())
    with working_directory(directory) as cwd:
        for name in FILES:
            if (cwd / name).exists():
                os.remove(cwd / name)
        run_program(
            "REAL",
            args,
            cwd=cwd,
            timeout=timeout,
            env={"OMP_NUM_THREADS": str(threads)},
            memory_limit=memory_limit,
        )
        return {name: (cwd / name).read_text() for name in FILES}


__all__ = ["FILES", "MEMORY_LIMIT", "run"]
