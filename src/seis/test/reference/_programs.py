"""Find and run the original programs."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from seis.exceptions import ProgramError, ProgramNotFoundError

#: Environment variable with the directories (os.pathsep separated) that are
#: searched for programs.
BIN_DIR_ENV = "SEIS_BIN_DIR"

#: The original programs that seis runs.
PROGRAMS = (
    "hash_seis",
    "hyp2000",
    "NLLoc",
    "Vel2Grid",
    "Grid2Time",
    "growclust",
    "qseis",
    "hypoDD",
    "ph2dt",
    "hprep96",
    "hspec96",
    "hpulse96",
    "srfdis96",
    "srfdrr96",
    "srfdrl96",
    "sacmft96",
    "isola_nocova",
    "isola_gr_xyz",
    "isola_elemse",
    "REAL",
    "cluster2000x",
    "xmeshfem2D",
    "xspecfem2D",
    "velest",
)


def _executable_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def bin_dirs() -> list[Path]:
    """Return the directories searched for programs, in order."""
    extra = os.environ.get(BIN_DIR_ENV, "")
    return [Path(p) for p in extra.split(os.pathsep) if p]


def program_path(name: str) -> Path:
    """Return the path of a program, raising if it is missing."""
    exe = _executable_name(name)
    for directory in bin_dirs():
        candidate = directory / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            # Absolute: the programs run in another working directory.
            return candidate.absolute()
    raise ProgramNotFoundError(
        f"Program {name!r} was not found in {BIN_DIR_ENV}="
        f"{os.environ.get(BIN_DIR_ENV, '')!r}."
    )


def available_programs() -> dict[str, Path]:
    """Return the known programs that are installed, with their paths."""
    found = {}
    for name in PROGRAMS:
        try:
            found[name] = program_path(name)
        except ProgramNotFoundError:
            continue
    return found


def _address_space(limit: int | None) -> Callable[[], None] | None:
    """A ``preexec_fn`` that caps a child's address space at ``limit``
    bytes, or None (no limit, or not POSIX)."""
    if limit is None or os.name != "posix":
        return None
    import resource

    def cap() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return cap


def run_program(
    name: str,
    args: Sequence[str | os.PathLike] = (),
    *,
    cwd: str | os.PathLike,
    stdin: str | None = None,
    timeout: float | None = None,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    memory_limit: int | None = None,
) -> subprocess.CompletedProcess:
    """
    Run a program in ``cwd`` and return the completed process.

    Output is captured as text. With ``check`` a non-zero exit code raises
    ProgramError; several of the legacy programs exit with zero on error, so
    the wrappers also validate the files the programs write. ``env`` adds
    to the environment; ``memory_limit`` (bytes) caps the program's address
    space (``RLIMIT_AS``, POSIX only), so that a run that would exhaust
    the machine fails instead.
    """
    path = program_path(name)
    proc = subprocess.run(
        [str(path), *map(str, args)],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        env=None if env is None else {**os.environ, **env},
        preexec_fn=_address_space(memory_limit),
    )
    if check and proc.returncode != 0:
        raise ProgramError(name, proc.returncode, proc.stdout, proc.stderr)
    return proc
