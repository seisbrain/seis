"""Locate and run the compiled programs bundled with seis."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from importlib.resources import files
from pathlib import Path

#: Environment variable with extra directories (os.pathsep separated) that
#: are searched for programs before the package's own ``bin`` directory.
BIN_DIR_ENV = "SEIS_BIN_DIR"

#: Programs seis knows about, mapped to the upstream package providing them.
PROGRAMS = {
    "hash_seis": "HASH",
    "hyp2000": "Hypoinverse",
    "NLLoc": "NonLinLoc",
    "Vel2Grid": "NonLinLoc",
    "Vel2Grid3D": "NonLinLoc",
    "Grid2Time": "NonLinLoc",
    "Time2Angles": "NonLinLoc",
    "Time2EQ": "NonLinLoc",
    "LocSum": "NonLinLoc",
    "NLDiffLoc": "NonLinLoc",
    "Loc2ddct": "NonLinLoc",
    "Loc2ssst": "NonLinLoc",
    "growclust": "GrowClust",
    "qseis": "QSEIS",
    "hypoDD": "HypoDD",
    "ph2dt": "HypoDD",
    "hprep96": "Computer Programs in Seismology",
    "hspec96": "Computer Programs in Seismology",
    "hpulse96": "Computer Programs in Seismology",
    "isola_nocova": "ISOLA",
    "isola_gr_xyz": "ISOLA",
    "isola_elemse": "ISOLA",
    "REAL": "REAL",
}

_HYPODD_HINT = (
    " HypoDD is not bundled because its license does not allow "
    "redistribution; build seis from source with SEIS_HYPODD=ON to "
    "include it (see the README)."
)


class ProgramNotFoundError(FileNotFoundError):
    """Raised when a compiled program cannot be found."""


class ProgramError(RuntimeError):
    """Raised when a compiled program fails."""

    def __init__(self, program: str, returncode: int, stdout: str, stderr: str):
        self.program = program
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        tail = "\n".join((stdout + "\n" + stderr).strip().splitlines()[-20:])
        super().__init__(
            f"{program} failed with exit code {returncode}. Last output:\n{tail}"
        )


def _executable_name(name: str) -> str:
    return f"{name}.exe" if os.name == "nt" else name


def package_bin_dir() -> Path:
    """
    Return the package's bin directory. importlib.resources also finds it
    for editable installs, where the programs live in site-packages.
    """
    return Path(str(files("seis").joinpath("bin")))


def bin_dirs() -> list[Path]:
    """Return the directories searched for programs, in order."""
    extra = os.environ.get(BIN_DIR_ENV, "")
    dirs = [Path(p) for p in extra.split(os.pathsep) if p]
    dirs.append(package_bin_dir())
    return dirs


def program_path(name: str) -> Path:
    """Return the path of a bundled program, raising if it is missing."""
    exe = _executable_name(name)
    for directory in bin_dirs():
        candidate = directory / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            # Absolute: the programs run in another working directory.
            return candidate.absolute()
    msg = f"Program {name!r} was not found in {[str(d) for d in bin_dirs()]}."
    if PROGRAMS.get(name) == "HypoDD":
        msg += _HYPODD_HINT
    raise ProgramNotFoundError(msg)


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
    Run a bundled program in ``cwd`` and return the completed process.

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
