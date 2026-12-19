"""
The exceptions of seis.

Every exception class of seis is defined here and subclasses `SeisError`,
so ``except SeisError`` catches all of them, and also the builtin
exception it stands for, so ``except ValueError`` keeps working::

    import seis.exceptions as se
    import seis.io as sio

    try:
        stations = sio.read_stations("stations.txt")
    except se.FormatError as error:
        print(error)

A wrong argument raises a builtin ``ValueError`` or ``TypeError``.
"""

from __future__ import annotations


class SeisError(Exception):
    """Base class of every exception of seis."""


class FormatError(SeisError, ValueError):
    """A format that cannot be detected, is unknown, or does not hold the
    kind of data asked for. The message names the formats to choose from
    and the ``format=`` to pass."""


class MissingOriginTimeError(SeisError, ValueError):
    """An origin without a time, which pydantic origins require."""


class GreensStoreError(SeisError, ValueError):
    """The Green's functions of a velocity model cannot be computed for an
    inversion (`seis.source.isola.moment_tensors()`)."""


class ProgramNotFoundError(SeisError, FileNotFoundError):
    """An original program (`seis.test.reference`) that is not installed."""


class ProgramError(SeisError, RuntimeError):
    """
    An original program (`seis.test.reference`) that failed.

    Parameters
    ----------
    program : str
        Its name.
    returncode : int
        Its exit code.
    stdout, stderr : str
        What it wrote; the message ends with the last 20 lines.
    """

    def __init__(self, program: str, returncode: int, stdout: str, stderr: str):
        self.program = program
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        tail = "\n".join((stdout + "\n" + stderr).strip().splitlines()[-20:])
        super().__init__(
            f"{program} failed with exit code {returncode}. Last output:\n{tail}"
        )


class _Signal(Exception):
    """Base class of the exceptions seis raises and catches itself, which
    never reach a caller."""


class _SelfTestSkipped(_Signal):
    """A check of `seis.test.test()` that cannot run here: an optional
    dependency is missing."""


class _SelfTestFailed(_Signal):
    """A check of `seis.test.test()` whose result is not the expected one."""


class _Unrecognised(_Signal):
    """An ``inventory`` argument seis does not handle (ObsPy's code runs)."""


class _ControlFilesWritten(_Signal):
    """The control files are written; the original is not run."""


__all__ = [
    "FormatError",
    "GreensStoreError",
    "MissingOriginTimeError",
    "ProgramError",
    "ProgramNotFoundError",
    "SeisError",
]
