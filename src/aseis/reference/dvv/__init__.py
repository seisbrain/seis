"""
SeisDvv.jl (Tim Clements, MIT licence), the reference implementation of
the dv/v measurements of `aseis.waveform`, run through Julia as a
subprocess.

The oracle needs Julia (``ASEIS_JULIA``, else ``julia`` on the PATH) and a
Julia project with SeisDvv.jl and SeisNoise.jl pinned to
`SEISDVV_COMMIT` and `SEISNOISE_COMMIT` (``ASEIS_SEISDVV_PROJECT``), made
once with ``julia src/aseis/reference/dvv/setup.jl <directory>`` or
`setup_project()`. See `aseis.reference.dvv.core`.
"""

from aseis.reference.dvv.core import (
    JULIA_VARIABLE,
    PROJECT_VARIABLE,
    SEISDVV_COMMIT,
    SEISNOISE_COMMIT,
    SETUP,
    have_seisdvv,
    julia,
    project,
    run,
    segments,
    setup_project,
)

__all__ = [
    "JULIA_VARIABLE",
    "PROJECT_VARIABLE",
    "SEISDVV_COMMIT",
    "SEISNOISE_COMMIT",
    "SETUP",
    "have_seisdvv",
    "julia",
    "project",
    "run",
    "segments",
    "setup_project",
]
