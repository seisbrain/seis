"""
SeisDvv.jl (Tim Clements, MIT licence), the reference implementation of
the dv/v measurements of `seis.waveform`, run through Julia as a
subprocess.

The oracle needs Julia (``SEIS_JULIA``, else ``julia`` on the PATH) and a
Julia project with SeisDvv.jl and SeisNoise.jl pinned to
`SEISDVV_COMMIT` and `SEISNOISE_COMMIT` (``SEIS_SEISDVV_PROJECT``), made
once with ``julia src/seis/test/reference/dvv/setup.jl <directory>`` or
`setup_project()`. See `seis.test.reference.dvv.core`.
"""

from seis.test.reference.dvv.core import (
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
