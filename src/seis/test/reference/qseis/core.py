"""Green's functions of a layered half-space with the original QSEIS."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from seis.exceptions import ProgramError
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: QSEIS's source types, in the order of its input file: explosion,
#: strike-slip, dip-slip, CLVD, vertical (down) and horizontal (north) force.
SOURCES = ("ex", "ss", "ds", "cl", "fz", "fh")

#: The basis components of seis (Z up; see `seis.greens`) from QSEIS's
#: files (z down): name to (source, file extension, factor).
BASIS = {
    "ZSS": ("ss", "tz", -1.0),
    "RSS": ("ss", "tr", 1.0),
    "TSS": ("ss", "tt", -1.0),
    "ZDS": ("ds", "tz", -1.0),
    "RDS": ("ds", "tr", 1.0),
    "TDS": ("ds", "tt", 1.0),
    "ZDD": ("cl", "tz", -2.0),
    "RDD": ("cl", "tr", 2.0),
    "ZEX": ("ex", "tz", -1.0),
    "REX": ("ex", "tr", 1.0),
    "ZVF": ("fz", "tz", 1.0),
    "RVF": ("fz", "tr", -1.0),
    "ZHF": ("fh", "tz", -1.0),
    "RHF": ("fh", "tr", 1.0),
    "THF": ("fh", "tt", -1.0),
}


def _g(x: float) -> str:
    return repr(float(x))


def write_input(
    path,
    *,
    depth: Sequence[float],
    vp: Sequence[float],
    vs: Sequence[float],
    density: Sequence[float],
    qp: Sequence[float],
    qs: Sequence[float],
    source_depth: float,
    receiver_depth: float,
    distances: Sequence[float],
    dt: float,
    n: int,
    t_start: float = 0.0,
    t_reduce: float = 0.0,
    sw_algorithm: int = 0,
    slowness_window: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    wavenumber_sampling: float = 2.5,
    aliasing_suppression: float = 0.1,
    filter_surface_effects: int = 0,
    wavelet_duration_samples: float = 4.0,
    flat_earth: bool = False,
    gradient_resolution: Sequence[float] = (0.001, 0.001, 0.001),
) -> None:
    """
    Write a QSEIS input file computing the Green's functions of all six
    source types with the tapered Heaviside wavelet (a step source).

    Inputs are in SI units (m, s, m/s, kg/m³, s/m; ``gradient_resolution``
    as fractions) and are converted to QSEIS's (km, km/s, g/cm³, s/km,
    percent). The model is QSEIS's: nodes from the free surface down, with
    values linear between nodes at different depths.
    """
    km = 1000.0
    lines = [
        _g(source_depth / km),
        _g(receiver_depth / km),
        "0 1",
        str(len(distances)),
        " ".join(_g(r / km) for r in distances),
        f"{_g(t_start)} {_g(dt * (n - 1))} {int(n)}",
        f"1 {_g(t_reduce / km)}",
        str(int(sw_algorithm)),
        " ".join(_g(s * km) for s in slowness_window),
        _g(wavenumber_sampling),
        _g(aliasing_suppression),
        str(int(filter_surface_effects)),
        "0 0.0",
        "0",
        f"{_g(wavelet_duration_samples)} 2",
        "(1.0,0.0)",
        "0",
        "# no roots",
        "0",
        "# no poles",
        "1 1 1 1 1 1",
        " ".join(f"'{s}'" for s in SOURCES),
        "0",
        "0",
        "0.0",
        "1" if flat_earth else "0",
        " ".join(_g(100.0 * g) for g in gradient_resolution),
        str(len(depth)),
    ]
    for i, row in enumerate(zip(depth, vp, vs, density, qp, qs, strict=True)):
        d, a, b, r, p, s = row
        lines.append(
            f"{i + 1} {_g(d / km)} {_g(a / km)} {_g(b / km)} {_g(r / km)} "
            f"{_g(p)} {_g(s)}"
        )
    lines.append("0")
    Path(path).write_text("\n".join(lines) + "\n")


def read_traces(path) -> tuple[np.ndarray, np.ndarray]:
    """Times (s) and traces ``(distance, time)`` of a QSEIS output file."""
    table = np.loadtxt(path, skiprows=1, ndmin=2)
    return table[:, 0], np.ascontiguousarray(table[:, 1:].T)


def green_functions(
    *,
    workdir: str | os.PathLike | None = None,
    **inputs,
) -> dict:
    """
    Run QSEIS on the inputs of `write_input()` (keywords) and return its
    step-response Green's functions.

    Returns
    -------
    dict
        ``"time"``, the times of the samples in s after the origin time at
        distance zero (QSEIS's reduced time), and ``"data"``, a dict of
        basis component (`BASIS`) to ``(distance, time)`` displacement in m
        per N·m or N, Z up.
    """
    n_distances = len(inputs["distances"])
    with working_directory(workdir) as wd:
        outputs = {(s, e) for s, e, _ in BASIS.values()}
        # A kept workdir may hold an earlier run's traces, and QSEIS can
        # stop without error and without writing new ones.
        for source, ext in outputs:
            (wd / f"{source}.{ext}").unlink(missing_ok=True)
        write_input(wd / "qseis.inp", **inputs)
        proc = run_program("qseis", cwd=wd, stdin="qseis.inp\n", timeout=3600)
        files = {}
        for name, (source, ext, factor) in BASIS.items():
            path = wd / f"{source}.{ext}"
            if not path.is_file():
                raise ProgramError("qseis", proc.returncode, proc.stdout, proc.stderr)
            time, traces = read_traces(path)
            if traces.shape != (n_distances, inputs["n"]):
                raise ProgramError("qseis", proc.returncode, proc.stdout, proc.stderr)
            files[name] = factor * traces
    return {"time": time, "data": files}
