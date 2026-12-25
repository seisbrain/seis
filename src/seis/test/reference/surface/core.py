"""Run srfdis96, srfdrr96 and srfdrl96 on a layered model, sacmft96 on a record."""

from __future__ import annotations

import os
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.io import FortranFile

from seis.surface.core import _mode_table
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory
from seis.test.reference.hspec96.core import _model96

_INT, _REAL = np.dtype("i4"), np.dtype("f4")
#: The program of the derivatives, the file of the modes it reads and the
#: file it writes, of each wave.
_WAVES = {
    "love": ("srfdrl96", "tmpsrfi.06", "tmpsrfi.05"),
    "rayleigh": ("srfdrr96", "tmpsrfi.07", "tmpsrfi.08"),
}


#: A record of srfdis96: whether the mode exists, its number (from 1), and
#: two periods (s) with their phase velocities (km/s).
_MODE = np.dtype(
    [("exists", "i4"), ("mode", "i4"), ("period", "f4", 2), ("velocity", "f4", 2)]
)


def _modes(
    wd, velocity_model, periods, wave, n_modes, spherical, steps, group, timeout
) -> tuple[int, np.ndarray]:
    """Run srfdis96 in ``wd``: the number of layers, and a `_MODE` for each
    mode and period. With ``group`` it finds each mode at two periods."""
    model = velocity_model.rename(columns={"depth_min": "depth"})
    text = _model96(model.assign(qp=np.inf, qs=np.inf))
    if spherical:
        text = text.replace("FLAT EARTH", "SPHERICAL EARTH")
    wd.mkdir(exist_ok=True)
    (wd / "tmpsrfi.17").write_text(text)
    n = len(periods)
    with FortranFile(wd / "tmpsrfi.03", "w") as f:
        f.write_record(np.array([wave == "love", wave == "rayleigh", 0], _INT))
        f.write_record(
            np.array([n, n_modes], _INT),
            np.array([steps[0] / 1000.0, 0.0], _REAL),
            np.array([int(group)], _INT),
            np.array([steps[1]], _REAL),
        )
        f.write_record(np.asarray(periods, _REAL))
        for _ in range(n_modes):
            f.write_record(np.array([1, n], _INT))
    run_program("srfdis96", [], cwd=wd, timeout=timeout)
    with FortranFile(wd / _WAVES[wave][1], "r") as f:
        n_layers = int(f.read_ints(_INT)[0])
        for _ in range(3 + n_layers):  # the model, and the number of periods
            f.read_record("u1")
        return n_layers, np.concatenate(
            [f.read_record(_MODE) for _ in range(n * n_modes)]
        )


def _partials(wd, wave, n_layers, modes, shape, group, timeout) -> dict:
    """Run srfdrl96 or srfdrr96 on what `_modes()` left in ``wd``: its
    arrays (mode, period, layer), of the phase velocity or with ``group``
    of both."""
    program, _, out_file = _WAVES[wave]
    run_program(program, [], cwd=wd, timeout=timeout)
    names = ["phase_velocity", "dphase_dvs", "dphase_dthickness"]
    if group:
        names = ["group_velocity", "dgroup_dvs", "dgroup_dthickness", *names]
    if wave == "rayleigh":
        names += ["dphase_dvp", "dgroup_dvp"][: 1 + group]
    out = {
        name: np.full(shape + ((n_layers,) if "_d" in name else ()), np.nan)
        for name in names
    }
    with FortranFile(wd / out_file, "r") as f:
        for i in np.flatnonzero(modes["exists"]):
            where = np.unravel_index(i, shape)
            f.read_record("u1")  # which mode and period
            for velocity, dvs in pairwise(names):
                if not velocity.endswith("velocity"):
                    continue
                record = f.read_reals(_REAL)
                out[velocity][where], out[dvs][where] = record[0], record[1:]
                out[dvs.replace("dvs", "dthickness")][where] = f.read_reals(_REAL)
            for name in names:
                if name.endswith("dvp"):
                    out[name][where] = f.read_reals(_REAL)
    return out


def dispersion(
    velocity_model: pd.DataFrame,
    periods,
    *,
    wave: str = "rayleigh",
    n_modes: int = 1,
    spherical: bool = False,
    velocity_step: float = 5.0,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 60.0,
) -> pd.DataFrame:
    """
    The phase velocities of srfdis96 alone, as `seis.surface.dispersion()`.

    Those of a spherical earth are those of its flattened layers, which
    srfdrr96 and srfdrl96 correct (`sensitivity()`).

    Parameters
    ----------
    velocity_model : pandas.DataFrame
        A row per layer: ``depth_min`` (m), ``vp``, ``vs`` (m/s) and ``density``
        (kg/m³).
    periods : array_like of float
        Periods (s), increasing: the search for a mode starts at the last
        period's velocity.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        Number of modes.
    spherical : bool, default False
        Whether the model file says ``SPHERICAL EARTH``.
    velocity_step : float, default 5.0
        The step (m/s) of the search (``ddc``; surf96's default).
    workdir : path, optional
        Keep the files of the run there.
    timeout : float, optional
        Seconds for the run.

    Returns
    -------
    pandas.DataFrame
        As `seis.surface.dispersion()`, of phase velocities.
    """
    periods = np.asarray(periods, dtype=np.float64)
    args = (velocity_model, periods, wave, n_modes, spherical, (velocity_step, 0.0))
    with working_directory(workdir) as wd:
        _, modes = _modes(wd, *args, False, timeout)
    c = np.where(modes["exists"], 1000.0 * modes["velocity"][:, 0], np.nan)
    out = {"phase_velocity": c.reshape(n_modes, -1)}
    return _mode_table(out, periods, None, wave)


def sensitivity(
    velocity_model: pd.DataFrame,
    periods,
    *,
    wave: str = "rayleigh",
    n_modes: int = 1,
    spherical: bool = False,
    velocity_step: float = 5.0,
    period_step: float = 0.005,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 60.0,
) -> pd.DataFrame:
    """
    What srfdis96 and srfdrr96 or srfdrl96 give for a model, as
    `seis.surface.sensitivity()` (without the derivatives to the density,
    which the programs compute but do not write).

    Parameters
    ----------
    velocity_model : pandas.DataFrame
        A row per layer: ``depth_min`` (m), ``vp``, ``vs`` (m/s) and ``density``
        (kg/m³).
    periods : array_like of float
        Periods (s), increasing: the search for a mode starts at the last
        period's velocity.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"``.
    n_modes : int, default 1
        Number of modes.
    spherical : bool, default False
        Whether the model file says ``SPHERICAL EARTH``.
    velocity_step : float, default 5.0
        The step (m/s) of the search (``ddc``; surf96's default).
    period_step : float, default 0.005
        The relative step in period of the derivatives of the group velocity
        (``h``; surf96's default). The group velocity is the mean of those
        at the two periods.
    workdir : path, optional
        Keep the files of the runs there.
    timeout : float, optional
        Seconds per program run.

    Returns
    -------
    pandas.DataFrame
        As `seis.surface.sensitivity()`.
    """
    periods = np.asarray(periods, dtype=np.float64)
    steps = (velocity_step, period_step)
    args = (velocity_model, periods, wave, n_modes, spherical, steps)
    shape = (n_modes, len(periods))
    with working_directory(workdir) as wd:
        out, both = (
            _partials(
                wd / d, wave, *_modes(wd / d, *args, g, timeout), shape, g, timeout
            )
            for d, g in (("phase", False), ("group", True))
        )
    out |= {k: v for k, v in both.items() if "group" in k}
    for of in ("phase", "group"):
        out[f"{of}_velocity"] *= 1000.0
    depth = velocity_model["depth_min"].to_numpy()
    return _mode_table(out, periods, depth, wave)


#: Places of numbers in the header of a SAC file: 70 floats, 40 integers and
#: 192 characters, and -12345 where there is nothing.
_FLOATS = {"DELTA": 0, "B": 5, "E": 6, "O": 7, "DIST": 50}
_INTEGERS = {"NVHDR": 6, "NPTS": 9, "IFTYPE": 15, "LEVEN": 35}


def multiple_filter(
    data,
    step: float,
    distance: float,
    *,
    start: float = 0.0,
    wave: str = "rayleigh",
    periods: tuple[float, float],
    velocities: tuple[float, float] = (2000.0, 5000.0),
    alpha: float = 50.0,
    phase: bool = False,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 60.0,
) -> pd.DataFrame:
    """
    The largest envelopes of a record after the filters of sacmft96.

    Parameters
    ----------
    data : array_like
        The record, at most 64,000 samples.
    step : float
        The time (s) from one sample to the next.
    distance : float
        The distance (m) from the source.
    start : float, default 0.0
        The time (s) of the first sample after the source.
    wave : str, default "rayleigh"
        ``"rayleigh"`` or ``"love"`` (a name in the output, no more).
    periods, velocities : tuple of float
        The least and the largest period (s) and group velocity (m/s).
    alpha : float, default 50.0
        The width of the filters (``-a0``).
    phase : bool, default False
        Whether to give the phase velocities of a correlation of noise
        (``-PH``), a row for each number of cycles, instead of the group
        velocities.
    workdir : path, optional
        Keep the files of the run there.
    timeout : float, optional
        Seconds for the run.

    Returns
    -------
    pandas.DataFrame
        ``period`` (s, of the filter), ``instantaneous_period`` (s),
        ``velocity`` and ``uncertainty`` (m/s) and ``amplitude``, largest
        amplitude first for each period.
    """
    data = np.asarray(data, dtype=_REAL)
    floats, integers = np.full(70, -12345.0, _REAL), np.full(40, -12345, _INT)
    values = {"DELTA": step, "B": start, "O": 0.0, "DIST": distance / 1000.0}
    values["E"] = start + step * (len(data) - 1)
    for name, value in values.items():
        floats[_FLOATS[name]] = value
    for name, value in {"NVHDR": 6, "NPTS": len(data), "IFTYPE": 1, "LEVEN": 1}.items():
        integers[_INTEGERS[name]] = value
    slowest, fastest = (f"{v / 1000.0:.5f}" for v in velocities)
    arguments = ["-f", "a.sac", "-R" if wave == "rayleigh" else "-L"]
    arguments += ["-PMIN", f"{periods[0]:g}", "-PMAX", f"{periods[1]:g}"]
    arguments += ["-VMIN", slowest, "-VMAX", fastest, "-a0", f"{alpha:g}"]
    with working_directory(workdir) as wd:
        (wd / "a.sac").write_bytes(
            floats.tobytes() + integers.tobytes() + b"-12345  " * 24 + data.tobytes()
        )
        arguments += ["-PH"] if phase else []
        run_program("sacmft96", arguments, cwd=wd, timeout=timeout)
        text = (wd / ("phv96.disp" if phase else "mft96.disp")).read_text()
    rows = [line.split() for line in text.splitlines()]
    names = {4: "period", 16: "instantaneous_period", 5: "velocity"}
    names |= {6: "uncertainty", 9: "amplitude"}
    table = pd.DataFrame({n: [float(r[k]) for r in rows] for k, n in names.items()})
    return table.assign(
        velocity=1000.0 * table.velocity, uncertainty=1000.0 * table.uncertainty
    )
