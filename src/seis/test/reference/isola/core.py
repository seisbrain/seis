"""Run ISOLA's ``isola_nocova``, ``isola_gr_xyz`` and ``isola_elemse``.

The run files are written here, not with the port's writers
(`seis.source.isola.io`), so that a mistake in those cannot reach both sides
of a comparison; ISOLA's results are read with the port's readers.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from seis.source.isola import io
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: ISOLA's fixed record length (``NBO``, ``ntim``): every record and
#: elementary seismogram has exactly this many samples.
MAX_SAMPLES = 1024

#: ISOLA's most stations (``NBS``, ``nrp``).
MAX_STATIONS = 21

#: ISOLA's codes of the modes (``inpinv.dat``).
_MODES = {"full": 1, "deviatoric": 2, "double_couple": 3}


def _allstat(names, weights, freqmin, freqmax) -> str:
    """allstat.dat: per station the use flag, the weights of NS, EW and Z,
    and the band f1 to f4 (Hz; no tapers: f1 = f2 and f3 = f4)."""
    return "".join(
        f"{name} 1 {' '.join(f'{v:g}' for v in w)} "
        f"{a:9.4f} {a:9.4f} {b:9.4f} {b:9.4f}\n"
        for name, w, a, b in zip(names, weights, freqmin, freqmax, strict=True)
    )


def _inpinv(mode: str, dt, n_sources, shifts, band, data_variance) -> str:
    """inpinv.dat: each value after the comment lines ISOLA skips."""
    blocks = [
        (1, f"{_MODES[mode]}"),
        (1, f"{dt:.10g}"),
        (1, f"{n_sources}"),
        (2, " ".join(str(v) for v in shifts)),
        (1, "1"),  # subevents
        (2, " ".join(f"{v:g}" for v in band)),
        (1, f"{data_variance:.6e}"),
    ]
    return "".join("comment\n" * n + f"{value}\n" for n, value in blocks)


def _raw(record: np.ndarray, dt: float) -> str:
    """<station>raw.dat: the time (s), NS, EW and Z of each sample."""
    return "".join(
        f"{i * dt:14.6e} {' '.join(f'{v:14.6e}' for v in sample)}\n"
        for i, sample in enumerate(record.T)
    )


def _elemse(elements: np.ndarray, dt: float) -> bytes:
    """
    elemse<nn>.dat: single-precision records of the time and NS, EW and Z,
    by station, basis tensor and sample. ``elements`` are the seismograms
    (station, 3, 6, time) of the unit elements; the six basis tensors are
    those of Kikuchi & Kanamori (1991).
    """
    rr, tt, pp, rt, rp, tp = np.moveaxis(elements, 2, 0)
    basis = np.stack([-tp, rt, rp, rr - tt, rr - pp, rr + tt + pp], axis=1)
    out = np.empty((*basis.shape[:2], basis.shape[3], 4), dtype="<f4")
    out[..., 0] = np.arange(basis.shape[3]) * dt
    out[..., 1:] = np.moveaxis(basis, 2, 3)
    return out.tobytes()


def read_elemse_inputs(path: str | os.PathLike, *, n_stations: int) -> np.ndarray:
    """
    Read a file of elementary seismograms (``elemse<nn>.dat``, `_elemse()`) as
    those of the unit elements.

    Parameters
    ----------
    path : str or os.PathLike
        The file.
    n_stations : int
        Stations in the file (the lines of ``allstat.dat``).

    Returns
    -------
    numpy.ndarray
        Shape (station, 3, 6, time): the seismograms (m) of the unit elements
        ``Mrr .. Mtp`` (1 N·m each) at the components NS, EW, Z.
    """
    raw = np.fromfile(path, dtype="<f4").reshape(n_stations, 6, -1, 4)
    e1, e2, e3, e4, e5, e6 = np.moveaxis(raw[..., 1:].astype(np.float64), 1, 0)
    rr = (e4 + e5 + e6) / 3
    # (station, time, component) of each element
    return np.stack([rr, rr - e4, rr - e5, e2, e3, -e1], axis=1).transpose(0, 3, 1, 2)


def _crustal(model: pd.DataFrame) -> str:
    """crustal.dat: each layer's top (km), vp, vs (km/s), density (g/cm³),
    Qp and Qs."""
    columns = ["depth_min", "vp", "vs", "density", "qp", "qs"]
    layers = "".join(
        f"{top / 1000:9.3f} {vp / 1000:20.3f} {vs / 1000:12.3f} "
        f"{density / 1000:13.3f} {qp:14.1f} {qs:6.1f}\n"
        for top, vp, vs, density, qp, qs in model[columns].itertuples(index=False)
    )
    return (
        f"title\nnumber of layers\n{len(model):5d}\nparameters\ncolumns\n{layers}"
        f"{'*' * 73}\n"
    )


def invert(
    data,
    elementary,
    *,
    dt: float,
    freqmin,
    freqmax,
    weights=None,
    mode: str = "deviatoric",
    shift_first: int = -10,
    shift_step: int = 1,
    shift_last: int = 10,
    data_variance: float = 1.0,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 600.0,
) -> dict:
    """
    Run ``isola_nocova`` on records and elementary seismograms.

    Parameters
    ----------
    data : array_like of float
        Shape (station, 3, 1024): velocity records, NS, EW, Z, sample 0
        at the origin time.
    elementary : array_like of float
        Shape (trial source, station, 3, 6, 1024): the seismograms of the
        unit elements ``Mrr .. Mtp`` (`read_elemse_inputs()`).
    dt : float
        s.
    freqmin, freqmax : float or array_like of float
        The band per station (Hz): ISOLA's ``f1`` and ``f4``.
    weights : array_like of float, optional
        Shape (station, 3); all 1 if None.
    mode : str, default "deviatoric"
        `seis.source.isola.io.MODES`; ``"fixed"`` is not supported.
    shift_first, shift_step, shift_last : int
        The time shifts (samples), from ``shift_first`` to ``shift_last``.
    data_variance : float, default 1
        m².
    workdir : path, optional
        Keep the run's files there.
    timeout : float, optional
        Seconds.

    Returns
    -------
    dict
        ``inv1`` (`seis.source.isola.io.read_inv1()`), ``inv3``
        (`seis.source.isola.io.read_inv3()`) and ``corr``
        (`seis.source.isola.io.read_corr()`).
    """
    d = np.asarray(data, dtype=np.float64)
    g = np.asarray(elementary, dtype=np.float64)
    ns = d.shape[0]
    if d.shape != (ns, 3, MAX_SAMPLES) or g.shape[1:] != (ns, 3, 6, MAX_SAMPLES):
        raise ValueError(f"ISOLA takes records of exactly {MAX_SAMPLES} samples")
    if ns > MAX_STATIONS:
        raise ValueError(f"ISOLA takes at most {MAX_STATIONS} stations")
    if mode == "fixed":
        raise ValueError("the fixed mode is not supported")
    w = np.ones((ns, 3)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (ns, 3):
        raise ValueError(f"weights: shape {w.shape}, not ({ns}, 3)")
    fmin = np.broadcast_to(np.asarray(freqmin, dtype=np.float64), (ns,))
    fmax = np.broadcast_to(np.asarray(freqmax, dtype=np.float64), (ns,))
    names = [f"S{i:02d}" for i in range(ns)]
    with working_directory(workdir) as wd:
        (wd / "allstat.dat").write_text(_allstat(names, w, fmin, fmax), newline="\n")
        shifts = (shift_first, shift_step, shift_last)
        band = (fmin[0], fmin[0], fmax[0], fmax[0])
        (wd / "inpinv.dat").write_text(
            _inpinv(mode, dt, g.shape[0], shifts, band, data_variance), newline="\n"
        )
        (wd / "mechan.dat").write_text("\n", newline="\n")
        for name, record in zip(names, d, strict=True):
            (wd / f"{name}raw.dat").write_text(_raw(record, dt), newline="\n")
        for i, point in enumerate(g):
            (wd / f"elemse{i + 1:02d}.dat").write_bytes(_elemse(point, dt))
        run_program("isola_nocova", cwd=wd, stdin="\n", timeout=timeout)
        return {
            "inv1": io.read_inv1(wd / "inv1.dat"),
            "inv3": io.read_inv3(wd / "inv3.dat"),
            "corr": io.read_corr(wd / "corr01.dat"),
        }


def elementary_seismograms(
    velocity_model,
    *,
    north,
    east,
    depth: float,
    dt: float,
    xl: float | None = None,
    nfreq: int = 512,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 600.0,
) -> np.ndarray:
    """
    Run ``isola_gr_xyz`` and ``isola_elemse`` for one trial source.

    Parameters
    ----------
    velocity_model : pandas.DataFrame
        The columns of `seis.source.isola.io.read_crustal()`.
    north, east : array_like of float
        The stations' offsets from the epicentre (m).
    depth : float
        The source's depth below the model's top (m).
    dt : float
        s; the records last 1024 samples.
    xl : float, optional
        Bouchon's source spacing (m); twice the distance the fastest
        P wave travels in the record, plus twice the farthest station, if
        None.
    nfreq : int, default 512
        Frequencies computed.
    workdir : path, optional
        Keep the run's files there.
    timeout : float, optional
        Seconds per program.

    Returns
    -------
    numpy.ndarray
        Shape (station, 3, 6, 1024): the velocity seismograms of the unit
        elements ``Mrr .. Mtp`` for a step of moment, NS, EW, Z.
    """
    x = np.atleast_1d(np.asarray(north, dtype=np.float64))
    y = np.atleast_1d(np.asarray(east, dtype=np.float64))
    ns = len(x)
    if ns > MAX_STATIONS:
        raise ValueError(f"ISOLA takes at most {MAX_STATIONS} stations")
    tl = MAX_SAMPLES * dt
    if xl is None:
        xl = 2.0 * (
            float(velocity_model["vp"].max()) * tl + float(np.hypot(x, y).max())
        )
    with working_directory(workdir) as wd:
        (wd / "crustal.dat").write_text(_crustal(velocity_model), newline="\n")
        (wd / "grdat.hed").write_text(
            "&input\n"
            f"nc={len(velocity_model)}\nnfreq={nfreq}\ntl={tl}\naw=1.0\n"
            f"nr={ns}\nns=1\nxl={xl:.1f}\nikmax=100000\nuconv=0.1E-03\nfref=1.\n"
            "/end\n",
            newline="\n",
        )
        (wd / "station.dat").write_text(
            " Station co-ordinates\n x(N>0,km),y(E>0,km),z(km),azim.,dist.,stat.\n"
            + "".join(
                f"{a / 1000:12.4f} {b / 1000:12.4f} 0.0 0.0 0.0 S{i:02d}\n"
                for i, (a, b) in enumerate(zip(x, y, strict=True))
            ),
            newline="\n",
        )
        (wd / "source.dat").write_text(
            " Source parameters\n x(N>0,km),y(E>0,km),z(km),magnitude,date\n"
            f"0.0 0.0 {depth / 1000:.4f} 5.0 '20000101'\n",
            newline="\n",
        )
        # a step of moment (7), no duration, velocity output (2)
        (wd / "soutype.dat").write_text("7\n0.0\n0.0\n2\n", newline="\n")
        run_program("isola_gr_xyz", cwd=wd, timeout=timeout)
        run_program("isola_elemse", cwd=wd, timeout=timeout)
        return read_elemse_inputs(wd / "elemse.dat", n_stations=ns)
