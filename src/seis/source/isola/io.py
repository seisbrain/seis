"""
ISOLA's own files: the station table (``allstat.dat``), the inversion
settings (``inpinv.dat``), records (``<station>raw.dat``), elementary
seismograms (``elemse<nn>.dat``), the crustal model (``crustal.dat``)
and ISOLA's results (``inv1.dat``, ``inv3.dat``, ``corr<nn>.dat``).
Readers return the files as written, in seis's units (m, m/s, kg/m³,
s, Hz) and QuakeML's moment-tensor order; writers take them.

The elementary seismograms of an ISOLA file are those of its six basis
tensors (Kikuchi & Kanamori, 1991), which `read_elemse()` returns;
`read_elemse_inputs()` returns those of the unit elements ``Mrr, Mtt,
Mpp, Mrt, Mrp, Mtp`` that `seis.source.isola.moment_tensors_arrays()`
takes, and `write_elemse()` converts them back. Records and elementary
seismograms hold the components north, east and vertical (up), in this
order (ISOLA's NS, EW, Z).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from seis.io._source import open_source, source_text, write_bytes, write_text

MODES = {1: "full", 2: "deviatoric", 3: "double_couple", 4: "fixed"}
"""ISOLA's inversion modes (``inpinv.dat``) and seis's names."""

ALLSTAT_COLUMNS = (
    "station",
    "use",
    "weight_n",
    "weight_e",
    "weight_z",
    "f1",
    "f2",
    "f3",
    "f4",
)
"""The columns of `read_allstat()`."""

INV1_COLUMNS = (
    "point",
    "shift",
    "correlation",
    "scalar_moment",
    "double_couple",
    "strike_1",
    "dip_1",
    "rake_1",
    "strike_2",
    "dip_2",
    "rake_2",
)
"""The columns of `read_inv1()`."""

CORR_COLUMNS = (
    "point",
    "time_shift",
    "correlation",
    "strike_1",
    "dip_1",
    "rake_1",
    "strike_2",
    "dip_2",
    "rake_2",
    "double_couple",
    "iso",
    "misfit",
    "scalar_moment",
)
"""The columns of `read_corr()`."""

# Element seismograms (Mrr..Mtp) of the basis ones (e1..e6), and back:
# G_rr = (e4 + e5 + e6)/3, G_tt = (-2 e4 + e5 + e6)/3,
# G_pp = (e4 - 2 e5 + e6)/3, G_rt = e2, G_rp = e3, G_tp = -e1.
_FROM_BASIS = np.array(
    [
        [0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3],
        [0.0, 0.0, 0.0, -2 / 3, 1 / 3, 1 / 3],
        [0.0, 0.0, 0.0, 1 / 3, -2 / 3, 1 / 3],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)
# e1 = -G_tp, e2 = G_rt, e3 = G_rp, e4 = G_rr - G_tt, e5 = G_rr - G_pp,
# e6 = G_rr + G_tt + G_pp.
_TO_BASIS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    ]
)


def _rows(table: pd.DataFrame) -> Iterable[Any]:
    """The rows of ``table`` as named tuples."""
    return table.itertuples(index=False)


def _lines(path, text: str | None) -> list[str]:
    return source_text(path, text=text).splitlines()


def _write_lines(path, lines: list[str]) -> None:
    write_text(path, "\n".join(lines) + "\n")


def _numbers(line: str, n: int, what: str) -> list[float]:
    words = line.replace(",", " ").split()
    try:
        values = [float(w) for w in words[:n]]
    except ValueError:
        values = []
    if len(values) < n:
        raise ValueError(f"{what}: expected {n} numbers, got {line!r}")
    return values


def _integers(line: str, n: int, what: str) -> list[int]:
    values = _numbers(line, n, what)
    if not all(np.isfinite(v) and v == int(v) for v in values):
        raise ValueError(f"{what}: expected {n} integers, got {line!r}")
    return [int(v) for v in values]


def _integer_columns(out: pd.DataFrame, columns, what: str) -> pd.DataFrame:
    for c in columns:
        v = out[c].to_numpy()
        if not (np.isfinite(v).all() and (v == np.round(v)).all()):
            raise ValueError(f"{what}: column {c} must hold integers")
        out[c] = v.astype(np.int64)
    return out


def read_allstat(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read ISOLA's station table (``allstat.dat``) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not). Per line a station code, its use flag (0 or
        1), the weights of its NS, EW and Z components and its band ``f1
        f2 f3 f4`` (Hz).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns `ALLSTAT_COLUMNS`: ``station``, ``use`` (bool), the weights
        ``weight_n``, ``weight_e``, ``weight_z`` and ``f1`` to ``f4``
        (Hz), one row per line.

    Raises
    ------
    ValueError
        For a line without a code and eight numbers.
    """
    rows = []
    for line in _lines(path, text):
        if not line.strip():
            continue
        name, *rest = line.split(maxsplit=1)
        v = _numbers(rest[0] if rest else "", 8, f"allstat station {name}")
        rows.append((name, v[0] != 0, *v[1:]))
    out = pd.DataFrame(rows, columns=list(ALLSTAT_COLUMNS))
    for c in ALLSTAT_COLUMNS[2:]:
        out[c] = out[c].astype(np.float64)
    out["use"] = out["use"].astype(bool)
    return out


def write_allstat(table: pd.DataFrame, path) -> None:
    """
    Write ISOLA's station table (``allstat.dat``).

    Parameters
    ----------
    table : pandas.DataFrame
        The columns of `read_allstat()`.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    lines = [
        f"{r.station} {int(bool(r.use))} {r.weight_n:g} {r.weight_e:g} {r.weight_z:g} "
        f"{r.f1:9.4f} {r.f2:9.4f} {r.f3:9.4f} {r.f4:9.4f}"
        for r in _rows(table)
    ]
    _write_lines(path, lines)


def read_inpinv(path=None, *, text: str | None = None) -> dict:
    """
    Read ISOLA's inversion settings (``inpinv.dat``) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not). Comment lines followed by the mode, the time
        step, the number of trial sources, the time shifts (first, step,
        last, in samples), the number of subevents, the band and the data
        variance.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    dict
        ``mode`` (ISOLA's code, 1 to 4; `MODES` names them), ``dt`` (s),
        ``n_sources``,
        ``shift_first``, ``shift_step``, ``shift_last`` (samples),
        ``n_subevents``, ``band`` (``f1`` to ``f4``, Hz) and
        ``data_variance`` (m²).

    Raises
    ------
    ValueError
        For a file without these values or an unknown mode.
    """
    lines = _lines(path, text)
    if len(lines) < 16:
        raise ValueError(f"inpinv.dat has {len(lines)} lines, not 16")
    mode = _integers(lines[1], 1, "mode")[0]
    if mode not in MODES:
        raise ValueError(f"unknown inversion mode {mode}")
    first, step, last = _integers(lines[8], 3, "time shifts")
    return {
        "mode": mode,
        "dt": _numbers(lines[3], 1, "time step")[0],
        "n_sources": _integers(lines[5], 1, "trial sources")[0],
        "shift_first": first,
        "shift_step": step,
        "shift_last": last,
        "n_subevents": _integers(lines[10], 1, "subevents")[0],
        "band": tuple(_numbers(lines[13], 4, "band")),
        "data_variance": _numbers(lines[15], 1, "data variance")[0],
    }


def write_inpinv(settings: dict, path) -> None:
    """
    Write ISOLA's inversion settings (``inpinv.dat``).

    Parameters
    ----------
    settings : dict
        The keys of `read_inpinv()`: ``mode`` (ISOLA's code, `MODES`),
        ``dt`` (the records' time step, s), ``n_sources`` (trial sources,
        ``elemse01.dat`` ...), ``shift_first``, ``shift_step`` and
        ``shift_last`` (samples), ``n_subevents``, ``band`` (``f1`` to
        ``f4``, Hz; ISOLA reads the bands of ``allstat.dat``) and
        ``data_variance`` (m²). ISOLA searches the time shifts
        ``shift_first``, ``shift_first + shift_step`` and on up to
        ``shift_last``, as `seis.source.isola.moment_tensors_arrays()`
        with ``time_shift_min``, ``time_shift_step`` and
        ``time_shift_max`` of these times ``dt``.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    keys = (
        "mode",
        "dt",
        "n_sources",
        "shift_first",
        "shift_step",
        "shift_last",
        "n_subevents",
        "band",
        "data_variance",
    )
    if missing := [k for k in keys if k not in settings]:
        raise ValueError(f"settings needs {', '.join(missing)}")
    mode, dt, n_sources, shift_first, shift_step, shift_last, n_subevents, band = (
        settings[k] for k in keys[:-1]
    )
    if mode not in MODES:
        raise ValueError(f"mode must be one of {tuple(MODES)}, not {mode!r}")
    # ISOLA's comment lines (its example's "12 shifts" corrected to 13)
    lines = [
        "    mode of inversion: 1=full MT, 2=deviatoric MT (recommended), 3= DC MT, "
        "4=known fixed DC MT",
        str(mode),
        "    time step of XXXRAW.DAT files (in sec)",
        f"{dt:.10g}",
        "    number of trial source positions (isourmax), max. 51",
        str(n_sources),
        "    trial time shifts (max. 100 shifts): from (>-3500), step, to (<3500)",
        "    example: -10,5,50 means -10dt to 50dt, step = 5dt, i.e. 13 shifts",
        f"{shift_first} {shift_step} {shift_last}",
        "    number of subevents to be searched (isubmax), ",
        str(n_subevents),
        "    filter (f1,f2,f3,f4); flat band-pass between f2, f3",
        "    cosine tapered between f1, f2 and between f3, f4",
        " ".join(f"{f:g}" for f in band),
        "    guess of data variance (important only for absolute value of the "
        "parameter variance)",
        f"{settings['data_variance']:.6e}",
    ]
    _write_lines(path, lines)


def read_raw(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read an ISOLA record (``<station>raw.dat``) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not). Per line the time (s from the origin time)
        and the NS, EW and Z samples.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns ``time`` (s), ``n``, ``e``, ``z``.

    Raises
    ------
    ValueError
        For a line without four numbers.
    """
    rows = [
        _numbers(line, 4, "raw record") for line in _lines(path, text) if line.strip()
    ]
    return pd.DataFrame(
        np.array(rows, dtype=np.float64).reshape(-1, 4), columns=["time", "n", "e", "z"]
    )


def write_raw(data, path, *, dt: float) -> None:
    """
    Write an ISOLA record (``<station>raw.dat``).

    Parameters
    ----------
    data : array_like of float
        Shape (3, time): NS, EW and Z, sample 0 at the origin time.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    dt : float
        The time step (s).
    """
    d = np.asarray(data, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != 3:
        raise ValueError(f"data must have shape (3, time), not {d.shape}")
    t = np.arange(d.shape[1]) * dt
    _write_lines(
        path, [" ".join(f"{v:14.6e}" for v in row) for row in np.column_stack([t, d.T])]
    )


def read_elemse(path, *, n_stations: int) -> np.ndarray:
    """
    Read an ISOLA file of elementary seismograms (``elemse<nn>.dat``) as
    written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object
        The file: a path, its contents, or a binary file object
        (compressed or not); binary (stream) little-endian float32, per
        station, per basis tensor and per sample the time and the NS, EW
        and Z samples. The file is binary, so there is no ``text=``.
    n_stations : int
        Stations in the file (the lines of ``allstat.dat``).

    Returns
    -------
    numpy.ndarray
        Shape (station, 6, time, 4): per station and basis tensor
        ``e1`` to ``e6`` (Kikuchi & Kanamori, 1991), per sample the time
        (s) and the NS, EW and Z samples (m for 1 N·m).

    Raises
    ------
    ValueError
        If the file's size is not that of ``n_stations`` stations.
    """
    source = open_source(path)
    data = source.data()
    raw = np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
    per = int(n_stations) * 6 * 4
    if n_stations < 1 or raw.size == 0 or len(data) % 4 or raw.size % per:
        raise ValueError(
            f"{source.name}: {len(data)} bytes are not the elementary "
            f"seismograms of {n_stations} stations"
        )
    return raw.reshape(n_stations, 6, -1, 4).astype(np.float64)


def read_elemse_inputs(path, *, n_stations: int) -> np.ndarray:
    """
    Read an ISOLA file of elementary seismograms (``elemse<nn>.dat``) as
    the elementary seismograms of
    `seis.source.isola.moment_tensors_arrays()`.

    Parameters
    ----------
    path, n_stations : optional
        As `read_elemse()`.

    Returns
    -------
    numpy.ndarray
        Shape (station, 3, 6, time): the seismograms of the unit elements
        ``Mrr, Mtt, Mpp, Mrt, Mrp, Mtp`` (1 N·m each) at the components
        NS, EW, Z.

    Raises
    ------
    ValueError
        As `read_elemse()`.
    """
    basis = read_elemse(path, n_stations=n_stations)[..., 1:]
    # (station, basis, time, component) -> (station, component, element, time)
    return np.einsum("ek,sktc->scet", _FROM_BASIS, basis)


def write_elemse(elementary, path, *, dt: float) -> None:
    """
    Write an ISOLA file of elementary seismograms (``elemse<nn>.dat``).

    Parameters
    ----------
    elementary : array_like of float
        Shape (station, 3, 6, time), as `read_elemse_inputs()` returns.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    dt : float
        The time step (s).
    """
    g = np.asarray(elementary, dtype=np.float64)
    if g.ndim != 4 or g.shape[1:3] != (3, 6):
        raise ValueError(
            f"elementary must have shape (station, 3, 6, time), not {g.shape}"
        )
    basis = np.einsum("ke,scet->sktc", _TO_BASIS, g)
    t = np.broadcast_to(np.arange(g.shape[3]) * dt, basis.shape[:3])[..., None]
    write_bytes(path, np.concatenate([t, basis], axis=-1).astype("<f4").tobytes())


def read_crustal(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read ISOLA's crustal model (``crustal.dat``) as written, in seis's
    units.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not). Two title lines, the number of layers, a
        header line and per layer its top (km), Vp, Vs (km/s), density
        (g/cm³), Qp and Qs.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        A layered model of `seis.greens.hspec96.compute()`: ``top`` (m),
        ``vp``, ``vs`` (m/s), ``density`` (kg/m³), ``qp``, ``qs``.

    Raises
    ------
    ValueError
        For a file without the layers it announces.
    """
    lines = _lines(path, text)
    if len(lines) < 4:
        raise ValueError("crustal.dat is too short")
    n = _integers(lines[2], 1, "number of layers")[0]
    rows = lines[5 : 5 + n]
    if n < 1 or len(rows) < n:
        raise ValueError(f"crustal.dat announces {n} layers and has {len(rows)}")
    v = np.array([_numbers(r, 6, "layer") for r in rows], dtype=np.float64)
    return pd.DataFrame(
        {
            "top": 1000.0 * v[:, 0],
            "vp": 1000.0 * v[:, 1],
            "vs": 1000.0 * v[:, 2],
            "density": 1000.0 * v[:, 3],
            "qp": v[:, 4],
            "qs": v[:, 5],
        }
    )


def write_crustal(model: pd.DataFrame, path, *, title: str = "Crustal model") -> None:
    """
    Write ISOLA's crustal model (``crustal.dat``).

    Parameters
    ----------
    model : pandas.DataFrame
        The columns of `read_crustal()`, in seis's units.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    title : str, default "Crustal model"
        The title line.
    """
    lines = [
        title,
        "number of layers ",
        f"{len(model):5d}",
        "Parameters of the layers",
        "depth of layer top(km)   Vp(km/s)    Vs(km/s)    Rho(g/cm**3)    Qp     Qs",
    ]
    lines += [
        f"{r.top / 1000:9.3f} {r.vp / 1000:20.3f} {r.vs / 1000:12.3f} "
        f"{r.density / 1000:13.3f} {r.qp:14.1f} {r.qs:6.1f}"
        for r in _rows(model)
    ]
    lines.append("*" * 73)
    _write_lines(path, lines)


def read_inv1(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read the table of trial sources of ISOLA's results (``inv1.dat``) as
    written: the best time shift of every trial source of the first
    subevent.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file ISOLA writes: a path, its contents, or a binary or text
        file object (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns `INV1_COLUMNS`: ``point`` (from 1), ``shift`` (samples),
        ``correlation``, ``scalar_moment`` (N·m), ``double_couple`` (%)
        and the two nodal planes (degrees).

    Raises
    ------
    ValueError
        For a file without that table.
    """
    lines = _lines(path, text)
    try:
        start = next(i for i, line in enumerate(lines) if "isour,ishift,corr" in line)
    except StopIteration:
        raise ValueError("inv1.dat has no table of trial sources") from None
    rows = []
    for line in lines[start + 1 :]:
        words = line.split()
        if len(words) != len(INV1_COLUMNS):
            break
        rows.append([float(w) for w in words])
    out = pd.DataFrame(
        np.array(rows, dtype=np.float64).reshape(-1, len(INV1_COLUMNS)),
        columns=list(INV1_COLUMNS),
    )
    return _integer_columns(out, ("point", "shift"), "inv1.dat")


def read_inv3(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read ISOLA's moment tensors (``inv3.dat``) as written, one per
    subevent.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file ISOLA writes: a path, its contents, or a binary or text
        file object (compressed or not). Per subevent the trial source,
        the time shift (samples) and the tensor.
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns ``point`` (from 1), ``shift`` (samples) and ``m_rr``,
        ``m_tt``, ``m_pp``, ``m_rt``, ``m_rp``, ``m_tp`` (N·m).

    Raises
    ------
    ValueError
        For a line without eight numbers.
    """
    rows = [_numbers(line, 8, "inv3") for line in _lines(path, text) if line.strip()]
    out = pd.DataFrame(
        np.array(rows, dtype=np.float64).reshape(-1, 8),
        columns=["point", "shift", "m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"],
    )
    return _integer_columns(out, ("point", "shift"), "inv3.dat")


def read_corr(path=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read ISOLA's space-time grid of results (``corr<nn>.dat``) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file ISOLA writes for a subevent: a path, its contents, or a
        binary or text file object (compressed or not).
    text : str, optional
        Its text, instead of ``path``.

    Returns
    -------
    pandas.DataFrame
        Columns `CORR_COLUMNS`: ``point`` (from 1), ``time_shift`` (s),
        ``correlation``, the two nodal planes (degrees),
        ``double_couple`` and ``iso`` (%), ``misfit`` (ISOLA's weighted
        residual) and ``scalar_moment`` (N·m), one row per trial source
        and time shift.

    Raises
    ------
    ValueError
        For a line of the grid without its 13 numbers.
    """
    rows = [
        _numbers(line, len(CORR_COLUMNS), "corr")
        for line in _lines(path, text)
        if line.strip() and not line.strip().startswith("2D")
    ]
    out = pd.DataFrame(
        np.array(rows, dtype=np.float64).reshape(-1, len(CORR_COLUMNS)),
        columns=list(CORR_COLUMNS),
    )
    return _integer_columns(out, ("point",), "corr.dat")


__all__ = [
    "ALLSTAT_COLUMNS",
    "CORR_COLUMNS",
    "INV1_COLUMNS",
    "MODES",
    "read_allstat",
    "read_corr",
    "read_crustal",
    "read_elemse",
    "read_elemse_inputs",
    "read_inpinv",
    "read_inv1",
    "read_inv3",
    "read_raw",
    "write_allstat",
    "write_crustal",
    "write_elemse",
    "write_inpinv",
    "write_raw",
]
