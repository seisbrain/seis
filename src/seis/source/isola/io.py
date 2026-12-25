"""
ISOLA's own files: the station table (``allstat.dat``), the inversion
settings (``inpinv.dat``), records (``<station>raw.dat``), the crustal model
(``crustal.dat``) and ISOLA's results (``inv1.dat``, ``inv3.dat``, ``corr<nn>.dat``).
Readers return the files as written, in seis's units (m, m/s, kg/m³,
s, Hz) and QuakeML's moment-tensor order.

Records hold the components north, east and vertical (up), in this order
(ISOLA's NS, EW, Z).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.io._source import source_text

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


def _lines(path, text: str | None) -> list[str]:
    return source_text(path, text=text).splitlines()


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
        A layered model of `seis.synthetic.hspec96.compute()`: ``depth_min``
        (m), ``vp``, ``vs`` (m/s), ``density`` (kg/m³), ``qp``, ``qs``.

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
            "depth_min": 1000.0 * v[:, 0],
            "vp": 1000.0 * v[:, 1],
            "vs": 1000.0 * v[:, 2],
            "density": 1000.0 * v[:, 3],
            "qp": v[:, 4],
            "qs": v[:, 5],
        }
    )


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
    "read_inpinv",
    "read_inv1",
    "read_inv3",
    "read_raw",
]
