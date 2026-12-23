"""
Hypoinverse station, delay, crust model and archive (phase) files.

`read_stations()`, `read_delays()`, `read_crh()`, `read_crt()` and
`read_archive()` read one file as written (raw): dicts of its columns,
numbers as float64, int64 or bool arrays and text as pandas ``str`` arrays
(Arrow-backed, moved from Rust without a copy; their values are Python
``str``), lengths in m (the files' km converted). Each takes a ``path`` (a
path, ``bytes`` or a file object, compressed or not) or ``text=``.
`read_inputs()` reads a station, archive and delay file as the inputs of
`seis.locate.hypoinverse.locate()` (analysis-ready).

Writers take the readers' columns, and text as any sequence of ``str``
too: lists, numpy ``U`` arrays, pandas ``str`` Series or pyarrow string
arrays; the file goes to ``path`` last, a path (written atomically) or a
binary file object. The archive writer writes a phase file for locating
(input fields only).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from seis._seis import hypoinverse as _hyp
from seis.core import tables as T
from seis.core._objects import unique_keys
from seis.core.select import NSLC
from seis.core.times import to_datetime64
from seis.io._source import source_text, text_arrays, write_text

if TYPE_CHECKING:
    from seis.locate.hypoinverse.core import CrustModel


def read_stations(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse station file (format #2) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns, one row per line: station, network, component, channel
        and location (text), latitude and longitude (degrees), elevation (m)
        and weight (0 to 1).
    """
    return text_arrays(_hyp.read_stations(source_text(path, text=text)))


def write_stations(
    station,
    network,
    channel,
    location,
    latitude,
    longitude,
    elevation,
    path,
    *,
    weight=None,
    component=None,
) -> None:
    """
    Write a Hypoinverse station file (format #2) from columns.

    Parameters
    ----------
    station, network, channel, location : sequence of str
        Codes of each station row.
    latitude, longitude : numpy.ndarray of float64
        Coordinates (degrees).
    elevation : numpy.ndarray of float64
        Elevations (m).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    weight : numpy.ndarray of float64, optional
        Weights in whole tenths from 0 to 1 (default 1).
    component : sequence of str, optional
        One-letter component codes (default blank).
    """
    text = _hyp.write_stations(
        station,
        network,
        channel,
        location,
        latitude,
        longitude,
        elevation,
        weight=weight,
        component=component,
    )
    write_text(path, text)


def read_delays(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse station delay file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file (it has no header line): a path, its contents, or a
        binary or text file object (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns: station and network (text) and delay (s).
    """
    return text_arrays(_hyp.read_delays(source_text(path, text=text)))


def write_delays(station, network, delay, path) -> None:
    """
    Write a Hypoinverse station delay file from columns.

    Parameters
    ----------
    station, network : sequence of str
        Codes of each row.
    delay : numpy.ndarray of float64
        Delays (s).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hyp.write_delays(station, network, delay))


def read_crh(path=None, *, text: str | None = None) -> tuple[str, CrustModel]:
    """
    Read a Hypoinverse CRH (layered) model file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    tuple of (str, CrustModel)
        The model's name and the model.
    """
    return _hyp.read_crh(source_text(path, text=text))


def write_crh(name: str, model: CrustModel, path) -> None:
    """
    Write a layered model as a Hypoinverse CRH file.

    Any number of layers is written; the original Hypoinverse 1.41 reads
    only the first 20 and ignores the rest without a word.

    Parameters
    ----------
    name : str
        The model's name (the file's first line).
    model : CrustModel
        A layered model (``CrustModel.layered``).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hyp.write_crh(name, model))


def read_crt(path=None, *, text: str | None = None) -> CrustModel:
    """
    Read a Hypoinverse CRT (travel-time table) model file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    CrustModel
        The table model.
    """
    return _hyp.read_crt(source_text(path, text=text))


def write_crt(model: CrustModel, path) -> None:
    """
    Write a travel-time table model as a Hypoinverse CRT file.

    Parameters
    ----------
    model : CrustModel
        A table model (``CrustModel.table``).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hyp.write_crt(model))


def read_archive(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse Y2000 archive (phase) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns per event: ``header_*`` (time as ``header_minute``, epoch
        seconds of the minute, plus ``header_seconds``; latitude and
        longitude in degrees; ``header_depth`` the model depth and
        ``header_geoid_depth`` the depth below sea level, in m;
        ``header_min_distance`` and the errors in m, ``header_error_*`` of
        shape ``(n, 3)``; ``header_datum`` in m above sea level),
        ``has_terminator`` and ``terminator_*`` (``terminator_depth`` in
        m; ``terminator_hour``, ``terminator_minute`` and
        ``terminator_seconds`` the clock fields as written, without a
        date). Per
        station line: ``phase_event`` (event row), ``phase_*`` (distance in
        m, takeoff in degrees from down, azimuth in degrees from north),
        ``has_p``/``has_s`` and ``p_*``/``s_*`` (times as epoch seconds,
        residuals and delays in s). Missing readings and terminators have NaN
        floats, -1 integers and empty text; blank latitudes, longitudes and
        depths read as 0. The file holds km; the columns are metres.
    """
    return text_arrays(_hyp.read_archive(source_text(path, text=text)))


def write_archive(columns: dict, path) -> None:
    """
    Write a Hypoinverse Y2000 archive (phase) file for locating.

    Parameters
    ----------
    columns : dict
        Columns as `read_archive()` returns them: per event
        ``header_*``, ``has_terminator`` and ``terminator_*``, and per
        station line ``phase_event`` (event row, non-decreasing),
        ``phase_*``, ``has_p``/``has_s`` and ``p_*``/``s_*``. Every column
        must be present. Lengths are metres (the file holds km).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object. It
        gets the input fields only (times, epicenters, depths, event IDs,
        codes, remarks, weight codes and fix codes).

    Raises
    ------
    ValueError
        If a value does not fit its columns, or a station code is blank in
        its first four characters or starts with ``$``: such a line would
        end the event or be skipped when the file is read.
    """
    write_text(path, _hyp.write_archive(columns))


def read_inputs(
    stations, archive, *, delays=None
) -> tuple[T.EventTables, pd.DataFrame, pd.DataFrame]:
    """
    Read Hypoinverse station, archive and delay files as the inputs of
    `seis.locate.hypoinverse.locate()`.

    ```python
    catalog, stations, delays = hypo.io.read_inputs("a.sta", "a.phs", delays="a.del")
    located = hypo.locate(catalog, stations, model, delays=delays)
    ```

    Parameters
    ----------
    stations : str, os.PathLike, bytes or file object
        A station file (format #2): a path, its contents, or a binary or
        text file object (compressed or not), as for `read_stations()`.
    archive : str, os.PathLike, bytes or file object
        A Y2000 archive (phase) file, likewise.
    delays : str, os.PathLike, bytes or file object, optional
        A station delay file, likewise.

    Returns
    -------
    catalog : seis.core.tables.EventTables
        The events, by their Hypoinverse numbers (the second of a number is
        ``<number>#2``), with their P and S picks. A weight code of 1 to 3 is
        the pick uncertainty (s) to which `locate()` gives that code, and a
        pick of code 4 or more is rejected. A header with an epicentre is an
        origin; the trials of the terminator lines are not read.
    stations : pandas.DataFrame
        The station table, without the stations of weight 0.
    delays : pandas.DataFrame
        ``network``, ``station``, ``p_delay`` and ``s_delay`` (s) of the
        stations in the table. The file has one delay for both; with a
        ``vp_vs_ratio`` Hypoinverse multiplies it for S by that ratio.
    """
    st = pd.DataFrame(read_stations(stations))
    if not st["weight"].isin([0.0, 1.0]).all():
        raise ValueError("stations: a weight between 0 and 1 is not supported")
    st = st[st["weight"] == 1.0].drop(columns=["weight", "component"])
    st["location"] = st["location"].replace("--", "")
    d = read_archive(archive)
    ids = pd.Series(unique_keys([str(i) for i in d["header_event_id"]]), dtype="str")
    blank = d["header_depth"] == 0.0  # as the file says that there is none
    given = (d["header_latitude"] != 0.0) & (d["header_longitude"] != 0.0)
    origins = pd.DataFrame(
        {
            "event_id": ids,
            "time": to_datetime64(d["header_minute"] + d["header_seconds"]),
            "latitude": d["header_latitude"],
            "longitude": d["header_longitude"],
            "depth": np.where(blank, np.nan, d["header_depth"] - d["header_datum"]),
            "preferred": True,
        }
    )[given]
    limits = np.array([np.nan, *_hyp.DEFAULTS["weight_thresholds"][1:]])
    picks = []
    for phase in "PS":
        has = d[f"has_{phase.lower()}"]
        code = d[f"{phase.lower()}_weight_code"][has]
        picks.append(
            pd.DataFrame(
                {
                    "line": np.flatnonzero(has),
                    "event_id": ids.iloc[d["phase_event"][has]].array,
                    "time": to_datetime64(d[f"{phase.lower()}_time"][has]),
                    **{c: d[f"phase_{c}"][has] for c in NSLC},
                    "phase_hint": phase,
                    "uncertainty": np.where(code < 4, limits[code % 4], np.nan),
                    "evaluation_status": np.where(code < 4, "", "rejected"),
                }
            )
        )
    table = pd.concat(picks).sort_values("line", kind="stable", ignore_index=True)
    table["location"] = table["location"].replace("--", "")
    catalog = T.to_tables(
        {
            "events": pd.DataFrame({"event_id": ids}),
            "origins": origins,
            "picks": table.drop(columns="line"),
        }
    )
    de = pd.DataFrame(read_delays(text="") if delays is None else read_delays(delays))
    # The last line of a station counts, as in Hypoinverse.
    de = de.drop_duplicates(["network", "station"], keep="last")
    de = de.merge(st[["network", "station"]].drop_duplicates())
    de = de.rename(columns={"delay": "p_delay"}).assign(s_delay=lambda t: t["p_delay"])
    return catalog, st.reset_index(drop=True), de


__all__ = [
    "read_archive",
    "read_crh",
    "read_crt",
    "read_delays",
    "read_inputs",
    "read_stations",
    "write_archive",
    "write_crh",
    "write_crt",
    "write_delays",
    "write_stations",
]
