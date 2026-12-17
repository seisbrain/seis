"""
Hypoinverse station, delay, crust model and archive (phase) files.

`read_stations()`, `read_delays()`, `read_crh()`, `read_crt()` and
`read_archive()` read one file as written (raw): dicts of its columns,
numbers as float64, int64 or bool arrays and text as pandas ``str`` arrays
(Arrow-backed, moved from Rust without a copy; their values are Python
``str``), lengths in m (the files' km converted). Each takes a ``path`` (a
path, ``bytes`` or a file object, compressed or not) or ``text=``.
`read_inputs()` reads a station, archive and delay file as the arrays of
`seis.locate.hypoinverse.locate_arrays()` (analysis-ready).

Writers take the readers' columns, and text as any sequence of ``str``
too: lists, numpy ``U`` arrays, pandas ``str`` Series or pyarrow string
arrays; the file goes to ``path`` last, a path (written atomically) or a
binary file object. The archive writer writes a phase file for locating
(input fields only).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa

from seis._seis import hypoinverse as _hyp
from seis.io._source import source_text, write_text

if TYPE_CHECKING:
    from seis.locate.hypoinverse.core import CrustModel


def _text_arrays(columns: dict) -> dict:
    """
    The dict with its text columns (pyarrow ``large_string`` arrays from
    the binding) as pandas ``str`` arrays, without a copy.
    """
    return {
        k: pd.array(v, dtype="str") if isinstance(v, pa.Array) else v
        for k, v in columns.items()
    }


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
    return _text_arrays(_hyp.read_stations(source_text(path, text=text)))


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
    return _text_arrays(_hyp.read_delays(source_text(path, text=text)))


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
    return _text_arrays(_hyp.read_archive(source_text(path, text=text)))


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
    """
    write_text(path, _hyp.write_archive(columns))


#: The line bookkeeping columns of `read_inputs()`.
_LINES = ("pick_line", "skipped_event", "skipped_line")


def read_inputs(
    stations,
    archive,
    *,
    delays=None,
    letters: tuple[int, int, int, int] = (5, 2, 3, 2),
    trials: str = "terminator",
) -> tuple[dict, dict]:
    """
    Read Hypoinverse station, archive and delay files as the inputs of
    `seis.locate.hypoinverse.locate_arrays()`.

    The picks are matched to the stations as Hypoinverse does. The first
    dict passes directly to `seis.locate.hypoinverse.locate_arrays()`, the
    second joins the picks back to the archive's lines:

    ```python
    data, lines = hypo.io.read_inputs("stations.sta", "archive.phs")
    out = hypo.locate_arrays(**data, p_model=crh)
    ```

    Parameters
    ----------
    stations : str, os.PathLike, bytes or file object
        A station file (format #2): a path, its contents, or a binary or
        text file object (compressed or not), as for `read_stations()`.
    archive : str, os.PathLike, bytes or file object
        A Y2000 archive (phase) file, likewise.
    delays : str, os.PathLike, bytes or file object, optional
        A station delay file, likewise; no delays when not given.
    letters : tuple of int, default (5, 2, 3, 2)
        Letters of the station, network, channel and location codes that
        must match, as Hypoinverse's ``LET`` command.
    trials : str, default "terminator"
        Where the trials come from: ``"none"``, ``"terminator"`` or
        ``"header"`` lines.

    Returns
    -------
    data : dict
        The station, pick and trial arrays of ``locate_arrays`` (trial
        depths in m are model depths). The station arrays follow the
        station file's rows, as `read_stations()` reads them, so
        ``pick_station`` indexes those rows (and their codes).
    lines : dict
        The archive's lines: ``pick_line``, the station line of each pick
        within its event (counted from 0, an index into that event's
        station lines of `read_archive()`), and the lines left out (unknown
        stations or outside the time window) as ``skipped_event`` (event
        row) and ``skipped_line`` (station line within it).
    """
    data = _hyp.read_dataset(
        source_text(stations),
        source_text(archive),
        delays="" if delays is None else source_text(delays),
        letters=letters,
        trials=trials,
    )
    return data, {key: data.pop(key) for key in _LINES}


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
