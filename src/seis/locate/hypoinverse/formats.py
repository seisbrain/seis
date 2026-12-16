"""Hypoinverse station, delay, crust model and archive (phase) files.

Readers return dicts of columns: numbers as float64, int64 or bool arrays
and text as pandas ``str`` arrays (Arrow-backed, moved from Rust without a
copy; their values are Python ``str``). Writers take the same columns, and
text as any sequence of ``str`` too: lists, numpy ``U`` arrays, pandas
``str`` Series or pyarrow string arrays. The archive writer writes a phase
file for locating (input fields only).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa

from seis._seis import hypoinverse as _hyp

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


def read_stations(text: str) -> dict:
    """
    Read a Hypoinverse station file (format #2).

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    dict
        Columns, one row per line: station, network, component, channel
        and location (text), latitude and longitude (degrees), elevation (m)
        and weight (0 to 1).
    """
    return _text_arrays(_hyp.read_stations(text))


def write_stations(
    station,
    network,
    channel,
    location,
    latitude,
    longitude,
    elevation,
    *,
    weight=None,
    component=None,
) -> str:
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
    weight : numpy.ndarray of float64, optional
        Weights in whole tenths from 0 to 1 (default 1).
    component : sequence of str, optional
        One-letter component codes (default blank).

    Returns
    -------
    str
        The file's text.
    """
    return _hyp.write_stations(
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


def read_delays(text: str) -> dict:
    """
    Read a Hypoinverse station delay file.

    Parameters
    ----------
    text : str
        The file's text (it has no header line).

    Returns
    -------
    dict
        Columns: station and network (text) and delay (s).
    """
    return _text_arrays(_hyp.read_delays(text))


def write_delays(station, network, delay) -> str:
    """
    Write a Hypoinverse station delay file from columns.

    Parameters
    ----------
    station, network : sequence of str
        Codes of each row.
    delay : numpy.ndarray of float64
        Delays (s).

    Returns
    -------
    str
        The file's text.
    """
    return _hyp.write_delays(station, network, delay)


def read_crh(text: str) -> tuple[str, CrustModel]:
    """
    Read a Hypoinverse CRH (layered) model file.

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    tuple of (str, CrustModel)
        The model's name and the model.
    """
    return _hyp.read_crh(text)


def write_crh(name: str, model: CrustModel) -> str:
    """
    Write a layered model as a Hypoinverse CRH file.

    Parameters
    ----------
    name : str
        The model's name (the file's first line).
    model : CrustModel
        A layered model (``CrustModel.layered``).

    Returns
    -------
    str
        The file's text.
    """
    return _hyp.write_crh(name, model)


def read_crt(text: str) -> CrustModel:
    """
    Read a Hypoinverse CRT (travel-time table) model file.

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    CrustModel
        The table model.
    """
    return _hyp.read_crt(text)


def write_crt(model: CrustModel) -> str:
    """
    Write a travel-time table model as a Hypoinverse CRT file.

    Parameters
    ----------
    model : CrustModel
        A table model (``CrustModel.table``).

    Returns
    -------
    str
        The file's text.
    """
    return _hyp.write_crt(model)


def read_archive(text: str) -> dict:
    """
    Read a Hypoinverse Y2000 archive (phase) file.

    Parameters
    ----------
    text : str
        The file's text.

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
        m). Per station line: ``phase_event`` (event row),
        ``phase_*`` (distance in m, takeoff in degrees from down, azimuth
        in degrees from north), ``has_p``/``has_s`` and ``p_*``/``s_*``
        (times as epoch seconds). Missing readings and terminators have NaN
        floats, -1 integers and empty text; blank latitudes, longitudes and
        depths read as 0. The file holds km; the columns are metres.
    """
    return _text_arrays(_hyp.read_archive(text))


def write_archive(columns: dict) -> str:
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

    Returns
    -------
    str
        The file's text, with the input fields only (times, epicenters,
        depths, event IDs, codes, remarks, weight codes and fix codes).
    """
    return _hyp.write_archive(columns)


#: The line bookkeeping columns of `read_dataset()`.
_LINES = ("pick_line", "skipped_event", "skipped_line")


def read_dataset(
    stations: str,
    archive: str,
    *,
    delays: str = "",
    letters: tuple[int, int, int, int] = (5, 2, 3, 2),
    trials: str = "terminator",
) -> tuple[dict, dict]:
    """
    Read Hypoinverse station, archive and delay files for locating.

    The picks are matched to the stations as Hypoinverse does. The first
    dict passes directly to `seis.locate.hypoinverse.locate_arrays()`, the
    second joins the picks back to the archive's lines:

    ```python
    data, lines = hypo.read_dataset(stations, archive)
    out = hypo.locate_arrays(**data, p_model=crh)
    ```

    Parameters
    ----------
    stations : str
        Text of a station file (format #2).
    archive : str
        Text of a Y2000 archive (phase) file.
    delays : str, default ""
        Text of a station delay file.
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
        depths in m are model depths).
    lines : dict
        The archive's lines: ``pick_line``, the station line of each pick
        within its event (counted from 0, an index into that event's
        station lines of `read_archive()`), and the lines left out (unknown
        stations or outside the time window) as ``skipped_event`` (event
        row) and ``skipped_line`` (station line within it).
    """
    data = _hyp.read_dataset(
        stations, archive, delays=delays, letters=letters, trials=trials
    )
    return data, {key: data.pop(key) for key in _LINES}
