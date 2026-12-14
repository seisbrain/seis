"""Hypoinverse station, delay, crust model and archive (phase) files.

Readers return dicts of columns: numbers as float64, int64 or bool arrays
and text as pandas ``str`` arrays (Arrow-backed, moved from Rust without a
copy; their values are Python ``str``). Writers take the same columns, and
text as any sequence of ``str`` too: lists, numpy ``U`` arrays, pandas
``str`` Series or pyarrow string arrays. The archive writer writes a phase
file for locating (input fields only).
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

from aseis._aseis import hypoinverse as _hyp

read_crh = _hyp.read_crh
read_crt = _hyp.read_crt
write_crh = _hyp.write_crh
write_crt = _hyp.write_crt
write_archive = _hyp.write_archive
write_delays = _hyp.write_delays
write_stations = _hyp.write_stations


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
    Read a station file (format #2): station, network, component, channel,
    location (text), latitude and longitude (degrees), elevation (m) and
    weight (0 to 1).
    """
    return _text_arrays(_hyp.read_stations(text))


def read_delays(text: str) -> dict:
    """Read a station delay file: station, network (text) and delay (s)."""
    return _text_arrays(_hyp.read_delays(text))


def read_archive(text: str) -> dict:
    """
    Read a Y2000 archive (phase) file. Per event: ``header_*`` (time as
    ``header_minute``, epoch seconds of the minute, plus ``header_seconds``;
    latitude and longitude in degrees; ``header_depth`` the model depth and
    ``header_geoid_depth`` the depth below sea level, in km; errors in km,
    ``header_error_*`` of shape ``(n, 3)``), ``has_terminator`` and
    ``terminator_*``. Per station line: ``phase_event`` (event row),
    ``phase_*`` (distance in km, takeoff in degrees from down, azimuth in
    degrees from north), ``has_p``/``has_s`` and ``p_*``/``s_*`` (times as
    epoch seconds). Missing readings and terminators have NaN floats, -1
    integers and empty text; blank latitudes, longitudes and depths read as
    0.
    """
    return _text_arrays(_hyp.read_archive(text))


def read_dataset(
    stations: str,
    archive: str,
    *,
    delays: str = "",
    letters: tuple[int, int, int, int] = (5, 2, 3, 2),
    trials: str = "terminator",
) -> dict:
    """
    Station, pick and trial arrays for :func:`aseis.hypoinverse.locate_arrays`
    from the texts of a station file, an archive (phase) file and an
    optional delay file, matched as Hypoinverse does (``letters`` as its
    ``LET`` command; trials from ``"none"``, ``"terminator"`` or
    ``"header"`` lines; trial depths in km are model depths, see
    ``locate_arrays``). Also returns ``pick_line`` (station line within the
    event) and the skipped lines (``skipped_event``, ``skipped_line``),
    which ``locate_arrays`` does not take.
    """
    return _hyp.read_dataset(
        stations, archive, delays=delays, letters=letters, trials=trials
    )
