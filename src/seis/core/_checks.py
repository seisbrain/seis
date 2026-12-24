"""
Input checks shared by the program interfaces. Their messages have the form of
the crate ``seis-check``: ``<name>[<row>]: <rule>, got <value>``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

from seis.core._keys import id_strings
from seis.core._warn import warn
from seis.warnings import RiskySettingWarning

#: Depths (m) that differ and all lie this close to sea level were probably meant
#: in km: earthquakes and the layers of the crust reach deeper.
_NEAR_SEA_LEVEL = 100.0


#: The columns of seis's tables, and what they are called, in lower case, in the text
#: files of the FDSN and of ComCat and by ObsPy, obsplus, SeisBench and many others.
_OTHER_NAMES = {
    other: name
    for name, others in {
        "channel": "cha chan channel_code",
        "dip_1": "dip",
        "elevation": "elev",
        "event_id": "id eventid",
        "latitude": "lat",
        "location": "loc location_code",
        "longitude": "lon long",
        "magnitude": "mag",
        "magnitude_type": "magtype",
        "network": "net network_code",
        "phase_hint": "phase",
        "rake_1": "rake",
        "sampling_rate": "sample_rate samplerate",
        "site": "sitename",
        "station": "sta station_code",
        "strike_1": "strike",
        "time": "origin_time",
        "time_max": "end_date endtime",
        "time_min": "start_date starttime",
    }.items()
    for other in others.split()
}


def require_columns(
    frame,
    columns: Iterable[str],
    what: str,
    known: Iterable[str] = (),
    *,
    only: bool = False,
) -> None:
    """
    Check the columns of a table that a user gives, ``what`` in the messages (e.g.
    ``"stations"``): ``TypeError`` unless ``frame`` is a DataFrame, ``ValueError`` if
    it lacks one of ``columns``, or has one of these or of the ``known`` ones, which it
    may lack, under another name (`_OTHER_NAMES`, or in capitals), and with ``only``
    also for a column that is none of them.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{what}: must be a DataFrame, got {type(frame).__name__}")
    needed = tuple(columns)
    names = tuple(dict.fromkeys((*needed, *known)))
    other: dict[str | None, object] = {}
    for column in frame.columns:
        if column not in names:
            name = str(column).strip(" #").lower()
            other.setdefault(name if name in names else _OTHER_NAMES.get(name), column)
    absent = [n for n in names if n not in frame.columns]
    if wrong := [n for n in absent if n in needed or n in other]:
        hints = ", ".join(f"`{other[n]}`" for n in wrong if n in other)
        raise ValueError(
            f"{what}: there is no column {', '.join(wrong)}; "
            + (f"is it {hints}?" if hints else f"the columns are {[*frame.columns]}")
        )
    if only and (more := [str(c) for c in frame.columns if c not in names]):
        raise ValueError(
            f"{what}: takes no column {', '.join(more)}, only {', '.join(names)}"
        )


def as_1d(x, dtype, name: str) -> np.ndarray | None:
    """
    ``x`` as a one-dimensional array of ``dtype`` (no copy when it already
    is one), None for None; ``ValueError`` for another dimension.
    """
    if x is None:
        return None
    a = np.asarray(x, dtype=dtype)
    if a.ndim != 1:
        raise ValueError(f"{name}: must be one-dimensional, got {a.ndim}-dimensional")
    return a


def check_latitudes(rows: pd.DataFrame, name: str, ids: list[str]) -> None:
    """``ValueError`` for a latitude (degrees) of the table ``name`` beyond a pole,
    with the ``ids`` of its row: exchanged with the longitude, most often."""
    beyond = rows[rows["latitude"].abs().between(90.0, np.inf, inclusive="neither")]
    if len(beyond):
        row = beyond.iloc[0]
        raise ValueError(
            f"{name}.latitude: must be within -90 and 90, got {row['latitude']:g} "
            f"({'.'.join(row[ids])}): exchanged with the longitude?"
        )


def warn_km(depth: np.ndarray, name: str, deepest: str = "the deepest is") -> None:
    """One `seis.warnings.RiskySettingWarning` for the depths ``name`` (m below sea
    level) if they were probably meant in km (`_NEAR_SEA_LEVEL`)."""
    known = depth[np.isfinite(depth)]
    if len(known) and np.ptp(known) > 0 and np.abs(known).max() < _NEAR_SEA_LEVEL:
        warn(
            RiskySettingWarning,
            f"{name}: must be in m, {deepest} {known.max():g} (km?)",
        )


def positive(name: str, value) -> float:
    """``value`` as a float, ``ValueError`` unless it is finite and above 0."""
    v = float(value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name}: must be finite and positive, got {v}")
    return v


def not_negative(name: str, value) -> float:
    """``value`` as a float, ``ValueError`` unless it is finite and at least 0."""
    v = float(value)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name}: must be finite and not negative, got {v}")
    return v


def in_order(name: str, low, high, *, equal: bool = False) -> tuple[float, float]:
    """The ends of a range, the options ``<name>_min`` and ``<name>_max``:
    ``ValueError`` unless they are finite and in order (``equal``: or the same)."""
    low, high = float(low), float(high)
    for end, value in (("min", low), ("max", high)):
        if not np.isfinite(value):
            raise ValueError(f"{name}_{end}: must be finite, got {value}")
    if low > high or (low == high and not equal):
        rule = "must not be above" if equal else "must be below"
        raise ValueError(f"{name}_min: {rule} {name}_max, got {low} and {high}")
    return low, high


def count(name: str, value) -> int:
    """``value`` as an int: ``TypeError`` for no integer, ``ValueError`` below 1."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name}: must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name}: must be at least 1, got {value}")
    return int(value)


def floats(values, name: str | None = None) -> np.ndarray:
    """
    ``values``, a column of a table, as a float64 array, NaN where one is
    missing, in whichever way pandas writes that: NaN, None or the ``pd.NA``
    of its nullable and Arrow types. A float64 column is not copied, so don't
    write into the result. ``ValueError``, naming the column ``name``, for
    what is no number: text, dates, and time spans, whose counts would pass
    for seconds.
    """
    column = pd.Series(values, copy=False)
    if column.dtype == np.float64:
        return column.to_numpy()
    where = "" if name is None else f"{name}: "
    if getattr(column.dtype, "kind", "") in "mM":
        raise ValueError(
            f"{where}must be numbers, got {column.dtype} (a time span in seconds is "
            "its .dt.total_seconds())"
        )
    try:
        numbers = pd.to_numeric(column, errors="raise")
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where}must be numbers: {e}") from e
    return numbers.to_numpy(dtype=np.float64, na_value=np.nan)


def code_text(values, name: str) -> pd.Series:
    """
    ``values``, the codes or ids in the column ``name`` of a table (as
    ``"stations.location"``), as text, "" where one is missing. ``ValueError``
    for the number that pandas makes of one when it reads a file: a float
    (``1.0`` for ``1`` in a column with a gap), and in a column of locations an
    integer too (``0`` for ``00``). Others may be integers: a station ``1001``.
    """
    column = pd.Series(values, copy=False)
    if column.dtype == "str" and not column.hasnans:
        return column
    given = column.dropna()
    if column.dtype != object:  # (values of one type: the first tells it)
        given = given.head(1)
    code = name.rpartition(".")[2]
    wrong = (float, np.floating, *((int, np.integer) if code == "location" else ()))
    for value in given:
        if isinstance(value, wrong):
            raise ValueError(
                f"{name}: must be text, got {value} (text read as a number? read "
                f'the file with dtype={{"{code}": str}})'
            )
    return id_strings(column.astype(object).where(column.notna(), ""))


def each(name: str, values, good, rule: str) -> None:
    """``ValueError`` naming the first of ``values`` that isn't ``good``."""
    bad = np.flatnonzero(~np.asarray(good))
    if len(bad):
        row = f"[{bad[0]}]" if np.ndim(values) else ""
        value = np.asarray(values).flat[bad[0]]
        raise ValueError(f"{name}{row}: {rule}, got {value}")


def numbers(name: str, values, *, zero: bool = False) -> np.ndarray:
    """
    ``values``, one number or a sequence of them, as a one-dimensional array;
    ``ValueError`` unless there is one and all are finite and above 0, or 0
    where ``zero`` says so.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim > 1 or not x.size:
        raise ValueError(f"{name}: must be a number or a sequence of them")
    good = ((x > 0) | (zero & (x == 0))) & (x < np.inf)
    each(name, x, good, f"must be finite and {'not negative' if zero else 'positive'}")
    return np.atleast_1d(x)


def one_or_each(name: str, values, n: int, of: str) -> np.ndarray:
    """
    ``values``, one number for all or one for each of the ``n`` ``of`` (e.g.
    "layers"), as an array of ``n``; ``ValueError`` for another number of them
    and unless all are finite and at least 0.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.shape not in ((), (n,)):
        raise ValueError(f"{name}: must be one number, or one for each of {n} {of}")
    each(name, x, (x >= 0) & (x < np.inf), "must be finite and not negative")
    return np.array(np.broadcast_to(x, n))


def velocity_uncertainty(name: str, values, n: int) -> np.ndarray:
    """
    `one_or_each()` of the ``n`` layers of a model: how wrong their velocities
    may be (m/s). ``ValueError`` for one above 0 and below 1.
    """
    x = one_or_each(name, values, n, "layers")
    if len(low := x[(x > 0) & (x < 1)]):
        raise ValueError(
            f"{name}: must be in m/s, got {low[0]:g} (km/s, or a fraction of the "
            "velocity?); 0 holds a layer"
        )
    return x


__all__ = [
    "as_1d",
    "code_text",
    "each",
    "floats",
    "not_negative",
    "numbers",
    "one_or_each",
    "positive",
    "require_columns",
    "velocity_uncertainty",
]
