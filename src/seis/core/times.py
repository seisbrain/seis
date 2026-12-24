"""
Time columns: conversion to ``datetime64[ns]`` and to the float seconds
that the Rust bindings take.

Precision. The event tables store times as ``datetime64[ns]`` (UTC). ObsPy
``UTCDateTime`` values convert exactly (they hold integer nanoseconds);
Python ``datetime`` values, which the pydantic models hold, have
microseconds. Rust takes times as float64 seconds, either since 1970
(`epoch_seconds()`) or relative to a reference such as the origin
time (`seconds_since()`). Integer nanoseconds become the float64
seconds nearest to the exact value: beyond 2**53 ns (about 104 days)
the whole seconds and the fraction are converted separately
(``ns // 10**9 + (ns % 10**9) / 1e9``), since ``ns / 1e9`` would first
round ``ns`` itself to a float (to 256 ns for present-day dates) and
lands one step off for about a quarter of present-day times.
Seconds since 1970 still resolve only about 0.24 microseconds for
present-day dates (the spacing of float64 near 1.7e9); differences
formed in integer nanoseconds (`seconds_since()`) are exact to 1 ns
up to about 104 days. Where a program needs more, `epoch_ns()`
gives int64 nanoseconds and `epoch_split()` the whole seconds
(int64) and the fraction (float64, exact to well below 1 ns).

Units are never assumed: pandas 3 gives ``datetime64[us]`` for ``datetime``
objects and for strings without sub-microsecond digits, and numpy arrays
may have other units; every input is converted to nanoseconds explicitly.
The units accepted are weeks to nanoseconds (and the generic unit of
``np.datetime64("NaT")``); calendar units (years, months) and units finer
than a nanosecond raise ``ValueError``.

Text has the year first (`_iso8601()`, `_other_text()`): in ``01.03.2007`` the
day and the month would be a guess, so it raises ``ValueError``.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import re
import sys

import numpy as np
import pandas as pd

from seis._optional import import_obspy
from seis.core._utc import parse_utc

_NAT = np.iinfo(np.int64).min
_MAX_NS = np.iinfo(np.int64).max
_EPOCH = _dt.datetime(1970, 1, 1)

#: Range of ``datetime64[ns]`` in seconds since 1970 (about 1677-09-21 to
#: 2262-04-11). Numbers of seconds at or beyond it are out of range.
MAX_SECONDS = 9_223_372_036.0

_RANGE = "times: must lie between 1677-09-21 and 2262-04-11 (datetime64[ns])"

#: Text of a missing time, as pandas has it (in lower case).
_NO_TIME = ("", "nat", "nan")
#: Words that pandas reads as the time of the call.
_NOW = ("now", "today")
#: A whole date with the year first, its month a number or a name, alone or with a
#: clock: what pandas reads as it is meant in any form (``12:30 PM``, ``12:30,5``).
#: Not with ``UTC+2``, whose sign it turns round, or hyphens for the colons, a time
#: zone to it (``2007-03-01-12-05``, ``2007/03/01 12-30-45``).
_WHOLE_DATE = re.compile(
    r"(\d{8}|\d{4}([-/. ])\d\d?\2\d\d?|\d{4}[-/., ]*[A-Za-z]{3,}[-/., ]*\d\d?)"
    r"(([Tt]|,?\s+|[-/](?!\d\d?-\d\d?$))(?!.*([A-Za-z]{3,}[+-]|-\d+-)).*)?"
)

# Nanoseconds per unit of the accepted datetime64 units.
_NS_PER = {
    "W": 604_800 * 10**9,
    "D": 86_400 * 10**9,
    "h": 3_600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "ns": 1,
}


class ExactTime:
    """
    A time of any year, as ObsPy's ``UTCDateTime`` holds it: integer
    nanoseconds since 1970 (``ns``) and the decimals of a second its text
    has (``precision``: 6, or the ``UTCDateTime.DEFAULT_PRECISION`` a user of
    ObsPy has set). seis's own, for times between a file and the tables or
    pydantic objects.
    """

    __slots__ = ("ns", "precision")

    def __init__(self, ns: int):
        self.ns = ns
        self.precision = getattr(_utcdatetime(), "DEFAULT_PRECISION", 6)


def _utcdatetime() -> type | None:
    """ObsPy's ``UTCDateTime`` once ObsPy is imported (before, no value is one
    and no user has changed it)."""
    return getattr(sys.modules.get("obspy.core.utcdatetime"), "UTCDateTime", None)


def text_ns(text: str) -> int | None:
    """Nanoseconds since 1970 of a file's text of a time, read as
    ``UTCDateTime`` reads it; None where it is not a time."""
    try:
        return _scalar_ns(parse_utc(text))
    except ValueError:
        return None


def exact_types() -> tuple[type, ...]:
    """The classes of times that hold integer nanoseconds as ``ns``:
    `ExactTime`, and ObsPy's ``UTCDateTime`` once ObsPy is imported."""
    cls = _utcdatetime()
    return (ExactTime,) if cls is None else (ExactTime, cls)


def _missing(value) -> bool:
    """Whether a scalar is a missing value (None, NaN, NaT, pd.NA)."""
    if value is None:
        return True
    if type(value) is str or type(value) in exact_types():  # the common cases
        return False
    return np.ndim(value) == 0 and bool(pd.isna(value))


def _scalar_ns(value) -> int | None:
    """
    Nanoseconds since 1970 of one value, a Python int that may lie outside
    int64 (checked by the caller); None if missing.
    """
    if _missing(value):
        return None
    if isinstance(value, exact_types()):
        return value.ns
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return int(value._value) * _NS_PER[value.unit]
    if isinstance(value, _dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(_dt.UTC).replace(tzinfo=None)
        delta = value - _EPOCH
        return (
            delta.days * 86_400 + delta.seconds
        ) * 1_000_000_000 + delta.microseconds * 1000
    if isinstance(value, np.datetime64):
        ns, bad = _datetime_ns(np.asarray(value).reshape(1))
        return _MAX_NS + 1 if bad[0] else int(ns[0])
    if isinstance(value, float | int | np.floating | np.integer) and not isinstance(
        value, bool
    ):
        value = float(value)
        if abs(value) >= MAX_SECONDS:
            return _MAX_NS + 1
        return round(value * 1e9)
    if isinstance(value, str):
        time = _iso8601(value)
        if time is pd.NaT or value in _NOW:
            return _other_text(value)
        return _scalar_ns(time)
    raise TypeError(f"cannot read {value!r} ({type(value).__name__}) as a time")


def _iso8601(values):
    """Text, one or a Series, as pandas reads ISO 8601, to the nanosecond; NaT
    for other text."""
    return pd.to_datetime(values, utc=True, format="ISO8601", errors="coerce")


def _other_text(value) -> int | None:
    """
    Nanoseconds since 1970 of one text that `_iso8601()` doesn't read; None if it
    is missing. The year is first here too: a whole date as pandas reads it, and
    the other forms of ObsPy, to the microsecond. ``ValueError`` for the rest,
    whose day and month would be a guess.
    """
    if _missing(value) or (text := value.strip()).lower() in _NO_TIME:
        return None
    whole = _WHOLE_DATE.fullmatch(text)
    for read in (pd.Timestamp, parse_utc) if whole else (parse_utc,):
        with contextlib.suppress(ValueError):
            return _scalar_ns(read(text))
    raise ValueError(
        f"cannot read {str(value)!r} as a time: write the year first, as "
        "2007-03-01T12:30:00 (a column of other text: "
        'pandas.to_datetime(column, format="%d.%m.%Y %H:%M"))'
    )


def _datetime_ns(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Nanoseconds (int64, ``_NAT`` for NaT and out of range) and the
    out-of-range mask of a ``datetime64`` array. The range is checked in
    the array's own unit before scaling, as numpy casts wrap silently in
    some versions.
    """
    unit, count = np.datetime_data(arr.dtype)
    native = arr.astype(arr.dtype.newbyteorder("="), copy=False)
    ints = native.view(np.int64).ravel()
    missing = ints == _NAT
    if unit == "generic":  # holds only NaT (np.datetime64("NaT"))
        ns, bad = np.full(ints.shape, _NAT), np.zeros(ints.shape, dtype=bool)
    elif unit in _NS_PER:
        ns, bad = _scaled(ints, _NS_PER[unit] * count, missing)
    else:
        raise ValueError(
            f"datetime64[{unit}] times are not supported; use a unit from weeks "
            "to nanoseconds (e.g. datetime64[ns])"
        )
    return ns.reshape(arr.shape), bad.reshape(arr.shape)


def _scaled(ints, factor: int, missing) -> tuple[np.ndarray, np.ndarray]:
    """``ints * factor`` with the products outside int64 marked (and NaT)."""
    limit = _MAX_NS // factor
    values = np.where(missing, 0, ints)
    bad = (values > limit) | (values < -limit)
    ns = np.where(missing | bad, _NAT, np.where(bad, 0, values) * factor)
    return ns.astype(np.int64), bad


def to_datetime64(values) -> np.ndarray:
    """
    Times as a ``datetime64[ns]`` array (UTC, NaT for missing values).

    ``values`` is any sequence, Series, Index or array of: ``datetime64``
    (weeks to nanoseconds), timezone-aware or naive datetimes (naive means
    UTC), ``UTCDateTime``, ``pd.Timestamp``, numbers (seconds since 1970),
    text with the year first (ISO 8601), or None/NaN/NaT/``pd.NA``. A scalar
    gives a 0-d array. Other text (``01.03.2007``) and times outside the range
    of ``datetime64[ns]`` (infinities included) raise ``ValueError``.
    """
    ns, bad = _checked_ns(values)
    if bad.any():
        raise ValueError(_RANGE)
    return ns.view("datetime64[ns]")


def _checked_ns(values) -> tuple[np.ndarray, np.ndarray]:
    """
    Nanoseconds since 1970 of times (int64, ``-2**63`` for missing and for
    out-of-range values) and the mask of the out-of-range ones; accepts
    what `to_datetime64()` accepts.
    """
    if isinstance(values, pd.Series | pd.Index):
        values = _pandas_times(values)
    arr = np.asarray(values) if not isinstance(values, list | tuple) else None
    if arr is not None:
        if arr.dtype.kind == "M":
            return _datetime_ns(arr)
        if arr.dtype.kind in "fiu":
            # NaN is missing; infinities are out of range like other times.
            given = (
                ~np.isnan(arr) if arr.dtype.kind == "f" else np.ones(arr.shape, bool)
            )
            seconds = np.where(given, arr, 0).astype(np.float64)
            bad = given & ~(np.abs(seconds) < MAX_SECONDS)
            ok = given & ~bad
            ns = np.full(arr.shape, _NAT, dtype=np.int64)
            ns[ok] = np.round(seconds[ok] * 1e9).astype(np.int64)
            return ns, bad
        if arr.ndim == 0:
            ns, bad = _from_ints([_scalar_ns(arr[()])])
            return ns.reshape(()), bad.reshape(())
        shape = arr.shape
        values = arr.ravel().tolist()
    else:
        shape = (len(values),)
    if values and all(
        (type(v) is _dt.datetime and v.tzinfo is None) or v is None for v in values
    ):
        # Naive datetimes (pydantic times) at once: pandas reads
        # them to the microsecond, over their whole range.
        return _datetime_ns(
            pd.array(values, dtype="datetime64[us]").to_numpy().reshape(shape)
        )
    if values and all(isinstance(v, str) or _missing(v) for v in values):
        # The unit pandas picks is converted (and range checked) explicitly.
        column = pd.Series(values, dtype=object)
        times = _iso8601(column)
        ns, bad = _datetime_ns(times.dt.tz_localize(None).to_numpy())
        rest = np.flatnonzero(times.isna() | column.isin(_NOW))
        ns[rest], bad[rest] = _from_ints([_other_text(values[i]) for i in rest])
    else:
        ns, bad = _from_ints([_scalar_ns(v) for v in values])
    return ns.reshape(shape), bad.reshape(shape)


def _from_ints(values: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Python ints of nanoseconds (None for missing; any size) as int64 ns
    and the out-of-range mask.
    """
    bad = np.array(
        [v is not None and not (_NAT < v <= _MAX_NS) for v in values], dtype=bool
    )
    ns = np.fromiter(
        (_NAT if v is None or b else v for v, b in zip(values, bad, strict=True)),
        dtype=np.int64,
        count=len(values),
    )
    return ns, bad


def _pandas_times(values: pd.Series | pd.Index):
    """A Series or Index as a numpy array (``datetime64`` where possible)."""
    dtype = values.dtype
    if isinstance(dtype, pd.ArrowDtype) and dtype.kind == "M":
        import pyarrow as pa
        import pyarrow.compute as pc

        # Arrow timestamps hold UTC integers whatever their zone, dates
        # days (date32) or milliseconds (date64); nulls are filled in Arrow
        # so the integers never pass through float64.
        # ArrowExtensionArray's private _pa_array; the stubs know only ExtensionArray
        arr = values.array._pa_array.combine_chunks()  # ty: ignore[missing-attribute]
        if pa.types.is_date32(arr.type):
            arr, unit = arr.cast(pa.int32()), "D"
        elif pa.types.is_date64(arr.type):
            unit = "ms"
        else:
            unit = arr.type.unit
        ints = pc.fill_null(arr.cast(pa.int64()), _NAT).to_numpy()
        return ints.view(f"datetime64[{unit}]")
    if isinstance(dtype, pd.DatetimeTZDtype):
        if isinstance(values, pd.Series):
            values = values.dt.tz_convert("UTC").dt.tz_localize(None)
        else:
            assert isinstance(values, pd.DatetimeIndex)  # (a tz-aware Index)
            values = values.tz_convert("UTC").tz_localize(None)
        dtype = values.dtype
    if dtype.kind == "M":
        return values.to_numpy()
    return (
        values.to_numpy(dtype=object) if dtype.kind not in "fiu" else values.to_numpy()
    )


def epoch_ns(times) -> np.ndarray:
    """Integer nanoseconds since 1970 (int64; NaT is ``-2**63``)."""
    return to_datetime64(times).view(np.int64)


def _seconds(ns: np.ndarray) -> np.ndarray:
    """
    Float seconds of int64 nanoseconds (not NaT), the float64 nearest to
    the exact value: ``ns / 1e9`` below 2**53 ns (``ns`` is then exact as a
    float: one rounding), else the whole seconds and the fraction
    converted separately (``ns / 1e9`` would round ``ns`` first).
    """
    small = np.abs(ns) < 2**53
    return np.where(small, ns / 1e9, (ns // 1_000_000_000) + (ns % 1_000_000_000) / 1e9)


def epoch_seconds(times):
    """
    Return times as float seconds since 1970.

    The nearest float64 to the exact value (see the module docstring):
    about 0.24 microsecond resolution for present-day dates.

    Parameters
    ----------
    times : array_like or scalar
        Times: ``datetime64``, ``UTCDateTime``, ``datetime``, text, seconds
        since 1970 or a pandas column.

    Returns
    -------
    numpy.ndarray or numpy.float64
        Seconds since 1970 (float64; NaN for a missing time); a scalar
        time gives a numpy float.
    """
    ns = epoch_ns(times)
    out = np.where(ns == _NAT, np.nan, _seconds(np.where(ns == _NAT, 0, ns)))
    return out[()] if out.ndim == 0 else out


def epoch_split(times) -> tuple[np.ndarray, np.ndarray]:
    """
    Times since 1970 as whole seconds (int64, floor) and the fraction of a
    second (float64 in [0, 1), exact to well below a nanosecond:
    ``round(fraction * 1e9)`` is the nanoseconds); ``-2**63`` and NaN for
    NaT. For programs that need times since 1970 finer than float64 epoch
    seconds resolve (about 0.24 microseconds).
    """
    ns = epoch_ns(times)
    missing = ns == _NAT
    ns = np.where(missing, 0, ns)
    whole = np.where(missing, _NAT, ns // 1_000_000_000)
    fraction = np.where(missing, np.nan, (ns % 1_000_000_000) / 1e9)
    return whole, fraction


def _add_ns(a: np.ndarray, b: np.ndarray, sign: int) -> tuple:
    """
    ``a + sign * b`` of int64 ns arrays without wrapping: the int64 sums,
    the mask of the pairs where either is missing, and the mask of the
    pairs whose exact sum lies outside int64 (the sum there is garbage).
    """
    missing = (a == _NAT) | (b == _NAT)
    a, b = np.where(missing, 0, a), np.where(missing, 0, b)
    with np.errstate(over="ignore"):
        total = a + b if sign > 0 else a - b
    # An overflow flips the sign away from that of a (b's sign agreeing
    # with the operation's direction).
    same = (b >= 0) if sign > 0 else (b < 0)
    wrapped = ((a >= 0) == same) & ((total >= 0) != (a >= 0))
    return total, missing, wrapped


def seconds_since(times, reference) -> np.ndarray:
    """
    ``times - reference`` in float seconds, formed exactly in integer
    nanoseconds before the conversion (NaN where either is missing).
    ``reference`` is one time or one per element of ``times``; two scalars
    give a numpy float.
    """
    t = epoch_ns(times)
    shape = t.shape
    t = t.reshape(-1)
    r = np.broadcast_to(epoch_ns(reference), shape).reshape(-1)
    diff, missing, wrapped = _add_ns(t, r, -1)
    out = _seconds(np.where(missing | wrapped, 0, diff))
    # Differences beyond int64 (about 292 years) are formed in float.
    out[wrapped] = t[wrapped] / 1e9 - r[wrapped] / 1e9
    out[missing] = np.nan
    return out[0] if shape == () else out.reshape(shape)


def from_seconds(seconds, reference=None) -> np.ndarray:
    """
    ``datetime64[ns]`` times of float seconds since ``reference`` (one time
    or one per element), or since 1970 when ``reference`` is None; NaN
    gives NaT. Rounds to the nearest nanosecond.
    """
    s = np.asarray(seconds, dtype=np.float64)
    out = to_datetime64(s)
    if reference is None:
        return out
    r = np.broadcast_to(epoch_ns(reference), s.shape)
    total, missing, wrapped = _add_ns(out.view(np.int64), r, 1)
    if np.any(wrapped & ~missing) or np.any(total[~missing] == _NAT):
        raise ValueError(_RANGE)
    return np.where(missing, _NAT, total).astype(np.int64).view("datetime64[ns]")


def to_utcdatetimes(times) -> list:
    """ObsPy ``UTCDateTime`` objects of times (exact to the ns); None for NaT."""
    utc = import_obspy().UTCDateTime
    ns = epoch_ns(times).ravel().tolist()
    return [None if n == _NAT else utc(ns=n) for n in ns]


def pydatetime(ns: int) -> _dt.datetime:
    """
    The naive UTC ``datetime`` of integer nanoseconds since 1970, rounded
    to the nearest microsecond as `to_pydatetimes()` rounds.
    """
    return _EPOCH + _dt.timedelta(microseconds=ns // 1000 + (ns % 1000 >= 500))


def to_pydatetimes(times) -> list:
    """
    Naive UTC ``datetime`` objects (as the pydantic models hold
    them) of times, rounded to the nearest microsecond; None for NaT.
    """
    ns = epoch_ns(times).ravel()
    missing = ns == _NAT
    ns = np.where(missing, 0, ns)
    us = ns // 1000 + (ns % 1000 >= 500)  # rounds half up without overflow
    out = (us.astype("datetime64[us]")).astype(object).tolist()
    if missing.any():
        for i in np.flatnonzero(missing):
            out[i] = None
    return out


__all__ = [
    "epoch_ns",
    "epoch_seconds",
    "epoch_split",
    "from_seconds",
    "seconds_since",
    "to_datetime64",
    "to_pydatetimes",
    "to_utcdatetimes",
]
