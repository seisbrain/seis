"""Texts read as times without ObsPy (`seis.core._utc`), against its
``UTCDateTime``."""

from __future__ import annotations

import datetime as dt
import json
import re
import warnings

import numpy as np
import pytest
from _rich import rich_catalog
from hypothesis import example, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime

from seis.core import times
from seis.core._pydantic import Catalog, CreationInfo
from seis.core._utc import parse_utc


def _obspy(text: str) -> dt.datetime | None:
    # As ISO 8601 ObsPy reads only a T, and before a western zone only 2020001T.
    text = _SPACE.sub(r"\1T\2", text)
    text = re.sub(r"^(\d{4})-(\d{3}T)", r"\1\2", text)
    try:
        return UTCDateTime(text).datetime
    except Exception:  # (it raises several kinds)
        return None


_SPACE = re.compile(
    r"^\s*([\d-]{7,})\s(\d\d(:?\d\d(:?\d\d)?)?([.,]\d+)?([+-]\d\d:?(\d\d)?|Z)?)\s*$"
)


def _written_out(text: str) -> dt.datetime | None:
    """ObsPy's time of the numbers of a text as 20200102T030405.6, or with the day of
    the year: with all digits it cuts them at the right places."""
    whole, _, fraction = re.sub(r"[T_:,/Z\s-]+", " ", text).strip().partition(".")
    digits = "".join(number.zfill(2) for number in whole.split())
    n = 7 if re.match(r"\d{4} ?\d{3}\b", whole) else 8
    return _obspy(f"{digits[:n]}T{digits[n:]:0<6}.{fraction or 0}")


def _seis(text: str) -> dt.datetime | None:
    try:
        return parse_utc(text)
    except ValueError:
        return None


def _two(low: int, high: int):
    return st.integers(low, high).map("{:02d}".format)


_DATES = st.one_of(
    st.builds("{}{}{}{}{}".format, st.integers(1900, 2100), st.sampled_from(["-", ""]),
              _two(0, 13), st.sampled_from(["-", ""]), _two(0, 32)),
    st.builds("{}{}{:03d}".format, st.integers(1900, 2100), st.sampled_from(["-", ""]),
              st.integers(0, 367)),
    st.builds("{}{}".format, st.integers(0, 12000), st.sampled_from(["", "-01"])),
)  # fmt: skip
_CLOCKS = st.builds(
    "{}{}{}{}{}{}{}{}".format,
    st.sampled_from(["T", " ", "t", "_"]),
    _two(0, 25),
    st.sampled_from([":", ""]),
    _two(0, 61),
    st.sampled_from([":", "", "."]),
    st.one_of(st.just(""), _two(0, 61)),
    st.one_of(
        st.just(""),
        st.from_regex(r"[.,][0-9]{0,12}", fullmatch=True),
    ),
    st.one_of(
        st.sampled_from(["", "Z", "z", " "]),
        st.from_regex(r"[+-][0-9]{2}:?([0-9]{2})?", fullmatch=True),
    ),
)


@settings(max_examples=3000, deadline=None)
@given(
    st.one_of(
        st.builds("{}{}".format, _DATES, st.one_of(st.just(""), _CLOCKS)),
        st.text(st.sampled_from("0123456789-:/,. TZ+"), max_size=24),
        st.text(max_size=12),
    )
)
@example("2020-W3-2")
@example("2020-W54-1")
@example("2020-01T10:00")
@example("2020-01-22 12.50")
@example("2020-01-22T12.50")
@example("2020-022T1230.5+01:00")
@example("2020,022,1:23:45.5")
@example("2020022123045")
@example("20 10 07 12 10 00")
@example("+2020-W19")
@example("99-01-01")
@example("2011 12 31 23 59 60")
@example("9999-12-31T23:59:59.9999999")
@example("0001-01-01T00:00:00+14:00")
@example("&0\x010000000")
def test_any_text(text):
    """It is refused, or is the time that ObsPy reads in it or in its numbers."""
    assert _seis(text) in (None, _obspy(text), _written_out(text))


@pytest.mark.parametrize(
    "form",
    [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M%z",
        "%Y%m%dT%H%M%S.%f%z",
        "%Y%m%d%H%M%S.%f",
        "%Y%m%d %H%M",
        "%Y-%jT%H:%M:%S%z",
        "%Y-%j %H",
        "%Y%j",
        "%G-W%V-%uT%H:%M:%S.%f%z",
        "%GW%V%u %H%M",
        "%Y%j,%H%M",
        "%Y,%j,%H:%M:%S.%f",
        "%Y,%j,%H:%M",
        "%Y, %j",
        "%Y:%j:%H",
        "%Y,%m,%d,%H,%M,%S.%f",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "%Y %m %d %H",
        "%Y_%m_%d_%H_%M_%S",
        "%Y-%m-%d-%H-%M",
    ],
)
@settings(max_examples=50, deadline=None)
@given(
    when=st.datetimes(
        dt.datetime(1000, 1, 2),
        dt.datetime(9999, 12, 30),
        timezones=st.integers(-1439, 1439).map(
            lambda minutes: dt.timezone(dt.timedelta(minutes=minutes))
        ),
    )
)
def test_text_is_the_time_that_it_shows(form, when):
    text = when.strftime(form)
    time = dt.datetime.strptime(text, form)
    if "%z" in form:
        time = time.astimezone(dt.UTC).replace(tzinfo=None)
    assert parse_utc(text) == time
    if "%z" not in form:  # (one digit alone, as in 2020,1,2)
        assert parse_utc(re.sub(r"\b0(\d)\b", r"\1", text)) == time


def test_pydantic_catalogs_as_json():
    catalog = rich_catalog(2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = catalog.model_dump_json()
        assert catalog.model_dump(mode="json") == json.loads(text)
    assert Catalog.model_validate_json(text) == catalog


def test_exact_times_are_times(monkeypatch):
    assert times.ExactTime(0).precision == 6
    monkeypatch.setattr(UTCDateTime, "DEFAULT_PRECISION", 9)
    assert times.ExactTime(0).precision == 9
    exact = times.ExactTime(1234567890123456789)
    assert times.to_datetime64([exact])[0] == np.datetime64(exact.ns, "ns")
    assert times._scalar_ns(UTCDateTime(ns=exact.ns)) == exact.ns


def test_times_of_pydantic_objects():
    when = dt.datetime(2020, 1, 2, 3, 4, 5, 678901)
    east = dt.timezone(dt.timedelta(hours=2))
    for value in (
        when,
        when.replace(tzinfo=dt.UTC),
        (when + dt.timedelta(hours=2)).replace(tzinfo=east),
        UTCDateTime(when),
        np.datetime64(when),
        when.replace(tzinfo=dt.UTC).timestamp(),
        "2020-01-02T03:04:05.678901Z",
        "2020-002T05:04:05.678901+02:00",
        "2020-01-01 22:04:05.678901-05:00",
    ):
        assert CreationInfo(creation_time=value).creation_time == when
    for year, value in (
        (1, UTCDateTime(1, 1, 1)),
        (2020, dt.date(2020, 1, 1)),
        (2296, 10287561600),
        (1970, 0),
    ):
        assert CreationInfo(creation_time=value).creation_time == dt.datetime(
            year, 1, 1
        )
    for bad in (
        "not a time",
        "now",
        "12-01-02",
        np.datetime64("NaT"),
        np.datetime64("3000-01-01"),
        [],
    ):
        with pytest.raises((ValueError, TypeError)):
            CreationInfo(creation_time=bad)
