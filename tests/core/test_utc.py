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
    if _SPACE.match(text):  # (a zone ObsPy reads only after a T)
        text = "T".join(text.strip().split())
    if text.strip().startswith("+"):  # (read by neither, or as another date)
        return None
    try:
        return UTCDateTime(text).datetime
    except Exception:  # (it raises several kinds)
        return None


_SPACE = re.compile(
    r"^\s*[\dW-]{7,}\s\d\d(:?\d\d(:?\d\d)?)?([.,]\d+)?[+-]\d\d:?(\d\d)?\s*$"
)


#: What Python's ``datetime``, and so ObsPy, takes for its own pickled state:
#: ten characters, the third of them the month (with a flag in its top bit).
_PICKLED = re.compile(r".{2}[\x01-\x0c\x81-\x8c].{7}", re.DOTALL)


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
    st.builds("{}{}W{}{}{}".format, st.integers(1900, 2100),
              st.sampled_from(["-", ""]), _two(0, 54), st.sampled_from(["-", ""]),
              st.integers(0, 8)),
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
        st.text(st.sampled_from("0123456789-:/,. TZW+"), max_size=24),
        st.text(max_size=12),
    )
)
@example("2020-01-01T24:00:00")
@example("2020-366T12:30:30.123456789+05:30")
@example("2020-W53-5T01")
@example("2021,1,2,3,4,5.6")
@example("2011 12 31 23 59 60")
@example("99-01-01")
@example("2020060")
@example("9999-12-31T23:59:59.9999999")
@example("0001-01-01T00:00:00+14:00")
@example("2018-01-01 10:20:31.123-05:00")
@example("2020-01T10:00")
@example("2020-01-02T10:20,5")
@example("+2020-W19")
@example("+2020-W53")
@example("&0\x010000000")
@example("&0\x810000000")
def test_texts_as_obspy(text):
    when = _seis(text)
    refused = when is None and _PICKLED.fullmatch(text)
    assert refused or when == _obspy(text)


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
