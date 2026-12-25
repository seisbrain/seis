"""The seis._seis.stationxml bindings: zero copy, validation, dates,
fuzzing with malformed documents and thread-count determinism."""

from __future__ import annotations

import io
import os
import pickle
import sys
import warnings

import numpy as np
import obspy
import pytest
import seis._seis.stationxml as sx
from hypothesis import HealthCheck, given, settings
from hypothesis import example as with_example
from hypothesis import strategies as st
from obspy import UTCDateTime
from shared import run_with_threads
from stationxml_helpers import (
    RESPONSE,
    assert_same_channels,
    channel,
    document,
    example,
    network,
    station,
)

import seis
from seis.test import assert_runs_on_seis_pool


def address(b: bytes) -> int:
    return np.frombuffer(b, dtype=np.uint8).ctypes.data


def moved(a: np.ndarray) -> bool:
    """Owned by a Rust allocation moved into numpy (not copied)."""
    return a.flags.owndata is False and a.base is not None


def utc_ns(text: str) -> int | None:
    """``UTCDateTime(text)._ns``, None where ObsPy's reader gives None."""
    try:
        return UTCDateTime(text)._ns
    except Exception:
        return None


def test_the_input_is_read_in_place():
    data = example()
    doc = sx.parse(data)
    assert doc._debug_text_address() == address(data)
    bom = b"\xef\xbb\xbf" + data
    assert sx.parse(bom)._debug_text_address() == address(bom) + 3
    latin = data.replace(b"UTF-8", b"ISO-8859-1")
    # ASCII in ISO-8859-1 is read in place, other characters are converted.
    assert sx.parse(latin)._debug_text_address() == address(latin)
    latin = latin.replace(b"site AAA", b"site \xe9")
    doc = sx.parse(latin)
    assert doc._debug_text_address() != address(latin)
    assert "site \xe9".encode() in doc.write()


def test_columns_and_results_are_moved_out_of_rust():
    doc = sx.parse(example())
    cols = doc.columns()
    numeric = [
        v
        for part in cols.values()
        for k, v in part.items()
        if isinstance(v, np.ndarray)
    ]
    assert len(numeric) == 13 and all(moved(a) for a in numeric)
    res = doc.lookup(["XX.AAA.00.HHZ"])
    assert all(moved(a) for a in res.values())
    resp = doc.response_columns(np.array([0, 1]))
    arrays = [v for v in resp.values() if isinstance(v, np.ndarray)]
    assert len(arrays) == 25 and all(moved(a) for a in arrays)
    # Codes are pyarrow strings.
    assert cols["channels"]["code"].to_pylist()[:2] == ["HHZ", "HHZ"]


def test_channel_indices_are_read_with_their_strides():
    channels = "".join(
        channel("HH" + c, inner=RESPONSE.replace("10000", str(v)))
        for c, v in zip("ZNE", (1, 2, 3), strict=True)
    )
    doc = sx.parse(document(network("XX", station("AAA", channels))))
    idx = np.array([1, 0, 2], dtype=np.int64)[::-1]
    assert not idx.flags.c_contiguous
    assert doc.response_columns(idx)["sensitivity"].tolist() == [3.0, 1.0, 2.0]
    with pytest.raises(TypeError):
        doc.response_columns(np.array([0.0]))


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda d: d.sensitivity(7), "channel index 7"),
        (lambda d: d.response_columns(np.array([3])), r"XX\.AAA\.\.LHZ: no response"),
        (lambda d: d.response_columns(np.array([-2])), "channel index -2"),
    ],
)
def test_bad_arguments(call, match):
    with pytest.raises(ValueError, match=match):
        call(sx.parse(example()))


def read_date(text: str) -> tuple[int | None, bool]:
    """The start of a channel of ``startDate`` ``text``, and whether it is
    noted."""
    doc = sx.parse(document(network("A", station("S", channel(start=text)))))
    noted = doc.noted()
    assert noted in ([], [("startDate", text, "S.00.HHZ")])
    return doc.columns()["channels"]["start"][0], bool(noted)


@pytest.mark.parametrize(
    "text",
    [
        "2010-01-01", " 2010-01-01", "2010-01-01T00:00:00", "2010-01-01T12:34:56.789Z",
        "2010-01-01T23:59:59.9999995", "2010-01-01T23:59:59.1234565",
        "1969-12-31T23:59:59.5", "1600-02-29T00:00:00", "2599-12-31T23:59:59.999999",
        "2010-01-01T00:00:00+01:00", "2010-01-01T00:00:00.5-23:59",
        "0001-01-01T00:00:00", "0001-01-01T00:00:00+00:01",
        "9999-12-31T23:59:59.9999994", "9999-12-31T23:59:59.9999999Z",
        "2010-02-30", "2010-01-01T24:00:00", "2010-01-01T00:00:60", "garbage", "",
    ],
)  # fmt: skip
def test_dates_like_utcdatetime(text):
    ns, noted = read_date(text)
    assert ns == utc_ns(text) and noted == (ns is None)


@pytest.mark.parametrize(
    "text",
    [
        "2010-001", "2010-W01-5", "20100101", "2010-1-1", "2010-01-01 00:00:00",
        "2010-01-01T00:00", "2010-01-01T00:00:00+0100",
    ],
)  # fmt: skip
def test_dates_that_only_obspy_reads(text):
    assert utc_ns(text) is not None
    assert read_date(text) == (None, True)


# Seconds of 0001-01-02 and 9999-12-30T23:59:59. (Where the zone leads out of the
# years 1 to 9999, ObsPy reads it as digits of the second.)
@given(
    st.integers(-62_135_510_400, 253_402_214_399),
    st.one_of(st.just(""), st.from_regex(r"\.[0-9]{1,12}", fullmatch=True)),
    st.one_of(
        st.sampled_from(["", "Z", "+00:00"]),
        st.from_regex(r"[+-]([01][0-9]|2[0-3]):[0-5][0-9]", fullmatch=True),
    ),
)
@settings(max_examples=1000, deadline=None)
@with_example(0, ".0000005", "+01:00")
@with_example(1, ".1234565", "-14:00")
def test_generated_dates_like_utcdatetime(seconds, decimals, zone):
    t = UTCDateTime(ns=seconds * 10**9)
    text = t.strftime("%Y-%m-%dT%H:%M:%S") + decimals + zone
    assert read_date(text)[0] == utc_ns(text)


# --------------------------------------------------------------------------
# fuzzing
# --------------------------------------------------------------------------

PIECES = [
    "<", ">", "/", "&", "&amp;", "&#0;", "&#x10FFFF;", "&bogus;", "<![CDATA[x]]>",
    "<!-- c -->", "<?pi x?>", '"', "'", "=", " ", "\n", "\x00", "\x7f", "￾",
    "é", "1e309", "nan", "-0", "inf", "1_0", "<Channel/>", "<Stage/>", "<Network/>",
    'code="X"', 'number="1.0"', "xmlns:q='urn:q'", "<q:x/>", "<!DOCTYPE x>",
    "<Latitude>91</Latitude>", "<Real>", "</Real>", "<Zero/>", "<Pole/>",
    ' sourceID="x"', "<Identifier>x</Identifier>", "<WaterLevel>x</WaterLevel>",
    "<Comment id='-1'><Value>v</Value></Comment>", "<Email>x</Email>",
    "<Operator><Agency/></Operator>", "<Description>d</Description>",
]  # fmt: skip


def mutate(data: bytes, draw) -> bytes:
    text = data.decode()
    for _ in range(draw(st.integers(1, 4))):
        i = draw(st.integers(0, len(text)))
        j = draw(st.integers(i, min(len(text), i + 40)))
        piece = draw(st.sampled_from([*PIECES, ""]))
        text = text[:i] + piece + text[j:]
    return text.encode()


@st.composite
def broken_documents(draw):
    base = draw(
        st.sampled_from([example(), document(network("A", station("S", channel())))])
    )
    if draw(st.booleans()):
        return draw(st.binary(max_size=200))
    return mutate(base, draw)


@given(broken_documents())
@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_parse(data):
    # A ValueError or a document, never a crash.
    try:
        doc = sx.parse(data)
    except ValueError:
        return
    doc.columns()
    again = sx.parse(doc.write())
    assert again.write() == doc.write()


@given(broken_documents())
@with_example(example().replace(b"<Response>", b"<Response><Stage/>", 1))
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_read_inventory(data):
    """What ObsPy reads seis reads as ObsPy does; what it refuses seis may
    read, or raises a ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            want = obspy.read_inventory(io.BytesIO(data))
        except Exception:
            want = None
        try:
            inv = seis.read_inventory(data)
        except ValueError:
            assert want is None
            return
        if want is not None:
            assert_same_channels(inv, want)


def test_fuzz_reaches_the_success_path():
    # Deterministic: a fixed set of mutations, of which a measured share
    # still reads (so the fuzz tests exercise the reader, not only errors).
    read = failed = 0
    rng = np.random.default_rng(5)
    base = example().decode()
    for _ in range(400):
        i = int(rng.integers(0, len(base)))
        piece = PIECES[int(rng.integers(0, len(PIECES)))]
        data = (base[:i] + piece + base[i + int(rng.integers(0, 3)) :]).encode()
        try:
            sx.parse(data)
            read += 1
        except ValueError:
            failed += 1
    # (Measured: 25 read, 375 refused.)
    assert read >= 15 and failed > 300, (read, failed)


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------


def big_document(stations: int = 400) -> bytes:
    chans = "".join(channel(f"HH{c}", "00") for c in "ZNE")
    return document(
        network("XX", "".join(station(f"S{i:03d}", chans) for i in range(stations)))
        + network("YY", "".join(station(f"T{i:03d}", chans) for i in range(stations)))
    )


def summary(doc) -> bytes:
    cols = doc.columns()
    parts = [
        (k, c, v.tolist() if hasattr(v, "tolist") else v)
        for k, part in cols.items()
        for c, v in part.items()
    ]
    found = doc.lookup([f"XX.S{i:03d}.00.HHZ" for i in range(0, 400, 7)])
    resp = doc.response_columns(np.arange(0, 30, dtype=np.int64))
    found = {k: v.tolist() for k, v in found.items()}
    resp = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in resp.items()}
    return pickle.dumps((parts, found, resp, doc.write()))


def test_parallel_reading_gives_the_same_document():
    data = big_document()
    assert summary(sx.parse(data, parallel=True)) == summary(
        sx.parse(data, parallel=False)
    )
    # Errors: the first in document order either way.
    bad = data.replace(b"<Latitude>1</Latitude>", b"<Latitude>99</Latitude>", 3)
    bad = bad.replace(b'code="HHN"', b'code="HHN" x="1" x="2"', 1)
    errors = []
    for parallel in (True, False):
        with pytest.raises(ValueError) as e:
            sx.parse(bad, parallel=parallel)
        errors.append(str(e.value))
    assert errors[0] == errors[1]


SCRIPT = """
import pickle, sys
from test_inventory_stationxml_bindings import big_document, summary, sx
pickle.dump(summary(sx.parse(big_document(), parallel=True)), sys.stdout.buffer)
"""


def test_thread_count_does_not_change_the_document():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[os.path.dirname(here), here])
    assert len(one) > 1000


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    here = os.path.dirname(os.path.abspath(__file__))
    assert_runs_on_seis_pool(
        f"import sys\nsys.path[:0] = [{os.path.dirname(here)!r}, {here!r}]\n"
        "from test_inventory_stationxml_bindings import big_document\n"
        "import seis._seis.stationxml as sx\n"
        "sx.parse(big_document(), parallel=True)\n",
        threads=3,
    )
