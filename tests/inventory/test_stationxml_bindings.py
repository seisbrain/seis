"""The aseis._aseis.stationxml bindings: zero copy, validation, dates,
fuzzing with malformed documents and thread-count determinism."""

from __future__ import annotations

import io
import os
import pickle
import subprocess
import sys
import warnings

import aseis._aseis.stationxml as sx
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from stationxml_helpers import (
    RESPONSE,
    channel,
    document,
    example,
    network,
    read_both,
    station,
)

from aseis.inventory._inventory import _time_ns
from aseis.testing import assert_runs_on_aseis_pool


def address(b: bytes) -> int:
    return np.frombuffer(b, dtype=np.uint8).ctypes.data


def moved(a: np.ndarray) -> bool:
    """Owned by a Rust allocation moved into numpy (not copied)."""
    return a.flags.owndata is False and a.base is not None


def parsed(data: bytes, **kwargs):
    doc = sx.parse(data, **kwargs)
    doc.resolve_times([_time_ns(t) for t in doc.time_texts()])
    return doc


def test_the_input_is_read_in_place():
    data = example()
    doc = sx.parse(data)
    assert doc.data is data
    assert doc._debug_text_address() == address(data)
    bom = b"\xef\xbb\xbf" + data
    assert sx.parse(bom)._debug_text_address() == address(bom) + 3
    latin = data.replace(b"UTF-8", b"ISO-8859-1")
    # ASCII in ISO-8859-1 is read in place, other characters are converted.
    assert sx.parse(latin)._debug_text_address() == address(latin)
    latin = latin.replace(b"site AAA", b"site \xe9")
    doc = sx.parse(latin)
    assert doc._debug_text_address() != address(latin)
    assert doc.fragment("root", 0).startswith(b"<FDSNStationXML")


def test_columns_and_results_are_moved_out_of_rust():
    doc = parsed(example())
    cols = doc.columns()
    numeric = [
        v
        for part in cols.values()
        for k, v in part.items()
        if isinstance(v, np.ndarray)
    ]
    assert len(numeric) == 18 and all(moved(a) for a in numeric)
    res = doc.lookup(["XX.AAA.00.HHZ"])
    assert all(moved(a) for a in res.values())
    resp = doc.response_columns(np.array([0, 1]))
    arrays = [v for v in resp.values() if isinstance(v, np.ndarray)]
    assert len(arrays) == 23 and all(moved(a) for a in arrays)
    # Codes are pyarrow strings.
    assert cols["channels"]["code"].to_pylist()[:2] == ["HHZ", "HHZ"]


def test_channel_indices_are_read_with_their_strides():
    channels = "".join(
        channel("HH" + c, inner=RESPONSE.replace("10000", str(v)))
        for c, v in zip("ZNE", (1, 2, 3), strict=True)
    )
    doc = parsed(document(network("XX", station("AAA", channels))))
    idx = np.array([1, 0, 2], dtype=np.int64)[::-1]
    assert not idx.flags.c_contiguous
    assert doc.sensitivities(idx) == [3.0, 1.0, 2.0]
    assert doc.sensitivities(np.array([[0, 1], [2, 0]])[:, 1]) == [2.0, 1.0]
    with pytest.raises(TypeError):
        doc.sensitivities(np.array([0.0]))


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda d: d.fragment("channel", 99), "channel index 99 out of range"),
        (lambda d: d.fragment("station", -1), "station index -1 out of range"),
        (lambda d: d.fragment("network", 5), "network index 5"),
        (lambda d: d.fragment("thing", 0), "unknown part"),
        (lambda d: d.sensitivities(np.array([7])), "channel index 7"),
        (lambda d: d.response_columns(np.array([3])), "no response aseis compiles"),
        (lambda d: d.response_columns(np.array([-2])), "channel index -2"),
        (lambda d: d.lookup(["A.B.C.D"], [1, 2]), "1 ids for 2 times"),
        (lambda d: d.resolve_times([None]), "1 values for 0 dates"),
    ],
)
def test_bad_arguments(call, match):
    with pytest.raises(ValueError, match=match):
        call(parsed(example()))


def test_lookups_need_resolved_dates():
    doc = sx.parse(document(network("A", station("S", channel(start="2010-001")))))
    assert doc.time_texts() == ["2010-001"]
    with pytest.raises(ValueError, match="not resolved"):
        doc.lookup(["A.S.00.HHZ"])
    doc.resolve_times([None])
    assert doc.lookup(["A.S.00.HHZ"])["channels"].tolist() == [0]
    assert doc.columns()["channels"]["start"] == [None]


DATES = [
    "2010-01-01", "2010-01-01T00:00:00", "2010-01-01T12:34:56.789Z",
    "2010-01-01T23:59:59.9999995", "2010-01-01T23:59:59.1234565",
    "1969-12-31T23:59:59.5", "1600-02-29T00:00:00", "2599-12-31T23:59:59.999999",
    "0001-01-01T00:00:00", "9999-12-31T23:59:59.999999999", "2010-02-30",
    "2010-1-1", " 2010-01-01", "2010-01-01T24:00:00", "2010-001", "20100101",
    "2010-01-01T00:00", "2010-01-01T00:00:00+01:00", "2010-01-01t00:00:00",
    "2010-01-01T00:00:60", "",
]  # fmt: skip


@pytest.mark.parametrize("text", DATES)
def test_dates_like_utcdatetime(text):
    # Dates converted in Rust are those UTCDateTime converts to the same
    # nanoseconds; the rest are left to UTCDateTime.
    doc = sx.parse(document(network("A", station("S", channel(start=text)))))
    left = doc.time_texts()
    doc.resolve_times([_time_ns(t) for t in left])
    got = doc.columns()["channels"]["start"][0]
    assert got == _time_ns(text)
    if text not in left:
        assert got == UTCDateTime(text)._ns


# Seconds of 0001-01-01 and 9999-12-31T23:59:59.
@given(
    st.integers(-62_135_596_800, 253_402_300_799),
    st.integers(0, 999_999_999),
    st.booleans(),
)
@settings(max_examples=300, deadline=None)
def test_generated_dates_like_utcdatetime(seconds, nanos, zulu):
    t = UTCDateTime(ns=seconds * 10**9)
    text = t.strftime("%Y-%m-%dT%H:%M:%S") + f".{nanos:09d}".rstrip("0") + "Z" * zulu
    doc = sx.parse(document(network("A", station("S", channel(start=text)))))
    left = doc.time_texts()
    doc.resolve_times([_time_ns(x) for x in left])
    assert doc.columns()["channels"]["start"][0] == _time_ns(text)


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
        doc = parsed(data)
    except ValueError:
        return
    cols = doc.columns()
    for k, n in (("network", 0), ("station", 0), ("channel", 0)):
        if len(cols[k + "s"]["code"]):
            doc.fragment(k, n)
    doc.fragment("root", 0)


@given(broken_documents())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_fuzz_read_inventory(data):
    # aseis.read_inventory raises what ObsPy raises, with the same warnings,
    # or returns an equal inventory, whose ObsPy objects are then built
    # without warnings.
    a, wa, b, wb = read_both(io.BytesIO(data))
    assert wa == wb
    if isinstance(a, Exception):
        assert type(b) is type(a)
    else:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert b == a
        assert not w, [str(x.message) for x in w]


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
            parsed(data)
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
    ids = [f"XX.S{i:03d}.00.HHZ" for i in range(0, 400, 7)]
    found = doc.lookup(ids, [UTCDateTime(2012, 1, 1)._ns] * len(ids))
    resp = doc.response_columns(np.arange(0, 30, dtype=np.int64))
    frags = [doc.fragment("station", i) for i in (0, 399, 799)]
    found = {k: v.tolist() for k, v in found.items()}
    resp = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in resp.items()}
    return pickle.dumps((parts, found, resp, frags))


def test_parallel_reading_gives_the_same_document():
    data = big_document()
    assert summary(parsed(data, parallel=True)) == summary(parsed(data, parallel=False))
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
import sys
sys.path[:0] = [{tests!r}, {here!r}]
from test_stationxml_bindings import big_document, parsed, summary
sys.stdout.buffer.write(summary(parsed(big_document(), parallel=True)))
"""


def test_thread_count_does_not_change_the_document():
    here = os.path.dirname(os.path.abspath(__file__))
    script = SCRIPT.format(tests=os.path.dirname(here), here=here)
    results = []
    for threads in ("1", "4"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, check=True
        )
        results.append(proc.stdout)
    assert results[0] == results[1] and len(results[0]) > 1000


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_aseis_pool():
    here = os.path.dirname(os.path.abspath(__file__))
    assert_runs_on_aseis_pool(
        f"import sys\nsys.path[:0] = [{os.path.dirname(here)!r}, {here!r}]\n"
        "from test_stationxml_bindings import big_document\n"
        "import aseis._aseis.stationxml as sx\n"
        "sx.parse(big_document(), parallel=True)\n",
        threads=3,
    )
