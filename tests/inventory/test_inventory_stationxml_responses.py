"""Responses straight from the StationXML document: the compiled columns
equal those compiled from ObsPy's objects, and ``remove_response`` and
``remove_sensitivity`` with an aseis inventory equal, bit for bit, the
same calls with ObsPy's inventory of the same file."""

from __future__ import annotations

import io
import os
import re
import warnings

import numpy as np
import obspy
import pytest
from inventory_helpers import OBSPY, inventory_of, polynomial, pz, response, stream_of
from obspy import UTCDateTime
from obspy.core.inventory import PolesZerosResponseStage, PolynomialResponseStage
from stationxml_helpers import (
    RESPONSE,
    channel,
    compiled_like_obspy,
    document,
    message,
    network,
    require_corpus,
    same_columns,
    station,
    stationxml_files,
)

import aseis
from aseis.inventory._compile import compile_any, compile_responses
from aseis.inventory._inventory import RustResponse

SELECTIONS = [(None, None), (1, 1), (2, None), (None, 2), (3, 5), (0, None)]


def flat(inv) -> list:
    return [(n, s, c) for n in inv for s in n for c in s]


@pytest.fixture(scope="module")
def corpus():
    require_corpus()
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in stationxml_files():
            out.append(
                (f, obspy.read_inventory(f), aseis.read_inventory(f, _strict=True))
            )
    return out


def test_document_columns_equal_compiled_objects(corpus):
    compared = sum(compiled_like_obspy(a, b, SELECTIONS) for _, a, b in corpus)
    assert compared > 500


def test_bundled_responses_compile_unless_obspy_needs_its_objects(corpus):
    # Responses are compiled from the document except where ObsPy's own
    # objects are needed: a polynomial first stage (its time-domain path)
    # and a digital poles-and-zeros stage whose decimation ObsPy fills from
    # the other stages. Those are evaluated from ObsPy's objects.
    def needs_objects(r) -> bool:
        first = r.response_stages[0]
        return isinstance(first, PolynomialResponseStage) or any(
            isinstance(s, PolesZerosResponseStage)
            and s.pz_transfer_function_type == "DIGITAL (Z-TRANSFORM)"
            and s.stage_gain
            and s.decimation_input_sample_rate is None
            for s in r.response_stages
        )

    total = 0
    for f, a, b in corpus:
        src = b.__dict__["_lazy"].source
        for i, (_, _, cha) in enumerate(flat(a)):
            if cha.response is not None and cha.response.response_stages:
                total += 1
                assert src.compilable[i] != needs_objects(cha.response), (f, i)
    assert total > 100


def trace_for(net, sta, cha, seed: int) -> aseis.Trace:
    t = cha.start_date + 86400 if cha.start_date else UTCDateTime(2020, 1, 1)
    sr = float(cha.sample_rate) if cha.sample_rate else 1.0
    header = {"network": net.code, "station": sta.code, "location": cha.location_code,
              "channel": cha.code, "starttime": t, "sampling_rate": sr}  # fmt: skip
    data = np.random.default_rng(seed).standard_normal(600)
    return aseis.Trace(data=data, header=header)


def removed(tr, inv, method: str = "remove_response", **kwargs):
    """``(data, processing, warnings)`` (of every trace) or ``(type,
    message)`` raised. The processing entries name inventories by class
    and address, which differ: they are replaced by ``<inventory>``."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = getattr(tr, method)(inventory=inv, **kwargs)
        except Exception as e:
            return type(e), message(e)
    assert out is not tr
    traces = out if isinstance(out, obspy.Stream) else [out]
    data = np.concatenate([t.data for t in traces])
    processing = [
        [
            re.sub(r"<[\w.]+ object at 0x[0-9A-Fa-f]+>", "<inventory>", p)
            for p in t.stats.processing
        ]
        for t in traces
    ]
    return data, processing, [(x.category, message(x.message)) for x in w]


def assert_same(a, b, where):
    if len(a) == 2 or len(b) == 2:
        assert a == b, where
        return
    assert a[0].dtype == b[0].dtype and a[0].tobytes() == b[0].tobytes(), where
    assert a[1:] == b[1:], where


def test_remove_response_equals_obspy_inventory_path(corpus):
    done = succeeded = 0
    for f, a, b in corpus:
        for k, (net, sta, cha) in enumerate(flat(a)):
            if cha.response is None:
                continue
            tr = trace_for(net, sta, cha, k)
            sr = tr.stats.sampling_rate
            kw = {"output": "VEL", "water_level": 60,
                  "pre_filt": (0.001, 0.002, sr / 4, sr / 2.1)}  # fmt: skip
            where = (os.path.relpath(f, OBSPY), tr.id)
            want = removed(tr, a, **kw)
            assert_same(want, removed(tr, b, **kw), where)
            succeeded += len(want) == 3
            assert_same(
                removed(tr, a, "remove_sensitivity"),
                removed(tr, b, "remove_sensitivity"),
                where,
            )
            done += 1
    # (Measured: 126 channels, 110 removed, the rest raise ObsPy's errors.)
    assert done > 120 and succeeded > 100


def test_streams_of_several_inventories(corpus):
    # Traces of several files in one stream, inventories as a list (lazy
    # and ObsPy's mixed), stage selections, a file read by aseis.
    pick = [(f, a, b) for f, a, b in corpus if any(c.response for _, _, c in flat(a))][
        :6
    ]
    traces, objs, lazies, mixed = [], [], [], []
    for j, (_, a, b) in enumerate(pick):
        for k, (net, sta, cha) in enumerate(flat(a)[:4]):
            if cha.response is not None:
                traces.append(trace_for(net, sta, cha, 100 * j + k))
        objs.append(a)
        lazies.append(b)
        mixed.append(a if j % 2 else b)
    st = aseis.Stream(traces)
    for kw in ({}, {"start_stage": 2}, {"end_stage": 1}, {"output": "DEF"}):
        want = removed(st, objs, **kw)
        assert_same(want, removed(st, lazies, **kw), kw)
        assert_same(want, removed(st, mixed, **kw), kw)
    f, a, _ = pick[0]
    one = aseis.Stream([tr for tr in traces if tr.stats.network == flat(a)[0][0].code])
    # a file name is read first (``aseis.read_inventory``)
    with pytest.raises(TypeError, match="read_inventory"):
        one.remove_response(f)
    by_object, by_read = removed(one, a), removed(one, aseis.read_inventory(f))
    assert by_object[0].tobytes() == by_read[0].tobytes()


def test_traces_off_microsecond_precision_and_odd_ids():
    data = document(
        network(
            "XX",
            station(
                "AAA",
                channel(start="2010-01-01T00:00:00", end="2015-01-01T00:00:00")
                + channel(start="2015-01-01T00:00:00"),
            ),
        )
    )
    edge = UTCDateTime(2015, 1, 1)._ns
    times = [
        UTCDateTime(2015, 1, 1, precision=3),
        UTCDateTime(2015, 1, 1, 0, 0, 0, 999),
    ]
    # Around the epochs' edge, where the lookup rounds to microseconds as
    # ObsPy compares (half to even).
    times += [
        UTCDateTime(ns=edge + d) for d in (-1500, -501, -500, -499, 499, 500, 501, 1500)
    ]
    for t in times:
        # (A fresh inventory each time: no channel built by an earlier one.)
        a, b = obspy.read_inventory(io.BytesIO(data)), aseis.read_inventory(data)
        tr = aseis.Trace(np.arange(200.0), header={"network": "XX", "station": "AAA",
                         "location": "00", "channel": "HHZ", "sampling_rate": 100,
                         "starttime": t})  # fmt: skip
        tr.stats.starttime.precision = t.precision
        got = removed(tr, b)
        assert len(got) == 3
        assert t.precision != 6 or not b.__dict__["_lazy"].source.channels
        assert_same(removed(tr, a), got, t)
        for code in ("HHN", "HHZ.X"):
            odd = tr.copy()
            odd.stats.channel = code
            assert_same(removed(odd, a), removed(odd, b), code)


def test_default_precision_other_than_microseconds_is_left_to_obspy(monkeypatch):
    # ObsPy's objects take UTCDateTime's default precision when read, and
    # compare dates at the lower precision of the two.
    data = document(
        network("XX", station("AAA", channel(start="2010-01-01T00:00:00.0004")))
    )
    t = UTCDateTime(2010, 1, 2)
    monkeypatch.setattr(UTCDateTime, "DEFAULT_PRECISION", 3)
    a, b = obspy.read_inventory(io.BytesIO(data)), aseis.read_inventory(data)
    assert "_lazy" not in b.__dict__
    tr = aseis.Trace(np.arange(200.0), header={"network": "XX", "station": "AAA",
                     "location": "00", "channel": "HHZ", "sampling_rate": 100,
                     "starttime": t - 86400})  # fmt: skip
    tr.stats.starttime.precision = 6
    assert_same(removed(tr, a), removed(tr, b), "precision 3")


def test_repeated_traces_compile_their_response_once():
    # Two traces of one channel: no warning ObsPy's inventory does not give
    # (a digital poles-and-zeros stage without decimation is evaluated from
    # ObsPy's objects, built by the first trace), one compiled response.
    digital = RESPONSE.replace("LAPLACE (RADIANS/SECOND)", "DIGITAL (Z-TRANSFORM)")
    for inner in (RESPONSE, digital):
        data = document(network("XX", station("AAA", channel(inner=inner))))
        a, b = obspy.read_inventory(io.BytesIO(data)), aseis.read_inventory(data)
        net, sta, cha = flat(a)[0]
        tr = trace_for(net, sta, cha, 0)
        st = aseis.Stream([tr, tr.copy()])
        for method in ("remove_response", "remove_sensitivity"):
            got = removed(st, b, method)
            assert len(got) == 3
            assert_same(removed(st, a, method), got, (inner == digital, method))
    src = (
        aseis.read_inventory(document(network("XX", station("AAA", channel()))))
        .__dict__["_lazy"]
        .source
    )
    assert src.compilable[0] and src.response(0) is src.response(0)


def test_changed_channels_are_used():
    data = document(network("XX", station("AAA", channel())))
    a, b = obspy.read_inventory(io.BytesIO(data)), aseis.read_inventory(data)
    tr = aseis.Trace(np.arange(300.0), header={"network": "XX", "station": "AAA",
                     "location": "00", "channel": "HHZ", "sampling_rate": 100,
                     "starttime": UTCDateTime(2012, 1, 1)})  # fmt: skip
    before = removed(tr, b)
    for inv in (a, b):
        cha = inv.select(channel="HHZ")[0][0][0]
        cha.code = "HHE"
        cha.response.response_stages[0].stage_gain = 3.0
    renamed = removed(tr, b)
    assert len(before) == 3 and renamed[0] is ValueError
    assert_same(removed(tr, a), renamed, "renamed")
    # Off microsecond precision too (compared by the objects).
    old = tr.copy()
    old.stats.starttime.precision = 3
    assert removed(old, b)[0] is ValueError
    assert_same(removed(old, a), removed(old, b), "renamed, precision 3")
    tr.stats.channel = "HHE"
    changed = removed(tr, b)
    assert len(changed) == 3 and changed[0].tobytes() != before[0].tobytes()
    assert_same(removed(tr, a), changed, "changed")
    # A selection taken before is changed as well.
    for inv in (a, b):
        inv.select(channel="HHE")[0][0][0].response = None
    assert removed(tr, b)[0] is ValueError
    assert_same(removed(tr, a), removed(tr, b), "removed")


def test_responses_left_to_obspy_objects(tmp_path):
    # A polynomial response and one without stages are not compiled from
    # the document; their ObsPy objects are built and used.
    responses = [response([polynomial()]), response([pz()])]
    st = stream_of(responses)
    inv = inventory_of(st, responses)
    path = tmp_path / "inv.xml"
    inv.write(str(path), format="STATIONXML")
    # (The sensitivity commented out.)
    inner = RESPONSE.replace("<InstrumentSensitivity>", "<!--").replace(
        "</InstrumentSensitivity>", "-->"
    )
    no_sens = document(network("XX", station("AAA", channel(inner=inner))))
    for data in (path.read_bytes(), no_sens):
        a, b = obspy.read_inventory(io.BytesIO(data)), aseis.read_inventory(data)
        for k, (net, sta, cha) in enumerate(flat(a)):
            tr = trace_for(net, sta, cha, k)
            assert_same(removed(tr, a), removed(tr, b), tr.id)
            assert_same(
                removed(tr, a, "remove_sensitivity"),
                removed(tr, b, "remove_sensitivity"),
                tr.id,
            )


def test_compile_any_joins_documents_and_objects():
    data = document(network("XX", station("AAA", channel() + channel("HHN"))))
    b = aseis.read_inventory(data)
    b2 = aseis.read_inventory(data)
    src, src2 = (x.__dict__["_lazy"].source for x in (b, b2))
    r = obspy.read_inventory(io.BytesIO(data))[0][0][0].response
    items = [RustResponse(src, 0), r, RustResponse(src, 1), RustResponse(src2, 0), r]
    names = list("abcde")
    got = compile_any(items, names)
    want = compile_responses([r] * 5, names)
    assert same_columns(want, got)
    assert same_columns(compile_any([r], ["a"]), compile_responses([r], ["a"]))
    assert RustResponse(src, 0).sensitivity() == 10000.0
