"""The lazy ``seis.Inventory``: what works without building ObsPy
objects, the same results as ObsPy's inventory, mutation, copying and
pickling."""

from __future__ import annotations

import copy
import io
import itertools
import pickle
import threading
import warnings

import numpy as np
import obspy
import pytest
from obspy import UTCDateTime
from stationxml_helpers import (
    channel,
    document,
    example,
    message,
    network,
    outcome,
    require_corpus,
    station,
    stationxml_files,
)

import seis
from seis.inventory._inventory import wrap


def lazy(inv) -> bool:
    return "_lazy" in inv.__dict__ and "_networks" not in inv.__dict__


def pair(data: bytes | None = None):
    data = example() if data is None else data
    return obspy.read_inventory(io.BytesIO(data)), seis.read_inventory(
        data, _strict=True
    )


def corpus_file(name: str) -> bytes:
    require_corpus()
    (path,) = [f for f in stationxml_files() if f.endswith(name)]
    with open(path, "rb") as f:
        return f.read()


def recorded(f):
    """``(outcome of f(), [(category, message) of its warnings])``."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = outcome(f)
    return out, [(x.category, message(x.message)) for x in w]


def test_reading_builds_no_obspy_objects():
    _, inv = pair()
    assert lazy(inv)
    view = inv.__dict__["_lazy"]
    assert view.networks is None and not view.source.channels
    assert len(inv) == 3
    str(inv)
    inv.get_contents()
    sub = inv.select(station="A*")
    assert lazy(sub) and lazy(inv)
    assert not view.source.channels


def test_networks_are_built_once_and_shared_by_shallow_copies():
    a, inv = pair()
    shallow = copy.copy(inv)
    nets = inv.networks
    assert not lazy(inv) and lazy(shallow)
    assert shallow.networks is nets
    assert inv.__dict__.keys() == a.__dict__.keys()
    assert inv == a
    inv.networks = []
    assert inv.networks == [] and len(inv) == 0
    with pytest.raises(ValueError, match="Network objects"):
        inv.networks = [1]


def test_obspy_methods_build_the_networks():
    a, inv = pair()
    assert [n.code for n in inv] == [n.code for n in a]
    assert inv[0] == a[0]
    assert not lazy(inv)
    _, inv = pair()
    assert inv.copy() == a
    _, inv = pair()
    buf = io.BytesIO()
    inv.write(buf, format="STATIONXML")
    assert obspy.read_inventory(io.BytesIO(buf.getvalue())) == a


def test_constructed_inventories_are_obspy_ones():
    inv = seis.Inventory(networks=[obspy.core.inventory.Network("A")], source="x")
    ref = obspy.Inventory(networks=[obspy.core.inventory.Network("A")], source="x")
    assert inv == ref and not lazy(inv) and len(inv) == 1
    assert inv.select(network="A") == ref.select(network="A")
    assert inv.get_contents() == ref.get_contents()
    assert wrap(inv) is inv
    w = wrap(ref)
    assert isinstance(w, seis.Inventory) and w.networks is ref.networks


# --------------------------------------------------------------------------
# select
# --------------------------------------------------------------------------

SELECTIONS = [
    {},
    {"network": "X?"},
    {"network": "y*"},
    {"network": "ZZ"},
    {"station": "AAA"},
    {"station": "?B*"},
    {"location": "00"},
    {"location": ""},
    {"channel": "HH?"},
    {"channel": "*Z", "location": "*"},
    {"time": UTCDateTime(2012, 1, 1)},
    {"time": UTCDateTime(2016, 1, 1)},
    {"starttime": UTCDateTime(2014, 1, 1)},
    {"endtime": UTCDateTime(2011, 1, 1)},
    {"starttime": UTCDateTime(2015, 1, 1), "endtime": UTCDateTime(2015, 1, 1)},
    {"sampling_rate": 100},
    {"sampling_rate": 50.0000001},
    {"keep_empty": True},
    {"keep_empty": True, "channel": "XXX"},
    {"channel": "XXX"},
    {"minlatitude": 10},
    {"maxlatitude": 10, "minlongitude": 0},
    {"latitude": 40, "longitude": 2, "maxradius": 1},
    {"latitude": 40, "longitude": 2, "minradius": 10},
    {"network": 1},
    {"time": "not a time"},
]


@pytest.mark.parametrize("kwargs", SELECTIONS, ids=str)
def test_select_like_obspy(kwargs):
    a, inv = pair()
    want = recorded(lambda: a.select(**kwargs))
    got = recorded(lambda: inv.select(**kwargs))
    assert got[1] == want[1]
    if isinstance(want[0], tuple):
        assert got[0] == want[0]
        return
    assert lazy(got[0]) and lazy(inv)
    assert len(got[0]) == len(want[0])
    assert got[0].get_contents() == want[0].get_contents()
    assert got[0] == want[0]
    # A selection of a selection.
    assert got[0].select(channel="H*") == want[0].select(channel="H*")


def test_select_without_sampling_rates_warns_like_obspy():
    data = document(
        network(
            "A",
            station(
                "S", channel(rate="nan").replace("<SampleRate>nan</SampleRate>", "")
            ),
        )
    )
    a, inv = pair(data)
    want = recorded(lambda: a.select(sampling_rate=1))
    got = recorded(lambda: inv.select(sampling_rate=1))
    assert got[1] == want[1] and len(got[1]) == 1
    assert got[0] == want[0]


def test_select_on_corpus_files():
    for name in ("IU_ANMO_BH.xml", "Modified_IRIS_response_level_station.xml"):
        data = corpus_file(name)
        a, inv = pair(data)
        for kwargs in SELECTIONS[:-2]:
            got, want = inv.select(**kwargs), a.select(**kwargs)
            assert got.get_contents() == want.get_contents()
            assert got == want


def test_selections_share_channels_and_not_networks():
    a, inv = pair()
    sub = inv.select(network="XX")
    cha = sub[0][0][0]
    assert inv[0][0][0] is cha
    assert inv[0] is not sub[0]
    # As in ObsPy.
    sub_a = a.select(network="XX")
    assert a[0][0][0] is sub_a[0][0][0] and a[0] is not sub_a[0]


# --------------------------------------------------------------------------
# lookups
# --------------------------------------------------------------------------


def lookups():
    ids = ["XX.AAA.00.HHZ", "XX.AAA.00.HHN", "XX.AAA..LHZ", "XX.BBB.10.HHZ",
           "YY.AAA..BHZ", "XX.AAA.00.XXX", "QQ.AAA.00.HHZ"]  # fmt: skip
    times = [UTCDateTime(2009, 1, 1), UTCDateTime(2012, 1, 1),
             UTCDateTime(2015, 1, 1), UTCDateTime(2020, 1, 1),
             UTCDateTime(2015, 1, 1, precision=3), None, "2012-01-01"]  # fmt: skip
    return list(itertools.product(ids, times))


def test_get_response_like_obspy():
    a, inv = pair()
    for seed_id, t in lookups():
        want = recorded(lambda s=seed_id, t=t: a.get_response(s, t))
        got = recorded(lambda s=seed_id, t=t: inv.get_response(s, t))
        assert got == want, (seed_id, t)
    assert lazy(inv)
    for bad in ("XX.AAA.00", "XX.AAA.00.HHZ.X", 5, None):
        assert recorded(lambda b=bad: inv.get_response(b, None)) == recorded(
            lambda b=bad: a.get_response(b, None)
        )


def test_get_response_returns_the_channel_response():
    _, inv = pair()
    t = UTCDateTime(2012, 1, 1)
    r = inv.get_response("XX.AAA.00.HHZ", t)
    assert inv.get_response("XX.AAA.00.HHZ", t) is r
    assert inv.select(station="AAA").get_response("XX.AAA.00.HHZ", t) is r
    assert inv[0][0][0].response is r


@pytest.mark.parametrize(
    "method", ["get_channel_metadata", "get_coordinates", "get_orientation"]
)
def test_channel_metadata_like_obspy(method):
    a, inv = pair()
    for seed_id, t in lookups():
        want = recorded(lambda s=seed_id, t=t: getattr(a, method)(s, t))
        got = recorded(lambda s=seed_id, t=t: getattr(inv, method)(s, t))
        assert got == want, (seed_id, t)
    assert recorded(lambda: getattr(inv, method)("A.B")) == recorded(
        lambda: getattr(a, method)("A.B")
    )
    assert lazy(inv)


def test_lookups_on_materialized_inventories_are_obspy_ones():
    a, inv = pair()
    assert inv.networks == a.networks
    t = UTCDateTime(2012, 1, 1)
    assert inv.get_response("XX.AAA.00.HHZ", t) == a.get_response("XX.AAA.00.HHZ", t)
    assert inv.get_coordinates("XX.AAA.00.HHZ", t) == a.get_coordinates(
        "XX.AAA.00.HHZ", t
    )


# --------------------------------------------------------------------------
# mutation
# --------------------------------------------------------------------------


def test_changes_to_handed_out_channels_are_seen():
    a, inv = pair()
    sub_a, sub = a.select(station="AAA"), inv.select(station="AAA")
    for x in (sub_a, sub):
        cha = x[0][0][0]
        cha.code = "QQQ"
        cha.location_code = "99"
        cha.start_date = UTCDateTime(1990, 1, 1)
        cha.sample_rate = 1.0
        cha.response = None
    # The lazy inventory sees the changed channel as ObsPy's does.
    assert lazy(inv)
    for kwargs in ({"channel": "QQQ"}, {"location": "99"}, {"sampling_rate": 1.0},
                   {"time": UTCDateTime(1995, 1, 1)}, {}):  # fmt: skip
        assert inv.select(**kwargs) == a.select(**kwargs)
    assert inv.get_contents() == a.get_contents()
    t = UTCDateTime(2012, 1, 1)
    for seed_id in ("XX.AAA.99.QQQ", "XX.AAA.00.HHZ"):
        assert recorded(lambda s=seed_id: inv.get_response(s, t)) == recorded(
            lambda s=seed_id: a.get_response(s, t)
        )
        assert recorded(lambda s=seed_id: inv.get_coordinates(s, t)) == recorded(
            lambda s=seed_id: a.get_coordinates(s, t)
        )
    assert inv == a


def test_changes_to_responses_reach_remove_response():
    _, inv = pair()
    tr = seis.Trace(np.random.default_rng(1).standard_normal(500))
    stats = {"network": "XX", "station": "AAA", "location": "00", "channel": "HHZ",
             "sampling_rate": 100, "starttime": UTCDateTime(2012, 1, 1)}  # fmt: skip
    tr.stats.update(stats)
    before = tr.copy().remove_sensitivity(inventory=inv).data
    r = inv.get_response("XX.AAA.00.HHZ", tr.stats.starttime)
    r.instrument_sensitivity.value *= 2
    after = tr.copy().remove_sensitivity(inventory=inv).data
    np.testing.assert_allclose(after * 2, before, rtol=1e-15)


# --------------------------------------------------------------------------
# copies and pickles
# --------------------------------------------------------------------------


def test_deepcopy_is_independent():
    a, inv = pair()
    t = UTCDateTime(2012, 1, 1)
    r = inv.get_response("XX.AAA.00.HHZ", t)
    deep = copy.deepcopy(inv)
    assert lazy(deep)
    r2 = deep.get_response("XX.AAA.00.HHZ", t)
    assert r2 is not r and r2 == r
    r2.instrument_sensitivity.value = 1.0
    assert r.instrument_sensitivity.value == 10000
    assert deep.__dict__["_lazy"].source.doc is inv.__dict__["_lazy"].source.doc
    assert copy.deepcopy(inv) == a
    built = copy.deepcopy(inv)
    assert built.networks == a.networks
    assert copy.deepcopy(built) == a


@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
def test_pickles_hold_the_document(protocol):
    data = example()
    a, inv = pair(data)
    t = UTCDateTime(2012, 1, 1)
    inv.get_response("XX.AAA.00.HHZ", t).instrument_sensitivity.value = 5.0
    a[0][0][0].response.instrument_sensitivity.value = 5.0
    blob = pickle.dumps(inv, protocol)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = pickle.loads(blob)
    assert lazy(back)
    assert back.get_response("XX.AAA.00.HHZ", t).instrument_sensitivity.value == 5.0
    assert back == a
    # Materialized inventories pickle as ObsPy's do.
    assert pickle.loads(pickle.dumps(back, protocol)) == a


def test_pickles_are_small():
    data = corpus_file("Modified_IRIS_response_level_station.xml")
    a, inv = pair(data)
    assert len(pickle.dumps(inv)) < len(data) + 2000
    assert pickle.loads(pickle.dumps(inv)) == a


def test_adding_networks_returns_a_new_inventory():
    a, inv = pair()
    b, inv2 = pair()
    n = len(a)
    assert inv + inv2 == a + b
    # ObsPy's __add__ extends the left inventory's list of networks; seis's
    # leaves both inventories as they were.
    assert len(inv) == n and inv == pair()[0]
    new = inv.extend(inv2.networks)
    assert type(new) is type(inv) and len(new) == 2 * n and len(inv) == n
    assert len(inv.extend(inv2)) == 2 * n and len(inv) == n
    _, inv3 = pair()
    same = inv3
    inv3 += obspy.core.inventory.Network("N")
    assert len(inv3) == n + 1 and len(same) == n
    # ObsPy's own code still extends in place.
    ns = {
        "__name__": "obspy.fake",
        "inv": same,
        "net": obspy.core.inventory.Network("M"),
    }
    exec("inv.extend([net])\ninv += net\n", ns)
    assert len(same) == n + 2


def test_threads_share_what_is_built():
    # Threads reading one inventory get the same networks and responses
    # (built once, under the document's lock).
    t = UTCDateTime(2012, 1, 1)
    for _ in range(5):
        inv = seis.read_inventory(example())
        barrier = threading.Barrier(8)
        seen: dict = {"networks": [], "response": []}

        def use(k: int, inv=inv, barrier=barrier, seen=seen):
            barrier.wait()
            if k % 2:
                seen["networks"].append(inv.networks)
            else:
                seen["response"].append(inv.get_response("XX.AAA.00.HHZ", t))

        threads = [threading.Thread(target=use, args=(k,)) for k in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for objs in seen.values():
            assert len(objs) == 4 and all(obj is objs[0] for obj in objs)
        cha = inv.select(channel="HHZ", time=t)[0][0][0]
        assert cha.response is seen["response"][0]


def test_failed_materialization_can_be_retried(monkeypatch):
    inv = seis.read_inventory(example())
    src = inv.__dict__["_lazy"].source
    station = src.station

    def fail(index):
        raise RuntimeError("no")

    monkeypatch.setattr(src, "station", fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no"):
            _ = inv.networks
    monkeypatch.setattr(src, "station", station)
    assert inv == obspy.read_inventory(io.BytesIO(example()))


def test_file_objects_are_left_where_obspy_leaves_them():
    data = example()
    for start in (0, 4):
        positions = []
        for read in (obspy.read_inventory, seis.read_inventory):
            f = io.BytesIO(b"junk"[:start] + data)
            f.seek(start)
            inv = read(f)
            positions.append(f.tell())
        assert positions[0] == positions[1], start
    # (A BytesIO at its start can be read again, as with ObsPy.)
    f = io.BytesIO(data)
    assert seis.read_inventory(f) == seis.read_inventory(f) == inv


def test_shallow_copies_share_the_built_networks():
    # As for ObsPy's inventories: a shallow copy shares the networks, built
    # once by whichever of the two uses them first.
    a, inv = pair()
    other = copy.copy(inv)
    assert other.networks == a.networks
    assert len(inv) == len(a) and inv.networks is other.networks
