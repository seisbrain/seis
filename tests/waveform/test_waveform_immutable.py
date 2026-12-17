"""Every public method of seis's Trace and Stream, found by introspection,
leaves its input unchanged (data bytes, masks, stats, the list of traces)
and returns read-only data and frozen stats: seis objects are immutable."""

from __future__ import annotations

import copy
import inspect
import io
import pickle
import types
import warnings

import matplotlib
import numpy as np
import obspy
import pytest
from obspy.core.trace import Stats
from obspy.core.util import AttribDict

import seis
import seis.waveform as wf
from seis.waveform import Stream, Trace

matplotlib.use("Agg")

PAZ = {
    "poles": [-0.037 + 0.037j, -0.037 - 0.037j],
    "zeros": [0j, 0j],
    "gain": 1.0,
    "sensitivity": 1.0,
}

# Methods whose purpose is to change the list of traces: they raise
# TypeError, as for a tuple (test_list_edits_raise_like_a_tuple).
LIST_EDITS = {"pop", "__setitem__", "__delitem__"}
# Methods that only check the object and return it as it is.
CHECKS = {"verify"}


def example() -> Stream:
    """ObsPy's example stream as seis objects, without attached responses."""
    st = obspy.read()
    for tr in st:
        del tr.stats.response
    return wf.from_obspy(st)


def frozen(stats) -> bool:
    """Whether setting a field of ``stats`` raises (and leaves it)."""
    before = pickle.dumps(stats)
    try:
        stats.station = "CHANGED"
    except TypeError as e:
        assert "stats are immutable" in str(e) and "replace_stats(" in str(e)
        return pickle.dumps(stats) == before
    return False


def calls(kind: str, obj, tmp_path) -> dict:
    """``name: (args, kwargs)`` for every public method of ``kind``."""
    tr = obj if kind == "trace" else obj[0]
    t0, t1 = tr.stats.starttime + 5, tr.stats.starttime + 10
    inv = obspy.read_inventory()
    common = {
        "attach_response": ((inv,), {}),
        "copy": ((), {}),
        "count": ((), {}),
        "decimate": ((2,), {}),
        "detrend": (("linear",), {}),
        "differentiate": ((), {}),
        "filter": (("bandpass",), {"freqmin": 1.0, "freqmax": 5.0}),
        "integrate": ((), {}),
        "interpolate": ((50.0,), {}),
        "max": ((), {}),
        "newbyteorder": (("big",), {}),
        "normalize": ((), {}),
        "plot": ((), {"outfile": str(tmp_path / f"{kind}.png")}),
        "remove_response": ((inv,), {}),
        "remove_sensitivity": ((inv,), {}),
        "replace_stats": ((), {"station": "NEW", "processing": ["a"]}),
        "resample": ((50.0,), {}),
        "simulate": ((), {"paz_remove": PAZ}),
        "slice": ((t0, t1), {}),
        "slide": ((5.0, 5.0), {}),
        "spectrogram": ((), {"outfile": str(tmp_path / f"{kind}-spec.png")}),
        "split": ((), {}),
        "std": ((), {}),
        "taper": ((0.1,), {}),
        "trigger": (("classicstalta",), {"nsta": 10, "nlta": 100}),
        "trim": ((t0, t1), {"pad": True, "fill_value": 0.0}),
        "verify": ((), {}),
        "write": ((str(tmp_path / f"{kind}.mseed"),), {"format": "MSEED"}),
        "__add__": ((obj.copy(),), {}),
        "__mul__": ((2,), {}),
    }
    if kind == "trace":
        return {
            **common,
            "get_id": ((), {}),
            "times": ((), {}),
            "__truediv__": ((3,), {}),
            "__mod__": ((1000,), {}),
            "__getitem__": ((slice(2, 5),), {}),
        }
    return {
        **common,
        "append": ((tr.copy(),), {}),
        "clear": ((), {}),
        "cutout": ((t0, t1), {}),
        "extend": (([tr.copy()],), {}),
        "get_gaps": ((), {}),
        "insert": ((1, tr.copy()), {}),
        "merge": ((), {"method": 1, "fill_value": "interpolate"}),
        "print_gaps": ((), {}),
        "remove": ((tr,), {}),
        "reverse": ((), {}),
        "rotate": (("NE->RT",), {"back_azimuth": 30.0}),
        "select": ((), {"component": "Z"}),
        "sort": ((), {"reverse": True}),
        "stack": ((), {}),
        "__iadd__": ((tr.copy(),), {}),
        "__getitem__": ((slice(0, 2),), {}),
    }


def public_methods(cls) -> set[str]:
    """ObsPy's and seis's public methods (not those other packages add, as
    obsplus adds ``Stream.get_waveforms``)."""
    names = {n for n in dir(cls) if not n.startswith("_")}
    names = {n for n in names if callable(getattr(cls, n))}
    names = {
        n
        for n in names
        if getattr(getattr(cls, n), "__module__", "").split(".")[0] in ("obspy", "seis")
    }
    dunders = {"__add__", "__mul__", "__truediv__", "__mod__", "__iadd__"}
    dunders |= {"__getitem__", "__setitem__", "__delitem__"}
    return names | {n for n in dunders if hasattr(cls, n)}


def snapshot(obj):
    """Everything about a Trace/Stream that must stay unchanged."""
    traces = list(obj) if isinstance(obj, obspy.Stream) else [obj]
    return [
        (
            id(tr),
            type(tr),
            np.ma.getdata(tr.data).tobytes(),
            tr.data.dtype,
            np.ma.getmaskarray(tr.data).tobytes(),
            pickle.dumps(tr.stats),
            sorted(k for k in vars(tr) if k not in ("data", "stats")),
        )
        for tr in traces
    ]


def traces_in(result) -> list:
    """The traces a method returned (in a trace, stream, list or generator)."""
    if isinstance(result, types.GeneratorType):
        result = list(result)
    if isinstance(result, obspy.Trace):
        return [result]
    if isinstance(result, obspy.Stream | list):
        return [t for item in result for t in traces_in(item)]
    return []


@pytest.mark.parametrize("kind", ["trace", "stream"])
def test_every_public_method_leaves_its_input_unchanged(kind, tmp_path):
    cls = Trace if kind == "trace" else Stream
    obj = example() if kind == "stream" else example()[0]
    table = calls(kind, obj, tmp_path)
    # A method ObsPy adds must be added here (and checked) too.
    assert public_methods(cls) - LIST_EDITS == set(table)
    for name, (args, kwargs) in sorted(table.items()):
        obj = example() if kind == "stream" else example()[0]
        before = snapshot(obj)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = getattr(obj, name)(*args, **kwargs)
            got = traces_in(result)
        assert snapshot(obj) == before, name
        assert (result is obj) == (name in CHECKS), name
        for tr in got:
            assert isinstance(tr, Trace), (name, type(tr))
            assert not np.ma.getdata(tr.data).flags.writeable, name
            assert frozen(tr.stats), name
            assert not any(type(v) in (list, AttribDict) for v in tr.stats.values())
        if isinstance(result, obspy.Stream):
            assert isinstance(result, Stream), (name, type(result))


def test_list_edits_raise_like_a_tuple():
    st = example()
    before = snapshot(st)
    edits = [
        lambda: st.pop(),
        lambda: st.pop(0),
        lambda: st.__setitem__(0, st[1]),
        lambda: st.__setitem__(slice(0, 1), [st[1]]),
        lambda: st.__delitem__(0),
    ]
    for edit in edits:
        with pytest.raises(TypeError, match="seis streams are immutable"):
            edit()
    assert snapshot(st) == before
    # ObsPy's own code still edits the list; plain traces become seis views.
    data = [tr.data for tr in st]
    ns = {"__name__": "obspy.fake", "st": st, "obspy": obspy, "np": np}
    exec(
        "first = st.pop(0)\n"
        "st[0] = obspy.Trace(np.arange(5.0))\n"
        "st[1:] = [obspy.Trace(np.arange(3.0))]\n"
        "del st[0]\n",
        ns,
    )
    assert ns["first"].data is data[0]
    assert len(st) == 1 and type(st[0]) is Trace and len(st[0].data) == 3
    assert not st[0].data.flags.writeable


def test_split_masked_and_views_keep_attributes():
    data = np.ma.masked_array(np.arange(10.0), mask=np.arange(10) % 4 == 3)
    tr = Trace(data, header={"sampling_rate": 1.0})
    before = snapshot(tr)
    for out in (tr.split(), Stream([tr]).split()):
        assert snapshot(tr) == before  # (ObsPy's split adds to its input's stats)
        assert type(out) is Stream and [t.stats.npts for t in out] == [3, 3, 2]
        assert all(type(t) is Trace and not t.data.flags.writeable for t in out)
        assert all(np.shares_memory(t.data, tr.data) for t in out)
    plain = obspy.Trace(np.arange(3.0))
    plain.extra = {"a": [1]}
    for new in (seis.waveform.from_obspy(plain), seis.waveform.to_obspy(plain)):
        assert new.extra == plain.extra and new.extra is not plain.extra


def test_overrides_are_documented():
    # The overriding methods say what they return (a new object), in numpydoc.
    for cls in (Trace, Stream):
        for name, func in vars(cls).items():
            if name.startswith("_") or not inspect.isfunction(func):
                continue
            assert func.__doc__ and "Returns\n" in func.__doc__, (cls, name)


def test_waveform_producers_return_immutable_seis_objects():
    # Audit finding 18: functions that make waveforms return seis objects
    # (read-only data, methods that return new objects), not ObsPy's.
    import seis.examples as ex
    import seis.pick as pick
    import seis.source as src

    st = example()
    before = snapshot(st)
    outs = {
        "characteristic": pick.characteristic(st, "classic", sta=0.5, lta=5.0),
        "wood_anderson": src.wood_anderson(st, motion="velocity"),
        "make_source": ex.make_source(1, 2).stream,
    }
    reference, current = ex.make_dvv_pair()
    assert type(reference) is Trace and not reference.data.flags.writeable
    outs["make_dvv_pair"] = current
    assert snapshot(st) == before
    for name, out in outs.items():
        assert type(out) is Stream and len(out), name
        assert all(type(tr) is Trace for tr in out), name
        assert not any(tr.data.flags.writeable for tr in out), name
        with pytest.raises(ValueError, match="read-only"):
            out[0].data[0] = 1.0


@pytest.mark.parametrize("obj", ["trace", "stream"])
def test_options_obspy_ignores_or_changes(obj):
    # inplace is gone even where ObsPy's method ignores unknown options,
    # and ObsPy's code gets copies of dict options it changes.
    x = example() if obj == "stream" else example()[0]
    for name, args in (("integrate", ()), ("interpolate", (50.0,))):
        with pytest.raises(TypeError, match="inplace"):
            getattr(x, name)(*args, inplace=True)
    seedresp = {}
    with pytest.raises(Exception):  # noqa: B017 (ObsPy: no filename)
        x.simulate(seedresp=seedresp)
    assert seedresp == {}


def test_writers_get_copies(tmp_path):
    # GSE2 compresses the samples in place (in C, past the read-only flag)
    # and SEG-Y adds headers to the stats; the input stays as it was.
    tr = Trace(np.arange(1000, dtype=np.int32), header={"station": "A"})
    st = Stream([tr])
    before = snapshot(st)
    for x in (tr, st):
        x.write(str(tmp_path / "a.gse2"), format="GSE2", inplace=True)
        assert snapshot(st) == before
    tr = Trace(
        np.arange(1000, dtype=np.float32),
        header={"station": "A", "sampling_rate": 100.0},
    )
    st = Stream([tr])
    before = snapshot(st)
    for x in (tr, st):
        x.write(str(tmp_path / "a.segy"), format="SEGY")
        assert snapshot(st) == before and "segy" not in tr.stats
    back = seis.read(str(tmp_path / "a.gse2"))
    np.testing.assert_array_equal(back[0].data, np.arange(1000))


def test_header_only_traces_keep_their_length(tmp_path):
    path = str(tmp_path / "a.mseed")
    example().write(path, format="MSEED")
    ref = obspy.read(path, headonly=True)
    st = seis.read(path, headonly=True)
    for got in (st, st.copy(), Stream(list(st)), st.reverse()):
        assert [tr.stats.npts for tr in got] == [tr.stats.npts for tr in ref]
        assert [tr.stats.endtime for tr in got] == [tr.stats.endtime for tr in ref]


def test_masked_arrays_stay_read_only():
    data = np.ma.masked_array(np.arange(5, dtype=np.int16))  # np.ma.nomask
    tr = Trace(data)
    with pytest.raises(ValueError, match="read-only"):
        tr.data[1] = np.ma.masked
    assert data._fill_value is None  # the caller's fill value is not set
    hard = np.ma.masked_array(np.arange(5.0), mask=[0, 1, 0, 0, 0], hard_mask=True)
    tr = Trace(hard, header={"station": "A"})
    assert tr.data.hardmask and tr.data.mask.tolist() == hard.mask.tolist()


def test_new_streams_have_their_own_headers():
    st = example()
    news = (st.reverse(), st.sort(), st.append(st[0]), st.copy(), st[:2], st + st)
    for out in (*news, st.select(component="Z")):
        assert frozen(out[0].stats)
        assert all(a.stats is not b.stats for a in out for b in st)
        new = Trace(data=np.zeros(3), header=out[0].stats)
        assert new.stats.npts == 3 and frozen(new.stats)
        assert out[0].stats.npts == 3000
        assert all(tr.stats.npts == 3000 for tr in st)


def test_new_streams_have_their_own_attributes():
    st = example()
    st.extra = {"a": [1]}
    for out in (st.copy(), st.detrend(), st.reverse()):
        assert out.extra == st.extra and out.extra is not st.extra


# --------------------------------------------------------------------------
# frozen stats, replace_stats
# --------------------------------------------------------------------------


def nested() -> Trace:
    """A seis trace whose stats hold a dict and a list."""
    header = {"station": "A", "sac": {"a": 1, "b": [1, 2]}, "processing": ["x"]}
    return Trace(np.arange(10.0), header=header)


def test_every_way_of_assigning_stats_raises():
    tr = nested()
    st = Stream([tr])
    before = snapshot(st)
    stats = tr.stats
    edits = [
        ("setting 'station'", lambda: setattr(stats, "station", "X")),
        ("setting 'station'", lambda: stats.__setitem__("station", "X")),
        ("setting 'npts'", lambda: setattr(stats, "npts", 3)),
        ("setting 'component'", lambda: setattr(stats, "component", "N")),
        ("deleting 'station'", lambda: delattr(stats, "station")),
        ("deleting 'sac'", lambda: stats.__delitem__("sac")),
        ("update()", lambda: stats.update({"station": "X"})),
        ("setdefault()", lambda: stats.setdefault("new", 1)),
        ("pop()", lambda: stats.pop("station")),
        ("popitem()", lambda: stats.popitem()),
        ("clear()", lambda: stats.clear()),
        ("setting 'a'", lambda: setattr(stats.sac, "a", 2)),
        ("update()", lambda: stats.sac.update(a=2)),
        ("append()", lambda: stats.sac.b.append(3)),
        ("extend()", lambda: stats.processing.extend(["y"])),
        ("__iadd__()", lambda: stats.processing.__iadd__(["y"])),
        ("__setitem__()", lambda: stats.processing.__setitem__(0, "y")),
        ("sort()", lambda: stats.processing.sort()),
        ("tr.stats", lambda: setattr(tr, "stats", Stats())),
        ("tr.meta", lambda: setattr(tr, "meta", Stats())),
        ("tr.id", lambda: setattr(tr, "id", "A.B.C.D")),
        ("del tr.stats", lambda: delattr(tr, "stats")),
        ("del tr.data", lambda: delattr(tr, "data")),
        ("setting 'station'", lambda: setattr(st[0].stats, "station", "X")),
    ]
    for what, edit in edits:
        with pytest.raises(TypeError, match=r"seis trace.* immutable") as e:
            edit()
        assert what in str(e.value)
        assert "replace_stats(" in str(e.value) or "del " in what
    with pytest.raises(TypeError, match=r"replace_stats\(station=\.\.\.\)"):
        stats["station"] = "X"
    with pytest.raises(TypeError, match=r"replace_stats\(\.\.\.\)"):
        stats.sac.a = 2  # a key of stats.sac is not a keyword
    assert snapshot(st) == before and tr.stats is stats


@pytest.mark.parametrize("kind", ["trace", "stream"])
def test_replace_stats_shares_data_and_returns_frozen_stats(kind):
    st = Stream([nested(), nested().replace_stats(station="B")])
    obj = st if kind == "stream" else st[0]
    before = snapshot(st)
    start = st[0].stats.starttime + 10
    out = obj.replace_stats(
        network="XX", starttime=start, sampling_rate=4.0, sac={"c": [1]}, extra=5
    )
    assert snapshot(st) == before
    ins = st if kind == "stream" else [obj]
    outs = out if kind == "stream" else [out]
    assert type(out) is type(obj) and len(outs) == len(ins)
    for a, b in zip(outs, ins, strict=True):
        assert (
            type(a) is Trace and a.data is b.data and np.shares_memory(a.data, b.data)
        )
        assert not a.data.flags.writeable and frozen(a.stats)
        assert (a.stats.network, a.stats.station) == ("XX", b.stats.station)
        assert a.stats.starttime == start and a.stats.delta == 0.25
        assert a.stats.endtime == start + 9 * 0.25 and a.stats.npts == 10
        assert a.stats.extra == 5 and a.stats.processing == ["x"]
        assert type(a.stats.sac) is not AttribDict and a.stats.sac == {"c": [1]}
        with pytest.raises(TypeError, match="immutable"):
            a.stats.sac.c.append(2)


def test_replace_stats_checks_like_obspy():
    tr = nested()
    assert tr.replace_stats(component="N").stats.channel == "N"
    assert tr.replace_stats(delta=0.5).stats.sampling_rate == 2.0
    assert tr.replace_stats(delta=0.5, sampling_rate=2.0).stats.delta == 0.5
    assert tr.replace_stats(npts=10).stats.npts == 10
    with pytest.warns(UserWarning, match="must be of type"):
        assert tr.replace_stats(station=12).stats.station == "12"
    assert tr.replace_stats(npts="10").stats.npts == 10  # (cast, as in ObsPy)
    still = tr.replace_stats(delta=0, sampling_rate=0)  # ObsPy's zero rate
    assert still.stats.delta == still.stats.sampling_rate == 0
    with pytest.raises(ValueError, match="npts: 11 is not the length of the data"):
        tr.replace_stats(npts=11)
    with pytest.raises(ValueError, match="disagree"):
        tr.replace_stats(delta=0.5, sampling_rate=4.0)
    # A trace whose npts already disagrees with its data cannot keep it.
    odd = wf.from_obspy(obspy.Trace(np.arange(4.0), header={"npts": 8}))
    assert odd.stats.npts == 8
    with pytest.raises(ValueError, match="npts: 8 is not the length"):
        odd.replace_stats(npts=8)
    with pytest.raises(AttributeError, match="read only"):
        tr.replace_stats(endtime=tr.stats.endtime + 1)
    with pytest.raises(ValueError, match="Component must be set"):
        tr.replace_stats(component="NE")
    # A header-only trace keeps its length.
    head = Trace(header={"npts": 300, "sampling_rate": 10.0})
    out = head.replace_stats(station="H", npts=300)
    assert out.stats.npts == 300 and out.stats.endtime == head.stats.endtime


def test_replace_stats_keeps_subclasses_and_attributes():
    class MyTrace(Trace):
        pass

    tr = MyTrace(np.arange(4.0))
    tr.extra = {"a": [1]}
    out = tr.replace_stats(station="S")
    assert type(out) is MyTrace and out.extra == tr.extra and out.extra is not tr.extra


@pytest.mark.parametrize("clone", [pickle.loads, copy.deepcopy, copy.copy])
def test_pickles_and_copies_stay_frozen(clone):
    tr = nested().filter("lowpass", freq=0.2)
    for obj in (tr, Stream([tr])):
        out = clone(pickle.dumps(obj)) if clone is pickle.loads else clone(obj)
        new = out if isinstance(out, Trace) else out[0]
        assert new == tr and frozen(new.stats)
        with pytest.raises(TypeError, match="immutable"):
            new.stats.sac.b.append(3)
        with pytest.raises(TypeError, match="immutable"):
            new.stats.processing.append("y")
    assert frozen(tr.stats.copy()) and frozen(copy.deepcopy(tr.stats))


def test_old_pickles_of_plain_stats_load_frozen():
    plain = wf.to_obspy(nested())
    state = {"stats": plain.stats, "data": plain.data}
    tr = Trace.__new__(Trace)
    tr.__setstate__(state)
    assert frozen(tr.stats) and not tr.data.flags.writeable
    plain.stats.sac.a = 5  # the state's stats are not frozen in place
    assert tr.stats.sac.a == 1


def test_obspy_conversions_and_read():
    tr = nested()
    back = wf.to_obspy(Stream([tr]))[0]
    assert type(back.stats) is Stats and type(back.stats.sac) is AttribDict
    assert type(back.stats.processing) is list and type(back.stats.sac.b) is list
    back.stats.station = "B"
    back.stats.sac.b.append(3)
    back.stats.processing.append("y")
    assert tr.stats.sac.b == [1, 2] and tr.stats.processing == ["x"]
    # from_obspy, Trace() and Stream() freeze copies: the input stays mutable.
    for new in (wf.from_obspy(back), Trace(back.data, header=back.stats)):
        assert frozen(new.stats) and new.stats.sac.b == [1, 2, 3]
    held = Stream([back])
    assert frozen(held[0].stats)
    back.stats.sac.b.append(4)
    back.stats.processing.append("z")
    assert held[0].stats.sac.b == [1, 2, 3]
    assert all(frozen(tr.stats) for tr in seis.read())


def test_data_cannot_be_assigned_or_deleted():
    tr = nested()
    tr.extra = 1
    del tr.extra  # other attributes are not locked
    data = tr.data
    new = r"make a new trace, seis\.Trace\(data=x, header=tr\.stats\)"
    with pytest.raises(TypeError, match=r"setting tr\.data.*" + new):
        tr.data = np.arange(4.0)
    with pytest.raises(TypeError, match=r"setting tr\.data"):
        tr.data = tr.data  # the same array too
    with pytest.raises(TypeError, match=r"'del tr\.data'.*" + new):
        del tr.data
    assert tr.data is data and tr.stats.npts == 10


def test_new_data_makes_a_new_trace():
    """Trace(data=x, header=tr.stats): npts (and endtime) follow the new
    data, the rest of the header is kept, frozen, and tr is unchanged."""
    tr = nested()
    x = np.arange(4.0)
    new = Trace(data=x, header=tr.stats)
    assert new.stats.npts == 4 and tr.stats.npts == 10 and frozen(new.stats)
    assert new.stats.endtime == new.stats.starttime + 3
    assert new.stats.sac == tr.stats.sac and new.stats.station == tr.stats.station
    assert np.shares_memory(new.data, x) and x.flags.writeable
    assert not new.data.flags.writeable
    same = Trace(data=np.arange(10.0) + 1, header=tr.stats)  # same length
    assert same.stats == tr.stats
    # a dict header's npts gives way to the data's length too, empty data
    # included, but a header-only trace (no data) keeps it
    assert Trace(np.zeros(3), {"npts": 5}).stats.npts == 3
    assert Trace(header={"npts": 5}).stats.npts == 5
    empty = Trace(np.array([]), tr.stats)
    assert empty.stats.npts == 0 and empty.stats.endtime == tr.stats.starttime
    assert Trace(np.zeros(3), {"npts": None}).stats.npts == 3  # a stale npts
    # the sampling rate is kept, not recomputed from delta
    rate = Trace(np.ones(20), {"sampling_rate": 49.0})
    assert Trace(np.ones(3), rate.stats).stats.sampling_rate == 49.0
    # values deepcopy cannot copy are fine
    raw = Trace(np.ones(5), {"raw": memoryview(b"metadata")})
    assert bytes(Trace(np.ones(3), raw.stats).stats.raw) == b"metadata"


def test_obspy_code_still_sets_stats():
    # ObsPy's own code changes the stats in place, as on its own objects.
    tr = nested()
    ns = {"__name__": "obspy.fake", "tr": tr, "np": np}
    exec(
        "tr.stats.station = 'O'\n"
        "tr.stats.sac.a = 2\n"
        "tr.stats.processing.append('y')\n"
        "tr.stats.sac.b.append({'c': [1]})\n"
        "tr.stats.setdefault('new', 1)\n"
        "tr.stats.update({'calib': 2.0})\n"
        "tr.id = 'N.S.L.HHZ'\n"
        "tr.data = np.arange(3.0)\n"
        "tr._internal_add_processing_info('z')\n",
        ns,
    )
    s = tr.stats
    assert (s.station, s.sac.a, s.new, s.calib, s.npts) == ("S", 2, 1, 2.0, 3)
    assert s.processing == ["x", "y", "z"] and s.network == "N"
    assert frozen(s)
    with pytest.raises(TypeError, match="immutable"):  # frozen once ObsPy is done
        s.sac.b[2]["c"].append(2)
    ns = {"__name__": "obspy.fake", "tr": Trace(np.arange(3.0)), "Stats": Stats}
    exec(
        "tr.stats = Stats({'station': 'P'})\ntr._internal_add_processing_info('p')", ns
    )
    assert ns["tr"].stats.station == "P" and frozen(ns["tr"].stats)
    assert type(ns["tr"].stats.processing) is not list


def test_processing_list_is_capped_as_in_obspy():
    header = {"processing": [str(i) for i in range(98)]}
    ref = obspy.Trace(np.arange(10.0), header=copy.deepcopy(header))
    tr = Trace(np.arange(10.0), header=header)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr = tr.detrend("demean")
        ref.detrend("demean")
    counts = []
    for _ in range(2):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            tr = tr.detrend("demean")
            ref.detrend("demean")
        messages = [str(w.message) for w in got]
        assert messages[: len(messages) // 2] == messages[len(messages) // 2 :]
        assert tr.stats.processing == ref.stats.processing and frozen(tr.stats)
        counts.append(len(messages))
    assert counts == [2, 0] and len(tr.stats.processing) == 100


def test_conversions_keep_shared_values_shared():
    plain = obspy.Trace(np.arange(3.0))
    plain.stats.processing = ["a"]
    plain.stats.alias = plain.stats.processing
    plain.stats.sac = AttribDict({"inner": AttribDict({"b": [1]})})
    plain.stats.sac.root = plain.stats
    plain.stats.sac.same = plain.stats.sac.inner
    s = wf.from_obspy(plain).stats
    assert frozen(s) and s.alias is s.processing and s.alias is not plain.stats.alias
    assert s.sac.root is s and s.sac.same is s.sac.inner
    back = wf.to_obspy(Trace(np.arange(3.0), header=s)).stats
    assert type(back) is Stats and type(back.sac.inner) is AttribDict
    assert back.alias is back.processing and back.sac.same is back.sac.inner
    # A new header may hold another trace's frozen values: kept, as shared.
    tr = Trace(np.arange(3.0), header={"sac": {"inner": s.sac, "p": s.processing}})
    assert frozen(tr.stats) and tr.stats.sac.inner is s.sac
    assert tr.stats.sac.p is s.processing
    tr = Trace(np.arange(3.0), header={"both": [s.sac, s.processing]})
    assert tr.stats.both[0] is s.sac and tr.stats.both[1] is s.processing


def test_nested_containers_are_frozen_copies():
    # Dicts in lists, tuples of lists, nested stats: frozen copies, the
    # caller's own left editable; to_obspy gives plain ones back.
    entry = {"label": "original", "picks": [1]}
    plain = Stats({"station": "P"})
    header = {"events": [entry], "pair": ([1], {"a": 1}), "other": plain}
    for tr in (Trace(np.arange(3.0), header=header), nested().replace_stats(**header)):
        s = tr.stats
        assert frozen(s) and s.events == [entry] and s.pair == ([1], {"a": 1})
        for edit in (
            lambda s=s: s.events[0].__setitem__("label", "changed"),
            lambda s=s: s.events[0]["picks"].append(2),
            lambda s=s: s.pair[0].append(2),
            lambda s=s: s.pair[1].update(a=2),
            lambda s=s: s.events[0].__ior__({"b": 1}),
        ):
            with pytest.raises(TypeError, match="immutable"):
                edit()
        assert frozen(s.other) and s.other.station == "P"
        back = wf.to_obspy(tr).stats
        assert type(back.events[0]) is dict and type(back.pair[0]) is list
        assert type(back.other) is Stats
        back.events[0]["label"] = "changed"
        assert s.events[0]["label"] == "original"
    entry["label"] = "mine"  # the caller's own stay editable
    plain.station = "Q"
    assert tr.stats.events[0]["label"] == "original" and tr.stats.other.station == "P"


def test_self_references_copy_pickle_and_convert():
    cycle = []
    cycle.append(cycle)
    loop = {}
    loop["self"] = loop
    tr = Trace(np.arange(3.0), header={"cycle": cycle, "box": [loop]})
    for out in (
        tr.copy(),
        copy.deepcopy(tr),
        pickle.loads(pickle.dumps(tr)),
        tr.replace_stats(station="C"),
        tr.detrend(),
    ):
        c, b = out.stats.cycle, out.stats.box[0]
        assert c[0] is c and b["self"] is b and frozen(out.stats)
    back = wf.to_obspy(tr).stats
    assert type(back.cycle) is list and back.cycle[0] is back.cycle
    # A header that refers to itself refers to the new stats.
    header = Stats({"station": "R"})
    header.sac = AttribDict({"root": header})
    s = Trace(np.arange(3.0), header=header).stats
    assert frozen(s.sac.root) and s.sac.root is not header
    ns = {"__name__": "obspy.fake", "Stats": Stats, "header": header}
    exec("from seis.waveform._core import _frozen_copy\nout = _frozen_copy(header)", ns)
    assert ns["out"].sac.root is ns["out"]


def test_obspy_code_cannot_leave_editable_containers():
    from obspy.io.sac.sacpz import attach_paz

    tr = nested()
    paz = io.StringIO("ZEROS 1\n0 0\nPOLES 1\n-1 0\nCONSTANT 2\n")
    attach_paz(tr, paz)  # ObsPy's code sets tr.stats.paz in place
    assert tr.stats.paz.gain == 2.0 and tr.stats.paz.poles == [-1 + 0j]
    for s in (tr.stats, tr.copy().stats):
        assert frozen(s)
        with pytest.raises(TypeError, match="immutable"):
            s.paz.gain = 3
        with pytest.raises(TypeError, match="immutable"):
            s.paz.poles.append(0j)


def test_ordinary_access_to_the_data_is_read_only():
    """Views numpy makes of a trace's data (slices, views, transposes,
    np.asarray, buffers, a masked array's data and mask) are read-only,
    for data seis made (read, Rust kernels, merge) and a caller's array;
    the caller's own array stays writable."""
    x = np.arange(20.0)
    masked = np.ma.masked_array(np.arange(20.0), mask=np.arange(20) == 3)
    st = seis.read()
    traces = [
        st[0],
        st[0].filter("lowpass", freq=1.0),
        st[0].slice(st[0].stats.starttime + 1, st[0].stats.starttime + 2),
        (st[:1] + st[:1]).merge()[0],
        Trace(x),
        Trace(masked),
    ]
    for tr in traces:
        d = tr.data
        views = [d, d[1:5], d[::2], d.view(), d.T, d.reshape(-1), np.asarray(d)]
        views += [np.frombuffer(np.ma.getdata(d), dtype=d.dtype)]
        if isinstance(d, np.ma.MaskedArray):
            views += [d.data, d.mask, np.ma.getdata(d), np.ma.getmaskarray(d)]
        for v in views:
            assert not v.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                v[0] = 1
        assert memoryview(np.ma.getdata(d)).readonly
    assert x.flags.writeable and masked.flags.writeable
