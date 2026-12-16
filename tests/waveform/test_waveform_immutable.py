"""Every public method of seis's Trace and Stream, found by introspection,
leaves its input unchanged (data bytes, masks, stats, the list of traces)
and returns read-only data: seis objects are immutable."""

from __future__ import annotations

import inspect
import pickle
import types
import warnings

import matplotlib
import numpy as np
import obspy
import pytest

import seis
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
    st = seis.read()
    for tr in st:
        del tr.stats.response
    return st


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
    for out in (tr.split(), Stream([tr]).split()):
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
        out[0].stats.station = "CHANGED"
        out[0].data = np.zeros(3)
        assert not any(tr.stats.station == "CHANGED" for tr in st)
        assert all(tr.stats.npts == 3000 for tr in st)


def test_new_streams_have_their_own_attributes():
    st = example()
    st.extra = {"a": [1]}
    for out in (st.copy(), st.detrend(), st.reverse()):
        assert out.extra == st.extra and out.extra is not st.extra
