"""The seis.waveform API: drop-in behaviour, inplace, fallbacks, legacy
mode, warnings, errors and zero copy."""

from __future__ import annotations

import copy
import pickle
import warnings

import numpy as np
import obspy
import pytest
from obspy import UTCDateTime
from waveform_helpers import T0, assert_same, real_stream, stream, trace

import seis
import seis.waveform._core as core
from seis.waveform import Stream, Trace, from_obspy, read, to_obspy

# (method, args, kwargs) run in Rust on Trace and Stream.
METHODS = [
    ("detrend", ("linear",), {}),
    ("detrend", ("polynomial",), {"order": 2}),
    ("taper", (0.1,), {}),
    ("filter", ("bandpass",), {"freqmin": 1.0, "freqmax": 5.0, "zerophase": True}),
    ("differentiate", (), {}),
    ("integrate", (), {}),
    ("normalize", (), {}),
    ("trim", (T0 + 0.5, T0 + 3.0), {}),
    ("trim", (T0 - 0.5, T0 + 3.0), {"pad": True, "fill_value": 0.0}),
]
STREAM_ONLY = [
    ("normalize", (), {"global_max": True}),
    ("merge", (), {}),
    ("merge", (), {"method": 1, "fill_value": "interpolate"}),
]


def snapshot(obj):
    """Everything about a Trace/Stream that must stay unchanged."""
    traces = obj if isinstance(obj, obspy.Stream) else [obj]
    return [
        (
            type(tr),
            np.ma.getdata(tr.data).tobytes(),
            tr.data.dtype,
            None
            if not np.ma.isMaskedArray(tr.data)
            else np.ma.getmaskarray(tr.data).tobytes(),
            pickle.dumps(tr.stats),
        )
        for tr in traces
    ]


def merge_stream():
    st = stream(3, 400)
    pieces = obspy.Stream()
    for tr in st:
        t = tr.stats.starttime
        d = tr.stats.delta
        pieces += tr.slice(t, t + 100 * d) + tr.slice(t + 90 * d, t + 250 * d)
        pieces += tr.slice(t + 260 * d, t + 300 * d)
    return Stream([tr.copy() for tr in pieces])


# --------------------------------------------------------------------------
# drop in
# --------------------------------------------------------------------------


def test_subclasses_and_exports():
    assert issubclass(Trace, obspy.Trace) and issubclass(Stream, obspy.Stream)
    assert seis.Trace is Trace and seis.Stream is Stream and seis.read is read
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        seis.nope  # noqa: B018
    tr = Trace(np.arange(5.0))
    assert isinstance(tr, obspy.Trace)
    assert isinstance(tr.copy(), Trace)
    assert isinstance(Stream([tr]) + Stream([tr]), Stream)


def test_read_keeps_the_arrays(monkeypatch):
    st0 = real_stream()
    datas = [tr.data for tr in st0]
    monkeypatch.setattr(obspy, "read", lambda *a, **k: st0)
    st = read("anything")
    assert type(st) is Stream
    assert all(type(tr) is Trace for tr in st)
    assert all(tr.data is d for tr, d in zip(st, datas, strict=True))


def test_read_example():
    st = read()
    assert type(st) is Stream and len(st) == 3 and type(st[0]) is Trace


def test_converters_share_data_and_copy_stats():
    st0 = real_stream()
    st = from_obspy(st0)
    assert type(st) is Stream and all(type(tr) is Trace for tr in st)
    assert all(a.data is b.data for a, b in zip(st, st0, strict=True))
    st[0].stats.station = "CHANGED"
    assert st0[0].stats.station != "CHANGED"
    back = to_obspy(st)
    assert type(back) is obspy.Stream and all(type(tr) is obspy.Trace for tr in back)
    assert all(a.data is b.data for a, b in zip(back, st0, strict=True))
    tr = from_obspy(st0[0])
    assert type(tr) is Trace and tr.data is st0[0].data
    assert type(to_obspy(tr)) is obspy.Trace
    with pytest.raises(TypeError, match="expected an obspy Trace"):
        from_obspy(np.ones(3))
    with pytest.raises(TypeError, match="expected a Trace"):
        to_obspy([1])


def test_plain_obspy_traces_in_a_stream_come_back_as_seis_traces():
    st = Stream([trace(50, 0), Trace(np.arange(5.0))])
    out = st.detrend()
    assert all(type(tr) is Trace for tr in out)


def test_subclass_of_trace_is_kept():
    class MyTrace(Trace):
        pass

    tr = MyTrace(np.arange(10.0))
    tr.extra = {"a": 1}
    out = tr.taper(0.1)
    assert type(out) is MyTrace and out.extra == {"a": 1} and out.extra is not tr.extra
    assert type(Stream([tr]).filter("lowpass", freq=0.2)[0]) is MyTrace


# --------------------------------------------------------------------------
# inplace
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "args", "kwargs"), METHODS)
@pytest.mark.parametrize("container", ["trace", "stream"])
def test_input_unchanged_by_default(name, args, kwargs, container):
    st = from_obspy(stream(3, 400))
    for tr in st:
        tr.stats.processing = ["earlier"]
    obj = st if container == "stream" else st[0]
    before = snapshot(obj)
    out = getattr(obj, name)(*args, **kwargs)
    assert snapshot(obj) == before
    assert out is not obj
    outs = out if container == "stream" else [out]
    ins = obj if container == "stream" else [obj]
    for a, b in zip(outs, ins, strict=True):
        assert a is not b and a.stats is not b.stats
        assert not np.shares_memory(a.data, b.data)
        assert a.stats.processing[0] == "earlier" and len(a.stats.processing) == 2


@pytest.mark.parametrize(("name", "args", "kwargs"), STREAM_ONLY)
def test_stream_input_unchanged_by_default(name, args, kwargs):
    st = merge_stream() if name == "merge" else from_obspy(stream(3, 400))
    before = snapshot(st)
    out = getattr(st, name)(*args, **kwargs)
    assert snapshot(st) == before and out is not st
    for a in out:
        assert all(a is not b and not np.shares_memory(a.data, b.data) for b in st)


@pytest.mark.parametrize(("name", "args", "kwargs"), METHODS)
def test_inplace_float64_is_zero_copy(name, args, kwargs):
    st = from_obspy(stream(3, 400))
    traces = list(st)
    addresses = [tr.data.__array_interface__["data"][0] for tr in st]
    ref = getattr(st.copy(), name)(*args, **kwargs)
    out = getattr(st, name)(*args, inplace=True, **kwargs)
    assert out is st
    assert all(a is b for a, b in zip(st, traces, strict=True))
    assert_same(out, ref)
    if name != "trim":
        assert [tr.data.__array_interface__["data"][0] for tr in st] == addresses
    tr = from_obspy(trace(300, 1))
    address = tr.data.__array_interface__["data"][0]
    assert getattr(tr, name)(*args, inplace=True, **kwargs) is tr
    if name != "trim":
        assert tr.data.__array_interface__["data"][0] == address


def test_inplace_trim_without_padding_is_a_view():
    tr = from_obspy(trace(300, 1))
    data = tr.data
    tr.trim(T0 + 0.5, T0 + 1.0, inplace=True)
    assert np.shares_memory(tr.data, data) and tr.data.base is not None


@pytest.mark.parametrize(("name", "args", "kwargs"), STREAM_ONLY)
def test_stream_inplace(name, args, kwargs):
    st = merge_stream() if name == "merge" else from_obspy(stream(3, 400))
    ref = getattr(st.copy(), name)(*args, **kwargs)
    out = getattr(st, name)(*args, inplace=True, **kwargs)
    assert out is st
    assert_same(out, ref)


def test_inplace_merge_keeps_unmerged_traces():
    a = trace(100, 0, station="A")
    b = trace(100, 1, station="B")
    st = Stream([a, b])
    st.merge(inplace=True)
    assert st[0] is a and st[1] is b
    # An overlapping trace with other data stays separate (method -1) but
    # moves onto the first trace's sampling grid, as in ObsPy.
    c = trace(10, 3, station="A", starttime=T0 + 0.05 + 0.00003)
    st = Stream([trace(10, 2, station="A"), c])
    ref = to_obspy(st).copy().merge(method=-1)
    st.merge(method=-1, inplace=True)
    assert st[1] is c and c.stats.starttime == T0 + 0.05
    assert_same(st, ref)


def test_inplace_with_other_dtypes_assigns_new_arrays():
    for dtype in ("float32", "int32"):
        ref = trace(100, 0, dtype).taper(0.1)
        tr = from_obspy(trace(100, 0, dtype))
        data = tr.data
        out = tr.taper(0.1, inplace=True)
        assert out is tr and tr.data is not data
        assert_same(tr, ref)


def test_inplace_on_read_only_data():
    tr = from_obspy(trace(100, 0))
    tr.data.flags.writeable = False
    data = tr.data
    ref = tr.detrend()
    out = tr.detrend(inplace=True)
    assert out is tr and tr.data is not data
    assert_same(out, ref)


def test_inplace_traces_sharing_data():
    tr = trace(100, 0)
    st = Stream([tr, Trace(tr.data, header={"station": "B"})])
    with pytest.raises(ValueError, match="shares memory"):
        st.detrend(inplace=True)
    out = st.detrend()
    assert len(out) == 2


def test_obspy_internals_still_work_in_place():
    # ObsPy's resample and decimate call self.filter expecting it to work
    # in place; calls from ObsPy's own code get inplace=True.
    tr = trace(1000, 3)
    for name, args, kwargs in [
        ("resample", (40.0,), {"no_filter": False}),
        ("decimate", (2,), {}),
    ]:
        ours = getattr(from_obspy(tr), name)(*args, **kwargs)
        ref = getattr(tr.copy(), name)(*args, **kwargs)
        assert_same(ours, ref)
    st = from_obspy(stream(2, 400))
    ref = stream(2, 400)
    t = ref[0].stats.starttime
    assert_same(st.cutout(t + 1, t + 2), ref.cutout(t + 1, t + 2))
    assert_same(
        st.copy().trim(t + 1, t + 2, inplace=True), ref.copy().trim(t + 1, t + 2)
    )


# --------------------------------------------------------------------------
# zero copy
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "args", "kwargs"), METHODS[:7])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "int32", "int16"])
def test_kernels_read_inputs_without_copies(name, args, kwargs, dtype, monkeypatch):
    seen: list[int] = []
    monkeypatch.setattr(core, "_debug_addresses", seen)
    st = from_obspy(stream(3, 400, dtype))
    out = getattr(st, name)(*args, **kwargs)
    assert seen == [tr.data.__array_interface__["data"][0] for tr in st]
    for tr in out:
        base = np.ma.getdata(tr.data)
        assert base.flags.owndata is False and base.base is not None


@pytest.mark.parametrize("threads", [1, 3])
def test_inplace_padded_trim_lets_old_data_go_batch_by_batch(monkeypatch, threads):
    """An in-place trim makes each batch's new data after the old data of
    the batches before it is released (as ObsPy's trace-by-trace trim), so
    the stream never holds twice its data; the result is that of one call.
    Batches hold at least one trace per thread of the pool."""
    import weakref

    st = from_obspy(stream(10, 400))
    want = st.copy().trim(T0 - 1, T0 + 5, pad=True, fill_value=0.0)
    old = [weakref.ref(tr.data) for tr in st]
    monkeypatch.setattr(core._rs, "threads", lambda: threads)
    monkeypatch.setattr(core, "_BATCH_BYTES", 2 * 400 * 8)  # two traces a thread
    alive, assemble = [], core._rs.assemble_arrays

    def spy(words, *args, **kwargs):
        alive.append((len(words), [r() is not None for r in old]))
        return assemble(words, *args, **kwargs)

    monkeypatch.setattr(core._rs, "assemble_arrays", spy)
    out = st.trim(T0 - 1, T0 + 5, pad=True, fill_value=0.0, inplace=True)
    assert out is st
    assert_same(out, want)
    size = 2 * threads
    sizes = [size] * (10 // size) + ([10 % size] if 10 % size else [])
    assert [n for n, _ in alive] == sizes
    for k, (_, flags) in enumerate(alive):
        done = sum(sizes[:k])
        assert flags == [False] * done + [True] * (10 - done)
    # Not in place: one batch, the input untouched.
    alive.clear()
    st.trim(T0 - 1, T0 + 2, pad=True, fill_value=0.0)
    assert [n for n, _ in alive] == [10]


def _unaligned(values: np.ndarray) -> np.ndarray:
    """``values`` (float64) in an array that is not 8-byte aligned."""
    buffer = bytearray(values.nbytes + 1)
    out = np.ndarray(len(values), dtype=np.float64, buffer=buffer, offset=1)
    out[:] = values
    assert out.flags.c_contiguous and not out.flags.aligned
    return out


def test_inplace_trim_is_in_batches_only_where_no_error_can_come_later(
    monkeypatch,
):
    """Batches are used only where no error can come after the first one,
    so an error leaves an in-place trim undone, as in one call: a gap
    sample that does not suit a later trace's dtype raises first; a stream
    with a trace assembled with numpy, with unaligned data or with a trace
    in it twice is one batch (as before batching)."""
    monkeypatch.setattr(core._rs, "threads", lambda: 1)
    monkeypatch.setattr(core, "_BATCH_BYTES", 400 * 8)  # one trace a batch
    calls, assemble = [], core._rs.assemble_arrays

    def spy(words, *args, **kwargs):
        calls.append(len(words))
        return assemble(words, *args, **kwargs)

    monkeypatch.setattr(core._rs, "assemble_arrays", spy)
    st = from_obspy(stream(6, 400)) + from_obspy(stream(2, 400))
    for tr in st[6:]:
        tr.data = tr.data.astype(np.int16)
    assert core._batch_sizes(st.traces, True) == [1] * 6 + [2]
    before = st.copy()
    with pytest.raises(TypeError, match="cast"):
        st.trim(T0 - 1, T0 + 5, pad=True, fill_value=1.5, inplace=True)
    assert_same(st, before) and calls == []
    # numpy assembly (non-native data, padded): one batch.
    for tr in st[6:]:
        tr.data = tr.data.astype(">i2")
    before = st.copy()
    with pytest.raises(TypeError, match="cast"):
        st.trim(T0 - 1, T0 + 5, pad=True, fill_value=1.5, inplace=True)
    assert_same(st, before) and calls == []
    want = st.copy().trim(T0 - 1, T0 + 5, pad=True, fill_value=2)
    st.trim(T0 - 1, T0 + 5, pad=True, fill_value=2, inplace=True)
    assert_same(st, want) and calls == [6]
    # Unaligned data, which the Rust assembly refuses: one batch, which
    # raises before any trace is trimmed.
    st = from_obspy(stream(3, 400))
    st[2].data = _unaligned(st[2].data)
    before, calls[:] = st.copy(), []
    with pytest.raises(ValueError, match="contiguous"):
        st.trim(T0 - 1, T0 + 5, pad=True, fill_value=0.0, inplace=True)
    assert_same(st, before) and calls == [3]


def test_inplace_trim_of_a_trace_in_the_stream_twice(monkeypatch):
    """A trace that is in the stream twice is trimmed from its own data
    both times, whatever the pool's threads (one batch, as before)."""
    monkeypatch.setattr(core, "_BATCH_BYTES", 400 * 8)
    tr = from_obspy(trace(400, 1))
    want = tr.copy().trim(T0 - 1, T0 + 5, pad=True, fill_value=-1.0)
    for threads in (1, 2):
        monkeypatch.setattr(core._rs, "threads", lambda t=threads: t)
        st = Stream([tr.copy()])
        st.traces.append(st[0])
        st.trim(T0 - 1, T0 + 5, pad=True, fill_value=-1.0, inplace=True)
        assert st[0] is st[1]
        assert_same(st[0], want, check_processing=False)  # (trimmed twice)


def test_small_inplace_trims_do_not_start_the_pool(monkeypatch):
    def no_pool():
        raise AssertionError("the pool was asked")

    monkeypatch.setattr(core._rs, "threads", no_pool)
    st = from_obspy(stream(3, 400))
    want = st.copy().trim(T0 - 1, T0 + 5, pad=True, fill_value=0.0)
    st.trim(T0 - 1, T0 + 5, pad=True, fill_value=0.0, inplace=True)
    assert_same(st, want)


def test_merge_and_padded_trim_outputs_are_moved_from_rust():
    out = merge_stream().merge()
    tr = from_obspy(trace(300, 1)).trim(T0 - 1, T0 + 5, pad=True)
    for data in [np.ma.getdata(t.data) for t in out] + [np.ma.getdata(tr.data)]:
        while isinstance(data.base, np.ndarray):
            data = data.base
        assert data.flags.owndata is False and data.base is not None


# --------------------------------------------------------------------------
# fallbacks to ObsPy and legacy mode
# --------------------------------------------------------------------------

FALLBACKS = [
    ("detrend", ("spline",), {"order": 2, "dspline": 100}),
    ("detrend", ("polynomial",), {"order": 2.5}),
    ("detrend", ("linear",), {"bp": [1.5]}),
    ("filter", ("lowpass_cheby_2",), {"freq": 2.0}),
    (
        "filter",
        ("bandpass",),
        {"freqmin": 1.0, "freqmax": 5.0, "ftype": "cheby1", "rp": 1},
    ),
    ("filter", ("lowpass",), {"freq": 2.0, "corners": 2.5}),
    ("filter", ("lowpass",), {"freq": "2"}),
    ("filter", ("lowpass",), {"freq": 2.0, "bogus": 1}),
    ("filter", ("lowpass_fir",), {"freq": 2.0}),
    ("filter", ("lowpass",), {"freq": 2.0, "ftype": "bessel"}),
    ("taper", (0.1,), {"type": "chebwin", "at": 50}),
    ("taper", (0.1,), {"type": "kaiser", "beta": "6"}),
    ("taper", (0.1,), {"type": "kaiser"}),
    ("taper", (0.1,), {"type": "cosine", "bogus": 1}),
    ("taper", ("0.1",), {}),
    ("taper", (0.1,), {"side": 1}),
    ("integrate", ("spline",), {}),
    ("normalize", ("2",), {}),
]


@pytest.mark.parametrize(("name", "args", "kwargs"), FALLBACKS)
def test_fallbacks_match_obspy_and_leave_input(name, args, kwargs):
    tr = trace(400, 4)
    ours = from_obspy(tr)
    before = snapshot(ours)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ref = getattr(tr.copy(), name)(*args, **kwargs)
        except Exception as exc:  # ObsPy itself rejects some of these
            with pytest.raises(type(exc)):
                getattr(ours, name)(*args, **kwargs)
            return
        out = getattr(ours, name)(*args, **kwargs)
        assert snapshot(ours) == before
        assert_same(out, ref)
        st = from_obspy(obspy.Stream([tr]))
        assert_same(getattr(st, name)(*args, **kwargs), obspy.Stream([ref]))
        assert snapshot(st) == before
        assert getattr(ours, name)(*args, inplace=True, **kwargs) is ours
        assert_same(ours, ref)


def test_differentiate_other_methods_raise_like_obspy():
    match = "not supported"
    with pytest.raises(ValueError, match=match):
        trace(10, 0).copy().differentiate("spline")
    with pytest.raises(ValueError, match=match):
        from_obspy(trace(10, 0)).differentiate("spline")
    with pytest.raises(ValueError, match=match):
        Stream([trace(10, 0)]).differentiate("spline")


@pytest.mark.parametrize("dtype", ["complex128", "uint8", "bool", "float16", ">f4"])
def test_other_dtypes(dtype):
    data = (np.arange(30) % 7).astype(dtype)
    tr = obspy.Trace(data, header={"sampling_rate": 10.0})
    for name, args, kwargs in METHODS[:7]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ref = getattr(tr.copy(), name)(*args, **kwargs)
            except Exception as exc:
                with pytest.raises(type(exc)):
                    getattr(from_obspy(tr), name)(*args, **kwargs)
                continue
            out = getattr(from_obspy(tr), name)(*args, **kwargs)
        assert_same(out, ref)


LEGACY = [
    *METHODS,
    ("trim", (T0 + 0.5, T0 + 3.0), {"pad": True}),
]


@pytest.mark.parametrize(("name", "args", "kwargs"), LEGACY)
def test_legacy_obspy_runs_obspy(name, args, kwargs, monkeypatch):
    calls = []
    original = getattr(obspy.Trace, name)

    def spy(self, *a, **k):
        calls.append(name)
        return original(self, *a, **k)

    tr = trace(300, 5)
    ref = getattr(tr.copy(), name)(*args, **kwargs)
    monkeypatch.setattr(obspy.Trace, name, spy)
    ours = from_obspy(tr)
    before = snapshot(ours)
    out = getattr(ours, name)(*args, legacy_obspy=True, **kwargs)
    assert calls and snapshot(ours) == before
    assert_same(out, ref)
    st = from_obspy(obspy.Stream([tr]))
    assert_same(
        getattr(st, name)(*args, legacy_obspy=True, **kwargs), obspy.Stream([ref])
    )
    assert getattr(st, name)(*args, legacy_obspy=True, inplace=True, **kwargs) is st


@pytest.mark.parametrize(("name", "args", "kwargs"), STREAM_ONLY)
def test_stream_legacy(name, args, kwargs):
    st = merge_stream() if name == "merge" else from_obspy(stream(3, 400))
    ref = getattr(to_obspy(st).copy(), name)(*args, **kwargs)
    out = getattr(st, name)(*args, legacy_obspy=True, **kwargs)
    key = lambda t: (t.id, t.stats.starttime.ns)  # noqa: E731
    assert_same(obspy.Stream(sorted(out, key=key)), obspy.Stream(sorted(ref, key=key)))


def test_merge_fallbacks():
    st = merge_stream()
    for kwargs in [{"method": "x"}, {"fill_value": [1, 2]}, {"fill_value": object()}]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ref = to_obspy(st).copy().merge(**kwargs)
            except Exception as exc:
                with pytest.raises(type(exc)):
                    st.merge(**kwargs)
                continue
            out = st.merge(**kwargs)
        key = lambda t: (t.id, t.stats.starttime.ns)  # noqa: E731
        assert_same(
            obspy.Stream(sorted(out, key=key)), obspy.Stream(sorted(ref, key=key))
        )
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        st.merge(bogus=1)
    assert len(Stream().merge()) == 0
    assert len(Stream([Trace(np.ones(0))]).merge()) == 0


# --------------------------------------------------------------------------
# warnings and errors
# --------------------------------------------------------------------------


def record(func):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        func()
    return sorted({str(x.message) for x in w})


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [
        ("taper", (0.6,), {}),
        ("taper", (None,), {"max_length": 100.0}),
        ("normalize", (-3.0,), {}),
        ("normalize", (0,), {}),
        ("filter", ("bandpass",), {"freqmin": 1.0, "freqmax": 60.0}),
    ],
)
def test_warnings_match_obspy(name, args, kwargs):
    tr = trace(100, 6)
    ours = record(lambda: getattr(from_obspy(tr), name)(*args, **kwargs))
    ref = record(lambda: getattr(tr.copy(), name)(*args, **kwargs))
    assert ours == ref and ours
    st = stream(3, 100)
    ours = record(lambda: getattr(from_obspy(st), name)(*args, **kwargs))
    ref = record(lambda: getattr(st.copy(), name)(*args, **kwargs))
    assert ours == ref


def test_normalize_zero_traces_warn_like_obspy():
    for st in (
        obspy.Stream([obspy.Trace(np.zeros(5)), trace(5, 1)]),
        obspy.Stream([obspy.Trace(np.zeros(5))]),
    ):
        for kwargs in ({}, {"global_max": True}):
            ours = record(
                lambda st=st, kwargs=kwargs: from_obspy(st).normalize(**kwargs)
            )
            ref = record(lambda st=st, kwargs=kwargs: st.copy().normalize(**kwargs))
            assert ours == ref


def test_normalize_empty_trace_raises_like_obspy():
    for obj in (obspy.Trace(np.ones(0)), obspy.Stream([obspy.Trace(np.ones(0))])):
        with pytest.raises(ValueError, match="zero-size array"):
            obj.copy().normalize()
        with pytest.raises(ValueError, match="zero-size array"):
            from_obspy(obj).normalize()
    with pytest.raises(ValueError, match="zero-size array"):
        Stream([Trace(np.ones(0))]).normalize(global_max=True)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [
        ("detrend", (), {}),
        ("filter", ("lowpass",), {"freq": 1.0}),
    ],
)
def test_masked_data_raises_like_obspy(name, args, kwargs):
    tr = trace(50, 7)
    tr.data = np.ma.masked_array(tr.data, mask=np.arange(50) == 3)
    with pytest.raises(NotImplementedError, match="masked values"):
        getattr(tr.copy(), name)(*args, **kwargs)
    with pytest.raises(NotImplementedError, match="masked values"):
        getattr(from_obspy(tr), name)(*args, **kwargs)
    with pytest.raises(NotImplementedError, match="masked values"):
        getattr(from_obspy(obspy.Stream([tr])), name)(*args, **kwargs)


def test_masked_data_differentiate_and_integrate_run_obspy():
    tr = trace(50, 7)
    tr.data = np.ma.masked_array(tr.data, mask=np.arange(50) == 3)
    for name in ("differentiate", "integrate"):
        assert_same(getattr(from_obspy(tr), name)(), getattr(tr.copy(), name)())


def test_masked_array_without_masked_samples():
    tr = trace(50, 8)
    tr.data = np.ma.masked_array(tr.data)
    # The reference tests' tolerances: numpy's libm and SIMD differ by
    # platform, so the polynomial fit, the window and the filter design
    # can differ from ours in the last bits off Linux.
    rtol = {"linear": 1e-12, "polynomial": 1e-9, "taper": 1e-15, "filter": 1e-11}
    for name, args, kwargs in METHODS[:7]:
        out = getattr(from_obspy(tr), name)(*args, **kwargs)
        ref = getattr(tr.copy(), name)(*args, **kwargs)
        assert_same(out, ref, rtol.get(args[0] if name == "detrend" else name, 0.0))


def test_empty_traces():
    # ObsPy skips empty traces in detrend, taper, differentiate and
    # integrate (returning None); seis returns the (empty) trace.
    tr = obspy.Trace(np.ones(0))
    for name, args, kwargs in METHODS[:6]:
        if name == "filter":
            continue
        out = getattr(from_obspy(tr), name)(*args, **kwargs)
        assert out.stats.npts == 0
        assert out.stats.get("processing") == getattr(tr.copy(), name)(*args, **kwargs)
        st = from_obspy(obspy.Stream([tr, trace(30, 1)]))
        assert_same(
            getattr(st, name)(*args, **kwargs),
            getattr(st.copy(), name)(*args, inplace=True, **kwargs),
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"freq": np.nan}, "finite"),
        ({"freq": np.inf}, "finite"),
        ({"freq": 1.0, "corners": 5000}, "corners"),
    ],
)
def test_filter_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        from_obspy(trace(20, 0)).filter("lowpass", **kwargs)


def test_stream_error_names_the_trace():
    st = Stream([trace(20, 0), trace(20, 1, sr=2.0)])
    with pytest.raises(ValueError, match="trace 1"):
        st.filter("lowpass", freq=5.0)
    # Atomic: nothing was modified, even in place.
    before = snapshot(st)
    with pytest.raises(ValueError, match="trace 1"):
        st.filter("lowpass", freq=5.0, inplace=True)
    assert snapshot(st) == before


def test_merge_errors():
    st = merge_stream()
    with pytest.raises(ValueError, match="merge method"):
        st.merge(method=2)
    with pytest.raises(ValueError, match="interpolation_samples"):
        st.merge(method=1, interpolation_samples=-2)


def test_trim_errors_and_types():
    tr = from_obspy(trace(100, 0))
    with pytest.raises(ValueError, match="startime is larger"):
        tr.trim(T0 + 1, T0)
    with pytest.raises(TypeError):
        tr.trim(starttime=object())
    out = tr.trim(UTCDateTime(T0) + 0.1, 0.5)
    ref = trace(100, 0).trim(UTCDateTime(T0) + 0.1, 0.5)
    assert_same(out, ref)
    st = from_obspy(stream(2, 50))
    assert (
        len(st.slice(T0 + 100)) == 0
        and len(st.slice(T0 + 100, keep_empty_traces=True)) == 2
    )
    assert len(Stream().slice(T0)) == 0
    with pytest.raises(TypeError, match=r"Stream\.slice"):
        st.slice(1.0, 2.0)
    assert len(st.trim(T0 + 0.1, inplace=True, nearest_sample=False)) == 2


def test_copy_and_pickle_roundtrip():
    tr = from_obspy(trace(20, 0)).detrend()
    assert type(copy.deepcopy(tr)) is Trace
    back = pickle.loads(pickle.dumps(Stream([tr])))
    assert type(back) is Stream and type(back[0]) is Trace


def test_seis_pick_takes_an_seis_stream():
    import pandas as pd

    import seis.pick

    rng = np.random.default_rng(9)
    data = rng.standard_normal(4000)
    data[2000:2400] *= 30.0
    tr = obspy.Trace(
        data, header={"sampling_rate": 100.0, "starttime": T0, "channel": "HHZ"}
    )
    ours = from_obspy(obspy.Stream([tr])).detrend("demean").filter("highpass", freq=1.0)
    ref = obspy.Stream([tr.copy()]).detrend("demean").filter("highpass", freq=1.0)
    df = seis.pick.trigger(ours, "recursive")
    assert len(df) >= 1
    first = (df["time"].min() - pd.Timestamp(T0.datetime)).total_seconds()
    assert 20.0 <= first <= 20.5
    pd.testing.assert_frame_equal(
        df.drop(columns=["resource_id", "creation_time"], errors="ignore"),
        seis.pick.trigger(ref, "recursive").drop(
            columns=["resource_id", "creation_time"], errors="ignore"
        ),
        rtol=1e-9,
    )


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [("differentiate", (), {}), ("detrend", ("linear",), {"bp": [3]})],
)
def test_failing_batch_changes_nothing_in_place(name, args, kwargs):
    a = Trace(np.array([1.0, 4.0, 9.0, 16.0]))
    b = Trace(np.array([2.0]))
    st = Stream([a, b])
    before = snapshot(st)
    with pytest.raises(ValueError, match="trace 1"):
        getattr(st, name)(*args, inplace=True, **kwargs)
    assert snapshot(st) == before


def test_fallback_restores_classes_when_a_trace_cannot_be_swapped():
    class Slotted(Trace):
        __slots__ = ("extra",)

    first = Trace(np.arange(10.0))
    st = Stream([first, Slotted(np.arange(10.0))])
    with pytest.raises(TypeError):
        st.detrend("spline", order=2, dspline=5, inplace=True)
    assert type(first) is Trace


def test_copied_stats_equal_a_deep_copy():
    from obspy.core.util import AttribDict

    tr = obspy.read()[0]
    tr.stats.processing = ["a"]
    tr.stats.mseed = AttribDict({"encoding": "STEIM2", "blocks": [1, 2]})
    tr.stats.picks = [UTCDateTime(0)]
    tr.stats.pick = UTCDateTime(1.5, precision=3)
    new = core._copy_stats(tr.stats)
    assert new == copy.deepcopy(tr.stats)
    assert type(new) is type(tr.stats)
    assert new.pick.precision == 3
    for key in ("processing", "mseed", "picks", "pick", "starttime", "response"):
        assert new[key] is not tr.stats[key]
    new.processing.append("b")
    new.mseed.blocks.append(3)
    assert tr.stats.processing == ["a"]
    assert tr.stats.mseed.blocks == [1, 2]
    # Shared values stay shared, as deepcopy keeps them.
    tr.stats.alias = tr.stats.processing
    tr.stats.same_time = tr.stats.pick
    tr.stats.mseed.root = tr.stats
    new = core._copy_stats(tr.stats)
    assert new.alias is new.processing
    assert new.same_time is new.pick
    assert new.mseed.root is new
