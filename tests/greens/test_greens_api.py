"""Sources, options, warnings and errors of the seis.greens API."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pytest
from greens_helpers import MEDIUM, small_store, stations
from obspy.core.event import (
    Event,
    FocalMechanism,
    Magnitude,
    MomentTensor,
    NodalPlane,
    NodalPlanes,
    Origin,
    SourceTimeFunction,
    Tensor,
)

from seis import greens, source
from seis.core._mechanism import tensor_from_planes
from seis.greens._source import event_origin, event_source

T = obspy.UTCDateTime(2020, 1, 1)


def _rows(store=None, **kw):
    args = {
        "source_depth": 3000.0,
        "receiver_depth": 0.0,
        "distance": 2000.0,
        "azimuth": 0.0,
        "moment_tensor": [1e15, 0.0, -1e15, 0.0, 0.0, 0.0],
        "interpolation": "nearest",
    }
    args.update(kw)
    return greens.seismograms_arrays(small_store() if store is None else store, **args)


# --------------------------------------------------------------- sources


def test_source_checks():
    s = greens.source(1.0, 2.0, 3000.0, "2020-01-01", force=[1.0, 2.0, 3.0])
    assert s.time == T
    assert not s.force.flags.writeable
    assert s.stf_duration() == 0.0
    bad = [
        ({"latitude": 91.0}, "latitude"),
        ({"longitude": "x"}, "number"),
        ({"depth": np.inf}, "finite"),
        ({"moment_tensor": None, "force": None}, "moment_tensor, a force"),
        ({"moment_tensor": [1.0] * 5}, "shape"),
        ({"moment_tensor": [np.nan] * 6}, "finite"),
        ({"force": np.zeros((0, 3))}, "shape"),
        ({"source_time_function": "gauss"}, "one of"),
        ({"source_time_function": "step", "duration": 1.0}, "no duration"),
        ({"source_time_function": "triangle"}, "positive duration"),
        ({"source_time_function": "boxcar", "duration": -1.0}, "positive duration"),
        ({"source_time_function": [1.0, 1.0]}, "sampling_rate"),
        (
            {"source_time_function": [1.0], "sampling_rate": 1.0, "duration": 1.0},
            "no duration",
        ),
        ({"source_time_function": [1.0, 1.0], "sampling_rate": 1.0}, "unit area"),
        ({"source_time_function": [[1.0]], "sampling_rate": 1.0}, "shape"),
        ({"sampling_rate": 0.0}, "positive"),
        ({"force": np.ones((4, 3))}, "force history needs"),
    ]
    for change, message in bad:
        args = {
            "latitude": 0.0,
            "longitude": 0.0,
            "depth": 0.0,
            "time": T,
            "moment_tensor": [1.0] * 6,
            **change,
        }
        with pytest.raises(ValueError, match=message):
            greens.source(**args)
    rate = greens.source(
        0,
        0,
        0,
        T,
        moment_tensor=[1.0] * 6,
        source_time_function=[0.5, 0.5],
        sampling_rate=1.0,
    )
    assert rate.stf_duration() == 2.0


def _event(**kw):
    origin = Origin(latitude=0.0, longitude=0.0, depth=3000.0, time=T)
    ev = Event(origins=[origin])
    ev.preferred_origin_id = origin.resource_id
    for k, v in kw.items():
        setattr(ev, k, v)
    return ev


def test_an_event_without_a_preferred_origin_takes_its_last():
    """As everywhere in seis (`seis.core.select`): the preferred origin,
    else the last one, not the first."""
    first = Origin(latitude=0.0, longitude=0.0, depth=3000.0, time=T)
    last = Origin(latitude=0.1, longitude=0.2, depth=5000.0, time=T + 1)
    planes = NodalPlanes(nodal_plane_1=NodalPlane(strike=30.0, dip=60.0, rake=90.0))
    fm = FocalMechanism(
        nodal_planes=planes, moment_tensor=MomentTensor(scalar_moment=1e16)
    )
    ev = Event(origins=[first, last], focal_mechanisms=[fm])
    s = event_source(ev)
    assert (s.latitude, s.longitude, s.depth) == (0.1, 0.2, 5000.0)
    assert event_origin(ev) is last
    ev.preferred_origin_id = first.resource_id
    assert event_origin(ev) is first
    # the reference origin needs a time: the first origin's does not stand in
    ev = Event(origins=[first, Origin(latitude=0.1, longitude=0.2, depth=5000.0)])
    with pytest.raises(ValueError, match="no origin with a time"):
        event_source(ev)


def test_a_centroid_time_is_the_middle_of_the_source_time_function():
    """`seis.source.isola` writes a centroid origin, whose time is the middle
    of its triangle or boxcar: the function starts half its duration earlier.
    A step, or a hypocentre, starts at the origin time."""
    tensor = Tensor(m_rr=1e15, m_tt=-1e15, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=0.0)

    def start(origin_type, stf):
        origin = Origin(
            latitude=0.0, longitude=0.0, depth=3000.0, time=T, origin_type=origin_type
        )
        mt = MomentTensor(tensor=tensor, source_time_function=stf)
        ev = Event(
            origins=[origin], focal_mechanisms=[FocalMechanism(moment_tensor=mt)]
        )
        return event_source(ev).time - T

    triangle = SourceTimeFunction(type="triangle", duration=1.5)
    box = SourceTimeFunction(type="box car", duration=2.0)
    assert start("centroid", triangle) == -0.75
    assert start("centroid", box) == -1.0
    assert start("centroid", None) == 0.0
    assert start("hypocenter", triangle) == 0.0
    assert start(None, box) == 0.0


def test_event_sources():
    mt = [1e15, -2e15, 1e15, 3e14, -1e14, 2e14]
    tensor = Tensor(
        m_rr=mt[0], m_tt=mt[1], m_pp=mt[2], m_rt=mt[3], m_rp=mt[4], m_tp=mt[5]
    )
    stf = SourceTimeFunction(type="triangle", duration=2.0)
    ev = _event(
        focal_mechanisms=[
            FocalMechanism(
                moment_tensor=MomentTensor(tensor=tensor, source_time_function=stf)
            )
        ]
    )
    s = event_source(ev)
    np.testing.assert_array_equal(s.moment_tensor, mt)
    assert (s.source_time_function, s.duration) == ("triangle", 2.0)
    box = SourceTimeFunction(type="box car", duration=1.0)
    ev = _event(
        focal_mechanisms=[
            FocalMechanism(
                moment_tensor=MomentTensor(tensor=tensor, source_time_function=box)
            )
        ]
    )
    assert event_source(ev).source_time_function == "boxcar"
    planes = NodalPlanes(nodal_plane_1=NodalPlane(strike=30.0, dip=60.0, rake=90.0))
    ml, mw = (
        Magnitude(mag=4.0, magnitude_type="ML"),
        Magnitude(mag=5.0, magnitude_type="Mw"),
    )
    ev = _event(
        focal_mechanisms=[FocalMechanism(nodal_planes=planes)],
        magnitudes=[Magnitude(), ml, mw],
        preferred_magnitude_id=ml.resource_id,
    )
    s = event_source(ev)
    m0 = source.seismic_moment(5.0)  # Mw 5, as seis.source computes it
    np.testing.assert_array_equal(
        s.moment_tensor, tensor_from_planes(30.0, 60.0, 90.0, m0)
    )
    ev = _event(
        focal_mechanisms=[
            FocalMechanism(
                nodal_planes=planes, moment_tensor=MomentTensor(scalar_moment=1e16)
            )
        ]
    )
    np.testing.assert_allclose(
        event_source(ev).moment_tensor, tensor_from_planes(30.0, 60.0, 90.0, 1e16)
    )
    for bad, message in [
        (Event(), "no origin"),
        (_event(), "no focal mechanism"),
        (
            _event(focal_mechanisms=[FocalMechanism(nodal_planes=planes)]),
            "no moment tensor",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            event_source(bad)
    with pytest.raises(TypeError, match="Event"):
        greens.seismograms(small_store(), [1], stations([0.0], [0.0]))
    with pytest.raises(ValueError, match="no sources"):
        greens.seismograms(small_store(), [], stations([0.0], [0.0]))


def test_double_couple_tensor():
    # A vertical strike-slip fault striking north: Mxy (north-east) only,
    # so Mtp = -M0 in ObsPy's order.
    np.testing.assert_allclose(
        tensor_from_planes(0.0, 90.0, 0.0, 1.0), [0, 0, 0, 0, 0, -1], atol=1e-15
    )
    # A 45° thrust striking north: Mrr = M0 (sin 2δ sin λ).
    # A 45° thrust striking north: Mzz = M0, Myy = -M0 (A&R box 4.4), so
    # Mrr = 1 and Mpp = -1.
    np.testing.assert_allclose(
        tensor_from_planes(0.0, 45.0, 90.0, 1.0), [1, 0, -1, 0, 0, 0], atol=1e-15
    )


def test_event_seismograms_equal_source_seismograms():
    tensor = Tensor(m_rr=1e15, m_tt=-1e15, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=0.0)
    ev = _event(
        focal_mechanisms=[FocalMechanism(moment_tensor=MomentTensor(tensor=tensor))]
    )
    src = greens.source(0.0, 0.0, 3000.0, T, moment_tensor=[1e15, -1e15, 0, 0, 0, 0])
    sta = stations([0.01], [0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.CoarseStoreWarning)
        a = greens.seismograms(small_store(), obspy.Catalog([ev]), sta)
        b = greens.seismograms(small_store(), src, sta)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.data, y.data)


# ------------------------------------------------------------- functions


@pytest.mark.filterwarnings("ignore::seis.greens.ShortSourceWarning")
def test_source_time_functions_and_forces():
    store = small_store()
    out = _rows(store, source_time_function=[25.0, 25.0], stf_sampling_rate=50.0)
    ref = _rows(store, source_time_function="boxcar", duration=0.04)
    np.testing.assert_allclose(out["data"], ref["data"], atol=1e-30)
    brune = _rows(store, source_time_function="brune", duration=1.0)
    np.testing.assert_allclose(
        brune["data"][0, :, -1], ref["data"][0, :, -1], rtol=1e-9
    )
    history = np.array([[0.0, 0.0, 0.0], [1e9, 2e9, 3e9]])
    src = greens.source(0.0, 0.0, 3000.0, T, force=history, sampling_rate=50.0)
    ramp = greens.source(
        0.0,
        0.0,
        3000.0,
        T,
        force=[1e9, 2e9, 3e9],
        source_time_function="boxcar",
        duration=0.02,
    )
    sta = stations([0.018], [0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.GreensWarning)
        a = greens.seismograms(store, src, sta, interpolation="nearest")
        b = greens.seismograms(store, ramp, sta, interpolation="nearest")
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x.data, y.data, atol=1e-12 * np.abs(y.data).max())


def test_options_and_errors():
    store = small_store()
    for key, value in [
        ("quantity", "strain"),
        ("components", "ENZ"),
        ("interpolation", "cubic"),
    ]:
        with pytest.raises(ValueError, match=key):
            _rows(store, **{key: value})
    with pytest.raises(ValueError, match="sampling_rate must be positive"):
        _rows(store, sampling_rate=-1.0)
    with pytest.raises(ValueError, match="outside the store"):
        _rows(store, distance=9000.0)
    with pytest.raises(ValueError, match="moment_tensor, a force"):
        _rows(store, moment_tensor=None)
    with pytest.raises(ValueError, match="one value per row"):
        _rows(store, distance=[1.0, 2.0], azimuth=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        _rows(store, azimuth=np.nan)
    with pytest.raises(ValueError, match="group"):
        _rows(store, group=[[0, 1]])
    with pytest.raises(ValueError, match="empty"):
        _rows(store.select(distance=(9e9, 9e9)))
    mt_only = small_store(components=greens.MOMENT_COMPONENTS)
    with pytest.raises(ValueError, match="force components"):
        _rows(mt_only, force=[1.0, 0.0, 0.0])
    f_only = small_store(components=greens.FORCE_COMPONENTS)
    with pytest.raises(ValueError, match="moment-tensor components"):
        _rows(f_only)
    sta = stations([0.01], [0.0])
    src = greens.source(0.0, 0.0, 3000.0, T, moment_tensor=[1.0] * 6)
    with pytest.raises(ValueError, match="channel_prefix"):
        greens.seismograms(store, src, sta, channel_prefix="X")
    with pytest.raises(ValueError, match="no stations"):
        greens.seismograms(store, src, sta.iloc[:0])
    with pytest.raises(ValueError, match="finite latitudes"):
        greens.seismograms(store, src, sta.assign(latitude=np.nan))
    st = greens.seismograms(
        store,
        src,
        sta,
        receiver_depth=0.0,
        channel_prefix="HX",
        interpolation="nearest",
    )
    assert st[0].stats.channel == "HXZ"
    with pytest.raises(ValueError, match="outside"):
        greens.seismograms(store, src, sta, receiver_depth=10.0)


def test_grouping():
    store = small_store()
    rows = {"distance": 1000.0, "azimuth": [0.0, 90.0, 45.0], "interpolation": "linear"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.CoarseStoreWarning)
        out = _rows(store, **rows, group=[5, 2, 5])
        one = _rows(store, **rows)
        rt = _rows(store, **rows, group=[5, 2, 5], components="ZRT")
    np.testing.assert_array_equal(out["group"], [2, 5])
    np.testing.assert_array_equal(one["group"], [0, 1, 2])
    assert rt["components"] == "ZRT"
    np.testing.assert_allclose(out["data"][1], one["data"][0] + one["data"][2])
    np.testing.assert_allclose(out["data"][0], one["data"][1])
    np.testing.assert_allclose(rt["data"][:, 0], out["data"][:, 0])


def test_warnings():
    store = small_store()
    with pytest.warns(greens.CoarseStoreWarning, match="quarter"):
        _rows(store, distance=1000.0, interpolation="linear")
    with pytest.warns(greens.CoarseStoreWarning):
        _rows(
            store,
            distance=1000.0,
            interpolation="linear",
            source_time_function="triangle",
            duration=1.0,
        )
    with pytest.warns(greens.ShortSourceWarning, match="shorter"):
        _rows(store, source_time_function="triangle", duration=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rows(store)  # nearest: no warning
        # A model without S velocities gives no coarse warning.
        b = store.blocks()[0]
        bare = greens.Store([b], engine="x")
        _rows(bare, distance=1000.0, interpolation="linear")


def test_one_sample_stores_need_a_rate():
    b = greens.layered_block(
        np.ones((1, 1, 2, 2, 1)),
        source_depths=[3000.0],
        receiver_depths=[0.0],
        distances=[0.0, 1000.0],
        components=["ZEX", "REX"],
        dt=1.0,
        t0=np.zeros((1, 1, 2)),
        static=np.ones((1, 1, 2, 2)),
        max_frequency=0.5,
        lead=0.0,
    )
    statics = greens.Store([b], engine="okada")
    iso = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="give a sampling_rate"):
        _rows(statics, moment_tensor=iso, distance=500.0)
    with pytest.raises(ValueError, match="moment-tensor components"):
        _rows(statics, moment_tensor=iso, distance=500.0, sampling_rate=1.0)
    with pytest.raises(ValueError, match="neither"):
        _no_elements(statics)


def _no_elements(store):
    b = store.blocks()[0].isel(component=[0])
    return greens.basis_seismograms_arrays(
        greens.Store([b], engine="x"),
        source_depth=3000.0,
        receiver_depth=0.0,
        distance=0.0,
        azimuth=0.0,
        sampling_rate=1.0,
    )


def test_gaps_between_blocks():
    a = small_store(distances=[0.0, 1000.0])
    b = small_store(distances=[2000.0, 3000.0])
    c = small_store(distances=[0.0, 3000.0], source_depths=[3000.0])
    whole = small_store(distances=[0.0, 1000.0, 2000.0, 3000.0])
    joined = greens.concat([a, b])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.CoarseStoreWarning)
        # Between the blocks: corners from both.
        out = _rows(joined, distance=1500.0, interpolation="linear")
        both = _rows(
            greens.concat([a, b]).select(),
            distance=[1000.0, 2000.0],
            interpolation="nearest",
            group=[0, 0],
        )
        want = _rows(whole, distance=1500.0, interpolation="linear")
    # The same nodes, the same seismograms.
    np.testing.assert_array_equal(out["data"], want["data"])
    np.testing.assert_array_equal(out["start"], want["start"])
    assert both["data"].shape[0] == 1
    # A gap where a node is missing.
    holes = greens.concat([a.select(source_depth=(3000.0, 3000.0)), b])
    with pytest.raises(ValueError, match="gap"):
        _rows(holes, source_depth=3500.0, distance=1500.0, interpolation="linear")
    assert len(c) == 1


def test_basis_options():
    store = small_store()
    sta = stations([0.01], [0.0])
    with pytest.raises(ValueError, match="elements"):
        greens.basis_seismograms(store, (0.0, 0.0, 3000.0), sta, elements=["Mxx"])
    with pytest.raises(ValueError, match="elements"):
        greens.basis_seismograms(
            store, (0.0, 0.0, 3000.0), sta, elements=["Mrr", "Mrr"]
        )
    with pytest.raises(ValueError, match="location"):
        greens.basis_seismograms(store, (0.0, 0.0), sta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", greens.CoarseStoreWarning)
        g = greens.basis_seismograms(
            store, (0.0, 0.0, 3500.0), sta, elements=["Fz"], quantity="velocity"
        )
    assert g.attrs["quantity"] == "velocity"
    with pytest.raises(ValueError, match="several receiver depths"):
        greens.concat([store, small_store(receiver_depths=[100.0])]).traces(
            source_depth=3000.0, distance=0.0
        )


def test_rate_groups():
    d = np.array([0.0, 1000.0, 2000.0, 3000.0])
    groups = greens.rate_groups(
        d, lambda x: np.where(x < 1500, 100.0, 50.0), [(0.0, 5.0)]
    )
    assert [(g[0].tolist(), g[1], g[2]) for g in groups] == [
        ([0, 1], 100.0, 5.0),
        ([2, 3], 50.0, 5.0),
    ]
    assert greens.rate_groups(d, lambda x: 20.0)[0][1] == 20.0
    for args, message in [
        (([], 1.0), "non-empty"),
        ((d, None), "required"),
        ((d, lambda x: [1.0]), "one value per distance"),
        ((d, [[0.0, 1.0, 2.0]]), "rows"),
        ((d, [(0.0, 1.0), (0.0, 2.0)]), "increase"),
        ((d, [(500.0, 1.0)]), "cover"),
        ((d, -1.0), "positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            greens.rate_groups(*args)


def test_wholespace_options():
    with pytest.raises(ValueError, match="sampling_rate must be positive"):
        greens.wholespace.compute_arrays(
            **MEDIUM, source_depths=[1.0], distances=[1.0], sampling_rate=0.0
        )
    with pytest.raises(ValueError, match="duration must be positive"):
        greens.wholespace.compute_arrays(
            **MEDIUM,
            source_depths=[1.0],
            distances=[1.0],
            sampling_rate=1.0,
            duration=-1.0,
        )
    with pytest.raises(ValueError, match="non-empty"):
        greens.wholespace.compute(
            **MEDIUM, source_depths=[], distances=[1.0], sampling_rate=1.0
        )
    with pytest.raises(ValueError, match="bulk modulus"):
        greens.wholespace.compute(
            vp=1000.0,
            vs=1000.0,
            density=1.0,
            source_depths=[1.0],
            distances=[1.0],
            sampling_rate=1.0,
        )
    s = greens.wholespace.compute(
        **MEDIUM,
        source_depths=[1.0],
        distances=[1.0],
        sampling_rate=10.0,
        max_frequency=2.0,
    )
    assert s.index["max_frequency"].iloc[0] == 2.0
    assert np.isneginf(s.model["top"].iloc[0])


def test_source_replace():
    src = greens.source(
        1.0, 2.0, 5000.0, "2020-01-01", moment_tensor=[1e15, -1e15, 0, 0, 0, 0]
    )
    deeper = src.replace(depth=8000.0, source_time_function="triangle", duration=1.0)
    assert deeper.depth == 8000.0 and deeper.duration == 1.0
    assert src.depth == 5000.0 and src.source_time_function == "step"
    np.testing.assert_array_equal(deeper.moment_tensor, src.moment_tensor)
    # New values are checked as in source().
    with pytest.raises(ValueError):
        src.replace(duration=-1.0, source_time_function="triangle")
    with pytest.raises(TypeError, match="no attribute mass"):
        src.replace(mass=1.0)
