"""Sources, options, warnings and errors of the seis.greens API."""

from __future__ import annotations

import copy
import io
import warnings
from fractions import Fraction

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
    ResourceIdentifier,
    SourceTimeFunction,
    Tensor,
)

from seis import core, greens, source
from seis.core._mechanism import tensor_from_planes
from seis.greens._source import as_sources
from seis.warnings import (
    CoarseStoreWarning,
    MissingElevationWarning,
    MissingStationWarning,
    SeisWarning,
    ShortSourceWarning,
    TimeOutOfRangeWarning,
)

T = obspy.UTCDateTime(2020, 1, 1)


def _source_of(event) -> greens.Source:
    (found,) = as_sources(event)
    return found


def _after(time) -> float:
    """Seconds since `T` of a time that seis gives."""
    return obspy.UTCDateTime(str(time)) - T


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
    assert s.time == np.datetime64("2020-01-01")
    assert s.time.dtype == "datetime64[ns]"
    assert not s.force.flags.writeable
    assert s.stf_duration() == 0.0
    bad = [
        ({"latitude": 91.0}, "latitude"),
        ({"longitude": "x"}, "number"),
        ({"depth": np.inf}, "finite"),
        ({"time": None}, "time: must be one time"),
        ({"time": ["2020-01-01"]}, "time: must be one time"),
        ({"time": "noon"}, "noon"),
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


def test_the_origin_of_an_event_as_a_source():
    """conventions.qmd, Green's functions: the origin the source's moment
    tensor was computed at (that of the preferred, else first, mechanism),
    else the preferred origin, else the last (not the first), all looked up
    in the event itself, by both synthesis paths. An id naming none of the
    event's own objects raises."""
    origins = [
        Origin(latitude=0.1 * i, longitude=0.2 * i, depth=3000.0 + 1e3 * i, time=T + i)
        for i in range(3)
    ]
    first, middle, last = origins

    def mechanism(scale, origin=None):
        tensor = Tensor(m_rr=scale, m_tt=-scale, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=0.0)
        rid = None if origin is None else origin.resource_id
        return FocalMechanism(
            moment_tensor=MomentTensor(tensor=tensor, derived_origin_id=rid)
        )

    plain, of_last, of_middle = (
        mechanism(1e14),
        mechanism(1e15, last),
        mechanism(2e15, middle),
    )
    ev = Event(origins=origins, focal_mechanisms=[plain])
    assert _source_of(ev).depth == last.depth
    ev.preferred_origin_id = first.resource_id
    assert _source_of(ev).depth == first.depth
    ev.focal_mechanisms = [of_last, of_middle]
    assert _source_of(ev).depth == last.depth  # the first mechanism's tensor's origin
    ev.preferred_focal_mechanism_id = of_middle.resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        s = _source_of(ev)
        sta = stations([0.1], [0.21])  # 1.1 km from the middle origin
        g = greens.basis_seismograms(small_store(), ev, sta, elements=["Mrr"])
    assert s.moment_tensor[0] == 2e15
    assert (s.latitude, s.longitude, s.depth) == (0.1, 0.2, 4000.0)
    assert _after(s.time) == _after(g.attrs["origin_time"]) == 1.0
    # a changed copy of the preferred mechanism, keeping its id: ObsPy's
    # registry still resolves the old one, the event holds the new one
    new = copy.deepcopy(of_middle)
    new.moment_tensor.derived_origin_id = first.resource_id
    ev.focal_mechanisms = [of_last, new]
    assert ev.preferred_focal_mechanism() is not new
    assert _source_of(ev).depth == first.depth
    # an origin of another event is not the event's, though ObsPy resolves it
    elsewhere = Event(origins=[Origin(latitude=1.0, longitude=1.0, depth=0.0, time=T)])
    ev.focal_mechanisms, ev.preferred_focal_mechanism_id = [plain], None
    ev.preferred_origin_id = elsewhere.origins[0].resource_id
    assert ev.preferred_origin() is elsewhere.origins[0]
    with pytest.raises(ValueError, match=r"preferred_origin_id .* names none of its"):
        _source_of(ev)
    ev.preferred_focal_mechanism_id = ResourceIdentifier("smi:local/nowhere")
    with pytest.raises(ValueError, match="focal_mechanism_id smi:local/nowhere names"):
        _source_of(ev)
    ev.preferred_focal_mechanism_id = None
    plain.moment_tensor.derived_origin_id = ResourceIdentifier("smi:local/nowhere")
    with pytest.raises(ValueError, match="derived_origin_id smi:local/nowhere names"):
        _source_of(ev)
    # one of a year that tables do not hold does not take the event along
    old = Origin(
        latitude=0.0, longitude=0.0, depth=0.0, time=obspy.UTCDateTime(1500, 1, 1)
    )
    ev = Event(origins=[first, old], focal_mechanisms=[mechanism(1e15, first)])
    with pytest.warns(TimeOutOfRangeWarning):
        assert _source_of(ev).depth == first.depth
    # the origin needs a time: the first origin's does not stand in
    ev = Event(origins=[first, Origin(latitude=0.1, longitude=0.2, depth=5000.0)])
    with pytest.raises(ValueError, match="no origin with a time"):
        _source_of(ev)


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
        return _after(_source_of(ev).time)

    triangle = SourceTimeFunction(type="triangle", duration=1.5)
    box = SourceTimeFunction(type="box car", duration=2.0)
    assert start("centroid", triangle) == -0.75
    assert start("centroid", box) == -1.0
    assert start("centroid", None) == 0.0
    assert start("hypocenter", triangle) == 0.0
    assert start(None, box) == 0.0


#: ObsPy's GCMT test event, ``obspy/io/ndk/tests/data/C200604092050A.ndk``.
NDK = """\
PDEW 2006/04/09 20:50:46.0 -20.45  -70.24  34.6 5.5 5.8 NEAR COAST OF NORTHERN C
C200604092050A   B: 88  166  40 S: 96  189  50 M: 41   52 125 CMT: 1 TRIHD:  1.8
CENTROID:      5.3 0.1 -20.46 0.01  -70.73 0.01  39.0  0.4 FREE S-20060726112355
24  4.180 0.069 -1.700 0.046 -2.480 0.060 -1.050 0.052 -2.410 0.075 -2.280 0.038
V10   4.975 73 100   0.120  8 216  -5.095 15 308   5.035  49 30  106 211 61   81"""


def test_a_gcmt_event_starts_half_its_duration_before_its_centroid():
    """GCMT's centroid is the tensor's origin and the middle of its 3.6 s
    triangle, wherever the preferred origin is."""
    (ev,) = obspy.read_events(io.BytesIO(NDK.encode()), format="NDK")
    hypocentre, centroid = ev.origins
    assert centroid.origin_type == "centroid" and ev.preferred_origin() is centroid
    for preferred in (centroid, hypocentre):
        ev.preferred_origin_id = preferred.resource_id
        s = _source_of(ev)
        assert (s.latitude, s.longitude, s.depth) == (-20.46, -70.73, 39000.0)
        assert (s.source_time_function, s.duration) == ("triangle", 3.6)
        assert _after(s.time) == centroid.time - 1.8 - T


def test_a_centroid_events_basis_has_the_same_timing():
    """`basis_seismograms` with a centroid event starts its keyword source
    time function so that the function's centroid is at the centroid time,
    as `seismograms` does: the basis times the tensor gives the event's
    seismograms. A step, or a hypocentre, starts at the origin time."""
    store, sta = small_store(), stations([0.01], [0.0])
    m = [1e15, -1e15, 0.0, 3e14, 0.0, 0.0]
    tensor = Tensor(m_rr=m[0], m_tt=m[1], m_pp=m[2], m_rt=m[3], m_rp=m[4], m_tp=m[5])
    centroid = Origin(
        latitude=0.0, longitude=0.0, depth=3000.0, time=T, origin_type="centroid"
    )
    stf = SourceTimeFunction(type="triangle", duration=1.0)
    mt = MomentTensor(
        tensor=tensor, source_time_function=stf, derived_origin_id=centroid.resource_id
    )
    ev = Event(origins=[centroid], focal_mechanisms=[FocalMechanism(moment_tensor=mt)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        g = greens.basis_seismograms(
            store,
            ev,
            sta,
            elements=["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"],
            source_time_function="triangle",
            duration=1.0,
            components="ZRT",
        )
        (st,) = greens.seismograms(store, ev, sta, components="ZRT")

        def start(**kw):
            g = greens.basis_seismograms(store, ev, sta, elements=["Mrr"], **kw)
            return _after(g.attrs["origin_time"])

        assert start() == 0.0
        assert start(source_time_function="boxcar", duration=2.0) == -1.0
        brune = start(source_time_function="brune", duration=1.0)
        assert brune == pytest.approx(-1.0 / np.pi, abs=1e-6)
        # an array's samples, each held for 0.25 s: its mean time 0.3125 s
        assert start(source_time_function=[1.0, 3.0], stf_sampling_rate=4.0) == -0.3125
        centroid.origin_type = "hypocenter"
        assert start(source_time_function="triangle", duration=1.0) == 0.0
    assert _after(g.attrs["origin_time"]) == -0.5
    syn = np.einsum("scet,e->sct", g.data, m)
    start = T - 0.5 + float(g.get_array("t0")[0])
    assert abs(int(st.get_array("time")[0].astype("i8")) - start.ns) < 1000
    for x, y in zip(syn[0], st.data, strict=True):
        np.testing.assert_allclose(x[: len(y)], y, atol=1e-9 * np.abs(y).max())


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
    s = _source_of(ev)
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
    assert _source_of(ev).source_time_function == "boxcar"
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
    s = _source_of(ev)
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
        _source_of(ev).moment_tensor, tensor_from_planes(30.0, 60.0, 90.0, 1e16)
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
            _source_of(bad)
    with pytest.raises(TypeError, match="Event"):
        greens.seismograms(small_store(), [1], stations([0.0], [0.0]))
    with pytest.raises(ValueError, match="one event, got 2"):
        greens.basis_seismograms(
            small_store(), obspy.Catalog([ev, ev.copy()]), stations([0.0], [0.0])
        )
    with pytest.raises(ValueError, match="latitude, longitude, depth"):
        greens.basis_seismograms(small_store(), (0.0, 0.0), stations([0.0], [0.0]))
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


@pytest.mark.parametrize("kind", [obspy.Catalog, core.to_tables, core.to_pydantic])
def test_event_seismograms_equal_source_seismograms(kind):
    """Events of each kind that programs take, alone and in a list."""
    tensor = Tensor(m_rr=1e15, m_tt=-1e15, m_pp=0.0, m_rt=0.0, m_rp=0.0, m_tp=0.0)
    ev = _event(
        focal_mechanisms=[FocalMechanism(moment_tensor=MomentTensor(tensor=tensor))]
    )
    src = greens.source(0.0, 0.0, 3000.0, T, moment_tensor=[1e15, -1e15, 0, 0, 0, 0])
    sta = stations([0.01], [0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoarseStoreWarning)
        events = kind(obspy.Catalog([ev]))
        a = greens.seismograms(small_store(), events, sta)
        b = greens.seismograms(small_store(), src, sta)
        twice = greens.seismograms(small_store(), [src, events], sta)
        basis = [
            greens.basis_seismograms(small_store(), where, sta)
            for where in (events, src)
        ]
    assert len(a) == 1 and a == b
    np.testing.assert_array_equal(a[0].data, b[0].data)
    np.testing.assert_allclose(twice[0].data, 2 * b[0].data, rtol=1e-12)
    assert basis[0] == basis[1]


def test_stations_without_an_elevation_are_at_sea_level():
    store = small_store()
    table = stations([0.018, 0.036], [0.0, 0.0]).assign(station=["A", "B"])
    src = greens.source(0.0, 0.0, 3000.0, T, moment_tensor=[1e15] * 3 + [0.0] * 3)
    want = greens.seismograms(store, src, table.assign(elevation=0.0))
    with pytest.warns(MissingElevationWarning, match="^2 station"):
        out = greens.seismograms(store, src, table.assign(elevation=np.nan))
    for a, b in zip(out, want, strict=True):
        np.testing.assert_array_equal(a.data, b.data)


def test_seismograms_are_a_patch_per_station():
    """Each station with its own start and length, the codes and the units:
    the arrays of `seismograms_arrays()`, labelled, for what takes
    waveforms."""
    # (one over the rate is no float)
    store = small_store(sampling_rate=49.99, duration=[(0.0, 2.0), (3000.0, 3.0)])
    codes = {"network": ["XX", "YY"], "station": ["A", "B"], "location": ["", "10"]}
    table = stations([0.018, 0.036], [0.0, 0.0]).assign(**codes)
    tensor = [1e15, -1e15, 0.0, 0.0, 0.0, 0.0]
    src = greens.source(0.0, 0.0, 3000.0, T, moment_tensor=tensor)
    spool = greens.seismograms(
        store,
        src,
        table,
        quantity="velocity",
        interpolation="nearest",
        channel_prefix="HH",
    )
    want = _rows(
        store,
        distance=[2000.0, 4000.0],
        azimuth=0.0,
        moment_tensor=tensor,
        quantity="velocity",
    )
    assert len(spool) == len(set(want["start"])) == len(set(want["n"])) == 2
    for i, patch in enumerate(spool):
        assert patch.dims == ("seed_id", "time")
        np.testing.assert_array_equal(patch.data, want["data"][i, :, : want["n"][i]])
        time = patch.get_coord("time")
        start = (T + float(want["start"][i])).ns
        assert time.values[0] == np.datetime64(start, "ns")
        assert 1 / time.step_exact == Fraction("49.99")
        for name, values in codes.items():
            assert patch.get_array(name).to_pylist() == [values[i]] * 3
        assert patch.get_array("channel").to_pylist() == ["HHZ", "HHN", "HHE"]
        assert dict(patch.attrs) == {"data_units": "m/s", "data_type": "velocity"}
    (east,) = spool.select(station="B", channel="*E")
    np.testing.assert_array_equal(east.data[0], spool[1].data[2])
    peaks = source.peak_ground_motion(spool)
    assert peaks["station"].tolist() == ["A"] * 3 + ["B"] * 3
    largest = [np.abs(patch.data).max(axis=1) for patch in spool]
    np.testing.assert_array_equal(peaks["peak"], np.concatenate(largest))


# ------------------------------------------------------------- functions


@pytest.mark.filterwarnings("ignore::seis.warnings.ShortSourceWarning")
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
        warnings.simplefilter("ignore", SeisWarning)
        (a,) = greens.seismograms(store, src, sta, interpolation="nearest")
        (b,) = greens.seismograms(store, ramp, sta, interpolation="nearest")
    for x, y in zip(a.data, b.data, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12 * np.abs(y).max())


def test_options_and_errors():
    store = small_store()
    for key, value in [
        ("quantity", "strain"),
        ("components", "ENZ"),
        ("interpolation", "cubic"),
    ]:
        with pytest.raises(ValueError, match=key):
            _rows(store, **{key: value})
    with pytest.raises(ValueError, match="sampling_rate: must be finite and positive"):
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
    with (
        pytest.warns(MissingStationWarning, match="without a latitude"),
        pytest.raises(ValueError, match="no stations"),
    ):
        greens.seismograms(store, src, sta.assign(latitude=np.nan))
    (st,) = greens.seismograms(
        store,
        src,
        sta,
        receiver_depth=0.0,
        channel_prefix="HX",
        interpolation="nearest",
    )
    assert st.get_array("channel").to_pylist() == ["HXZ", "HXN", "HXE"]
    with pytest.raises(ValueError, match="outside"):
        greens.seismograms(store, src, sta, receiver_depth=10.0)


def test_grouping():
    store = small_store()
    rows = {"distance": 1000.0, "azimuth": [0.0, 90.0, 45.0], "interpolation": "linear"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoarseStoreWarning)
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
    with pytest.warns(CoarseStoreWarning, match="a tenth of the shortest S"):
        _rows(store, distance=1000.0, interpolation="linear")
    with pytest.warns(CoarseStoreWarning):
        _rows(
            store,
            distance=1000.0,
            interpolation="linear",
            source_time_function="triangle",
            duration=1.0,
        )
    # The shortest S wavelength at 5 Hz is 692.8 m.
    args = {"distance": 10.0, "interpolation": "linear"}
    with pytest.warns(CoarseStoreWarning):
        _rows(small_store(distances=[0.0, 70.0]), **args)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rows(small_store(distances=[0.0, 69.0]), **args)
    # The store's max_frequency is 5 Hz.
    for name, duration in (("triangle", 0.39), ("boxcar", 0.39), ("brune", 0.19)):
        with pytest.warns(ShortSourceWarning, match="too short"):
            _rows(store, source_time_function=name, duration=duration)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rows(store, source_time_function="triangle", duration=0.4)
        _rows(store, source_time_function="brune", duration=0.2)
        _rows(store)  # nearest: no warning
        # A model without S velocities gives no coarse warning.
        b = store[0]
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
    b = store[0].select(component="ZEX")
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
        warnings.simplefilter("ignore", CoarseStoreWarning)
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
        warnings.simplefilter("ignore", CoarseStoreWarning)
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
    with pytest.raises(ValueError, match="sampling_rate: must be finite and positive"):
        greens.wholespace.compute_arrays(
            **MEDIUM, source_depths=[1.0], distances=[1.0], sampling_rate=0.0
        )
    with pytest.raises(ValueError, match="duration: must be finite and positive"):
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
            density=1000.0,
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
