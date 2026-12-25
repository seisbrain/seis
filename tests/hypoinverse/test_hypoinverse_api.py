"""The ObsPy-level API against synthetic truth."""

from __future__ import annotations

import inspect
import math
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pyarrow as pa
import pytest
from hypoinverse_helpers import EVENTS, TIGHT, exact_picks, layered
from obspy import UTCDateTime
from obspy.core.event import Pick, WaveformStreamID
from obspy.geodetics import gps2dist_azimuth
from seis._seis import hypoinverse as _hyp
from shared import (
    doc_sections,
    make_synthetic,
    parameter_entries,
    written,
)

import seis.io as sio
import seis.locate.hypoinverse as hp
from seis import LayeredModel
from seis.core import channel_table, to_catalog
from seis.core import tables as T
from seis.core.geo import metres_to_degrees
from seis.core.traveltime import first_arrival
from seis.locate.hypoinverse import SETTINGS, CrustModel, _catalog, io, legacy, locate
from seis.locate.hypoinverse._catalog import REMARKS, crust_model
from seis.test.reference.hypoinverse.core import write_inputs
from seis.warnings import (
    DuplicatePickWarning,
    LocationFailedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SeisWarning,
)


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(n_events=6, seed=5)


def horizontal(origin, row):
    """The epicentral distance (m) between two origins."""
    return gps2dist_azimuth(
        origin.latitude, origin.longitude, row.latitude, row.longitude
    )[0]


def test_recovers_synthetic_truth(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = locate(dataset.catalog, dataset.inventory, dataset.model).catalog
    assert len(cat) == len(dataset.truth) == 6
    for event, truth in zip(cat, dataset.truth.itertuples(), strict=True):
        origin = event.preferred_origin()
        assert origin.method_id.id.endswith("hypoinverse")
        values = [
            origin.latitude,
            origin.longitude,
            origin.depth,
            origin.time.timestamp,
        ]
        assert all(np.isfinite(values))
        assert horizontal(origin, truth) < 10.0
        assert origin.depth == pytest.approx(truth.depth, abs=10.0)
        assert abs(origin.time - truth.time) < 0.005
        assert origin.depth_errors.uncertainty > 0
        assert origin.origin_uncertainty.horizontal_uncertainty > 0
        q = origin.quality
        assert q.standard_error < 0.005
        assert 0 < q.azimuthal_gap < 180
        assert q.used_phase_count == q.associated_phase_count == 32
        assert q.used_station_count == 16
        assert q.minimum_distance > 0
        assert origin.depth_type == "from location"
        texts = [c.text for c in origin.comments]
        assert texts[0].startswith("Hypoinverse model depth")
        assert "depth datum 0.000 m" in texts[0]
        assert texts[1].count(";") == 2
        assert "Hypoinverse quality: A" in texts
        # Arrivals point at the event's picks, with geometry of the truth.
        picks = {str(p.resource_id): p for p in event.picks}
        assert len(origin.arrivals) == len(picks) == 32
        for a in origin.arrivals:
            pick = picks[str(a.pick_id)]
            assert a.phase == pick.phase_hint
            assert abs(a.time_residual) < 0.01
            assert a.time_weight > 0.5
            sta = dataset.inventory.select(station=pick.waveform_id.station_code)[0][0]
            dist, az, _ = gps2dist_azimuth(
                truth.latitude, truth.longitude, sta.latitude, sta.longitude
            )
            assert a.distance == pytest.approx(metres_to_degrees(dist), abs=2e-4)
            assert (a.azimuth - az + 180) % 360 - 180 == pytest.approx(0, abs=0.5)
            assert 0 < a.takeoff_angle < 180
    # The input catalog is not modified.
    assert all(len(ev.origins) == 1 for ev in dataset.catalog)


def test_options(dataset):
    cat = dataset.catalog[:2]
    fixed = locate(
        cat,
        dataset.inventory,
        dataset.model,
        fix_depth=True,
        trial_depth=9000.0,
        start_from="station",
    ).catalog
    for event in fixed:
        origin = event.preferred_origin()
        assert origin.depth == pytest.approx(9000.0, abs=1.0)
        assert origin.depth_type == "operator assigned"
        texts = [c.text for c in origin.comments]
        assert "Hypoinverse remark: - (depth fixed or a parameter unresolved)" in texts
    assert set(hp.origin_table(fixed)["remark"]) == {"-"}
    old = legacy.locate(cat, dataset.inventory, dataset.model).catalog
    default = locate(cat, dataset.inventory, dataset.model).catalog
    for a, b in zip(old, default, strict=True):
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert oa.latitude != ob.latitude
        assert horizontal(oa, ob) < 50.0
        # Integer azimuths in legacy mode.
        assert all(float(x.azimuth).is_integer() for x in oa.arrivals)
    with pytest.raises(ValueError, match="wtvals: must not all be 0"):
        locate(cat, dataset.inventory, dataset.model, settings={"wtvals": [0.0] * 4})
    with pytest.raises(ValueError, match="itrlim: must be 1 or more with fix_depth"):
        locate(
            cat,
            dataset.inventory,
            dataset.model,
            fix_depth=True,
            settings={"itrlim": 0},
        )


def test_elevated_stations_set_the_depth_datum(dataset):
    stations = []
    for net in dataset.inventory:
        for sta in net:
            for cha in sta:
                stations.append(
                    dict(
                        network=net.code,
                        station=sta.code,
                        location="",
                        channel=cha.code,
                        latitude=sta.latitude,
                        longitude=sta.longitude,
                        elevation=500.0,
                    )
                )
    cat = locate(dataset.catalog[:1], pd.DataFrame(stations), dataset.model).catalog
    (row,) = hp.origin_table(cat).itertuples()
    assert row.depth_datum == 500.0
    assert row.depth == pytest.approx(row.model_depth - 500.0, abs=0.002)


def test_events_that_cannot_be_located_warn(dataset):
    cat = to_catalog(dataset.catalog[:3])
    cat[1].picks = cat[1].picks[:3]
    cat[2].picks = []
    with pytest.warns(LocationFailedWarning, match=r"2 event\(s\) not located") as rec:
        out = locate(cat, dataset.inventory, dataset.model).catalog
    assert len(rec) == 1
    assert issubclass(rec[0].category, SeisWarning)
    message = str(rec[0].message)
    assert f"{cat[1].resource_id} (fewer than 4 usable picks)" in message
    assert str(cat[2].resource_id) in message
    assert out[0].preferred_origin().method_id is not None
    assert len(out[1].origins) == len(out[2].origins) == 1
    assert said(out) == ["fewer than 4 usable picks"] * 2


def said(cat) -> list[str]:
    """Why events were not located, from their comments."""
    texts = [c.text for event in cat for c in event.comments]
    assert all(t.startswith("Hypoinverse: not located (") for t in texts)
    return [t.partition("(")[2].removesuffix(")") for t in texts]


def test_the_reason_is_the_true_one(dataset):
    slow = CrustModel.linear_gradient(100.0, 1.0, use_station_elevation=True)
    high = channel_table(dataset.inventory).assign(elevation=3000.0)
    cat = to_catalog(dataset.catalog[:1])
    cat[0].picks = [
        p for p in cat[0].picks if p.waveform_id.station_code in ("S001", "S002")
    ]
    for pick in cat[0].picks:
        pick.waveform_id.channel_code = "HHZ"
    s_only = to_catalog(dataset.catalog[:1])
    s_only[0].picks = [p for p in s_only[0].picks if p.phase_hint == "S"]
    no_depth = to_catalog(dataset.catalog[:2])
    no_depth[0].preferred_origin().depth = None
    deep = to_catalog(dataset.catalog[:1])
    deep[0].preferred_origin().depth = 2e6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LocationFailedWarning)
        two = locate(cat, dataset.inventory, dataset.model).catalog
        below = locate(deep, dataset.inventory, dataset.model).catalog
        light = locate(
            s_only, dataset.inventory, dataset.model, settings={"swt": 0.0}
        ).catalog
        no_ray = legacy.locate(dataset.catalog[:1], high, slow, vp_vs_ratio=1.7).catalog
        depthless = locate(
            no_depth, dataset.inventory, dataset.model, fix_depth=True
        ).catalog
    assert said(depthless) == ["it has no depth to hold: give it one or trial_depth"]
    assert len(depthless[1].origins) == 2
    assert said(no_ray) == ["the model has no travel time to a station"]
    assert said(two) == ["picks on fewer than 3 channels"]
    assert said(below) == ["its origin is off the globe or below 1000 km"]
    n = (s_only[0].picks[0].phase_hint == "S") * len(s_only[0].picks)
    assert n > 4 and said(light) == [
        f"of {n} usable picks fewer than 4 kept a weight above 0.1"
    ]


def test_missing_stations_and_duplicate_picks_warn(dataset):
    cat = to_catalog(dataset.catalog[:1])
    event = cat[0]
    event.picks.append(
        Pick(
            time=event.picks[0].time + 0.5,
            phase_hint="P",
            waveform_id=WaveformStreamID("XX", "NOPE", "", "HHZ"),
        )
    )
    for first in event.picks[:2]:
        event.picks.append(
            Pick(
                time=first.time + 1.0,
                phase_hint=first.phase_hint,
                waveform_id=first.waveform_id,
            )
        )
    with pytest.warns(SeisWarning) as rec:
        out = locate(cat, dataset.inventory, dataset.model).catalog
    kinds = {r.category: str(r.message) for r in rec}
    assert len(rec) == len(kinds) == 2
    assert kinds[MissingStationWarning].startswith("1 channel(s) without coordinates")
    assert "XX.NOPE..HHZ" in kinds[MissingStationWarning]
    assert kinds[DuplicatePickWarning].startswith("2 duplicate pick(s)")
    assert str(event.resource_id) in kinds[DuplicatePickWarning]
    origin = out[0].preferred_origin()
    assert len(origin.arrivals) == 32
    assert str(event.picks[-1].resource_id) not in {
        str(a.pick_id) for a in origin.arrivals
    }


def test_trial_from_catalog_or_earliest_pick(dataset):
    cat = to_catalog(dataset.catalog[:1])
    origin = cat[0].preferred_origin()
    # A catalog depth above the model top means "no trial depth"; the event
    # is still located.
    origin.depth = -2000.0
    out = locate(cat, dataset.inventory, dataset.model).catalog
    truth = dataset.truth.iloc[0]
    assert horizontal(out[0].preferred_origin(), truth) < 10.0
    # Without catalog origins the trial origin time is the earliest pick.
    cat[0].origins = []
    cat[0].preferred_origin_id = None
    out = locate(cat, dataset.inventory, dataset.model).catalog
    assert horizontal(out[0].preferred_origin(), truth) < 10.0


def test_free_trial_depths_near_a_layer_top_do_not_trap():
    """From a source on a layer top, or close to one, few rays to a wide
    network have a depth derivative, and Hypoinverse's depths then stay near
    the trial depth. A free trial depth within 200 m of a layer top starts
    500 m below it, in the default mode."""
    top = 5000.0  # the default trial depth
    vp = np.array([5000.0, 6000.0, 6600.0, 8000.0])
    model = LayeredModel(depth_min=[0.0, top, 15000.0, 30000.0], vp=vp, vs=vp / 1.75)
    data = make_synthetic(
        velocity_model=model,
        n_events=40,
        n_stations=20,
        station_radius=60000.0,
        depth_min=1000.0,
        depth_max=20000.0,
        seed=5,
    )
    truth = data.truth["depth"].to_numpy(float)

    def depths(catalog=data.catalog, locate=locate, **kw):
        out = locate(catalog, data.inventory, model, **kw).catalog
        return hp.origin_table(out)["depth"].to_numpy(float)

    def far(*args, **kw):
        return np.mean(np.abs(depths(*args, **kw) - truth) > 1000.0)

    below = depths(start_from="station", trial_depth=top + 500.0)
    for trial in (top - 200.0, top - 10.0, top, top + 10.0, top + 200.0):
        got = depths(start_from="station", trial_depth=trial)
        np.testing.assert_array_equal(got, below, err_msg=str(trial))
    assert np.mean(np.abs(below - truth) > 1000.0) == 0
    trapped = far(start_from="station", locate=legacy.locate)
    assert trapped > 0.3  # , as in the original
    # a depth of the event's own origin is such a trial too
    own = to_catalog(data.catalog)
    for event in own:
        event.preferred_origin().depth = top
    assert far(own) == 0
    # a fixed depth stays where it is
    fixed = depths(start_from="station", trial_depth=top, fix_depth=True)
    np.testing.assert_allclose(fixed, top, atol=1e-6)


@pytest.mark.parametrize(("elevation", "depth"), [(0.0, 0.0), (500.0, -510.0)])
def test_a_fixed_depth_above_the_model_is_held_at_its_top(dataset, elevation, depth):
    """A blast on the ground, or a catalog's depth above the closest stations. A
    free depth starts there, as 0 often means unknown."""
    tables = T.to_tables(dataset.catalog)
    stations = station_table(dataset, lambda k: elevation)

    def located(depth, **kw):
        catalog = tables.replace(origins=tables.origins.assign(depth=depth))
        out = hp.locate(catalog, stations, dataset.model, **kw).catalog
        return hp.origin_table(out).query("preferred")

    held = located(depth, fix_depth=True)
    assert len(held) == len(tables.events)
    assert (held["model_depth"] == 0.0).all() and (held["depth"] == -elevation).all()
    assert (held["depth_type"] == "operator assigned").all()
    free = [located(z)["depth"].tolist() for z in (depth, np.nan)]
    assert free[0] == free[1]


def test_free_trial_depths_near_a_thin_layer_start_below_it():
    """The middle of a thin layer is close to two layer tops, and as bad a
    start as they are. Under a layer thinner than 1 km the next top counts."""
    vp = np.array([4500.0, 5500.0, 6200.0, 6800.0, 8000.0])
    tops = [0.0, 5000.0, 5500.0, 18000.0, 32000.0]
    model = LayeredModel(depth_min=tops, vp=vp, vs=vp / 1.75)
    data = make_synthetic(
        velocity_model=model,
        n_events=200,
        n_stations=20,
        station_radius=60000.0,
        depth_min=1000.0,
        depth_max=20000.0,
        seed=5,
    )

    def depths(**kw):
        out = hp.locate(
            data.catalog, data.inventory, model, start_from="station", **kw
        ).catalog
        return hp.origin_table(out)["depth"].to_numpy(float)

    got = depths()  # the default trial depth, 5000 m
    miss = np.abs(got - data.truth["depth"].to_numpy(float))
    assert np.mean(miss > 1000.0) == 0  # 17% from the middle, 5250 m
    np.testing.assert_array_equal(got, depths(trial_depth=6000.0))


def test_layer_tops_of_s_do_not_start_an_event_without_s():
    """The S model is built only for a catalog with S picks. A layer top it
    has alone (vp is the same on both sides) must not move the start of an
    event without S picks, whose result would then depend on the others."""
    vp, vs = np.array([5000.0, 5000.0, 7000.0]), np.array([2800.0, 3000.0, 4000.0])
    model = LayeredModel(depth_min=[0.0, 5000.0, 25000.0], vp=vp, vs=vs)
    data = make_synthetic(velocity_model=model, n_events=2, n_stations=12, seed=3)
    both = to_catalog(data.catalog)
    event = both[0]
    event.picks = [p for p in event.picks if p.phase_hint != "S"]
    kept = {p.resource_id for p in event.picks}
    for origin in event.origins:
        origin.arrivals = [a for a in origin.arrivals if a.pick_id in kept]
    kw = dict(start_from="station", trial_depth=5000.0)
    among = hp.origin_table(hp.locate(both, data.inventory, model, **kw).catalog)
    alone = hp.origin_table(hp.locate(both[:1], data.inventory, model, **kw).catalog)
    assert among["depth"].iloc[0] == alone["depth"].iloc[0]


def test_trials():
    model = layered()
    data = exact_picks(model, EVENTS)
    n = len(EVENTS)
    out = _hyp.locate(
        **data,
        p_model=model,
        vp_vs_ratio=1.73,
        **TIGHT,
        trial_latitude=np.array([EVENTS[0][0], np.nan, EVENTS[2][0] + 0.01]),
        trial_longitude=np.array([EVENTS[0][1], np.nan, EVENTS[2][1]]),
        trial_model_depth=np.array([8000.0, np.nan, 3000.0]),
        trial_origin_time=np.full(n, np.nan),
    )
    np.testing.assert_array_equal(out["status"], [0, 0, 0])
    # text as pyarrow strings, as in every array result (finding 29)
    for key in ("remark", "quality"):
        assert isinstance(out[key], pa.Array) and pa.types.is_large_string(
            out[key].type
        )
    np.testing.assert_allclose(out["latitude"], [e[0] for e in EVENTS], atol=1e-5)
    np.testing.assert_array_equal(out["trial_depth"], [8000.0, 5000.0, 3000.0])
    assert out["error_axis_length"].shape == (n, 3)
    assert len(out["pick_residual"]) == len(data["pick_time"])
    with pytest.raises(ValueError, match="all of trial_latitude"):
        _hyp.locate(**data, p_model=model, vp_vs_ratio=1.73, trial_latitude=np.zeros(n))


def test_itrlim_gives_the_remark():
    data = exact_picks(layered(), EVENTS)
    kw = dict(p_model=layered(), vp_vs_ratio=1.73)
    short, usual = _hyp.locate(**data, **kw, itrlim=1), _hyp.locate(**data, **kw)
    assert short["remark"].to_pylist() == ["#"] * len(EVENTS)
    assert usual["remark"].to_pylist() == [" "] * len(EVENTS)


def test_s_models_and_delays():
    model = layered()
    data = exact_picks(model, EVENTS[:1], vp_vs_ratio=1.8)
    out = _hyp.locate(**data, p_model=model, vp_vs_ratio=1.8, **TIGHT)
    assert np.abs(out["pick_residual"]).max() < 1e-3
    p = model.parameters()
    s_model = CrustModel.layered(p["velocity"] / 1.8, p["top"])
    same = _hyp.locate(**data, p_model=model, s_model=s_model, **TIGHT)
    np.testing.assert_allclose(same["pick_residual"], out["pick_residual"], atol=1e-6)
    delayed = _hyp.locate(
        **data,
        p_model=model,
        vp_vs_ratio=1.8,
        **TIGHT,
        station_p_delay=np.full(12, 0.1),
        station_s_delay=np.full(12, 0.1),
    )
    assert delayed["origin_time"][0] == pytest.approx(
        out["origin_time"][0] - 0.1, abs=1e-3
    )
    np.testing.assert_allclose(delayed["pick_delay"], 0.1)


def test_the_models_of_a_table(dataset):
    m = crust_model(dataset.model, "S")
    vs = dataset.model.to_frame()["vs"]
    np.testing.assert_allclose(m.parameters()["velocity"], vs)


def test_time_scale_is_preserved():
    model = layered()
    data = exact_picks(model, EVENTS[:1])
    out = _hyp.locate(**data, p_model=model, vp_vs_ratio=1.73, **TIGHT)
    t0 = EVENTS[0][3]
    assert UTCDateTime(out["origin_time"][0]) - UTCDateTime(t0) == pytest.approx(
        0, abs=1e-3
    )


def station_table(dataset, elevation) -> pd.DataFrame:
    """The dataset's channels with ``elevation(station index)`` in m."""
    rows = []
    for net in dataset.inventory:
        for k, sta in enumerate(net):
            for cha in sta:
                rows.append(
                    dict(
                        network=net.code,
                        station=sta.code,
                        location="",
                        channel=cha.code,
                        latitude=sta.latitude,
                        longitude=sta.longitude,
                        elevation=elevation(k),
                    )
                )
    return pd.DataFrame(rows)


def test_fixed_catalog_depth_does_not_drift(dataset):
    # Catalog depths are below sea level and the trial depths model depths:
    # relocating a solution with its depth fixed keeps that depth.
    stations = station_table(dataset, lambda k: 1500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = locate(dataset.catalog[:3], stations, dataset.model).catalog
        fixed = locate(first, stations, dataset.model, fix_depth=True).catalog
    ta = hp.origin_table(first)
    tb = hp.origin_table(fixed).query("preferred").reset_index(drop=True)
    assert (ta["depth_datum"] == 1500.0).all()
    assert (tb["remark"] == "-").all()
    np.testing.assert_allclose(tb["model_depth"], ta["model_depth"], atol=1.0)
    for a, b in zip(first, fixed, strict=True):
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert ob.depth == pytest.approx(oa.depth, abs=1.0)
        assert horizontal(oa, ob) < 10.0


def test_a_given_trial_depth_counts_for_every_event(dataset):
    """Also for events with a depth of their own, free or held."""
    cat = dataset.catalog[:3]

    def depths(column="depth", **kw):
        out = locate(cat, dataset.inventory, dataset.model, **kw).catalog
        return hp.origin_table(out)[column].to_numpy()

    held = depths("model_depth", trial_depth=8000.0, fix_depth=True)
    np.testing.assert_array_equal(held, 8000.0)
    # without iterations a location stays near its start
    own = depths(settings={"itrlim": 0})
    given = depths(settings={"itrlim": 0}, trial_depth=30000.0)
    assert (np.abs(given - own) > 1000.0).all()


def test_picks_of_a_large_uncertainty_have_the_weight_0(dataset):
    """They get code 4, which Hypoinverse does not use."""
    cat = T.to_tables(dataset.catalog[:1])
    is_s = (cat.picks["phase_hint"].astype(str) == "S").to_numpy()
    picks = cat.picks.assign(uncertainty=np.where(is_s, 0.5, 0.05))
    one = locate(cat.replace(picks=picks), dataset.inventory, dataset.model).catalog
    arrivals = one.arrivals.set_index("pick_id").loc[picks["resource_id"]]
    np.testing.assert_array_equal(arrivals["time_weight"] == 0.0, is_s)
    assert np.isfinite(arrivals["time_residual"]).all()
    limits = pd.Series(SETTINGS["weight_thresholds"])
    two = locate(
        cat.replace(picks=picks),
        dataset.inventory,
        dataset.model,
        settings={"weight_thresholds": limits},
    ).catalog
    assert one.origins["depth"].tolist() == two.origins["depth"].tolist()


def test_depth_datum_counts_each_site_once(dataset):
    # Different elevations per station; the P (HHZ) and S (HHE) channels of
    # a station are one site, so the datum is the mean of the 5 closest
    # stations to the start, not of fewer stations counted twice.
    elevation = {k: 37.0 * k + 11.0 for k in range(16)}
    stations = station_table(dataset, lambda k: elevation[k])
    out = locate(dataset.catalog[:2], stations, dataset.model).catalog
    table = hp.origin_table(out)
    for event, row in zip(dataset.catalog[:2], table.itertuples(), strict=True):
        origin = event.preferred_origin()
        sta = dataset.inventory[0]
        dist = sorted(
            (
                gps2dist_azimuth(
                    origin.latitude, origin.longitude, s.latitude, s.longitude
                )[0],
                k,
            )
            for k, s in enumerate(sta)
        )
        expected = np.mean([elevation[k] for _, k in dist[:5]])
        assert row.depth_datum == pytest.approx(expected, abs=0.5)
        assert row.depth == pytest.approx(row.model_depth - expected, abs=6.0)


def test_skipped_picks_are_named(dataset):
    cat = to_catalog(dataset.catalog[:1])
    event = cat[0]
    late = event.picks[-2]  # the only P pick of its station
    assert late.phase_hint == "P"
    late.time += 700.0
    timeless = Pick(
        phase_hint="S", waveform_id=WaveformStreamID("XX", "S001", "", "HHN")
    )
    event.picks.append(timeless)
    with pytest.warns(PickSkippedWarning) as rec:
        out = locate(cat, dataset.inventory, dataset.model).catalog
    messages = sorted(str(r.message) for r in rec)
    assert len(messages) == 2
    assert messages[0].startswith("1 pick(s) more than 6 minutes")
    assert str(late.resource_id) in messages[0]
    assert messages[1].startswith("1 pick(s) without a time")
    assert f"{timeless.resource_id} (no time)" in messages[1]
    origin = out[0].preferred_origin()
    assert len(origin.arrivals) == 31
    assert horizontal(origin, dataset.truth.iloc[0]) < 10.0


def test_no_uncertainty_where_nothing_resolves_the_depth():
    """It was exactly 0 with an ``eigtol`` of 0, which is an error now."""
    ex = make_synthetic(
        n_events=2,
        n_stations=9,
        depth_min=100.0,
        depth_max=200.0,
        station_radius=8000.0,
    )
    model = LayeredModel(depth_min=[0, 20000], vp=[5000, 7000], vs=[2900, 4000])
    kw = dict(trial_depth=0.0)
    with pytest.raises(ValueError, match="eigtol: must be finite and positive"):
        locate(ex.catalog, ex.inventory, model, settings={"eigtol": 0.0}, **kw)
    tiny = {"eigtol": 1e-300, "dxfix": 1e5}
    out = hp.origin_table(
        locate(ex.catalog, ex.inventory, model, settings=tiny, **kw).catalog
    )
    assert out[["depth_uncertainty", "horizontal_uncertainty"]].isna().all(axis=None)


def test_no_epicentre_and_stopped_far(dataset):
    """An event without an epicentre starts below its earliest station."""
    cat = to_catalog(dataset.catalog[:2])
    for event in cat:
        event.preferred_origin().latitude = None
        event.preferred_origin().longitude = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = locate(cat, dataset.inventory, dataset.model).catalog
    for event, truth in zip(out, dataset.truth[:2].itertuples(), strict=True):
        assert horizontal(event.preferred_origin(), truth) < 10.0
    with pytest.warns(LocationFailedWarning, match=r"2 event\(s\).*d2far"):
        far = locate(
            dataset.catalog[:2],
            dataset.inventory,
            dataset.model,
            settings={"d2far": 1000.0},
        ).catalog
    assert all(len(ev.origins) == 1 for ev in far)
    with pytest.warns(LocationFailedWarning, match="fewer than min_picks picks"):
        few = locate(
            dataset.catalog[:1], dataset.inventory, dataset.model, min_picks=50
        ).catalog
    assert len(few[0].origins) == 1


def test_values_against_the_truth(dataset):
    # Oracle-free checks of signs and units: residuals are observed minus
    # calculated, takeoff angles are from the downward vertical, distances
    # are in degrees and errors in m.
    cat = to_catalog(dataset.catalog[:1])
    late = next(p for p in cat[0].picks if p.phase_hint == "P")
    late.time += 0.3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = locate(
            cat,
            dataset.inventory,
            dataset.model,
            settings={"itrres": 99},
        ).catalog
    truth = dataset.truth.iloc[0]
    origin = out[0].preferred_origin()
    picks = {str(p.resource_id): p for p in cat[0].picks}
    coords = {s.code: s for s in dataset.inventory[0]}
    closest = math.inf
    for a in origin.arrivals:
        pick = picks[str(a.pick_id)]
        sta = coords[pick.waveform_id.station_code]
        dist = gps2dist_azimuth(
            truth.latitude, truth.longitude, sta.latitude, sta.longitude
        )[0]
        closest = min(closest, dist)
        _, takeoff = first_arrival(dataset.model, truth.depth, dist, a.phase)
        assert np.isfinite([a.takeoff_angle, takeoff]).all()
        assert a.takeoff_angle == pytest.approx(takeoff, abs=3.0)
        if pick is late:
            assert a.time_residual > 0.2
        else:
            assert abs(a.time_residual) < 0.1
    assert origin.quality.minimum_distance == pytest.approx(
        metres_to_degrees(closest), abs=0.01
    )
    # Hypoinverse's standard errors are a few hundred metres here.
    assert 30.0 < origin.origin_uncertainty.horizontal_uncertainty < 3000.0
    assert 30.0 < origin.depth_errors.uncertainty < 3000.0


def test_options_that_contradict_each_other(dataset):
    inputs = dataset.catalog[:1], dataset.inventory
    p = crust_model(dataset.model, "P")
    for model, kw, message in [
        (dataset.model, dict(trial_depth=-1000.0), "trial_depth"),
        (dataset.model, dict(full_weight_distance=-1.0), "full_weight_distance"),
        (dataset.model, dict(start_from="origin"), "start_from: must be 'catalog'"),
        (
            dataset.model,
            dict(start_from="station", fix_depth=True),
            "fix_depth: give the depth, trial_depth",
        ),
        (dataset.model, dict(settings={"itrlim": -1}), "itrlim"),
        (dataset.model, dict(vp_vs_ratio=1.7), "S velocities .* of its own"),
    ]:
        with pytest.raises(ValueError, match=message):
            locate(*inputs, model, **kw)
    for model, kw, message in [
        (dataset.model, dict(s_velocity_model=p), "S velocities .* of its own"),
        (p, {}, "either vp_vs_ratio or s_velocity_model"),
        (p, dict(vp_vs_ratio=1.7, s_velocity_model=p), "either vp_vs_ratio or"),
    ]:
        with pytest.raises(ValueError, match=message):
            legacy.locate(*inputs, model, **kw)


def test_settings(dataset):
    """Giving every setting its default changes nothing; an unknown one, an
    option, or one that the model does not use is an error."""
    inputs = dataset.catalog[:1], dataset.inventory
    p = crust_model(dataset.model, "P")
    for function, model, kw, unused in (
        (locate, dataset.model, {}, {"posb"}),
        (legacy.locate, dataset.model, {}, {"posb"}),
        (legacy.locate, p, {"vp_vs_ratio": 1.75}, set()),
    ):
        given = {k: v for k, v in SETTINGS.items() if k not in unused}
        (a,), (b,) = (
            hp.origin_table(function(*inputs, model, settings=s, **kw).catalog)[
                ["latitude", "longitude", "depth"]
            ].values.tolist()
            for s in (given, None)
        )
        assert a == b
    # S arrivals are later by posb, which the depth takes up
    one, two = (
        hp.origin_table(
            legacy.locate(*inputs, p, vp_vs_ratio=1.75, settings={"posb": posb}).catalog
        )["depth"][0]
        for posb in (0.0, 0.3)
    )
    assert abs(one - two) > 100.0
    for function in (locate, legacy.locate):
        with pytest.raises(
            TypeError, match=r"itrlim is no option of locate\(\): .*settings={"
        ):
            function(*inputs, dataset.model, itrlim=30)
        with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
            function(*inputs, dataset.model, nope=30)
        for settings in ({"posb": 0.1}, {"min_picks": 5}, {"nope": 1}):
            with pytest.raises((TypeError, ValueError), match=next(iter(settings))):
                function(*inputs, dataset.model, settings=settings)


@pytest.mark.parametrize("kind", ["table", "csv", "parquet"])
def test_a_table_without_vs(dataset, tmp_path, kind):
    """``vp_vs_ratio`` gives its S velocities; without it the error says so."""
    layers = dataset.model.to_frame()
    model, want = layers.drop(columns="vs"), layers.assign(vs=layers["vp"] / 1.75)
    inputs = dataset.catalog[:2], dataset.inventory
    if kind != "table":
        path = tmp_path / f"model.{kind}"
        for table, file in ((model, path), (want, whole := tmp_path / f"whole.{kind}")):
            table.to_csv(file, index=False) if kind == "csv" else table.to_parquet(file)
        model = path
        with pytest.raises(ValueError, match=r"S velocities .* of its own"):
            locate(*inputs, whole, vp_vs_ratio=1.75)
        with pytest.raises(ValueError, match=r"s_velocity_model: is for .* a CRH file"):
            legacy.locate(*inputs, str(model), s_velocity_model=str(model))
    with pytest.raises(ValueError, match=r"needs vs, .* or give vp_vs_ratio"):
        locate(*inputs, model)
    for ratio in (0.0, -1.7, np.nan, np.inf):
        with pytest.raises(ValueError, match="vp_vs_ratio: must be finite and pos"):
            locate(*inputs, model, vp_vs_ratio=ratio)
    got, own = (
        hp.origin_table(locate(*inputs, m, **kw).catalog).query("preferred")
        for m, kw in ((model, {"vp_vs_ratio": 1.75}), (want, {}))
    )
    assert len(got) == 2
    for name in ("latitude", "longitude", "depth"):
        assert got[name].tolist() == own[name].tolist()


def test_crust_models(dataset, tmp_path):
    cat = dataset.catalog[:1]
    base = locate(cat, dataset.inventory, dataset.model).catalog[0].preferred_origin()
    p, s = (crust_model(dataset.model, wave) for wave in "PS")
    crh = io.read_crh(text=written(io.write_crh, dataset.model))
    layers = dataset.model.to_frame()
    for kwargs in [
        dict(velocity_model=p, s_velocity_model=s),
        dict(velocity_model=crh, s_velocity_model=s),
        dict(
            velocity_model=p,
            vp_vs_ratio=float(np.mean(layers["vp"].values / layers["vs"].values)),
        ),
    ]:
        out = legacy.locate(cat, dataset.inventory, **kwargs).catalog
        origin = out[0].preferred_origin()
        assert horizontal(origin, base) < 50.0
        assert origin.depth == pytest.approx(base.depth, abs=100.0)
    file = written(io.write_crh, dataset.model).encode()
    (tmp_path / "p.crh").write_bytes(file)
    layers = dataset.model
    for pair, error in (
        (dict(velocity_model=1), TypeError),
        (dict(velocity_model=p, s_velocity_model=file), TypeError),
        (dict(velocity_model=p, s_velocity_model=layers), TypeError),
        (dict(velocity_model=tmp_path / "p.crh", s_velocity_model=p), ValueError),
    ):
        with pytest.raises(error, match=r"velocity_model: .* CrustModel|got int"):
            legacy.locate(cat, dataset.inventory, **pair)
    with pytest.raises(TypeError, match=r"velocity_model: .*, got CrustModel"):
        locate(cat, dataset.inventory, p, vp_vs_ratio=1.7)
    # S velocities are only needed for S picks.
    falling = dataset.model.to_frame()["vs"].to_numpy()[::-1]
    slow = dataset.model.replace(vs=falling)  # (Hypoinverse takes no slower layers)
    p_only = cat.copy()
    p_only[0].picks = [p for p in cat[0].picks if p.phase_hint == "P"]
    origin = locate(p_only, dataset.inventory, slow).catalog[0].preferred_origin()
    assert horizontal(origin, dataset.truth.iloc[0]) < 10.0
    with pytest.raises(ValueError, match="velocit"):
        locate(cat, dataset.inventory, slow)


@pytest.mark.parametrize("name", sorted(hp.__all__))
def test_docstrings_document_every_parameter(name):
    # The API reference reads the docstrings statically (numpydoc): a one
    # line summary, one Parameters entry per parameter and no others (an
    # entry may name several, "a, b : type"), and Returns with a type line.
    obj = getattr(hp, name)
    if not callable(obj) or isinstance(obj, type):
        return
    doc = obj.__doc__
    assert doc and doc.strip(), name
    sections = doc_sections(doc)
    summary = sections[""][0]
    assert summary.endswith(".") and (len(sections[""]) == 1 or not sections[""][1])
    entries = parameter_entries(sections)
    # (``**extra`` may be documented, as the core contract allows)
    variadic = {f"**{p.name}" for p in inspect.signature(obj).parameters.values()}
    params = [
        p.name
        for p in inspect.signature(obj).parameters.values()
        if not p.name.startswith("_")
        and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    ]
    assert sorted(set(entries) - variadic) == sorted(params), name
    returns = sections.get("Returns", [])
    assert returns and not returns[0][0].isspace(), name


def test_origin_table(dataset, tmp_path):
    cat = locate(dataset.catalog[:3], dataset.inventory, dataset.model).catalog
    table = hp.origin_table(cat)
    assert len(table) == 3 and table["preferred"].all()
    assert table["event_id"].tolist() == [str(e.resource_id) for e in cat]
    # The origins table's columns, then Hypoinverse's own.
    origins = T.to_tables(cat).origins
    assert table.columns.tolist() == [
        *origins.columns,
        "model_depth",
        "depth_datum",
        "remark",
        "quality",
    ]
    assert (table["depth_datum"] == 0.0).all()
    np.testing.assert_allclose(table["model_depth"], table["depth"], atol=1e-3)
    assert table["remark"].tolist() == [" "] * 3
    assert set(table["quality"]) <= set("AB")
    assert isinstance(table["remark"].dtype, pd.StringDtype)
    # Every kind of catalog, and QuakeML, carries them.
    path = tmp_path / "located.xml"
    cat.write(str(path), format="QUAKEML")
    columns = ["event_id", "model_depth", "depth_datum", "remark", "quality"]
    for other, n in (
        (T.to_tables(cat), 3),
        (obspy.read_events(str(path)), 3),
        (cat[0], 1),
    ):
        again = hp.origin_table(other)
        pd.testing.assert_frame_equal(again[columns], table[columns].iloc[:n])
    # An event whose preferred origin is another, unreadable one keeps its
    # Hypoinverse origin in the table.
    odd = to_catalog(cat)
    old = odd[0].origins[0]
    old.time = UTCDateTime(1500, 1, 1)
    odd[0].preferred_origin_id = old.resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(hp.origin_table(odd)) == 3
    # Origins of other methods are left out.
    assert hp.origin_table(dataset.catalog).empty
    both = locate(cat, dataset.inventory, dataset.model, settings={"itrlim": 0}).catalog
    assert len(hp.origin_table(both)) == 6
    assert hp.origin_table(both)["preferred"].sum() == 3


def test_origin_table_reads_missing_comments(dataset):
    cat = locate(dataset.catalog[:3], dataset.inventory, dataset.model).catalog
    tables = T.to_tables(cat)
    origins = tables.origins.copy()
    rows = np.flatnonzero(origins["method_id"].str.endswith("/hypoinverse"))
    # Without comments the columns are missing.
    origins.at[rows[0], "comments"] = (
        "Hypoinverse model depth 2450.000 m, depth datum 710.000 m",
        "Hypoinverse remark: #",
        "Hypoinverse quality: C",
    )
    origins.at[rows[1], "comments"] = ()
    # Malformed texts are not read and leave the values before them.
    origins.at[rows[2], "comments"] = (
        "Hypoinverse model depth nan km",
        "a comment",
        "Hypoinverse quality: B",
        "Hypoinverse remark: - (depth fixed or a parameter unresolved)",
        "Hypoinverse quality: unknown",
        "Hypoinverse remark: pending",
    )
    table = hp.origin_table(
        T.EventTables(
            events=tables.events,
            origins=origins,
            picks=tables.picks,
            arrivals=tables.arrivals,
        )
    )
    assert table["model_depth"].tolist()[0] == 2450.0
    assert table["depth_datum"].tolist()[0] == 710.0
    assert np.isnan(table["model_depth"][1:]).all()
    assert np.isnan(table["depth_datum"][1:]).all()
    assert table["remark"].tolist() == ["#", " ", "-"]
    assert table["quality"].tolist() == ["C", "", "B"]


def test_remarks_are_the_engines_codes():
    # Remark::code in the crate, but for the blank and those of fix codes
    assert set(REMARKS) == set("#-")


def test_a_held_depth_is_operator_assigned(dataset):
    kw = dict(fix_depth=True, start_from="station", trial_depth=9000.0)
    held = hp.origin_table(
        locate(dataset.catalog[:2], dataset.inventory, dataset.model, **kw).catalog
    )
    assert (held["model_depth"] == 9000.0).all()
    assert (held["depth_type"] == "operator assigned").all()


def _delayed(catalog, delays):
    """``catalog`` with each pick later by its station and phase's delay."""
    catalog = catalog.copy()
    for event in catalog:
        for p in event.picks:
            p.time += delays.get((p.waveform_id.station_code, p.phase_hint), 0.0)
    return catalog


def test_station_delays_cancel_late_picks(dataset):
    # Picks made late by station delays, located with those delays, give the
    # locations of the original picks, and each arrival carries its delay.
    stations = sorted(
        {p.waveform_id.station_code for e in dataset.catalog for p in e.picks}
    )
    delays = {
        **{(s, "P"): 0.05 * (k % 4) for k, s in enumerate(stations)},
        **{(s, "S"): 0.15 * (k % 3) for k, s in enumerate(stations)},
    }
    late = _delayed(dataset.catalog, delays)
    entries = [(s, p, d) for (s, p), d in delays.items()]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = locate(dataset.catalog, dataset.inventory, dataset.model).catalog
        corrected = locate(
            late, dataset.inventory, dataset.model, delays=entries
        ).catalog
        biased = locate(late, dataset.inventory, dataset.model).catalog
    for a, b, c in zip(plain, corrected, biased, strict=True):
        o, r, x = a.preferred_origin(), b.preferred_origin(), c.preferred_origin()
        assert horizontal(o, r) < 1.0 and abs(o.depth - r.depth) < 1.0
        assert abs(o.time - r.time) < 1e-6
        # Without the delays the late picks do not fit.
        assert x.quality.standard_error > o.quality.standard_error + 0.02
        picks = {str(p.resource_id): p for p in b.picks}
        for arrival in r.arrivals:
            pick = picks[str(arrival.pick_id)]
            delay = delays[pick.waveform_id.station_code, arrival.phase]
            if delay:
                assert arrival.time_correction == pytest.approx(delay)
            else:
                assert arrival.time_correction is None
        assert all(arr.time_correction is None for arr in o.arrivals)


def test_station_delays_only_where_listed(dataset):
    # A P delay leaves the station's S undelayed.
    cat = locate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        delays=[("S000", "P", 0.2)],
    ).catalog
    tables = T.to_tables(cat)
    arrivals = tables.arrivals.merge(
        tables.picks[["resource_id", "station"]].rename(
            columns={"resource_id": "pick_id"}
        ),
        on="pick_id",
    )
    preferred = tables.origins.loc[tables.origins["preferred"], "resource_id"]
    arrivals = arrivals[arrivals["origin_id"].isin(preferred)]
    delayed = arrivals[arrivals["time_correction"].notna()]
    assert len(delayed) > 0
    assert set(zip(delayed["station"], delayed["phase"], strict=True)) == {
        ("S000", "P")
    }


@pytest.mark.parametrize(
    "delays, match",
    [
        ("S000 P 0.1", "a sequence of"),
        ([("S000", "P")], "each entry is"),
        ([("S000", "P", "late")], "each entry is"),
        ([("", "P", 0.1)], "station must be a code"),
        ([("S000", "Pg", 0.1)], "phase must be 'P' or 'S'"),
        ([("S000", "P", np.nan)], "must be finite"),
        ([("S000", "S", 4000.0)], "at most 3600 s"),
        ([("S000", "P", 0.1), ("S000", "P", 0.2)], "given twice"),
        (["AP1"], "each entry is"),
        ([("S000", "P", 10**400)], "each entry is"),
        ([("S000", ["P"], 0.1)], "phase must be 'P' or 'S'"),
        # a station not among the stations, a grid label (Green River B1)
        ([("NOPE", "S", 1.0)], "1 station.* not among the stations: NOPE"),
        ([("XX_S000_--", "P", 0.1)], "not among the stations: XX_S000_--"),
        ([("YY.S000", "P", 0.1)], "not among the stations: YY.S000"),
        ([("S000", "P", 0.1), ("XX.S000", "P", 0.2)], "XX.S000 P is given twice"),
    ],
)
def test_bad_station_delays(dataset, delays, match):
    with pytest.raises(ValueError, match=match):
        locate(dataset.catalog, dataset.inventory, dataset.model, delays=delays)


def test_station_delays_of_a_code_in_two_networks_are_refused(dataset):
    # A delay belongs to one place: a station code that two networks use
    # among the picked stations is ambiguous.
    cat = to_catalog(dataset.catalog)
    for pick in cat[0].picks:
        if pick.waveform_id.station_code == "S001":
            pick.waveform_id.network_code = "XY"
    inv = dataset.inventory.copy()
    net = inv[0].copy()
    net.code = "XY"
    net.stations = [s for s in net.stations if s.code == "S001"]
    inv.networks.append(net)
    with pytest.raises(
        ValueError, match=r"station S001 is in networks XX, XY.*XX\.S001"
    ):
        locate(cat, inv, dataset.model, delays=[("S001", "P", 0.1)])
    # Other stations' delays are fine, and NET.STA names one of the two
    # (Green River: O20A of TA and N4).
    locate(cat, inv, dataset.model, delays=[("S002", "P", 0.1)])
    out = T.to_tables(
        locate(cat[:1], inv, dataset.model, delays=[("XY.S001", "P", 0.25)]).catalog
    )
    arrivals = out.arrivals.merge(
        out.picks[["resource_id", "network", "station"]].rename(
            columns={"resource_id": "pick_id"}
        )
    )
    delayed = arrivals[arrivals["time_correction"].notna()]
    assert set(delayed["network"] + "." + delayed["station"]) == {"XY.S001"}
    assert (delayed["time_correction"] == 0.25).all()


def test_station_delays_of_unpicked_stations_are_fine(dataset):
    # The keys are checked against every station given, picked or not.
    cat = to_catalog(dataset.catalog)
    cat[0].picks = [p for p in cat[0].picks if p.waveform_id.station_code != "S000"]
    locate(cat[:1], dataset.inventory, dataset.model, delays=[("S000", "P", 0.1)])


KM_MODELS = {
    "layered": lambda: CrustModel.layered(np.array([5.0, 6.0]), np.array([0.0, 4e3])),
    "linear_gradient": lambda: CrustModel.linear_gradient(6.0, 0.0001),
    "gradient_over_halfspace": lambda: CrustModel.gradient_over_halfspace(
        5.0, 0.0001, 5000.0, 6.0
    ),
    "table": lambda: CrustModel.table(
        "T",
        1 / 6.0,
        np.array([0.0]),
        np.array([6.0]),
        (1000.0, 2, 0.0, 0, 1000.0, 2, 0.0, 0),
        np.zeros(3, np.int64),
        np.zeros((3, 3), np.int64),
    ),
}


@pytest.mark.parametrize("kind", KM_MODELS)
def test_models_in_km_per_s_are_refused(kind, dataset):
    """Whatever the kind of the model, for P and for S."""
    model = KM_MODELS[kind]()
    assert model.kind == kind
    good = layered()
    rule = r"must be in m/s \(and depths in m\), got at most 6 \(km/s\?\)"
    catalog, stations = dataset.catalog, dataset.inventory
    with pytest.raises(ValueError, match=f"^velocity_model: {rule}"):
        legacy.locate(catalog, stations, model, vp_vs_ratio=1.73)
    with pytest.raises(ValueError, match=f"^s_velocity_model: {rule}"):
        legacy.locate(catalog, stations, good, s_velocity_model=model)


def test_the_check_of_the_units_copies_no_table(monkeypatch):
    """It reads the fastest velocity alone: `CrustModel.parameters()` copies
    every travel time of a table."""

    class Model:
        _fastest = 6000.0

    monkeypatch.setattr(hp.core, "CrustModel", Model)
    model = Model()
    assert hp.core._s_of_crust(model, None, 1.7) == {"vp_vs_ratio": 1.7}


def test_shallow_events_need_a_shallow_start():
    """From the default start Hypoinverse leaves shallow earthquakes kilometres
    too deep; the guide says to try a start at 500 m."""
    vp = np.array([4500.0, 5600.0, 6100.0, 6700.0, 7900.0])
    data = make_synthetic(
        n_events=8,
        n_stations=14,
        velocity_model=LayeredModel(
            depth_min=[0.0, 3000.0, 10000.0, 20000.0, 32000.0], vp=vp, vs=vp / 1.75
        ),
        station_radius=60000.0,
        depth_min=20.0,
        depth_max=300.0,
        pick_noise=0.03,
        seed=5,
    )

    def errors(**kw):
        out = locate(
            data.catalog, data.inventory, data.model, start_from="station", **kw
        ).catalog
        return np.abs(hp.origin_table(out)["depth"] - data.truth["depth"])

    assert (errors() > 2000.0).sum() >= 5
    assert errors(trial_depth=500.0).max() < 300.0


def test_the_times_of_an_archive_are_those_written(dataset, tmp_path):
    """Of picks and origins, in 0.01 s: not the closest float64 of epoch seconds."""
    io.write_stations(dataset.inventory, tmp_path / "a.sta")
    io.write_archive(dataset.catalog, dataset.inventory, tmp_path / "a.arc")
    read = io.read_inputs(tmp_path / "a.sta", tmp_path / "a.arc")["catalog"]
    for times in (read.picks["time"], read.origins["time"]):
        assert len(times) > 0
        assert (times == times.dt.round("10ms")).all()


def test_an_archive_with_picks_of_code_4_keeps_the_depths(dataset, tmp_path):
    """Hypoinverse counts their stations for the depth datum, and so do the writer
    and the reader."""
    stations = channel_table(dataset.inventory).assign(elevation=0.0)
    codes = stations["station"].unique()
    high = codes[: len(codes) // 2]
    stations.loc[stations["station"].isin(high), "elevation"] = 1500.0
    catalog = T.to_tables(dataset.catalog)
    picks = catalog.picks
    poor = np.where(picks["station"].isin(high), 0.5, 0.01)
    catalog = catalog.replace(picks=picks.assign(uncertainty=poor))
    io.write_archive(catalog, stations, tmp_path / "a.phs")
    io.write_stations(stations, tmp_path / "a.sta")
    again, _, _ = io.read_inputs(tmp_path / "a.sta", tmp_path / "a.phs").values()
    assert (again.picks["evaluation_status"] == "rejected").sum() > 0
    want = catalog.origins["depth"].to_numpy()
    assert len(again.origins) == len(want) > 0
    # (the file has depths to 10 m)
    np.testing.assert_allclose(again.origins["depth"], want, atol=5.001)


def test_a_rejected_pick_does_not_displace_one_that_counts(dataset, tmp_path):
    """Of a station's two sensors the first has a pick of code 4."""
    catalog = T.to_tables(dataset.catalog)
    stations = channel_table(dataset.inventory).assign(elevation=0.0)
    upper = stations.assign(location="01", elevation=1000.0)
    picks = catalog.picks
    poor = picks.assign(location="", uncertainty=0.5)
    good = picks.assign(location="01", uncertainty=0.01)
    good["resource_id"] += "/01"
    io.write_stations(pd.concat([stations, upper]), tmp_path / "a.sta")
    io.write_archive(catalog.replace(picks=good), upper, tmp_path / "good.phs")
    io.write_archive(catalog.replace(picks=poor), stations, tmp_path / "poor.phs")
    good, poor = (io.read_archive(tmp_path / f"{x}.phs") for x in ("good", "poor"))
    event = poor["phase_event"]
    order = np.argsort(np.r_[event, good["phase_event"]], kind="stable")
    both = {
        k: np.concatenate([poor[k], v])[order]
        if k.startswith(("phase", "has_p", "has_s", "p_", "s_"))
        else v
        for k, v in good.items()
    }
    (tmp_path / "both.phs").write_text(_hyp.write_archive(both))
    read, _, _ = io.read_inputs(tmp_path / "a.sta", tmp_path / "both.phs").values()
    assert len(read.picks) == 2 * len(picks) > 0
    np.testing.assert_allclose(
        read.origins["depth"], good["header_depth"] - 1000.0, atol=1e-6
    )


@pytest.mark.parametrize("name", ["latitude", "longitude"])
@pytest.mark.parametrize("value", [0.0, 0.00005, -0.00005])
def test_an_archive_has_no_coordinate_of_0(dataset, tmp_path, name, value):
    """Which means that there is none."""
    catalog = T.to_tables(dataset.catalog)
    origins = catalog.origins.copy()
    origins.loc[1, name] = value
    event = re.escape(origins["event_id"][1])
    with pytest.raises(ValueError, match=f"catalog: event {event} has the {name} 0"):
        io.write_archive(
            catalog.replace(origins=origins), dataset.inventory, tmp_path / "a.phs"
        )
    origins.loc[1, name] = 0.005 / 60.0  # (rounds up in the file)
    io.write_archive(
        catalog.replace(origins=origins), dataset.inventory, tmp_path / "a.phs"
    )
    header = io.read_archive(tmp_path / "a.phs")[f"header_{name}"]
    assert header[1] == pytest.approx(0.01 / 60.0)


def test_exported_files_are_the_inputs(dataset, tmp_path):
    """The files of the writers, read back, give the same locations but for the
    0.01 s of the times; and they are those of the reference wrapper."""
    cat = dataset.catalog
    io.write_archive(cat, dataset.inventory, tmp_path / "a.phs")
    io.write_stations(dataset.inventory, tmp_path / "a.sta")
    for wave in "PS":
        io.write_crh(dataset.model, tmp_path / f"{wave}.crh", phase=wave)
    again, stations, _ = io.read_inputs(tmp_path / "a.sta", tmp_path / "a.phs").values()
    assert again.events["event_id"].tolist() == [str(k + 1) for k in range(len(cat))]
    model = sio.read_velocity_model(tmp_path / "P.crh", s_source=tmp_path / "S.crh")
    got = locate(again, stations, model).catalog
    want = locate(cat, dataset.inventory, dataset.model).catalog
    got, want = hp.origin_table(got), hp.origin_table(want)
    assert len(got) == len(want) == len(cat) > 0
    for column, atol in (("latitude", 5e-4), ("longitude", 5e-4), ("depth", 100.0)):
        np.testing.assert_allclose(got[column], want[column], atol=atol)
    np.testing.assert_allclose(got["used_phase_count"], want["used_phase_count"])
    inputs = _catalog.collect(
        cat,
        dataset.inventory,
        weight_thresholds=np.array(SETTINGS["weight_thresholds"]),
        start_from="catalog",
    )
    _catalog.trial_model_depths(inputs, crust_model(dataset.model, "P"))
    kw = dict(trials_on_terminator=False, fix_depth=False)
    write_inputs(tmp_path, inputs, dataset.inventory, dataset.model, **kw)
    mine, theirs = (io.read_archive(tmp_path / f) for f in ("a.phs", "seis.phs"))
    for key in mine:
        if not key.startswith("terminator"):
            assert len(mine[key])
            np.testing.assert_array_equal(mine[key], theirs[key], err_msg=key)


def test_exports_say_what_the_files_cannot_hold(dataset, tmp_path):
    table = channel_table(dataset.inventory)
    moved = pd.concat([table, table[:1].assign(latitude=1.0, time_min="2030-01-01")])
    with pytest.raises(ValueError, match=r"XX\.S000\.\.HHZ has several positions"):
        io.write_stations(moved, tmp_path / "x")
    delays = [("S001", "P", 0.1), ("S001", "S", 0.1)]
    io.write_delays(delays, table, tmp_path / "x.del")
    back = io.read_delays(tmp_path / "x.del")
    assert (back["network"][0], back["station"][0], back["delay"][0]) == (
        "XX",
        "S001",
        0.1,
    )
    with pytest.raises(ValueError, match=r"one delay for P and S, XX\.S001 has"):
        io.write_delays(delays[:1], table, tmp_path / "x")
    with pytest.raises(ValueError, match="phase: must"):
        io.write_crh(dataset.model, tmp_path / "x", phase="Q")


def test_delays_of_a_table(dataset):
    """Other columns are left alone; ``delay`` beside one of a phase is an
    error."""
    table = pd.DataFrame({"network": ["XX"], "station": ["S001"], "elevation": [3.0]})
    both = table.assign(p_delay=0.1, s_delay=0.2)
    want = {("XX.S001", "P"): 0.1, ("XX.S001", "S"): 0.2}
    assert _catalog.check_delays(both) == want
    for column in ("p_delay", "s_delay"):
        mixed = table.assign(delay=0.1, **{column: 0.5})
        with pytest.raises(ValueError, match=f"for P and S, and there is {column} too"):
            locate(dataset.catalog, dataset.inventory, dataset.model, delays=mixed)
    with pytest.raises(ValueError, match="p_delay"):
        locate(dataset.catalog, dataset.inventory, dataset.model, delays=table)
