"""The ObsPy-level API against synthetic truth."""

from __future__ import annotations

import inspect
import math
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import pyarrow as pa
import pytest
from hypoinverse_helpers import EVENTS, TIGHT, exact_picks, layered
from obspy import UTCDateTime
from obspy.core.event import Pick, WaveformStreamID
from obspy.geodetics import gps2dist_azimuth
from shared import (
    doc_sections,
    make_synthetic,
    parameter_entries,
    run_with_threads,
    written,
)

import seis.locate.hypoinverse as hp
from seis.core import tables as T
from seis.core import to_obspy, velocity
from seis.core.geo import metres_to_degrees
from seis.core.traveltime import first_arrival
from seis.locate.hypoinverse import (
    DEFAULTS,
    HYPOINVERSE_DEFAULTS,
    STATUS,
    CrustModel,
    io,
    layered_model,
    locate,
    locate_arrays,
    weight_code,
)
from seis.warnings import (
    DuplicatePickWarning,
    LocalMinimumWarning,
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
        cat = locate(dataset.catalog, dataset.inventory, dataset.model)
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
        use_catalog_trial=False,
    )
    for event in fixed:
        origin = event.preferred_origin()
        assert origin.depth == pytest.approx(9000.0, abs=1.0)
        assert origin.depth_type == "operator assigned"
        texts = [c.text for c in origin.comments]
        assert "Hypoinverse remark: - (depth fixed or a parameter unresolved)" in texts
    assert set(hp.origin_table(fixed)["remark"]) == {"-"}
    legacy = locate(cat, dataset.inventory, dataset.model, legacy_hypoinverse141=True)
    default = locate(cat, dataset.inventory, dataset.model)
    for a, b in zip(legacy, default, strict=True):
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert oa.latitude != ob.latitude
        assert horizontal(oa, ob) < 50.0
        # Integer azimuths in legacy mode.
        assert all(float(x.azimuth).is_integer() for x in oa.arrivals)
    # Settings reach the locator: without weights nothing is located.
    with pytest.warns(LocationFailedWarning, match=r"2 event\(s\) not located"):
        none = locate(
            cat, dataset.inventory, dataset.model, code_weights=[0.0, 0.0, 0.0, 0.0]
        )
    assert all(len(ev.origins) == 1 for ev in none)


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
    cat = locate(dataset.catalog[:1], pd.DataFrame(stations), dataset.model)
    (row,) = hp.origin_table(cat).itertuples()
    assert row.depth_datum == 500.0
    assert row.depth == pytest.approx(row.model_depth - 500.0, abs=0.002)


def test_events_that_cannot_be_located_warn(dataset):
    cat = to_obspy(dataset.catalog[:3])
    cat[1].picks = cat[1].picks[:3]
    cat[2].picks = []
    with pytest.warns(LocationFailedWarning, match=r"2 event\(s\) not located") as rec:
        out = locate(cat, dataset.inventory, dataset.model)
    assert len(rec) == 1
    assert issubclass(rec[0].category, SeisWarning)
    message = str(rec[0].message)
    assert f"{cat[1].resource_id} (not enough usable readings)" in message
    assert str(cat[2].resource_id) in message
    assert out[0].preferred_origin().method_id is not None
    assert len(out[1].origins) == len(out[2].origins) == 1


def test_missing_stations_and_duplicate_picks_warn(dataset):
    cat = to_obspy(dataset.catalog[:1])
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
        out = locate(cat, dataset.inventory, dataset.model)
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
    cat = to_obspy(dataset.catalog[:1])
    origin = cat[0].preferred_origin()
    # A catalog depth above the model top means "no trial depth"; the event
    # is still located.
    origin.depth = -2000.0
    out = locate(cat, dataset.inventory, dataset.model)
    truth = dataset.truth.iloc[0]
    assert horizontal(out[0].preferred_origin(), truth) < 10.0
    # Without catalog origins the trial origin time is the earliest pick.
    cat[0].origins = []
    cat[0].preferred_origin_id = None
    out = locate(cat, dataset.inventory, dataset.model)
    assert horizontal(out[0].preferred_origin(), truth) < 10.0


def test_free_trial_depths_near_a_layer_top_do_not_trap():
    """From a source on a layer top, or close to one, few rays to a wide
    network have a depth derivative, and Hypoinverse's depths then stay near
    the trial depth. A free trial depth within 200 m of a layer top starts
    500 m below it, in the default mode."""
    top = 5000.0  # the default trial depth
    vp = np.array([5000.0, 6000.0, 6600.0, 8000.0])
    model = velocity.layered_model([0.0, top, 15000.0, 30000.0], vp, vp / 1.75)
    data = make_synthetic(
        model=model,
        n_events=40,
        n_stations=20,
        station_radius=60000.0,
        depth_range=(1000.0, 20000.0),
        seed=5,
    )
    truth = data.truth["depth"].to_numpy(float)

    def depths(catalog=data.catalog, **kw):
        out = hp.locate(catalog, data.inventory, model, **kw)
        return hp.origin_table(out)["depth"].to_numpy(float)

    def far(*args, **kw):
        return np.mean(np.abs(depths(*args, **kw) - truth) > 1000.0)

    below = depths(use_catalog_trial=False, trial_depth=top + 500.0)
    for trial in (top - 200.0, top - 10.0, top, top + 10.0, top + 200.0):
        got = depths(use_catalog_trial=False, trial_depth=trial)
        np.testing.assert_array_equal(got, below, err_msg=str(trial))
    assert np.mean(np.abs(below - truth) > 1000.0) == 0
    legacy = far(use_catalog_trial=False, legacy_hypoinverse141=True)
    assert legacy > 0.3  # trapped, as in the original
    # a depth of the event's own origin is such a trial too
    own = to_obspy(data.catalog)
    for event in own:
        event.preferred_origin().depth = top
    assert far(own) == 0
    # a fixed depth stays where it is
    fixed = depths(use_catalog_trial=False, trial_depth=top, fix_depth=True)
    np.testing.assert_allclose(fixed, top, atol=1e-6)


@pytest.mark.parametrize(("elevation", "depth"), [(0.0, 0.0), (500.0, -510.0)])
def test_a_fixed_depth_above_the_model_is_held_at_its_top(dataset, elevation, depth):
    """A blast on the ground. (Before, it was held at the trial depth, 5 km below
    the top.) A free depth starts there, as 0 often means unknown."""
    tables = T.to_tables(dataset.catalog)
    stations = station_table(dataset, lambda k: elevation)

    def located(depth, **kw):
        catalog = tables.replace(origins=tables.origins.assign(depth=depth))
        out = hp.locate(catalog, stations, dataset.model, **kw)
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
    model = velocity.layered_model(
        [0.0, 5000.0, 5500.0, 18000.0, 32000.0], vp, vp / 1.75
    )
    data = make_synthetic(
        model=model,
        n_events=200,
        n_stations=20,
        station_radius=60000.0,
        depth_range=(1000.0, 20000.0),
        seed=5,
    )

    def depths(**kw):
        out = hp.locate(
            data.catalog, data.inventory, model, use_catalog_trial=False, **kw
        )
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
    model = velocity.layered_model([0.0, 5000.0, 25000.0], vp, vs)
    data = make_synthetic(model=model, n_events=2, n_stations=12, seed=3)
    both = to_obspy(data.catalog)
    event = both[0]
    event.picks = [p for p in event.picks if p.phase_hint != "S"]
    kept = {p.resource_id for p in event.picks}
    for origin in event.origins:
        origin.arrivals = [a for a in origin.arrivals if a.pick_id in kept]
    kw = dict(use_catalog_trial=False, trial_depth=5000.0)
    among = hp.origin_table(hp.locate(both, data.inventory, model, **kw))
    alone = hp.origin_table(hp.locate(both[:1], data.inventory, model, **kw))
    assert among["depth"].iloc[0] == alone["depth"].iloc[0]


def test_locate_arrays_with_trials_and_fixes():
    model = layered()
    data = exact_picks(model, EVENTS)
    n = len(EVENTS)
    out = locate_arrays(
        **data,
        p_model=model,
        **TIGHT,
        trial_latitude=[EVENTS[0][0], np.nan, EVENTS[2][0] + 0.01],
        trial_longitude=[EVENTS[0][1], np.nan, EVENTS[2][1]],
        trial_model_depth=[8000.0, np.nan, 3000.0],
        trial_origin_time=[np.nan] * n,
        trial_fix=[1, 0, 2],
    )
    np.testing.assert_array_equal(out["status"], [0, 0, 0])
    # text as pyarrow strings, as in every array result (finding 29)
    for key in ("remark", "quality"):
        assert isinstance(out[key], pa.Array) and pa.types.is_large_string(
            out[key].type
        )
    assert out["remark"].tolist() == ["-", " ", "X"]
    assert out["quality"].tolist() == ["B", "A", "C"]
    assert out["model_depth"][0] == pytest.approx(8000.0)
    assert out["latitude"][2] == pytest.approx(EVENTS[2][0] + 0.01)
    assert out["latitude"][1] == pytest.approx(EVENTS[1][0], abs=1e-5)
    assert out["covariance"].shape == (n, 4, 4)
    assert out["error_axis_length"].shape == (n, 3)
    assert len(out["pick_residual"]) == len(data["pick_time"])
    with pytest.raises(ValueError, match="all of trial_latitude"):
        locate_arrays(**data, p_model=model, trial_latitude=[0.0] * n)


def test_max_iterations_is_not_a_cap():
    """No stop before both weighting starts pass; past the limit, remark '#'."""
    model = layered()
    data = exact_picks(model, EVENTS)
    n = len(EVENTS)
    for kwargs, iterations in (
        ({}, 5),  # weighting starts at iteration 4
        (
            {
                "distance_weighting": (1, 50000.0, 1.0, 3.0),
                "residual_weighting": (1, 0.16, 1.5, 3.0),
            },
            2,
        ),
    ):
        out = locate_arrays(**data, p_model=model, max_iterations=1, **kwargs)
        np.testing.assert_array_equal(out["iterations"], [iterations] * n)
        assert out["remark"].tolist() == ["#"] * n
    out = locate_arrays(**data, p_model=model)
    assert (out["iterations"] < 20).all()
    assert out["remark"].tolist() == [" "] * n


def test_s_models_and_delays():
    model = layered()
    data = exact_picks(model, EVENTS[:1], vp_vs_ratio=1.8)
    out = locate_arrays(**data, p_model=model, vp_vs_ratio=1.8, **TIGHT)
    assert np.abs(out["pick_residual"]).max() < 1e-3
    p = model.parameters()
    s_model = CrustModel.layered(p["velocity"] / 1.8, p["top"])
    same = locate_arrays(**data, p_model=model, s_model=s_model, **TIGHT)
    np.testing.assert_allclose(same["pick_residual"], out["pick_residual"], atol=1e-6)
    delayed = locate_arrays(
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


def test_helpers(dataset):
    assert STATUS[0] == "located"
    assert weight_code(float("nan"), (0.1, 0.2)) == 0
    assert weight_code(0.15, (0.1, 0.2)) == 1
    assert weight_code(1.0, (0.1, 0.2)) == 4
    assert DEFAULTS["trial_depth"] is None  # an event's own depth, else 5000 m
    assert HYPOINVERSE_DEFAULTS["trial_depth"] == 7000.0
    assert "use_catalog_trial" not in HYPOINVERSE_DEFAULTS
    # The preset passes as keywords to both layers; there is no switch.
    for function in (locate, locate_arrays):
        assert set(HYPOINVERSE_DEFAULTS) <= set(inspect.signature(function).parameters)
        assert "hypoinverse_defaults" not in inspect.signature(function).parameters
    m = layered_model(dataset.model, "s")
    np.testing.assert_allclose(m.parameters()["velocity"], dataset.model.vs)
    with pytest.raises(ValueError, match="wave"):
        layered_model(dataset.model, "X")
    with pytest.raises(ValueError, match="one-dimensional"):
        locate_arrays(np.zeros((2, 2)), [0.0], [0.0], [0], [], [], [], [], p_model=m)


def test_time_scale_is_preserved():
    model = layered()
    data = exact_picks(model, EVENTS[:1])
    out = locate_arrays(**data, p_model=model, **TIGHT)
    t0 = EVENTS[0][3]
    assert UTCDateTime(out["origin_time"][0]) - UTCDateTime(t0) == pytest.approx(
        0, abs=1e-3
    )


def test_singular_values_are_of_hypoinverse_scaled_derivatives():
    """`singular_values` are those of Hypoinverse's weighted derivative
    matrix, rebuilt here: an origin-time column of weights (no unit) and
    spatial columns in s/km. No SI unit applies (Conventions, Known
    departures), so they must not be rescaled."""
    model = layered()
    data = exact_picks(model, EVENTS[:1])
    p = data["pick_phase"] == 0
    for key in ("pick_station", "pick_phase", "pick_time", "pick_weight_code"):
        data[key] = data[key][p]
    data["event_offsets"] = np.array([0, p.sum()])
    out = locate_arrays(**data, p_model=model, **TIGHT)
    assert out["status"].tolist() == [0]
    ray = model.ray(
        out["pick_distance"],
        np.full(p.sum(), out["model_depth"][0]),
        data["station_elevation"][data["pick_station"]],
    )
    w, az = out["pick_weight"], np.radians(out["pick_azimuth"])
    dtdr, dtdz = 1000.0 * ray["dtdr"], 1000.0 * ray["dtdz"]  # s/km
    a = np.column_stack([w, -dtdr * np.cos(az) * w, -dtdr * np.sin(az) * w, dtdz * w])
    s = out["singular_values"][0]
    assert np.count_nonzero(s) == 4  # depth solved for
    np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=1e-9)
    # `eigtol` is on the same scale: only singular values above it count
    assert out["n_free"].tolist() == [4]
    for n in (3, 2, 1):
        cut = float(np.sqrt(s[n - 1] * s[n]))
        assert s[n] < cut < s[n - 1]
        few = locate_arrays(**data, p_model=model, **{**TIGHT, "eigtol": cut})
        kept = few["singular_values"][0] > cut
        assert few["n_free"].tolist() == [np.count_nonzero(kept)]
        assert few["n_free"][0] < 4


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
        first = locate(dataset.catalog[:3], stations, dataset.model)
        fixed = locate(first, stations, dataset.model, fix_depth=True)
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
        out = locate(cat, dataset.inventory, dataset.model, **kw)
        return hp.origin_table(out)[column].to_numpy()

    held = depths("model_depth", trial_depth=8000.0, fix_depth=True)
    np.testing.assert_array_equal(held, 8000.0)
    # without iterations a location stays near its start
    own = depths(max_iterations=0)
    given = depths(max_iterations=0, trial_depth=30000.0)
    assert (np.abs(given - own) > 1000.0).all()


def test_picks_of_a_large_uncertainty_are_counted(dataset):
    """They get code 4, which Hypoinverse does not use."""
    cat = T.to_tables(dataset.catalog[:1])
    is_s = (cat.picks["phase_hint"].astype(str) == "S").to_numpy()
    picks = cat.picks.assign(uncertainty=np.where(is_s, 0.5, 0.05))
    rule = r"not used, as their uncertainty is over .* weight_thresholds \(0.4 s\)"
    with pytest.warns(PickSkippedWarning, match=f"^{is_s.sum()} pick.*{rule}"):
        one = locate(cat.replace(picks=picks), dataset.inventory, dataset.model)
    limits = pd.Series(DEFAULTS["weight_thresholds"])
    with pytest.warns(PickSkippedWarning, match=rule):
        two = locate(
            cat.replace(picks=picks),
            dataset.inventory,
            dataset.model,
            weight_thresholds=limits,
        )
    assert one.origins["depth"].tolist() == two.origins["depth"].tolist()


def test_depth_datum_counts_each_site_once(dataset):
    # Different elevations per station; the P (HHZ) and S (HHE) channels of
    # a station are one site, so the datum is the mean of the 5 closest
    # stations, not of fewer stations counted twice.
    elevation = {k: 37.0 * k + 11.0 for k in range(16)}
    stations = station_table(dataset, lambda k: elevation[k])
    out = locate(dataset.catalog[:2], stations, dataset.model)
    table = hp.origin_table(out)
    for event, row in zip(out, table.itertuples(), strict=True):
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
    cat = to_obspy(dataset.catalog[:1])
    event = cat[0]
    late = event.picks[-2]  # the only P pick of its station
    assert late.phase_hint == "P"
    late.time += 700.0
    timeless = Pick(
        phase_hint="S", waveform_id=WaveformStreamID("XX", "S001", "", "HHN")
    )
    event.picks.append(timeless)
    with pytest.warns(PickSkippedWarning) as rec:
        out = locate(cat, dataset.inventory, dataset.model)
    messages = sorted(str(r.message) for r in rec)
    assert len(messages) == 2
    assert messages[0].startswith("1 pick(s) more than 6 minutes")
    assert str(late.resource_id) in messages[0]
    assert messages[1].startswith("1 pick(s) without a time")
    assert f"{timeless.resource_id} (no time)" in messages[1]
    origin = out[0].preferred_origin()
    assert len(origin.arrivals) == 31
    assert horizontal(origin, dataset.truth.iloc[0]) < 10.0


def test_zero_epicenter_and_stopped_far(dataset):
    cat = to_obspy(dataset.catalog[:2])
    for event in cat:
        event.preferred_origin().latitude = 0.0
        event.preferred_origin().longitude = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = locate(cat, dataset.inventory, dataset.model)
    for event, truth in zip(out, dataset.truth[:2].itertuples(), strict=True):
        assert horizontal(event.preferred_origin(), truth) < 10.0
    with pytest.warns(LocationFailedWarning, match=r"2 event\(s\).*d2far"):
        far = locate(
            dataset.catalog[:2], dataset.inventory, dataset.model, d2far=1000.0
        )
    assert all(len(ev.origins) == 1 for ev in far)
    with pytest.warns(LocationFailedWarning, match="fewer weighted readings"):
        few = locate(
            dataset.catalog[:1], dataset.inventory, dataset.model, min_picks=50
        )
    assert len(few[0].origins) == 1


def test_values_against_the_truth(dataset):
    # Oracle-free checks of signs and units: residuals are observed minus
    # calculated, takeoff angles are from the downward vertical, distances
    # are in degrees and errors in m.
    cat = to_obspy(dataset.catalog[:1])
    late = next(p for p in cat[0].picks if p.phase_hint == "P")
    late.time += 0.3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = locate(
            cat,
            dataset.inventory,
            dataset.model,
            residual_weighting=(99, 0.16, 1.5, 3.0),
        )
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


def test_keywords(dataset):
    cat = dataset.catalog[:1]
    for key, value, hint in [
        ("commands", ["DIS 4 50 1 3"], r"distance_weighting=\(4, 50000, 1, 3\)"),
        ("workdir", "x", "in memory"),
        ("timeout", 1.0, "no program"),
        ("nope", 1, "unexpected keyword argument 'nope'"),
    ]:
        with pytest.raises(TypeError, match=hint):
            locate(cat, dataset.inventory, dataset.model, **{key: value})
    with pytest.raises(ValueError, match="trial"):
        locate(cat, dataset.inventory, dataset.model, trial_depth=-1000.0)
    with pytest.raises(ValueError, match="distance_weighting"):
        locate(cat, dataset.inventory, dataset.model, distance_weighting=(1, 2))
    # Every setting of DEFAULTS is a keyword; passing the defaults changes
    # nothing (vp_vs_ratio and s_offset apply to CrustModel models).
    settings = dict(DEFAULTS)
    p_model = layered_model(dataset.model, "P")
    for model, keep in ((dataset.model, False), (p_model, True)):
        given = {
            k: v
            for k, v in settings.items()
            if keep or k not in ("vp_vs_ratio", "s_offset")
        }
        a = locate(cat, dataset.inventory, model, **given)
        b = locate(cat, dataset.inventory, model)
        oa, ob = a[0].preferred_origin(), b[0].preferred_origin()
        assert (oa.latitude, oa.longitude, oa.depth) == (
            ob.latitude,
            ob.longitude,
            ob.depth,
        )


def test_crust_models(dataset):
    cat = dataset.catalog[:1]
    base = locate(cat, dataset.inventory, dataset.model)[0].preferred_origin()
    p, s = layered_model(dataset.model, "P"), layered_model(dataset.model, "S")
    crh = io.read_crh(text=written(io.write_crh, "P", p))
    for kwargs in [
        dict(velocity_model=p, s_velocity_model=s),
        dict(velocity_model=crh, s_velocity_model=s),
        dict(
            velocity_model=p,
            vp_vs_ratio=float(
                np.mean(dataset.model.vp.values / dataset.model.vs.values)
            ),
            s_offset=0.0,
        ),
    ]:
        origin = locate(cat, dataset.inventory, **kwargs)[0].preferred_origin()
        assert horizontal(origin, base) < 50.0
        assert origin.depth == pytest.approx(base.depth, abs=100.0)
    with pytest.raises(ValueError, match="own S velocities"):
        locate(cat, dataset.inventory, dataset.model, vp_vs_ratio=1.7)
    with pytest.raises(TypeError, match="velocity_model: must be"):
        locate(cat, dataset.inventory, 1)
    # S velocities are only needed for S picks.
    m = dataset.model
    slow = velocity.layered_model(m.depth, m.vp, np.full(len(m.vp), 0.5))  # < 1 m/s
    p_only = cat.substitute(
        cat[0], cat[0].replace(picks=[p for p in cat[0].picks if p.phase_hint == "P"])
    )
    origin = locate(p_only, dataset.inventory, slow)[0].preferred_origin()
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


@pytest.mark.parametrize("keyword", ["velocity_model", "s_velocity_model"])
def test_a_3d_velocity_model_is_refused(dataset, keyword):
    """Hypoinverse takes 1D models only and names the alternative."""
    grid = velocity.layered_to_grid(
        dataset.model,
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
    )
    models = {"velocity_model": dataset.model, keyword: grid}
    match = (
        "Hypoinverse supports 1D velocity models only; .*seis.locate.nonlinloc.locate"
    )
    with pytest.raises(ValueError, match=match):
        locate(dataset.catalog, dataset.inventory, **models)


def test_origin_table(dataset, tmp_path):
    cat = locate(dataset.catalog[:3], dataset.inventory, dataset.model)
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
        (T.to_pydantic(cat), 3),
        (obspy.read_events(str(path)), 3),
        (cat[0], 1),
    ):
        again = hp.origin_table(other)
        pd.testing.assert_frame_equal(again[columns], table[columns].iloc[:n])
    # An event whose preferred origin is another, unreadable one keeps its
    # Hypoinverse origin in the table.
    odd = to_obspy(cat)
    old = odd[0].origins[0]
    old.time = UTCDateTime(1500, 1, 1)
    odd[0].preferred_origin_id = old.resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(hp.origin_table(odd)) == 3
    # Origins of other methods are left out.
    assert hp.origin_table(dataset.catalog).empty
    both = locate(cat, dataset.inventory, dataset.model, max_iterations=0)
    assert len(hp.origin_table(both)) == 6
    assert hp.origin_table(both)["preferred"].sum() == 3


def test_origin_table_reads_older_and_missing_comments(dataset):
    cat = locate(dataset.catalog[:3], dataset.inventory, dataset.model)
    tables = T.to_tables(cat)
    origins = tables.origins.copy()
    rows = np.flatnonzero(origins["method_id"].str.endswith("/hypoinverse"))
    # Earlier seis wrote the model depth in km to 0.01 km and the datum to 1 m;
    # without comments the columns are missing.
    origins.at[rows[0], "comments"] = (
        "Hypoinverse model depth 2.45 km, depth datum 710 m",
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
    # The codes locate_arrays gives (Remark::code in the crate).
    assert set(hp.REMARKS) == set(" #-XO")
    assert hp.REMARKS["X"].startswith("hypocenter fixed")
    assert hp.REMARKS["O"].startswith("origin time fixed")


def test_depth_type_is_operator_assigned_only_where_held(dataset):
    # With max_iterations=0 the first step solves for depth too (as the
    # original does with CON 0), so a fixed depth can move: not held.
    kw = dict(fix_depth=True, use_catalog_trial=False, trial_depth=9000.0)
    held = hp.origin_table(
        locate(dataset.catalog[:2], dataset.inventory, dataset.model, **kw)
    )
    moved = hp.origin_table(
        locate(
            dataset.catalog[:2],
            dataset.inventory,
            dataset.model,
            max_iterations=0,
            **kw,
        )
    )
    assert (held["model_depth"] == 9000.0).all()
    assert (held["depth_type"] == "operator assigned").all()
    assert (moved["model_depth"] != 9000.0).all()
    assert (moved["depth_type"] == "from location").all()


def _delayed(catalog, delays):
    """``catalog`` with each pick later by its station and phase's delay."""
    events = []
    for event in catalog:
        picks = [
            p.replace(
                time=p.time
                + delays.get((p.waveform_id.station_code, p.phase_hint), 0.0)
            )
            for p in event.picks
        ]
        events.append(event.replace(picks=picks))
    return catalog.replace(events=events)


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
        plain = locate(dataset.catalog, dataset.inventory, dataset.model)
        corrected = locate(late, dataset.inventory, dataset.model, delays=entries)
        biased = locate(late, dataset.inventory, dataset.model)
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
    )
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
    assert DEFAULTS["delays"] == ()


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
    cat = to_obspy(dataset.catalog)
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
        locate(cat[:1], inv, dataset.model, delays=[("XY.S001", "P", 0.25)])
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
    cat = to_obspy(dataset.catalog)
    cat[0].picks = [p for p in cat[0].picks if p.waveform_id.station_code != "S000"]
    locate(cat[:1], dataset.inventory, dataset.model, delays=[("S000", "P", 0.1)])


def other_minimum(catalog, data, **kw) -> list[str]:
    """The messages of the `LocalMinimumWarning` of a location."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hp.locate(catalog, data.inventory, data.model, **kw)
    return [str(w.message) for w in caught if w.category is LocalMinimumWarning]


def shallow_events(n_events: int):
    """Events at depths of 20 to 300 m, for which the usual start is a bad one."""
    vp = np.array([4500.0, 5600.0, 6100.0, 6700.0, 7900.0])
    tops = [0.0, 3000.0, 10000.0, 20000.0, 32000.0]
    return make_synthetic(
        n_events=n_events,
        n_stations=14,
        model=velocity.layered_model(tops, vp, vp / 1.75),
        station_radius=60000.0,
        depth_range=(20.0, 300.0),
        pick_noise=0.03,
        seed=5,
    )


def test_shallow_events_at_a_wrong_depth_warn():
    """From the default start, Hypoinverse leaves shallow earthquakes
    kilometres too deep, with small uncertainties, at an RMS that another start
    improves clearly: one warning names them. Starts that find them give none."""
    data = shallow_events(8)
    truth = data.truth.set_index("event_id")["depth"]
    with pytest.warns(LocalMinimumWarning) as caught:
        table = hp.origin_table(
            hp.locate(data.catalog, data.inventory, data.model, use_catalog_trial=False)
        ).set_index("event_id")
    wrong = table.index[(table["depth"] - truth).abs() > 2000.0]
    assert len(wrong) >= 5
    assert (table.loc[wrong, "depth_uncertainty"] < 1500.0).all()
    (message,) = [str(w.message) for w in caught if w.category is LocalMinimumWarning]
    assert message.startswith(f"{len(wrong)} event(s) for which another start")
    assert "the lower RMS need not be the right one" in message

    starts = dict(use_catalog_trial=False, trial_depth=[500.0, 5000.0, 12000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = hp.origin_table(
            hp.locate(data.catalog, data.inventory, data.model, **starts)
        ).set_index("event_id")
    assert (good["depth"] - truth).abs().max() < 300.0
    for i in wrong:  # both depths and their RMS
        said = message.partition(f"{i} (")[2].partition(")")[0]
        given, other = (
            f"{t.at[i, 'depth']:.0f} m, RMS {t.at[i, 'standard_error']:.2g} s"
            for t in (table, good)
        )
        assert said == f"given {given}; other {other}"
    # a depth that is held, or a location without iterations, has no start
    held = dict(trial_depth=8000.0, fix_depth=True)
    assert other_minimum(data.catalog, data, **held) == []
    assert other_minimum(data.catalog, data, max_iterations=0) == []


MINIMUM_SCRIPT = """
import pickle, sys, warnings
import seis.locate.hypoinverse as hp
from seis.warnings import LocalMinimumWarning
from seis.core import to_tables
from shared import make_synthetic
from test_hypoinverse_api import shallow_events

def run(data, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = to_tables(hp.locate(data.catalog, data.inventory, data.model, **kw))
    tables = {n: getattr(out, n) for n in ("events", "origins", "picks", "arrivals")}
    # repr gives every bit of a float; the ids of a run are random
    columns = {f"{n}.{c}": repr(t[c].to_list()) for n, t in tables.items() for c in t}
    for name in ("events.preferred_origin_id", "origins.resource_id",
                 "origins.creation_time", "arrivals.origin_id",
                 "arrivals.resource_id", "arrivals.creation_time"):
        del columns[name]
    return columns, [w.category is LocalMinimumWarning for w in caught]

check, results = hp.core._warn_other_minimum, []
for data in (shallow_events(8), make_synthetic(n_events=12, pick_noise=0.05, seed=8)):
    for kw in ({}, {"use_catalog_trial": False}):
        hp.core._warn_other_minimum = check
        on = run(data, **kw)
        hp.core._warn_other_minimum = lambda *args: None
        results.append((on, run(data, **kw)))
sys.stdout.buffer.write(pickle.dumps(results))
"""


def test_the_second_starts_change_no_result():
    """Every value of the located tables (but the random ids and the times of
    creation) is the same bit for bit with the check and without it, where it
    warns and where it does not, on one thread and on the default number."""
    here = Path(__file__).parent
    one, _ = run_with_threads(
        MINIMUM_SCRIPT, threads=("1", None), path=[here, here.parent]
    )
    for (with_check, warned), (without, silent) in one:
        assert with_check == without
        assert "nan" not in with_check["origins.depth"]
        assert silent == []
        assert warned in ([], [True])
    assert [len(on[1]) for on, _ in one][1:] == [1, 0, 0]


def test_a_start_that_stops_far_from_the_stations_is_no_other_minimum():
    """`locate()` would refuse it, so the warning does not name it."""
    data = shallow_events(120)
    event = data.catalog[110:111]  # a warning lists 20 events at most
    kw = dict(use_catalog_trial=False)
    (anywhere,) = other_minimum(event, data, **kw)
    assert "event/110 (" in anywhere
    with warnings.catch_warnings():  # located all the same, so no other warning
        warnings.simplefilter("error")
        hp.locate(event, data.inventory, data.model, d2far=15000.0, **kw)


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
    """Whatever the kind of the model, for P and for S, and from arrays too."""
    model = KM_MODELS[kind]()
    assert model.kind == kind
    good, data = layered(), exact_picks(layered(), EVENTS[:1])
    rule = r"must be in m/s, got at most 6 \(km/s\?\)"
    catalog, stations = dataset.catalog, dataset.inventory
    with pytest.raises(ValueError, match=f"^velocity_model: {rule}"):
        locate(catalog, stations, model)
    with pytest.raises(ValueError, match=f"^s_velocity_model: {rule}"):
        locate(catalog, stations, good, s_velocity_model=model)
    with pytest.raises(ValueError, match=f"^p_model: {rule}"):
        locate_arrays(**data, p_model=model)
    with pytest.raises(ValueError, match=f"^s_model: {rule}"):
        locate_arrays(**data, p_model=good, s_model=model)


def test_the_check_of_the_units_copies_no_table(monkeypatch):
    """It reads the fastest velocity alone: `CrustModel.parameters()` copies
    every travel time of a table."""

    class Model:
        _fastest = 6000.0

    monkeypatch.setattr(hp.core, "CrustModel", Model)
    model = Model()
    assert hp.core._models(model, None, None, None) == (model, {})


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_well_located_events_have_no_other_minimum(noise):
    data = make_synthetic(n_events=40, pick_noise=noise, seed=8)
    assert other_minimum(data.catalog, data) == []
    assert other_minimum(data.catalog, data, use_catalog_trial=False) == []


def test_a_gradient_model_has_second_starts_too(monkeypatch):
    """The second starts lie below the model's top, wherever it is."""
    data = make_synthetic(n_events=3, seed=8)
    model = CrustModel.linear_gradient(5500.0, 0.05, reference_elevation=-2000.0)
    starts, engine = [], hp.core._hyp.locate

    def record(*args, **kw):
        starts.append(kw["trial_depths"])
        return engine(*args, **kw)

    monkeypatch.setattr(hp.core._hyp, "locate", record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = hp.locate(data.catalog, data.inventory, model, trial_depth=9000.0)
    assert len(hp.origin_table(out)) == 3
    top = model.min_depth
    assert starts == [[9000.0], [top + 500.0], [top + 12000.0]] and top != 0.0
