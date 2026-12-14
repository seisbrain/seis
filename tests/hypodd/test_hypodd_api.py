"""The ObsPy-level API of :mod:`aseis.hypodd` against synthetic truth."""

from __future__ import annotations

import inspect
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import SMALL, exact_dataset, relative
from obspy import Catalog, UTCDateTime
from obspy.core.event import Event, Origin

import aseis.hypodd as hypodd
from aseis.core.relative import DT_COLUMNS
from aseis.core.relative import catalog_differential_times as core_dt
from aseis.core.stations import station_table
from aseis.core.velocity import VelocityModel


@pytest.fixture
def dataset():
    return exact_dataset()


#: Iterations without residual cutoffs (whose MAD-based thresholds are
#: tiny for exact data).
PLAIN = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0]]
#: The same with light LSQR damping.
DAMPED = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 1]]
#: ph2dt parameters for the small catalogs.
PH = dict(min_links=2, min_observations=4, max_distance=200.0)


def test_relocation_recovers_relative_locations(dataset):
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, iterations=PLAIN, **SMALL
    )
    h0, z0 = relative(dataset.catalog, dataset.truth)
    h, z = relative(out, dataset.truth)
    # The catalog starts kilometres off; exact picks bring the relative
    # locations to within tens of metres. SVD holds the cluster centroid
    # at the catalog's, 440 m from the true one, which bends the rays and
    # biases the relative locations (LSQR, unconstrained, recovers them to
    # 1 cm below). Measured 48.56 m and 51.46 m; caps 1.3 x.
    assert h0.max() > 1500 and np.abs(z0).max() > 1500
    assert h.max() < 63.2 and np.abs(z).max() < 67, (h, z)
    # The default iterations cut data by their residuals: still a tenfold
    # improvement (measured 34.98 m and 140.13 m; caps 1.3 x).
    default = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    h, z = relative(default, dataset.truth)
    assert h.max() < 45.5 and np.abs(z).max() < 182.2, (h, z)
    for event, original in zip(out, dataset.catalog, strict=True):
        origin = event.preferred_origin()
        assert str(origin.method_id) == "smi:local/aseis/method/hypodd"
        assert origin.depth_type == "from location"
        assert "HypoDD cluster 1;" in origin.comments[0].text
        # SVD (the default for small catalogs) gives errors.
        assert origin.origin_uncertainty.max_horizontal_uncertainty > 0
        assert origin.depth_errors.uncertainty > 0
        assert origin.time_errors.uncertainty > 0
        assert len(event.origins) == len(original.origins) + 1
    # The input catalog is unchanged.
    assert all(len(e.origins) == 1 for e in dataset.catalog)


def test_lsqr_has_no_errors_unless_asked(dataset):
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, solver="lsqr", **SMALL
    )
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty is None and origin.depth_errors.uncertainty is None
    out = hypodd.relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
        lsqr_errors=True,
        iterations=DAMPED,
        **SMALL,
    )
    assert out[0].preferred_origin().depth_errors.uncertainty > 0
    # LSQR moves the centroid too, and recovers the relative locations
    # (measured 0.0120 m and 0.0083 m; caps 1.3 x).
    h, z = relative(out, dataset.truth)
    assert h.max() < 0.0156 and np.abs(z).max() < 0.0108, (h, z)


def test_differential_times_match_the_core_table(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    assert list(dt.columns[: len(DT_COLUMNS)]) == DT_COLUMNS
    assert len(dt) > 1000
    assert set(dt["phase"]) == {"P", "S"}
    np.testing.assert_allclose(dt["dt"], dt["travel_time_1"] - dt["travel_time_2"])
    # Every row is a pair the core helper also forms, with the same time.
    core = core_dt(dataset.catalog, max_separation_km=100.0)
    key = ["event_id_1", "event_id_2", "network", "station", "phase"]
    swapped = core.rename(
        columns={"event_id_1": "event_id_2", "event_id_2": "event_id_1"}
    )
    swapped["dt"] = -swapped["dt"]
    both = pd.concat([core, swapped])
    merged = dt.merge(both, on=key, suffixes=("", "_core"))
    assert len(merged) == len(dt)
    # The core helper rounds times to microseconds; obsplus keeps the ns.
    np.testing.assert_allclose(merged["dt"], merged["dt_core"], rtol=0, atol=2e-6)
    # Pick ids point at the picks of the right events and stations.
    picks = {
        str(p.resource_id): (str(e.resource_id), p.waveform_id.station_code)
        for e in dataset.catalog
        for p in e.picks
    }
    for row in dt.head(50).itertuples(index=False):
        assert picks[row.pick_id_1] == (row.event_id_1, row.station)
        assert picks[row.pick_id_2] == (row.event_id_2, row.station)


def test_given_catalog_and_cross_correlation_times(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    # Exact differential times as cross-correlation data.
    cc = dt[DT_COLUMNS].copy()
    cc["weight"] = 0.9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            cross_dt=cc,
            use_catalog=False,
            min_obs_cc=4,
            iterations=[[10, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
        )
        b = hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            catalog_dt=dt[DT_COLUMNS],
            cross_dt=cc,
            min_obs_ct=4,
            min_obs_cc=4,
            iterations=[[10, 1.0, 0.5, -9, -9, 1.0, 0.5, -9, -9, 0]],
        )
    for out in (a, b):
        # SVD, as in test_relocation_recovers_relative_locations.
        h, z = relative(out, dataset.truth)
        assert h.max() < 63.2 and np.abs(z).max() < 67
    assert "0 P and 0 S catalog" in a[0].preferred_origin().comments[0].text
    assert "0 P and 0 S cross" not in b[0].preferred_origin().comments[0].text
    with pytest.raises(ValueError, match="cross_dt"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, use_catalog=False
        )


@pytest.mark.parametrize(
    ("old", "new"),
    [("differential_times", "catalog_dt"), ("cross_correlation", "cross_dt")],
)
def test_renamed_keywords_are_errors(dataset, old, new):
    args = (dataset.catalog, dataset.inventory, dataset.model)
    for function in (hypodd.relocate, hypodd.relocate_df):
        with pytest.raises(TypeError, match=f"'{old}', which is now '{new}'"):
            function(*args, **{old: pd.DataFrame()})
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        hypodd.relocate(*args, nope=1)


@pytest.mark.parametrize(
    ("function", "keyword", "match"),
    [
        ("relocate", "picks", "picks within the catalog.*'arrivals'"),
        ("relocate_df", "picks", "picks within the catalog.*'arrivals'"),
        ("catalog_differential_times", "picks", "picks within the catalog"),
        ("relocate", "reference_uncertainty", "time_weight of their arrival"),
        ("catalog_differential_times", "reference_uncertainty", "time_weight"),
        ("catalog_differential_times", "solver", "unexpected keyword"),
    ],
)
def test_removed_keywords_are_errors(dataset, function, keyword, match):
    """The picks of a table input come with its tables, and pick weights
    follow the shared rule (no reference uncertainty); both are named."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.raises(TypeError, match=match):
        getattr(hypodd, function)(*args, **{keyword: 0.1})


def test_model_datum(dataset):
    """Moving the model, the events and the stations up by 1 km together
    moves the results by 1 km."""
    up = VelocityModel(dataset.model.depth - 1.0, dataset.model.vp, dataset.model.vs)
    catalog = dataset.catalog.copy()
    for event in catalog:
        event.preferred_origin().depth -= 1000.0
    inventory = station_table(dataset.inventory)
    inventory["elevation"] += 1000.0
    a = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **SMALL)
    b = hypodd.relocate(catalog, inventory, up, **SMALL)
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert abs(ox.depth - oy.depth - 1000.0) < 1e-3
        assert abs(ox.latitude - oy.latitude) < 1e-9
        assert abs(ox.time - oy.time) < 1e-6


def test_skipped_events_dropped_data_and_failures(dataset):
    catalog = dataset.catalog.copy()
    catalog.append(Event())  # no origin
    no_depth = Event(
        origins=[Origin(time=UTCDateTime(2024, 1, 1), latitude=40.0, longitude=-120.0)]
    )
    catalog.append(no_depth)
    # An event far away from the others: unlinked.
    far = catalog[0].copy()
    far.resource_id = "smi:local/far"
    far.preferred_origin().latitude += 3.0
    far.preferred_origin_id = far.origins[0].resource_id
    catalog.append(far)
    # A pick at an unknown station.
    catalog[1].picks[0].waveform_id.station_code = "NOPE"
    with pytest.warns(hypodd.HypoddWarning) as record:
        out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    messages = {w.category: str(w.message) for w in record}
    assert len(record) == len(messages) == 3
    skipped = messages[hypodd.EventSkippedWarning]
    assert skipped.startswith("2 event(s)")
    assert f"{catalog[12].resource_id} (no origin)" in skipped
    assert f"{no_depth.resource_id} (no depth in its origin)" in skipped
    assert messages[hypodd.MissingStationWarning].startswith("1 pick(s)")
    assert "XX.NOPE" in messages[hypodd.MissingStationWarning]
    assert "smi:local/far" in messages[hypodd.NotRelocatedWarning]
    # Skipped events stay in the catalog, unchanged; the unlinked one gets
    # a comment.
    assert len(out) == len(catalog)
    assert out[12].origins == [] and out[12].comments == []
    assert len(out[13].origins) == 1 and out[13].comments == []
    assert len(out[-1].origins) == 1
    assert "not relocated" in out[-1].comments[-1].text
    assert all(len(e.origins) == 2 for e in out[:12])
    # The table has a row per input event, in order; the events not
    # relocated keep their input origins.
    with pytest.warns(hypodd.HypoddWarning):
        frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    assert list(frame["event_id"]) == [str(e.resource_id) for e in catalog]
    assert frame["relocated"].iloc[:12].all() and not frame["relocated"].iloc[12:].any()
    assert list(frame["status"].iloc[12:14]) == [-1, -1]
    assert list(frame["reason"].iloc[12:14]) == ["no origin", "no depth in its origin"]
    assert frame["latitude"][13] == 40.0 and np.isnan(frame["depth"][13])
    assert frame["time"][13] == pd.Timestamp("2024-01-01")
    row, origin = frame.iloc[14], far.preferred_origin()
    assert row["status"] > 0
    assert row["reason"].startswith(hypodd.EVENT_STATUS[row["status"]])
    assert (row["latitude"], row["longitude"], row["depth"]) == (
        origin.latitude,
        origin.longitude,
        origin.depth,
    )
    # (obsplus reads times through float seconds: within a microsecond.)
    assert abs(row["time"] - pd.Timestamp(origin.time.datetime)).total_seconds() < 1e-6
    assert np.isnan(row["horizontal_uncertainty"]) and row["cluster"] == -1
    assert (frame["cluster"].iloc[12:14] == -1).all()


def test_warnings_point_at_the_caller(dataset):
    catalog = dataset.catalog.copy()
    catalog.append(Event())
    with pytest.warns(hypodd.EventSkippedWarning) as record:
        hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    assert {w.filename for w in record} == {__file__}


def test_phase_and_weight_fallbacks(dataset):
    """Picks without a phase hint take their arrival's phase; a pick
    weighs the time_weight of its arrival, else 1, whatever its time
    uncertainty (the shared rule of aseis.core.relative)."""
    from obspy.core.event import Arrival, QuantityError

    kw = dict(min_links=2, min_observations=4, max_distance=200.0)
    m = dataset.model
    base = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, m, **kw
    )
    catalog = dataset.catalog.copy()
    event = catalog[0]
    for pick in event.picks:
        event.preferred_origin().arrivals.append(
            Arrival(pick_id=pick.resource_id, phase=pick.phase_hint)
        )
        pick.phase_hint = None
    pd.testing.assert_frame_equal(
        hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw), base
    )
    # Without the arrivals, the event has no usable picks.
    event.preferred_origin().arrivals = []
    lost = hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw)
    event_id = str(event.resource_id)
    assert event_id not in set(lost["event_id_1"]) | set(lost["event_id_2"])
    # Uncertainties do not weigh (they did before the shared rule: 0.5 s
    # gave (0.05 / 0.5)^2).
    catalog = dataset.catalog.copy()
    for pick in catalog[0].picks:
        pick.time_errors = QuantityError(lower_uncertainty=0.4, upper_uncertainty=0.6)
    pd.testing.assert_frame_equal(
        hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw), base
    )
    # Arrival weights do: a row weighs the mean of its two picks', with 1
    # for a pick without a finite one.
    origin = catalog[0].preferred_origin()
    weights = [0.5, None, 0.25]
    weight = {}
    for k, pick in enumerate(catalog[0].picks):
        w = weights[k % 3]
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=w))
        weight[str(pick.resource_id)] = 1.0 if w is None else w
    dt = hypodd.catalog_differential_times(catalog, dataset.inventory, m, **kw)
    expected = [
        (weight.get(a, 1.0) + weight.get(b, 1.0)) / 2
        for a, b in zip(dt["pick_id_1"], dt["pick_id_2"], strict=True)
    ]
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    assert involved.any() and len(dt) == len(base)
    assert set(np.round(dt["weight"][involved], 6)) == {0.75, 1.0, 0.625}
    np.testing.assert_array_equal(dt["weight"], expected)
    np.testing.assert_array_equal(dt["weight"][~involved], 1.0)


def test_station_level_inventories(dataset):
    """Inventories without channels (an FDSN default) and with them give
    the same stations."""
    inventory = dataset.inventory.copy()
    for network in inventory:
        for station in network:
            station.channels = []
    kw = dict(iterations=PLAIN, **SMALL)
    a = hypodd.relocate_df(dataset.catalog, dataset.inventory, dataset.model, **kw)
    b = hypodd.relocate_df(dataset.catalog, inventory, dataset.model, **kw)
    assert a["relocated"].all()
    pd.testing.assert_frame_equal(a, b)


def test_errors_reach_the_catalog(dataset):
    import obsplus

    out = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **SMALL)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    table = obsplus.events_to_df(out)
    assert frame["horizontal_uncertainty"].gt(0).all()
    for col, mine in (
        ("horizontal_uncertainty", "horizontal_uncertainty"),
        ("vertical_uncertainty", "depth_uncertainty"),
    ):
        np.testing.assert_allclose(table[col], frame[mine])
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty.confidence_level == 95.0
    assert origin.depth_errors.confidence_level == 95.0
    assert origin.time_errors.confidence_level == 95.0


def test_svd_limits(dataset, monkeypatch):
    from aseis.core.params import Defaults
    from aseis.hypodd import core

    def defaults(**kw):
        monkeypatch.setattr(core, "DEFAULTS", Defaults({**core.DEFAULTS, **kw}))

    # solver=None takes SVD (with errors) up to auto_svd_events, else LSQR.
    defaults(auto_svd_events=11)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    assert frame["horizontal_uncertainty"].isna().all()
    defaults(auto_svd_events=12)
    frame = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    assert frame["horizontal_uncertainty"].notna().all()
    # An explicit SVD above max_svd_events is an error.
    defaults(max_svd_events=11)
    with pytest.raises(ValueError, match="takes at most 11 events"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, solver="svd", **SMALL
        )


def test_dt_is_the_data(dataset):
    """Edits to ``dt`` count (and contradict the travel time columns), and
    tables with repeated index labels are read by position."""
    from aseis.core.tables import to_tables

    events = to_tables(dataset.catalog)
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    args = (events, dataset.inventory, dataset.model)
    kw = dict(iterations=PLAIN, **SMALL)
    base = hypodd.relocate_df(*args, catalog_dt=dt, **kw)
    edited = dt.assign(dt=dt["dt"] + 0.05 * (dt["phase"] == "P"))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        hypodd.relocate_df(*args, catalog_dt=edited, **kw)
    times = ["travel_time_1", "travel_time_2"]
    moved = hypodd.relocate_df(*args, catalog_dt=edited.drop(columns=times), **kw)
    assert np.abs(moved["depth"] - base["depth"]).max() > 10.0
    half = len(dt) // 2
    halves = [
        dt.iloc[:half].reset_index(drop=True),
        dt.iloc[half:].reset_index(drop=True),
    ]
    joined = pd.concat(halves)
    assert joined.index.duplicated().any()
    pd.testing.assert_frame_equal(
        hypodd.relocate_df(*args, catalog_dt=joined, **kw), base
    )
    pd.testing.assert_frame_equal(
        hypodd.relocate_df(*args, catalog_dt=joined.drop(columns=times), **kw), base
    )


def test_unknown_differential_time_rows_are_dropped(dataset):
    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )[DT_COLUMNS]
    bad = pd.concat(
        [
            dt,
            dt.head(3).assign(event_id_1="smi:local/unknown"),
            dt.head(2).assign(station="NOPE"),
            dt.head(1).assign(event_id_2="smi:local/other", station="NOPE"),
        ]
    )
    cc = dt.head(4).assign(weight=-0.5)
    with pytest.warns(hypodd.HypoddWarning) as record:
        hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            catalog_dt=bad,
            cross_dt=cc,
            **SMALL,
        )
    by_kind = {str(w.message).split()[3]: str(w.message) for w in record}
    events, stations, negative = by_kind["of"], by_kind["at"], by_kind["with"]
    assert [w.category for w in record].count(hypodd.DataDroppedWarning) == 2
    # A row of an unknown event at an unknown station counts once, as of an
    # unknown event.
    assert events.startswith("4 differential time(s) of unknown (or skipped)")
    assert "smi:local/unknown" in events and "smi:local/other" in events
    assert stations.startswith("2 differential time(s) at stations without")
    assert "XX.NOPE" in stations
    assert negative.startswith("4 differential time(s) with a negative weight")
    (missing,) = [w for w in record if w.category is hypodd.MissingStationWarning]
    assert str(missing.message) == stations


@pytest.mark.filterwarnings("ignore::aseis.hypodd.PickWeightChangeWarning")
def test_negative_weights_of_the_core_table_are_named(dataset):
    """Picks flagged by a negative weight: aseis.core.relative.
    catalog_differential_times weighs their pairs (|w1| + |w2|) / 2, as
    ph2dt does, so its table is used whole and nothing is reported dropped.
    A table that does hold negative weights is not dropped silently either:
    hypoDD does not use them (none below 1e-5, as the original), and a
    DataDroppedWarning names them."""
    from obspy.core.event import Arrival

    catalog = dataset.catalog.copy()
    for event in catalog:
        origin = event.preferred_origin()
        for pick in event.picks:
            origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    args = (catalog, dataset.inventory, dataset.model)
    ph2dt = hypodd.relocate_df(*args, **SMALL)
    assert ph2dt["relocated"].all()
    table = core_dt(catalog)
    assert (table["weight"] == 0.5).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error", hypodd.DataDroppedWarning)
        frame = hypodd.relocate_df(*args, catalog_dt=table, **SMALL)
    assert frame["relocated"].all()
    with pytest.warns(hypodd.HypoddWarning) as record:
        frame = hypodd.relocate_df(*args, catalog_dt=table.assign(weight=-0.5), **SMALL)
    assert not frame["relocated"].any()
    (dropped,) = [w for w in record if w.category is hypodd.DataDroppedWarning]
    text = str(dropped.message)
    assert text.startswith(f"{len(table)} differential time(s) with a negative weight")
    assert "(|w1| + |w2|) / 2" in text and "abs(weight)" in text


def test_empty_and_unusable_catalogs(dataset):
    from obspy import Catalog

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = hypodd.relocate(Catalog(), dataset.inventory, dataset.model)
    assert len(out) == 0
    with pytest.warns(hypodd.NotRelocatedWarning):
        one = hypodd.relocate(dataset.catalog[:1], dataset.inventory, dataset.model)
    assert len(one[0].origins) == 1


def test_parameters_reach_the_relocation(dataset):
    # P only: no S data are used.
    out = hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, phases="P", **SMALL
    )
    assert "0 S catalog" in out[0].preferred_origin().comments[0].text
    # Custom iterations, centroid start and invalid values.
    its = np.array([[2, -9, -9, -9, -9, 1, 0.5, -9, -9, 0]])
    out = hypodd.relocate(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        iterations=its,
        start="centroid",
        **SMALL,
    )
    assert all(len(e.origins) == 2 for e in out)
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, solver="qr")
    with pytest.raises(ValueError, match="iterations"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, iterations=[1, 2, 3]
        )


def test_travel_times():
    model = VelocityModel([0.0, 5.0], [5.0, 8.0], [3.0, 4.6])
    r = hypodd.travel_times(model, "P", 0.0, 0.0, 2.0, [0.0, 3.0], [0.0, 4.0], 0.0)
    np.testing.assert_allclose(r["time"], [2.0 / 5.0, np.hypot(5.0, 2.0) / 5.0])
    # Straight up: takeoff 180 degrees; the second ray leaves upward to the
    # north-east (azimuth atan2(3, 4)).
    assert r["takeoff"][0] == pytest.approx(180.0)
    assert r["azimuth"][1] == pytest.approx(np.degrees(np.arctan2(3.0, 4.0)))
    assert r["takeoff"][1] > 90.0
    s = hypodd.travel_times(model, ["S", "s"], 0.0, 0.0, 2.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(s["time"], 2.0 / 3.0)
    # A distant receiver gets the head wave along the 5 km interface.
    far = hypodd.travel_times(model, 0, 0.0, 0.0, 2.0, 100.0, 0.0, 0.0)
    assert far["refracted"][0] and far["takeoff"][0] < 90.0
    with pytest.raises(ValueError, match="'P' or 'S'"):
        hypodd.travel_times(model, "X", 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="phase codes"):
        hypodd.travel_times(model, 2, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        hypodd.travel_times(model, 0, np.nan, 0.0, 2.0, 1.0, 0.0, 0.0)
    grid = hypodd.travel_times(model, "P", 0.0, 0.0, 2.0, np.ones((2, 3)), 0.0, 0.0)
    assert grid["time"].shape == (6,)


def test_defaults_and_status_tables():
    assert hypodd.DEFAULTS["ph2dt"]["max_separation"] == 10.0
    assert hypodd.DEFAULTS["solver"] == "lsqr"
    assert hypodd.DEFAULTS["iterations_ct"].shape == (3, 10)
    assert hypodd.DEFAULTS["iterations_both"].shape == (4, 10)
    assert hypodd.EVENT_STATUS[0] == "relocated" and len(hypodd.EVENT_STATUS) == 11
    assert hypodd.EVENT_STATUS[-1].startswith("skipped")
    assert hypodd.PH2DT_STATUS[0] == "linked" and len(hypodd.PH2DT_STATUS) == 4


def test_tables_in_and_out(dataset):
    """Event tables and station tables replace the Catalog and the
    Inventory; relocate_df gives the same origins as relocate, and
    output="tables" the same rows."""
    import obsplus

    from aseis.core.tables import EventTables, to_tables

    tables = to_tables(dataset.catalog)
    stations = obsplus.stations_to_df(dataset.inventory)
    kw = dict(iterations=PLAIN, **SMALL)
    frame = hypodd.relocate_df(tables, stations, dataset.model, **kw)
    assert tuple(frame.columns) == hypodd.ORIGIN_COLUMNS
    assert list(frame["event_id"]) == list(tables.events["event_id"])
    assert frame["relocated"].all() and (frame["status"] == 0).all()
    assert (frame["reason"] == "").all()
    out = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **kw)
    again = obsplus.events_to_df(out)
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(again[col], frame[col], rtol=0, atol=1e-6)
    dt = (again["time"] - frame["time"]).dt.total_seconds().abs()
    assert dt.max() < 1e-5
    np.testing.assert_allclose(
        again["vertical_uncertainty"], frame["depth_uncertainty"]
    )
    # The tables output holds the same origins, preferred.
    result = hypodd.relocate(tables, stations, dataset.model, **kw)
    assert isinstance(result, EventTables) and result is not tables
    new = result.origins[result.origins["preferred"].to_numpy(dtype=bool)]
    assert len(new) == len(frame) and len(result.origins) == 2 * len(frame)
    np.testing.assert_array_equal(new["latitude"], frame["latitude"])
    np.testing.assert_array_equal(new["depth"], frame["depth"])
    np.testing.assert_array_equal(new["depth_uncertainty"], frame["depth_uncertainty"])
    assert len(tables.origins) == len(frame)
    # The same differential times from tables (a mapping of DataFrames) as
    # from the catalog.
    ph = dict(min_links=2, min_observations=4, max_distance=200.0)
    mapping = {k: getattr(tables, k) for k in ("events", "origins", "picks")}
    a = hypodd.catalog_differential_times(mapping, stations, dataset.model, **ph)
    b = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, dataset.model, **ph
    )
    pd.testing.assert_frame_equal(a, b)
    # Events and origins suffice with differential times, and the table's
    # own travel times are used: the same result as the picks give.
    minimal = {"events": tables.events, "origins": tables.origins}
    given = hypodd.relocate_df(minimal, stations, dataset.model, catalog_dt=a, **kw)
    assert given["relocated"].all()
    np.testing.assert_allclose(given["depth"], frame["depth"], atol=1e-6)
    cc = b[DT_COLUMNS].assign(weight=1.0)
    frame = hypodd.relocate_df(
        minimal,
        stations,
        dataset.model,
        cross_dt=cc,
        use_catalog=False,
        min_obs_cc=4,
        iterations=[[4, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
    )
    assert frame["relocated"].all() and (frame["n_ct_p"] == 0).all()


def test_table_and_type_errors(dataset):
    import obsplus

    from aseis.core.tables import to_tables

    tables = to_tables(dataset.catalog)
    stations = obsplus.stations_to_df(dataset.inventory)
    m = dataset.model
    with pytest.raises(ValueError, match="missing columns"):
        hypodd.relocate_df(tables, stations.drop(columns="elevation"), m)
    with pytest.raises(TypeError, match="ObsPy or obsplus pydantic Catalog"):
        hypodd.relocate_df([1], stations, m)
    with pytest.raises(TypeError, match="ObsPy or obsplus pydantic Catalog"):
        hypodd.relocate_df(obsplus.events_to_df(dataset.catalog), stations, m)
    with pytest.raises(TypeError):
        hypodd.relocate_df(tables, [1], m)
    with pytest.raises(TypeError, match="VelocityModel"):
        hypodd.relocate_df(tables, stations, "model")
    with pytest.raises(TypeError, match="VelocityModel"):
        hypodd.catalog_differential_times(tables, stations, "model")
    with pytest.raises(TypeError, match="VelocityModel"):
        hypodd.travel_times("model", "P", 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="output must be one of"):
        hypodd.relocate(tables, stations, m, output="xml")
    with pytest.raises(ValueError, match="inplace=True modifies the input"):
        hypodd.relocate(dataset.catalog, stations, m, output="tables", inplace=True)
    with pytest.raises(ValueError, match="missing columns"):
        hypodd.relocate(
            tables, stations, m, catalog_dt=pd.DataFrame({"event_id_1": []})
        )


class Unreadable(Catalog):
    """A catalog that fails when its events are read, in any way."""

    @property
    def events(self):
        raise AssertionError("the catalog was read")

    @events.setter
    def events(self, value):
        pass

    def __iter__(self):
        raise AssertionError("the catalog was read")


def test_unreadable_fails_when_read():
    from aseis.core.tables import to_tables

    with pytest.raises(AssertionError, match="was read"):
        to_tables(Unreadable())
    with pytest.raises(AssertionError, match="was read"):
        list(Unreadable())


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        (dict(solver="qr"), ValueError, "solver"),
        (dict(phases="X"), ValueError, "phases"),
        (dict(iterations=[1, 2, 3]), ValueError, "iterations"),
        (dict(max_separation=np.nan), ValueError, "MAXSEP must be finite"),
        (dict(max_distance=np.inf), ValueError, "must be finite"),
        (dict(max_gap=np.nan), ValueError, "MAXGAP must be finite"),
        (dict(solver="lsqr", iterations=[[1] + [0] * 8 + [-1]]), ValueError, "DAMP"),
        (dict(use_catalog=False), ValueError, "cross_dt"),
        (dict(catalog_dt=pd.DataFrame()), ValueError, "missing columns"),
        (dict(output="xml"), ValueError, "output"),
        (dict(reference_uncertainty=0.1), TypeError, "removed"),
    ],
)
def test_parameters_are_checked_before_the_catalog_is_read(
    dataset, inplace, kw, error, match
):
    """Every parameter error is raised before the catalog is read (the
    sentinel fails on any read of ``.events``)."""
    if inplace and "output" in kw:
        kw = dict(kw, output="tables")
    with pytest.raises(error, match=match):
        hypodd.relocate(
            Unreadable(), dataset.inventory, dataset.model, inplace=inplace, **kw
        )
    if "output" not in kw:
        with pytest.raises(error, match=match):
            hypodd.relocate_df(Unreadable(), dataset.inventory, dataset.model, **kw)
    if set(kw) <= {"max_separation", "max_distance"}:
        with pytest.raises(error, match=match):
            hypodd.catalog_differential_times(
                Unreadable(), dataset.inventory, dataset.model, **kw
            )


def _list_lengths(catalog):
    """Lengths of every list of a catalog and its events."""
    out = []
    for obj in [catalog, *catalog.events]:
        out += [len(v) for v in vars(obj).values() if isinstance(v, list)]
    return out


@pytest.mark.parametrize("kind", ["obspy", "pydantic"])
def test_inplace_and_shallow_copies(dataset, kind):
    """Results share unchanged objects with the input; deepcopy to edit
    them. Without ``inplace`` the input is unchanged; with it, the input
    itself gets the origins."""
    from aseis.core.tables import convert

    catalog = dataset.catalog.copy()
    if kind == "pydantic":
        catalog = convert(catalog, "pydantic")
    inputs = list(catalog.events)
    before = [len(e.origins) for e in inputs]
    lengths = _list_lengths(catalog)
    preferred = [str(e.preferred_origin_id) for e in inputs]
    out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    assert type(out) is type(catalog)
    # A new catalog of new events with new lists ...
    assert out is not catalog and all(
        a is not b and a.origins is not b.origins and a.picks is not b.picks
        for a, b in zip(out.events, inputs, strict=True)
    )
    assert _list_lengths(catalog) == lengths
    assert [str(e.preferred_origin_id) for e in inputs] == preferred
    assert all(len(e.origins) == n + 1 for e, n in zip(out.events, before, strict=True))
    assert all(
        str(e.preferred_origin_id) != p
        for e, p in zip(out.events, preferred, strict=True)
    )
    # ... sharing the unchanged objects in them.
    assert out.events[0].picks[0] is inputs[0].picks[0]
    assert out.events[0].origins[0] is inputs[0].origins[0]
    # Adding to the lists of the result leaves the input unchanged.
    for obj in [out, *out.events]:
        for value in vars(obj).values():
            if isinstance(value, list):
                value.append(None)
    assert _list_lengths(catalog) == lengths
    # In place: the same catalog gets the origins.
    same = hypodd.relocate(
        catalog, dataset.inventory, dataset.model, inplace=True, **SMALL
    )
    assert same is catalog
    assert all(len(e.origins) == n + 1 for e, n in zip(inputs, before, strict=True))
    assert all(
        str(e.preferred_origin_id) == str(e.origins[-1].resource_id) for e in inputs
    )
    # Parameter errors come before any change.
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(
            catalog, dataset.inventory, dataset.model, inplace=True, solver="qr"
        )
    assert all(len(e.origins) == n + 1 for e, n in zip(inputs, before, strict=True))


def test_inplace_tables(dataset):
    """Event tables in place: the tables themselves get the rows."""
    from aseis.core.tables import to_tables

    tables = to_tables(dataset.catalog)
    n = len(tables.origins)
    copy = hypodd.relocate(tables, dataset.inventory, dataset.model, **SMALL)
    assert copy is not tables and len(tables.origins) == n
    assert len(copy.origins) == 2 * n
    same = hypodd.relocate(
        tables, dataset.inventory, dataset.model, inplace=True, **SMALL
    )
    assert same is tables and len(tables.origins) == 2 * n
    pd.testing.assert_frame_equal(
        same.origins.drop(columns=["resource_id", "creation_time"]),
        copy.origins.drop(columns=["resource_id", "creation_time"]),
    )


# Migration onto the shared core (see "Migration onto the shared core" in
# the crate's PORTING.md): each deliberate change, measured against the
# pre-migration code (cf4edaf) on the same catalogs.


def test_warnings_subclass_the_shared_kinds():
    from aseis.core import warnings as aw

    assert issubclass(hypodd.HypoddWarning, aw.AseisWarning)
    assert issubclass(hypodd.EventSkippedWarning, aw.EventSkippedWarning)
    assert issubclass(hypodd.NotRelocatedWarning, aw.LocationFailedWarning)
    assert issubclass(hypodd.DataDroppedWarning, hypodd.HypoddWarning)
    # Data dropped is HypoDD's own kind only (no shared kind matches it).
    assert not issubclass(hypodd.DataDroppedWarning, aw.PickSkippedWarning)
    assert not issubclass(hypodd.DataDroppedWarning, aw.MissingStationWarning)
    # Stations without coordinates are the shared kind.
    assert issubclass(hypodd.MissingStationWarning, hypodd.HypoddWarning)
    assert issubclass(hypodd.MissingStationWarning, aw.MissingStationWarning)
    assert issubclass(hypodd.PickWeightChangeWarning, hypodd.HypoddWarning)
    assert issubclass(hypodd.PickWeightChangeWarning, FutureWarning)


def test_repeated_events_are_numbered(dataset):
    """An event that repeats another's id is ``<id>#2`` (before the
    migration: a ValueError 'event ids must be unique')."""
    catalog = dataset.catalog.copy()
    catalog.append(catalog[0].copy())
    first = str(catalog[0].resource_id)
    frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    assert list(frame["event_id"])[-1] == f"{first}#2"
    assert frame["status"].iloc[[0, -1]].tolist() != [-1, -1]
    dt = hypodd.catalog_differential_times(
        catalog, dataset.inventory, dataset.model, **PH
    )
    assert f"{first}#2" in set(dt["event_id_1"]) | set(dt["event_id_2"])


def test_events_and_picks_without_ids(dataset):
    """An event without a resource id gets a content id, and its picks
    without ids are used (before the migration: an AttributeError)."""
    catalog = dataset.catalog.copy()
    catalog[5].resource_id = None
    for pick in catalog[6].picks[:3]:
        pick.resource_id = None
    base = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    assert frame["event_id"][5].startswith("smi:local/aseis/event/")
    assert frame["relocated"].all()
    # The same relocation (the content id changes no input).
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(frame[col], base[col])
    out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    assert len(out[5].origins) == 2


def test_preferred_origin_of_another_event(dataset):
    """A preferred origin id naming another event's origin is not followed:
    the event starts from its own last origin (before the migration obsplus
    resolved the id globally, and the event started from the other's)."""
    catalog = dataset.catalog.copy()
    catalog[3].preferred_origin_id = catalog[4].origins[0].resource_id
    frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    base = hypodd.relocate_df(
        dataset.catalog, dataset.inventory, dataset.model, **SMALL
    )
    pd.testing.assert_frame_equal(frame, base)


def test_times_out_of_range(dataset):
    """A pick or origin time beyond datetime64[ns] is left out of the
    tables with a TimeOutOfRangeWarning, and an event whose reference
    origin it was is left out with the shared EventSkippedWarning (before
    the migration obsplus clipped such times to 2262 and the event was
    'not relocated')."""
    from aseis.core import warnings as aw

    catalog = dataset.catalog.copy()
    catalog[1].picks[0].time = UTCDateTime(2300, 1, 1)
    catalog[2].origins[0].time = UTCDateTime(2300, 1, 1)
    with pytest.warns(aw.AseisWarning) as record:
        frame = hypodd.relocate_df(catalog, dataset.inventory, dataset.model, **SMALL)
    kinds = {type(w.message) for w in record}
    assert aw.TimeOutOfRangeWarning in kinds and aw.EventSkippedWarning in kinds
    assert str(catalog[2].resource_id) not in set(frame["event_id"])
    assert len(frame) == 11 and frame["relocated"].all()
    with pytest.warns(aw.AseisWarning):
        out = hypodd.relocate(catalog, dataset.inventory, dataset.model, **SMALL)
    assert len(out[2].origins) == 1 and out[2].comments == []


def test_repeated_pick_ids_keep_the_first(dataset):
    """A pick repeating a pick id of its event is left out with the shared
    DuplicateWarning (the same selection as before, which kept the first
    per station and phase)."""
    from aseis.core import warnings as aw

    catalog = dataset.catalog.copy()
    catalog[0].picks.append(catalog[0].picks[0].copy())
    catalog[0].picks[-1].time += 0.5
    with pytest.warns(aw.DuplicateWarning):
        dt = hypodd.catalog_differential_times(
            catalog, dataset.inventory, dataset.model, **PH
        )
    base = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, dataset.model, **PH
    )
    pd.testing.assert_frame_equal(dt, base)


def test_longitudes_are_read_exactly(dataset):
    """The origins' coordinates reach HypoDD as given (obsplus's table
    changed six of these longitudes by one unit in the last place)."""
    from aseis.hypodd._catalog import collect

    inputs = collect(dataset.catalog, dataset.inventory, dataset.model)
    for k, event in enumerate(dataset.catalog):
        origin = event.preferred_origin()
        assert inputs.events["longitude"][k] == origin.longitude
        assert inputs.events["latitude"][k] == origin.latitude


def test_negative_arrival_weights_flag_picks(dataset):
    """A negative time_weight is ph2dt's flag of a pick to use always, with
    its absolute value as the weight."""
    from obspy.core.event import Arrival

    catalog = dataset.catalog.copy()
    origin = catalog[0].preferred_origin()
    for pick in catalog[0].picks:
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    kw = dict(PH, max_observations=2)
    dt = hypodd.catalog_differential_times(
        catalog, dataset.inventory, dataset.model, **kw
    )
    base = hypodd.catalog_differential_times(
        dataset.catalog, dataset.inventory, dataset.model, **kw
    )
    event_id = str(catalog[0].resource_id)
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    was = (base["event_id_1"] == event_id) | (base["event_id_2"] == event_id)
    # Flagged picks pass the observation cap of their pairs.
    assert involved.sum() > was.sum()
    np.testing.assert_array_equal(dt["weight"][involved], 0.75)


def test_magnitudes_preferred_else_last(dataset):
    """An event's magnitude (HypoDD's MAG) is its preferred magnitude,
    else its last; NaN without one."""
    from obspy.core.event import Magnitude

    from aseis.hypodd._catalog import collect

    catalog = dataset.catalog.copy()
    a, b = Magnitude(mag=2.5), Magnitude(mag=3.0)
    catalog[0].magnitudes = [a, b]
    catalog[0].preferred_magnitude_id = a.resource_id
    catalog[1].magnitudes = [Magnitude(mag=1.0), Magnitude(mag=1.5)]
    inputs = collect(catalog, dataset.inventory, dataset.model)
    mag = inputs.events["magnitude"]
    assert (mag[0], mag[1]) == (2.5, 1.5)
    assert np.isnan(mag[2:]).all()


def test_result_columns_shared_with_growclust(dataset):
    """``depth_uncertainty`` and the all-data counts ``n_dt_p``/``n_dt_s``
    are named as in GrowClust's results; the counts by kind add up, with
    catalog and cross-correlation data."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    cc = hypodd.catalog_differential_times(*args, **PH)[DT_COLUMNS]
    frame = hypodd.relocate_df(
        *args, cross_dt=cc.assign(weight=0.8), min_obs_cc=4, **SMALL
    )
    assert "vertical_uncertainty" not in frame.columns
    assert frame["depth_uncertainty"].gt(0).all()
    for phase in ("p", "s"):
        total = frame[f"n_cc_{phase}"] + frame[f"n_ct_{phase}"]
        assert (frame[f"n_dt_{phase}"] == total).all()
        assert frame[f"n_cc_{phase}"].gt(0).all() and frame[f"n_ct_{phase}"].gt(0).all()


def test_pick_weight_change_is_announced_once(dataset, monkeypatch):
    """Upgraders learn, once per session, that pick weights follow the
    shared rule now: when some pick weighs otherwise than under the rule
    before (its uncertainty, through reference_uncertainty)."""
    from obspy.core.event import Arrival, QuantityError

    from aseis.hypodd import _catalog

    monkeypatch.setattr(_catalog, "_weight_change_shown", False)
    args = (dataset.inventory, dataset.model)
    # Uncertainties of 0.02 s and no arrivals: 1 by both rules.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hypodd.catalog_differential_times(dataset.catalog, *args, **PH)
    # 0.1 s weighed (0.05 / 0.1)**2 = 0.25 before, 1 now.
    uncertain = dataset.catalog.copy()
    uncertain[3].picks[0].time_errors = QuantityError(uncertainty=0.1)
    with pytest.warns(hypodd.PickWeightChangeWarning, match="1 of 384 picks"):
        hypodd.catalog_differential_times(uncertain, *args, **PH)
    weighted = dataset.catalog.copy()
    origin = weighted[0].preferred_origin()
    for pick in weighted[0].picks:
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=0.5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hypodd.relocate_df(weighted, *args, **SMALL)
    monkeypatch.setattr(_catalog, "_weight_change_shown", False)
    with pytest.warns(hypodd.PickWeightChangeWarning, match="32 of 384") as record:
        hypodd.relocate(weighted, *args, **SMALL)
    assert {w.filename for w in record} == {__file__}
    assert "time_weight of its arrival" in str(record[0].message)


def test_picks_are_read_only_where_needed(dataset, monkeypatch):
    """With a catalog_dt (or without catalog data) the picks are not read,
    except for an output built from the tables, which carries them: every
    output keeps the catalog's picks either way."""
    from aseis.core import tables as T

    dt = hypodd.catalog_differential_times(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        min_links=2,
        min_observations=4,
        max_distance=200.0,
    )
    tables = T.to_tables(dataset.catalog)
    read = []
    to_tables = T.to_tables

    def recording(obj, **kw):
        read.append(kw.get("read_picks", True))
        return to_tables(obj, **kw)

    monkeypatch.setattr(T, "to_tables", recording)
    kw = dict(catalog_dt=dt, iterations=PLAIN, **SMALL)
    args = (dataset.inventory, dataset.model)
    hypodd.relocate_df(dataset.catalog, *args, **kw)
    out = hypodd.relocate(dataset.catalog, *args, **kw)
    assert read == [False, False]
    assert [len(e.picks) for e in out] == [len(e.picks) for e in dataset.catalog]
    for source, output in ((dataset.catalog, "tables"), (tables, None)):
        read.clear()
        out = hypodd.relocate(source, *args, output=output, **kw)
        assert read == [True]
        assert len(out.picks) == len(tables.picks) > 0
    read.clear()
    hypodd.relocate_df(dataset.catalog, *args, iterations=PLAIN, **SMALL)
    assert read == [True]


def test_rows_of_the_other_kind_are_refused(dataset):
    """A table's kind column, where given, must match the keyword: catalog
    rows ("ct") in catalog_dt, cross-correlation rows ("cc") in cross_dt.
    Without one (or where it is missing), the kind is not checked."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.catalog_differential_times(
        *args, min_links=2, min_observations=4, max_distance=200.0
    )
    assert set(dt["kind"]) == {"ct"}
    mixed = dt.assign(kind=np.where(np.arange(len(dt)) % 2, "cc", None))
    with pytest.raises(ValueError, match=r"catalog_dt holds \d+ row\(s\) of kind 'cc'"):
        hypodd.relocate_df(*args, catalog_dt=mixed, **SMALL)
    cc = dt.assign(cc=0.9, kind="cc")
    with pytest.raises(ValueError, match="cross_dt holds 1 row"):
        hypodd.relocate_df(
            *args, cross_dt=cc.assign(kind=["ct"] + ["cc"] * (len(cc) - 1)), **SMALL
        )
    # Missing kinds, and none at all, are not checked.
    hypodd.relocate_df(*args, catalog_dt=dt.assign(kind=None), **SMALL)
    hypodd.relocate_df(*args, cross_dt=cc.drop(columns="kind"), **SMALL)


def test_type_weights_of_minus_nine_are_announced(dataset):
    """A type weight of -9, "data not used" in the user guide, is read as
    -999 (a weight of 999), as hypoDD reads it: a HypoddWarning says so, for
    the kinds of data given only (-9 for cross-correlation weights in a
    catalog-only run is the guide's idiom and does nothing). Cutoffs of -9
    are none, as documented, and not announced."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", hypodd.HypoddWarning)
        quiet = hypodd.relocate_df(*args, iterations=PLAIN, **SMALL)
    assert quiet["relocated"].all()
    minus_nine = [PLAIN[0], [4, -9, -9, -9, -9, -9, 0.5, -9, -9, 0]]
    match = r"set\(s\) 2 give a type weight"
    with pytest.warns(hypodd.HypoddWarning, match=match) as w:
        hypodd.relocate_df(*args, iterations=minus_nine, **SMALL)
    assert "weigh 999" in str(w[0].message) and "Give 0" in str(w[0].message)
    cc = hypodd.catalog_differential_times(*args, min_links=2, max_distance=200.0)
    with pytest.warns(hypodd.HypoddWarning, match=r"set\(s\) 1 give a type weight"):
        hypodd.relocate_df(
            *args,
            cross_dt=cc.assign(cc=0.9, kind="cc"),
            use_catalog=False,
            iterations=PLAIN,
            max_distance=200.0,
        )


def test_warnings_and_errors_number_iteration_sets_alike(dataset):
    """The -9 warning (Python) and the errors of the Rust crate and binding
    about the second iteration set all call it set 2: sets are numbered from
    1 wherever a user reads them."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    niter, wtctp, damp = 0, 5, 9

    def second(column, value):
        row = [1, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0]
        row[column] = value
        return [PLAIN[0], row]

    with pytest.warns(hypodd.HypoddWarning) as w:
        hypodd.relocate_df(*args, iterations=second(wtctp, -9), **SMALL)
    numbers = [re.search(r"iteration set\(s\) (\d+) give", str(w[0].message))[1]]
    for column, value in ((damp, -1.0), (wtctp, np.nan), (niter, -1)):
        with pytest.raises(ValueError, match=r"iteration set \d+:") as e:
            hypodd.relocate_df(
                *args, iterations=second(column, value), solver="lsqr", **SMALL
            )
        numbers.append(re.search(r"iteration set (\d+):", str(e.value))[1])
    assert numbers == ["2"] * 4


def _doc_sections(function) -> dict[str, str]:
    """The numpydoc sections of ``function``'s docstring by title (the
    summary under ""), as written in the source."""
    lines = inspect.cleandoc(function.__doc__).splitlines()
    sections, title, start = {}, "", 0
    for k in range(1, len(lines)):
        if set(lines[k]) == {"-"} and len(lines[k]) == len(lines[k - 1]):
            sections[title] = "\n".join(lines[start : k - 1]).strip()
            title, start = lines[k - 1], k + 1
    sections[title] = "\n".join(lines[start:]).strip()
    return sections


def _doc_parameters(function) -> dict[str, str]:
    """The entries of the Parameters section by name line."""
    entries, name = {}, None
    for line in _doc_sections(function)["Parameters"].splitlines():
        if line and not line.startswith(" "):
            name = line
            entries[name] = []
        else:
            entries[name].append(line)
    return {k: "\n".join(v).strip() for k, v in entries.items()}


def test_relocate_docstrings_share_their_sections():
    """relocate and relocate_df are documented in full in the source (for
    the static reference pages), so their shared sections are written twice:
    they must stay identical, and name every parameter of the signature."""
    df, obj = _doc_parameters(hypodd.relocate_df), _doc_parameters(hypodd.relocate)
    assert {
        k: v for k, v in obj.items() if k.split(" : ")[0] not in ("output", "inplace")
    } == df
    for function, params in ((hypodd.relocate_df, df), (hypodd.relocate, obj)):
        names = {n.strip() for line in params for n in line.split(":")[0].split(",")}
        signature = inspect.signature(function).parameters
        assert names == {n for n in signature if n != "removed"}
    a, b = _doc_sections(hypodd.relocate_df), _doc_sections(hypodd.relocate)
    for title in ("Raises", "Warns"):
        assert a[title] == b[title], title
    # relocate adds a paragraph on inplace.
    assert b["Notes"].startswith(a["Notes"] + "\n\n")
    assert (
        list(a) == list(b) == ["", "Parameters", "Returns", "Raises", "Warns", "Notes"]
    )


#: Parameters documented differently where they differ: the tables (dicts
#: of arrays or DataFrames), and max_distance, solver and iterations, whose
#: defaults or meaning depend on the function.
DIFFERING = {
    "events",
    "stations",
    "velocity_model",
    "catalog_dt",
    "cross_dt",
    "max_distance",
    "solver",
    "iterations",
}


def test_shared_parameters_are_documented_alike():
    """A parameter of several functions has the same entry (type line and
    meaning) in each, unless it is one of DIFFERING; ph2dt's max_distance
    (MAXDIST) is the same in ph2dt and catalog_differential_times."""
    functions = (
        hypodd.ph2dt,
        hypodd.catalog_differential_times,
        hypodd.relocate_df,
        hypodd.relocate,
        hypodd.relocate_arrays,
    )
    seen: dict[str, tuple[str, str, str]] = {}
    shared = set()
    for function in functions:
        for line, text in _doc_parameters(function).items():
            name = line.split(" : ")[0]
            if name in DIFFERING:
                continue
            if name in seen:
                assert seen[name][1:] == (line, text), (name, seen[name][0])
                shared.add(name)
            else:
                seen[name] = (function.__name__, line, text)
    assert {"min_weight", "max_observations", "phases", "lsqr_errors"} <= shared
    ph2dt = _doc_parameters(hypodd.ph2dt)
    cdt = _doc_parameters(hypodd.catalog_differential_times)
    maxdist = [k for k in ph2dt if k.startswith("max_distance")]
    assert ph2dt[maxdist[0]] == cdt[maxdist[0]]


def test_cluster_status_codes():
    """CLUSTER_STATUS names the clusters' status codes of relocate_arrays,
    as EVENT_STATUS does the events'."""
    assert hypodd.CLUSTER_STATUS == {
        0: "relocated",
        1: "not selected (cluster)",
        2: "failed (see its message)",
    }


def test_cluster_status_of_a_relocation(dataset):
    from aseis.hypodd._catalog import catalog_picks, collect

    inputs = collect(dataset.catalog, dataset.inventory, dataset.model)
    cols, _ = catalog_picks(inputs)
    out = hypodd.ph2dt(
        inputs.events, inputs.stations, cols, min_links=2, max_distance=200.0
    )
    dt = {k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")}
    args = (inputs.events, inputs.stations, dataset.model)
    r = hypodd.relocate_arrays(*args, catalog_dt=dt, iterations=PLAIN)
    clusters = r["clusters"]
    assert list(clusters["status"]) == [0]
    assert hypodd.CLUSTER_STATUS[0] == "relocated"
    assert clusters["message"].to_pylist() == [""]
    # Two clusters (pairs within each half of the events only), the first
    # selected.
    half = len(inputs.event_ids) // 2
    within = (dt["event_1"] < half) == (dt["event_2"] < half)
    two = {k: v[within] for k, v in dt.items()}
    r = hypodd.relocate_arrays(*args, catalog_dt=two, iterations=PLAIN, cluster=1)
    status = [hypodd.CLUSTER_STATUS[int(c)] for c in r["clusters"]["status"]]
    assert status == ["relocated", "not selected (cluster)"]


def test_ph2dt_keywords_without_ph2dt_are_announced(dataset):
    """The ph2dt keywords do nothing with catalog_dt or use_catalog=False:
    a HypoddWarning names them. max_distance is also hypoDD's DIST and is
    not named."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.catalog_differential_times(
        *args, min_links=2, min_observations=4, max_distance=200.0
    )
    with pytest.warns(
        hypodd.HypoddWarning, match="^min_weight, max_neighbors not used.*catalog_dt"
    ):
        hypodd.relocate_df(
            *args, catalog_dt=dt, min_weight=0.1, max_neighbors=3, iterations=PLAIN
        )
    with pytest.warns(hypodd.HypoddWarning, match="^min_links not used.*use_catalog"):
        hypodd.relocate_df(
            *args,
            cross_dt=dt.assign(cc=0.9, kind="cc"),
            use_catalog=False,
            min_links=2,
            iterations=[[10, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", hypodd.HypoddWarning)
        hypodd.relocate_df(*args, catalog_dt=dt, max_distance=200.0, iterations=PLAIN)


def test_max_distance_signs(dataset):
    """ph2dt keeps no station with a negative MAXDIST (the original does
    the same), so it is a ValueError; hypoDD reads a negative DIST as no
    limit and 0 as no station, as the original does (probed)."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.raises(ValueError, match="MAXDIST must not be negative"):
        hypodd.catalog_differential_times(*args, max_distance=-1.0)
    with pytest.raises(ValueError, match="MAXDIST must not be negative"):
        hypodd.relocate_df(*args, max_distance=-1.0)
    dt = hypodd.catalog_differential_times(
        *args, min_links=2, min_observations=4, max_distance=200.0
    )
    kw = dict(catalog_dt=dt, iterations=PLAIN, min_obs_ct=4)
    assert hypodd.relocate_df(*args, max_distance=-1.0, **kw)["relocated"].all()
    with pytest.warns(hypodd.NotRelocatedWarning):
        none = hypodd.relocate_df(*args, max_distance=0.0, **kw)
    assert not none["relocated"].any()
