"""`seis.catalog.event_planes()` on faults that are known, and with every form
of location errors."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from catalog_helpers import angle, located, normal, on_fault
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import Unreadable

from seis import catalog
from seis.warnings import EventSkippedWarning

#: Errors for events that have none, and few samples: enough for these tests.
GIVEN = {"horizontal_uncertainty": 5.0, "depth_uncertainty": 10.0, "n_trials": 100}
#: Locations that are exact, or nearly.
EXACT = {"horizontal_uncertainty": 0.01, "depth_uncertainty": 0.01, "n_trials": 3}
COLUMNS = ["event_id", "strike", "dip", "normal_uncertainty", "planarity"]
COLUMNS += ["n_events", "plane_fraction"]


def fault(seed=0, n=150, strike=30.0, dip=60.0, half=300.0, **columns) -> pd.DataFrame:
    points = on_fault(np.random.default_rng(seed), n, strike, dip, half)
    return located(points, **columns)


def off(planes: pd.DataFrame, strike: float, dip: float) -> np.ndarray:
    """The angles (degrees) between the planes and a known one."""
    found = normal(planes["strike"].to_numpy(), planes["dip"].to_numpy())
    return angle(found, normal(np.array(strike), np.array(dip)))


def test_two_faults_that_cross():
    rng = np.random.default_rng(1)
    faults = {(30.0, 60.0): 300, (120.0, 85.0): 300}
    points = [on_fault(rng, n, *plane, 600.0) for plane, n in faults.items()]
    observed = np.concatenate(points) + rng.normal(size=(600, 3)) * [5.0, 5.0, 10.0]
    planes = catalog.event_planes(
        {"events": located(observed)}, max_separation=150.0, **GIVEN
    )
    assert list(planes) == COLUMNS
    assert planes["event_id"].tolist() == [f"event {i}" for i in range(600)]
    assert planes["n_events"].dtype == np.int64
    assert planes.attrs == {"confidence_level": 95.0}
    for k, plane in enumerate(faults):
        of_one = planes.iloc[300 * k : 300 * (k + 1)]
        # Where the other fault is out of reach.
        to_other = points[k] @ normal(*map(np.array, list(faults)[1 - k]))
        alone = of_one[np.abs(to_other) > 180.0]
        # Those at the edges have too few events around them.
        inside = alone["n_events"] >= 10
        assert inside.sum() > 150
        assert alone.loc[inside, "strike"].notna().mean() > 0.98
        away = off(alone.dropna(), *plane)
        assert np.median(away) < 2.5
        assert np.mean(away <= alone.dropna()["normal_uncertainty"]) >= 0.95


def test_the_cone_against_samples_drawn_here():
    """One group of events, all within reach of each other, so every sample
    has one plane, which numpy finds too."""
    rng = np.random.default_rng(6)
    points = on_fault(rng, 12, 40.0, 55.0, 100.0) + rng.normal(size=(12, 3)) * [3, 3, 6]
    n = 20_000
    samples = points + rng.normal(size=(n, 12, 3)) * [3, 3, 6]
    samples -= samples.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum("nia,nib->nab", samples, samples) / 11)
    normals = vectors[values[:, 1] > np.maximum(5 * values[:, 0], 16.0), :, 0]
    mean = np.linalg.eigh(normals.T @ normals)[1][:, -1]
    angles = angle(normals, mean)
    errors = {"horizontal_uncertainty": 3.0, "depth_uncertainty": 6.0}
    for level in (50.0, 95.0):
        plane = catalog.event_planes(
            {"events": located(points)},
            max_separation=1000.0,
            n_trials=n,
            settings={"confidence_level": level},
            **errors,
        ).iloc[0]
        assert plane["plane_fraction"] == pytest.approx(len(normals) / n, abs=0.01)
        assert angle(normal(plane["strike"], plane["dip"]), mean) < 0.2
        cone = np.percentile(angles, level)
        assert plane["normal_uncertainty"] == pytest.approx(cone, rel=0.03)


def test_events_without_a_plane():
    """Few events, or events that are not on a plane, keep their rows."""
    rng = np.random.default_rng(2)
    cloud = rng.uniform(-300.0, 300.0, (300, 3))
    lonely = [[5000.0, 0.0, 0.0]]
    events = located(np.concatenate([cloud, lonely]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        planes = catalog.event_planes({"events": events}, max_separation=200.0, **GIVEN)
    assert len(planes) == 301
    without = planes[planes["strike"].isna()]
    assert len(without) > 295
    for name in ("dip", "normal_uncertainty", "planarity"):
        assert without[name].isna().all()
    assert (without["plane_fraction"] < 0.8).all()
    assert planes["n_events"].iloc[-1] == 1 and planes["plane_fraction"].iloc[-1] == 0


#: The same errors in every form: 6 m to the north, 3 m to the east, and
#: 9 m of depth, one standard deviation each.
METRE = np.degrees(1 / 6371000.0)
FORMS = {
    "ellipse": {
        "max_horizontal_uncertainty": 6.0,
        "min_horizontal_uncertainty": 3.0,
        "azimuth_max_horizontal_uncertainty": 0.0,
        "depth_uncertainty": 9.0,
        "horizontal_uncertainty": 100.0,  # (the ellipse comes first)
        "latitude_uncertainty": 1.0,
    },
    "ellipse at 95 %": {
        "max_horizontal_uncertainty": 6.0 * 2.447747,
        "min_horizontal_uncertainty": 3.0 * 2.447747,
        "azimuth_max_horizontal_uncertainty": 180.0,
        "confidence_level": 95.0,
        "depth_uncertainty": 9.0 * 1.959964,
        "depth_confidence_level": 95.0,
    },
    "latitude and longitude": {
        "latitude_uncertainty": 6.0 * METRE,
        "longitude_uncertainty": 3.0 * METRE / np.cos(np.radians(46.0)),
        "depth_uncertainty": 9.0,
    },
}


def test_the_forms_of_location_errors():
    results = {
        name: catalog.event_planes(
            {"events": fault(**form)}, max_separation=150.0, n_trials=50
        )
        for name, form in FORMS.items()
    }
    first = results.pop("ellipse")
    assert first["strike"].notna().mean() > 0.9
    for name, planes in results.items():
        # (Turned by 180 degrees, the errors have the opposite sign. Along the
        # meridian a plane, too, has other events in its samples.)
        same = name != "ellipse at 95 %"
        assert np.nanmedian(off(planes, 30.0, 60.0)) < 2.0
        spread = planes["normal_uncertainty"] / first["normal_uncertainty"]
        assert np.nanmedian(spread) == pytest.approx(1.0, abs=0.01 if same else 0.1)


def test_a_circle_is_the_keyword():
    circle = fault(horizontal_uncertainty=5.0, depth_uncertainty=10.0)
    own = catalog.event_planes({"events": circle}, max_separation=150.0, n_trials=100)
    planes = catalog.event_planes({"events": fault()}, max_separation=150.0, **GIVEN)
    pd.testing.assert_frame_equal(own, planes)
    # An event's own error comes before the keyword; 0 is not one.
    other = {"horizontal_uncertainty": 50.0, "depth_uncertainty": 80.0}
    own = catalog.event_planes(
        {"events": circle}, max_separation=150.0, n_trials=100, **other
    )
    pd.testing.assert_frame_equal(own, planes)
    none = fault(horizontal_uncertainty=0.0, depth_uncertainty=0.0)
    pd.testing.assert_frame_equal(
        catalog.event_planes({"events": none}, max_separation=150.0, **GIVEN), planes
    )


def test_events_that_cannot_be_used_are_left_out():
    events = fault(horizontal_uncertainty=5.0, depth_uncertainty=10.0)
    whole = catalog.event_planes({"events": events}, max_separation=1e4, n_trials=10)
    assert (whole["n_events"] == 150).all()
    events.loc[3, "horizontal_uncertainty"] = np.nan
    events.loc[4, "depth"] = np.nan
    events.loc[5, "time"] = pd.NaT  # (which nothing needs without a limit)
    with pytest.warns(EventSkippedWarning) as caught:
        planes = catalog.event_planes(
            {"events": events}, max_separation=1e4, n_trials=10
        )
    messages = [str(w.message) for w in caught]
    assert len(messages) == 2 and caught[0].filename == __file__
    assert "without latitude, longitude, depth left out: event 4" in messages[0]
    assert "horizontal_uncertainty and depth_uncertainty" in messages[1]
    assert "event 3" in messages[1]
    left = events["event_id"].drop([3, 4])
    assert planes["event_id"].tolist() == left.tolist()
    assert (planes["n_events"] == 148).all()
    with pytest.warns(EventSkippedWarning, match="depth, time left out: event 4, ev"):
        planes = catalog.event_planes(
            {"events": events},
            max_separation=1e4,
            max_time_separation=1e9,
            n_trials=10,
        )
    assert planes["event_id"].tolist() == left.drop(5).tolist()


def test_no_location_errors_at_all():
    for events in (fault(), fault(horizontal_uncertainty=5.0)):
        with pytest.raises(ValueError, match="give horizontal_uncertainty and"):
            catalog.event_planes({"events": events}, max_separation=150.0)


def test_max_time_separation_is_in_seconds():
    planes = catalog.event_planes(
        {"events": fault()}, max_separation=1e4, max_time_separation=20.0, **EXACT
    )
    i = np.arange(150)
    near = np.abs(i[:, None] - i) <= 20
    assert planes["n_events"].tolist() == near.sum(axis=1).tolist()


def test_no_limits_of_distance_and_time():
    """``inf`` gives what limits beyond everything give, to rounding: the
    neighbors are summed in another order."""
    source = {"events": fault()}
    none, far = (
        catalog.event_planes(
            source, max_separation=value, max_time_separation=value, **GIVEN
        )
        for value in (np.inf, 1e12)
    )
    assert none["n_events"].max() == len(none)
    pd.testing.assert_frame_equal(none, far, check_exact=False, rtol=1e-9)


def test_the_order_of_the_events_does_not_matter():
    events = fault()
    planes = catalog.event_planes({"events": events}, max_separation=150.0, **EXACT)
    assert np.nanmax(off(planes, 30.0, 60.0)) < 0.01
    shuffled = events.sample(frac=1.0, random_state=1)
    again = catalog.event_planes({"events": shuffled}, max_separation=150.0, **EXACT)
    assert again["event_id"].tolist() == shuffled["event_id"].tolist()
    planes = planes.set_index("event_id").loc[shuffled["event_id"]].reset_index()
    pd.testing.assert_series_equal(again["n_events"], planes["n_events"])
    np.testing.assert_allclose(again["dip"], planes["dip"], atol=0.01)


def test_a_fault_across_the_antimeridian():
    events = fault(latitude=-20.0, longitude=180.0)
    events["longitude"] = (events["longitude"] + 180.0) % 360.0 - 180.0
    assert events["longitude"].min() < -179 and events["longitude"].max() > 179
    planes = catalog.event_planes({"events": events}, max_separation=150.0, **EXACT)
    assert off(planes, 30.0, 60.0).max() < 0.01


def test_obspy_catalogs():
    events = [
        ev.Event(
            origins=[
                ev.Origin(
                    time=UTCDateTime(2024, 1, 1),
                    latitude=e.latitude,
                    longitude=e.longitude,
                    depth=e.depth,
                    depth_errors=ev.QuantityError(uncertainty=10.0),
                    origin_uncertainty=ev.OriginUncertainty(horizontal_uncertainty=5.0),
                )
            ]
        )
        for e in fault().itertuples()
    ]
    planes = catalog.event_planes(
        ev.Catalog(events), max_separation=150.0, n_trials=100
    )
    assert planes["event_id"].tolist() == [str(e.resource_id) for e in events]
    expected = catalog.event_planes({"events": fault()}, max_separation=150.0, **GIVEN)
    pd.testing.assert_frame_equal(planes[COLUMNS[1:]], expected[COLUMNS[1:]])


def test_a_catalog_without_usable_events():
    for events in (fault().iloc[:0], fault().assign(depth=np.nan)):
        with pytest.raises(ValueError, match=r"^no event has an origin with latitude"):
            catalog.event_planes({"events": events}, max_separation=150.0, **GIVEN)


def test_options_are_checked_before_the_catalog_is_read():
    for name, value in {
        "max_separation": 0.0,
        "max_time_separation": -1.0,
        "min_events": 3,
        "n_trials": 2,
        "horizontal_uncertainty": 0.0,
        "depth_uncertainty": np.inf,
    }.items():
        with pytest.raises(ValueError, match=f"^{name}: "):
            catalog.event_planes(Unreadable(), **{"max_separation": 1.0, name: value})
    for settings in ({"min_planarity": np.nan}, {"confidence_level": 100.0}):
        with pytest.raises(ValueError, match=f"^{next(iter(settings))}: "):
            catalog.event_planes(Unreadable(), max_separation=1.0, settings=settings)
    with pytest.raises(ValueError, match="no 'min_plane_fraction'; there are"):
        catalog.event_planes(
            Unreadable(), max_separation=1.0, settings={"min_plane_fraction": 0.5}
        )


def test_confidence_levels():
    low, exact, high = (
        catalog.event_planes(
            {"events": fault()},
            max_separation=150.0,
            settings={"confidence_level": level},
            **GIVEN,
        )
        for level in (50.0, None, 99.99)
    )
    angles = [x["normal_uncertainty"].dropna() for x in (low, exact, high)]
    assert (angles[0] < angles[1]).all() and (angles[1] < angles[2]).all()
    assert low.attrs["confidence_level"] == 50.0
