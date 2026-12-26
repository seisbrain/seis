"""`seis.catalog.fault_planes()` on faults that are known, and
`seis.catalog.compare_planes()` with mechanisms and stresses that are."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from catalog_helpers import angle, located, normal, on_fault
from shared import Unreadable

from seis import catalog
from seis.source import satsi
from seis.warnings import EventSkippedWarning, PoorFitWarning

GIVEN = {"horizontal_uncertainty": 10.0, "depth_uncertainty": 20.0}
PLANES = ["plane_id", "latitude", "longitude", "depth", "strike", "dip", "length"]
PLANES += ["width", "n_events", "planarity", "thickness", "normal_uncertainty"]
PLANES += ["plane_fraction"]
MEMBERS = ["event_id", "plane_id", "membership"]
#: Strike, dip, half the side and the centre (north, east, up; m) of faults
#: that do not meet, with the number of events on each.
FAULTS = [
    (20.0, 85.0, 700.0, (0.0, 0.0, 0.0), 300),
    (110.0, 50.0, 500.0, (900.0, 1500.0, -200.0), 200),
    (250.0, 15.0, 400.0, (-1300.0, -700.0, -600.0), 100),
]
ANGLES = [fault[:2] for fault in FAULTS]


def places(scattered=30) -> tuple[np.ndarray, np.ndarray]:
    """Events on the faults and anywhere among them, as they are located, and
    the fault of each (-1: none)."""
    rng = np.random.default_rng(0)
    points = [on_fault(rng, n, s, d, half) + at for s, d, half, at, n in FAULTS]
    points.append(rng.uniform(-2000, 2000, (scattered, 3)))
    of = np.repeat([0, 1, 2, -1], [len(x) for x in points])
    points = np.concatenate(points)
    return points + rng.normal(size=points.shape) * [10.0, 10.0, 20.0], of


def off(planes: pd.DataFrame, strike, dip) -> np.ndarray:
    """The angles (degrees) between planes and known ones."""
    found = normal(planes["strike"].to_numpy(), planes["dip"].to_numpy())
    return angle(found, normal(np.asarray(strike, float), np.asarray(dip, float)))


def test_known_faults():
    points, of = places(scattered=0)
    planes, members = catalog.fault_planes({"events": located(points)}, **GIVEN)
    assert list(planes) == PLANES and list(members) == MEMBERS
    assert planes.attrs == {"confidence_level": 95.0}
    assert members["event_id"].tolist() == [f"event {i}" for i in range(600)]
    assert planes["plane_id"].tolist() == [0, 1, 2]
    for table in (planes, members):
        assert table["plane_id"].dtype == np.int64
    away = off(planes, *np.transpose(ANGLES))
    assert (away < 2.0).all() and (away <= planes["normal_uncertainty"]).all()
    on = members["plane_id"].to_numpy()
    assert planes["n_events"].tolist() == [np.sum(on == k) for k in range(3)]
    for k, (_, _, half, at, _) in enumerate(FAULTS):
        assert np.mean(on[of == k] == k) > 0.95
        row = planes.iloc[k]
        assert row[["length", "width"]].between(1.85 * half, 2.15 * half).all()
        centre = located(np.array([at])).iloc[0]
        assert abs(row["latitude"] - centre["latitude"]) * 111_000 < 0.1 * half
        assert abs(row["longitude"] - centre["longitude"]) * 77_000 < 0.1 * half
        assert abs(row["depth"] - centre["depth"]) < 0.1 * half


def test_scattered_events():
    points, of = places(scattered=30)
    planes, members = catalog.fault_planes({"events": located(points)}, **GIVEN)
    assert len(planes) == 3
    # Those that are near a fault by chance pull its plane.
    away = off(planes, *np.transpose(ANGLES))
    assert (away <= planes["normal_uncertainty"]).all()
    on, sure = members["plane_id"].to_numpy(), members["membership"].to_numpy()
    assert np.isnan(sure).tolist() == (on < 0).tolist()
    for k in range(3):
        assert np.mean(on[of == k] == k) > 0.95 and np.mean(of[on == k] == k) > 0.95
    assert np.median(sure[(on >= 0) & (on == of)]) > 0.98
    assert (on[of == -1] == -1).mean() > 0.5


@pytest.mark.parametrize("scattered", [20, 60, 150])
@pytest.mark.parametrize("n_faults", [1, 3])
def test_scattered_events_do_not_make_a_fault_larger(n_faults, scattered):
    """Those between faults that are far apart are of none, and no fault is
    lost to them."""
    sizes = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        faults = FAULTS[:n_faults]
        points = [on_fault(rng, n, s, d, half) + at for s, d, half, at, n in faults]
        points.append(rng.uniform(-4000, 4000, (scattered, 3)))
        points = np.concatenate(points)
        points += rng.normal(size=points.shape) * [10.0, 10.0, 20.0]
        planes, _ = catalog.fault_planes(
            {"events": located(points)}, n_trials=50, **GIVEN
        )
        assert len(planes) == n_faults
        away = off(planes, *np.transpose(ANGLES[:n_faults]))
        assert (away < 3.0).all()
        sides = planes[["length", "width"]].to_numpy()
        sizes.append(sides / [[2 * half] for _, _, half, _, _ in faults])
    assert np.median(sizes, axis=0) == pytest.approx(1.0, abs=0.05)
    assert np.max(sizes) < 1.2


def test_faults_with_few_events_at_their_ends():
    """They are of it, though 23 times fewer are there than in the middle."""
    sizes = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        points = []
        for east in (0.0, 4000.0):
            spread = rng.normal(size=(2, 600))
            a, b = (x[np.abs(x) < 2.5][:400] for x in spread)
            points.append(np.stack([400.0 * a, np.full(400, east), 300.0 * b], axis=1))
        points = np.concatenate(points)
        points += rng.normal(size=points.shape) * [10.0, 10.0, 20.0]
        planes, members = catalog.fault_planes(
            {"events": located(points)}, n_trials=20, **GIVEN
        )
        assert len(planes) == 2
        for plane in (0, 1):
            on = points[members["plane_id"] == plane]
            sizes.append(np.ptp(on[:, [0, 2]], axis=0) / [2000.0, 1500.0])
    assert np.median(sizes) > 0.9


@pytest.mark.parametrize("scattered", [0, 20, 60])
def test_a_fault_alone(scattered):
    """An aftershock sequence on one fault, with other events around it."""
    rng = np.random.default_rng(2)
    points = on_fault(rng, 200, 30.0, 60.0, 500.0)
    points = np.concatenate([points, rng.uniform(-2000, 2000, (scattered, 3))])
    points += rng.normal(size=points.shape) * [10.0, 10.0, 20.0]
    planes, members = catalog.fault_planes({"events": located(points)}, **GIVEN)
    assert len(planes) == 1
    assert off(planes, 30.0, 60.0)[0] < planes["normal_uncertainty"][0]
    assert off(planes, 30.0, 60.0)[0] < 2.0
    on = members["plane_id"].to_numpy() == 0
    assert on[:200].mean() > 0.95 and on[200:].sum() <= 0.15 * scattered


@pytest.mark.parametrize("half", [200.0, 8000.0])
@pytest.mark.parametrize("error", [0.01, 5.0])
def test_events_exactly_on_a_fault(half, error):
    """They are off a plane by the curvature of the Earth only."""
    points = on_fault(np.random.default_rng(4), 100, 30.0, 20.0, half)
    north, east, up = points.T
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(100)],
            "time": pd.Timestamp("2024-01-01"),
            "latitude": north / 110_574,
            "longitude": east / 111_320,
            "depth": 10_000 - up,
        }
    )
    planes, _ = catalog.fault_planes(
        {"events": events}, horizontal_uncertainty=error, depth_uncertainty=error
    )
    assert len(planes) == 1 and planes["n_events"][0] >= 95
    assert off(planes, 30.0, 20.0)[0] < 0.2


@pytest.mark.parametrize(
    ("dip", "width", "error"),
    [(60.0, 150.0, 32.0), (45.0, 300.0, 5.0)],
    ids=["as stated", "smaller than stated"],
)
def test_depths_less_sure_than_epicentres(dip, width, error):
    """The errors neither make a fault steeper nor wider, and if they are
    stated too large, it isn't turned the other way."""
    stated = {"horizontal_uncertainty": 5.0, "depth_uncertainty": 32.0}
    found = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        points = on_fault(rng, 300, 45.0 * seed, dip, width, width)
        points += rng.normal(size=points.shape) * [5.0, 5.0, error]
        planes, members = catalog.fault_planes(
            {"events": located(points)}, n_trials=100, **stated
        )
        assert len(planes) == 1
        on = points[members["plane_id"] == 0]
        across = on @ normal(*planes[["strike", "dip"]].to_numpy()[0])
        assert planes["thickness"][0] == pytest.approx(across.std(), rel=1e-3)
        away = off(planes, 45.0 * seed, dip)
        found.append(planes.assign(held=away <= planes["normal_uncertainty"]))
    found = pd.concat(found)
    assert found["dip"].median() == pytest.approx(dip, abs=2.0)
    assert found["width"].median() == pytest.approx(width, rel=0.08)
    # (14 for the first fault if a trial takes the errors off only once.)
    assert found["normal_uncertainty"].median() < 8.0
    assert found["held"].sum() >= 7


@pytest.mark.parametrize("plunge", [0.0, 20.0])
@pytest.mark.parametrize(
    ("n", "length", "error"),
    [
        (50, 400, 15.0),
        (50, 400, 32.0),
        (300, 400, 15.0),
        (300, 400, 32.0),
        (30, 200, 100.0),  # The errors spread these farther than the line does.
    ],
)
def test_a_line_with_unsure_depths(n, length, error, plunge):
    """Its events are above each other by their errors only."""
    rng = np.random.default_rng(19)
    down = np.radians(plunge)
    along = np.array([np.cos(down), 0.0, -np.sin(down)])
    points = rng.uniform(-length / 2, length / 2, (n, 1)) * along
    points += rng.normal(size=points.shape) * [5.0, 5.0, error]
    planes, members = catalog.fault_planes(
        {"events": located(points)},
        horizontal_uncertainty=5.0,
        depth_uncertainty=error,
    )
    assert len(planes) == 0 and (members["plane_id"] == -1).all()


def test_one_source_with_an_error_ellipse():
    """The errors alone make a cloud that is long to the north, and deep."""
    rng = np.random.default_rng(10)
    points = rng.normal(size=(200, 3)) * np.hypot(10.0, [60.0, 20.0, 80.0])
    events = located(
        points,
        max_horizontal_uncertainty=60.0,
        min_horizontal_uncertainty=20.0,
        azimuth_max_horizontal_uncertainty=0.0,
        depth_uncertainty=80.0,
    )
    planes, _ = catalog.fault_planes({"events": events})
    assert len(planes) == 0


def test_a_thick_fault_zone():
    rng = np.random.default_rng(7)
    points = on_fault(rng, 300, 30.0, 60.0, 1000.0)
    across = normal(np.array(30.0), np.array(60.0))
    points += rng.uniform(-150, 150, (300, 1)) * across
    planes, _ = catalog.fault_planes({"events": located(points)}, **GIVEN)
    assert len(planes) == 1 and planes["n_events"][0] > 270
    assert off(planes, 30.0, 60.0)[0] < 3.0
    assert planes["thickness"][0] == pytest.approx(300.0 / np.sqrt(12), rel=0.1)


def test_the_thickness_of_a_plane():
    """It is the RMS distance of its events from it."""
    points, _ = places()
    planes, members = catalog.fault_planes({"events": located(points)}, **GIVEN)
    for plane in planes.itertuples():
        on = points[members["plane_id"] == plane.plane_id]
        across = normal(np.array(plane.strike), np.array(plane.dip))
        away = (on - on.mean(axis=0)) @ across
        # (The vertical turns across the catalog.)
        assert plane.thickness == pytest.approx(np.sqrt(np.mean(away**2)), rel=1e-3)


def test_the_size_of_a_plane():
    """It is that of a rectangle which its events fill evenly, and one of them
    far out hardly changes it."""
    points, _ = places()
    planes, members = catalog.fault_planes({"events": located(points)}, **GIVEN)
    for plane in planes.itertuples():
        on = points[members["plane_id"] == plane.plane_id]
        s, d = np.radians([plane.strike, plane.dip])
        along = [np.cos(s), np.sin(s), 0.0]
        down = [-np.sin(s) * np.cos(d), np.cos(s) * np.cos(d), -np.sin(d)]
        for side, axis in ((plane.length, along), (plane.width, down)):
            spread = np.std(on @ np.array(axis), ddof=1)
            assert side == pytest.approx(np.sqrt(12) * spread, rel=2e-3)
        centre = located(on.mean(axis=0)[None]).iloc[0]
        assert plane.latitude == pytest.approx(centre["latitude"], abs=1e-5)
        assert plane.longitude == pytest.approx(centre["longitude"], abs=1e-5)
        assert plane.depth == pytest.approx(centre["depth"], abs=1.0)


def test_two_faults_do_not_become_one():
    """Two faults that cross, whose events are flat together, are not one."""
    rng = np.random.default_rng(8)
    for angle_between in (45.0, 70.0):
        points = [on_fault(rng, 200, x, 90.0, 500.0) for x in (0.0, angle_between)]
        points = np.concatenate(points) + rng.normal(size=(400, 3)) * [10.0, 10.0, 20.0]
        planes, _ = catalog.fault_planes({"events": located(points)}, **GIVEN)
        away = np.minimum(off(planes, 0.0, 90.0), off(planes, angle_between, 90.0))
        assert (away < 5.0).all()


def test_no_fault_at_all():
    rng = np.random.default_rng(3)
    for scale in ([3000.0, 3000.0, 3000.0], [3000.0, 1.0, 1.0]):
        cloud = located(rng.uniform(-0.5, 0.5, (300, 3)) * scale)
        planes, members = catalog.fault_planes({"events": cloud}, n_trials=50, **GIVEN)
        assert len(planes) == 0 and len(members) == 300


def test_planes_that_too_few_trials_find():
    """A lower limit returns them."""
    rng = np.random.default_rng(1)
    points = [on_fault(rng, 40, 110.0, 50.0, 300.0), rng.uniform(-1500, 1500, (20, 3))]
    points = np.concatenate(points)
    events = {"events": located(points + rng.normal(size=points.shape) * [10, 10, 20])}
    planes, members = catalog.fault_planes(events, **GIVEN)
    assert len(planes) == 0 and (members["plane_id"] == -1).all()
    settings = {"min_plane_fraction": 0.5}
    planes, members = catalog.fault_planes(events, settings=settings, **GIVEN)
    (plane,) = planes.itertuples()
    assert off(planes, 110.0, 50.0)[0] < 3.0
    assert 0.5 < plane.plane_fraction < 0.8
    assert plane.n_events == np.sum(members["plane_id"] == 0)


@pytest.mark.parametrize("which", ["event_planes", "fault_planes"])
def test_fixed_depths(which):
    """They are on a level plane, which looks like a fault."""
    given = {"n_trials": 20, **GIVEN}
    if which == "event_planes":
        given["max_separation"] = 300.0
    find = getattr(catalog, which)
    events = located(places()[0])
    events.loc[:59, "depth"] = 5000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        find({"events": events}, **given)
    events["depth_type"] = "from location"
    events.loc[[3, 5], "depth_type"] = "operator assigned"
    match = "^2 event.* fixed .*leave them out: event 3, event 5$"
    with pytest.warns(PoorFitWarning, match=match) as caught:
        find({"events": events}, **given)
    assert [x.filename for x in caught] == [__file__]


def same_in_any_order(events: pd.DataFrame, **parameters) -> pd.DataFrame:
    """The planes of ``events``, which are the same for other orders of them."""
    planes, members = catalog.fault_planes({"events": events}, **parameters)
    for order in range(3):
        shuffled = events.sample(frac=1.0, random_state=order)
        again, other = catalog.fault_planes({"events": shuffled}, **parameters)
        pd.testing.assert_frame_equal(again, planes, check_exact=True)
        of_event = members.set_index("event_id").loc[shuffled["event_id"]]
        pd.testing.assert_frame_equal(other, of_event.reset_index(), check_exact=True)
    return planes


def test_the_order_of_the_events_does_not_matter():
    assert len(same_in_any_order(located(places()[0]), **GIVEN)) == 3


def test_the_order_does_not_decide_on_an_unsure_plane():
    """About 80 % of the trials find this plane, which is the limit."""
    rng = np.random.default_rng(12)
    points = on_fault(rng, 80, 30.0, 60.0, 500.0)
    points += rng.normal(size=points.shape) * [20.0, 20.0, 40.0]
    errors = {"horizontal_uncertainty": 100.0, "depth_uncertainty": 200.0}
    found = [
        len(same_in_any_order(located(points), seed=seed, **errors))
        for seed in range(8)
    ]
    assert set(found) == {0, 1}


def test_faults_across_the_antimeridian():
    here = located(places(scattered=0)[0], latitude=-20.0, longitude=180.0)
    here["longitude"] = (here["longitude"] + 180.0) % 360.0 - 180.0
    planes, _ = catalog.fault_planes({"events": here}, **GIVEN)
    assert (off(planes, *np.transpose(ANGLES)) < 2.0).all()
    assert (planes["longitude"].abs() > 179.9).all()


def test_events_that_cannot_be_used_are_left_out():
    events = located(places()[0], horizontal_uncertainty=10.0, depth_uncertainty=20.0)
    whole, _ = catalog.fault_planes({"events": events})
    assert len(whole) == 3
    events.loc[3, "depth_uncertainty"] = np.nan
    events.loc[4, "depth"] = np.nan
    with pytest.warns(EventSkippedWarning, match="event [34]$"):
        planes, members = catalog.fault_planes({"events": events})
    assert members["event_id"].tolist() == events["event_id"].drop([3, 4]).tolist()
    assert len(planes) == 3
    with pytest.raises(ValueError, match="give horizontal_uncertainty and"):
        catalog.fault_planes({"events": located(places()[0])})


def test_depth_errors_of_zero_count_as_none():
    """Their events are left out, and the planes are those of the others."""
    events = located(places()[0], horizontal_uncertainty=10.0, depth_uncertainty=20.0)
    others, _ = catalog.fault_planes({"events": events.drop([3, 4])}, n_trials=20)
    events.loc[3, "depth_uncertainty"] = 0.0
    events.loc[4, "depth_uncertainty"] = np.nan
    match = "^2 event.* without location errors .*event 3, event 4$"
    with pytest.warns(EventSkippedWarning, match=match):
        planes, _ = catalog.fault_planes({"events": events}, n_trials=20)
    pd.testing.assert_frame_equal(planes, others, check_exact=True)


def test_a_catalog_without_usable_events():
    events = located(places()[0]).assign(latitude=np.nan)
    with pytest.raises(ValueError, match=r"^no event has an origin with latitude"):
        catalog.fault_planes({"events": events}, **GIVEN)


def test_events_without_a_time():
    """Nothing depends on it."""
    events = located(places()[0])
    planes, _ = catalog.fault_planes({"events": events}, n_trials=20, **GIVEN)
    events["time"] = pd.NaT
    again, _ = catalog.fault_planes({"events": events}, n_trials=20, **GIVEN)
    pd.testing.assert_frame_equal(again, planes)


def test_options_are_checked_before_the_catalog_is_read():
    for name, value in {
        "max_neighbors": 9,
        "max_separation": 0.0,
        "min_events": 3,
        "n_trials": 2,
        "horizontal_uncertainty": 0.0,
        "depth_uncertainty": np.inf,
    }.items():
        with pytest.raises(ValueError, match=f"^{name}: "):
            catalog.fault_planes(Unreadable(), **{name: value})
    for name, value in {
        "min_planarity": np.nan,
        "min_plane_fraction": 0.0,
    }.items():
        with pytest.raises(ValueError, match=f"^{name}: "):
            catalog.fault_planes(Unreadable(), settings={name: value})


def test_no_event_has_another_in_reach():
    events = {"events": located(places()[0])}
    assert len(catalog.fault_planes(events, max_separation=1.0, **GIVEN)[0]) == 0


# --------------------------------------------------------------------------
# compare_planes
# --------------------------------------------------------------------------


def mechanisms(**columns) -> dict[str, pd.DataFrame]:
    """A catalog of events ``a``, ``b``, ... with a focal mechanism each."""
    table = pd.DataFrame(columns)
    names = [chr(ord("a") + i) for i in range(len(table))]
    return {
        "events": pd.DataFrame({"event_id": names}),
        "focal_mechanisms": table.assign(event_id=names),
    }


def table(strike, dip) -> pd.DataFrame:
    names = [chr(ord("a") + i) for i in range(len(strike))]
    return pd.DataFrame({"event_id": names, "strike": strike, "dip": dip})


def test_the_nearer_nodal_plane():
    # A reverse fault: its other plane has a strike of 210 and a dip of 30.
    given = {"strike_1": [30.0] * 5, "dip_1": [60.0] * 5, "rake_1": [90.0] * 5}
    planes = table([30.0, 40.0, 210.0, 205.0, 120.0], [60.0, 60.0, 30.0, 35.0, 90.0])
    compared = catalog.compare_planes(planes, mechanisms(**given))
    pd.testing.assert_frame_equal(compared[list(planes)], planes)
    assert compared["nodal_plane"].tolist()[:4] == [1, 1, 2, 2]
    expected = np.minimum(off(planes, 30.0, 60.0), off(planes, 210.0, 30.0))
    np.testing.assert_allclose(compared["mechanism_angle"], expected, atol=1e-6)
    assert compared["mechanism_angle"][4] == pytest.approx(90.0)
    # The same with the mechanism given by both planes, the second or none preferred.
    both = given | {"strike_2": [210.0] * 5, "dip_2": [30.0] * 5, "rake_2": [90.0] * 5}
    for preferred in (2, np.nan):
        source = mechanisms(**both, preferred_plane=[preferred] * 5)
        again = catalog.compare_planes(planes, source)
        pd.testing.assert_series_equal(
            again["mechanism_angle"], compared["mechanism_angle"]
        )
        assert again["nodal_plane"].tolist()[:4] == [1, 1, 2, 2]


def test_oblique_mechanisms():
    """The other plane is at right angles to the slip on the one given."""
    rng = np.random.default_rng(4)
    strike, dip, rake = rng.uniform([0, 5, -180], [360, 85, 180], (50, 3)).T
    s, d, r = np.radians([strike, dip, rake])
    slip = np.cos(r) * [np.cos(s), np.sin(s), 0 * s]
    slip += np.sin(r) * [np.cos(d) * np.sin(s), -np.cos(d) * np.cos(s), np.sin(d)]
    north, east, up = slip * np.where(slip[2] < 0, -1, 1)
    source = mechanisms(strike_1=strike, dip_1=dip, rake_1=rake)
    planes = pd.DataFrame(
        {
            "event_id": source["events"]["event_id"],
            "strike": np.degrees(np.arctan2(-north, east)) % 360,
            "dip": np.degrees(np.arccos(up)),
        }
    )
    compared = catalog.compare_planes(planes, source)
    assert (compared["nodal_plane"] == 2).all()
    assert compared["mechanism_angle"].max() < 1e-4


def test_events_without_a_plane_or_a_mechanism():
    source = mechanisms(
        strike_1=[30.0, np.nan], dip_1=[60.0, np.nan], rake_1=[90.0, np.nan]
    )
    planes = table([30.0, 30.0, 30.0, np.nan], [60.0, 60.0, 60.0, np.nan])
    planes["event_id"] = ["a", "b", "elsewhere", "a"]
    stress = {"tensor": TENSOR}
    with pytest.warns(EventSkippedWarning, match="focal mechanism left out: b"):
        compared = catalog.compare_planes(planes, source, stress=stress)
    assert compared["mechanism_angle"].isna().tolist() == [False, True, True, True]
    assert compared["nodal_plane"].isna().tolist() == [False, True, True, True]
    assert compared["instability"].isna().tolist() == [False, False, False, True]
    # Without any mechanism there is only the stress to compare with.
    without = planes.assign(event_id="elsewhere")
    again = catalog.compare_planes(without, source, stress=stress)
    pd.testing.assert_series_equal(again["instability"], compared["instability"])
    assert again[["nodal_plane", "mechanism_angle"]].isna().all(axis=None)
    match = r"^no event has both a plane and a focal mechanism in the catalog \("
    for given in (without, planes.assign(strike=np.nan)):
        with pytest.raises(ValueError, match=match):
            catalog.compare_planes(given, source)


#: S1 to the north, S2 up and S3 to the east, with phi = 0.4: tension is
#: positive, S1 - S3 = 1, and the trace is 0.
S1, S2, S3 = np.array([0.0, 0.6, 1.0]) - 1.6 / 3
TENSOR = np.array([S2, S1, S3, 0.0, 0.0, 0.0])


def test_instability_of_known_planes():
    """Vavryčuk's equation 16 along the principal axes."""
    rng = np.random.default_rng(5)
    strike, dip = rng.uniform(0, 360, 200), rng.uniform(0, 90, 200)
    north, east, up = normal(strike, dip).T
    along = S1 * north**2 + S2 * up**2 + S3 * east**2
    square = (S1 * north) ** 2 + (S2 * up) ** 2 + (S3 * east) ** 2
    shear = np.sqrt(square - along**2)
    values = []
    for mu in satsi.SETTINGS["friction"]:
        # The plane that fails first has these tractions.
        first = 0.5 / np.hypot(1, mu)
        middle = 0.5 * (S1 + S3) + 0.5 * mu / np.hypot(1, mu)
        values.append((shear + mu * (along - S1)) / (first + mu * (middle - S1)))
    source = mechanisms(strike_1=strike, dip_1=dip, rake_1=np.zeros(200))
    planes = pd.DataFrame(
        {"event_id": source["events"]["event_id"], "strike": strike, "dip": dip}
    )
    stress = {"tensor": TENSOR}
    compared = catalog.compare_planes(planes, source, stress=stress)
    np.testing.assert_allclose(
        compared["instability"], np.median(values, axis=0), atol=1e-12
    )
    # Vertical planes: across S1 (0), across S3 (closed by nothing, but
    # without shear), and 27 degrees from S1, which fails first at a friction
    # of 0.7, the middle one.
    planes = table([90.0, 0.0, 0.5 * np.degrees(np.arctan(1 / 0.7))], [90.0] * 3)
    source = mechanisms(strike_1=[0.0] * 3, dip_1=[90.0] * 3, rake_1=[0.0] * 3)
    low, across, best = catalog.compare_planes(planes, source, stress=stress)[
        "instability"
    ]
    assert low == pytest.approx(0.0, abs=1e-12)
    assert 0.5 < across < 0.8 and 0.99 < best <= 1.0


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("dip", 120.0),
        ("dip", -60.0),
        ("dip", np.inf),
        ("strike", np.inf),
        ("strike", -np.inf),
    ],
)
def test_angles_that_are_no_plane(column, value):
    source = mechanisms(strike_1=[30.0] * 2, dip_1=[60.0] * 2, rake_1=[90.0] * 2)
    planes = table([np.nan, 30.0], [np.nan, 60.0])
    planes.loc[1, column] = value
    with pytest.raises(ValueError, match=f"^{column}: must be"):
        catalog.compare_planes(planes, source)


@pytest.mark.filterwarnings("ignore::seis.warnings.PoorFitWarning")
def test_a_stress_of_satsi():
    """Mechanisms of faults close to failure in a stress, found again."""
    rng = np.random.default_rng(6)
    n = 60
    # Strike-slip on planes 27 degrees to either side of S1 (north).
    side = rng.choice([-1.0, 1.0], n)
    strike = (side * 27.5 + rng.normal(0, 6, n)) % 360
    dip = 90 - np.abs(rng.normal(0, 8, n))
    rake = np.where(side > 0, 0.0, 180.0) + rng.normal(0, 8, n)
    source = mechanisms(strike_1=strike, dip_1=dip, rake_1=rake)
    stress, _ = satsi.stress_tensor(source, n_bootstrap=0)
    planes = pd.DataFrame(
        {"event_id": source["events"]["event_id"], "strike": strike, "dip": dip}
    )
    compared = catalog.compare_planes(planes, source, stress=stress)
    assert (compared["nodal_plane"] == 1).all()
    assert compared["mechanism_angle"].max() < 1e-5
    assert compared["instability"].median() > 0.9
    # A row of the stress of a field: the same mechanisms, and too few.
    groups = {event: "all" for event in planes["event_id"][1:]}
    groups[planes["event_id"][0]] = "one"
    field, _, _ = satsi.stress_field(source, groups=groups, n_bootstrap=0)
    rows = {row["group"]: row for _, row in field.iterrows()}
    of_field = catalog.compare_planes(planes, source, stress=rows["all"])
    np.testing.assert_allclose(
        of_field["instability"], compared["instability"], atol=0.05
    )
    by_name = catalog.compare_planes(planes, source, stress=dict(rows["all"]))
    pd.testing.assert_frame_equal(by_name, of_field)
    unknown = catalog.compare_planes(planes, source, stress=rows["one"])
    assert unknown["instability"].isna().all()
    for wrong in (field, {"phi": 0.5}, stress["tensor"]):
        with pytest.raises(ValueError, match=r"^stress: must be the stress of satsi"):
            catalog.compare_planes(planes, source, stress=wrong)


def test_both_kinds_of_planes():
    points, of = places(scattered=0)
    events = located(points, **GIVEN)
    planes, members = catalog.fault_planes({"events": events}, n_trials=50)
    strike, dip = np.transpose(ANGLES)
    source = {
        "events": events,
        "focal_mechanisms": pd.DataFrame(
            {
                "event_id": events["event_id"],
                "strike_1": strike[of],
                "dip_1": dip[of],
                "rake_1": 90.0,
            }
        ),
    }
    compared = catalog.compare_planes(members.merge(planes, on="plane_id"), source)
    assert compared["mechanism_angle"].median() < 2.0
    assert "membership" in compared
    of_events = catalog.event_planes(
        {"events": events}, max_separation=300.0, n_trials=20
    )
    compared = catalog.compare_planes(of_events, source)
    assert compared["mechanism_angle"].isna().equals(of_events["strike"].isna())
    assert compared["mechanism_angle"].median() < 5.0
