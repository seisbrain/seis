"""A velocity table's depths are below sea level: `locate` begins it at the depth
datum of each event's start, whatever the stations' elevations."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import seis.io as sio
from seis import core
from seis.core import geo, velocity
from seis.locate import hypoinverse as hypo

RATIO = 1.75
#: Tops (m below sea level) and P velocities (m/s) of the made-up models.
FROM_SEA = ([0.0, 3000.0, 12000.0, 30000.0], [4500.0, 5700.0, 6500.0, 8000.0])
FROM_ABOVE = ([-1000.0, 2000.0, 12000.0, 30000.0], FROM_SEA[1])
#: A slow layer above the sea, over stations that are lower than its top.
ICELAND = (
    [-1000.0, 0.0, 3000.0, 12000.0, 30000.0],
    [3500.0, 4500.0, 5700.0, 6500.0, 8000.0],
)


def first_arrival(tops, v, source, receiver, distance) -> float:
    """
    Time (s) of the first arrival in flat layers whose first reaches up without
    end, from depth ``source`` to a higher ``receiver`` (m below sea level).
    """
    tops = np.r_[-1e5, tops[1:]]
    base = np.r_[tops[1:], 1e6]

    def crossed(depth):
        """Thickness of each layer between the receiver and ``depth``."""
        thick = np.minimum(base, depth) - np.maximum(tops, receiver)
        return np.clip(thick, 0.0, None)

    def leg(thick, p):
        """Distance and intercept time of a leg at the slowness ``p``."""
        used = thick > 0
        h, u = thick[used], v[used]
        cos = np.sqrt(1.0 - (p * u) ** 2)
        return (h * p * u / cos).sum(), (h * cos / u).sum()

    up = crossed(source)
    low, high = 0.0, (1.0 - 1e-13) / v[up > 0].max()
    for _ in range(100):
        p = 0.5 * (low + high)
        low, high = (p, high) if leg(up, p)[0] < distance else (low, p)
    best = low * distance + leg(up, low)[1]
    for k in range(1, len(tops)):
        if tops[k] < source or (v[:k][base[:k] > receiver] >= v[k]).any():
            continue
        # down to the top of layer k and up to the receiver
        thick = 2.0 * crossed(tops[k]) - up
        reached, time = leg(thick, 1.0 / v[k])
        if reached <= distance:
            best = min(best, distance / v[k] + time)
    return best


def made_up(model, stations: np.ndarray, sources: np.ndarray):
    """A catalog without origins, the stations and the velocity table of exact P
    and S times from ``sources`` to ``stations`` (x, y, depth or elevation)."""
    tops, vp = (np.array(x) for x in model)
    table = velocity.layered_model(tops, vp, vp / RATIO)
    degree = 111195.0
    lat = 38.0 + np.r_[stations[:, 1], sources[:, 1]] / degree
    lon = np.r_[stations[:, 0], sources[:, 0]] / degree
    lon = -110.0 + lon / np.cos(np.radians(38.0))
    n = len(stations)
    sites = pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{k:02d}" for k in range(n)],
            "latitude": lat[:n],
            "longitude": lon[:n],
            "elevation": stations[:, 2],
        }
    )
    truth = pd.DataFrame(
        {
            "event_id": [f"smi:local/e{k:02d}" for k in range(len(sources))],
            "latitude": lat[n:],
            "longitude": lon[n:],
            "depth": sources[:, 2],
        }
    )
    picks = []
    for k, event in enumerate(truth.itertuples()):
        origin = pd.Timestamp("2030-01-01") + pd.Timedelta(hours=k)
        for site in sites.itertuples():
            distance = geo.gps2dist_azimuth(
                event.latitude, event.longitude, site.latitude, site.longitude
            )[0]
            if distance > 60_000.0:
                continue
            time = first_arrival(tops, vp, event.depth, -site.elevation, distance)
            picks += [
                {
                    "resource_id": f"{event.event_id}/{site.station}{phase}",
                    "event_id": event.event_id,
                    "network": "XX",
                    "station": site.station,
                    "time": origin + pd.Timedelta(seconds=time * ratio),
                    "phase_hint": phase,
                }
                for phase, ratio in (("P", 1.0), ("S", RATIO))
            ]
    catalog = core.EventTables(events=truth[["event_id"]], picks=pd.DataFrame(picks))
    return catalog, sites, table, truth


def ring(rng, elevation: float, x: float = 0.0) -> np.ndarray:
    """14 stations within 30 km of ``x``."""
    r = 4000.0 + 26_000.0 * np.sqrt(rng.uniform(size=14))
    a = np.arange(14) * 2.399963
    return np.c_[x + r * np.cos(a), r * np.sin(a), np.full(14, elevation)]


def sources(rng, x: float = 0.0, n: int = 30) -> np.ndarray:
    """
    Events within 12 km of ``x``, at depths of 4 to 15 km: one just above the
    layer top at 3 km can stay below it, whatever the stations' elevation.
    """
    side = 12_000.0
    x = x + rng.uniform(-side, side, n)
    return np.c_[x, rng.uniform(-side, side, n), rng.uniform(4000.0, 15_000.0, n)]


def columns(table: pd.DataFrame) -> list:
    names = ["time", "latitude", "longitude", "depth", "standard_error"]
    return table[names].to_numpy().tolist()


def locate(catalog, stations, model, program=hypo, **options) -> pd.DataFrame:
    """The origins of every event of the catalog."""
    options.setdefault("start_from", "station")
    out = hypo.origin_table(program.locate(catalog, stations, model, **options))
    out = out.query("preferred").set_index("event_id")
    assert out.index.tolist() == catalog.events["event_id"].tolist()
    assert len(out) > 0
    return out


@pytest.fixture(scope="module")
def two_groups():
    """Two networks 150 km apart, at 1500 and at 100 m."""
    rng = np.random.default_rng(5)
    stations = np.r_[ring(rng, 1500.0), ring(rng, 100.0, 150_000.0)]
    events = np.r_[sources(rng), sources(rng, 150_000.0)]
    return made_up(FROM_SEA, stations, events)


@pytest.mark.parametrize(
    ("elevation", "model", "hung"),
    [
        # median depth errors of the same layers hung from the stations: 176, 53
        # and 174 m, for 60 events
        (1500.0, FROM_SEA, 80.0),
        (1500.0, FROM_ABOVE, 25.0),
        (300.0, ICELAND, 80.0),
    ],
    ids=["model from the sea", "model from above it", "model above the stations"],
)
def test_the_truth_is_found_under_high_stations(elevation, model, hung):
    rng = np.random.default_rng(5)
    catalog, stations, table, truth = made_up(model, ring(rng, elevation), sources(rng))
    found = locate(catalog, stations, table)
    error = np.abs(found["depth"].to_numpy() - truth["depth"].to_numpy())
    assert len(error) == 30
    assert np.median(error) < 6.0 and np.quantile(error, 0.9) < 30.0
    assert (found["depth_datum"] == elevation).all()
    np.testing.assert_allclose(
        found["depth"], found["model_depth"] - elevation, atol=0.002
    )
    # as Hypoinverse has it, with the top of the table at the stations
    old = locate(catalog, stations, table, hypo.legacy)
    error = np.abs(old["depth"].to_numpy() - truth["depth"].to_numpy())
    assert np.median(error) > hung


def test_each_event_has_the_datum_of_its_own_stations(two_groups):
    catalog, stations, table, truth = two_groups
    found = locate(catalog, stations, table)
    error = np.abs(found["depth"].to_numpy() - truth["depth"].to_numpy())
    assert len(error) == 60
    assert np.median(error) < 6.0 and np.quantile(error, 0.9) < 30.0
    assert found["depth_datum"].tolist() == [1500.0] * 30 + [100.0] * 30


def test_an_event_alone_is_the_event_among_others(two_groups):
    catalog, stations, table, _ = two_groups
    together = locate(catalog, stations, table)
    for event in together.index[[0, 7, 29, 30, 44]]:
        alone = locate(catalog.select([event]), stations, table)
        assert columns(alone) == columns(together.loc[[event]])


def test_vs_and_a_ratio_are_cut_alike(two_groups):
    catalog, stations, table, _ = two_groups
    with_vs = locate(catalog, stations, table)
    ratio = locate(catalog, stations, table.drop(columns="vs"), vp_vs_ratio=RATIO)
    assert columns(with_vs) == columns(ratio)


def test_a_table_begins_at_the_datum(two_groups):
    """The layers above the datum change nothing, nor does a first layer that
    already starts there; a shift of the whole model does."""
    catalog, stations, table, _ = two_groups
    catalog = catalog.select(catalog.events["event_id"][:30].tolist())
    want = columns(locate(catalog, stations, table))
    depth, vp = table["depth"].to_numpy(), table["vp"].to_numpy()

    def model(tops, velocities):
        velocities = np.array(velocities)
        return velocity.layered_model(tops, velocities, velocities / RATIO)

    from_datum = model([-1500.0, *depth[1:]], vp)
    above = model([-4000.0, -2500.0, -1500.0, *depth[1:]], [1000.0, 2000.0, *vp])
    for same in (from_datum, above):
        assert columns(locate(catalog, stations, same)) == want
    assert columns(locate(catalog, stations, model(depth - 700.0, vp))) != want


@pytest.mark.parametrize("shift", [-1_000_000.0, 40_000.0])
def test_a_model_far_from_the_stations_is_its_last_or_first_layer(two_groups, shift):
    """Cut below all tops but the last, a model is its half-space; one that starts
    deep under the events is its first layer down to there."""
    catalog, stations, table, _ = two_groups
    far = table.assign(depth=table["depth"] + shift)
    layer = table.iloc[[-1 if shift < 0 else 0]].assign(depth=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = locate(catalog, stations, far, fix_depth=True, trial_depths=8000.0)
        want = locate(catalog, stations, layer, fix_depth=True, trial_depths=8000.0)
    assert len(got) == 60
    if shift < 0:
        assert columns(got) == columns(want)
    else:  # (where the closer stations have no head wave from 40 km)
        near = got["standard_error"] - want["standard_error"]
        assert np.abs(near).max() < 0.05


def test_crh_files_and_crust_models_are_below_the_ground(two_groups, tmp_path):
    """Hypoinverse's own models hang from the stations, a CRH file by its path too;
    the same layers as a table are below sea level."""
    catalog, stations, table, _ = two_groups
    paths = [tmp_path / f"{wave}.crh" for wave in "PS"]
    for path, wave in zip(paths, "PS", strict=True):
        hypo.io.write_crh(table, path, phase=wave)
    p, s = (hypo.io.read_crh(path) for path in paths)
    by_path = locate(catalog, stations, paths[0], s_velocity_model=paths[1])
    read = sio.read_velocity_model(paths[0], s_source=paths[1])
    assert columns(by_path) == columns(locate(catalog, stations, p, s_velocity_model=s))
    assert columns(by_path) != columns(locate(catalog, stations, read))
    # at one elevation, the table moved up to it is the file
    group = catalog.select(catalog.events["event_id"][:30].tolist())
    layers = read.to_frame()
    moved = layers.assign(depth_min=layers["depth_min"] - 1500.0)
    own = locate(group, stations, moved)
    np.testing.assert_allclose(
        own["depth"], by_path["depth"].iloc[:30], rtol=0, atol=0.01
    )
    one = locate(group, stations, str(paths[0]), vp_vs_ratio=RATIO)
    moved = moved.assign(vs=moved["vp"] / RATIO)
    np.testing.assert_allclose(
        one["depth"], locate(group, stations, moved)["depth"], rtol=0, atol=0.01
    )


def test_legacy_hangs_every_model_from_the_stations(two_groups):
    catalog, stations, table, _ = two_groups
    base = locate(catalog, stations, table, hypo.legacy)
    moved = table.assign(depth=table["depth"] - 3000.0)
    same = locate(catalog, stations, moved, hypo.legacy)
    assert columns(base) == columns(same)


def test_the_datum_is_that_of_the_start(two_groups):
    """Not of the place found: a depth is held below sea level where it was."""
    catalog, stations, table, truth = two_groups
    high = stations.assign(elevation=np.linspace(0.0, 2500.0, len(stations)).round())
    rows = truth.assign(
        resource_id=truth["event_id"] + "/o",
        time=pd.to_datetime(catalog.picks.groupby("event_id")["time"].min().to_numpy()),
        preferred=True,
    )
    catalog = catalog.replace(origins=rows)
    held = locate(catalog, high, table, start_from="catalog", fix_depth=True)
    np.testing.assert_allclose(held["depth"], truth["depth"], atol=1e-6)
    # the start, the stations sorted by their distance from it
    first = truth.iloc[0]
    away = [
        geo.gps2dist_azimuth(first.latitude, first.longitude, x.latitude, x.longitude)[
            0
        ]
        for x in high.itertuples()
    ]
    nearest = high["elevation"].to_numpy()[np.argsort(away)[:5]]
    assert held["depth_datum"].iloc[0] == pytest.approx(nearest.mean(), abs=1e-3)


def test_the_guides_test_event_keeps_its_model():
    """Hypoinverse's own example by the path of its CRH file: 2.45 km below the
    model top and 1.74 km below sea level (`testone.arc`)."""
    folder = Path(__file__).parents[2] / "docs/user_guide/data/hypoinverse"
    catalog, stations, delays = hypo.io.read_inputs(
        folder / "testone.sta", folder / "testone.phs", delays=folder / "testone.del"
    ).values()
    settings = {"disw1": 3.5, "disw2": 7.0, "itrdi1": 1, "rmscut": 0.1, "rmsw1": 2.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (one,) = locate(
            catalog,
            stations,
            folder / "gey.crh",
            delays=delays,
            vp_vs_ratio=1.78,
            full_weight_distance=15000.0,
            settings=settings | {"wtvals": (1.0, 0.5, 0.2, 0.1)},
        ).itertuples()
    assert one.model_depth == pytest.approx(2450.0, abs=10.0)
    assert one.depth == pytest.approx(1740.0, abs=10.0)


def test_a_depth_without_an_epicentre_is_held(two_groups, tmp_path):
    """Below sea level, though the event starts next to its earliest station."""
    catalog, stations, table, truth = two_groups
    rows = truth.assign(
        resource_id=truth["event_id"] + "/o",
        time=pd.to_datetime(catalog.picks.groupby("event_id")["time"].min().to_numpy()),
        preferred=True,
        latitude=np.nan,
        longitude=np.nan,
    )
    catalog = catalog.replace(origins=rows)
    held = locate(catalog, stations, table, start_from="catalog", fix_depth=True)
    np.testing.assert_allclose(held["depth"], truth["depth"], atol=1e-6)
    # an archive has no depth then, which its reader would refuse
    hypo.io.write_archive(catalog, stations, tmp_path / "a.phs")
    hypo.io.write_stations(stations, tmp_path / "a.sta")
    again, _, _ = hypo.io.read_inputs(tmp_path / "a.sta", tmp_path / "a.phs").values()
    assert len(again.events) == 60 and len(again.origins) == 0


@pytest.mark.parametrize("elevation", [1234.567, 0.1, -37.3])
def test_unround_heights_and_depths(elevation):
    """The layers may start, or have a top, exactly at stations whose mean height
    does not come out exact."""
    vp = [2000.0, 4567.8, 5678.9, 6789.1]
    tops = [-3210.9 - elevation, -elevation, 3333.3, 12345.6]
    rng = np.random.default_rng(3)
    layers = ([-elevation, *tops[2:]], vp[1:])
    catalog, stations, level, truth = made_up(
        layers, ring(rng, elevation), sources(rng, n=12)
    )
    above = velocity.layered_model(tops, np.array(vp), np.array(vp) / RATIO)
    found = locate(catalog, stations, level)
    error = np.abs(found["depth"].to_numpy() - truth["depth"].to_numpy())
    assert error.max() < 40.0  # (a shorter step ends the iterations)
    for options in ({}, {"trial_depths": 100.0}):
        want = locate(catalog, stations, level, **options)
        got = locate(catalog, stations, above, **options)
        assert columns(got) == columns(want)


def test_the_height_is_that_of_the_picks_epoch(two_groups):
    """Stations that stood elsewhere before, and channels listed twice."""
    catalog, stations, table, _ = two_groups
    want = locate(catalog, stations, table)
    now = stations.assign(time_min=pd.Timestamp("2020-01-01"))
    before = stations.assign(
        elevation=stations["elevation"] + 700.0, time_max=pd.Timestamp("2020-01-01")
    )
    both = pd.concat([before, now], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert columns(locate(catalog, both, table)) == columns(want)
        twice = pd.concat([stations, stations], ignore_index=True)
        assert columns(locate(catalog, twice, table)) == columns(want)


def test_a_source_held_on_a_layer_top_is_below_it():
    """Though 2.2 km and 0.1 km make 2.3000000000000003 km."""
    vp, tops = [4000.0, 6000.0], [0.0, 2200.0]
    rng = np.random.default_rng(4)
    at = sources(rng, n=6)
    at[:, 2] = 2200.0
    catalog, stations, table, truth = made_up((tops, vp), ring(rng, 100.0), at)
    first = pd.to_datetime(catalog.picks.groupby("event_id")["time"].min().to_numpy())
    rows = truth.assign(
        resource_id=truth["event_id"] + "/o", preferred=True, time=first
    )
    catalog = catalog.replace(origins=rows)
    ground = hypo.CrustModel.layered(np.array(vp), np.array([0.0, 2300.0]))
    held = {"start_from": "catalog", "fix_depth": True}

    def takeoffs(model, **options):
        found = hypo.locate(catalog, stations, model, **held, **options)
        return found.arrivals["takeoff_angle"].to_numpy()

    got = takeoffs(table)
    assert len(got) > 0
    want = takeoffs(ground, vp_vs_ratio=RATIO)
    np.testing.assert_allclose(got, want, atol=1e-3)
    # an interface of S alone
    vp, vs = np.array([5000.0, 5000.0]), np.array([2000.0, 3000.0])
    of_s = velocity.layered_model(np.array(tops), vp, vs)
    p, s = (hypo.CrustModel.layered(v, np.array([0.0, 2300.0])) for v in (vp, vs))
    want = takeoffs(p, s_velocity_model=s)
    np.testing.assert_allclose(takeoffs(of_s), want, atol=1e-3)


def test_a_depth_at_the_stations_counts_as_not_given():
    """Though the mean of three heights of 500.1 m is 500.1000000000001 m."""
    rng = np.random.default_rng(5)
    catalog, stations, table, truth = made_up(
        ([0.0, 9000.0], [5000.0, 6000.0]), ring(rng, 500.1)[:3], sources(rng, n=4)
    )
    first = pd.to_datetime(catalog.picks.groupby("event_id")["time"].min().to_numpy())
    rows = truth.assign(
        resource_id=truth["event_id"] + "/o", preferred=True, time=first, depth=-500.1
    )
    given = locate(catalog.replace(origins=rows), stations, table, start_from="catalog")
    rows = rows.assign(depth=np.nan)
    without = locate(
        catalog.replace(origins=rows), stations, table, start_from="catalog"
    )
    assert columns(given) == columns(without)


@pytest.mark.parametrize("program", [hypo, hypo.legacy])
@pytest.mark.parametrize("name", ["min_picks", "reading_error", "full_weight_distance"])
def test_none_is_not_a_default(two_groups, program, name):
    catalog, stations, table, _ = two_groups
    with pytest.raises(ValueError, match=f"^{name}: must be given, got None"):
        program.locate(catalog, stations, table, **{name: None})
