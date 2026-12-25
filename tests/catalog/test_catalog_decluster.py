"""Declustering by `seis.catalog` on sequences that are known: which event
is of which cluster, in the units and tables of the public functions. The
limits of windows and links to 0.1 % are in the tests of the Rust crate."""

from __future__ import annotations

import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from catalog_helpers import sequences
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import Unreadable

from seis import catalog, core
from seis.warnings import EventSkippedWarning, PoorFitWarning

DAY = 86400.0
#: Every method, with the options it needs.
METHODS = {
    "windows": {},
    "links": {"completeness_magnitude": 2.0},
    "nearest_neighbors": {"settings": {"threshold": 1e-5}},
}
COLUMNS = ["event_id", "cluster_id", "is_mainshock"]


def events(rows) -> dict[str, pd.DataFrame]:
    """A catalog of ``rows`` of days, km north, km east and magnitude, at
    the antimeridian, 5 km deep."""
    days, north, east, magnitude = map(np.array, zip(*rows, strict=True))
    columns = {
        "event_id": [f"event {i}" for i in range(len(rows))],
        "time": pd.Timestamp("2024-02-28") + pd.to_timedelta(days, "D"),
        "latitude": north / 111.19,
        "longitude": (east / 111.19) % 360 - 180,
        "depth": 5000.0,
        "magnitude": magnitude,
    }
    return {"events": pd.DataFrame(columns)}


def decluster(method: str, source, **changes) -> pd.DataFrame:
    return catalog.decluster(source, method=method, **(METHODS[method] | changes))


@pytest.mark.parametrize("method", METHODS)
def test_a_sequence_and_an_event_elsewhere(method):
    found = decluster(
        method,
        events(
            [
                (0.0, 0.0, 0.0, 5.5),
                (0.4, 1.0, 1.0, 3.0),
                (0.5, 200.0, 0.0, 3.1),
                (1.2, -2.0, 1.0, 2.9),
                (900.0, 30.0, 0.0, 3.2),
            ]
        ),
    )
    assert list(found)[:3] == COLUMNS
    assert found["event_id"].tolist() == [f"event {i}" for i in range(5)]
    assert found["cluster_id"].tolist() == [0, 0, 1, 0, 2]
    assert found["is_mainshock"].tolist() == [True, False, True, False, True]
    assert found["cluster_id"].dtype == np.int64
    assert found["is_mainshock"].dtype == np.bool_


def test_foreshocks():
    """A foreshock is of the cluster by links and by nearest neighbours,
    and a main shock itself by windows, which look for aftershocks only."""
    source = events([(0.0, 0.0, 0.0, 4.0), (0.5, 0.1, 0.0, 5.5), (0.9, 0.5, 0.5, 3.0)])
    mainshock = {
        method: list(decluster(method, source)["is_mainshock"]) for method in METHODS
    }
    assert mainshock == {
        "windows": [True, True, False],
        "links": [False, True, False],
        "nearest_neighbors": [False, True, False],
    }


def test_links_take_si_units():
    source = events([(0.0, 0.0, 0.0, 4.0), (0.9, 4.0, 0.0, 3.0), (6.9, 4.0, 0.0, 2.0)])

    def clusters(completeness_magnitude=2.0, **settings):
        options = dict(completeness_magnitude=completeness_magnitude, settings=settings)
        return decluster("links", source, **options)["cluster_id"].tolist()

    # The second event is 4 km away, within 10 (rfact) times 0.44 km.
    # From it, 0.9 days after the main shock, the time to look ahead is
    # -ln(1 - p1) 0.9 / 10^(2 (M - 1) / 3), M = 0.5 * 4 - 2: 12.5 days.
    assert clusters() == [0, 0, 0]
    assert clusters(rfact=9.0) == [0, 1, 2]
    assert clusters(taumin=0.8 * DAY) == [0, 1, 2]
    assert clusters(taumax=5.9 * DAY) == [0, 0, 1]
    assert clusters(p1=0.75) == [0, 0, 1]  # 5.8 days
    assert clusters(xk=0.1) == [0, 0, 1]  # 1.1 days
    assert clusters(1.0) == [0, 0, 1]  # 2.7 days
    with_depth = source["events"].assign(depth=[5000.0, 7000.0, 7000.0])
    found = decluster("links", {"events": with_depth})
    assert found["cluster_id"].tolist() == [0, 1, 2]  # (4.47 km away)


def test_parents_are_the_nearest_of_all_earlier_events():
    table, _ = sequences(1, 150)
    settings = {"fractal_dimension": 1.4, "b_value": 0.9, "threshold": 1e-5}
    found = catalog.decluster({"events": table}, settings=settings)
    time = table["time"].to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
    years = (time[:, None] - time) / (365.25 * DAY)
    lat, lon = (np.radians(table[c].to_numpy()) for c in ("latitude", "longitude"))
    a = np.sin((lat[:, None] - lat) / 2) ** 2
    a += np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    distance = (2 * 6371 * np.arcsin(np.sqrt(a))) ** 1.4
    half = 10 ** (-0.45 * table["magnitude"].to_numpy())
    eta = np.where(years > 0, years * distance * half**2, np.inf)
    parent = eta.argmin(axis=1)
    rows = np.arange(1, len(table))  # (the first event has none)
    assert found["parent_event_id"].isna().tolist() == [True] + [False] * len(rows[:])
    ids = table["event_id"].to_numpy()
    assert (found["parent_event_id"].to_numpy()[1:] == ids[parent[1:]]).all()
    for name, wanted in {
        "nearest_neighbor_distance": eta,
        "rescaled_time": years * half,
        "rescaled_distance": distance * half,
    }.items():
        assert np.isnan(found[name][0])
        got = found[name].to_numpy()[1:]
        np.testing.assert_allclose(got, wanted[rows, parent[1:]], rtol=1e-6)
    near = found["nearest_neighbor_distance"].to_numpy() < 1e-5
    cluster = found["cluster_id"].to_numpy()
    assert (cluster[near] == cluster[parent[near]]).all()
    assert near.sum() + cluster.max() + 1 == len(table)
    assert found.attrs["threshold"] == 1e-5


@pytest.mark.parametrize("method", METHODS)
def test_known_sequences_are_found(method):
    """Few of the main shocks are taken for aftershocks. Of the aftershocks,
    which last 30 days, nearest neighbours find all (with a threshold of
    their own), windows nearly all and links, which look 1 to 10 days ahead,
    most."""
    table, mainshock = sequences(2)
    changes = {"settings": None} if method == "nearest_neighbors" else {}
    found = decluster(method, {"events": table}, **changes)
    cluster = found["cluster_id"].to_numpy()
    own = mainshock == np.arange(len(table))
    assert own.sum() == 600 and len(table) > 1500
    is_found = np.mean((cluster == cluster[mainshock])[~own])
    is_wrong = np.mean(~found["is_mainshock"].to_numpy()[own])
    least = {"windows": 0.9, "links": 0.6, "nearest_neighbors": 0.99}[method]
    assert is_found > least and is_wrong < 0.05
    assert found["is_mainshock"].sum() == cluster.max() + 1
    if changes:
        assert 1e-6 < found.attrs["threshold"] < 1e-2


@pytest.mark.parametrize("method", METHODS)
def test_the_order_of_the_events_does_not_matter(method):
    table, _ = sequences(3, 200)
    found = decluster(method, {"events": table})
    shuffled = table.sample(frac=1.0, random_state=1)
    again = decluster(method, {"events": shuffled})
    assert again["event_id"].tolist() == shuffled["event_id"].tolist()
    again = again.sort_values("event_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        again, found.sort_values("event_id").reset_index(drop=True)
    )


@pytest.mark.parametrize("method", METHODS)
def test_events_that_cannot_be_used_are_left_out(method):
    source = events(
        [(0.0, 0.0, 0.0, 5.0)] + [(0.1 * k, 0.0, 0.0, 3.0) for k in range(1, 5)]
    )
    table = source["events"]
    table.loc[1, "magnitude"] = np.nan
    table.loc[2, "time"] = pd.NaT
    table.loc[3, "latitude"] = np.nan
    with pytest.warns(EventSkippedWarning) as caught:
        found = decluster(method, source)
    messages = [str(w.message) for w in caught]
    assert "without a magnitude" in messages[0] and "event 1" in messages[0]
    assert "without an origin time or an epicentre" in messages[1]
    assert "event 2" in messages[1] and "event 3" in messages[1]
    assert found["event_id"].tolist() == ["event 0", "event 4"]
    assert found["cluster_id"].tolist() == [0, 0]


def test_obspy_catalogs_and_the_declustered_catalog():
    start = UTCDateTime(2024, 1, 1)
    origins = [
        ev.Origin(time=start + 3600 * k, latitude=k, longitude=7.0) for k in (0, 0.01)
    ]
    big = ev.Event(
        origins=[ev.Origin(time=start, latitude=50.0, longitude=0.0), origins[0]],
        magnitudes=[ev.Magnitude(mag=1.0), ev.Magnitude(mag=5.0)],
    )
    big.preferred_origin_id = big.origins[1].resource_id
    big.preferred_magnitude_id = big.magnitudes[1].resource_id
    small = ev.Event(origins=[origins[1]], magnitudes=[ev.Magnitude(mag=3.0)])
    source = ev.Catalog([small, big])
    for method in METHODS:
        found = decluster(method, source)
        assert found["event_id"].tolist() == [str(e.resource_id) for e in source]
        assert found["is_mainshock"].tolist() == [False, True]
        tables = core.to_tables(source)
        kept = tables.select(found.query("is_mainshock")["event_id"])
        assert kept.magnitudes["magnitude"].tolist() == [1.0, 5.0]


@pytest.mark.parametrize("method", METHODS)
def test_a_catalog_without_usable_events(method):
    table = events([(0.0, 0.0, 0.0, 5.0)])["events"]
    for source in (table.iloc[:0], table.assign(magnitude=np.nan)):
        with pytest.raises(ValueError, match=r"^no event has a magnitude, an origin"):
            decluster(method, {"events": source})


@pytest.mark.parametrize("method", METHODS)
def test_a_catalog_of_three_centuries(method):
    table = events([(0.0, 0.0, 0.0, 5.0), (1.0, 2.0, 0.0, 3.0), (0.0, 900.0, 0.0, 8.7)])
    table = table["events"].assign(
        time=pd.to_datetime(["2024-01-01", "2024-01-02", "1700-01-26"])
    )
    for order in ([0, 1, 2], [2, 1, 0]):
        found = decluster(method, {"events": table.iloc[order]})
        assert found.sort_values("event_id")["cluster_id"].tolist() == [1, 1, 0]


def test_a_threshold_that_divides_one_group():
    """The logarithms of the distances in the first catalog are normally
    distributed. The second is a Poisson process, without aftershocks."""
    n = 100
    normal = NormalDist(-5, 0.3)
    km = [10 ** (normal.inv_cdf((i + 0.5) / n) + 3) for i in range(n)]
    one_year_later = [(365.25, 0.0, x, 3.0) for x in km]
    rng = np.random.default_rng(5)
    columns = rng.uniform(0, 3650, 1000), *rng.uniform(-200, 200, (2, 1000))
    magnitude = 2 + rng.exponential(1 / np.log(10), 1000)
    for rows, dimension in [
        ([(0.0, 0.0, 0.0, 3.0), *one_year_later], 1.0),
        (list(zip(*columns, magnitude, strict=True)), 1.6),
    ]:
        with pytest.warns(PoorFitWarning, match="one group, not two") as caught:
            found = catalog.decluster(
                events(rows), settings={"fractal_dimension": dimension}
            )
        assert len(caught) == 1 and caught[0].filename == __file__
        assert f"({found.attrs['threshold']:.2g})" in str(caught[0].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            decluster("nearest_neighbors", events(rows))


def test_a_threshold_between_two_groups():
    table, _ = sequences(2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        catalog.decluster({"events": table})


def test_a_threshold_needs_two_groups():
    source = events([(0.0, 0.0, 0.0, 5.0), (1.0, 5.0, 0.0, 3.0)])
    with pytest.raises(ValueError, match="threshold: cannot be found"):
        catalog.decluster(source)


def test_options_are_checked_before_the_catalog_is_read():
    for name, method, value in (
        ("taumin", "links", -1.0),
        ("taumax", "links", 1.0),
        ("p1", "links", 1.0),
        ("fractal_dimension", "nearest_neighbors", 0.0),
        ("threshold", "nearest_neighbors", 0),
    ):
        with pytest.raises(ValueError, match=f"^{name}: "):
            decluster(method, Unreadable(), settings={name: value})
    with pytest.raises(ValueError, match=r"^method: must be one of 'nearest_neighbors"):
        catalog.decluster(Unreadable(), method="reasenberg")
    match = "^settings: 'xk' has no effect with method='windows'$"
    with pytest.raises(ValueError, match=match):
        decluster("windows", Unreadable(), settings={"xk": 0.5})


def test_the_completeness_magnitude_is_for_links():
    source = events([(0.0, 0.0, 0.0, 5.0)])
    with pytest.raises(
        ValueError, match=r"^completeness_magnitude: must be given with"
    ):
        catalog.decluster(source, method="links")
    for method in ("windows", "nearest_neighbors"):
        with pytest.raises(ValueError, match=r"^completeness_magnitude: has no effect"):
            decluster(method, source, completeness_magnitude=2.0)
    with pytest.raises(ValueError, match=r"^completeness_magnitude"):
        decluster("links", source, completeness_magnitude=np.nan)
