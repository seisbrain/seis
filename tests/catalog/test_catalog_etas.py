"""The ETAS model of `seis.catalog`: simulated catalogs, whose parameters and
background events are known, and what a fit finds in them. How often the
uncertainties hold is in the tests of the Rust crate."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from seis import catalog, core
from seis.catalog import _etas
from seis.warnings import EventSkippedWarning, PoorFitWarning, RiskySettingWarning

#: The corners of a region of 4 by 5 degrees across the antimeridian.
REGION = [(40, 177.5), (40, 182.5), (44, 182.5), (44, 177.5)]
#: About 1400 events in ten years, each with 0.6 direct aftershocks.
MODEL = {
    "background_rate": 0.15,
    "k": 0.24,
    "alpha": 1.4,
    "c": 600.0,
    "p": 1.15,
    "tau": 1000 * 86400.0,
    "d": 1e6,
    "gamma": 1.1,
    "q": 1.8,
    "b_value": 1.0,
    "reference_magnitude": 2.95,
}
TIMES = "2010-01-01", "2020-01-01"


@pytest.fixture(scope="module")
def simulated():
    return catalog.simulate_etas(MODEL, REGION, *TIMES, seed=3)


@pytest.fixture(scope="module")
def fitted(simulated):
    return catalog.fit_etas(
        simulated[0], 3.0, REGION, time_min=TIMES[0], time_max=TIMES[1]
    )


def summary(tables) -> pd.DataFrame:
    """An event table that a test can change."""
    columns = ["event_id", "time", "latitude", "longitude"]
    return tables.origins[columns].assign(
        magnitude=tables.magnitudes["magnitude"].to_numpy()
    )


def test_a_fit_finds_the_parameters(fitted):
    parameters, _ = fitted
    names = ["parameter", "value", "uncertainty", "lower", "upper", "resolution"]
    assert list(parameters) == names
    assert parameters["parameter"].tolist() == [*MODEL, "branching_ratio"]
    rows = parameters.set_index("parameter")
    truth = pd.Series(MODEL)
    truth["branching_ratio"] = 0.24 * np.log(10) / (np.log(10) - 1.4)
    rows["truth"] = truth
    assert rows.loc["reference_magnitude", "value"] == 2.95
    rows = rows.drop("reference_magnitude")
    assert (rows["lower"] < rows["value"]).all()
    assert (rows["value"] < rows["upper"]).all()
    away = (rows["value"] - rows["truth"]).abs() / rows["uncertainty"]
    assert away.max() < 3
    assert rows["resolution"].dropna().between(0.8, 1).all()
    area = parameters.attrs.pop("area")
    # (between two parallels, on a sphere)
    height = np.sin(np.radians(44)) - np.sin(np.radians(40))
    assert area == pytest.approx(6371e3**2 * np.radians(5) * height)
    assert parameters.attrs == {"converged": True, "confidence_level": 95.0}


def test_events_of_a_fit(simulated, fitted):
    tables, parents = simulated
    _, events = fitted
    assert events["event_id"].tolist() == tables.events["event_id"].tolist()
    assert events["event_id"].tolist() == parents["event_id"].tolist()
    p = events["background_probability"]
    is_background = parents["is_background"]
    assert p.between(0, 1).all()
    assert p.sum() == pytest.approx(is_background.sum(), rel=0.05)
    assert p[is_background].mean() > 0.9 and p[~is_background].mean() < 0.15
    # The rest of the probability is that of all parents, the best one first.
    rest = 1 - p
    best = events["parent_probability"].fillna(0)
    assert (best <= rest + 1e-12).all()
    assert events["n_aftershocks"].sum() == pytest.approx(rest.sum())
    assert events["expected_aftershocks"].sum() == pytest.approx(rest.sum(), rel=0.01)
    sure = best > 0.9
    assert sure.sum() > 100
    same = events["parent_event_id"][sure] == parents["parent_event_id"][sure]
    assert same.mean() > 0.9


def test_a_simulation(simulated):
    tables, parents = simulated
    assert isinstance(tables, core.EventTables)
    n = len(tables.events)
    assert 1000 < n < 2000 and len(parents) == n
    assert list(parents) == ["event_id", "is_background", "parent_event_id"]
    time = tables.origins["time"]
    assert time.is_monotonic_increasing
    assert time.between(*TIMES).all()
    assert tables.origins["latitude"].between(40, 44).all()
    assert (tables.origins["longitude"].abs() >= 177.5).all()
    assert tables.origins["depth"].isna().all()
    assert (tables.magnitudes["magnitude"] >= 2.95).all()
    # Every parent is an earlier event, but for those outside the region.
    own = parents.dropna(subset="parent_event_id")
    assert not own["is_background"].any()
    assert 0 < (~parents["is_background"]).sum() - len(own) < 0.1 * len(own)
    when = time.set_axis(tables.origins["event_id"])
    after = when[own["event_id"]].to_numpy() > when[own["parent_event_id"]].to_numpy()
    assert after.all()


def test_a_catalog_of_no_events_goes_before(simulated):
    """It has no aftershocks, and nothing is said, as the result isn't empty."""
    none = simulated.catalog.select([])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        after, _ = catalog.simulate_etas(MODEL, REGION, *TIMES, seed=3, catalog=none)
    pd.testing.assert_frame_equal(
        after.origins.drop(columns="resource_id"),
        simulated.catalog.origins.drop(columns="resource_id"),
    )


def test_the_seed_decides(simulated):
    again, parents = catalog.simulate_etas(MODEL, REGION, *TIMES, seed=3)
    pd.testing.assert_frame_equal(again.origins, simulated[0].origins)
    pd.testing.assert_frame_equal(parents, simulated[1])
    other, _ = catalog.simulate_etas(MODEL, REGION, *TIMES)
    core.concat_tables([again, other])  # (no id is in both)
    first, _ = catalog.simulate_etas(MODEL, REGION, *TIMES, seed=0)
    pd.testing.assert_frame_equal(first.origins, other.origins)
    # The continuation of a catalog has other ids, also with the same seed.
    later = "2020-01-01", "2021-01-01"
    more, _ = catalog.simulate_etas(MODEL, REGION, *later, catalog=first)
    core.concat_tables([first, more])


def test_a_forecast_of_aftershocks():
    main = pd.DataFrame(
        {
            "event_id": ["main", "small", "late"],
            "time": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-05"]),
            "latitude": 42.0,
            "longitude": -180.0,
            "magnitude": [6.5, 2.0, 8.0],
        }
    )
    week = "2020-01-02", "2020-01-09"

    def forecast(seed, model=MODEL, **keywords):
        before = {"catalog": {"events": main}, "seed": seed, **keywords}
        return catalog.simulate_etas(model, REGION, *week, **before)

    alone, _ = catalog.simulate_etas(MODEL, REGION, *week)
    assert len(alone.events) < 10
    # The expected direct aftershocks: of the event before the week only.
    days = np.linspace(1, 8, 100_001)
    c, tau, p = MODEL["c"] / 86400, MODEL["tau"] / 86400, MODEL["p"]
    long = np.logspace(-8, 5, 100_001)

    def decay(t):
        return (t + c) ** -p * np.exp(-t / tau)

    part = np.trapezoid(decay(days), days) / np.trapezoid(decay(long), long)
    wanted = 0.24 * np.exp(1.4 * (6.5 - 2.95)) * part
    counts = [
        (forecast(seed)[1]["parent_event_id"] == "main").sum() for seed in range(100)
    ]
    assert np.mean(counts) == pytest.approx(wanted, abs=4 * np.sqrt(wanted / 100))
    # A forecast can start at the time of the main shock.
    model = {**MODEL, "background_rate": 0}
    start = pd.Timestamp("2020-01-01")
    of_main = [
        len(
            catalog.simulate_etas(
                model, REGION, at, "2020-01-08", catalog={"events": main}, seed=1
            )[1]
        )
        for at in (start, start + pd.Timedelta("1ms"), start - pd.Timedelta("1ms"))
    ]
    assert of_main[0] == of_main[1] > 20 and of_main[2] == 0
    # A sequence without a background, no larger than an M4.
    model = {**MODEL, "background_rate": 0}
    tables, parents = forecast(1, model, magnitude_max=4.0)
    assert tables.magnitudes["magnitude"].max() < 4
    assert not parents["is_background"].any()


def test_the_parameters_of_a_fit_make_catalogs(fitted):
    parameters, _ = fitted
    by_table, _ = catalog.simulate_etas(parameters, REGION, *TIMES, seed=1)
    names = dict(zip(parameters["parameter"], parameters["value"], strict=True))
    by_name, _ = catalog.simulate_etas(names, REGION, *TIMES, seed=1)
    pd.testing.assert_frame_equal(by_table.origins, by_name.origins)
    # A taper can be left out.
    endless = {**MODEL, "tau": np.inf}
    assert len(catalog.simulate_etas(endless, REGION, *TIMES)[0].events) > 1000


def test_events_before_the_start_and_outside_are_triggers_only(simulated):
    tables, _ = simulated
    south = [(40, 177.5), (40, 182.5), (42, 182.5), (42, 177.5)]
    parameters, events = catalog.fit_etas(tables, 3.0, south, time_min="2012-01-01")
    origins = tables.origins
    explained = (origins["time"] >= "2012-01-01") & (origins["latitude"] < 42)
    given = events["background_probability"].notna()
    assert given.tolist() == explained.tolist()
    outside = events[origins["latitude"].to_numpy() >= 42]
    assert outside["parent_event_id"].isna().all()
    # Few of their aftershocks are across the border.
    across = outside["expected_aftershocks"].sum() / len(outside)
    assert 0 < across < 0.05 * events["expected_aftershocks"].mean()
    rate = parameters.set_index("parameter").loc["background_rate"]
    assert rate["value"] == pytest.approx(0.15 / 2, abs=3 * rate["uncertainty"])


def test_rounded_magnitudes(simulated, fitted):
    """Magnitudes with one decimal, whose lowest bin starts at 2.95."""
    table = summary(simulated[0])
    window = {"time_min": TIMES[0], "time_max": TIMES[1]}
    rounded = {"events": table.assign(magnitude=table["magnitude"].round(1))}
    exact, _ = catalog.fit_etas(
        {"events": table}, 2.95, REGION, magnitude_bin=0, **window
    )
    for other in (catalog.fit_etas(rounded, 3.0, REGION, **window)[0], exact):
        away = (other["value"] - fitted[0]["value"]).abs() / other["uncertainty"]
        assert away.max() < 0.3


def test_a_catalog_that_was_cut_at_its_completeness_magnitude_warns(simulated):
    """Half of its lowest bin is missing, and b comes out 10 % too small. An
    event outside the region does not count for that."""
    table = summary(simulated[0])
    kept = (table["magnitude"] >= 3.0) | (table.index == 0)
    table.loc[0, ["magnitude", "latitude"]] = 2.96, -50.0
    cut = {"events": table[kept]}
    with pytest.warns(
        RiskySettingWarning, match="is just below 3, the centre"
    ) as caught:
        parameters, _ = catalog.fit_etas(cut, 3.0, REGION)
    (one,) = caught
    assert one.filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exact, _ = catalog.fit_etas(cut, 3.0, REGION, magnitude_bin=0)
    found, truth = (x.set_index("parameter")["value"] for x in (parameters, exact))
    assert truth["b_value"] == pytest.approx(1.0, abs=0.08)
    assert found["b_value"] / truth["b_value"] == pytest.approx(0.9, abs=0.02)
    assert found["branching_ratio"] > 1.1 * truth["branching_ratio"]


def test_events_that_cannot_be_used_are_left_out(simulated):
    table = summary(simulated[0])
    table.loc[3, "magnitude"] = np.nan
    table.loc[5, "time"] = pd.NaT
    table.loc[7, "magnitude"] = 2.8  # (below the completeness magnitude)
    with pytest.warns(EventSkippedWarning) as caught:
        _, events = catalog.fit_etas({"events": table}, 3.0, REGION)
    assert len(caught) == 2 and caught[0].filename == __file__
    left = table["event_id"].drop([3, 5, 7])
    assert events["event_id"].tolist() == left.tolist()


@pytest.mark.filterwarnings("ignore::seis.warnings.EventSkippedWarning")
def test_small_events_count_for_the_time_of_a_catalog(simulated):
    """Also an event without a magnitude shows that nothing larger was missed."""
    table = summary(simulated[0])
    more = table.iloc[[0, 0]].assign(event_id=["small", "unknown"])
    more["time"] = pd.to_datetime(["2005-01-01", "2025-01-01"])
    more["magnitude"] = [1.0, np.nan]
    events = {"events": pd.concat([table, more])}
    window = {"time_min": "2005-01-01", "time_max": "2025-01-01"}
    given, _ = catalog.fit_etas(events, 3.0, REGION, **window)
    found, _ = catalog.fit_etas(events, 3.0, REGION)
    pd.testing.assert_frame_equal(found, given)


def test_a_fit_that_stops_early_warns(simulated, monkeypatch):
    real = _etas._catalog.fit_etas

    def stopped(*args, **keywords):
        return real(*args, **keywords) | {"converged": False}

    monkeypatch.setattr(_etas._catalog, "fit_etas", stopped)
    with pytest.warns(PoorFitWarning, match="stopped before") as caught:
        parameters, _ = catalog.fit_etas(simulated[0], 3.0, REGION)
    assert caught[0].filename == __file__
    assert parameters.attrs["converged"] is False


def in_a_band(part: float, years: int, tau: float, seed: int):
    """A catalog whose background events are in a part of `REGION`, from its
    south on, with a `tau` in years."""
    band = [(40 + (lat - 40) * part, lon) for lat, lon in REGION]
    end = f"{2010 + years}-01-01"
    model = {**MODEL, "tau": tau * 365.25 * 86400, "background_rate": 0.15 * 10 / years}
    tables, _ = catalog.simulate_etas(model, band, TIMES[0], end, seed=seed)
    return tables, {"time_min": TIMES[0], "time_max": end}


@pytest.mark.parametrize("seed", [0, 1])
def test_a_region_much_larger_than_the_seismicity_warns(seed):
    tables, window = in_a_band(0.1, 10, 3.0, seed)
    with pytest.warns(PoorFitWarning, match="a branching_ratio of [1-9]") as caught:
        parameters, _ = catalog.fit_etas(tables, 3.0, REGION, **window)
    (one,) = caught
    assert one.filename == __file__
    for words in ("region is much larger", "completeness magnitude", "forecasts"):
        assert words in str(one.message)
    values = parameters.set_index("parameter")["value"]
    assert values["branching_ratio"] >= 1


def test_the_signs_of_a_poor_fit():
    year = 365.25 * 86400
    good = {"branching_ratio": 0.99, "tau": 10 * year}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _etas._judge(good, year)
    for bad, words in (
        ({"branching_ratio": 1.0}, "a branching_ratio of 1. Most"),
        ({"branching_ratio": np.inf}, "a branching_ratio of inf. Most"),
        ({"tau": 15 * year}, "the fit has a tau of 15 times the length of the catalog"),
    ):
        with pytest.warns(PoorFitWarning, match=words):
            _etas._judge(good | bad, year)


@pytest.mark.parametrize(("years", "tau"), [(1, 1.0), (1, 30.0), (3, 100.0)])
def test_a_short_catalog_does_not_warn(years, tau):
    """Though it can't tell a long ``tau``."""
    for seed in range(3):
        tables, window = in_a_band(1.0, years, tau, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            catalog.fit_etas(tables, 3.0, REGION, **window)


def test_input_that_makes_no_sense(simulated):
    tables, _ = simulated
    with pytest.raises(ValueError, match="region: must be a sequence of corners"):
        catalog.fit_etas(tables, 3.0, [40, 41, 42])
    with pytest.raises(ValueError, match="region: must not have sides that cross"):
        catalog.fit_etas(tables, 3.0, [(40, 0), (44, 5), (44, 0), (41, 5)])
    with pytest.raises(ValueError, match="region: must not have sides that cross"):
        catalog.simulate_etas(MODEL, REGION * 2, *TIMES)
    order = r"\(a corner is a latitude, then a longitude\), got none"
    with pytest.raises(ValueError, match=f"^region: must have events .* {order}"):
        catalog.fit_etas(tables, 3.0, [(10, 40), (15, 40), (15, 44), (10, 44)])
    turned = [corner[::-1] for corner in REGION]
    for function in (
        lambda: catalog.fit_etas(tables, 3.0, turned),
        lambda: catalog.simulate_etas(MODEL, turned, *TIMES),
    ):
        with pytest.raises(ValueError, match="90, each before its longitude"):
            function()
    with pytest.raises(ValueError, match="time_max: must be after the start"):
        catalog.fit_etas(tables, 3.0, REGION, time_max="2009-01-01")
    with pytest.raises(ValueError, match="completeness_magnitude"):
        catalog.fit_etas(tables, 11.0, REGION)
    unlocated = {"events": pd.DataFrame({"event_id": ["a"], "magnitude": [5.0]})}
    for function in (
        lambda: catalog.fit_etas(unlocated, 3.0, REGION),
        lambda: catalog.simulate_etas(MODEL, REGION, *TIMES, catalog=unlocated),
    ):
        with pytest.raises(ValueError, match="no event has a magnitude, an origin ti"):
            function()
    with pytest.raises(ValueError, match="time_min: must be finite"):
        catalog.simulate_etas(MODEL, REGION, pd.NaT, TIMES[1])
    some = {name: MODEL[name] for name in MODEL if name not in ("k", "q")}
    with pytest.raises(ValueError, match="parameters: must have k, q"):
        catalog.simulate_etas(some, REGION, *TIMES)
    with pytest.raises(ValueError, match="c: must be finite and positive"):
        catalog.simulate_etas({**MODEL, "c": 0}, REGION, *TIMES)
    with pytest.raises(ValueError, match="at most 5000000 events"):
        catalog.simulate_etas({**MODEL, "k": 3}, REGION, *TIMES)
