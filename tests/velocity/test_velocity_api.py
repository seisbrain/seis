"""`seis.locate.invert_velocity_model()` on arrival times of a known model."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares
from velocity_helpers import EARTH, first_arrivals, make

import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.warnings as sw
from seis import examples, locate
from seis.core import velocity
from seis.core.geo import gps2dist_azimuth
from seis.core.stations import channel_table, first_channels
from seis.locate import _velocity

DELAYS = ["p_delay", "s_delay"]


def invert(data, **kw):
    given = vars(data) | kw
    kw = {k: v for k, v in kw.items() if not hasattr(data, k)}
    tables, inventory, start = (given[k] for k in ("tables", "inventory", "start"))
    return locate.invert_velocity_model(
        tables, inventory, start, **dict(n_trials=0) | kw
    )


def quiet(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return invert(data, **kw)


def new_origins(located) -> pd.DataFrame:
    origins = located.origins
    return origins[origins["preferred"]].set_index("event_id")


def assert_same_results(got, want):
    """The same numbers, in whatever order the events and picks came."""
    model, delays, located, fit = got
    pd.testing.assert_frame_equal(model, want[0])
    assert model.attrs == want[0].attrs
    pd.testing.assert_frame_equal(delays, want[1])
    origins, want_origins = new_origins(located), new_origins(want[2])
    columns = ["time", "latitude", "longitude", "depth", "depth_uncertainty"]
    pd.testing.assert_frame_equal(
        origins[columns].sort_index(), want_origins[columns].sort_index()
    )
    fit, want_fit = (
        f.sort_values("pick_id", ignore_index=True) for f in (fit, want[3])
    )
    pd.testing.assert_frame_equal(fit, want_fit)


@pytest.fixture(scope="module")
def data():
    return make()


@pytest.fixture(scope="module")
def few():
    return make(n_events=12)


@pytest.fixture(scope="module")
def result(data):
    return invert(data, n_trials=5)


def test_the_truth_comes_back(data, result):
    model, delays, located, fit = result
    for v in ("vp", "vs"):
        assert np.abs(data.start[v] / EARTH[v] - 1.0).max() > 0.03
        assert (np.abs(model[v] / EARTH[v] - 1.0) < 0.015).all()
        assert (np.abs(model[v] - EARTH[v]) < 3.0 * model[f"{v}_uncertainty"]).all()
        assert (model[f"{v}_resolution"] > 0.9).all()
        assert (model[f"{v}_spread"] < model[f"{v}_uncertainty"]).all()
        np.testing.assert_allclose(model[f"start_{v}_uncertainty"], 0.1 * data.start[v])
    assert model.attrs["converged"]
    # The noise of the picks, 0.05 s, has to come out as an uncertainty.
    for phase in ("p", "s"):
        assert model.attrs[f"{phase}_time_uncertainty"] == pytest.approx(0.05, rel=0.2)
    got = delays.set_index("station")[DELAYS]
    assert abs(got["p_delay"].mean()) < 1e-9
    assert abs(got["s_delay"].mean()) < 0.03
    assert (got - data.delays).std().max() < 0.02
    origins = new_origins(located)
    truth = data.truth.set_index("event_id").loc[origins.index]
    wrong = np.abs(origins["depth"] - truth["depth"])
    assert np.sqrt(np.mean(wrong**2)) < 700.0
    assert np.mean(wrong < 2.0 * origins["depth_uncertainty"]) > 0.85
    assert np.std(fit["residual"]) < 0.06


def test_the_tables_belong_together(data, result):
    _, _, located, fit = result
    before = data.tables
    assert len(located.origins) == 2 * len(before.origins)
    origins = new_origins(located)
    assert origins.index.tolist() == before.events["event_id"].tolist()
    arrivals = located.arrivals.set_index("origin_id").loc[origins["resource_id"]]
    assert arrivals["pick_id"].tolist() == fit["pick_id"].tolist()
    assert fit["pick_id"].tolist() == before.picks["resource_id"].tolist()
    residual = fit["travel_time"] - fit["predicted"]
    np.testing.assert_array_equal(fit["residual"], residual)
    np.testing.assert_array_equal(arrivals["time_residual"], residual)
    of = fit.groupby("event_id", sort=False)
    np.testing.assert_array_equal(origins["used_phase_count"], of.size())
    np.testing.assert_array_equal(
        origins["used_station_count"], of["station"].nunique()
    )
    np.testing.assert_allclose(
        origins["standard_error"], of["residual"].agg(lambda r: np.sqrt(np.mean(r**2)))
    )
    assert origins["azimuthal_gap"].between(20.0, 360.0).all()


class Unknowns:
    """All unknowns of a result as one vector for SciPy, of independent
    standard normal variables where the start model has a say, and in m and s
    for the hypocentres."""

    def __init__(self, data, result, delay_uncertainty):
        self.model, self.delays, located, fit = result
        self.doubt = delay_uncertainty
        self.event = fit["event_id"]
        self.origins = new_origins(located).loc[self.event.unique()]
        self.e = self.origins.index.get_indexer(self.event)
        self.s = pd.Index(self.delays["station"]).get_indexer(fit["station"])
        self.phase = (fit["phase"] == "S").to_numpy(dtype=int)
        places = first_channels(channel_table(data.inventory)).set_index("station")
        self.places = places.loc[self.delays["station"]]
        self.fit = fit
        v = self.model[["vp", "vs"]].to_numpy()
        self.start = data.start[["vp", "vs"]].to_numpy()
        self.width = 0.1
        prior = np.log(v / self.start) / self.width
        d = self.delays[DELAYS].to_numpy() / self.doubt
        n = len(self.origins)
        self.x = np.concatenate([prior.ravel(), d.ravel(), np.zeros(4 * n)])

    def split(self, x):
        n, m = self.start.size, 2 * len(self.delays)
        v = self.start * np.exp(self.width * x[:n].reshape(-1, 2))
        y = x[n : n + m].reshape(-1, 2)
        return v, self.delay(y), x[n + m :].reshape(-1, 4)

    def delay(self, y):
        """Those of P average 0."""
        return self.doubt * (y - [y[:, 0].mean(), 0.0])

    def predicted(self, x):
        v, delays, moved = self.split(x)
        o = self.origins
        north = o["latitude"] + moved[:, 2] / 111e3
        east = o["longitude"] + moved[:, 1] / 111e3 / np.cos(np.radians(o["latitude"]))
        distance, *_ = gps2dist_azimuth(
            north.to_numpy()[self.e],
            east.to_numpy()[self.e],
            self.places["latitude"].to_numpy()[self.s],
            self.places["longitude"].to_numpy()[self.s],
        )
        depth = o["depth"].to_numpy() + moved[:, 3]
        height = self.places["elevation"].to_numpy()
        tops = self.model["depth"].to_numpy()
        times = np.empty(len(distance))
        for p in (0, 1):
            of = self.phase == p
            e, height_of, r = self.e[of], height[self.s[of]], distance[of]
            times[of] = first_arrivals(tops, v[:, p], depth[e], height_of, r)
        return times + delays[self.s, self.phase] + moved[self.e, 0]

    def misfit(self, x):
        n = self.start.size + 2 * len(self.delays)
        residual = self.fit["travel_time"] - self.predicted(x)
        return np.append(x[:n], residual / self.fit["uncertainty"])

    def jacobian(self, x):
        """By central differences, of all events at once, as a pick depends on
        the hypocentre of its own event only."""
        n, m = self.start.size, 2 * len(self.delays)
        weight = 1.0 / self.fit["uncertainty"].to_numpy()
        rows = np.arange(len(weight))
        out = np.zeros((n + m + len(rows), len(x)))
        out[: n + m, : n + m] = np.eye(n + m)

        def change(step):
            both = [self.predicted(x + s * step) for s in (0.5, -0.5)]
            return -weight * (both[0] - both[1])

        for i in range(n):
            out[n + m + rows, i] = change(1e-4 * (np.arange(len(x)) == i)) / 1e-4
        for j in range(m):
            of = self.delay((np.arange(m) == j).reshape(-1, 2) * 1.0)
            out[n + m + rows, n + j] = -weight * of[self.s, self.phase]
        first = n + m + 4 * self.e
        out[n + m + rows, first] = -weight
        for k in (1, 2, 3):
            step = np.zeros(len(x))
            step[n + m + k :: 4] = 0.2
            out[n + m + rows, first + k] = change(step) / 0.2
        return out


def test_the_optimum_is_that_of_scipy():
    """SciPy's least squares on all unknowns at once, with travel times from
    formulas and derivatives from differences, stays at the same velocities,
    delays and hypocentres, with the same uncertainties, and finds no lower
    sum from elsewhere. (The sum has edges where first arrivals change, so
    searches end in minima that differ in the second decimal. At an edge
    a difference is the derivative of neither ray: no event of these is there.)"""
    few = make(n_events=12, seed=1)
    result = quiet(few)
    unknowns = Unknowns(few, result, 0.3)
    np.testing.assert_allclose(
        unknowns.predicted(unknowns.x), result[3]["predicted"], atol=1e-4
    )  # (seis takes distances on a plane)
    n, m = unknowns.start.size, 2 * len(unknowns.delays)
    rng = np.random.default_rng(1)
    away = np.repeat([0.05, 0.05, 1.0], [n, m, len(unknowns.x) - n - m])
    away[n + m :: 4] = 0.01
    away *= rng.normal(size=len(away))
    scale = np.ones(len(away))
    scale[n + m :] = np.tile([0.1, 500.0, 500.0, 1000.0], len(unknowns.origins))
    best, other = (
        least_squares(
            unknowns.misfit, begin, jac=unknowns.jacobian, x_scale=scale, max_nfev=50
        )
        for begin in (unknowns.x, unknowns.x + away)
    )
    least = np.sum(unknowns.misfit(unknowns.x) ** 2)
    assert 2.0 * best.cost > least - 0.05
    assert 2.0 * other.cost > least - 0.1
    model, delays, located, _ = result
    v, d, moved = unknowns.split(best.x)
    jacobian = unknowns.jacobian(unknowns.x)
    covariance = np.linalg.inv(jacobian.T @ jacobian)
    sigma = np.sqrt(np.diag(covariance))
    names = ["vp_uncertainty", "vs_uncertainty"]
    got, doubt = model[["vp", "vs"]].to_numpy(), model[names].to_numpy()
    np.testing.assert_array_less(np.abs(got - v) / doubt, 0.1)
    np.testing.assert_allclose(doubt, got * 0.1 * sigma[:n].reshape(-1, 2), rtol=0.02)
    names = [f"{name}_uncertainty" for name in DELAYS]
    np.testing.assert_array_less(
        np.abs(delays[DELAYS] - d) / delays[names].to_numpy(), 0.1
    )
    centred = np.eye(m // 2) - 2.0 / m, np.eye(m // 2)
    for k, name in enumerate(names):
        rows = np.arange(n + k, n + m, 2)
        variance = centred[k] @ covariance[np.ix_(rows, rows)] @ centred[k]
        np.testing.assert_allclose(
            delays[name], 0.3 * np.sqrt(np.diag(variance)), rtol=0.02
        )
    names = ["time_uncertainty", "max_horizontal_uncertainty", "depth_uncertainty"]
    doubt = new_origins(located)[names].to_numpy()
    np.testing.assert_array_less(np.abs(moved[:, [0, 3]]) / doubt[:, [0, 2]], 0.1)
    np.testing.assert_array_less(np.abs(moved[:, 1:3]) / doubt[:, [1]], 0.1)
    of_events = sigma[n + m :].reshape(-1, 4)
    np.testing.assert_allclose(doubt[:, [0, 2]], of_events[:, [0, 3]], rtol=0.02)


def test_order_changes_nothing(few):
    rng = np.random.default_rng(2)
    shuffled = {
        name: table.iloc[rng.permutation(len(table))].reset_index(drop=True)
        for name, table in few.tables.as_dict().items()
        if name in ("events", "origins", "picks")
    }
    stations = channel_table(few.inventory)
    got = quiet(
        few,
        tables=few.tables.replace(**shuffled),
        inventory=stations.iloc[::-1].reset_index(drop=True),
        n_trials=3,
    )
    assert_same_results(got, quiet(few, n_trials=3))


def test_only_the_start_and_the_picks_matter(data, result):
    """The hypocentres of the catalog are where the search begins: from others the
    velocities move by less than a third of the error."""
    origins = data.tables.origins.assign(depth=3000.0)
    origins["latitude"] += 0.03
    model, *_ = invert(data, tables=data.tables.replace(origins=origins))
    for v in ("vp", "vs"):
        moved = np.abs(model[v] - result[0][v]) / model[f"{v}_uncertainty"]
        assert (moved < 0.3).all()


def test_the_seed_draws_the_tops(few):
    def spread(seed, **kw):
        return quiet(few, n_trials=4, seed=seed, **kw)[0]["vp_spread"]

    assert (spread(1) == spread(2)).all()
    one, same, other = (spread(seed, top_uncertainty=300.0) for seed in (1, 1, 2))
    assert (one == same).all() and (one != other).all()
    assert quiet(few)[0]["vp_spread"].isna().all()


def test_a_start_model_that_is_too_fast():
    """20 % in each of the thin layers under a dense network: this puts the
    earthquakes too shallow, and from there the search ends in a poorer model.
    From a slower one it finds the truth, but for the layers above all of the
    earthquakes, which only their sum tells."""
    earth = velocity.layered_model(
        [0.0, 500.0, 1000.0, 1500.0, 2000.0, 4000.0],
        [2800.0, 3300.0, 3800.0, 4300.0, 4900.0, 5800.0],
        [1600.0, 1900.0, 2200.0, 2500.0, 2800.0, 3350.0],
    )
    ex = examples.make_synthetic(
        n_events=40, velocity_model=earth, station_radius=8000.0, event_radius=4000.0,
        depth_min=1000.0, depth_max=5000.0, seed=0,
    )  # fmt: skip
    data = SimpleNamespace(tables=ex.catalog, inventory=ex.inventory)
    data.start = earth.assign(vp=1.2 * earth["vp"], vs=1.2 * earth["vs"])
    true = ex.truth.set_index("event_id")["depth"]
    wrong = []
    for n_trials in (0, 1, 20):
        model, _, located, _ = quiet(data, n_trials=n_trials)
        velocities = model[["vp", "vs"]] / earth[["vp", "vs"]] - 1.0
        deeper = new_origins(located)["depth"] - true
        wrong.append((np.abs(velocities[2:]).max(axis=None), deeper.median()))
    assert wrong[0][0] > 0.1 and wrong[0][1] < -200.0
    assert all(off < 0.02 and abs(deeper) < 40.0 for off, deeper in wrong[1:])


def test_a_start_model_of_one_velocity():
    """Slower or faster in all layers together it remains one velocity, and
    from there the search ends with the upper layers too fast."""
    tops = [0.0, 2000.0, 5000.0, 10000.0]
    earth = velocity.layered_model(
        tops, [4600.0, 5500.0, 6000.0, 6400.0], [2450.0, 3050.0, 3400.0, 3630.0]
    )
    ex = examples.make_synthetic(
        n_events=80,
        velocity_model=earth,
        pick_noise=0.0,
        depth_min=1000.0,
        depth_max=15000.0,
        seed=0,
    )
    start = velocity.layered_model(tops, [6000.0] * 4, [3460.0] * 4)
    data = SimpleNamespace(tables=ex.catalog, inventory=ex.inventory, start=start)
    wrong = []
    for n_trials in (0, 20):
        model, *_ = quiet(data, n_trials=n_trials)
        velocities = model[["vp", "vs"]] / earth[["vp", "vs"]] - 1.0
        wrong.append(np.abs(velocities).max(axis=None))
    assert wrong[0] > 0.2 and wrong[1] < 0.03


def test_wrong_tops(few):
    """They change the uncertainties, not the velocities, nor the tops."""
    held = quiet(few, n_trials=10)[0]
    moved = quiet(few, n_trials=10, top_uncertainty=[500.0, 1000.0, 1000.0, 1000.0])[0]
    first = quiet(few, n_trials=10, top_uncertainty=[0.0, 1000.0, 1000.0, 1000.0])[0]
    pd.testing.assert_frame_equal(moved, first)
    for v in ("depth", "vp", "vs"):
        np.testing.assert_array_equal(moved[v], held[v])
    for v in ("vp", "vs"):
        whole = np.hypot(held[f"{v}_uncertainty"], moved[f"{v}_spread"])
        np.testing.assert_array_equal(moved[f"{v}_uncertainty"], whole)
    with pytest.raises(ValueError, match="top_uncertainty: needs n_trials"):
        invert(few, n_trials=0, top_uncertainty=1000.0)


def test_the_uncertainties_hold_wrong_tops():
    """In earths whose tops are 1 km off (standard deviation) they hold the
    truth, and without the part of the tops they don't. The truth is the mean
    velocity between the tops of the model, that of a ray straight down."""
    tops = EARTH["depth"].to_numpy()
    inside = np.linspace(tops, np.append(tops[1:], 18000.0), 1001)[:-1]
    errors = []
    for seed in range(8):
        moved = tops[1:] + 1000.0 * np.random.default_rng(seed).normal(size=3)
        earth = EARTH.assign(depth=[0.0, *np.sort(moved.clip(min=1000.0))])
        data = make(seed, n_events=40, earth=earth)
        layer = np.searchsorted(earth["depth"], inside, "right") - 1
        start = data.start.assign(depth=tops)
        model = quiet(data, start=start, n_trials=20, top_uncertainty=1000.0)[0]
        for v in ("vp", "vs"):
            truth = 1.0 / np.mean(1.0 / earth[v].to_numpy()[layer], axis=0)
            whole, spread = model[f"{v}_uncertainty"], model[f"{v}_spread"]
            for sure in (np.sqrt(whole**2 - spread**2), whole):
                errors.append(np.abs(model[v] - truth) / sure)
    within = np.mean(np.reshape(errors, (-1, 2, 4)) < 2.0, axis=(0, 2))
    assert within[0] < 0.75 and within[1] > 0.85


def test_wrong_picks(data, result):
    """One pick in a hundred off by 2 s, as when a picker takes another phase,
    changes the velocities by less than their uncertainty, and is found in the
    table of the fit."""
    picks = data.tables.picks.copy()
    rng = np.random.default_rng(3)
    wrong = rng.random(len(picks)) < 0.01
    picks.loc[wrong, "time"] += pd.to_timedelta(
        rng.choice([-2.0, 2.0], wrong.sum()), unit="s"
    )
    model, _, _, fit = invert(data, tables=data.tables.replace(picks=picks))
    for v in ("vp", "vs"):
        moved = np.abs(model[v] - result[0][v]) / result[0][f"{v}_uncertainty"]
        assert (moved < 1.0).all()
    usual = fit.groupby("phase")["uncertainty"].transform("median")
    found = fit["residual"].abs() > 5.0 * usual
    assert set(fit["pick_id"][found]) == set(picks["resource_id"][wrong])


def test_the_uncertainties_of_picks_count(data):
    """What the picks say of themselves is less than what is expected of them."""
    picks = data.tables.picks.assign(uncertainty=0.03)
    model, _, _, fit = invert(data, tables=data.tables.replace(picks=picks))
    extra = {p: model.attrs[f"{p.lower()}_time_uncertainty"] for p in "PS"}
    assert all(0.02 < e < 0.05 for e in extra.values())
    usual = np.hypot(0.03, fit["phase"].map(extra).to_numpy(dtype=float))
    ordinary = np.abs(fit["residual"]) < 2.9 * usual
    np.testing.assert_allclose(fit["uncertainty"][ordinary], usual[ordinary], rtol=2e-3)


def test_p_picks_alone(data):
    """Without S the velocities of S stay, with all their uncertainty."""
    picks = data.tables.picks
    tables = data.tables.replace(picks=picks[picks["phase_hint"] == "P"])
    model, delays, _, fit = quiet(data, tables=tables)
    assert np.isnan(model.attrs["s_time_uncertainty"])
    assert model.attrs["p_time_uncertainty"] > 0.0
    np.testing.assert_allclose(model["vs"], data.start["vs"], rtol=1e-6)
    np.testing.assert_allclose(
        model["vs_uncertainty"], model["start_vs_uncertainty"], rtol=1e-6
    )
    np.testing.assert_array_equal(model["start_vs"], data.start["vs"])
    np.testing.assert_allclose(model["vs_resolution"], 0.0, atol=1e-6)
    assert (np.abs(model["vp"] / EARTH["vp"] - 1.0) < 0.04).all()
    assert delays[["s_delay", "s_delay_uncertainty"]].isna().all(axis=None)
    assert delays["p_delay"].notna().all()
    assert (fit["phase"] == "P").all()


def test_what_is_certain_stays(few):
    held = [0.0, 500.0, 500.0, 0.0]
    model, delays, located, _ = quiet(
        few, vp_uncertainty=held, vs_uncertainty=0.0, delay_uncertainty=0.0
    )
    changed = model["vp"] != few.start["vp"]
    assert changed.tolist() == [False, True, True, False]
    np.testing.assert_array_equal(model["vs"], few.start["vs"])
    assert (model["vp_uncertainty"] > 0.0).tolist() == changed.tolist()
    assert (delays[DELAYS] == 0.0).all(axis=None)
    assert located.arrivals["time_correction"].isna().all()


@pytest.mark.parametrize("held", [True, False])
def test_what_all_s_picks_share_is_in_the_delays(data, held):
    """They are 0.1 s late: the velocities stay, held or not."""
    picks = data.tables.picks
    late = pd.to_timedelta(np.where(picks["phase_hint"] == "S", 0.1, 0.0), unit="s")
    tables = data.tables.replace(picks=picks.assign(time=picks["time"] + late))
    options = dict(start=data.earth, vp_uncertainty=0.0, vs_uncertainty=0.0)
    model, delays, *_ = quiet(data, tables=tables, **(options if held else {}))
    off = delays.set_index("station")[DELAYS] - data.delays
    assert abs(delays["p_delay"].mean()) < 1e-9
    assert (np.abs(off["s_delay"] - 0.1) < 0.05).all()
    for v in ("vp", "vs"):
        assert (np.abs(model[v] / EARTH[v] - 1.0) < 0.015).all()


def test_slow_layers_only_on_request():
    earth = EARTH.assign(
        vp=[5000.0, 5900.0, 5500.0, 6800.0], vs=[2900.0, 3400.0, 3150.0, 3900.0]
    )
    data = make(earth=earth)
    with pytest.raises(ValueError, match="low_velocity_layers"):
        invert(data, start=earth)
    model, *_ = quiet(data, low_velocity_layers=True)
    for v in ("vp", "vs"):
        assert model[v][2] < model[v][1]
        assert (np.abs(model[v] - earth[v]) < 3.0 * model[f"{v}_uncertainty"]).all()


@pytest.mark.parametrize("module, options", [(hypo, {}), (nll, dict(grid_spacing=1e3))])
def test_the_results_go_into_the_locators(few, module, options):
    """The model as it is, and the table of delays as the list of them."""
    model, delays, located, _ = quiet(few)
    by_station = delays.set_index("station")[DELAYS]
    as_list = [
        (station, phase, delay)
        for station, *both in by_station.itertuples()
        for phase, delay in zip("PS", both, strict=True)
    ]
    one, two = (
        module.locate(few.tables, few.inventory, model, delays=d, **options)
        for d in (delays, as_list)
    )
    got, want = new_origins(one), new_origins(two)
    pd.testing.assert_series_equal(got["depth"], want["depth"])
    where = new_origins(located).loc[got.index]
    apart, *_ = gps2dist_azimuth(
        *(o[c].to_numpy() for o in (got, where) for c in ("latitude", "longitude"))
    )
    assert np.median(apart) < 300.0


def test_events_left_out(few):
    tables = few.tables
    ids = tables.events["event_id"]
    origins = tables.origins[tables.origins["event_id"] != ids[0]]
    picks = tables.picks
    of_second = picks["event_id"] == ids[1]
    picks = picks[~of_second | (of_second.cumsum() <= 4)]
    with pytest.warns(sw.EventSkippedWarning) as record:
        _, _, located, fit = invert(
            few, tables=tables.replace(origins=origins, picks=picks)
        )
    text = [str(w.message) for w in record if w.category is sw.EventSkippedWarning]
    assert len(text) == 2
    assert "without a time" in text[0] and ids[0] in text[0]
    assert "fewer than 5 usable" in text[1] and ids[1] in text[1]
    assert set(fit["event_id"]) == set(ids[2:])
    assert len(located.events) == len(ids)
    of = located.origins.groupby("event_id").size()
    assert of[ids[1]] == 1 and (of[ids[2:]] == 2).all()


def test_one_position_and_one_warning_for_each_station(few):
    channels = channel_table(few.inventory)
    deep = channels[:1].assign(location="10", depth=300.0)
    stations = pd.concat([channels, deep], ignore_index=True)
    with pytest.warns(sw.AdjustedWarning) as record:
        got = invert(few, inventory=stations)
    places = [w for w in record if w.category is sw.AdjustedWarning]
    assert len(places) == 1
    assert_same_results(got, quiet(few))


def test_a_bad_fit_is_told(few, monkeypatch):
    """A search that did not end, and trials that ended elsewhere."""
    real = _velocity._velocity.invert

    def spoiled(*args, **kw):
        out = real(*args, **kw)
        far = 2.0 * out["vp_uncertainty"]
        return out | {"converged": False, "vp_spread": far}

    monkeypatch.setattr(_velocity._velocity, "invert", spoiled)
    with pytest.warns(sw.PoorFitWarning) as record:
        invert(few)
    text = [str(w.message) for w in record if w.category is sw.PoorFitWarning]
    assert len(text) == 2 and "stopped before" in text[0]
    assert "other start models" in text[1] and "vp at 0 m" in text[1]


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(vp_uncertainty=[1.0, 2.0]), "vp_uncertainty: must be one number, or one"),
        (dict(vs_uncertainty=-1.0), "uncertaint"),
        # (in km/s, or as a part of the velocity)
        (dict(vp_uncertainty=0.1), "vp_uncertainty: must be in m/s, got 0.1 .*; 0 h"),
        (dict(vs_uncertainty=[0, 300, 0.3, 300]), "vs_uncertainty: .* m/s, got 0.3"),
        (dict(top_uncertainty=-1.0), "top_uncertainty: must be"),
        (dict(top_uncertainty=[1.0, 2.0]), "top_uncertainty: must be one number"),
        (dict(vs_uncertainty=np.nan), "uncertaint"),
        (dict(start=EARTH.assign(vs=EARTH["vp"])), "vs: must be smaller than vp"),
    ],
)
def test_bad_values(few, changes, message):
    with pytest.raises(ValueError, match=message):
        invert(few, **changes)


def test_nothing_to_use(few):
    with (
        pytest.warns(sw.EventSkippedWarning),
        pytest.raises(ValueError, match="no event has an origin and enough picks"),
    ):
        invert(few, tables=few.tables.replace(picks=few.tables.picks.iloc[:4]))
