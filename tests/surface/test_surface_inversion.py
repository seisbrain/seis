"""
The inversion of dispersion curves (`seis.surface.invert_dispersion`) against
known models and against SciPy's least squares on the same objective.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares

import seis.warnings as sw
from seis import io, surface
from seis.core import earth, velocity
from seis.surface import _inversion

# (some of these crusts have a half-space a little above Brocher's range)
pytestmark = pytest.mark.filterwarnings("ignore::seis.warnings.RiskySettingWarning")

KINDS = [(w, v) for w in ("rayleigh", "love") for v in ("phase", "group")]
PERIODS = np.geomspace(4.0, 50.0, 12)
TOPS = np.arange(0.0, 60e3, 4e3)
START = np.interp(TOPS, [0.0, 40e3], [3100.0, 4400.0])


BAD_COUNTS = [0, -1, 1.5, 100.0, np.nan, np.inf, True, "9"]


def layers(vs, tops=TOPS):
    vp = earth.vp_from_vs(vs)
    return velocity.layered_model(tops, vp, vs, density=earth.density_from_vp(vp))


def curves(model, periods=PERIODS, kinds=KINDS, modes=(0,), rng=None, error=0.005):
    rows = []
    for wave, of in kinds:
        d = surface.dispersion(model, periods, wave=wave, n_modes=max(modes) + 1)
        rows.append(d[(d["velocity_type"] == of) & d["mode"].isin(modes)])
    out = pd.concat(rows).dropna().reset_index(drop=True)
    out["uncertainty"] = error * out.velocity
    if rng is not None:
        out["velocity"] += out.uncertainty * rng.normal(size=len(out))
    return out


@pytest.fixture(scope="module")
def truth():
    return layers(START * (1.0 + 0.06 * np.sin(TOPS / 9e3)))


@pytest.fixture(scope="module")
def data(truth):
    return curves(truth, rng=np.random.default_rng(1))


def middles(tops):
    return np.append((tops[1:] + tops[:-1]) / 2.0, tops[-1])


def objective(start, table, doubt, length):
    """The residuals of the documented objective, written here on their own:
    of the data, and of ln Vs whitened by the start model's covariance."""
    vs, z = start.vs.to_numpy(), middles(start.depth.to_numpy())
    covariance = np.exp(-np.abs(z[:, None] - z) / length)
    whiten = np.linalg.inv(np.linalg.cholesky(covariance)) / (doubt / vs)

    def residuals(ln_vs):
        new = np.exp(ln_vs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = [earth.vp_from_vs(v) for v in (vs, new)]
            g = [earth.density_from_vp(p) for p in f]
        vp, density = start.vp * f[1] / f[0], start.density * g[1] / g[0]
        model = velocity.layered_model(start.depth, vp, new, density=density)
        found = curves(model).velocity
        misfit = (table.velocity - found) / table.uncertainty
        return np.r_[misfit, whiten @ (ln_vs - np.log(vs))]

    return residuals


def test_the_model_and_its_uncertainty_are_those_of_scipy(data):
    start = layers(START)
    model, fit = surface.invert_dispersion(
        data, start, vs_uncertainty=300.0, smoothing_length=10e3
    )
    residuals = objective(start, data, 300.0, 10e3)
    out = least_squares(residuals, np.log(START), jac="3-point", xtol=1e-12)
    sd = np.sqrt(np.diag(np.linalg.inv(out.jac.T @ out.jac)))
    assert np.abs(out.x - np.log(model.vs)).max() < 0.01 * sd.min()
    np.testing.assert_allclose(model.vs_uncertainty / model.vs, sd, rtol=1e-3)
    m = len(data)
    np.testing.assert_allclose(
        fit.residual / fit.uncertainty, out.fun[:m], atol=1e-2, rtol=0
    )
    misfit = np.sqrt(np.mean(out.fun[:m] ** 2))
    assert model.attrs["rms_misfit"] == pytest.approx(misfit, 1e-3)
    # the resolution matrix: the answer's change for a change of the data's earth
    g = out.jac[:m]
    want = np.linalg.solve(out.jac.T @ out.jac, g.T @ g)
    np.testing.assert_allclose(np.stack(model.resolution), want, atol=2e-3)
    want = 1.0 - (sd / (300.0 / START)) ** 2
    np.testing.assert_allclose(model.vs_resolution, want, atol=2e-3)


def test_the_resolution_of_independent_layers_is_the_diagonal(data):
    model, _ = _quietly(data, layers(START), smoothing_length=1.0)
    diagonal = np.diag(np.stack(model.resolution))
    np.testing.assert_allclose(model.vs_resolution, diagonal, atol=1e-9)
    assert diagonal.max() > 0.5


def test_the_true_model_comes_back(truth, data):
    before = data.copy()
    model, fit = surface.invert_dispersion(data, layers(START))
    off = (model.vs - truth.vs) / model.vs_uncertainty
    assert np.abs(off).max() < 3.0
    assert model.attrs["converged"] is True and model.attrs["rms_misfit"] < 1.2
    closer = np.std(model.vs - truth.vs) / np.std(START - truth.vs)
    assert closer < 0.4
    d = surface.dispersion(model, PERIODS)
    np.testing.assert_allclose(fit.predicted[:24], d.velocity, rtol=1e-12)
    np.testing.assert_array_equal(fit.residual, fit.velocity - fit.predicted)
    pd.testing.assert_frame_equal(data, before)
    # the defaults, as applied
    np.testing.assert_array_equal(model.start_vs, START)
    np.testing.assert_allclose(model.start_vs_uncertainty, 0.4 * START)
    longest = (data.velocity * data.period).max()
    assert model.attrs["smoothing_length"] == pytest.approx(longest / 40)
    np.testing.assert_array_equal(model.depth, TOPS)


def test_the_model_goes_where_a_velocity_model_goes(data, tmp_path):
    model, _ = surface.invert_dispersion(data, layers(START))
    plain = velocity.check_layered_model(model)
    assert list(plain.columns) == ["depth", "vp", "vs", "density"]
    for name in ("model.csv", "model.parquet"):
        new = plain.rename(columns={"depth": "depth_min"})
        io.write_velocity_model(new, tmp_path / name)
        back = io.read_velocity_model(tmp_path / name).to_frame()
        pd.testing.assert_frame_equal(back, new, check_exact=True)
    # pandas compares the attrs of the tables it joins
    assert pd.concat([model, model]).attrs == model.attrs
    waves = surface.sensitivity(model, PERIODS[:2]).merge(model, on="depth")
    assert len(waves) == 4 * len(model)


def test_errors_are_as_large_as_stated():
    """Models drawn as the start model's doubt says, and data model."""
    rng, z = np.random.default_rng(3), middles(TOPS)
    root = np.linalg.cholesky(np.exp(-np.abs(z[:, None] - z) / 15e3))
    off = []
    for _ in range(30):
        true = START * np.exp(150.0 / START * (root @ rng.normal(size=len(TOPS))))
        model, _ = surface.invert_dispersion(
            curves(layers(true), rng=rng), layers(START),
            vs_uncertainty=150.0, smoothing_length=15e3,
        )  # fmt: skip
        off.append((model.vs - true) / model.vs_uncertainty)
    assert 0.85 < np.sqrt(np.mean(np.square(off))) < 1.15


def test_layers_below_the_reach_of_the_data_stay():
    tops = np.r_[np.arange(0.0, 30e3, 3e3), 200e3, 300e3]
    vs = np.interp(tops, [0.0, 30e3], [3200.0, 4200.0])
    table = curves(layers(vs * 1.05, tops), PERIODS[:4])
    model, _ = surface.invert_dispersion(table, layers(vs, tops))
    assert model.vs.iloc[-1] == pytest.approx(vs[-1], rel=1e-6)
    doubt = model.vs_uncertainty / model.start_vs_uncertainty
    assert doubt.iloc[-1] == pytest.approx(1.0, rel=1e-3) and doubt[0] < 0.1
    assert np.abs(model.resolution.iloc[-1]).max() < 1e-3
    assert model.resolution[0].sum() == pytest.approx(1.0, abs=0.1)


def test_layers_cut_in_two_give_the_same_uncertainty(data):
    """But for the top and the layer on the half-space, which the data fix so
    well that they tell the halves apart."""
    keywords = {"vs_uncertainty": 300.0, "smoothing_length": 10e3}
    sd = []
    for tops in (np.arange(0.0, 60e3, 2.5e3), np.arange(0.0, 60e3, 1.25e3)):
        start = layers(np.interp(tops, TOPS, START), tops)
        model, _ = surface.invert_dispersion(data, start, **keywords)
        sd.append(model.set_index("depth").vs_uncertainty.loc[10e3:52.5e3])
    ratio = (sd[1] / sd[0]).dropna()  # (at the depths of both)
    assert len(ratio) == 18 and ((ratio > 0.95) & (ratio < 1.1)).all()


def test_a_held_layer_leaves_its_neighbours_free(truth, data):
    doubt = np.full(len(TOPS), 400.0)
    start = layers(START)
    free, _ = surface.invert_dispersion(data, start, vs_uncertainty=doubt)
    doubt[3] = 0.0
    held, _ = surface.invert_dispersion(data, start, vs_uncertainty=doubt)
    assert held.vs[3] == START[3] and held.vs_uncertainty[3] == 0.0
    assert (held.resolution[3] == 0.0).all()
    for i in (2, 4):
        assert abs(held.vs[i] - START[i]) > 20.0
        assert held.vs_uncertainty[i] > 0.3 * free.vs_uncertainty[i]
    all_held, _ = _quietly(data, start, vs_uncertainty=0.0)
    np.testing.assert_array_equal(all_held.vs, START)
    assert all_held.attrs["converged"] and (all_held.vs_uncertainty == 0.0).all()
    assert (all_held.vs_resolution == 0.0).all()


def _quietly(*args, **keywords):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.SeisWarning)
        return surface.invert_dispersion(*args, **keywords)


def test_distances_are_between_middles_and_the_top_of_the_half_space():
    """Data that fix only the first layer pull on the others by the
    correlation, exp(-distance / length), alone."""
    tops = np.array([0.0, 2e4, 3e4, 6e4])
    start = layers(np.full(4, 3500.0), tops)
    table = pd.DataFrame(
        {"wave": "rayleigh", "velocity_type": "phase", "period": [0.5]}
    )
    table = table.assign(velocity=3100.0, uncertainty=1.0)
    model, _ = _quietly(table, start, vs_uncertainty=100.0, smoothing_length=3e4)
    change = np.log(model.vs / 3500.0).to_numpy()
    want = np.exp(-(np.array([1e4, 2.5e4, 4.5e4, 6e4]) - 1e4) / 3e4)
    np.testing.assert_allclose(change / change[0], want, rtol=1e-6)


@pytest.mark.parametrize(
    "keywords",
    [
        {"smoothing_length": 1e12},
        {"smoothing_length": 1e-3},
        {"vs_uncertainty": 1.0},  # (m/s, the smallest)
        {"vs_uncertainty": 1e5, "smoothing_length": 1e9},
    ],
)
def test_nearly_singular_systems_have_an_answer(data, keywords):
    model, fit = _quietly(data, layers(START), **keywords)
    resolution = np.stack(model.resolution)
    for values in (model.vs, model.vs_uncertainty, resolution, fit.predicted):
        assert np.isfinite(values).all()
    assert (model.vs_uncertainty >= 0.0).all()
    if keywords == {"smoothing_length": 1e12}:  # one factor for all layers
        assert np.ptp(model.vs.to_numpy() / START) < 1e-3


def test_very_thin_layers_have_an_answer(data):
    tops = np.sort(np.r_[TOPS, TOPS[1:] + 0.01])
    start = layers(np.interp(tops, TOPS, START), tops)
    model, _ = _quietly(data, start)
    thick, _ = _quietly(data, layers(START))
    assert np.isfinite(model.vs_uncertainty).all()
    below = model.set_index("depth").vs.loc[TOPS[1:-1] + 0.01]
    np.testing.assert_allclose(below, thick.vs[1:-1], rtol=0.01)


def test_rows_count_each_and_in_any_order(data):
    start = layers(START)
    model, _ = surface.invert_dispersion(data, start)
    shuffled = data.sample(frac=1.0, random_state=0)
    again, fit = surface.invert_dispersion(shuffled, start)
    np.testing.assert_allclose(again.vs, model.vs, rtol=1e-8)
    assert fit.index.equals(shuffled.index)
    twice = pd.concat([data, data], ignore_index=True)
    double, _ = surface.invert_dispersion(twice, start)
    half = data.assign(uncertainty=data.uncertainty / np.sqrt(2.0))
    precise, _ = surface.invert_dispersion(half, start)
    np.testing.assert_allclose(double.vs, precise.vs, rtol=1e-4)
    no_mode, _ = surface.invert_dispersion(data.drop(columns="mode"), start)
    np.testing.assert_array_equal(no_mode.vs, model.vs)


def test_higher_modes_that_the_start_model_lacks(truth):
    table = curves(truth, kinds=KINDS[:1], modes=(0, 1, 2))
    slow = layers(START * np.linspace(1.0, 0.88, len(TOPS)))
    periods = np.unique(table.period)
    lacks, has = (
        surface.dispersion(m, periods, n_modes=3).velocity.notna()
        for m in (slow, truth)
    )
    assert has.sum() > lacks.sum()
    _, fit = surface.invert_dispersion(table, slow)
    assert fit.predicted.notna().all()
    assert np.abs(fit.residual / fit.uncertainty).max() < 1.0
    # one datum of a mode no such model has: left out, NaN in the fit
    extra = table.iloc[[0]].assign(mode=5, period=50.0)
    with pytest.warns(sw.DataSkippedWarning, match=f"^1 of {len(table) + 1} ") as w:
        model, fit = surface.invert_dispersion(pd.concat([table, extra]), slow)
    assert [x.category for x in w] == [sw.DataSkippedWarning]
    assert np.isnan(fit.predicted.iloc[-1])
    assert np.isfinite(model.attrs["rms_misfit"])
    with pytest.raises(ValueError, match="start model has none of the modes"):
        surface.invert_dispersion(extra, slow)


def test_rules_for_vp_and_density(truth, data):
    start = layers(START)
    start = start.assign(vp=start.vp * 1.05, density=start.density * 0.95)
    for rule in ("fixed", "brocher"):
        model, _ = _quietly(data, start, vp_rule=rule)
        if rule == "fixed":
            np.testing.assert_array_equal(model.vp, start.vp)
            np.testing.assert_array_equal(model.density, start.density)
        else:
            np.testing.assert_allclose(
                model.vp / earth.vp_from_vs(model.vs), 1.05, rtol=1e-12
            )


def test_a_spherical_earth(truth):
    spherical = {"spherical": True}
    d = surface.dispersion(truth, PERIODS, settings=spherical)
    table = d.assign(uncertainty=10.0)
    model, _ = surface.invert_dispersion(table, truth, settings=spherical)
    np.testing.assert_allclose(model.vs, truth.vs, rtol=1e-9)


def test_a_bad_fit_and_an_early_end_warn(data, monkeypatch):
    wrong = data.assign(velocity=data.velocity.where(data.index != 3, 2500.0))
    with pytest.warns(sw.PoorFitWarning, match="misfit is .* do not rely") as w:
        model, _ = surface.invert_dispersion(wrong, layers(START))
    assert len(w) == 1 and model.attrs["converged"]
    assert model.attrs["rms_misfit"] > 1.2
    with pytest.warns(sw.PoorFitWarning, match="best model: try a start model"):
        model, _ = surface.invert_dispersion(
            data, layers(START), settings={"max_iterations": 1}
        )
    assert model.attrs["iterations"] == 1 and not model.attrs["converged"]
    # no step gives a model that has modes: the start model comes back
    real, calls = _inversion.predict, []

    def once(*args):
        calls.append(args)
        if len(calls) > 1:
            raise ValueError("no such model")
        return real(*args)

    monkeypatch.setattr(_inversion, "predict", once)
    with pytest.warns(sw.PoorFitWarning, match="best model: try a start model"):
        model, _ = surface.invert_dispersion(data, layers(START))
    np.testing.assert_array_equal(model.vs, START)


def test_a_stall_away_from_the_minimum_warns(monkeypatch):
    """Small steps alone are no sign of the end: here longer ones are refused,
    as where a mode would be lost. The data fit, so nothing else warns."""
    table = curves(layers(START), error=0.01)
    table["velocity"] *= 1.01
    real = _inversion.predict

    def walled(top, vs, *args):
        if vs[0] > 1.0001 * START[0]:
            raise ValueError("no such model")
        return real(top, vs, *args)

    monkeypatch.setattr(_inversion, "predict", walled)
    with pytest.warns(sw.PoorFitWarning, match="best model: try a start model"):
        model, _ = surface.invert_dispersion(table, layers(START))
    assert model.attrs["converged"] is False and model.attrs["rms_misfit"] < 1.2
    assert model.attrs["iterations"] > 10
    assert model.vs[0] == pytest.approx(1.0001 * START[0])


def test_vs_far_above_the_range_of_brocher_warns_once():
    fast = np.where(TOPS > 50e3, 5200.0, START)
    table, start = curves(layers(fast)), layers(fast)
    with pytest.warns(sw.RiskySettingWarning, match="above 5000 m/s") as w:
        surface.invert_dispersion(table, start)
    assert len(w) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        surface.invert_dispersion(table, start, vp_rule="fixed")
        held = np.where(fast > 5000.0, 0.0, 400.0)  # (Vp doesn't change there)
        surface.invert_dispersion(table, start, vs_uncertainty=held)


def test_bad_input_is_an_error_that_names_it(data):
    start = layers(START)
    for column, value, message in [
        ("velocity", np.nan, r"\bvelocity\[7\]: must be finite and positive, got nan"),
        ("uncertainty", 0.0, r"uncertainty\[7\]: must be finite and positive, got 0.0"),
        ("uncertainty", -1.0, r"curves.uncertainty\[7\]"),
        ("period", np.inf, r"curves.period\[7\]"),
        ("mode", 0.5, r"curves.mode\[7\]: must be a whole number from 0 up"),
        ("wave", "P", r"curves.wave\[7\]: must be rayleigh or love, got P"),
        ("velocity_type", None, r"curves.velocity_type\[7\]: must be phase or group"),
    ]:
        bad = data.assign(mode=0.0)
        bad[column] = bad[column].astype(object)
        bad.loc[7, column] = value
        with pytest.raises(ValueError, match=message):
            surface.invert_dispersion(bad, start)
    for keywords, message in [
        ({"vs_uncertainty": -1.0}, "^vs_uncertainty: "),
        ({"vs_uncertainty": np.nan}, "^vs_uncertainty: "),
        ({"vs_uncertainty": [1.0, 2.0]}, "^vs_uncertainty: "),
        ({"vs_uncertainty": 0.4}, "^vs_uncertainty: must be in m/s, got 0.4 "),
        ({"smoothing_length": 0.0}, "^smoothing_length: "),
        *(
            ({"settings": {"max_iterations": n}}, "^max_iterations: ")
            for n in BAD_COUNTS
        ),
        ({"vp_rule": "gardner"}, "^vp_rule: must be 'brocher' or 'fixed'"),
    ]:
        with pytest.raises(ValueError, match=message):
            surface.invert_dispersion(data, start, **keywords)
    water = start.copy()
    water.loc[0, "vs"] = 0.0
    with pytest.raises(ValueError, match="no water on top"):
        surface.invert_dispersion(data, water)
    with pytest.raises(ValueError, match="at least one layer, got 0"):
        surface.invert_dispersion(data, water.iloc[:0])
    with pytest.raises(ValueError, match="finite and increase"):
        surface.invert_dispersion(data, water.assign(depth=np.nan, vs=START))
    with pytest.raises(ValueError, match="no density"):
        surface.invert_dispersion(data, start.drop(columns="density"))
    with pytest.raises(ValueError, match="no rows"):
        surface.invert_dispersion(data.iloc[:0], start)
    with pytest.raises(ValueError, match="uncertainty"):
        surface.invert_dispersion(data.drop(columns="uncertainty"), start)
    with pytest.raises(TypeError, match="DataFrame"):
        surface.invert_dispersion([1.0], start)


def test_relations_of_brocher():
    """Values of eq. 9 and eq. 1 worked out by hand at 1 and 2 km/s."""
    vp = earth.vp_from_vs([1000.0, 2000.0])
    np.testing.assert_allclose(vp, [2458.2, 3592.7], rtol=1e-12)
    assert earth.density_from_vp(2000.0) == pytest.approx(1905.392, rel=1e-12)
    for function, inside, outside in [
        (earth.vp_from_vs, [1.0, 4500.0], [4500.1]),
        (earth.density_from_vp, [1500.0, 8500.0], [1499.0, 8501.0]),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            function(inside)
        for v in outside:
            with pytest.warns(sw.RiskySettingWarning, match="range of Brocher"):
                assert np.isfinite(function(v))
        for v in (0.0, -1.0, np.nan, [1.0, np.inf]):
            with pytest.raises(ValueError, match="must be finite and positive"):
                function(v)
