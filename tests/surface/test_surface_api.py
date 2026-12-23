"""
Surface-wave dispersion (`seis.surface`) through its Python interface. The
velocities, the number of each mode and the derivatives are tested against
theory in ``crates/seis-surface/tests``, and against the original programs
and disba in ``tests/oracle_tests/test_surface.py``.
"""

from __future__ import annotations

import inspect
import sys

import numpy as np
import pandas as pd
import pytest
from seis._seis import surface as _surface
from shared import (
    Draws,
    doc_sections,
    layers_dataset,
    parameter_entries,
    run_fuzz,
    run_with_threads,
)

from seis import io as sio
from seis import surface
from seis.core import velocity
from seis.test import assert_runs_on_seis_pool

PERIODS = [40.0, 5.0, 20.0]


@pytest.fixture(scope="module")
def model():
    return velocity.layered_model(
        [0.0, 10000.0, 35000.0],
        [5800.0, 6600.0, 8000.0],
        [3400.0, 3800.0, 4500.0],
        density=[2700.0, 2900.0, 3300.0],
    )


def by_mode(table: pd.DataFrame, of: str, value="velocity") -> pd.DataFrame:
    """A column for one velocity type, its modes by period (and layer)."""
    columns = ["period", "depth"] if "depth" in table else "period"
    return table[table["velocity_type"] == of].pivot(
        index="mode", columns=columns, values=value
    )


@pytest.fixture(scope="module")
def table(model):
    return pd.DataFrame(dict(model))


def test_dispersion_has_a_row_for_each_velocity(model):
    d = surface.dispersion(model, PERIODS, n_modes=2)
    assert d.columns.tolist() == ["wave", "velocity_type", "mode", "period", "velocity"]
    labels = pd.MultiIndex.from_product(
        [["rayleigh"], ["phase", "group"], [0, 1], PERIODS]
    )
    assert pd.MultiIndex.from_frame(d.iloc[:, :4]).equals(labels)
    assert d["wave"].dtype == d["velocity_type"].dtype == "str"
    assert d.attrs == {"spherical": False}
    # a Rayleigh wave is a little slower than S waves, faster at long periods
    c = by_mode(d, "phase")
    assert 3000.0 < c.loc[0, 5.0] < c.loc[0, 20.0] < c.loc[0, 40.0] < 4500.0
    # the first higher mode has a longest period
    assert np.isnan(c.loc[1, 40.0]) and c.loc[1, 5.0] > c.loc[0, 5.0]
    # the velocities are those of the binding
    columns = [model[c].to_numpy() for c in ("depth", "vp", "vs", "density")]
    out = _surface.dispersion(*columns, np.array(PERIODS), n_modes=2)
    want = np.stack([out["phase_velocity"], out["group_velocity"]])
    np.testing.assert_array_equal(d["velocity"], want.ravel())
    assert surface.dispersion(model, []).empty


def test_the_inversion_takes_the_table_as_it_is(model):
    d = surface.dispersion(model, PERIODS, n_modes=2).dropna()
    start = model.assign(vs=model["vs"] * 1.02)
    _, fit = surface.invert_dispersion(d.assign(uncertainty=10.0), start)
    # (three periods of the fundamental mode and one of the next, of each type)
    assert len(d) == 8
    pd.testing.assert_frame_equal(fit[d.columns], d)


def test_sensitivity_predicts_a_change_of_the_model(model):
    s = surface.sensitivity(model, PERIODS, wave="love")
    d = surface.dispersion(model, PERIODS, wave="love")
    # a row per layer of each row of the velocities
    pd.testing.assert_frame_equal(
        s[s["depth"] == 0.0][d.columns].reset_index(drop=True), d
    )
    assert s["depth"].tolist() == model["depth"].tolist() * 6
    faster = model.assign(vs=model.vs * 1.001)
    new = surface.dispersion(faster, PERIODS, wave="love")
    for of in ("phase", "group"):
        change = by_mode(new, of) - by_mode(d, of)
        slopes = by_mode(s, of, "dvelocity_dvs").loc[0].unstack("depth")
        predicted = (slopes * 0.001 * model.set_index("depth")["vs"]).sum(axis=1)
        np.testing.assert_allclose(predicted, change.loc[0], rtol=5e-3)


def test_models_as_tables_and_files(model, table, tmp_path):
    want = surface.dispersion(model, PERIODS)
    top = table.rename(columns={"depth": "top"})
    top.to_csv(tmp_path / "top.csv", index=False)
    sio.write_velocity_model(model, tmp_path / "model.csv")
    sio.write_velocity_model(model, tmp_path / "model.parquet")
    layers_dataset(model).to_netcdf(tmp_path / "old.nc", engine="scipy")
    for name in ("top.csv", "model.csv", "model.parquet", "old.nc"):
        pd.testing.assert_frame_equal(
            surface.dispersion(tmp_path / name, PERIODS), want, check_exact=True
        )
    for value in (table, top):
        pd.testing.assert_frame_equal(
            surface.dispersion(value, PERIODS), want, check_exact=True
        )


def test_water_is_a_first_layer_without_s_waves(table):
    water = pd.DataFrame({"depth": [0.0], "vp": 1500.0, "vs": 0.0, "density": 1030.0})
    ocean = pd.concat([water, table.assign(depth=table["depth"] + 4000.0)])
    wet = surface.sensitivity(ocean, [10.0])
    dry = surface.dispersion(table, [10.0])
    # (the rows of the phase velocity and the first layer)
    assert wet["velocity"][0] < dry["velocity"][0]
    assert wet["dvelocity_dvs"][0] == 0.0 and wet["dvelocity_dthickness"][0] < 0.0
    love = [surface.dispersion(m, [10.0], wave="love") for m in (ocean, table)]
    pd.testing.assert_frame_equal(*love, rtol=1e-12)


def test_a_spherical_earth_is_faster_at_long_periods(model):
    flat, sphere = (
        surface.dispersion(model, [5.0, 200.0], spherical=spherical)
        for spherical in (False, True)
    )
    ratio = sphere["velocity"] / flat["velocity"]
    assert abs(ratio[0] - 1.0) < 2e-3 < ratio[1] - 1.0
    assert sphere.attrs["spherical"] is True


def test_bad_input_is_a_value_error(model, table):
    bare = model.drop(columns="density")
    buried = table.assign(vs=[3400.0, 0.0, 4500.0])
    cases = [
        ("the density is missing", (bare, PERIODS), {}, "no density .*takes density="),
        ("a period of 0", (table, [1.0, 0.0]), {}, r"periods\[1\]: must be finite"),
        ("too short a period", (table, [1e-6]), {}, "too short for the thickness"),
        ("a negative count", (table, PERIODS), {"n_modes": -1}, "n_modes"),
        ("no modes", (table, PERIODS), {"n_modes": 0}, "n_modes: must be at least 1"),
        ("another wave", (table, PERIODS), {"wave": "P"}, "'rayleigh' or 'love'"),
        ("periods in rows", (table, [[1.0], [2.0]]), {}, "periods"),
        ("a buried ocean", (buried, PERIODS), {}, r"vs\[1\]: must be positive"),
    ]  # fmt: skip
    for case, args, keywords, message in cases:
        for function in (surface.dispersion, surface.sensitivity):
            with pytest.raises(ValueError, match=message):
                function(*args, **keywords)
                pytest.fail(case)
    nodes = [0.0, 1000.0]
    grid = velocity.layered_to_grid(model, nodes, nodes, nodes, "SIMPLE 35 -117 0")
    with pytest.raises(ValueError, match="1D velocity models only"):
        surface.dispersion(grid, PERIODS)
    with pytest.raises(TypeError, match=r"layered_model\(\)"):
        surface.dispersion(layers_dataset(model), PERIODS)
    with pytest.raises(TypeError, match="not list"):
        surface.dispersion([1.0, 2.0], PERIODS)
    with pytest.raises(ValueError, match="wave: expected a str"):
        _surface.check_params(wave=3)


def test_defaults_are_those_of_the_docstrings():
    assert surface.DEFAULTS == {
        "wave": "rayleigh",
        "n_modes": 1,
        "spherical": False,
        "min_velocity": 2000.0,
        "max_velocity": 5000.0,
        "alpha": 50.0,
        "min_snr": 5.0,
        "min_wavelengths": 3.0,
        "source_phase": 0.7853981633974483,
        "vs_uncertainty": None,
        "smoothing_length": None,
        "vp_rule": "brocher",
        "max_iterations": 100,
    }
    for function in (surface.dispersion, surface.sensitivity):
        sections = doc_sections(inspect.getdoc(function))
        names = [e.split(" : ")[0] for e in parameter_entries(sections)]
        assert names == list(inspect.signature(function).parameters)


def test_limits():
    limits = surface.LIMITS
    assert limits["max_radians"] == 1e5 and limits["max_layers"] == 10_000
    with pytest.raises(TypeError):
        limits["max_layers"] = 1
    n = limits["max_layers"] + 1
    layers = {"depth": np.arange(n), "vp": 6000.0, "vs": 3500.0, "density": 2700.0}
    with pytest.raises(ValueError, match="must be at most 10000, got 10001"):
        surface.dispersion(pd.DataFrame(layers), [1.0])


def test_outputs_are_the_arrays_of_rust(table):
    columns = [table[c].to_numpy() for c in ("depth", "vp", "vs", "density")]
    out = _surface.sensitivity(*columns, np.array(PERIODS), n_modes=2)
    for name, values in out.items():
        assert values.flags.owndata is False and values.base is not None, name
        assert values.shape == ((2, 3) if name.endswith("velocity") else (2, 3, 3))
    # and those of the public table, row by row
    public = surface.sensitivity(table, PERIODS, n_modes=2)
    for of, rows in public.groupby("velocity_type"):
        for to in ("vp", "vs", "density", "thickness"):
            np.testing.assert_array_equal(
                rows[f"dvelocity_d{to}"], out[f"d{of}_d{to}"].ravel(), err_msg=to
            )


def test_threads_change_nothing():
    run_with_threads(
        """
import pickle, sys
import numpy as np
from seis import surface
from seis.core import velocity
model = velocity.layered_model([0.0, 3000.0, 30000.0], [5000.0, 6500.0, 8000.0],
                               [2900.0, 3700.0, 4500.0], density=[2800.0] * 3)
s = surface.sensitivity(model, np.linspace(0.5, 60.0, 200), n_modes=4)
sys.stdout.buffer.write(pickle.dumps({k: v.to_numpy() for k, v in s.items()}))
"""
    )


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis import surface\n"
        "from seis.core import velocity\n"
        "model = velocity.layered_model([0.0, 9e3], [5e3, 8e3], [2.9e3, 4.5e3],"
        " density=[2.8e3] * 2)\n"
        "surface.sensitivity(model, np.linspace(0.5, 60.0, 500))\n"
    )


def _case(d: Draws):
    """The binding's arguments, some of them broken."""
    n = d.integer(0, 5)
    odd = [np.nan, np.inf, 0.0, -1.0, 1e300]

    def chance(p):
        return d.real(0.0, 1.0) < p

    def column(low, high, size):
        values = np.array([d.real(low, high) for _ in range(size)])
        if size and chance(0.05):
            values[d.integer(0, size - 1)] = d.choice(odd)
        return values

    columns = [
        np.cumsum(column(1.0, 20000.0, n)),
        column(3000.0, 8000.0, n),
        column(500.0, 4500.0, n),
        column(1000.0, 3500.0, n + chance(0.05)),
    ]
    if n and chance(0.2):
        columns[2][0] = 0.0
    periods = column(0.1, 200.0, d.integer(0, 4))
    keywords = {
        "wave": d.choice(["rayleigh", "love"]),
        "n_modes": d.integer(0, 5) if chance(0.2) else 2,
        "spherical": chance(0.5),
    }
    return columns, periods, keywords


def _check(case) -> bool:
    columns, periods, keywords = case
    out = _surface.sensitivity(*columns, periods, **keywords)
    c, u = out["phase_velocity"], out["group_velocity"]
    exists = ~np.isnan(c)
    assert (c[exists] > 0).all()
    # (flattening a sphere makes its layers a little faster)
    assert (c[exists] < 1.2 * columns[2][-1]).all()
    assert np.isfinite(u[exists]).all() and np.isnan(u[~exists]).all()
    for name, values in out.items():
        assert np.isfinite(values[exists]).all(), name
    # a mode exists only where the ones below it do
    assert (exists[1:] <= exists[:-1]).all()
    return True


@pytest.mark.parametrize("sampled", [True, False])
def test_any_input_gives_modes_or_a_value_error(sampled):
    run_fuzz(_case, _check, (0.35, 0.95), sampled=sampled)
