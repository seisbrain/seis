"""The Rust bindings ``seis._seis.velocity``: parameters, validation, zero
copy, fuzzing and thread-count determinism."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
from seis._seis import velocity as V
from shared import assert_same, run_fuzz, run_with_threads
from velocity_helpers import columns

from seis import locate
from seis.test import assert_runs_on_seis_pool

FEW = dict(n_trials=2)


@pytest.fixture(scope="module")
def case():
    return columns(n_events=12)


def test_the_docstring_states_the_defaults():
    lines = inspect.getdoc(locate.invert_velocity_model).splitlines()
    for name, value in V.DEFAULTS.items():
        assert f"{name} : {type(value).__name__}, default {value}" in lines
        assert locate.VELOCITY_DEFAULTS[name] == value


def test_the_limit_of_the_trials_is_the_one_stated():
    most = locate.VELOCITY_LIMITS["max_trials"]
    V.check_params(n_trials=most)
    with pytest.raises(ValueError, match=f"^n_trials: must be from 0 to {most}, got"):
        V.check_params(n_trials=most + 1)


@pytest.mark.parametrize(
    "name, value",
    [
        ("delay_uncertainty", -0.1),
        ("delay_uncertainty", np.nan),
        ("delay_uncertainty", np.inf),
        ("n_trials", 10**9),
        ("n_trials", -1),
    ],
)
def test_bad_parameters(name, value):
    with pytest.raises((ValueError, OverflowError), match=name):
        V.check_params(**{name: value})


def test_unknown_parameter():
    with pytest.raises(TypeError, match="unexpected keyword"):
        V.check_params(damping=1.0)


@pytest.mark.parametrize(
    "table, column, row, value, message",
    [
        ("layers", "vp", 1, 0.0, "vp"),
        ("layers", "vp", 1, np.nan, "vp"),
        ("layers", "vp", 0, 2000.0, "vs"),
        ("layers", "depth", 1, 0.0, "depth"),
        ("layers", "vs_uncertainty", 1, -1.0, "uncertaint"),
        ("layers", "top_uncertainty", 1, np.nan, "top_uncertainty"),
        ("layers", "top_uncertainty", 1, -1.0, "top_uncertainty"),
        ("stations", "latitude", 0, 95.0, "latitude"),
        ("stations", "elevation", 0, np.nan, "elevation"),
        ("events", "longitude", 0, np.nan, "longitude"),
        ("events", "offsets", 1, 10**6, "offsets"),
        ("picks", "station", 0, 10**6, "station"),
        ("picks", "phase", 0, 2, "phase"),
        ("picks", "time", 0, np.nan, "time"),
        ("picks", "uncertainty", 0, -0.1, "uncertaint"),
    ],
)
def test_bad_values(case, table, column, row, value, message):
    changed = case[table][column].copy()
    changed[row] = value
    given = case | {table: case[table] | {column: changed}}
    with pytest.raises(ValueError, match=message):
        V.invert(**given, **FEW)


@pytest.mark.parametrize("longitude", [0.0, 30.0])
def test_an_event_off_the_map_is_an_error(longitude):
    """A station with grossly wrong coordinates takes events with it."""
    case = columns(n_events=12)
    case["stations"]["longitude"] = case["stations"]["longitude"].copy()
    case["stations"]["longitude"][0] = longitude
    what = r"^events\[2\]: .*coordinates of every station"
    with pytest.raises(ValueError, match=what):
        V.invert(**case, n_trials=0)


def test_columns_are_read_and_returned_without_a_copy(case):
    out = V.invert(**case, **FEW, _debug_input_addresses=True)
    assert out.pop("_input_addresses") == {
        f"{table}['{name}']": column.__array_interface__["data"][0]
        for table, of in case.items()
        for name, column in of.items()
    }
    for name, column in out.items():
        if np.ndim(column) and name != "extra_uncertainty":
            assert column.flags.owndata is False and column.base is not None, name
    strided = {
        table: {name: np.repeat(column, 2)[::2] for name, column in of.items()}
        for table, of in case.items()
    }
    np.testing.assert_equal(V.invert(**strided, **FEW), out)


def test_wrong_kinds_of_columns(case):
    single = case["picks"]["time"].astype(np.float32)
    with pytest.raises((TypeError, ValueError), match="time"):
        V.invert(**case | {"picks": case["picks"] | {"time": single}})
    missing = {k: v for k, v in case["layers"].items() if k != "vs"}
    with pytest.raises((KeyError, TypeError, ValueError), match="vs"):
        V.invert(**case | {"layers": missing})


SCRIPT = """
import pickle
from seis._seis import velocity as V
from velocity_helpers import columns
sys.stdout.buffer.write(pickle.dumps(V.invert(**columns(n_events=12), n_trials=3)))
"""


def test_threads(case):
    one = run_with_threads(SCRIPT, path=[Path(__file__).parent])[0]
    assert_same(one, V.invert(**case, n_trials=3))


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_pool_of_seis():
    path = str(Path(__file__).parent)
    code = SCRIPT.replace("sys.stdout.buffer.write(pickle.dumps(", "((")
    assert_runs_on_seis_pool(f"import sys\nsys.path[:0] = [{path!r}]\n{code}")


@pytest.mark.parametrize("sampled", [True, False])
def test_fuzz(case, sampled):
    """Any columns give an error or finite results."""

    def build(d):
        given = {table: dict(of) for table, of in case.items()}
        for _ in range(d.integer(0, 2)):
            table = d.choice(sorted(given))
            name = d.choice(sorted(given[table]))
            column = given[table][name].copy()
            value = d.choice([0.0, -1.0, 1.0, 1e4, 1e300, np.nan, np.inf])
            if column.dtype == np.int64:
                value = d.choice([-1, 0, 1, 2, 10**12])
            column[d.integer(0, len(column) - 1)] = value
            given[table][name] = column
        return given, dict(
            delay_uncertainty=d.choice([0.0, 0.3, 1e6]),
            low_velocity_layers=d.choice([True, False]),
            n_trials=d.integer(0, 1),
            seed=d.integer(0, 5),
        )

    def check(case):
        given, params = case
        out = V.invert(**given, **params)
        for name, values in out.items():
            none = "delay" in name or ("spread" in name and params["n_trials"] == 0)
            assert np.all(np.isfinite(values) | (none & np.isnan(values))), name
        return True

    run_fuzz(build, check, (0.2, 0.9), sampled=sampled, max_examples=60)
