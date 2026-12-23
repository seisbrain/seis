"""
The rules of the simple API (AGENTS.md, "Program API conventions"), for the
programs that follow them: one function for a task, its options with their
real defaults in the signature, everything rarely used in ``settings`` under
the original program's names, the same option names everywhere.

A program that is done adds a row to `PROGRAMS`, and a new option name a line
to `OPTIONS`, on purpose.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest
from shared import Unreadable

from seis.core._params import Defaults

#: The packages, each with its functions besides ``io`` and ``SETTINGS``. A
#: function has the parameters of its binding, ``DEFAULTS`` there.
PROGRAMS = {"seis.locate.growclust": ("relocate",)}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "stations": "an inventory or a station table",
    "velocity_model": "a table or a file",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "grids": "travel-time grids of the stations",
}

#: The options, each with its meaning, the same in every program. Limits begin
#: with min_ or max_, numbers of something with n_.
OPTIONS = {
    "fill_cc": "correlation of the differential times that have none",
    "max_rms": "largest RMS residual that is accepted (s)",
    "max_station_distance": "farthest station that counts (m)",
    "min_cc": "smallest correlation that counts",
    "min_obs": "fewest times that must link two events",
    "n_bootstrap": "number of bootstrap resamples",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
}

CASES = [
    pytest.param(importlib.import_module(package), name, id=f"{package}.{name}")
    for package, names in PROGRAMS.items()
    for name in names
]


def options(module, name) -> dict:
    """The options of a function and their defaults."""
    parameters = inspect.signature(getattr(module, name)).parameters.values()
    assert all(p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in parameters)
    return {p.name: p.default for p in parameters if p.name not in INPUTS}


@pytest.mark.parametrize("package", PROGRAMS)
def test_public_names(package):
    module = importlib.import_module(package)
    assert set(module.__all__) == {"SETTINGS", "io", *PROGRAMS[package]}


def test_option_names():
    """No program calls an option by a name of its own, and the list has none
    that no program uses."""
    used = [name for case in CASES for name in options(*case.values)]
    assert set(used) == set(OPTIONS)
    assert not [name for name in used if name.startswith("legacy")]


@pytest.mark.parametrize("module, name", CASES)
def test_defaults_are_rusts(module, name):
    """The signature and ``SETTINGS`` have every parameter of the binding,
    each once, with its default. An option that the binding does not know is
    None: not given."""
    binding = importlib.import_module(f"seis._seis.{module.__name__.split('.')[-1]}")
    given = options(module, name)
    real = {k: v for k, v in given.items() if v is not None}
    assert not real.keys() & module.SETTINGS.keys()
    assert {**real, **module.SETTINGS} == binding.DEFAULTS
    assert isinstance(module.SETTINGS, Defaults)


@pytest.mark.parametrize("module, name", CASES)
def test_a_wrong_setting_is_an_error(module, name):
    """It lists the right ones, before the catalog is read."""
    function = getattr(module, name)
    needed = [
        p.name
        for p in inspect.signature(function).parameters.values()
        if p.default is p.empty and p.name != "catalog"
    ]
    model = importlib.import_module("seis.examples").DEFAULT_MODEL
    with pytest.raises(ValueError, match="no 'bogus'; there are") as error:
        function(
            Unreadable(),
            velocity_model=model,
            settings={"bogus": 1},
            **dict.fromkeys(needed),
        )
    assert all(name in str(error.value) for name in module.SETTINGS)


@pytest.mark.parametrize("package", PROGRAMS)
def test_the_guide_has_every_setting(package):
    """In its table of settings, with the default."""
    module = importlib.import_module(package)
    guides = Path(__file__).parents[2] / "docs" / "user_guide"
    text = (guides / f"{package.split('.')[-1]}.qmd").read_text(encoding="utf-8")
    for name, value in module.SETTINGS.items():
        shown = f"{value:g}" if isinstance(value, float) else value
        assert f"\n| `{name}` | {shown} |" in text, name
