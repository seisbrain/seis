"""
The rules of the simple API (AGENTS.md, "Program API conventions"), for the
programs that follow them: one function for a task, its options with their
real defaults in the signature, everything rarely used in ``settings`` under
the original program's names, the same option names everywhere.

To add a program: a line in `PROGRAMS` for each of its functions, and one in
`INPUTS` or `OPTIONS` for each parameter that isn't there yet. The tests stay
as they are. Keep one entry to a line and the lines in alphabetical order, so
that branches that add programs merge.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest
from shared import Unreadable

from seis.core._params import Defaults
from seis.examples import DEFAULT_MODEL as MODEL

#: Every public function: where in ``seis._seis`` its defaults are (None for one
#: that has no binding), and what a call needs besides the parameters without a
#: default.
PROGRAMS = {
    "seis.greens.basis_seismograms": (None, {}),
    "seis.greens.compute_for_pairs": (None, {}),
    "seis.greens.concat": (None, {}),
    "seis.greens.hspec96.compute": ("hspec96.DEFAULTS", {}),
    "seis.greens.qseis.compute": ("qseis.DEFAULTS", {}),
    "seis.greens.seismograms": (None, {}),
    "seis.greens.source": (None, {}),
    "seis.locate.growclust.relocate": ("growclust.DEFAULTS", {"velocity_model": MODEL}),
    "seis.simulate.specfem2d.body": (None, {}),
    "seis.simulate.specfem2d.cable": (None, {}),
    "seis.simulate.specfem2d.grid": (None, {}),
    "seis.simulate.specfem2d.mesh": (None, {}),
    "seis.simulate.specfem2d.requirements": (None, {}),
    "seis.simulate.specfem2d.section": (None, {}),
    "seis.simulate.specfem2d.simulate": (None, {}),
    "seis.simulate.specfem2d.source": (None, {}),
}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "depth": "depth of a point or of each of a line of them (m)",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "grids": "travel-time grids of the stations",
    "latitude": "of a point (degrees)",
    "location": "the point of a source, or something with one",
    "longitude": "of a point (degrees)",
    "mesh": "that of seis.simulate.specfem2d.mesh()",
    "receivers": "where the waves are recorded",
    "section": "that of seis.simulate.specfem2d.section()",
    "sources": "one or several, of any kind",
    "stations": "an inventory or a station table",
    "store": "Green's functions",
    "stores": "several of them",
    "time": "of the source, the origin time",
    "velocity_model": "a table or a file",
    "x": "distance along a section (m)",
}

#: The options, each with its meaning, the same in every program. Limits begin
#: with min_ or max_, numbers of something with n_.
OPTIONS = {
    "absorbing": "edges that let waves out",
    "azimuth": "direction of a section or to a receiver (degrees from north)",
    "bodies": "regions of another material",
    "component": "the one of the components that is recorded",
    "components": "those that are computed",
    "datum": "elevation of the model's top (m)",
    "delay": "time by which a source is late (s)",
    "density": "kg/m³",
    "distances": "horizontal ones between sources and receivers (m)",
    "duration": "how long the traces, a simulation or a source last (s)",
    "elements": "elementary sources that are computed",
    "elements_per_wavelength": "fewest elements to a shortest wavelength",
    "fill_cc": "correlation of the differential times that have none",
    "force": "that of a source (N), one or its history",
    "frequency": "dominant one of a source (Hz)",
    "gauge_length": "length over which strain is measured (m)",
    "interfaces": "tops of layers that are not flat",
    "lead": "how long before the first P wave the traces start (s)",
    "max_depth": "bottom of a section (m)",
    "max_frequency": "highest one that is accurate (Hz)",
    "max_rms": "largest RMS residual that is accepted (s)",
    "min_good_cc": "correlation from which a time is good; the others are used too",
    "min_obs": "fewest times that must link two events",
    "moment_tensor": "that of a source (N m)",
    "n_bootstrap": "number of bootstrap resamples",
    "qp": "quality factor of P waves",
    "qs": "quality factor of S waves",
    "quantity": "motion that the traces hold",
    "receiver_depth": "that of every receiver (m)",
    "receiver_depths": "those of the receivers (m)",
    "sampling_rate": "samples per second (Hz)",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
    "source_depths": "those of the sources (m)",
    "source_sampling_rate": "that of a source time function (Hz)",
    "source_time_function": "shape of a source in time",
    "spacing": "distance between channels (m)",
    "start": "time of the first sample of a source (s)",
    "surface": "the free surface where it is not flat",
    "vp": "P velocity (m/s)",
    "vs": "S velocity (m/s)",
    "waves": "P-SV or SH",
}

PACKAGES = sorted({name.rpartition(".")[0] for name in PROGRAMS})


def found(path: str):
    """What a dotted ``path`` names."""
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def rusts(defaults: str | None) -> Defaults:
    return Defaults(found(f"seis._seis.{defaults}") if defaults else {})


def settings_of(package: str) -> Defaults:
    """The ``SETTINGS`` of a package; none if no function takes any."""
    module = importlib.import_module(package)
    if not any("settings" in parameters(f) for f, _ in functions(package).values()):
        return Defaults({})
    return module.SETTINGS


def parameters(function) -> dict:
    return dict(inspect.signature(function).parameters)


def options(function) -> dict:
    """The options of a function and their defaults."""
    given = {k: p for k, p in parameters(function).items() if k not in INPUTS}
    assert all(p.kind is p.KEYWORD_ONLY for p in given.values())
    return {k: p.default for k, p in given.items()}


def functions(package: str) -> dict:
    """The rows of a package: its functions and their defaults in Rust."""
    return {
        name.rpartition(".")[2]: (found(name), rusts(defaults))
        for name, (defaults, _) in PROGRAMS.items()
        if name.rpartition(".")[0] == package
    }


@pytest.mark.parametrize("path", PROGRAMS)
def test_one_function_for_a_task(path):
    package, _, name = path.rpartition(".")
    public = importlib.import_module(package).__all__
    assert name in public
    assert not {f"{name}_tables", f"{name}_arrays"} & set(public)


@pytest.mark.parametrize("package", PACKAGES)
def test_legacy_functions_have_the_same_signatures(package):
    module = importlib.import_module(package)
    legacy = getattr(module, "legacy", None)
    for name in getattr(legacy, "__all__", ()):
        new, old = (parameters(getattr(m, name)) for m in (module, legacy))
        assert [(p.name, p.kind, p.default) for p in old.values()] == [
            (p.name, p.kind, p.default) for p in new.values()
        ]


def test_option_names():
    """No program calls an option by a name of its own, and the list has none
    that no program uses."""
    used = {name for path in PROGRAMS for name in options(found(path))}
    assert used == set(OPTIONS)
    assert not [name for name in used if name.startswith("legacy")]


@pytest.mark.parametrize("package", PACKAGES)
def test_defaults_are_rusts(package):
    """Every parameter of the binding is an option of the function or one of
    ``SETTINGS``, with its default. An option that the binding doesn't know
    is the wrapper's own, and so are the settings of a package without a
    binding's defaults."""
    settings = settings_of(package)
    assert isinstance(settings, Defaults)
    known = set()
    for function, rust in functions(package).values():
        given = options(function)
        assert not given.keys() & settings.keys()
        assert {k: (given | settings).get(k, "none") for k in rust} == rust
        known |= rust.keys()
    assert not known or settings.keys() <= known


@pytest.mark.parametrize(
    "path", [path for path in PROGRAMS if "settings" in parameters(found(path))]
)
def test_a_wrong_setting_is_an_error(path):
    """It lists the right ones, before the catalog is read."""
    function = found(path)
    defaults, needs = PROGRAMS[path]
    settings = rusts(defaults).keys() - options(function).keys()
    required = [k for k, p in parameters(function).items() if p.default is p.empty]
    call = dict.fromkeys(required, Unreadable()) | needs
    with pytest.raises(ValueError, match="no 'bogus'; there are") as error:
        function(**call, settings={"bogus": 1})
    assert all(name in str(error.value) for name in settings)


@pytest.mark.parametrize("package", PACKAGES)
def test_the_guide_has_every_setting(package):
    """In its table of settings, with the default."""
    guides = Path(__file__).parents[2] / "docs" / "user_guide"
    text = (guides / f"{package.split('.')[-1]}.qmd").read_text(encoding="utf-8")
    for name, value in settings_of(package).items():
        shown = f"{value:g}" if isinstance(value, float) else value
        assert f"\n| `{name}` | {shown} |" in text, name
