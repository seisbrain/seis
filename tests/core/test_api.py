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
    "seis.catalog.b_positive": ("catalog.B_POSITIVE_DEFAULTS", {}),
    "seis.catalog.b_value": ("catalog.B_VALUE_DEFAULTS", {}),
    "seis.catalog.compare_planes": (None, {}),
    "seis.catalog.completeness_magnitude": (
        "catalog.COMPLETENESS_MAGNITUDE_DEFAULTS",
        {},
    ),
    "seis.catalog.decluster": ("catalog.DECLUSTER_DEFAULTS", {}),
    "seis.catalog.event_planes": (
        "catalog.EVENT_PLANES_DEFAULTS",
        {"max_separation": 1.0},
    ),
    "seis.catalog.fault_planes": ("catalog.FAULT_PLANES_DEFAULTS", {}),
    "seis.catalog.fit_etas": ("catalog.FIT_ETAS_DEFAULTS", {}),
    "seis.catalog.simulate_etas": ("catalog.SIMULATE_ETAS_DEFAULTS", {}),
    "seis.locate.growclust.relocate": ("growclust.DEFAULTS", {"velocity_model": MODEL}),
    "seis.source.clipped_traces": (None, {}),
    "seis.source.fit_spectra": ("source.FIT_SPECTRA_DEFAULTS", {}),
    "seis.source.horizontal_peaks": (None, {}),
    "seis.source.local_magnitudes": ("source.LOCAL_MAGNITUDES_DEFAULTS", {}),
    "seis.source.peak_ground_motion": (None, {}),
    "seis.source.source_parameters": ("source.SOURCE_PARAMETERS_DEFAULTS", {}),
    "seis.source.spectra": ("source.SPECTRA_DEFAULTS", {}),
    "seis.source.spectral_magnitudes": ("source.SOURCE_PARAMETERS_DEFAULTS", {}),
    "seis.source.wood_anderson": ("source.WOOD_ANDERSON_DEFAULTS", {}),
}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "completeness_magnitude": "magnitude from which a catalog has every event",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "end": "the last time",
    "fits": "the table of seis.source.fit_spectra()",
    "grids": "travel-time grids of the stations",
    "parameters": "those of the ETAS model",
    "planes": "the table of seis.catalog.event_planes()",
    "region": "the corners of a polygon (latitude, longitude; degrees)",
    "spectra": "the patch of seis.source.spectra()",
    "start": "the first time",
    "stations": "an inventory or a station table",
    "stress": "the first result of seis.source.satsi.stress_field()",
    "velocity_model": "a table or a file",
    "waveforms": "patches, a spool, ObsPy's streams or files",
}

#: The options, each with its meaning, the same in every program. Limits begin
#: with min_ or max_, numbers of something with n_.
OPTIONS = {
    "clip_samples": "samples at full scale that make a record clipped",
    "density": "density of the rock (kg/m³)",
    "depth_uncertainty": "standard deviation of the depths (m)",
    "distance_correction": "the attenuation of the local magnitude",
    "fc": "lowest and highest corner frequency (Hz)",
    "fill_cc": "correlation of the differential times that have none",
    "free_surface": "amplification by the free surface",
    "freqmax": "upper end of the frequency band (Hz)",
    "freqmin": "lower end of the frequency band (Hz)",
    "full_scale": "level from which a record is at full scale (counts)",
    "gamma": "sharpness of the corner of a spectrum",
    "horizontal_uncertainty": "standard deviation of the epicentres (m)",
    "magnitude_bin": "width of the bins of the magnitudes",
    "max_magnitude": "largest magnitude that is possible",
    "max_neighbors": "most neighbours of an event that are looked at",
    "max_rms": "largest RMS residual that is accepted (s)",
    "max_separation": "largest distance between the hypocentres of two events (m)",
    "max_time_separation": "largest time between two events (s)",
    "method": "the algorithm",
    "min_difference": "least difference of two magnitudes that is used",
    "min_events": "fewest events of a plane",
    "min_good_cc": "correlation from which a time is good; the others are used too",
    "min_obs": "fewest times that must link two events",
    "min_snr": "least signal-to-noise ratio",
    "n": "fall-off of a spectrum above its corner",
    "n_bootstrap": "number of bootstrap resamples",
    "n_iqr": "interquartile ranges from the quartiles to the outliers",
    "n_trials": "number of random trials",
    "phase": "P or S",
    "pre": "length before a pick (s)",
    "quantity": "displacement, velocity or acceleration",
    "radiation": "average radiation pattern of a phase",
    "radius_constant": "k of the source radius k β / fc",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
    "spreading_exponent": "power of the distance in the geometric spreading",
    "t_star": "lowest and highest attenuation time t* (s)",
    "window_length": "length of a window (s)",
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
    is the wrapper's own."""
    settings = settings_of(package)
    assert isinstance(settings, Defaults)
    known = set()
    for function, rust in functions(package).values():
        given = options(function)
        assert not given.keys() & settings.keys()
        assert {k: (given | settings).get(k, "none") for k in rust} == rust
        known |= rust.keys()
    assert settings.keys() <= known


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
