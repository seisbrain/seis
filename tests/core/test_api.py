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
    "seis.locate.growclust.relocate": ("growclust.DEFAULTS", {"velocity_model": MODEL}),
    "seis.pick.ar_aic": ("pick.AR_AIC_DEFAULTS", {}),
    "seis.pick.baer": ("pick.BAER_DEFAULTS", {}),
    "seis.pick.characteristic": (None, {}),
    "seis.pick.filterpicker": ("pick.FILTERPICKER_DEFAULTS", {}),
    "seis.pick.model_characteristic": (None, {}),
    "seis.pick.model_detection": (None, {}),
    "seis.pick.model_pick": (None, {}),
    "seis.pick.polarity": (None, {}),
    "seis.pick.refine": ("pick.REFINE_DEFAULTS", {}),
    "seis.pick.trigger": ("pick.TRIGGER_DEFAULTS", {}),
}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "grids": "travel-time grids of the stations",
    "model": "a deep-learning picker: a name, or a SeisBench object",
    "picks": "a table of picks, in part or in full",
    "stations": "an inventory or a station table",
    "velocity_model": "a table or a file",
    "waveforms": "patches, a spool, ObsPy's streams or files",
}

#: The options, each with its meaning, the same in every program. Limits begin
#: with min_ or max_, numbers of something with n_.
OPTIONS = {
    "amplitude_window": "length of the signal whose amplitude is taken (s)",
    "batch_size": "windows that a network takes at once",
    "blinding": "what is not used at the start and end of a window (s)",
    "detection_threshold": "probability from which an earthquake is found",
    "fill_cc": "correlation of the differential times that have none",
    "filter_window": "longest period of the filters (s)",
    "flexible_horizontal_components": "whether 1 and 2 are read as N and E",
    "freqmax": "upper corner of the band-pass (Hz)",
    "freqmin": "lower corner of the band-pass (Hz)",
    "long_window": "length of the running averages (s)",
    "lta": "length of the long-term average (s)",
    "max_down": "how long a trigger may fall below its level (s)",
    "max_length": "longest trigger (s)",
    "max_rms": "largest RMS residual that is accepted (s)",
    "method": "the algorithm",
    "min_good_cc": "correlation from which a time is good; the others are used too",
    "min_obs": "fewest times that must link two events",
    "min_probability": "probability from which a polarity is decided",
    "min_up": "how long a trigger must last (s)",
    "n_bootstrap": "number of bootstrap resamples",
    "noise_length": "length of the noise that is measured (s)",
    "off": "level below which a trigger ends",
    "on": "level at which a trigger begins",
    "overlap": "overlap of windows that follow each other (s)",
    "overwrite": "whether values that are there are replaced",
    "p_lta": "length of the long-term average for P (s)",
    "p_order": "order of the autoregressive model for P",
    "p_sta": "length of the short-term average for P (s)",
    "p_threshold": "probability from which a P pick is made",
    "p_window": "length of the window of the variance for P (s)",
    "period_ratio": "ratio of the periods of neighbouring filters",
    "phases": "phase of the picks of each component",
    "pick_offset": "how far after a pick its onset is expected, in standard deviations",
    "pick_threshold": "level that the average of a trigger must reach",
    "pick_uncertainty": "standard deviation of the pick times (s)",
    "post": "length after a pick (s)",
    "pre": "length before a pick (s)",
    "quiet": "level of the noise, which is subtracted",
    "ratio": "factor of the long-term average",
    "s_lta": "length of the long-term average for S (s)",
    "s_order": "order of the autoregressive model for S",
    "s_sta": "length of the short-term average for S (s)",
    "s_threshold": "probability from which an S pick is made",
    "s_window": "length of the window of the variance for S (s)",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
    "sta": "length of the short-term average (s)",
    "stacking": "how windows that overlap are joined",
    "strict": "whether every component must have data",
    "trigger_threshold": "level that starts a trigger",
    "up_window": "length of the average of a trigger (s)",
    "update_threshold": "level below which samples count as noise",
    "weights": "the weights of a network, by name",
    "window_length": "length of a window (s)",
    "zerophase_resample": "whether the filter of a resampling has no delay",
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
