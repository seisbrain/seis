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
#: that has no binding, ``:mwcs`` for one entry of them), and what a call needs
#: besides the parameters without a default.
PROGRAMS = {
    "seis.detect.associate": (None, {}),
    "seis.detect.make_detectors": (None, {}),
    "seis.detect.scan": (None, {}),
    "seis.dvv.dtw": ("dvv.DEFAULTS:dtw", {}),
    "seis.dvv.mwcs": ("dvv.DEFAULTS:mwcs", {}),
    "seis.dvv.stretching": ("dvv.DEFAULTS:stretching", {}),
    "seis.dvv.wcc": ("dvv.DEFAULTS:wcc", {}),
    "seis.locate.growclust.relocate": ("growclust.DEFAULTS", {"velocity_model": MODEL}),
    "seis.locate.hypodd.ph2dt_differential_times": ("hypodd.PH2DT_DEFAULTS", {}),
    "seis.locate.hypodd.relocate": ("hypodd.DEFAULTS", {"velocity_model": MODEL}),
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
    "seis.surface.dispersion": ("surface.DEFAULTS", {}),
    "seis.surface.dispersion_energy": (None, {}),
    "seis.surface.invert_dispersion": (None, {}),
    "seis.surface.measure_dispersion": (None, {}),
    "seis.surface.pick_dispersion": (None, {}),
    "seis.surface.sensitivity": ("surface.DEFAULTS", {}),
    "seis.taup.pierce_points": (None, {}),
    "seis.taup.ray_paths": (None, {}),
    "seis.taup.travel_time_grids": (None, {}),
    "seis.taup.travel_time_table": (None, {}),
    "seis.taup.travel_times": (None, {}),
    "seis.waveform.cluster": ("xcorr.CLUSTER_DEFAULTS", {}),
    "seis.waveform.correlation_differential_times": ("xcorr.DEFAULTS", {}),
    "seis.waveform.reject_windows": (None, {}),
    "seis.waveform.stack": (None, {}),
    "seis.waveform.trim_to": (None, {}),
}

#: The guides that do not have the name of their package.
GUIDES = {
    "seis.waveform": "xcorr",
}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "correlations": "patches of Patch.correlate()",
    "current": "the waveforms compared with the reference",
    "curves": "a table of dispersion curves",
    "detections": "the table of seis.detect.scan()",
    "detectors": "those of seis.detect.make_detectors()",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "distance": "from the source to each channel, in place of stations (m)",
    "grids": "travel-time grids of the stations",
    "image": "patches of heights by velocity and frequency",
    "model": "a deep-learning picker: a name, or a SeisBench object",
    "noise": "records without the events of the catalog",
    "periods": "of the waves (s)",
    "picks": "a table of picks, in part or in full",
    "reference": "one waveform",
    "references": "the events with their picks, or the result of a clustering",
    "stations": "an inventory or a station table",
    "velocities": "of the waves (m/s): a list, or a pair to search between",
    "velocity_model": "a table or a file",
    "waveforms": "anything seis.spool() reads",
    "windows": "patches of equal length",
}

#: The options, each with its meaning, the same in every program. Limits begin
#: with min_ or max_, numbers of something with n_.
OPTIONS = {
    "amplitude_window": "length of the signal whose amplitude is taken (s)",
    "components": "the phases to measure, and the last letters of their channels",
    "datum": "elevation of the model's surface (m above sea level)",
    "detection_threshold": "probability from which an earthquake is found",
    "energy": "share of the energy of its events that a detector captures",
    "extra_depths": "more depths to give pierce points at (m below sea level)",
    "false_alarm_rate": "false detections that are expected in a day",
    "fill_cc": "correlation of the differential times that have none",
    "fill_value": "what stands for samples that are missing",
    "filter_window": "longest period of the filters (s)",
    "freqmax": "upper end of the frequency band (Hz)",
    "freqmin": "lower end of the frequency band (Hz)",
    "grid_spacing": "spacing of the nodes of a travel-time table or grid (m)",
    "guide": "points (period, velocity) that the curve passes",
    "lag_window": "the lags that are compared, from and to (s)",
    "linkage": "how the similarity of two clusters follows from that of their members",
    "long_window": "length of the running averages (s)",
    "lta": "length of the long-term average (s)",
    "max_depth": "largest depth (m)",
    "max_distance": "largest distance (m)",
    "max_down": "how long a trigger may fall below its level (s)",
    "max_dvv": "largest relative change of velocity that is searched",
    "max_lag": "longest delay between two waveforms that is looked for (s)",
    "max_length": "longest trigger (s)",
    "max_neighbors": "number of neighbors to which an event is linked",
    "max_obs": "most times of a pair of events",
    "max_over_std": "largest sample of a window in standard deviations of its channel",
    "max_rms": "largest RMS residual that is accepted (s)",
    "max_separation": "largest distance between the hypocentres of two events (m)",
    "max_station_distance": "largest distance of a station that is used (m)",
    "max_time_difference": "how far the origin times of one event may differ (s)",
    "method": "the algorithm",
    "min_cc": "correlation from which two waveforms are alike",
    "min_good_cc": "correlation from which a time is good; the others are used too",
    "min_height": "least height of a peak",
    "min_obs": "fewest times that must link two events",
    "min_probability": "probability from which a polarity is decided",
    "min_separation": "least time between two detections (s)",
    "min_snr": "least signal-to-noise ratio",
    "min_stations": "fewest stations that must have detected an event",
    "min_up": "how long a trigger must last (s)",
    "n_bootstrap": "number of bootstrap resamples",
    "n_modes": "number of modes, from the fundamental one up",
    "noise_length": "length of the noise that is measured (s)",
    "off": "level below which a trigger ends",
    "on": "level at which a trigger begins",
    "overwrite": "whether values that are there are replaced",
    "p_lta": "length of the long-term average for P (s)",
    "p_order": "order of the autoregressive model for P",
    "p_sta": "length of the short-term average for P (s)",
    "p_threshold": "probability from which a P pick is made",
    "p_window": "length of the window of the variance for P (s)",
    "period_ratio": "ratio of the periods of neighbouring filters",
    "phase": "the picks that a window is cut at, P or S",
    "phases": "the phases that are computed, or that a picker gives to each component",
    "pick_offset": "how far after a pick its onset is expected, in standard deviations",
    "pick_threshold": "level that the average of a trigger must reach",
    "pick_uncertainty": "standard deviation of the pick times (s)",
    "post": "end of the window (s after the pick)",
    "pre": "start of the window (s before the pick)",
    "projection": "map projection of the frame",
    "quiet": "level of the noise, which is subtracted",
    "ratio": "factor of the long-term average",
    "receiver_depth": "depth of the receiver (m)",
    "s_lta": "length of the long-term average for S (s)",
    "s_order": "order of the autoregressive model for S",
    "s_sta": "length of the short-term average for S (s)",
    "s_threshold": "probability from which an S pick is made",
    "s_window": "length of the window of the variance for S (s)",
    "schedule": "the sets of iterations, a row for each",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
    "side": "the lags of a correlation that are used: causal, acausal or both",
    "smoothing_length": "depths over which a change of the model is alike (m)",
    "solver": "how the equations are solved",
    "sta": "length of the short-term average (s)",
    "start_from": "the locations from which a relocation starts",
    "trigger_threshold": "level that starts a trigger",
    "up_window": "length of the average of a trigger (s)",
    "update_threshold": "level below which samples count as noise",
    "vp_rule": "how vp follows vs",
    "vs_uncertainty": "of the start model (m/s)",
    "wave": "rayleigh or love",
    "wavelengths": "the least and the largest that are picked (m)",
    "weights": "the weights of a network, by name",
    "window_length": "length of a window (s)",
    "window_step": "from one window to the next (s)",
    "zero_lag": "time from the first sample to zero lag (s)",
}

PACKAGES = sorted({name.rpartition(".")[0] for name in PROGRAMS})


def found(path: str):
    """What a dotted ``path`` names."""
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def rusts(defaults: str | None) -> Defaults:
    if not defaults:
        return Defaults({})
    path, _, entry = defaults.partition(":")
    values = found(f"seis._seis.{path}")
    return Defaults(values[entry] if entry else values)


def settings_of(package: str) -> Defaults:
    """The ``SETTINGS`` of a package; none if no function takes any, and for the
    pickers, whose settings have the defaults of the weights."""
    module = importlib.import_module(package)
    if package == "seis.pick" or not any(
        "settings" in parameters(f) for f, _ in functions(package).values()
    ):
        return Defaults({})
    return module.SETTINGS


def parameters(function) -> dict:
    return dict(inspect.signature(function).parameters)


def options(function) -> dict:
    """The options of a function and their defaults, None for one that must be
    given, as in Rust."""
    given = {k: p for k, p in parameters(function).items() if k not in INPUTS}
    assert all(p.kind is p.KEYWORD_ONLY for p in given.values())
    return {k: None if p.default is p.empty else p.default for k, p in given.items()}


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
    is the wrapper's own, and so are the settings of functions without one."""
    settings = settings_of(package)
    assert isinstance(settings, Defaults)
    known = set()
    for function, rust in functions(package).values():
        given = options(function)
        assert not given.keys() & settings.keys()
        assert {k: (given | settings).get(k, "none") for k in rust} == rust
        known |= rust.keys()
    bound = all(rust for _, rust in functions(package).values())
    assert settings.keys() <= known or not bound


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
    guide = GUIDES.get(package, package.split(".")[-1])
    text = (guides / f"{guide}.qmd").read_text(encoding="utf-8")
    for name, value in settings_of(package).items():
        shown = f"{value:g}" if isinstance(value, float) else value
        assert f"\n| `{name}` | {shown} |" in text, name
