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

import ast
import importlib
import inspect
import re
import textwrap
from pathlib import Path

import numpy as np
import pytest
from shared import Unreadable, documented_objects

from seis.core._params import Defaults, check_settings, compiled_names
from seis.examples import DEFAULT_MODEL as MODEL

#: Every public function: where in ``seis._seis`` its defaults are (None for one
#: that has no binding, ``:mwcs`` for one entry of them), and what a call needs
#: besides the parameters without a default.
PROGRAMS = {
    "seis.associate.octo.associate": ("octo.DEFAULTS", {"velocity_model": MODEL}),
    "seis.associate.real.associate": (
        "real.DEFAULTS",
        {"velocity_model": MODEL, "search_radius": 4e4},
    ),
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
    "seis.detect.associate": (None, {}),
    "seis.detect.make_detectors": (None, {}),
    "seis.detect.scan": (None, {}),
    "seis.detect.set_thresholds": (None, {}),
    "seis.dvv.dtw": ("dvv.DEFAULTS:dtw", {}),
    "seis.dvv.mwcs": ("dvv.DEFAULTS:mwcs", {}),
    "seis.dvv.stretching": ("dvv.DEFAULTS:stretching", {}),
    "seis.dvv.wcc": ("dvv.DEFAULTS:wcc", {}),
    "seis.greens.basis_seismograms": (None, {}),
    "seis.greens.compute_for_pairs": (None, {}),
    "seis.greens.concat": (None, {}),
    "seis.greens.hspec96.compute": ("hspec96.DEFAULTS", {}),
    "seis.greens.qseis.compute": ("qseis.DEFAULTS", {}),
    "seis.greens.seismograms": (None, {}),
    "seis.greens.source": (None, {}),
    "seis.locate.growclust.relocate": ("growclust.DEFAULTS", {"velocity_model": MODEL}),
    "seis.locate.hypodd.ph2dt_differential_times": ("hypodd.PH2DT_DEFAULTS", {}),
    "seis.locate.hypodd.relocate": ("hypodd.DEFAULTS", {"velocity_model": MODEL}),
    "seis.locate.hypoinverse.locate": (
        "hypoinverse.DEFAULTS",
        {"velocity_model": MODEL},
    ),
    "seis.locate.invert_velocity_model": (
        "velocity.DEFAULTS",
        {"velocity_model": MODEL},
    ),
    "seis.locate.nonlinloc.locate": ("nonlinloc.DEFAULTS", {"velocity_model": MODEL}),
    "seis.locate.nonlinloc.location_samples": (
        "nonlinloc.DEFAULTS",
        {"velocity_model": MODEL},
    ),
    "seis.locate.nonlinloc.travel_time_grids": ("nonlinloc.GRID_DEFAULTS", {}),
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
    "seis.simulate.specfem2d.body": (None, {}),
    "seis.simulate.specfem2d.cable": (None, {}),
    "seis.simulate.specfem2d.grid": (None, {}),
    "seis.simulate.specfem2d.mesh": (None, {}),
    "seis.simulate.specfem2d.requirements": (None, {}),
    "seis.simulate.specfem2d.section": (None, {}),
    "seis.simulate.specfem2d.simulate": (None, {}),
    "seis.simulate.specfem2d.source": (None, {}),
    "seis.source.clipped_traces": (None, {}),
    "seis.source.fit_spectra": ("source.FIT_SPECTRA_DEFAULTS", {}),
    "seis.source.hash.focal_mechanisms": ("hash.DEFAULTS", {}),
    "seis.source.horizontal_peaks": (None, {}),
    "seis.source.isola.moment_tensors": ("isola.DEFAULTS", {"velocity_model": MODEL}),
    "seis.source.local_magnitudes": ("source.LOCAL_MAGNITUDES_DEFAULTS", {}),
    "seis.source.peak_ground_motion": (None, {}),
    "seis.source.satsi.stress_field": ("satsi.DEFAULTS", {}),
    "seis.source.satsi.stress_tensor": ("satsi.DEFAULTS", {}),
    "seis.source.source_parameters": ("source.SOURCE_PARAMETERS_DEFAULTS", {}),
    "seis.source.spectra": ("source.SPECTRA_DEFAULTS", {}),
    "seis.source.spectral_magnitudes": ("source.SOURCE_PARAMETERS_DEFAULTS", {}),
    "seis.source.wood_anderson": ("source.WOOD_ANDERSON_DEFAULTS", {}),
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
    "seis.viz.dispersion": (None, {}),
    "seis.viz.magnitude_frequency": (None, {}),
    "seis.viz.map_events": (None, {}),
    "seis.viz.records": (None, {}),
    "seis.viz.response": (None, {}),
    "seis.viz.section": (None, {}),
    "seis.viz.source_depth": (None, {}),
    "seis.viz.spectra": (None, {}),
    "seis.viz.stereonet": (None, {}),
    "seis.waveform.cluster": ("xcorr.CLUSTER_DEFAULTS", {}),
    "seis.waveform.correlation_differential_times": ("xcorr.DEFAULTS", {}),
    "seis.waveform.reject_windows": (None, {}),
    "seis.waveform.stack": (None, {}),
    "seis.waveform.trim_to": (None, {}),
}

#: What a function reads.
INPUTS = {
    "catalog": "the events, of any kind",
    "completeness_magnitude": "magnitude from which a catalog has every event",
    "correlations": "patches of Patch.correlate()",
    "current": "the waveforms compared with the reference",
    "curves": "a table of dispersion curves",
    "delays": "the station delays, as (station, phase, delay) or as a table",
    "depth": "depth of a point or of each of a line of them (m)",
    "detections": "the table of seis.detect.scan()",
    "detectors": "those of seis.detect.make_detectors()",
    "differential_times": "the table of seis.locate.check_differential_times()",
    "distance": "from the source to each channel, in place of stations (m)",
    "end": "the end of a section (latitude, longitude; degrees)",
    "fit": "the result of seis.catalog.b_value()",
    "fits": "the table of seis.source.fit_spectra()",
    "grids": "travel-time grids of the stations",
    "groups": "a label for each event",
    "image": "patches of heights by velocity and frequency",
    "latitude": "of a point (degrees)",
    "longitude": "of a point (degrees)",
    "mesh": "that of seis.simulate.specfem2d.mesh()",
    "model": "a deep-learning picker: a name, or a SeisBench object",
    "neighbors": "pairs of the groups that are neighbours",
    "noise": "records without the events of the catalog",
    "parameters": "those of the ETAS model",
    "periods": "of the waves (s)",
    "picks": "a table of picks",
    "planes": "the table of seis.catalog.event_planes()",
    "receivers": "where the waves are recorded",
    "reference": "one waveform",
    "references": "the events with their picks, or the result of a clustering",
    "region": "the corners of a polygon (latitude, longitude; degrees)",
    "response": "that of a channel, of an inventory",
    "result": "what a function computed, to draw",
    "s_velocity_model": "the S velocities, where velocity_model has the P alone",
    "section": "that of seis.simulate.specfem2d.section()",
    "source_location": "the point of a source, or something with one",
    "sources": "one or several, of any kind",
    "sp_ratios": "a table of S/P amplitude ratios",
    "spectra": "the patch of seis.source.spectra()",
    "start": "of the samples of a source, or of a section (degrees)",
    "station_settings": "a table of the stations to use, their weights and bands",
    "stations": "a station file, an inventory or a station table",
    "store": "Green's functions",
    "stores": "several of them",
    "stress": "the stress of seis.source.satsi.stress_tensor()",
    "time": "of the source, the origin time",
    "time_max": "the last time",
    "time_min": "the first time",
    "trials": "the table of seis.source.isola.moment_tensors()",
    "velocities": "a list of those of the waves (m/s)",
    "velocity_model": "a table or a file",
    "waveforms": "anything seis.spool() reads",
    "windows": "patches of equal length",
    "x": "distance along a section (m)",
}

#: The options, each with its meaning, the same in every program. The two ends of
#: a range end with _min and _max; limits on a number or a size begin with min_ or
#: max_, numbers of something with n_.
OPTIONS = {
    "absorbing": "edges that let waves out",
    "against": "what the horizontal axis has",
    "amplitude_window": "length of the signal whose amplitude is taken (s)",
    "angles": "whether take-off angles are computed too",
    "ax": "the axes of matplotlib to draw on",
    "azimuth": "direction of a section or to a receiver (degrees from north)",
    "bad_fraction": "share of the data that may be wrong",
    "bodies": "regions of another material",
    "center": "where the axes of a map begin (latitude, longitude; degrees)",
    "choose_planes": "whether the stress chooses between the nodal planes",
    "clip_samples": "samples at full scale that make a record clipped",
    "color_by": "the column that colours the events",
    "component": "the one of the components that is recorded",
    "components": "those that are computed or measured",
    "confidence_level": "share of the samples that an uncertainty holds (%)",
    "covariance": "how the noise of the data is described",
    "damping": "how much the differences between neighbours count",
    "datum": "elevation of the model's surface (m above sea level)",
    "delay": "time by which a source is late (s)",
    "delay_uncertainty": "how large the station delays may be (s)",
    "density": "density of the rock (kg/m³)",
    "depth_breaks": "depths that divide the events into layers (m)",
    "depth_max": "largest depth that is searched or computed (m)",
    "depth_min": "least depth that is searched or computed (m below sea level)",
    "depth_spacing": "vertical spacing of what is searched (m)",
    "depth_uncertainty": "standard deviation of the depths (m)",
    "detection_threshold": "probability from which an earthquake is found",
    "detrigger_threshold": "level below which a trigger ends",
    "directory": "where files are written",
    "distance_correction": "the attenuation of the local magnitude",
    "distance_max": "largest distance (m)",
    "distances": "horizontal ones between sources and receivers (m)",
    "duration": "how long the traces, a simulation or a source last (s)",
    "elements": "elementary sources that are computed",
    "elements_per_wavelength": "fewest elements to a shortest wavelength",
    "energy": "share of the energy of its events that a detector captures",
    "event_id": "one event of a catalog",
    "extra_depths": "more depths to give pierce points at (m below sea level)",
    "false_alarm_rate": "false detections that are expected in a day",
    "fault_plane_probability": "of the preferred nodal plane",
    "fc_max": "highest corner frequency (Hz)",
    "fc_min": "lowest corner frequency (Hz)",
    "fill_cc": "correlation of the differential times that have none",
    "fill_value": "what stands for samples that are missing",
    "filter_window": "longest period of the filters (s)",
    "fix_depth": "hold the depths where they start",
    "force": "that of a source (N), one or its history",
    "free_surface": "amplification by the free surface",
    "frequency": "dominant one of a source (Hz)",
    "frequency_max": "upper end of the band, or the highest one that is accurate (Hz)",
    "frequency_min": "lower end of the band (Hz)",
    "full_scale": "level from which a record is at full scale (counts)",
    "full_weight_distance": "stations count fully up to this distance (m)",
    "gauge_length": "length over which strain is measured (m)",
    "grid_spacing": "spacing of the nodes of a travel-time table or grid (m)",
    "guide": "points (period, velocity) that the curve passes",
    "horizontal_spacing": "horizontal spacing of the nodes or the cells (m)",
    "horizontal_uncertainty": "standard deviation of the epicentres (m)",
    "interfaces": "tops of layers that are not flat",
    "label": "the name in the legend",
    "labels": "the grid labels of some of the stations",
    "lag_max": "largest lag that is compared (s)",
    "lag_min": "least lag that is compared (s)",
    "lead": "how long before the first P wave the traces start (s)",
    "linkage": "how the similarity of two clusters follows from that of their members",
    "long_window": "length of the running averages (s)",
    "low_velocity_layers": "whether a layer may be slower than the one above",
    "lta": "length of the long-term average (s)",
    "magnitude_bin": "width of the bins of the magnitudes",
    "magnitude_max": "largest magnitude that is possible",
    "margin": "how far outside the outermost stations is searched (m)",
    "max_azimuthal_gap": "largest angle between the azimuths of the stations (deg)",
    "max_down": "how long a trigger may fall below its level (s)",
    "max_dvv": "largest relative change of velocity that is searched",
    "max_lag": "longest delay between two waveforms that is looked for (s)",
    "max_length": "longest trigger (s)",
    "max_neighbors": "most neighbours of an event that are looked at",
    "max_obs": "most times of a pair of events",
    "max_over_std": "largest sample of a window in standard deviations of its channel",
    "max_residual": "how far a pick may be from its predicted time (s)",
    "max_rms": "largest RMS residual that is accepted (s)",
    "max_separation": "largest distance between the hypocentres of two events (m)",
    "max_station_distance": "farthest station that is used (m)",
    "max_takeoff_gap": "largest angle between the takeoff angles of the rays (deg)",
    "max_time_difference": "how far the origin times of one event may differ (s)",
    "max_time_separation": "largest time between two events (s)",
    "method": "the algorithm",
    "min_cc": "correlation from which two waveforms are alike",
    "min_difference": "least difference of two magnitudes that is used",
    "min_events": "fewest events of a plane",
    "min_good_cc": "correlation from which a time is good; the others are used too",
    "min_height": "least height of a peak",
    "min_obs": "fewest times that must link two events",
    "min_p_picks": "fewest P picks of an event",
    "min_picks": "fewest picks of an event",
    "min_probability": "probability from which a polarity is decided",
    "min_s_picks": "fewest S picks of an event",
    "min_separation": "least time between two detections (s)",
    "min_snr": "least signal-to-noise ratio",
    "min_stations": "fewest stations that must have detected an event",
    "min_up": "how long a trigger must last (s)",
    "mode": "what the moment tensor can be",
    "model_uncertainty": "error of the travel times (s): a share of them, in limits",
    "moment_tensor": "that of a source (N m)",
    "n_bootstrap": "number of bootstrap resamples",
    "n_iqr": "interquartile ranges from the quartiles to the outliers",
    "n_modes": "number of modes, from the fundamental one up",
    "n_trials": "number of random trials",
    "noise_length": "length of the noise that is measured (s)",
    "output": "displacement, velocity or acceleration of the ground",
    "overwrite": "whether values that are there are replaced",
    "p_lta": "length of the long-term average for P (s)",
    "p_order": "order of the autoregressive model for P",
    "p_sta": "length of the short-term average for P (s)",
    "p_threshold": "probability from which a P pick is made",
    "p_window": "length of the window of the variance for P (s)",
    "period_ratio": "ratio of the periods of neighbouring filters",
    "phase": "P or S",
    "phases": "the phases that are computed, or that a picker gives to each component",
    "pick_offset": "how far after a pick its onset is expected, in standard deviations",
    "pick_threshold": "level that the average of a trigger must reach",
    "pick_uncertainty": "standard deviation of the pick times (s)",
    "polarities": "draw the first motions",
    "post": "end of the window (s after the pick)",
    "pre": "start of the window (s before the pick)",
    "projection": "map projection of the frame",
    "qp": "quality factor of P waves",
    "qs": "quality factor of S waves",
    "quantity": "displacement, velocity or acceleration",
    "radiation": "average radiation pattern of a phase",
    "radius_constant": "k of the source radius k β / fc",
    "reading_error": "error of the pick times, for the uncertainties (s)",
    "receiver_depth": "depth of the receiver (m)",
    "receiver_depths": "those of the receivers (m)",
    "reference_time": "the time that is zero",
    "s_lta": "length of the long-term average for S (s)",
    "s_order": "order of the autoregressive model for S",
    "s_sta": "length of the short-term average for S (s)",
    "s_threshold": "probability from which an S pick is made",
    "s_window": "length of the window of the variance for S (s)",
    "sampling_rate": "samples per second (Hz)",
    "schedule": "the sets of iterations, a row for each",
    "search_radius": "half the width of the square that is searched (m)",
    "seed": "seed of the random numbers",
    "settings": "the original program's other parameters, by its own names",
    "show": "whether a picture goes to the screen",
    "side": "the lags of a correlation that are used: causal, acausal or both",
    "smoothing_length": "depths over which a change of the model is alike (m)",
    "solver": "how the equations are solved",
    "source_depths": "those of the sources (m)",
    "source_sampling_rate": "that of a source time function (Hz)",
    "source_time_function": "shape of a source in time",
    "spacing": "distance between channels (m)",
    "sta": "length of the short-term average (s)",
    "start_from": "the places that a location or relocation starts from",
    "surface": "the free surface where it is not flat",
    "synthetics": "seismograms to draw over the records",
    "t_star_max": "highest attenuation time t* (s)",
    "t_star_min": "lowest attenuation time t* (s)",
    "time_breaks": "times that divide the events",
    "time_shift_max": "last trial time after the origin time (s)",
    "time_shift_min": "first trial time after the origin time (s)",
    "trial_depth": "depth that every event starts at (m)",
    "trial_depths": "depths that are tried (m)",
    "trigger_threshold": "level that starts a trigger",
    "units": "those of an axis, km or m",
    "up_window": "length of the average of a trigger (s)",
    "update_threshold": "level below which samples count as noise",
    "velocity_max": "highest velocity that is searched (m/s)",
    "velocity_min": "lowest velocity that is searched (m/s)",
    "velocity_p": "of P waves (m/s)",
    "velocity_s": "of S waves (m/s)",
    "vp_rule": "how vp follows vs",
    "vp_uncertainty": "of the start model (m/s)",
    "vp_vs_ratio": "S times from P times, where the model has no S velocities",
    "vs_uncertainty": "of the start model (m/s)",
    "wave": "rayleigh or love",
    "wavelength_max": "largest that is picked (m)",
    "wavelength_min": "least that is picked (m)",
    "waves": "P-SV or SH",
    "weights": "the weights of a network, by name",
    "window_length": "length of a window (s)",
    "window_step": "from one window to the next (s)",
    "x_max": "right end of a section (m)",
    "x_min": "left end of a section (m)",
    "zero_lag": "time from the first sample to zero lag (s)",
}

PACKAGES = sorted({name.rpartition(".")[0] for name in PROGRAMS})


def found(path: str):
    """What a dotted ``path`` names."""
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def rusts(path: str) -> Defaults:
    """The defaults of a function in Rust, by the names of its options."""
    defaults, _ = PROGRAMS[path]
    if not defaults:
        return Defaults({})
    place, _, entry = defaults.partition(":")
    values = found(f"seis._seis.{place}")
    ours = getattr(found(path), "compiled_names", {})
    out = {}
    for name, value in (values[entry] if entry else values).items():
        if isinstance(option := ours.get(name, name), str):
            out[option] = value
        else:  # (the two ends of a range)
            out |= zip(option, value or (None, None), strict=True)
    return Defaults(out)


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
        name.rpartition(".")[2]: (found(name), rusts(name))
        for name in PROGRAMS
        if name.rpartition(".")[0] == package
    }


@pytest.mark.parametrize("path", PROGRAMS)
def test_one_function_for_a_task(path):
    package, _, name = path.rpartition(".")
    public = importlib.import_module(package).__all__
    assert name in public
    assert not {f"{name}_tables", f"{name}_arrays"} & set(public)


def returned(function) -> list:
    """The values of the ``return`` statements of a function, without those of the
    functions defined in it."""
    (tree,) = ast.parse(textwrap.dedent(inspect.getsource(function))).body
    out, left = [], list(tree.body)
    while left:
        node = left.pop()
        if isinstance(node, ast.Return):
            out.append(node.value)
        if not isinstance(node, ast.FunctionDef | ast.Lambda | ast.ClassDef):
            left += ast.iter_child_nodes(node)
    return out


def test_several_results_have_names():
    """In a named tuple, whose fields are those that the docstring describes. Only
    what follows another package gives them as that does."""
    named = set()
    for path, function in documented_objects():
        function = inspect.unwrap(function)
        if not inspect.isfunction(function) or ".compat." in path:
            continue
        result = str(inspect.signature(function).return_annotation)
        assert not result.startswith("tuple[") or result.endswith("...]"), path
        assert not any(isinstance(x, ast.Tuple) for x in returned(function)), path
        kind = vars(inspect.getmodule(function)).get(result)
        if hasattr(kind, "_fields"):
            named.add(path)
            assert "catalog" not in kind._fields[1:], f"{path}: the catalog comes first"
            text = inspect.getdoc(function)
            entries = re.search(r"\nReturns\n-+\n(.*?)(\n\n\S|\Z)", text, re.S)
            assert kind._fields == tuple(re.findall(r"^(\w+) : ", entries[1], re.M))
    assert {"waveform.local_slopes", "catalog.fault_planes"} <= named


@pytest.mark.parametrize("package", PACKAGES)
def test_legacy_functions_have_the_same_signatures(package):
    module = importlib.import_module(package)
    legacy = getattr(module, "legacy", None)
    for name in getattr(legacy, "__all__", ()):
        new, old = (parameters(getattr(m, name)) for m in (module, legacy))
        # Hypoinverse's own kinds of models go into the legacy function alone
        assert ("s_velocity_model" in old) == package.endswith("hypoinverse")
        old.pop("s_velocity_model", None)
        assert [(p.name, p.kind, p.default) for p in old.values()] == [
            (p.name, p.kind, p.default) for p in new.values()
        ]


def test_the_table_of_shared_names():
    """In conventions.qmd: each is an option or a setting of a program, or in the
    docstring of one, as the columns of tables are."""
    page = Path(__file__).parents[2] / "docs" / "about" / "conventions.qmd"
    table = page.read_text(encoding="utf-8").split("| Concept | Name | Programs |")[1]
    rows = table.split("\n\n")[0].splitlines()[2:]
    names = {n for row in rows for n in re.findall(r"`(\w+)`", row.split("|")[2])}
    docs = [inspect.getdoc(found(path)) or "" for path in PROGRAMS]
    known = OPTIONS.keys() | INPUTS.keys() | set(re.findall(r"`(\w+)`", " ".join(docs)))
    known |= {*found("seis.locate.hypodd.SCHEDULE")}
    known = known.union(*(settings_of(package) for package in PACKAGES))
    assert len(names) > 20
    assert not names - known


def test_option_names():
    """No program calls an option by a name of its own, and the list has none
    that no program uses."""
    used = {name for path in PROGRAMS for name in options(found(path))}
    assert used == set(OPTIONS)
    assert not [name for name in used if name.startswith("legacy")]


@pytest.mark.parametrize(
    ("said", "want"),
    [
        (
            "freqmin: must be positive, got -1",
            "frequency_min: must be positive, got -1",
        ),
        ("fc: must be in order", "fc_min and fc_max: must be in order"),
        (
            "on: must rise on every channel",
            "trigger_threshold: must rise on every channel",
        ),
        (
            "the level 'on' is below on (0.5)",
            "the level 'trigger_threshold' is below trigger_threshold (0.5)",
        ),
        (
            "trace 3: invalid parameter on: must be finite, on every channel",
            "trace 3: invalid parameter trigger_threshold: must be finite, on every "
            "channel",
        ),
        ("my_freqmin: is another name", "my_freqmin: is another name"),
    ],
)
def test_errors_of_the_binding_say_the_options(said, want):
    """Also where the binding has another name for one."""

    @compiled_names(
        freqmin="frequency_min", on="trigger_threshold", fc=("fc_min", "fc_max")
    )
    def function(text, *, frequency_min=None):
        raise ValueError(text)

    with pytest.raises(ValueError) as error:
        function(said)
    assert str(error.value) == want
    with pytest.raises(TypeError, match="unexpected keyword argument 'freqmin'"):
        function(said, freqmin=1.0)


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


#: The functions with ``settings``.
WITH_SETTINGS = [path for path in PROGRAMS if "settings" in parameters(found(path))]


@pytest.mark.parametrize("path", WITH_SETTINGS)
def test_a_wrong_setting_is_an_error(path):
    """It lists the right ones, before the catalog is read."""
    function = found(path)
    _, needs = PROGRAMS[path]
    # (posb is a setting of hypoinverse.legacy.locate alone)
    settings = rusts(path).keys() - options(function).keys() - {"posb"}
    required = [k for k, p in parameters(function).items() if p.default is p.empty]
    call = dict.fromkeys(required, Unreadable()) | needs
    with pytest.raises(ValueError, match="no 'bogus'; there are") as error:
        function(**call, settings={"bogus": 1})
    assert all(name in str(error.value) for name in settings)


@pytest.mark.parametrize("path", WITH_SETTINGS)
def test_a_setting_as_a_keyword(path):
    """The error says that it goes in ``settings``, if the function has it; it is
    Python's own for a setting of another function."""
    function, needs = found(path), PROGRAMS[path][1]
    required = [k for k, p in parameters(function).items() if p.default is p.empty]
    call = dict.fromkeys(required, Unreadable()) | needs
    with pytest.raises(ValueError, match="there are") as error:
        function(**call, settings={"bogus": 1})
    own = str(error.value).split("there are ")[1].split(", ")
    for name, value in settings_of(path.rpartition(".")[0]).items():
        goes = f"{name} is no option of {function.__name__}.*it goes in settings"
        other = f"unexpected keyword argument '{name}'"
        with pytest.raises(TypeError, match=goes if name in own else other):
            function(**{name: value})


def own_settings(path) -> dict:
    """The settings that a function takes, with their defaults: its error names them."""
    function, needs = found(path), PROGRAMS[path][1]
    required = [k for k, p in parameters(function).items() if p.default is p.empty]
    with pytest.raises(ValueError, match="there are") as error:
        function(**dict.fromkeys(required, Unreadable()) | needs, settings={"bogus": 1})
    names = str(error.value).split("there are ")[1].split(", ")
    defaults = settings_of(path.rpartition(".")[0])
    return {name: defaults.get(name) for name in names}


#: A line of a docstring on a setting: its name, default and what it does.
SETTING = re.compile(
    r"^ +- ``(\w+)``, default (.+?): (.+?)(?=\n\n|\n +- ``|\Z)", re.M | re.S
)
#: How a docstring writes the defaults that would be hard to read.
WRITTEN = {"π/4": np.pi / 4, "2 GiB": 2 * 2**30, "4 GiB": 4 * 2**30, "inf": np.inf}


def described(function) -> dict:
    """The default and the text of each setting in the docstring of a function."""
    text = inspect.getdoc(function).partition("\nsettings : ")[2]
    text = re.split(r"\n(?=\S)", text)[0]
    return {
        name: tuple(" ".join(part.split()) for part in line)
        for name, *line in SETTING.findall(text)
    }


@pytest.mark.parametrize("path", WITH_SETTINGS)
def test_the_docstring_has_every_setting(path):
    """A line for each that the function takes, with its default."""
    lines = {
        name: WRITTEN[value] if value in WRITTEN else ast.literal_eval(value)
        for name, (value, _) in described(found(path)).items()
    }
    assert lines == own_settings(path)


@pytest.mark.parametrize("package", PACKAGES)
def test_a_setting_of_two_functions_has_one_description(package):
    seen = {}
    for function, _ in functions(package).values():
        for name, line in described(function).items():
            assert seen.setdefault(name, line) == line, name


@pytest.mark.parametrize("path", WITH_SETTINGS)
def test_settings_at_their_defaults_are_no_error(path):
    """All of the package's, those of its other functions too: the call goes on to
    read the catalog, as without them."""
    function, needs = found(path), PROGRAMS[path][1]
    required = [k for k, p in parameters(function).items() if p.default is p.empty]
    call = dict.fromkeys(required, Unreadable()) | needs
    defaults = dict(settings_of(path.rpartition(".")[0]))
    errors = []
    for settings in (None, defaults, defaults | dict.fromkeys(defaults)):
        with pytest.raises(Exception) as error:
            function(**call, settings=settings)
        errors.append((type(error.value), str(error.value)))
    assert errors[1:] == errors[:1] * 2


def test_only_a_changed_setting_can_have_no_effect():
    whole = Defaults({"a": 1.0, "b": (1, 2), "c": None, "other": 5})
    known = whole.part(["a", "b", "c"])

    def check(**settings):
        return check_settings(settings, known, ("b", "c"), "grids")

    assert check(**whole) == {"a": 1.0}
    assert check(a=2, b=[1, 2], c=None) == {"a": 2}
    assert check(b=np.array([1, 2]), other=None) == {}
    assert check_settings({"b": [1, 2]}, known) == {"b": [1, 2]}
    for changed in ({"b": (1, 3)}, {"c": 0}):
        with pytest.raises(ValueError, match="has no effect with grids"):
            check(**changed)
    for wrong in ({"other": 6}, {"bogus": None}):
        with pytest.raises(ValueError, match=r"there are a, b, c$"):
            check(**wrong)
