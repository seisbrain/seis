"""
A program that is given no events, picks or records gives its empty result, with
the columns of any other, and one warning. One whose result is numbers or a model
stops with an error.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import seis
import seis.associate.octo as octo
import seis.associate.real as real
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
import seis.source.satsi as satsi
import seis.waveform as wf
from seis import (
    catalog,
    core,
    detect,
    dvv,
    examples,
    locate,
    pick,
    source,
    surface,
    taup,
    viz,
)
from seis.warnings import PickSkippedWarning, SeisWarning


class Given:
    """What the programs are given: ``some`` data, or none of the same kind."""

    def __init__(self, some: bool):
        ex, swarm = examples.load(), examples.make_swarm(n_hidden=0)
        self.stations, self.model = ex.inventory, ex.model
        self.catalog, self.picks = ex.catalog, ex.catalog.picks
        self.times = locate.catalog_differential_times(ex.catalog)
        self.events = pd.DataFrame(
            {
                "event_id": [f"e{i}" for i in range(40)],
                "time": pd.Timestamp("2024-01-01") + pd.to_timedelta(range(40), "h"),
                "latitude": 35 + np.arange(40) * 1e-3,
                "longitude": -118 + np.tile(np.arange(8), 5) * 1e-3,
                "depth": 5e3 + np.repeat(np.arange(5), 8) * 100.0,
                "magnitude": 2 + np.arange(40) % 7 / 5,
            }
        )
        self.planes = pd.DataFrame({"event_id": ["e0"], "strike": 30.0, "dip": 60.0})
        self.swarm, self.shots = swarm.catalog, examples.make_source()
        self.records, self.of_shots = swarm.waveforms, self.shots.waveforms
        self.detectors = detect.set_thresholds(
            detect.make_detectors(self.swarm, self.records, pre=1.0, post=8.0),
            self.records,
        )
        self.swarm_catalog = self.swarm
        self.detections = detect.scan(self.records, self.detectors)
        self.shot_catalog = self.shots.catalog
        self.displacement = source.wood_anderson(self.of_shots)
        speeds = np.arange(100.0, 700.0, 20.0)
        shots = seis.Patch(
            np.random.default_rng(0).normal(size=(24, 500)),
            {
                "distance": seis.get_coord(start=0.0, step=2.0, shape=24, units="m"),
                "time": seis.get_coord(start="2024-01-01", step=0.002, shape=500),
            },
            ("distance", "time"),
        )
        self.image = shots.dispersion_phase_shift(speeds, approx_freq=(5.0, 50.0))
        self.correlations = seis.spool(shots).correlate(distance=0)
        self.line, self.no_picks = shots, self.catalog
        self.no_image = self.image
        self.pair = examples.make_dvv_pair([0.001])
        self.current = self.pair.current
        ex = self.shots
        self.spectra = source.spectra(ex.catalog, ex.waveforms)
        self.fits = source.fit_spectra(ex.catalog, ex.inventory, ex.model, self.spectra)
        self.mechanisms = core.EventTables(
            events=self.planes[["event_id"]], **MECHANISMS
        )
        self.curves = pd.DataFrame(
            {
                "wave": "love",
                "velocity_type": "group",
                "period": [5.0, 9.0],
                "velocity": 3e3,
            }
        )
        fit = {"correlation": [0.8, 0.9], "double_couple": 0.7}
        self.trials = pd.DataFrame({"event_id": "e0", "depth": [5e3, 6e3], **fit})
        if some:
            return
        self.catalog = self.shot_catalog = self.catalog.select([])
        self.swarm = self.swarm.select([])
        self.mechanisms = self.mechanisms.select([])
        for name in (
            "picks",
            "times",
            "events",
            "planes",
            "detections",
            "curves",
            "trials",
        ):
            setattr(self, name, getattr(self, name).iloc[:0])
        self.no_picks = self.no_picks.replace(picks=self.no_picks.picks.iloc[:0])
        self.spectra = source.spectra(self.catalog, self.of_shots)
        self.fits = self.fits.iloc[:0]
        self.no_image = seis.Patch(
            np.zeros((0, *self.image.shape)),
            {name: self.image.get_coord(name) for name in self.image.dims},
            ("record", *self.image.dims),
        )
        self.current = self.line = seis.spool([])
        self.records = self.of_shots = self.image = self.correlations = seis.spool([])


@pytest.fixture(scope="module")
def some() -> Given:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Given(True)


@pytest.fixture(scope="module")
def none() -> Given:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Given(False)


def drawn(picture, *args) -> list:
    """What a function of `seis.viz` draws."""
    ax = picture(*args, ax=Figure().subplots())
    ax.figure.canvas.draw()
    points = [x for x in ax.collections if len(x.get_offsets())]
    return [*points, *(line for line in ax.lines if len(line.get_xdata()))]


GIVEN = dict(horizontal_uncertainty=50.0, depth_uncertainty=50.0)
MECHANISMS = {"focal_mechanisms": pd.DataFrame({"event_id": ["e0"], "strike_1": 20.0,
              "dip_1": 50.0, "rake_1": 90.0})}  # fmt: skip

#: Every program that gives tables, a catalog or records of its data.
PROGRAMS = {
    "octo.associate": lambda g: octo.associate(g.picks, g.stations, g.model).catalog,
    "real.associate": lambda g: (
        real.associate(g.picks, g.stations, g.model, search_radius=4e4).catalog
    ),
    "hypoinverse.locate": lambda g: hypo.locate(g.catalog, g.stations, g.model).catalog,
    "nonlinloc.locate": lambda g: nll.locate(g.catalog, g.stations, g.model).catalog,
    "nonlinloc.location_samples": lambda g: nll.location_samples(
        g.catalog, g.stations, g.model
    ),
    "hypodd.relocate": lambda g: (
        hdd.relocate(g.catalog, g.stations, g.model, differential_times=g.times).catalog
    ),
    "hypodd.ph2dt_differential_times": lambda g: hdd.ph2dt_differential_times(
        g.catalog, g.stations
    ),
    "growclust.relocate": lambda g: (
        grow.relocate(
            g.catalog, g.stations, g.model, differential_times=g.times, fill_cc=1.0
        ).catalog
    ),
    "locate.catalog_differential_times": lambda g: locate.catalog_differential_times(
        g.catalog
    ),
    "hash.focal_mechanisms": lambda g: (
        hash.focal_mechanisms(g.catalog, g.stations, g.model).catalog
    ),
    "taup.travel_times": lambda g: taup.travel_times(g.catalog, g.stations),
    "catalog.decluster": lambda g: catalog.decluster(
        g.events, method="nearest_neighbors", settings={"threshold": 1.0}
    ),
    "catalog.decluster, fitted": lambda g: catalog.decluster(g.events),
    "catalog.decluster, windows": lambda g: catalog.decluster(
        g.events, method="windows"
    ),
    "catalog.event_planes": lambda g: catalog.event_planes(
        g.events, max_separation=1e3, **GIVEN
    ),
    "catalog.fault_planes": lambda g: catalog.fault_planes(g.events, **GIVEN),
    "catalog.compare_planes": lambda g: catalog.compare_planes(g.planes, MECHANISMS),
    "detect.scan": lambda g: detect.scan(g.records, g.detectors),
    "detect.associate": lambda g: detect.associate(
        g.detections, g.swarm_catalog
    ).catalog.events.query("is_new"),
    "detect.associate, no events": lambda g: detect.associate(
        g.detections, g.swarm
    ).catalog.events.query("is_new"),
    "pick.trigger": lambda g: pick.trigger(g.of_shots),
    "pick.baer": lambda g: pick.baer(g.of_shots),
    "pick.filterpicker": lambda g: pick.filterpicker(g.of_shots),
    "pick.ar_aic": lambda g: pick.ar_aic(g.of_shots),
    "pick.characteristic": lambda g: pick.characteristic(g.of_shots),
    "pick.refine": lambda g: pick.refine(g.of_shots, g.shot_catalog.picks),
    "pick.polarity": lambda g: pick.polarity(g.of_shots, g.shot_catalog.picks),
    "source.fit_spectra": lambda g: source.fit_spectra(
        g.shots.catalog, g.shots.inventory, g.shots.model, g.spectra
    ),
    "source.source_parameters": lambda g: source.source_parameters(g.fits),
    "dvv.stretching": lambda g: dvv.stretching(
        g.pair.reference,
        g.current,
        lag_min=10.0,
        lag_max=60.0,
        frequency_min=0.5,
        frequency_max=2.0,
    ),
    "waveform.rotate": lambda g: wf.rotate(g.of_shots, "NE->RT", back_azimuth=57.1),
    "waveform.local_slopes": lambda g: wf.local_slopes(
        g.line, -1e-2, 1e-2, distance=10.0, time=0.1
    ),
    "surface.pick_dispersion, no records": lambda g: surface.pick_dispersion(
        g.no_image
    ),
    "hypodd.ph2dt_differential_times, no picks": lambda g: hdd.ph2dt_differential_times(
        g.no_picks, g.stations
    ),
    "surface.measure_dispersion, no events": lambda g: surface.measure_dispersion(
        g.shots.waveforms,
        [0.5, 1.0],
        catalog=g.shot_catalog,
        stations=g.shots.inventory,
    ),
    "source.clipped_traces": lambda g: source.clipped_traces(g.of_shots),
    "source.peak_ground_motion": lambda g: source.peak_ground_motion(g.of_shots),
    "source.horizontal_peaks": lambda g: source.horizontal_peaks(g.of_shots),
    "source.wood_anderson": lambda g: source.wood_anderson(g.of_shots),
    "source.local_magnitudes": lambda g: (
        source.local_magnitudes(
            g.shot_catalog, g.shots.inventory, g.displacement
        ).catalog
    ),
    "waveform.trim_to": lambda g: wf.trim_to(
        g.of_shots, g.shots.catalog.picks, pre=1.0, post=2.0
    ),
    "waveform.correlation_differential_times, no events": lambda g: (
        wf.correlation_differential_times(g.swarm, g.records)
    ),
    "waveform.correlation_differential_times, no records": lambda g: (
        wf.correlation_differential_times(g.swarm_catalog, g.records)
    ),
    "waveform.reject_windows": lambda g: wf.reject_windows(g.of_shots),
    "waveform.stack": lambda g: wf.stack(g.correlations),
    "surface.pick_dispersion": lambda g: surface.pick_dispersion(g.image),
    "surface.measure_dispersion": lambda g: surface.measure_dispersion(
        g.of_shots, [0.5, 1.0], catalog=g.shots.catalog, stations=g.shots.inventory
    ),
    "viz.map_events": lambda g: drawn(viz.map_events, g.events),
    "viz.section": lambda g: drawn(viz.section, g.events, (35, -118.1), (35, -117.9)),
    "viz.magnitude_frequency": lambda g: drawn(viz.magnitude_frequency, g.events),
    "viz.records": lambda g: drawn(viz.records, g.of_shots),
    "viz.dispersion": lambda g: drawn(viz.dispersion, g.curves),
    "viz.dispersion, image": lambda g: drawn(viz.dispersion, g.image),
    "viz.stereonet": lambda g: drawn(viz.stereonet, g.mechanisms),
    "viz.stereonet, planes": lambda g: drawn(viz.stereonet, g.planes),
    "viz.source_depth": lambda g: drawn(viz.source_depth, g.trials),
    "viz.spectra": lambda g: drawn(viz.spectra, g.spectra),
    "viz.dispersion, no records": lambda g: drawn(viz.dispersion, g.no_image),
}


def tables_of(result) -> list[pd.DataFrame]:
    if isinstance(result, pd.DataFrame):
        return [result]
    if isinstance(result, tuple):
        return [x for x in result if isinstance(x, pd.DataFrame)]
    return []


def size(result) -> int:
    if isinstance(result, tuple):
        return sum(map(len, result))
    return len(getattr(result, "events", result))


@pytest.mark.parametrize("name", PROGRAMS)
def test_no_data_gives_the_empty_result_and_one_warning(name, some, none):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        result = PROGRAMS[name](none)
    assert size(result) == 0
    assert [str(w.message) for w in said if issubclass(w.category, SeisWarning)] == [
        str(w.message) for w in said
    ]
    (one,) = said
    assert one.filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = PROGRAMS[name](some)
    assert type(full) is type(result)
    for table, other in zip(tables_of(result), tables_of(full), strict=True):
        assert list(table.columns) == list(other.columns)
        assert table.dtypes.astype(str).to_dict() == other.dtypes.astype(str).to_dict()


SQUARE = [(34.0, -119.0), (34.0, -117.0), (36.0, -117.0), (36.0, -119.0)]

#: Programs that give numbers or a model.
NUMBERS = {
    "catalog.fit_etas": lambda g: catalog.fit_etas(g.events, 2.0, SQUARE),
    "catalog.b_value": lambda g: catalog.b_value(g.events, 2.0),
    "locate.invert_velocity_model": lambda g: locate.invert_velocity_model(
        g.catalog, g.stations, g.model
    ),
    "satsi.stress_tensor": lambda g: satsi.stress_tensor(g.catalog),
    "satsi.stress_field": lambda g: satsi.stress_field(
        g.catalog, groups={"e0": "a", "e1": "b"}
    ),
}


@pytest.mark.parametrize("name", NUMBERS)
def test_no_data_for_numbers_is_an_error(name, none):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"\b(no|none|empty)\b"):
            NUMBERS[name](none)


def test_polarity_of_a_catalog_without_picks(some, none):
    """The catalog comes back, so the warning doesn't call the result empty."""
    with pytest.warns(PickSkippedWarning, match="^picks: the catalog has none$"):
        out = pick.polarity(some.of_shots, none.no_picks)
    pd.testing.assert_frame_equal(out.events, none.no_picks.events)
