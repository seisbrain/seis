"""
Chains of programs, each called with the arguments that it must have and no
others: what one gives, the next takes, and the end is near the truth.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest
from surface_helpers import correlations, curve, pulse

import seis
import seis.associate.octo as octo
import seis.associate.real as real
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
import seis.source.isola as isola
import seis.waveform as wf
from seis import (
    LayeredModel,
    catalog,
    detect,
    examples,
    locate,
    pick,
    source,
    surface,
    synthetic,
)
from seis.core import earth, geo
from seis.warnings import LocationFailedWarning

#: No defaults of one program make another warn.
pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def network():
    """Twelve events at sixteen stations, and their picks without events."""
    ex = examples.load()
    return ex, ex.catalog.picks.drop(columns="event_id")


def origins_of(result, program: str) -> pd.DataFrame:
    """The preferred origins that ``program`` made."""
    origins = result.origins.query("preferred")
    return origins[origins["method_id"].str.endswith(f"/{program}")]


def misses(origins, truth) -> pd.DataFrame:
    """How far the ``origins`` are to the north, east and down (m) and in time
    (s) from the true events next in time, each from another one."""
    apart = np.abs(origins["time"].to_numpy()[:, None] - truth["time"].to_numpy())
    true = truth.iloc[apart.argmin(axis=1)]
    assert true.index.is_unique
    distance, azimuth, _ = geo.gps2dist_azimuth(
        true["latitude"], true["longitude"], origins["latitude"], origins["longitude"]
    )
    azimuth = np.radians(azimuth)
    return pd.DataFrame({
        "north": distance * np.cos(azimuth),
        "east": distance * np.sin(azimuth),
        "down": origins["depth"].to_numpy() - true["depth"].to_numpy(),
        "time": apart.min(axis=1) / np.timedelta64(1, "s"),
    })  # fmt: skip


def assert_near(origins, truth, metres: float, seconds: float) -> None:
    off = misses(origins, truth)
    assert off[["north", "east", "down"]].abs().to_numpy().max() < metres
    assert off["time"].max() < seconds


ASSOCIATORS = {
    "octo": octo.associate,
    "real": partial(real.associate, search_radius=40_000.0),
}


@pytest.mark.parametrize("associate", ASSOCIATORS)
@pytest.mark.parametrize("trigger", [pick.trigger, pick.filterpicker])
def test_records_to_events(trigger, associate):
    """A trigger, windows around what it finds, their P and S, their onsets,
    events, Hypoinverse: every event of the catalog, and none that is not one."""
    ex = examples.make_swarm()
    records = ex.waveforms
    band = records.detrend("time").taper(time=(1.0, "s"))
    band = band.pass_filter(time=(2.0, 15.0), zerophase=False)
    before, after = pd.Timedelta("10s"), pd.Timedelta("30s")
    windows = [
        window
        for p in trigger(band).itertuples()
        for window in records.select(
            network=p.network, station=p.station, time=(p.time - before, p.time + after)
        )
    ]
    picks = pick.refine(records, pick.ar_aic(seis.Spool(windows)))
    picks = picks.drop_duplicates(["network", "station", "phase_hint", "time"])
    found = ASSOCIATORS[associate](picks, ex.inventory, ex.model).catalog
    located = hypo.locate(found, ex.inventory, ex.model).catalog
    origins = origins_of(located, "hypoinverse")
    apart = np.abs(origins["time"].to_numpy()[:, None] - ex.truth["time"].to_numpy())
    near = apart < np.timedelta64(2, "s")
    assert near.any(axis=1).all()
    assert near.any(axis=0)[ex.truth["known"]].all()
    off = misses(origins, ex.truth)
    assert off["down"].abs().median() < 500 and off["time"].median() < 0.2
    assert (off[["north", "east"]].abs().median() < 200).all()


def test_picks_to_mechanisms(network):
    """Octo, Hypoinverse, GrowClust with catalog times, HASH."""
    ex, picks = network
    found = octo.associate(picks, ex.inventory, ex.model).catalog
    located = hypo.locate(found, ex.inventory, ex.model).catalog
    times = locate.catalog_differential_times(located)
    with pytest.warns(LocationFailedWarning, match="2 with no link"):
        moved = grow.relocate(
            located, ex.inventory, ex.model, differential_times=times, fill_cc=1.0
        ).catalog
    solved = hash.focal_mechanisms(moved, ex.inventory, ex.model).catalog
    assert len(found.events) == len(ex.truth)
    assert len(origins_of(located, "hypoinverse")) == len(ex.truth)
    assert len(origins_of(moved, "growclust")) == len(ex.truth) - 2
    assert_near(moved.origins.query("preferred"), ex.truth, 100, 0.01)
    best = solved.focal_mechanisms.query("preferred")
    assert len(best) == len(ex.truth)
    off = source.kagan_angle(
        *best[["strike_1", "dip_1", "rake_1"]].to_numpy(float).T, 30.0, 60.0, 90.0
    )
    assert np.median(off) < 25


def test_picks_to_double_differences(network):
    """REAL, Hypoinverse, ph2dt, HypoDD."""
    ex, picks = network
    found = real.associate(
        picks, ex.inventory, ex.model, search_radius=40_000.0
    ).catalog
    located = hypo.locate(found, ex.inventory, ex.model).catalog
    times = hdd.ph2dt_differential_times(located, ex.inventory)
    moved = hdd.relocate(
        located, ex.inventory, ex.model, differential_times=times
    ).catalog
    origins = origins_of(moved, "hypodd")
    assert len(origins) == len(ex.truth)
    assert_near(origins, ex.truth, 50, 0.01)


def test_picks_to_probabilities_to_double_differences(network):
    """Octo, NonLinLoc, HypoDD with catalog times."""
    ex, picks = network
    found = octo.associate(picks, ex.inventory, ex.model).catalog
    located = nll.locate(found, ex.inventory, ex.model).catalog
    times = locate.catalog_differential_times(located)
    moved = hdd.relocate(
        located, ex.inventory, ex.model, differential_times=times
    ).catalog
    assert len(origins_of(located, "nonlinloc")) == len(ex.truth)
    origins = origins_of(moved, "hypodd")
    assert len(origins) == len(ex.truth)
    # (travel-time grids of 500 m make the origin times 0.014 s early, of 250 m half)
    assert_near(origins, ex.truth, 100, 0.02)


def test_records_and_picks_to_a_moment_tensor():
    """NonLinLoc's place and time of an earthquake, ISOLA with its records."""
    model = seis.LayeredModel(
        depth_min=[0.0, 3000.0, 25_000.0],
        vp=[5000.0, 6200.0, 7800.0],
        vs=[2900.0, 3600.0, 4400.0],
        density=[2500.0, 2800.0, 3300.0],
        qp=[300.0, 600.0, 1000.0],
        qs=[150.0, 300.0, 500.0],
    )
    ex = examples.make_synthetic(
        n_events=1, n_stations=6, velocity_model=model, station_radius=40_000.0, seed=2
    )
    true = ex.truth.iloc[0]
    store = synthetic.hspec96.compute(
        model,
        source_depths=true["depth"] + np.array([-500.0, 0.0, 500.0]),
        distances=np.arange(5e3, 60e3, 500.0),
        sampling_rate=2.0,
        duration=120.0,
        lead=15.0,
    )
    tensor = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    place = true["latitude"], true["longitude"], true["depth"], true["time"]
    records = synthetic.seismograms(
        store, synthetic.source(*place, moment_tensor=tensor), ex.inventory
    )
    located = nll.locate(ex.catalog, ex.inventory, model).catalog
    band = dict(frequency_min=0.02, frequency_max=0.1, window_length=60.0)
    solved = isola.moment_tensors(located, ex.inventory, model, records, **band).catalog
    assert_near(origins_of(located, "nonlinloc"), ex.truth, 300, 0.05)
    best = solved.focal_mechanisms.query("preferred")
    off = source.kagan_angle(
        *best[["strike_1", "dip_1", "rake_1"]].to_numpy(float).T, 30.0, 60.0, 90.0
    )
    assert len(best) == 1 and off[0] < 5
    mw = solved.magnitudes["magnitude"].iloc[-1]
    assert mw == pytest.approx(source.moment_magnitude(1e15), abs=0.05)


def test_records_to_more_events():
    """Subspace detection, correlation times, HypoDD, statistics of the catalog."""
    ex = examples.make_swarm()

    def filtered(waveforms):
        return waveforms.chunk(time=None).pass_filter(time=(1.0, 10.0)).load()

    records = filtered(ex.waveforms)
    before = filtered(examples.make_swarm(n_events=1, n_hidden=0, seed=1).waveforms)
    detectors = detect.make_detectors(ex.catalog, records, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before)
    found = detect.associate(detect.scan(records, detectors), ex.catalog).catalog
    times = wf.correlation_differential_times(found, records)
    # (What the noise before the events gives is the limit, as in the guide.)
    origin = found.origins.query("preferred").set_index("event_id")["time"]
    earlier = found.picks["event_id"].map(origin) - pd.Timedelta(3, "s")
    noise = found.replace(picks=found.picks.assign(time=earlier))
    null = wf.correlation_differential_times(noise, records)
    limit = null.groupby("phase")["cc"].quantile(0.99)
    times = times[times["cc"] >= times["phase"].map(limit)]
    with pytest.warns(LocationFailedWarning, match="no pair with min_obs"):
        moved = hdd.relocate(
            found, ex.inventory, ex.model, differential_times=times
        ).catalog
    known = len(ex.catalog.events)
    before = misses(found.origins.query("preferred"), ex.truth)
    assert len(before) > 3 * known
    assert before["time"].max() < 0.1
    after = misses(origins_of(moved, "hypodd"), ex.truth)
    assert len(after) > 1.5 * known
    # (The places are relative to each other: the swarm as a whole stays off.)
    before, after = (x[["north", "east", "down"]] for x in (before, after))
    before, after = ((x - x.median()).abs() for x in (before, after))
    assert (after.median() < 0.5 * before.median()).all()
    assert after.max().max() < 500
    clusters = catalog.decluster(found)
    assert len(clusters) == len(found.events)


def test_records_to_magnitudes():
    """Spectra, their fits, the events' source parameters and magnitudes."""
    ex = examples.make_source()
    spectra = source.spectra(ex.catalog, ex.waveforms)
    fits = source.fit_spectra(ex.catalog, ex.inventory, ex.model, spectra)
    parameters = source.source_parameters(fits)
    np.testing.assert_allclose(parameters["mw"], ex.truth["mw"], atol=0.02)
    np.testing.assert_allclose(parameters["fc"], ex.truth["fc"], rtol=0.02)
    out = source.spectral_magnitudes(ex.catalog, fits).catalog
    given = out.magnitudes.pivot(
        index="event_id", columns="magnitude_type", values="magnitude"
    ).loc[parameters["event_id"]]
    np.testing.assert_allclose(given["Mw"], parameters["mw"])
    np.testing.assert_allclose(given["Me"], parameters["me"])


def test_noise_to_a_velocity_profile():
    """A correlation of noise, its curve, the S velocity under the stations."""
    tops = np.arange(0.0, 60e3, 4e3)
    vs = np.interp(tops, [0.0, 40e3], [3100.0, 4400.0])

    def crust(vs):
        vp = earth.vp_from_vs(vs)
        density = earth.density_from_vp(vp)
        return LayeredModel(depth_min=tops, vp=vp, vs=vs, density=density)

    def truth(periods, wave, kind):
        return curve(crust(vs), periods, kind, wave=wave)

    start = crust(0.96 * vs)
    curves = surface.measure_dispersion(
        correlations(pulse(truth, 300e3)),
        np.geomspace(6.0, 30.0, 12),
        distance=300e3,
        velocity_model=start,
    )
    _, layers, fit = surface.invert_dispersion(curves, start)
    assert layers.attrs["converged"]
    assert np.abs(fit["residual"]).max() < 10
    upper = tops < 30e3  # what waves of 6 to 30 s feel
    np.testing.assert_allclose(layers["vs"][upper], vs[upper], rtol=0.02)


def test_a_catalog_to_its_statistics():
    """A made-up catalog of aftershocks: its completeness, b, clusters and model."""
    region = [(34, -119), (34, -115), (37, -115), (37, -119)]
    truth = {
        "background_rate": 0.2, "k": 0.2, "alpha": 1.5, "c": 600, "p": 1.1,
        "tau": 1e8, "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0,
        "reference_magnitude": 2.95,
    }  # fmt: skip
    events, parents = catalog.simulate_etas(truth, region, "2010-01-01", "2020-01-01")
    complete = catalog.completeness_magnitude(events)
    fit = catalog.b_value(events, complete)
    clusters = catalog.decluster(events)
    parameters, chances = catalog.fit_etas(events, complete, region)
    assert 2.95 <= complete <= 3.25
    assert abs(fit["b_value"] - 1.0) < 2 * fit["b_value_uncertainty"]
    background = parents["is_background"].mean()
    assert abs(clusters["is_mainshock"].mean() - background) < 0.1
    found = parameters.set_index("parameter")
    for name in ("alpha", "p", "q", "gamma"):
        assert found["lower"][name] < truth[name] < found["upper"][name]
        assert found["value"][name] == pytest.approx(truth[name], rel=0.2)
    assert abs(chances["background_probability"].mean() - background) < 0.1
