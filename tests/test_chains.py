"""
Chains of programs, each called with the arguments that it must have and no
others: what one gives, the next takes, and the end is near the truth.
"""

from __future__ import annotations

import numpy as np
import pytest
from surface_helpers import correlations, curve, pulse

import seis.associate.octo as octo
import seis.associate.real as real
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
import seis.waveform as wf
from seis import catalog, detect, examples, locate, source, surface
from seis.core import geo, velocity
from seis.warnings import LocationFailedWarning

#: No defaults of one program make another warn.
pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def network():
    """Twelve events at sixteen stations, and their picks without events."""
    ex = examples.load()
    return ex, ex.catalog.picks.drop(columns="event_id")


def made_by(result) -> dict:
    """How many preferred origins each program made."""
    origins = result.origins.query("preferred")
    return origins["method_id"].str.rsplit("/", n=1).str[-1].value_counts().to_dict()


def misses(result, truth) -> np.ndarray:
    """How far (m) the preferred epicentres are from those of the true events
    next in time."""
    o = result.origins.query("preferred")
    apart = np.abs(o["time"].to_numpy()[:, None] - truth["time"].to_numpy())
    true = truth.iloc[apart.argmin(axis=1)]
    return geo.gps2dist_azimuth(
        o["latitude"], o["longitude"], true["latitude"], true["longitude"]
    )[0]


def test_picks_to_mechanisms(network):
    """Octo, Hypoinverse, GrowClust with catalog times, HASH."""
    ex, picks = network
    found = octo.associate(picks, ex.inventory, ex.model)
    located = hypo.locate(found, ex.inventory, ex.model)
    times = locate.catalog_differential_times(located)
    with pytest.warns(LocationFailedWarning, match="2 with no link"):
        moved = grow.relocate(
            located, ex.inventory, ex.model, differential_times=times, fill_cc=1.0
        )
    solved = hash.focal_mechanisms(moved, ex.inventory, ex.model)
    assert len(found.events) == len(ex.truth)
    assert made_by(located) == {"hypoinverse": len(ex.truth)}
    assert made_by(moved)["growclust"] >= 0.8 * len(ex.truth)
    assert misses(moved, ex.truth).max() < 500
    best = solved.focal_mechanisms.query("preferred")
    assert len(best) == len(ex.truth)
    off = source.kagan_angle(
        *best[["strike_1", "dip_1", "rake_1"]].to_numpy(float).T, 30.0, 60.0, 90.0
    )
    assert np.median(off) < 25


def test_picks_to_double_differences(network):
    """REAL, Hypoinverse, ph2dt, HypoDD."""
    ex, picks = network
    found = real.associate(picks, ex.inventory, ex.model, search_radius=40_000.0)
    located = hypo.locate(found, ex.inventory, ex.model)
    times = hdd.ph2dt_differential_times(located, ex.inventory)
    moved = hdd.relocate(located, ex.inventory, ex.model, differential_times=times)
    assert made_by(moved) == {"hypodd": len(ex.truth)}
    assert misses(moved, ex.truth).max() < 500


def test_records_to_more_events():
    """Subspace detection, correlation times, HypoDD, statistics of the catalog."""
    ex = examples.make_swarm()

    def filtered(waveforms):
        return waveforms.chunk(time=None).pass_filter(time=(1.0, 10.0)).load()

    records = filtered(ex.waveforms)
    before = filtered(examples.make_swarm(n_events=1, n_hidden=0, seed=1).waveforms)
    detectors = detect.make_detectors(ex.catalog, records, before, pre=1.0, post=8.0)
    found = detect.associate(detect.scan(records, detectors), detectors)
    times = wf.correlation_differential_times(found, records)
    with pytest.warns(LocationFailedWarning, match="no pair with min_obs"):
        moved = hdd.relocate(found, ex.inventory, ex.model, differential_times=times)
    assert len(found.events) > 2 * len(ex.catalog.events)
    assert made_by(moved)["hypodd"] > 2 * len(ex.catalog.events)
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
    out = source.spectral_magnitudes(ex.catalog, fits)
    assert {"Mw", "Me"} <= set(out.magnitudes["magnitude_type"])


def test_noise_to_a_velocity_profile():
    """A correlation of noise, its curve, the S velocity under the stations."""
    tops = np.arange(0.0, 60e3, 4e3)
    vs = np.interp(tops, [0.0, 40e3], [3100.0, 4400.0])

    def crust(vs):
        vp = velocity.vp_from_vs(vs)
        return velocity.layered_model(
            tops, vp, vs, density=velocity.density_from_vp(vp)
        )

    def truth(periods, wave, kind):
        return curve(crust(vs), periods, kind, wave=wave)

    start = crust(0.96 * vs)
    curves = surface.measure_dispersion(
        correlations(pulse(truth, 300e3)),
        np.geomspace(6.0, 30.0, 12),
        distance=300e3,
        velocity_model=start,
    )
    model, fit = surface.invert_dispersion(curves, start)
    assert model.attrs["converged"]
    assert np.abs(fit["residual"]).max() < 10
    upper = tops < 30e3  # what waves of 6 to 30 s feel
    np.testing.assert_allclose(model["vs"][upper], vs[upper], rtol=0.02)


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
    assert abs(chances["background_probability"].mean() - background) < 0.1
