"""
`seis.surface.measure_dispersion()` and `dispersion_energy()` against known
truth: seismograms of `seis.greens.hspec96` and correlations of noise sources in
models whose dispersion `seis.surface.dispersion()` computes. The comparison with
sacmft96 is in ``tests/oracle_tests/test_surface.py``.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import seis
import seis.warnings as sw
import seis.waveform as wf
from seis import core, greens, surface
from seis.core import tables as T
from seis.core import velocity
from seis.core.geo import gps2dist_azimuth
from seis.source import double_couple_tensor

ORIGIN = np.datetime64("2024-01-01T00:00:00", "ns")
PERIODS = np.geomspace(6.0, 40.0, 10)
#: 1 degree along the equator, m.
DEGREE = 111319.49079327358


@pytest.fixture(scope="module")
def model():
    """A crust with hardly any attenuation, whose dispersion is elastic."""
    vs = np.array([2600.0, 3300.0, 3600.0, 3850.0, 4400.0, 4500.0])
    vp = velocity.vp_from_vs(vs)
    return velocity.layered_model(
        [0.0, 3000.0, 10000.0, 20000.0, 35000.0, 80000.0],
        vp, vs, density=velocity.density_from_vp(vp),
        qp=np.full(6, 1e5), qs=np.full(6, 1e5),
    )  # fmt: skip


def curve(model, periods, kind, *, wave, mode=0) -> np.ndarray:
    """The velocities of one mode, NaN where the model lacks it."""
    table = surface.dispersion(model, periods, wave=wave, n_modes=mode + 1)
    of = (table.velocity_type == kind) & (table["mode"] == mode)
    return table.velocity[of].to_numpy()


@pytest.fixture(scope="module")
def truth(model):
    """The velocities of the fundamental mode at any periods."""
    fine = np.geomspace(2.0, 200.0, 400)
    curves = {
        (wave, kind): curve(model, fine, kind, wave=wave)
        for wave in ("rayleigh", "love")
        for kind in ("group", "phase")
    }

    def velocities(periods, wave="rayleigh", kind="group"):
        return np.interp(periods, fine, curves[wave, kind])

    return velocities


def noisy(x, share, rng):
    """``x`` with white noise of a ``share`` of its largest sample."""
    return x + share * np.abs(x).max() * rng.normal(size=x.shape)


def pulse(
    truth, distance, *, npts=2048, step=1.0, first=-1024, wave="rayleigh", ahead=0.25
):
    """What sources all around two stations ``distance`` apart leave in their
    correlation: cos(kr - pi/4) at each frequency, at both sides of zero lag; or
    those in line with them, with ``ahead`` 0. The first sample is ``first``
    samples after zero lag."""
    f = np.fft.rfftfreq(npts, step)
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    use = band > 0
    c = truth(1.0 / f[use], wave, "phase")
    spectrum = np.zeros(len(f), complex)
    kr = 2.0 * np.pi * f[use] * distance / c
    spectrum[use] = band[use] * np.cos(kr - ahead * np.pi) / np.sqrt(kr)
    return np.roll(np.fft.irfft(spectrum, npts), -first)


def correlations(x, *, step=1.0, first=None) -> seis.Patch:
    """A patch of correlations, a row for each, of which nothing else is known;
    zero lag is in the middle without the ``first`` sample's lag."""
    x = np.atleast_2d(x)
    first = -(x.shape[1] // 2) if first is None else first
    lag = step * (first + np.arange(x.shape[1]))
    ids = [f"XX.S{k}..HHZ" for k in range(len(x))]
    return seis.Patch(x, {"lag_time": lag, "seed_id": ids}, ("seed_id", "lag_time"))


def errors(curves, truth, kind="group"):
    """The errors of the velocities, and the same over the stated ones."""
    rows = curves[curves.velocity_type == kind]
    true = np.empty(len(rows))
    for wave in rows.wave.unique():
        true[rows.wave == wave] = truth(rows.period[rows.wave == wave], wave, kind)
    off = rows.velocity.to_numpy() - true
    return off / true, off / rows.uncertainty.to_numpy()


# ----------------------------------------------------------------- earthquakes


@pytest.fixture(scope="module")
def earthquakes(model):
    """Noisy seismograms of two depths and three mechanisms at four stations:
    the spool, the events (by the centroid's times) and the stations."""
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A", "B", "C", "D"],
            "latitude": [0.0, 0.0, -400e3 / DEGREE, 0.0],
            "longitude": np.array([200e3, 400e3, 0.0, -600e3]) / DEGREE,
            "elevation": 0.0,
        }
    )
    stations["latitude"] /= 0.99330562  # a degree along a meridian is shorter there
    store = greens.hspec96.compute(
        model,
        source_depths=[6e3, 18e3],
        distances=[200e3, 400e3, 600e3],
        sampling_rate=1.0,
        duration=500.0,
        max_frequency=0.2,
    )
    rng, patches, events = np.random.default_rng(3), [], []
    mechanisms = (20.0, 80.0, 10.0), (110.0, 45.0, 90.0), (65.0, 60.0, -120.0)
    for k, (depth, plane) in enumerate((d, m) for d in (6e3, 18e3) for m in mechanisms):
        begin = ORIGIN + np.timedelta64(k, "h")
        moment = double_couple_tensor(*plane, 1e17)
        source = greens.source(
            0.0, 0.0, depth, begin, moment_tensor=moment,
            source_time_function="triangle", duration=8.0,
        )  # fmt: skip
        for p in greens.seismograms(store, source, stations, components="ZRT"):
            quiet = np.zeros((p.shape[0], 500))
            x = p.data - p.data[:, :1]
            x = noisy(np.hstack([quiet, x]), 0.002, rng)
            start = p.get_array("time")[0] - np.timedelta64(500, "s")
            patches.append(
                seis.Patch.from_timeseries(
                    x, start=start, step=1.0, channel=p.get_array("seed_id").tolist()
                )
            )
        events.append((f"event {k}", begin + np.timedelta64(4, "s"), 0.0, 0.0, depth))
    columns = ["event_id", "time", "latitude", "longitude", "depth"]
    return seis.Spool(patches), pd.DataFrame(events, columns=columns), stations


@pytest.fixture(scope="module")
def measured(earthquakes):
    """The curves of all of them, both waves."""
    spool, events, stations = earthquakes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        return pd.concat(
            surface.measure_dispersion(
                spool,
                PERIODS,
                catalog=T.EventTables(events=events),
                stations=stations,
                wave=wave,
            )
            for wave in ("rayleigh", "love")
        )


def test_curves_of_earthquakes_are_those_of_the_model(measured, truth):
    assert len(measured) > 200
    off, ratio = errors(measured, truth)
    assert np.median(np.abs(off)) < 0.01
    far = np.abs(off[measured.distance > 500e3])
    assert np.median(far) < 0.006
    # as sure as they say they are, for a source of any mechanism
    assert np.mean(np.abs(ratio) < 1.0) > 0.7
    assert np.mean(np.abs(ratio) < 2.0) > 0.9


def test_from_seismograms_to_the_model(measured, model):
    """Both waves at one distance, inverted from layers 6 % too fast."""
    curves = measured[measured.distance > 500e3]
    start = model.assign(vs=1.06 * model.vs)
    found, _ = surface.invert_dispersion(curves, start, vs_uncertainty=300.0)
    # the crust, which these periods see
    np.testing.assert_allclose(found.vs.values[:4], model.vs.values[:4], rtol=0.025)


def test_what_is_measured_does_not_depend_on_the_order(earthquakes, measured):
    spool, events, stations = earthquakes
    parts = [
        p.select(seed_id=[i]) for p in spool for i in p.get_array("seed_id").tolist()
    ]
    other = T.EventTables(events=events[::-1].reset_index(drop=True))
    with pytest.warns(sw.PeriodSkippedWarning):
        got = surface.measure_dispersion(
            seis.Spool(parts[::-1]),
            PERIODS[::-1],
            catalog=other,
            stations=stations[::-1],
        )
    by = ["event_id", "seed_id", "period"]
    want = measured[measured.wave == "rayleigh"]
    got, want = (d.sort_values(by).reset_index(drop=True) for d in (got, want))
    pd.testing.assert_frame_equal(
        got.drop(columns="record"), want.drop(columns="record")
    )


def test_one_record_of_many_events(earthquakes, measured):
    """A continuous record is measured for each event whose waves it holds."""
    spool, events, stations = earthquakes
    pieces = [p.select(seed_id=["XX.D..XXZ"]) for p in spool]
    pieces = [p for p in pieces if p.shape[0]][:3]  # (of one depth, so one lead)
    starts = [p.get_array("time")[0] for p in pieces]
    at = [int((t - starts[0]) / np.timedelta64(1, "s")) for t in starts]
    x = np.zeros(at[-1] + pieces[-1].shape[1])
    for first, p in zip(at, pieces, strict=True):
        x[first : first + p.shape[1]] = p.data[0]
    whole = seis.Patch.from_timeseries(
        x, start=starts[0], step=1.0, channel="XX.D..XXZ"
    )
    late = pd.DataFrame({"event_id": ["late", "nowhere"], "latitude": [0.0, np.nan]})
    late = late.assign(time=events.time[0] + np.timedelta64(2, "D"), longitude=0.0)
    more = T.EventTables(events=pd.concat([events[:3], late], ignore_index=True))
    with pytest.warns() as caught:
        got = surface.measure_dispersion(
            whole, PERIODS, catalog=more, stations=stations
        )
    texts = [str(w.message) for w in caught if w.category is sw.EventSkippedWarning]
    assert len(texts) == 2
    assert "without a reference origin" in texts[0] and "nowhere" in texts[0]
    assert "surface waves no record holds" in texts[1] and "late" in texts[1]
    want = measured[(measured.seed_id == "XX.D..XXZ") & (measured.wave == "rayleigh")]
    want = want[want.event_id.isin(events.event_id[:3])]
    np.testing.assert_allclose(got.velocity, want.velocity, rtol=1e-6)
    assert got.event_id.tolist() == want.event_id.tolist()


def test_a_real_earthquake():
    """The curves of the 2011 Mineral, Virginia, earthquake (Mw 5.8) at COWI,
    Wisconsin, 1300 km away, against those of a published model of the region:
    CUS of Herrmann and others (2011), which is not that of this path. Of nine
    stations tried, this is one of those that fit best."""
    files = Path(__file__).parents[2] / "docs/user_guide/data/surface"
    inventory = seis.read_inventory(files / "US.COWI.xml")
    records = seis.spool(files / "US.COWI.mseed")
    records = seis.Spool([p.remove_response(inventory, "VEL") for p in records])
    event = {"latitude": 37.9097, "longitude": -77.9363}
    station = core.channel_table(inventory).iloc[0]
    distance, _, back = gps2dist_azimuth(
        *event.values(), station.latitude, station.longitude
    )
    records = wf.rotate(records, "->ZNE", inventory=inventory)
    records = wf.rotate(records, "NE->RT", back_azimuth=float(back))
    periods = np.array([8.0, 10.0, 12.5, 15.0, 18.0, 22.0, 27.0, 33.0, 40.0])
    rows = [
        (0.0, 5000.0, 2890.0, 2500.0),
        (1000.0, 6100.0, 3520.0, 2730.0),
        (10000.0, 6400.0, 3700.0, 2820.0),
        (20000.0, 6700.0, 3870.0, 2902.0),
        (40000.0, 8150.0, 4700.0, 3364.0),
    ]
    region = pd.DataFrame(rows, columns=["top", "vp", "vs", "density"])
    call = {"distance": float(distance), "origin_time": "2011-08-23T17:51:04.25"}
    for wave, code in (("rayleigh", "Z"), ("love", "T")):
        got = surface.measure_dispersion(records, periods, wave=wave, **call)
        assert set(got.seed_id) == {f"US.COWI.00.LH{code}"}
        assert got.period.tolist() == periods.tolist()
        off = got.velocity / curve(region, periods, "group", wave=wave) - 1.0
        assert np.abs(off).max() < 0.04 and np.abs(off).median() < 0.015


# ------------------------------------------------------------------ correlations


@pytest.fixture(scope="module")
def noise(truth):
    """Six days at three stations on a line: 500 sources all around them, one
    after the other, and noise of the stations' own. Patches of vertical and of
    transverse channels."""
    rng = np.random.default_rng(11)
    n, count, position = 1100, 500, np.array([-200e3, 0.0, 250e3])
    f = np.fft.rfftfreq(n, 1.0)
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    use = np.flatnonzero(band)
    azimuth = 2.0 * np.pi * np.arange(count) / count
    patches = []
    for wave, code in (("rayleigh", "Z"), ("love", "T")):
        k = 2.0 * np.pi * f[use] / truth(1.0 / f[use], wave, "phase")
        middle = np.exp(-1j * np.pi * f[use] * n)  # of the time each source has
        spectra = np.zeros((3, count, len(f)), complex)
        for s, x in enumerate(position):
            later = -np.cos(azimuth)[:, None] * x
            spectra[s][:, use] = band[use] * middle * np.exp(-1j * k * later)
        x = np.fft.irfft(spectra, n).reshape(3, -1)
        x = noisy(x, 0.05, rng)
        ids = [f"XX.{s}..HH{code}" for s in "ABC"]
        patches.append(
            seis.Patch.from_timeseries(x, start=ORIGIN, step=1.0, channel=ids)
        )
    stations = pd.DataFrame({"network": "XX", "station": ["A", "B", "C"]})
    stations = stations.assign(latitude=0.0, longitude=position / DEGREE, elevation=0.0)
    return patches, stations


@pytest.mark.parametrize("wave", ["rayleigh", "love"])
def test_curves_of_noise_are_those_of_the_model(noise, model, truth, wave):
    patches, stations = noise
    # every channel with every other: each pair twice, and each with itself
    pairs = [p.correlate(seed_id=None) for p in patches]
    with pytest.warns(sw.PeriodSkippedWarning, match="min_wavelengths"):
        got = surface.measure_dispersion(
            pairs, PERIODS, stations=stations, wave=wave, velocity_model=model
        )
    ends = got[["source_seed_id", "seed_id", "distance"]].drop_duplicates()
    assert len(ends) == 3
    assert ends.distance.sort_values().tolist() == pytest.approx([200e3, 250e3, 450e3])
    assert (got.event_id == "").all() and (got["mode"] == 0).all()
    group, phase = (got[got.velocity_type == k] for k in ("group", "phase"))
    assert len(group) == len(phase) > 18
    assert group.cycles_from_reference.isna().all()
    assert np.abs(phase.cycles_from_reference).max() < 0.25
    for kind, most in (("group", 0.05), ("phase", 0.01)):
        off, ratio = errors(got, truth, kind)
        assert np.median(np.abs(off)) < most / 4 and np.abs(off).max() < 1.5 * most
        assert np.sqrt(np.mean(ratio**2)) < 2.5
    # what goes in goes to the inversion
    start = model.assign(vs=model.vs * 1.03)
    found, _ = surface.invert_dispersion(got, start, vs_uncertainty=200.0)
    assert np.abs(found.vs / model.vs - 1.0).values[1:4].max() < 0.03


def test_one_source_and_distances(noise, truth):
    """The correlations with one station, and distances instead of positions."""
    (vertical, _), stations = noise
    one = vertical.correlate(seed_id="XX.A..HHZ")
    by_position = surface.measure_dispersion(one, PERIODS[:5], stations=stations)
    assert set(by_position.source_seed_id) == {"XX.A..HHZ"}
    assert by_position.seed_id.unique().tolist() == ["XX.B..HHZ", "XX.C..HHZ"]
    far = [0.0, 200e3, 450e3]
    with pytest.warns(sw.PeriodSkippedWarning, match="XX.A..HHZ"):
        by_distance = surface.measure_dispersion(one, PERIODS[:5], distance=far)
    np.testing.assert_allclose(by_distance.velocity, by_position.velocity, rtol=1e-5)


@pytest.mark.parametrize("share, least", [(0.03, 1000), (0.25, 500)])
def test_the_stated_uncertainty_is_the_scatter(model, truth, share, least):
    """Of many noisy records of one wave: group and phase velocities."""
    rng, distance = np.random.default_rng(5), 400e3
    x = np.stack([noisy(pulse(truth, distance), share, rng) for _ in range(150)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        got = surface.measure_dispersion(
            correlations(x), PERIODS, distance=distance, velocity_model=model
        )
    for kind in ("group", "phase"):
        _, ratio = errors(got, truth, kind)
        assert len(ratio) > least
        assert 0.7 < np.sqrt(np.mean(ratio**2)) < 1.3
        assert np.mean(np.abs(ratio) < 2.0) > 0.9


def test_one_side_of_a_correlation(truth):
    """Without the other side: as it is, with the same result."""
    x = pulse(truth, 400e3)
    both = surface.measure_dispersion(correlations(x), PERIODS, distance=400e3)
    half = correlations(x[1000:], first=-24)
    one = surface.measure_dispersion(half, PERIODS, distance=400e3)
    np.testing.assert_allclose(one.velocity, both.velocity, rtol=2e-3)
    after = correlations(x[1034:], first=10)
    one = surface.measure_dispersion(after, PERIODS, distance=400e3)
    np.testing.assert_allclose(one.velocity, both.velocity, rtol=5e-3)


def test_the_other_side_alone(truth):
    """Which side of a correlation there is makes no difference."""
    x, periods = pulse(truth, 400e3)[1:], PERIODS[:-1]  # (as much at both sides)
    call = {"periods": periods, "distance": 400e3}
    for lag in (0, 24):
        after = correlations(x[1023 + lag :], first=lag)
        before = correlations(x[: 1024 - lag], first=-1023)
        after, before = (surface.measure_dispersion(p, **call) for p in (after, before))
        assert after.period.tolist() == periods.tolist()
        pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize("side", [1, -1])
def test_a_short_other_side_costs_no_noise(truth, side):
    """Where the other side holds the wave only just, there is as much noise to
    compare with as where it just doesn't."""
    x, periods = pulse(truth, 400e3), PERIODS[:-1]
    x = noisy(x, 0.01, np.random.default_rng(3))
    curves = []
    for reach in (199, 201):  # (the slowest wave arrives after 200 s)
        part = x[1024 - reach :] if side == 1 else x[: 1024 + reach + 1]
        waves = correlations(part, first=-reach if side == 1 else -1024)
        curves.append(surface.measure_dispersion(waves, periods, distance=400e3))
        assert curves[-1].period.tolist() == periods.tolist()
        assert (np.abs(errors(curves[-1], truth)[1]) < 3.0).all()
    one, two = curves
    np.testing.assert_allclose(two.velocity, one.velocity, rtol=0.02)


@pytest.mark.parametrize("ids_alone", [True, False])
def test_each_wave_on_its_own_channels(truth, ids_alone):
    """By the codes, or by the ids of a patch without any."""
    ids = ["XX.A..HHZ", "XX.B..HHT", "XX.C..HHR"]
    x, call = np.stack([pulse(truth, 400e3)] * 3), {"distance": 400e3}
    if ids_alone:
        coords = {"seed_id": ids, "lag_time": np.arange(-1024.0, 1024.0)}
        waves = seis.Patch(x, coords, ("seed_id", "lag_time"))
    else:
        waves = record(x, start=-1024, channel=ids)
        call["origin_time"] = ORIGIN
    for k, wave in enumerate(("rayleigh", "love")):
        got = surface.measure_dispersion(waves, PERIODS[:-1], wave=wave, **call)
        assert set(got.seed_id) == {ids[k]} and set(got.record) == {k}


def cycles_warned(waves, periods, reference, distance) -> tuple[pd.DataFrame, bool]:
    """The phase velocities, and whether their number of cycles is in doubt."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = surface.measure_dispersion(
            waves, periods, distance=distance, velocity_model=reference
        )
    assert {w.category for w in caught} <= {sw.CycleSkippingWarning}
    phase = got[got.velocity_type == "phase"]
    assert len(phase) == len(periods)
    assert got.cycles_settled[got.velocity_type == "group"].all()
    assert (phase.cycles_settled == (not caught)).all()
    assert all("cycles_settled is False" in str(w.message) for w in caught)
    return phase, bool(caught)


@pytest.mark.parametrize(
    "factor, doubt",
    [(0.90, True), (0.92, True), (0.95, True), (0.98, False), (1.0, False),
     (1.02, False), (1.08, True), (1.12, True)],
)  # fmt: skip
def test_the_whole_curve_tells_the_cycle(model, truth, factor, doubt):
    """At 12 s the stations are 10 wavelengths apart. With a model 8 to 10 % too
    slow the next cycle is nearer there, but at 5 s it is not."""
    x = noisy(pulse(truth, 400e3), 0.01, np.random.default_rng(2))
    reference = model.assign(vs=factor * model.vs)
    got, warned = cycles_warned(
        correlations(x), np.geomspace(5.0, 12.0, 8), reference, 400e3
    )
    assert np.abs(errors(got, truth, "phase")[0]).max() < 5e-3
    assert warned == doubt


@pytest.mark.parametrize("factor", [0.90, 0.92, 1.08])
def test_the_best_cycle_can_suit_no_single_period(factor):
    """In a half-space all velocities are off alike, so over 34 to 51 wavelengths
    the right number is up to 6 cycles from the reference at each period, and
    another one fits nearly as well."""
    whole, off = (
        velocity.layered_model([0.0], [5500.0 * f], [3200.0 * f], density=[2700.0])
        for f in (1.0, factor)
    )
    true = curve(whole, [7.5], "phase", wave="rayleigh")[0]
    waves = correlations(pulse(lambda periods, *_: true, 900e3))
    got, warned = cycles_warned(waves, [6.0, 7.5, 9.0], off, 900e3)
    np.testing.assert_allclose(got.velocity, true, rtol=1e-3)
    assert warned and got.cycles_from_reference.abs().min() > 2


@pytest.mark.parametrize("factor", [0.97, 1.0, 1.08])
def test_one_period_tells_the_cycle_of_near_stations_only(model, truth, factor):
    """At 10 wavelengths no model is good enough to be sure, at 5 each of these."""
    reference = model.assign(vs=factor * model.vs)
    for distance, doubt in ((400e3, True), (200e3, False)):
        waves = correlations(pulse(truth, distance))
        got, warned = cycles_warned(waves, [12.0], reference, distance)
        assert warned == doubt
        assert warned or np.abs(errors(got, truth, "phase")[0]).max() < 5e-3


def test_a_wrong_cycle_is_said(model, truth):
    """Models whose layers are 5 % off at random: nearly all curves have the right
    number of cycles, and the others a warning."""
    rng, right, silent = np.random.default_rng(4), [], []
    for _ in range(100):
        distance = rng.uniform(250e3, 700e3)
        off = np.exp(0.05 * rng.normal(size=len(model)))
        periods = np.geomspace(5.0, 15.0, 6)
        waves = correlations(noisy(pulse(truth, distance), 0.03, rng))
        got, warned = cycles_warned(
            waves, periods, model.assign(vs=off * model.vs), distance
        )
        right.append(np.abs(errors(got, truth, "phase")[0]).max() < 0.01)
        silent.append(not warned)
    right, silent = np.array(right), np.array(silent)
    assert right.mean() >= 0.85 and silent.mean() >= 0.5
    assert (silent & ~right).sum() <= 2


def test_an_earthquake_in_line_with_two_stations(model, truth):
    """Its correlation has no phase of its own: with 0 the velocities are right,
    with that of noise too low by an eighth of a wavelength over the distance.
    The group velocities do not depend on it."""
    waves = correlations(pulse(truth, 200e3, ahead=0.0))
    periods = np.geomspace(6.0, 15.0, 6)
    given = dict(distance=200e3, velocity_model=model)
    right = surface.measure_dispersion(waves, periods, source_phase=0.0, **given)
    assert np.abs(errors(right, truth, "phase")[0]).max() < 3e-3
    noise = surface.measure_dispersion(waves, periods, **given)
    low, _ = errors(noise, truth, "phase")
    wave = periods * truth(periods, kind="phase")
    np.testing.assert_allclose(low, -wave / 200e3 / 8, atol=3e-3)
    group = [table.query("velocity_type == 'group'") for table in (right, noise)]
    pd.testing.assert_frame_equal(*group)
    with pytest.raises(ValueError, match="source_phase: must be finite"):
        surface.measure_dispersion(waves, periods, source_phase=np.nan, **given)


def test_doubtful_curves_are_left_out_by_their_column(model, truth):
    """Of two pairs of stations in one call, the model settles that of the
    nearer one: the column holds for each curve by itself."""
    x = np.stack([pulse(truth, r) for r in (200e3, 400e3)])
    with pytest.warns(sw.CycleSkippingWarning, match="1 curve.*: XX.S1..HHZ"):
        got = surface.measure_dispersion(
            correlations(x), [12.0], distance=[200e3, 400e3], velocity_model=model
        )
    assert got.cycles_settled.dtype == bool
    kept = got.query("cycles_settled")
    assert kept.velocity_type.tolist() == ["group", "phase", "group"]
    assert kept.record.tolist() == [0, 0, 1]


# ------------------------------------------------------- what is not the wave


def record(x, *, start=0, channel="XX.S..HHZ", step=1.0):
    """A record that begins ``start`` seconds after the origin."""
    start = ORIGIN + np.timedelta64(start, "s")
    return seis.Patch.from_timeseries(x, start=start, step=step, channel=channel)


@pytest.mark.parametrize("distance, whole", [(1200e3, True), (500e3, False)])
def test_the_fundamental_mode_is_followed(truth, model, distance, whole):
    """Below 15 s a faster mode is five times larger. Far away the two are
    apart in time; nearer they overlap, and the curve ends where they do."""
    fine = np.geomspace(2.0, 200.0, 400)

    def first(periods, wave, kind):
        c = curve(model, fine, kind, wave=wave, mode=1)
        return np.interp(periods, fine[np.isfinite(c)], c[np.isfinite(c)])

    f = np.fft.rfftfreq(2048, 1.0)
    part = np.clip((f - 1 / 15) * 60, 0, 1)
    x = pulse(first, distance, first=-600, wave="love")
    x = 5.0 * np.fft.irfft(part * np.fft.rfft(x), 2048)
    x += pulse(truth, distance, first=-600, wave="love")
    call = {"distance": distance, "origin_time": ORIGIN, "wave": "love"}
    x = record(x, start=-600, channel="XX.S..HHT")
    with warnings.catch_warnings():
        warnings.simplefilter("error" if whole else "ignore", sw.SeisWarning)
        got = surface.measure_dispersion(x, PERIODS, **call)
    assert got.period.min() == (PERIODS[0] if whole else PERIODS[5])
    assert got.period.max() == PERIODS[-1]
    assert np.abs(errors(got, truth)[0]).max() < 0.005
    if not whole:
        return
    # the other one where it is asked for
    wanted = PERIODS[PERIODS < 11.0]
    near = (8.0, first(8.0, "love", "group"))
    got = surface.measure_dispersion(x, wanted, start=near, **call)
    np.testing.assert_allclose(got.velocity, first(wanted, "love", "group"), rtol=0.03)


def test_a_curve_ends_at_a_hole_of_the_spectrum(truth):
    """The source sends nothing at 14 s and turns its sign there."""
    f = np.fft.rfftfreq(2048, 1.0)
    x = pulse(truth, 800e3, first=-600)
    x = np.fft.irfft(np.fft.rfft(x) * np.tanh((f - 1 / 14) / 0.004), 2048)
    with pytest.warns(sw.PeriodSkippedWarning, match="beyond a jump") as caught:
        got = surface.measure_dispersion(
            record(x, start=-600), PERIODS, distance=800e3, origin_time=ORIGIN
        )
    n = int(re.match(r"\d+", str(caught[0].message)).group())
    assert n + len(got) == len(PERIODS) and 5 <= n <= 7
    assert got.period.min() > 14.0
    assert np.abs(errors(got, truth)[0]).max() < 0.03


def test_noise_has_no_curve():
    """Of 100 records of noise alone none gives a curve that goes on."""
    x = np.random.default_rng(8).normal(size=(100, 1800))
    ids = [f"XX.S{k}..HHZ" for k in range(100)]
    with pytest.warns(sw.PeriodSkippedWarning, match="min_snr"):
        got = surface.measure_dispersion(
            record(x, start=-600, channel=ids), PERIODS, distance=600e3,
            origin_time=ORIGIN,
        )  # fmt: skip
    assert len(got) <= 0.01 * len(PERIODS) * len(x)
    assert (got.snr < 7.0).all()


@pytest.mark.parametrize("lags", [False, True])
def test_the_time_that_a_record_must_reach(truth, lags):
    """The warning names it, and a record of that length has all periods."""
    x = noisy(pulse(truth, 500e3, first=0), 0.01, np.random.default_rng(6))
    periods = np.geomspace(10.0, 40.0, 5)

    def measured(until):
        if lags:
            waves, when = correlations(x[: until + 1], first=0), {}
        else:
            waves, when = record(x[: until + 1], start=0), {"origin_time": ORIGIN}
        return surface.measure_dispersion(waves, periods, distance=500e3, **when)

    named = "to 800 s " + ("of lag" if lags else "after the origin")
    with pytest.warns(sw.PeriodSkippedWarning, match=named):
        assert len(measured(650)) < 5
    assert len(measured(800)) == 5
    assert 800 < 500e3 / 2000 + 14 * 40  # (as the docstring has it)


def test_why_periods_and_records_are_left_out(truth):
    x = pulse(truth, 400e3, first=-600)
    call = {"distance": 400e3, "origin_time": ORIGIN}
    # nothing but the wave: no noise to compare it with
    with pytest.warns(sw.PeriodSkippedWarning, match="10 period.*give longer records"):
        got = surface.measure_dispersion(record(x[660:820], start=60), PERIODS, **call)
    assert got.empty and got.period.dtype == np.float64
    # records that miss a part of it, or are broken, or silent
    late, early = record(x[700:], start=100), record(x[:700], start=-600)
    broken = record(np.where(np.arange(2048) == 900, np.nan, x), start=-600)
    for bad, category, text in (
        (late, sw.MissingWaveformWarning, "1 record.*XX.S..HHZ"),
        (early, sw.MissingWaveformWarning, "end before the slowest"),
        (broken, sw.MissingWaveformWarning, "NaN or infinite"),
        (record(np.zeros(2048), start=-600), sw.PeriodSkippedWarning, "min_snr"),
    ):
        with pytest.warns(category, match=text):
            assert surface.measure_dispersion(bad, PERIODS, **call).empty
    # too near
    with pytest.warns(sw.PeriodSkippedWarning, match="wavelengths from the source"):
        got = surface.measure_dispersion(
            record(x, start=-600), PERIODS, **call, min_wavelengths=6.0
        )
    assert got.n_wavelengths.min() >= 6.0 and got.period.max() < 24.0
    assert surface.measure_dispersion(seis.Spool([]), PERIODS, **call).empty


def test_stations_without_coordinates(noise):
    (vertical, _), stations = noise
    pairs = vertical.correlate(seed_id=None)
    with pytest.warns() as caught:
        got = surface.measure_dispersion(pairs, PERIODS, stations=stations[1:])
    missing = [w for w in caught if w.category is sw.MissingStationWarning]
    assert len(missing) == 1 and "XX.A" in str(missing[0].message)
    assert set(got.source_seed_id) == {"XX.B..HHZ"}


def test_a_higher_min_snr_keeps_less(truth):
    """The curve holds while the wave is well above; at last one or two filters
    see it, which is no curve."""
    x = noisy(pulse(truth, 400e3, first=-600), 0.02, np.random.default_rng(1))
    call = {"distance": 400e3, "origin_time": ORIGIN}
    kept = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        thresholds = np.geomspace(5.0, 200.0, 60)
        for least in thresholds:
            got = surface.measure_dispersion(
                record(x, start=-600), PERIODS, **call, min_snr=least
            )
            assert (got.snr >= least).all()
            kept.append(len(got))
    assert min(np.array(kept)[thresholds < 15.0]) >= 8 and kept[-1] == 0


@settings(max_examples=150, deadline=None)
@given(
    x=st.lists(st.sampled_from([0.0, 1.0, -1.0, 1e-300, 1e30]), min_size=1).flatmap(
        lambda some: st.integers(2, 600).map(lambda n: np.resize(some, n))
    ),
    lags=st.booleans(),
    first=st.integers(-600, 0),
    distance=st.floats(0.0, 1e6),
    periods=st.lists(st.floats(2.5, 200.0), min_size=1, max_size=5),
    alpha=st.floats(10.0, 400.0),
    least=st.sampled_from([0.0, 1.0, 5.0]),
)
@example(  # (the products of these samples are 0)
    x=np.resize([0.0, 1e-300, 1e-300], 148),
    lags=False,
    first=-3,
    distance=67477.0,
    periods=[6.0, 11.0],
    alpha=10.0,
    least=0.0,
)
def test_any_record_has_a_sound_curve_or_none(
    x, lags, first, distance, periods, alpha, least
):
    if lags:
        waves, source = correlations(x, first=first), {"distance": distance}
        source["velocity_model"] = velocity.layered_model(
            [0.0, 3000.0], [4500.0, 6500.0], [2500.0, 3700.0], density=[2400.0, 2800.0]
        )
    else:
        waves = record(x, start=first)
        source = {"distance": distance, "origin_time": ORIGIN}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", sw.SkippedWarning)
        warnings.simplefilter("ignore", sw.CycleSkippingWarning)
        try:
            got = surface.measure_dispersion(
                waves, periods, **source, alpha=alpha, min_snr=least, min_wavelengths=0
            )
        except ValueError as e:  # a period too short for the filter
            assert "periods: " in str(e)
            return
    assert (np.isfinite(got.uncertainty) & (got.uncertainty >= 0.0)).all()
    assert (np.isfinite(got.velocity) & (got.velocity > 0.0)).all()
    got = got[got.velocity_type == "group"]
    # only the correction for the filter's width leads out of the range searched
    beyond = got.velocity - got.velocity.clip(2000.0, 5000.0)
    assert (beyond.abs() <= 2.0 * got.uncertainty).all()


# ---------------------------------------------------------------------- energy


def test_the_energy_shows_the_curve(truth):
    x = np.stack([pulse(truth, d, first=-600) for d in (500e3, 800e3)])
    waves = record(x, start=-600, channel=["XX.A..HHZ", "XX.B..HHZ"])
    call = {"distance": [500e3, 800e3], "origin_time": ORIGIN}
    velocity = np.arange(2000.0, 5000.0, 10.0)
    energy = surface.dispersion_energy(waves, PERIODS[::-1], velocity, **call)
    assert energy.dims == ("record", "period", "velocity")
    assert energy.shape == (2, len(PERIODS), len(velocity))
    np.testing.assert_allclose(energy.get_array("period"), PERIODS)
    assert energy.get_array("seed_id").tolist() == ["XX.A..HHZ", "XX.B..HHZ"]
    assert energy.get_array("distance").tolist() == [500e3, 800e3]
    ridge = velocity[energy.data.argmax(axis=2)]
    curves = surface.measure_dispersion(waves, PERIODS, **call)
    measured = curves.velocity.to_numpy().reshape(2, -1)
    np.testing.assert_allclose(ridge, measured, rtol=0.02)
    # the envelope of a wave alone is as large as the wave
    whole = surface.dispersion_energy(waves, [15.0], velocity, **call, alpha=10.0)
    assert 0.2 < whole.data.max() / np.abs(x).max() < 1.0
    with pytest.warns(sw.MissingWaveformWarning):
        none = surface.dispersion_energy(waves, PERIODS, [100.0, 5000.0], **call)
    assert none.shape == (0, len(PERIODS), 2)


def test_a_record_has_one_number(earthquakes, truth):
    """In the curves and in the energy, whatever either leaves out."""
    x = pulse(truth, 400e3, first=-600)
    broken = np.where(np.arange(2048) == 900, np.nan, x)
    waves = [
        record(broken, start=-600, channel="XX.A..HHZ"),
        record(x[:750], start=-600, channel="XX.B..HHZ"),  # (to 2700 m/s)
        record(x, start=-600, channel="XX.C..HHZ"),
    ]
    call = {"distance": 400e3, "origin_time": ORIGIN}
    with pytest.warns(sw.MissingWaveformWarning):
        curves = surface.measure_dispersion(waves, PERIODS[:-1], **call)
        energy = surface.dispersion_energy(waves, PERIODS, [3000.0, 4000.0], **call)
    assert set(curves.record) == {2}
    assert energy.get_array("record").tolist() == [1, 2]
    assert energy.get_array("seed_id").tolist() == ["XX.B..HHZ", "XX.C..HHZ"]

    # of a catalog, a number for each event and channel
    spool, events, stations = earthquakes
    call = {"catalog": T.EventTables(events=events), "stations": stations}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        curves = surface.measure_dispersion(spool, PERIODS, **call)
    energy = surface.dispersion_energy(spool, PERIODS[:2], [2500.0, 4500.0], **call)
    names = {k: energy.get_array(k).tolist() for k in ("event_id", "seed_id")}
    of = pd.DataFrame(names, index=energy.get_array("record"))
    assert of.index.is_unique and len(of) == 24
    for k in names:
        assert of.loc[curves.record, k].tolist() == curves[k].tolist()


# ----------------------------------------------------------------------- input


def test_bad_input_is_a_value_error(noise, model, truth):
    (vertical, _), stations = noise
    dated = record(pulse(truth, 400e3, first=-600), start=-600)
    lags = vertical.correlate(seed_id="XX.A..HHZ")
    bare = correlations(pulse(truth, 400e3))
    here = {"distance": 400e3, "origin_time": ORIGIN}
    events = T.EventTables(events=pd.DataFrame({"event_id": ["a"], "time": [ORIGIN]}))

    def refuses(match, waveforms=dated, periods=PERIODS, **keywords):
        with pytest.raises(ValueError, match=match):
            surface.measure_dispersion(waveforms, periods, **keywords)

    for periods in ([], [0.0], [np.nan], [[5.0]], [-1.0, 5.0]):
        refuses("^periods.*: must be", periods=periods, **here)
    refuses("^periods: records with a sample every 1 s", periods=[2.0], **here)
    refuses("^wave: must be", wave="P", **here)
    refuses("^alpha: ", alpha=5.0, **here)
    refuses("^min_snr: must be finite and not", min_snr=-1.0, **here)
    refuses("^min_velocity: must be below", min_velocity=6000.0, **here)
    refuses(r"^start\[1\]: must be finite", start=(10.0, -1.0), **here)
    refuses("^start: must be a period and", start=(10.0,), **here)
    refuses("^start: its period must be within", start=(100.0, 3e3), **here)
    refuses("^say where the sources are")
    refuses("^say where the sources are", stations=stations)
    refuses("^say where the sources are", catalog=events, **here)
    refuses("^say where the sources are", lags, stations=stations, distance=1e5)
    refuses("^origin_time: ", distance=4e5)
    refuses("^origin_time: ", lags, stations=stations, origin_time=ORIGIN)
    refuses("^distance: must be one number", distance=[1.0, 2.0], origin_time=ORIGIN)
    refuses("^distance: must be finite", distance=-1.0, origin_time=ORIGIN)
    refuses("^waveforms: some have dates", [dated, bare], distance=4e5)
    refuses("^waveforms: no channel code ends in T", wave="love", **here)
    refuses("^waveforms: correlations without", bare, stations=stations)
    refuses("^velocity_model: phase velocities", velocity_model=model, **here)
    rock = velocity.layered_model([0.0], [6000.0], [3500.0], density=[2700.0])
    nothing = {"distance": 4e5, "wave": "love", "velocity_model": rock}
    unnamed = seis.Patch(bare.data, {"lag_time": bare.get_array("lag_time")}, bare.dims)
    refuses("^velocity_model: has no love wave", unnamed, **nothing)
    for velocities in ([3000.0], [3000.0, 2000.0], [0.0, 2000.0]):
        with pytest.raises(ValueError, match=r"^velocities"):
            surface.dispersion_energy(dated, PERIODS, velocities, **here)
