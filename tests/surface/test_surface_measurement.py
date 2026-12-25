"""
`seis.surface.measure_dispersion()` and `dispersion_energy()` against known
truth: seismograms of `seis.synthetic.hspec96` and correlations of noise sources in
models whose dispersion `seis.surface.dispersion()` computes. The comparison with
sacmft96 is in ``tests/oracle_tests/test_surface.py``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.special import jv
from surface_helpers import correlations, curve, pulse

import seis
import seis.warnings as sw
import seis.waveform as wf
from seis import LayeredModel, core, surface, synthetic
from seis.core import earth
from seis.core import tables as T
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
    vp = earth.vp_from_vs(vs)
    return LayeredModel(
        depth_min=[0.0, 3000.0, 10000.0, 20000.0, 35000.0, 80000.0],
        vp=vp, vs=vs, density=earth.density_from_vp(vp), qp=1e5, qs=1e5,
    )  # fmt: skip


@pytest.fixture(scope="module")
def vs(model):
    return model.to_frame().vs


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


def record(x, *, start=0, channel="XX.S..HHZ", step=1.0):
    """A record that begins ``start`` seconds after the origin."""
    start = ORIGIN + np.timedelta64(start, "s")
    return seis.Patch.from_timeseries(x, start=start, step=step, channel=channel)


def event_at(**distances) -> dict:
    """An earthquake at ORIGIN and the stations of these names so far (m) east."""
    event = {"event_id": ["a"], "time": [ORIGIN], "latitude": 0.0, "longitude": 0.0}
    stations = pd.DataFrame({"network": "XX", "station": list(distances)})
    east = np.array(list(distances.values())) / DEGREE
    return {
        "catalog": T.EventTables(events=pd.DataFrame(event)),
        "stations": stations.assign(latitude=0.0, longitude=east, elevation=0.0),
    }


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
    store = synthetic.hspec96.compute(
        model.to_frame().rename(columns={"depth_min": "depth"}),
        source_depths=[6e3, 18e3],
        distances=[200e3, 400e3, 600e3],
        sampling_rate=1.0,
        duration=480.0,
        frequency_max=0.2,
    )
    rng, patches, events = np.random.default_rng(3), [], []
    mechanisms = (20.0, 80.0, 10.0), (110.0, 45.0, 90.0), (65.0, 60.0, -120.0)
    for k, (depth, plane) in enumerate((d, m) for d in (6e3, 18e3) for m in mechanisms):
        begin = ORIGIN + np.timedelta64(k, "h")
        moment = double_couple_tensor(*plane, 1e17)
        source = synthetic.source(
            0.0, 0.0, depth, begin, moment_tensor=moment,
            source_time_function="triangle", duration=8.0,
        )  # fmt: skip
        for p in synthetic.seismograms(store, source, stations, components="ZRT"):
            # (with 500 s before it, and enough after it to tell the noise)
            x = np.pad(p.data - p.data[:, :1], ((0, 0), (500, 700)), mode="edge")
            x = noisy(x, 0.002, rng)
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


def test_from_seismograms_to_the_model(measured, model, vs):
    """Both waves at one distance, inverted from layers 6 % too fast."""
    curves = measured[measured.distance > 500e3]
    start = model.replace(vs=1.06 * vs)
    found = surface.invert_dispersion(curves, start, vs_uncertainty=300.0).layers
    # the crust, which these periods see
    np.testing.assert_allclose(found.vs.values[:4], vs.values[:4], rtol=0.025)


def test_what_is_measured_does_not_depend_on_the_order(earthquakes, measured):
    spool, events, stations = earthquakes
    parts = [
        p.select(seed_id=[i]) for p in spool for i in p.get_array("seed_id").tolist()
    ]
    other = T.EventTables(events=events[::-1].reset_index(drop=True))
    got = surface.measure_dispersion(
        seis.Spool(parts[::-1]), PERIODS[::-1], catalog=other, stations=stations[::-1]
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


@pytest.mark.parametrize("later, size", [(30, 0.0), (90, 0.5)])
def test_one_wave_of_two_events_is_named(truth, later, size):
    """A second event 30 s later, whose waves the record doesn't show: that of the
    first is measured for both. With a wave of its own, 90 s later, each has the
    right one, though the first event's window holds both."""
    x = pulse(truth, 400e3, first=-600)
    call = event_at(S=400e3)
    time = ORIGIN + np.array([0, later], "timedelta64[s]")
    events = pd.DataFrame({"event_id": ["a", "b"], "time": time})
    call["catalog"] = {"events": events.assign(latitude=0.0, longitude=0.0)}
    x = record(x + size * np.roll(x, later), start=-600)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        # (a period asked for twice is no second event)
        got = surface.measure_dispersion(x, [*PERIODS, 10.0, 10.0], **call)
    first, second = (errors(got[got.event_id == e], truth)[0] for e in "ab")
    assert len(first) > 5 and np.abs(first).max() < 0.02
    if size:
        assert not said
        assert len(second) > 5 and np.abs(second).max() < 0.02
    else:
        assert len(second) > 5 and second.min() > 0.2
        assert [w.category for w in said] == [sw.PoorFitWarning]
        assert str(said[0].message).startswith("1 record(s) whose wave is measured for")
        assert str(said[0].message).endswith(": XX.S..HHZ (a, b)")


def test_a_real_earthquake():
    """The curves of the 2011 Mineral, Virginia, earthquake (Mw 5.8) at COWI,
    Wisconsin, 1300 km away, against those of a published model of the region:
    CUS of Herrmann and others (2011), which is not that of this path. Of nine
    stations tried, this is one of those that fit best."""
    files = Path(__file__).parents[2] / "docs/user_guide/data/surface"
    inventory = seis.read_inventory(files / "US.COWI.xml")
    records = seis.spool(files / "US.COWI.mseed")
    records = seis.Spool([p.remove_response(inventory, "VEL") for p in records])
    event = {"event_id": "Mineral", "time": "2011-08-23T17:51:04.25"}
    event |= {"latitude": 37.9097, "longitude": -77.9363}
    station = core.channel_table(inventory).iloc[0]
    _, _, back = gps2dist_azimuth(
        event["latitude"], event["longitude"], station.latitude, station.longitude
    )
    records = wf.rotate(records, "->ZNE", stations=inventory)
    records = wf.rotate(records, "NE->RT", back_azimuth=float(back))
    periods = np.array([8.0, 10.0, 12.5, 15.0, 18.0, 22.0, 27.0, 33.0, 40.0])
    rows = [
        (0.0, 5000.0, 2890.0, 2500.0),
        (1000.0, 6100.0, 3520.0, 2730.0),
        (10000.0, 6400.0, 3700.0, 2820.0),
        (20000.0, 6700.0, 3870.0, 2902.0),
        (40000.0, 8150.0, 4700.0, 3364.0),
    ]
    region = pd.DataFrame(rows, columns=["depth_min", "vp", "vs", "density"])
    catalog = T.EventTables(events=pd.DataFrame([event]))
    call = {"catalog": catalog, "stations": inventory}
    for wave, code in (("rayleigh", "Z"), ("love", "T")):
        got = surface.measure_dispersion(records, periods, wave=wave, **call)
        assert set(got.seed_id) == {f"US.COWI.00.LH{code}"}
        assert got.period.tolist() == periods.tolist()
        off = got.velocity / curve(region, periods, "group", wave=wave) - 1.0
        assert np.abs(off).max() < 0.04 and np.abs(off).median() < 0.015


# ------------------------------------------------------------------ correlations


@pytest.fixture(scope="module")
def noise(truth):
    """Twelve days at three stations on a line: 1000 sources all around them, one
    after the other, and noise of the stations' own. Patches of vertical and of
    transverse channels."""
    rng = np.random.default_rng(11)
    n, count, position = 1100, 1000, np.array([-200e3, 0.0, 250e3])
    f = np.fft.rfftfreq(n, 1.0)
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    use = np.flatnonzero(band)
    azimuth = 2.0 * np.pi * np.arange(count) / count
    patches = []
    for wave, code in (("rayleigh", "Z"), ("love", "T")):
        k = 2.0 * np.pi * f[use] / truth(1.0 / f[use], wave, "phase")
        middle = np.exp(-1j * np.pi * f[use] * n)  # of the time each source has
        # a Love wave moves T by the cosine of its angle to the line
        size = np.cos(azimuth)[:, None] if wave == "love" else 1.0
        spectra = np.zeros((3, count, len(f)), complex)
        for s, x in enumerate(position):
            later = -np.cos(azimuth)[:, None] * x
            spectra[s][:, use] = size * band[use] * middle * np.exp(-1j * k * later)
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
def test_curves_of_noise_are_those_of_the_model(noise, model, vs, truth, wave):
    patches, stations = noise
    # every channel with every other: each pair twice, and each with itself
    pairs = [p.correlate(seed_id=None) for p in patches]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (each station with itself is no news)
        got = surface.measure_dispersion(
            pairs, PERIODS, stations=stations, wave=wave, velocity_model=model
        )
    ends = got[["source_seed_id", "seed_id", "distance"]].drop_duplicates()
    assert len(ends) == 3
    assert ends.distance.sort_values().tolist() == pytest.approx([200e3, 250e3, 450e3])
    assert (got.event_id == "").all() and (got["mode"] == 0).all()
    group, phase = (got[got.velocity_type == k] for k in ("group", "phase"))
    assert len(group) == len(phase) > 18
    for kind, most in (("group", 0.05), ("phase", 0.01)):
        off, ratio = errors(got, truth, kind)
        assert np.median(np.abs(off)) < most / 4 and np.abs(off).max() < 1.5 * most
        assert np.sqrt(np.mean(ratio**2)) < 2.5
    # what goes in goes to the inversion
    start = model.replace(vs=vs * 1.03)
    found = surface.invert_dispersion(got, start, vs_uncertainty=200.0).layers
    assert np.abs(found.vs / vs - 1.0).values[1:4].max() < 0.03


def test_one_source_and_distances(noise, truth):
    """The correlations with one station, and distances instead of positions."""
    (vertical, _), stations = noise
    one = vertical.correlate(seed_id="XX.A..HHZ")
    by_position = surface.measure_dispersion(one, PERIODS[:5], stations=stations)
    assert set(by_position.source_seed_id) == {"XX.A..HHZ"}
    assert by_position.seed_id.unique().tolist() == ["XX.B..HHZ", "XX.C..HHZ"]
    far = [0.0, 200e3, 450e3]
    by_distance = surface.measure_dispersion(one, PERIODS[:5], distance=far)
    np.testing.assert_allclose(by_distance.velocity, by_position.velocity, rtol=1e-5)


@pytest.mark.parametrize("share, least", [(0.03, 1000), (0.25, 500)])
def test_the_stated_uncertainty_is_the_scatter(model, truth, share, least):
    """Of many noisy records of one wave: group and phase velocities."""
    rng, distance = np.random.default_rng(5), 400e3
    x = np.stack([noisy(pulse(truth, distance), share, rng) for _ in range(150)])
    got = surface.measure_dispersion(
        correlations(x), PERIODS, distance=distance, velocity_model=model
    )
    for kind in ("group", "phase"):
        _, ratio = errors(got, truth, kind)
        assert len(ratio) > least
        assert 0.7 < np.sqrt(np.mean(ratio**2)) < 1.3
        assert np.mean(np.abs(ratio) < 2.0) > 0.88


@pytest.mark.parametrize("slope", [0.0, 900.0, -900.0])
@pytest.mark.parametrize("bend", [1500.0, -1500.0])
def test_the_width_of_the_filter_is_taken_out(slope, bend):
    """Of a wave whose arrival time is a parabola in frequency."""
    f, middle, distance = np.fft.rfftfreq(8192, 1.0), 2.0 * np.pi / 15.0, 1500e3
    w = 2.0 * np.pi * f - middle
    phase = 500.0 * w + slope * w**2 / 2.0 + bend * w**3 / 6.0
    band = np.clip((f - 0.01) * 100, 0, 1) * np.clip((0.3 - f) * 20, 0, 1)
    waves = correlations(np.fft.irfft(band * np.exp(-1j * phase)), first=0)
    got = surface.measure_dispersion(
        waves, PERIODS[2:7], distance=distance, velocity_min=1500.0, velocity_max=9000.0
    )
    w = 2.0 * np.pi / got.period - middle
    arrival = 500.0 + slope * w + bend * w**2 / 2.0
    assert len(got) == 5
    np.testing.assert_allclose(distance / got.velocity, arrival, rtol=0, atol=0.2)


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
        call = event_at(A=400e3, B=400e3, C=400e3)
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
    assert {w.category for w in caught} <= {sw.RiskySettingWarning}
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
def test_the_whole_curve_tells_the_cycle(model, vs, truth, factor, doubt):
    """At 12 s the stations are 10 wavelengths apart. With a model 8 to 10 % too
    slow the next cycle is nearer there, but at 5 s it is not."""
    x = noisy(pulse(truth, 400e3), 0.01, np.random.default_rng(2))
    reference = model.replace(vs=factor * vs)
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
        LayeredModel(depth_min=0.0, vp=5500.0 * f, vs=3200.0 * f, density=2700.0)
        for f in (1.0, factor)
    )
    true = curve(whole, [7.5], "phase", wave="rayleigh")[0]
    waves = correlations(pulse(lambda periods, *_: true, 900e3))
    got, warned = cycles_warned(waves, [6.0, 7.5, 9.0], off, 900e3)
    np.testing.assert_allclose(got.velocity, true, rtol=1e-3)
    cycles = 900e3 / got.period * (1.0 / (factor * true) - 1.0 / got.velocity)
    assert warned and cycles.abs().min() > 2


@pytest.mark.parametrize("factor", [0.97, 1.0, 1.08])
def test_one_period_tells_the_cycle_of_near_stations_only(model, vs, truth, factor):
    """At 10 wavelengths no model is good enough to be sure, at 5 each of these."""
    reference = model.replace(vs=factor * vs)
    for distance, doubt in ((400e3, True), (200e3, False)):
        waves = correlations(pulse(truth, distance))
        got, warned = cycles_warned(waves, [12.0], reference, distance)
        assert warned == doubt
        assert warned or np.abs(errors(got, truth, "phase")[0]).max() < 5e-3


def test_a_wrong_cycle_is_said(model, vs, truth):
    """Models whose layers are 5 % off at random: nearly all curves have the right
    number of cycles, and the others a warning."""
    rng, right, silent = np.random.default_rng(4), [], []
    for _ in range(100):
        distance = rng.uniform(250e3, 700e3)
        off = np.exp(0.05 * rng.normal(size=len(vs)))
        periods = np.geomspace(5.0, 15.0, 6)
        waves = correlations(noisy(pulse(truth, distance), 0.03, rng))
        got, warned = cycles_warned(
            waves, periods, model.replace(vs=off * vs), distance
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
    right = surface.measure_dispersion(
        waves, periods, settings={"source_phase": 0.0}, **given
    )
    assert np.abs(errors(right, truth, "phase")[0]).max() < 3e-3
    noise = surface.measure_dispersion(waves, periods, **given)
    low, _ = errors(noise, truth, "phase")
    wave = periods * truth(periods, kind="phase")
    np.testing.assert_allclose(low, -wave / 200e3 / 8, atol=3e-3)
    group = [table.query("velocity_type == 'group'") for table in (right, noise)]
    pd.testing.assert_frame_equal(*group)
    for phase, match in (
        (np.nan, "source_phase: must be finite"),
        (0.0, "'source_phase' has no effect without velocity_model"),
    ):
        with pytest.raises(ValueError, match=match):
            surface.measure_dispersion(
                waves, periods, settings={"source_phase": phase}, **given
            )
        given["velocity_model"] = None


@pytest.mark.parametrize(
    "wave, spectrum, phase",
    [
        ("rayleigh", lambda kr: jv(0, kr), {}),
        ("love", lambda kr: jv(0, kr) - jv(2, kr), {}),
        ("love", np.cos, {"source_phase": 0.0}),
    ],
)
def test_the_phase_of_each_correlation(model, truth, wave, spectrum, phase):
    """Of noise from everywhere the vertical channels record J0(kr) in common. A
    Love wave that crosses the line of the stations at an angle moves the
    transverse ones by its cosine, which makes J0 - J2: 1/kr ahead, 0.3 % of the
    velocity at three wavelengths. That of an earthquake in line is not ahead."""
    distance, f = 300e3, np.fft.rfftfreq(2048, 1.0)[1:]
    kr = 2.0 * np.pi * f * distance / truth(1.0 / f, wave, "phase")
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    x = np.roll(np.fft.irfft(np.r_[0.0, band * spectrum(kr)]), 1024)
    got = surface.measure_dispersion(
        correlations(x, channel="HHT" if wave == "love" else "HHZ"),
        PERIODS[:8],
        distance=distance,
        wave=wave,
        velocity_model=model,
        settings=phase,
    )
    off, _ = errors(got, truth, "phase")
    assert len(off) == 8 and np.abs(off).max() < 5e-4


def test_doubtful_curves_are_left_out_by_their_column(model, truth):
    """Of two pairs of stations in one call, the model settles that of the
    nearer one: the column holds for each curve by itself."""
    x = np.stack([pulse(truth, r) for r in (200e3, 400e3)])
    with pytest.warns(sw.RiskySettingWarning, match="1 curve.*: XX.S1..HHZ"):
        got = surface.measure_dispersion(
            correlations(x), [12.0], distance=[200e3, 400e3], velocity_model=model
        )
    assert got.cycles_settled.dtype == bool
    kept = got.query("cycles_settled")
    assert kept.velocity_type.tolist() == ["group", "phase", "group"]
    assert kept.record.tolist() == [0, 0, 1]


# ------------------------------------------------------- what is not the wave


@pytest.fixture(scope="module")
def first(model):
    """The velocities of the first higher mode at any periods."""
    fine = np.geomspace(2.0, 200.0, 400)

    def velocities(periods, wave, kind):
        c = curve(model, fine, kind, wave=wave, mode=1)
        return np.interp(periods, fine[np.isfinite(c)], c[np.isfinite(c)])

    return velocities


@pytest.mark.parametrize("distance, whole", [(1200e3, True), (500e3, False)])
def test_the_fundamental_mode_is_followed(truth, first, distance, whole):
    """Below 15 s a faster mode is five times larger. Far away the two are
    apart in time; nearer they overlap, and the curve ends where they do."""
    f = np.fft.rfftfreq(2048, 1.0)
    part = np.clip((f - 1 / 15) * 60, 0, 1)
    x = pulse(first, distance, first=-600, wave="love")
    x = 5.0 * np.fft.irfft(part * np.fft.rfft(x), 2048)
    x += pulse(truth, distance, first=-600, wave="love")
    call = event_at(S=distance) | {"wave": "love"}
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
    got = surface.measure_dispersion(x, wanted, guide=near, **call)
    np.testing.assert_allclose(got.velocity, first(wanted, "love", "group"), rtol=0.03)


def test_two_modes_at_once_are_the_reason(truth, first):
    """Of records without any noise, whatever the ``min_snr``."""
    x = sum(pulse(mode, 300e3, first=-600, wave="love") for mode in (truth, first))
    x = record(x, start=-600, channel="XX.S..HHT")
    call = event_at(S=300e3) | {"wave": "love", "min_snr": 0}
    with pytest.warns(sw.DataSkippedWarning) as said:
        assert surface.measure_dispersion(x, PERIODS[:3], **call).empty
    assert "3 beyond one whose envelope is not that of one wave" in str(said[0].message)


def test_a_curve_ends_at_a_hole_of_the_spectrum(truth):
    """The source sends nothing at 14 s and turns its sign there."""
    f = np.fft.rfftfreq(2048, 1.0)
    x = pulse(truth, 800e3, first=-600)
    x = np.fft.irfft(np.fft.rfft(x) * np.tanh((f - 1 / 14) / 0.004), 2048)
    got = surface.measure_dispersion(
        record(x, start=-600), PERIODS, **event_at(S=800e3)
    )
    assert 5 <= len(PERIODS) - len(got) <= 7
    assert got.period.min() > 14.0
    assert np.abs(errors(got, truth)[0]).max() < 0.03


def test_noise_has_no_curve():
    """Of 100 records of noise alone none gives a curve that goes on."""
    x = np.random.default_rng(8).normal(size=(100, 1800))
    names = [f"S{k}" for k in range(100)]
    waves = record(x, start=-600, channel=[f"XX.{name}..HHZ" for name in names])
    with pytest.warns(sw.DataSkippedWarning, match="min_snr"):
        got = surface.measure_dispersion(
            waves, PERIODS, **event_at(**dict.fromkeys(names, 600e3))
        )
    assert len(got) <= 0.01 * len(PERIODS) * len(x)
    assert (got.snr < 7.0).all()


@pytest.mark.parametrize("lags", [False, True])
def test_a_record_too_short_to_tell_the_noise(truth, lags):
    """It has no velocity, and the warning says what to do. With a ``min_snr`` of
    0 it has, whatever the longest period asked for: the ``snr`` is NaN, and the
    uncertainty leaves the noise out."""
    x = noisy(pulse(truth, 500e3, first=0), 0.01, np.random.default_rng(6))
    periods = np.geomspace(10.0, 40.0, 5)

    def measured(until, periods=periods, **kw):
        if lags:
            waves, where = correlations(x[: until + 1], first=0), {"distance": 500e3}
        else:
            waves, where = record(x[: until + 1], start=0), event_at(S=500e3)
        got = surface.measure_dispersion(waves, periods, **where, **kw)
        return got.set_index("period")

    whole, short = measured(810), measured(400, min_snr=0)
    assert 810 == 500e3 / 2000 + 14 * 40  # (as the docstring has it)
    assert len(whole) == len(short) == 5
    assert whole.snr.notna().all() and short.snr.isna().all()
    assert np.abs(short.velocity / whole.velocity - 1.0).max() < 0.02
    assert (short.uncertainty > 0).all()
    for few in (periods[:1], periods[:3]):
        assert measured(400, few, min_snr=0).index.tolist() == few.tolist()
    with pytest.warns(sw.DataSkippedWarning) as said:
        assert measured(400).empty
    assert str(said[0].message).startswith("none of 5 periods has a velocity: ")
    assert "5 with a record too short after the wave to" in str(said[0].message)
    # each period by itself: 550 s tell the noise at 20 s and less
    assert measured(550).index.tolist() == periods[:3].tolist()


def test_noise_alone_has_no_velocity():
    """Whether the record is long enough to tell it or not."""
    x = np.random.default_rng(0).normal(size=(20, 2001))
    for until in (350, 1000):
        waves = correlations(x[:, 1000 - until : 1001 + until])
        with pytest.warns(sw.DataSkippedWarning, match="none of 60 periods"):
            got = surface.measure_dispersion(waves, [6.0, 8.0, 10.0], distance=600e3)
        assert got.empty


def test_a_curve_starts_where_the_noise_is_known():
    """A pulse of 2 to 5 s in a record too short to tell the noise at 7 s and
    more, where the strongest maximum is noise."""
    t = np.arange(0, 180.25, 0.25) - 62.5
    x = np.cos(2 * np.pi * 0.35 * t) * np.exp(-0.5 * (t / 1.8) ** 2)
    x += 0.08 * np.random.default_rng(142).normal(size=len(t))
    waves = correlations(x, first=0, step=0.25)
    periods = [2.5, 3, 3.5, 7, 10, 12, 16]
    for least in (5.0, 0.0):
        got = surface.measure_dispersion(waves, periods, distance=200e3, min_snr=least)
        known = got[got.snr.notna()]
        assert known.period.tolist() == [2.5, 3.0, 3.5]
        np.testing.assert_allclose(known.velocity, 3200.0, rtol=0.03)


def test_why_periods_and_records_are_left_out(truth):
    x = pulse(truth, 400e3, first=-600)
    call = event_at(S=400e3)
    # records that miss a part of it, or are broken, or silent
    late, early = record(x[700:], start=100), record(x[:700], start=-600)
    nowhere = sw.EventSkippedWarning, "whose surface waves no record holds"
    broken = record(np.where(np.arange(2048) == 900, np.nan, x), start=-600)
    for bad, category, text in (
        (late, *nowhere),
        (early, *nowhere),
        (broken, sw.MissingWaveformWarning, "NaN or infinite"),
        (record(np.zeros(2048), start=-600), sw.DataSkippedWarning, "min_snr"),
    ):
        with pytest.warns(category, match=text):
            got = surface.measure_dispersion(bad, PERIODS, **call)
        assert got.empty and got.period.dtype == np.float64
    # too near: a warning only where nothing is left
    waves = record(x, start=-600)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = surface.measure_dispersion(
            waves, PERIODS, **call, settings={"min_wavelengths": 6.0}
        )
    assert got.n_wavelengths.min() >= 6.0 and got.period.max() < 24.0
    with pytest.warns(sw.DataSkippedWarning, match="fewer than min_wavelengths from"):
        surface.measure_dispersion(
            waves, PERIODS, **call, settings={"min_wavelengths": 99.0}
        )


@pytest.mark.parametrize("n_events", [1, 2])
def test_a_record_of_no_event_is_named(truth, n_events):
    """Though another one holds the waves of the event; and none of the
    correlations that don't reach far enough."""
    x = pulse(truth, 400e3, first=-600)
    records = [record(x, start=-600, channel=f"XX.{s}..HHZ") for s in "AC"]
    records.append(record(x[:750], start=-600, channel="XX.B..HHZ"))
    call = event_at(A=400e3, B=400e3)
    events = pd.DataFrame({"event_id": ["a", "b"][:n_events], "time": ORIGIN})
    call["catalog"] = {"events": events.assign(latitude=0.0, longitude=0.0)}
    with pytest.warns() as said:
        got = surface.measure_dispersion(records, [10.0, 15.0, 20.0], **call)
    assert set(got.seed_id) == {"XX.A..HHZ"} and len(got) == 3 * n_events
    # (the station without coordinates is in a warning of its own,
    # and so is that both events have the wave of XX.A)
    station, short, *shared = (str(w.message) for w in said)
    assert len(shared) == n_events - 1
    assert "XX.C" in station and short.endswith(": XX.B..HHZ")
    assert short.startswith("1 of 2 record(s) hold the surface waves of no event; they")
    lags = correlations(np.stack([x, x])[:, 500:750], first=-100)
    with pytest.warns(sw.MissingWaveformWarning, match=r"^2 of 2 .* hold no surface"):
        assert surface.measure_dispersion(lags, PERIODS, distance=400e3).empty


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
    call = event_at(S=400e3)
    kept = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.DataSkippedWarning)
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
    lags=st.sampled_from(["", "rayleigh", "love"]),
    first=st.integers(-600, 0),
    distance=st.just(0.0) | st.floats(1.0, 1e6),
    periods=st.lists(st.floats(2.5, 200.0), min_size=1, max_size=5),
    alpha=st.floats(10.0, 400.0),
    least=st.sampled_from([0.0, 1.0, 5.0]),
)
@example(  # (the products of these samples are 0)
    x=np.resize([0.0, 1e-300, 1e-300], 148),
    lags="",
    first=-3,
    distance=67477.0,
    periods=[6.0, 11.0],
    alpha=10.0,
    least=0.0,
)
@example(  # (a channel with itself)
    x=np.resize([1.0, -1.0, 0.0], 600),
    lags="rayleigh",
    first=-300,
    distance=0.0,
    periods=[3.0, 6.0, 12.0],
    alpha=10.0,
    least=0.0,
)
def test_any_record_has_a_sound_curve_or_none(
    x, lags, first, distance, periods, alpha, least
):
    if lags:
        channel = "HHT" if lags == "love" else "HHZ"
        waves = correlations(x, first=first, channel=channel)
        source = {"distance": distance, "wave": lags}
        source["velocity_model"] = pd.DataFrame(
            {"depth_min": [0.0, 3e3], "vp": [4500.0, 6500.0], "vs": [2500.0, 3700.0],
             "density": [2400.0, 2800.0]}
        )  # fmt: skip
    else:
        waves, source = record(x, start=first), event_at(S=distance)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", sw.SkippedWarning)
        warnings.simplefilter("ignore", sw.RiskySettingWarning)
        try:
            got = surface.measure_dispersion(
                waves,
                periods,
                **source,
                min_snr=least,
                settings={"alpha": alpha, "min_wavelengths": 0},
            )
        except ValueError as e:  # a period too short for the filter
            assert "periods: " in str(e)
            return
    assert (np.isfinite(got.uncertainty) & (got.uncertainty >= 0.0)).all()
    assert (np.isfinite(got.velocity) & (got.velocity > 0.0)).all()
    got = got[got.velocity_type == "group"]
    # out of the times searched lead only the correction for the filter's width, which
    # the uncertainty covers, and half a sample of the filtered waves, which have at
    # least four in a period
    time = distance / got.velocity
    beyond = time - time.clip(distance / 5000.0, distance / 2000.0)
    error = time * got.uncertainty / got.velocity
    assert (beyond.abs() <= error + got.period / 8.0).all()


# ---------------------------------------------------------------------- energy


def test_the_energy_shows_the_curve(truth):
    x = np.stack([pulse(truth, d, first=-600) for d in (500e3, 800e3)])
    waves = record(x, start=-600, channel=["XX.A..HHZ", "XX.B..HHZ"])
    call = event_at(A=500e3, B=800e3)
    velocity = np.arange(2000.0, 5000.0, 10.0)
    energy = surface.dispersion_energy(waves, PERIODS[::-1], velocity, **call)
    assert energy.dims == ("record", "period", "velocity")
    assert energy.shape == (2, len(PERIODS), len(velocity))
    np.testing.assert_allclose(energy.get_array("period"), PERIODS)
    assert energy.get_array("seed_id").tolist() == ["XX.A..HHZ", "XX.B..HHZ"]
    np.testing.assert_allclose(energy.get_array("distance"), [500e3, 800e3])
    ridge = velocity[energy.data.argmax(axis=2)]
    curves = surface.measure_dispersion(waves, PERIODS, **call)
    measured = curves.velocity.to_numpy().reshape(2, -1)
    np.testing.assert_allclose(ridge, measured, rtol=0.02)
    # the envelope of a wave alone is as large as the wave
    wide = {"alpha": 10.0}
    whole = surface.dispersion_energy(waves, [15.0], velocity, **call, settings=wide)
    assert 0.2 < whole.data.max() / np.abs(x).max() < 1.0
    with pytest.warns(sw.EventSkippedWarning):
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
    call = event_at(A=400e3, B=400e3, C=400e3)
    with pytest.warns(sw.MissingWaveformWarning):
        curves = surface.measure_dispersion(waves, PERIODS[:-1], **call)
        energy = surface.dispersion_energy(waves, PERIODS, [3000.0, 4000.0], **call)
    assert set(curves.record) == {2}
    assert energy.get_array("record").tolist() == [1, 2]
    assert energy.get_array("seed_id").tolist() == ["XX.B..HHZ", "XX.C..HHZ"]

    # of a catalog, a number for each event and channel
    spool, events, stations = earthquakes
    call = {"catalog": T.EventTables(events=events), "stations": stations}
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
    here = event_at(S=400e3)

    def refuses(match, waveforms=dated, periods=PERIODS, **keywords):
        with pytest.raises(ValueError, match=match):
            surface.measure_dispersion(waveforms, periods, **keywords)

    for periods in ([], [0.0], [np.nan], [[5.0]], [-1.0, 5.0]):
        refuses("^periods.*: must be", periods=periods, **here)
    refuses("^periods: records with a sample every 1 s", periods=[2.0], **here)
    refuses("^wave: must be", wave="P", **here)
    refuses("^alpha: ", settings={"alpha": 5.0}, **here)
    refuses("^min_snr: must be finite and not", min_snr=-1.0, **here)
    refuses("^velocity_min: must be below velocity_max", velocity_min=6000.0, **here)
    refuses("^velocity_min: must be", velocity_min=0.0, **here)
    refuses("^velocity_max: must be", velocity_max=np.nan, **here)
    refuses("^guide.*: must be", guide=(10.0, -1.0), **here)
    refuses("^guide: must be", guide=(10.0,), **here)
    refuses("^guide: must be one point", guide=[(10.0, 3e3), (20.0, 3e3)], **here)
    refuses("^guide: its period must be within", guide=(100.0, 3e3), **here)
    refuses("^say where the sources are")
    refuses("^say where the sources are", stations=stations)
    refuses("^say where the sources are", catalog=here["catalog"])
    refuses("^say where the sources are", distance=4e5)
    refuses("^say where the sources are", distance=4e5, **here)
    refuses("^say where the sources are", lags, stations=stations, distance=1e5)
    refuses("^say where the sources are", lags, **here)
    refuses("^distance: must be one number", bare, distance=[1.0, 2.0])
    refuses("^distance: must be finite", bare, distance=-1.0)
    refuses("^waveforms: some have dates", [dated, bare], distance=4e5)
    refuses("^waveforms: no channel code ends in T", wave="love", **here)
    refuses("^waveforms: correlations without", bare, stations=stations)
    apart = [p.correlate(seed_id=None) for p in seis.spool(vertical.to_obspy())]
    refuses("with themselves only; .*concatenate", apart, stations=stations)
    refuses("^velocity_model: phase velocities", velocity_model=model, **here)
    rock = LayeredModel(depth_min=0.0, vp=6000.0, vs=3500.0, density=2700.0)
    nothing = {"distance": 4e5, "wave": "love", "velocity_model": rock}
    unnamed = seis.Patch(bare.data, {"lag_time": bare.get_array("lag_time")}, bare.dims)
    refuses("^velocity_model: has no love wave", unnamed, **nothing)
    for velocities in ([3000.0], [3000.0, 2000.0], [0.0, 2000.0]):
        with pytest.raises(ValueError, match=r"^velocities"):
            surface.dispersion_energy(dated, PERIODS, velocities, **here)
