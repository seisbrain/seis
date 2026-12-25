"""
`seis.surface.pick_dispersion()` against known truth: the images of shots on a
line, made of the modes that `seis.surface.dispersion()` computes for a layered
soil. The comparison with swprocess is in ``tests/oracle_tests/test_surface.py``.
"""

from __future__ import annotations

import functools
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import surface_helpers
from surface_helpers import CHANNELS, SPACING

import seis
import seis.warnings as sw
from seis import surface
from seis.core import velocity

SPEEDS = np.arange(100.0, 700.0, 2.0)
LENGTH = (CHANNELS - 1) * SPACING


@pytest.fixture(scope="module")
def soil():
    """Two layers of soft ground on stiffer ground."""
    vs = np.array([180.0, 280.0, 450.0])
    return velocity.layered_model(
        [0.0, 4.0, 12.0], 2.2 * vs, vs, density=[1800.0, 1900.0, 2100.0]
    )


@pytest.fixture(scope="module")
def truth(soil):
    """The phase velocities of a mode at any periods, NaN where it isn't."""
    fine = np.geomspace(2.0, 90.0, 300)
    table = surface.dispersion(soil, 1.0 / fine, n_modes=2)
    table = table[table.velocity_type == "phase"]
    curves = [table.velocity[table["mode"] == m].to_numpy() for m in (0, 1)]

    def velocities(periods, mode=0):
        has = np.isfinite(curves[mode])
        lowest = fine[has][0]
        got = np.interp(1.0 / periods, fine[has], curves[mode][has])
        return np.where(1.0 / periods < lowest, np.nan, got)

    return velocities


@pytest.fixture(scope="module")
def shots(truth):
    """Makes a patch of shots before the line."""
    return functools.partial(surface_helpers.shots, truth)


def image(patch, **kwargs):
    kwargs = {"approx_resolution": 1.0, "approx_freq": (4.5, 51.0)} | kwargs
    return patch.dispersion_phase_shift(SPEEDS, **kwargs)


def errors(curve, truth, mode=0):
    """The errors as parts of the velocities, and over the uncertainties."""
    true = truth(curve.period.to_numpy(), mode)
    off = curve.velocity.to_numpy() - true
    return off / true, off / curve.uncertainty.to_numpy()


# ------------------------------------------------------------------ the curves


def test_the_curve_of_a_line(shots, truth, soil):
    """The table is that of the fundamental mode, and goes into the inversion."""
    images = image(shots(4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (periods off the curve are no news)
        got = surface.pick_dispersion(images)
    assert np.abs(errors(got, truth)[0]).max() < 0.02
    assert 25 < len(got) < images.shape[-1]
    assert list(got) == [
        *("wave", "velocity_type", "mode", "period", "velocity", "uncertainty"),
        *("height", "n_wavelengths"),
    ]
    assert set(got.wave) == {"rayleigh"} and set(got.velocity_type) == {"phase"}
    assert (got["mode"] == 0).all() and got.period.is_monotonic_increasing
    wave = got.velocity * got.period
    np.testing.assert_allclose(got.n_wavelengths, LENGTH / wave)
    assert wave.min() >= 2 * SPACING and wave.max() <= LENGTH / 3
    start = soil.assign(vs=1.1 * soil.vs)
    model, _ = surface.invert_dispersion(got, start, vp_rule="fixed")
    assert np.abs(model.vs[:2] / soil.vs[:2] - 1).max() < 0.03


def test_uncertainty(shots, truth):
    """About two of three errors of a single image are within the stated one."""
    ratio = []
    for seed in range(40):
        got = surface.pick_dispersion(image(shots(1, noise=0.3, seed=seed)))
        ratio.append(errors(got, truth)[1])
    ratio = np.abs(np.concatenate(ratio))
    assert 0.6 < (ratio < 1).mean() < 0.97
    assert (ratio < 2).mean() > 0.9


def test_repeats(shots):
    """The shots of a patch and the patches of a spool are the same repeats,
    whatever the order of their dimensions."""
    patch = shots(5, noise=0.3)
    whole = surface.pick_dispersion(image(patch))
    parts = [patch.select(shot=(k, k + 1), samples=True) for k in range(5)]
    pd.testing.assert_frame_equal(
        surface.pick_dispersion(image(seis.spool(parts))), whole
    )
    turned = image(patch).transpose("frequency", "shot", "velocity")
    pd.testing.assert_frame_equal(surface.pick_dispersion(turned), whole)


def test_waves_the_other_way(shots, truth):
    images = image(shots(4, back=True), direction="decreasing")
    got = surface.pick_dispersion(images)
    assert len(got) > 15 and np.abs(errors(got, truth)[0]).max() < 0.02


def test_by_period(shots):
    """An image over period, falling or not, has the curve of that over frequency."""
    images = image(shots(3))
    f = images.get_array("frequency")
    whole = surface.pick_dispersion(images)
    of = seis.Patch(
        images.data,
        {"velocity": SPEEDS, "period": 1.0 / f, "shot": np.arange(3)},
        ("shot", "velocity", "period"),
        dict(images.attrs),
    )
    pd.testing.assert_frame_equal(surface.pick_dispersion(of), whole)


# ------------------------------------------------------------------ which curve


@pytest.fixture(scope="module")
def two(shots):
    """An image with two modes that are as strong."""
    return image(shots(4, second=1.0, noise=0.02))


def test_the_strongest_curve(two, truth):
    """It is the fundamental mode; a warning gives a point of the other one, with
    which it is picked."""
    with pytest.warns(sw.PoorFitWarning) as caught:
        got = surface.pick_dispersion(two, min_height=0.0)
    assert set(got["mode"]) == {0}
    assert np.median(np.abs(errors(got, truth)[0])) < 0.02
    (told,) = caught
    found = re.search(r"another curve, at (.*) m/s and (.*) s, is", str(told.message))
    velocity, period = map(float, found.groups())
    other = surface.pick_dispersion(two, guide=(period, velocity), min_height=0.0)
    assert np.median(np.abs(errors(other, truth, 1)[0])) < 0.02


def test_another_curve_beside_the_strongest(two, truth):
    """At frequencies that the strongest curve doesn't have, and shorter: here
    the fundamental mode below 14 Hz, and above it the higher one alone."""
    f, speed = two.get_array("frequency"), two.get_array("velocity")
    of = np.where(f < 14, truth(1 / f, 0), truth(1 / f, 1))
    held = two.data * (np.abs(speed[:, None] / of - 1) < 0.2)
    images = seis.Patch(held, two.coords, two.dims, dict(two.attrs))
    with pytest.warns(sw.PoorFitWarning, match="another curve") as caught:
        got = surface.pick_dispersion(images, wavelength_min=4.0, wavelength_max=60.0)
    assert (1 / got.period).min() > 13
    found = re.search(r"at (.*) m/s and (.*) s, is", str(caught[0].message))
    velocity, period = map(float, found.groups())
    assert 1 / period < 14 and velocity == pytest.approx(truth(period), rel=0.1)


@pytest.mark.parametrize("how", ["guide", "range"])
def test_a_higher_mode_on_purpose(two, truth, how):
    """By a point on it, or in the part of the image that holds it."""
    if how == "guide":
        given = dict(image=two, guide=(1 / 40, truth(1 / 40, 1)))
    else:
        given = dict(image=two.select(velocity=(260.0, 500.0), frequency=(25.0, 51.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = surface.pick_dispersion(**given, min_height=0.3)
    assert len(got) >= 10 and set(got["mode"]) == {0}  # (as nothing tells it)
    assert np.median(np.abs(errors(got, truth, 1)[0])) < 0.02


def test_points_on_the_pieces_of_a_curve(shots, truth):
    """Of a curve with a gap, a guide with a point on each piece gives both, and
    without one only a piece is followed; and a point that is on neither."""
    whole = image(shots(3, noise=0.02))
    f = whole.get_array("frequency")
    held = whole.data * ((f < 17) | (f > 24))
    images = seis.Patch(held, whole.coords, whole.dims, dict(whole.attrs))
    points = [(1 / f0, truth(1 / f0)) for f0 in (13.0, 35.0)]
    one, both = (surface.pick_dispersion(images, guide=points[k:]) for k in (1, 0))
    assert (1 / one.period).min() > 24 and (1 / both.period).min() < 17
    assert len(surface.pick_dispersion(images)) < len(both)
    assert np.abs(errors(both, truth)[0]).max() < 0.01
    no = r"1 point\(s\) of guide that no ridge above min_height, 0.5, passes: .*600 m/s"
    with pytest.warns(sw.PoorFitWarning, match=no):
        lost = surface.pick_dispersion(images, guide=[*points, (0.05, 600.0)])
    pd.testing.assert_frame_equal(lost, both)


# --------------------------------------------------------------- what is told


def test_limits(shots):
    """What a limit leaves out has no row; a warning names the limits if they
    leave nothing."""
    images = image(shots(3))
    whole = surface.pick_dispersion(images)
    longer = surface.pick_dispersion(images, wavelength_min=4.0, wavelength_max=60.0)
    assert (longer.velocity * longer.period).max() > LENGTH / 3
    assert len(longer) > len(whole)
    shorter = surface.pick_dispersion(images, wavelength_min=10.0, wavelength_max=30.0)
    assert (shorter.velocity * shorter.period).min() >= 10.0
    noisy = image(shots(1, noise=2.0))
    assert (surface.pick_dispersion(noisy).height >= 0.5).all()
    none = r"^none of 46 periods has a velocity: .*\d+ "
    for given, why in (
        (
            {"wavelength_min": 1.0, "wavelength_max": 2.0},
            r"of waves longer than 2 m \(wavelength_max",
        ),
        (
            {"wavelength_min": 900.0, "wavelength_max": 1e3},
            r"of waves shorter than 900 m \(wavelength_min",
        ),
        ({"min_height": 1.1}, r"with no peak above 1.1 \(min_height"),
    ):
        with pytest.warns(sw.DataSkippedWarning, match=none + why):
            assert surface.pick_dispersion(images, **given).empty


def test_too_few_velocities(shots):
    images = shots(1).dispersion_phase_shift(
        np.arange(100.0, 700.0, 40.0), approx_resolution=1.0, approx_freq=(4.5, 51.0)
    )
    with pytest.warns(sw.PoorFitWarning, match="too few velocities"):
        surface.pick_dispersion(images)


def test_uneven_velocities():
    """The parabola through a peak takes even steps: over others it would rise
    above the values."""
    v = np.r_[np.arange(100.0, 200.0, 20.0), np.arange(200.0, 501.0)]
    images = hills(v, 1.0 * np.arange(10, 31), 200.0, 3.0, data_units="dimensionless")
    with pytest.warns(sw.DataSkippedWarning, match="min_height"):
        assert surface.pick_dispersion(images.update(data=0.4 * images.data)).empty
    got = surface.pick_dispersion(images)
    np.testing.assert_allclose(got.velocity, 200.0)
    np.testing.assert_allclose(got.height, 1.0)


def test_noise_alone():
    """No ridge, no row, and a table that has its columns."""
    rng = np.random.default_rng(3)
    images = seis.Patch(
        rng.uniform(size=(40, 30)),
        {"velocity": np.linspace(100.0, 500.0, 40), "frequency": 1.0 + np.arange(30)},
        ("velocity", "frequency"),
        {"data_units": "dimensionless", "line_length": 2000.0, "line_spacing": 1.0},
    )
    with pytest.warns(sw.DataSkippedWarning):
        got = surface.pick_dispersion(images, min_height=0.999)
    assert not len(got) and "uncertainty" in got


# ------------------------------------------------------------- other images


def hills(velocity, frequency, middle, width, **attrs) -> seis.Patch:
    """An image of one ridge, 1 high, about the velocity ``middle``."""
    v = np.asarray(velocity)[:, None]
    data = np.exp(-(((v - middle) / width) ** 2)) * np.ones(len(frequency))
    coords = {"velocity": velocity, "frequency": frequency}
    return seis.Patch(data, coords, tuple(coords), attrs)


def test_units():
    """Of the labels, which are SI without them."""
    v, f = np.linspace(2.0, 4.0, 201), np.linspace(30.0, 150.0, 25)
    data = hills(v, f, 3.0, 0.1).data
    v = seis.get_coord(v, units="km/s")
    images = [
        seis.Patch(data, {"velocity": v, name: labels}, ("velocity", name))
        for name, labels in (
            ("frequency", seis.get_coord(f, units="mHz")),
            ("period", seis.get_coord(1e6 / f, units="ms")),
        )
    ]
    for got in map(surface.pick_dispersion, images):
        np.testing.assert_allclose(got.velocity, 3000.0, rtol=1e-4)
        np.testing.assert_allclose(got.period, 1e3 / f[::-1])


def test_rounded_velocities():
    """Labels in float32 are evenly spaced, and those in km/s are the same."""
    speeds, f = 1.0 / np.linspace(0.01, 1.0 / 900.0, 300), np.arange(10.0, 31.0)
    made = hills(speeds, f, 205.0, 10.0)
    exact = surface.pick_dispersion(made)
    rounded, kilometres = (
        seis.Patch(made.data, {"velocity": v, "frequency": f}, made.dims)
        for v in (speeds.astype("f4"), seis.get_coord(speeds / 1e3, units="km/s"))
    )
    np.testing.assert_allclose(
        surface.pick_dispersion(rounded).velocity, exact.velocity, rtol=1e-5
    )
    assert np.abs(speeds - exact.velocity[0]).min() > 0.1  # (between two of them)
    both = surface.pick_dispersion(seis.spool([made, kilometres]))
    np.testing.assert_allclose(both.velocity, exact.velocity)


def test_uneven_frequencies():
    """A ridge goes on along its slope over a gap, past a weaker one beside it."""
    f = np.r_[10.0:19.0, 21.0:31.0]
    v = np.arange(100.0, 401.0)
    true = 0.0035 + 0.00014 * (f - 10.0)
    off = (1.0 / v[:, None] - true) / 0.00015
    data = np.exp(-(off**2)) + 0.55 * (f >= 21) * np.exp(-((off + 0.4 / 0.15) ** 2))
    coords = {"velocity": v, "frequency": f}
    got = surface.pick_dispersion(seis.Patch(data, coords, tuple(coords)))
    np.testing.assert_allclose(got.velocity, 1.0 / true[::-1], rtol=1e-3)


def test_the_width_of_the_weaker_ridge():
    """Without a line the uncertainty is that of the peak that was picked."""
    v, f = np.arange(100.0, 450.1, 0.5), np.arange(10.0, 31.0)
    sharp, broad = hills(v, f, 200.0, 1.5), hills(v, f, 325.0, 30.0)
    images = sharp.update(data=sharp.data + 0.7 * broad.data)
    got = surface.pick_dispersion(images, guide=[(0.05, 325.0)])
    np.testing.assert_allclose(got.velocity, 325.0, atol=0.01)
    np.testing.assert_allclose(got.uncertainty, 30.0 * np.sqrt(np.log(2)), rtol=0.02)


@pytest.mark.parametrize("size", [1e-6, 8.0])
def test_heights_that_are_no_coherence(size):
    """An image that says so is taken relative to its highest values, though it
    has no unit either."""
    v, f = np.arange(100.0, 401.0, 2.0), np.arange(10.0, 41.0)
    line = {"line_length": 94.0, "line_spacing": 2.0, "data_units": "dimensionless"}
    images = hills(v, f, 200.0, 20.0, coherence=False, **line)
    got = surface.pick_dispersion(images.update(data=size * images.data))
    assert len(got) == (f >= 200.0 * 3 / 94.0).sum()
    np.testing.assert_allclose(got.height, 1.0, atol=1e-3)
    # (and does not tell how far the channels are off)
    width = got.velocity**2 * got.period / 94.0
    np.testing.assert_allclose(got.uncertainty, width * np.hypot(1 / 1.6, 0.03))


@pytest.mark.parametrize("size", [1e-6, 1.0])
def test_spectra_as_they_are(size):
    """The image of strains, which have no unit, says that it is no coherence."""
    images = image(pulses(size=size), normalize=None, approx_freq=(9.5, 40.5))
    got = surface.pick_dispersion(images)
    assert len(got) == images.shape[1]
    np.testing.assert_allclose(got.velocity, 200.0, rtol=1e-3)
    np.testing.assert_allclose(got.height, 1.0, atol=0.01)


def pulses(speed=200.0, source=0.0, size=1.0) -> seis.Patch:
    """A pulse that runs from the place ``source`` along the line."""
    x, t = np.arange(CHANNELS) * SPACING, np.arange(1000) / 500.0
    late = t - 0.3 - np.abs(x - source)[:, None] / speed
    coords = {"distance": x, "time": np.arange(1000) * np.timedelta64(2, "ms")}
    data = size * np.exp(-((late / 0.005) ** 2))
    return seis.Patch(data, coords, tuple(coords), {"data_units": "dimensionless"})


@pytest.mark.parametrize("source", [47.0, 47.1])
def test_a_source_beside_the_middle(source):
    """The channels are as far apart as they are, whatever their distances from
    the source: waves too long for the line leave no curve of their alias."""
    images = pulses(500.0, source).dispersion_phase_shift(
        np.arange(50.0, 601.0), approx_freq=(12.0, 60.0), source_distance=source
    )
    got = surface.pick_dispersion(images)
    assert images.attrs["line_spacing"] == SPACING
    np.testing.assert_allclose(got.velocity, 500.0, rtol=0.02)


def test_an_image_of_group_velocities():
    """An image of energies states its wave and velocity, and no line."""
    f = np.linspace(0.02, 0.2, 40)
    speeds = np.arange(2000.0, 4500.0, 10.0)
    true = 3000.0 + 2000.0 * (0.2 - f)
    data = 7e-9 * np.exp(-(((1e6 / speeds[:, None] - 1e6 / true) / 12.0) ** 2))
    images = seis.Patch(
        data.T[None],
        {"record": [0], "period": 1.0 / f, "velocity": speeds},
        ("record", "period", "velocity"),
        {"velocity_type": "group", "wave": "love"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = surface.pick_dispersion(images)
    assert set(got.wave) == {"love"} and set(got.velocity_type) == {"group"}
    np.testing.assert_allclose(got.velocity, true[::-1], rtol=1e-3)
    np.testing.assert_allclose(got.height, 1.0, atol=3e-3)
    assert got.n_wavelengths.isna().all()
    assert (got.uncertainty / got.velocity).between(0.01, 0.05).all()


@pytest.mark.parametrize(
    "change, words",
    [
        ({"guide": 1.0}, r"guide: must be a point \(period, velocity\)"),
        ({"guide": [1.0, 200.0, 2.0]}, r"guide: must be a point \(period"),
        ({"guide": [(0.0, 200.0)]}, "guide.*: must be positive"),
        ({"min_height": -1.0}, "min_height"),
        (
            {"wavelength_min": 20.0, "wavelength_max": 10.0},
            "wavelength_min: must be below",
        ),
        ({"wavelength_min": 0.0}, "wavelength_min: must be finite and positi"),
    ],
)
def test_refused_arguments(change, words):
    with pytest.raises(ValueError, match=words):
        surface.pick_dispersion(flat(), **change)


def flat(data=1.0, velocity=None, name="frequency", labels=None, **attrs):
    """An image that holds nothing."""
    coords = {
        "velocity": np.linspace(100.0, 500.0, 6) if velocity is None else velocity,
        name: 1.0 + np.arange(8) if labels is None else labels,
    }
    shape = tuple(len(x) for x in coords.values())
    return seis.Patch(np.full(shape, data), coords, tuple(coords), attrs)


@pytest.mark.parametrize(
    "given, words",
    [
        ([], "holds no patches"),
        (flat(name="time"), "needs the dimensions"),
        (flat(velocity=np.linspace(-1.0, 1.0, 6)), "velocities must be positive"),
        (flat(labels=["a", "b", "c", "d"]), "frequency must hold numbers"),
        (flat(labels=[1.0, 2.0, 3.0]), "3 velocities and 4 periods"),
        (flat(np.nan), "finite and real"),
        (flat(1j), "finite and real"),
        ([flat(), flat(velocity=np.linspace(100.0, 400.0, 6))], "the same velocity"),
        ([flat(), flat(name="period")], "the same frequency"),
        ([flat(wave="rayleigh"), flat(wave="love")], "the same wave"),
        (
            [flat(velocity_type="group"), flat(velocity_type="phase")],
            "the same velocity_type",
        ),
        (
            flat(velocity=seis.get_coord(np.linspace(1.0, 2.0, 6), units="s/m")),
            "velocity must be in m/s or a like unit, not s/m",
        ),
        (
            flat(labels=seis.get_coord(np.arange(1.0, 9.0), units="m")),
            "frequency must be in Hz or a like unit, not m",
        ),
    ],
)
def test_refused_images(given, words):
    with pytest.raises(ValueError, match=words):
        surface.pick_dispersion(given)


def test_no_images(shots):
    with pytest.raises(ValueError, match="holds no images"):
        surface.pick_dispersion(image(shots(2)).select(shot=(0, 0), samples=True))
