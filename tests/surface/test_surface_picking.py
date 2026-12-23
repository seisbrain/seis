"""
`seis.surface.pick_dispersion()` against known truth: the images of shots on a
line, made of the modes that `seis.surface.dispersion()` computes for a layered
soil. The comparison with swprocess is in ``tests/oracle_tests/test_surface.py``.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import seis
import seis.warnings as sw
from seis import surface
from seis.core import velocity

SPEEDS = np.arange(100.0, 700.0, 2.0)
CHANNELS, SPACING, RATE, SAMPLES = 48, 2.0, 500.0, 1000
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
    """Makes a patch of shots before the line, of a pulse of 20 Hz: each with the
    fundamental mode, a ``second`` one and noise of its own."""

    def make(n=1, *, second=0.0, noise=0.1, seed=0, back=False):
        rng = np.random.default_rng(seed)
        f = np.fft.rfftfreq(SAMPLES, 1.0 / RATE)
        on = (f > 2.5) & (f < 80.0)
        x = np.arange(CHANNELS) * SPACING
        pulse = (f[on] / 20) ** 2 * np.exp(1 - (f[on] / 20) ** 2 - 0.2j * np.pi * f[on])
        u = np.zeros((CHANNELS, len(f)), complex)
        for mode, size in enumerate((1.0, second)):
            if size:
                late = (x[::-1] if back else x)[:, None] / truth(1 / f[on], mode)
                wave = size * pulse * np.exp(-2j * np.pi * f[on] * late)
                u[:, on] += np.where(np.isfinite(late), wave, 0.0)
        u = np.fft.irfft(u, SAMPLES)
        data = u + noise * np.abs(u).max() * rng.normal(size=(n, *u.shape))
        coords = {
            "shot": np.arange(n),
            "distance": seis.get_coord(x, units="m"),
            "time": np.arange(SAMPLES) / RATE * 1e9 * np.timedelta64(1, "ns"),
        }
        return seis.Patch(data, coords, ("shot", "distance", "time"))

    return make


def image(patch, **kwargs):
    kwargs = {"approx_resolution": 1.0, "approx_freq": (4.5, 51.0)} | kwargs
    return patch.dispersion_phase_shift(SPEEDS, **kwargs)


def quietly(images, **kwargs) -> pd.DataFrame:
    """The curves, without the warnings of periods left out."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        return surface.pick_dispersion(images, **kwargs)


def errors(curve, truth, mode=0):
    """The errors as parts of the velocities, and over the uncertainties."""
    true = truth(curve.period.to_numpy(), mode)
    off = curve.velocity.to_numpy() - true
    return off / true, off / curve.uncertainty.to_numpy()


# ------------------------------------------------------------------ the curves


def test_the_curve_of_a_line(shots, truth, soil):
    """The table is that of the fundamental mode, and goes into the inversion."""
    images = image(shots(4))
    with pytest.warns(sw.PeriodSkippedWarning) as caught:
        got = surface.pick_dispersion(images, min_height=0.5)
    assert np.abs(errors(got, truth)[0]).max() < 0.02
    assert list(got) == [
        *("wave", "velocity_type", "mode", "period", "velocity", "uncertainty"),
        *("height", "n_wavelengths"),
    ]
    assert set(got.wave) == {"rayleigh"} and set(got.velocity_type) == {"phase"}
    assert (got["mode"] == 0).all() and got.period.is_monotonic_increasing
    wave = got.velocity * got.period
    np.testing.assert_allclose(got.n_wavelengths, LENGTH / wave)
    assert wave.min() >= 2 * SPACING and wave.max() <= LENGTH / 3
    # each period of the image is in the table or in a warning
    told = sum(int(re.match(r"\d+", str(w.message))[0]) for w in caught)
    assert told + len(got) == images.shape[-1]
    start = soil.assign(vs=1.1 * soil.vs)
    model, _ = surface.invert_dispersion(got, start, vp_rule="fixed")
    assert np.abs(model.vs[:2] / soil.vs[:2] - 1).max() < 0.03


@pytest.mark.parametrize("repeats, of", [(1, 40), (6, 12)])
def test_uncertainty(shots, truth, repeats, of):
    """About two of three errors are within the stated one, with one image and
    with repeats."""
    ratio = []
    for seed in range(of):
        got = quietly(image(shots(repeats, noise=0.3, seed=seed)), min_height=0.5)
        ratio.append(errors(got, truth)[1])
    ratio = np.abs(np.concatenate(ratio))
    assert 0.6 < (ratio < 1).mean() < 0.97
    assert (ratio < 2).mean() > 0.9


def test_repeats(shots):
    """The shots of a patch and the patches of a spool are the same repeats,
    whatever the order of their dimensions."""
    patch = shots(5, noise=0.3)
    whole = quietly(image(patch))
    parts = [patch.select(shot=(k, k + 1), samples=True) for k in range(5)]
    pd.testing.assert_frame_equal(quietly(image(seis.spool(parts))), whole)
    turned = image(patch).transpose("frequency", "shot", "velocity")
    pd.testing.assert_frame_equal(quietly(turned), whole)


def test_waves_the_other_way(shots, truth):
    images = image(shots(4, back=True), direction="decreasing")
    got = quietly(images, min_height=0.5)
    assert len(got) > 15 and np.abs(errors(got, truth)[0]).max() < 0.02


def test_by_period(shots):
    """An image over period, falling or not, has the curve of that over frequency."""
    images = image(shots(3))
    f = images.get_array("frequency")
    whole = quietly(images)
    of = seis.Patch(
        images.data,
        {"velocity": SPEEDS, "period": 1.0 / f, "shot": np.arange(3)},
        ("shot", "velocity", "period"),
        dict(images.attrs),
    )
    pd.testing.assert_frame_equal(quietly(of), whole)


# ------------------------------------------------------------------ which curve


@pytest.fixture(scope="module")
def two(shots):
    """An image with two modes that are as strong."""
    return image(shots(4, second=1.0, noise=0.02))


def test_the_strongest_curve(two, truth, soil):
    """It is the fundamental mode, and the model agrees."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        warnings.simplefilter("error", sw.CurveWarning)
        got = surface.pick_dispersion(two, velocity_model=soil)
    assert set(got["mode"]) == {0}
    assert np.median(np.abs(errors(got, truth)[0])) < 0.02


@pytest.mark.parametrize("how", ["guide", "range"])
def test_a_higher_mode_on_purpose(two, truth, soil, how):
    """By a point on it, or in the part of the image that holds it."""
    if how == "guide":
        given = dict(image=two, guide=[(1 / 40, truth(1 / 40, 1))])
    else:
        given = dict(image=two.select(velocity=(260.0, 500.0), frequency=(25.0, 51.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sw.PeriodSkippedWarning)
        warnings.simplefilter("error", sw.CurveWarning)
        got = surface.pick_dispersion(**given, mode=1, velocity_model=soil)
    assert len(got) >= 10 and set(got["mode"]) == {1}
    assert np.median(np.abs(errors(got, truth, 1)[0])) < 0.02


def test_a_curve_of_a_wrong_name(two, soil, truth):
    """The model tells of the higher mode taken for the fundamental one."""
    with pytest.warns(sw.CurveWarning, match="nearer to mode 1 .* mode 0"):
        quietly(two, guide=[(1 / 40, truth(1 / 40, 1))], velocity_model=soil)


def test_points_on_the_pieces_of_a_curve(shots, truth):
    """Of a curve with a gap, a guide with a point on each piece gives both, and
    without one only a piece is followed; and a point that is on neither."""
    whole = image(shots(3, noise=0.02))
    f = whole.get_array("frequency")
    held = whole.data * ((f < 17) | (f > 24))
    images = seis.Patch(held, whole.coords, whole.dims, dict(whole.attrs))
    points = [(1 / f0, truth(1 / f0)) for f0 in (13.0, 35.0)]
    one, both = (quietly(images, guide=points[k:]) for k in (1, 0))
    assert (1 / one.period).min() > 24 and (1 / both.period).min() < 17
    assert len(quietly(images)) < len(both)
    assert np.abs(errors(both, truth)[0]).max() < 0.01
    with pytest.warns(sw.CurveWarning, match=r"1 point\(s\) of guide.*600 m/s"):
        lost = quietly(images, guide=[*points, (0.05, 600.0)])
    pd.testing.assert_frame_equal(lost, both)


# --------------------------------------------------------------- what is told


def test_limits(shots):
    """What a limit leaves out is counted with it."""
    images = image(shots(3))
    whole = quietly(images)
    with pytest.warns(sw.PeriodSkippedWarning, match="max_wavelength, 31.3 m"):
        surface.pick_dispersion(images)
    longer = quietly(images, max_wavelength=60.0)
    assert (longer.velocity * longer.period).max() > LENGTH / 3
    assert len(longer) > len(whole)
    with pytest.warns(sw.PeriodSkippedWarning, match="min_wavelength, 10 m"):
        shorter = surface.pick_dispersion(images, min_wavelength=10.0)
    assert (shorter.velocity * shorter.period).min() >= 10.0
    noisy = image(shots(1, noise=2.0))
    with pytest.warns(sw.PeriodSkippedWarning, match="below min_height"):
        high = surface.pick_dispersion(noisy, min_height=0.5)
    assert (high.height >= 0.5).all()


def test_too_few_velocities(shots):
    images = shots(1).dispersion_phase_shift(
        np.arange(100.0, 700.0, 40.0), approx_resolution=1.0, approx_freq=(4.5, 51.0)
    )
    with pytest.warns(sw.CurveWarning, match="too few velocities"):
        quietly(images)


def test_noise_alone():
    """No ridge, no row, and a table that has its columns."""
    rng = np.random.default_rng(3)
    images = seis.Patch(
        rng.uniform(size=(40, 30)),
        {"velocity": np.linspace(100.0, 500.0, 40), "frequency": 1.0 + np.arange(30)},
        ("velocity", "frequency"),
        {"data_units": "dimensionless", "line_length": 2000.0, "line_spacing": 1.0},
    )
    with pytest.warns(sw.PeriodSkippedWarning):
        got = surface.pick_dispersion(images, min_height=0.999)
    assert not len(got) and "uncertainty" in got


# ------------------------------------------------------------- other images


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
    named = quietly(images, wave="rayleigh", velocity_type="phase")
    assert set(named.wave) == {"rayleigh"} and set(named.velocity_type) == {"phase"}


@pytest.mark.parametrize(
    "change, words",
    [
        ({"mode": -1}, "mode: must be a whole number"),
        ({"mode": 0.5}, "mode: must be a whole number"),
        ({"guide": [1.0, 200.0]}, "guide: must be a list of points"),
        ({"guide": [(0.0, 200.0)]}, "guide: periods and velocities"),
        ({"wave": "stoneley"}, "wave: must be"),
        ({"velocity_type": "s"}, "velocity_type: must be"),
        ({"min_height": -1.0}, "min_height"),
        ({"max_wavelength": 0.0}, "max_wavelength"),
        ({"min_wavelength": -1.0}, "min_wavelength"),
    ],
)
def test_refused_arguments(change, words):
    with pytest.raises(ValueError, match=words):
        surface.pick_dispersion(flat(), **change)


def flat(data=1.0, velocity=None, name="frequency", labels=None, dims=None):
    """An image that holds nothing."""
    coords = {
        "velocity": np.linspace(100.0, 500.0, 6) if velocity is None else velocity,
        name: 1.0 + np.arange(8) if labels is None else labels,
    }
    shape = tuple(len(x) for x in coords.values())
    return seis.Patch(np.full(shape, data), coords, dims or tuple(coords))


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
    ],
)
def test_refused_images(given, words):
    with pytest.raises(ValueError, match=words):
        surface.pick_dispersion(given)


def test_no_images(shots):
    with pytest.raises(ValueError, match="holds no images"):
        surface.pick_dispersion(image(shots(2)).select(shot=(0, 0), samples=True))
