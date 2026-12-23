"""
Surface-wave dispersion (`seis.surface`) against srfdis96, srfdrr96, srfdrl96
and sacmft96 (``seis.test.reference.surface``) and disba 0.7.0.

**The originals** stop refining a phase velocity once it is bracketed to 1e-6
of itself and return their last trial, so phase velocities agree to 3e-6
(`VELOCITY`; 1.3e-6 in these models, 2.5e-6 in 300 random ones). Their
derivatives are integrals of eigenfunctions computed at that velocity, and
agree to 5e-4 of the largest of the model (`PARTIALS`; most to 1e-4).

They give the group velocity as the mean of those at two periods 1 % apart,
and its derivatives by a difference between the two. Both are compared with
the same made of seis's own: the group velocities to 2e-4 (`GROUP`), the
derivatives to 1e-2 (`GROUP_PARTIALS`), because the difference divides errors
of 1e-4 by 1e-2. At a few periods that costs the originals more than 1e-2:
two runs of them disagree by as much. Those are left out, and compared with
differences of the originals' own velocities instead. That seis's own
derivatives are right is tested in ``crates/seis-surface/tests/theory.rs``.

**disba** computes phase velocities as srfdis96 does, in double precision.
Its group velocities are differences of those over 1 % in period, so they
agree only where the curve bends little (`DISBA_GROUP`).

**sacmft96** measures curves. It ends its filters where they are exp(-pi), which
moves the largest envelopes by up to 0.3 s in these records. After seis's filters
are ended there too, their times agree to 0.02 s and their periods to 1e-3. Two
slips of its interpolation shrink with the time between samples, so the records
have one every 0.05 s: its times are half a sample early, as it takes the
difference of two samples for the slope at the first, and its phases are up to
a sample off, as it swaps the weights of the two (`HALF_SAMPLE`).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from shared import requires_reference

import seis
from seis import surface
from seis.surface import _measurement
from seis.test.reference import surface as reference

VELOCITY, GROUP, DISBA_GROUP = 3e-6, 2e-4, 5e-3
PARTIALS, GROUP_PARTIALS = 5e-4, 1e-2

ORIGINALS = requires_reference("srfdis96", "srfdrr96", "srfdrl96")


def layers(*rows) -> pd.DataFrame:
    """A model of rows of top, vp, vs and density."""
    return pd.DataFrame(rows, columns=["top", "vp", "vs", "density"], dtype=float)


MODELS = {
    "crust": layers(
        (0, 4500, 2500, 2400),
        (2000, 5800, 3400, 2700),
        (12000, 6600, 3800, 2900),
        (32000, 8000, 4500, 3300),
    ),
    "low velocity": layers(
        (0, 6000, 3500, 2700),
        (5000, 4400, 2200, 2300),
        (13000, 6600, 3800, 2900),
        (28000, 8000, 4500, 3300),
    ),
    "ocean": layers(
        (0, 1500, 0, 1030),
        (4000, 2200, 600, 1900),
        (5000, 6600, 3700, 2900),
        (11000, 8000, 4500, 3300),
    ),
    "sediments": layers(
        (0, 800, 200, 1700),
        (20, 1600, 400, 1900),
        (100, 2500, 1100, 2200),
        (500, 5500, 3200, 2700),
    ),
}
PERIODS = {"sediments": np.geomspace(0.15, 5.0, 12)}


def periods_of(name) -> np.ndarray:
    return PERIODS.get(name, np.geomspace(4.0, 90.0, 12))


def arrays(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """The velocities by mode and period, and their derivatives by layer too:
    ``phase_velocity``, ``dphase_dvs`` and so on."""
    out = {}
    sizes = [table["mode"].nunique(), table["period"].nunique()]
    slopes = [c for c in table if c.startswith("dvelocity_")]
    for of, rows in table.groupby("velocity_type"):
        shape = (*sizes, len(rows) // np.prod(sizes))
        out[f"{of}_velocity"] = rows["velocity"].to_numpy().reshape(shape)[..., 0]
        for c in slopes:
            name = c.replace("velocity", of)
            out[name] = rows[c].to_numpy().reshape(shape)
    return out


def misfit(got, want) -> np.ndarray:
    """The largest difference over the layers, over the largest value."""
    with np.errstate(invalid="ignore"):
        return abs(got - want).max(axis=-1) / abs(want).max(axis=-1)


def lasts(model, periods, **keywords) -> np.ndarray:
    """Where a mode still exists at a period 3 % longer. srfdis96 can miss
    one that is within a step of the velocity of the half-space's S waves,
    and is of no use there where it finds one."""
    longer = surface.dispersion(model, 1.03 * periods, **keywords)
    return np.isfinite(arrays(longer)["phase_velocity"])


def by_difference(module, model, periods, properties, **keywords) -> dict:
    """The group velocity and its derivatives as the originals make them, from
    the results of ``module`` at periods 0.5 % shorter and longer."""
    h = 0.005
    first, second = (
        arrays(module.sensitivity(model, periods / (1 + by), **keywords))
        for by in (h, -h)
    )
    mean = {k: 0.5 * (first[k] + second[k]) for k in first}
    out = {"velocity": mean["group_velocity"]}
    ratio = (mean["group_velocity"] / mean["phase_velocity"])[..., None]
    for p in properties:
        phase = f"dphase_{p}"
        change = (first[phase] - second[phase]) / (2 * h)
        out[p] = ratio * (2 - ratio) * mean[phase] + ratio**2 * change
    return out


@ORIGINALS
@pytest.mark.parametrize("spherical", [False, True])
@pytest.mark.parametrize("wave", ["rayleigh", "love"])
@pytest.mark.parametrize("name", MODELS)
def test_the_originals(name, wave, spherical):
    model, periods = MODELS[name], periods_of(name)
    keywords = {"wave": wave, "n_modes": 3, "spherical": spherical}
    want = arrays(reference.sensitivity(model, periods, **keywords))
    got = arrays(surface.sensitivity(model, periods, **keywords))
    exists = lasts(model, periods, **keywords)
    assert exists.sum() >= 12
    c, theirs = got["phase_velocity"], want["phase_velocity"]
    np.testing.assert_allclose(c[exists], theirs[exists], rtol=VELOCITY)
    assert np.isnan(theirs[np.isnan(c)]).all()

    properties = ["dvs"] + ["dvp"] * (wave == "rayleigh")
    if not spherical:  # (the originals move only one layer of a sphere)
        properties.append("dthickness")
    ours = by_difference(surface, model, periods, properties, **keywords)
    theirs = by_difference(reference, model, periods, properties, **keywords)
    np.testing.assert_allclose(
        ours["velocity"][exists], want["group_velocity"][exists], rtol=GROUP
    )
    for p in properties:
        phase, group = f"dphase_{p}", want[f"dgroup_{p}"]
        assert misfit(got[phase], want[phase])[exists].max() < PARTIALS, p
        steady = exists & (misfit(theirs[p], group) < GROUP_PARTIALS)
        assert steady.sum() > 0.75 * exists.sum(), p
        assert misfit(ours[p], group)[steady].max() < GROUP_PARTIALS, p


@ORIGINALS
def test_where_the_originals_disagree_with_themselves():
    """Love waves at long periods hardly feel the sediment under an ocean.
    What srfdrl96 writes for its thickness is 2 to 4 % off the change of the
    group velocity that srfdrl96 itself computes; seis's is not."""
    model, periods = MODELS["ocean"], periods_of("ocean")[[9, 11]]
    keywords = {"wave": "love", "n_modes": 1}
    velocities = []
    for by in (200.0, -200.0):
        moved = model.copy()
        moved.loc[2:, "top"] += by
        velocities.append(reference.sensitivity(moved, periods, **keywords))
    deeper, shallower = (arrays(v)["group_velocity"][0] for v in velocities)
    truth = (deeper - shallower) / 400.0
    got, original = (
        arrays(module.sensitivity(model, periods, **keywords))["dgroup_dthickness"][
            0, :, 1
        ]
        for module in (surface, reference)
    )
    np.testing.assert_allclose(got, truth, rtol=5e-3)
    assert (abs(original / truth - 1) > 1e-2).all()


@requires_reference("disba")
@pytest.mark.parametrize("wave", ["rayleigh", "love"])
@pytest.mark.parametrize("name", MODELS)
def test_disba(name, wave):
    import disba

    model, periods = MODELS[name], periods_of(name)
    thickness = np.append(np.diff(model["top"]), 0.0)
    columns = [v / 1000.0 for v in (thickness, model.vp, model.vs, model.density)]
    columns = [np.asarray(c, dtype=np.float64) for c in columns]
    got = arrays(surface.dispersion(model, periods, wave=wave, n_modes=3))
    exists = lasts(model, periods, wave=wave, n_modes=3)
    for mode in range(3):
        curve = disba.PhaseDispersion(*columns)(periods, mode=mode, wave=wave)
        assert set(periods[exists[mode]]) <= set(curve.period)
        ours = got["phase_velocity"][mode, np.isin(periods, curve.period)]
        np.testing.assert_allclose(ours, 1000.0 * curve.velocity, rtol=VELOCITY)
    if name in ("crust", "low velocity"):
        curve = disba.GroupDispersion(*columns)(periods, mode=0, wave=wave)
        ours = got["group_velocity"][0, np.isin(periods, curve.period)]
        np.testing.assert_allclose(ours, 1000.0 * curve.velocity, rtol=DISBA_GROUP)


@ORIGINALS
def test_modes_that_the_original_misses():
    """Love waves in a crust with two slow layers. At 0.5 s the two slowest
    modes, one in each layer, are closer than srfdis96's step of 5 m/s. It
    misses both, and as it starts from the velocity of the period before, it
    gives the third mode as the fundamental at every longer period too. With
    a step of 0.2 m/s it finds what seis finds."""
    model = layers(
        (0, 6000, 3500, 2700),
        (4000, 5000, 2800, 2500),
        (8000, 6000, 3500, 2700),
        (20000, 5000, 2800, 2500),
        (24000, 6600, 3800, 2900),
        (35000, 8000, 4500, 3300),
    )
    periods = np.array([0.5, 1.0, 2.0, 4.0, 6.0])
    keywords = {"wave": "love", "n_modes": 3}
    c = arrays(surface.dispersion(model, periods, **keywords))["phase_velocity"]
    assert c[1, 0] - c[0, 0] < 5.0
    np.testing.assert_allclose(c[:, -1], [3351.5, 3733.2, 4396.0], atol=0.1)
    fine = reference.dispersion(model, periods, **keywords, velocity_step=0.2)
    np.testing.assert_allclose(c, arrays(fine)["phase_velocity"], rtol=VELOCITY)
    coarse = arrays(reference.dispersion(model, periods, **keywords))
    np.testing.assert_allclose(coarse["phase_velocity"][0], c[2], rtol=VELOCITY)


STEP = 0.05
HALF_SAMPLE = 0.5 * STEP
FILTERS = requires_reference("sacmft96")


def wave(kind: str, distance: float) -> np.ndarray:
    """The positive lags of a correlation of noise, in the crust: cos(kr - pi/4)
    at each frequency."""
    f = np.fft.rfftfreq(40960, STEP)
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    use = np.flatnonzero(band)
    curves = arrays(surface.dispersion(MODELS["crust"], 1.0 / f[use], wave=kind))
    kr = 2.0 * np.pi * f[use] * distance / curves["phase_velocity"][0]
    spectrum = np.zeros(len(f), complex)
    spectrum[use] = band[use] * np.cos(kr - 0.25 * np.pi) / np.sqrt(kr)
    return np.fft.irfft(spectrum)[: 40960 // 2].astype(np.float32)


@FILTERS
@pytest.mark.parametrize("distance", [400e3, 900e3])
@pytest.mark.parametrize("kind", ["rayleigh", "love"])
def test_the_largest_envelopes_are_those_of_sacmft96(kind, distance):
    x = wave(kind, distance)
    call = {"wave": kind, "periods": (6.0, 40.0)}
    top = reference.multiple_filter(x, STEP, distance, **call)
    top = top.groupby("period").first()
    periods = top.index.to_numpy()
    n = 32768  # as in sacmft96, so that the filters end at the same frequencies
    f = np.fft.rfftfreq(n, STEP) * periods[:, None]
    gain = 50.0 * (f - 1.0) ** 2
    spectra = np.fft.rfft(x, n) * np.where(gain <= np.pi, np.exp(-gain), 0.0)
    analytic = np.zeros((len(periods), n), complex)
    analytic[:, : f.shape[1]] = 2.0 * spectra
    waves = SimpleNamespace(
        time=STEP * np.arange(len(x)),
        step=STEP,
        samples=np.fft.ifft(analytic)[:, : len(x)],
        quiet=(),
        window=(distance / 5000.0, distance / 2000.0),
    )
    found = _measurement._arrivals(waves, periods, 50.0)
    time = distance / top.velocity.to_numpy() + HALF_SAMPLE
    off = np.where(found.row == np.arange(len(periods))[:, None], found.time, np.inf)
    k = np.argmin(np.abs(off - time[:, None]), axis=1)
    np.testing.assert_allclose(found.time[k], time, atol=0.02)
    instantaneous = 2.0 * np.pi / found.omega[k]
    np.testing.assert_allclose(instantaneous, top.instantaneous_period, rtol=1e-3)

    # the phase, by the velocity of any number of cycles
    top = reference.multiple_filter(x, STEP, distance, phase=True, **call)
    omega = 2.0 * np.pi / periods
    theirs = omega * distance / top.groupby("period").velocity.first().to_numpy()
    kr = omega * found.time[k] - found.phase[k] + 0.25 * np.pi
    cycles = (kr - theirs) / (2.0 * np.pi)
    off = np.abs(cycles - np.round(cycles)) * periods
    assert np.median(off) < STEP and np.mean(off < 1.5 * STEP) > 0.9


@FILTERS
@pytest.mark.parametrize("kind", ["rayleigh", "love"])
def test_curves_are_those_of_sacmft96(kind):
    """What users get of both: apart by less than seis's own uncertainty, which
    is the width of the filters as there is no noise, and 0.2 %."""
    distance, periods = 900e3, np.geomspace(7.0, 35.0, 12)
    x = wave(kind, distance)
    top = reference.multiple_filter(x, STEP, distance, wave=kind, periods=(5.0, 50.0))
    top = top.groupby("period").first().sort_values("instantaneous_period")
    theirs = np.interp(periods, top.instantaneous_period, top.velocity)
    lags = STEP * np.arange(len(x))
    patch = seis.Patch(x[None], {"lag_time": lags}, ("distance", "lag_time"))
    got = surface.measure_dispersion(patch, periods, distance=distance)
    assert got.period.tolist() == periods.tolist()
    apart = np.abs(got.velocity - theirs)
    assert (apart < got.uncertainty + 2e-3 * theirs).all()
    # and seis is the nearer one to the model
    curves = surface.dispersion(MODELS["crust"], periods, wave=kind)
    true = arrays(curves)["group_velocity"][0]
    assert np.abs(got.velocity - true).mean() < np.abs(theirs - true).mean()
