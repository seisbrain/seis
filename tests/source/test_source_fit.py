"""seis.source fits, event averages and spectral magnitudes against the
synthetic truth."""

from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from seis._seis import source as _src
from shared import source_example
from source_helpers import (
    FC,
    MW,
    T_STAR,
    dataset,
    labels,
    s_fits,
    s_spectra,
    with_coords,
)

import seis
from seis import source
from seis.core import tables as T
from seis.core import to_catalog
from seis.core.velocity import velocity_at
from seis.source import _catalog as C
from seis.warnings import (
    FitFailedWarning,
    MissingStationWarning,
)


def test_fits_recover_the_truth():
    fits = s_fits()
    d = dataset()
    assert (fits.status == 0).all()
    assert len(fits) == 16
    for e, row in d.truth.iterrows():
        f = fits[fits.event_id == row.event_id]
        np.testing.assert_allclose(f.mw, MW[e], atol=0.01)
        np.testing.assert_allclose(f.fc, FC[e], rtol=0.03)
        np.testing.assert_allclose(f.t_star, T_STAR, atol=0.002)
    # Derived parameters follow their formulas.
    np.testing.assert_allclose(fits.m0, source.seismic_moment(fits.mw))
    np.testing.assert_allclose(fits.stress_drop, 7 / 16 * fits.m0 / fits.radius**3)
    np.testing.assert_allclose(fits.quality_factor, fits.travel_time / fits.t_star)
    np.testing.assert_allclose(fits.me, source.energy_magnitude(fits.energy))
    assert (fits.mw_lower_uncertainty > 0).all()
    np.testing.assert_array_equal(fits.mw_lower_uncertainty, fits.mw_upper_uncertainty)
    assert (fits.m0_lower_uncertainty < fits.m0_upper_uncertainty).all()
    assert set(fits.phase) == {"S"}
    # The apparent stress interval comes from the moment's (SourceSpec 1.8
    # adds the value to its upper end).
    mu_er = fits.apparent_stress * fits.m0
    m0_low = fits.m0 - fits.m0_lower_uncertainty
    high = fits.apparent_stress + fits.apparent_stress_upper_uncertainty
    np.testing.assert_allclose(high, mu_er / m0_low, rtol=1e-9)


def brune_energy(d, k: int) -> float:
    """SourceSpec's S-wave energy of the Brune source of event ``k``,
    ``8π ρ β F⁻² ∫ (2π f r Ω(f))² df (1 + 1/15.6)`` with the attenuation
    removed, over all frequencies: ``8π ρ β F⁻² π³ (r Ω0)² fc³ (1 + 1/15.6)``."""
    rho, free, rad = 2500.0, 2.0, 0.62
    row = d.truth.iloc[k]
    depth = C.origins(T.to_tables(d.catalog)).loc[row.event_id, "depth"]
    beta_s, beta_r = velocity_at(d.model, depth, "S"), velocity_at(d.model, 0.0, "S")
    coeff = 4 * np.pi * rho * beta_s**2.5 * beta_r**0.5 / (free * rad)
    integral = np.pi**3 * (row.m0 / coeff) ** 2 * row.fc**3
    return 8 * np.pi * rho * beta_r / free**2 * integral * (1 + 1 / 15.6)


def test_radiated_energy_matches_the_brune_closed_form():
    """The band-limited estimate with the finite-bandwidth correction is within
    8% (the correction uses the fitted fc, 1.5% off at most, and the noise and
    smoothing add the rest)."""
    fits, d = s_fits(), dataset()
    for e, event_id in enumerate(d.truth.event_id):
        f = fits[fits.event_id == event_id]
        np.testing.assert_allclose(f.energy, brune_energy(d, e), rtol=0.08)
        assert f.me.median() < MW[e]


def test_noise_beyond_the_signal_adds_no_energy():
    """At 30 Hz, undoing a t* of 0.08 s multiplies the energy of what is left of
    the noise by 3.5 million."""
    d = source_example(n_events=1, mw=3.0, fc=5.0, t_star=0.08, noise_level=5e-3)
    spec = source.spectra(d.catalog, d.stream)
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    assert (fits.energy_status == 0).all()
    np.testing.assert_allclose(fits.energy, brune_energy(d, 0), rtol=0.3)


def test_one_station_has_no_uncertainty():
    """A standard deviation of one value, 0, would say that it is exact."""
    fits, d = s_fits(), dataset()
    one = fits[(fits.station == "S001") | (fits.event_id != fits.event_id[0])]
    twin = one.iloc[[0]].assign(location="10", mw=one.mw.iloc[0] + 0.01)
    for table in (one, pd.concat([one, twin], ignore_index=True)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            par = source.source_parameters(table)
            cat = source.spectral_magnitudes(d.catalog, table)
        ends = [c for c in par if c.endswith("_uncertainty")]
        assert len(ends) == 20
        assert par.loc[0, ends].isna().all()
        assert (par.loc[1, ends] > 0).all()
        np.testing.assert_allclose(par.mw, MW, atol=0.01)
        m = T.to_tables(cat).magnitudes
        errors = m[[c for c in m if "uncertainty" in c or "confidence" in c]]
        first = (m.event_id == d.truth.event_id[0]).to_numpy()
        assert errors[first].isna().all(axis=None) and first.sum() == 2
        assert errors[~first].notna().all(axis=None)


def test_source_parameters_average_the_stations():
    fits = s_fits()
    par = source.source_parameters(fits)
    assert list(par.event_id) == list(dataset().truth.event_id)
    np.testing.assert_allclose(par.mw, MW, atol=0.005)
    np.testing.assert_allclose(par.fc, FC, rtol=0.02)
    assert (par.n_stations == 8).all() and (par.mw_count == 8).all()
    np.testing.assert_allclose(par.me, source.energy_magnitude(par.energy))
    assert (par.stress_drop_lower_uncertainty > 0).all()
    # Every fit is kept with an infinite limit; outliers are left out.
    keep = source.source_parameters(fits, n_iqr=np.inf)
    assert (keep.mw_count == 8).all()
    bad = fits.copy()
    bad.loc[0, "mw"] = 6.0
    out = source.source_parameters(bad)
    assert out.mw_count[0] == 7
    assert out.mw[0] == pytest.approx(par.mw[0], abs=0.005)
    assert out.mw_stations[0] == 7 and out.n_stations[0] == 8
    # A second instrument of a station adds a fit, not a station.
    first = fits[fits.event_id == fits.event_id[0]]
    twin = pd.concat([fits, first.iloc[[1]].assign(location="10")], ignore_index=True)
    more = source.source_parameters(twin)
    assert more.mw_count[0] == 9
    assert more.mw_stations[0] == more.n_stations[0] == 8


def test_each_parameter_has_its_own_outliers():
    bad = s_fits().copy()
    bad.index = bad.index + 100
    bad.loc[100, "mw"] = 6.0  # an outlier of mw only
    bad.loc[101, "status"] = 3  # used by none
    ends = ["fc_lower_uncertainty", "fc_upper_uncertainty"]
    bad.loc[102, ends] = np.nan  # no interval of fc
    par = source.source_parameters(bad)
    without = source.source_parameters(s_fits().drop(index=1))
    same = [c for c in par if not c.startswith(("mw", "fc"))]
    pd.testing.assert_frame_equal(par[same], without[same])
    for name in ("mw", "fc"):
        assert (without[f"{name}_count"] - par[f"{name}_count"]).tolist() == [1, 0]
    keep = source.source_parameters(bad, n_iqr=np.inf)
    assert keep.mw_count[0] == par.mw_count[0] + 1


def test_source_parameters_skip_failed_fits_and_need_a_fit_table():
    fits = s_fits().copy()
    fits.loc[fits.event_id == fits.event_id[0], "status"] = 3
    par = source.source_parameters(fits)
    assert len(par) == 1
    with pytest.raises(ValueError, match=r"^fits: none has status 0"):
        source.source_parameters(fits.assign(status=5))
    with pytest.raises(ValueError, match="fits: there is no column event_id, "):
        source.source_parameters(pd.DataFrame({"mw": [1.0]}))
    with pytest.raises(
        ValueError, match="fits: there is no column fc_lower_uncertainty; "
    ):
        source.source_parameters(fits.drop(columns="fc_lower_uncertainty"))
    with pytest.raises(ValueError, match="n_iqr"):
        source.source_parameters(fits, n_iqr=-1.0)


def test_p_fits():
    d = dataset()
    spec = source.spectra(d.catalog, d.stream, phase="P")
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    assert set(fits.phase) == {"P"}
    par = source.source_parameters(fits)
    np.testing.assert_allclose(par.mw, MW, atol=0.01)
    np.testing.assert_allclose(par.fc, FC, rtol=0.05)


@pytest.mark.parametrize(
    "kw",
    [
        dict(settings={"weighting": "no_weight"}),
        dict(
            settings={
                "geom_spread_model": "boatwright",
                "geom_spread_cutoff_distance": 1e5,
            }
        ),
        dict(radius_constant=0.21),
        dict(fc_min=0.5, fc_max=40.0, t_star_min=0.0, t_star_max=0.1),
    ],
)
def test_fit_options(kw):
    d = dataset()
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)
    assert (fits.status == 0).all()
    np.testing.assert_allclose(source.source_parameters(fits).mw, MW, atol=0.02)
    if "radius_constant" in kw:
        k = kw["radius_constant"] / 0.3724
        np.testing.assert_allclose(fits.radius, s_fits().radius * k, rtol=0.05)


def test_the_radiation_coefficient_scales_the_moment():
    """It divides the moment: half of it is twice the moment, 2/3 log10(2) more
    Mw. The phase has its own default."""
    d = dataset()
    p = source.spectra(d.catalog, d.stream, phase="P")

    def mw(spec, **kw):
        fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec, **kw)
        return source.source_parameters(fits).mw.to_numpy()

    for spec, coefficient in ((s_spectra(), 0.62), (p, 0.52)):
        default = mw(spec)
        np.testing.assert_array_equal(mw(spec, radiation=coefficient), default)
        half = mw(spec, radiation=coefficient / 2) - default
        np.testing.assert_allclose(half, 2.0 / 3.0 * np.log10(2.0), rtol=1e-9)


def test_the_exponent_of_the_spreading():
    """The amplitudes are multiplied by the distance (m) to its power."""
    d = dataset()
    settings = {"geom_spread_n_exponent": 1.2}
    fits = source.fit_spectra(
        d.catalog, d.inventory, d.model, s_spectra(), settings=settings
    )
    np.testing.assert_allclose(
        fits.mw - s_fits().mw, 2 / 3 * 0.2 * np.log10(fits.distance), atol=1e-6
    )


def curve(frequency, fit, **shape) -> np.ndarray:
    """The displacement spectrum (m·s) that a row of the fits stands for."""
    size = source.source_spectrum(frequency, fit.mw, fit.fc, fit.t_star, **shape)
    return fit.spectral_level * 10 ** (1.5 * (size - fit.mw))


def test_the_spectral_level_of_a_made_up_source():
    """The level of the pulses is that of their moment, and those of the fits
    are as near to it as their moments are."""
    d, fits = dataset(), s_fits()
    m0 = fits.event_id.map(d.truth.set_index("event_id").m0)
    depth = fits.event_id.map(C.origins(T.to_tables(d.catalog)).depth)
    beta, top = velocity_at(d.model, depth, "S"), velocity_at(d.model, 0.0, "S")
    coefficient = 4 * np.pi * 2500.0 * beta**2.5 * top**0.5 / (2.0 * 0.62)
    level = m0 / (coefficient * fits.distance)
    np.testing.assert_allclose(fits.spectral_level / level, fits.m0 / m0, rtol=1e-9)
    np.testing.assert_allclose(fits.spectral_level, level, rtol=0.04)


@pytest.mark.parametrize("phase", ["P", "S"])
@pytest.mark.parametrize("spreading", ["r_power_n", "boatwright"])
@pytest.mark.parametrize("shape", [{}, {"n": 3.0, "gamma": 2.0}])
def test_the_curve_of_a_fit_lies_on_its_spectrum(phase, spreading, shape):
    """The distance of the user's spectrum from the curve that is drawn from the
    level is the misfit of the fit, and has no offset."""
    d = dataset()
    spec = source.spectra(d.catalog, d.stream, phase=phase)
    settings = {"geom_spread_model": spreading}
    if spreading == "boatwright":  # (all stations but the nearest are beyond it)
        settings["geom_spread_cutoff_distance"] = 10_000.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FitFailedWarning)  # (fc at its bound)
        fits = source.fit_spectra(
            d.catalog, d.inventory, d.model, spec, settings=settings, **shape
        )
    assert (fits.distance > 10_000.0).any()
    combined = spec.select(combined=labels(spec, "combined"))
    frequency = combined.get_array("frequency")
    for fit, signal, weight in zip(
        fits.itertuples(), combined.data, combined.get_array("weight"), strict=True
    ):
        off = np.log10(signal / curve(frequency, fit, **shape)) / 1.5
        used = np.isfinite(off) & (weight > 0)
        assert used.sum() == fit.n_frequencies
        off, w = off[used], weight[used]
        np.testing.assert_allclose(np.average(off, weights=w), 0.0, atol=1e-6)
        rms = np.sqrt(np.average(off**2, weights=w))
        np.testing.assert_allclose(rms, fit.misfit, rtol=1e-6)


def test_the_spectral_level_below_a_quarter_hertz():
    """Boatwright's spreading changes below 0.25 Hz: the level is that of the
    spectrum from there on."""
    f = np.geomspace(0.05, 60, 80)
    distance, cutoff = 2e5, 5e4
    medium = (2.5e3, 3.5e3, 3.5e3, 2.5e3, 3.5e3)
    per = [np.array([v]) for v in (distance, 60.0, *medium)]
    power = np.clip(0.5 + 2 * np.log10(5 * f), 0.5, None)
    power[f >= 0.25] = 0.7
    spread = cutoff * (distance / cutoff) ** power
    coefficient = 4 * np.pi * 2500.0 * 3500.0**3 / (2.0 * 0.62)
    mw = source.source_spectrum(f, 4.0, 2.0, 0.01)
    signal = (source.seismic_moment(mw) / (coefficient * spread))[None, :]
    out = _src.fit_spectra(
        *(f, signal, signal * 1e-6, np.ones_like(signal), *per),
        geom_spread_model="boatwright",
        geom_spread_cutoff_distance=cutoff,
        weighting="no_weight",
    )
    fit = pd.DataFrame(out).iloc[0]
    ratio = signal[0] / curve(f, fit)
    np.testing.assert_allclose(ratio[f >= 0.25], 1.0, rtol=1e-5)
    np.testing.assert_allclose(ratio[f <= 0.2], 4.0**0.2, rtol=1e-5)


def test_a_failed_fit_has_no_spectral_level():
    d = dataset()
    spec = with_coords(
        s_spectra(),
        weight=(("spectrum", "frequency"), np.zeros(s_spectra().data.shape)),
    )
    with pytest.warns(FitFailedWarning, match=re.escape(source.STATUS[1])):
        fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    assert fits.spectral_level.isna().all()


ENDS = ("lower_uncertainty", "upper_uncertainty")


def test_equal_bounds_fix_t_star_and_fc():
    """Equal bounds fix t* (the fc-t* trade-off test): at the truth the
    fit recovers fc; fixed lower, fc drops. A fixed value is at no bound, and
    has no uncertainty, nor has what follows from it alone."""
    d = dataset()

    def fit(**kw):
        return source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)

    def unknown(fits, *names):
        ends = [f"{name}_{end}" for name in names for end in ENDS]
        assert fits[ends].isna().all(axis=None)
        others = [c for c in fits if c.endswith("_uncertainty") and c not in ends]
        assert fits[others].notna().all(axis=None)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fixed = fit(t_star_min=T_STAR, t_star_max=T_STAR)
        low = fit(t_star_min=0.005, t_star_max=0.005)
        none = fit(t_star_min=0.0, t_star_max=0.0)
        fc = fit(fc_min=5.0, fc_max=5.0)
    for fits in (fixed, low, none, fc):
        assert (fits.status == 0).all()
    assert (fixed.t_star == T_STAR).all()
    unknown(fixed, "t_star", "quality_factor")
    for e, row in d.truth.iterrows():
        np.testing.assert_allclose(
            fixed.fc[fixed.event_id == row.event_id], FC[e], rtol=0.03
        )
    assert (low.fc < s_fits().fc).all()
    # No attenuation: Q is infinite.
    assert (none.t_star == 0).all() and np.isposinf(none.quality_factor).all()
    unknown(none, "t_star", "quality_factor")
    assert (fc.fc == 5.0).all()
    unknown(fc, "fc", "radius")
    # The averages have the fixed value, and no spread: not even that of its
    # rounding, which an average in log10 has.
    for name, fits, value in (("t_star", fixed, T_STAR), ("fc", fc, 5.0)):
        average = source.source_parameters(fits)
        np.testing.assert_allclose(average[name], value, rtol=1e-12)
        assert (average[f"{name}_count"] == 8).all()
        assert average[[f"{name}_{end}" for end in ENDS]].isna().all(axis=None)
    assert average[[f"stress_drop_{end}" for end in ENDS]].notna().all(axis=None)
    # With both bounds of fc no weight has to say where to start.
    f = s_spectra().get_array("frequency")
    weight = np.broadcast_to(1.0 - 0.1 * f / f.max(), s_spectra().shape)
    falling = with_coords(s_spectra(), weight=(("spectrum", "frequency"), weight))
    bounded = source.fit_spectra(
        d.catalog, d.inventory, d.model, falling, fc_min=0.5, fc_max=40.0
    )
    assert (bounded.status == 0).all()
    for name in ("t_star", "fc"):
        with pytest.raises(ValueError, match=f"^{name}_min: "):
            fit(**{f"{name}_min": 0.03, f"{name}_max": 0.02})
    with pytest.raises(ValueError, match=r"^fc_min and fc_max: must both be given"):
        fit(fc_max=40.0)


def test_t_star_at_a_bound_counts_in_the_averages():
    """It is the bound then, and fc makes up for it."""
    d = dataset()

    def fit(**kw):
        return source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        less = fit(t_star_min=0.001, t_star_max=T_STAR / 2)
    assert (less.status == 0).all() and (less.t_star == T_STAR / 2).all()
    # Less attenuation than the true one: a lower fc makes up for it.
    assert (less.fc < s_fits().fc).all()
    average = source.source_parameters(less)
    np.testing.assert_allclose(average.t_star, T_STAR / 2, rtol=1e-12)
    assert (average.fc_count >= 6).all()
    # (With t* too high, some fits reach the upper bound of fc.)
    match = rf"^\d+ spectra have no usable fit.*\({re.escape(source.STATUS[4])}\)"
    with pytest.warns(FitFailedWarning, match=match) as caught:
        more = fit(t_star_min=2 * T_STAR, t_star_max=0.25)
    assert len(caught) == 1 and set(more.status) == {0, 4}
    assert (more.t_star[more.status == 0] == 2 * T_STAR).all()
    with pytest.warns(FitFailedWarning, match=r"^16 spectra"):
        none = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra().select(frequency=(5.0, 5.4))
        )
    assert (none.status == 1).all() and none.t_star.isna().all()


def test_the_snr_of_an_event_tells_its_noise():
    """Noise lowers fc and the stress drop of all stations alike."""
    kw = dict(n_events=2, n_stations=8, mw=3.0, fc=8.0, t_star=T_STAR)

    def average(noise):
        d = source_example(**kw, noise_level=noise)
        fits = source.fit_spectra(
            d.catalog, d.inventory, d.model, source.spectra(d.catalog, d.stream)
        )
        return fits, source.source_parameters(fits)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits, good = average(0.005)
        _, noisy = average(0.03)
    np.testing.assert_allclose(good.fc, 8.0, rtol=0.05)
    every = source.source_parameters(fits, n_iqr=np.inf)
    np.testing.assert_allclose(every.fc_snr, fits.groupby("event_id").snr.median())
    assert (good.fc_snr > 5).all() and (noisy.fc_snr < 5).all()
    assert (noisy.fc + 2 * noisy.fc_upper_uncertainty < 8.0).any()


@pytest.mark.parametrize("name", ["quality_factor", "radius"])
def test_values_without_an_upper_bound_judge_no_outlier(name):
    """They are not averaged, so the one with a bound is, however far from them."""
    table = s_fits().head(5).copy()
    assert table.event_id.nunique() == 1
    table[name] = [6000.0, 6100.0, 5900.0, 6000.0, 300.0]
    table[f"{name}_lower_uncertainty"] = 100.0
    table[f"{name}_upper_uncertainty"] = [np.inf] * 4 + [100.0]
    out = source.source_parameters(table)
    assert out[name][0] == pytest.approx(300.0, rel=1e-12)
    assert out[f"{name}_count"][0] == 1
    # With a bound they do: it is the outlier.
    out = source.source_parameters(table.assign(**{f"{name}_upper_uncertainty": 100.0}))
    assert out[f"{name}_count"][0] == 4 and out[name][0] > 5900


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
def test_missing_values_of_nullable_types_are_nan(backend):
    """An event whose snr is not known has its averages."""
    plain = s_fits().assign(snr=lambda x: x.snr.where(x.event_id != x.event_id[0]))
    fits = plain.convert_dtypes(dtype_backend=backend)
    assert fits.snr.isna().sum() == 8 and fits.snr[0] is pd.NA
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pd.testing.assert_frame_equal(
            source.source_parameters(fits), source.source_parameters(plain)
        )
    # (what pandas makes of a column with pd.NA and numbers, too)
    upper = "mw_upper_uncertainty"
    objects = plain.astype({"snr": object, upper: object})
    objects.loc[plain.snr.isna(), ["snr", upper]] = pd.NA
    unknown = plain.assign(**{upper: plain[upper].where(plain.snr.notna())})
    pd.testing.assert_frame_equal(
        source.source_parameters(objects), source.source_parameters(unknown)
    )
    assert source.source_parameters(fits).fc_snr.isna().tolist() == [True, False]


def test_spectral_shapes():
    """The synthetic pulses are Brune's: the default shape fits them best,
    and the sharper corner of Boatwright (1980) misfits them more, with a
    lower fc and t* (or, once, fc at its upper bound); its energy has its
    own finite-bandwidth correction. A shape with an infinite energy
    (n <= 1.5) keeps its fit."""
    d = dataset()
    brune = s_fits()
    with pytest.warns(FitFailedWarning, match=re.escape(source.STATUS[4])):
        boat = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra(), gamma=2.0
        )
    explicit = source.fit_spectra(
        d.catalog, d.inventory, d.model, s_spectra(), n=2.0, gamma=1.0
    )
    pd.testing.assert_frame_equal(explicit, brune, check_exact=True)
    ok = boat.status == 0
    assert ok.sum() == 15
    assert (boat.misfit > 5 * brune.misfit).all()
    assert (boat.fc[ok] < brune.fc[ok]).all()
    assert (boat.t_star[ok] < brune.t_star[ok]).all()
    assert np.isfinite(boat.energy[ok]).all()
    flat = source.fit_spectra(
        *(d.catalog, d.inventory, d.model, s_spectra()),
        n=1.4,
        settings={"weighting": "no_weight"},
    )
    assert (flat.energy_status == 5).all() and flat.energy.isna().all()
    assert source.ENERGY_STATUS[5].startswith("no finite-bandwidth correction")
    # A spectrum of shape (3, 2) and fc 4 Hz is recovered with it, not with the
    # default.
    f = np.geomspace(0.5, 60, 60)
    per = [np.array([v]) for v in (2e4, 6.0, 2.5e3, 3.5e3, 3.5e3, 2.5e3, 3.5e3)]
    coeff = 4 * np.pi * 2500.0 * 3500.0**3 / (2.0 * 0.62)
    mw = source.source_spectrum(f, 3.0, 4.0, 0.01, n=3.0, gamma=2.0)
    signal = (source.seismic_moment(mw) / (coeff * 2e4))[None, :]
    args = (f, signal, signal * 1e-6, np.ones_like(signal), *per)
    shaped = _src.fit_spectra(*args, n=3.0, gamma=2.0, weighting="no_weight")
    brune_fit = _src.fit_spectra(*args, weighting="no_weight")
    assert shaped["status"][0] == 0
    np.testing.assert_allclose(shaped["fc"], 4.0, rtol=1e-5)
    np.testing.assert_allclose(shaped["mw"], 3.0, atol=1e-6)
    assert abs(brune_fit["fc"][0] - 4.0) > 0.1


def test_an_attenuation_that_may_be_none_leaves_q_unbounded():
    """Where the interval of t* reaches zero, that of Q has no upper end, and the
    fit is not in the average of Q."""
    f = np.geomspace(0.5, 40.0, 30)
    ripple = 0.02 * np.sin(np.arange(30))
    signal = np.array(
        [
            1e-17 * source.seismic_moment(source.source_spectrum(f, 3.0, 6.0, t) + r)
            for t, r in ((5e-4, ripple), (0.0, ripple), (0.02, ripple / 100))
        ]
    )
    per = [np.full(3, v) for v in (2e4, 6.0, 2.5e3, 3.5e3, 3.5e3, 2.5e3, 3.5e3)]
    out = pd.DataFrame(
        _src.fit_spectra(
            *(f, signal, 0 * signal, np.ones_like(signal), *per),
            weighting="no_weight",
            t_star=(0.0, 0.25),
        )
    )
    assert (out.status == 0).all()  # (the second has a t* of 0)
    reaches = out.t_star <= out.t_star_lower_uncertainty
    assert reaches.tolist() == [True, True, False]
    lower, upper = (out[f"quality_factor_{end}"] for end in ENDS)
    assert np.isposinf(upper).tolist() == [True, True, False]
    assert np.isposinf(out.quality_factor).tolist() == [False, True, False]
    assert (lower > 0).all() and (upper > 0).all()
    good = out.iloc[2]
    assert upper[2] == pytest.approx(
        6.0 / (good.t_star - good.t_star_lower_uncertainty) - good.quality_factor
    )
    codes = dict(event_id="a", network="XX", location="", channel="HHH", snr=9.0)
    table = out.assign(**codes, station=["A", "B", "C"])
    average = source.source_parameters(table, n_iqr=np.inf)
    assert average.t_star_count[0] == 3 and average.quality_factor_count[0] == 1
    assert average.quality_factor[0] == pytest.approx(good.quality_factor)


def test_energy_below_the_noise_has_its_own_status():
    """Noise above the signal leaves the fit (status 0) without an energy:
    energy status 3, no warning, and the energy averages without it."""
    d = dataset()
    spec = s_spectra()
    k = np.flatnonzero(
        spec.get_array("combined") & (labels(spec, "station") == "S002")
    )[0]
    noise = spec.get_array("noise").copy()
    noise[k] = 2 * spec.data[k]  # the fit weights are unchanged
    spec = with_coords(spec, noise=(spec.dims, noise))
    event = labels(spec, "event_id")[k]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
    lost = (fits.station == "S002") & (fits.event_id == event)
    assert (fits.status == 0).all()
    assert (fits.energy_status[lost] == 3).all()
    assert (fits.energy_status[~lost] == 0).all()
    assert fits[lost][["energy", "me", "apparent_stress"]].isna().all().all()
    np.testing.assert_array_equal(fits.mw, s_fits().mw)
    par = source.source_parameters(fits).set_index("event_id")
    assert par.energy_count[event] == 7 and par.mw_count[event] == 8
    assert dict(source.ENERGY_STATUS)[3].startswith("not positive")


def test_density_scales_the_moment():
    """That of the model, else the option."""
    d = dataset()
    assert "density" not in d.model.to_frame()

    def m0(model, **kw):
        fits = source.fit_spectra(d.catalog, d.inventory, model, s_spectra(), **kw)
        return fits.m0.to_numpy()

    half, double = m0(d.model, density=2500.0), m0(d.model, density=5000.0)
    np.testing.assert_array_equal(half, s_fits().m0)
    np.testing.assert_allclose(double / half, 2.0, rtol=1e-3)
    np.testing.assert_array_equal(m0(d.model.replace(density=5000.0)), double)
    # (the moment has the density at the source and that below the station)
    n = len(d.model.to_frame())
    layers = d.model.replace(density=np.linspace(2000.0, 3000.0, n))
    assert not np.isclose(m0(layers), half, rtol=1e-3).all()
    with pytest.raises(ValueError, match=r"^density: the velocity model has a density"):
        m0(layers, density=2700.0)
    with pytest.raises(ValueError, match=r"density: must be in kg/m³ .*2\.7"):
        m0(d.model, density=2.7)
    with pytest.raises(ValueError, match=r"density: must be in kg/m³.*2\.7"):
        m0(d.model.to_frame().assign(density=2.7))


def test_missing_station_coordinates_warn():
    d = dataset()
    inv = d.inventory.select(station="S00[1-7]")
    with pytest.warns(MissingStationWarning, match="S000"):
        fits = source.fit_spectra(d.catalog, inv, d.model, s_spectra())
    assert "S000" not in set(fits.station)


@pytest.mark.parametrize(
    ("spec", "kw", "match"),
    [
        ("no_phase", {}, "phase"),
        ("ok", dict(density=0.0), "density"),
        ("ok", dict(free_surface=-1.0), "free_surface"),
        ("ok", dict(radiation=0.0), "radiation"),
        ("ok", dict(settings={"weighting": "uniform"}), "weighting"),
        (
            "ok",
            dict(settings={"geom_spread_cutoff_distance": 1e5}),
            "'geom_spread_cutoff_distance' has no effect with geom_spread_model='r_p",
        ),
        (
            "ok",
            dict(
                settings={
                    "geom_spread_model": "boatwright",
                    "geom_spread_n_exponent": 1.2,
                }
            ),
            "'geom_spread_n_exponent' has no effect with geom_spread_model='boatw",
        ),
        ("ok", dict(settings={"geom_spread_n_exponent": -1.0}), "geom_spread_n_exp"),
        ("ok", dict(n=0.0), "n: must"),
        ("ok", dict(gamma=-2.0), "gamma"),
    ],
)
def test_bad_fit_inputs(spec, kw, match):
    d = dataset()
    spectra = {
        "no_phase": s_spectra().update_attrs(phase=None),
        "ok": s_spectra(),
    }[spec]
    with pytest.raises(ValueError, match=match):
        source.fit_spectra(d.catalog, d.inventory, d.model, spectra, **kw)
    with pytest.raises(TypeError, match=r"seis\.source\.spectra\(\) gives, not ndarr"):
        source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra().data)


def test_fit_spectra_read_the_dims_by_name():
    """Transposed spectra fit as the originals; spectra without a
    coordinate the fit reads, or with other dims, raise a ValueError
    naming it."""
    d = dataset()
    spec = s_spectra()

    def fit(spectra):
        return source.fit_spectra(d.catalog, d.inventory, d.model, spectra)

    flipped = spec.transpose("frequency", "spectrum")
    pd.testing.assert_frame_equal(fit(flipped), s_fits())
    with pytest.raises(ValueError, match="coordinate 'network' along spectrum, as"):
        fit(with_coords(spec, network=None))
    weight = spec.get_array("weight")[0]
    with pytest.raises(ValueError, match="'weight' along spectrum and frequency, as"):
        fit(with_coords(spec, weight=("frequency", weight)))
    with pytest.raises(ValueError, match=r"not \['spectrum', 'f'\]"):
        fit(seis.Patch(spec.data, None, ("spectrum", "f"), {"phase": "S"}))


def test_some_of_the_spectra_are_fitted_as_among_all():
    d = dataset()
    some = s_spectra().select(station="S00[1-3]", frequency=(0.0, 100.0))
    fits = source.fit_spectra(d.catalog, d.inventory, d.model, some)
    want = s_fits()[s_fits().station.isin(["S001", "S002", "S003"])]
    assert len(fits) == 2 * 3
    pd.testing.assert_frame_equal(fits, want.reset_index(drop=True))


def test_spectral_magnitudes():
    d = dataset()
    cat = source.spectral_magnitudes(d.catalog, s_fits())
    assert cat is not d.catalog
    for ev, mw in zip(cat, MW, strict=True):
        types = {m.magnitude_type: m for m in ev.magnitudes}
        assert set(types) == {"Mw", "Me"}
        assert ev.preferred_magnitude().magnitude_type == "Mw"
        assert types["Mw"].mag == pytest.approx(mw, abs=0.005)
        assert types["Mw"].station_count == 8
        assert "fc=" in types["Mw"].comments[0].text
        assert types["Mw"].origin_id == ev.preferred_origin().resource_id
    # One Mw and one Me station magnitude per fit, on its instrument; the
    # contributions' weighted mean is the event's magnitude.
    for ev in cat:
        sms = {s.resource_id.id: s for s in ev.station_magnitudes}
        assert len(sms) == 2 * 8
        assert {s.waveform_id.channel_code for s in sms.values()} == {"HH"}
        for mag in ev.magnitudes:
            contrib = mag.station_magnitude_contributions
            w = np.array([c.weight for c in contrib])
            m = np.array([sms[c.station_magnitude_id.id].mag for c in contrib])
            types = {
                sms[c.station_magnitude_id.id].station_magnitude_type for c in contrib
            }
            assert types == {mag.magnitude_type}
            assert w.sum() == pytest.approx(1.0)
            assert w @ m == pytest.approx(mag.mag, abs=1e-9)
    # The newest Mw is the preferred magnitude, not the Me after it.
    again = source.spectral_magnitudes(cat, s_fits())
    kinds = [m.magnitude_type for m in again[0].magnitudes]
    newest = [m for m in again[0].magnitudes if m.magnitude_type == "Mw"][-1]
    assert kinds.count("Mw") == 2 and again[0].preferred_magnitude() is newest
    # Tables give tables; the input is not changed.
    tables = T.to_tables(d.catalog)
    frames = copy.deepcopy(tables.as_dict())
    before = to_catalog(d.catalog)
    out = source.spectral_magnitudes(tables, s_fits())
    assert out is not tables and len(out.magnitudes) == 4
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])
    source.spectral_magnitudes(d.catalog, s_fits())
    assert d.catalog == before


def test_fits_of_a_csv(tmp_path):
    """It has NaN for an empty location code, and numbers for ids of digits."""
    d = dataset()
    ids = {event: str(k) for k, event in enumerate(d.truth.event_id)}
    tables = {
        name: df.assign(event_id=df["event_id"].map(ids)) if "event_id" in df else df
        for name, df in T.to_tables(d.catalog).as_dict().items()
    }
    fits = s_fits().assign(event_id=s_fits().event_id.map(ids))
    fits.to_csv(tmp_path / "fits.csv", index=False)
    read = pd.read_csv(tmp_path / "fits.csv")
    assert read["location"].isna().all() and read["event_id"].dtype == np.int64

    def found(fits):
        events = source.spectral_magnitudes(tables, fits).events
        return [
            (m.waveform_id.seed_string, m.station_magnitude_type, m.mag)
            for cell in events["station_magnitudes"]
            for m in cell
        ]

    assert len(found(fits)) == 2 * 2 * 8 and found(read) == found(fits)
    assert found(read)[0][0] == "XX.S000..HH"
    with pytest.raises(ValueError, match=r"^fits\.event_id: must be text, got 0\.0 "):
        found(read.astype({"event_id": float}))
    # A location 00 must be read as text, as it goes into the catalog.
    fits.assign(location="00").to_csv(tmp_path / "fits.csv", index=False)
    with pytest.raises(ValueError, match=r"^fits\.location: must be text, got 0 "):
        found(pd.read_csv(tmp_path / "fits.csv"))
    read = pd.read_csv(tmp_path / "fits.csv", dtype={"location": str})
    assert found(read)[0][0] == "XX.S000.00.HH"


def test_ids_that_are_partly_numbers():
    """pandas reads a long file in parts: the ids 1 and 2 of one as numbers, and
    those of the next as text."""
    truth = dataset().truth
    one, two = (s_fits()[s_fits()["event_id"] == event] for event in truth["event_id"])
    parts = (one[:4], 1), (two, 2), (one[4:], "1")
    fits = pd.concat(rows.assign(event_id=name) for rows, name in parts)
    average = source.source_parameters(fits)
    assert average["event_id"].tolist() == ["1", "2"]
    assert average["mw_count"].tolist() == [8, 8]
    np.testing.assert_allclose(average["mw"], truth["mw"], atol=0.01)


def test_fits_without_an_event():
    """Only those that are averaged need one."""
    fits = s_fits().astype({"event_id": object})
    fits.loc[3, "event_id"] = np.nan
    message = r"^fits\.event_id\[3\]: must name an event, got nan$"
    with pytest.raises(ValueError, match=message):
        source.source_parameters(fits)
    fits.loc[3, "status"] = 3
    assert source.source_parameters(fits)["mw_count"].tolist() == [7, 8]


def test_spectral_magnitudes_warn_for_events_without_one():
    d = dataset()
    fits = s_fits().copy()
    first = fits.event_id == fits.event_id[0]
    fits.loc[~first, "status"] = 3  # no usable fit of the second event
    fits.loc[first, "energy"] = np.nan  # no energy of the first
    with pytest.warns(FitFailedWarning, match="event/1"):
        cat = source.spectral_magnitudes(d.catalog, fits)
    assert [m.magnitude_type for m in cat[0].magnitudes] == ["Mw"]
    assert not cat[1].magnitudes
    assert {m.station_magnitude_type for m in cat[0].station_magnitudes} == {"Mw"}


def test_spectral_magnitudes_average_as_source_parameters():
    """Of the fits given, with the same outlier limit."""
    d = dataset()
    bad = s_fits().copy()
    bad.loc[0, "mw"] = 6.0
    for kw in ({}, {"n_iqr": np.inf}):
        par = source.source_parameters(bad, **kw)
        m = T.to_tables(source.spectral_magnitudes(d.catalog, bad, **kw)).magnitudes
        mw = m[m.magnitude_type == "Mw"]
        assert mw.magnitude.tolist() == par.mw.tolist()
        assert mw.station_count.tolist() == par.mw_stations.tolist()
    one = bad[bad.event_id != bad.event_id[0]]
    with pytest.warns(FitFailedWarning, match="event/0"):
        cat = source.spectral_magnitudes(d.catalog, one)
    assert [len(event.magnitudes) for event in cat] == [0, 2]


def test_geometry_uses_the_instrument_and_its_burial_depth():
    """A combined channel (``HHH``) takes the coordinates of its own
    instrument, not the station's first channel, and the depth below the
    sensor counts its burial."""
    from seis.core.geo import gps2dist_azimuth

    refs = pd.DataFrame(
        {
            "latitude": [0.0],
            "longitude": [0.0],
            "depth": [5000.0],
            "time": [pd.Timestamp("2020-01-01")],
            "resource_id": ["o"],
        },
        index=pd.Index(["e"], name="event_id"),
    )
    chan = pd.DataFrame(
        {
            "network": ["N", "N"],
            "station": ["S", "S"],
            "location": ["", "10"],
            "channel": ["HHZ", "HHN"],
            "latitude": [0.0, 0.1],
            "longitude": [0.1, 0.1],
            "elevation": [0.0, 300.0],
            "depth": [0.0, 200.0],
        }
    )
    rows = pd.DataFrame(
        {
            "event_id": ["e", "e"],
            "network": ["N", "N"],
            "station": ["S", "S"],
            "location": ["10", ""],
            "channel": ["HHH", "HHZ"],
        }
    )
    geo = C.geometry(rows, refs, chan)
    epi = [gps2dist_azimuth(0.0, 0.0, lat, 0.1)[0] for lat in (0.1, 0.0)]
    np.testing.assert_allclose(geo.elevation, [100.0, 0.0])
    np.testing.assert_allclose(
        geo.distance, [np.hypot(epi[0], 5100.0), np.hypot(epi[1], 5000.0)]
    )
    # a missing elevation is sea level
    unknown = C.geometry(rows, refs, chan.assign(elevation=np.nan))
    np.testing.assert_allclose(unknown.elevation, [-200.0, 0.0])


def test_station_magnitudes_round_trip(tmp_path):
    """Station magnitudes, their amplitudes and the contributions survive
    QuakeML and the event tables, for every input kind."""
    import obspy

    d = dataset()
    fits = s_fits()
    wa = source.wood_anderson(d.stream)

    def summary(cat):
        out = []
        for ev in cat:
            sms = {s.resource_id.id: s for s in ev.station_magnitudes}
            amps = {a.resource_id.id for a in ev.amplitudes}
            for mag in ev.magnitudes:
                for c in mag.station_magnitude_contributions:
                    sm = sms[c.station_magnitude_id.id]
                    linked = sm.amplitude_id is None or sm.amplitude_id.id in amps
                    out.append((mag.magnitude_type, round(sm.mag, 9), c.weight, linked))
        return sorted(out)

    want = None
    for events in (d.catalog, T.to_tables(d.catalog), T.to_pydantic(d.catalog)):
        out = source.spectral_magnitudes(events, fits)
        out = source.local_magnitudes(out, d.inventory, wa)
        cat = T.to_catalog(out)
        got = summary(cat)
        assert all(linked for *_, linked in got)
        assert len(got) == 2 * (16 + 8 + 8)  # ML per channel; Mw, Me per fit
        if want is None:
            want = got
        assert got == want
        path = tmp_path / "cat.xml"
        cat.write(str(path), format="QUAKEML")
        back = obspy.read_events(str(path))
        assert summary(back) == want
        assert summary(T.to_catalog(T.to_tables(back))) == want
        ref = back[0].magnitudes[-1].station_magnitude_contributions[0]
        assert ref.station_magnitude_id.get_referred_object() is not None
