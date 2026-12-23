"""seis.source fits, event averages and spectral magnitudes against the
synthetic truth."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest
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
from seis.core import to_obspy
from seis.core.velocity import velocity_at
from seis.source import _catalog as C
from seis.warnings import (
    EnergyFailedWarning,
    FitFailedWarning,
    MagnitudeFailedWarning,
    MissingStationWarning,
    PoorFitWarning,
    SeisWarning,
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
    assert (fits.mw_lower > 0).all() and (fits.mw_lower == fits.mw_upper).all()
    assert (fits.m0_lower < fits.m0_upper).all()
    assert set(fits.phase) == {"S"}
    # The apparent stress interval comes from the moment's (SourceSpec 1.8
    # adds the value to its upper end).
    mu_er = fits.apparent_stress * fits.m0
    m0_low = fits.m0 - fits.m0_lower
    np.testing.assert_allclose(
        fits.apparent_stress + fits.apparent_stress_upper, mu_er / m0_low, rtol=1e-9
    )


def test_radiated_energy_matches_the_brune_closed_form():
    """SourceSpec's S-wave energy of a Brune source,
    ``8π ρ β F⁻² ∫ (2π f r Ω(f))² df (1 + 1/15.6)`` with the attenuation
    removed, is ``8π ρ β F⁻² π³ (r Ω0)² fc³ (1 + 1/15.6)`` over the whole
    band; the band-limited estimate with the finite-bandwidth correction
    is within 8% of it (the correction uses the fitted fc, 1.5% off at
    most, and the noise and smoothing add the rest)."""
    fits = s_fits()
    d = dataset()
    refs = C.origins(T.to_tables(d.catalog))
    rho, free, rad = 2500.0, 2.0, 0.62
    beta_r = velocity_at(d.model, 0.0, "S")
    for e, row in d.truth.iterrows():
        f = fits[fits.event_id == row.event_id]
        beta_s = velocity_at(d.model, refs.loc[row.event_id, "depth"], "S")
        coeff = 4 * np.pi * rho * beta_s**2.5 * beta_r**0.5 / (free * rad)
        r_omega0 = row.m0 / coeff
        er = (
            8
            * np.pi
            * rho
            * beta_r
            / free**2
            * np.pi**3
            * r_omega0**2
            * FC[e] ** 3
            * (1 + 1 / 15.6)
        )
        np.testing.assert_allclose(f.energy, er, rtol=0.08)
        assert f.me.median() < MW[e]


@pytest.mark.parametrize(
    "function, old, new",
    [
        ("spectra", "freq_min", "freqmin"),
        ("fit_spectra", "energy_freq_max", "energy_freqmax"),
        ("fit_spectra", "radiation_s", "s_radiation"),
        ("fit_spectra_arrays", "radiation_p", "p_radiation"),
    ],
)
def test_former_keywords_name_the_new_one(function, old, new):
    n_inputs = {"spectra": 2, "fit_spectra": 4, "fit_spectra_arrays": 12}
    args = (None,) * n_inputs[function]
    with pytest.raises(TypeError, match=f"'{old}': use {new}$"):
        getattr(source, function)(*args, **{old: 1.0})


def test_one_station_has_no_uncertainty():
    """A standard deviation of one value, 0, would say that it is exact."""
    fits, d = s_fits(), dataset()
    one = fits[(fits.station == "S001") | (fits.event_id != fits.event_id[0])]
    twin = one.iloc[[0]].assign(location="10", mw=one.mw.iloc[0] + 0.01)
    for table in (one, pd.concat([one, twin], ignore_index=True)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            par = source.source_parameters(table)
            cat = source.spectral_magnitudes(d.catalog, table, par)
        ends = [c for c in par if c.endswith(("_lower", "_upper"))]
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
    assert (par.stress_drop_lower > 0).all()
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


def test_averaged_fits_name_the_fits_of_each_average():
    fits = s_fits()
    bad = fits.copy()
    bad.index = bad.index + 100  # the index is kept
    bad.loc[100, "mw"] = 6.0  # an outlier of mw only
    bad.loc[101, "status"] = 3  # used by none
    bad.loc[102, ["fc_lower", "fc_upper"]] = np.nan  # no fc interval
    used = source.averaged_fits(bad)
    par = source.source_parameters(bad)
    assert used.index.equals(bad.index)
    assert used[bad.columns].equals(bad)
    for name in ("mw", "m0", "fc", "t_star", "radius", "stress_drop"):
        counts = used.groupby("event_id", sort=False)[f"{name}_used"].sum()
        assert counts.to_numpy().tolist() == par[f"{name}_count"].tolist(), name
    assert not used.loc[100, "mw_used"] and used.loc[100, "fc_used"]
    assert not used.loc[101, [c for c in used if c.endswith("_used")]].any()
    assert not used.loc[102, "fc_used"] and used.loc[102, "mw_used"]
    stations = used[used["mw_used"]].groupby("event_id", sort=False)["station"]
    assert stations.nunique().tolist() == par["mw_stations"].tolist()
    assert source.averaged_fits(bad, n_iqr=np.inf).loc[100, "mw_used"]
    with pytest.raises(ValueError, match="n_iqr"):
        source.averaged_fits(bad, n_iqr=-1.0)


def test_source_parameters_skip_failed_fits_and_need_a_fit_table():
    fits = s_fits().copy()
    fits.loc[fits.event_id == fits.event_id[0], "status"] = 3
    par = source.source_parameters(fits)
    assert len(par) == 1
    with pytest.raises(ValueError, match="fit_spectra"):
        source.source_parameters(pd.DataFrame({"mw": [1.0]}))
    with pytest.raises(ValueError, match="n_iqr"):
        source.source_parameters(fits, n_iqr=-1.0)
    # Columns of fit_spectra_arrays without some parameters still average.
    narrow = s_fits()[
        ["event_id", "network", "station", "status", "mw", "mw_lower", "mw_upper"]
    ]
    out = source.source_parameters(narrow)
    assert np.isnan(out.fc).all() and np.isfinite(out.mw).all()
    # Their station magnitudes have no location or channel.
    cat = source.spectral_magnitudes(dataset().catalog, narrow, out)
    codes = {s.waveform_id.channel_code for s in cat[0].station_magnitudes}
    assert codes <= {None, ""}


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
        dict(weighting="uniform"),
        dict(geometric_spreading="boatwright", spreading_cutoff=1e5),
        dict(radius_constant=0.21, energy_freqmin=1.0, energy_freqmax=20.0),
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


def test_radiation_coefficients_scale_the_moment():
    """``s_radiation`` divides an S fit's moment: half the coefficient is
    twice the moment, 2/3 log10(2) more Mw. ``p_radiation`` does not touch
    it (it is P's)."""
    d = dataset()

    def mw(**kw):
        fits = source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)
        return source.source_parameters(fits).mw.to_numpy()

    default = mw()
    half = mw(s_radiation=source.DEFAULTS["s_radiation"] / 2.0)
    np.testing.assert_allclose(half - default, 2.0 / 3.0 * np.log10(2.0), rtol=1e-9)
    np.testing.assert_array_equal(mw(p_radiation=0.1), default)


def test_equal_bounds_fix_t_star_and_fc():
    """Equal bounds fix t* (the fc-t* trade-off test): at the truth the
    fit recovers fc, t* has no uncertainty; fixed lower, fc drops. A fixed
    fc is not at a bound (no status 3 or 4)."""
    d = dataset()

    def fit(**kw):
        return source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)

    fixed = fit(t_star_min=T_STAR, t_star_max=T_STAR)
    assert (fixed.status == 0).all()
    assert (fixed.t_star == T_STAR).all()
    assert (fixed.t_star_lower == 0).all() and (fixed.t_star_upper == 0).all()
    assert (fixed.fc_lower > 0).all()
    for e, row in d.truth.iterrows():
        np.testing.assert_allclose(
            fixed.fc[fixed.event_id == row.event_id], FC[e], rtol=0.03
        )
    low = fit(t_star_min=0.005, t_star_max=0.005)
    assert (low.status == 0).all()
    assert (low.fc < s_fits().fc).all()
    # No attenuation: t* fixed at 0, Q infinite with no interval.
    none = fit(t_star_min=0.0, t_star_max=0.0)
    assert (none.status == 0).all() and (none.t_star == 0).all()
    assert np.isposinf(none.quality_factor).all()
    assert (none.quality_factor_lower == 0).all()
    assert (none.quality_factor_upper == 0).all()
    fc = fit(fc_min=5.0, fc_max=5.0)
    assert (fc.status == 0).all() and (fc.fc == 5.0).all()
    assert (fc.fc_lower == 0).all()
    with pytest.raises(ValueError, match="t_star_max"):
        fit(t_star_min=0.03, t_star_max=0.02)


def test_t_star_at_a_bound_is_marked_and_counts():
    """fc makes up for a t* beyond its bound: a column marks such fits, which
    keep their status and count in the averages, as in SourceSpec. A fixed t*
    is at no bound, nor is that of a fit without values."""
    d = dataset()

    def fit(**kw):
        return source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = fit(t_star_min=T_STAR / 2, t_star_max=2 * T_STAR)
        less = fit(t_star_max=T_STAR / 2)
        fixed = fit(t_star_min=T_STAR / 2, t_star_max=T_STAR / 2)
        average = source.source_parameters(less)
        without = source.source_parameters(less[~less.t_star_at_bound])
    assert inside.t_star_at_bound.dtype == bool and not inside.t_star_at_bound.any()
    assert (less.status == 0).all() and less.t_star_at_bound.all()
    assert (fixed.status == 0).all() and not fixed.t_star_at_bound.any()
    assert (average.n_stations == 8).all() and without.empty
    assert source.averaged_fits(less)["mw_used"].any()
    # Less attenuation than the true one: a lower fc makes up for it.
    assert (average.fc.to_numpy() < np.array(FC)).all()
    # (With t* too high, some fits reach the upper bound of fc instead.)
    with pytest.warns(FitFailedWarning, match=r"\(status 4\)"):
        more = fit(t_star_min=2 * T_STAR)
    assert set(more.status) == {0, 4}
    assert more.t_star_at_bound[more.status == 0].all()
    with pytest.warns(FitFailedWarning, match=r"^16 .*\(status 1\)"):
        none = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra().select(frequency=(5.0, 5.4))
        )
    assert none.t_star.isna().all() and not none.t_star_at_bound.any()


def test_noisy_events_warn():
    """Noise lowers fc and the stress drop of all stations alike."""
    kw = dict(n_events=2, n_stations=8, mw=3.0, fc=8.0, t_star=T_STAR)

    def average(noise):
        d = source_example(**kw, noise=noise)
        fits = source.fit_spectra(
            d.catalog, d.inventory, d.model, source.spectra(d.catalog, d.stream)
        )
        return fits, source.source_parameters(fits)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fits, good = average(0.005)
        source.source_parameters(fits.drop(columns="snr"))
        source.source_parameters(fits.assign(snr=np.nan))  # no noise
    np.testing.assert_allclose(good.fc, 8.0, rtol=0.05)
    match = r"^2 event.*signal-to-noise ratio \(snr\) below 5: .*event/0 \([23]\.\d\)"
    with pytest.warns(PoorFitWarning, match=match) as got:
        _, noisy = average(0.03)
    assert len(got) == 1
    assert (noisy.fc + 2 * noisy.fc_upper < 8.0).any()


@pytest.mark.parametrize("name", ["quality_factor", "radius"])
def test_values_without_an_upper_bound_judge_no_outlier(name):
    """They are not averaged, so the one with a bound is, however far from them."""
    table = pd.DataFrame({"event_id": "a", "network": "XX", "station": [*"ABCDE"]})
    table = table.assign(status=0, mw=3.0, fc=5.0)
    table[name] = [6000.0, 6100.0, 5900.0, 6000.0, 300.0]
    table[f"{name}_lower"] = 100.0
    table[f"{name}_upper"] = [np.inf] * 4 + [100.0]
    out = source.source_parameters(table)
    assert out[name][0] == pytest.approx(300.0, rel=1e-12)
    assert out[f"{name}_count"][0] == 1
    assert source.averaged_fits(table)[f"{name}_used"].tolist() == [False] * 4 + [True]
    # With a bound they do: it is the outlier.
    out = source.source_parameters(table.assign(**{f"{name}_upper": 100.0}))
    assert out[f"{name}_count"][0] == 4 and out[name][0] > 5900


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
def test_missing_values_of_nullable_types_are_nan(backend):
    """An event whose snr is not known has its averages, and no warning."""
    plain = s_fits().assign(snr=lambda x: x.snr.where(x.event_id != x.event_id[0]))
    fits = plain.convert_dtypes(dtype_backend=backend)
    assert fits.snr.isna().sum() == 8 and fits.snr[0] is pd.NA
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pd.testing.assert_frame_equal(
            source.source_parameters(fits), source.source_parameters(plain)
        )
    # (what pandas makes of a column with pd.NA and numbers, too)
    objects = plain.astype({"snr": object, "mw_upper": object})
    objects.loc[plain.snr.isna(), ["snr", "mw_upper"]] = pd.NA
    unknown = plain.assign(mw_upper=plain.mw_upper.where(plain.snr.notna()))
    pd.testing.assert_frame_equal(
        source.source_parameters(objects), source.source_parameters(unknown)
    )
    # The other event is named.
    noisy = fits.assign(snr=fits.snr * 0 + 2)
    with pytest.warns(PoorFitWarning, match=r"^1 event.*event/1 \(2\.0\)"):
        source.source_parameters(noisy)


def test_spectral_shapes():
    """The synthetic pulses are Brune's: the default shape fits them best,
    and the sharper corner of Boatwright (1980) misfits them more, with a
    lower fc and t* (or, once, fc at its upper bound); its energy has its
    own finite-bandwidth correction. A shape with an infinite energy
    (n <= 1.5) keeps its fit and warns about the energy."""
    d = dataset()
    brune = s_fits()
    with pytest.warns(FitFailedWarning, match="status 4"):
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
    with pytest.warns(EnergyFailedWarning, match="energy status 5"):
        flat = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra(), n=1.4, weighting="uniform"
        )
    assert (flat.energy_status == 5).all() and flat.energy.isna().all()
    assert source.ENERGY_STATUS[5].startswith("no finite-bandwidth correction")
    # The array layer passes the shape on: a spectrum of shape (3, 2) and
    # fc 4 Hz is recovered with it, not with the default.
    f = np.geomspace(0.5, 60, 60)
    per = [[v] for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3500.0, 0.62)]
    coeff = 4 * np.pi * 2500.0 * 3500.0**3 / (2.0 * 0.62)
    mw = source.source_spectrum(f, 3.0, 4.0, 0.01, n=3.0, gamma=2.0)
    signal = (source.seismic_moment(mw) / (coeff * 2e4))[None, :]
    args = (f, signal, signal * 1e-6, np.ones_like(signal), *per)
    shaped = source.fit_spectra_arrays(*args, n=3.0, gamma=2.0, weighting="uniform")
    brune_fit = source.fit_spectra_arrays(*args, weighting="uniform")
    assert shaped["status"][0] == 0
    np.testing.assert_allclose(shaped["fc"], 4.0, rtol=1e-5)
    np.testing.assert_allclose(shaped["mw"], 3.0, atol=1e-6)
    assert abs(brune_fit["fc"][0] - 4.0) > 0.1


@pytest.mark.parametrize(("place", "name"), [(6, "source"), (9, "station")])
def test_an_array_of_densities_in_g_cm3_is_refused(place, name):
    """(The catalog function's is in `tests/core/test_support.py`.)"""
    f, one = np.geomspace(0.5, 60, 60), np.ones((1, 60))
    per = [[v] for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3500.0, 0.62)]
    args = [f, one, one, one, *per]
    source.fit_spectra_arrays(*args)
    args[place] = [2.5]
    with pytest.raises(ValueError, match=rf"{name}_density: must be in kg/m³ .*2\.5"):
        source.fit_spectra_arrays(*args)


@pytest.mark.parametrize("none", [np.nan, 0.0, -1.0, np.inf])
@pytest.mark.parametrize(("place", "name"), [(6, "source"), (9, "station")])
def test_a_missing_density_hides_no_other(place, name, none):
    """A row without one fails alone, and those in g/cm³ are refused."""
    f, one = np.geomspace(0.5, 60, 60), np.ones((2, 60))
    per = [[v, v] for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3500.0, 0.62)]
    args = [f, one, one, one, *per]
    args[place] = [2500.0, none]
    status = source.fit_spectra_arrays(*args)["status"]
    assert source.STATUS[status[1]] != source.STATUS[status[0]]
    args[place] = [none, 2.5]
    with pytest.raises(ValueError, match=rf"{name}_density: must be in kg/m³ .*2\.5"):
        source.fit_spectra_arrays(*args)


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
    per = [np.full(3, v) for v in (2e4, 6.0, 2.5e3, 3.5e3, 3.5e3, 2.5e3, 3.5e3, 0.62)]
    out = pd.DataFrame(
        source.fit_spectra_arrays(
            *(f, signal, 0 * signal, np.ones_like(signal), *per),
            weighting="uniform",
            t_star_min=0.0,
        )
    )
    assert (out.status == 0).all()
    reaches = out.t_star <= out.t_star_lower
    assert reaches.tolist() == [True, True, False]
    assert np.isposinf(out.quality_factor_upper).tolist() == [True, True, False]
    assert np.isposinf(out.quality_factor).tolist() == [False, True, False]
    assert (out.quality_factor_lower > 0).all() and (out.quality_factor_upper > 0).all()
    good = out.iloc[2]
    assert good.quality_factor_upper == pytest.approx(
        6.0 / (good.t_star - good.t_star_lower) - good.quality_factor
    )
    table = out.assign(event_id="a", network="XX", station=["A", "B", "C"])
    used = source.averaged_fits(table, n_iqr=np.inf)
    assert used.quality_factor_used.tolist() == [False, False, True]
    assert used.t_star_used.all()


def test_failed_fits_warn_and_keep_their_rows():
    d = dataset()
    with pytest.warns(FitFailedWarning, match="status 5"):
        fits = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra(), max_misfit=1e-9
        )
    assert (fits.status == 5).all() and len(fits) == 16
    assert source.source_parameters(fits).empty


def test_energy_below_the_noise_has_its_own_status_and_warning():
    """Noise above the signal leaves the fit (status 0) without an energy:
    energy status 3, one warning naming the fit, and the energy averages
    without it."""
    d = dataset()
    spec = s_spectra()
    k = np.flatnonzero(
        spec.get_array("combined") & (labels(spec, "station") == "S002")
    )[0]
    noise = spec.get_array("noise").copy()
    noise[k] = 2 * spec.data[k]  # the fit weights are unchanged
    spec = with_coords(spec, noise=(spec.dims, noise))
    event = labels(spec, "event_id")[k]
    message = r"1 fits.*XX\.S002\.\.HHH \(energy status 3\)"
    with pytest.warns(EnergyFailedWarning, match=message):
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


def test_energy_warnings_are_one_per_call_and_only_for_good_fits():
    d = dataset()
    # An energy band without two frequencies: status 2 for every fit, named
    # in one warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        band = source.fit_spectra(
            d.catalog, d.inventory, d.model, s_spectra(), energy_freqmin=1e4
        )
    assert [type(w.message) for w in caught] == [EnergyFailedWarning]
    assert str(caught[0].message).startswith("16 fits")
    assert (band.status == 0).all() and (band.energy_status == 2).all()
    # Rejected fits without an energy get only their FitFailedWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        failed = source.fit_spectra(
            d.catalog,
            d.inventory,
            d.model,
            s_spectra(),
            max_misfit=1e-9,
            energy_freqmin=1e4,
        )
    assert [type(w.message) for w in caught] == [FitFailedWarning]
    assert (failed.status == 5).all() and (failed.energy_status == 2).all()


def test_density_scales_the_moment():
    d = dataset()
    fits = source.fit_spectra(
        d.catalog, d.inventory, d.model, s_spectra(), density=5000
    )
    np.testing.assert_allclose(fits.m0 / s_fits().m0, 2.0, rtol=1e-3)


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
        ("ok", dict(weighting="snr"), "weighting"),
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
    with pytest.raises(TypeError, match="phase"):
        source.fit_spectra(d.catalog, d.inventory, d.model, s_spectra(), phase="P")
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
    par = source.source_parameters(s_fits())
    cat = source.spectral_magnitudes(d.catalog, s_fits(), par)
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
    # An event with a preferred magnitude keeps it.
    again = source.spectral_magnitudes(cat, s_fits(), par)
    assert again[0].preferred_magnitude().resource_id == cat[0].preferred_magnitude_id
    # Tables give tables; the input is not changed.
    tables = T.to_tables(d.catalog)
    frames = copy.deepcopy(tables.as_dict())
    before = to_obspy(d.catalog)
    out = source.spectral_magnitudes(tables, s_fits(), par)
    assert out is not tables and len(out.magnitudes) == 4
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])
    source.spectral_magnitudes(d.catalog, s_fits(), par)
    assert d.catalog == before
    with pytest.raises(TypeError, match="inplace"):
        source.spectral_magnitudes(tables, s_fits(), par, inplace=True)


def test_spectral_magnitudes_warn_for_events_without_one():
    d = dataset()
    fits = s_fits().copy()
    first = fits.event_id == fits.event_id[0]
    fits.loc[~first, "status"] = 3  # no usable fit of the second event
    fits.loc[first, "energy"] = np.nan  # no energy of the first
    par = source.source_parameters(fits)
    with pytest.warns(MagnitudeFailedWarning, match="event/1"):
        cat = source.spectral_magnitudes(d.catalog, fits, par)
    assert [m.magnitude_type for m in cat[0].magnitudes] == ["Mw"]
    assert not cat[1].magnitudes
    assert {m.station_magnitude_type for m in cat[0].station_magnitudes} == {"Mw"}
    with pytest.raises(ValueError, match="source_parameters"):
        source.spectral_magnitudes(d.catalog, fits, par.drop(columns="me"))
    # Parameters of other fits, or of several calls, are refused.
    other = fits.copy()
    other.loc[0, "mw"] += 0.5
    with pytest.raises(ValueError, match="not the source_parameters"):
        source.spectral_magnitudes(d.catalog, other, par)
    mixed = pd.concat([par, source.source_parameters(fits, n_iqr=1.0)])
    with pytest.raises(ValueError, match="one source_parameters"):
        source.spectral_magnitudes(d.catalog, fits, mixed)


@pytest.mark.parametrize(
    "change",
    ["energy", "me_upper", "mw_stations", "fc", "drop_event", "twin_event"],
)
def test_spectral_magnitudes_check_every_parameter_they_use(change):
    """Parameters with the right Mw but another value used (the energy,
    an uncertainty, a count, a comment's value) or other events are
    refused, naming what differs."""
    d = dataset()
    fits = s_fits()
    par = source.source_parameters(fits)
    if change == "drop_event":
        par, name = par.iloc[1:], "event_id"
    elif change == "twin_event":
        par, name = pd.concat([par, par.iloc[:1]]), "event_id"
    else:
        par, name = par.copy(), change
        par.loc[0, change] *= 2
    with pytest.raises(ValueError, match=f"{name} differs"):
        source.spectral_magnitudes(d.catalog, fits, par)


def test_spectral_magnitudes_use_the_checked_parameters():
    """The magnitudes are the parameters as checked: numeric event ids of
    string ones (``1`` of ``"1"``) still reach their events, a station
    count must be equal, not close, and a negative outlier limit is refused
    as by source_parameters()."""
    d = dataset()
    fits = s_fits()
    ids = {e: str(k + 1) for k, e in enumerate(fits["event_id"].unique())}
    tables = T.to_tables(d.catalog).as_dict()
    for name, df in tables.items():
        if "event_id" in df.columns:
            tables[name] = df.assign(event_id=df["event_id"].replace(ids))
    renamed = fits.assign(event_id=fits["event_id"].map(ids))
    par = source.source_parameters(renamed)
    numeric = par.assign(event_id=par["event_id"].astype(int))
    with warnings.catch_warnings():
        # seis's own warnings only: third-party ones (obsplus's on import)
        # are not this test's.
        warnings.filterwarnings("error", category=SeisWarning)
        out = source.spectral_magnitudes(tables, renamed, numeric)
    mw = out.magnitudes[out.magnitudes["magnitude_type"] == "Mw"]
    assert mw["event_id"].tolist() == ["1", "2"]
    np.testing.assert_allclose(mw["mag"], par["mw"])
    near = par.astype({"mw_stations": float})
    near.loc[0, "mw_stations"] -= 1e-10
    with pytest.raises(ValueError, match="mw_stations differs"):
        source.spectral_magnitudes(tables, renamed, near)
    with pytest.raises(ValueError, match="n_iqr must be non-negative"):
        source.spectral_magnitudes(tables, renamed, par.assign(n_iqr=-np.inf))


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
        par = source.source_parameters(fits)
        out = source.spectral_magnitudes(events, fits, par)
        out = source.local_magnitudes(out, d.inventory, wa)
        cat = T.to_obspy(out)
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
        assert summary(T.to_obspy(T.to_tables(back))) == want
        ref = back[0].magnitudes[-1].station_magnitude_contributions[0]
        assert ref.station_magnitude_id.get_referred_object() is not None
