//! Source-model fits (any shape) of fuzzed spectra: an error or one fit
//! per spectrum, its parameters within their bounds when it succeeds.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array1, Array2};
use seis_source::fit::{FitInputs, FitParams, Phase, SpreadingModel, Weighting, fit_spectra};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nf = b.below(40);
    let n = b.below(3);
    let frequency = Array1::from_iter((0..nf).map(|k| 0.5 * 1.1f64.powi(k as i32)));
    let shape = (b.f64(-12.0, -6.0), b.f64(0.3, 20.0), b.f64(0.0, 0.1));
    let spec = |b: &mut Bytes, raw: bool| {
        Array2::from_shape_fn((n, nf), |(_, k)| {
            if raw {
                b.f64(-1e-6, 1e-6)
            } else {
                let f = frequency[k];
                10f64.powf(shape.0) / (1.0 + (f / shape.1).powi(2))
                    * (-std::f64::consts::PI * f * shape.2).exp()
            }
        })
    };
    let raw = b.bool();
    let signal = spec(&mut b, raw);
    let noise = signal.mapv(|v| v * 0.01);
    let weight = Array2::from_shape_fn((n, nf), |_| b.f64(0.0, 1.0));
    let per = |b: &mut Bytes, lo, hi| Array1::from_iter((0..n).map(|_| b.f64(lo, hi)));
    let distance = per(&mut b, 1.0, 1e6);
    let travel = per(&mut b, 0.0, 100.0);
    let (rs, vs, bs, rr, vr) = (
        per(&mut b, 1000.0, 3000.0),
        per(&mut b, 1000.0, 8000.0),
        per(&mut b, 500.0, 5000.0),
        per(&mut b, 1000.0, 3000.0),
        per(&mut b, 500.0, 8000.0),
    );
    let radiation = per(&mut b, 0.0, 1.0);
    let x = FitInputs {
        frequency: frequency.view(),
        signal: signal.view(),
        noise: noise.view(),
        weight: weight.view(),
        distance: distance.view(),
        travel_time: travel.view(),
        source_density: rs.view(),
        source_velocity: vs.view(),
        source_shear_velocity: bs.view(),
        station_density: rr.view(),
        station_velocity: vr.view(),
        radiation: radiation.view(),
    };
    // Now and then a fixed t* or fc (equal bounds).
    let t_star_min = b.f64(0.0, 0.05);
    let t_star_max = if b.bool() {
        t_star_min
    } else {
        b.f64(0.05, 0.3)
    };
    let fc_min = b.bool().then(|| b.f64(0.01, 5.0));
    let fc_max = if b.bool() {
        fc_min
    } else {
        b.bool().then(|| b.f64(5.0, 100.0))
    };
    let p = FitParams {
        phase: if b.bool() { Phase::P } else { Phase::S },
        weighting: if b.bool() {
            Weighting::Noise
        } else {
            Weighting::Uniform
        },
        geometric_spreading: if b.bool() {
            SpreadingModel::PowerLaw
        } else {
            SpreadingModel::Boatwright
        },
        t_star_min,
        t_star_max,
        fc_min,
        fc_max,
        max_misfit: b.bool().then(|| b.f64(0.0, 1.0)),
        energy_freq_min: b.bool().then(|| b.f64(0.0, 5.0)),
        n: if b.bool() { 2.0 } else { b.f64(0.0, 6.0) },
        gamma: if b.bool() { 1.0 } else { b.f64(0.0, 6.0) },
        ..FitParams::default()
    };
    if let Ok(fits) = fit_spectra(&x, &p) {
        assert_eq!(fits.len(), n);
        for f in &fits {
            // An energy, and only an energy, with energy status 0.
            assert_eq!(f.energy_status == 0, f.energy > 0.0 && f.energy.is_finite());
            assert_eq!(f.energy_status == 1, f.status != 0 && f.mw.value.is_nan());
            // Status 5 never for the Brune shape (its statuses are as
            // before the shapes were added).
            if f.energy_status == 5 {
                assert!(!p.shape().is_brune(), "{p:?} {f:?}");
            }
        }
        for f in fits.iter().filter(|f| f.status == 0) {
            assert!(f.mw.value.is_finite() && f.fc.value > 0.0);
            assert!(
                f.t_star.value >= p.t_star_min - 1e-12 && f.t_star.value <= p.t_star_max + 1e-12
            );
            // A fixed parameter keeps its value, with no error.
            if p.t_star_min == p.t_star_max {
                assert_eq!((f.t_star.value, f.t_star.lower), (p.t_star_min, 0.0));
            }
            if let (Some(lo), Some(hi)) = (p.fc_min, p.fc_max)
                && lo == hi
            {
                assert_eq!((f.fc.value, f.fc.lower), (lo, 0.0));
            }
        }
    }
});
