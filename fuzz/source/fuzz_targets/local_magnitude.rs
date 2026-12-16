//! Wood-Anderson simulation and local magnitudes of fuzzed traces.
#![no_main]

mod common;

use aseis_source::local::{DistanceCorrection, local_magnitudes, wood_anderson_traces};
use aseis_source::spectrum::Motion;
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let n_traces = b.below(3);
    let traces: Vec<Vec<f64>> = (0..n_traces).map(|_| b.trace(3000, specials)).collect();
    let refs: Vec<&[f64]> = traces.iter().map(Vec::as_slice).collect();
    let rates = Array1::from_iter((0..n_traces).map(|_| b.rate()));
    let motion = [Motion::Displacement, Motion::Velocity, Motion::Acceleration][b.below(3)];
    if let Ok(wa) = wood_anderson_traces(&refs, rates.view(), motion) {
        assert!(wa.iter().zip(&traces).all(|(w, t)| w.len() == t.len()));
    }
    let n = b.below(5);
    let trace = Array1::from_iter((0..n).map(|_| b.below(n_traces + 1) as i64));
    let col = |b: &mut Bytes, lo, hi| Array1::from_iter((0..n).map(|_| b.f64(lo, hi)));
    let (s, e, d) = (
        col(&mut b, -5.0, 30.0),
        col(&mut b, -5.0, 40.0),
        col(&mut b, -1.0, 1e6),
    );
    let corr = [
        DistanceCorrection::HuttonBoore1987,
        DistanceCorrection::BakunJoyner1984,
        DistanceCorrection::Iaspei2013,
    ][b.below(3)];
    if let Ok(m) = local_magnitudes(
        &refs,
        rates.view(),
        trace.view(),
        s.view(),
        e.view(),
        d.view(),
        corr,
    ) {
        assert_eq!(m.ml.len(), n);
        assert!(m.amplitude.iter().all(|a| a.is_nan() || *a >= 0.0));
    }
});
