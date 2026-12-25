//! Spectra of fuzzed windows: an error or spectra of the right shapes,
//! with non-negative values where computed.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;
use seis_source::spectrum::{Motion, Rows, SpectraParams, spectra};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let n_traces = 1 + b.below(3);
    let traces: Vec<Vec<f64>> = (0..n_traces).map(|_| b.trace(1500, specials)).collect();
    let rates = Array1::from_iter((0..n_traces).map(|_| b.rate()));
    let n = b.below(6);
    let trace = Array1::from_iter((0..n).map(|_| b.below(n_traces + 1) as i64));
    let col = |b: &mut Bytes| Array1::from_iter((0..n).map(|_| b.f64(-5.0, 20.0)));
    let (ss, se, ns, ne) = (col(&mut b), col(&mut b), col(&mut b), col(&mut b));
    let group = Array1::from_iter((0..n).map(|_| b.below(4) as i64 - 1));
    let p = SpectraParams {
        taper_halfwidth: b.f64(0.0, 0.5),
        smooth_width: b.f64(0.01, 1.0),
        frequency_min: b.f64(0.01, 5.0),
        frequency_max: b.f64(1.0, 60.0),
        motion: [Motion::Displacement, Motion::Velocity, Motion::Acceleration][b.below(3)],
    };
    let rows = Rows {
        trace: trace.view(),
        signal_start: ss.view(),
        signal_end: se.view(),
        noise_start: ns.view(),
        noise_end: ne.view(),
        group: group.view(),
    };
    let refs: Vec<&[f64]> = traces.iter().map(Vec::as_slice).collect();
    if let Ok(s) = spectra(&refs, rates.view(), &rows, &p) {
        let m = s.status.len();
        assert_eq!(s.signal.dim(), (m, s.frequency.len()));
        assert!(s.signal.iter().all(|v| v.is_nan() || *v >= 0.0));
        assert!(
            s.weight
                .iter()
                .all(|v| v.is_nan() || (*v > 0.0 && *v <= 1.0 + 1e-12))
        );
    }
});
