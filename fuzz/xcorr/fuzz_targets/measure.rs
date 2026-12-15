//! The measurement over random traces, rows and parameters: an error or
//! one result per row, never a panic; measured rows are finite with
//! coefficients in [-1, 1], failed ones NaN.

#![no_main]

mod common;

use aseis_xcorr::{Combine, Params, Rows, measure};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array1, Array2};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let traces: Vec<Vec<f64>> = (0..b.below(4))
        .map(|_| {
            let n = b.below(200);
            b.floats(n, -1e3, 1e3)
        })
        .collect();
    let rates = Array1::from(b.floats(traces.len(), 0.5, 200.0));
    let (n, c) = (b.below(6), b.below(4));
    let ints =
        |b: &mut Bytes| Array2::from_shape_fn((n, c), |_| b.below(traces.len() + 2) as i64 - 1);
    let (t1, t2) = (ints(&mut b), ints(&mut b));
    let i1 = Array2::from_shape_vec((n, c), b.floats(n * c, -10.0, 210.0)).unwrap();
    let i2 = Array2::from_shape_vec((n, c), b.floats(n * c, -10.0, 210.0)).unwrap();
    let tt = b.bool().then(|| Array1::from(b.floats(n, -100.0, 100.0)));
    let rows = Rows {
        trace_1: t1.view(),
        index_1: i1.view(),
        trace_2: t2.view(),
        index_2: i2.view(),
        travel_time_1: tt.as_ref().map(|t| t.view()),
        travel_time_2: tt.as_ref().map(|t| t.view()),
    };
    let filtered = b.u8() % 4;
    let params = Params {
        pre: b.f64(0.0, 2.0),
        post: b.f64(0.0, 2.0),
        max_lag: b.f64(0.0, 1.0),
        freqmin: (filtered & 1 == 1).then(|| b.f64(0.01, 50.0)),
        freqmax: (filtered & 2 == 2).then(|| b.f64(0.01, 100.0)),
        corners: b.below(9),
        zerophase: b.bool(),
        padding: b.bool().then(|| b.f64(0.0, 5.0)),
        combine: if b.bool() {
            Combine::Mean
        } else {
            Combine::Best
        },
        allow_negative: b.bool(),
    };
    if let Ok(m) = measure(&traces, rates.view(), &rows, &params) {
        assert_eq!(m.status.len(), n);
        for r in 0..n {
            if m.status[r] == 0 {
                assert!(m.lag[r].is_finite() && m.cc[r].abs() <= 1.0);
            } else {
                assert!(m.cc[r].is_nan() && m.lag[r].is_nan());
            }
        }
    }
});
