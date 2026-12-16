//! Alignment by similarity over random traces (NaN, infinities, empty and
//! one-sample traces, any start times) and parameters: an error or a
//! result of the right shape, finite shifts and coefficients in (0, 1];
//! `pairs` agrees with the pairs of `align`.

#![no_main]

mod common;

use aseis_xcorr::align::{Params, align, pairs};
use aseis_xcorr::linkage::Method;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(7);
    let traces: Vec<Vec<f64>> = (0..n)
        .map(|_| {
            let len = b.below(120);
            b.floats(len, -1e3, 1e3)
        })
        .collect();
    let rate = if b.bool() { 100.0 } else { b.f64(0.0, 500.0) };
    let mut rates = vec![rate; n];
    if n > 0 && b.below(8) == 0 {
        rates[n - 1] = 40.0;
    }
    let starts = b.floats(n, -1.0, 1.0);
    let params = Params {
        max_lag: b.f64(0.0, 0.5),
        linkage: Method::from_name(Method::NAMES[b.below(4)]).unwrap(),
        min_cc: b.f64(-1.0, 1.0),
    };
    let Ok(a) = align(&traces, &rates, &starts, &params) else {
        return;
    };
    assert_eq!(a.shift.len(), n);
    assert_eq!(a.cluster.len(), n);
    assert_eq!(a.linkage.len(), n.saturating_sub(1));
    assert_eq!(a.pairs.cc.len(), n * n.saturating_sub(1) / 2);
    assert!(a.shift.iter().all(|s| s.is_finite()));
    for (cc, s) in a.pairs.cc.iter().zip(&a.pairs.status) {
        assert!(*s != 0 || (*cc > 0.0 && *cc <= 1.0));
    }
    let p = pairs(&traces, &rates, &starts, params.max_lag).unwrap();
    assert_eq!(p.status, a.pairs.status);
});
