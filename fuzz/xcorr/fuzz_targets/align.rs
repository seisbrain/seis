//! Clustering and alignment by similarity over random traces (NaN,
//! infinities, empty and one-sample traces, any start times) and
//! parameters: an error or a result of the right shape, finite shifts and
//! coefficients in (0, 1], never a panic; `pairs` agrees bit for bit with the
//! pairs of `cluster`.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_xcorr::align::{Params, cluster, pairs};
use seis_xcorr::linkage::Method;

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
    let Ok(c) = cluster(&traces, &rates, &starts, &params) else {
        return;
    };
    assert_eq!((c.cluster.len(), c.stack_cc.len()), (n, n));
    assert!(c.shift.len() == n && c.shift.iter().all(|s| s.is_finite()));
    assert_eq!(c.linkage.len(), n.saturating_sub(1));
    assert_eq!(c.pairs.cc.len(), n * n.saturating_sub(1) / 2);
    for (cc, lag) in c.pairs.cc.iter().zip(&c.pairs.lag) {
        assert_eq!(cc.is_nan(), lag.is_nan());
        assert!(cc.is_nan() || (*cc > 0.0 && *cc <= 1.0));
    }
    let p = pairs(&traces, &rates, &starts, params.max_lag).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&p.cc), bits(&c.pairs.cc));
    assert_eq!(bits(&p.lag), bits(&c.pairs.lag));
});
