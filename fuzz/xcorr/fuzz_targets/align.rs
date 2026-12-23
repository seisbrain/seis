//! Clustering and alignment by similarity over random traces (NaN,
//! infinities, empty and one-sample traces, any start times) and
//! parameters: an error or a result of the right shape, finite shifts and
//! coefficients in (0, 1]; `pairs` agrees bit for bit with the pairs of
//! `cluster`; `align` along the clustering gives finite shifts and labels
//! the clusters alike (or fails on a rate too small), and along a
//! clustering with random edits (lags, coefficients, dendrogram rows, lengths)
//! gives a result or an error, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_xcorr::align::{Params, align, cluster, pairs};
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
    assert_eq!(c.cluster.len(), n);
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
    // Along its own clustering, only a rate so small that a lag in seconds
    // overflows fails.
    match align(&traces, &rates, &starts, &c.pairs, &c.linkage, &params) {
        Ok(a) => {
            assert_eq!(a.shift.len(), n);
            assert_eq!(a.cluster, c.cluster);
            assert!(a.shift.iter().all(|s| s.is_finite()));
        }
        Err(e) => assert!(e.to_string().contains("rate is too small"), "{e}"),
    }
    // Random edits of the clustering.
    let mut edited = c.clone();
    for _ in 0..b.below(4) {
        match b.below(6) {
            0 if !edited.pairs.lag.is_empty() => {
                let k = b.below(edited.pairs.lag.len());
                edited.pairs.lag[k] = b.f64(-1e3, 1e3);
            }
            1 if !edited.pairs.cc.is_empty() => {
                let k = b.below(edited.pairs.cc.len());
                edited.pairs.cc[k] = if b.bool() { f64::NAN } else { 0.9 };
            }
            2 if !edited.linkage.is_empty() => {
                let k = b.below(edited.linkage.len());
                edited.linkage[k].a = b.below(2 * n + 2);
                edited.linkage[k].b = b.below(2 * n + 2);
                edited.linkage[k].count = b.below(n + 2);
            }
            3 if !edited.linkage.is_empty() => {
                let k = b.below(edited.linkage.len());
                edited.linkage[k].distance = b.f64(-1.0, 3.0);
            }
            4 => {
                edited.pairs.cc.push(0.5);
            }
            _ => {
                edited.linkage.truncate(b.below(n + 1));
            }
        }
    }
    let _ = align(
        &traces,
        &rates,
        &starts,
        &edited.pairs,
        &edited.linkage,
        &params,
    );
});
