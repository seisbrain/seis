//! AR-AIC on three components: picks within the data.
#![no_main]

mod common;

use aseis_pick::{ArParams, ar_aic};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let z = b.trace(3000, specials);
    let n: Vec<f64> = z.iter().rev().copied().collect();
    let e: Vec<f64> = z.iter().map(|v| v * 0.5).collect();
    let rate = b.rate();
    let p = ArParams {
        low: b.f64(0.0, 10.0),
        high: b.f64(0.0, 60.0),
        lta_p: b.f64(0.0, 3.0),
        sta_p: b.f64(0.0, 1.0),
        lta_s: b.f64(0.0, 6.0),
        sta_s: b.f64(0.0, 2.0),
        order_p: b.below(12),
        order_s: b.below(12),
        window_p: b.f64(0.0, 0.5),
        window_s: b.f64(0.0, 0.5),
        s_pick: b.bool(),
        legacy_obspy: b.bool(),
    };
    if let Ok(r) = ar_aic(&z, &n, &e, rate, &p) {
        assert!(r.p.is_none_or(|k| k < z.len()));
        assert!(r.s.is_none_or(|k| k < z.len()));
    }
});
