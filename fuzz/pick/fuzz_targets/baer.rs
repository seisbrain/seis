//! Baer-Kradolfer: at most one pick, within the data.
#![no_main]

mod common;

use aseis_pick::{BaerParams, baer};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = b.trace(4000, specials);
    let rate = b.rate();
    let p = BaerParams {
        max_down: b.below(100),
        min_up: b.below(200),
        trigger_threshold: b.f64(-1.0, 20.0),
        update_threshold: b.f64(-1.0, 20.0),
        noise_window: b.below(5000),
        amplitude_window: b.below(5000),
    };
    let mut cf = vec![0.0; x.len()];
    if let Ok(Some(pk)) = baer(&x, rate, &p, Some(&mut cf)) {
        assert!(pk.index < x.len() && pk.quality <= 4);
    }
});
