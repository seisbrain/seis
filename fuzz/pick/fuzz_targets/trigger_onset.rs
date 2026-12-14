//! Trigger logic on arbitrary functions: triggers are ordered, within the
//! data and no longer than the limit.
#![no_main]

mod common;

use aseis_pick::trigger_onset;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(500);
    let cf: Vec<f64> = (0..n).map(|_| b.f64(-5.0, 10.0)).collect();
    let (on, off) = (b.f64(-5.0, 10.0), b.f64(-5.0, 10.0));
    let max_len = if b.bool() { Some(b.below(50)) } else { None };
    let delete = b.bool();
    if let Ok(t) = trigger_onset(&cf, on, off, max_len, delete) {
        for (k, tr) in t.iter().enumerate() {
            assert!(tr.on <= tr.off && tr.off < n);
            if let Some(m) = max_len {
                assert!(tr.off - tr.on <= m);
            }
            if k > 0 {
                assert!(t[k - 1].off < tr.on);
            }
        }
    }
});
