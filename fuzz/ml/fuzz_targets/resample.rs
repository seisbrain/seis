//! Resampling: unchanged at the target rate, else an error or samples at
//! the target rate (or the decimated one).
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_ml::resample::resample;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let x = b.data(3000);
    let (sr, target) = (b.rate(), b.rate());
    if !(sr.is_finite() && sr > 0.0 && target.is_finite() && target > 0.0) {
        return;
    }
    match resample(&x, sr, target, b.bool()) {
        Ok(None) => assert_eq!(sr, target),
        Ok(Some(r)) => {
            assert!(r.sampling_rate > 0.0);
            assert!(!r.data.is_empty() || x.is_empty());
        }
        Err(_) => {}
    }
});
