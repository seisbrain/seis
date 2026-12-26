//! Stretching over random waveforms and parameters: an error or one result
//! per current trace, never a panic.

#![no_main]

mod common;

use common::{Bytes, check};
use libfuzzer_sys::fuzz_target;
use seis_dvv::{Input, stretching, stretching::Params};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let c = b.case();
    let params = Params {
        lag_window: Some(c.lag_window),
        side: c.side,
        max_dvv: b.f64(0.001, 0.99),
        n_stretch: if b.bool() { Some(b.below(200)) } else { None },
        frequency_min: Some(b.f64(0.01, 3.0)),
        frequency_max: Some(b.f64(0.01, 6.0)),
    };
    let input = Input {
        reference: c.reference.view(),
        current: c.current.view(),
        sampling_rate: c.sampling_rate,
        start_lag: c.start_lag,
    };
    if let Ok(out) = stretching(&input, &params) {
        check(c.current.nrows(), &out.dvv, &out.dvv_error, &out.status);
        for (cc, s) in out.cc.iter().zip(&out.status) {
            assert!(*s != 0 || (*cc > 0.0 && *cc <= 1.0), "cc {cc}");
        }
    }
});
