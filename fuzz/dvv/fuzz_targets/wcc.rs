//! WCC over random waveforms and parameters: an error or one result per
//! current trace, never a panic.

#![no_main]

mod common;

use aseis_dvv::{Input, wcc, wcc::Params};
use common::{Bytes, check};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let c = b.case();
    let params = Params {
        lag_window: Some(c.lag_window),
        side: c.side,
        window_length: Some(b.f64(0.1, 10.0)),
        window_step: b.bool().then(|| b.f64(0.01, 5.0)),
        fit_intercept: b.bool(),
    };
    let input = Input {
        reference: c.reference.view(),
        current: c.current.view(),
        sampling_rate: c.sampling_rate,
        start_lag: c.start_lag,
    };
    if let Ok(out) = wcc(&input, &params) {
        check(c.current.nrows(), &out.dvv, &out.dvv_error, &out.status);
        for cc in out.window_cc.iter().filter(|v| !v.is_nan()) {
            assert!((-1.0..=1.0).contains(cc));
        }
    }
});
