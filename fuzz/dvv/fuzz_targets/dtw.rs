//! DTW over random waveforms and parameters: an error or one result per
//! current trace, never a panic.

#![no_main]

mod common;

use aseis_dvv::{Input, dtw, dtw::Params};
use common::{Bytes, check};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let c = b.case();
    let params = Params {
        lag_window: Some(c.lag_window),
        side: c.side,
        max_dvv: b.f64(0.001, 0.99),
        b: b.below(6),
        fit_intercept: b.bool(),
    };
    let input = Input {
        reference: c.reference.view(),
        current: c.current.view(),
        sampling_rate: c.sampling_rate,
        start_lag: c.start_lag,
    };
    if let Ok(out) = dtw(&input, &params) {
        check(c.current.nrows(), &out.dvv, &out.dvv_error, &out.status);
        assert_eq!(out.shift.dim(), (c.current.nrows(), out.lag.len()));
    }
});
