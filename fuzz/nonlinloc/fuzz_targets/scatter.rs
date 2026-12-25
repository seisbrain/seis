#![no_main]
//! Scatter (.scat) file bytes: samples of 4 values or an error, never a panic.

use libfuzzer_sys::fuzz_target;
use seis_nonlinloc::io::parse_scatter;

fuzz_target!(|data: &[u8]| {
    if let Ok((_, s)) = parse_scatter(data) {
        assert_eq!(s.ncols(), 4);
    }
});
