#![no_main]
//! Scatter (.scat) file bytes: parse, format back.

use aseis_nonlinloc::io::{format_scatter, parse_scatter};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok((p, s)) = parse_scatter(data) {
        let bytes = format_scatter(p, s.view()).expect("4 columns");
        let (_, back) = parse_scatter(&bytes).expect("formatted scatter parses");
        assert_eq!(back.shape(), s.shape());
    }
});
