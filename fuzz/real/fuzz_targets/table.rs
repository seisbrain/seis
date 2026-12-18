//! Parsing REAL's travel-time table (`io::parse_table`) from arbitrary bytes: an error or
//! records, never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;
use seis_real::io;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    if let Ok(v) = io::parse_table(&text) {
        let _ = v.len();
    }
});
