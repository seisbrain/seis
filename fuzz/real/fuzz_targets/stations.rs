//! Parsing REAL's station list (`io::parse_stations`) from arbitrary bytes: an error or
//! records, never a panic.
#![no_main]

use libfuzzer_sys::fuzz_target;
use seis_real::io;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    if let Ok(v) = io::parse_stations(&text) {
        for s in &v {
            assert!(!s.network.is_empty() && !s.station.is_empty());
        }
    }
});
