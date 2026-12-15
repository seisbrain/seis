//! `aseis_hash::files::parse_reversals` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_reversals(&text) else {
        return;
    };
    let n = p.station.len();
    assert_eq!(p.start.len(), n);
    assert_eq!(p.end.len(), n);
});
