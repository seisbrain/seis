//! `aseis_hash::files::parse_corrections` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_corrections(&text) else {
        return;
    };
    let n = p.station.len();
    for len in [p.channel.len(), p.network.len(), p.correction.len()] {
        assert_eq!(len, n);
    }
});
