//! `aseis_hash::files::parse_stations_5char` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_stations_5char(&text) else {
        return;
    };
    let n = p.station.len();
    for len in [
        p.network.len(),
        p.channel.len(),
        p.latitude.len(),
        p.longitude.len(),
        p.elevation.len(),
    ] {
        assert_eq!(len, n);
    }
});
