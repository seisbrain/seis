//! `aseis_hash::files::parse_amplitudes` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_amplitudes(&text) else {
        return;
    };
    let n = p.event_id.len();
    for len in [
        p.station.len(),
        p.channel.len(),
        p.network.len(),
        p.p_noise.len(),
        p.s_noise.len(),
        p.p_amplitude.len(),
        p.s_amplitude.len(),
    ] {
        assert_eq!(len, n);
    }
});
