//! `aseis_hash::files::parse_velocity` on any text: an error or columns of one
//! length, never a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let Ok(p) = aseis_hash::files::parse_velocity(&text) else {
        return;
    };
    assert_eq!(p.depth.len(), p.vp.len());
    assert!(p.depth.iter().chain(&p.vp).all(|x| x.is_finite()));
});
