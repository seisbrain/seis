//! Numbers, dates and patterns as Python and ObsPy read them.
#![no_main]

use aseis_stationxml::text::{Num, py_email, py_float, py_int, py_phone, py_strip};
use aseis_stationxml::time::{parse_iso, round_micros};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else {
        return;
    };
    if let Num::Ok(v) = py_float(s)
        && s.is_ascii()
        && !s.contains('_')
        && v.is_finite()
    {
        // Plain ASCII numbers are Rust's (Python's grammar is a superset).
        let t = s.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b' || c == '\x0c');
        if let Ok(w) = t.parse::<f64>() {
            assert_eq!(v.to_bits(), w.to_bits());
        }
    }
    if let Num::Ok(i) = py_int(s) {
        assert!(matches!(py_float(s), Num::Ok(f) if f == i as f64) || s.contains('_') || !s.is_ascii());
    }
    let _ = py_strip(s);
    let _ = py_email(s);
    let _ = py_phone(s);
    if let Some(ns) = parse_iso(s) {
        let r = round_micros(ns);
        assert_eq!(round_micros(r), r);
        assert!(ns.abs() > 1 << 120 || (r - ns).abs() <= 500);
    }
});
