//! Many fuzzed queries at once (`travel_times`, `first_arrivals`), as
//! the `_arrays` entry point makes them: an error or arrivals in the
//! order of the queries, never a panic.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_taup::{builtin, first_arrivals, travel_times};

const PHASES: &[&str] = &[
    "ttp", "tts", "ttbasic", "P", "S", "Pn", "Sg", "PcP", "PKiKP", "PKIKP", "Pdiff", "pP", "sS",
    "P'P'", "2kmps", "PvmP", "P^410P", "Pb", "SKKS",
];

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let model = builtin(["iasp91", "ak135", "prem"][b.below(3)]).unwrap();
    let n = b.below(8);
    let mut s = vec![];
    let mut r = vec![];
    let mut d = vec![];
    for _ in 0..n {
        s.push(b.f64(0.0, 800.0));
        r.push(if b.bool() { 0.0 } else { b.f64(0.0, 100.0) });
        d.push(b.f64(-200.0, 400.0));
    }
    let phases: Vec<String> = (0..1 + b.below(3))
        .map(|_| PHASES[b.below(PHASES.len())].to_string())
        .collect();
    if let Ok(tt) = travel_times(&model, &s, &r, &d, &phases) {
        assert!(tt.rows.windows(2).all(|w| w[0].index <= w[1].index));
        assert!(
            tt.rows
                .iter()
                .all(|row| row.index < n && row.time.is_finite())
        );
    }
    let zs: Vec<f64> = s.iter().take(3).copied().collect();
    if let Ok(f) = first_arrivals(&model, &d, &zs, r.first().copied().unwrap_or(0.0), &phases) {
        assert_eq!(f.time.len(), d.len() * zs.len());
        assert!(
            f.time
                .iter()
                .all(|t| t.is_nan() || (t.is_finite() && *t >= 0.0))
        );
    }
});
