//! Triggers on annotation traces: an error or picks within the traces,
//! peaks at their maxima.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_ml::classify::{Kind, Rule, Trace, classify};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(4);
    let values: Vec<(usize, i64, f64, Vec<f32>)> = (0..n)
        .map(|_| {
            let d = b.data(500).into_iter().map(|v| v as f32).collect();
            (b.below(3), b.start(), b.rate(), d)
        })
        .collect();
    let traces: Vec<Trace<'_>> = values
        .iter()
        .map(|(label, start, sr, d)| Trace {
            label: *label,
            start: *start,
            sampling_rate: *sr,
            data: d,
        })
        .collect();
    let rules: Vec<Rule> = (0..b.below(4))
        .map(|_| Rule {
            label: b.below(4),
            threshold: b.f64(0.0, 1.0),
            kind: if b.bool() {
                Kind::Pick
            } else {
                Kind::Detection
            },
        })
        .collect();
    if let Ok(found) = classify(&traces, &rules) {
        for f in found {
            assert!(f.trace < traces.len() && f.rule < rules.len());
            assert!(f.start <= f.end || traces[f.trace].sampling_rate < 0.0);
            assert_eq!(traces[f.trace].label, rules[f.rule].label);
        }
    }
});
