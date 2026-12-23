//! Building a model from fuzzed points (`Model::from_profile`) and
//! computing travel times through it: an error or finite arrivals, never
//! a panic.
#![no_main]

mod common;
mod quick;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_taup::{Model, Profile, first_arrivals, travel_times};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = 1 + b.below(12);
    let mut depth = 0.0;
    let mut p = Profile::default();
    for k in 0..n {
        if k > 0 {
            // repeated depths are discontinuities; now and then a bad one
            depth += if b.bool() { 0.0 } else { b.f64(0.0, 3000.0) };
        }
        p.depth.push(if b.u8() == 255 {
            b.f64(-10.0, 7000.0)
        } else {
            depth
        });
        p.vp.push(b.f64(0.0, 15.0));
        p.vs.push(if b.bool() { 0.0 } else { b.f64(0.0, 9.0) });
    }
    if b.bool() {
        p.depth.push(6371.0);
        p.vp.push(b.f64(0.5, 15.0));
        p.vs.push(b.f64(0.0, 9.0));
    }
    if b.bool() {
        p.moho = Some(b.f64(0.0, 100.0));
    }
    if b.bool() {
        p.cmb = Some(b.f64(0.0, 6371.0));
    }
    if !quick::to_sample(&p) {
        return;
    }
    let Ok(model) = Model::from_profile("fuzz", &p) else {
        return;
    };
    let phases: Vec<String> = ["ttbasic", "Pn", "PKIKP", "Pdiff", "3kmps"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let s = b.f64(0.0, 700.0);
    let d = b.f64(-10.0, 400.0);
    if let Ok(tt) = travel_times(&model, &[s], &[0.0], &[d], &phases) {
        assert!(tt.rows.iter().all(|r| r.time.is_finite() && r.time >= 0.0));
    }
    if let Ok(f) = first_arrivals(&model, &[d, 20.0], &[s], 0.0, &phases[..1]) {
        assert_eq!(f.time.len(), 2);
    }
});
