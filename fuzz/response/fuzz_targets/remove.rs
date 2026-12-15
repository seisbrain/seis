//! Response removal of arbitrary traces with arbitrary responses and
//! options: errors are fine, panics are not, and parallel equals serial.
#![no_main]

use aseis_response::deconvolve::{RemoveOptions, TraceSpec, remove_response};
use libfuzzer_sys::fuzz_target;

mod common;
use common::Bytes;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let responses: Vec<_> = (0..1 + b.below(3)).map(|_| b.response()).collect();
    let n = b.below(5);
    let traces: Vec<TraceSpec> = (0..n)
        .map(|_| TraceSpec {
            response: b.below(responses.len() + 1),
            npts: b.below(3000),
            delta: if b.bool() { 0.01 } else { b.f64(0.001, 1.0) },
        })
        .collect();
    let opts = RemoveOptions {
        eval: b.options(),
        water_level: b.bool().then(|| b.f64(-20.0, 200.0)),
        pre_filt: b.bool().then(|| {
            let lo = b.f64(0.001, 1.0);
            [lo, lo * 2.0, b.f64(5.0, 20.0), b.f64(20.0, 60.0)]
        }),
        zero_mean: b.bool(),
        taper: b.bool(),
        taper_fraction: b.f64(0.0, 1.0),
    };
    let signal: Vec<Vec<f64>> = traces
        .iter()
        .map(|t| (0..t.npts).map(|i| b.f64(-1e4, 1e4) + i as f64).collect())
        .collect();
    let mut serial = signal.clone();
    let a = remove_response(&responses, &traces, &mut serial, &opts, false);
    let mut parallel = signal;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let p = pool.install(|| remove_response(&responses, &traces, &mut parallel, &opts, true));
    assert_eq!(a.is_ok(), p.is_ok());
    if a.is_ok() {
        for (x, y) in serial.iter().zip(&parallel) {
            assert!(x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()));
        }
    }
});
