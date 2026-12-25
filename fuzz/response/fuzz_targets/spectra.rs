//! The spectrum of an arbitrary response on an arbitrary or FFT grid: errors
//! are fine, panics are not, and parallel equals serial.
#![no_main]

use std::borrow::Cow;

use libfuzzer_sys::fuzz_target;
use seis_response::grid::Grid;
use seis_response::spectrum::spectrum;

mod common;
use common::Bytes;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let response = b.response();
    let opts = b.options();
    let grid = if b.bool() {
        match Grid::fft(b.f64(0.001, 1.0), b.below(5000)) {
            Ok(g) => g,
            Err(_) => return,
        }
    } else {
        let n = b.below(64);
        Grid::from_frequencies(Cow::Owned(b.floats(n, -5.0, 200.0)))
    };
    let serial = spectrum(&response, &grid, &opts, false);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let parallel = pool.install(|| spectrum(&response, &grid, &opts, true));
    match (serial, parallel) {
        (Ok((a, da)), Ok((b, db))) => {
            assert_eq!(da, db);
            assert!(
                a.iter()
                    .zip(&b)
                    .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
            );
        }
        (Err(_), Err(_)) => {}
        (s, p) => panic!("serial {:?} but parallel {:?}", s.is_ok(), p.is_ok()),
    }
});
