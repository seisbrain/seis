//! Response spectra of arbitrary responses on arbitrary or FFT grids:
//! errors are fine, panics are not, and parallel equals serial.
#![no_main]

use std::borrow::Cow;

use aseis_response::grid::Grid;
use aseis_response::spectrum::spectra;
use libfuzzer_sys::fuzz_target;

mod common;
use common::Bytes;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let responses: Vec<_> = (0..b.below(4)).map(|_| b.response()).collect();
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
    let serial = spectra(&responses, &grid, &opts, false);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let parallel = pool.install(|| spectra(&responses, &grid, &opts, true));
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
