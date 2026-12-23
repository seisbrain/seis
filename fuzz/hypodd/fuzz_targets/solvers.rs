#![no_main]
//! LSQR and the SVD solver on small sparse systems with odd values.

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_core::lsqr::{LsqrOptions, SparseMatrix, lsqr};
use seis_hypodd::solver::svd_solve;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let ncols = b.below(12);
    let nrows = b.below(30);
    let mut a = SparseMatrix::new(ncols);
    let mut rhs = Vec::new();
    for _ in 0..nrows {
        let k = b.below(5);
        let row: Vec<(usize, f64)> = (0..k)
            .map(|_| (b.below(ncols + 1), b.f64(-10.0, 10.0)))
            .collect();
        if a.push_row(&row).is_ok() {
            rhs.push(b.f64(-1.0, 1.0));
        }
    }
    let opts = LsqrOptions {
        damp: b.f64(0.0, 10.0),
        iter_lim: b.below(50),
        ..LsqrOptions::default()
    };
    let dbg = std::env::var("FUZZ_DEBUG").is_ok();
    if dbg {
        let rows: Vec<Vec<(usize, f64)>> = (0..a.nrows()).map(|i| a.row(i).collect()).collect();
        eprintln!("{ncols} {rows:?}\n{rhs:?}\n{opts:?}");
    }
    let _ = lsqr(&a, &rhs, &opts);
    let rcond = b.f64(0.0, 1e-3);
    if dbg {
        eprintln!("lsqr done; rcond {rcond}");
    }
    let _ = svd_solve(&a, &rhs, rcond);
    if dbg {
        eprintln!("svd done");
    }
    // A right-hand side of the wrong length is an error, not a panic.
    let _ = lsqr(&a, &rhs[..rhs.len().saturating_sub(1)], &opts);
});
