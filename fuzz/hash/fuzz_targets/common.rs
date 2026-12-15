//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use std::sync::OnceLock;

use aseis_hash::{RotationGrid, TableGrid, TakeoffTable};
use ndarray::Array1;

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/array.rs");

impl Bytes<'_> {
    pub fn bools(&mut self, n: usize) -> Array1<bool> {
        (0..n).map(|_| self.bool()).collect()
    }
}

/// Grids of a few spacings, built once, each with a copy using the
/// baseline (not AVX2) fit kernels.
pub fn grids(b: &mut Bytes) -> &'static (RotationGrid, RotationGrid) {
    static GRIDS: OnceLock<Vec<(RotationGrid, RotationGrid)>> = OnceLock::new();
    let grids = GRIDS.get_or_init(|| {
        [10.0, 20.0, 30.0, 45.0, 100.0]
            .into_iter()
            .map(|s| {
                let g = RotationGrid::new(s).unwrap();
                (g.clone(), g.with_baseline_kernels())
            })
            .collect()
    });
    &grids[b.below(grids.len())]
}

/// A small takeoff table of a layered model, built once.
pub fn table() -> &'static TakeoffTable {
    static TABLE: OnceLock<TakeoffTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let depth = ndarray::arr1(&[0.0, 4.0, 4.0, 15.0, 15.0, 200.0]);
        let vel = ndarray::arr1(&[5.0, 5.0, 6.0, 6.0, 6.6, 6.6]);
        let grid = TableGrid {
            depth_max: 30.0,
            distance_max: 80.0,
            depth_step: 3.0,
            distance_step: 4.0,
            n_rays: 400,
            ..TableGrid::default()
        };
        TakeoffTable::new(depth.view(), vel.view(), &grid).unwrap()
    })
}
