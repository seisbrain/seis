//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use std::sync::OnceLock;

use aseis_hash::{RotationGrid, TableGrid, TakeoffTable};
use ndarray::Array1;

pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    pub fn u8(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    pub fn below(&mut self, n: usize) -> usize {
        let v = u16::from_le_bytes([self.u8(), self.u8()]) as usize;
        v % n.max(1)
    }

    pub fn bool(&mut self) -> bool {
        self.u8() & 1 == 1
    }

    /// A number in roughly ``lo..hi``, or now and then a special value.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        let tag = self.u8();
        match tag {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MAX,
            6 => f64::MIN_POSITIVE,
            7 => -1.0,
            8 => f64::from_le_bytes(std::array::from_fn(|_| self.u8())),
            _ => {
                let u =
                    u32::from_le_bytes(std::array::from_fn(|_| self.u8())) as f64 / u32::MAX as f64;
                lo + (hi - lo) * u
            }
        }
    }

    pub fn floats(&mut self, n: usize, lo: f64, hi: f64) -> Array1<f64> {
        (0..n).map(|_| self.f64(lo, hi)).collect()
    }

    pub fn ints(&mut self, n: usize, lo: i64, hi: i64) -> Array1<i64> {
        (0..n)
            .map(|_| lo + self.below((hi - lo + 1) as usize) as i64)
            .collect()
    }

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
