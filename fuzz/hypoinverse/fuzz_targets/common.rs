//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use aseis_hypoinverse::{
    GradientOverHalfspace, LayeredModel, LinearGradient, TableGrid, TravelTimeTable, VelocityModel,
};
use ndarray::{Array1, Array2};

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

    /// A number in roughly `lo..hi`, or now and then a special value.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        match self.u8() {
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

    /// The rest of the bytes as text.
    pub fn text(&mut self) -> String {
        let s = String::from_utf8_lossy(self.0).into_owned();
        self.0 = &[];
        s
    }
}

/// A velocity model of any of the four types, usually valid.
pub fn model(b: &mut Bytes) -> Option<VelocityModel> {
    match b.below(4) {
        0 => {
            let n = 1 + b.below(6);
            // Sometimes near the velocity floor (MIN_VELOCITY).
            let (lo, hi) = if b.u8() < 240 {
                (2.0, 9.0)
            } else {
                (0.0005, 0.02)
            };
            let mut v = b.floats(n, lo, hi);
            let mut top = b.floats(n, 0.0, 40.0);
            if b.u8() < 220 {
                v.as_slice_mut().unwrap().sort_by(f64::total_cmp);
                top.as_slice_mut().unwrap().sort_by(f64::total_cmp);
                top[0] = 0.0;
            }
            LayeredModel::new(v.view(), top.view())
                .ok()
                .map(VelocityModel::Layered)
        }
        1 => Some(VelocityModel::Gradient(LinearGradient {
            reference_elevation: b.f64(0.0, 3.0),
            velocity: b.f64(2.0, 7.0),
            gradient: b.f64(0.0, 0.2),
            use_station_elevation: b.bool(),
        })),
        2 => Some(VelocityModel::GradientOverHalfspace(
            GradientOverHalfspace {
                sea_level_velocity: b.f64(3.0, 6.0),
                gradient: b.f64(0.0, 0.1),
                thickness: b.f64(1.0, 40.0),
                halfspace_velocity: b.f64(6.0, 9.0),
                reference_elevation: b.f64(0.0, 2.0),
                use_station_elevation: b.bool(),
            },
        )),
        _ => table(b).map(VelocityModel::Table),
    }
    .filter(|m| m.validate().is_ok())
}

/// A small travel-time table with fuzzed spacings, counts and times.
pub fn table(b: &mut Bytes) -> Option<TravelTimeTable> {
    let grid = TableGrid {
        dd1: b.f64(0.5, 10.0),
        nd1: b.below(12) as i64,
        dd2: b.f64(0.5, 20.0),
        nd2: b.below(12) as i64,
        dz1: b.f64(0.5, 5.0),
        nz1: b.below(10) as i64,
        dz2: b.f64(0.5, 10.0),
        nz2: b.below(10) as i64,
    };
    let (nz, nd) = (
        (grid.nz1 + grid.nz2 + 1) as usize,
        (grid.nd1 + grid.nd2 + 1) as usize,
    );
    let (nz, nd) = if b.u8() < 240 {
        (nz, nd)
    } else {
        (b.below(25), b.below(25))
    };
    let kdhr = b.ints(nz, 0, 3000);
    let base = b.ints(1, -32000, 32000)[0];
    let step = b.ints(1, 0, 400)[0];
    let kt = Array2::from_shape_fn((nz, nd), |(i, j)| base + step * (i + j) as i64);
    let mut kt = kt;
    if b.bool() && !kt.is_empty() {
        let (i, j) = (b.below(nz), b.below(nd));
        kt[[i, j]] = b.ints(1, -(1 << 40), 1 << 40)[0];
    }
    let depths = ndarray::arr1(&[0.0, b.f64(10.0, 100.0)]);
    let velocities = ndarray::arr1(&[b.f64(3.0, 6.0), b.f64(6.0, 9.0)]);
    TravelTimeTable::new(
        "FUZZ",
        b.f64(0.0, 0.2),
        depths.view(),
        velocities.view(),
        grid,
        kdhr.view(),
        kt.view(),
    )
    .ok()
}
