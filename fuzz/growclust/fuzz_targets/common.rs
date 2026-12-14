//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use std::sync::OnceLock;

use aseis_growclust::{Config, TravelTimeTables, VelocityModel};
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

    /// Edit some algorithm parameters of `c` (bounded so that one run stays
    /// fast; special values come through `f64`).
    pub fn config(&mut self, c: &mut Config) {
        for _ in 0..self.below(8) {
            match self.below(22) {
                0 => c.rmin = self.f64(-0.5, 1.5),
                1 => c.delmax = self.f64(0.0, 200.0),
                2 => c.rmsmax = self.f64(0.0, 1.0),
                3 => c.rpsavgmin = self.f64(-0.5, 1.5),
                4 => c.rmincut = self.f64(-0.5, 1.5),
                5 => c.ngoodmin = self.below(20),
                6 => c.p_only = self.bool(),
                7 => c.nboot = self.below(4),
                8 => c.nbranch_min = self.below(5),
                9 => c.distmax = self.f64(0.0, 20.0),
                10 => c.distmax2 = self.f64(0.0, 20.0),
                11 => c.nclustshiftmin = self.below(10),
                12 => c.hshiftmax = self.f64(0.0, 10.0),
                13 => c.vshiftmax = self.f64(0.0, 10.0),
                14 => c.rmedmax = self.f64(0.0, 1.0),
                15 => c.boxwid = self.f64(0.0, 10.0),
                16 => c.nit = self.below(20),
                17 => {
                    c.norm =
                        aseis_growclust::Norm::from_code(self.below(5) as i64).unwrap_or(c.norm)
                }
                18 => c.tdifmax = self.f64(0.0, 50.0),
                19 => c.seed = self.u8() as u64,
                20 => {
                    c.samp_type = aseis_growclust::SampleType::from_code(self.below(3) as i64)
                        .unwrap_or(c.samp_type)
                }
                _ => {
                    c.datum = match self.below(3) {
                        0 => aseis_growclust::Datum::Zero,
                        1 => aseis_growclust::Datum::MeanStationElevation,
                        _ => aseis_growclust::Datum::Km(self.f64(-3.0, 3.0)),
                    }
                }
            }
        }
    }
}

/// Grid parameters of the small tables.
pub fn small_config() -> Config {
    Config {
        tt_dep1: 30.0,
        tt_ddep: 2.0,
        tt_del1: 80.0,
        tt_ddel: 4.0,
        ..Config::default()
    }
}

/// Small travel-time tables of a layered model, built once.
pub fn tables() -> &'static TravelTimeTables {
    static TABLES: OnceLock<TravelTimeTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let depth = [0.0, 4.0, 4.0, 15.0, 15.0, 60.0];
        let vp = [5.0, 5.0, 6.0, 6.0, 6.6, 6.6];
        let vs = [0.0; 6];
        let model = VelocityModel::from_slices(&depth, &vp, &vs);
        TravelTimeTables::build(&model, &small_config()).unwrap()
    })
}
