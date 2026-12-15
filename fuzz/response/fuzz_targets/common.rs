//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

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

    pub fn i64(&mut self) -> i64 {
        i64::from_le_bytes(std::array::from_fn(|_| self.u8()))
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

    pub fn floats(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.f64(lo, hi)).collect()
    }

    pub fn bools(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.bool()).collect()
    }
}

use aseis_response::model::{
    C, CfTransfer, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry,
};
use aseis_response::plan::{Options, Output};
use aseis_response::units::Unit;

const UNITS: [&str; 8] = ["M/S", "M", "M/S**2", "NM/S", "PA", "V", "COUNTS", "FOO"];

impl Bytes<'_> {
    fn complexes(&mut self, n: usize) -> Vec<C> {
        (0..n)
            .map(|_| C::new(self.f64(-100.0, 10.0), self.f64(-100.0, 100.0)))
            .collect()
    }

    /// A stage of any kind, mostly well formed.
    pub fn stage(&mut self, sequence: i64) -> Stage {
        let n = self.below(8);
        let (k4, k200) = (self.below(4), self.below(200));
        let filter = match self.below(7) {
            0 => Filter::Gain,
            1 => Filter::PolesZeros {
                transfer: [
                    PzTransfer::LaplaceRadians,
                    PzTransfer::LaplaceHertz,
                    PzTransfer::Digital,
                ][self.below(3)],
                normalization_factor: self.f64(0.1, 10.0),
                normalization_frequency: self.f64(0.0, 10.0),
                zeros: self.complexes(k4),
                poles: self.complexes(n),
            },
            2 => Filter::Coefficients {
                transfer: [
                    CfTransfer::AnalogRadians,
                    CfTransfer::AnalogHertz,
                    CfTransfer::Digital,
                ][self.below(3)],
                numerator: self.floats(n, -1.0, 1.0),
                denominator: self.floats(k4, -1.0, 1.0),
            },
            3 => Filter::Fir {
                symmetry: [Symmetry::None, Symmetry::Odd, Symmetry::Even][self.below(3)],
                coefficients: self.floats(k200, -1.0, 1.0),
            },
            4 => {
                let k = 4 + self.below(8);
                let mut frequency = self.floats(k, 0.0, 50.0);
                if self.bool() {
                    frequency.sort_by(f64::total_cmp);
                }
                Filter::List {
                    frequency,
                    amplitude: self.floats(k, 0.0, 10.0),
                    phase: self.floats(k, -400.0, 400.0),
                }
            }
            5 => Filter::Polynomial {
                coefficients: self.floats(k4, -2.0, 2.0),
            },
            _ => Filter::Fir {
                symmetry: Symmetry::None,
                coefficients: (0..48 + k200 / 2).map(|i| 0.9f64.powi(i as i32)).collect(),
            },
        };
        let mut stage = Stage::new(sequence, filter);
        if self.below(4) != 0 {
            stage = stage.with_gain(self.f64(0.5, 1e3), self.f64(0.0, 10.0));
        }
        if self.below(4) != 0 {
            stage = stage.with_decimation(self.f64(1.0, 400.0), self.f64(0.0, 0.1));
        }
        let unit = UNITS[self.below(UNITS.len())];
        stage.with_input_units(Unit::parse(self.bool().then_some(unit)))
    }

    pub fn response(&mut self) -> Response {
        let n = self.below(5);
        let stages = (0..n)
            .map(|q| {
                let seq = if self.below(8) == 0 {
                    self.below(3) as i64
                } else {
                    q as i64 + 1
                };
                self.stage(seq)
            })
            .collect();
        let sensitivity = self.bool().then(|| Sensitivity {
            value: self.f64(1.0, 1e9),
            frequency: self.f64(0.0, 10.0),
        });
        Response {
            stages,
            sensitivity,
        }
    }

    pub fn options(&mut self) -> Options {
        let stage = |b: &mut Self| (b.below(4) == 0).then(|| b.below(5) as i64 - 1);
        Options {
            output: [
                Output::Velocity,
                Output::Displacement,
                Output::Acceleration,
                Output::Default,
            ][self.below(4)],
            start_stage: stage(self),
            end_stage: stage(self),
        }
    }
}
