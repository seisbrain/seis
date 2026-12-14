//! Turns fuzzer bytes into bounded inputs: small tables of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use aseis_hypodd::data::{CatalogDt, CrossDt, Events, Picks, Stations};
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

    /// An index below `n`, now and then out of range or negative.
    pub fn index(&mut self, n: usize) -> i64 {
        match self.u8() {
            0 => -1,
            1 => n as i64,
            2 => i64::MAX,
            _ => self.below(n) as i64,
        }
    }

    pub fn floats(&mut self, n: usize, lo: f64, hi: f64) -> Array1<f64> {
        (0..n).map(|_| self.f64(lo, hi)).collect()
    }
}

/// Events near (40 N, 120 W).
pub fn events(b: &mut Bytes, n: usize) -> Events {
    let mut e = Events::default();
    for k in 0..n {
        let id = if b.u8() == 0 { 1 } else { k as i64 + 1 };
        let time = b.f64(0.0, 1e9);
        let v = [
            40.0 + b.f64(-0.05, 0.05),
            -120.0 + b.f64(-0.05, 0.05),
            b.f64(-1.0, 15.0),
            b.f64(0.0, 5.0),
            b.f64(0.0, 1.0),
            b.f64(0.0, 1.0),
            b.f64(0.0, 1.0),
        ];
        e.push(id, time, v);
    }
    e
}

pub fn stations(b: &mut Bytes, n: usize) -> Stations {
    let mut s = Stations::default();
    for k in 0..n {
        let (lat, lon) = (40.0 + b.f64(-0.5, 0.5), -120.0 + b.f64(-0.5, 0.5));
        s.push(&format!("S{k}"), lat, lon, b.f64(-500.0, 3000.0));
    }
    s
}

pub fn picks(b: &mut Bytes, n: usize, n_ev: usize, n_st: usize) -> Picks {
    let mut p = Picks::default();
    for _ in 0..n {
        p.event.push(b.index(n_ev));
        p.station.push(b.index(n_st));
        p.time.push(b.f64(0.0, 20.0));
        p.weight.push(b.f64(-1.0, 1.0));
        p.phase.push(b.index(2));
    }
    p
}

pub fn catalog_dt(b: &mut Bytes, n: usize, n_ev: usize, n_st: usize) -> CatalogDt {
    let mut d = CatalogDt::default();
    for _ in 0..n {
        d.ev1.push(b.index(n_ev));
        d.ev2.push(b.index(n_ev));
        d.station.push(b.index(n_st));
        let t = b.f64(0.0, 20.0);
        d.tt1.push(t);
        d.tt2.push(t + b.f64(-0.5, 0.5));
        d.weight.push(b.f64(-0.5, 1.0));
        d.phase.push(b.index(2));
        d.pick1.push(-1);
        d.pick2.push(-1);
    }
    d
}

pub fn cross_dt(b: &mut Bytes, n: usize, n_ev: usize, n_st: usize) -> CrossDt {
    let mut d = CrossDt::default();
    for _ in 0..n {
        d.ev1.push(b.index(n_ev));
        d.ev2.push(b.index(n_ev));
        d.station.push(b.index(n_st));
        d.dt.push(b.f64(-0.5, 0.5));
        d.weight.push(b.f64(0.0, 1.0));
        d.phase.push(b.index(2));
        d.otc.push(b.f64(-0.1, 0.1));
    }
    d
}
