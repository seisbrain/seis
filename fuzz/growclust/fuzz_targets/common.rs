//! Turns fuzzer bytes into bounded inputs: small arrays of numbers that
//! are mostly ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

use std::sync::OnceLock;

use aseis_growclust::{Config, TravelTimeTables, VelocityModel};

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/array.rs");

impl Bytes<'_> {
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
