//! Turns fuzzer bytes into bounded inputs: traces of a few instruments
//! with gaps, overlaps and mixed rates, data with NaN and extremes, model
//! specifications and annotate parameters over and beyond their ranges,
//! and a stand-in network.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use ndarray::{Array3, ArrayView3};
use seis_ml::spec::{AnnotateParams, Bandpass, ModelSpec, Norm, NormAxes, Stacking};
use seis_ml::stream::TraceId;
use seis_ml::{Network, Result};

impl Bytes<'_> {
    /// A sampling rate: mostly ordinary, now and then tiny, huge or invalid.
    pub fn rate(&mut self) -> f64 {
        match self.u8() % 16 {
            0 => 1e-300,
            1 => 1e300,
            2 => self.f64(-10.0, 1e4),
            3 => 33.333,
            _ => [20.0, 50.0, 100.0, 100.0, 200.0, 40.0][self.below(6)],
        }
    }

    /// Up to `max` samples: noise, a constant, or raw numbers.
    pub fn data(&mut self, max: usize) -> Vec<f64> {
        let n = self.below(max + 1);
        let amp = 10f64.powi(self.below(30) as i32 - 10);
        match self.u8() % 4 {
            0 => vec![amp; n],
            1 => (0..n).map(|_| self.f64(-amp, amp)).collect(),
            _ => {
                let mut s = u64::from(self.u8()) + 1;
                (0..n)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        amp * ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
                    })
                    .collect()
            }
        }
    }

    /// Trace ids: up to two stations, two locations, channels from
    /// ``ZNE12H`` and band codes ``HB`` (plus an empty channel).
    pub fn ids(&mut self) -> Vec<TraceId> {
        let n = 1 + self.below(6);
        (0..n)
            .map(|_| {
                let comp = ["Z", "N", "E", "1", "2", "H"][self.below(6)];
                let band = ["HH", "BH"][self.below(2)];
                let channel = if self.u8() % 32 == 0 {
                    String::new()
                } else {
                    format!("{band}{comp}")
                };
                TraceId {
                    network: "XX".into(),
                    station: ["A", "B"][self.below(2)].into(),
                    location: ["", "00"][self.below(2)].into(),
                    channel,
                }
            })
            .collect()
    }

    /// A start time (ns): near a common origin, with offsets of whole and
    /// fractional samples, or now and then anywhere.
    pub fn start(&mut self) -> i64 {
        match self.u8() % 16 {
            0 => self.i64(),
            1 => i64::MAX - self.below(1000) as i64,
            _ => {
                1_600_000_000_000_000_000
                    + self.below(4000) as i64 * 1_000_000
                    + [0, 0, 0, 1, 499_999, 5_000_000][self.below(6)]
            }
        }
    }

    /// A model specification (valid or not), with short windows.
    pub fn spec(&mut self) -> ModelSpec {
        let order = ["ZNE", "ENZ", "Z", "ZZ", "", "ZNEH"][self.below(6)];
        ModelSpec {
            component_order: order.into(),
            in_samples: [16, 32, 61, 100, 1, 12][self.below(6)],
            sampling_rate: [100.0, 50.0, 40.0, 0.0][self.below(4)],
            norm: if self.bool() { Norm::Std } else { Norm::Peak },
            norm_axes: if self.bool() {
                NormAxes::Channel
            } else {
                NormAxes::Window
            },
            taper: self.bool(),
            filter: (self.u8() % 4 == 0).then(|| Bandpass {
                freqmin: self.f64(0.0, 5.0),
                freqmax: self.f64(1.0, 80.0),
                corners: self.below(4),
                zerophase: self.bool(),
            }),
        }
    }

    /// Annotate parameters for windows of `in_samples` (valid or not).
    pub fn params(&mut self, in_samples: usize) -> AnnotateParams {
        AnnotateParams {
            overlap: self.below(in_samples + 2),
            blinding: (
                self.below(in_samples / 2 + 2),
                self.below(in_samples / 2 + 2),
            ),
            stacking: if self.bool() {
                Stacking::Avg
            } else {
                Stacking::Max
            },
            strict: self.bool(),
            flexible_horizontal_components: self.bool(),
            zerophase_resample: self.bool(),
            batch_size: self.below(5),
        }
    }
}

/// ``y = x^2 / (1 + x^2)`` of input channel ``k % channels`` for class
/// ``k``: a network of any shape, run one window at a time or in batches.
pub struct Fake {
    pub channels: usize,
    pub samples: usize,
    pub classes: usize,
    pub parallel: bool,
}

impl Network for Fake {
    fn channels(&self) -> usize {
        self.channels
    }
    fn samples(&self) -> usize {
        self.samples
    }
    fn classes(&self) -> usize {
        self.classes
    }
    fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
        let (b, _, n) = x.dim();
        Ok(Array3::from_shape_fn((b, self.classes, n), |(i, k, j)| {
            let v = x[[i, k % self.channels, j]];
            v * v / (1.0 + v * v)
        }))
    }
    fn parallel(&self) -> bool {
        self.parallel
    }
    fn batch_size(&self) -> usize {
        2
    }
}
