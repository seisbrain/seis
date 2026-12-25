//! The spectrum of a response, and the plans of many responses with the stage
//! shapes that they share.

use std::collections::HashMap;
use std::f64::consts::PI;

use rayon::prelude::*;

use crate::error::Result;
use crate::grid::Grid;
use crate::model::{C, Response};
use crate::plan::{Options, Plan, plan};
use crate::shape::{Shape, cdiv};

/// Plans of many responses with their distinct shapes.
#[derive(Debug)]
pub struct Plans {
    /// One plan per response.
    pub plans: Vec<Plan>,
    /// The distinct shapes.
    pub shapes: Vec<Shape>,
    /// For each response, the indices of its shapes in [`Plans::shapes`].
    pub shape_ids: Vec<Vec<usize>>,
}

impl Plans {
    /// `plans` with their shapes moved into the distinct [`Plans::shapes`].
    #[must_use]
    pub fn from_plans(mut plans: Vec<Plan>) -> Self {
        let mut index: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut shapes = Vec::new();
        let mut shape_ids = Vec::with_capacity(plans.len());
        for p in &mut plans {
            let ids = std::mem::take(&mut p.shapes)
                .into_iter()
                .map(|s| {
                    *index.entry(s.key()).or_insert_with(|| {
                        shapes.push(s);
                        shapes.len() - 1
                    })
                })
                .collect();
            shape_ids.push(ids);
        }
        Self {
            plans,
            shapes,
            shape_ids,
        }
    }

    /// The shapes of plan `i`.
    #[must_use]
    pub fn shapes_of(&self, i: usize) -> Vec<&Shape> {
        self.shape_ids[i].iter().map(|&k| &self.shapes[k]).collect()
    }
}

/// Multiplies `h` by `(2 pi i f)^power` (dividing for a negative power,
/// with 0 at 0 Hz).
pub fn convert(h: &mut [C], frequencies: &[f64], power: i32) {
    if power == 0 {
        return;
    }
    for (z, &f) in h.iter_mut().zip(frequencies) {
        let w = C::new(0.0, 2.0 * PI * f);
        if power > 0 {
            for _ in 0..power {
                *z *= w;
            }
        } else if f == 0.0 {
            *z = C::new(0.0, 0.0);
        } else {
            for _ in 0..-power {
                *z = cdiv(*z, w);
            }
        }
    }
}

/// Diagnostics of one evaluated response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Diagnostics {
    /// See [`Plan::sensitivity_mismatch`].
    pub sensitivity_mismatch: bool,
    /// See [`Plan::polynomial_offset`].
    pub polynomial_offset: bool,
    /// A response list is evaluated outside its frequencies (ObsPy warns):
    /// below its lowest at the lowest positive grid frequency, or above its
    /// highest.
    pub list_extrapolated: bool,
    /// See [`Plan::ground_motion`].
    pub ground_motion: bool,
}

/// The lowest positive and the highest frequency of `f` (infinite when
/// there are none), as ObsPy's response-list warning compares them.
#[must_use]
pub fn span(f: &[f64]) -> (f64, f64) {
    let lowest = f
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let highest = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lowest, highest)
}

impl Diagnostics {
    /// The diagnostics of plan `p` with shapes `shapes` on a grid of
    /// [`span`] `(lowest, highest)`.
    #[must_use]
    pub fn of(p: &Plan, shapes: &[&Shape], (lowest, highest): (f64, f64)) -> Self {
        let list_extrapolated = shapes
            .iter()
            .filter_map(|s| s.list_range())
            .any(|(lo, hi)| (lowest.is_finite() && lowest < lo) || highest > hi);
        Self {
            sensitivity_mismatch: p.sensitivity_mismatch,
            polynomial_offset: p.polynomial_offset,
            list_extrapolated,
            ground_motion: p.ground_motion,
        }
    }
}

/// The spectrum of `response` on `grid` and its diagnostics: the shapes of its
/// stages multiplied in their order, times the scalar and `(2 pi i f)^power` of
/// its plan. With `parallel`, the stages are evaluated in the current rayon
/// pool (the results do not depend on it).
pub fn spectrum(
    response: &Response,
    grid: &Grid<'_>,
    opts: &Options,
    parallel: bool,
) -> Result<(Vec<C>, Diagnostics)> {
    let plan = plan(response, opts)?;
    let values: Vec<Vec<C>> = if parallel {
        plan.shapes.par_iter().map(|s| s.on(grid)).collect()
    } else {
        plan.shapes.iter().map(|s| s.on(grid)).collect()
    };
    let mut h = vec![C::new(plan.scalar, 0.0); grid.len()];
    for stage in &values {
        for (z, v) in h.iter_mut().zip(stage) {
            *z *= v;
        }
    }
    convert(&mut h, grid.frequencies(), plan.power);
    let shapes: Vec<&Shape> = plan.shapes.iter().collect();
    let diagnostics = Diagnostics::of(&plan, &shapes, span(grid.frequencies()));
    Ok((h, diagnostics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Filter, PzTransfer, Sensitivity, Stage, Symmetry};
    use crate::plan::Output;
    use crate::units::Unit;

    fn seismometer(gain: f64) -> Response {
        Response {
            stages: vec![
                Stage::new(
                    1,
                    Filter::PolesZeros {
                        transfer: PzTransfer::LaplaceRadians,
                        normalization_factor: 1.0,
                        normalization_frequency: 1.0,
                        zeros: vec![C::new(0.0, 0.0); 2],
                        poles: vec![C::new(-0.037, 0.037), C::new(-0.037, -0.037)],
                    },
                )
                .with_gain(gain, 1.0)
                .with_input_units(Unit::parse(Some("M/S"))),
                Stage::new(
                    2,
                    Filter::Fir {
                        symmetry: Symmetry::None,
                        coefficients: (0..60)
                            .map(|i| (1.0 + f64::from(i % 3) / 100.0) / 60.6)
                            .collect(),
                    },
                )
                .with_gain(1.0, 1.0)
                .with_decimation(2000.0, 0.001),
            ],
            sensitivity: Some(Sensitivity {
                value: gain,
                frequency: 1.0,
            }),
            polynomial: vec![],
        }
    }

    #[test]
    fn conversion_powers() {
        let f = [0.0, 0.5];
        let w = C::new(0.0, PI);
        let mut h = vec![C::new(1.0, 0.0); 2];
        convert(&mut h, &f, 2);
        assert_eq!(h, vec![C::new(0.0, 0.0), w * w]);
        let mut h = vec![C::new(1.0, 0.0); 2];
        convert(&mut h, &f, -2);
        assert_eq!(h[0], C::new(0.0, 0.0));
        assert!((h[1] - cdiv(cdiv(C::new(1.0, 0.0), w), w)).norm() < 1e-16);
        let mut h = vec![C::new(3.0, 0.0); 2];
        convert(&mut h, &f, 0);
        assert_eq!(h, vec![C::new(3.0, 0.0); 2]);
    }

    #[test]
    fn plans_share_equal_shapes() {
        let plan = |gain| plan(&seismometer(gain), &Options::default()).unwrap();
        let plans = Plans::from_plans([1500.0, 1520.0, 1500.0].map(plan).to_vec());
        // Two shapes (sensor, FIR) for three responses.
        assert_eq!(plans.shapes.len(), 2);
        assert_eq!(plans.shape_ids, vec![vec![0, 1]; 3]);
    }

    #[test]
    fn a_cascade_is_the_product_of_its_stages() {
        let response = seismometer(1500.0);
        let grid = Grid::fft(0.005, 4096).unwrap();
        let on = |output, stage, parallel| {
            let opts = Options {
                output,
                start_stage: stage,
                end_stage: stage,
            };
            spectrum(&response, &grid, &opts, parallel).unwrap()
        };
        let (h, diagnostics) = on(Output::Velocity, None, false);
        // (nothing to warn of, and an input of ground motion)
        let sound = Diagnostics {
            ground_motion: true,
            ..Diagnostics::default()
        };
        assert_eq!(diagnostics, sound);
        // The product of the single-stage spectra (velocity input, so no
        // conversion for VEL; DISP multiplies by 2 pi i f).
        let (a, _) = on(Output::Default, Some(1), false);
        let (b, _) = on(Output::Default, Some(2), false);
        let (d, _) = on(Output::Displacement, None, false);
        for k in 0..grid.len() {
            let want = a[k] * b[k];
            assert!((h[k] - want).norm() <= 1e-12 * want.norm(), "{k}");
            let w = C::new(0.0, 2.0 * PI * grid.frequencies()[k]);
            assert!((d[k] - want * w).norm() <= 1e-12 * (want * w).norm(), "{k}");
        }
        // Parallel is bit-identical.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| on(Output::Velocity, None, true)).0, h);
    }

    #[test]
    fn list_extrapolation_diagnostics() {
        let list = Response {
            stages: vec![
                Stage::new(
                    1,
                    Filter::List {
                        frequency: vec![1.0, 2.0, 3.0, 4.0],
                        amplitude: vec![1.0; 4],
                        phase: vec![0.0; 4],
                    },
                )
                .with_gain(1.0, 1.0),
            ],
            sensitivity: None,
            polynomial: vec![],
        };
        let opts = Options {
            output: Output::Default,
            ..Options::default()
        };
        let check = |f: Vec<f64>| {
            let grid = Grid::from_frequencies(std::borrow::Cow::Owned(f));
            spectrum(&list, &grid, &opts, false).unwrap().1
        };
        assert!(!check(vec![0.0, 1.0, 4.0]).list_extrapolated);
        assert!(check(vec![0.0, 0.5, 4.0]).list_extrapolated);
        assert!(check(vec![1.0, 4.5]).list_extrapolated);
        assert!(!check(vec![0.0]).list_extrapolated);
        assert_eq!(span(&[]), (f64::INFINITY, f64::NEG_INFINITY));
    }
}
