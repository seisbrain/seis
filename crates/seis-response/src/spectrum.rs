//! Response spectra of many responses on one grid, each distinct stage
//! shape evaluated once.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{ResponseError, Result};
use crate::grid::Grid;
use crate::model::{C, Response};
use crate::plan::{Options, Plan, plan};
use crate::shape::{Shape, cdiv};

/// Most values (responses times frequencies) [`spectra`] returns (16 GiB).
pub const MAX_VALUES: usize = 1 << 30;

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
    /// The plans of `responses`; the error of the first failing response
    /// (tagged with its index).
    pub fn new(responses: &[Response], opts: &Options) -> Result<Self> {
        let mut plans = Vec::with_capacity(responses.len());
        for (i, r) in responses.iter().enumerate() {
            plans.push(plan(r, opts).map_err(|e| e.at_response(i))?);
        }
        Ok(Self::from_plans(plans))
    }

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

/// `prod(shapes) * (2 pi i f)^power` on `grid`, times `scalar`.
pub fn product(shapes: &[&[C]], scalar: f64, power: i32, grid: &Grid<'_>) -> Vec<C> {
    let mut h = vec![C::new(scalar, 0.0); grid.len()];
    for s in shapes {
        for (z, v) in h.iter_mut().zip(s.iter()) {
            *z *= v;
        }
    }
    convert(&mut h, grid.frequencies(), power);
    h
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

/// Checks that `n` responses at `m` frequencies stay within
/// [`MAX_VALUES`].
pub fn check_size(n: usize, m: usize) -> Result<()> {
    if n.checked_mul(m).is_none_or(|v| v > MAX_VALUES) {
        return Err(ResponseError::invalid(format!(
            "{n} responses at {m} frequencies exceed {MAX_VALUES} values"
        )));
    }
    Ok(())
}

/// The spectra of `responses` on `grid` (one row of `grid.len()` values per
/// response, row-major) and their diagnostics. Distinct shapes are
/// evaluated once; with `parallel`, shapes and rows are computed in the
/// current rayon pool (the results do not depend on it).
pub fn spectra(
    responses: &[Response],
    grid: &Grid<'_>,
    opts: &Options,
    parallel: bool,
) -> Result<(Vec<C>, Vec<Diagnostics>)> {
    check_size(responses.len(), grid.len())?;
    let plans = Plans::new(responses, opts)?;
    let eval = |s: &Shape| Arc::new(s.on(grid));
    let values: Vec<Arc<Vec<C>>> = if parallel {
        plans.shapes.par_iter().map(eval).collect()
    } else {
        plans.shapes.iter().map(eval).collect()
    };
    let row = |i: usize| {
        let ids = &plans.shape_ids[i];
        let parts: Vec<&[C]> = ids.iter().map(|&k| values[k].as_slice()).collect();
        product(&parts, plans.plans[i].scalar, plans.plans[i].power, grid)
    };
    let rows: Vec<Vec<C>> = if parallel {
        (0..responses.len()).into_par_iter().map(row).collect()
    } else {
        (0..responses.len()).map(row).collect()
    };
    let bounds = span(grid.frequencies());
    let diagnostics = (0..responses.len())
        .map(|i| Diagnostics::of(&plans.plans[i], &plans.shapes_of(i), bounds))
        .collect();
    Ok((rows.concat(), diagnostics))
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
    fn spectra_share_shapes_and_cascade() {
        let responses = vec![
            seismometer(1500.0),
            seismometer(1520.0),
            seismometer(1500.0),
        ];
        let opts = Options::default();
        let plans = Plans::new(&responses, &opts).unwrap();
        // Two shapes (sensor, FIR) for three responses.
        assert_eq!(plans.shapes.len(), 2);
        assert_eq!(plans.shape_ids, vec![vec![0, 1]; 3]);
        let grid = Grid::fft(0.005, 4096).unwrap();
        let (rows, diag) = spectra(&responses, &grid, &opts, false).unwrap();
        let m = grid.len();
        assert_eq!(rows.len(), 3 * m);
        assert_eq!(&rows[..m], &rows[2 * m..]);
        // (nothing to warn of, and an input of ground motion)
        let sound = Diagnostics {
            ground_motion: true,
            ..Diagnostics::default()
        };
        assert_eq!(diag, vec![sound; 3]);
        // The product of the single-stage spectra (velocity input, so no
        // conversion for VEL; DISP multiplies by 2 pi i f).
        let stage = |s, output| {
            let o = Options {
                output,
                start_stage: Some(s),
                end_stage: Some(s),
            };
            spectra(&responses[..1], &grid, &o, false).unwrap().0
        };
        let (a, b) = (stage(1, Output::Default), stage(2, Output::Default));
        let disp = Options {
            output: Output::Displacement,
            ..Options::default()
        };
        let (d, _) = spectra(&responses[..1], &grid, &disp, false).unwrap();
        for k in 0..m {
            let want = a[k] * b[k];
            assert!((rows[k] - want).norm() <= 1e-12 * want.norm(), "{k}");
            let w = C::new(0.0, 2.0 * PI * grid.frequencies()[k]);
            assert!((d[k] - want * w).norm() <= 1e-12 * (want * w).norm(), "{k}");
        }
        // Parallel is bit-identical.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let par = pool.install(|| spectra(&responses, &grid, &opts, true).unwrap());
        assert_eq!(par.0, rows);
    }

    #[test]
    fn errors_and_limits() {
        let r = vec![Response::default()];
        let grid = Grid::linspace(1.0, 3);
        let e = spectra(&r, &grid, &Options::default(), false).unwrap_err();
        assert!(matches!(e, ResponseError::Response { index: 0, .. }));
        assert!(check_size(2, MAX_VALUES / 2).is_ok());
        assert!(check_size(2, MAX_VALUES / 2 + 1).is_err());
        assert!(check_size(usize::MAX, 2).is_err());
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
            spectra(std::slice::from_ref(&list), &grid, &opts, false)
                .unwrap()
                .1[0]
        };
        assert!(!check(vec![0.0, 1.0, 4.0]).list_extrapolated);
        assert!(check(vec![0.0, 0.5, 4.0]).list_extrapolated);
        assert!(check(vec![1.0, 4.5]).list_extrapolated);
        assert!(!check(vec![0.0]).list_extrapolated);
        assert_eq!(span(&[]), (f64::INFINITY, f64::NEG_INFINITY));
    }
}
