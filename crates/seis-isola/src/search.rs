//! The grid search over trial sources and time shifts (ISOLA's ONEINV,
//! CNSINV and FIXINV). Each trial source is reduced to per-station blocks
//! (Gram matrices and cross-correlations of its elementary seismograms
//! with the data), from which every time shift, station weighting
//! (bootstrap, jackknife) and mode is solved without the seismograms.

use ndarray::{ArrayView4, Axis};
use seis_waveform::filter::Sos;

use crate::basis::TO_BASIS;
use crate::covariance::{Operator, dot as dotv};
use crate::dc::constrain;
use crate::error::{IsolaError, Result};
use crate::linalg::{M6, cholesky, condition_number, dot, form, log_det, solve};
use crate::signal::{Motion, process};

/// The constraint on the moment tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// All six coefficients.
    Full,
    /// No isotropic part (`a6 = 0`).
    Deviatoric,
    /// A double couple (deviatoric with a zero determinant).
    DoubleCouple,
    /// A given double couple; only the moment is free.
    Fixed,
}

impl Mode {
    /// The coefficients solved for (and the size of the Gram matrix of
    /// the condition number).
    #[must_use]
    pub fn n_coefficients(self) -> usize {
        match self {
            Self::Full | Self::Fixed => 6,
            Self::Deviatoric | Self::DoubleCouple => 5,
        }
    }
}

/// The solution at one trial source and time shift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    /// The coefficients (N·m).
    pub a: [f64; 6],
    /// ISOLA's correlation `sqrt(a^T G^T d / d^T d)` (weighted); NaN if
    /// there is no solution.
    pub correlation: f64,
    /// Variance reduction `1 - |d - s|^2 / |d|^2` (weighted).
    pub variance_reduction: f64,
    /// Condition number of the weighted elementary seismograms.
    pub condition_number: f64,
    /// A double-couple constraint was accepted.
    pub constrained: bool,
}

impl Cell {
    const NONE: Self = Self {
        a: [f64::NAN; 6],
        correlation: f64::NAN,
        variance_reduction: f64::NAN,
        condition_number: f64::NAN,
        constrained: false,
    };

    /// Whether there is a solution.
    #[must_use]
    pub fn valid(&self) -> bool {
        !self.correlation.is_nan()
    }
}

/// The posterior terms of one cell (full and deviatoric modes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Post {
    /// `ln(sqrt(det Cm) exp(-misfit / 2))`.
    pub log_weight: f64,
    /// Cholesky factor of the Gram matrix (`Cm = scale (L L^T)^-1`).
    pub l: M6,
}

/// What one search pass knows of the event.
pub struct Event<'a> {
    /// Samples per record.
    pub n: usize,
    /// Sample interval (s).
    pub dt: f64,
    /// The time shifts (samples).
    pub shifts: &'a [i64],
    /// The filter of each station.
    pub filters: &'a [Option<Sos>],
    /// Motion of data and elementary seismograms.
    pub motion: Motion,
    /// Weight of each station component.
    pub weights: &'a [[f64; 3]],
    /// The mode.
    pub mode: Mode,
    /// Coefficients of the fixed mechanism (unit moment).
    pub fixed: [f64; 6],
    /// Solve each shift with its own Gram matrix (else the unshifted one,
    /// as ISOLA).
    pub exact: bool,
    /// ISOLA's correlation of the plain data also with a covariance.
    pub legacy: bool,
    /// `Cd` of each station component.
    pub ops: &'a [[Operator; 3]],
    /// Weighted data `w d`.
    pub wd: Vec<[Vec<f64>; 3]>,
    /// `Cd^-1 w d`.
    pub y: Vec<[Vec<f64>; 3]>,
    /// `|w d|^2` per station.
    pub dd: Vec<f64>,
    /// `(w d)^T Cd^-1 w d` per station.
    pub dcd: Vec<f64>,
    /// `Cd` is the identity.
    pub plain: bool,
}

impl<'a> Event<'a> {
    /// The event from processed data (`data[s][c]`, filtered
    /// displacement) and the covariance operators.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        data: &[[Vec<f64>; 3]],
        dt: f64,
        shifts: &'a [i64],
        filters: &'a [Option<Sos>],
        motion: Motion,
        weights: &'a [[f64; 3]],
        mode: Mode,
        fixed: [f64; 6],
        exact: bool,
        legacy: bool,
        ops: &'a [[Operator; 3]],
    ) -> Self {
        let n = data.first().map_or(0, |d| d[0].len());
        let wd: Vec<[Vec<f64>; 3]> = data
            .iter()
            .zip(weights)
            .map(|(d, w)| std::array::from_fn(|c| d[c].iter().map(|v| v * w[c]).collect()))
            .collect();
        let y: Vec<[Vec<f64>; 3]> = wd
            .iter()
            .zip(ops)
            .map(|(d, o)| std::array::from_fn(|c| o[c].solve(&d[c])))
            .collect();
        let dd = wd
            .iter()
            .map(|d| d.iter().map(|x| dotv(x, x)).sum())
            .collect();
        let dcd = wd
            .iter()
            .zip(&y)
            .map(|(d, y)| (0..3).map(|c| dotv(&d[c], &y[c])).sum())
            .collect();
        let plain = ops.iter().flatten().all(|o| *o == Operator::Identity);
        Self {
            n,
            dt,
            shifts,
            filters,
            motion,
            weights,
            mode,
            fixed,
            exact,
            legacy,
            ops,
            wd,
            y,
            dd,
            dcd,
            plain,
        }
    }

    /// Number of stations.
    #[must_use]
    pub fn n_stations(&self) -> usize {
        self.weights.len()
    }

    /// The elementary seismograms of one trial source,
    /// `out[s][c][k]` (ISOLA's basis, processed), from the element
    /// seismograms `g` (station, component, element `Mrr..Mtp`, time);
    /// multiplied by the weights if `weighted` (zero components skipped).
    #[must_use]
    pub fn elementary(&self, g: ArrayView4<'_, f64>, weighted: bool) -> Vec<[[Vec<f64>; 6]; 3]> {
        let n = self.n;
        (0..self.n_stations())
            .map(|s| {
                std::array::from_fn(|c| {
                    let w = if weighted { self.weights[s][c] } else { 1.0 };
                    std::array::from_fn(|k| {
                        if w == 0.0 {
                            return Vec::new();
                        }
                        let mut e = vec![0.0; n];
                        for (j, &t) in TO_BASIS[k].iter().enumerate() {
                            if t != 0.0 {
                                let src = g.index_axis(Axis(0), s);
                                let src = src.index_axis(Axis(0), c);
                                let src = src.index_axis(Axis(0), j);
                                for (x, v) in e.iter_mut().zip(src.iter()) {
                                    *x += t * v;
                                }
                            }
                        }
                        process(&mut e, self.filters[s].as_ref(), self.motion, self.dt);
                        if w != 1.0 {
                            for x in &mut e {
                                *x *= w;
                            }
                        }
                        e
                    })
                })
            })
            .collect()
    }
}

/// `sum_u g(u) y(u + tau)` over the overlap.
#[inline]
fn lagged(g: &[f64], y: &[f64], tau: i64) -> f64 {
    let n = g.len();
    let t = tau.unsigned_abs() as usize;
    if tau >= 0 {
        dotv(&g[..n - t], &y[t..])
    } else {
        dotv(&g[t..], &y[..n - t])
    }
}

/// Per-station terms of one trial source.
pub struct Blocks {
    nt: usize,
    /// `G^T Cd^-1 G` (unshifted) per station.
    r: Vec<M6>,
    /// `(S G)^T Cd^-1 w d` per station and shift.
    b: Vec<[f64; 6]>,
    /// `(S G)^T w d` per station and shift (empty if `Cd = I`).
    c: Vec<[f64; 6]>,
    /// `(S G)^T (S G)` per station and shift.
    p: Vec<M6>,
}

fn symmetric(acc: &[f64; 21]) -> M6 {
    let mut m = [0.0; 36];
    let mut i = 0;
    for k in 0..6 {
        for l in k..6 {
            m[k * 6 + l] = acc[i];
            m[l * 6 + k] = acc[i];
            i += 1;
        }
    }
    m
}

impl Blocks {
    /// The blocks of the weighted elementary seismograms `g`.
    #[must_use]
    pub fn new(ev: &Event<'_>, g: &[[[Vec<f64>; 6]; 3]]) -> Self {
        let n = ev.n;
        let nt = ev.shifts.len();
        let ns = ev.n_stations();
        // sample counts at which the running Gram is needed
        let mut marks: Vec<usize> = ev
            .shifts
            .iter()
            .map(|&t| {
                if t >= 0 {
                    n - t as usize
                } else {
                    (-t) as usize
                }
            })
            .chain(std::iter::once(n))
            .collect();
        marks.sort_unstable();
        marks.dedup();
        let mut r = vec![[0.0; 36]; ns];
        let mut b = vec![[0.0; 6]; ns * nt];
        let mut c = if ev.plain {
            Vec::new()
        } else {
            vec![[0.0; 6]; ns * nt]
        };
        let mut p = vec![[0.0; 36]; ns * nt];
        for s in 0..ns {
            let used: Vec<usize> = (0..3).filter(|&k| !g[s][k][0].is_empty()).collect();
            if !ev.exact || !ev.plain {
                for &k in &used {
                    let gs: [&[f64]; 6] = std::array::from_fn(|e| g[s][k][e].as_slice());
                    ev.ops[s][k].add_gram(&gs, &mut r[s]);
                }
            }
            for (t, &tau) in ev.shifts.iter().enumerate() {
                for &k in &used {
                    for e in 0..6 {
                        b[s * nt + t][e] += lagged(&g[s][k][e], &ev.y[s][k], tau);
                        if !ev.plain {
                            c[s * nt + t][e] += lagged(&g[s][k][e], &ev.wd[s][k], tau);
                        }
                    }
                }
            }
            // running Gram over samples, snapshot at the marks
            let mut acc = [0.0; 21];
            let mut snaps = Vec::with_capacity(marks.len());
            let mut next = 0;
            for u in 0..n {
                for &k in &used {
                    let v: [f64; 6] = std::array::from_fn(|e| g[s][k][e][u]);
                    let mut i = 0;
                    for e in 0..6 {
                        for f in e..6 {
                            acc[i] += v[e] * v[f];
                            i += 1;
                        }
                    }
                }
                if next < marks.len() && marks[next] == u + 1 {
                    snaps.push(acc);
                    next += 1;
                }
            }
            let at = |m: usize| snaps[marks.binary_search(&m).expect("a mark")];
            let full = at(n);
            for (t, &tau) in ev.shifts.iter().enumerate() {
                let q = if tau >= 0 {
                    at(n - tau as usize)
                } else {
                    let head = at((-tau) as usize);
                    std::array::from_fn(|i| full[i] - head[i])
                };
                p[s * nt + t] = symmetric(&q);
            }
        }
        Self { nt, r, b, c, p }
    }
}

/// Blocks summed over stations with weights `u` (all one if `None`).
pub struct Sums {
    r: M6,
    b: Vec<[f64; 6]>,
    c: Vec<[f64; 6]>,
    p: Vec<M6>,
    dd: f64,
    dcd: f64,
}

impl Sums {
    /// The weighted sums.
    #[must_use]
    pub fn new(ev: &Event<'_>, blocks: &Blocks, u: Option<&[f64]>) -> Self {
        let nt = blocks.nt;
        let ns = ev.n_stations();
        let weight = |s: usize| u.map_or(1.0, |u| u[s]);
        let mut out = Self {
            r: [0.0; 36],
            b: vec![[0.0; 6]; nt],
            c: if ev.plain {
                Vec::new()
            } else {
                vec![[0.0; 6]; nt]
            },
            p: vec![[0.0; 36]; nt],
            dd: 0.0,
            dcd: 0.0,
        };
        for s in 0..ns {
            let w = weight(s);
            if w == 0.0 {
                continue;
            }
            out.dd += w * ev.dd[s];
            out.dcd += w * ev.dcd[s];
            for (x, y) in out.r.iter_mut().zip(&blocks.r[s]) {
                *x += w * y;
            }
            for t in 0..nt {
                let i = s * nt + t;
                for e in 0..6 {
                    out.b[t][e] += w * blocks.b[i][e];
                    if !ev.plain {
                        out.c[t][e] += w * blocks.c[i][e];
                    }
                }
                for (x, y) in out.p[t].iter_mut().zip(&blocks.p[i]) {
                    *x += w * y;
                }
            }
        }
        out
    }
}

impl Sums {
    /// The Gram matrix the solution at shift index `t` uses.
    #[must_use]
    pub fn gram<'s>(&'s self, ev: &Event<'_>, t: usize) -> &'s M6 {
        if ev.exact { &self.p[t] } else { &self.r }
    }
}

/// How to score cells besides the solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoring {
    /// Compute the condition number.
    pub condition_number: bool,
    /// The posterior with this noise variance (`sigma^2` of `Cd = sigma^2
    /// I`, or 1 for a covariance matrix); `None` for no posterior.
    pub posterior: Option<f64>,
}

/// The solution at shift index `t`.
#[must_use]
pub fn cell(ev: &Event<'_>, sums: &Sums, t: usize, scoring: Scoring) -> (Cell, Option<Post>) {
    let k = ev.mode.n_coefficients();
    let gram = sums.gram(ev, t);
    let b = &sums.b[t];
    let c = if ev.plain { b } else { &sums.c[t] };
    let p = &sums.p[t];
    let dd = sums.dd;
    if !(dd > 0.0) {
        return (Cell::NONE, None);
    }
    let mut post = None;
    let mut constrained = false;
    let (a, correlation) = match ev.mode {
        Mode::Full | Mode::Deviatoric => {
            let Some(l) = cholesky(gram, k) else {
                return (Cell::NONE, None);
            };
            let a = solve(&l, k, b);
            if let Some(noise) = scoring.posterior {
                let scale = noise / ev.dt;
                let misfit = ev.dt * (sums.dcd - dot(&a, b, k)) / noise;
                let log_weight = 0.5 * (k as f64 * scale.ln() - log_det(&l, k)) - 0.5 * misfit;
                post = Some(Post { log_weight, l });
            }
            // the correlation of the whitened data: ISOLA's of the plain
            // data can exceed one with a covariance (PORTING.md)
            let psi = if ev.plain || ev.legacy {
                (dot(&a, c, 6).max(0.0) / dd).sqrt()
            } else {
                (dot(&a, b, 6).max(0.0) / sums.dcd).sqrt()
            };
            (a, psi)
        }
        Mode::DoubleCouple => {
            let Some(l) = cholesky(gram, 5) else {
                return (Cell::NONE, None);
            };
            let free = solve(&l, 5, b);
            let con = constrain(&free, p);
            constrained = con.accepted;
            let da: [f64; 6] = std::array::from_fn(|i| con.a[i] - free[i]);
            let kept = form(p, &free, &free, 5) - form(p, &da, &da, 5);
            (con.a, (kept.max(0.0) / dd).sqrt())
        }
        Mode::Fixed => {
            let a0 = ev.fixed;
            let sum1 = dot(&a0, c, 6);
            let sum2 = form(p, &a0, &a0, 6);
            if !(sum2 > 0.0) {
                return (Cell::NONE, None);
            }
            let moment = sum1 / sum2;
            let psi = if moment < 0.0 {
                0.0
            } else {
                (moment * sum1 / dd).sqrt()
            };
            (a0.map(|v| v * moment.abs()), psi)
        }
    };
    let vr = 1.0 - (dd - 2.0 * dot(&a, c, 6) + form(p, &a, &a, 6)) / dd;
    let cn = if scoring.condition_number {
        condition_number(gram, k)
    } else {
        f64::NAN
    };
    (
        Cell {
            a,
            correlation,
            variance_reduction: vr,
            condition_number: cn,
            constrained,
        },
        post,
    )
}

/// The synthetic (unweighted, `out[s][c]`) of coefficients `a` at shift
/// `tau` from unweighted elementary seismograms.
#[must_use]
pub fn synthetic(g: &[[[Vec<f64>; 6]; 3]], a: &[f64; 6], tau: i64, n: usize) -> Vec<[Vec<f64>; 3]> {
    g.iter()
        .map(|st| {
            std::array::from_fn(|c| {
                let mut out = vec![0.0; n];
                for (k, e) in st[c].iter().enumerate() {
                    for (t, o) in out.iter_mut().enumerate() {
                        let u = t as i64 - tau;
                        if (0..n as i64).contains(&u) {
                            *o += a[k] * e[u as usize];
                        }
                    }
                }
                out
            })
        })
        .collect()
}

/// Check one trial source's element seismograms: shape (station, 3, 6,
/// n) and finite.
pub fn check_point(g: &ArrayView4<'_, f64>, ns: usize, n: usize, point: usize) -> Result<()> {
    if g.shape() != [ns, 3, 6, n] {
        return Err(IsolaError::invalid(format!(
            "elementary seismograms of trial source {point} have shape {:?}, not {:?}",
            g.shape(),
            [ns, 3, 6, n]
        )));
    }
    if !g.iter().all(|v| v.is_finite()) {
        return Err(IsolaError::invalid(format!(
            "elementary seismograms of trial source {point} are not all finite"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{coefficients, tensor};
    use approx::assert_abs_diff_eq;
    use ndarray::Array4;

    /// Element seismograms of `ns` stations: smooth pulses differing by
    /// station, component and element.
    pub(crate) fn elements(ns: usize, n: usize) -> Array4<f64> {
        Array4::from_shape_fn((ns, 3, 6, n), |(s, c, j, t)| {
            let x = t as f64 - 20.0 - 3.0 * s as f64 - 2.0 * j as f64;
            let f = 0.15 + 0.03 * c as f64 + 0.02 * j as f64 + 0.01 * s as f64;
            (-(x * x) / 60.0).exp() * (f * x).sin() * (1.0 + 0.3 * j as f64)
        })
    }

    fn setup<'a>(
        g: &Array4<f64>,
        m: [f64; 6],
        tau: i64,
        shifts: &'a [i64],
        filters: &'a [Option<Sos>],
        weights: &'a [[f64; 3]],
        ops: &'a [[Operator; 3]],
        mode: Mode,
        exact: bool,
    ) -> (Event<'a>, Vec<[[Vec<f64>; 6]; 3]>) {
        let n = g.shape()[3];
        let probe = Event::new(
            &vec![[vec![0.0; n], vec![0.0; n], vec![0.0; n]]; g.shape()[0]],
            0.1,
            shifts,
            filters,
            Motion::Displacement,
            weights,
            mode,
            [0.0; 6],
            exact,
            false,
            ops,
        );
        let raw = probe.elementary(g.view(), false);
        let data = synthetic(&raw, &coefficients(&m), tau, n);
        let fixed = coefficients(&seis_source::tensor::tensor_from_plane(
            30.0, 60.0, 20.0, 1.0,
        ));
        let ev = Event::new(
            &data,
            0.1,
            shifts,
            filters,
            Motion::Displacement,
            weights,
            mode,
            fixed,
            exact,
            false,
            ops,
        );
        let w = ev.elementary(g.view(), true);
        (ev, w)
    }

    const SCORE: Scoring = Scoring {
        condition_number: true,
        posterior: Some(1.0),
    };

    #[test]
    fn recovers_a_tensor_at_its_shift() {
        let (ns, n) = (3, 128);
        let g = elements(ns, n);
        let m = [0.3, -0.5, 0.2, 0.8, -0.4, 0.6];
        let shifts = [-3, 0, 4, 7];
        let filters = vec![None; ns];
        let weights = vec![[1.0, 0.5, 2.0]; ns];
        let ops = vec![[Operator::Identity, Operator::Identity, Operator::Identity]; ns];
        for exact in [true, false] {
            let (ev, w) = setup(
                &g,
                m,
                4,
                &shifts,
                &filters,
                &weights,
                &ops,
                Mode::Full,
                exact,
            );
            let blocks = Blocks::new(&ev, &w);
            let sums = Sums::new(&ev, &blocks, None);
            let (best, post) = cell(&ev, &sums, 2, SCORE);
            assert!(best.valid() && post.is_some());
            let got = tensor(&best.a);
            for (x, y) in got.iter().zip(&m) {
                assert_abs_diff_eq!(x, y, epsilon = 1e-8);
            }
            assert_abs_diff_eq!(best.variance_reduction, 1.0, epsilon = 1e-10);
            assert_abs_diff_eq!(best.correlation, 1.0, epsilon = 1e-8);
            assert!(best.condition_number >= 1.0);
            for t in [0, 1, 3] {
                let (other, _) = cell(&ev, &sums, t, SCORE);
                assert!(other.correlation < best.correlation);
            }
        }
    }

    #[test]
    fn blocks_match_direct_products() {
        let (ns, n) = (2, 64);
        let g = elements(ns, n);
        let shifts = [-5, 0, 3];
        let filters = vec![None; ns];
        let weights = vec![[1.0, 0.0, 2.0], [0.5, 1.0, 1.0]];
        let f = |i: usize, j: usize| 0.7f64.powi((i - j) as i32);
        let dense = crate::covariance::Cholesky::new(n, f).unwrap();
        let ops = vec![
            [
                Operator::Dense(dense.clone()),
                Operator::Identity,
                Operator::Exponential {
                    variance: 1.0,
                    rho: 0.7,
                },
            ],
            [
                Operator::Identity,
                Operator::Dense(dense),
                Operator::Identity,
            ],
        ];
        let m = [1.0, 0.2, -0.3, 0.1, 0.5, -0.2];
        let (ev, w) = setup(
            &g,
            m,
            3,
            &shifts,
            &filters,
            &weights,
            &ops,
            Mode::Full,
            false,
        );
        assert!(!ev.plain);
        let blocks = Blocks::new(&ev, &w);
        for s in 0..ns {
            for (t, &tau) in shifts.iter().enumerate() {
                // shifted, weighted elementary seismograms
                let sh: Vec<[Vec<f64>; 6]> = (0..3)
                    .map(|c| {
                        std::array::from_fn(|k| {
                            let src = &w[s][c][k];
                            (0..n as i64)
                                .map(|i| {
                                    let u = i - tau;
                                    if src.is_empty() || !(0..n as i64).contains(&u) {
                                        0.0
                                    } else {
                                        src[u as usize]
                                    }
                                })
                                .collect()
                        })
                    })
                    .collect();
                for k in 0..6 {
                    let b: f64 = (0..3).map(|c| dotv(&sh[c][k], &ev.y[s][c])).sum();
                    let cc: f64 = (0..3).map(|c| dotv(&sh[c][k], &ev.wd[s][c])).sum();
                    assert_abs_diff_eq!(blocks.b[s * 3 + t][k], b, epsilon = 1e-10);
                    assert_abs_diff_eq!(blocks.c[s * 3 + t][k], cc, epsilon = 1e-10);
                    for l in 0..6 {
                        let p: f64 = (0..3).map(|c| dotv(&sh[c][k], &sh[c][l])).sum();
                        assert_abs_diff_eq!(blocks.p[s * 3 + t][k * 6 + l], p, epsilon = 1e-10);
                    }
                }
            }
        }
        // weights: a zero weight removes the station
        let sums = Sums::new(&ev, &blocks, Some(&[0.0, 2.0]));
        assert_abs_diff_eq!(sums.dd, 2.0 * ev.dd[1]);
        assert_abs_diff_eq!(sums.dcd, 2.0 * ev.dcd[1]);
    }

    #[test]
    fn modes() {
        let (ns, n) = (3, 128);
        let g = elements(ns, n);
        let shifts = [0, 2];
        let filters = vec![None; ns];
        let weights = vec![[1.0; 3]; ns];
        let ops = vec![[Operator::Identity, Operator::Identity, Operator::Identity]; ns];
        let dc = seis_source::tensor::tensor_from_plane(30.0, 60.0, 20.0, 2.0);
        for mode in [Mode::Deviatoric, Mode::DoubleCouple, Mode::Fixed] {
            let (ev, w) = setup(&g, dc, 2, &shifts, &filters, &weights, &ops, mode, true);
            let blocks = Blocks::new(&ev, &w);
            let sums = Sums::new(&ev, &blocks, None);
            let (best, _) = cell(&ev, &sums, 1, SCORE);
            for (x, y) in tensor(&best.a).iter().zip(&dc) {
                assert_abs_diff_eq!(x, y, epsilon = 1e-6);
            }
            assert_abs_diff_eq!(best.variance_reduction, 1.0, epsilon = 1e-8);
            assert_abs_diff_eq!(best.correlation, 1.0, epsilon = 1e-6);
            assert_eq!(best.constrained, mode == Mode::DoubleCouple);
        }
        // a reversed fixed mechanism: zero correlation
        let neg = dc.map(|v| -v);
        let (ev, w) = setup(
            &g,
            neg,
            2,
            &shifts,
            &filters,
            &weights,
            &ops,
            Mode::Fixed,
            true,
        );
        let blocks = Blocks::new(&ev, &w);
        let sums = Sums::new(&ev, &blocks, None);
        let (c, post) = cell(&ev, &sums, 1, SCORE);
        assert_eq!(c.correlation, 0.0);
        assert!(post.is_none());
        assert!(c.variance_reduction < 0.0);
    }

    #[test]
    fn no_solution() {
        let (ns, n) = (1, 32);
        let g = Array4::<f64>::zeros((ns, 3, 6, n));
        let shifts = [0];
        let filters = vec![None; ns];
        let weights = vec![[1.0; 3]; ns];
        let ops = vec![[Operator::Identity, Operator::Identity, Operator::Identity]; ns];
        let data = vec![[vec![1.0; n], vec![0.0; n], vec![0.0; n]]];
        for mode in [Mode::Full, Mode::DoubleCouple, Mode::Fixed] {
            let ev = Event::new(
                &data,
                0.1,
                &shifts,
                &filters,
                Motion::Displacement,
                &weights,
                mode,
                [1.0; 6],
                true,
                false,
                &ops,
            );
            let w = ev.elementary(g.view(), true);
            let blocks = Blocks::new(&ev, &w);
            let sums = Sums::new(&ev, &blocks, None);
            assert!(!cell(&ev, &sums, 0, SCORE).0.valid());
            // no data power
            let sums = Sums::new(&ev, &blocks, Some(&[0.0]));
            assert!(!cell(&ev, &sums, 0, SCORE).0.valid());
        }
    }

    #[test]
    fn checks_points() {
        let g = Array4::<f64>::zeros((2, 3, 6, 10));
        assert!(check_point(&g.view(), 2, 10, 0).is_ok());
        assert!(check_point(&g.view(), 3, 10, 0).is_err());
        let mut bad = g.clone();
        bad[[1, 2, 5, 9]] = f64::NAN;
        assert!(check_point(&bad.view(), 2, 10, 4).is_err());
        assert_eq!(Mode::Full.n_coefficients(), 6);
        assert_eq!(Mode::DoubleCouple.n_coefficients(), 5);
    }
}
