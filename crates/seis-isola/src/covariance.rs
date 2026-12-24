//! Data covariance matrices `Cd`, one per station and component (ISOLA
//! 2024's block-diagonal matrices; Zahradník & Sokos, 2025, Text S1), and
//! the products with `Cd^-1` the inversion needs. `Cd^-1` is never
//! formed: the exponential matrix has a tridiagonal inverse, the others
//! are factored by Cholesky. The Gram matrices of shifted seismograms in
//! a Toeplitz metric follow from shift to shift in `O(n)` by the
//! Gohberg–Semencul structure of its inverse, not `O(n^2)` each.
//!
//! * `Exponential` (ISOLA type 2): `Cd_ij = s^2 exp(-|i - j| / L)` with
//!   `s^2` the variance of the residual (mean removed, divided by n) and
//!   `L` the correlation length in samples.
//! * `Toeplitz` (type 3): `Cd_ij = c(|i - j|) + e delta_ij` with `c` the
//!   biased autocovariance of the residual (mean removed, divided by n).
//! * `Nonstationary` (type 4): the residual divided by its moving
//!   standard deviation `s_i` (a centred window, shortened at the ends,
//!   divided by its length minus one), its autocovariance `c`, then
//!   `Cd_ij = c(|i - j|) s_i s_j + e delta_ij`.
//! * `Noise` (BayesISOLA; Vackář et al., 2017): as `Toeplitz`, from a
//!   record of `m` samples of noise before the event.
//!
//! The autocovariance `c` of a record of `m` samples is tapered by
//! Bartlett's lag window to a tenth of the record (`LAG_FRACTION`), its
//! lag `k` weighted by `max(0, 1 - k / (m / 10))`: always for `Noise`,
//! for `Toeplitz` and `Nonstationary` unless `Settings::taper` is off
//! (ISOLA 2024's raw autocovariance, `legacy_isola`). Untapered, the
//! autocovariance of a record as long as the window is a raw
//! periodogram, and whitening by it made the errors 1.5 to 2.3 times too
//! small; the spectral estimate of a lag window of `M` lags has a
//! relative variance near `2 M / (3 m)`, which a tenth keeps near 7 %.
//! The window also cuts the correlation of band-passed noise beyond a
//! tenth of the record: with a record as long as the window (always the
//! residual's), the errors of noise band-passed to 0.02–0.08 Hz at 1 Hz
//! are up to 1.6 times too small, with four windows of noise up to 1.26
//! (`tests/isola/test_isola_calibration.py`).
//!
//! `e` is the regularization times the largest variance of the station's
//! three components (ISOLA's `max / 100`). The exponential matrix is
//! positive definite for any `L > 0` and, as in ISOLA 2024
//! (`prep_COMPVAR.m`), is not regularized.

use rayon::prelude::*;

use crate::error::{IsolaError, Result};

/// The longest lag of a tapered autocovariance, as a fraction of its
/// record (the Bartlett window reaches zero there).
pub const LAG_FRACTION: f64 = 0.1;

/// Largest memory (bytes) the factored covariance matrices may take.
pub const MAX_COVARIANCE_BYTES: usize = 4 << 30;

/// The kind of data covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A constant variance (ISOLA type 1).
    None,
    /// Exponentially correlated residuals (type 2).
    Exponential,
    /// Stationary residual autocovariance (type 3).
    Toeplitz,
    /// Non-stationary residual autocovariance (type 4).
    Nonstationary,
    /// Pre-event noise autocovariance (BayesISOLA).
    Noise,
}

impl Kind {
    /// Whether `Cd` comes from the residual of an earlier inversion.
    #[must_use]
    pub fn from_residual(self) -> bool {
        matches!(
            self,
            Self::Exponential | Self::Toeplitz | Self::Nonstationary
        )
    }
}

/// A lower-triangular matrix packed by rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Cholesky {
    n: usize,
    l: Vec<f64>,
}

#[inline]
fn row(i: usize) -> usize {
    i * (i + 1) / 2
}

impl Cholesky {
    /// The factor `L L^T = A` of the symmetric matrix `a(i, j)` (`j <= i`);
    /// `None` if it is not positive definite.
    pub fn new(n: usize, a: impl Fn(usize, usize) -> f64) -> Option<Self> {
        let mut l = vec![0.0; row(n)];
        for i in 0..n {
            let ri = row(i);
            for j in 0..=i {
                let rj = row(j);
                let mut s = a(i, j);
                for k in 0..j {
                    s -= l[ri + k] * l[rj + k];
                }
                if i == j {
                    if !(s > 0.0 && s.is_finite()) {
                        return None;
                    }
                    l[ri + i] = s.sqrt();
                } else {
                    l[ri + j] = s / l[rj + j];
                }
            }
        }
        Some(Self { n, l })
    }

    /// `L^-1 v` in place.
    pub fn forward(&self, v: &mut [f64]) {
        for i in 0..self.n {
            let ri = row(i);
            let mut s = v[i];
            for k in 0..i {
                s -= self.l[ri + k] * v[k];
            }
            v[i] = s / self.l[ri + i];
        }
    }

    /// `L^-1` of six vectors at once, interleaved (`v[i][a]` is sample
    /// `i` of vector `a`): one pass over the factor for all six, each
    /// vector's arithmetic in `forward`'s order (identical results).
    pub fn forward_six(&self, v: &mut [[f64; 6]]) {
        for i in 0..self.n {
            let ri = row(i);
            let mut s = v[i];
            for (l, vk) in self.l[ri..ri + i].iter().zip(&v[..i]) {
                for a in 0..6 {
                    s[a] -= l * vk[a];
                }
            }
            let d = self.l[ri + i];
            for a in 0..6 {
                v[i][a] = s[a] / d;
            }
        }
    }

    /// `L^-T v` in place.
    pub fn backward(&self, v: &mut [f64]) {
        for i in (0..self.n).rev() {
            let ri = row(i);
            v[i] /= self.l[ri + i];
            let x = v[i];
            for k in 0..i {
                v[k] -= self.l[ri + k] * x;
            }
        }
    }
}

/// `Cd` of one station component.
#[derive(Debug, Clone, PartialEq)]
pub enum Operator {
    /// The identity (ISOLA type 1 and unused components).
    Identity,
    /// `var * rho^|i - j|`.
    Exponential {
        /// The variance.
        variance: f64,
        /// The correlation of neighbouring samples.
        rho: f64,
    },
    /// A factored matrix.
    Dense(Cholesky),
    /// A factored symmetric Toeplitz matrix and the first column of its
    /// inverse.
    Toeplitz(Cholesky, Vec<f64>),
}

impl Operator {
    /// `Cd^-1 v`.
    #[must_use]
    pub fn solve(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Identity => v.to_vec(),
            Self::Exponential { variance, rho } => {
                // the inverse of an AR(1) covariance is tridiagonal
                let n = v.len();
                let scale = 1.0 / (variance * (1.0 - rho * rho));
                let mid = 1.0 + rho * rho;
                (0..n)
                    .map(|i| {
                        let d = if i == 0 || i == n - 1 { 1.0 } else { mid };
                        let mut s = d * v[i];
                        if i > 0 {
                            s -= rho * v[i - 1];
                        }
                        if i + 1 < n {
                            s -= rho * v[i + 1];
                        }
                        s * scale
                    })
                    .collect()
            }
            Self::Dense(c) | Self::Toeplitz(c, _) => {
                let mut x = v.to_vec();
                c.forward(&mut x);
                c.backward(&mut x);
                x
            }
        }
    }

    /// `v^T Cd^-1 v`.
    #[cfg(test)]
    pub fn quadratic(&self, v: &[f64]) -> f64 {
        dot(v, &self.solve(v))
    }

    /// `(S G)^T Cd^-1 (S G)` of the six traces `g` shifted by each of
    /// `shifts` (samples, `shifted()`), added to `out` (one per shift).
    pub fn add_shifted_grams(&self, g: &[&[f64]; 6], shifts: &[i64], out: &mut [[f64; 36]]) {
        if let Self::Toeplitz(c, first) = self
            && let Some(grams) = toeplitz_grams(c, first, g, shifts)
        {
            for (o, q) in out.iter_mut().zip(grams) {
                for (x, y) in o.iter_mut().zip(q) {
                    *x += y;
                }
            }
            return;
        }
        for (o, &tau) in out.iter_mut().zip(shifts) {
            let sg: [Vec<f64>; 6] = std::array::from_fn(|e| shifted(g[e], tau));
            let gs: [&[f64]; 6] = std::array::from_fn(|e| sg[e].as_slice());
            self.add_gram(&gs, o);
        }
    }

    /// `G^T Cd^-1 G` of the six traces `g` added to `out` (row major).
    pub fn add_gram(&self, g: &[&[f64]; 6], out: &mut [f64; 36]) {
        match self {
            Self::Dense(c) | Self::Toeplitz(c, _) => add_factored_gram(c, g, out),
            _ => {
                let w: Vec<Vec<f64>> = g.iter().map(|gk| self.solve(gk)).collect();
                for k in 0..6 {
                    for l in k..6 {
                        let s = dot(g[k], &w[l]);
                        out[k * 6 + l] += s;
                        if l != k {
                            out[l * 6 + k] += s;
                        }
                    }
                }
            }
        }
    }
}

/// `g` shifted by `tau` samples within its window: `out[v] = g[v - tau]`,
/// zero where `v - tau` is outside.
#[must_use]
pub fn shifted(g: &[f64], tau: i64) -> Vec<f64> {
    let n = g.len();
    let t = (tau.unsigned_abs() as usize).min(n);
    let mut out = vec![0.0; n];
    if tau >= 0 {
        out[t..].copy_from_slice(&g[..n - t]);
    } else {
        out[..n - t].copy_from_slice(&g[t..]);
    }
    out
}

/// `G^T C^-1 G = (L^-1 G)^T (L^-1 G)` of the six traces `g` added to
/// `out`, `L` the factor `c`.
fn add_factored_gram(c: &Cholesky, g: &[&[f64]; 6], out: &mut [f64; 36]) {
    let mut z: Vec<[f64; 6]> = (0..g[0].len())
        .map(|i| std::array::from_fn(|a| g[a][i]))
        .collect();
    c.forward_six(&mut z);
    for k in 0..6 {
        for l in k..6 {
            let s = z.iter().fold(0.0, |s, v| s + v[k] * v[l]);
            out[k * 6 + l] += s;
            if l != k {
                out[l * 6 + k] += s;
            }
        }
    }
}

/// The Gram matrix `G^T C^-1 G` of six traces, `C` of factor `c`.
fn gram_of(c: &Cholesky, g: &[&[f64]; 6]) -> [f64; 36] {
    let mut out = [0.0; 36];
    add_factored_gram(c, g, &mut out);
    out
}

/// Largest difference, relative to the largest element, between the
/// Gram matrix of the shift recursion and the direct one at the last
/// shift: beyond it the recursion is not trusted.
const RECURSION_TOLERANCE: f64 = 1e-8;

/// `(S G)^T C^-1 (S G)` of `g` for each of `shifts`, `C` a symmetric
/// Toeplitz matrix of factor `c` whose inverse `W` has the first column
/// `x`; `None` (compute each directly) for a shift beyond the traces, or
/// if the recursion drifted (a nearly singular `C`).
///
/// `W` is persymmetric and, by the Gohberg–Semencul formula,
/// `W[i+1][j+1] = W[i][j] + (x[i+1] x[j+1] - z[i+1] z[j+1]) / x[0]` with
/// `z[0] = 0`, `z[i] = x[n-i]`. So with `Q(t) = sum W[a+t][b+t] g[a] g[b]`
/// over `a, b <= m = n - 1 - t` (the delay `t`),
/// `Q(t+1) = Q(t) - g[m] R^T - R g[m]^T + x[0] g[m] g[m]^T + D D^T - P P^T`
/// with `R = sum_a x[m-a] g[a]` (the last row of `W`), and `D`, `P` the
/// sums of `x[a+t+1] g[a]` and `z[a+t+1] g[a]` over `a < m`, over
/// `sqrt(x[0])`. Advances are delays of the reversed traces.
fn toeplitz_grams(
    c: &Cholesky,
    x: &[f64],
    g: &[&[f64]; 6],
    shifts: &[i64],
) -> Option<Vec<[f64; 36]>> {
    let n = x.len();
    if shifts.iter().any(|t| t.unsigned_abs() as usize >= n)
        || !x.iter().all(|v| v.is_finite())
        || x[0] <= 0.0
    {
        return None;
    }
    let root = x[0].sqrt();
    let d: Vec<f64> = x.iter().map(|v| v / root).collect();
    let z: Vec<f64> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { x[n - i] / root })
        .collect();
    let q0 = gram_of(c, g);
    let mut out = vec![[0.0; 36]; shifts.len()];
    for sign in [1i64, -1] {
        let traces: Vec<Vec<f64>> = g
            .iter()
            .map(|t| {
                if sign > 0 {
                    t.to_vec()
                } else {
                    t.iter().rev().copied().collect()
                }
            })
            .collect();
        let reach = shifts.iter().map(|&t| sign * t).max().unwrap_or(0).max(0) as usize;
        let mut q = q0;
        for tau in 0..=reach {
            for (o, &t) in out.iter_mut().zip(shifts) {
                if sign * t == tau as i64 {
                    *o = q;
                }
            }
            if tau == reach {
                break;
            }
            let m = n - 1 - tau;
            let mut r = [0.0; 6];
            let mut dd = [0.0; 6];
            let mut pp = [0.0; 6];
            for e in 0..6 {
                let t = &traces[e];
                r[e] = (0..=m).map(|a| x[m - a] * t[a]).sum();
                dd[e] = (0..m).map(|a| d[a + tau + 1] * t[a]).sum();
                pp[e] = (0..m).map(|a| z[a + tau + 1] * t[a]).sum();
            }
            for e in 0..6 {
                let ge = traces[e][m];
                for f in 0..6 {
                    let gf = traces[f][m];
                    q[e * 6 + f] +=
                        -ge * r[f] - gf * r[e] + x[0] * ge * gf + dd[e] * dd[f] - pp[e] * pp[f];
                }
            }
        }
        // the last shift directly: the recursion must agree
        let sg: [Vec<f64>; 6] = std::array::from_fn(|e| shifted(&traces[e], reach as i64));
        let gs: [&[f64]; 6] = std::array::from_fn(|e| sg[e].as_slice());
        let direct = gram_of(c, &gs);
        let top = direct.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let off = direct
            .iter()
            .zip(&q)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let finite = direct.iter().chain(&q).all(|v| v.is_finite());
        if !finite || off > RECURSION_TOLERANCE * top {
            return None;
        }
    }
    Some(out)
}

/// `x . y`.
#[inline]
#[must_use]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// The covariance settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The kind.
    pub kind: Kind,
    /// Correlation length of `Exponential` (samples).
    pub correlation_samples: f64,
    /// Moving window of `Nonstationary` (samples).
    pub window_samples: usize,
    /// `e` as a fraction of the station's largest variance.
    pub regularization: f64,
    /// Bartlett's lag window on the residual autocovariances of
    /// `Toeplitz` and `Nonstationary` (`Noise` always has it); off,
    /// ISOLA 2024's raw ones.
    pub taper: bool,
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// The biased autocovariance of `x` (mean removed, divided by its
/// length) at lags `0..n`; zero beyond `x`.
#[must_use]
pub fn autocovariance(x: &[f64], n: usize) -> Vec<f64> {
    let m = x.len();
    let mu = mean(x);
    let d: Vec<f64> = x.iter().map(|v| v - mu).collect();
    (0..n)
        .map(|k| {
            if k >= m {
                0.0
            } else {
                dot(&d[..m - k], &d[k..]) / m as f64
            }
        })
        .collect()
}

/// The moving standard deviation of `x` over centred windows of `k`
/// samples (MATLAB's ``movstd``: shortened at the ends, normalized by the
/// window's length minus one, zero for a single sample).
#[must_use]
pub fn moving_std(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let before = k / 2;
    let after = k - 1 - before;
    (0..n)
        .map(|i| {
            let w = &x[i.saturating_sub(before)..(i + after + 1).min(n)];
            if w.len() < 2 {
                return 0.0;
            }
            let mu = mean(w);
            let ss: f64 = w.iter().map(|v| (v - mu) * (v - mu)).sum();
            (ss / (w.len() - 1) as f64).sqrt()
        })
        .collect()
}

/// A covariance function of one component before regularization:
/// `cd(i, j)` for `j <= i` and its largest variance.
enum Shape {
    Exponential(f64),
    Toeplitz(Vec<f64>),
    Scaled(Vec<f64>, Vec<f64>),
}

impl Shape {
    fn max_variance(&self) -> f64 {
        match self {
            Self::Exponential(v) => *v,
            Self::Toeplitz(c) => c[0],
            Self::Scaled(c, s) => s.iter().fold(0.0f64, |m, v| m.max(c[0] * v * v)),
        }
    }
}

/// `c`, an autocovariance of a record of `m` samples, tapered by
/// Bartlett's lag window to `LAG_FRACTION` of the record.
fn bartlett(mut c: Vec<f64>, m: usize) -> Vec<f64> {
    let longest = LAG_FRACTION * m as f64;
    for (k, v) in c.iter_mut().enumerate() {
        *v *= (1.0 - k as f64 / longest).max(0.0);
    }
    c
}

fn shape(kind: Kind, x: &[f64], n: usize, window: usize, taper: bool) -> Shape {
    let lags = |c: Vec<f64>, m: usize| if taper { bartlett(c, m) } else { c };
    match kind {
        Kind::Exponential => Shape::Exponential(autocovariance(x, 1)[0]),
        Kind::Nonstationary => {
            let mut s = moving_std(x, window);
            let top = s.iter().fold(0.0f64, |m, v| m.max(*v));
            // a flat window has no spread: keep the scaling finite
            for v in &mut s {
                if *v <= top * 1e-12 {
                    *v = top * 1e-12;
                }
            }
            let scaled: Vec<f64> = if top > 0.0 {
                x.iter().zip(&s).map(|(v, s)| v / s).collect()
            } else {
                vec![0.0; x.len()]
            };
            Shape::Scaled(lags(autocovariance(&scaled, n), x.len()), s)
        }
        Kind::Noise => Shape::Toeplitz(bartlett(autocovariance(x, n), x.len())),
        // Toeplitz
        _ => Shape::Toeplitz(lags(autocovariance(x, n), x.len())),
    }
}

/// The operators of one station from its three records (residuals, or
/// noise for `Kind::Noise`) of `n` samples; components with `used` false
/// get the identity.
pub fn station(
    settings: &Settings,
    records: [&[f64]; 3],
    used: [bool; 3],
    n: usize,
) -> Result<[Operator; 3]> {
    if n == 0 || settings.window_samples == 0 {
        return Err(IsolaError::Covariance(
            "a covariance needs one or more samples and a moving window of one or more".into(),
        ));
    }
    let (corr, reg) = (settings.correlation_samples, settings.regularization);
    if !(corr.is_finite() && corr > 0.0 && reg.is_finite() && reg >= 0.0) {
        return Err(IsolaError::Covariance(format!(
            "a covariance needs a positive finite correlation length and a non-negative \
             finite regularization, not {corr} and {reg}"
        )));
    }
    for c in (0..3).filter(|&c| used[c]) {
        let m = records[c].len();
        if m == 0 || (settings.kind.from_residual() && m != n) {
            return Err(IsolaError::Covariance(format!(
                "a component's record has {m} samples; the covariance needs {} samples",
                if settings.kind.from_residual() {
                    format!("{n}")
                } else {
                    "one or more".to_string()
                }
            )));
        }
    }
    let shapes: Vec<Option<Shape>> = (0..3)
        .map(|c| {
            used[c].then(|| {
                let w = settings.window_samples;
                shape(settings.kind, records[c], n, w, settings.taper)
            })
        })
        .collect();
    let top = shapes
        .iter()
        .flatten()
        .fold(0.0f64, |m, s| m.max(s.max_variance()));
    if top.is_nan() || top <= 0.0 {
        return Err(IsolaError::Covariance(
            "a station's residual (or noise) is zero: its covariance cannot be estimated".into(),
        ));
    }
    let eps = settings.regularization * top;
    let mut out = [Operator::Identity, Operator::Identity, Operator::Identity];
    for (c, s) in shapes.into_iter().enumerate() {
        let Some(s) = s else { continue };
        out[c] = match s {
            Shape::Exponential(variance) => {
                if variance.is_nan() || variance <= 0.0 {
                    return Err(IsolaError::Covariance(
                        "a component's residual is constant: its variance is zero".into(),
                    ));
                }
                let rho = (-1.0 / corr).exp();
                if rho >= 1.0 {
                    return Err(IsolaError::Covariance(format!(
                        "a correlation length of {corr} samples makes neighbouring samples \
                         correlate to 1 in double precision: the covariance is singular"
                    )));
                }
                Operator::Exponential { variance, rho }
            }
            Shape::Toeplitz(cf) => {
                let c = factor(n, |i, j| cf[i - j], eps)?;
                let mut first = vec![0.0; n];
                first[0] = 1.0;
                c.forward(&mut first);
                c.backward(&mut first);
                Operator::Toeplitz(c, first)
            }
            Shape::Scaled(cf, sd) => {
                Operator::Dense(factor(n, |i, j| cf[i - j] * sd[i] * sd[j], eps)?)
            }
        };
    }
    Ok(out)
}

fn factor(n: usize, a: impl Fn(usize, usize) -> f64, eps: f64) -> Result<Cholesky> {
    Cholesky::new(n, |i, j| if i == j { a(i, j) + eps } else { a(i, j) }).ok_or_else(|| {
        IsolaError::Covariance(
            "a data covariance matrix is not positive definite; raise the regularization".into(),
        )
    })
}

/// The operators of every station (in parallel): `records[s][c]`, `used`
/// per station and component.
pub fn stations(
    settings: &Settings,
    records: &[[Vec<f64>; 3]],
    used: &[[bool; 3]],
    n: usize,
) -> Result<Vec<[Operator; 3]>> {
    let dense = !matches!(settings.kind, Kind::None | Kind::Exponential);
    let count: usize = used.iter().flatten().filter(|u| **u).count();
    let bytes = count
        .saturating_mul(row(n))
        .saturating_mul(std::mem::size_of::<f64>());
    if dense && bytes > MAX_COVARIANCE_BYTES {
        return Err(IsolaError::TooLarge(format!(
            "the covariance matrices of {count} components of {n} samples need {bytes} bytes, \
             more than {MAX_COVARIANCE_BYTES}; use fewer samples or components"
        )));
    }
    if settings.kind == Kind::None {
        return Ok(vec![
            [
                Operator::Identity,
                Operator::Identity,
                Operator::Identity
            ];
            used.len()
        ]);
    }
    records
        .par_iter()
        .zip(used.par_iter())
        .map(|(r, u)| {
            if u.iter().any(|v| *v) {
                station(settings, [&r[0], &r[1], &r[2]], *u, n)
            } else {
                Ok([Operator::Identity, Operator::Identity, Operator::Identity])
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn dense(n: usize, a: impl Fn(usize, usize) -> f64) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| (0..n).map(|j| a(i.max(j), i.min(j))).collect())
            .collect()
    }

    fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        a.iter().map(|r| dot(r, x)).collect()
    }

    /// The shifted Gram matrices of `op`, by `add_shifted_grams` and
    /// directly.
    fn both_grams(
        op: &Operator,
        g: &[Vec<f64>; 6],
        shifts: &[i64],
    ) -> (Vec<[f64; 36]>, Vec<[f64; 36]>) {
        let gs: [&[f64]; 6] = std::array::from_fn(|e| g[e].as_slice());
        let mut fast = vec![[0.0; 36]; shifts.len()];
        op.add_shifted_grams(&gs, shifts, &mut fast);
        let slow = shifts
            .iter()
            .map(|&tau| {
                let sg: [Vec<f64>; 6] = std::array::from_fn(|e| shifted(&g[e], tau));
                let gs: [&[f64]; 6] = std::array::from_fn(|e| sg[e].as_slice());
                let mut out = [0.0; 36];
                op.add_gram(&gs, &mut out);
                out
            })
            .collect();
        (fast, slow)
    }

    #[test]
    fn toeplitz_shifts_follow_by_recursion() {
        let n = 120;
        let x: Vec<f64> = (0..400)
            .map(|i| ((i * i % 37) as f64 * 0.37).sin())
            .collect();
        let s = settings(Kind::Noise);
        let ops = station(&s, [&x, &x, &x], [true, false, false], n).unwrap();
        let Operator::Toeplitz(c, first) = &ops[0] else {
            panic!("{:?}", ops[0]);
        };
        let g: [Vec<f64>; 6] = std::array::from_fn(|e| {
            (0..n)
                .map(|i| {
                    ((i as f64 - 40.0 - 5.0 * e as f64) / 9.0).sin() * (-(i as f64) / 60.0).exp()
                })
                .collect()
        });
        // delays and advances, not every sample, not sorted
        let shifts = [11, -9, 0, 3, -4, 37];
        let (fast, slow) = both_grams(&ops[0], &g, &shifts);
        for (f, s) in fast.iter().zip(&slow) {
            let top = s.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (a, b) in f.iter().zip(s) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-10 * top);
            }
        }
        // the recursion itself, and where it gives up (then the shifts
        // are computed directly)
        let gs: [&[f64]; 6] = std::array::from_fn(|e| g[e].as_slice());
        assert!(toeplitz_grams(c, first, &gs, &shifts).is_some());
        let wrong: Vec<f64> = first.iter().map(|v| v * 1.01).collect();
        let mut negative = first.clone();
        negative[0] = -negative[0];
        let mut infinite = first.clone();
        infinite[7] = f64::INFINITY;
        for x in [&wrong, &negative, &infinite] {
            assert!(toeplitz_grams(c, x, &gs, &shifts).is_none());
        }
        for t in [n as i64, -(n as i64), n as i64 + 3] {
            assert!(toeplitz_grams(c, first, &gs, &[2, t]).is_none());
        }
        let wrong = Operator::Toeplitz(c.clone(), wrong);
        let (fast, slow) = both_grams(&wrong, &g, &shifts);
        assert_eq!(fast, slow);
        let (fast, slow) = both_grams(&ops[0], &g, &[2, n as i64]);
        assert_eq!(fast, slow);
        assert!(fast[1].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn lags_are_tapered() {
        // a tenth of 40 samples: lag k weighs 1 - k / 4, for the noise
        // always, for the residual covariances unless legacy
        let x: Vec<f64> = (0..40).map(|i| ((i * 7) as f64).sin()).collect();
        let raw = autocovariance(&x, 8);
        let tapered: Vec<f64> = (0..8)
            .map(|k| raw[k] * (1.0 - k as f64 / 4.0).max(0.0))
            .collect();
        for (kind, taper, want) in [
            (Kind::Noise, true, &tapered),
            (Kind::Noise, false, &tapered),
            (Kind::Toeplitz, true, &tapered),
            (Kind::Toeplitz, false, &raw),
        ] {
            let Shape::Toeplitz(c) = shape(kind, &x, 8, 1, taper) else {
                panic!("not Toeplitz");
            };
            for (a, b) in c.iter().zip(want) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-15);
            }
        }
        // the non-stationary one: the scaled residual's autocovariance
        let scaled = |taper| match shape(Kind::Nonstationary, &x, 8, 5, taper) {
            Shape::Scaled(c, _) => c,
            _ => panic!("not scaled"),
        };
        let (on, off) = (scaled(true), scaled(false));
        for k in 0..8 {
            assert_abs_diff_eq!(
                on[k],
                off[k] * (1.0 - k as f64 / 4.0).max(0.0),
                epsilon = 1e-15
            );
        }
    }

    #[test]
    fn cholesky_solves() {
        let n = 7;
        let f = |i: usize, j: usize| 0.8f64.powi((i - j) as i32) + if i == j { 0.1 } else { 0.0 };
        let c = Cholesky::new(n, f).unwrap();
        let a = dense(n, f);
        let v: Vec<f64> = (0..n).map(|i| (i as f64).sin() + 0.3).collect();
        let x = Operator::Dense(c.clone()).solve(&v);
        for (p, q) in matvec(&a, &x).iter().zip(&v) {
            assert_abs_diff_eq!(p, q, epsilon = 1e-12);
        }
        assert!(Cholesky::new(2, |_, _| 1.0).is_none());
        assert!(Cholesky::new(1, |_, _| f64::NAN).is_none());
        // six at once, bit for bit as one at a time
        let mut six: Vec<[f64; 6]> = (0..n)
            .map(|i| std::array::from_fn(|a| ((i * (a + 1)) as f64 * 0.43).cos()))
            .collect();
        let singles: Vec<Vec<f64>> = (0..6)
            .map(|a| {
                let mut v: Vec<f64> = six.iter().map(|r| r[a]).collect();
                c.forward(&mut v);
                v
            })
            .collect();
        c.forward_six(&mut six);
        for (i, r) in six.iter().enumerate() {
            for a in 0..6 {
                assert_eq!(r[a].to_bits(), singles[a][i].to_bits());
            }
        }
    }

    #[test]
    fn exponential_inverse_is_tridiagonal() {
        let (n, var, rho) = (9, 2.5, 0.6f64);
        let a = dense(n, |i, j| var * rho.powi((i - j) as i32));
        let op = Operator::Exponential { variance: var, rho };
        let v: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
        let x = op.solve(&v);
        for (p, q) in matvec(&a, &x).iter().zip(&v) {
            assert_abs_diff_eq!(p, q, epsilon = 1e-12);
        }
        assert_abs_diff_eq!(op.quadratic(&v), dot(&v, &x), epsilon = 1e-12);
    }

    #[test]
    fn grams_agree() {
        let n = 12;
        let g: Vec<Vec<f64>> = (0..6)
            .map(|k| {
                (0..n)
                    .map(|i| ((i * (k + 2)) as f64 * 0.37).sin())
                    .collect()
            })
            .collect();
        let gs: [&[f64]; 6] = std::array::from_fn(|k| g[k].as_slice());
        let f = |i: usize, j: usize| 0.5f64.powi((i - j) as i32) * 3.0;
        let ops = [
            Operator::Identity,
            Operator::Exponential {
                variance: 3.0,
                rho: 0.5,
            },
            Operator::Dense(Cholesky::new(n, f).unwrap()),
        ];
        let mut grams = Vec::new();
        for op in &ops {
            let mut r = [0.0; 36];
            op.add_gram(&gs, &mut r);
            for k in 0..6 {
                for l in 0..6 {
                    assert_abs_diff_eq!(
                        r[k * 6 + l],
                        dot(&g[k], &op.solve(&g[l])),
                        epsilon = 1e-10
                    );
                }
            }
            grams.push(r);
        }
        // the exponential and its dense factor give one Gram
        for (x, y) in grams[1].iter().zip(&grams[2]) {
            assert_abs_diff_eq!(x, y, epsilon = 1e-9);
        }
    }

    #[test]
    fn autocovariance_and_moving_std() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let c = autocovariance(&x, 6);
        assert_abs_diff_eq!(c[0], 1.25);
        assert_abs_diff_eq!(c[1], (-1.5 * -0.5 + -0.5 * 0.5 + 0.5 * 1.5) / 4.0);
        assert_eq!(c[4], 0.0);
        // MATLAB movstd([1 2 3 4], 3) = [0.7071 1 1 0.7071]
        let s = moving_std(&x, 3);
        assert_abs_diff_eq!(s[0], 0.5f64.sqrt(), epsilon = 1e-12);
        assert_abs_diff_eq!(s[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s[3], 0.5f64.sqrt(), epsilon = 1e-12);
        // even window: k/2 before, k/2 - 1 after; movstd([1 2 3 4], 2)
        let s = moving_std(&x, 2);
        assert_eq!(s[0], 0.0);
        assert_abs_diff_eq!(s[1], 0.5f64.sqrt(), epsilon = 1e-12);
    }

    fn settings(kind: Kind) -> Settings {
        Settings {
            kind,
            correlation_samples: 3.0,
            window_samples: 5,
            regularization: 0.01,
            taper: true,
        }
    }

    #[test]
    fn station_kinds() {
        let n = 16;
        let r: Vec<f64> = (0..n)
            .map(|i| (i as f64 * 0.9).sin() * (1.0 + i as f64))
            .collect();
        let zero = vec![0.0; n];
        for kind in [
            Kind::Exponential,
            Kind::Toeplitz,
            Kind::Nonstationary,
            Kind::Noise,
        ] {
            let ops = station(&settings(kind), [&r, &r, &zero], [true, true, false], n).unwrap();
            assert_eq!(ops[2], Operator::Identity);
            assert_ne!(ops[0], Operator::Identity);
            // positive definite: a positive quadratic form
            assert!(ops[0].quadratic(&r) > 0.0);
        }
        // the Toeplitz matrix is the (tapered) autocovariance plus e on
        // the diagonal
        for taper in [false, true] {
            let s = Settings {
                taper,
                ..settings(Kind::Toeplitz)
            };
            let ops = station(&s, [&r, &r, &r], [true; 3], n).unwrap();
            let raw = autocovariance(&r, n);
            let c = if taper { bartlett(raw, n) } else { raw };
            let a = dense(n, |i, j| c[i - j] + if i == j { 0.01 * c[0] } else { 0.0 });
            let x = ops[1].solve(&r);
            for (p, q) in matvec(&a, &x).iter().zip(&r) {
                assert_abs_diff_eq!(p, q, epsilon = 1e-8 * c[0]);
            }
        }
        // the non-stationary one: the tapered autocovariance of the
        // residual over its moving deviation, scaled back, plus e
        let ops = station(&settings(Kind::Nonstationary), [&r, &r, &r], [true; 3], n).unwrap();
        let sd = moving_std(&r, 5);
        let scaled: Vec<f64> = r.iter().zip(&sd).map(|(v, s)| v / s).collect();
        let c = bartlett(autocovariance(&scaled, n), n);
        let top = sd.iter().fold(0.0f64, |m, s| m.max(c[0] * s * s));
        let a = dense(n, |i, j| {
            c[i - j] * sd[i] * sd[j] + if i == j { 0.01 * top } else { 0.0 }
        });
        let x = ops[0].solve(&r);
        for (p, q) in matvec(&a, &x).iter().zip(&r) {
            assert_abs_diff_eq!(p, q, epsilon = 1e-8 * top);
        }
        // a constant stretch is kept finite
        let mut flat = r.clone();
        for v in &mut flat[..8] {
            *v = 1.0;
        }
        let ops = station(
            &settings(Kind::Nonstationary),
            [&flat, &r, &r],
            [true; 3],
            n,
        )
        .unwrap();
        assert!(ops[0].quadratic(&r).is_finite());
    }

    #[test]
    fn station_errors() {
        let n = 8;
        let zero = vec![0.0; n];
        let r: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let s = settings(Kind::Toeplitz);
        assert!(matches!(
            station(&s, [&zero, &zero, &zero], [true; 3], n),
            Err(IsolaError::Covariance(_))
        ));
        // one constant component of an exponential station
        let ones = vec![1.0; n];
        assert!(station(&settings(Kind::Exponential), [&r, &ones, &r], [true; 3], n).is_err());
        // a singular matrix without regularization
        assert!(matches!(
            factor(2, |_, _| 1.0, 0.0),
            Err(IsolaError::Covariance(_))
        ));
        assert!(factor(2, |_, _| 1.0, 0.1).is_ok());
        // a flat nonstationary residual
        let ns = settings(Kind::Nonstationary);
        assert!(station(&ns, [&ones, &ones, &ones], [true; 3], n).is_err());
        // dimensions: no samples, no window, a residual of another length,
        // an empty noise record (noise may be longer or shorter than n)
        let short = vec![1.0, -1.0];
        let empty: Vec<f64> = Vec::new();
        assert!(station(&s, [&r, &r, &r], [true; 3], 0).is_err());
        let mut no_window = ns;
        no_window.window_samples = 0;
        assert!(station(&no_window, [&r, &r, &r], [true; 3], n).is_err());
        let e = station(&ns, [&r, &short, &r], [true; 3], n).unwrap_err();
        assert!(e.to_string().contains("8 samples"), "{e}");
        let noise = settings(Kind::Noise);
        assert!(station(&noise, [&short, &short, &short], [true; 3], n).is_ok());
        let e = station(&noise, [&r, &empty, &r], [true; 3], n).unwrap_err();
        assert!(e.to_string().contains("one or more"), "{e}");
        // an unused component may be anything
        assert!(station(&s, [&r, &empty, &r], [true, false, true], n).is_ok());
        // a correlation length or regularization out of range
        for (corr, reg) in [
            (f64::NAN, 0.01),
            (0.0, 0.01),
            (f64::INFINITY, 0.01),
            (3.0, -1.0),
        ] {
            let mut bad = settings(Kind::Exponential);
            bad.correlation_samples = corr;
            bad.regularization = reg;
            let e = station(&bad, [&r, &r, &r], [true; 3], n).unwrap_err();
            assert!(e.to_string().contains("correlation length"), "{e}");
        }
        // so long a correlation that rho rounds to 1
        let mut long = settings(Kind::Exponential);
        long.correlation_samples = 1e17;
        let e = station(&long, [&r, &r, &r], [true; 3], n).unwrap_err();
        assert!(e.to_string().contains("singular"), "{e}");
    }

    #[test]
    fn all_stations() {
        let n = 8;
        let r: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
        let recs = vec![[r.clone(), r.clone(), r.clone()]; 2];
        let used = vec![[true; 3], [false; 3]];
        let ops = stations(&settings(Kind::Toeplitz), &recs, &used, n).unwrap();
        assert!(matches!(ops[0][0], Operator::Toeplitz(..)));
        assert_eq!(ops[1][0], Operator::Identity);
        let none = stations(&settings(Kind::None), &recs, &used, n).unwrap();
        assert_eq!(none[0][0], Operator::Identity);
        let big = 40_000;
        let used = vec![[true; 3]; 3];
        let recs = vec![[vec![], vec![], vec![]]; 3];
        assert!(matches!(
            stations(&settings(Kind::Toeplitz), &recs, &used, big),
            Err(IsolaError::TooLarge(_))
        ));
        assert!(Kind::Toeplitz.from_residual() && !Kind::Noise.from_residual());
    }
}
