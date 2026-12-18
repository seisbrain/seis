//! Data covariance matrices `Cd`, one per station and component (ISOLA
//! 2024's block-diagonal matrices; Zahradník & Sokos, 2025, Text S1), and
//! the products with `Cd^-1` the inversion needs. `Cd^-1` is never
//! formed: the exponential matrix has a tridiagonal inverse, the others
//! are factored by Cholesky.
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
//!   record of noise before the event; lags beyond it are zero.
//!
//! `e` is the regularization times the largest variance of the station's
//! three components (ISOLA's `max / 100`). The exponential matrix is
//! positive definite for any `L > 0` and, as in ISOLA 2024
//! (`prep_COMPVAR.m`), is not regularized.

use rayon::prelude::*;

use crate::error::{IsolaError, Result};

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
            Self::Dense(c) => {
                let mut x = v.to_vec();
                c.forward(&mut x);
                c.backward(&mut x);
                x
            }
        }
    }

    /// `v^T Cd^-1 v`.
    #[must_use]
    pub fn quadratic(&self, v: &[f64]) -> f64 {
        dot(v, &self.solve(v))
    }

    /// `G^T Cd^-1 G` of the six traces `g` added to `out` (row major).
    pub fn add_gram(&self, g: &[&[f64]; 6], out: &mut [f64; 36]) {
        match self {
            Self::Dense(c) => {
                let z: Vec<Vec<f64>> = g
                    .iter()
                    .map(|gk| {
                        let mut v = gk.to_vec();
                        c.forward(&mut v);
                        v
                    })
                    .collect();
                for k in 0..6 {
                    for l in k..6 {
                        let s = dot(&z[k], &z[l]);
                        out[k * 6 + l] += s;
                        if l != k {
                            out[l * 6 + k] += s;
                        }
                    }
                }
            }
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

fn shape(kind: Kind, x: &[f64], n: usize, window: usize) -> Shape {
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
            Shape::Scaled(autocovariance(&scaled, n), s)
        }
        // Toeplitz and Noise
        _ => Shape::Toeplitz(autocovariance(x, n)),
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
        .map(|c| used[c].then(|| shape(settings.kind, records[c], n, settings.window_samples)))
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
                Operator::Exponential {
                    variance,
                    rho: (-1.0 / settings.correlation_samples).exp(),
                }
            }
            Shape::Toeplitz(cf) => Operator::Dense(factor(n, |i, j| cf[i - j], eps)?),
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

    #[test]
    fn cholesky_solves() {
        let n = 7;
        let f = |i: usize, j: usize| 0.8f64.powi((i - j) as i32) + if i == j { 0.1 } else { 0.0 };
        let c = Cholesky::new(n, f).unwrap();
        let a = dense(n, f);
        let v: Vec<f64> = (0..n).map(|i| (i as f64).sin() + 0.3).collect();
        let x = Operator::Dense(c).solve(&v);
        for (p, q) in matvec(&a, &x).iter().zip(&v) {
            assert_abs_diff_eq!(p, q, epsilon = 1e-12);
        }
        assert!(Cholesky::new(2, |_, _| 1.0).is_none());
        assert!(Cholesky::new(1, |_, _| f64::NAN).is_none());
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
        // the Toeplitz matrix is the autocovariance plus e on the diagonal
        let ops = station(&settings(Kind::Toeplitz), [&r, &r, &r], [true; 3], n).unwrap();
        let c = autocovariance(&r, n);
        let a = dense(n, |i, j| c[i - j] + if i == j { 0.01 * c[0] } else { 0.0 });
        let x = ops[1].solve(&r);
        for (p, q) in matvec(&a, &x).iter().zip(&r) {
            assert_abs_diff_eq!(p, q, epsilon = 1e-8 * c[0]);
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
    }

    #[test]
    fn all_stations() {
        let n = 8;
        let r: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
        let recs = vec![[r.clone(), r.clone(), r.clone()]; 2];
        let used = vec![[true; 3], [false; 3]];
        let ops = stations(&settings(Kind::Toeplitz), &recs, &used, n).unwrap();
        assert!(matches!(ops[0][0], Operator::Dense(_)));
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
