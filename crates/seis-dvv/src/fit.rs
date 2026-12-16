//! Weighted least squares of a line, and the per-window preprocessing
//! shared by MWCS and WCC.

/// A line fitted to `(x, y)`: `y = intercept + slope * x`, with the
/// standard errors of both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    /// The slope.
    pub slope: f64,
    /// Its standard error.
    pub slope_error: f64,
    /// The intercept (0 for a line through the origin).
    pub intercept: f64,
    /// Its standard error (0 for a line through the origin).
    pub intercept_error: f64,
}

/// The weighted least-squares line through `(x, y)` (weights `w`, all 1 when
/// `None`), with an intercept or through the origin. The standard errors
/// scale the parameter covariance by the weighted residual variance,
/// `sum(w r^2) / (n - p)` for `p` parameters (as statsmodels' WLS and
/// MSNoise). `None` with no more points than parameters or no spread in
/// `x`.
#[must_use]
pub fn line(x: &[f64], y: &[f64], w: Option<&[f64]>, intercept: bool) -> Option<Line> {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    let p = if intercept { 2 } else { 1 };
    if n <= p {
        return None;
    }
    let weight = |k: usize| w.map_or(1.0, |w| w[k]);
    let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let wk = weight(k);
        sw += wk;
        sx += wk * x[k];
        sy += wk * y[k];
    }
    let (xm, ym) = if intercept {
        (sx / sw, sy / sw)
    } else {
        (0.0, 0.0)
    };
    let (mut sxx, mut sxy) = (0.0, 0.0);
    for k in 0..n {
        let (dx, wk) = (x[k] - xm, weight(k));
        sxx += wk * dx * dx;
        sxy += wk * dx * (y[k] - ym);
    }
    if !(sxx > 0.0 && sw > 0.0) {
        return None;
    }
    let slope = sxy / sxx;
    let a = ym - slope * xm;
    let rss: f64 = (0..n)
        .map(|k| weight(k) * (y[k] - a - slope * x[k]).powi(2))
        .sum();
    let s2 = rss / (n - p) as f64;
    let slope_error = (s2 / sxx).sqrt();
    let intercept_error = if intercept {
        (s2 * (1.0 / sw + xm * xm / sxx)).sqrt()
    } else {
        0.0
    };
    Some(Line {
        slope,
        slope_error,
        intercept: a,
        intercept_error,
    })
}

/// What is left of a window that is a line, relative to its largest
/// value, below which it is rounding: the window is set to zero.
const LINE_RESIDUAL: f64 = 1e-10;

/// Removes the least-squares line from `x` (which also removes its mean).
/// A window that is a line (constant included) becomes exactly zero, not
/// rounding residuals that a normalization would blow up.
pub fn detrend(x: &mut [f64]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let scale = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let tm = (n - 1) as f64 / 2.0;
    let mean = x.iter().sum::<f64>() / n as f64;
    let (mut stt, mut sty) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let dt = i as f64 - tm;
        stt += dt * dt;
        sty += dt * (v - mean);
    }
    let slope = if stt > 0.0 { sty / stt } else { 0.0 };
    let mut residual = 0.0f64;
    for (i, v) in x.iter_mut().enumerate() {
        *v -= mean + slope * (i as f64 - tm);
        residual = residual.max(v.abs());
    }
    if residual <= LINE_RESIDUAL * scale {
        x.fill(0.0);
    }
}

/// A Hann taper of both ends of a window of `len` samples: each end's
/// `floor(len * fraction)` samples (at most half the window) are scaled by
/// the rising half of a Hann window, `sin^2(pi k / (2 m - 1))` for
/// `k = 0..m` (SeisNoise's ``taper!``, mirrored exactly at the right end).
#[derive(Debug, Clone)]
pub struct Taper(Vec<f64>);

impl Taper {
    /// The taper of a window of `len` samples tapered over `fraction` of
    /// it at each end.
    #[must_use]
    pub fn new(len: usize, fraction: f64) -> Self {
        let m = ((len as f64 * fraction).floor() as usize).min(len / 2);
        let d = (2 * m).saturating_sub(1).max(1) as f64;
        Self(
            (0..m)
                .map(|k| (std::f64::consts::PI * k as f64 / d).sin().powi(2))
                .collect(),
        )
    }

    /// Tapers `x` in place.
    pub fn apply(&self, x: &mut [f64]) {
        let n = x.len();
        for (k, &w) in self.0.iter().enumerate() {
            x[k] *= w;
            x[n - 1 - k] *= w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    #[test]
    fn exact_line() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y: Vec<f64> = x.iter().map(|v| 0.5 + 2.0 * v).collect();
        let l = line(&x, &y, None, true).unwrap();
        assert_relative_eq!(l.slope, 2.0, epsilon = 1e-12);
        assert_relative_eq!(l.intercept, 0.5, epsilon = 1e-12);
        assert!(l.slope_error < 1e-12);
        let l0 = line(&x, &y, None, false).unwrap();
        assert_eq!(l0.intercept, 0.0);
        assert_eq!(l0.intercept_error, 0.0);
        assert!(line(&x[..2], &y[..2], None, true).is_none());
        assert!(line(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], None, true).is_none());
    }

    #[test]
    fn weighted_line_matches_textbook() {
        // statsmodels WLS / GLM.jl with unit-sum-free weights, (n - p)
        // dispersion.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [1.1, 1.9, 3.2, 3.9, 5.3];
        let w = [1.0, 4.0, 2.0, 0.5, 3.0];
        let l = line(&x, &y, Some(&w), true).unwrap();
        assert_relative_eq!(l.slope, 1.093_023_255_813_953_7, epsilon = 1e-12);
        assert_relative_eq!(l.intercept, -0.193_023_255_813_953_7, epsilon = 1e-12);
        assert_relative_eq!(l.slope_error, 0.048_055_763_534_353_12, epsilon = 1e-12);
        assert_relative_eq!(l.intercept_error, 0.161_098_625_883_596_14, epsilon = 1e-12);
    }

    #[test]
    fn detrend_removes_a_line() {
        let mut x: Vec<f64> = (0..7).map(|i| 3.0 - 0.25 * f64::from(i)).collect();
        detrend(&mut x);
        assert!(x.iter().all(|v| *v == 0.0));
        // A constant whose mean rounds: exactly zero, not rounding.
        let mut flat = vec![0.1; 201];
        detrend(&mut flat);
        assert!(flat.iter().all(|v| *v == 0.0));
        let mut wave: Vec<f64> = (0..50).map(|i| (f64::from(i) * 0.7).sin() + 1e3).collect();
        detrend(&mut wave);
        assert!(wave.iter().any(|v| v.abs() > 0.1));
        let mut one = [5.0];
        detrend(&mut one);
        assert_eq!(one, [0.0]);
        detrend(&mut []);
    }

    #[test]
    fn taper_is_a_symmetric_hann() {
        // At fraction 0.5 of an even window, the symmetric Hann window.
        let n = 8;
        let mut x = vec![1.0; n];
        Taper::new(n, 0.5).apply(&mut x);
        for (k, v) in x.iter().enumerate() {
            let hann = (std::f64::consts::PI * k as f64 / (n - 1) as f64)
                .sin()
                .powi(2);
            assert_relative_eq!(*v, hann, epsilon = 1e-12);
        }
        let mut y = vec![1.0; 3];
        Taper::new(3, 0.2).apply(&mut y);
        assert_eq!(y, vec![1.0; 3]);
    }

    proptest! {
        #[test]
        fn slope_is_scale_invariant_in_weights(
            ys in proptest::collection::vec(-10.0f64..10.0, 4..20),
            scale in 1e-3f64..1e3,
        ) {
            let x: Vec<f64> = (0..ys.len()).map(|i| i as f64).collect();
            let w: Vec<f64> = (0..ys.len()).map(|i| 1.0 + (i % 3) as f64).collect();
            let ws: Vec<f64> = w.iter().map(|v| v * scale).collect();
            let a = line(&x, &ys, Some(&w), true).unwrap();
            let b = line(&x, &ys, Some(&ws), true).unwrap();
            prop_assert!((a.slope - b.slope).abs() <= 1e-9 * (1.0 + a.slope.abs()));
            prop_assert!((a.slope_error - b.slope_error).abs() <= 1e-9 * (1.0 + a.slope_error));
        }
    }
}
