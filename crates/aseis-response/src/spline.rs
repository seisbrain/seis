//! The interpolating cubic spline ObsPy fits to a response list
//! (``scipy.interpolate.InterpolatedUnivariateSpline(x, y, k=3)``), with
//! FITPACK's arithmetic (P. Dierckx; routines ``fpcurf`` for ``s = 0``,
//! ``fpbspl``, ``fpgivs``, ``fprota``, ``fpback`` and ``splev`` as SciPy
//! 1.18 translates them to C, BSD-3-Clause): the B-spline coefficients from
//! a Givens QR factorization of the banded collocation matrix, evaluated by
//! the de Boor-Cox recurrence. The operations follow FITPACK's order, since
//! far outside the points (a heavily extrapolated phase reaches millions of
//! degrees) any other formulation of the same polynomials differs visibly.

use crate::error::{ResponseError, Result};

/// The degree.
const K: usize = 3;
/// The order (`K + 1`), also the band width.
const K1: usize = K + 1;

/// An interpolating cubic spline through points `(x, y)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    /// The knots (`x.len() + 4`).
    t: Vec<f64>,
    /// The B-spline coefficients (`x.len()`).
    c: Vec<f64>,
}

/// ``fpbspl``: the `K + 1` non-zero B-splines at `x`, for
/// `t[l - 1] <= x < t[l]` (`l` one-based, as FITPACK's).
fn fpbspl(t: &[f64], x: f64, l: usize) -> [f64; K1] {
    let mut h = [0.0; K1];
    let mut hh = [0.0; K1];
    h[0] = 1.0;
    for j in 1..=K {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            // FITPACK guards against equal knots here; with strictly
            // increasing points the knots of one interval never coincide.
            debug_assert!(t[li - 1] != t[lj - 1], "coinciding knots");
            let f = hh[i - 1] / (t[li - 1] - t[lj - 1]);
            h[i - 1] += f * (t[li - 1] - x);
            h[i] = f * (x - t[lj - 1]);
        }
    }
    h
}

/// ``fpgivs``: the Givens rotation zeroing `piv` against `ww` (which
/// becomes the rotated pivot); returns `(cos, sin)`.
fn fpgivs(piv: f64, ww: &mut f64) -> (f64, f64) {
    let store = piv.abs();
    let dd = if store >= *ww {
        store * (1.0 + (*ww / piv) * (*ww / piv)).sqrt()
    } else {
        *ww * (1.0 + (piv / *ww) * (piv / *ww)).sqrt()
    };
    let r = (*ww / dd, piv / dd);
    *ww = dd;
    r
}

/// ``fprota``: the rotation `(cos, sin)` applied to `(a, b)`.
fn fprota(cos: f64, sin: f64, a: &mut f64, b: &mut f64) {
    let temp = cos * *a - sin * *b;
    *b = cos * *b + sin * *a;
    *a = temp;
}

/// The one-based knot interval `l` of `x` (`t[l - 1] <= x < t[l]`,
/// clamped to the first and last), as ``fpcurf`` and ``splev`` search it.
fn interval(t: &[f64], x: f64) -> usize {
    let nk1 = t.len() - K1;
    let mut l = K1;
    while !(x < t[l] || l == nk1) {
        l += 1;
    }
    l
}

impl Spline {
    /// The interpolating spline through `(x, y)`: at least four points,
    /// `x` strictly increasing, everything finite.
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self> {
        let m = x.len();
        if y.len() != m {
            return Err(ResponseError::invalid(format!(
                "{m} frequencies but {} values",
                y.len()
            )));
        }
        if m < K1 {
            return Err(ResponseError::invalid(format!(
                "a cubic spline needs at least 4 points, got {m}"
            )));
        }
        if x.iter().chain(y).any(|v| !v.is_finite()) {
            return Err(ResponseError::invalid("the points must be finite"));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(ResponseError::invalid(
                "the frequencies must be strictly increasing",
            ));
        }
        // Knots: the ends four times, the points between but the second and
        // the second to last once.
        let n = m + K1;
        let mut t = vec![0.0; n];
        t[K1..m].copy_from_slice(&x[2..m - 2]);
        t[..K1].fill(x[0]);
        t[m..].fill(x[m - 1]);
        // The collocation matrix, rotated into upper triangular band form
        // row by row.
        let nk1 = m;
        let mut a = vec![[0.0; K1]; nk1];
        let mut z = vec![0.0; nk1];
        let mut l = K1;
        for (&xi, &yi) in x.iter().zip(y) {
            let mut yi = yi;
            while !(xi < t[l] || l == nk1) {
                l += 1;
            }
            let mut h = fpbspl(&t, xi, l);
            let mut j = l - K1;
            for i in 0..K1 {
                j += 1;
                let piv = h[i];
                if piv == 0.0 {
                    continue;
                }
                let (cos, sin) = fpgivs(piv, &mut a[j - 1][0]);
                fprota(cos, sin, &mut yi, &mut z[j - 1]);
                if i == K1 - 1 {
                    break;
                }
                for (i2, i1) in (i + 1..K1).enumerate() {
                    let (hv, av) = (&mut h[i1], &mut a[j - 1][i2 + 1]);
                    fprota(cos, sin, hv, av);
                }
            }
        }
        // ``fpback``: back substitution.
        let mut c = vec![0.0; nk1];
        c[nk1 - 1] = z[nk1 - 1] / a[nk1 - 1][0];
        let mut i = nk1 - 1;
        for j in 2..=nk1 {
            let mut store = z[i - 1];
            let i1 = if j <= K { j - 1 } else { K };
            for (col, &ac) in a[i - 1].iter().enumerate().take(i1 + 1).skip(1) {
                store -= c[i - 1 + col] * ac;
            }
            c[i - 1] = store / a[i - 1][0];
            i -= 1;
        }
        if c.iter().any(|v| !v.is_finite()) {
            return Err(ResponseError::invalid("the spline system is singular"));
        }
        Ok(Self {
            x: x.to_vec(),
            y: y.to_vec(),
            t,
            c,
        })
    }

    /// The spline at `x` (``splev`` with ``ext=0``: the end pieces extended
    /// outside the points).
    #[must_use]
    pub fn at(&self, x: f64) -> f64 {
        let l = interval(&self.t, x);
        let h = fpbspl(&self.t, x, l);
        let mut sp = 0.0;
        for (j, hj) in h.iter().enumerate() {
            sp += self.c[l - K1 + j] * hj;
        }
        sp
    }

    /// The points.
    #[must_use]
    pub fn points(&self) -> (&[f64], &[f64]) {
        (&self.x, &self.y)
    }

    /// The range of the points.
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        (self.x[0], self.x[self.x.len() - 1])
    }
}

/// ``np.unwrap(phase, period=360)``: the phase in degrees with jumps of
/// more than 180 degrees between neighbours removed by whole turns.
#[must_use]
pub fn unwrap_degrees(phase: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(phase.len());
    let mut correction = 0.0;
    for (i, &p) in phase.iter().enumerate() {
        if i > 0 {
            let dd = p - phase[i - 1];
            let mut ddmod = (dd + 180.0).rem_euclid(360.0) - 180.0;
            if ddmod == -180.0 && dd > 0.0 {
                ddmod = 180.0;
            }
            if dd.abs() >= 180.0 {
                correction += ddmod - dd;
            }
        }
        out.push(p + correction);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_cubics_exactly() {
        // A cubic is its own interpolating spline, inside and outside.
        let f = |t: f64| 1.0 - 2.0 * t + 0.5 * t * t - 0.25 * t * t * t;
        let x = [0.0, 0.3, 1.0, 1.7, 2.0, 4.0];
        let y: Vec<f64> = x.iter().map(|&t| f(t)).collect();
        let s = Spline::new(&x, &y).unwrap();
        for t in [-1.0, 0.0, 0.2, 0.3, 1.5, 2.0, 3.3, 4.0, 5.0] {
            assert!((s.at(t) - f(t)).abs() < 1e-11, "{t}");
        }
        assert_eq!(s.range(), (0.0, 4.0));
        // Four points: one cubic.
        let s = Spline::new(&x[..4], &y[..4]).unwrap();
        assert!((s.at(10.0) - f(10.0)).abs() < 1e-9);
    }

    #[test]
    fn interpolates_and_matches_scipy() {
        // scipy.interpolate.InterpolatedUnivariateSpline(x, y, k=3)(t).
        let x = [0.1, 1.0, 5.0, 10.0, 20.0, 40.0];
        let y = [1.0, 2.0, 3.0, 2.0, 1.0, 0.5];
        let s = Spline::new(&x, &y).unwrap();
        for (xi, yi) in x.iter().zip(y) {
            assert!((s.at(*xi) - yi).abs() < 1e-14);
        }
        let want = [
            (0.0, 0.863_022_543_387_580_4),
            (2.5, 2.884_745_917_030_858),
            (30.0, 1.024_060_022_393_589_2),
            (50.0, -2.144_360_134_361_536),
        ];
        for (t, w) in want {
            assert!((s.at(t) - w).abs() < 1e-12, "{t}: {} vs {w}", s.at(t));
        }
    }

    #[test]
    fn rejects_bad_points() {
        assert!(Spline::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]).is_err());
        assert!(Spline::new(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 2.0]).is_err());
        assert!(Spline::new(&[0.0, 1.0, 1.0, 3.0], &[0.0; 4]).is_err());
        assert!(Spline::new(&[0.0, 1.0, 2.0, 3.0], &[0.0, f64::NAN, 0.0, 0.0]).is_err());
        // Finite points whose coefficients overflow.
        let e = Spline::new(
            &[0.0, 1e-300, 2e-300, 3e-300],
            &[1e308, -1e308, 1e308, -1e308],
        );
        assert!(e.is_err());
    }

    #[test]
    fn unwrap_like_numpy() {
        // np.unwrap([170, -170, -10, 170, 10, 190], period=360)
        let u = unwrap_degrees(&[170.0, -170.0, -10.0, 170.0, 10.0, 190.0]);
        assert_eq!(u, vec![170.0, 190.0, 350.0, 530.0, 370.0, 550.0]);
        // A jump of exactly 180 degrees up is kept as +180.
        assert_eq!(unwrap_degrees(&[0.0, 180.0]), vec![0.0, 180.0]);
        assert_eq!(unwrap_degrees(&[0.0, 540.0]), vec![0.0, 180.0]);
        assert!(unwrap_degrees(&[]).is_empty());
    }
}
