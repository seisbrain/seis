//! ``Trace.detrend``: ObsPy's ``simple`` and ``polynomial`` and SciPy's
//! ``linear`` (with breakpoints) and ``constant``/``demean``.

use crate::error::{Result, WaveformError};
use crate::sum::{mean, sum_by};

/// A detrend method.
#[derive(Debug, Clone, PartialEq)]
pub enum Detrend {
    /// Subtract the line through the first and last samples
    /// (``obspy.signal.detrend.simple``).
    Simple,
    /// Subtract the least-squares line of each piece between breakpoints
    /// (``scipy.signal.detrend(type="linear", bp=...)``); breakpoints are
    /// sample indices, at most the trace length.
    Linear {
        /// Breakpoints (sample indices), any order, repeats allowed.
        breakpoints: Vec<i64>,
    },
    /// Subtract the mean (``scipy.signal.detrend(type="constant")``).
    Constant,
    /// Subtract the least-squares polynomial of this order in the sample
    /// index (``obspy.signal.detrend.polynomial``).
    Polynomial {
        /// Polynomial order (degree).
        order: i64,
    },
}

impl Detrend {
    /// Checks the parameters that do not depend on the data.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Polynomial { order } if *order < 0 => Err(WaveformError::invalid(
                "polynomial detrend order must be >= 0",
            )),
            Self::Linear { breakpoints } if breakpoints.iter().any(|&b| b < 0) => {
                Err(WaveformError::invalid("breakpoints must be non-negative"))
            }
            _ => Ok(()),
        }
    }

    /// Checks the parameters for a trace of `npts` samples: [`detrend`]
    /// fails exactly when this does.
    pub fn check(&self, npts: usize) -> Result<()> {
        self.validate()?;
        match self {
            Self::Linear { breakpoints }
                if npts > 0 && breakpoints.iter().any(|&b| b as u64 > npts as u64) =>
            {
                Err(WaveformError::invalid(
                    "Breakpoints must be less than length of data along given axis.",
                ))
            }
            _ => Ok(()),
        }
    }
}

/// Detrends `data` in place. `legacy_obspy` reproduces ObsPy's NaN result
/// of ``simple`` on a single sample (it divides by ``npts - 1``).
pub fn detrend(data: &mut [f64], method: &Detrend, legacy_obspy: bool) -> Result<()> {
    method.validate()?;
    if data.is_empty() {
        return Ok(());
    }
    match method {
        Detrend::Simple => simple(data, legacy_obspy),
        Detrend::Constant => {
            let m = mean(data);
            data.iter_mut().for_each(|x| *x -= m);
        }
        Detrend::Linear { breakpoints } => linear(data, breakpoints)?,
        Detrend::Polynomial { order } => {
            polynomial(data, usize::try_from(*order).unwrap_or(usize::MAX));
        }
    }
    Ok(())
}

fn simple(data: &mut [f64], legacy_obspy: bool) {
    let n = data.len();
    let (x1, x2) = (data[0], data[n - 1]);
    if n == 1 && !legacy_obspy {
        data[0] -= x1;
        return;
    }
    // ObsPy: data -= x1 + np.arange(ndat) * (x2 - x1) / float(ndat - 1)
    let (rise, run) = (x2 - x1, (n - 1) as f64);
    for (i, x) in data.iter_mut().enumerate() {
        *x -= x1 + (i as f64 * rise) / run;
    }
}

fn linear(data: &mut [f64], breakpoints: &[i64]) -> Result<()> {
    let n = data.len();
    let mut bp: Vec<usize> = Vec::with_capacity(breakpoints.len() + 2);
    bp.push(0);
    for &b in breakpoints {
        let b = usize::try_from(b)
            .map_err(|_| WaveformError::invalid("breakpoints must be non-negative"))?;
        if b > n {
            return Err(WaveformError::invalid(
                "Breakpoints must be less than length of data along given axis.",
            ));
        }
        bp.push(b);
    }
    bp.push(n);
    bp.sort_unstable();
    bp.dedup();
    for w in bp.windows(2) {
        remove_line(&mut data[w[0]..w[1]]);
    }
    Ok(())
}

/// Subtracts the least-squares line in the sample index.
fn remove_line(y: &mut [f64]) {
    let m = y.len();
    debug_assert!(m > 0, "breakpoint windows are not empty");
    let ym = mean(y);
    let tm = (m - 1) as f64 / 2.0;
    // Sum of (i - tm)^2 over the piece, exactly m (m^2 - 1) / 12.
    let mf = m as f64;
    let sxx = mf * (mf * mf - 1.0) / 12.0;
    let slope = if sxx > 0.0 {
        sum_by(m, |i| (i as f64 - tm) * (y[i] - ym)) / sxx
    } else {
        0.0
    };
    for (i, v) in y.iter_mut().enumerate() {
        *v -= ym + slope * (i as f64 - tm);
    }
}

/// Subtracts the least-squares polynomial of degree `order` in the sample
/// index, projecting onto the orthonormal discrete Chebyshev (Gram)
/// polynomials of the sample grid, which are exactly orthogonal there and
/// need no linear solve (numpy's ``polyfit`` solves the scaled
/// Vandermonde system, which is ill conditioned at high orders). Two
/// projection passes (the second on the residual) make the fit accurate to
/// rounding.
fn polynomial(y: &mut [f64], order: usize) {
    let n = y.len();
    // Degrees beyond n - 1 add nothing: n samples are interpolated exactly.
    let kmax = order.min(n - 1);
    let nf = n as f64;
    let tm = (n - 1) as f64 / 2.0;
    // sqrt(b_k) of the orthonormal three-term recurrence
    //   sqrt(b_{k+1}) q_{k+1} = t q_k - sqrt(b_k) q_{k-1},
    // b_k = k^2 (n^2 - k^2) / (4 (4 k^2 - 1)), t = i - (n - 1) / 2.
    let beta: Vec<f64> = (0..=kmax + 1)
        .map(|k| {
            let k = k as f64;
            if k == 0.0 {
                0.0
            } else {
                (k * k * (nf * nf - k * k) / (4.0 * (4.0 * k * k - 1.0))).sqrt()
            }
        })
        .collect();
    let q0 = 1.0 / nf.sqrt();
    // q_k(t_i) for every k at sample i, written into `q`.
    let basis = |i: usize, q: &mut [f64]| {
        let t = i as f64 - tm;
        q[0] = q0;
        if kmax >= 1 {
            q[1] = t * q0 / beta[1];
        }
        for k in 1..kmax {
            q[k + 1] = (t * q[k] - beta[k] * q[k - 1]) / beta[k + 1];
        }
    };
    let mut q = vec![0.0; kmax + 1];
    for _pass in 0..2 {
        let mut c = vec![0.0; kmax + 1];
        for (i, &v) in y.iter().enumerate() {
            basis(i, &mut q);
            for (c, q) in c.iter_mut().zip(&q) {
                *c += v * q;
            }
        }
        for (i, v) in y.iter_mut().enumerate() {
            basis(i, &mut q);
            let fit: f64 = c.iter().zip(&q).map(|(c, q)| c * q).sum();
            *v -= fit;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn simple_removes_end_line() {
        let mut d = vec![1.0, 5.0, 3.0, 4.0];
        detrend(&mut d, &Detrend::Simple, false).unwrap();
        assert_eq!(d, vec![0.0, 3.0, 0.0, 0.0]);
        let mut one = vec![2.0];
        detrend(&mut one, &Detrend::Simple, false).unwrap();
        assert_eq!(one, vec![0.0]);
        let mut one = vec![2.0];
        detrend(&mut one, &Detrend::Simple, true).unwrap();
        assert!(one[0].is_nan());
        let mut empty: Vec<f64> = vec![];
        detrend(&mut empty, &Detrend::Simple, false).unwrap();
    }

    #[test]
    fn linear_and_constant() {
        let mut d: Vec<f64> = (0..10).map(|i| 3.0 * i as f64 + 2.0).collect();
        detrend(
            &mut d,
            &Detrend::Linear {
                breakpoints: vec![],
            },
            false,
        )
        .unwrap();
        d.iter()
            .for_each(|x| assert_abs_diff_eq!(*x, 0.0, epsilon = 1e-12));
        // Two pieces with different lines.
        let mut d: Vec<f64> = (0..10)
            .map(|i| if i < 4 { i as f64 } else { -2.0 * i as f64 })
            .collect();
        let m = Detrend::Linear {
            breakpoints: vec![4, 4, 10],
        };
        detrend(&mut d, &m, false).unwrap();
        d.iter()
            .for_each(|x| assert_abs_diff_eq!(*x, 0.0, epsilon = 1e-12));
        let mut one = vec![5.0];
        detrend(
            &mut one,
            &Detrend::Linear {
                breakpoints: vec![],
            },
            false,
        )
        .unwrap();
        assert_eq!(one, vec![0.0]);
        let mut d = vec![1.0, 2.0, 6.0];
        detrend(&mut d, &Detrend::Constant, false).unwrap();
        assert_eq!(d, vec![-2.0, -1.0, 3.0]);
        let bad = Detrend::Linear {
            breakpoints: vec![11],
        };
        assert!(detrend(&mut [0.0; 10], &bad, false).is_err());
        let neg = Detrend::Linear {
            breakpoints: vec![-1],
        };
        assert!(detrend(&mut [0.0; 10], &neg, false).is_err());
    }

    #[test]
    fn polynomial_removes_polynomials() {
        let n = 1000;
        let mut d: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64;
                1.0 - 2e-3 * x + 3e-6 * x * x - 1e-9 * x * x * x
            })
            .collect();
        detrend(&mut d, &Detrend::Polynomial { order: 3 }, false).unwrap();
        d.iter()
            .for_each(|x| assert_abs_diff_eq!(*x, 0.0, epsilon = 1e-12));
        // Order 0 is the mean; orders >= n - 1 interpolate.
        let mut d = vec![1.0, 2.0, 6.0];
        detrend(&mut d, &Detrend::Polynomial { order: 0 }, false).unwrap();
        d.iter()
            .zip([-2.0, -1.0, 3.0])
            .for_each(|(x, e)| assert_abs_diff_eq!(*x, e, epsilon = 1e-14));
        let mut d = vec![1.0, -2.0, 6.0];
        detrend(&mut d, &Detrend::Polynomial { order: 9 }, false).unwrap();
        d.iter()
            .for_each(|x| assert_abs_diff_eq!(*x, 0.0, epsilon = 1e-14));
        assert!(detrend(&mut d, &Detrend::Polynomial { order: -1 }, false).is_err());
    }

    #[test]
    fn negative_breakpoints_are_rejected() {
        let mut d = vec![1.0, 2.0, 3.0];
        let e = detrend(
            &mut d,
            &Detrend::Linear {
                breakpoints: vec![-1],
            },
            false,
        )
        .unwrap_err();
        assert!(e.to_string().contains("non-negative"));
    }

    #[test]
    fn check_matches_detrend() {
        let m = Detrend::Linear {
            breakpoints: vec![3],
        };
        assert!(m.check(2).is_err() && m.check(3).is_ok() && m.check(0).is_ok());
        assert!(Detrend::Polynomial { order: -1 }.check(5).is_err());
        assert!(Detrend::Simple.check(1).is_ok());
    }
}
