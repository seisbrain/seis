//! The points of an element: Gauss-Lobatto-Legendre points and weights, and
//! the Lagrange polynomials through them (`gll_library.f90`,
//! `lagrange_poly.f90`; here by Newton's method from the Chebyshev points).

/// Points along each side of an element (polynomials of degree 4, as the
/// original's `NGLLX`).
pub const N: usize = 5;
/// Points of an element.
pub const NN: usize = N * N;

/// Points, weights and derivatives on the interval from -1 to 1.
#[derive(Clone, Debug)]
pub struct Gll {
    /// The points.
    pub x: [f64; N],
    /// Their weights.
    pub w: [f64; N],
    /// `d[i][k]`: the derivative of polynomial `k` at point `i`.
    pub d: [[f64; N]; N],
}

/// The Legendre polynomial of degree `n` and its derivative, inside (-1, 1).
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut before, mut p) = (1.0, x);
    for k in 2..=n {
        let k = k as f64;
        (before, p) = (p, ((2.0 * k - 1.0) * x * p - (k - 1.0) * before) / k);
    }
    (p, n as f64 * (x * p - before) / (x * x - 1.0))
}

impl Default for Gll {
    fn default() -> Self {
        let n = (N - 1) as f64;
        let mut x = [0.0; N];
        (x[0], x[N - 1]) = (-1.0, 1.0);
        for (i, xi) in x.iter_mut().enumerate().take(N - 1).skip(1) {
            let mut t = -(std::f64::consts::PI * i as f64 / n).cos();
            for _ in 0..20 {
                let (p, slope) = legendre(N - 1, t);
                let curve = (2.0 * t * slope - n * (n + 1.0) * p) / (1.0 - t * t);
                t -= slope / curve;
            }
            *xi = t;
        }
        // the middle point is 0, not a rounding error beside it
        x[N / 2] = 0.0;
        let w = x.map(|t| {
            let p = if t.abs() == 1.0 {
                1.0
            } else {
                legendre(N - 1, t).0
            };
            2.0 / (n * (n + 1.0) * p * p)
        });
        let d = x.map(|t| lagrange(&x, t).1);
        Self { x, w, d }
    }
}

/// The Lagrange polynomials through `x`, and their derivatives, at `t`.
pub fn lagrange(x: &[f64; N], t: f64) -> ([f64; N], [f64; N]) {
    let (mut value, mut slope) = ([1.0; N], [0.0; N]);
    for k in 0..N {
        for m in (0..N).filter(|&m| m != k) {
            value[k] *= (t - x[m]) / (x[k] - x[m]);
            let mut term = 1.0 / (x[k] - x[m]);
            for q in (0..N).filter(|&q| q != k && q != m) {
                term *= (t - x[q]) / (x[k] - x[q]);
            }
            slope[k] += term;
        }
    }
    (value, slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_points_and_weights_of_degree_four() {
        let g = Gll::default();
        let a = (3.0f64 / 7.0).sqrt();
        for (got, want) in g.x.iter().zip([-1.0, -a, 0.0, a, 1.0]) {
            assert!((got - want).abs() < 1e-15);
        }
        let w = [0.1, 49.0 / 90.0, 32.0 / 45.0, 49.0 / 90.0, 0.1];
        for (got, want) in g.w.iter().zip(w) {
            assert!((got - want).abs() < 1e-15);
        }
    }

    #[test]
    fn a_polynomial_of_degree_four_is_exact() {
        let g = Gll::default();
        let f = |t: f64| 1.0 - t + 2.0 * t.powi(3) - 0.5 * t.powi(4);
        let df = |t: f64| -1.0 + 6.0 * t * t - 2.0 * t.powi(3);
        for t in [-1.0, -0.3, 0.0, 0.71, 1.0] {
            let (h, dh) = lagrange(&g.x, t);
            let sum = |c: &[f64; N]| (0..N).map(|k| c[k] * f(g.x[k])).sum::<f64>();
            assert!((sum(&h) - f(t)).abs() < 1e-13);
            assert!((sum(&dh) - df(t)).abs() < 1e-13);
        }
        for (row, &t) in g.d.iter().zip(&g.x) {
            let sum: f64 = (0..N).map(|k| row[k] * f(g.x[k])).sum();
            assert!((sum - df(t)).abs() < 1e-13);
        }
    }
}
