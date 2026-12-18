//! The double-couple constraint (ISOLA's LAGRA; Zahradník & Sokos, 2018):
//! from an unconstrained deviatoric solution, a Lagrange step to the
//! nearest tensor with zero determinant, linearized about the best double
//! couple and repeated at most five times. A step is accepted when its
//! double-couple fraction exceeds 90 % and it keeps more than half the
//! synthetic power (`a^T P a - da^T P da` of `a^T P a`); otherwise the
//! unconstrained solution stands.
//!
//! ISOLA brackets and bisects the multiplier to a tolerance of 0.1
//! halved per step (Numerical Recipes' ZBRAC and RTBIS); here it is the
//! real root of the cubic determinant nearest zero, to machine precision
//! (`PORTING.md`).

use seis_source::tensor::{decompose, ned};

use crate::basis::{determinant_gradient, double_couple, tensor};
use crate::linalg::{M6, cholesky, cubic_roots, form, solve};

/// At most this many Lagrange steps.
pub const MAX_STEPS: usize = 5;

/// A constrained solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constrained {
    /// The coefficients (`a6` zero).
    pub a: [f64; 6],
    /// Whether the constraint was accepted (else `a` is the input, its
    /// `a6` zero).
    pub accepted: bool,
}

/// The adjugate of a 3 x 3 matrix.
fn adjugate(m: &nalgebra::Matrix3<f64>) -> nalgebra::Matrix3<f64> {
    let c = |r0: usize, r1: usize, c0: usize, c1: usize| {
        m[(r0, c0)] * m[(r1, c1)] - m[(r0, c1)] * m[(r1, c0)]
    };
    // adj = cofactor^T
    nalgebra::Matrix3::new(
        c(1, 2, 1, 2),
        -c(0, 2, 1, 2),
        c(0, 1, 1, 2),
        -c(1, 2, 0, 2),
        c(0, 2, 0, 2),
        -c(0, 1, 0, 2),
        c(1, 2, 0, 1),
        -c(0, 2, 0, 1),
        c(0, 1, 0, 1),
    )
}

/// The multiplier nearest zero with `det(a - lambda b) = 0`.
fn multiplier(a: &[f64; 6], b: &[f64; 6]) -> Option<f64> {
    let ma = ned(&tensor(a));
    let mb = ned(&tensor(b));
    // det(A - x B) = det A - x tr(adj(A) B) + x^2 tr(adj(B) A) - x^3 det B
    let coef = [
        ma.determinant(),
        -(adjugate(&ma) * mb).trace(),
        (adjugate(&mb) * ma).trace(),
        -mb.determinant(),
    ];
    cubic_roots(coef)
        .into_iter()
        .min_by(|x, y| x.abs().total_cmp(&y.abs()))
}

/// The double-couple solution from the unconstrained deviatoric `a_free`
/// with the Gram matrix `p` of the elementary seismograms in the metric
/// of the fit (5 x 5 used).
#[must_use]
pub fn constrain(a_free: &[f64; 6], p: &M6) -> Constrained {
    let mut free = *a_free;
    free[5] = 0.0;
    let unchanged = Constrained {
        a: free,
        accepted: false,
    };
    let Some(d) = decompose(&tensor(&free)) else {
        return unchanged;
    };
    let moment = d.scalar_moment;
    // normalized to about one, as ISOLA
    let plane = d.planes[0];
    let start = double_couple(plane.strike, plane.dip, plane.rake, 1.0);
    let andc = free.map(|v| v / moment);
    let trace = (p[0] + p[7] + p[14]) / 3.0;
    let pn: M6 = p.map(|v| v / trace);
    let Some(l) = cholesky(&pn, 5) else {
        return unchanged;
    };
    let power = form(&pn, &andc, &andc, 5);
    let mut at = start;
    for _ in 0..MAX_STEPS {
        let b = solve(&l, 5, &determinant_gradient(&at));
        let Some(lambda) = multiplier(&andc, &b) else {
            return unchanged;
        };
        let mut a2 = [0.0; 6];
        let mut da = [0.0; 6];
        for k in 0..5 {
            a2[k] = andc[k] - lambda * b[k];
            da[k] = a2[k] - andc[k];
        }
        let kept = 100.0 * (power - form(&pn, &da, &da, 5)) / power;
        if kept.is_nan() || kept < 0.0 {
            return unchanged;
        }
        let dc = decompose(&tensor(&a2)).map_or(0.0, |d| 100.0 * d.double_couple);
        if dc > 90.0 && kept > 50.0 {
            return Constrained {
                a: a2.map(|v| v * moment),
                accepted: true,
            };
        }
        at = a2;
    }
    unchanged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{coefficients, determinant};
    use approx::assert_abs_diff_eq;

    fn identity() -> M6 {
        std::array::from_fn(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
    }

    #[test]
    fn adjugate_inverts() {
        let m = nalgebra::Matrix3::new(2.0, 1.0, 0.5, 1.0, 3.0, -1.0, 0.5, -1.0, 4.0);
        let prod = m * adjugate(&m);
        let det = m.determinant();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(
                    prod[(i, j)],
                    if i == j { det } else { 0.0 },
                    epsilon = 1e-12
                );
            }
        }
    }

    #[test]
    fn a_double_couple_stays() {
        let a = double_couple(40.0, 70.0, 30.0, 3e15);
        let c = constrain(&a, &identity());
        assert!(c.accepted);
        for (x, y) in c.a.iter().zip(&a) {
            assert_abs_diff_eq!(x, y, epsilon = 1e-6 * 3e15);
        }
    }

    #[test]
    fn a_clvd_becomes_a_double_couple() {
        let mut m = seis_source::tensor::tensor_from_plane(10.0, 50.0, 80.0, 1e16);
        // add 20 % CLVD
        m[0] += 0.4e16;
        m[1] -= 0.2e16;
        m[2] -= 0.2e16;
        let a = coefficients(&m);
        let c = constrain(&a, &identity());
        assert!(c.accepted);
        assert_abs_diff_eq!(determinant(&c.a.map(|v| v / 1e16)), 0.0, epsilon = 1e-9);
        assert_eq!(c.a[5], 0.0);
        let d = decompose(&tensor(&c.a)).unwrap();
        assert!(d.double_couple > 0.999);
    }

    #[test]
    fn refusals() {
        // zero tensor
        assert!(!constrain(&[0.0; 6], &identity()).accepted);
        // singular Gram
        let a = double_couple(40.0, 70.0, 30.0, 1.0);
        assert!(!constrain(&a, &[0.0; 36]).accepted);
        let mut sing = identity();
        sing[4 * 7] = -1.0;
        sing[0] = 3.0;
        assert!(!constrain(&a, &sing).accepted);
        // a double couple keeping too little power (found by a search)
        let m = [0.18417, -0.61430, 1.93631, -0.27975, 1.33743, 0.90214];
        let mut p = identity();
        for (i, v) in [8.5829, 15.9996, 0.0051386, 4.9406, 0.17045]
            .into_iter()
            .enumerate()
        {
            p[i * 7] = v;
        }
        let a = coefficients(&m);
        let c = constrain(&a, &p);
        assert!(!c.accepted);
        let mut free = a;
        free[5] = 0.0;
        assert_eq!(c.a, free);
        // b = 0: no multiplier
        assert!(multiplier(&a, &[0.0; 6]).is_none());
    }
}
