//! The stress tensor of a set of fault planes, by linear least squares
//! (Michael, 1984): each slip vector is the shear traction of the stress on
//! its plane, taken as of equal size on all planes.
//!
//! The unknowns are the parts of the tensor along five orthogonal tensors of
//! size 1 without a trace ([`UNIT_TENSORS`]), as the trace moves no fault.
//! So the condition number of the equations, and the stress where they do
//! not determine it, do not depend on the coordinates.

use nalgebra::{SMatrix, SVector, SymmetricEigen};
use seis_core::geom::{Vec3, dot};
use seis_core::tensor::{Axis, decompose, ned};

/// What one plane adds to the normal equations: the upper triangle of the
/// 5 by 5 matrix by rows, then the right-hand side.
pub type Products = [f64; 20];

/// A stress as the parts along the [`UNIT_TENSORS`], tension positive.
pub type Elements = [f64; 5];

/// What is below this fraction of the size it can have is zero: rounding
/// leaves about 1e-16 of it.
const ROUNDING: f64 = 1e-10;

/// The unknown tensors, in QuakeML's order.
const UNIT_TENSORS: [[f64; 6]; 5] = {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let sixth = 0.408_248_290_463_863; // 1 / sqrt(6)
    [
        [0.0, half, -half, 0.0, 0.0, 0.0],
        [-2.0 * sixth, sixth, sixth, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -half],
        [0.0, 0.0, 0.0, half, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -half, 0.0],
    ]
};

/// The traction of `tensor` on the plane of `normal`.
fn traction(tensor: &[f64; 6], normal: &Vec3) -> Vec3 {
    ned(tensor).map(|row| dot(&row, normal))
}

/// The [`Products`] of the plane with unit `normal` and unit `slip`.
#[must_use]
pub fn products(normal: &Vec3, slip: &Vec3) -> Products {
    let t = UNIT_TENSORS.map(|tensor| traction(&tensor, normal));
    let across = t.map(|v| dot(&v, normal));
    let mut out = [0.0; 20];
    let mut at = 0;
    for i in 0..5 {
        for j in i..5 {
            out[at] = dot(&t[i], &t[j]) - across[i] * across[j];
            at += 1;
        }
        out[15 + i] = dot(&t[i], slip); // (the slip lies in the plane)
    }
    out
}

/// Add `other` to `sum`.
pub(crate) fn add(sum: &mut Products, other: &Products) {
    for (a, b) in sum.iter_mut().zip(other) {
        *a += b;
    }
}

/// A stress tensor, scaled to `S1 - S3 = 1` and without its trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stress {
    /// Tension positive, in QuakeML's order.
    pub tensor: [f64; 6],
    /// The axes of S1 (most compressive), S2 and S3 (least compressive); an
    /// axis' `length` is the element of the tensor along it.
    pub axes: [Axis; 3],
    /// `(S2 - S3) / (S1 - S3)`, from 0 (`S2 = S3`) to 1 (`S2 = S1`).
    pub phi: f64,
}

impl Stress {
    /// The stress of a `tensor` of any size; `None` if it is isotropic or
    /// not finite.
    #[must_use]
    pub fn new(tensor: &[f64; 6]) -> Option<Self> {
        let [t, p, n] = decompose(tensor)?.axes;
        let range = t.length - p.length;
        if range <= 0.0 {
            return None;
        }
        let mean = (t.length + p.length + n.length) / 3.0;
        let [rr, tt, pp, shear @ ..] = *tensor;
        let [rr, tt, pp] = [rr, tt, pp].map(|v| (v - mean) / range);
        let [rt, rp, tp] = shear.map(|v| v / range);
        Some(Self {
            tensor: [rr, tt, pp, rt, rp, tp],
            axes: [p, n, t].map(|a| Axis {
                length: (a.length - mean) / range,
                ..a
            }),
            phi: ((t.length - n.length) / range).clamp(0.0, 1.0),
        })
    }

    /// The stress of the [`Elements`] `x`; `None` if it is isotropic or not
    /// finite.
    #[must_use]
    pub fn of(x: &Elements) -> Option<Self> {
        let mut tensor = [0.0; 6];
        for (unit, size) in UNIT_TENSORS.iter().zip(x) {
            for (sum, element) in tensor.iter_mut().zip(unit) {
                *sum += size * element;
            }
        }
        Self::new(&tensor)
    }

    /// The azimuth (degrees, in [0, 180)) of the largest horizontal
    /// compression, SHmax: the horizontal direction with the most pressure
    /// on the vertical plane across it (Lund & Townend, 2007, equation 11,
    /// here in the elements of the tensor). 0 where the pressure is the same
    /// in every horizontal direction, but for rounding.
    #[must_use]
    pub fn shmax_azimuth(&self) -> f64 {
        let t = ned(&self.tensor);
        let (y, x) = (-2.0 * t[0][1], t[1][1] - t[0][0]);
        if y.hypot(x) <= ROUNDING {
            return 0.0; // (the size of the tensor is 1)
        }
        half_circle(0.5 * f64::atan2(y, x).to_degrees())
    }

    /// The traction on the plane of unit `normal`: its component along the
    /// normal (tension positive) and the shear traction.
    #[must_use]
    pub fn traction(&self, normal: &Vec3) -> (f64, Vec3) {
        let t = traction(&self.tensor, normal);
        let along = dot(&t, normal);
        (along, [0, 1, 2].map(|i| t[i] - along * normal[i]))
    }
}

/// The direction `azimuth` (degrees) without its sense, in [0, 180).
pub(crate) fn half_circle(azimuth: f64) -> f64 {
    let a = azimuth.rem_euclid(180.0);
    if a >= 180.0 { 0.0 } else { a }
}

/// The normal equations of the planes whose [`Products`] add up to `sum`.
pub(crate) fn equations(sum: &Products) -> (SMatrix<f64, 5, 5>, SVector<f64, 5>) {
    let mut a = SMatrix::zeros();
    let mut at = 0;
    for i in 0..5 {
        for j in i..5 {
            a[(i, j)] = sum[at];
            a[(j, i)] = sum[at];
            at += 1;
        }
    }
    (a, SVector::from_column_slice(&sum[15..]))
}

/// The least-squares stress of the planes whose [`Products`] add up to
/// `sum`, and the condition number of the equations (one for each part of
/// each slip vector), the square root of that of the normal equations. It is
/// infinite where the planes do not determine the stress, which is then the
/// smallest tensor that fits as well as any. The stress is `None` where the
/// slips cancel out, so that the solution is only rounding error.
#[must_use]
pub fn elements(sum: &Products) -> (Option<Elements>, f64) {
    let (a, b) = equations(sum);
    let eig = SymmetricEigen::new(a);
    let largest = eig.eigenvalues.max();
    let mut x = SVector::<f64, 5>::zeros();
    let mut condition = 1.0f64;
    for (value, vector) in eig.eigenvalues.iter().zip(eig.eigenvectors.column_iter()) {
        if *value > ROUNDING * largest {
            x += vector * (vector.dot(&b) / value);
            condition = condition.max((largest / value).sqrt());
        } else {
            condition = f64::INFINITY;
        }
    }
    // each plane adds 1 to the trace of `a`, and up to 0.7 to the size of `b`
    if b.norm() <= ROUNDING * a.trace() {
        return (None, condition);
    }
    (Some(x.into()), condition)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;
    use seis_core::geom::{norm, ray_vector, sdr_to_vectors, unit};

    fn solve(sum: &Products) -> (Option<Stress>, f64) {
        let (x, condition) = elements(sum);
        (x.and_then(|x| Stress::of(&x)), condition)
    }

    /// The least squares written out: rows `t - n (n . t)` for each plane.
    #[test]
    fn products_are_those_of_the_shear_traction_kernel() {
        let (n, s) = sdr_to_vectors(33.0, 48.0, -71.0);
        let kernel = UNIT_TENSORS.map(|tensor| {
            let t = traction(&tensor, &n);
            let along = dot(&t, &n);
            [0, 1, 2].map(|i| t[i] - along * n[i])
        });
        let p = products(&n, &s);
        let mut at = 0;
        for i in 0..5 {
            for j in i..5 {
                assert_abs_diff_eq!(p[at], dot(&kernel[i], &kernel[j]), epsilon = 1e-15);
                at += 1;
            }
            assert_abs_diff_eq!(p[15 + i], dot(&kernel[i], &s), epsilon = 1e-15);
        }
    }

    #[test]
    fn unit_tensors_are_orthogonal() {
        for (i, a) in UNIT_TENSORS.iter().enumerate() {
            assert_abs_diff_eq!(a[0] + a[1] + a[2], 0.0, epsilon = 1e-15);
            for (j, b) in UNIT_TENSORS.iter().enumerate() {
                // (the elements off the diagonal count twice)
                let twice = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
                let product: f64 = (0..6).map(|k| twice[k] * a[k] * b[k]).sum();
                assert_abs_diff_eq!(product, f64::from(i == j), epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn the_condition_number_does_not_depend_on_the_coordinates() {
        let condition = |turn: f64| {
            let mut sum = [0.0; 20];
            for (strike, dip, rake) in [
                (10.0, 40.0, 20.0),
                (80.0, 70.0, -60.0),
                (200.0, 55.0, 130.0),
                (300.0, 30.0, 5.0),
            ] {
                let (n, s) = sdr_to_vectors(strike + turn, dip, rake);
                for (a, b) in sum.iter_mut().zip(products(&n, &s)) {
                    *a += b;
                }
            }
            solve(&sum).1
        };
        assert!(condition(0.0) > 1.0);
        for turn in [17.0, 45.0, 133.0] {
            assert_abs_diff_eq!(condition(turn) / condition(0.0), 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn axes_phi_and_scale() {
        // S1 vertical, S3 north, S2 a quarter of the way from S3 to S1; the
        // tensor given is ten times that, plus a pressure
        let t = [-10.0 - 7.0, 0.0 - 7.0, -2.5 - 7.0, 0.0, 0.0, 0.0];
        let s = Stress::new(&t).unwrap();
        assert_abs_diff_eq!(s.phi, 0.25, epsilon = 1e-12);
        assert_abs_diff_eq!(s.axes[0].plunge, 90.0, epsilon = 1e-6);
        assert_abs_diff_eq!(s.axes[1].azimuth.rem_euclid(180.0), 90.0, epsilon = 1e-6);
        assert_abs_diff_eq!(s.axes[2].plunge, 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(s.axes[2].length - s.axes[0].length, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(
            s.tensor[0] + s.tensor[1] + s.tensor[2],
            0.0,
            epsilon = 1e-12
        );
        assert!(Stress::new(&[3.0, 3.0, 3.0, 0.0, 0.0, 0.0]).is_none());
        assert!(Stress::new(&[0.0; 6]).is_none());
    }

    #[test]
    fn shmax_of_the_simple_cases() {
        // strike-slip: S1 horizontal at N120E, S2 vertical
        let sheared = |phi: f64| {
            let (s1, s3) = (ray_vector(90.0, 120.0), ray_vector(90.0, 30.0));
            let m = |i: usize, j: usize| s3[i] * s3[j] - s1[i] * s1[j];
            Stress::new(&[1.0 - 2.0 * phi, m(0, 0), m(1, 1), 0.0, 0.0, -m(0, 1)]).unwrap()
        };
        assert_abs_diff_eq!(sheared(0.4).shmax_azimuth(), 120.0, epsilon = 1e-9);
        // normal faulting: S1 vertical, so SHmax is S2, here east
        let normal = Stress::new(&[-1.0, 0.0, -0.3, 0.0, 0.0, 0.0]).unwrap();
        assert_abs_diff_eq!(normal.shmax_azimuth(), 90.0, epsilon = 1e-9);
        // S2 = S3 below a vertical S1: no direction, and no NaN
        let round = Stress::new(&[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(round.shmax_azimuth(), 0.0);
        assert_eq!(half_circle(-1e-20), 0.0);
    }

    /// Normal faults that strike all around: S1 is vertical and S2 equals
    /// S3, but for rounding.
    #[test]
    fn shmax_without_a_direction_is_zero() {
        for n in [4, 6] {
            let mut sum = [0.0; 20];
            for k in 0..n {
                let (normal, slip) = sdr_to_vectors(f64::from(360 * k / n), 45.0, -90.0);
                for (a, b) in sum.iter_mut().zip(products(&normal, &slip)) {
                    *a += b;
                }
            }
            let stress = solve(&sum).0.unwrap();
            assert_abs_diff_eq!(stress.axes[0].plunge, 90.0, epsilon = 1e-6);
            assert_eq!(stress.shmax_azimuth(), 0.0, "{n} faults");
        }
    }

    #[test]
    fn one_plane_does_not_determine_a_stress() {
        let (n, s) = sdr_to_vectors(33.0, 48.0, -71.0);
        let (stress, condition) = solve(&products(&n, &s));
        assert_eq!(condition, f64::INFINITY);
        // but the one returned shears the plane along its slip
        let (_, shear) = stress.unwrap().traction(&n);
        assert_abs_diff_eq!(dot(&unit(&shear), &s), 1.0, epsilon = 1e-12);
        assert_eq!(solve(&[0.0; 20]), (None, f64::INFINITY));
    }

    proptest! {
        /// Slips along the shear traction, given the sizes of the tractions,
        /// are inverted to the tensor.
        #[test]
        fn recovers_the_tensor(
            t in proptest::array::uniform6(-1.0..1.0f64),
            rays in proptest::collection::vec((0.0..180.0f64, 0.0..360.0f64), 6..12),
        ) {
            let Some(truth) = Stress::new(&t) else { return Ok(()) };
            let mut sum = [0.0; 20];
            for (takeoff, azimuth) in rays {
                let n = ray_vector(takeoff, azimuth);
                let (_, shear) = truth.traction(&n);
                for (a, b) in sum.iter_mut().zip(products(&n, &shear)) {
                    *a += b;
                }
            }
            let (got, condition) = solve(&sum);
            prop_assume!(condition < 1e3);
            let got = got.unwrap();
            for (a, b) in got.tensor.iter().zip(&truth.tensor) {
                prop_assert!((a - b).abs() < 1e-8, "{got:?} {truth:?}");
            }
        }

        /// The formula of Lund & Townend's paper, from the axes and `phi`
        /// (their `1 - R`).
        #[test]
        fn shmax_is_lund_and_townends(t in proptest::array::uniform6(-1.0..1.0f64)) {
            let Some(s) = Stress::new(&t) else { return Ok(()) };
            let [s1, s2, _] = s.axes.map(|a| ray_vector(90.0 + a.plunge, a.azimuth));
            let y = 2.0 * (s1[0] * s1[1] + s.phi * s2[0] * s2[1]);
            let x = s1[0].powi(2) - s1[1].powi(2) + s.phi * (s2[0].powi(2) - s2[1].powi(2));
            prop_assume!(x.hypot(y) > 1e-3);
            let apart = (s.shmax_azimuth() - 0.5 * y.atan2(x).to_degrees()).rem_euclid(180.0);
            prop_assert!(apart.min(180.0 - apart) < 1e-6);
            // more pressure than a degree to either side
            let pressure = |a: f64| -s.traction(&ray_vector(90.0, a)).0;
            let best = s.shmax_azimuth();
            prop_assert!(pressure(best) >= pressure(best + 1.0));
            prop_assert!(pressure(best) >= pressure(best - 1.0));
        }

        #[test]
        fn traction_is_split_along_and_in_the_plane(
            t in proptest::array::uniform6(-1.0..1.0f64),
            takeoff in 0.0..180.0f64, azimuth in 0.0..360.0f64,
        ) {
            let Some(s) = Stress::new(&t) else { return Ok(()) };
            let n = unit(&ray_vector(takeoff, azimuth));
            let (along, shear) = s.traction(&n);
            prop_assert!(dot(&shear, &n).abs() < 1e-12);
            // Mohr's circle: at most half the stress difference
            prop_assert!(norm(&shear) <= 0.5 + 1e-9);
            prop_assert!(along >= s.axes[0].length - 1e-9 && along <= s.axes[2].length + 1e-9);
            prop_assert!((0.0..=1.0).contains(&s.phi));
        }
    }
}
