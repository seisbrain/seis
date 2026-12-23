//! Vector geometry and double-couple fault parameterizations.
//!
//! Coordinates are (x, y, z) = (north, east, down), as in Aki & Richards.

use crate::geo::wrap360;

/// A 3-vector.
pub type Vec3 = [f64; 3];

/// Dot product.
#[inline]
pub fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product ``a x b``.
#[inline]
pub fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Euclidean norm.
#[inline]
pub fn norm(a: &Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// ``a`` scaled to unit length (returned unchanged if zero).
#[inline]
pub fn unit(a: &Vec3) -> Vec3 {
    let n = norm(a);
    if n == 0.0 {
        *a
    } else {
        [a[0] / n, a[1] / n, a[2] / n]
    }
}

/// ``acos`` clamped to the domain [-1, 1], so rounding never gives NaN.
#[inline]
pub fn acos_clamped(x: f64) -> f64 {
    x.clamp(-1.0, 1.0).acos()
}

/// Unit ray vector for a takeoff angle (degrees from up, HASH convention:
/// below 90 is upgoing) and azimuth (degrees east of north).
#[inline]
pub fn ray_vector(takeoff_deg: f64, azimuth_deg: f64) -> Vec3 {
    let (st, ct) = takeoff_deg.to_radians().sin_cos();
    let (sa, ca) = azimuth_deg.to_radians().sin_cos();
    [st * ca, st * sa, -ct]
}

/// Fault normal and slip vectors of strike, dip and rake (degrees).
pub fn sdr_to_vectors(strike: f64, dip: f64, rake: f64) -> (Vec3, Vec3) {
    let (sp, cp) = strike.to_radians().sin_cos();
    let (sd, cd) = dip.to_radians().sin_cos();
    let (sl, cl) = rake.to_radians().sin_cos();
    let normal = [-sd * sp, sd * cp, -cd];
    let slip = [cl * cp + cd * sl * sp, cl * sp - cd * sl * cp, -sl * sd];
    (normal, slip)
}

/// Strike, dip and rake (degrees) of a fault normal and slip vector.
///
/// Strike is in [0, 360), dip in [0, 90] and rake in (-180, 180]. For a
/// horizontal plane the strike is set from the slip direction. A
/// downward normal describes the same double couple as the upward normal
/// with the slip reversed, and is converted that way (HASH's FPCOOR keeps
/// the slip of a horizontal plane as it is and so reverses the mechanism).
pub fn vectors_to_sdr(normal: &Vec3, slip: &Vec3) -> (f64, f64, f64) {
    use std::f64::consts::PI;
    let (mut phi, mut del, mut lam);
    if 1.0 - normal[2].abs() <= 1e-7 {
        del = 0.0;
        let slip = if normal[2] > 0.0 {
            slip.map(|x| -x)
        } else {
            *slip
        };
        phi = (-slip[0]).atan2(slip[1]);
        let clam = phi.cos() * slip[0] + phi.sin() * slip[1];
        let slam = phi.sin() * slip[0] - phi.cos() * slip[1];
        lam = slam.atan2(clam);
    } else {
        phi = (-normal[0]).atan2(normal[1]);
        let a = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
        del = a.atan2(-normal[2]);
        let clam = phi.cos() * slip[0] + phi.sin() * slip[1];
        let slam = -slip[2] / del.sin();
        lam = slam.atan2(clam);
        if del > 0.5 * PI {
            del = PI - del;
            phi += PI;
            lam = -lam;
        }
    }
    let mut strike = phi.to_degrees();
    while strike < 0.0 {
        strike += 360.0;
    }
    while strike >= 360.0 {
        strike -= 360.0;
    }
    let dip = del.to_degrees();
    let mut rake = lam.to_degrees();
    if rake <= -180.0 {
        rake += 360.0;
    }
    // atan2 is within [-pi, pi] and to_degrees(pi) is 180 exactly.
    debug_assert!(rake.is_nan() || (-180.0 < rake && rake <= 180.0));
    (strike, dip, rake)
}

/// Strike, dip and rake of the auxiliary plane of a double couple.
pub fn auxiliary_plane(strike: f64, dip: f64, rake: f64) -> (f64, f64, f64) {
    let (n, s) = sdr_to_vectors(strike, dip, rake);
    vectors_to_sdr(&s, &n)
}

/// Angle (degrees, in [0, 180]) of the rotation between two frames,
/// ``atan2(|c1 + c2 + c3|, trace - 1)``, from the trace ``sum e_i . f_i``
/// and the cross products ``c_i = e_i x f_i`` of the frame vectors.
///
/// For a rotation ``Q`` by ``w`` about unit axis ``r`` taking frame vectors
/// ``e_i`` to ``f_i``: ``sum e_i . f_i = 1 + 2 cos w`` and
/// ``sum e_i x f_i = 2 sin w r``, so ``w = atan2(|sum e x f|, sum e . f - 1)``.
#[inline]
fn frame_angle(trace: f64, c1: &Vec3, c2: &Vec3, c3: &Vec3) -> f64 {
    let axial = [
        c1[0] + c2[0] + c3[0],
        c1[1] + c2[1] + c3[1],
        c1[2] + c2[2] + c3[2],
    ];
    norm(&axial).atan2(trace - 1.0).to_degrees()
}

/// Minimum rotation angle (degrees) between double couple 1 (normal
/// ``n1``, slip ``s1``) and double couple 2, and which of the four
/// equivalent forms of 2 gives it: 0 ``(n2, s2)``, 1 ``(-n2, -s2)``, 2
/// ``(s2, n2)``, 3 ``(-s2, -n2)`` (HASH's MECH_ROT order; the first of
/// equal angles). The angle is the Kagan (1991) angle. ``(INFINITY, 0)``
/// when no form gives a number (non-finite vectors).
pub fn min_rotation(n1: &Vec3, s1: &Vec3, n2: &Vec3, s2: &Vec3) -> (f64, usize) {
    // The four forms share their dot and cross products up to exact sign
    // changes (rounding is symmetric, and cross(s2, n2) = -cross(n2, s2)
    // exactly), so these are computed once. The sums keep the per-form
    // order, so each angle is bit-identical to evaluating its form
    // separately.
    let b1 = cross(n1, s1);
    let bb = cross(n2, s2);
    let (d1, d2, d3) = (dot(n1, n2), dot(s1, s2), dot(&b1, &bb));
    let (e1, e2) = (dot(n1, s2), dot(s1, n2));
    let (c1, c2, c3) = (cross(n1, n2), cross(s1, s2), cross(&b1, &bb));
    let (f1, f2) = (cross(n1, s2), cross(s1, n2));
    let neg = |v: Vec3| v.map(|x| -x);
    let rots = [
        frame_angle(d1 + d2 + d3, &c1, &c2, &c3),
        frame_angle(-d1 + -d2 + d3, &neg(c1), &neg(c2), &c3),
        frame_angle(e1 + e2 + -d3, &f1, &f2, &neg(c3)),
        frame_angle(-e1 + -e2 + -d3, &neg(f1), &neg(f2), &neg(c3)),
    ];
    let mut best = (f64::INFINITY, 0);
    for (form, &rot) in rots.iter().enumerate() {
        if rot < best.0 {
            best = (rot, form);
        }
    }
    best
}

/// Kagan angle (degrees, in [0, 120]): the smallest rotation that takes
/// double couple 1 to double couple 2, each given as strike, dip and rake
/// (degrees) of either nodal plane. NaN where an angle is not finite.
pub fn kagan_angle(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    if ![a.0, a.1, a.2, b.0, b.1, b.2].iter().all(|x| x.is_finite()) {
        return f64::NAN;
    }
    let (n1, s1) = sdr_to_vectors(a.0, a.1, a.2);
    let (n2, s2) = sdr_to_vectors(b.0, b.1, b.2);
    min_rotation(&n1, &s1, &n2, &s2).0
}

/// Azimuth (degrees clockwise from north, in [0, 360)) and plunge
/// (degrees down from horizontal, in [0, 90]) of an axis (north, east,
/// down), pointing down; a horizontal axis keeps the azimuth its vector
/// points to, and a vertical one, but for rounding errors, has azimuth 0.
pub fn trend_plunge(v: &Vec3) -> (f64, f64) {
    let horizontal = (v[0] * v[0] + v[1] * v[1]).sqrt();
    let plunge = v[2].atan2(horizontal).to_degrees();
    if horizontal <= 1e-12 * v[2].abs() {
        return (0.0, plunge.abs());
    }
    let turn = if plunge < 0.0 { 180.0 } else { 0.0 };
    let azimuth = wrap360(v[1].atan2(v[0]).to_degrees() + turn);
    // (A tiny negative angle rounds up to 360.)
    (azimuth % 360.0, plunge.abs())
}

/// The T, P and N (null, B) axes of a double couple given as strike, dip
/// and rake (degrees) of either nodal plane: ``(azimuth, plunge)`` each
/// (degrees; see `trend_plunge`). T is ``(n + s) / sqrt 2``, P
/// ``(n - s) / sqrt 2`` and N ``n x s`` for the fault normal ``n`` and slip
/// ``s`` (Aki & Richards, 2002, sec. 4.4). NaN where an angle is not
/// finite.
pub fn principal_axes(strike: f64, dip: f64, rake: f64) -> [(f64, f64); 3] {
    if !(strike.is_finite() && dip.is_finite() && rake.is_finite()) {
        return [(f64::NAN, f64::NAN); 3];
    }
    let (n, s) = sdr_to_vectors(strike, dip, rake);
    let t = [n[0] + s[0], n[1] + s[1], n[2] + s[2]];
    let p = [n[0] - s[0], n[1] - s[1], n[2] - s[2]];
    [
        trend_plunge(&t),
        trend_plunge(&p),
        trend_plunge(&cross(&n, &s)),
    ]
}

/// Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi
/// rotations. Returns eigenvalues, in no particular order, and unit
/// eigenvectors as columns (`vectors[row][col]`).
pub fn symmetric_eigen3(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..100 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= f64::EPSILON * 1e-3 * diag || off == 0.0 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            let mut b = a;
            for k in 0..3 {
                b[k][p] = c * a[k][p] - s * a[k][q];
                b[k][q] = s * a[k][p] + c * a[k][q];
            }
            let mut d = b;
            for k in 0..3 {
                d[p][k] = c * b[p][k] - s * b[q][k];
                d[q][k] = s * b[p][k] + c * b[q][k];
            }
            a = d;
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The mean of axes given by unit vectors, where a vector and its opposite
/// are the same axis: the main axis of their orientation tensor.
pub fn mean_axis(axes: impl Iterator<Item = Vec3>) -> Vec3 {
    let mut tensor = [[0.0; 3]; 3];
    for x in axes {
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b] += x[a] * x[b];
            }
        }
    }
    let (values, vectors) = symmetric_eigen3(tensor);
    let main = (1..3).fold(0, |best, k| if values[k] > values[best] { k } else { best });
    vectors.map(|row| row[main])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::tensor_from_plane;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    #[test]
    fn known_mechanisms() {
        let (n, s) = sdr_to_vectors(0.0, 90.0, 0.0);
        assert_abs_diff_eq!(n[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s[0], 1.0, epsilon = 1e-12);
        let (st, d, r) = auxiliary_plane(30.0, 60.0, 90.0);
        assert_abs_diff_eq!(st, 210.0, epsilon = 1e-9);
        assert_abs_diff_eq!(d, 30.0, epsilon = 1e-9);
        assert_abs_diff_eq!(r, 90.0, epsilon = 1e-9);
    }

    #[test]
    fn vector_helpers() {
        assert_eq!(cross(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
        assert_eq!(unit(&[0.0, 3.0, 4.0]), [0.0, 0.6, 0.8]);
        assert_eq!(unit(&[0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        assert_eq!(acos_clamped(1.0 + 1e-15), 0.0);
        assert_eq!(acos_clamped(-2.0), std::f64::consts::PI);
    }

    #[test]
    fn normalization_at_signed_zeros() {
        // phi = atan2(+0, -0.6) = pi, then flipped by pi: strike 360 -> 0.
        let (strike, _, _) = vectors_to_sdr(&[-0.0, -0.6, 0.8], &[1.0, 0.0, 0.0]);
        assert_eq!(strike, 0.0);
        // lam = atan2(-0, -1) = -pi: rake -180 -> 180.
        let (_, _, rake) = vectors_to_sdr(&[0.0, 0.6, -0.8], &[-1.0, 0.0, 0.0]);
        assert_eq!(rake, 180.0);
    }

    #[test]
    fn horizontal_plane() {
        let (n, s) = sdr_to_vectors(40.0, 0.0, 20.0);
        let (_, d, _) = vectors_to_sdr(&n, &s);
        assert_abs_diff_eq!(d, 0.0, epsilon = 1e-9);
    }

    #[test]
    fn horizontal_plane_with_downward_normal() {
        // Normal down and slip north is the same double couple as normal
        // up and slip south; the conversion must keep the polarity pattern.
        let (n, s) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let (st, d, r) = vectors_to_sdr(&n, &s);
        let (n2, s2) = sdr_to_vectors(st, d, r);
        assert_abs_diff_eq!(d, 0.0, epsilon = 1e-12);
        let ray = ray_vector(135.0, 0.0);
        let before = dot(&ray, &n) * dot(&ray, &s);
        let after = dot(&ray, &n2) * dot(&ray, &s2);
        assert!(before * after > 0.0, "{before} {after}");
        for k in 0..3 {
            assert_abs_diff_eq!(n2[k], -n[k], epsilon = 1e-12);
            assert_abs_diff_eq!(s2[k], -s[k], epsilon = 1e-12);
        }
    }

    /// The largest difference between the moment tensors of two mechanisms.
    fn tensor_difference(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
        let [ma, mb] = [a, b].map(|(s, d, r)| tensor_from_plane(s, d, r, 1.0));
        ma.iter()
            .zip(&mb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn vertical_plane_with_rake_minus_90() {
        // Its auxiliary plane is horizontal with a downward normal.
        for (input, want) in [
            ((30.0, 90.0, -90.0), (210.0, 0.0, -90.0)),
            ((0.0, 90.0, -90.0), (180.0, 0.0, -90.0)),
            // An upward normal (unchanged by the fix).
            ((30.0, 90.0, 90.0), (30.0, 0.0, -90.0)),
        ] {
            let got = auxiliary_plane(input.0, input.1, input.2);
            assert_abs_diff_eq!(got.0, want.0, epsilon = 1e-9);
            assert_abs_diff_eq!(got.1, want.1, epsilon = 1e-9);
            assert_abs_diff_eq!(got.2, want.2, epsilon = 1e-9);
            assert!(tensor_difference(input, got) < 1e-12, "{input:?} {got:?}");
        }
    }

    #[test]
    fn ray_vector_conventions() {
        let up = ray_vector(0.0, 123.0);
        assert_abs_diff_eq!(up[2], -1.0, epsilon = 1e-12);
        let north_horizontal = ray_vector(90.0, 0.0);
        assert_abs_diff_eq!(north_horizontal[0], 1.0, epsilon = 1e-12);
    }

    /// The axes are the same lines (a vector and its opposite are one
    /// axis), each pointing down or horizontal with azimuth in [0, 360).
    fn assert_axes(got: [(f64, f64); 3], want: [(f64, f64); 3]) {
        for (g, w) in got.into_iter().zip(want) {
            let [a, b] = [g, w].map(|(azimuth, plunge)| ray_vector(90.0 + plunge, azimuth));
            let c = dot(&a, &b).abs();
            assert_abs_diff_eq!(c, 1.0, epsilon = 1e-12);
            assert!(g.1 >= 0.0 && (0.0..360.0).contains(&g.0), "{got:?}");
        }
    }

    #[test]
    fn principal_axes_of_known_mechanisms() {
        // Thrust striking north, dipping east: T vertical, P east-west,
        // N north-south.
        assert_axes(
            principal_axes(0.0, 45.0, 90.0),
            [(0.0, 90.0), (90.0, 0.0), (0.0, 0.0)],
        );
        // Normal fault: P vertical, T east-west.
        assert_axes(
            principal_axes(0.0, 45.0, -90.0),
            [(90.0, 0.0), (0.0, 90.0), (0.0, 0.0)],
        );
        // Vertical left-lateral strike-slip on a north-striking plane: T
        // north-east, P south-east, N vertical.
        assert_axes(
            principal_axes(0.0, 90.0, 0.0),
            [(45.0, 0.0), (135.0, 0.0), (0.0, 90.0)],
        );
        // Both planes give the same axes; plunges point down.
        let (s, d, r) = auxiliary_plane(30.0, 60.0, 40.0);
        let (a, b) = (principal_axes(30.0, 60.0, 40.0), principal_axes(s, d, r));
        assert_axes(a, b);
        assert_axes(b, a);
        assert!(principal_axes(f64::NAN, 1.0, 1.0)[0].0.is_nan());
    }

    #[test]
    fn trends_and_plunges() {
        for (v, want) in [
            ([1.0, 0.0, 0.0], (0.0, 0.0)),
            ([0.0, 1.0, 1.0], (90.0, 45.0)),
            ([0.0, -1.0, 0.0], (270.0, 0.0)),
            // Upward axes turned down.
            ([0.0, -1.0, -1.0], (90.0, 45.0)),
            ([-1.0, 0.0, -1.0], (0.0, 45.0)),
            // A hair west of north wraps to 0, not 360.
            ([1.0, -1e-300, 0.0], (0.0, 0.0)),
            // Rounding errors of a vertical axis are no direction.
            ([0.0, 0.0, 2.0], (0.0, 90.0)),
            ([-3e-17, 6e-17, -1.0], (0.0, 90.0)),
        ] {
            assert_eq!(trend_plunge(&v), want, "{v:?}");
        }
    }

    #[test]
    fn kagan_angles_of_known_pairs() {
        let a = (30.0, 60.0, 40.0);
        assert!(kagan_angle(a, a) < 1e-6);
        assert!(kagan_angle(a, auxiliary_plane(a.0, a.1, a.2)) < 1e-6);
        // Swapping P and T is a 90 degree rotation about N.
        assert_abs_diff_eq!(
            kagan_angle((0.0, 90.0, 0.0), (90.0, 90.0, 0.0)),
            90.0,
            epsilon = 1e-9
        );
        // A thrust and a normal fault on the same plane: P and T swap.
        assert_abs_diff_eq!(
            kagan_angle((0.0, 45.0, 90.0), (0.0, 45.0, -90.0)),
            90.0,
            epsilon = 1e-9
        );
        assert!(kagan_angle((f64::INFINITY, 1.0, 1.0), a).is_nan());
        assert_eq!(
            min_rotation(&[f64::NAN; 3], &[f64::NAN; 3], &[0.0; 3], &[0.0; 3]),
            (f64::INFINITY, 0)
        );
    }

    #[test]
    fn eigenvectors_of_diagonal_matrices() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for d in [[3.0, -1.0, 2.0], [0.0; 3]] {
            let m = [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]];
            assert_eq!(symmetric_eigen3(m), (d, identity));
        }
    }

    proptest! {
        /// Orthonormal vectors that the matrix only stretches, for spreads
        /// of the eigenvalues as wide as those of a thin plane of events.
        #[test]
        fn eigenvectors_diagonalize(a in prop::array::uniform6(-1.0f64..1.0),
                                    scale in prop::array::uniform3(-6.0f64..3.0)) {
            let s = scale.map(|e| 10f64.powf(e));
            let [xx, yy, zz, xy, xz, yz] = a;
            let mut m = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] *= s[i] * s[j];
                }
            }
            let size = m.iter().flatten().fold(0.0f64, |n, v| n.max(v.abs()));
            let (w, v) = symmetric_eigen3(m);
            let column = |k: usize| [v[0][k], v[1][k], v[2][k]];
            for (k, w) in w.into_iter().enumerate() {
                let u = column(k);
                for l in 0..3 {
                    let want = if k == l { 1.0 } else { 0.0 };
                    prop_assert!((dot(&u, &column(l)) - want).abs() < 1e-13);
                }
                for (row, x) in m.iter().zip(u) {
                    prop_assert!((dot(row, &u) - w * x).abs() < 1e-13 * size);
                }
            }
        }

        #[test]
        fn sdr_round_trip(strike in 0.0f64..360.0, dip in 0.5f64..89.5, rake in -179.5f64..180.0) {
            let (n, s) = sdr_to_vectors(strike, dip, rake);
            prop_assert!((norm(&n) - 1.0).abs() < 1e-12);
            prop_assert!(dot(&n, &s).abs() < 1e-12);
            let (st, d, r) = vectors_to_sdr(&n, &s);
            let dst = ((st - strike + 540.0) % 360.0 - 180.0).abs();
            let dr = ((r - rake + 540.0) % 360.0 - 180.0).abs();
            prop_assert!(dst < 1e-7 && (d - dip).abs() < 1e-7 && dr < 1e-7);
        }

        #[test]
        fn kagan_angle_is_symmetric_and_at_most_120(
            a in (0.0f64..360.0, 0.0f64..=90.0, -180.0f64..180.0),
            b in (0.0f64..360.0, 0.0f64..=90.0, -180.0f64..180.0),
        ) {
            let (ab, ba) = (kagan_angle(a, b), kagan_angle(b, a));
            prop_assert!((ab - ba).abs() < 1e-6 && (0.0..=120.0 + 1e-9).contains(&ab), "{ab} {ba}");
        }

        #[test]
        fn auxiliary_plane_keeps_the_moment_tensor(
            strike in 0.0f64..360.0,
            dip in prop_oneof![Just(0.0f64), Just(90.0f64), 0.0f64..=90.0],
            rake in prop_oneof![Just(-90.0f64), Just(90.0f64), -179.9f64..180.0],
        ) {
            // Exact horizontal planes are exact; normals tilted within the
            // horizontal band (1e-7 of vertical) are off by up to ~6e-4.
            let aux = auxiliary_plane(strike, dip, rake);
            let err = tensor_difference((strike, dip, rake), aux);
            prop_assert!(err < 1e-3, "{:?} -> {:?}: {}", (strike, dip, rake), aux, err);
            let back = auxiliary_plane(aux.0, aux.1, aux.2);
            prop_assert!(tensor_difference((strike, dip, rake), back) < 1e-3);
        }

        #[test]
        fn aux_of_aux_is_identity(strike in 0.0f64..360.0, dip in 1.0f64..89.0, rake in -179.0f64..179.0) {
            let (s2, d2, r2) = auxiliary_plane(strike, dip, rake);
            let (s3, d3, r3) = auxiliary_plane(s2, d2, r2);
            let dst = ((s3 - strike + 540.0) % 360.0 - 180.0).abs();
            let dr = ((r3 - rake + 540.0) % 360.0 - 180.0).abs();
            prop_assert!(dst < 1e-6 && (d3 - dip).abs() < 1e-6 && dr < 1e-6);
        }
    }
}
