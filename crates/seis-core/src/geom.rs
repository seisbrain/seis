//! Vector geometry and double-couple fault parameterizations.
//!
//! Coordinates are (x, y, z) = (north, east, down), as in Aki & Richards.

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

#[cfg(test)]
mod tests {
    use super::*;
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

    /// The moment tensor ``n s^T + s n^T`` of a mechanism, which both of
    /// its planes share.
    fn moment_tensor(strike: f64, dip: f64, rake: f64) -> [[f64; 3]; 3] {
        let (n, s) = sdr_to_vectors(strike, dip, rake);
        std::array::from_fn(|i| std::array::from_fn(|j| n[i] * s[j] + n[j] * s[i]))
    }

    fn tensor_difference(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
        let (ma, mb) = (moment_tensor(a.0, a.1, a.2), moment_tensor(b.0, b.1, b.2));
        (0..9)
            .map(|k| (ma[k / 3][k % 3] - mb[k / 3][k % 3]).abs())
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

    proptest! {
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
