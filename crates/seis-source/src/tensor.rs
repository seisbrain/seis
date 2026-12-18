//! Moment tensors: the scalar moment, the moment magnitude, the isotropic,
//! CLVD and double-couple parts, the nodal planes and the principal axes,
//! and the tensor of a double couple.
//!
//! A tensor is six values in QuakeML's order `Mrr, Mtt, Mpp, Mrt, Mrp, Mtp`
//! (N·m; r up, t south, p east). The computations run in Aki & Richards'
//! frame x north, y east, z down, where `Mxx = Mtt`, `Myy = Mpp`,
//! `Mzz = Mrr`, `Mxy = -Mtp`, `Mxz = Mrt` and `Myz = -Mrp`.
//!
//! * The scalar moment is Silver & Jordan's (1982),
//!   `M0 = sqrt(sum_ij Mij^2 / 2)`, as ISOLA's (Křížová et al., 2016, eq. 4).
//! * The parts follow Vavryčuk (2001, eqs. 8a-8c): with `M_iso = tr M / 3`,
//!   the deviatoric eigenvalues ordered by absolute value
//!   `|m_min| <= |m_mid| <= |m_max|` and `eps = -m_min / |m_max|`, the
//!   isotropic fraction is `M_iso / (|M_iso| + |m_max|)`, the CLVD fraction
//!   `2 eps (1 - |iso|)` and the double-couple fraction
//!   `1 - |iso| - |clvd|`. The isotropic and CLVD fractions are signed.
//! * The principal axes are the eigenvectors of the tensor: T of the
//!   largest eigenvalue, P of the smallest, N of the middle one, each with
//!   its azimuth (degrees clockwise from north) and plunge (degrees down
//!   from the horizontal) and its eigenvalue (N·m) as its length.
//! * The nodal planes are those of the double couple of the T and P axes
//!   (Aki & Richards, 2002, eqs. 4.83-4.84): normals and slip vectors
//!   `(t + p)/sqrt 2` and `(t - p)/sqrt 2`.

use nalgebra::{Matrix3, SymmetricEigen, Vector3};

/// The moment magnitude of a scalar moment (N·m), as [`crate::model`].
pub use crate::model::moment_magnitude;

/// One nodal plane: strike, dip, rake (degrees, Aki & Richards).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// Degrees clockwise from north, in [0, 360).
    pub strike: f64,
    /// Degrees from the horizontal, in [0, 90].
    pub dip: f64,
    /// Degrees, in (-180, 180].
    pub rake: f64,
}

/// One principal axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Axis {
    /// Degrees clockwise from north, in [0, 360).
    pub azimuth: f64,
    /// Degrees down from the horizontal, in [0, 90].
    pub plunge: f64,
    /// The eigenvalue (N·m).
    pub length: f64,
}

/// What a moment tensor decomposes into.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decomposition {
    /// Silver & Jordan's scalar moment (N·m).
    pub scalar_moment: f64,
    /// `(2/3)(log10 M0 - 9.1)`.
    pub moment_magnitude: f64,
    /// The signed isotropic fraction.
    pub iso: f64,
    /// The signed CLVD fraction.
    pub clvd: f64,
    /// The double-couple fraction (0 to 1).
    pub double_couple: f64,
    /// The two nodal planes: the first with normal `(t + p)/sqrt 2` and
    /// slip `(t - p)/sqrt 2`, the second with the two exchanged.
    pub planes: [Plane; 2],
    /// The T, P and N axes.
    pub axes: [Axis; 3],
}

/// The 3 x 3 tensor in north, east, down of `m` (`Mrr..Mtp`).
#[must_use]
pub fn ned(m: &[f64; 6]) -> Matrix3<f64> {
    let [rr, tt, pp, rt, rp, tp] = *m;
    Matrix3::new(tt, -tp, rt, -tp, pp, -rp, rt, -rp, rr)
}

/// `Mrr..Mtp` of a 3 x 3 tensor in north, east, down.
#[must_use]
pub fn use_order(n: &Matrix3<f64>) -> [f64; 6] {
    [
        n[(2, 2)],
        n[(0, 0)],
        n[(1, 1)],
        n[(0, 2)],
        -n[(1, 2)],
        -n[(0, 1)],
    ]
}

/// Silver & Jordan's (1982) scalar moment `sqrt(sum_ij Mij^2 / 2)` (N·m).
#[must_use]
pub fn scalar_moment(m: &[f64; 6]) -> f64 {
    let [rr, tt, pp, rt, rp, tp] = *m;
    let diag = rr * rr + tt * tt + pp * pp;
    let off = rt * rt + rp * rp + tp * tp;
    ((diag + 2.0 * off) / 2.0).sqrt()
}

/// The tensor (`Mrr..Mtp`, N·m) of a double couple of scalar moment `m0`
/// (N·m) on the plane `strike`, `dip`, `rake` (degrees; Aki & Richards,
/// 2002, box 4.4).
#[must_use]
pub fn tensor_from_plane(strike: f64, dip: f64, rake: f64, m0: f64) -> [f64; 6] {
    let (s, d, r) = (strike.to_radians(), dip.to_radians(), rake.to_radians());
    let (ss, cs) = s.sin_cos();
    let (sd, cd) = d.sin_cos();
    let (sr, cr) = r.sin_cos();
    let (s2s, c2s) = (2.0 * s).sin_cos();
    let (s2d, c2d) = (2.0 * d).sin_cos();
    let xx = -(sd * cr * s2s + s2d * sr * ss * ss);
    let xy = sd * cr * c2s + 0.5 * s2d * sr * s2s;
    let xz = -(cd * cr * cs + c2d * sr * ss);
    let yy = sd * cr * s2s - s2d * sr * cs * cs;
    let yz = -(cd * cr * ss - c2d * sr * cs);
    let zz = s2d * sr;
    [zz, xx, yy, xz, -yz, -xy].map(|v| v * m0)
}

/// Degrees in [0, 360).
fn wrap360(a: f64) -> f64 {
    let w = a.rem_euclid(360.0);
    if w >= 360.0 { 0.0 } else { w }
}

/// The axis of a unit vector in north, east, down, pointing down.
fn axis(v: &Vector3<f64>, length: f64) -> Axis {
    let v = if v[2] < 0.0 { -v } else { *v };
    let plunge = v[2].clamp(-1.0, 1.0).asin().to_degrees();
    let azimuth = if v[0].hypot(v[1]) > 1e-12 {
        wrap360(v[1].atan2(v[0]).to_degrees())
    } else {
        0.0
    };
    Axis {
        azimuth,
        plunge,
        length,
    }
}

/// The plane of unit normal `n` and unit slip `u` (north, east, down).
fn plane(n: &Vector3<f64>, u: &Vector3<f64>) -> Plane {
    // Aki & Richards' normal points up (into the hanging wall).
    let (n, u) = if n[2] > 0.0 { (-n, -u) } else { (*n, *u) };
    let dip = (-n[2]).clamp(-1.0, 1.0).acos().to_degrees();
    let horizontal = n[0].hypot(n[1]);
    let strike_rad = if horizontal > 1e-12 {
        (-n[0]).atan2(n[1])
    } else {
        // A horizontal plane: strike along the slip.
        u[1].atan2(u[0])
    };
    let (sphi, cphi) = strike_rad.sin_cos();
    let (sd, cd) = dip.to_radians().sin_cos();
    let along = u[0] * cphi + u[1] * sphi;
    // sin(rake) from the vertical slip, or the horizontal across-strike
    // slip on a steep or shallow plane respectively.
    let sin_rake = if sd >= cd {
        -u[2] / sd
    } else {
        (u[0] * sphi - u[1] * cphi) / cd
    };
    let mut rake = sin_rake.atan2(along).to_degrees();
    if rake <= -180.0 {
        rake += 360.0;
    }
    Plane {
        strike: wrap360(strike_rad.to_degrees()),
        dip,
        rake,
    }
}

/// The decomposition of `m` (`Mrr..Mtp`, N·m); `None` if a value is not
/// finite or the tensor is zero.
#[must_use]
pub fn decompose(m: &[f64; 6]) -> Option<Decomposition> {
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let m0 = scalar_moment(m);
    if !(m0 > 0.0 && m0.is_finite()) {
        return None;
    }
    // scaled for the eigen solver, unscaled for the lengths
    let eig = SymmetricEigen::new(ned(m) / m0);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    let [ip, in_, it] = order;
    let lam = |i: usize| eig.eigenvalues[i] * m0;
    let vec = |i: usize| eig.eigenvectors.column(i).into_owned();
    let (t, p, nn) = (vec(it), vec(ip), vec(in_));
    let axes = [axis(&t, lam(it)), axis(&p, lam(ip)), axis(&nn, lam(in_))];
    let iso_value = (lam(0) + lam(1) + lam(2)) / 3.0;
    let mut dev = [lam(0) - iso_value, lam(1) - iso_value, lam(2) - iso_value];
    dev.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let (dmin, dmax) = (dev[0], dev[2].abs());
    let eps = if dmax > 0.0 { -dmin / dmax } else { 0.0 };
    // positive: a non-zero tensor has a non-zero eigenvalue
    let iso = iso_value / (iso_value.abs() + dmax);
    let clvd = 2.0 * eps * (1.0 - iso.abs());
    let double_couple = (1.0 - iso.abs() - clvd.abs()).max(0.0);
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let normal = (t + p) * s;
    let slip = (t - p) * s;
    Some(Decomposition {
        scalar_moment: m0,
        moment_magnitude: moment_magnitude(m0),
        iso,
        clvd,
        double_couple,
        planes: [plane(&normal, &slip), plane(&slip, &normal)],
        axes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    fn same_plane(a: Plane, b: Plane) -> bool {
        let ds = (a.strike - b.strike + 540.0).rem_euclid(360.0) - 180.0;
        let dr = (a.rake - b.rake + 540.0).rem_euclid(360.0) - 180.0;
        ds.abs() < 1e-6 && (a.dip - b.dip).abs() < 1e-6 && dr.abs() < 1e-6
    }

    #[test]
    fn thrust_planes_and_axes() {
        let m = tensor_from_plane(30.0, 60.0, 90.0, 1e16);
        let d = decompose(&m).unwrap();
        assert_abs_diff_eq!(d.scalar_moment, 1e16, epsilon = 1e3);
        assert_abs_diff_eq!(d.double_couple, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d.iso, 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d.clvd, 0.0, epsilon = 1e-9);
        let want = Plane {
            strike: 30.0,
            dip: 60.0,
            rake: 90.0,
        };
        let other = Plane {
            strike: 210.0,
            dip: 30.0,
            rake: 90.0,
        };
        assert!(d.planes.iter().any(|p| same_plane(*p, want)), "{d:?}");
        assert!(d.planes.iter().any(|p| same_plane(*p, other)), "{d:?}");
        // a thrust on a 60 degree plane: T and P 45 degrees from it in the
        // vertical plane normal to the strike, T steep, P shallow
        assert_abs_diff_eq!(d.axes[0].plunge, 75.0, epsilon = 1e-6);
        assert_abs_diff_eq!(d.axes[1].plunge, 15.0, epsilon = 1e-6);
        let across = |az: f64| ((az - 30.0).rem_euclid(180.0) - 90.0).abs();
        assert_abs_diff_eq!(across(d.axes[0].azimuth), 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(across(d.axes[1].azimuth), 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(d.axes[0].length, 1e16, epsilon = 1e3);
        assert_abs_diff_eq!(d.axes[1].length, -1e16, epsilon = 1e3);
        assert_abs_diff_eq!(d.moment_magnitude, (16.0 - 9.1) / 1.5, epsilon = 1e-12);
    }

    #[test]
    fn explosion_and_clvd() {
        let d = decompose(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_abs_diff_eq!(d.iso, 1.0);
        assert_abs_diff_eq!(d.double_couple, 0.0);
        let d = decompose(&[-1.0, -1.0, -1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_abs_diff_eq!(d.iso, -1.0);
        // a pure CLVD: eigenvalues 2, -1, -1
        let d = decompose(&[2.0, -1.0, -1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_abs_diff_eq!(d.clvd, 1.0);
        assert_abs_diff_eq!(d.double_couple, 0.0);
        let d = decompose(&[-2.0, 1.0, 1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_abs_diff_eq!(d.clvd, -1.0);
    }

    #[test]
    fn horizontal_planes() {
        // a vertical dip-slip: one plane vertical, the other horizontal
        let m = tensor_from_plane(0.0, 90.0, 90.0, 1.0);
        let d = decompose(&m).unwrap();
        assert!(d.planes.iter().any(|p| p.dip.abs() < 1e-6), "{d:?}");
        let back: Vec<[f64; 6]> = d
            .planes
            .iter()
            .map(|p| tensor_from_plane(p.strike, p.dip, p.rake, 1.0))
            .collect();
        for b in back {
            for (x, y) in b.iter().zip(&m) {
                assert_abs_diff_eq!(x, y, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn rejects_zero_and_nan() {
        assert!(decompose(&[0.0; 6]).is_none());
        assert!(decompose(&[f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).is_none());
        assert!(decompose(&[f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn ned_round_trip() {
        let m = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(use_order(&ned(&m)), m);
        assert_eq!(wrap360(-1e-20), 0.0);
    }

    proptest! {
        #[test]
        fn double_couple_round_trip(
            strike in 0.0..360.0f64, dip in 1.0..89.0f64, rake in -179.0..179.0f64,
            m0 in 1e10..1e20f64,
        ) {
            let m = tensor_from_plane(strike, dip, rake, m0);
            let d = decompose(&m).unwrap();
            prop_assert!((d.scalar_moment / m0 - 1.0).abs() < 1e-9);
            prop_assert!((d.double_couple - 1.0).abs() < 1e-6);
            for p in d.planes {
                let back = tensor_from_plane(p.strike, p.dip, p.rake, m0);
                for (x, y) in back.iter().zip(&m) {
                    prop_assert!((x - y).abs() < 1e-7 * m0);
                }
                prop_assert!((0.0..360.0).contains(&p.strike));
                prop_assert!((0.0..=90.0).contains(&p.dip));
                prop_assert!(p.rake > -180.0 && p.rake <= 180.0);
            }
        }

        #[test]
        fn fractions_sum_to_one(m in proptest::array::uniform6(-1e3..1e3f64)) {
            if let Some(d) = decompose(&m) {
                prop_assert!((d.iso.abs() + d.clvd.abs() + d.double_couple - 1.0).abs() < 1e-9);
                prop_assert!(d.clvd.abs() <= 1.0 + 1e-12);
            }
        }
    }
}
