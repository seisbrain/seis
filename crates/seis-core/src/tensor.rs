//! Moment tensors: the scalar moment, the isotropic, CLVD and double-couple
//! parts, the nodal planes and the principal axes, and the tensor of a
//! double couple.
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
//!   `(t + p)/sqrt 2` and `(t - p)/sqrt 2`. Both axes point down, so the
//!   first plane does not dip more than the second, whatever signs the
//!   eigenvectors have.

use std::f64::consts::FRAC_1_SQRT_2;

use crate::geom::{sdr_to_vectors, symmetric_eigen3, trend_plunge, vectors_to_sdr};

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
    /// The signed isotropic fraction.
    pub iso: f64,
    /// The signed CLVD fraction.
    pub clvd: f64,
    /// The double-couple fraction (0 to 1).
    pub double_couple: f64,
    /// Strike, dip and rake (degrees, as [`vectors_to_sdr`]) of the two nodal
    /// planes: the first with normal `(t + p)/sqrt 2` and slip
    /// `(t - p)/sqrt 2`, the second with the two exchanged.
    pub planes: [(f64, f64, f64); 2],
    /// The T, P and N axes.
    pub axes: [Axis; 3],
}

/// The 3 x 3 tensor in north, east, down of `m` (`Mrr..Mtp`).
#[must_use]
pub fn ned(m: &[f64; 6]) -> [[f64; 3]; 3] {
    let [rr, tt, pp, rt, rp, tp] = *m;
    [[tt, -tp, rt], [-tp, pp, -rp], [rt, -rp, rr]]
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
/// (N·m) on the plane `strike`, `dip`, `rake` (degrees): `m0 (n s + s n)` of
/// its normal `n` and slip `s` (Aki & Richards, 2002, box 4.4).
#[must_use]
pub fn tensor_from_plane(strike: f64, dip: f64, rake: f64, m0: f64) -> [f64; 6] {
    let (n, s) = sdr_to_vectors(strike, dip, rake);
    let m = |i: usize, j: usize| m0 * (n[i] * s[j] + n[j] * s[i]);
    [m(2, 2), m(0, 0), m(1, 1), m(0, 2), -m(1, 2), -m(0, 1)]
}

/// The decomposition of `m` (`Mrr..Mtp`, N·m); `None` if a value is not
/// finite or the tensor is zero.
#[must_use]
pub fn decompose(m: &[f64; 6]) -> Option<Decomposition> {
    let m0 = scalar_moment(m);
    if !(m0 > 0.0 && m0.is_finite()) {
        return None;
    }
    // scaled for the eigen solver, unscaled for the lengths
    let (values, vectors) = symmetric_eigen3(ned(&m.map(|v| v / m0)));
    let lam = values.map(|v| v * m0);
    let mut parts = [0, 1, 2].map(|k| {
        let down = if vectors[2][k] < 0.0 { -1.0 } else { 1.0 };
        (lam[k], vectors.map(|row| down * row[k]))
    });
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [p, n, t] = parts;
    let iso_value = lam.iter().sum::<f64>() / 3.0;
    let mut dev = lam.map(|v| v - iso_value);
    dev.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let (dmin, dmax) = (dev[0], dev[2].abs());
    let eps = if dmax > 0.0 { -dmin / dmax } else { 0.0 };
    // positive: a non-zero tensor has a non-zero eigenvalue
    let iso = iso_value / (iso_value.abs() + dmax);
    let clvd = 2.0 * eps * (1.0 - iso.abs());
    let double_couple = (1.0 - iso.abs() - clvd.abs()).max(0.0);
    let [normal, slip] =
        [1.0, -1.0].map(|sign| [0, 1, 2].map(|i| (t.1[i] + sign * p.1[i]) * FRAC_1_SQRT_2));
    Some(Decomposition {
        scalar_moment: m0,
        iso,
        clvd,
        double_couple,
        planes: [
            vectors_to_sdr(&normal, &slip),
            vectors_to_sdr(&slip, &normal),
        ],
        axes: [t, p, n].map(|(length, v)| {
            let (azimuth, plunge) = trend_plunge(&v);
            Axis {
                azimuth,
                plunge,
                length,
            }
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    fn same_plane(a: (f64, f64, f64), b: (f64, f64, f64)) -> bool {
        let ds = (a.0 - b.0 + 540.0).rem_euclid(360.0) - 180.0;
        let dr = (a.2 - b.2 + 540.0).rem_euclid(360.0) - 180.0;
        ds.abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6 && dr.abs() < 1e-6
    }

    #[test]
    fn thrust_planes_and_axes() {
        let m = tensor_from_plane(30.0, 60.0, 90.0, 1e16);
        let d = decompose(&m).unwrap();
        assert_abs_diff_eq!(d.scalar_moment, 1e16, epsilon = 1e3);
        assert_abs_diff_eq!(d.double_couple, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d.iso, 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(d.clvd, 0.0, epsilon = 1e-9);
        let want = (30.0, 60.0, 90.0);
        let other = (210.0, 30.0, 90.0);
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
        assert!(d.planes.iter().any(|p| p.1.abs() < 1e-6), "{d:?}");
        let back: Vec<[f64; 6]> = d
            .planes
            .iter()
            .map(|p| tensor_from_plane(p.0, p.1, p.2, 1.0))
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
                let back = tensor_from_plane(p.0, p.1, p.2, m0);
                for (x, y) in back.iter().zip(&m) {
                    prop_assert!((x - y).abs() < 1e-7 * m0);
                }
                prop_assert!((0.0..360.0).contains(&p.0));
                prop_assert!((0.0..=90.0).contains(&p.1));
                prop_assert!(p.2 > -180.0 && p.2 <= 180.0);
            }
            prop_assert!(d.planes[0].1 <= d.planes[1].1 + 1e-9);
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
