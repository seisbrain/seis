//! ISOLA's six elementary moment tensors (Kikuchi & Kanamori, 1991, as
//! ISOLA numbers them; Křížová et al., 2013, eq. 2) and conversions to
//! and from tensors in QuakeML's order `Mrr, Mtt, Mpp, Mrt, Mrp, Mtp`.
//!
//! In north, east, down (x, y, z) a tensor of coefficients `a1..a6` is
//!
//! ```text
//!     | -a4 + a6    a1        a2          |
//! M = |  a1        -a5 + a6  -a3          |
//!     |  a2        -a3        a4 + a5 + a6|
//! ```
//!
//! so `a1..a5` span the deviatoric tensors and `a6` is the isotropic
//! part. The inversion runs in these coefficients, which keeps ISOLA's
//! numbers (its condition number and its double-couple constraint);
//! tensors leave the crate in QuakeML's order.

/// Tensor (QuakeML's order, N·m) of the coefficients `a`.
#[must_use]
pub fn tensor(a: &[f64; 6]) -> [f64; 6] {
    [
        a[3] + a[4] + a[5],
        -a[3] + a[5],
        -a[4] + a[5],
        a[1],
        a[2],
        -a[0],
    ]
}

/// Coefficients of the tensor `m` (QuakeML's order): the inverse of
/// [`tensor`].
#[must_use]
pub fn coefficients(m: &[f64; 6]) -> [f64; 6] {
    let [rr, tt, pp, rt, rp, tp] = *m;
    [
        -tp,
        rt,
        rp,
        (rr - 2.0 * tt + pp) / 3.0,
        (rr + tt - 2.0 * pp) / 3.0,
        (rr + tt + pp) / 3.0,
    ]
}

/// `TO_BASIS[k][j]`: the weight of the seismogram of element `j`
/// (`Mrr..Mtp`, 1 N·m each) in the elementary seismogram `k`:
/// `e1 = -G_tp`, `e2 = G_rt`, `e3 = G_rp`, `e4 = G_rr - G_tt`,
/// `e5 = G_rr - G_pp`, `e6 = G_rr + G_tt + G_pp`.
pub const TO_BASIS: [[f64; 6]; 6] = [
    [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
];

/// Coefficients of a double couple of moment `m0` (N·m) on the plane
/// `strike`, `dip`, `rake` (degrees).
#[must_use]
pub fn double_couple(strike: f64, dip: f64, rake: f64, m0: f64) -> [f64; 6] {
    let mut a = coefficients(&seis_source::tensor::tensor_from_plane(
        strike, dip, rake, m0,
    ));
    // exactly deviatoric
    a[5] = 0.0;
    a
}

/// The determinant of the deviatoric tensor of `a` (`a6` ignored), as
/// ISOLA's DETERMI.
#[must_use]
pub fn determinant(a: &[f64; 6]) -> f64 {
    let [a1, a2, a3, a4, a5, _] = *a;
    a4 * a4 * a5 + a4 * a5 * a5 + a3 * a3 * a4 - a1 * a1 * a4 - a1 * a1 * a5 + a2 * a2 * a5
        - 2.0 * a1 * a2 * a3
}

/// The gradient of [`determinant`] in `a1..a5` (ISOLA's LAGRA).
#[must_use]
pub fn determinant_gradient(a: &[f64; 6]) -> [f64; 6] {
    let [a1, a2, a3, a4, a5, _] = *a;
    [
        -2.0 * a1 * a4 - 2.0 * a1 * a5 - 2.0 * a2 * a3,
        -2.0 * a1 * a3 + 2.0 * a2 * a5,
        2.0 * a3 * a4 - 2.0 * a1 * a2,
        2.0 * a4 * a5 + a5 * a5 + a3 * a3 - a1 * a1,
        2.0 * a4 * a5 + a4 * a4 + a2 * a2 - a1 * a1,
        0.0,
    ]
}

/// The coefficient covariance `c` (6 x 6, row major) as the covariance
/// of the tensor in QuakeML's order.
#[must_use]
pub fn tensor_covariance(c: &[f64; 36]) -> [f64; 36] {
    // M = T a with T the matrix of `tensor`
    let mut t = [[0.0; 6]; 6];
    for (k, row) in t.iter_mut().enumerate() {
        let mut e = [0.0; 6];
        e[k] = 1.0;
        let col = tensor(&e);
        for (j, v) in row.iter_mut().enumerate() {
            *v = col[j];
        }
    }
    // t[k][j] = T[j][k]
    let mut out = [0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                for l in 0..6 {
                    s += t[k][i] * c[k * 6 + l] * t[l][j];
                }
            }
            out[i * 6 + j] = s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;
    use seis_source::tensor::ned;

    #[test]
    fn basis_tensors_are_isolas() {
        // Table 1 of Zahradník & Sokos (2018): strike, dip, rake of 1..5
        let planes = [
            (0.0, 90.0, 0.0),
            (270.0, 90.0, -90.0),
            (0.0, 90.0, 90.0),
            (90.0, 45.0, 90.0),
            (0.0, 45.0, 90.0),
        ];
        for (k, (s, d, r)) in planes.into_iter().enumerate() {
            let mut e = [0.0; 6];
            e[k] = 1.0;
            let want = seis_source::tensor::tensor_from_plane(s, d, r, 1.0);
            let got = tensor(&e);
            for (x, y) in got.iter().zip(&want) {
                assert_abs_diff_eq!(x, y, epsilon = 1e-12);
            }
        }
        assert_eq!(
            tensor(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn elementary_weights_match_tensor() {
        // sum_k a_k e_k = sum_j m_j G_j for every a
        for k in 0..6 {
            let mut a = [0.0; 6];
            a[k] = 1.0;
            assert_eq!(tensor(&a), TO_BASIS[k]);
        }
    }

    #[test]
    fn determinant_is_the_tensors() {
        let a = [0.3, -1.2, 0.7, 0.4, -0.9, 0.0];
        assert_abs_diff_eq!(
            determinant(&a),
            ned(&tensor(&a)).determinant(),
            epsilon = 1e-12
        );
        let dc = double_couple(33.0, 61.0, -20.0, 2.0);
        assert_abs_diff_eq!(determinant(&dc), 0.0, epsilon = 1e-12);
        assert_eq!(dc[5], 0.0);
    }

    #[test]
    fn covariance_maps_like_tensors() {
        // a rank-one covariance v v^T maps to (T v)(T v)^T
        let v = [1.0, 2.0, -1.0, 0.5, 0.25, -3.0];
        let mut c = [0.0; 36];
        for i in 0..6 {
            for j in 0..6 {
                c[i * 6 + j] = v[i] * v[j];
            }
        }
        let tv = tensor(&v);
        let out = tensor_covariance(&c);
        for i in 0..6 {
            for j in 0..6 {
                assert_abs_diff_eq!(out[i * 6 + j], tv[i] * tv[j], epsilon = 1e-12);
            }
        }
    }

    proptest! {
        #[test]
        fn round_trip(m in proptest::array::uniform6(-1e3..1e3f64)) {
            let back = tensor(&coefficients(&m));
            for (x, y) in back.iter().zip(&m) {
                prop_assert!((x - y).abs() < 1e-9);
            }
        }

        #[test]
        fn gradient_matches_differences(a in proptest::array::uniform6(-2.0..2.0f64)) {
            let g = determinant_gradient(&a);
            for k in 0..5 {
                let h = 1e-6;
                let (mut p, mut m) = (a, a);
                p[k] += h;
                m[k] -= h;
                let fd = (determinant(&p) - determinant(&m)) / (2.0 * h);
                prop_assert!((fd - g[k]).abs() < 1e-6);
            }
        }
    }
}
