//! Matrix helpers and location statistics (`matrix_statistics.c`:
//! `CalcExpectationSamples`, `CalcCovarianceSamplesRect`,
//! `CalcErrorEllipsoid`, `CalcHorizontalErrorEllipse`,
//! `nllEllipsiod2QMLConfidenceEllipsoid`).

use crate::error::{NllError, Result};
use aseis_core::geo::{fold180, wrap360};

/// 68% confidence delta chi-square, 3 degrees of freedom.
pub const DELTA_CHI_SQR_68_3: f64 = 3.53;
/// 68% confidence delta chi-square, 2 degrees of freedom.
pub const DELTA_CHI_SQR_68_2: f64 = 2.30;
const SMALL_DOUBLE: f64 = 1.0e-20;

/// Invert a dense row-major `n x n` matrix in place (Gauss-Jordan with
/// partial pivoting).
pub fn invert(a: &mut [f64], n: usize) -> Result<()> {
    assert_eq!(a.len(), n * n, "matrix size");
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
            .expect("non-empty range");
        let p = a[piv * n + col];
        if !p.is_finite() || p.abs() <= scale * 1e-14 || scale == 0.0 {
            return Err(NllError::SingularMatrix);
        }
        if piv != col {
            for k in 0..n {
                a.swap(piv * n + k, col * n + k);
                inv.swap(piv * n + k, col * n + k);
            }
        }
        let p = a[col * n + col];
        for k in 0..n {
            a[col * n + k] /= p;
            inv[col * n + k] /= p;
        }
        for r in 0..n {
            if r != col {
                let f = a[r * n + col];
                if f != 0.0 {
                    for k in 0..n {
                        a[r * n + k] -= f * a[col * n + k];
                        inv[r * n + k] -= f * inv[col * n + k];
                    }
                }
            }
        }
    }
    a.copy_from_slice(&inv);
    Ok(())
}

/// Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi
/// rotations. Returns eigenvalues and eigenvectors as columns
/// (`vectors[row][col]`).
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

/// Mean of sample positions (`CalcExpectationSamples`).
pub fn sample_mean(samples: &[[f64; 4]]) -> [f64; 3] {
    let n = samples.len() as f64;
    let mut m = [0.0; 3];
    for s in samples {
        for a in 0..3 {
            m[a] += s[a];
        }
    }
    m.map(|v| v / n)
}

/// Covariance of sample positions about `mean`, normalized by N
/// (`CalcCovarianceSamplesRect`).
pub fn sample_covariance(samples: &[[f64; 4]], mean: [f64; 3]) -> [[f64; 3]; 3] {
    let n = samples.len() as f64;
    let mut c = [[0.0; 3]; 3];
    for s in samples {
        let d = [s[0] - mean[0], s[1] - mean[1], s[2] - mean[2]];
        for i in 0..3 {
            for j in i..3 {
                c[i][j] += d[i] * d[j];
            }
        }
    }
    for i in 0..3 {
        for j in i..3 {
            c[i][j] /= n;
            c[j][i] = c[i][j];
        }
    }
    c
}

/// 68% confidence ellipsoid. Axis 1 is the shortest; azimuths in degrees
/// clockwise from +y (rectangular frame) in `[0, 360)`, dips in degrees
/// below horizontal. Axis direction signs are arbitrary in the original
/// (SVD); here each axis is oriented so that its dip is >= 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// Shortest axis azimuth.
    pub az1: f64,
    /// Shortest axis dip.
    pub dip1: f64,
    /// Shortest semi-axis length (km).
    pub len1: f64,
    /// Intermediate axis azimuth.
    pub az2: f64,
    /// Intermediate axis dip.
    pub dip2: f64,
    /// Intermediate semi-axis length (km).
    pub len2: f64,
    /// Longest semi-axis length (km).
    pub len3: f64,
    /// Longest axis azimuth.
    pub az3: f64,
    /// Longest axis dip.
    pub dip3: f64,
}

impl Ellipsoid {
    /// Undefined ellipsoid (all NaN; the hyp writer prints -1), as for a
    /// degenerate covariance.
    pub const NULL: Ellipsoid = Ellipsoid {
        az1: f64::NAN,
        dip1: f64::NAN,
        len1: f64::NAN,
        az2: f64::NAN,
        dip2: f64::NAN,
        len2: f64::NAN,
        len3: f64::NAN,
        az3: f64::NAN,
        dip3: f64::NAN,
    };

    /// True for [`Ellipsoid::NULL`].
    pub fn is_null(&self) -> bool {
        self.len1.is_nan()
    }
}

/// Horizontal 68% confidence ellipse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipse {
    /// Azimuth of the shorter axis in `[0, 180)` (degrees, rectangular frame).
    pub az1: f64,
    /// Shorter semi-axis (km).
    pub len1: f64,
    /// Longer semi-axis (km).
    pub len2: f64,
}

impl Ellipse {
    /// Undefined ellipse (all NaN).
    pub const NULL: Ellipse = Ellipse {
        az1: f64::NAN,
        len1: f64::NAN,
        len2: f64::NAN,
    };
}

fn axis_angles(v: [f64; 3]) -> (f64, f64) {
    let v = if v[2] < 0.0 || (v[2] == 0.0 && v[0] < 0.0) {
        [-v[0], -v[1], -v[2]]
    } else {
        v
    };
    (
        wrap360(v[0].atan2(v[1]).to_degrees()),
        v[2].clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

/// Error ellipsoid of a covariance matrix (`CalcErrorEllipsoid`).
pub fn error_ellipsoid(cov: &[[f64; 3]; 3], del_chi_2: f64) -> Ellipsoid {
    if cov.iter().flatten().any(|v| !v.is_finite()) {
        return Ellipsoid::NULL;
    }
    let (w, v) = symmetric_eigen3(*cov);
    // Singular values of a symmetric matrix are |eigenvalues|.
    let mut order: Vec<(f64, [f64; 3])> = (0..3)
        .map(|k| (w[k].abs(), [v[0][k], v[1][k], v[2][k]]))
        .collect();
    if order.iter().any(|(w, _)| *w < SMALL_DOUBLE) {
        return Ellipsoid::NULL;
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let len = |w: f64| (del_chi_2 * w).sqrt();
    let (az1, dip1) = axis_angles(order[0].1);
    let (az2, dip2) = axis_angles(order[1].1);
    let (az3, dip3) = axis_angles(order[2].1);
    Ellipsoid {
        az1,
        dip1,
        len1: len(order[0].0),
        az2,
        dip2,
        len2: len(order[1].0),
        len3: len(order[2].0),
        az3,
        dip3,
    }
}

/// Horizontal error ellipse of a covariance matrix
/// (`CalcHorizontalErrorEllipse`).
pub fn horizontal_ellipse(cov: &[[f64; 3]; 3], del_chi_2: f64) -> Ellipse {
    let m = [
        [cov[0][0], cov[0][1], 0.0],
        [cov[0][1], cov[1][1], 0.0],
        [0.0, 0.0, 1.0],
    ];
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return Ellipse::NULL;
    }
    let (w, v) = symmetric_eigen3(m);
    // The eigenvector of the padding axis is (0, 0, 1); keep the other two.
    let mut axes: Vec<(f64, [f64; 2])> = (0..3)
        .filter(|&k| v[2][k].abs() < 0.5)
        .map(|k| (w[k].abs(), [v[0][k], v[1][k]]))
        .collect();
    assert_eq!(axes.len(), 2, "two horizontal eigenvectors");
    if axes.iter().any(|(w, _)| *w < SMALL_DOUBLE) {
        return Ellipse::NULL;
    }
    axes.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ellipse {
        az1: fold180(axes[0].1[0].atan2(axes[0].1[1]).to_degrees()),
        len1: (del_chi_2 * axes[0].0).sqrt(),
        len2: (del_chi_2 * axes[1].0).sqrt(),
    }
}

/// QuakeML confidence ellipsoid: semi-major, semi-minor and
/// semi-intermediate lengths, major axis plunge, azimuth and rotation
/// (degrees) (`nllEllipsiod2QMLConfidenceEllipsoid`, a z-y'-x'' Tait-Bryan
/// rotation). The original builds the plunge rotation with equal-sign sine
/// terms, which is not a rotation and is singular at 45 degrees; this
/// uses the orthogonal rotation unless `legacy` (see `PORTING.md`).
/// `None` for a null ellipsoid (and, with `legacy`, at 45 degrees).
pub fn qml_confidence_ellipsoid(e: &Ellipsoid, legacy: bool) -> Option<[f64; 6]> {
    if e.len1.is_nan() || e.len1 < 0.0 {
        return None;
    }
    let psi = wrap360(e.az3);
    let phi = e.dip3;
    let (cphi, sphi) = (phi.to_radians().cos(), phi.to_radians().sin());
    let (cpsi, spsi) = (psi.to_radians().cos(), psi.to_radians().sin());
    // Minor axis (x north, y east, z down).
    let (az, dip) = (e.az1.to_radians(), e.dip1.to_radians());
    let m = [az.cos() * dip.cos(), az.sin() * dip.cos(), dip.sin()];
    // Into the heading frame, then the plunge frame (major axis on x).
    let h = [cpsi * m[0] + spsi * m[1], -spsi * m[0] + cpsi * m[1], m[2]];
    let b = if legacy {
        // Row 1 of T * inv(RPSI) * inv(RPHI) with RPHI = [[c,0,s],[0,1,0],[s,0,c]].
        let det = cphi * cphi - sphi * sphi;
        if det.abs() < 1e-12 {
            return None;
        }
        [0.0, h[1], (-sphi * h[0] + cphi * h[2]) / det]
    } else {
        [0.0, h[1], -sphi * h[0] + cphi * h[2]]
    };
    let theta = wrap360(b[2].atan2(b[1]).to_degrees());
    Some([e.len3, e.len1, e.len2, phi, psi, theta])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse() {
        let mut a = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let orig = a.clone();
        invert(&mut a, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let p: f64 = (0..3).map(|k| orig[i * 3 + k] * a[k * 3 + j]).sum();
                assert!((p - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
        let mut s = vec![1.0, 2.0, 2.0, 4.0];
        assert!(matches!(invert(&mut s, 2), Err(NllError::SingularMatrix)));
        let mut z = vec![0.0; 4];
        assert!(invert(&mut z, 2).is_err());
        let mut p = vec![0.0, 1.0, 1.0, 0.0];
        invert(&mut p, 2).unwrap();
        assert_eq!(p, vec![0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn ellipsoid_of_oracle_covariance() {
        // STATISTICS line of the reference NLLoc run (run1).
        let cov = [
            [0.654716, 0.408886, 0.265002],
            [0.408886, 0.37671, 0.779921],
            [0.265002, 0.779921, 11.6031],
        ];
        let e = error_ellipsoid(&cov, DELTA_CHI_SQR_68_3);
        assert!((e.az1 - 146.273).abs() < 1e-2, "{e:?}");
        assert!((e.dip1 - 2.48841).abs() < 1e-3);
        assert!((e.len1 - 0.471526).abs() < 1e-5);
        assert!((e.az2 - 236.425).abs() < 1e-2);
        assert!((e.dip2 - 3.48874).abs() < 1e-3);
        assert!((e.len2 - 1.78907).abs() < 1e-5);
        assert!((e.len3 - 6.416922).abs() < 1e-5);
        let h = horizontal_ellipse(&cov, DELTA_CHI_SQR_68_2);
        assert!((h.len1 - 0.43914).abs() < 1e-4, "{h:?}");
        assert!((h.len2 - 1.47629).abs() < 1e-4);
        let az_max = (h.az1 + 90.0) % 180.0;
        assert!((az_max - 54.3879).abs() < 1e-2);
        // The original's (legacy) Tait-Bryan rotation reproduces its
        // printed QML_ConfidenceEllipsoid line.
        let q = qml_confidence_ellipsoid(&e, true).unwrap();
        assert!((q[3] - 85.7129).abs() < 1e-2, "{q:?}");
        assert!((q[4] - 20.8415).abs() < 1e-2);
        // rotation depends on the arbitrary axis signs; check modulo 180
        let r = (q[5] - 324.188).rem_euclid(180.0);
        assert!(r.min(180.0 - r) < 1e-2, "{q:?}");
        assert!(qml_confidence_ellipsoid(&Ellipsoid::NULL, false).is_none());
        let p45 = Ellipsoid { dip3: 45.0, ..e };
        assert!(qml_confidence_ellipsoid(&p45, true).is_none());
        let zero = [[0.0; 3]; 3];
        assert!(error_ellipsoid(&zero, 3.53).is_null());
        assert!(horizontal_ellipse(&zero, 2.3).len1.is_nan());
        let nan = [[f64::NAN; 3]; 3];
        assert!(error_ellipsoid(&nan, 3.53).is_null());
        assert!(horizontal_ellipse(&nan, 2.3).len1.is_nan());
    }

    /// Axes built from known Tait-Bryan angles give those angles back,
    /// including the 45 degree plunge where the original fails.
    #[test]
    fn qml_rotation_round_trip() {
        let rot = |a: f64, b: f64, c: f64| {
            let (ca, sa) = (a.to_radians().cos(), a.to_radians().sin());
            let (cb, sb) = (b.to_radians().cos(), b.to_radians().sin());
            let (cc, sc) = (c.to_radians().cos(), c.to_radians().sin());
            // R = Rz(a) Ry(b) Rx(c); columns are the body axes
            let rz = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]];
            let ry = [[cb, 0.0, -sb], [0.0, 1.0, 0.0], [sb, 0.0, cb]];
            let rx = [[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]];
            let mul = |p: [[f64; 3]; 3], q: [[f64; 3]; 3]| {
                let mut r = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        r[i][j] = (0..3).map(|k| p[i][k] * q[k][j]).sum();
                    }
                }
                r
            };
            mul(rz, mul(ry, rx))
        };
        let angles = |v: [f64; 3]| {
            (
                v[1].atan2(v[0]).to_degrees().rem_euclid(360.0),
                v[2].clamp(-1.0, 1.0).asin().to_degrees(),
            )
        };
        for (psi, phi, theta) in [
            (30.0, 45.0, 20.0),
            (200.0, 10.0, 300.0),
            (90.0, 70.0, 135.0),
        ] {
            let r = rot(psi, phi, theta);
            let col = |j: usize| [r[0][j], r[1][j], r[2][j]];
            let (az3, dip3) = angles(col(0));
            let (az1, dip1) = angles(col(1));
            let (az2, dip2) = angles(col(2));
            let e = Ellipsoid {
                az1,
                dip1,
                len1: 1.0,
                az2,
                dip2,
                len2: 2.0,
                len3: 3.0,
                az3,
                dip3,
            };
            let q = qml_confidence_ellipsoid(&e, false).unwrap();
            assert!(
                (q[3] - phi).abs() < 1e-9 && (q[4] - psi).abs() < 1e-9,
                "{q:?}"
            );
            assert!((q[5] - theta).abs() < 1e-9, "theta {} vs {theta}", q[5]);
            assert_eq!(&q[..3], &[3.0, 1.0, 2.0]);
        }
    }

    #[test]
    fn sample_statistics() {
        let s = [[0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 4.0, 1.0]];
        let m = sample_mean(&s);
        assert_eq!(m, [1.0, 1.0, 2.0]);
        let c = sample_covariance(&s, m);
        assert_eq!(c[0][0], 1.0);
        assert_eq!(c[2][2], 4.0);
        assert_eq!(c[0][2], 2.0);
        assert_eq!(c[2][0], 2.0);
    }
}
