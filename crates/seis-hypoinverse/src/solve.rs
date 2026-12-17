//! Singular value decomposition and the inversion step (`hysol.for`,
//! `hysvd.f`).

/// Thin SVD `A = U S V^T` of an `m x n` matrix (`m >= n`, `n <= 4`), stored
/// as rows of 4 (columns from `n` on are ignored).
pub(crate) struct Svd {
    /// Singular values in decreasing order (the first `n`).
    pub s: [f64; 4],
    /// `n x n` right singular vectors, column `j` is `v[i][j]`.
    pub v: [[f64; 4]; 4],
    /// `m x n` left singular vectors (columns with zero singular value are 0).
    pub u: Vec<[f64; 4]>,
}

/// One-sided Jacobi (Hestenes) SVD. Deterministic and accurate for the small
/// column counts used here (at most 4).
pub(crate) fn svd(a: &[[f64; 4]], n: usize) -> Svd {
    assert!(n <= 4);
    let mut w: Vec<[f64; 4]> = a.to_vec();
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate().take(n) {
        row[i] = 1.0;
    }
    for _sweep in 0..80 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for row in &w {
                    alpha += row[p] * row[p];
                    beta += row[q] * row[q];
                    gamma += row[p] * row[q];
                }
                if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for row in w.iter_mut().chain(v[..n].iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut norms = [0.0; 4];
    for (j, nj) in norms.iter_mut().enumerate().take(n) {
        *nj = w.iter().map(|row| row[j] * row[j]).sum::<f64>().sqrt();
    }
    let mut order = [0usize, 1, 2, 3];
    order[..n].sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));
    let mut s = [0.0; 4];
    let mut vv = [[0.0; 4]; 4];
    for k in 0..n {
        s[k] = norms[order[k]];
        for i in 0..n {
            vv[i][k] = v[i][order[k]];
        }
    }
    for row in w.iter_mut() {
        let old = *row;
        *row = [0.0; 4];
        for k in 0..n {
            let j = order[k];
            row[k] = if norms[j] > 0.0 {
                old[j] / norms[j]
            } else {
                0.0
            };
        }
    }
    Svd { s, v: vv, u: w }
}

/// Error estimates of a solution (the `done` branch of `hysol`).
pub(crate) struct Errors {
    pub covariance: [[f64; 4]; 4],
    /// Principal standard errors (km), decreasing.
    pub axis_length: [f64; 3],
    /// Azimuth (degrees) of each principal error.
    pub axis_azimuth: [f64; 3],
    /// Dip (degrees, positive down) of each principal error.
    pub axis_dip: [f64; 3],
    pub erh: f64,
    pub erz: f64,
}

/// Result of one inversion.
pub(crate) struct Step {
    /// Adjustment: origin time (s), north, east and down (km).
    pub y: [f64; 4],
    /// Number of singular values above the cutoff.
    pub nfree: usize,
    pub singular_values: [f64; 4],
    /// Diagonal of `U U^T` for each reading.
    pub importance: Vec<f64>,
    pub errors: Option<Errors>,
}

/// Parameters of [`hysol`].
pub(crate) struct SolveParams {
    pub eigtol: f64,
    pub damp: f64,
    /// Whether to compute importances and error estimates.
    pub final_step: bool,
    /// Variance of the arrival times, `ERR^2 + ERC * RMS^2`.
    pub sigma_sq: f64,
}

/// Invert the weighted derivative matrix `a` (`m x n`) for the adjustment
/// that best fits the weighted residuals `rhs`.
/// The azimuth (degrees clockwise from north, in [0, 360)) and dip (degrees
/// down from the horizontal, in [0, 90]) of an error-ellipsoid axis with
/// north, east and down components `vn`, `ve`, `vz`: turned to point down;
/// a vertical axis has azimuth 0. The original (`hysol.for`) can give 360.
fn axis_direction(vn: f64, ve: f64, vz: f64) -> (f64, f64) {
    let horiz = (vn * vn + ve * ve).sqrt();
    if horiz == 0.0 {
        return (0.0, 90.0);
    }
    let mut az = ve.atan2(vn).to_degrees();
    let mut dip = vz.atan2(horiz).to_degrees();
    if dip < 0.0 {
        dip = -dip;
        az += 180.0;
    }
    if az < 0.0 {
        az += 360.0;
    }
    if az >= 360.0 {
        az -= 360.0;
    }
    (az, dip)
}

pub(crate) fn hysol(a: &[[f64; 4]], rhs: &[f64], n: usize, p: &SolveParams) -> Step {
    let dec = svd(a, n);
    let mut singular_values = [0.0; 4];
    singular_values[..n].copy_from_slice(&dec.s[..n]);
    let nfree = dec.s[..n].iter().filter(|&&s| s > p.eigtol).count();
    let mut utr = [0.0; 4];
    for (j, x) in utr.iter_mut().enumerate().take(n) {
        *x = dec.u.iter().zip(rhs).map(|(row, r)| row[j] * r).sum();
    }
    let mut y = [0.0; 4];
    for (i, yi) in y.iter_mut().enumerate().take(n) {
        for j in 0..nfree {
            *yi += dec.v[i][j] * utr[j] / (dec.s[j] + 0.006);
        }
        *yi *= p.damp;
    }
    if !p.final_step {
        return Step {
            y,
            nfree,
            singular_values,
            importance: Vec::new(),
            errors: None,
        };
    }
    let importance = dec
        .u
        .iter()
        .map(|row| row[..n].iter().map(|x| x * x).sum())
        .collect();
    let tol_sq = p.eigtol * p.eigtol;
    let mut cov = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let c = if i >= n || j >= n {
                if i == j { 999.0 } else { 0.0 }
            } else {
                p.sigma_sq
                    * (0..n)
                        .map(|l| dec.v[i][l] * dec.v[j][l] / (dec.s[l] * dec.s[l] + tol_sq))
                        .sum::<f64>()
            };
            cov[i][j] = c;
            cov[j][i] = c;
        }
    }
    let spatial: Vec<[f64; 4]> = (1..4)
        .map(|i| [cov[i][1], cov[i][2], cov[i][3], 0.0])
        .collect();
    let ell = svd(&spatial, 3);
    let mut errors = Errors {
        covariance: cov,
        axis_length: [0.0; 3],
        axis_azimuth: [0.0; 3],
        axis_dip: [0.0; 3],
        erh: 0.0,
        erz: 0.0,
    };
    for k in 0..3 {
        let len = ell.s[k].sqrt().min(99.0);
        let (vn, ve, vz) = (ell.v[0][k], ell.v[1][k], ell.v[2][k]);
        let horiz = (vn * vn + ve * ve).sqrt();
        errors.axis_length[k] = len;
        errors.erh = errors.erh.max(len * horiz);
        errors.erz = errors.erz.max(len * vz.abs());
        (errors.axis_azimuth[k], errors.axis_dip[k]) = axis_direction(vn, ve, vz);
    }
    errors.erh = errors.erh.min(99.0);
    errors.erz = errors.erz.min(99.0);
    Step {
        y,
        nfree,
        singular_values,
        importance,
        errors: Some(errors),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruct(d: &Svd, n: usize, i: usize, j: usize) -> f64 {
        (0..n).map(|k| d.u[i][k] * d.s[k] * d.v[j][k]).sum()
    }

    fn rows(a: &[Vec<f64>]) -> Vec<[f64; 4]> {
        a.iter()
            .map(|r| {
                let mut x = [0.0; 4];
                x[..r.len()].copy_from_slice(r);
                x
            })
            .collect()
    }

    #[test]
    fn svd_reconstructs_and_sorts() {
        let a = vec![
            vec![1.0, 2.0, 0.5, -1.0],
            vec![0.0, 1.0, 3.0, 2.0],
            vec![4.0, -1.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![2.0, 0.0, -2.0, 0.5],
        ];
        let d = svd(&rows(&a), 4);
        for w in d.s.windows(2) {
            assert!(w[0] >= w[1]);
        }
        for (i, row) in a.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                assert!((reconstruct(&d, 4, i, j) - x).abs() < 1e-12);
            }
        }
        // V is orthonormal.
        for p in 0..4 {
            for q in 0..4 {
                let dot: f64 = (0..4).map(|i| d.v[i][p] * d.v[i][q]).sum();
                assert!((dot - if p == q { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn svd_rank_deficient() {
        let a = vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![3.0, 0.0]];
        let d = svd(&rows(&a), 2);
        assert!((d.s[0] - 14f64.sqrt()).abs() < 1e-12);
        assert_eq!(d.s[1], 0.0);
        assert!(d.u.iter().all(|row| row[1] == 0.0));
    }

    #[test]
    fn axis_directions() {
        assert_eq!(axis_direction(0.0, 0.0, 1.0), (0.0, 90.0));
        assert_eq!(axis_direction(1.0, 0.0, 0.0), (0.0, 0.0));
        assert_eq!(axis_direction(0.0, 1.0, 1.0), (90.0, 45.0));
        // An upward axis turned down: due south up is due north down, 0
        // rather than the original's 360.
        assert_eq!(axis_direction(-1.0, 0.0, -1.0), (0.0, 45.0));
        assert_eq!(axis_direction(0.0, -1.0, -1.0), (90.0, 45.0));
        assert_eq!(axis_direction(0.0, -1.0, 0.0), (270.0, 0.0));
    }

    #[test]
    fn hysol_solves_least_squares() {
        // Exact data: y = A x with x = (0.5, 1, -2).
        let a = vec![
            vec![1.0, 0.3, 0.2],
            vec![1.0, -0.4, 0.1],
            vec![1.0, 0.1, -0.5],
            vec![1.0, 0.25, 0.4],
            vec![1.0, -0.2, -0.3],
        ];
        let x = [0.5, 1.0, -2.0];
        let rhs: Vec<f64> = a
            .iter()
            .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
            .collect();
        let p = SolveParams {
            eigtol: 0.0,
            damp: 1.0,
            final_step: true,
            sigma_sq: 0.01,
        };
        let step = hysol(&rows(&a), &rhs, 3, &p);
        assert_eq!(step.nfree, 3);
        // The 0.006 damping of hysol biases the step slightly.
        for k in 0..3 {
            assert!((step.y[k] - x[k]).abs() < 0.05, "{:?}", step.y);
        }
        assert_eq!(step.y[3], 0.0);
        let e = step.errors.unwrap();
        // Depth is not solved for: its variance is the 999 placeholder.
        assert_eq!(e.covariance[3][3], 999.0);
        assert!((e.erz - 999f64.sqrt()).abs() < 1e-9);
        let imp: f64 = step.importance.iter().sum();
        assert!((imp - 3.0).abs() < 1e-9);
    }
}
