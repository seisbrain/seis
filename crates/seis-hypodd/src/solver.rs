//! The double-difference system: its matrix for LSQR ([`seis_core::lsqr`]),
//! stored by its factors, and a dense SVD solver.
//!
//! All reductions run in a fixed order, so results do not depend on the
//! number of rayon threads.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use seis_core::lsqr::{LinearOperator, NORM_CHUNK, SparseMatrix, chunk_norm, combine_chunks};

use crate::data::index32;
use crate::error::{Error, Result};

/// Rows per chunk of parallel dense work; fixed so that results do not
/// depend on the thread count.
const CHUNK: usize = 2048;

/// The scaled double-difference matrix, stored by its factors: row i is
/// w_i [s_r1, 1] at the four columns of event 1 and -w_i [s_r2, 1] at
/// those of event 2 (s: the slowness vector of a ray), each column then
/// multiplied by its scale. Entries are formed on the fly with the same
/// floating-point operations as an explicit matrix would hold.
pub(crate) struct DdSystem {
    ncols: usize,
    w: Vec<f64>,
    ray: Vec<[u32; 2]>,
    col: Vec<[u32; 2]>,
    slow: Vec<[f64; 3]>,
    scale: Vec<f64>,
    /// The entries of each event (its 4 columns), by row: `tent[tptr[e]..
    /// tptr[e + 1]]`.
    tptr: Vec<usize>,
    tent: Vec<TEntry>,
    /// Events per parallel task over the transpose, so that a task holds
    /// about [`NORM_CHUNK`] entries.
    events_per_task: usize,
}

/// An entry of the transpose, self-contained so that A^T u reads it
/// sequentially: the signed row weight (w for event 1, -w for event 2),
/// the row and the ray.
#[derive(Clone, Copy, Debug)]
struct TEntry {
    w: f64,
    row: u32,
    ray: u32,
}

impl TEntry {
    /// The four unscaled entries: w [s_ray, 1].
    #[inline(always)]
    fn raw(&self, slow: &[[f64; 3]]) -> [f64; 4] {
        let s = &slow[self.ray as usize];
        [self.w * s[0], self.w * s[1], self.w * s[2], self.w]
    }
}

impl DdSystem {
    /// Rows (weight, (ray 1, ray 2), (first column of event 1, of event
    /// 2)); `slow`: slowness vectors of the rays. Column scales are 1.
    pub(crate) fn new(
        ncols: usize,
        rows: &[(f64, [u32; 2], [u32; 2])],
        slow: Vec<[f64; 3]>,
    ) -> Self {
        // The table limits keep the row count far below 2^32.
        let nev = ncols / 4;
        let mut count = vec![0usize; nev + 1];
        for r in rows {
            count[r.2[0] as usize / 4 + 1] += 1;
            count[r.2[1] as usize / 4 + 1] += 1;
        }
        for k in 0..nev {
            count[k + 1] += count[k];
        }
        let tptr = count.clone();
        let mut next = count;
        let empty = TEntry {
            w: 0.0,
            row: 0,
            ray: 0,
        };
        let mut tent = vec![empty; 2 * rows.len()];
        for (i, r) in rows.iter().enumerate() {
            for slot in 0..2 {
                let e = r.2[slot] as usize / 4;
                tent[next[e]] = TEntry {
                    w: if slot == 0 { r.0 } else { -r.0 },
                    row: index32(i),
                    ray: r.1[slot],
                };
                next[e] += 1;
            }
        }
        Self {
            ncols,
            w: rows.iter().map(|r| r.0).collect(),
            ray: rows.iter().map(|r| r.1).collect(),
            col: rows.iter().map(|r| r.2).collect(),
            slow,
            scale: vec![1.0; ncols],
            tptr,
            events_per_task: (NORM_CHUNK * nev).div_ceil(tent.len().max(1)).max(1),
            tent,
        }
    }

    /// The four unscaled entries of row `i` at event slot `slot`, and the
    /// first column.
    #[inline(always)]
    fn raw(&self, i: usize, slot: usize) -> ([f64; 4], usize) {
        let w = if slot == 0 { self.w[i] } else { -self.w[i] };
        let s = &self.slow[self.ray[i][slot] as usize];
        (
            [w * s[0], w * s[1], w * s[2], w],
            self.col[i][slot] as usize,
        )
    }

    #[inline(always)]
    fn scaled(&self, i: usize, slot: usize) -> ([f64; 4], usize) {
        let (v, c) = self.raw(i, slot);
        let sc = &self.scale[c..c + 4];
        ([v[0] * sc[0], v[1] * sc[1], v[2] * sc[2], v[3] * sc[3]], c)
    }

    /// Euclidean norms of the unscaled columns (each summed by row).
    pub(crate) fn column_norms(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.ncols];
        out.par_chunks_mut(4)
            .enumerate()
            .with_min_len(self.events_per_task)
            .for_each(|(e, o)| {
                let mut s = [0.0f64; 4];
                for t in &self.tent[self.tptr[e]..self.tptr[e + 1]] {
                    let v = t.raw(&self.slow);
                    for k in 0..4 {
                        s[k] += v[k] * v[k];
                    }
                }
                for k in 0..4 {
                    o[k] = s[k].sqrt();
                }
            });
        out
    }

    /// Set the column scales.
    pub(crate) fn set_scale(&mut self, scale: Vec<f64>) {
        assert_eq!(scale.len(), self.ncols);
        self.scale = scale;
    }
}

impl LinearOperator for DdSystem {
    fn nrows(&self) -> usize {
        self.w.len()
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn apply_update(&self, x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
        let parts: Vec<(f64, f64)> = y
            .par_chunks_mut(NORM_CHUNK)
            .enumerate()
            .map(|(k, yc)| {
                for (j, yi) in yc.iter_mut().enumerate() {
                    let i = k * NORM_CHUNK + j;
                    let mut s = -0.0f64;
                    for slot in 0..2 {
                        let (v, c) = self.scaled(i, slot);
                        for k in 0..4 {
                            s += v[k] * x[c + k];
                        }
                    }
                    *yi = s - alpha * *yi;
                }
                chunk_norm(yc)
            })
            .collect();
        combine_chunks(&parts)
    }
    fn apply_t_update(&self, u: &[f64], beta: f64, y: &mut [f64]) -> f64 {
        y.par_chunks_mut(4)
            .enumerate()
            .with_min_len(self.events_per_task)
            .map(|(e, yo)| {
                let mut s = [-0.0f64; 4];
                let sc = &self.scale[4 * e..4 * e + 4];
                for t in &self.tent[self.tptr[e]..self.tptr[e + 1]] {
                    let v = t.raw(&self.slow);
                    let ui = u[t.row as usize];
                    for k in 0..4 {
                        s[k] += (v[k] * sc[k]) * ui;
                    }
                }
                let mut m = 0.0f64;
                for k in 0..4 {
                    yo[k] = s[k] - beta * yo[k];
                    m = m.max(yo[k].abs());
                }
                m
            })
            .reduce(|| 0.0, f64::max)
    }
    fn all_finite(&self) -> bool {
        (0..self.w.len())
            .into_par_iter()
            .with_min_len(NORM_CHUNK)
            .all(|i| (0..2).all(|slot| self.scaled(i, slot).0.iter().all(|v| v.is_finite())))
    }
}

/// Result of [`svd_solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvdResult {
    /// Least-squares solution V S^+ U^T b.
    pub x: Vec<f64>,
    /// Singular values, largest first.
    pub singular_values: Vec<f64>,
    /// Diagonal of V S^-2 V^T over the retained singular values (the
    /// unscaled covariance of x).
    pub cov_diag: Vec<f64>,
    /// Number of singular values treated as zero.
    pub rank_deficiency: usize,
    /// Largest over smallest retained singular value (0 if none).
    pub condition: f64,
}

/// Blocks of [`CHUNK`] rows factored concurrently before they are folded
/// into the running triangular factor; fixed so that results do not depend
/// on the thread count, and small so that memory stays bounded.
const GROUP: usize = 4;

/// Upper-triangular factor R (with Q^T b in the last column) of [A | b]
/// by tall-skinny QR. Blocks of rows are factored in parallel, a few at a
/// time, and folded in order into the running factor: R <- qr([R; R_k]).
/// Memory is O(GROUP chunk n + n^2) for n columns, whatever the number of
/// rows.
fn tsqr(a: &SparseMatrix, b: &[f64]) -> DMatrix<f64> {
    let m = a.nrows();
    let nc = a.ncols() + 1;
    let chunk = CHUNK.max(nc);
    let starts: Vec<usize> = (0..m).step_by(chunk).collect();
    let mut r = DMatrix::zeros(0, nc);
    for group in starts.chunks(GROUP) {
        let factors: Vec<DMatrix<f64>> = group
            .par_iter()
            .map(|&s| triangular_factor(dense_rows(a, s, (s + chunk).min(m), b)))
            .collect();
        for f in factors {
            let mut stacked = DMatrix::zeros(r.nrows() + f.nrows(), nc);
            stacked.view_mut((0, 0), (r.nrows(), nc)).copy_from(&r);
            stacked
                .view_mut((r.nrows(), 0), (f.nrows(), nc))
                .copy_from(&f);
            r = triangular_factor(stacked);
        }
    }
    // Square up to nc x nc (rows beyond the data are zero).
    if r.nrows() < nc {
        r = r.resize_vertically(nc, 0.0);
    }
    r
}

/// Rows `a..b` of `m` as a dense matrix, with `rhs` in one more column.
fn dense_rows(m: &SparseMatrix, a: usize, b: usize, rhs: &[f64]) -> DMatrix<f64> {
    let mut out = DMatrix::zeros(b - a, m.ncols() + 1);
    for i in a..b {
        for (c, v) in m.row(i) {
            out[(i - a, c)] += v;
        }
        out[(i - a, m.ncols())] = rhs[i];
    }
    out
}

/// The R factor of the QR decomposition of `m` (min(rows, cols) rows).
fn triangular_factor(m: DMatrix<f64>) -> DMatrix<f64> {
    if m.nrows() == 0 {
        return DMatrix::zeros(0, m.ncols());
    }
    m.qr().r()
}

/// Iterations per column the dense SVD may take before it is declared not
/// to converge (nalgebra's default, 0, never gives up, which badly scaled
/// matrices can turn into an endless loop).
const SVD_MAX_SWEEPS: usize = 1000;

/// Least-squares solution of A x = b by singular value decomposition.
///
/// A = Q R by tall-skinny QR, then R = U S V^T by the dense SVD of
/// nalgebra; singular values at or below `rcond` times the largest are
/// treated as zero.
pub fn svd_solve(a: &SparseMatrix, b: &[f64], rcond: f64) -> Result<SvdResult> {
    let n = a.ncols();
    if b.len() != a.nrows() {
        return Err(Error::Numerical(format!(
            "rhs has length {}, matrix has {} rows",
            b.len(),
            a.nrows()
        )));
    }
    if b.iter().any(|v| !v.is_finite()) || !a.all_finite() {
        return Err(Error::Numerical("non-finite input to the SVD".into()));
    }
    if !(0.0..1.0).contains(&rcond) {
        return Err(Error::Numerical(format!(
            "rcond: must be in [0, 1), got {rcond}"
        )));
    }
    if n == 0 {
        return Ok(SvdResult {
            x: Vec::new(),
            singular_values: Vec::new(),
            cov_diag: Vec::new(),
            rank_deficiency: 0,
            condition: 0.0,
        });
    }
    let r = tsqr(a, b);
    if r.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "the system overflows: matrix or data values too large".into(),
        ));
    }
    // R x = Q^T b is solved as (R / c) x = Q^T b / c, with c = 2^e the
    // power of two at or below the largest |R_ij|: exact, and it keeps the
    // dense SVD's intermediate values from overflowing (on which nalgebra
    // panics). Its singular values are then those of R divided by c. The
    // scaling is done in two halves so that 2^-e itself never overflows.
    const TINY: f64 = 1e-100;
    let big = r.view((0, 0), (n, n)).amax();
    let e = if big > 0.0 {
        big.log2().floor() as i32
    } else {
        0
    };
    let (e1, e2) = (e / 2, e - e / 2);
    let down = |v: f64| v * 2f64.powi(-e1) * 2f64.powi(-e2);
    let up = |v: f64| v * 2f64.powi(e1) * 2f64.powi(e2);
    // Entries below 1e-100 of the largest are set to 0: that changes the
    // singular values by far less than the SVD's own rounding (1e-16 of
    // the largest), and their products would underflow into NaN inside
    // nalgebra, on which it panics.
    let rr = r
        .view((0, 0), (n, n))
        .map(|v| if v.abs() < big * TINY { 0.0 } else { down(v) });
    let qtb = DVector::from_iterator(n, (0..n).map(|i| down(r[(i, n)])));
    if qtb.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "the system overflows: data too large for the matrix".into(),
        ));
    }
    // try_svd returns the singular values sorted, largest first.
    let svd = rr
        .try_svd(true, true, f64::EPSILON, SVD_MAX_SWEEPS * n.max(1))
        .ok_or_else(|| Error::Numerical("SVD did not converge".into()))?;
    let scaled: Vec<f64> = svd.singular_values.iter().copied().collect();
    let x = svd
        .solve(&qtb, scaled[0] * rcond)
        .map_err(|e| Error::Numerical(e.into()))?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("the solution overflows".into()));
    }
    let s: Vec<f64> = scaled.iter().map(|&v| up(v)).collect();
    let cut = s[0] * rcond;
    let vt = svd
        .v_t
        .as_ref()
        .map_or_else(|| DMatrix::zeros(0, n), |v| v.clone());
    let kept = s.iter().take_while(|&&v| v > cut).count();
    let mut cov_diag = vec![0.0; n];
    for k in 0..kept {
        let inv2 = 1.0 / (s[k] * s[k]);
        for (j, c) in cov_diag.iter_mut().enumerate() {
            *c += vt[(k, j)] * vt[(k, j)] * inv2;
        }
    }
    Ok(SvdResult {
        x: x.iter().copied().collect(),
        condition: if kept > 0 { s[0] / s[kept - 1] } else { 0.0 },
        singular_values: s,
        cov_diag,
        rank_deficiency: n - kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;
    use seis_core::lsqr::{Csr, LsqrOptions, lsqr, lsqr_op, par_norm};

    fn random_sparse(m: usize, n: usize, seed: u64) -> (SparseMatrix, Vec<f64>) {
        let mut rng = seis_core::rng::Rng::new(seed);
        let mut a = SparseMatrix::new(n);
        for i in 0..m {
            let mut row = vec![(i % n, 1.0 + rng.uniform())];
            for _ in 0..3 {
                row.push((rng.below(n), rng.normal()));
            }
            a.push_row(&row).unwrap();
        }
        let b = (0..m).map(|_| rng.normal()).collect();
        (a, b)
    }

    /// The matrix-free double-difference operator forms the same entries,
    /// products and norms as the explicit sparse matrix, bit for bit.
    #[test]
    fn dd_system_matches_the_sparse_matrix() {
        let mut rng = seis_core::rng::Rng::new(9);
        let (nev, nray, m) = (7, 20, 3 * NORM_CHUNK / 2);
        let slow: Vec<[f64; 3]> = (0..nray)
            .map(|_| [rng.normal(), rng.normal(), rng.normal()])
            .collect();
        let rows: Vec<(f64, [u32; 2], [u32; 2])> = (0..m)
            .map(|_| {
                let e1 = rng.below(nev);
                let e2 = (e1 + 1 + rng.below(nev - 1)) % nev;
                let r = [rng.below(nray) as u32, rng.below(nray) as u32];
                (0.1 + rng.uniform(), r, [4 * e1 as u32, 4 * e2 as u32])
            })
            .collect();
        let mut g = SparseMatrix::new(4 * nev);
        for &(w, r, c) in &rows {
            let (a, b) = (slow[r[0] as usize], slow[r[1] as usize]);
            let (c1, c2) = (c[0] as usize, c[1] as usize);
            g.push_row(&[
                (c1, w * a[0]),
                (c1 + 1, w * a[1]),
                (c1 + 2, w * a[2]),
                (c1 + 3, w),
                (c2, -w * b[0]),
                (c2 + 1, -w * b[1]),
                (c2 + 2, -w * b[2]),
                (c2 + 3, -w),
            ])
            .unwrap();
        }
        let mut sys = DdSystem::new(4 * nev, &rows, slow);
        let norms = g.column_norms();
        assert_eq!(sys.column_norms(), norms);
        let scale: Vec<f64> = norms.iter().map(|s| 1.0 / s).collect();
        g.scale_columns(&scale);
        sys.set_scale(scale);
        let csr = Csr::new(&g);
        let x: Vec<f64> = (0..4 * nev).map(|_| rng.normal()).collect();
        let u: Vec<f64> = (0..m).map(|_| rng.normal()).collect();
        let (mut y1, mut y2) = (u.clone(), u.clone());
        let n1 = csr.apply_update(&x, 0.7, &mut y1);
        let n2 = sys.apply_update(&x, 0.7, &mut y2);
        assert_eq!((y1.clone(), n1.to_bits()), (y2, n2.to_bits()));
        assert_eq!(n1.to_bits(), par_norm(&y1).to_bits());
        let (mut v1, mut v2) = (x.clone(), x.clone());
        let m1 = csr.apply_t_update(&u, 0.3, &mut v1);
        let m2 = sys.apply_t_update(&u, 0.3, &mut v2);
        assert_eq!((v1, m1.to_bits()), (v2, m2.to_bits()));
        assert!(sys.all_finite() && csr.all_finite());
        let b: Vec<f64> = (0..m).map(|_| rng.normal()).collect();
        let opts = LsqrOptions {
            damp: 0.1,
            ..Default::default()
        };
        let l1 = lsqr(&g, &b, &opts).unwrap();
        let l2 = lsqr_op(&sys, &b, &opts).unwrap();
        assert_eq!(l1, l2);
    }

    #[test]
    fn lsqr_matches_svd_on_well_conditioned_system() {
        let (a, b) = random_sparse(60, 12, 3);
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        let s = svd_solve(&a, &b, 1e-12).unwrap();
        for k in 0..12 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-8);
        }
        assert_eq!(s.rank_deficiency, 0);
        let cond = s.singular_values[0] / s.singular_values[11];
        assert!(
            l.acond > 0.5 && l.acond < 20.0 * cond,
            "{} {}",
            l.acond,
            cond
        );
        // Standard errors match sqrt(cov_ii) s.
        let r: Vec<f64> = a.matvec(&s.x).iter().zip(&b).map(|(p, q)| q - p).collect();
        let s2 = r.iter().map(|v| v * v).sum::<f64>() / 48.0;
        for k in 0..12 {
            assert_abs_diff_eq!(
                l.se[k],
                (s.cov_diag[k] * s2).sqrt(),
                epsilon = 1e-3 * l.se[k]
            );
        }
    }

    #[test]
    fn damped_lsqr_matches_augmented_svd() {
        let (a, b) = random_sparse(40, 10, 9);
        let damp = 0.7;
        let mut aug = a.clone();
        let mut baug = b.clone();
        for k in 0..10 {
            aug.push_row(&[(k, damp)]).unwrap();
            baug.push(0.0);
        }
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                damp,
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        let s = svd_solve(&aug, &baug, 1e-12).unwrap();
        for k in 0..10 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-8);
        }
    }

    #[test]
    fn degenerate_inputs() {
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0)]).unwrap();
        assert!(svd_solve(&a, &[1.0, 2.0], 1e-12).is_err());
        assert!(svd_solve(&a, &[f64::INFINITY], 1e-12).is_err());
        // Rank-deficient: column 1 is empty.
        let s = svd_solve(&a, &[2.0], 1e-12).unwrap();
        assert_eq!(s.rank_deficiency, 1);
        assert_abs_diff_eq!(s.x[0], 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(s.x[1], 0.0);
        let s = svd_solve(&SparseMatrix::new(0), &[], 1e-12).unwrap();
        assert!(s.x.is_empty());
        let mut inf = SparseMatrix::new(1);
        inf.push_row(&[(0, f64::INFINITY)]).unwrap();
        assert!(svd_solve(&inf, &[1.0], 1e-12).is_err());
    }

    #[test]
    fn tsqr_spans_several_chunks() {
        let (a, b) = random_sparse(3 * CHUNK + 17, 8, 5);
        let s = svd_solve(&a, &b, 1e-12).unwrap();
        let l = lsqr(
            &a,
            &b,
            &LsqrOptions {
                atol: 1e-14,
                btol: 1e-14,
                ..Default::default()
            },
        )
        .unwrap();
        for k in 0..8 {
            assert_abs_diff_eq!(l.x[k], s.x[k], epsilon = 1e-9);
        }
    }

    /// Columns 0 and 1 of a 3-column system are nearly parallel: their
    /// small singular value, `eps` relative, is cut or kept by `rcond`.
    fn near_parallel(eps: f64) -> (SparseMatrix, Vec<f64>) {
        let mut a = SparseMatrix::new(3);
        a.push_row(&[(0, 1.0), (1, 1.0), (2, 0.5)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 + eps), (2, -0.5)]).unwrap();
        a.push_row(&[(0, 2.0), (1, 2.0), (2, 1.0)]).unwrap();
        a.push_row(&[(0, -1.0), (1, -1.0 - eps), (2, 2.0)]).unwrap();
        (a, vec![1.0, 2.0, 0.5, -1.0])
    }

    #[test]
    fn rank_cutoff_truncates_small_singular_values() {
        let (a, b) = near_parallel(1e-12);
        // Cut: the minimum-norm solution splits the parallel columns
        // evenly and stays small.
        let cut = svd_solve(&a, &b, 1e-10).unwrap();
        assert_eq!(cut.rank_deficiency, 1);
        assert_abs_diff_eq!(cut.x[0], cut.x[1], epsilon = 1e-6);
        assert!(cut.x.iter().all(|v| v.abs() < 10.0));
        assert!(cut.condition > 1.0 && cut.condition < 1e3);
        assert_eq!(cut.cov_diag.len(), 3);
        assert!(cut.cov_diag.iter().all(|v| *v < 10.0));
        // Kept: the tiny singular value blows the solution up.
        let kept = svd_solve(&a, &b, 1e-14).unwrap();
        assert_eq!(kept.rank_deficiency, 0);
        assert!(kept.x[0].abs() > 1e6, "{:?}", kept.x);
        assert!(kept.condition > 1e10);
        // The smallest singular value lies between the two cutoffs.
        let s = &cut.singular_values;
        assert!(s[2] < 1e-10 * s[0] && s[2] > 1e-14 * s[0]);
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn badly_scaled_systems_end() {
        // Fuzz regression: this system with rcond NaN never returned.
        const T: f64 = f64::MIN_POSITIVE;
        let rows: Vec<Vec<(usize, f64)>> = vec![
            vec![(2, T), (10, 7.25)],
            vec![(6, -2.148e139), (8, 7.25)],
            vec![(2, T), (6, T)],
            vec![(6, T), (10, -9.6)],
            vec![(8, 7.25), (8, 7.25)],
            vec![(6, 1.2e-279), (6, T)],
            vec![(9, 9.98)],
            vec![(3, 10.0), (3, -9.6)],
            vec![(1, 7.25), (8, 5.77)],
            vec![(3, 5.76)],
        ];
        let mut a = SparseMatrix::new(11);
        for r in &rows {
            a.push_row(r).unwrap();
        }
        let b: Vec<f64> = (0..rows.len()).map(|i| 0.1 * i as f64 - 0.4).collect();
        assert!(svd_solve(&a, &b, f64::NAN).is_err());
        assert!(svd_solve(&a, &b, 1.0).is_err());
        // A valid rcond returns, with a solution or an error.
        let _ = svd_solve(&a, &b, 1e-10);
        // Fuzz regression: an entry of 1e139 made nalgebra's SVD panic on
        // a NaN singular value; scaled, it solves.
        let rows: Vec<Vec<(usize, f64)>> = vec![
            vec![],
            vec![],
            vec![(7, -9.76470586372649), (3, 0.0)],
            vec![(3, 0.0)],
            vec![(7, -9.764705882352942)],
            vec![(3, 0.0)],
            vec![(3, 0.0), (3, 0.0), (3, 0.0), (7, 0.0)],
            vec![(0, 0.0)],
            vec![(6, -2.1482046286597442e139), (8, 7.2555123123469585)],
            vec![],
            vec![],
            vec![(9, 9.999935375526533), (3, 9.983455883335196)],
            vec![],
            vec![(9, 5.764503482674366)],
            vec![],
            vec![(0, 1.40780185149233)],
        ];
        let b = [
            0.7254901960784315,
            0.7254901960784315,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.9529178654665402,
            0.7254901960784315,
            0.7254901960784315,
            -0.9602725761850068,
            1.0,
            -0.829779412092124,
            0.7254812744738257,
            0.7254901960784315,
            -1.0,
        ];
        let mut a = SparseMatrix::new(11);
        for r in &rows {
            a.push_row(r).unwrap();
        }
        let s = svd_solve(&a, &b, 0.000024200843885587723).unwrap();
        assert!(s.x.iter().all(|v| v.is_finite()));
        assert!((s.singular_values[0] / 2.1482046286597442e139 - 1.0).abs() < 1e-12);
        // Fuzz regression: a single subnormal entry made the scale 2^-1040
        // overflow to infinity.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(1, 1.70425387447e-313)]).unwrap();
        let s = svd_solve(&a, &[f64::MIN_POSITIVE], 0.0).unwrap();
        assert!((s.x[1] - f64::MIN_POSITIVE / 1.70425387447e-313).abs() < 1e-9);
        assert_eq!(s.singular_values[0], 1.70425387447e-313);
        let err = svd_solve(&a, &[1.0], 0.0).unwrap_err();
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    #[test]
    fn overflowing_systems_are_errors() {
        // Fuzz regression: finite but huge values overflowed the QR to NaN,
        // on which the dense SVD panicked.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, f64::MAX), (1, f64::MAX)]).unwrap();
        a.push_row(&[(0, f64::MAX), (1, 1.0)]).unwrap();
        a.push_row(&[(1, 1.0)]).unwrap();
        let err = svd_solve(&a, &[1.0, 1.0, 1.0], 1e-12).unwrap_err();
        assert!(err.to_string().contains("overflows"), "{err}");
    }

    proptest! {
        #[test]
        fn rank_cutoff_bounds_the_solution(seed in 0u64..500, eps in 1e-13f64..1e-11) {
            // A random well-posed system with one column duplicated up to
            // `eps`: the truncated solution stays bounded by the data.
            let (mut a, b) = random_sparse(30, 5, seed);
            let mut aug = SparseMatrix::new(6);
            for i in 0..a.nrows() {
                let mut row: Vec<(usize, f64)> = a.row(i).collect();
                let v0: f64 = row.iter().filter(|e| e.0 == 0).map(|e| e.1).sum();
                row.push((5, v0 * (1.0 + eps * ((i % 3) as f64 - 1.0))));
                aug.push_row(&row).unwrap();
            }
            a = aug;
            let s = svd_solve(&a, &b, 1e-10).unwrap();
            prop_assert_eq!(s.rank_deficiency, 1);
            let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt();
            let smin = s.singular_values[4];
            let xn = s.x.iter().map(|v| v * v).sum::<f64>().sqrt();
            prop_assert!(xn <= bn / smin * (1.0 + 1e-6), "{} {}", xn, bn / smin);
        }

        #[test]
        fn lsqr_against_svd(seed in 0u64..1000, n in 2usize..10, extra in 5usize..40) {
            let (a, b) = random_sparse(n + extra, n, seed);
            let s = svd_solve(&a, &b, 1e-12).unwrap();
            let cond = s.singular_values[0] / s.singular_values[n - 1];
            prop_assume!(s.rank_deficiency == 0 && cond < 1e3);
            let l = lsqr(&a, &b, &LsqrOptions { atol: 1e-15, btol: 1e-15, iter_lim: 50 * n, ..Default::default() }).unwrap();
            let scale = s.x.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for k in 0..n {
                prop_assert!((l.x[k] - s.x[k]).abs() < 1e-7 * scale * cond);
            }
        }
    }
}
