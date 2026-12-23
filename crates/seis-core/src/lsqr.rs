//! A sparse matrix and LSQR (Paige & Saunders, 1982), for it or any other
//! [`LinearOperator`].
//!
//! All reductions run in a fixed order, so results do not depend on the
//! number of rayon threads.

use rayon::prelude::*;
use thiserror::Error;

/// Why a system cannot be made or solved.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum LsqrError {
    #[error("column {column} out of range ({ncols} columns)")]
    Column { column: usize, ncols: usize },
    #[error("rhs has length {len}, matrix has {nrows} rows")]
    Length { len: usize, nrows: usize },
    #[error("non-finite input to LSQR")]
    NotFinite,
}

type Result<T> = std::result::Result<T, LsqrError>;

/// Sparse matrix in compressed sparse row format.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseMatrix {
    ncols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// Empty matrix with `ncols` columns.
    pub fn new(ncols: usize) -> Self {
        Self {
            ncols,
            indptr: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Append a row given as (column, value) entries.
    pub fn push_row(&mut self, entries: &[(usize, f64)]) -> Result<()> {
        if let Some(&(c, _)) = entries.iter().find(|e| e.0 >= self.ncols) {
            return Err(LsqrError::Column {
                column: c,
                ncols: self.ncols,
            });
        }
        for &(c, v) in entries {
            self.indices.push(c);
            self.values.push(v);
        }
        self.indptr.push(self.indices.len());
        Ok(())
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Entries of row `i`.
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (a, b) = (self.indptr[i], self.indptr[i + 1]);
        self.indices[a..b]
            .iter()
            .copied()
            .zip(self.values[a..b].iter().copied())
    }

    /// y = A x.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.nrows())
            .into_par_iter()
            .with_min_len(256)
            .map(|i| self.row(i).map(|(c, v)| v * x[c]).sum())
            .collect()
    }

    /// Transposed copy (rows of the result are the columns of `self`, each
    /// in increasing row order).
    pub fn transpose(&self) -> SparseMatrix {
        let mut count = vec![0usize; self.ncols + 1];
        for &c in &self.indices {
            count[c + 1] += 1;
        }
        for k in 0..self.ncols {
            count[k + 1] += count[k];
        }
        let indptr = count.clone();
        let mut next = count;
        let mut indices = vec![0; self.indices.len()];
        let mut values = vec![0.0; self.values.len()];
        for i in 0..self.nrows() {
            for (c, v) in self.row(i) {
                indices[next[c]] = i;
                values[next[c]] = v;
                next[c] += 1;
            }
        }
        SparseMatrix {
            ncols: self.nrows(),
            indptr,
            indices,
            values,
        }
    }

    /// Euclidean norm of every column.
    pub fn column_norms(&self) -> Vec<f64> {
        let mut s = vec![0.0; self.ncols];
        for (c, v) in self.indices.iter().zip(&self.values) {
            s[*c] += v * v;
        }
        s.into_iter().map(f64::sqrt).collect()
    }

    /// Multiply column `c` by `scale[c]`.
    pub fn scale_columns(&mut self, scale: &[f64]) {
        for (c, v) in self.indices.iter().zip(self.values.iter_mut()) {
            *v *= scale[*c];
        }
    }

    /// Whether every entry is finite.
    pub fn all_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }
}

/// Euclidean norm, summed in a fixed order, given `scale` = max |x_i|
/// (NaNs ignored).
fn norm_with_max(x: &[f64], scale: f64) -> f64 {
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    x.iter()
        .map(|v| (v / scale) * (v / scale))
        .sum::<f64>()
        .sqrt()
        * scale
}

/// Elements per chunk of the chunked norm ([`chunk_norm`], [`par_norm`]),
/// and rows per parallel task of the LSQR products: fixed, so that results
/// do not depend on the thread count, and large enough that a task is
/// worth scheduling.
pub const NORM_CHUNK: usize = 8192;

/// Largest |x_i| of a chunk and its sum of squares scaled by that maximum,
/// (max, sum (x_i / max)^2), with the division done as a multiplication by
/// the reciprocal when that is finite (not for a subnormal maximum). A
/// NaN anywhere gives (NaN, NaN), also next to an infinity.
pub fn chunk_norm(c: &[f64]) -> (f64, f64) {
    let mc = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if mc == 0.0 || !mc.is_finite() {
        // (max ignores NaNs: look for them.)
        if c.iter().any(|v| v.is_nan()) {
            return (f64::NAN, f64::NAN);
        }
        return (mc, 0.0);
    }
    let inv = 1.0 / mc;
    let sum = if inv.is_finite() {
        c.iter().map(|v| (v * inv) * (v * inv)).sum::<f64>()
    } else {
        c.iter().map(|v| (v / mc) * (v / mc)).sum::<f64>()
    };
    (mc, sum)
}

/// The norm from the [`chunk_norm`]s of consecutive chunks, combined in
/// order; NaN if any chunk holds a NaN.
pub fn combine_chunks(parts: &[(f64, f64)]) -> f64 {
    if parts.iter().any(|p| p.0.is_nan() || p.1.is_nan()) {
        return f64::NAN;
    }
    let big = parts.iter().fold(0.0f64, |m, p| m.max(p.0));
    if big == 0.0 || !big.is_finite() {
        return big;
    }
    let total: f64 = parts
        .iter()
        .map(|&(mc, s)| {
            let r = mc / big;
            s * r * r
        })
        .sum();
    total.sqrt() * big
}

/// Euclidean norm by chunks of [`NORM_CHUNK`] elements, in parallel: each
/// chunk is scaled by its own largest element and the chunks are combined
/// in order, so the result is the same for any thread count.
pub fn par_norm(x: &[f64]) -> f64 {
    let parts: Vec<(f64, f64)> = x.par_chunks(NORM_CHUNK).map(chunk_norm).collect();
    combine_chunks(&parts)
}

/// Why LSQR stopped (the `istop` codes of Paige & Saunders).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsqrStop {
    /// x = 0 is the exact solution (0).
    ZeroSolution,
    /// The system is compatible within `atol`/`btol` (1).
    Compatible,
    /// A least-squares solution within `atol` (2).
    LeastSquares,
    /// The condition estimate exceeded `conlim` (3).
    ConditionLimit,
    /// Compatible to machine precision (4).
    CompatibleMachine,
    /// Least squares to machine precision (5).
    LeastSquaresMachine,
    /// Condition estimate too large for machine precision (6).
    ConditionMachine,
    /// The iteration limit was reached (7).
    IterationLimit,
}

/// LSQR tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsqrOptions {
    /// Damping factor.
    pub damp: f64,
    /// Relative error in A.
    pub atol: f64,
    /// Relative error in b.
    pub btol: f64,
    /// Limit on the condition number estimate.
    pub conlim: f64,
    /// Iteration limit (0 = 4 * number of columns).
    pub iter_lim: usize,
}

impl Default for LsqrOptions {
    fn default() -> Self {
        Self {
            damp: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            conlim: 1e8,
            iter_lim: 0,
        }
    }
}

/// Result of [`lsqr`].
#[derive(Clone, Debug, PartialEq)]
pub struct LsqrResult {
    /// Solution.
    pub x: Vec<f64>,
    /// Stopping reason.
    pub stop: LsqrStop,
    /// Iterations used.
    pub iterations: usize,
    /// Estimate of the Frobenius norm of [A; damp I].
    pub anorm: f64,
    /// Estimate of the condition number of [A; damp I].
    pub acond: f64,
    /// Norm of [b - A x; damp x].
    pub rnorm: f64,
    /// Norm of A^T (b - A x) - damp^2 x.
    pub arnorm: f64,
    /// Norm of x.
    pub xnorm: f64,
    /// Standard error estimates of the components of x.
    pub se: Vec<f64>,
}

/// The products LSQR needs, fused with its vector updates.
pub trait LinearOperator: Sync {
    /// Rows of A.
    fn nrows(&self) -> usize;
    /// Columns of A.
    fn ncols(&self) -> usize;
    /// y <- A x - alpha y; returns the norm of the new y, computed by
    /// chunks of [`NORM_CHUNK`] rows as [`par_norm`] computes it.
    fn apply_update(&self, x: &[f64], alpha: f64, y: &mut [f64]) -> f64;
    /// y <- A^T u - beta y; returns max |y_j|.
    fn apply_t_update(&self, u: &[f64], beta: f64, y: &mut [f64]) -> f64;
    /// Whether every entry of A is finite.
    fn all_finite(&self) -> bool;
}

/// A sparse matrix with its transpose.
pub struct Csr<'a> {
    a: &'a SparseMatrix,
    at: SparseMatrix,
}

impl<'a> Csr<'a> {
    /// `a` and its transpose.
    pub fn new(a: &'a SparseMatrix) -> Self {
        Self {
            a,
            at: a.transpose(),
        }
    }
}

fn csr_update(m: &SparseMatrix, x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
    y.par_iter_mut()
        .enumerate()
        .with_min_len(NORM_CHUNK)
        .map(|(i, yi)| {
            let s: f64 = m.row(i).map(|(c, v)| v * x[c]).sum();
            *yi = s - alpha * *yi;
            yi.abs()
        })
        .reduce(|| 0.0, f64::max)
}

impl LinearOperator for Csr<'_> {
    fn nrows(&self) -> usize {
        self.a.nrows()
    }
    fn ncols(&self) -> usize {
        self.a.ncols()
    }
    fn apply_update(&self, x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
        csr_update(self.a, x, alpha, y);
        par_norm(y)
    }
    fn apply_t_update(&self, u: &[f64], beta: f64, y: &mut [f64]) -> f64 {
        csr_update(&self.at, u, beta, y)
    }
    fn all_finite(&self) -> bool {
        self.a.all_finite()
    }
}

/// Solve min ||A x - b||^2 + damp^2 ||x||^2 by LSQR (Paige & Saunders,
/// 1982, ACM TOMS 8(1), 43-71 and 8(2), 195-209), with their estimates of
/// the norms, the condition number and the standard errors, for a stored
/// sparse matrix.
pub fn lsqr(a: &SparseMatrix, b: &[f64], opts: &LsqrOptions) -> Result<LsqrResult> {
    lsqr_op(&Csr::new(a), b, opts)
}

/// [`lsqr`] on any [`LinearOperator`].
pub fn lsqr_op<A: LinearOperator>(a: &A, b: &[f64], opts: &LsqrOptions) -> Result<LsqrResult> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.len() != m {
        return Err(LsqrError::Length {
            len: b.len(),
            nrows: m,
        });
    }
    if b.iter().any(|v| !v.is_finite()) || !a.all_finite() || !opts.damp.is_finite() {
        return Err(LsqrError::NotFinite);
    }
    let iter_lim = if opts.iter_lim == 0 {
        4 * n.max(1)
    } else {
        opts.iter_lim
    };
    let damp = opts.damp;
    let ctol = if opts.conlim > 0.0 {
        1.0 / opts.conlim
    } else {
        0.0
    };
    let mut x = vec![0.0; n];
    let mut var = vec![0.0; n];

    let mut u = b.to_vec();
    let mut beta = par_norm(&u);
    if beta > 0.0 {
        u.par_iter_mut()
            .with_min_len(NORM_CHUNK)
            .for_each(|v| *v /= beta);
    }
    let mut v = vec![0.0; n];
    let vmax = a.apply_t_update(&u, 0.0, &mut v);
    let mut alpha = norm_with_max(&v, vmax);
    if alpha > 0.0 {
        v.iter_mut().for_each(|e| *e /= alpha);
    }
    let mut w = v.clone();
    let mut rhobar = alpha;
    let mut phibar = beta;
    let bnorm = beta;
    let (mut anorm, mut acond, mut ddnorm, mut res2, mut xnorm, mut xxnorm, mut z) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut cs2, mut sn2) = (-1.0, 0.0);
    let mut rnorm = beta;
    let mut arnorm = alpha * beta;
    let mut stop = LsqrStop::ZeroSolution;
    let mut itn = 0;
    if arnorm == 0.0 {
        return Ok(LsqrResult {
            x,
            stop,
            iterations: 0,
            anorm,
            acond,
            rnorm,
            arnorm,
            xnorm,
            se: vec![0.0; n],
        });
    }
    while itn < iter_lim {
        itn += 1;
        // Bidiagonalization.
        beta = a.apply_update(&v, alpha, &mut u);
        if beta > 0.0 {
            u.par_iter_mut()
                .with_min_len(NORM_CHUNK)
                .for_each(|e| *e /= beta);
            anorm = (anorm * anorm + alpha * alpha + beta * beta + damp * damp).sqrt();
            let vmax = a.apply_t_update(&u, beta, &mut v);
            alpha = norm_with_max(&v, vmax);
            if alpha > 0.0 {
                v.iter_mut().for_each(|e| *e /= alpha);
            }
        }
        // Eliminate the damping parameter.
        let rhobar1 = (rhobar * rhobar + damp * damp).sqrt();
        let cs1 = rhobar / rhobar1;
        let sn1 = damp / rhobar1;
        let psi = sn1 * phibar;
        phibar *= cs1;
        // Plane rotation eliminating the subdiagonal.
        let rho = (rhobar1 * rhobar1 + beta * beta).sqrt();
        let cs = rhobar1 / rho;
        let sn = beta / rho;
        let theta = sn * alpha;
        rhobar = -cs * alpha;
        let phi = cs * phibar;
        phibar *= sn;
        let tau = sn * phi;
        // Update x and w.
        let t1 = phi / rho;
        let t2 = -theta / rho;
        let mut dk2 = 0.0;
        for k in 0..n {
            let dk = w[k] / rho;
            x[k] += t1 * w[k];
            w[k] = v[k] + t2 * w[k];
            dk2 += dk * dk;
            var[k] += dk * dk;
        }
        ddnorm += dk2;
        // Estimate of ||x||.
        let delta = sn2 * rho;
        let gambar = -cs2 * rho;
        let rhs = phi - delta * z;
        let zbar = rhs / gambar;
        xnorm = (xxnorm + zbar * zbar).sqrt();
        let gamma = (gambar * gambar + theta * theta).sqrt();
        cs2 = gambar / gamma;
        sn2 = theta / gamma;
        z = rhs / gamma;
        xxnorm += z * z;
        // Norm and condition estimates.
        acond = anorm * ddnorm.sqrt();
        let res1 = phibar * phibar;
        res2 += psi * psi;
        rnorm = (res1 + res2).sqrt();
        arnorm = alpha * tau.abs();
        // Convergence tests.
        let test1 = rnorm / bnorm;
        let test2 = if anorm * rnorm > 0.0 {
            arnorm / (anorm * rnorm)
        } else {
            0.0
        };
        let test3 = 1.0 / acond;
        let t1 = test1 / (1.0 + anorm * xnorm / bnorm);
        let rtol = opts.btol + opts.atol * anorm * xnorm / bnorm;
        stop = if itn >= iter_lim {
            LsqrStop::IterationLimit
        } else if 1.0 + test3 <= 1.0 {
            LsqrStop::ConditionMachine
        } else if 1.0 + test2 <= 1.0 {
            LsqrStop::LeastSquaresMachine
        } else if 1.0 + t1 <= 1.0 {
            LsqrStop::CompatibleMachine
        } else if test3 <= ctol {
            LsqrStop::ConditionLimit
        } else if test2 <= opts.atol {
            LsqrStop::LeastSquares
        } else if test1 <= rtol {
            LsqrStop::Compatible
        } else {
            LsqrStop::ZeroSolution
        };
        if stop != LsqrStop::ZeroSolution {
            break;
        }
    }
    // Standard errors (Paige & Saunders): se_j = s sqrt(var_j) with
    // s = rnorm / sqrt(dof).
    let dof = if damp > 0.0 {
        m as f64
    } else if m > n {
        (m - n) as f64
    } else {
        1.0
    };
    let s = rnorm / dof.sqrt();
    let se = var.iter().map(|v| s * v.sqrt()).collect();
    Ok(LsqrResult {
        x,
        stop,
        iterations: itn,
        anorm,
        acond,
        rnorm,
        arnorm,
        xnorm,
        se,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use approx::assert_abs_diff_eq;

    fn random_sparse(m: usize, n: usize, seed: u64) -> (SparseMatrix, Vec<f64>) {
        let mut rng = Rng::new(seed);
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

    #[test]
    fn sparse_basics() {
        let mut a = SparseMatrix::new(3);
        a.push_row(&[(0, 1.0), (2, 2.0)]).unwrap();
        a.push_row(&[(1, 3.0)]).unwrap();
        assert!(a.push_row(&[(3, 1.0)]).is_err());
        assert_eq!(a.nrows(), 2);
        assert_eq!(a.matvec(&[1.0, 1.0, 1.0]), vec![3.0, 3.0]);
        let t = a.transpose();
        assert_eq!(t.nrows(), 3);
        assert_eq!(t.matvec(&[1.0, 2.0]), vec![1.0, 6.0, 2.0]);
        assert_eq!(a.column_norms(), vec![1.0, 3.0, 2.0]);
        a.scale_columns(&[2.0, 1.0, 0.5]);
        assert_eq!(a.matvec(&[1.0, 1.0, 1.0]), vec![3.0, 3.0]);
        assert_eq!(par_norm(&[0.0, 0.0]), 0.0);
        assert_abs_diff_eq!(par_norm(&[3.0, 4.0]), 5.0);
        assert_eq!(par_norm(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm_with_max(&[3.0, 4.0], 4.0), 5.0);
        assert_eq!(norm_with_max(&[0.0], 0.0), 0.0);
    }

    /// `f` run on a rayon pool of `threads` threads.
    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    /// The chunked norm: accurate across chunks of very different scales,
    /// and the same for any thread count.
    #[test]
    fn chunked_norm() {
        let mut rng = Rng::new(5);
        let x: Vec<f64> = (0..3 * NORM_CHUNK + 17)
            .map(|i| rng.normal() * if i < NORM_CHUNK { 1e-150 } else { 1e3 })
            .collect();
        let exact = x[NORM_CHUNK..].iter().map(|v| v * v).sum::<f64>().sqrt();
        let n = par_norm(&x);
        assert!((n / exact - 1.0).abs() < 1e-14, "{n} {exact}");
        assert_eq!(in_pool(1, || par_norm(&x)).to_bits(), n.to_bits());
        assert_eq!(in_pool(4, || par_norm(&x)).to_bits(), n.to_bits());
        // A chunk of subnormals (whose maximum has no finite reciprocal)
        // next to one of unit scale.
        let mut z = vec![1e-310; NORM_CHUNK];
        z.push(1.0);
        assert_eq!(in_pool(1, || par_norm(&z)), 1.0);
        assert_eq!(in_pool(4, || par_norm(&z)), 1.0);
        let tiny = par_norm(&[3e-310, 4e-310]);
        assert!((tiny / 5e-310 - 1.0).abs() < 1e-3, "{tiny}");
        // NaNs are not hidden: alone in a chunk, beside an infinity in a
        // chunk, or in a chunk beside an infinite one; on 1 and 4 threads.
        let nan_cases: [&[(usize, f64)]; 4] = [
            &[(5, f64::NAN)],
            &[(NORM_CHUNK + 3, f64::NAN)],
            &[(NORM_CHUNK + 3, f64::NAN), (NORM_CHUNK + 4, f64::INFINITY)],
            &[(3, f64::NAN), (NORM_CHUNK + 3, f64::NEG_INFINITY)],
        ];
        for (k, case) in nan_cases.iter().enumerate() {
            let mut y = x.clone();
            if k == 0 {
                y[..NORM_CHUNK].fill(f64::NAN);
            }
            for &(at, v) in *case {
                y[at] = v;
            }
            assert!(in_pool(1, || par_norm(&y)).is_nan(), "case {k}");
            assert!(in_pool(4, || par_norm(&y)).is_nan(), "case {k}");
        }
        // Infinities give an infinite norm; zeros a zero norm.
        let mut y = x.clone();
        y[NORM_CHUNK + 3] = f64::NEG_INFINITY;
        assert_eq!(par_norm(&y), f64::INFINITY);
        assert_eq!(par_norm(&[0.0; 3]), 0.0);
        assert_eq!(par_norm(&[]), 0.0);
    }

    #[test]
    fn degenerate_inputs() {
        let a = SparseMatrix::new(2);
        let r = lsqr(&a, &[], &LsqrOptions::default()).unwrap();
        assert_eq!(r.stop, LsqrStop::ZeroSolution);
        assert_eq!(r.x, vec![0.0, 0.0]);
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0)]).unwrap();
        assert!(lsqr(&a, &[1.0, 2.0], &LsqrOptions::default()).is_err());
        assert!(lsqr(&a, &[f64::NAN], &LsqrOptions::default()).is_err());
        let mut inf = SparseMatrix::new(1);
        inf.push_row(&[(0, f64::NAN)]).unwrap();
        assert!(lsqr(&inf, &[1.0], &LsqrOptions::default()).is_err());
        // Iteration limit.
        let (a, b) = random_sparse(30, 10, 1);
        let r = lsqr(
            &a,
            &b,
            &LsqrOptions {
                iter_lim: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r.stop, LsqrStop::IterationLimit);
        assert_eq!(r.iterations, 2);
        // Compatible system stops on test 1.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0)]).unwrap();
        a.push_row(&[(1, 2.0)]).unwrap();
        let r = lsqr(&a, &[1.0, 2.0], &LsqrOptions::default()).unwrap();
        assert!(matches!(
            r.stop,
            LsqrStop::Compatible | LsqrStop::CompatibleMachine
        ));
        assert_abs_diff_eq!(r.x[1], 1.0, epsilon = 1e-10);
        // Condition limit.
        let mut a = SparseMatrix::new(2);
        a.push_row(&[(0, 1.0), (1, 1.0)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 + 1e-9)]).unwrap();
        a.push_row(&[(0, 1.0), (1, 1.0 - 1e-9)]).unwrap();
        let r = lsqr(
            &a,
            &[1.0, 0.0, 3.0],
            &LsqrOptions {
                conlim: 10.0,
                atol: 0.0,
                btol: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(
                r.stop,
                LsqrStop::ConditionLimit
                    | LsqrStop::ConditionMachine
                    | LsqrStop::LeastSquaresMachine
                    | LsqrStop::IterationLimit
            ),
            "{:?}",
            r.stop
        );
    }
}
