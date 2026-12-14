//! Least-squares solvers of the double-difference system: a sparse matrix
//! type, LSQR (Paige & Saunders, 1982) and a dense SVD solver.
//!
//! All reductions run in a fixed order, so results do not depend on the
//! number of rayon threads.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::data::index32;
use crate::error::{Error, Result};

/// Rows per chunk of parallel dense work; fixed so that results do not
/// depend on the thread count.
const CHUNK: usize = 2048;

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
            return Err(Error::Numerical(format!(
                "column {c} out of range ({} columns)",
                self.ncols
            )));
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

    /// Dense copy of rows `a..b`.
    fn dense_rows(&self, a: usize, b: usize, extra: Option<&[f64]>) -> DMatrix<f64> {
        let nc = self.ncols + usize::from(extra.is_some());
        let mut m = DMatrix::zeros(b - a, nc);
        for i in a..b {
            for (c, v) in self.row(i) {
                m[(i - a, c)] += v;
            }
            if let Some(rhs) = extra {
                m[(i - a, self.ncols)] = rhs[i];
            }
        }
        m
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
fn chunk_norm(c: &[f64]) -> (f64, f64) {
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
fn combine_chunks(parts: &[(f64, f64)]) -> f64 {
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
fn par_norm(x: &[f64]) -> f64 {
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
struct Csr<'a> {
    a: &'a SparseMatrix,
    at: SparseMatrix,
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
        self.a.values.iter().all(|v| v.is_finite())
    }
}

/// Solve min ||A x - b||^2 + damp^2 ||x||^2 by LSQR (Paige & Saunders,
/// 1982, ACM TOMS 8(1), 43-71 and 8(2), 195-209), with their estimates of
/// the norms, the condition number and the standard errors, for a stored
/// sparse matrix.
///
/// Relocation does not use this entry: it runs [`lsqr_op`] on the
/// matrix-free `DdSystem`. This one serves general matrices: it is the
/// bit-exact oracle of `DdSystem` in the tests, carries the tests of the
/// LSQR algorithm itself, and is the `solvers` fuzz entry.
pub fn lsqr(a: &SparseMatrix, b: &[f64], opts: &LsqrOptions) -> Result<LsqrResult> {
    if b.len() != a.nrows() {
        return Err(Error::Numerical(format!(
            "rhs has length {}, matrix has {} rows",
            b.len(),
            a.nrows()
        )));
    }
    let at = a.transpose();
    lsqr_op(&Csr { a, at }, b, opts)
}

/// [`lsqr`] on any [`LinearOperator`].
pub fn lsqr_op<A: LinearOperator>(a: &A, b: &[f64], opts: &LsqrOptions) -> Result<LsqrResult> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.len() != m {
        return Err(Error::Numerical(format!(
            "rhs has length {}, matrix has {m} rows",
            b.len()
        )));
    }
    if b.iter().any(|v| !v.is_finite()) || !a.all_finite() || !opts.damp.is_finite() {
        return Err(Error::Numerical("non-finite input to LSQR".into()));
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
            .map(|&s| triangular_factor(a.dense_rows(s, (s + chunk).min(m), Some(b))))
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
    if b.iter().any(|v| !v.is_finite()) || a.values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("non-finite input to the SVD".into()));
    }
    if !(0.0..1.0).contains(&rcond) {
        return Err(Error::Numerical(format!(
            "rcond must be in [0, 1), not {rcond}"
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

    fn random_sparse(m: usize, n: usize, seed: u64) -> (SparseMatrix, Vec<f64>) {
        let mut rng = aseis_core::rng::Rng::new(seed);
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

    /// The chunked norm: accurate across chunks of very different scales,
    /// and the same for any thread count.
    /// `f` run on a rayon pool of `threads` threads.
    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    #[test]
    fn chunked_norm() {
        let mut rng = aseis_core::rng::Rng::new(5);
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

    /// The matrix-free double-difference operator forms the same entries,
    /// products and norms as the explicit sparse matrix, bit for bit.
    #[test]
    fn dd_system_matches_the_sparse_matrix() {
        let mut rng = aseis_core::rng::Rng::new(9);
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
        let csr = Csr {
            a: &g,
            at: g.transpose(),
        };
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
