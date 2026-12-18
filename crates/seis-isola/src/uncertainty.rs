//! Uncertainty: posterior samples over the space-time grid (Vackář et
//! al., 2017, eqs. 5-7), Bayesian-bootstrap station weights (BaBoo;
//! Zahradník & Sokos, 2026) and the selection of the best cells.

use rayon::prelude::*;
use seis_core::rng::Rng;

use crate::basis::tensor;
use crate::linalg::{M6, back};

/// Random streams of the posterior start here (bootstrap replicate `r`
/// uses stream `r`).
pub const POSTERIOR_STREAM: u64 = 1 << 40;

/// The random stream of the posterior's allocation of samples to cells.
pub const ALLOCATION_STREAM: u64 = 1 << 41;

/// One solution kept by a bootstrap or jackknife replicate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Trial source index.
    pub point: usize,
    /// Time shift index.
    pub shift: usize,
    /// Coefficients.
    pub a: [f64; 6],
    /// Correlation.
    pub correlation: f64,
    /// Variance reduction.
    pub variance_reduction: f64,
}

/// Candidates ordered by variance reduction (descending), then point
/// and shift; NaN last.
pub fn rank(c: &mut [Candidate]) {
    let key = |c: &Candidate| {
        if c.variance_reduction.is_nan() {
            f64::NEG_INFINITY
        } else {
            c.variance_reduction
        }
    };
    c.sort_by(|x, y| {
        key(y)
            .total_cmp(&key(x))
            .then(x.point.cmp(&y.point))
            .then(x.shift.cmp(&y.shift))
    });
}

/// BaBoo's station weights of replicate `r`: a flat Dirichlet sample
/// over the `used` stations, squared (it multiplies data and elementary
/// seismograms alike); zero for the others.
#[must_use]
pub fn bootstrap_weights(seed: u64, r: u64, used: &[bool]) -> Vec<f64> {
    let mut rng = Rng::for_stream(seed, r);
    let g: Vec<f64> = used
        .iter()
        .map(|&u| if u { -(1.0 - rng.uniform()).ln() } else { 0.0 })
        .collect();
    let total: f64 = g.iter().sum();
    g.iter().map(|v| (v / total) * (v / total)).collect()
}

/// Sample counts of `n` draws among cells of log weights `lw` by
/// systematic resampling: `n` evenly spaced points from one random offset
/// (stream `ALLOCATION_STREAM` of `seed`) over the cumulative
/// probabilities. Each cell gets `n p` rounded down or up, `n p` on
/// average, whatever its index. `None` if no weight is finite. Also the
/// normalized probabilities.
#[must_use]
pub fn allocate(lw: &[f64], n: usize, seed: u64) -> Option<(Vec<usize>, Vec<f64>)> {
    let top = lw
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return None;
    }
    let w: Vec<f64> = lw
        .iter()
        .map(|v| if v.is_finite() { (v - top).exp() } else { 0.0 })
        .collect();
    let total: f64 = w.iter().sum();
    let p: Vec<f64> = w.iter().map(|v| v / total).collect();
    let offset = Rng::for_stream(seed, ALLOCATION_STREAM).uniform();
    let mut counts = vec![0; p.len()];
    // the points (offset + j) / n, j = 0..n, in the cumulative probability
    let mut cumulative = 0.0;
    let mut j = 0;
    let last = p.iter().rposition(|v| *v > 0.0).expect("a positive weight");
    for (i, v) in p.iter().enumerate() {
        cumulative += v * n as f64;
        if i == last {
            // round-off: the remaining points are the last cell's
            counts[i] = n - j;
            break;
        }
        while j < n && offset + (j as f64) < cumulative {
            counts[i] += 1;
            j += 1;
        }
    }
    Some((counts, p))
}

/// Pack the Cholesky factor's lower triangle.
#[must_use]
pub fn pack(l: &M6) -> [f64; 21] {
    let mut out = [0.0; 21];
    let mut i = 0;
    for r in 0..6 {
        for c in 0..=r {
            out[i] = l[r * 6 + c];
            i += 1;
        }
    }
    out
}

fn unpack(p: &[f64; 21]) -> M6 {
    let mut l = [0.0; 36];
    let mut i = 0;
    for r in 0..6 {
        for c in 0..=r {
            l[r * 6 + c] = p[i];
            i += 1;
        }
    }
    l
}

/// Posterior samples: `counts[c]` draws of `N(a[c], scale (L L^T)^-1)`
/// per cell `c` (`k` coefficients, the rest zero), as tensors, in cell
/// order; with each sample's cell.
#[must_use]
pub fn sample(
    counts: &[usize],
    a: &[[f64; 6]],
    factors: &[[f64; 21]],
    k: usize,
    scale: f64,
    seed: u64,
) -> (Vec<usize>, Vec<[f64; 6]>) {
    let root = scale.sqrt();
    let per: Vec<(usize, Vec<[f64; 6]>)> = counts
        .par_iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(c, &n)| {
            let mut rng = Rng::for_stream(seed, POSTERIOR_STREAM + c as u64);
            let l = unpack(&factors[c]);
            let draws = (0..n)
                .map(|_| {
                    let mut z = [0.0; 6];
                    for v in z.iter_mut().take(k) {
                        *v = rng.normal();
                    }
                    back(&l, k, &mut z);
                    let x: [f64; 6] = std::array::from_fn(|i| a[c][i] + root * z[i]);
                    tensor(&x)
                })
                .collect();
            (c, draws)
        })
        .collect();
    let mut cells = Vec::new();
    let mut out = Vec::new();
    for (c, draws) in per {
        cells.extend(std::iter::repeat_n(c, draws.len()));
        out.extend(draws);
    }
    (cells, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::cholesky;
    use approx::assert_abs_diff_eq;

    #[test]
    fn allocation() {
        let (counts, p) = allocate(&[0.0, 0.0, f64::NEG_INFINITY, (2.0f64).ln()], 10, 3).unwrap();
        assert_eq!(counts.iter().sum::<usize>(), 10);
        assert_abs_diff_eq!(p[3], 0.5, epsilon = 1e-12);
        assert_eq!(counts[2], 0);
        assert_eq!(counts[3], 5);
        assert!(counts[0] + counts[1] == 5 && (2..=3).contains(&counts[0]));
        assert!(allocate(&[f64::NEG_INFINITY, f64::NAN], 5, 3).is_none());
        let (zero, _) = allocate(&[1.0], 0, 3).unwrap();
        assert_eq!(zero, vec![0]);
        // twenty equal cells, ten samples: every other cell, which half
        // depends on the seed, not on the cells' order
        let flat = vec![0.0; 20];
        let mut starts = std::collections::BTreeSet::new();
        for seed in 0..40 {
            let (counts, _) = allocate(&flat, 10, seed).unwrap();
            assert_eq!(counts.iter().sum::<usize>(), 10);
            assert!(counts.iter().all(|c| *c <= 1));
            let first = counts.iter().position(|c| *c == 1).unwrap();
            assert!(first < 2);
            assert!((first..20).step_by(2).all(|i| counts[i] == 1));
            starts.insert(first);
        }
        assert_eq!(starts.len(), 2);
        // n p rounded down or up, the sum exact
        let lw: Vec<f64> = (0..7).map(|i| (1.0 + i as f64).ln()).collect();
        let (counts, p) = allocate(&lw, 101, 5).unwrap();
        assert_eq!(counts.iter().sum::<usize>(), 101);
        for (c, v) in counts.iter().zip(&p) {
            let x = v * 101.0;
            assert!(*c as f64 >= x.floor() && *c as f64 <= x.ceil(), "{c} {x}");
        }
    }

    #[test]
    fn weights() {
        let w = bootstrap_weights(7, 3, &[true, false, true, true]);
        assert_eq!(w[1], 0.0);
        let roots: f64 = w.iter().map(|v| v.sqrt()).sum();
        assert_abs_diff_eq!(roots, 1.0, epsilon = 1e-12);
        assert_eq!(w, bootstrap_weights(7, 3, &[true, false, true, true]));
        assert_ne!(w, bootstrap_weights(7, 4, &[true, false, true, true]));
    }

    #[test]
    fn ranking() {
        let c = |p, vr| Candidate {
            point: p,
            shift: 0,
            a: [0.0; 6],
            correlation: 0.0,
            variance_reduction: vr,
        };
        let mut v = vec![c(0, 0.1), c(1, f64::NAN), c(2, 0.5), c(3, 0.5)];
        rank(&mut v);
        assert_eq!(
            v.iter().map(|c| c.point).collect::<Vec<_>>(),
            vec![2, 3, 0, 1]
        );
    }

    #[test]
    fn samples_have_the_covariance() {
        // Gram diag(4, 1): Cm = scale * diag(1/4, 1)
        let mut g = [0.0; 36];
        g[0] = 4.0;
        g[7] = 1.0;
        let l = cholesky(&g, 2).unwrap();
        let p = pack(&l);
        assert_eq!(unpack(&p), l);
        let a = [[1.0, 2.0, 0.0, 0.0, 0.0, 0.0]];
        let (cells, s) = sample(&[20000], &a, &[p], 2, 9.0, 1);
        assert_eq!(cells.len(), 20000);
        assert!(cells.iter().all(|c| *c == 0));
        // a1 = -Mtp, a2 = Mrt
        let x: Vec<f64> = s.iter().map(|m| -m[5]).collect();
        let y: Vec<f64> = s.iter().map(|m| m[3]).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let var = |v: &[f64]| {
            let m = mean(v);
            v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
        };
        assert_abs_diff_eq!(mean(&x), 1.0, epsilon = 0.05);
        assert_abs_diff_eq!(mean(&y), 2.0, epsilon = 0.1);
        assert_abs_diff_eq!(var(&x), 9.0 / 4.0, epsilon = 0.1);
        assert_abs_diff_eq!(var(&y), 9.0, epsilon = 0.4);
        // the coefficients not solved for stay zero
        assert!(s.iter().all(|m| m[0] == 0.0));
    }
}
