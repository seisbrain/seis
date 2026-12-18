//! Small dense matrices (at most 6 x 6, row major in `[f64; 36]`) and
//! cubic roots.

use nalgebra::{DMatrix, SymmetricEigen};

/// A matrix of the first `k` rows and columns of a 6 x 6 one.
pub type M6 = [f64; 36];

/// The smallest squared distance of a column of a Gram matrix from the
/// span of all the others, relative to its squared norm, that
/// `cholesky` accepts: below it a column is a combination of the others
/// but for a part of 1e-3 of its norm. It is `1 / (A^-1)_ii` of the
/// diagonally scaled Gram matrix, so it also catches dependences that
/// round-off hides from the pivots (each pivot measures the distance
/// from the earlier columns only, and an exact dependence through a
/// chain of nearly dependent columns can leave a pivot near 1e-5).
pub const MIN_PIVOT: f64 = 1e-6;

/// The Cholesky factor `L` (lower, in a 6 x 6 array) of the leading
/// `k x k` block of `a`; `None` unless numerically positive definite:
/// every column farther from the span of the others than `MIN_PIVOT`
/// (relative, squared).
#[must_use]
pub fn cholesky(a: &M6, k: usize) -> Option<M6> {
    let mut l = [0.0; 36];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i * 6 + j];
            for m in 0..j {
                s -= l[i * 6 + m] * l[j * 6 + m];
            }
            if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return None;
                }
                l[i * 6 + i] = s.sqrt();
            } else {
                l[i * 6 + j] = s / l[j * 6 + j];
            }
        }
    }
    // (A^-1)_ii = sum_j (L^-1)_ji^2, column by column of L^-1
    for i in 0..k {
        let mut v = [0.0; 6];
        v[i] = 1.0 / l[i * 6 + i];
        let mut norm = v[i] * v[i];
        for j in i + 1..k {
            let s: f64 = (i..j).map(|m| l[j * 6 + m] * v[m]).sum();
            v[j] = -s / l[j * 6 + j];
            norm += v[j] * v[j];
        }
        let closeness = a[i * 6 + i] * norm * MIN_PIVOT;
        if closeness.is_nan() || closeness >= 1.0 {
            return None;
        }
    }
    Some(l)
}

/// `x` solving `L L^T x = b` in the first `k` entries (the rest zero).
#[must_use]
pub fn solve(l: &M6, k: usize, b: &[f64; 6]) -> [f64; 6] {
    let mut x = [0.0; 6];
    for i in 0..k {
        let mut s = b[i];
        for m in 0..i {
            s -= l[i * 6 + m] * x[m];
        }
        x[i] = s / l[i * 6 + i];
    }
    back(l, k, &mut x);
    x
}

/// `L^-T x` in place in the first `k` entries.
pub fn back(l: &M6, k: usize, x: &mut [f64; 6]) {
    for i in (0..k).rev() {
        let mut s = x[i];
        for m in i + 1..k {
            s -= l[m * 6 + i] * x[m];
        }
        x[i] = s / l[i * 6 + i];
    }
}

/// `ln det` of `L L^T`.
#[must_use]
pub fn log_det(l: &M6, k: usize) -> f64 {
    2.0 * (0..k).map(|i| l[i * 6 + i].ln()).sum::<f64>()
}

/// `x^T A y` over the first `k` entries.
#[must_use]
pub fn form(a: &M6, x: &[f64; 6], y: &[f64; 6], k: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..k {
        for j in 0..k {
            s += x[i] * a[i * 6 + j] * y[j];
        }
    }
    s
}

/// `x . y` over the first `k` entries.
#[must_use]
pub fn dot(x: &[f64; 6], y: &[f64; 6], k: usize) -> f64 {
    (0..k).map(|i| x[i] * y[i]).sum()
}

/// `sqrt(max / min)` of the eigenvalues of the leading `k x k` block of
/// the symmetric `a`: the condition number of the singular values of the
/// weighted elementary seismograms (ISOLA's CN); infinite if singular.
#[must_use]
pub fn condition_number(a: &M6, k: usize) -> f64 {
    let m = DMatrix::from_fn(k, k, |i, j| a[i * 6 + j]);
    let e = SymmetricEigen::new(m).eigenvalues;
    let max = e.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    let min = e.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    if min > 0.0 {
        (max / min).sqrt()
    } else {
        f64::INFINITY
    }
}

/// The real roots of `c[0] + c[1] x + c[2] x^2 + c[3] x^3`, ascending;
/// coefficients below `1e-13` of the largest count as zero. Empty for a
/// constant.
#[must_use]
pub fn cubic_roots(c: [f64; 4]) -> Vec<f64> {
    let scale = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !(scale > 0.0 && c.iter().all(|v| v.is_finite())) {
        return Vec::new();
    }
    let c = c.map(|v| v / scale);
    let tiny = 1e-13;
    let degree = (0..4).rev().find(|&i| c[i].abs() > tiny).unwrap_or(0);
    let p = |x: f64| c[0] + x * (c[1] + x * (c[2] + x * c[3]));
    match degree {
        0 => Vec::new(),
        1 => vec![-c[0] / c[1]],
        2 => {
            let (a, b, q) = (c[2], c[1], c[0]);
            let disc = b * b - 4.0 * a * q;
            if disc < 0.0 {
                return Vec::new();
            }
            let s = -0.5 * (b + b.signum() * disc.sqrt());
            let mut r = if s == 0.0 {
                vec![0.0]
            } else {
                vec![s / a, q / s]
            };
            r.sort_by(f64::total_cmp);
            r
        }
        _ => {
            // monotone pieces between the critical points, each bisected
            let bound = 1.0 + c[..3].iter().fold(0.0f64, |m, v| m.max((v / c[3]).abs()));
            let mut edges = vec![-bound];
            edges.extend(
                cubic_roots([c[1], 2.0 * c[2], 3.0 * c[3], 0.0])
                    .into_iter()
                    .filter(|x| x.abs() < bound),
            );
            edges.push(bound);
            let mut roots: Vec<f64> = Vec::new();
            for w in edges.windows(2) {
                let (mut lo, mut hi) = (w[0], w[1]);
                let (flo, fhi) = (p(lo), p(hi));
                if flo == 0.0 {
                    roots.push(lo);
                    continue;
                }
                if flo.signum() == fhi.signum() {
                    continue;
                }
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    if p(mid).signum() == flo.signum() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                roots.push(0.5 * (lo + hi));
            }
            // no root reaches the bound (Cauchy's)
            roots.dedup();
            roots
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    fn spd() -> M6 {
        let mut a = [0.0; 36];
        for i in 0..6 {
            for j in 0..6 {
                a[i * 6 + j] = 1.0 / (1.0 + (i as f64 - j as f64).abs());
            }
            a[i * 6 + i] += 1.0;
        }
        a
    }

    #[test]
    fn solves_and_conditions() {
        let a = spd();
        for k in [1, 5, 6] {
            let l = cholesky(&a, k).unwrap();
            let b = [1.0, -2.0, 0.5, 3.0, 0.0, 1.5];
            let x = solve(&l, k, &b);
            for i in 0..k {
                let s: f64 = (0..k).map(|j| a[i * 6 + j] * x[j]).sum();
                assert_abs_diff_eq!(s, b[i], epsilon = 1e-12);
            }
            assert!(x[k..].iter().all(|v| *v == 0.0));
            let det = DMatrix::from_fn(k, k, |i, j| a[i * 6 + j]).determinant();
            assert_abs_diff_eq!(log_det(&l, k), det.ln(), epsilon = 1e-12);
            assert!(condition_number(&a, k) >= 1.0);
        }
        let mut sing = a;
        sing[0] = -1.0;
        assert!(cholesky(&sing, 6).is_none());
        // the Gram matrix of three observations of six unknowns: rank 3,
        // positive pivots of round-off only
        let obs = [
            [0.3, -1.1, 0.7, 2.0, 0.1, -0.4],
            [1.3, 0.2, -0.9, 0.5, 1.7, 0.6],
            [-0.8, 0.4, 1.9, -1.2, 0.3, 1.1],
        ];
        let gram: M6 = std::array::from_fn(|i| obs.iter().map(|o| o[i / 6] * o[i % 6]).sum());
        assert!(cholesky(&gram, 3).is_some());
        assert!(cholesky(&gram, 6).is_none());
        // columns e1, e1 + 1e-5 e2 and e2 (the second a combination of the
        // others): round-off pivots 1, 1e-10 and 8e-8, all positive; the
        // second lies within MIN_PIVOT of the others' span. Columns e1,
        // e1 + 1e-2 e2 and (1, 1, 1) are far enough apart.
        let gram3 = |eps: f64, third: [f64; 2]| -> M6 {
            let cols = [[1.0, 0.0], [1.0, eps], third];
            std::array::from_fn(|i| {
                let (r, c) = (i / 6, i % 6);
                if r < 3 && c < 3 {
                    cols[r][0] * cols[c][0] + cols[r][1] * cols[c][1]
                } else {
                    0.0
                }
            })
        };
        assert!(cholesky(&gram3(1e-5, [0.0, 1.0]), 3).is_none());
        assert!(cholesky(&gram3(1e-5, [0.0, 1.0]), 2).is_none());
        let cols3 = [[1.0, 0.0, 0.0], [1.0, 1e-2, 0.0], [1.0, 1.0, 1.0]];
        let ok: M6 = std::array::from_fn(|i| {
            let (r, c) = (i / 6, i % 6);
            if r < 3 && c < 3 {
                (0..3).map(|o| cols3[r][o] * cols3[c][o]).sum()
            } else {
                0.0
            }
        });
        assert!(cholesky(&ok, 3).is_some());
        // a chain: e1, e1 + d e2, e2 + d e3, e3, e4, e5 (the fourth an exact
        // combination): every pivot passes the earlier-columns test (round
        // off leaves the fourth near 1e-5), the span of all others does not
        let d = 0.0015;
        let cols = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, d, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, d, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        let chain: M6 =
            std::array::from_fn(|i| (0..6).map(|o| cols[i / 6][o] * cols[i % 6][o]).sum());
        let mut l = [0.0; 36];
        for i in 0..6 {
            for j in 0..=i {
                let s = chain[i * 6 + j] - (0..j).map(|m| l[i * 6 + m] * l[j * 6 + m]).sum::<f64>();
                if i == j {
                    assert!(s > MIN_PIVOT * chain[i * 7], "pivot {i}: {s}");
                    l[i * 7] = s.sqrt();
                } else {
                    l[i * 6 + j] = s / l[j * 7];
                }
            }
        }
        assert!(cholesky(&chain, 6).is_none());
        let zero = [0.0; 36];
        assert_eq!(condition_number(&zero, 3), f64::INFINITY);
        let id = std::array::from_fn(|i| if i % 7 == 0 { 2.0 } else { 0.0 });
        assert_abs_diff_eq!(condition_number(&id, 6), 1.0);
        let x = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
        assert_abs_diff_eq!(form(&id, &x, &x, 3), 28.0);
        assert_abs_diff_eq!(dot(&x, &x, 2), 5.0);
    }

    #[test]
    fn cubic_cases() {
        assert!(cubic_roots([0.0; 4]).is_empty());
        assert!(cubic_roots([1.0, 0.0, 0.0, 0.0]).is_empty());
        assert_eq!(cubic_roots([2.0, -1.0, 0.0, 0.0]), vec![2.0]);
        assert!(cubic_roots([1.0, 0.0, 1.0, 0.0]).is_empty());
        assert_eq!(cubic_roots([0.0, 0.0, 1.0, 0.0]), vec![0.0]);
        let r = cubic_roots([-6.0, 1.0, 1.0, 0.0]);
        assert_abs_diff_eq!(r[0], -3.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r[1], 2.0, epsilon = 1e-12);
        // (x - 1)(x - 2)(x + 3) = x^3 - 7x + 6
        let r = cubic_roots([6.0, -7.0, 0.0, 1.0]);
        assert_eq!(r.len(), 3);
        for (x, y) in r.iter().zip([-3.0, 1.0, 2.0]) {
            assert_abs_diff_eq!(*x, y, epsilon = 1e-12);
        }
        // a root at a critical point: x^3
        let r = cubic_roots([0.0, 0.0, 0.0, 1.0]);
        assert!(r.iter().all(|x| x.abs() < 1e-12) && !r.is_empty());
        // one real root
        let r = cubic_roots([1.0, 0.0, 0.0, 1.0]);
        assert_eq!(r.len(), 1);
        assert_abs_diff_eq!(r[0], -1.0, epsilon = 1e-12);
        assert!(cubic_roots([f64::NAN, 0.0, 0.0, 1.0]).is_empty());
    }

    proptest! {
        #[test]
        fn cubic_roots_are_roots(
            r in proptest::array::uniform3(-5.0..5.0f64), lead in 0.1..10.0f64,
        ) {
            let [a, b, c] = r;
            let coef = [
                -lead * a * b * c,
                lead * (a * b + a * c + b * c),
                -lead * (a + b + c),
                lead,
            ];
            let found = cubic_roots(coef);
            prop_assert!(!found.is_empty());
            for x in &found {
                let v = coef[0] + x * (coef[1] + x * (coef[2] + x * coef[3]));
                prop_assert!(v.abs() < 1e-6 * (1.0 + coef.iter().map(|c| c.abs()).sum::<f64>()));
            }
        }
    }
}
