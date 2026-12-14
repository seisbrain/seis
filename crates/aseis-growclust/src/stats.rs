//! Small statistics helpers (`stats_subs.f90`). The median and MAD
//! (`MEDIAN`, `GETDPMAD`) are [`aseis_core::stats`]'s.

pub(crate) use aseis_core::stats::{mad, median_in_place};

/// Arithmetic mean; 0 for an empty slice (`MEAN`).
pub(crate) fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        0.0
    } else {
        x.iter().sum::<f64>() / x.len() as f64
    }
}

/// Mean and sample (N-1) standard deviation (`DPMEAN_STDDEV`).
pub(crate) fn mean_std(x: &[f64]) -> (f64, f64) {
    let n = x.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = mean(x);
    if n == 1 {
        return (m, 0.0);
    }
    let ss: f64 = x.iter().map(|v| (v - m) * (v - m)).sum();
    (m, (ss / (n - 1) as f64).sqrt())
}

/// Robust (L1/L2 hybrid) mean by iterative reweighting (`ROBOMEAN2`).
/// Returns the weighted mean and the weighted L2 misfit. `w` is scratch
/// space of the same length as `x`.
pub(crate) fn robomean2(x: &[f64], xgap: f64, nit: usize, w: &mut Vec<f64>) -> (f64, f64) {
    if x.is_empty() {
        return (0.0, 0.0);
    }
    w.clear();
    w.resize(x.len(), 1.0);
    let mut xmean = 0.0;
    for it in 1..=nit {
        let mut sum = 0.0;
        let mut sumw = 0.0;
        for (xi, wi) in x.iter().zip(w.iter()) {
            sum += xi * wi;
            sumw += wi;
        }
        xmean = sum / sumw;
        if it != nit {
            for (xi, wi) in x.iter().zip(w.iter_mut()) {
                *wi = 1.0 / (xgap + (xi - xmean).abs());
            }
        }
    }
    let fit = x
        .iter()
        .zip(w.iter())
        .map(|(xi, wi)| wi * (xi - xmean) * (xi - xmean))
        .sum();
    (xmean, fit)
}

/// Indices that sort `arr` in ascending order, by the heapsort of
/// Numerical Recipes' `INDEXX`. The sort is not stable; the order of equal
/// keys is reproduced exactly because GrowClust's results depend on it
/// (pairs with equal similarity, clusters with equal size).
pub(crate) fn indexx(arr: &[f64]) -> Vec<usize> {
    let n = arr.len();
    let mut indx: Vec<usize> = (0..n).collect();
    if n < 2 {
        return indx;
    }
    // One-based heap indices as in the original.
    let key = |indx: &[usize], i: usize| arr[indx[i - 1]];
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let indxt;
        let q;
        if l > 1 {
            l -= 1;
            indxt = indx[l - 1];
            q = arr[indxt];
        } else {
            indxt = indx[ir - 1];
            q = arr[indxt];
            indx[ir - 1] = indx[0];
            ir -= 1;
            if ir == 1 {
                indx[0] = indxt;
                return indx;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir && key(&indx, j) < key(&indx, j + 1) {
                j += 1;
            }
            if q < key(&indx, j) {
                indx[i - 1] = indx[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        indx[i - 1] = indxt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn mean_and_std() {
        assert_eq!(mean(&[]), 0.0);
        assert_eq!(mean_std(&[]), (0.0, 0.0));
        assert_eq!(mean_std(&[2.0]), (2.0, 0.0));
        let (m, s) = mean_std(&[1.0, 2.0, 3.0, 4.0]);
        assert!((m - 2.5).abs() < 1e-15);
        assert!((s - (5.0f64 / 3.0).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn robomean_limits() {
        let mut w = Vec::new();
        assert_eq!(robomean2(&[], 0.1, 10, &mut w), (0.0, 0.0));
        // one iteration is the plain mean with unit weights
        let (m, fit) = robomean2(&[1.0, 2.0, 6.0], 0.1, 1, &mut w);
        assert!((m - 3.0).abs() < 1e-15);
        assert!((fit - 14.0).abs() < 1e-12);
        // more iterations pull the mean towards the bulk of the data
        let (m10, _) = robomean2(&[1.0, 1.1, 0.9, 50.0], 0.1, 10, &mut w);
        assert!(m10 < 2.0, "{m10}");
    }

    #[test]
    fn indexx_matches_numerical_recipes_on_ties() {
        // Reference order produced by the Fortran INDEXX for these keys.
        let keys = [1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 1.0];
        let idx = indexx(&keys);
        let sorted: Vec<f64> = idx.iter().map(|&i| keys[i]).collect();
        assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(idx, vec![4, 1, 0, 3, 2, 6, 5]);
        let keys2 = [3., 1., 3., 2., 2., 3., 1., 1., 0., 3., 2., 0.];
        assert_eq!(indexx(&keys2), vec![8, 11, 6, 7, 1, 10, 4, 3, 5, 2, 9, 0]);
        assert_eq!(indexx(&[]), Vec::<usize>::new());
        assert_eq!(indexx(&[5.0]), vec![0]);
    }

    proptest! {
        #[test]
        fn indexx_sorts(keys in proptest::collection::vec(-5i32..5, 0..60)) {
            let keys: Vec<f64> = keys.into_iter().map(f64::from).collect();
            let idx = indexx(&keys);
            let mut seen = idx.clone();
            seen.sort_unstable();
            prop_assert_eq!(seen, (0..keys.len()).collect::<Vec<_>>());
            prop_assert!(idx.windows(2).all(|w| keys[w[0]] <= keys[w[1]]));
        }

    }
}
