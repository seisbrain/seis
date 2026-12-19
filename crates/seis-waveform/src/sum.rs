//! numpy's pairwise summation, so that means equal ``np.mean`` bit for bit.

/// numpy's ``pairwise_sum`` (``PW_BLOCKSIZE`` 128, eight accumulators) of
/// `f(i)` for `i` in `range`.
fn pairwise(start: usize, n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    if n < 8 {
        // numpy starts from -0.0 so that a sum of negative zeros stays -0.0.
        let mut res = -0.0;
        for i in start..start + n {
            res += f(i);
        }
        res
    } else if n <= 128 {
        let mut r = [0.0; 8];
        for (j, r) in r.iter_mut().enumerate() {
            *r = f(start + j);
        }
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, r) in r.iter_mut().enumerate() {
                *r += f(start + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for k in i..n {
            res += f(start + k);
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(start, n2, f) + pairwise(start + n2, n - n2, f)
    }
}

/// ``np.sum`` of a float64 array.
#[must_use]
pub fn sum(x: &[f64]) -> f64 {
    // The reduction starts from the identity 0.0 (so -0.0 sums to 0.0).
    0.0 + pairwise(0, x.len(), &|i| x[i])
}

/// ``np.sum`` of `f(i)` for `i` in `0..n`.
pub fn sum_by(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    0.0 + pairwise(0, n, &f)
}

/// ``np.mean`` of a float64 array (NaN when empty, as numpy).
#[must_use]
pub fn mean(x: &[f64]) -> f64 {
    sum(x) / x.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_sum_to_a_positive_zero() {
        for n in [0, 1, 7, 8, 200] {
            assert!(sum(&vec![-0.0; n]).is_sign_positive(), "{n}");
        }
    }

    #[test]
    fn pairwise_matches_exact_sums() {
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 1000, 4097] {
            let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
            assert_eq!(sum(&x), (n * n.saturating_sub(1) / 2) as f64);
        }
        assert!(sum(&[-0.0, -0.0]).is_sign_positive());
        assert!(pairwise(0, 2, &|_| -0.0).is_sign_negative());
        assert!(mean(&[]).is_nan());
        assert_eq!(sum_by(4, |i| i as f64), 6.0);
    }
}
