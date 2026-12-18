//! Numerical helpers that reproduce numpy's results.

/// The sum of `x` as `numpy.sum` computes it for float64: pairwise
/// summation in blocks of 128 with eight accumulators, so that sums
/// agree with ObsPy's to the last bit.
pub(crate) fn np_sum(x: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = x.len();
    if n < 8 {
        // (numpy starts from -0.0 so that a sum of -0.0 stays -0.0)
        let mut res = -0.0;
        for &v in x {
            res += v;
        }
        res
    } else if n <= BLOCK {
        let mut r = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += x[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += x[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&x[..n2]) + np_sum(&x[n2..])
    }
}

/// Python's `repr` of a float: the shortest text that reads back as
/// the same value, with `.0` on whole numbers (as TauP's purist names
/// print depths).
pub(crate) fn py_float(v: f64) -> String {
    if v.is_finite() && v == v.trunc() && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_like_numpy() {
        let x: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.37).sin() * 1e3).collect();
        let seq: f64 = x.iter().sum();
        assert!((np_sum(&x) - seq).abs() < 1e-9);
        assert_eq!(np_sum(&[]), 0.0);
        assert_eq!(np_sum(&[1.0, 2.0]), 3.0);
        let y: Vec<f64> = (0..20).map(f64::from).collect();
        assert_eq!(np_sum(&y), 190.0);
    }

    #[test]
    fn floats_print_like_python() {
        assert_eq!(py_float(410.0), "410.0");
        assert_eq!(py_float(0.0), "0.0");
        assert_eq!(py_float(35.5), "35.5");
        assert_eq!(py_float(0.1), "0.1");
    }
}
