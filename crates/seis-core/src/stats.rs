//! Robust statistics needed with the same semantics by several ports
//! (GrowClust's `stats_subs.f90` and HypoDD's residual cutoffs).
//!
//! Values are ordered by [`f64::total_cmp`]; an empty slice gives 0 (as
//! both originals do) and an even count the mean of the two middle values.

/// Median of `x`, reordering `x` in place (O(n) selection, no sort).
/// Returns 0 for an empty slice. Identical to sorting `x` with
/// [`f64::total_cmp`] and averaging the middle pair.
pub fn median_in_place(x: &mut [f64]) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let half = n / 2;
    let (lower, mid, _) = x.select_nth_unstable_by(half, f64::total_cmp);
    let upper = *mid;
    if n % 2 == 1 {
        upper
    } else {
        // `lower` is non-empty for an even n >= 2.
        let below = lower
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(upper);
        0.5 * (below + upper)
    }
}

/// Median of `x` (leaves `x` untouched), the same as [`median_in_place`]
/// gives. Of a long `x` only the values between two bounds, from every 64th
/// value, are selected from, in one pass over it. Where the middle is not
/// between them, as it can be in data that repeat, all are.
pub fn median(x: &[f64]) -> f64 {
    let half = x.len() / 2;
    let mut some: Vec<f64> = x.iter().step_by(64).copied().collect();
    some.sort_unstable_by(f64::total_cmp);
    // (four standard deviations of the rank of a random sample's median)
    let (middle, away) = (some.len() / 2, 2 * some.len().isqrt());
    if away < middle {
        let (low, high) = (some[middle - away], some[middle + away]);
        let (mut below, mut n, mut between) = (0, 0, vec![0.0; x.len()]);
        for v in x {
            let under = v.total_cmp(&low).is_lt();
            below += usize::from(under);
            between[n] = *v;
            n += usize::from(!under & v.total_cmp(&high).is_le());
        }
        // (for an even number the value before the middle has to be there too)
        if below < half && half < below + n {
            let (lower, upper, _) =
                between[..n].select_nth_unstable_by(half - below, f64::total_cmp);
            let last = lower.iter().copied().max_by(f64::total_cmp);
            return match last {
                Some(last) if x.len().is_multiple_of(2) => 0.5 * (last + *upper),
                _ => *upper,
            };
        }
    }
    median_in_place(&mut x.to_vec())
}

/// Median absolute deviation from the median (not scaled; divide by
/// [`MAD_GAUSSIAN`] for a Gaussian standard deviation). 0 for an empty
/// slice.
pub fn mad(x: &[f64]) -> f64 {
    let med = median(x);
    let mut dev: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    median_in_place(&mut dev)
}

/// MAD of a standard Gaussian, to five digits (HypoDD's constant):
/// `sigma = mad / MAD_GAUSSIAN`.
pub const MAD_GAUSSIAN: f64 = 0.67449;

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// HypoDD's median (relocate.rs): sort, then the middle (pair).
    fn sorted_median(v: &mut [f64]) -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    }

    /// GrowClust's median (stats.rs): selection, `f64::max` of the lower
    /// half.
    fn growclust_median(x: &mut [f64]) -> f64 {
        let n = x.len();
        if n == 0 {
            return 0.0;
        }
        let half = n / 2;
        let (lower, mid, _) = x.select_nth_unstable_by(half, f64::total_cmp);
        let upper = *mid;
        if n % 2 == 1 {
            upper
        } else {
            0.5 * (lower.iter().copied().fold(f64::NEG_INFINITY, f64::max) + upper)
        }
    }

    #[test]
    fn small_cases() {
        assert_eq!(median(&[]), 0.0);
        assert_eq!(median(&[3.0]), 3.0);
        assert_eq!(median(&[3.0, 1.0]), 2.0);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(mad(&[]), 0.0);
        assert_eq!(mad(&[1.0, 2.0, 3.0, 4.0, 100.0]), 1.0);
        assert!((1.0 / MAD_GAUSSIAN - 1.4826).abs() < 1e-4);
    }

    #[test]
    fn a_long_array_has_the_median_of_a_sort() {
        for n in [1023, 1024, 1025, 1087, 1089, 4096, 20_000, 20_001] {
            let noise: Vec<f64> = (0..n)
                .map(|i| ((i * 7919 + i * i) % 10_007) as f64 - 5000.0)
                .collect();
            let with = |every: usize, v: f64| {
                let mut x = noise.clone();
                x.iter_mut().step_by(every).for_each(|x| *x = v);
                x
            };
            let of = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<_>>();
            let cases = [
                noise.clone(),
                // constant, in order both ways, and zeros of both signs
                vec![0.25; n],
                of(&|i| i as f64),
                of(&|i| -(i as f64)),
                of(&|i| (noise[i] / 2000.0).trunc()),
                // half of the values the same, the others on one side
                of(&|i| {
                    if i % 2 == 0 {
                        7.0
                    } else {
                        8.0 + noise[i].abs()
                    }
                }),
                // every 64th value the lowest, or the highest: none of the
                // others is between the bounds
                of(&|i| (i % 64) as f64),
                of(&|i| -((i % 64) as f64)),
                with(3, f64::NAN),
                with(3, -f64::NAN),
                with(2, f64::NAN),
                with(3, f64::INFINITY),
                with(2, f64::NEG_INFINITY),
                with(1, -f64::NAN),
            ];
            for (k, x) in cases.iter().enumerate() {
                let want = sorted_median(&mut x.clone());
                assert_eq!(median(x).to_bits(), want.to_bits(), "{n} {k}");
            }
        }
    }

    #[test]
    fn nan_orders_like_a_sort() {
        let mut a = [f64::NAN, 1.0, 2.0, 3.0];
        let mut b = a;
        assert_eq!(
            median_in_place(&mut a).to_bits(),
            sorted_median(&mut b).to_bits()
        );
        let mut a = [-f64::NAN, 1.0, 2.0, 3.0];
        let mut b = a;
        assert_eq!(median_in_place(&mut a), 1.5);
        assert_eq!(sorted_median(&mut b), 1.5);
        let mut a = [f64::NAN, 1.0, 2.0];
        assert_eq!(median_in_place(&mut a), 2.0);
    }

    proptest! {
        #[test]
        fn matches_hypodd_and_growclust(x in proptest::collection::vec(-1e3f64..1e3, 0..60)) {
            let ours = median(&x);
            prop_assert_eq!(ours, sorted_median(&mut x.clone()));
            prop_assert_eq!(ours, growclust_median(&mut x.clone()));
            let m = sorted_median(&mut x.clone());
            let mut d: Vec<f64> = x.iter().map(|v| (v - m).abs()).collect();
            prop_assert_eq!(mad(&x), sorted_median(&mut d));
        }
    }
}
