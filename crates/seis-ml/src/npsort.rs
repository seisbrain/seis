//! ``np.unique`` of a list of ``UTCDateTime`` objects, exactly.
//!
//! numpy sorts an object array with its generic introsort (median-of-three
//! quicksort, insertion sort below 17 elements, heapsort past the depth
//! limit), which is not stable, and keeps the first element of each run of
//! equal ones. ``UTCDateTime`` compares nanoseconds rounded to microseconds,
//! so times less than a microsecond apart are equal and the one kept decides
//! later differences; this is numpy's algorithm on those keys.

use seis_waveform::time::key;

/// Index of the most significant bit (``npy_get_msb``).
fn msb(mut n: usize) -> i64 {
    let mut depth = 0;
    while n > 1 {
        n >>= 1;
        depth += 1;
    }
    depth
}

/// numpy's generic heapsort of `v[lo..lo + n]`.
fn heapsort(v: &mut [i64], lo: usize, n: usize) {
    // 1-based indexing as numpy's.
    let at = |j: usize| lo + j - 1;
    let sift = |v: &mut [i64], mut i: usize, n: usize, tmp: i64| {
        let mut j = i << 1;
        while j <= n {
            if j < n && key(v[at(j)]) < key(v[at(j + 1)]) {
                j += 1;
            }
            if key(tmp) < key(v[at(j)]) {
                v[at(i)] = v[at(j)];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        v[at(i)] = tmp;
    };
    for l in (1..=n >> 1).rev() {
        let tmp = v[at(l)];
        sift(v, l, n, tmp);
    }
    let mut n = n;
    while n > 1 {
        let tmp = v[at(n)];
        v[at(n)] = v[at(1)];
        n -= 1;
        sift(v, 1, n, tmp);
    }
}

/// numpy's sort of an object array (``ndarray.sort()``, kind quicksort) by
/// ``UTCDateTime`` order.
pub(crate) fn sort(v: &mut [i64]) {
    let num = v.len();
    if num == 0 {
        return;
    }
    let lt = |a: i64, b: i64| key(a) < key(b);
    let (mut pl, mut pr) = (0usize, num - 1);
    let mut stack: Vec<(usize, usize, i64)> = Vec::new();
    let mut cdepth = msb(num) * 2;
    loop {
        if cdepth < 0 {
            heapsort(v, pl, pr - pl + 1);
        } else {
            while pr - pl > 15 {
                let pm = pl + ((pr - pl) >> 1);
                if lt(v[pm], v[pl]) {
                    v.swap(pm, pl);
                }
                if lt(v[pr], v[pm]) {
                    v.swap(pr, pm);
                }
                if lt(v[pm], v[pl]) {
                    v.swap(pm, pl);
                }
                let vp = v[pm];
                let mut pi = pl;
                let mut pj = pr - 1;
                v.swap(pm, pj);
                loop {
                    pi += 1;
                    while lt(v[pi], vp) && pi < pj {
                        pi += 1;
                    }
                    pj -= 1;
                    while lt(vp, v[pj]) && pi < pj {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    v.swap(pi, pj);
                }
                v.swap(pi, pr - 1);
                cdepth -= 1;
                // The larger partition waits on the stack.
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let vp = v[pi];
                let mut pj = pi;
                while pj > pl && lt(vp, v[pj - 1]) {
                    v[pj] = v[pj - 1];
                    pj -= 1;
                }
                v[pj] = vp;
            }
        }
        let Some((l, r, d)) = stack.pop() else {
            break;
        };
        (pl, pr, cdepth) = (l, r, d);
    }
}

/// ``np.unique`` of ``UTCDateTime`` objects with these nanoseconds.
pub(crate) fn unique(times: &[i64]) -> Vec<i64> {
    let mut v = times.to_vec();
    sort(&mut v);
    v.dedup_by(|b, a| key(*a) == key(*b));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Order of ``np.sort`` of an object array whose elements compare by
    /// `keys` (numpy 2.5.5); the tag of each element is its position, so
    /// the expected order shows which of equal elements comes first. Keys
    /// are whole microseconds here, tags the nanoseconds within them.
    fn check(keys: &[i64], want: &[usize]) {
        let v: Vec<i64> = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| k * 1000 + i as i64)
            .collect();
        let mut got = v.clone();
        sort(&mut got);
        let order: Vec<usize> = got.iter().map(|t| (t % 1000) as usize).collect();
        assert_eq!(order, want, "keys {keys:?}");
    }

    #[test]
    fn matches_numpy_object_sort() {
        // Generated with numpy 2.5.5 (``arr.sort()`` of objects with these
        // keys; written by tests/data/make_fixtures.py; tags below 500 ns keep the keys).
        let cases: &[(&[i64], &[usize])] = include!("../tests/data/npsort_cases.rs");
        assert!(cases.len() > 20);
        for (keys, want) in cases {
            check(keys, want);
        }
    }

    #[test]
    fn unique_keeps_numpy_choice() {
        assert!(unique(&[]).is_empty());
        // 100 ns and 200 ns share the microsecond 0; insertion sort keeps
        // the first.
        assert_eq!(unique(&[200, 5_000, 100]), vec![200, 5_000]);
        assert_eq!(msb(1), 0);
        assert_eq!(msb(17), 4);
    }

    proptest::proptest! {
        /// On distinct keys any correct sort is the sorted order; `unique`
        /// keeps one element of each key, in increasing order.
        #[test]
        fn sorts_and_dedups(v in proptest::collection::vec(-1_000_000_i64..1_000_000, 0..300)) {
            let mut distinct: Vec<i64> = v.iter().map(|x| x * 1000).collect();
            distinct.sort_unstable();
            distinct.dedup();
            let mut shuffled = distinct.clone();
            shuffled.reverse();
            shuffled.rotate_left(distinct.len() / 3);
            sort(&mut shuffled);
            proptest::prop_assert_eq!(&shuffled, &distinct);
            let u = unique(&v);
            proptest::prop_assert!(u.windows(2).all(|w| key(w[0]) < key(w[1])));
            let mut keys: Vec<i128> = v.iter().map(|&x| key(x)).collect();
            keys.sort_unstable();
            keys.dedup();
            proptest::prop_assert_eq!(u.iter().map(|&x| key(x)).collect::<Vec<_>>(), keys);
            proptest::prop_assert!(u.iter().all(|x| v.contains(x)));
        }
    }
}
