//! ObsPy's ``cosine_taper``, and SciPy's Hann window.

use std::f64::consts::PI;

/// ``scipy.signal.windows.hann(m, sym=False)``: `m` points of the periodic
/// window.
#[must_use]
pub fn hann(m: usize) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let step = 2.0 * PI / m as f64;
    let at = |i| i as f64 * step - PI;
    (0..m).map(|i| 0.5 + 0.5 * f64::cos(at(i))).collect()
}

/// ObsPy's ``cosine_taper(npts, p, halfcosine=..., sactaper=...)``
/// (``obspy.signal.invsim``): `p` is the tapered fraction of the trace,
/// half at each end, in [0, 1] (checked by the caller; ObsPy raises
/// ``ValueError`` outside). For one sample, where ObsPy's numpy slices fail
/// to broadcast, the single value is the taper's end value (about 6e-17).
#[must_use]
pub fn cosine_taper(npts: usize, p: f64, halfcosine: bool, sactaper: bool) -> Vec<f64> {
    let mut w = vec![1.0; npts];
    cosine_taper_apply(&mut w, p, halfcosine, sactaper);
    w
}

/// Multiplies `data` by [`cosine_taper`]`(data.len(), ...)` without
/// building it: the window is exactly 1 between the tapered ends, so only
/// the ends are touched (with the window's numpy assignment order: later
/// ranges overwrite earlier ones, samples outside every range are 0).
pub fn cosine_taper_apply(data: &mut [f64], p: f64, halfcosine: bool, sactaper: bool) {
    debug_assert!(
        (0.0..=1.0).contains(&p),
        "taper fraction {p} outside [0, 1]"
    );
    let npts = data.len();
    let n = npts as i64;
    // int(npts * p / 2.0), rounded half up except for p of 0 or 1.
    let frac = if p == 0.0 || p == 1.0 {
        (npts as f64 * p / 2.0) as i64
    } else {
        (npts as f64 * p / 2.0 + 0.5) as i64
    };
    let (idx1, mut idx2, mut idx3, idx4) = (0_i64, frac - 1, n - frac, n - 1);
    if sactaper {
        idx2 += 1;
        idx3 -= 1;
    }
    if idx1 == idx2 {
        idx2 += 1;
    }
    if idx3 == idx4 {
        idx3 -= 1;
    }
    // numpy slice assignment with Python slice semantics.
    let range = |a: i64, b: i64| crate::pyslice::range(npts, Some(a), Some(b));
    let (head, middle, tail) = (
        range(idx1, idx2 + 1),
        range(idx2 + 1, idx3),
        range(idx3, idx4 + 1),
    );
    let head_value = |i: usize| {
        let x = i as f64;
        if halfcosine {
            0.5 * (1.0 - (PI * (x - idx1 as f64) / (idx2 - idx1) as f64).cos())
        } else {
            (-(PI / 2.0 * (idx2 as f64 - x) / (idx2 - idx1) as f64)).cos()
        }
    };
    let tail_value = |i: usize| {
        let x = i as f64;
        if halfcosine {
            0.5 * (1.0 + (PI * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos())
        } else {
            (PI / 2.0 * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos()
        }
    };
    for i in head.clone() {
        if !middle.contains(&i) && !tail.contains(&i) {
            data[i] *= head_value(i);
        }
    }
    for i in tail.clone() {
        data[i] *= tail_value(i);
    }
    // Samples no range covers are 0 (only for tiny or degenerate tapers).
    let mut spans = [head, middle, tail];
    spans.sort_by_key(|r| r.start);
    let mut covered = 0;
    for r in spans {
        if r.start > covered {
            data[covered..r.start].iter_mut().for_each(|x| *x *= 0.0);
        }
        covered = covered.max(r.end);
    }
    data[covered..].iter_mut().for_each(|x| *x *= 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_abs_diff_eq!(*x, *y, epsilon = 1e-12);
        }
    }

    #[test]
    fn hann_matches_scipy() {
        close(&hann(4), &[0.0, 0.5, 1.0, 0.5]);
        close(
            &hann(5),
            &[
                0.0,
                0.345_491_502_812_526_3,
                0.904_508_497_187_473_7,
                0.904_508_497_187_473_7,
                0.345_491_502_812_526_3,
            ],
        );
        assert_eq!(hann(1), [1.0]);
        assert!(hann(0).is_empty());
    }

    #[test]
    fn cosine_taper_fractions_match_obspy() {
        // obspy.signal.invsim.cosine_taper(n, p, sactaper=True,
        // halfcosine=False), as Trace.remove_response calls it.
        let e = f64::from_bits(0x3c91_a626_3314_5c07); // cos(-pi / 2)
        let h = f64::from_bits(0x3fe0_0000_0000_0001);
        let r = f64::from_bits(0x3feb_b67a_e858_4cab);
        let q = f64::from_bits(0x3fe6_a09e_667f_3bcd);
        let mut want = vec![1.0; 20];
        want[..3].copy_from_slice(&[e, h, r]);
        want[17..].copy_from_slice(&[r, h, e]);
        assert_eq!(cosine_taper(20, 0.3, false, true), want);
        let ends = |n: usize| {
            let mut w = vec![1.0; n];
            w[0] = e;
            w[n - 1] = e;
            w
        };
        assert_eq!(cosine_taper(10, 0.05, false, true), ends(10));
        assert_eq!(cosine_taper(7, 0.0, false, true), ends(7));
        assert_eq!(cosine_taper(9, 0.25, false, true), ends(9));
        assert_eq!(
            cosine_taper(6, 0.5, false, true),
            vec![e, q, 1.0, 1.0, q, e]
        );
        // One sample: ObsPy's slices fail to broadcast; the end value.
        assert_eq!(cosine_taper(1, 0.05, false, true), vec![e]);
    }

    /// ObsPy's ``cosine_taper`` built as numpy does: zeros, then the three
    /// slice assignments in order.
    fn cosine_taper_reference(npts: usize, p: f64, halfcosine: bool, sactaper: bool) -> Vec<f64> {
        let n = npts as i64;
        let frac = if p == 0.0 || p == 1.0 {
            (npts as f64 * p / 2.0) as i64
        } else {
            (npts as f64 * p / 2.0 + 0.5) as i64
        };
        let (idx1, mut idx2, mut idx3, idx4) = (0_i64, frac - 1, n - frac, n - 1);
        if sactaper {
            idx2 += 1;
            idx3 -= 1;
        }
        if idx1 == idx2 {
            idx2 += 1;
        }
        if idx3 == idx4 {
            idx3 -= 1;
        }
        let mut w = vec![0.0; npts];
        let range = |a: i64, b: i64| crate::pyslice::range(npts, Some(a), Some(b));
        for i in range(idx1, idx2 + 1) {
            let x = i as f64;
            w[i] = if halfcosine {
                0.5 * (1.0 - (PI * (x - idx1 as f64) / (idx2 - idx1) as f64).cos())
            } else {
                (-(PI / 2.0 * (idx2 as f64 - x) / (idx2 - idx1) as f64)).cos()
            };
        }
        for i in range(idx2 + 1, idx3) {
            w[i] = 1.0;
        }
        for i in range(idx3, idx4 + 1) {
            let x = i as f64;
            w[i] = if halfcosine {
                0.5 * (1.0 + (PI * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos())
            } else {
                (PI / 2.0 * (idx3 as f64 - x) / (idx4 - idx3) as f64).cos()
            };
        }
        w
    }

    #[test]
    fn cosine_taper_in_place_matches_the_full_window() {
        for npts in 0..60 {
            for p in [0.0, 0.01, 0.05, 0.1, 0.25, 0.33, 0.5, 0.75, 0.99, 1.0] {
                for (halfcosine, sactaper) in
                    [(false, true), (true, false), (false, false), (true, true)]
                {
                    let want = cosine_taper_reference(npts, p, halfcosine, sactaper);
                    let data: Vec<f64> = (0..npts).map(|i| 1.5 + i as f64).collect();
                    let mut got = data.clone();
                    cosine_taper_apply(&mut got, p, halfcosine, sactaper);
                    let expect: Vec<f64> = data.iter().zip(&want).map(|(x, w)| x * w).collect();
                    assert_eq!(got, expect, "{npts} {p} {halfcosine} {sactaper}");
                    assert_eq!(cosine_taper(npts, p, halfcosine, sactaper), want);
                }
            }
        }
    }

    #[test]
    fn cosine_taper_options_match_obspy() {
        // obspy.signal.invsim.cosine_taper(n, p=1.0, halfcosine, sactaper).
        close(
            &cosine_taper(10, 1.0, false, false),
            &[
                6.123233995736766e-17,
                0.38268343236508984,
                std::f64::consts::FRAC_1_SQRT_2,
                0.9238795325112867,
                1.0,
                1.0,
                0.9238795325112867,
                std::f64::consts::FRAC_1_SQRT_2,
                0.38268343236508984,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(10, 1.0, true, true),
            &[
                0.0,
                0.09549150281252627,
                0.3454915028125263,
                0.6545084971874737,
                1.0,
                0.9045084971874737,
                0.6545084971874737,
                0.34549150281252633,
                0.09549150281252633,
                0.0,
            ],
        );
        close(
            &cosine_taper(10, 1.0, false, true),
            &[
                6.123233995736766e-17,
                0.30901699437494745,
                0.5877852522924731,
                0.8090169943749475,
                1.0,
                0.9510565162951535,
                0.8090169943749475,
                0.5877852522924731,
                0.30901699437494745,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(11, 1.0, false, false),
            &[
                6.123233995736766e-17,
                0.38268343236508984,
                std::f64::consts::FRAC_1_SQRT_2,
                0.9238795325112867,
                1.0,
                1.0,
                1.0,
                0.9238795325112867,
                std::f64::consts::FRAC_1_SQRT_2,
                0.38268343236508984,
                6.123233995736766e-17,
            ],
        );
        close(
            &cosine_taper(11, 1.0, true, true),
            &[
                0.0,
                0.09549150281252627,
                0.3454915028125263,
                0.6545084971874737,
                0.9045084971874737,
                1.0,
                0.9045084971874737,
                0.6545084971874737,
                0.34549150281252633,
                0.09549150281252633,
                0.0,
            ],
        );
        close(
            &cosine_taper(11, 1.0, false, true),
            &[
                6.123233995736766e-17,
                0.30901699437494745,
                0.5877852522924731,
                0.8090169943749475,
                0.9510565162951535,
                1.0,
                0.9510565162951535,
                0.8090169943749475,
                0.5877852522924731,
                0.30901699437494745,
                6.123233995736766e-17,
            ],
        );
    }
}
