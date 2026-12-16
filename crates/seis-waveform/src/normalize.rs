//! ``Trace.max`` and ``Trace.normalize``.

use rayon::prelude::*;

use crate::par::{CHUNK, map_into, pieces_mut, split};

/// Samples per lane group of [`extrema`] (the loop vectorizes).
const LANES: usize = 8;

/// The largest and the smallest non-NaN sample (``-inf`` and ``inf`` when
/// there is none) and whether any sample is NaN. Extrema are exact, so
/// the lanes give the values a sequential scan gives (up to the sign of a
/// zero).
fn extrema(data: &[f64]) -> (f64, f64, bool) {
    let mut hi = [f64::NEG_INFINITY; LANES];
    let mut lo = [f64::INFINITY; LANES];
    let mut nan = [false; LANES];
    let (chunks, rest) = data.as_chunks::<LANES>();
    for c in chunks {
        for j in 0..LANES {
            let x = c[j];
            hi[j] = if x > hi[j] { x } else { hi[j] };
            lo[j] = if x < lo[j] { x } else { lo[j] };
            nan[j] |= x.is_nan();
        }
    }
    let mut any_nan = nan.contains(&true);
    let (mut h, mut l) = (f64::NEG_INFINITY, f64::INFINITY);
    for &x in hi.iter().chain(rest) {
        h = if x > h { x } else { h };
    }
    for &x in lo.iter().chain(rest) {
        l = if x < l { x } else { l };
    }
    any_nan |= rest.iter().any(|x| x.is_nan());
    (h, l, any_nan)
}

/// The value of ``Trace.max()`` of unmasked data (the largest sample
/// unless the smallest is larger in magnitude; the first NaN if there is
/// one; ``0.0`` for zero), ``None`` for no data. Long data is scanned in
/// pieces in parallel ([`split`]).
#[must_use]
pub fn peak(data: &[f64]) -> Option<f64> {
    if data.is_empty() {
        return None;
    }
    let (hi, lo, nan) = if split(data.len()) {
        let parts: Vec<_> = data.par_chunks(CHUNK).map(extrema).collect();
        parts
            .into_iter()
            .fold((f64::NEG_INFINITY, f64::INFINITY, false), |a, b| {
                (
                    if b.0 > a.0 { b.0 } else { a.0 },
                    if b.1 < a.1 { b.1 } else { a.1 },
                    a.2 || b.2,
                )
            })
    } else {
        extrema(data)
    };
    if nan {
        return data.iter().copied().find(|x| x.is_nan());
    }
    let v = if lo.abs() > hi.abs() { lo } else { hi };
    // Which zero the scan meets first depends on the pieces.
    Some(if v == 0.0 { 0.0 } else { v })
}

/// ``Trace.max()``: the sample with the largest absolute value (the
/// maximum unless the minimum is larger in magnitude), skipping masked
/// samples, with its index (the first occurrence); NaN propagates as in
/// ``np.max``. ``None`` when no sample is unmasked.
#[must_use]
pub fn trace_max(data: &[f64], mask: Option<&[bool]>) -> Option<(f64, usize)> {
    let Some(mask) = mask else {
        let v = peak(data)?;
        let i = if v.is_nan() {
            data.iter().position(|x| x.is_nan())
        } else {
            data.iter().position(|&x| x == v)
        };
        let i = i.expect("the peak is a sample");
        return Some((data[i], i));
    };
    let mut hi: Option<(f64, usize)> = None;
    let mut lo: Option<(f64, usize)> = None;
    for (i, &x) in data.iter().enumerate() {
        if mask[i] {
            continue;
        }
        // np.max/np.min return the first NaN; once NaN, it stays.
        let better = |cur: Option<(f64, usize)>, greater: bool| match cur {
            None => true,
            Some((c, _)) if c.is_nan() => false,
            Some(_) if x.is_nan() => true,
            Some((c, _)) => {
                if greater {
                    x > c
                } else {
                    x < c
                }
            }
        };
        if better(hi, true) {
            hi = Some((x, i));
        }
        if better(lo, false) {
            lo = Some((x, i));
        }
    }
    let (hi, lo) = (hi?, lo?);
    Some(if lo.0.abs() > hi.0.abs() { lo } else { hi })
}

/// Divides the unmasked samples by ``|norm|`` (masked samples are left as
/// they are, as numpy's masked in-place division does).
pub fn normalize(data: &mut [f64], mask: Option<&[bool]>, norm: f64) {
    let d = norm.abs();
    pieces_mut(data, |at, part| match mask {
        Some(m) => part
            .iter_mut()
            .zip(&m[at..])
            .filter(|(_, m)| !**m)
            .for_each(|(x, _)| *x /= d),
        None => part.iter_mut().for_each(|x| *x /= d),
    });
}

/// [`normalize`] of unmasked `src` into `out` (its contents replaced) in
/// one pass: the output of a copy, without copying first.
pub fn normalize_into(src: &[f64], norm: f64, out: &mut Vec<f64>) {
    let d = norm.abs();
    map_into(src, out, |x| x / d);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_and_normalize() {
        assert_eq!(trace_max(&[1.0, -3.0, 2.0], None), Some((-3.0, 1)));
        assert_eq!(trace_max(&[3.0, -3.0], None), Some((3.0, 0)));
        assert_eq!(
            trace_max(&[1.0, -3.0], Some(&[false, true])),
            Some((1.0, 0))
        );
        assert_eq!(trace_max(&[1.0], Some(&[true])), None);
        assert_eq!(trace_max(&[], None), None);
        let (v, i) = trace_max(&[1.0, f64::NAN, 5.0], None).unwrap();
        assert!(v.is_nan() && i == 1);
        let mut d = vec![2.0, -4.0];
        normalize(&mut d, None, -4.0);
        assert_eq!(d, vec![0.5, -1.0]);
        let mut d = vec![2.0, -4.0];
        normalize(&mut d, Some(&[true, false]), 2.0);
        assert_eq!(d, vec![2.0, -2.0]);
        let mut out = vec![];
        normalize_into(&[2.0, -4.0], -4.0, &mut out);
        assert_eq!(out, vec![0.5, -1.0]);
        assert_eq!(peak(&[]), None);
    }

    #[test]
    fn split_matches_serial() {
        let n = 2 * CHUNK + 5;
        let mut d: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 - 400.0).collect();
        d[CHUNK + 3] = -900.0;
        let mask: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let run = |d: &[f64]| {
            let mut a = d.to_vec();
            normalize(&mut a, Some(&mask), 3.0);
            let mut b = vec![];
            normalize_into(d, 3.0, &mut b);
            (peak(d), trace_max(d, None), a, b)
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let serial = run(&d);
        assert_eq!(serial.0, Some(-900.0));
        assert_eq!(pool.install(|| run(&d)), serial);
        let mut zeros = vec![-0.0; n];
        zeros[n - 1] = 0.0;
        assert_eq!(pool.install(|| peak(&zeros)).unwrap().to_bits(), 0);
        zeros[CHUNK + 1] = f64::NAN;
        assert!(pool.install(|| peak(&zeros)).unwrap().is_nan());
    }

    /// The lane scan agrees bit for bit with the sequential scan (the
    /// masked path with nothing masked), for every length around the lane
    /// width and with NaN, infinities and signed zeros.
    #[test]
    fn lanes_match_the_sequential_scan() {
        let special = [0.0, -0.0, 1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, 2.0];
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize
        };
        for n in 1..40 {
            for round in 0..60 {
                let mut d: Vec<f64> = (0..n).map(|_| special[next() % special.len()]).collect();
                if round % 5 == 0 {
                    let k = next() % n;
                    d[k] = f64::from_bits(f64::NAN.to_bits() | (next() as u64 & 0xff));
                }
                let none = vec![false; n];
                let (a, i) = trace_max(&d, None).unwrap();
                let (b, j) = trace_max(&d, Some(&none)).unwrap();
                assert_eq!((a.to_bits(), i), (b.to_bits(), j), "{d:?}");
                assert_eq!(peak(&d).unwrap().abs().to_bits(), a.abs().to_bits());
            }
        }
    }
}
