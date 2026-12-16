//! ``Trace.taper``.

use rayon::prelude::*;

use crate::error::{Result, WaveformError};
use crate::par::{CHUNK, pieces_mut, split};
use crate::window::Window;

/// Which ends of the trace to taper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Both ends.
    Both,
    /// The start only.
    Left,
    /// The end only.
    Right,
}

/// The parameters of ``Trace.taper``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Taper {
    /// Largest taper half-length as a fraction of the trace length.
    pub max_percentage: Option<f64>,
    /// Largest taper half-length in seconds.
    pub max_length: Option<f64>,
    /// The window whose halves form the taper.
    pub window: Window,
    /// SciPy's ``sym`` (``false``: periodic window).
    pub sym: bool,
    /// Which ends to taper.
    pub side: Side,
}

/// What [`taper`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TaperOutcome {
    /// Every requested half-length exceeded half the trace (ObsPy warns
    /// "The requested taper is longer than the trace").
    pub shortened: bool,
}

/// ``int(x)`` of a finite float (saturating beyond the ``i64`` range).
fn py_int(x: f64, what: &str) -> Result<i64> {
    if !x.is_finite() {
        return Err(WaveformError::invalid(format!("{what} is not finite")));
    }
    Ok(x.trunc() as i64)
}

/// The window of a trace of `npts` samples at `sampling_rate` whose
/// halves taper it, and the taper half-length.
fn window(npts: usize, sampling_rate: f64, t: &Taper) -> Result<(Vec<f64>, usize, TaperOutcome)> {
    let (wlen, outcome) = half_length(npts, sampling_rate, t)?;
    let m = if 2 * wlen == npts {
        2 * wlen
    } else {
        2 * wlen + 1
    };
    Ok((t.window.values(m, t.sym), wlen, outcome))
}

/// The multipliers of the first and of the last samples (empty for an end
/// that is not tapered); every other sample is multiplied by one, which
/// leaves it as it is.
fn ends<'a>(sides: &'a [f64], wlen: usize, t: &Taper) -> (&'a [f64], &'a [f64]) {
    let left = if t.side == Side::Right {
        &[][..]
    } else {
        &sides[..wlen]
    };
    let right = if t.side == Side::Left {
        &[][..]
    } else {
        &sides[sides.len() - wlen..]
    };
    (left, right)
}

/// The taper half-length in samples (checks the lengths without building
/// the window; [`taper`] fails exactly when this does).
pub fn half_length(npts: usize, sampling_rate: f64, t: &Taper) -> Result<(usize, TaperOutcome)> {
    let n = i64::try_from(npts).map_err(|_| WaveformError::invalid("trace too long"))?;
    let mut lengths = Vec::with_capacity(3);
    if let Some(p) = t.max_percentage {
        lengths.push(py_int(p * npts as f64, "max_percentage * npts")?);
    }
    if let Some(l) = t.max_length {
        lengths.push(py_int(l * sampling_rate, "max_length * sampling_rate")?);
    }
    let shortened = lengths.iter().all(|&h| h.saturating_mul(2) > n);
    lengths.push(n / 2);
    let wlen = *lengths.iter().min().expect("at least one length");
    if wlen < 0 {
        return Err(WaveformError::invalid(
            "the taper length is negative (negative max_percentage or max_length)",
        ));
    }
    Ok((wlen as usize, TaperOutcome { shortened }))
}

/// Tapers `data` in place; masked samples (`mask` true) are left as they
/// are, as numpy's masked in-place multiply does.
pub fn taper(
    data: &mut [f64],
    mask: Option<&[bool]>,
    sampling_rate: f64,
    t: &Taper,
) -> Result<TaperOutcome> {
    if data.is_empty() {
        return Ok(TaperOutcome::default());
    }
    let n = data.len();
    let (sides, wlen, outcome) = window(n, sampling_rate, t)?;
    let (left, right) = ends(&sides, wlen, t);
    let mut apply = |at: usize, w: &[f64]| {
        pieces_mut(&mut data[at..at + w.len()], |off, part| {
            let w = &w[off..];
            match mask {
                Some(mask) => {
                    for ((x, w), &m) in part.iter_mut().zip(w).zip(&mask[at + off..]) {
                        if !m {
                            *x *= w;
                        }
                    }
                }
                None => part.iter_mut().zip(w).for_each(|(x, w)| *x *= w),
            }
        });
    };
    apply(0, left);
    apply(n - right.len(), right);
    Ok(outcome)
}

/// [`taper`] of unmasked `src` into `out` (its contents replaced) in one
/// pass: the output of a copy, without copying first.
pub fn taper_into(
    src: &[f64],
    sampling_rate: f64,
    t: &Taper,
    out: &mut Vec<f64>,
) -> Result<TaperOutcome> {
    let n = src.len();
    if n == 0 {
        out.clear();
        return Ok(TaperOutcome::default());
    }
    let (sides, wlen, outcome) = window(n, sampling_rate, t)?;
    let (left, right) = ends(&sides, wlen, t);
    let (lo, hi) = (left.len(), n - right.len());
    if split(n) {
        let l = src[..lo].par_iter().zip(left).map(|(x, w)| x * w);
        let r = src[hi..].par_iter().zip(right).map(|(x, w)| x * w);
        l.chain(src[lo..hi].par_iter().copied())
            .chain(r)
            .with_min_len(CHUNK)
            .collect_into_vec(out);
    } else {
        out.clear();
        out.reserve_exact(n);
        out.extend(src[..lo].iter().zip(left).map(|(x, w)| x * w));
        out.extend_from_slice(&src[lo..hi]);
        out.extend(src[hi..].iter().zip(right).map(|(x, w)| x * w));
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(p: Option<f64>, l: Option<f64>, side: Side) -> Taper {
        Taper {
            max_percentage: p,
            max_length: l,
            window: Window::Hann,
            sym: true,
            side,
        }
    }

    #[test]
    fn lengths_and_sides() {
        let mut d = vec![1.0; 10];
        let out = taper(&mut d, None, 1.0, &spec(Some(0.2), None, Side::Both)).unwrap();
        assert!(!out.shortened);
        // wlen 2, window of 5 points: 0, 0.5, 1, 0.5, 0.
        assert_eq!(d, vec![0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0]);
        let mut d = vec![1.0; 10];
        taper(&mut d, None, 1.0, &spec(Some(0.2), Some(1.0), Side::Left)).unwrap();
        assert_eq!(
            d,
            vec![0.0; 1]
                .into_iter()
                .chain(vec![1.0; 9])
                .collect::<Vec<_>>()
        );
        let mut d = vec![1.0; 10];
        taper(&mut d, None, 1.0, &spec(Some(0.2), None, Side::Right)).unwrap();
        assert_eq!(&d[7..], &[1.0, 0.5, 0.0]);
        // No limit: ObsPy warns and tapers the whole trace.
        let mut d = vec![1.0; 4];
        let out = taper(&mut d, None, 1.0, &spec(None, None, Side::Both)).unwrap();
        assert!(out.shortened);
        let mut d = vec![1.0; 4];
        let mask = [true, false, false, true];
        taper(&mut d, Some(&mask), 1.0, &spec(Some(0.5), None, Side::Both)).unwrap();
        assert_eq!(d[0], 1.0);
        assert!(taper(&mut d, None, 1.0, &spec(Some(-0.5), None, Side::Both)).is_err());
        assert!(taper(&mut d, None, 1.0, &spec(Some(f64::NAN), None, Side::Both)).is_err());
        let mut empty: Vec<f64> = vec![];
        taper(&mut empty, None, 1.0, &spec(Some(0.1), None, Side::Both)).unwrap();
        let mut out = vec![42.0];
        taper_into(&empty, 1.0, &spec(Some(0.1), None, Side::Both), &mut out).unwrap();
        assert!(out.is_empty());
        assert!(taper_into(&[1.0], 1.0, &spec(Some(-1.0), None, Side::Both), &mut out).is_err());
    }

    #[test]
    fn split_matches_serial() {
        let n = 2 * crate::par::CHUNK + 3;
        let src: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
        let mask: Vec<bool> = (0..n).map(|i| i % 4 == 1).collect();
        let t = spec(Some(0.5), None, Side::Both);
        let run = || {
            let mut a = src.clone();
            taper(&mut a, Some(&mask), 1.0, &t).unwrap();
            let mut b = vec![];
            taper_into(&src, 1.0, &t, &mut b).unwrap();
            (a, b)
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let serial = run();
        assert_eq!(pool.install(run), serial);
    }

    #[test]
    fn into_matches_in_place() {
        let src: Vec<f64> = (0..37).map(|i| f64::from(i).sin() * 3.0).collect();
        for side in [Side::Both, Side::Left, Side::Right] {
            for n in [1, 2, 9, 10, 37] {
                let t = spec(Some(0.3), None, side);
                let mut inplace = src[..n].to_vec();
                let a = taper(&mut inplace, None, 1.0, &t).unwrap();
                let mut out = vec![7.0];
                let b = taper_into(&src[..n], 1.0, &t, &mut out).unwrap();
                assert_eq!(a, b);
                assert_eq!(inplace, out);
            }
        }
    }
}
