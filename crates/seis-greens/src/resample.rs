//! Band-limited resampling and fractional shifts of step-response traces.
//!
//! A stored trace is 0 before its first sample and its static value after
//! its last, so every operation here reads samples through that extension
//! ([`Extended`]). Downsampling low-passes at 0.45 times the new sampling
//! rate (a zero-phase Butterworth filter of order 8, as seis's
//! cross-correlation does) and interpolates with a Lanczos kernel
//! (a = 20); upsampling and shifts interpolate only.

use seis_waveform::filter::{Band, Butterworth, apply, design};

use crate::error::{Result, invalid};
use crate::synth::MAX_SAMPLES;

/// The half width of the Lanczos kernel, in samples.
pub const LANCZOS_A: usize = 20;

/// Corner of the anti-alias filter, as a fraction of the new sampling
/// rate.
pub const ANTI_ALIAS: f64 = 0.45;

/// The order of the anti-alias filter.
pub const ORDER: usize = 8;

/// Samples of a resampled trace kept before its first input sample and
/// after its last: the anti-alias filter and the interpolation spread an
/// onset (and the last arrivals) to both sides.
pub const LEAD: usize = 10;

/// The largest ratio of two sampling intervals resampled between.
pub const MAX_RATIO: f64 = 1e5;

/// Offsets closer than this (in samples) to a whole number of samples are
/// taken as whole: no interpolation.
pub const WHOLE: f64 = 1e-6;

/// A trace extended with 0 before its first sample and its static value
/// after its last.
#[derive(Debug, Clone, Copy)]
pub struct Extended<'a> {
    /// The samples.
    pub data: &'a [f64],
    /// The value after the last sample.
    pub last: f64,
}

impl Extended<'_> {
    /// Sample `i` of the extended trace.
    pub fn at(&self, i: i64) -> f64 {
        if i < 0 {
            0.0
        } else if (i as usize) < self.data.len() {
            self.data[i as usize]
        } else {
            self.last
        }
    }

    /// The extended trace at `x` samples (Lanczos interpolation).
    pub fn interpolate(&self, x: f64) -> f64 {
        // Beyond the kernel's reach of the samples: the extension itself.
        let a = LANCZOS_A as f64;
        if x <= -a {
            return 0.0;
        }
        if x >= self.data.len() as f64 - 1.0 + a {
            return self.last;
        }
        let base = x.floor();
        let frac = x - base;
        if frac.abs() < WHOLE {
            return self.at(base as i64);
        }
        if 1.0 - frac < WHOLE {
            return self.at(base as i64 + 1);
        }
        let a = LANCZOS_A as i64;
        let base = base as i64;
        (base - a + 1..=base + a)
            .map(|i| self.at(i) * lanczos(x - i as f64))
            .sum()
    }
}

/// The Lanczos kernel, `sinc(u) sinc(u / a)` for `|u| < a`.
pub fn lanczos(u: f64) -> f64 {
    let a = LANCZOS_A as f64;
    if u == 0.0 {
        return 1.0;
    }
    if u.abs() >= a {
        return 0.0;
    }
    let p = std::f64::consts::PI * u;
    a * p.sin() * (p / a).sin() / (p * p)
}

/// The new samples [`resample`] needs before a trace's first sample and
/// after its last to keep what the filter and the Lanczos kernel spread
/// beyond them: [`LEAD`] plus the kernel's reach in output samples.
pub fn lead_needed(dt_in: f64, dt_out: f64) -> usize {
    let reach = (LANCZOS_A as f64 * dt_in / dt_out).ceil();
    LEAD + reach.clamp(0.0, MAX_SAMPLES as f64) as usize
}

/// A trace of interval `dt_in` at interval `dt_out`, from `lead` new
/// samples before its first sample to `lead` after its last sample's
/// time (see [`lead_needed`]).
pub fn resample(data: &[f64], last: f64, dt_in: f64, dt_out: f64, lead: usize) -> Result<Vec<f64>> {
    if !(dt_in.is_finite() && dt_in > 0.0 && dt_out.is_finite() && dt_out > 0.0) {
        return Err(invalid("sampling intervals must be positive and finite"));
    }
    let ratio = dt_out / dt_in;
    if !(1.0 / MAX_RATIO..=MAX_RATIO).contains(&ratio) {
        return Err(invalid(format!(
            "sampling intervals {dt_in} and {dt_out} differ by more than {MAX_RATIO} times"
        )));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let n = ((data.len() - 1) as f64 / ratio + 1e-9).floor() + 1.0 + lead as f64;
    if n + lead as f64 > MAX_SAMPLES as f64 {
        return Err(invalid(format!(
            "a resampled trace would have more than {MAX_SAMPLES} samples"
        )));
    }
    let n = n as usize;
    let at = |m: usize| (m as f64 - lead as f64) * ratio;
    if (ratio - 1.0).abs() < 1e-12 {
        let mut out = vec![0.0; lead];
        out.extend_from_slice(data);
        out.extend(std::iter::repeat_n(last, lead));
        return Ok(out);
    }
    if ratio < 1.0 {
        let x = Extended { data, last };
        return Ok((0..n + lead).map(|m| x.interpolate(at(m))).collect());
    }
    // Downsampling: pad with the extension, filter, interpolate.
    let spec = Butterworth {
        band: Band::Lowpass(ANTI_ALIAS / dt_out),
        corners: ORDER,
        zerophase: true,
    };
    let sos = design(&spec, 1.0 / dt_in)
        .map_err(|e| invalid(format!("anti-alias filter: {e}")))?
        .sos;
    let pad = (40.0 * ratio).ceil() as usize + 2 * LANCZOS_A + 2 * lead * ratio.ceil() as usize;
    let mut padded = vec![0.0; pad];
    padded.extend_from_slice(data);
    padded.extend(std::iter::repeat_n(last, pad));
    apply(&sos, &mut padded, true);
    let x = Extended {
        data: &padded,
        last,
    };
    Ok((0..n + lead)
        .map(|m| x.interpolate(pad as f64 + at(m)))
        .collect())
}

/// Adds `src` (extended) to `dst` delayed by `offset` samples
/// (`dst[k] += src(k - offset)`), a fraction of a sample by linear
/// interpolation: the two-tap kernel `[1 - f, f]` is monotone, causal
/// and of unit sum, so a step response shifted by it neither rings nor
/// arrives early and keeps its final value. (Convolution commutes, so
/// this is the fractional delay applied to the source time function.)
pub fn add_shifted(dst: &mut [f64], src: Extended<'_>, offset: f64) {
    let mut base = offset.floor();
    let mut frac = offset - base;
    if frac < WHOLE {
        frac = 0.0;
    } else if 1.0 - frac < WHOLE {
        base += 1.0;
        frac = 0.0;
    }
    // Past either end the source is its extension: 0 before, `last` after.
    let reach = (dst.len() + src.data.len()) as f64 + 2.0;
    if base >= reach {
        return;
    }
    if base <= -reach {
        dst.iter_mut().for_each(|d| *d += src.last);
        return;
    }
    let o = base as i64;
    for (k, d) in dst.iter_mut().enumerate() {
        let k = k as i64 - o;
        *d += (1.0 - frac) * src.at(k) + frac * src.at(k - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn smooth(t: f64) -> f64 {
        // A smooth step: 0 before 1 s, 2 after 3 s.
        if t <= 1.0 {
            0.0
        } else if t >= 3.0 {
            2.0
        } else {
            1.0 - (std::f64::consts::PI * (t - 1.0) / 2.0).cos()
        }
    }

    fn sampled(dt: f64, n: usize) -> Vec<f64> {
        (0..n).map(|k| smooth(k as f64 * dt)).collect()
    }

    #[test]
    fn kernel() {
        assert_eq!(lanczos(0.0), 1.0);
        assert_eq!(lanczos(20.0), 0.0);
        assert_relative_eq!(lanczos(1.0), 0.0, epsilon = 1e-15);
        assert!(lanczos(0.5) > 0.6);
    }

    #[test]
    fn extension() {
        let x = Extended {
            data: &[1.0, 2.0],
            last: 5.0,
        };
        assert_eq!((x.at(-1), x.at(1), x.at(7)), (0.0, 2.0, 5.0));
        assert_eq!(x.interpolate(1.0 + 1e-9), 2.0);
        assert_eq!(x.interpolate(1.0 - 1e-9), 2.0);
        assert_eq!(x.interpolate(-1e300), 0.0);
        assert_eq!(x.interpolate(1e300), 5.0);
        assert_eq!(x.interpolate(f64::MAX), 5.0);
        let mut d = [0.0; 2];
        add_shifted(&mut d, x, -1e20);
        assert_eq!(d, [5.0, 5.0]);
        add_shifted(&mut d, x, 1e20);
        assert_eq!(d, [5.0, 5.0]);
    }

    #[test]
    fn extreme_ratios() {
        assert!(resample(&[1.0], 1.0, 1.0, 1e6, LEAD).is_err());
        assert!(resample(&[1.0], 1.0, 1e6, 1.0, LEAD).is_err());
        assert!(resample(&[1.0; 4000], 1.0, 1.0, 1e-5, LEAD).is_err());
        assert_eq!(
            resample(&[], 1.0, 1.0, 2.0, LEAD).unwrap(),
            Vec::<f64>::new()
        );
    }

    #[test]
    fn same_rate_is_a_copy() {
        let d = sampled(0.1, 50);
        let same = resample(&d, 2.0, 0.1, 0.1, LEAD).unwrap();
        assert_eq!(same[LEAD..LEAD + 50], d[..]);
        assert_eq!(same.len(), 50 + 2 * LEAD);
        assert!(same[..LEAD].iter().all(|v| *v == 0.0));
        assert!(resample(&[], 0.0, 0.1, 0.2, LEAD).unwrap().is_empty());
        assert!(resample(&d, 2.0, 0.0, 0.2, LEAD).is_err());
    }

    #[test]
    fn up_and_down() {
        let fine = sampled(0.01, 501);
        let coarse = resample(&fine, 2.0, 0.01, 0.05, LEAD).unwrap();
        assert_eq!(coarse.len(), 101 + 2 * LEAD);
        let want = sampled(0.05, 101);
        assert!(coarse[..LEAD].iter().all(|v| v.abs() < 2e-3));
        for (a, b) in coarse[LEAD..].iter().zip(&want) {
            assert_relative_eq!(a, b, epsilon = 2e-3);
        }
        let back = resample(&want, 2.0, 0.05, 0.01, LEAD).unwrap();
        assert_eq!(back.len(), 501 + 2 * LEAD);
        for (a, b) in back[LEAD..].iter().zip(&fine) {
            assert_relative_eq!(a, b, epsilon = 5e-3);
        }
        // The static value holds at the end.
        assert_relative_eq!(*coarse.last().unwrap(), 2.0, epsilon = 1e-6);
    }

    #[test]
    fn shifts() {
        let d = sampled(0.05, 100);
        let src = Extended {
            data: &d,
            last: 2.0,
        };
        let mut whole = vec![0.0; 110];
        add_shifted(&mut whole, src, 3.0);
        assert_eq!(whole[3..103], d[..]);
        assert_eq!(whole[109], 2.0);
        let mut half = vec![0.0; 110];
        add_shifted(&mut half, src, 2.5);
        for (k, v) in half.iter().enumerate() {
            assert_relative_eq!(*v, smooth((k as f64 - 2.5) * 0.05), epsilon = 2e-3);
        }
        // A step shifted by a fraction: no overshoot, nothing early, and
        // the step's value from the first whole sample after it.
        let step = Extended {
            data: &[0.0, 0.0, 1.0, 1.0],
            last: 1.0,
        };
        let mut s = vec![0.0; 10];
        add_shifted(&mut s, step, 3.3);
        assert_eq!(s[..5], [0.0; 5]);
        assert_relative_eq!(s[5], 0.7, epsilon = 1e-12);
        assert!(s[6..].iter().all(|&v| v == 1.0));
        // Fractions within rounding of a whole sample are whole.
        let mut r = vec![0.0; 10];
        add_shifted(&mut r, step, 3.0 - 1e-12);
        assert_eq!(r[5], 1.0);
        assert_eq!(r[4], 0.0);
    }
}
