//! The band limit and FFT length shared by the wavenumber-integration
//! engines (`seis-hspec96`, `seis-qseis`), so that they mean the same by
//! `frequency_max`.
//!
//! Both compute spectra at complex frequencies `f - i α / 2π`, which damps
//! the time series by `exp(-α t)` so that what the FFT wraps around from
//! after its period is suppressed, multiply them by the band at the real
//! frequencies, transform them and undo the damping. Three things depend
//! on the FFT period `T` and the damping per period `αT`:
//!
//! - Undone after the band limit, the damping weights the band-limited
//!   impulse by `exp(α s)` at its time `s`, which tilts it and spoils its
//!   zero phase when `α` is large over a period of `frequency_max`. The
//!   period is at least [`MIN_WINDOW_PERIODS`] periods of
//!   `frequency_max`.
//! - Undoing the damping multiplies the errors of the spectra (about 1e-4
//!   of their size, from the truncated wavenumber integral) by
//!   `exp(α t)`, at the end of a window long after the origin time
//!   thousands of times. The period is long enough that the factor stays
//!   below [`MAX_UNDAMPING`] (or the damping per period, if larger, up to
//!   twice it): at the default damping of either engine, the period is
//!   about the time from the origin to the windows' end.
//! - What arrives after a window's start plus the period wraps into it
//!   damped only by `exp(-αT)`, and far from the source the surface waves
//!   are thousands of times larger than the P window. The period covers
//!   the time to [`settle_time`] from each window's start.
//!
//! [`fft_length`] pads the windows of a run to all three.

use std::f64::consts::PI;

/// The band limit of the traces at frequency `f` (Hz) for a flat band up
/// to `frequency_max` (Hz): 1 up to it, then a half-cosine taper to zero at
/// twice it.
pub fn band(f: f64, frequency_max: f64) -> f64 {
    if f <= frequency_max {
        1.0
    } else if f >= 2.0 * frequency_max {
        0.0
    } else {
        0.5 * (1.0 + (PI * (f - frequency_max) / frequency_max).cos())
    }
}

/// The highest `frequency_max`, and the engines' default, as a fraction of
/// the sampling rate: half the Nyquist frequency, where the taper above it
/// reaches the Nyquist frequency.
pub const MAX_FREQUENCY_FRACTION: f64 = 0.25;

/// The shortest time from a trace's first sample to its first P arrival,
/// in periods of `frequency_max` (not when the engines reproduce their
/// originals). The band-limited response rings before each arrival, and a
/// trace loses what rings before its first sample: QSEIS's, the running sum
/// of a velocity, 28 % of a step at no lead, 6 % at half a period and
/// 1.5 % at one (`seis-qseis`'s `leads_of_a_period_keep_the_step`).
pub const MIN_LEAD_PERIODS: f64 = 1.0;

/// The default of that time.
pub const LEAD_PERIODS: f64 = 4.0;

/// The shortest FFT period, in periods of `frequency_max`. Over 128 periods
/// QSEIS's whole-space traces of a band at a tenth of the sampling rate in
/// a 6 s window keep within 1.7 % of their peaks with damping factors of
/// 0.1 and 0.01 per period, against 1.6 % with 1024 periods and 6 %
/// unpadded (`seis-qseis`'s `narrow_bands_in_short_windows_keep_their_shape`).
pub const MIN_WINDOW_PERIODS: f64 = 128.0;

/// The largest factor by which a run may undo its damping at the end of
/// its windows. The spectra are accurate to about 1e-4 of their size, and
/// a P window far from the source can be hundreds of times smaller than
/// the surface waves in the same spectra: QSEIS's moment tensors 1200 km
/// away in a 10 s window were 2.25 times too large at a factor of e^9.4
/// (unpadded), off by up to 22 % at 33 and within 0.1 % at 10
/// (`seis-qseis`'s `far_windows_long_after_the_origin_keep_their_amplitude`).
/// With a damping per period above `ln 10` (hspec96's default `alp` of
/// 2.5) the bound is `exp(damping)`, up to twice `MAX_UNDAMPING`: a window
/// that fills its period undoes that much anyway, and holding it to 10
/// doubled the period of most of hspec96's windows; beyond twice, strong
/// damping (QSEIS's `aliasing_suppression` of 1e-8, say) would undo
/// millions.
pub const MAX_UNDAMPING: f64 = 10.0;

/// The time after which a step response has settled, as a multiple of the
/// slowest wave's travel time over the source-receiver distance. Moment
/// tensors settle soon after the surface waves (within 0.1 % of the peak
/// from 1.5 times that travel time), forces slowly: 100 to 1000 km from a
/// source 8 km deep in a half-space and in a crust, they were within 3 %
/// to 5.5 % of their peak at 1.25 times, 1 % at 2 times, 0.3 % at 3 and
/// 0.05 % at 5 (QSEIS, 1 Hz band). What is left wraps back into the
/// windows damped by the damping per period, and into hspec96's static
/// correction.
pub const SETTLE_FACTOR: f64 = 3.0;

/// The time (s after the origin time) after which the step response at
/// source-receiver distance `distance` (m, straight) has settled, in a
/// model whose slowest wave travels at `slowest` (m/s).
pub fn settle_time(distance: f64, slowest: f64) -> f64 {
    SETTLE_FACTOR * distance / slowest
}

/// What the first periodic image of the source (the wavenumber sum's
/// repetition of the source) is damped by, at least, when it reaches the
/// windows.
pub const IMAGE_SUPPRESSION: f64 = 1e-3;

/// The FFT periods, after the latest window's end, before the first
/// periodic image of the source may arrive, for a damping of `damping`
/// per period: at least three, and enough to damp it by
/// [`IMAGE_SUPPRESSION`] (three at QSEIS's default `aliasing_suppression`
/// of 0.1, ten at 0.5).
pub fn image_periods(damping: f64) -> f64 {
    (-IMAGE_SUPPRESSION.ln() / damping).max(3.0)
}

/// The most samples a window is padded to for [`MIN_WINDOW_PERIODS`]
/// (bands below 1/512 of the sampling rate are padded less).
pub const MAX_PADDED_SAMPLES: usize = 1 << 16;

/// The most samples a window is padded to for [`MAX_UNDAMPING`] (longer
/// windows are padded to their own next power of two only; each engine
/// bounds them).
pub const MAX_FFT_SAMPLES: usize = 1 << 20;

/// The FFT length (a power of two) for windows of `n` samples at interval
/// `dt` (s) that end by `end` (s after the origin time), band-limited at
/// `frequency_max` (Hz) and damped by `exp(-damping)` per FFT period: at
/// least `n`, at least [`MIN_WINDOW_PERIODS`] periods of `frequency_max`
/// (up to [`MAX_PADDED_SAMPLES`]), long enough that the damping undone at
/// `end` stays below `exp(damping)` clamped to [`MAX_UNDAMPING`] and twice
/// it, and at least `settle` (s), the longest time from a window's
/// start to its [`settle_time`]. `None` if the undamping or the settling
/// needs more than [`MAX_FFT_SAMPLES`] samples (or `n` has no power of
/// two).
///
/// The inputs must be finite and positive (`end` and `settle` finite).
pub fn fft_length(
    n: usize,
    dt: f64,
    frequency_max: f64,
    damping: f64,
    end: f64,
    settle: f64,
) -> Option<usize> {
    assert!(
        dt > 0.0 && frequency_max > 0.0 && damping > 0.0 && end.is_finite() && settle.is_finite(),
        "fft_length: positive dt, frequency_max and damping, finite end and settle"
    );
    // (forgiving the rounding of whole numbers of samples, such as
    // 128 / 2.5 / 0.1)
    let samples = |seconds: f64| (seconds / dt * (1.0 - 1e-12)).ceil();
    let band = samples(MIN_WINDOW_PERIODS / frequency_max).min(MAX_PADDED_SAMPLES as f64);
    let bound = damping.clamp(MAX_UNDAMPING.ln(), (2.0 * MAX_UNDAMPING).ln());
    let gain = samples(damping * end.max(0.0) / bound);
    let settled = samples(settle.max(0.0));
    if gain.max(settled) > MAX_FFT_SAMPLES as f64 {
        return None;
    }
    // (all bounded, so the conversion is exact)
    let need = n
        .max(band as usize)
        .max(gain as usize)
        .max(settled as usize);
    need.checked_next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_is_flat_then_a_half_cosine() {
        assert_eq!(band(0.0, 2.0), 1.0);
        assert_eq!(band(2.0, 2.0), 1.0);
        assert!((band(3.0, 2.0) - 0.5).abs() < 1e-15);
        assert_eq!(band(4.0, 2.0), 0.0);
        assert_eq!(band(9.0, 2.0), 0.0);
    }

    #[test]
    fn fft_length_pads_to_the_band_and_the_undamping() {
        // 128 periods of a band at a quarter of the rate: 512 samples, not
        // 1024 (the period is the FFT length, not one sample less)
        assert_eq!(fft_length(100, 0.1, 2.5, 2.3, 10.0, 0.0), Some(512));
        assert_eq!(fft_length(600, 0.1, 2.5, 2.3, 10.0, 0.0), Some(1024));
        // a band far below the rate is padded to MAX_PADDED_SAMPLES only
        assert_eq!(
            fft_length(100, 0.1, 1e-4, 2.3, 10.0, 0.0),
            Some(MAX_PADDED_SAMPLES)
        );
        // a window ending 200 s after the origin, damped by a factor 2
        // per period: undone by at most 10 over at least 60 s
        let n = fft_length(100, 0.1, 2.5, 2f64.ln(), 200.0, 0.0).unwrap();
        assert_eq!(n, 1024);
        assert!(2f64.ln() * 200.0 / (n as f64 * 0.1) <= MAX_UNDAMPING.ln());
        // damped by e^2.5 per period (hspec96's default): undone by at
        // most that, over at least the 200 s
        assert_eq!(fft_length(100, 0.1, 2.5, 2.5, 200.0, 0.0), Some(2048));
        // damped by a factor 100 per period: undone by at most 20, over
        // at least 1.54 times the 200 s
        assert_eq!(
            fft_length(100, 0.1, 2.5, 100f64.ln(), 200.0, 0.0),
            Some(4096)
        );
        assert_eq!(
            fft_length(100, 0.1, 2.5, 100f64.ln(), 130.0, 0.0),
            Some(2048)
        );
        // (and 2000 samples to the sample, not 2001 from rounding)
        assert_eq!(
            fft_length(100, 0.1, 2.5, 10f64.ln(), 204.8, 0.0),
            Some(2048)
        );
        // windows before the origin need nothing more
        assert_eq!(fft_length(100, 0.1, 2.5, 2.3, -50.0, 0.0), Some(512));
        assert_eq!(fft_length(100, 0.1, 2.5, 2.3, 1e6, 0.0), None);
        // the period covers the settling: 300 s from the start
        assert_eq!(fft_length(100, 0.1, 2.5, 2.3, 10.0, 300.0), Some(4096));
        assert_eq!(fft_length(100, 0.1, 2.5, 2.3, 10.0, 1e6), None);
        // longer windows are the engines' to bound
        assert_eq!(
            fft_length(MAX_FFT_SAMPLES + 1, 0.1, 2.5, 2.3, 10.0, 0.0),
            Some(2 * MAX_FFT_SAMPLES)
        );
        assert_eq!(fft_length(usize::MAX, 0.1, 2.5, 2.3, 10.0, 0.0), None);
    }

    #[test]
    fn settling_and_images() {
        assert_eq!(settle_time(4000.0, 2000.0), 6.0);
        assert!((image_periods(10f64.ln()) - 3.0).abs() < 1e-12);
        assert!((image_periods(2f64.ln()) - 1000f64.ln() / 2f64.ln()).abs() < 1e-12);
        assert_eq!(image_periods(2.5), 3.0);
    }
}
