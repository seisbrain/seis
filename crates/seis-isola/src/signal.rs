//! ISOLA's processing of data and elementary seismograms alike: a causal
//! band-pass Butterworth filter of four poles per corner (ISOLA's
//! FILTER_PLAY), then integration of velocity to displacement by a
//! running sum (`x_i = dt * sum_{k <= i} v_k`).

use seis_waveform::filter::{Band, Butterworth, Sos, design, sosfilt};

use crate::error::{IsolaError, Result};

/// The ground motion of data and elementary seismograms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    /// Displacement (m), used as is.
    Displacement,
    /// Velocity (m/s), integrated after filtering.
    Velocity,
}

/// The filter of one station: band edges in Hz.
///
/// `freq_min` 0 is `1 / (n dt)`, as ISOLA (a band-pass cannot start at
/// zero); `freq_max` at or above Nyquist makes a high-pass; `freq_min` 0
/// with an infinite `freq_max` filters nothing. An error unless
/// `sampling_rate` is positive and finite.
pub fn station_filter(
    freq_min: f64,
    freq_max: f64,
    sampling_rate: f64,
    n: usize,
) -> Result<Option<Sos>> {
    if !(sampling_rate.is_finite() && sampling_rate > 0.0) {
        return Err(IsolaError::invalid(format!(
            "sampling_rate must be positive and finite, not {sampling_rate}"
        )));
    }
    if !(freq_min.is_finite() && freq_min >= 0.0) || freq_max.is_nan() || freq_max <= freq_min {
        return Err(IsolaError::invalid(format!(
            "each station needs 0 <= freq_min < freq_max (Hz), not {freq_min} and {freq_max}"
        )));
    }
    if freq_min == 0.0 && freq_max == f64::INFINITY {
        return Ok(None);
    }
    let nyquist = 0.5 * sampling_rate;
    let lo = if freq_min == 0.0 {
        sampling_rate / n as f64
    } else {
        freq_min
    };
    if lo >= nyquist {
        return Err(IsolaError::invalid(format!(
            "freq_min {freq_min} Hz is not below the Nyquist frequency {nyquist} Hz"
        )));
    }
    if lo >= freq_max {
        return Err(IsolaError::invalid(format!(
            "freq_min 0 starts the band at 1 / (n dt) = {lo} Hz, not below freq_max {freq_max} Hz"
        )));
    }
    let band = if freq_max >= nyquist {
        Band::Highpass(lo)
    } else {
        Band::Bandpass(lo, freq_max)
    };
    let spec = Butterworth {
        band,
        corners: 4,
        zerophase: false,
    };
    let d = design(&spec, sampling_rate).map_err(|e| IsolaError::invalid(e.to_string()))?;
    Ok(Some(d.sos))
}

/// Filter `x` in place with `sos` (if any) and integrate it if it is
/// velocity.
pub fn process(x: &mut [f64], sos: Option<&Sos>, motion: Motion, dt: f64) {
    if let Some(sos) = sos {
        sosfilt(sos, x, false);
    }
    if motion == Motion::Velocity {
        let mut sum = 0.0;
        for v in x.iter_mut() {
            sum += *v * dt;
            *v = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn integrates_by_running_sum() {
        let mut x = vec![1.0, 2.0, 3.0];
        process(&mut x, None, Motion::Velocity, 0.5);
        assert_eq!(x, vec![0.5, 1.5, 3.0]);
        let mut y = vec![1.0, 2.0];
        process(&mut y, None, Motion::Displacement, 0.5);
        assert_eq!(y, vec![1.0, 2.0]);
    }

    #[test]
    fn filters() {
        assert!(
            station_filter(0.0, f64::INFINITY, 10.0, 100)
                .unwrap()
                .is_none()
        );
        // zero low edge: 1 / (n dt)
        let zero = station_filter(0.0, 1.0, 10.0, 100).unwrap().unwrap();
        let tenth = station_filter(0.1, 1.0, 10.0, 100).unwrap().unwrap();
        assert_eq!(zero, tenth);
        // at Nyquist: a high-pass
        let hp = station_filter(0.1, 5.0, 10.0, 100).unwrap().unwrap();
        assert_ne!(hp, tenth);
        // causal: nothing before the impulse
        let mut x = vec![0.0; 64];
        x[10] = 1.0;
        process(&mut x, Some(&tenth), Motion::Displacement, 0.1);
        assert!(x[..10].iter().all(|v| *v == 0.0));
        assert!(x[10..].iter().any(|v| *v != 0.0));
        // a passband sine keeps its amplitude
        let n = 4000;
        let mut s: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 0.3 * i as f64 * 0.1).sin())
            .collect();
        process(&mut s, Some(&tenth), Motion::Displacement, 0.1);
        let peak = s[n / 2..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert_abs_diff_eq!(peak, 1.0, epsilon = 0.05);
    }

    #[test]
    fn rejects_bad_bands() {
        for (lo, hi) in [
            (-1.0, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
            (f64::NAN, 1.0),
            (0.1, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
            (6.0, f64::INFINITY),
        ] {
            assert!(station_filter(lo, hi, 10.0, 100).is_err(), "{lo} {hi}");
        }
        // freq_min 0 starts at 1 / (n dt) = 0.1 Hz, above freq_max
        let e = station_filter(0.0, 0.05, 10.0, 100).unwrap_err();
        assert!(e.to_string().contains("1 / (n dt)"), "{e}");
        // a sampling rate that is not positive and finite, also where
        // nothing would be filtered
        for rate in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            let e = station_filter(0.0, f64::INFINITY, rate, 100).unwrap_err();
            assert!(e.to_string().contains("sampling_rate"), "{e}");
        }
    }
}
