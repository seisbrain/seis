//! Butterworth filters with the rules of ObsPy's ``Trace.filter``, on
//! dasrust's sections and recursion: a band that reaches the Nyquist
//! frequency passes all above its lower corner, and a zero-phase filter runs
//! forward, then backward, each time from rest. (dasrust's own zero phase is
//! SciPy's ``sosfiltfilt``, which extends the record and starts from a steady
//! state, so the two differ near the ends.)

use dasrust_core::kernels::design::{Band, butterworth};
use dasrust_core::kernels::filter::Sections;
use dasrust_core::pool::alone;
use ndarray::{ArrayViewMut1, s};

use crate::error::{Result, WaveformError};

/// The most corners a filter can have, which bounds the design's memory and
/// time.
pub const MAX_CORNERS: usize = 1000;

/// A Butterworth filter designed for one sampling rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Filter {
    sections: Sections,
    highpass: bool,
    zerophase: bool,
}

impl Filter {
    /// The filter of `corners` corners that passes `low` to `high` (Hz):
    /// no lower corner at 0, and no upper one where `high` reaches the
    /// Nyquist frequency, as in ObsPy, or is infinite. With `zerophase` it
    /// runs forward and backward, with twice the corners.
    pub fn new(
        (low, high): (f64, f64),
        corners: usize,
        zerophase: bool,
        sampling_rate: f64,
    ) -> Result<Self> {
        if !(sampling_rate.is_finite() && sampling_rate > 0.0) {
            return Err(WaveformError::invalid(format!(
                "sampling rate must be positive and finite, not {sampling_rate}"
            )));
        }
        let nyquist = 0.5 * sampling_rate;
        if !(low >= 0.0 && low < nyquist && low < high) {
            return Err(WaveformError::invalid(format!(
                "a filter needs corners in ascending order, the lower below the Nyquist \
                 frequency of {nyquist} Hz, not {low} and {high} Hz"
            )));
        }
        let highpass = high / nyquist - 1.0 > -1e-6;
        let band = match (low > 0.0, highpass) {
            (true, true) => Band::Above(low / nyquist),
            (true, false) => Band::Between(low / nyquist, high / nyquist),
            (false, false) => Band::Below(high / nyquist),
            (false, true) => {
                return Err(WaveformError::invalid(format!(
                    "a filter needs a corner below the Nyquist frequency of {nyquist} Hz, not \
                     {high} Hz"
                )));
            }
        };
        let sections =
            butterworth(corners, band).map_err(|e| WaveformError::invalid(e.to_string()))?;
        Ok(Self {
            sections: Sections::new(sections, false).expect("one pass starts from rest"),
            highpass,
            zerophase,
        })
    }

    /// Whether it has no upper corner, as where that of a band is at the
    /// Nyquist frequency or above (ObsPy warns that the band-pass became a
    /// high-pass).
    #[must_use]
    pub fn is_highpass(&self) -> bool {
        self.highpass
    }

    /// Filters `x` in place, on this thread.
    pub fn run(&self, x: &mut [f64]) {
        let mut x = ArrayViewMut1::from(x);
        alone(|| {
            self.sections.filter_lane(x.view_mut());
            if self.zerophase {
                self.sections.filter_lane(x.slice_mut(s![..;-1]));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One section by its difference equation.
    fn direct(x: &[f64], [b0, b1, b2, a1, a2]: [f64; 5]) -> Vec<f64> {
        let mut y: Vec<f64> = Vec::new();
        for n in 0..x.len() {
            let before = |v: &[f64], k: usize| n.checked_sub(k).map_or(0.0, |i| v[i]);
            let ahead = b0 * x[n] + b1 * before(x, 1) + b2 * before(x, 2);
            y.push(ahead - a1 * before(&y, 1) - a2 * before(&y, 2));
        }
        y
    }

    #[test]
    fn zero_phase_is_a_pass_from_rest_each_way() {
        // scipy.signal.butter(2, 0.2): 10 Hz at 100 Hz
        let section = [
            0.067_455_273_889_071_9,
            0.134_910_547_778_143_8,
            0.067_455_273_889_071_9,
            -1.142_980_502_539_901_1,
            0.412_801_598_096_188_8,
        ];
        let x: Vec<f64> = (0..300).map(|k| ((k * 37) % 101) as f64 - 20.0).collect();
        let forward = direct(&x, section);
        let mut both = direct(&forward.iter().rev().copied().collect::<Vec<_>>(), section);
        both.reverse();
        for (zerophase, expected) in [(false, forward), (true, both)] {
            let mut y = x.clone();
            Filter::new((0.0, 10.0), 2, zerophase, 100.0)
                .unwrap()
                .run(&mut y);
            for (y, expected) in y.iter().zip(&expected) {
                assert!((y - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_band_that_reaches_nyquist_has_no_upper_corner() {
        let new = |band| Filter::new(band, 4, true, 100.0).unwrap();
        let above = new((1.0, f64::INFINITY));
        for high in [50.0, 50.0 * (1.0 - 0.9e-6), 80.0] {
            assert_eq!(new((1.0, high)), above);
            assert!(new((1.0, high)).is_highpass());
        }
        assert_ne!(new((1.0, 49.99)), above);
        assert!(!new((1.0, 49.99)).is_highpass() && !new((0.0, 10.0)).is_highpass());
    }

    #[test]
    fn samples_not_finite_and_no_samples_are_taken() {
        let filter = Filter::new((1.0, 10.0), 2, false, 100.0).unwrap();
        let mut x = [1.0, f64::NAN, 1.0];
        filter.run(&mut x);
        assert!(x[0].is_finite() && x[1].is_nan() && x[2].is_nan());
        filter.run(&mut []);
    }

    #[test]
    fn corners_that_make_no_filter_are_refused() {
        let nan = f64::NAN;
        for (band, rate) in [
            ((1.0, 10.0), 0.0),
            ((1.0, 10.0), nan),
            ((1.0, 10.0), f64::INFINITY),
            ((-1.0, 10.0), 100.0),
            ((10.0, 10.0), 100.0),
            ((10.0, 1.0), 100.0),
            ((50.0, 60.0), 100.0),
            ((0.0, 50.0), 100.0),
            ((nan, 10.0), 100.0),
            ((1.0, nan), 100.0),
        ] {
            assert!(Filter::new(band, 4, true, rate).is_err(), "{band:?} {rate}");
        }
        let corners = |n| Filter::new((0.0, 25.0), n, true, 100.0);
        assert!(corners(MAX_CORNERS).is_ok() && corners(MAX_CORNERS + 1).is_err());
    }
}
