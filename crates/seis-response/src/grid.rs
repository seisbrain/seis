//! Frequency grids: any list of frequencies, or the grid of a real FFT
//! (``np.linspace(0, 1 / (2 * delta), nfft // 2 + 1)`` exactly as numpy
//! computes it), whose uniform spacing lets long FIR filters be evaluated
//! with a chirp-z transform.

use std::borrow::Cow;

use crate::error::{ResponseError, Result};

/// Most frequencies of one grid (a spectrum of this many complex values
/// takes 1 GiB).
pub const MAX_FREQUENCIES: usize = 1 << 26;

/// Frequencies at which responses are evaluated.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid<'a> {
    frequencies: Cow<'a, [f64]>,
    step: Option<f64>,
}

impl Grid<'_> {
    /// ``np.linspace(0, stop, num)``: `k * (stop / (num - 1))`, the last
    /// value set to `stop`.
    #[must_use]
    pub fn linspace(stop: f64, num: usize) -> Grid<'static> {
        let frequencies = match num {
            0 => vec![],
            1 => vec![0.0],
            _ => {
                let step = stop / (num - 1) as f64;
                let mut f: Vec<f64> = (0..num).map(|k| k as f64 * step).collect();
                f[num - 1] = stop;
                f
            }
        };
        Grid::from_frequencies(Cow::Owned(frequencies))
    }

    /// The frequencies of a real FFT of `nfft` points at sample interval
    /// `delta`, as ObsPy's ``Response.get_evalresp_response`` computes them.
    pub fn fft(delta: f64, nfft: usize) -> Result<Grid<'static>> {
        let (_, stop) = Grid::fft_span(delta, nfft)?;
        Ok(Grid::linspace(stop, nfft / 2 + 1))
    }

    /// The lowest positive and the highest frequency of [`Grid::fft`].
    pub fn fft_span(delta: f64, nfft: usize) -> Result<(f64, f64)> {
        if !(delta.is_finite() && delta > 0.0) {
            return Err(ResponseError::invalid(format!(
                "the sample interval must be finite and positive, got {delta}"
            )));
        }
        let num = nfft / 2 + 1;
        if num > MAX_FREQUENCIES {
            return Err(ResponseError::invalid(format!(
                "an FFT of {nfft} points has more than {MAX_FREQUENCIES} frequencies"
            )));
        }
        let stop = 1.0 / (delta * 2.0);
        Ok(match num {
            1 => (f64::INFINITY, 0.0),
            _ => (stop / (num - 1) as f64, stop),
        })
    }

    /// A grid of the given frequencies (any order and values); it counts as
    /// uniform when it equals ``np.linspace(0, f[-1], len(f))`` bit for bit.
    #[must_use]
    pub fn from_frequencies(frequencies: Cow<'_, [f64]>) -> Grid<'_> {
        let m = frequencies.len();
        let step = (m >= 2)
            .then(|| frequencies[m - 1] / (m - 1) as f64)
            .filter(|&s| {
                s.is_finite()
                    && s > 0.0
                    && frequencies[..m - 1]
                        .iter()
                        .enumerate()
                        .all(|(k, &f)| f == k as f64 * s)
            });
        Grid { frequencies, step }
    }

    /// The frequencies.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    /// The spacing of a uniform grid starting at 0.
    #[must_use]
    pub fn step(&self) -> Option<f64> {
        self.step
    }

    /// The number of frequencies.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frequencies.len()
    }

    /// Whether there are no frequencies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frequencies.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_like_numpy() {
        // np.linspace(0, 50.0, 7) and np.linspace(0, 1 / (0.03 * 2), 5).
        let g = Grid::linspace(50.0, 7);
        assert_eq!(g.len(), 7);
        assert_eq!(g.frequencies()[1], 50.0 / 6.0);
        assert_eq!(g.frequencies()[6], 50.0);
        assert_eq!(g.step(), Some(50.0 / 6.0));
        let g = Grid::fft(0.03, 8).unwrap();
        let stop = 1.0 / (0.03 * 2.0);
        assert_eq!(g.frequencies()[4], stop);
        assert_eq!(g.frequencies()[3], 3.0 * (stop / 4.0));
        assert!(g.step().is_some());
        assert_eq!(Grid::linspace(1.0, 1).frequencies(), &[0.0]);
        assert!(Grid::linspace(1.0, 0).is_empty());
        assert!(Grid::linspace(1.0, 1).step().is_none());
    }

    #[test]
    fn uniform_detection() {
        assert!(
            Grid::from_frequencies(Cow::Owned(vec![0.0, 0.5, 1.0]))
                .step()
                .is_some()
        );
        assert!(
            Grid::from_frequencies(Cow::Owned(vec![0.1, 0.5, 1.0]))
                .step()
                .is_none()
        );
        assert!(
            Grid::from_frequencies(Cow::Owned(vec![0.0, 0.0]))
                .step()
                .is_none()
        );
        assert!(
            Grid::from_frequencies(Cow::Owned(vec![0.0, f64::NAN]))
                .step()
                .is_none()
        );
        assert!(
            Grid::from_frequencies(Cow::Owned(vec![0.0, 0.25, 0.5 + 1e-15, 0.75]))
                .step()
                .is_none()
        );
    }

    #[test]
    fn fft_limits() {
        assert!(Grid::fft(0.0, 8).is_err());
        assert!(Grid::fft(f64::NAN, 8).is_err());
        assert!(Grid::fft(0.01, 2 * MAX_FREQUENCIES).is_err());
        assert_eq!(
            Grid::fft(0.01, 2 * MAX_FREQUENCIES - 2).unwrap().len(),
            MAX_FREQUENCIES
        );
    }
}
