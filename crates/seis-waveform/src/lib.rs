//! Waveform processing in Rust: the hot methods of ObsPy's ``Trace`` and
//! ``Stream`` (detrend, taper, Butterworth filters, differentiate,
//! integrate, normalize, trim/slice and merge), processing many traces in
//! parallel with results identical for any number of threads.
//!
//! Ported from ObsPy 1.5.2 (``obspy.core.trace``, ``obspy.core.stream``,
//! ``obspy.signal.filter``, ``obspy.signal.detrend``,
//! ``obspy.signal.invsim.cosine_taper``, ``obspy.signal.util._npts2nfft``,
//! ``obspy.core.utcdatetime``),
//! Copyright The ObsPy Development Team, licensed under the GNU Lesser
//! General Public License v3 (LGPL-3.0); see Krischer, L., et al. (2015),
//! ObsPy: a bridge for seismology into the scientific Python ecosystem,
//! Computational Science & Discovery, 8, 014003,
//! doi:10.1088/1749-4699/8/1/014003. The filter design, windows,
//! ``detrend``, ``sosfilt``, ``cumulative_trapezoid`` and the summation
//! order of ``np.sum``/``np.gradient`` follow SciPy 1.18 and NumPy 2,
//! Copyright their developers, licensed under the BSD 3-Clause License;
//! see Virtanen, P., et al. (2020), SciPy 1.0: fundamental algorithms for
//! scientific computing in Python, Nature Methods, 17, 261-272,
//! doi:10.1038/s41592-019-0686-2. This crate is distributed under the
//! repository's GPL-3.0-only license.
//!
//! # Overview
//!
//! * Per-trace kernels work in place on ``&mut [f64]``: [`detrend::detrend`],
//!   [`taper::taper`], [`filter::filter`], [`calculus::differentiate`],
//!   [`calculus::integrate`], [`normalize::normalize`].
//! * [`trim::trim_plan`] computes ObsPy's trim on integer nanoseconds
//!   ([`time`]).
//! * [`merge::merge`] runs ``Stream.merge`` for one dtype.
//! * [`window::cosine_taper`] and [`nfft::npts_to_nfft`] are the taper and
//!   FFT length of ``Trace.remove_response`` (used by ``seis-response``).
//! * [`for_each`] runs a kernel over traces in parallel; [`par`] splits
//!   the element-wise work of one long trace.
//!
//! See `PORTING.md` for the differences from ObsPy.

pub mod butterworth;
pub mod calculus;
pub mod complex;
pub mod detrend;
pub mod error;
pub mod filter;
pub mod level;
pub mod merge;
pub mod nfft;
pub mod normalize;
pub mod par;
pub mod pyslice;
pub mod resample;
pub mod sum;
pub mod taper;
pub mod time;
pub mod trim;
pub mod window;

pub use error::{Result, WaveformError};

use rayon::prelude::*;

/// Runs `f` on every item, in parallel (in the current rayon pool) or, for
/// work too small to be worth handing to other threads, one item after
/// the other on this thread, and collects the results in order; the error
/// of the lowest failing index is returned, tagged with it. Each item is
/// processed independently, so results do not depend on the number of
/// threads or on `parallel`.
pub fn for_each<T, R, F>(items: &mut [T], parallel: bool, f: F) -> Result<Vec<R>>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut T) -> Result<R> + Sync,
{
    let run = |(i, t): (usize, &mut T)| f(i, t).map_err(|e| e.at(i));
    if parallel {
        let results: Vec<Result<R>> = items.par_iter_mut().enumerate().map(run).collect();
        results.into_iter().collect()
    } else {
        items.iter_mut().enumerate().map(run).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_each_reports_the_first_error() {
        let mut v = vec![1, 2, 3, 4];
        let r = for_each(&mut v, true, |i, x| {
            *x *= 2;
            if i >= 2 {
                Err(WaveformError::invalid("bad"))
            } else {
                Ok(i)
            }
        });
        assert_eq!(
            r,
            Err(WaveformError::Trace {
                index: 2,
                message: "bad".into()
            })
        );
        let r = for_each(&mut v, true, |i, _| Ok(i)).unwrap();
        assert_eq!(r, vec![0, 1, 2, 3]);
        let r = for_each(&mut v, false, |i, _| {
            if i >= 2 {
                Err(WaveformError::invalid("bad"))
            } else {
                Ok(i)
            }
        });
        assert_eq!(r.unwrap_err().to_string(), "trace 2: bad");
        assert_eq!(
            WaveformError::invalid("x").at(1).at(2),
            WaveformError::Trace {
                index: 1,
                message: "x".into()
            }
        );
        assert_eq!(WaveformError::invalid("x").to_string(), "x");
    }
}
