//! Relative seismic velocity change (dv/v) by coda wave interferometry:
//! the stretching, moving-window cross-spectrum (MWCS), windowed
//! cross-correlation (WCC) and dynamic time warping (DTW) measurements of
//! current waveforms against a reference.
//!
//! The inputs are waveforms the caller has prepared (repeating-event codas
//! or noise correlation functions, already filtered): one reference and
//! the current traces, all on one lag axis ([`Input`]). Each method
//! measures the lags of a lag window ([`Side`]: the causal side, the
//! acausal side or both) and returns dv/v as a fraction, positive for a
//! velocity increase (earlier arrivals), with its error and a [`Status`]
//! per current trace. Current traces run in parallel on the current rayon
//! pool; each depends only on its own data, so the results do not depend
//! on the number of threads.
//!
//! # Methods
//!
//! * [`stretching`]: the stretch of the lag axis that best correlates the
//!   current waveform with the reference (Lobkis and Weaver, 2003; Sens-
//!   Schönfelder and Wegler, 2006), with the error of Weaver et al.
//!   (2011).
//! * [`mwcs`]: delays of moving windows from the phase of their cross
//!   spectrum (Poupinet et al., 1984; Clarke et al., 2011), fitted
//!   against lag.
//! * [`wcc`]: delays of moving windows from the peak of their
//!   cross-correlation (Snieder et al., 2002), fitted against lag.
//! * [`dtw`]: a shift per sample by dynamic time warping (Hale, 2013;
//!   Mikesell et al., 2015), fitted against lag.
//!
//! # Reference implementation
//!
//! The methods are written from the papers above. SeisDvv.jl
//! (<https://github.com/tclements/SeisDvv.jl>, by Tim Clements, Marine
//! Denolle's group; MIT licence, Copyright (c) 2020 Tim Clements), with
//! its dependency SeisNoise.jl (by Tim Clements; MIT licence), is the
//! reference implementation: its conventions fix what the papers leave
//! open (window placement, tapers, spectral smoothing, the MWCS weights
//! and errors, the DTW boundary rules), and it is the oracle of the
//! differential tests. MSNoise (Lecocq et al., 2014) is the origin of the
//! MWCS formulation. Deliberate differences from SeisDvv.jl are listed in
//! this crate's `PORTING.md`.

pub mod dtw;
pub mod error;
pub mod fit;
pub mod input;
pub mod mwcs;
pub mod stretching;
pub mod wcc;

pub use dtw::{MAX_DTW_CELLS, dtw};
pub use error::{DvvError, Result};
pub use input::{Input, MAX_SPECTRUM_VALUES, STATUS, Segment, Side, Status};
pub use mwcs::mwcs;
pub use stretching::{MAX_STRETCH, stretching};
pub use wcc::wcc;

#[cfg(test)]
pub(crate) mod testdata {
    use ndarray::{Array1, Array2};

    /// A decaying, noise-like coda at lag `t` (s): 40 sines of 0.5 to
    /// 3 Hz with scattered phases.
    pub fn coda(t: f64) -> f64 {
        let tau = 2.0 * std::f64::consts::PI;
        (-t.abs() / 30.0).exp()
            * (0..40)
                .map(|k| {
                    let f = 0.5 + 2.5 * f64::from(k) / 39.0;
                    let phase = (f64::from(k) * 2.399_963_229_728_653) % tau;
                    (tau * f * t + phase).sin()
                })
                .sum::<f64>()
    }

    /// A reference coda of `n` samples from lag `start` and current codas
    /// of the velocity changes `dvv` (`current(t) = reference(t (1 + dvv))`).
    pub fn pair(dvv: &[f64], fs: f64, start: f64, n: usize) -> (Array1<f64>, Array2<f64>) {
        let lag = |i: usize| start + i as f64 / fs;
        let r = Array1::from_shape_fn(n, |i| coda(lag(i)));
        let c = Array2::from_shape_fn((dvv.len(), n), |(k, i)| coda(lag(i) * (1.0 + dvv[k])));
        (r, c)
    }
}
