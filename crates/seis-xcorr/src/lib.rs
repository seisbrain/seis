//! Differential times from waveform cross-correlation: for pairs of events
//! picked at the same station, the delay between their waveforms around
//! the picks, measured by normalized cross-correlation with subsample
//! precision, and the differential travel time it gives (the dt.cc of
//! HypoDD and the xcordata of GrowClust).
//!
//! # Method
//!
//! * **Windows.** For each pair, the window `[pick - pre, pick + post]` of
//!   event 1 (rounded to whole samples around the pick's nearest sample)
//!   is the template; it is compared with every equally long window of
//!   event 2's trace within `max_lag` of event 2's pick. The traces are
//!   measured as given: filter them first (zero phase adds no phase delay).
//! * **Correlation.** Pearson's coefficient of the template and each
//!   window, both demeaned ([`correlate::normalized`]; ObsPy's
//!   ``correlate_template(..., normalize="full")``), summed directly or by
//!   real FFTs for long windows.
//! * **Peak.** The largest coefficient (the largest in size with
//!   `allow_negative`, for polarity reversals), refined between samples by
//!   a cosine through it and its neighbours ([`correlate::interpolate`]),
//!   which unlike a parabola is unbiased for band-limited signals. A peak
//!   at the largest lag searched is not a measurement.
//! * **Components.** A row may hold several components (the horizontals
//!   of an S pick): their correlation functions are averaged before the
//!   peak is taken.
//! * **Lag and dt.** `lag` is the time to add to pick 2 to align it with
//!   pick 1, the picks' offsets from their nearest samples included, and
//!   `dt = travel_time_1 - travel_time_2 - lag`, the differential travel
//!   time.
//!
//! Rows run in parallel on the current rayon pool; each depends only on its
//! own inputs, so results do not depend on the number of threads. Bad data
//! fails only its row, with a [`Status`].
//!
//! # Alignment by similarity
//!
//! [`align::cluster`] correlates every pair of traces, clusters them
//! (the dendrogram of [`linkage`], in SciPy's format) and shifts them to
//! line up their waveforms, walking that dendrogram
//! with the lags of the pairs, as Detex does (Derrick Chambers,
//! <https://github.com/d-chambers/Detex>, BSD-3-Clause), with the
//! correlation and peak refinement above. See the module
//! [`align`] for the method and `PORTING.md` for the differences from
//! Detex.
//!
//! # Subspace detection
//!
//! [`subspace`] runs detectors of many waveforms over continuous records:
//! the share of the energy of each window that is in the space of the few
//! waveforms of a detector (Harris, 2006).

pub mod align;
pub mod correlate;
pub mod error;
pub mod linkage;
pub mod measure;
pub mod subspace;

pub use error::{Result, XcorrError};
pub use measure::{MAX_ROWS, Measurements, Params, Rows, Status, measure};

/// A Gabor wavelet of `freq` Hz at `t0` s, `n` samples at `rate` Hz,
/// plus `noise` times a deterministic noise of `seed`.
#[cfg(test)]
fn wavelet(n: usize, rate: f64, t0: f64, freq: f64, noise: f64, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|k| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let r = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            let t = k as f64 / rate - t0;
            (-(t * freq / 0.6).powi(2)).exp() * (2.0 * std::f64::consts::PI * freq * t).cos()
                + noise * r
        })
        .collect()
}
