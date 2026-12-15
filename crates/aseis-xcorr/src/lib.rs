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
//!   event 2's trace within `max_lag` of event 2's pick.
//! * **Filter (optional).** A Butterworth bandpass, highpass or lowpass
//!   ([`aseis_waveform::filter`], ObsPy's design), zero phase by default:
//!   both events get the same filter, so a causal one would shift both
//!   alike, but zero phase keeps the waveform where the pick puts it, so
//!   `pre` and `post` frame the same arrival filtered or not. Each pick's
//!   data is filtered once with `padding` more on each side (where the
//!   trace has it), demeaned and tapered over that padding, which is then
//!   dropped.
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
//!   peak is taken, or the component with the best peak is used
//!   ([`Combine`]).
//! * **Lag and dt.** `lag` is the time to add to pick 2 to align it with
//!   pick 1, the picks' offsets from their nearest samples included, and
//!   `dt = travel_time_1 - travel_time_2 - lag`, the differential travel
//!   time.
//!
//! Rows run in parallel on the current rayon pool; each depends only on its
//! own inputs, so results do not depend on the number of threads. Bad data
//! fails only its row, with a [`Status`].

pub mod correlate;
pub mod error;
pub mod measure;

pub use error::{Result, XcorrError};
pub use measure::{
    Combine, MAX_ROWS, MAX_SAMPLES, Measurements, Params, Rows, STATUS, Status, measure,
};
