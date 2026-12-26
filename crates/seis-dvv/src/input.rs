//! The waveforms, the lag window and the status of a measurement.

use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;
use seis_check::{finite, positive};

use crate::error::{DvvError, Result};

/// A lag window bound may fall this fraction of a sample outside the
/// traces (rounding of the bounds).
const SAMPLE_TOLERANCE: f64 = 1e-6;

/// The side of zero lag the lag window covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Positive lags, `[lag_min, lag_max]` (the causal side of a
    /// correlation function; an event coda).
    Causal,
    /// Negative lags, `[-lag_max, -lag_min]`.
    Acausal,
    /// Every side that the waveforms have, measured together: both of a
    /// correlation function, the positive lags of an event coda.
    Both,
}

impl Side {
    /// The names, as the bindings take them.
    pub const NAMES: [&'static str; 3] = ["causal", "acausal", "both"];

    /// The side named `name` ([`Side::NAMES`]).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "causal" => Ok(Self::Causal),
            "acausal" => Ok(Self::Acausal),
            "both" => Ok(Self::Both),
            _ => Err(DvvError::invalid(format!(
                "side: must be one of {:?}, got {name:?}",
                Self::NAMES
            ))),
        }
    }

    /// The side's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Causal => "causal",
            Self::Acausal => "acausal",
            Self::Both => "both",
        }
    }
}

/// The waveforms of a measurement: one reference and the current traces,
/// all sampled on one lag axis: sample `i` is at lag
/// `start_lag + i / sampling_rate` (s).
#[derive(Debug, Clone)]
pub struct Input<'a> {
    /// The reference waveform.
    pub reference: ArrayView1<'a, f64>,
    /// The current waveforms, one per row, as long as the reference.
    pub current: ArrayView2<'a, f64>,
    /// Samples per second (Hz).
    pub sampling_rate: f64,
    /// The lag of the first sample (s): 0 for a coda that starts at the
    /// origin time, `-lag_max` for a correlation function of lags
    /// `-lag_max..=lag_max`.
    pub start_lag: f64,
}

/// A run of consecutive samples of the lag window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// The first sample.
    pub first: usize,
    /// The number of samples.
    pub len: usize,
}

impl Segment {
    /// The samples, `first..first + len`.
    #[must_use]
    pub fn range(self) -> std::ops::Range<usize> {
        self.first..self.first + self.len
    }
}

/// The lag window in samples: one segment, or two for [`Side::Both`]
/// (acausal first).
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    pub segments: Vec<Segment>,
    pub sampling_rate: f64,
    pub start_lag: f64,
}

impl Geometry {
    /// The lag of sample `i` (s).
    pub fn lag(&self, i: usize) -> f64 {
        self.start_lag + i as f64 / self.sampling_rate
    }

    /// The window's samples, segment after segment.
    pub fn samples(&self) -> impl Iterator<Item = usize> + '_ {
        self.segments.iter().flat_map(|s| s.range())
    }

    /// The number of samples in the window.
    pub fn len(&self) -> usize {
        self.segments.iter().map(|s| s.len).sum()
    }

    /// The smallest and largest size of a lag in the window (s).
    pub fn lag_extent(&self) -> (f64, f64) {
        self.samples()
            .map(|i| self.lag(i).abs())
            .fold((f64::INFINITY, 0.0), |(lo, hi), t| (lo.min(t), hi.max(t)))
    }
}

/// The lag window `(lag_min, lag_max)`, required and checked.
pub(crate) fn lag_window(window: Option<(f64, f64)>) -> Result<(f64, f64)> {
    let Some((lo, hi)) = window else {
        return Err(DvvError::invalid("lag_min and lag_max are required (s)"));
    };
    if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi > lo) {
        return Err(DvvError::invalid(format!(
            "lag_min and lag_max: must have 0 <= lag_min < lag_max (s), got {lo} and {hi}"
        )));
    }
    Ok((lo, hi))
}

/// The frequency band `(frequency_min, frequency_max)`, required and checked.
pub(crate) fn band(frequency_min: Option<f64>, frequency_max: Option<f64>) -> Result<(f64, f64)> {
    let (Some(lo), Some(hi)) = (frequency_min, frequency_max) else {
        return Err(DvvError::invalid(
            "frequency_min and frequency_max are required: the band the traces were \
             filtered to (Hz)",
        ));
    };
    positive("frequency_min", lo)?;
    positive("frequency_max", hi)?;
    if hi <= lo {
        return Err(DvvError::invalid(format!(
            "frequency_max ({hi}) must be above frequency_min ({lo})"
        )));
    }
    Ok((lo, hi))
}

impl Input<'_> {
    /// Checks the waveforms and returns the lag window in samples.
    pub(crate) fn geometry(&self, window: (f64, f64), side: Side) -> Result<Geometry> {
        positive("sampling_rate", self.sampling_rate)?;
        finite("start_lag", self.start_lag)?;
        let n = self.reference.len();
        if n < 2 {
            return Err(DvvError::invalid(format!(
                "the reference needs at least 2 samples, not {n}"
            )));
        }
        if self.current.ncols() != n {
            return Err(DvvError::invalid(format!(
                "the current traces have {} samples, the reference {n}: they must match",
                self.current.ncols()
            )));
        }
        if !self.reference.iter().all(|v| v.is_finite()) {
            return Err(DvvError::invalid("the reference has non-finite samples"));
        }
        let fs = self.sampling_rate;
        let end_lag = self.start_lag + (n - 1) as f64 / fs;
        let segment = |lo: f64, hi: f64| -> Result<Segment> {
            let first = ((lo - self.start_lag) * fs - SAMPLE_TOLERANCE).ceil();
            let last = ((hi - self.start_lag) * fs + SAMPLE_TOLERANCE).floor();
            if first < 0.0 || last > (n - 1) as f64 {
                return Err(DvvError::invalid(format!(
                    "lag_min and lag_max: the waveforms have lags from {} to {end_lag} s, not \
                     {lo} to {hi} s; change lag_min and lag_max, side or zero_lag",
                    self.start_lag
                )));
            }
            if last - first < 1.0 {
                return Err(DvvError::invalid(format!(
                    "lag_min and lag_max: lags {lo} to {hi} s hold fewer than 2 samples"
                )));
            }
            Ok(Segment {
                first: first as usize,
                len: (last - first) as usize + 1,
            })
        };
        let (lo, hi) = window;
        let segments = match side {
            // (a side without a lag, zero apart, isn't there)
            Side::Both if self.start_lag * fs > -SAMPLE_TOLERANCE => vec![segment(lo, hi)?],
            Side::Both if end_lag * fs < SAMPLE_TOLERANCE => vec![segment(-hi, -lo)?],
            Side::Causal => vec![segment(lo, hi)?],
            Side::Acausal => vec![segment(-hi, -lo)?],
            Side::Both => {
                let (a, c) = (segment(-hi, -lo)?, segment(lo, hi)?);
                if a.first + a.len > c.first {
                    return Err(DvvError::invalid(
                        "lag_min and lag_max: with side=\"both\" and lag_min 0 the two sides share \
                         the zero-lag sample; use lag_min > 0",
                    ));
                }
                vec![a, c]
            }
        };
        let g = Geometry {
            segments,
            sampling_rate: fs,
            start_lag: self.start_lag,
        };
        if g.segments.iter().any(|s| constant(self.reference, *s)) {
            return Err(DvvError::invalid(
                "the reference is constant in the lag window (or on one side of it)",
            ));
        }
        Ok(g)
    }
}

/// The status of a current trace (the `status` of each output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum Status {
    /// Measured.
    Measured = 0,
    /// The current trace has non-finite samples.
    NotFinite = 1,
    /// The current trace is constant in the lag window (or on one side
    /// of it).
    Flat = 2,
    /// Too few windows passed the selection for the fit of delay against
    /// lag (MWCS, WCC).
    TooFewWindows = 3,
    /// The best stretch is at the edge of the search (`|dv/v|` reaches
    /// `max_dvv`).
    AtSearchLimit = 4,
    /// No stretch gives a positive correlation.
    NoCorrelation = 5,
    /// The trace does not match the reference (sampling rate or number of
    /// samples); set by ``seis.dvv``, which measures only matching
    /// traces.
    Mismatch = 6,
}

/// Every status code with its meaning.
pub const STATUS: [(Status, &str); 7] = [
    (Status::Measured, "measured"),
    (Status::NotFinite, "non-finite samples in the current trace"),
    (
        Status::Flat,
        "current trace constant in the lag window (or on one side of it)",
    ),
    (
        Status::TooFewWindows,
        "too few usable windows for the fit of delay against lag",
    ),
    (
        Status::AtSearchLimit,
        "best stretch at the edge of the search (|dv/v| reaches max_dvv)",
    ),
    (Status::NoCorrelation, "no positive correlation"),
    (
        Status::Mismatch,
        "sampling rate, number of samples or first lag differs from the reference",
    ),
];

/// `f(workspace, row)` for every current trace, in parallel on the current
/// rayon pool, in row order. Each row depends only on its own inputs, so
/// the results do not depend on the number of threads.
pub(crate) fn per_row<W, T, I, F>(rows: usize, init: I, f: F) -> Vec<T>
where
    T: Send,
    I: Fn() -> W + Sync + Send,
    F: Fn(&mut W, usize) -> T + Sync + Send,
{
    (0..rows).into_par_iter().map_init(init, f).collect()
}

/// Whether `x` is constant over `s`: a side that carries nothing to
/// measure (a silent side would let DTW pick any shift there).
fn constant<'a>(x: impl Into<ArrayView1<'a, f64>>, s: Segment) -> bool {
    let x = x.into();
    let first = x[s.first];
    (s.first + 1..s.first + s.len).all(|i| x[i] == first)
}

/// The status of `current` before measuring: non-finite samples anywhere,
/// or constant in the lag window or on one side of it.
pub(crate) fn check_row(current: &[f64], g: &Geometry) -> std::result::Result<(), Status> {
    if !current.iter().all(|v| v.is_finite()) {
        return Err(Status::NotFinite);
    }
    if g.segments.iter().any(|s| constant(current, *s)) {
        return Err(Status::Flat);
    }
    Ok(())
}

/// Sliding windows of `len` samples (at most a segment's), `step` apart,
/// inside each segment: their first samples.
pub(crate) fn windows(g: &Geometry, len: usize, step: usize) -> Vec<usize> {
    g.segments
        .iter()
        .flat_map(|s| (s.first..=s.first + s.len - len).step_by(step))
        .collect()
}

/// Most values of the spectra of the reference windows that MWCS and WCC
/// keep (16 bytes each).
pub const MAX_SPECTRUM_VALUES: usize = 1 << 26;

/// Checks `window_length` (required) and `window_step` (s): finite and
/// positive. Returns the length.
pub(crate) fn window_seconds(length: Option<f64>, step: Option<f64>) -> Result<f64> {
    let Some(length) = length else {
        return Err(DvvError::invalid("window_length is required (s)"));
    };
    positive("window_length", length)?;
    if let Some(s) = step {
        positive("window_step", s)?;
    }
    Ok(length)
}

/// Checks that `windows` spectra of `values` values each fit in
/// [`MAX_SPECTRUM_VALUES`].
pub(crate) fn check_spectra(windows: usize, values: usize) -> Result<()> {
    if windows.saturating_mul(values) > MAX_SPECTRUM_VALUES {
        return Err(DvvError::invalid(format!(
            "{windows} windows of {values} spectral values exceed {MAX_SPECTRUM_VALUES}; \
             raise window_step, or shorten window_length or the lag window"
        )));
    }
    Ok(())
}

/// The window length and step in samples (`round(seconds * rate)`); the
/// step defaults to half the length.
pub(crate) fn window_samples(
    g: &Geometry,
    length: Option<f64>,
    step: Option<f64>,
    min_len: usize,
) -> Result<(usize, usize)> {
    let length = window_seconds(length, step)?;
    let len = (length * g.sampling_rate).round();
    let shortest = g.segments.iter().map(|s| s.len).min().unwrap_or(0);
    if len < min_len as f64 || len > shortest as f64 {
        return Err(DvvError::invalid(format!(
            "window_length ({length} s) must hold {min_len} to {shortest} samples (the lag \
             window), not {len}"
        )));
    }
    let len = len as usize;
    let step = match step {
        Some(s) => ((s * g.sampling_rate).round() as usize).max(1),
        None => (len / 2).max(1),
    };
    Ok((len, step))
}

/// The samples of `row` as a slice: borrowed when contiguous, else copied
/// into `buf`.
pub(crate) fn row_slice<'a>(row: ArrayView1<'a, f64>, buf: &'a mut Vec<f64>) -> &'a [f64] {
    match row.to_slice() {
        Some(s) => s,
        None => {
            buf.clear();
            buf.extend(row.iter());
            buf
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2};

    fn input(n: usize, start_lag: f64) -> (Array1<f64>, Array2<f64>, f64) {
        (
            Array1::from_shape_fn(n, |i| i as f64),
            Array2::zeros((2, n)),
            start_lag,
        )
    }

    #[test]
    fn a_constant_side_is_not_measured() {
        // Lags -5..5 s at 10 Hz; the acausal side silent.
        let wave = |i: usize| if i < 50 { 0.0 } else { (i as f64).sin() };
        let r = Array1::from_shape_fn(101, wave);
        let mut c = Array2::from_shape_fn((2, 101), |(_, i)| (i as f64).sin());
        c.row_mut(1).iter_mut().take(50).for_each(|v| *v = 0.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: -5.0,
        };
        assert!(inp.geometry((1.0, 4.0), Side::Both).is_err());
        assert!(inp.geometry((1.0, 4.0), Side::Causal).is_ok());
        let full = Array1::from_shape_fn(101, |i| (i as f64).sin());
        let inp = Input {
            reference: full.view(),
            ..inp
        };
        let g = inp.geometry((1.0, 4.0), Side::Both).unwrap();
        let row = |k: usize| c.row(k).to_vec();
        assert_eq!(check_row(&row(0), &g), Ok(()));
        assert_eq!(check_row(&row(1), &g), Err(Status::Flat));
    }

    #[test]
    fn side_names_round_trip() {
        for name in Side::NAMES {
            assert_eq!(Side::from_name(name).unwrap().name(), name);
        }
        assert!(Side::from_name("left").is_err());
    }

    #[test]
    fn segments_of_each_side() {
        let (r, c, start) = input(201, -10.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: start,
        };
        let g = inp.geometry((2.0, 5.0), Side::Causal).unwrap();
        assert_eq!(
            g.segments,
            vec![Segment {
                first: 120,
                len: 31
            }]
        );
        assert!((g.lag(120) - 2.0).abs() < 1e-12);
        let g = inp.geometry((2.0, 5.0), Side::Acausal).unwrap();
        assert_eq!(g.segments, vec![Segment { first: 50, len: 31 }]);
        let g = inp.geometry((2.0, 5.0), Side::Both).unwrap();
        assert_eq!(g.len(), 62);
        assert_eq!(g.lag_extent(), (2.0, 5.0));
        assert!(inp.geometry((0.0, 5.0), Side::Both).is_err());
        // lags on one side of zero only, from it or from beyond it: that side
        for start in [0.0, 1.0] {
            let one = Input {
                start_lag: start,
                ..inp.clone()
            };
            let g = one.geometry((2.0, 5.0), Side::Both).unwrap();
            let first = 20 - (10.0 * start) as usize;
            assert_eq!(g.segments, vec![Segment { first, len: 31 }]);
            assert!(one.geometry((0.0, 5.0), Side::Both).is_ok() == (start == 0.0));
            let other = Input {
                start_lag: -20.0 - start,
                ..inp.clone()
            };
            let g = other.geometry((2.0, 5.0), Side::Both).unwrap();
            let first = 150 + (10.0 * start) as usize;
            assert_eq!(g.segments, vec![Segment { first, len: 31 }]);
        }
        // some negative lags, but not those of the window
        let part = Input {
            start_lag: -1.0,
            ..inp.clone()
        };
        assert!(part.geometry((2.0, 5.0), Side::Both).is_err());
        assert!(part.geometry((2.0, 5.0), Side::Causal).is_ok());
        assert!(inp.geometry((2.0, 10.5), Side::Causal).is_err());
        assert!(inp.geometry((2.0, 2.05), Side::Causal).is_err());
    }

    #[test]
    fn rejects_bad_inputs() {
        let (r, c, _) = input(20, 0.0);
        let ok = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        assert!(ok.geometry((0.0, 1.0), Side::Causal).is_ok());
        let bad_rate = Input {
            sampling_rate: 0.0,
            ..ok.clone()
        };
        assert!(bad_rate.geometry((0.0, 1.0), Side::Causal).is_err());
        let bad_start = Input {
            start_lag: f64::NAN,
            ..ok.clone()
        };
        assert!(bad_start.geometry((0.0, 1.0), Side::Causal).is_err());
        let short = Array1::zeros(1);
        let c1 = Array2::zeros((1, 1));
        let tiny = Input {
            reference: short.view(),
            current: c1.view(),
            ..ok.clone()
        };
        assert!(tiny.geometry((0.0, 1.0), Side::Causal).is_err());
        let c2 = Array2::zeros((1, 19));
        let mismatch = Input {
            current: c2.view(),
            ..ok.clone()
        };
        assert!(mismatch.geometry((0.0, 1.0), Side::Causal).is_err());
        let mut nan = r.clone();
        nan[3] = f64::NAN;
        let nan_ref = Input {
            reference: nan.view(),
            ..ok
        };
        assert!(nan_ref.geometry((0.0, 1.0), Side::Causal).is_err());
        let flat = Array1::from_elem(20, 2.0);
        let flat_ref = Input {
            reference: flat.view(),
            ..nan_ref
        };
        assert!(flat_ref.geometry((0.0, 1.0), Side::Causal).is_err());
    }

    #[test]
    fn checks_parameters() {
        assert!(lag_window(None).is_err());
        assert!(lag_window(Some((1.0, 1.0))).is_err());
        assert!(lag_window(Some((-1.0, 1.0))).is_err());
        assert_eq!(lag_window(Some((0.0, 1.0))).unwrap(), (0.0, 1.0));
        assert!(band(None, Some(1.0)).is_err());
        assert!(band(Some(2.0), Some(1.0)).is_err());
        assert!(band(Some(0.0), Some(1.0)).is_err());
        assert_eq!(band(Some(1.0), Some(2.0)).unwrap(), (1.0, 2.0));
    }
}
