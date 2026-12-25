//! Displacement amplitude spectra of signal and noise windows, following
//! SourceSpec's choices (Satriano, 2025; `ssp_build_spectra.py`):
//!
//! 1. Each window (seconds from its trace's start, rounded to samples, the
//!    end sample included; zero-padded where it leaves the trace) is
//!    tapered with ObsPy's cosine taper over `taper_halfwidth` of its
//!    length at each end. The noise window is as long as the signal
//!    window and ends where the given noise window ends.
//! 2. Its amplitude spectrum is `|DFT| · Δt` (m·s for displacement)
//!    without the zero frequency (and without the Nyquist frequency of an
//!    even length).
//! 3. Velocity (or acceleration) is integrated to displacement in the
//!    frequency domain: divided by `2π f` (or its square).
//! 4. The spectrum is cut to `[frequency_min, frequency_max]`, and to
//!    [`NYQUIST_SHARE`] of the trace's Nyquist frequency if that is lower,
//!    keeping the frequencies nearest to both ends.
//! 5. It is smoothed in log10 frequency: interpolated onto log-spaced
//!    frequencies with the spacing of its last two frequencies, smoothed
//!    with a Hann window `smooth_width` decades wide (SourceSpec's
//!    `smooth`, reflected ends), interpolated back to its frequencies, and
//!    sampled on the common log-spaced grid (step `smooth_width / 5`
//!    decades from `frequency_min`).
//! 6. The components of a group (one instrument) form a combined spectrum,
//!    the root of the summed squares (SourceSpec's "H"), of the signal and
//!    of the noise.
//! 7. The weight of each spectrum is SourceSpec's noise weighting: the
//!    log10 of the signal-to-noise ratio of the smoothed spectra, smoothed
//!    again, normalized to 1, tapered at low frequencies, set to 1e-9 at
//!    and below [`WEIGHT_CUT`] on the spectrum's own frequencies, then
//!    interpolated to the grid (so values between 1e-9 and the cut remain
//!    next to a cutoff) and normalized again (a value not positive becomes
//!    0.001).
//!    Without noise (all zero) the weight is 1.
//!
//! Rows run in parallel; each depends only on its own data (and its group's
//! window length), so results do not depend on the number of threads.

use seis_check::{check_size, nonnegative, positive, require_len};
use std::f64::consts::PI;

use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;
use realfft::RealFftPlanner;

use crate::error::{Result, SourceError};

/// Default length of the signal window (s), SourceSpec's ``win_length``;
/// the catalog layer's, which sets the windows.
pub const WINDOW_LENGTH: f64 = 5.0;
/// Default time of the signal window before the pick (s), SourceSpec's
/// ``pre``.
pub const PRE: f64 = 1.0;
/// Default start of the noise window before the P pick (s), SourceSpec's
/// ``noise_pre_time``.
pub const NOISE_PRE_TIME: f64 = 6.0;

/// The share of a trace's Nyquist frequency up to which it is used: the
/// filter of a digitizer before it samples begins above it.
pub const NYQUIST_SHARE: f64 = 0.8;

/// The noise weight at and below which a frequency hardly counts, SourceSpec's.
pub const WEIGHT_CUT: f64 = 0.2;

/// The largest number of rows (windows) of one call.
pub const MAX_ROWS: usize = 1 << 24;
/// The largest window, in samples.
pub const MAX_WINDOW: usize = 1 << 26;
/// The largest number of frequencies of the grid.
pub const MAX_FREQUENCIES: usize = 1 << 16;
/// The largest number of values (spectra times frequencies) of one output
/// matrix (512 MiB of f64).
pub const MAX_CELLS: usize = 1 << 26;

/// Status codes of a spectrum (0 is success).
pub const STATUS: [(i64, &str); 6] = [
    (0, "spectrum computed"),
    (1, "window more than a quarter outside its trace"),
    (2, "window too short or out of the frequency band"),
    (3, "non-finite samples in a window"),
    (
        4,
        "components of different sampling rates or window lengths",
    ),
    (5, "no usable component"),
];

/// What the traces hold: integrated to displacement `n` times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    /// Ground displacement (m).
    Displacement,
    /// Ground velocity (m/s).
    Velocity,
    /// Ground acceleration (m/s²).
    Acceleration,
}

impl Motion {
    /// The number of integrations to displacement.
    #[must_use]
    pub fn integrations(self) -> i32 {
        match self {
            Self::Displacement => 0,
            Self::Velocity => 1,
            Self::Acceleration => 2,
        }
    }
}

/// Parameters of [`spectra`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpectraParams {
    /// Fraction of each window tapered at each end (ObsPy's cosine taper
    /// with `p = 2 taper_halfwidth`), in [0, 0.5].
    pub taper_halfwidth: f64,
    /// Width of the smoothing window, in decades of frequency.
    pub smooth_width: f64,
    /// Lowest frequency of the spectra (Hz).
    pub frequency_min: f64,
    /// Highest frequency of the spectra (Hz).
    pub frequency_max: f64,
    /// What the traces hold.
    pub motion: Motion,
}

impl Default for SpectraParams {
    fn default() -> Self {
        Self {
            taper_halfwidth: 0.05,
            smooth_width: 0.2,
            frequency_min: 0.5,
            frequency_max: 30.0,
            motion: Motion::Velocity,
        }
    }
}

impl SpectraParams {
    /// Check the parameters.
    ///
    /// # Errors
    /// For a value out of range.
    pub fn validate(&self) -> Result<()> {
        nonnegative("taper_halfwidth", self.taper_halfwidth)?;
        if self.taper_halfwidth > 0.5 {
            return Err(SourceError::invalid(format!(
                "taper_halfwidth must be at most 0.5, got {}",
                self.taper_halfwidth
            )));
        }
        positive("spectral_smooth_width_decades", self.smooth_width)?;
        positive("frequency_min", self.frequency_min)?;
        positive("frequency_max", self.frequency_max)?;
        if self.frequency_max <= self.frequency_min {
            return Err(SourceError::invalid(format!(
                "frequency_max ({}) must be above frequency_min ({})",
                self.frequency_max, self.frequency_min
            )));
        }
        let n = grid_len(self);
        if n > MAX_FREQUENCIES {
            return Err(SourceError::invalid(format!(
                "the frequency grid would have {n} frequencies, more than {MAX_FREQUENCIES}; \
                 widen spectral_smooth_width_decades or narrow the band"
            )));
        }
        Ok(())
    }

    /// The common log-spaced grid (Hz).
    #[must_use]
    pub fn grid(&self) -> Vec<f64> {
        let (l0, step) = (self.frequency_min.log10(), self.smooth_width / 5.0);
        (0..grid_len(self))
            .map(|k| 10f64.powf(l0 + k as f64 * step))
            .collect()
    }
}

/// The number of grid frequencies; more than [`MAX_FREQUENCIES`] for a
/// grid too fine to count (or not finite).
fn grid_len(p: &SpectraParams) -> usize {
    let span = (p.frequency_max.log10() - p.frequency_min.log10()) / (p.smooth_width / 5.0);
    if span.is_nan() || span >= MAX_FREQUENCIES as f64 {
        MAX_FREQUENCIES + 1
    } else if span < 0.0 {
        0
    } else {
        (span + 1e-9).floor() as usize + 1
    }
}

/// The windows: row `i` is a window of trace `trace[i]`, its signal from
/// `signal_start[i]` to `signal_end[i]` and its noise from
/// `noise_start[i]` to `noise_end[i]` (s from the trace's first sample).
/// Rows of one `group` (>= 0; -1 for none) are the components of one
/// instrument, combined into one more spectrum.
#[derive(Debug, Clone, Copy)]
pub struct Rows<'a> {
    /// Trace of each row.
    pub trace: ArrayView1<'a, i64>,
    /// Signal window start (s from the trace start).
    pub signal_start: ArrayView1<'a, f64>,
    /// Signal window end (s).
    pub signal_end: ArrayView1<'a, f64>,
    /// Noise window start (s).
    pub noise_start: ArrayView1<'a, f64>,
    /// Noise window end (s).
    pub noise_end: ArrayView1<'a, f64>,
    /// Group of each row (-1: none).
    pub group: ArrayView1<'a, i64>,
}

/// The spectra: the rows in input order, then one combined spectrum per
/// group (in order of first appearance).
#[derive(Debug, Clone, PartialEq)]
pub struct Spectra {
    /// The common frequency grid (Hz).
    pub frequency: Vec<f64>,
    /// Signal displacement amplitude spectra (m·s), `(spectra, frequencies)`;
    /// NaN outside a spectrum's frequencies or where its status is not 0.
    pub signal: Array2<f64>,
    /// Noise displacement amplitude spectra (m·s).
    pub noise: Array2<f64>,
    /// Weights for the fit (SourceSpec's noise weighting), in (0, 1].
    pub weight: Array2<f64>,
    /// Mean spectral signal-to-noise ratio (NaN without noise).
    pub snr: Vec<f64>,
    /// The input row of a spectrum (-1 for a combined one).
    pub row: Vec<i64>,
    /// The group of a spectrum (-1 for none).
    pub group: Vec<i64>,
    /// Status code ([`STATUS`]).
    pub status: Vec<i64>,
    /// Samples in the window (0 where not computed).
    pub n_samples: Vec<i64>,
}

/// A spectrum on linear frequencies and on the grid.
#[derive(Debug, Clone, Default)]
struct Spec {
    freq: Vec<f64>,
    signal: Vec<f64>,
    noise: Vec<f64>,
    signal_grid: Vec<f64>,
    noise_grid: Vec<f64>,
}

/// Linear interpolation of `(x, y)` (x increasing, at least 2 points) at
/// `t`, extrapolating with the end segments (SciPy's ``interp1d(...,
/// fill_value="extrapolate")``).
pub(crate) fn interp(x: &[f64], y: &[f64], t: f64) -> f64 {
    debug_assert!(x.len() >= 2 && x.len() == y.len());
    let n = x.len();
    let i = x.partition_point(|&v| v < t).clamp(1, n - 1);
    let (x0, x1, y0, y1) = (x[i - 1], x[i], y[i - 1], y[i]);
    y0 + (t - x0) * (y1 - y0) / (x1 - x0)
}

/// SourceSpec's ``smooth(signal, window_len, "hanning")``: a Hann window
/// convolution with the ends reflected about the end values.
fn hann_smooth(x: &[f64], w: usize) -> Vec<f64> {
    let n = x.len();
    if w < 3 || n < w {
        return x.to_vec();
    }
    let mut s = Vec::with_capacity(n + 2 * w - 1);
    s.extend((0..w).map(|j| 2.0 * x[0] - x[w - 1 - j]));
    s.extend_from_slice(x);
    s.extend((0..w - 1).map(|j| 2.0 * x[n - 1] - x[n - 1 - j]));
    let h: Vec<f64> = (0..w)
        .map(|k| 0.5 - 0.5 * (2.0 * PI * k as f64 / (w - 1) as f64).cos())
        .collect();
    let total: f64 = h.iter().sum();
    let half = (w - 1) / 2;
    (0..n)
        .map(|t| {
            // numpy ``convolve(h, s, "same")[t + w]``.
            let c = t + w + half;
            let v: f64 = (0..w).map(|j| h[j] * s[c - j]).sum();
            let v = v / total;
            if v.is_nan() { x[t] } else { v }
        })
        .collect()
}

/// SourceSpec's ``_smooth_spectrum`` of `data` on increasing frequencies
/// `freq` (at least 2): the smoothed data on `freq` and the fine
/// log-spaced grid with its smoothed values (to sample the result).
pub(crate) fn smooth_spectrum(
    freq: &[f64],
    data: &[f64],
    width: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = freq.len();
    let lf0 = freq[0].log10();
    let lf1 = freq[n - 1].log10();
    let step = lf1 - freq[n - 2].log10();
    // numpy ``arange(lf0, lf1 + step, step)``.
    let count = (((lf1 + step) - lf0) / step).ceil().max(1.0) as usize;
    let fine: Vec<f64> = (0..count)
        .map(|k| 10f64.powf(lf0 + k as f64 * step))
        .collect();
    let floor = data.iter().copied().fold(f64::INFINITY, f64::min);
    let on_fine: Vec<f64> = fine
        .iter()
        .map(|&f| {
            let v = interp(freq, data, f);
            if v <= 0.0 { floor } else { v }
        })
        .collect();
    let w = ((width / step).round() as usize).max(1);
    let smoothed = hann_smooth(&on_fine, w);
    let back: Vec<f64> = if fine.len() >= 2 {
        freq.iter()
            .map(|&f| {
                let v = interp(&fine, &smoothed, f);
                if v <= 0.0 { floor } else { v }
            })
            .collect()
    } else {
        data.to_vec()
    };
    (back, fine, smoothed)
}

/// Sample a smoothed spectrum (its fine grid and values, and its
/// smoothed linear values `linear` on `freq`) at the common `grid`: NaN
/// more than one linear frequency step outside `freq`; values at or below
/// 0 take the smallest of `linear` (as SourceSpec).
fn on_grid(freq: &[f64], linear: &[f64], fine: &[f64], smoothed: &[f64], grid: &[f64]) -> Vec<f64> {
    let n = freq.len();
    let df = freq[1] - freq[0];
    // A grid frequency exactly one step outside counts, whichever way the
    // two were rounded.
    let (lo, hi) = (freq[0] * (1.0 - 1e-9) - df, freq[n - 1] * (1.0 + 1e-9) + df);
    let floor = linear.iter().copied().fold(f64::INFINITY, f64::min);
    grid.iter()
        .map(|&g| {
            if g < lo || g > hi {
                return f64::NAN;
            }
            let v = if fine.len() >= 2 {
                interp(fine, smoothed, g)
            } else {
                interp(freq, linear, g)
            };
            if v <= 0.0 { floor } else { v }
        })
        .collect()
}

/// The samples of `data[start .. start + n]` (start may be negative),
/// zero outside the trace, with the number of samples outside.
fn window(data: &[f64], start: i64, n: usize) -> (Vec<f64>, usize) {
    let mut out = vec![0.0; n];
    let mut outside = 0;
    for (k, v) in out.iter_mut().enumerate() {
        let i = start + k as i64;
        if i >= 0 && (i as usize) < data.len() {
            *v = data[i as usize];
        } else {
            outside += 1;
        }
    }
    (out, outside)
}

/// Amplitude spectrum of a tapered window (`|DFT| Δt`), integrated
/// `nint` times, at frequencies `k / (n Δt)` for `k = 1 ..= (n - 1) / 2`.
/// They are computed as `k (1 / (n Δt))`, bit for bit numpy's `fftfreq` and
/// so SourceSpec's: [`band`] compares them with the band's ends, and where an
/// end lies halfway between two of them the rounding decides which is nearest.
fn amplitude(mut x: Vec<f64>, rate: f64, taper: f64, nint: i32) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    seis_waveform::window::cosine_taper_apply(&mut x, 2.0 * taper, true, false);
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut out = fft.make_output_vec();
    fft.process(&mut x, &mut out)
        .expect("buffers have the plan's lengths");
    let dt = 1.0 / rate;
    let m = (n - 1) / 2;
    let step = 1.0 / (n as f64 * dt);
    let freq: Vec<f64> = (1..=m).map(|k| k as f64 * step).collect();
    let amp: Vec<f64> = (1..=m)
        .map(|k| out[k].norm() * dt / (2.0 * PI * freq[k - 1]).powi(nint))
        .collect();
    (freq, amp)
}

/// Indexes of `freq` inside `[fmin, fmax]`, with the frequencies nearest
/// to both ends (SourceSpec's ``Spectrum.slice(..., nearest_sample=True)``).
fn band(freq: &[f64], fmin: f64, fmax: f64) -> Vec<usize> {
    let nearest = |t: f64| {
        let mut best = 0;
        for (i, &f) in freq.iter().enumerate() {
            if (f - t).abs() < (freq[best] - t).abs() {
                best = i;
            }
        }
        best
    };
    let (a, b) = (nearest(fmin), nearest(fmax));
    (0..freq.len())
        .filter(|&i| (freq[i] >= fmin && freq[i] <= fmax) || i == a || i == b)
        .collect()
}

/// The planned window of a row: first sample and length, or a status.
fn plan(
    rows: &Rows<'_>,
    i: usize,
    rate: f64,
    signal: bool,
) -> std::result::Result<(i64, usize), i64> {
    let (s, e) = if signal {
        (rows.signal_start[i], rows.signal_end[i])
    } else {
        (rows.noise_start[i], rows.noise_end[i])
    };
    if !(s.is_finite() && e.is_finite()) || e < s {
        return Err(2);
    }
    let first = (s * rate).round();
    let n = ((e - s) * rate).round() + 1.0;
    if first.abs() > 1e15 || n > MAX_WINDOW as f64 {
        return Err(2);
    }
    Ok((first as i64, n as usize))
}

/// One row's spectra, with `n` samples of signal and of noise.
fn row_spectrum(
    data: &[f64],
    rate: f64,
    signal: (i64, usize),
    noise_start: i64,
    p: &SpectraParams,
    grid: &[f64],
) -> std::result::Result<Spec, i64> {
    let n = signal.1;
    let (sig, out_s) = window(data, signal.0, n);
    let (noi, out_n) = window(data, noise_start, n);
    if out_s * 4 > n || out_n * 4 > n {
        return Err(1);
    }
    if sig.iter().chain(&noi).any(|v| !v.is_finite()) {
        return Err(3);
    }
    let nint = p.motion.integrations();
    let (freq, s_amp) = amplitude(sig, rate, p.taper_halfwidth, nint);
    let (_, n_amp) = amplitude(noi, rate, p.taper_halfwidth, nint);
    let top = p.frequency_max.min(NYQUIST_SHARE * rate / 2.0);
    let idx = band(&freq, p.frequency_min, top);
    if idx.len() < 4 {
        return Err(2);
    }
    let pick = |v: &[f64]| idx.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let (freq, s_amp, n_amp) = (pick(&freq), pick(&s_amp), pick(&n_amp));
    let (s_lin, s_fine, s_smooth) = smooth_spectrum(&freq, &s_amp, p.smooth_width);
    let (n_lin, n_fine, n_smooth) = smooth_spectrum(&freq, &n_amp, p.smooth_width);
    Ok(Spec {
        signal_grid: on_grid(&freq, &s_lin, &s_fine, &s_smooth, grid),
        noise_grid: on_grid(&freq, &n_lin, &n_fine, &n_smooth, grid),
        freq,
        signal: s_lin,
        noise: n_lin,
    })
}

/// SourceSpec's noise weighting of a spectrum on the grid, and its mean
/// spectral signal-to-noise ratio.
fn weight(spec: &Spec, width: f64, grid: &[f64]) -> (Vec<f64>, f64) {
    let valid: Vec<bool> = spec.signal_grid.iter().map(|v| v.is_finite()).collect();
    let uniform = || {
        valid
            .iter()
            .map(|&ok| if ok { 1.0 } else { f64::NAN })
            .collect::<Vec<f64>>()
    };
    if spec.noise.iter().all(|&v| v == 0.0) {
        return (uniform(), f64::NAN);
    }
    let ratio: Vec<f64> = spec
        .signal
        .iter()
        .zip(&spec.noise)
        .map(|(s, n)| s / n)
        .collect();
    let snr = ratio.iter().sum::<f64>() / ratio.len() as f64;
    let logs: Vec<f64> = ratio.iter().map(|r| r.log10()).collect();
    if logs.iter().any(|v| !v.is_finite()) {
        return (uniform(), snr);
    }
    let (mut w, _, _) = smooth_spectrum(&spec.freq, &logs, width);
    let top = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top <= 0.0 {
        let tiny = valid
            .iter()
            .map(|&ok| if ok { 0.001 } else { f64::NAN })
            .collect();
        return (tiny, snr);
    }
    for v in &mut w {
        *v /= top;
    }
    // A cosine taper of the low-frequency half (SourceSpec's
    // ``cosine_taper(..., left_taper=True)`` with width min(0.25, df / 4)).
    let m = w.len();
    let df = spec.freq[1] - spec.freq[0];
    let mut taper = vec![1.0; m];
    seis_waveform::window::cosine_taper_apply(
        &mut taper,
        2.0 * (0.25f64).min(df / 4.0),
        true,
        false,
    );
    for (v, t) in w.iter_mut().zip(&taper).take(m / 2) {
        *v *= t;
    }
    for v in &mut w {
        if *v <= WEIGHT_CUT {
            *v = 1e-9;
        }
    }
    let mut out: Vec<f64> = grid
        .iter()
        .zip(&valid)
        .map(|(&g, &ok)| {
            if ok {
                interp(&spec.freq, &w, g)
            } else {
                f64::NAN
            }
        })
        .collect();
    let top = out
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    for v in out.iter_mut().filter(|v| v.is_finite()) {
        *v /= top;
        if *v <= 0.0 {
            *v = 0.001;
        }
    }
    (out, snr)
}

/// Displacement spectra of the windows `rows` of `traces` (sampled at
/// `rates`, Hz), with their combined spectra per group. See the module
/// documentation for the method.
///
/// # Errors
/// For invalid parameters, arrays of different lengths, a trace index out
/// of range, a sampling rate that is not finite and positive, or more than
/// [`MAX_ROWS`] rows.
pub fn spectra(
    traces: &[&[f64]],
    rates: ArrayView1<'_, f64>,
    rows: &Rows<'_>,
    p: &SpectraParams,
) -> Result<Spectra> {
    p.validate()?;
    let n = rows.trace.len();
    for (name, len) in [
        ("signal_start", rows.signal_start.len()),
        ("signal_end", rows.signal_end.len()),
        ("noise_start", rows.noise_start.len()),
        ("noise_end", rows.noise_end.len()),
        ("group", rows.group.len()),
    ] {
        require_len(name, len, n)?;
    }
    require_len("sampling_rate", rates.len(), traces.len())?;
    if n > MAX_ROWS {
        return Err(SourceError::invalid(format!("more than {MAX_ROWS} rows")));
    }
    for (i, &r) in rates.iter().enumerate() {
        positive("sampling_rate", r).map_err(|e| e.at(i))?;
    }
    for (i, &t) in rows.trace.iter().enumerate() {
        if t < 0 || t as usize >= traces.len() {
            return Err(SourceError::invalid(format!(
                "trace[{i}] = {t} is not a trace index (there are {} traces)",
                traces.len()
            )));
        }
    }
    for (i, &g) in rows.group.iter().enumerate() {
        if g < -1 {
            return Err(SourceError::invalid(format!(
                "group[{i}] = {g} is below -1"
            )));
        }
    }
    let grid = p.grid();
    // Groups in order of first appearance, and each group's window length
    // (the shortest signal window of its members).
    let mut groups: Vec<i64> = Vec::new();
    let mut group_of: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    for &g in rows.group {
        if g >= 0 && !group_of.contains_key(&g) {
            group_of.insert(g, groups.len());
            groups.push(g);
        }
    }
    check_size(
        "spectra times frequencies",
        (n + groups.len()).saturating_mul(grid.len()),
        MAX_CELLS,
    )?;
    // Per row: the signal window (first sample, length) and the noise's
    // first sample, or a status.
    type Planned = std::result::Result<((i64, usize), i64), i64>;
    let planned: Vec<Planned> = (0..n)
        .map(|i| {
            let rate = rates[rows.trace[i] as usize];
            let s = plan(rows, i, rate, true)?;
            let (noise_first, noise_n) = plan(rows, i, rate, false)?;
            // The noise window is as long as the signal's and ends where
            // the given one ends (closest to the signal).
            Ok((s, noise_first + noise_n as i64 - s.1 as i64))
        })
        .collect();
    let mut length = vec![usize::MAX; groups.len()];
    for i in 0..n {
        if let (Ok(((_, len), _)), Some(&k)) = (&planned[i], group_of.get(&rows.group[i])) {
            length[k] = length[k].min(*len);
        }
    }
    let specs: Vec<std::result::Result<(Spec, usize), i64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let ((first, mut len), mut noise_first) = planned[i]?;
            if let Some(&k) = group_of.get(&rows.group[i]) {
                // Truncate the signal (keep its start) and the noise (keep its end).
                noise_first += (len - length[k]) as i64;
                len = length[k];
            }
            if len < 8 {
                return Err(2);
            }
            let t = rows.trace[i] as usize;
            row_spectrum(traces[t], rates[t], (first, len), noise_first, p, &grid).map(|s| (s, len))
        })
        .collect();
    // The combined spectra.
    let combined: Vec<std::result::Result<(Spec, usize), i64>> = groups
        .par_iter()
        .map(|&g| {
            let members: Vec<usize> = (0..n).filter(|&i| rows.group[i] == g).collect();
            let ok: Vec<&(Spec, usize)> = members
                .iter()
                .filter_map(|&i| specs[i].as_ref().ok())
                .collect();
            let Some(first) = ok.first() else {
                return Err(5);
            };
            let rate0 = rates[rows.trace[members[0]] as usize];
            if members
                .iter()
                .any(|&i| rates[rows.trace[i] as usize] != rate0)
                || ok.iter().any(|s| s.0.freq.len() != first.0.freq.len())
            {
                return Err(4);
            }
            let rss = |get: &dyn Fn(&Spec) -> &Vec<f64>| -> Vec<f64> {
                (0..get(&first.0).len())
                    .map(|k| ok.iter().map(|s| get(&s.0)[k].powi(2)).sum::<f64>().sqrt())
                    .collect()
            };
            Ok((
                Spec {
                    freq: first.0.freq.clone(),
                    signal: rss(&|s| &s.signal),
                    noise: rss(&|s| &s.noise),
                    signal_grid: rss(&|s| &s.signal_grid),
                    noise_grid: rss(&|s| &s.noise_grid),
                },
                first.1,
            ))
        })
        .collect();
    let all: Vec<&std::result::Result<(Spec, usize), i64>> =
        specs.iter().chain(&combined).collect();
    let weights: Vec<(Vec<f64>, f64)> = all
        .par_iter()
        .map(|r| match r {
            Ok((s, _)) => weight(s, p.smooth_width, &grid),
            Err(_) => (vec![f64::NAN; grid.len()], f64::NAN),
        })
        .collect();
    let total = all.len();
    let nf = grid.len();
    let mut out = Spectra {
        signal: Array2::from_elem((total, nf), f64::NAN),
        noise: Array2::from_elem((total, nf), f64::NAN),
        weight: Array2::from_elem((total, nf), f64::NAN),
        snr: vec![f64::NAN; total],
        row: (0..n as i64)
            .chain(std::iter::repeat_n(-1, groups.len()))
            .collect(),
        group: rows
            .group
            .iter()
            .copied()
            .chain(groups.iter().copied())
            .collect(),
        status: vec![0; total],
        n_samples: vec![0; total],
        frequency: grid,
    };
    for (k, r) in all.iter().enumerate() {
        match r {
            Ok((s, len)) => {
                for j in 0..nf {
                    out.signal[[k, j]] = s.signal_grid[j];
                    out.noise[[k, j]] = s.noise_grid[j];
                    out.weight[[k, j]] = weights[k].0[j];
                }
                out.snr[k] = weights[k].1;
                out.n_samples[k] = *len as i64;
            }
            Err(code) => out.status[k] = *code,
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array1;
    use proptest::prelude::*;

    #[test]
    fn interpolation_extrapolates() {
        let (x, y) = ([0.0, 1.0, 2.0], [0.0, 2.0, 3.0]);
        assert_relative_eq!(interp(&x, &y, 0.5), 1.0);
        assert_relative_eq!(interp(&x, &y, -1.0), -2.0);
        assert_relative_eq!(interp(&x, &y, 3.0), 4.0);
        assert_relative_eq!(interp(&x, &y, 1.0), 2.0);
    }

    #[test]
    fn hann_smooth_keeps_constants_and_lines() {
        let x = vec![2.0; 20];
        for v in hann_smooth(&x, 5) {
            assert_relative_eq!(v, 2.0, epsilon = 1e-12);
        }
        // A line is kept away from its ends; SourceSpec's reflection
        // repeats the end value, so the first value is 1/3, not 0.
        let x: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let y = hann_smooth(&x, 7);
        for (a, b) in y.iter().zip(&x).skip(3).take(24) {
            assert_relative_eq!(*a, *b, epsilon = 1e-9);
        }
        assert_relative_eq!(y[0], 1.0 / 3.0, epsilon = 1e-12);
        // SourceSpec's end padding repeats the last value too (values of
        // ``sourcespec.ssp_util.smooth(np.arange(30.0), 7)``).
        assert_relative_eq!(y[28], 27.916_666_666_666_667, epsilon = 1e-12);
        assert_relative_eq!(y[29], 28.666_666_666_666_667, epsilon = 1e-12);
        // Too short to smooth: unchanged.
        assert_eq!(hann_smooth(&x[..3], 5), x[..3].to_vec());
    }

    /// The Nyquist frequency is one step above the last frequency of a window
    /// of an even length, where rounding can put it a little further.
    #[test]
    fn the_grid_reaches_one_step_past_the_spectrum() {
        for (n, rate) in [(74, 20.0), (230, 100.0), (70, 200.0)] {
            let mut x = vec![0.0; n];
            x[n / 2] = 1.0;
            let (freq, amp) = amplitude(x, rate, 0.0, 0);
            let (linear, fine, smoothed) = smooth_spectrum(&freq, &amp, 0.1);
            let nyquist = 0.5 * rate;
            let grid = [nyquist, nyquist * 1.001];
            let v = on_grid(&freq, &linear, &fine, &smoothed, &grid);
            assert!(v[0].is_finite() && v[1].is_nan(), "{n} samples: {v:?}");
        }
    }

    /// A band edge halfway between two frequencies of the window: rounding
    /// puts one of them closer, and SourceSpec keeps that of numpy's
    /// frequencies. The values are ``k = int(abs(f - 30.0).argmin()) + 1``
    /// with ``f = numpy.fft.fftfreq(n, 0.01)[1 : (n + 1) // 2]``.
    #[test]
    fn band_edges_between_two_frequencies_round_as_numpy_does() {
        for (n, last) in [
            (285, 86),
            (315, 95),
            (325, 97),
            (345, 103),
            (365, 110),
            (375, 112),
        ] {
            let mut x = vec![0.0; n];
            x[n / 2] = 1.0;
            let (freq, _) = amplitude(x, 100.0, 0.0, 0);
            let kept = band(&freq, 0.5, 30.0);
            assert_eq!(kept.last(), Some(&(last - 1)), "{n} samples");
        }
    }

    fn params() -> SpectraParams {
        SpectraParams {
            frequency_min: 0.5,
            frequency_max: 20.0,
            ..SpectraParams::default()
        }
    }

    /// A velocity trace whose displacement is a Gaussian pulse at `at`
    /// (s), plus a little noise.
    fn trace(n: usize, rate: f64, at: f64) -> Vec<f64> {
        let mut x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / rate - at;
                -2.0 * t / 0.01 * (-t * t / 0.01).exp()
            })
            .collect();
        let mut s = 1u64;
        for v in &mut x {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *v += 1e-4 * ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
        }
        x
    }

    #[test]
    fn spectrum_of_a_gaussian_pulse() {
        let rate = 100.0;
        let x = trace(4000, rate, 20.0);
        let traces = [x.as_slice()];
        let r = [rate];
        let (t, g) = (Array1::from(vec![0i64, 0]), Array1::from(vec![0i64, 0]));
        let ss = Array1::from(vec![19.0, 19.0]);
        let se = Array1::from(vec![24.0, 24.0]);
        let ns = Array1::from(vec![2.0, 2.0]);
        let ne = Array1::from(vec![7.0, 7.0]);
        let rows = Rows {
            trace: t.view(),
            signal_start: ss.view(),
            signal_end: se.view(),
            noise_start: ns.view(),
            noise_end: ne.view(),
            group: g.view(),
        };
        let s = spectra(&traces, ArrayView1::from(&r), &rows, &params()).unwrap();
        assert_eq!(s.status, vec![0, 0, 0]);
        assert_eq!(s.n_samples, vec![501, 501, 501]);
        assert_eq!(s.row, vec![0, 1, -1]);
        // The displacement exp(-t²/0.01) has the spectrum
        // sqrt(0.01 π) exp(-(π f)² 0.01).
        for (j, &f) in s.frequency.iter().enumerate() {
            let want = (0.01 * PI).sqrt() * (-(PI * f).powi(2) * 0.01).exp();
            if f > 1.0 && f < 4.0 {
                assert_relative_eq!(s.signal[[0, j]], want, max_relative = 0.05);
                // Two equal components: the combined is sqrt(2) times one.
                assert_relative_eq!(s.signal[[2, j]], want * 2f64.sqrt(), max_relative = 0.05);
                assert!(s.weight[[0, j]] > 0.5);
            }
        }
        assert!(s.snr[0] > 100.0);
    }

    #[test]
    fn a_signal_below_the_noise_everywhere_gets_the_smallest_weight() {
        // log10 of the ratio is negative at every frequency; SourceSpec's
        // weights are then 1 (PORTING.md, difference 32).
        let freq: Vec<f64> = (1..=200).map(|k| 0.1 * f64::from(k)).collect();
        let signal: Vec<f64> = freq.iter().map(|f| 10f64.powf(-0.2 - 0.03 * f)).collect();
        let grid = [1.0, 3.0, 10.0];
        let mut spec = Spec {
            noise: vec![1.0; freq.len()],
            signal,
            freq,
            signal_grid: vec![1.0, f64::NAN, 1.0],
            noise_grid: vec![1.0; 3],
        };
        let (w, snr) = weight(&spec, 0.2, &grid);
        assert_eq!((w[0], w[2]), (0.001, 0.001));
        assert!(w[1].is_nan() && snr < 1.0);
        // Above the noise somewhere, the weights reach 1.
        spec.signal.iter_mut().for_each(|v| *v *= 10.0);
        assert_eq!(weight(&spec, 0.2, &grid).0[0], 1.0);
    }

    #[test]
    fn failures_have_status() {
        let rate = 50.0;
        let x = trace(1000, rate, 10.0);
        let mut bad = x.clone();
        bad[600] = f64::NAN;
        let y = trace(1000, 40.0, 10.0);
        let traces = [x.as_slice(), bad.as_slice(), y.as_slice()];
        let r = [rate, rate, 40.0];
        let t = Array1::from(vec![0i64, 0, 1, 0, 2, 0, 0]);
        let g = Array1::from(vec![-1i64, -1, -1, 3, 3, 7, -1]);
        // outside, too short, NaN, ok (group 3 with a 40 Hz member),
        // reversed, noise outside
        let ss = Array1::from(vec![-10.0, 9.0, 11.0, 9.0, 9.0, 9.0, 9.0]);
        let se = Array1::from(vec![-5.0, 9.05, 15.0, 14.0, 14.0, 8.0, 14.0]);
        let ns = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -10.0]);
        let ne = Array1::from(vec![6.0, 6.0, 6.0, 6.0, 6.0, 6.0, -5.0]);
        let rows = Rows {
            trace: t.view(),
            signal_start: ss.view(),
            signal_end: se.view(),
            noise_start: ns.view(),
            noise_end: ne.view(),
            group: g.view(),
        };
        let s = spectra(&traces, ArrayView1::from(&r), &rows, &params()).unwrap();
        assert_eq!(s.status, vec![1, 2, 3, 0, 0, 2, 1, 4, 5]);
        assert!(s.signal.row(0).iter().all(|v| v.is_nan()));
        assert_eq!(s.group, vec![-1, -1, -1, 3, 3, 7, -1, 3, 7]);
    }

    #[test]
    fn grids_too_fine_are_refused() {
        // Found by fuzzing: the count overflowed before the limit check.
        for smooth_width in [1e-300, f64::MIN_POSITIVE] {
            let p = SpectraParams {
                smooth_width,
                ..SpectraParams::default()
            };
            assert!(p.validate().is_err());
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let x = vec![0.0; 100];
        let traces = [x.as_slice()];
        let r = [10.0];
        let one = Array1::from(vec![0i64]);
        let f = Array1::from(vec![0.0]);
        fn rows<'a>(t: &'a Array1<i64>, g: &'a Array1<i64>, f: &'a Array1<f64>) -> Rows<'a> {
            Rows {
                trace: t.view(),
                signal_start: f.view(),
                signal_end: f.view(),
                noise_start: f.view(),
                noise_end: f.view(),
                group: g.view(),
            }
        }
        let bad_trace = Array1::from(vec![1i64]);
        let bad_group = Array1::from(vec![-2i64]);
        let rate = ArrayView1::from(&r);
        assert!(spectra(&traces, rate, &rows(&bad_trace, &one, &f), &params()).is_err());
        assert!(spectra(&traces, rate, &rows(&one, &bad_group, &f), &params()).is_err());
        let zero = [0.0];
        assert!(
            spectra(
                &traces,
                ArrayView1::from(&zero),
                &rows(&one, &one, &f),
                &params()
            )
            .is_err()
        );
        let two = Array1::from(vec![0i64, 0]);
        let short = Rows {
            trace: two.view(),
            ..rows(&one, &one, &f)
        };
        assert!(spectra(&traces, rate, &short, &params()).is_err());
        for p in [
            SpectraParams {
                taper_halfwidth: 0.6,
                ..params()
            },
            SpectraParams {
                taper_halfwidth: -0.1,
                ..params()
            },
            SpectraParams {
                smooth_width: 0.0,
                ..params()
            },
            SpectraParams {
                frequency_max: 0.4,
                ..params()
            },
            SpectraParams {
                frequency_min: f64::NAN,
                ..params()
            },
            SpectraParams {
                smooth_width: 1e-9,
                ..params()
            },
        ] {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    #[test]
    fn motion_integrations() {
        assert_eq!(Motion::Displacement.integrations(), 0);
        assert_eq!(Motion::Velocity.integrations(), 1);
        assert_eq!(Motion::Acceleration.integrations(), 2);
    }

    proptest! {
        #[test]
        fn grid_is_log_spaced(fmin in 0.01f64..5.0, ratio in 1.5f64..100.0, w in 0.05f64..1.0) {
            let p = SpectraParams { frequency_min: fmin, frequency_max: fmin * ratio, smooth_width: w, ..params() };
            let g = p.grid();
            prop_assert!((g[0] - fmin).abs() < 1e-12 * fmin);
            prop_assert!(*g.last().unwrap() <= fmin * ratio * (1.0 + 1e-8));
            for k in 1..g.len() {
                prop_assert!(((g[k] / g[k - 1]).log10() - w / 5.0).abs() < 1e-9);
            }
        }

        #[test]
        fn spectra_scale_linearly(scale in 1e-3f64..1e3) {
            let rate = 50.0;
            let x = trace(1500, rate, 15.0);
            let y: Vec<f64> = x.iter().map(|v| v * scale).collect();
            let traces = [x.as_slice(), y.as_slice()];
            let r = [rate, rate];
            let t = Array1::from(vec![0i64, 1]);
            let g = Array1::from(vec![-1i64, -1]);
            let ss = Array1::from(vec![14.0, 14.0]);
            let se = Array1::from(vec![19.0, 19.0]);
            let ns = Array1::from(vec![2.0, 2.0]);
            let ne = Array1::from(vec![7.0, 7.0]);
            let rows = Rows { trace: t.view(), signal_start: ss.view(), signal_end: se.view(),
                              noise_start: ns.view(), noise_end: ne.view(), group: g.view() };
            let s = spectra(&traces, ArrayView1::from(&r), &rows, &params()).unwrap();
            for j in 0..s.frequency.len() {
                let (a, b) = (s.signal[[0, j]], s.signal[[1, j]]);
                if a.is_finite() {
                    prop_assert!((b / a / scale - 1.0).abs() < 1e-9);
                    prop_assert!((s.weight[[0, j]] - s.weight[[1, j]]).abs() < 1e-9);
                }
            }
        }
    }
}
