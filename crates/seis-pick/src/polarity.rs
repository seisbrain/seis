//! First-motion polarity of picks the caller already has.
//!
//! A pick is a fractional sample position in a trace with a time
//! uncertainty; the polarity is measured around it and the pick is not
//! moved. Two methods ([`Method`]):
//!
//! - **Pugh** (Pugh, White & Christie, 2016, *Automatic Bayesian polarity
//!   determination*, GJI 206(1), 275-291, doi:10.1093/gji/ggw146): the
//!   probabilities of an up and a down first motion, from the amplitude
//!   change to the next turning point of the trace, the noise level
//!   before the pick and a Gaussian pick-time uncertainty (eqs. 1-17,
//!   see `pugh`).
//! - **Sign**: the sign of the first motion over a short window after the
//!   pick, by FilterPicker's rule ([`first_motion`]).
//!
//! Picks run in parallel ([`polarities`]); results do not depend on the
//! number of threads.

use rayon::prelude::*;

use crate::error::{PickError, non_negative, positive, rate, samples};
use crate::util::safe_scale;

/// The share of the summed absolute first differences that their sum must
/// exceed for a first motion to count as up or down (FilterPicker's 66%).
pub const CONSISTENCY: f64 = 0.66;

/// Half width of the pick-time window of [`Method::Pugh`], in standard
/// deviations of the pick time: Pugh et al. integrate over `τ ± 10 σ_τ`,
/// outside which the Gaussian holds about 1e-23 of its mass. The noise
/// window ends where this window starts, so that it holds no signal.
pub const WINDOW_SIGMAS: f64 = 10.0;

/// A peak or trough before the expected onset that is farther from the mean of
/// the noise than this many of its standard deviations is signal: the first
/// motion is over ([`Status::Late`]). Noise does not reach it, whatever the
/// sampling rate, and signal soon does.
pub const LATE_PEAK: f64 = 6.0;

/// Such a peak is also more than this share of the height of the next one: a
/// zero-phase filter puts smaller ones before an onset.
pub const LATE_SHARE: f64 = 0.3;

/// How long before the expected onset such peaks are looked for (s), or
/// [`WINDOW_SIGMAS`] pick-time deviations where that is longer: a late pick
/// can have a small uncertainty. Longer takes the drift of some raw records
/// for a peak before a true onset.
pub const LATE_REACH: f64 = 0.1;

/// The polarity of first differences with sum `sum` and absolute sum
/// `abs_sum`: the sign of `sum` (1 up, -1 down) when `|sum|` exceeds
/// [`CONSISTENCY`] times `abs_sum`, else 0 (undecidable): the motion must
/// go mostly one way. FilterPicker's rule, shared with
/// [`crate::filterpicker`].
pub fn first_motion(sum: f64, abs_sum: f64) -> i8 {
    if sum.abs() > CONSISTENCY * abs_sum {
        sum.signum() as i8
    } else {
        0
    }
}

/// How the polarity is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Probabilities of an up and a down first motion (Pugh et al., 2016),
    /// eqs. 8-17 (see the function `pugh` here).
    Pugh,
    /// The sign of the first motion over `window` after the pick
    /// ([`first_motion`] of the first differences from the pick's nearest
    /// sample). No probabilities.
    Sign,
}

/// The names of the methods, in [`Method`] order.
pub const METHODS: [&str; 2] = ["pugh", "sign"];

impl Method {
    /// The method named `name` (one of [`METHODS`]).
    pub fn from_name(name: &str) -> Result<Self, PickError> {
        match name {
            "pugh" => Ok(Self::Pugh),
            "sign" => Ok(Self::Sign),
            _ => Err(PickError::param(
                "method",
                format!("unknown method {name:?}; use one of {METHODS:?}"),
            )),
        }
    }

    /// The method's name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pugh => "pugh",
            Self::Sign => "sign",
        }
    }
}

/// Parameters of [`polarity`] and [`polarities`]. Times in seconds,
/// rounded to whole samples where they are windows.
#[derive(Clone, Debug, PartialEq)]
pub struct PolarityParams {
    /// The method.
    pub method: Method,
    /// [`Method::Pugh`]: the probability `q` (0.5 to 1) at or above which
    /// a polarity is up or down (eq. 17); below it, undecidable.
    pub min_probability: f64,
    /// [`Method::Pugh`]: the standard deviation of a pick time that has
    /// none (s).
    pub pick_uncertainty: f64,
    /// [`Method::Pugh`]: the mean of the onset time after the pick, in
    /// pick-time standard deviations (eq. 18, `δt = -pick_offset σ_τ`):
    /// onset pickers and analysts pick the last noise sample or the
    /// first of the signal, so the first motion follows the pick.
    pub pick_offset: f64,
    /// [`Method::Pugh`]: length of the noise window (s, at least two
    /// samples), which ends [`WINDOW_SIGMAS`] pick-time deviations before
    /// the pick.
    pub noise_window: f64,
    /// [`Method::Sign`]: length of the window after the pick (s, at least
    /// one sample).
    pub window: f64,
}

impl Default for PolarityParams {
    fn default() -> Self {
        Self {
            method: Method::Pugh,
            min_probability: 0.7,
            pick_uncertainty: 0.01,
            pick_offset: 1.0,
            noise_window: 1.0,
            window: 0.03,
        }
    }
}

impl PolarityParams {
    /// Error unless the parameters are valid for some sampling rate.
    pub fn validate(&self) -> Result<(), PickError> {
        if !(0.5..=1.0).contains(&self.min_probability) {
            return Err(PickError::param(
                "min_probability",
                format!("must be from 0.5 to 1, got {}", self.min_probability),
            ));
        }
        non_negative("pick_uncertainty", self.pick_uncertainty)?;
        crate::error::finite("pick_offset", self.pick_offset)?;
        positive("noise_window", self.noise_window)?;
        positive("window", self.window)?;
        Ok(())
    }
}

/// Outcome of one pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// Measured (the polarity may still be undecidable).
    Measured = 0,
    /// The pick is not finite, or its window (the pick time within
    /// [`WINDOW_SIGMAS`] deviations, or the window after it) is not
    /// within the trace.
    OutsideTrace = 1,
    /// The noise window starts before the trace.
    NoNoise = 2,
    /// Non-finite samples in the windows.
    NotFinite = 3,
    /// The pick-time uncertainty is negative or infinite.
    BadUncertainty = 4,
    /// [`Method::Pugh`]: the record left the noise and turned before the
    /// expected onset (a peak beyond [`LATE_PEAK`] and [`LATE_SHARE`]), so
    /// that the turning point after it is not the first motion's.
    /// Undecidable, with equal probabilities.
    Late = 5,
}

/// Each [`Status`] with its meaning.
pub const STATUS: [(Status, &str); 6] = [
    (Status::Measured, "measured"),
    (Status::OutsideTrace, "pick or its window outside the trace"),
    (Status::NoNoise, "noise window starts before the trace"),
    (Status::NotFinite, "non-finite samples in the windows"),
    (
        Status::BadUncertainty,
        "pick uncertainty negative or infinite",
    ),
    (Status::Late, "first motion before the pick"),
];

/// The polarity of one pick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstMotion {
    /// 1 up (positive), -1 down (negative), 0 undecidable or not measured.
    pub polarity: i8,
    /// Probability of an up first motion ([`Method::Pugh`]; NaN for
    /// [`Method::Sign`] and picks not measured).
    pub p_up: f64,
    /// Probability of a down first motion (likewise).
    pub p_down: f64,
    /// Why it was or was not measured.
    pub status: Status,
}

impl FirstMotion {
    fn failed(status: Status) -> Self {
        Self {
            polarity: 0,
            p_up: f64::NAN,
            p_down: f64::NAN,
            status,
        }
    }
}

/// Windows of one trace in samples (only the method's own; the other is
/// 0).
#[derive(Clone, Copy, Debug)]
struct Windows {
    rate: f64,
    noise: usize,
    sign: usize,
}

impl Windows {
    fn new(sampling_rate: f64, p: &PolarityParams) -> Result<Self, PickError> {
        let r = rate(sampling_rate)?;
        let (noise, sign) = match p.method {
            Method::Pugh => (samples("noise_window", p.noise_window, r, 2)?, 0),
            Method::Sign => (0, samples("window", p.window, r, 1)?),
        };
        Ok(Self {
            rate: r,
            noise,
            sign,
        })
    }
}

/// The polarity of the pick at sample position `pick` (fractional, from
/// the first sample) of `x`, sampled at `sampling_rate` Hz, with pick-time
/// standard deviation `uncertainty` (s; NaN: `p.pick_uncertainty`).
/// Errors are for invalid parameters (including windows too short at this
/// rate); a pick that cannot be measured gets a [`Status`].
pub fn polarity(
    x: &[f64],
    sampling_rate: f64,
    pick: f64,
    uncertainty: f64,
    p: &PolarityParams,
) -> Result<FirstMotion, PickError> {
    p.validate()?;
    let w = Windows::new(sampling_rate, p)?;
    Ok(measure(x, pick, uncertainty, &w, p))
}

/// [`polarity`] with the windows in samples.
fn measure(x: &[f64], pick: f64, uncertainty: f64, w: &Windows, p: &PolarityParams) -> FirstMotion {
    match p.method {
        Method::Sign => sign(x, pick, w.sign),
        Method::Pugh => {
            let sigma = if uncertainty.is_nan() {
                p.pick_uncertainty
            } else {
                uncertainty
            };
            if !(sigma.is_finite() && sigma >= 0.0) {
                return FirstMotion::failed(Status::BadUncertainty);
            }
            let s = sigma * w.rate;
            let reach = LATE_REACH * w.rate;
            pugh(
                x,
                pick + p.pick_offset * s,
                s,
                w.noise,
                reach,
                p.min_probability,
            )
        }
    }
}

/// [`Method::Sign`]: [`first_motion`] of the `window` first differences
/// from the pick's nearest sample (half away from zero).
fn sign(x: &[f64], pick: f64, window: usize) -> FirstMotion {
    let start = pick.round();
    // (Also false for NaN.)
    if !(start >= 0.0 && start + (window as f64) < x.len() as f64) {
        return FirstMotion::failed(Status::OutsideTrace);
    }
    let w = &x[start as usize..=start as usize + window];
    if w.iter().any(|v| !v.is_finite()) {
        return FirstMotion::failed(Status::NotFinite);
    }
    // Differences of data near the f64 limits would overflow: scale by a
    // power of two (exact, and the rule does not depend on the scale).
    let k = safe_scale(w);
    let (mut sum, mut abs_sum) = (0.0, 0.0);
    for pair in w.windows(2) {
        let d = pair[1] * k - pair[0] * k;
        sum += d;
        abs_sum += d.abs();
    }
    FirstMotion {
        polarity: first_motion(sum, abs_sum),
        p_up: f64::NAN,
        p_down: f64::NAN,
        status: Status::Measured,
    }
}

/// The upper tail `P(Z > z)` of the standard normal distribution.
fn upper_tail(z: f64) -> f64 {
    0.5 * libm::erfc(z / std::f64::consts::SQRT_2)
}

/// `P(za < Z < zb)` for the standard normal `Z` (`za <= zb`), from the
/// tail on the side away from the mean so that it keeps its precision.
fn normal_mass(za: f64, zb: f64) -> f64 {
    if za >= 0.0 {
        upper_tail(za) - upper_tail(zb)
    } else if zb <= 0.0 {
        upper_tail(-zb) - upper_tail(-za)
    } else {
        1.0 - upper_tail(-za) - upper_tail(zb)
    }
}

/// The sign of `b - a`: 1, -1 or 0.
fn step_sign(a: f64, b: f64) -> i8 {
    if b > a {
        1
    } else if b < a {
        -1
    } else {
        0
    }
}

/// The direction of the trace at step `i` (from sample `i` to `i + 1`):
/// the sign of the change, or across a flat stretch the sign of the next
/// change (0 when the trace stays flat to its end); and the last step `j
/// >= i` with that direction up to the change (`j` is that change's step,
/// or the trace's last step). `None` at a non-finite sample.
fn direction(x: &[f64], i: usize) -> Option<(i8, usize)> {
    let mut j = i;
    while j + 1 < x.len() {
        let (a, b) = (x[j], x[j + 1]);
        if !(a.is_finite() && b.is_finite()) {
            return None;
        }
        let d = step_sign(a, b);
        if d != 0 {
            return Some((d, j));
        }
        j += 1;
    }
    Some((0, j.saturating_sub(1)))
}

/// The noise `nw`: a scale `k`, and the mean and standard deviation of its
/// values times `k`.
///
/// `k` is a power of two so that squares neither overflow nor underflow
/// (exact; the results depend on ratios only). Deviations are from the first
/// sample, so that a constant window has exactly no noise.
fn noise_level(nw: &[f64]) -> (f64, f64, f64) {
    let k = safe_scale(nw);
    let dev = |v: &f64| v * k - nw[0] * k;
    let n = nw.len() as f64;
    let mean = nw.iter().map(dev).sum::<f64>() / n;
    let var = nw.iter().map(|v| (dev(v) - mean).powi(2)).sum::<f64>() / n;
    (k, nw[0] * k + mean, var.sqrt())
}

/// Whether `x` has a peak or trough of the signal ([`LATE_PEAK`],
/// [`LATE_SHARE`]) in the `reach` samples up to `tau`, against the `noise`
/// samples before those. A trace that starts later leaves at least half of them,
/// or it cannot be told, as with a non-finite sample.
fn is_late(x: &[f64], noise: usize, reach: f64, tau: f64) -> Result<bool, Status> {
    let at = tau as usize;
    let from = (tau - reach).ceil() as usize;
    let nw = &x[from.saturating_sub(noise)..from];
    if nw.len() < noise.div_ceil(2).max(2) {
        return Err(Status::NoNoise);
    }
    if nw.iter().any(|v| !v.is_finite()) {
        return Err(Status::NotFinite);
    }
    let (k, mean, sigma) = noise_level(nw);
    let dev = |j: usize| x[j] * k - mean;
    // The first turning point after `tau`.
    let mut next = at + 1;
    let dir = direction(x, at).map(|(d, _)| d);
    while next + 1 < x.len()
        && let Some((d, j)) = direction(x, next)
        && Some(d) == dir
    {
        next = j + 1;
    }
    let limit = (LATE_PEAK * sigma).max(LATE_SHARE * dev(next).abs());
    Ok((from..=at).any(|j| {
        // (A clipped peak is flat from here to its turn.)
        let s = step_sign(0.0, dev(j));
        dev(j).abs() > limit
            && step_sign(x[j - 1], x[j]) == s
            && direction(x, j).is_some_and(|(d, _)| d == -s)
    }))
}

/// [`Method::Pugh`]: the onset time at sample position `tau` (the pick
/// moved by the eq. 18 offset) with standard deviation `s` samples, the
/// noise from `noise` samples before the onset-time window, and the
/// polarity of the probabilities at `q`.
///
/// Following Pugh et al. (2016): the polarity at a time `t` is that of the
/// next turning point (maximum: up, minimum: down) and `Δ(t)` the
/// amplitude change to it from the previous turning point. With the noise
/// standard deviation `σ` (of the demeaned noise window), the probability
/// of an up first motion at `t` is `½ (1 + erf(pol(t) Δ(t) / (2σ)))`
/// (eq. 8), which is integrated over a Gaussian onset time of mean `tau`
/// and deviation `s` from `tau - 10 s` to `tau + 10 s` (eqs. 9-14), and
/// likewise down. The polarity is up (down) where the probability of up
/// (down) is at least `q` and the larger (eq. 17), else undecidable.
///
/// The trace is linear between samples, so `pol(t) Δ(t)` is constant
/// from one turning point up to the next: the integral is a sum over
/// these runs of the Gaussian mass in each, which is exact. Within a flat
/// stretch the next turning point is where the trace next changes
/// direction. The masses are normalized by their sum (the mass between
/// the limits), so that the probabilities of up and down add up to 1
/// (eq. 16).
///
/// Not in the paper: a polarity decided although the record has turned at a
/// peak of the signal in the `reach` samples before `tau`, or since the noise
/// where that is longer, is that of a later swing, and is left undecidable
/// ([`Status::Late`]).
fn pugh(x: &[f64], tau: f64, s: f64, noise: usize, reach: f64, q: f64) -> FirstMotion {
    let half = WINDOW_SIGMAS * s;
    // A window too narrow to resolve around tau is the pick time itself.
    let (s, half) = if tau - half < tau && tau + half > tau {
        (s, half)
    } else {
        (0.0, 0.0)
    };
    let (lo, hi) = (tau - half, tau + half);
    let last = x.len() as f64 - 1.0;
    // The steps over [lo, hi] must be in the trace; at a single time, the
    // step from it too. (Also false for NaN and infinities.)
    if !(lo >= 0.0 && (hi < last || (s > 0.0 && hi <= last))) {
        return FirstMotion::failed(Status::OutsideTrace);
    }
    // The noise: the `noise` samples before the start of the window.
    let noise_end = lo.ceil() as usize;
    if noise_end < noise {
        return FirstMotion::failed(Status::NoNoise);
    }
    let nw = &x[noise_end - noise..noise_end];
    if nw.iter().any(|v| !v.is_finite()) {
        return FirstMotion::failed(Status::NotFinite);
    }
    let (k, _, sigma) = noise_level(nw);

    // The steps whose intervals [i, i + 1) meet the window, and their
    // directions (from the last: a flat step takes the next one's).
    let first = lo.floor() as usize;
    let past = if s > 0.0 {
        hi.ceil() as usize
    } else {
        first + 1
    };
    let mut dirs = vec![0i8; past - first];
    for i in (first..past).rev() {
        let d = if i + 1 == past {
            direction(x, i).map(|(d, _)| d)
        } else if x[i].is_finite() && x[i + 1].is_finite() {
            Some(match step_sign(x[i], x[i + 1]) {
                0 => dirs[i + 1 - first],
                d => d,
            })
        } else {
            None
        };
        let Some(d) = d else {
            return FirstMotion::failed(Status::NotFinite);
        };
        dirs[i - first] = d;
    }
    let (mut up, mut down, mut total) = (0.0, 0.0, 0.0);
    let mut i = first;
    while i < past {
        let dir = dirs[i - first];
        // The run of steps of this direction from step i: from turning
        // point `a` to turning point `end`. Only the first run reaches
        // before the window, and only the last after it.
        let mut b = i + 1;
        while b < past && dirs[b - first] == dir {
            b += 1;
        }
        let mut a = i;
        if i == first {
            while a > 0 {
                if !x[a - 1].is_finite() {
                    return FirstMotion::failed(Status::NotFinite);
                }
                let d = step_sign(x[a - 1], x[a]);
                if d != 0 && d != dir {
                    break;
                }
                a -= 1;
            }
        }
        let mut end = b;
        if b == past {
            while end + 1 < x.len() {
                match direction(x, end) {
                    None => return FirstMotion::failed(Status::NotFinite),
                    Some((d, j)) if d == dir => end = j + 1,
                    Some(_) => break,
                }
            }
        }
        let weight = if s > 0.0 {
            let (u, v) = ((i as f64).max(lo), (b as f64).min(hi));
            normal_mass((u - tau) / s, (v - tau) / s)
        } else {
            1.0
        };
        // pol(t) Δ(t) / (2σ), in the scaled units of σ.
        let change = (x[end] * 0.5 - x[a] * 0.5) * k;
        let z = if change == 0.0 { 0.0 } else { change / sigma };
        up += weight * 0.5 * libm::erfc(-z);
        down += weight * 0.5 * libm::erfc(z);
        total += weight;
        i = b;
    }
    let (p_up, p_down) = (up / total, down / total);
    let polarity = if p_up >= q && p_up > p_down {
        1
    } else if p_down >= q && p_down > p_up {
        -1
    } else {
        0
    };
    if polarity != 0 {
        match is_late(x, noise, reach.max(half), tau) {
            Err(status) => return FirstMotion::failed(status),
            Ok(true) => {
                return FirstMotion {
                    polarity: 0,
                    p_up: 0.5,
                    p_down: 0.5,
                    status: Status::Late,
                };
            }
            Ok(false) => (),
        }
    }
    FirstMotion {
        polarity,
        p_up,
        p_down,
        status: Status::Measured,
    }
}

/// The polarity of each pick `k`, at sample position `index[k]` of trace
/// `trace[k]` (`data[trace[k]]`, sampled at `rates[trace[k]]` Hz), with
/// pick-time standard deviation `uncertainty[k]` (s; NaN, or no
/// `uncertainty`: `p.pick_uncertainty`), in parallel. Errors: invalid
/// parameters, a pick's trace not one of `data`, arrays of different
/// lengths, or a trace whose rate is invalid or makes a window too short
/// (the first such trace in trace order, wrapped in
/// [`PickError::InTrace`]).
pub fn polarities<S>(
    data: &[S],
    rates: &[f64],
    trace: &[i64],
    index: &[f64],
    uncertainty: Option<&[f64]>,
    p: &PolarityParams,
) -> Result<Vec<FirstMotion>, PickError>
where
    S: AsRef<[f64]> + Sync,
{
    p.validate()?;
    for (name, len, expected) in [
        ("sampling_rate", rates.len(), data.len()),
        ("index", index.len(), trace.len()),
        (
            "uncertainty",
            uncertainty.map_or(trace.len(), <[f64]>::len),
            trace.len(),
        ),
    ] {
        if len != expected {
            return Err(PickError::LengthMismatch {
                name,
                got: len,
                expected,
            });
        }
    }
    if let Some(&bad) = trace.iter().find(|&&t| t < 0 || t as usize >= data.len()) {
        return Err(PickError::param(
            "trace",
            format!("{bad} is not one of the {} traces", data.len()),
        ));
    }
    let windows = crate::par_traces(data.len(), |i| Windows::new(rates[i], p))?;
    Ok((0..trace.len())
        .into_par_iter()
        .map(|k| {
            let i = trace[k] as usize;
            let sigma = uncertainty.map_or(f64::NAN, |u| u[k]);
            measure(data[i].as_ref(), index[k], sigma, &windows[i], p)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sign_params(window: f64) -> PolarityParams {
        PolarityParams {
            method: Method::Sign,
            window,
            ..Default::default()
        }
    }

    /// Noise-free onset at sample 50 of a 5 Hz wavelet whose first motion
    /// has sign `s`, at 100 Hz.
    fn onset(s: f64) -> Vec<f64> {
        (0..200)
            .map(|i| {
                let t = (i as f64 - 50.0) / 100.0;
                if t < 0.0 {
                    0.0
                } else {
                    s * (2.0 * std::f64::consts::PI * 5.0 * t).sin()
                }
            })
            .collect()
    }

    /// Standard normal deviates (xorshift64* and Box-Muller), for tests.
    struct Normal(u64);

    impl Normal {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn next(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    /// Pugh's method with the onset time centred on the pick (eq. 9).
    fn centred() -> PolarityParams {
        PolarityParams {
            pick_offset: 0.0,
            ..Default::default()
        }
    }

    fn pugh_at(x: &[f64], tau: f64, sigma: f64) -> FirstMotion {
        polarity(x, 100.0, tau, sigma, &centred()).unwrap()
    }

    /// Noise of deviation `c` (alternating ±c, mean 0) up to a minimum at
    /// sample 180, then `tail(i)` for the later samples; 400 samples.
    fn after_noise(c: f64, tail: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..400)
            .map(|i| {
                if i <= 180 {
                    if i % 2 == 0 { -c } else { c }
                } else {
                    tail(i)
                }
            })
            .collect()
    }

    #[test]
    fn first_motion_rule() {
        assert_eq!(first_motion(1.0, 1.0), 1);
        assert_eq!(first_motion(-0.7, 1.0), -1);
        assert_eq!(first_motion(0.66, 1.0), 0);
        assert_eq!(first_motion(0.0, 0.0), 0);
    }

    #[test]
    fn methods_by_name() {
        for name in METHODS {
            assert_eq!(Method::from_name(name).unwrap().name(), name);
        }
        let e = Method::from_name("bayes").unwrap_err();
        assert!(e.to_string().contains("unknown method \"bayes\""), "{e}");
    }

    #[test]
    fn eq_8_in_one_run() {
        // The whole window (200 ± 20 samples) lies in one rising run from
        // the minimum at 180 to the end, of amplitude change 2c (noise
        // deviation c): p(up) = ½(1 + erf(2c / 2c)) = ½ erfc(-1), eq. 8.
        let c = 0.3;
        let x = after_noise(c, |i| -c + 2.0 * c * (i - 180) as f64 / 219.0);
        let r = pugh_at(&x, 200.0, 0.02);
        let want = 0.5 * libm::erfc(-1.0);
        assert!((r.p_up - want).abs() < 1e-14, "{r:?}");
        assert!((r.p_down - 0.5 * libm::erfc(1.0)).abs() < 1e-14);
        assert_eq!((r.polarity, r.status), (1, Status::Measured)); // 0.92 >= 0.7
        let strict = PolarityParams {
            min_probability: 0.95,
            ..centred()
        };
        assert_eq!(
            polarity(&x, 100.0, 200.0, 0.02, &strict).unwrap().polarity,
            0
        );
    }

    /// The deviation (ddof 0) of `w`.
    fn noise_sd(w: &[f64]) -> f64 {
        let n = w.len() as f64;
        let m = w.iter().sum::<f64>() / n;
        (w.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n).sqrt()
    }

    #[test]
    fn eqs_9_14_over_two_runs() {
        // Up from the minimum at 180 to a maximum at 205 (change 4c), then
        // down to the end (change -6c): the probability is the Gaussian
        // mass of the pick time (200 ± 2 samples, window 180 to 220) in
        // each run times its eq. 8 value.
        let c = 0.5;
        let x = after_noise(c, |i| {
            if i <= 205 {
                -c + 4.0 * c * (i - 180) as f64 / 25.0
            } else {
                3.0 * c - 6.0 * c * (i - 205) as f64 / 194.0
            }
        });
        let (q1, q2) = (0.5 * libm::erfc(-2.0), 0.5 * libm::erfc(3.0));
        let (w1, w2) = (normal_mass(-10.0, 2.5), normal_mass(2.5, 10.0));
        let r = pugh_at(&x, 200.0, 0.02);
        let want = (w1 * q1 + w2 * q2) / (w1 + w2);
        assert!((r.p_up - want).abs() < 1e-14, "{r:?} {want}");
        assert!((r.p_up + r.p_down - 1.0).abs() < 1e-14);
        // A pick time without uncertainty is in one run; its noise window
        // (the 100 samples before the pick) holds part of the first.
        for (tau, change) in [(200, 4.0 * c), (205, -6.0 * c)] {
            let r = pugh_at(&x, tau as f64, 0.0);
            let z = change / (2.0 * noise_sd(&x[tau - 100..tau]));
            assert!((r.p_up - 0.5 * libm::erfc(-z)).abs() < 1e-14, "{tau} {r:?}");
        }
    }

    #[test]
    fn pick_time_uncertainty_spreads_the_probability() {
        // Noise-free: flat to 200 (taking the direction of the rise that
        // follows), up to a maximum at 205, then down. The probability of
        // up is the mass of the pick time before the maximum.
        let x: Vec<f64> = (0..400)
            .map(|i| match i {
                0..=200 => 0.0,
                201..=205 => (i - 200) as f64,
                _ => 5.0 - (i - 205) as f64 * 0.01,
            })
            .collect();
        let mut previous = 1.0;
        for sigma in [0.0, 0.01, 0.02, 0.03, 0.05, 0.08] {
            let r = pugh_at(&x, 200.0, sigma);
            let want = if sigma == 0.0 {
                1.0
            } else {
                let z = 5.0 / (sigma * 100.0);
                normal_mass(-10.0, z) / (normal_mass(-10.0, z) + normal_mass(z, 10.0))
            };
            assert!((r.p_up - want).abs() < 1e-15, "{sigma} {r:?} {want}");
            assert!(r.p_up < previous || sigma == 0.0, "{sigma}");
            previous = r.p_up;
        }
    }

    #[test]
    fn late_picks_are_undecidable() {
        // Noise, then from sample 200 a sine of 8 Hz, whose first swing ends
        // at sample 203.
        for s in [1.0, -1.0] {
            let x: Vec<f64> = (0..400)
                .map(|i| {
                    let noise = if i % 2 == 0 { 0.02 } else { -0.02 };
                    let t = (i as f64 - 200.0).max(0.0) / 100.0;
                    noise + s * (2.0 * std::f64::consts::PI * 8.0 * t).sin()
                })
                .collect();
            let p = PolarityParams::default();
            let at = |pick, p: &PolarityParams| polarity(&x, 100.0, pick, 0.01, p).unwrap();
            for pick in [200.0, 201.0] {
                let r = at(pick, &p);
                assert_eq!(
                    (r.polarity, r.status),
                    (s as i8, Status::Measured),
                    "{pick}"
                );
            }
            for pick in [203.0, 204.0, 205.0] {
                let late = FirstMotion {
                    polarity: 0,
                    p_up: 0.5,
                    p_down: 0.5,
                    status: Status::Late,
                };
                assert_eq!(at(pick, &p), late, "{pick}");
            }
            // However certain the pick is said to be, up to 0.1 s after, on the
            // peak itself (203) and on a clipped one (202 to 204).
            let clipped: Vec<f64> = x.iter().map(|v| v.clamp(-0.5, 0.5)).collect();
            for (x, uncertainty) in [(&x, 0.0), (&x, 0.001), (&clipped, 0.0), (&clipped, 0.01)] {
                let at = |pick| polarity(x, 100.0, pick, uncertainty, &p).unwrap();
                // (At 0.01 s, half the weight is on the flat peak, from 201 on.)
                assert!(uncertainty == 0.01 || at(200.0).polarity == s as i8);
                for pick in [203.0, 204.0, 205.0, 207.0, 210.0] {
                    assert_eq!(at(pick).polarity, 0, "{pick} {uncertainty}");
                }
            }
            // With less record than the noise window and the look-back, a gap in
            // that noise, or hardly any noise.
            let told = |x: &[f64], pick, p: &PolarityParams| {
                polarity(x, 100.0, pick, 0.001, p).unwrap().status
            };
            assert_eq!(told(&x[105..], 100.0, &p), Status::Late);
            let mut gap = x.clone();
            gap[100] = f64::NAN;
            assert_eq!(told(&gap, 205.0, &p), Status::NotFinite);
            let short = PolarityParams {
                noise_window: 0.1,
                ..p.clone()
            };
            assert_eq!(told(&x[190..], 15.0, &short), Status::Late);
            assert_eq!(told(&x[192..], 13.0, &short), Status::NoNoise);
            // An offset that says the pick is late.
            let early = PolarityParams {
                pick_offset: -3.0,
                ..p
            };
            assert_eq!(at(204.0, &early).polarity, s as i8);
            // A smaller swing before the onset, as of a zero-phase filter:
            // 10 standard deviations of the noise.
            let mut y = x.clone();
            for (i, v) in y[192..200].iter_mut().enumerate() {
                *v -= s * 0.2 * (std::f64::consts::PI * i as f64 / 8.0).sin();
            }
            let r = polarity(&y, 100.0, 200.0, 0.01, &p).unwrap();
            assert_eq!((r.polarity, r.status), (s as i8, Status::Measured));
        }
    }

    #[test]
    fn flat_stretches_take_the_next_turning_point() {
        // 0 up to 1 (plateau 102..106) down to -2: at 103 (on the plateau)
        // the next turning point is the minimum, the change from the
        // maximum (first reached at 102) -3; noise deviation 1.
        let mut x: Vec<f64> = (0..300)
            .map(|i| if i % 2 == 0 { -1.0 } else { 1.0 })
            .collect();
        x[100] = -1.0;
        x[101] = 0.0;
        for v in &mut x[102..=106] {
            *v = 1.0;
        }
        for v in &mut x[107..] {
            *v = -2.0;
        }
        let r = pugh_at(&x, 103.0, 0.0);
        let z = 1.5 / noise_sd(&x[3..103]);
        assert!((r.p_down - 0.5 * libm::erfc(-z)).abs() < 1e-15, "{r:?}");
        // On the flat end, no change: one half.
        let r = pugh_at(&x, 200.0, 0.001);
        assert_eq!((r.p_up, r.p_down), (0.5, 0.5));
        // Noise-free (deviation 0): certainty, or one half without change.
        let mut y = vec![0.0; 300];
        y[150] = 1e-9;
        let r = pugh_at(&y, 149.0, 0.0);
        assert_eq!((r.p_up, r.p_down, r.polarity), (1.0, 0.0, 1));
        let r = pugh_at(&[3.0; 300], 150.0, 0.02);
        assert_eq!((r.p_up, r.p_down, r.polarity), (0.5, 0.5, 0));
        // A constant noise window whose mean does not round to its value
        // still has no noise.
        let mut y = vec![0.1; 300];
        y[201] += f64::EPSILON / 8.0;
        assert_eq!(pugh_at(&y, 200.0, 0.0).p_up, 1.0);
        // The noise window ends before the pick: a peak on the pick is
        // signal, not noise, and the first motion is over there.
        let mut y = vec![0.0; 300];
        y[200] = 10.0;
        for v in &mut y[201..] {
            *v = 9.99;
        }
        assert_eq!(pugh_at(&y, 200.0, 0.0).status, Status::Late);
        // On a maximum at 256, a window resolved on both sides has half its
        // mass on the rise and half on the fall. One so narrow that an end
        // rounds to the pick time (here the upper, the spacing of f64 being
        // larger above 256) is the pick time itself, not the lower half. (The
        // trough after it is so deep that the peak is not the first motion.)
        let mut y = vec![0.0; 300];
        y[256] = 1.0;
        y[257] = -4.0;
        for sigma in [3e-17, 1e-12] {
            assert_eq!(pugh_at(&y, 256.0, sigma).p_up, 0.5, "{sigma}");
        }
        assert_eq!(pugh_at(&y, 256.0, 2e-17), pugh_at(&y, 256.0, 0.0));
        assert_eq!(pugh_at(&y, 256.0, 0.0).p_down, 1.0);
    }

    #[test]
    fn probability_rises_with_snr_and_is_one_half_without_signal() {
        let mut rng = Normal(0x9e37_79b9_7f4a_7c15);
        let mut means = Vec::new();
        for amp in [0.0, 1.0, 2.0, 4.0, 16.0] {
            let mut sum = 0.0;
            let n = 400;
            for _ in 0..n {
                let mut x: Vec<f64> = (0..150).map(|_| 0.0).chain(onset(amp)).collect();
                for v in &mut x {
                    *v += rng.next();
                }
                // Two samples after the onset (at 200), on the first rise.
                sum += pugh_at(&x, 202.0, 0.01).p_up;
            }
            means.push(sum / n as f64);
        }
        assert!((means[0] - 0.5).abs() < 0.03, "{means:?}");
        for w in means.windows(2) {
            assert!(w[1] > w[0], "{means:?}");
        }
        assert!(means[4] > 0.95, "{means:?}");
    }

    #[test]
    fn sign_of_clear_onsets() {
        let p = sign_params(0.03);
        for s in [1.0, -1.0] {
            let x = onset(s);
            let r = polarity(&x, 100.0, 50.0, f64::NAN, &p).unwrap();
            assert_eq!((r.polarity, r.status), (s as i8, Status::Measured));
            assert!(r.p_up.is_nan() && r.p_down.is_nan());
            // A pick a third of a sample late rounds to the same sample.
            let late = polarity(&x, 100.0, 50.4, f64::NAN, &p).unwrap();
            assert_eq!(late.polarity, r.polarity);
        }
        // A window past the first peak (at 5 samples) and back: undecidable.
        let r = polarity(&onset(1.0), 100.0, 50.0, f64::NAN, &sign_params(0.1)).unwrap();
        assert_eq!(r.polarity, 0);
        let r = polarity(&[2.0; 20], 100.0, 5.0, f64::NAN, &p).unwrap();
        assert_eq!((r.polarity, r.status), (0, Status::Measured));
    }

    #[test]
    fn statuses_and_errors() {
        let mut rng = Normal(7);
        let x: Vec<f64> = (0..400).map(|_| rng.next()).collect();
        let pugh = centred(); // 100 noise samples
        let sign = sign_params(0.03); // 3 samples
        let status = |p: &PolarityParams, x: &[f64], pick: f64, sigma: f64| {
            polarity(x, 100.0, pick, sigma, p).unwrap().status
        };
        assert_eq!(status(&sign, &x, 396.0, 0.0), Status::Measured);
        assert_eq!(status(&sign, &x, 396.6, 0.0), Status::OutsideTrace);
        assert_eq!(status(&sign, &x, -0.4, 0.0), Status::Measured);
        assert_eq!(status(&sign, &x, -0.6, 0.0), Status::OutsideTrace);
        assert_eq!(status(&sign, &x, 1.0, f64::INFINITY), Status::Measured);
        // Pugh: 100 noise samples before 200 - 10 σ.
        assert_eq!(status(&pugh, &x, 200.0, 0.01), Status::Measured);
        assert_eq!(status(&pugh, &x, 99.1, 0.0), Status::Measured);
        assert_eq!(status(&pugh, &x, 99.0, 0.0), Status::NoNoise);
        assert_eq!(status(&pugh, &x, 200.0, 0.1), Status::Measured);
        assert_eq!(status(&pugh, &x, 200.0, 0.102), Status::NoNoise);
        assert_eq!(status(&pugh, &x, 388.9, 0.01), Status::Measured);
        assert_eq!(status(&pugh, &x, 389.0, 0.01), Status::Measured);
        assert_eq!(status(&pugh, &x, 389.1, 0.01), Status::OutsideTrace);
        assert_eq!(status(&pugh, &x, 398.9, 0.0), Status::Measured);
        assert_eq!(status(&pugh, &x, 399.0, 0.0), Status::OutsideTrace);
        assert_eq!(status(&pugh, &x, 200.0, 0.2), Status::OutsideTrace);
        assert_eq!(status(&pugh, &x, 200.0, -0.01), Status::BadUncertainty);
        assert_eq!(
            status(&pugh, &x, 200.0, f64::INFINITY),
            Status::BadUncertainty
        );
        for p in [&pugh, &sign] {
            for pick in [f64::NAN, f64::INFINITY, -1e300] {
                assert_eq!(status(p, &x, pick, 0.01), Status::OutsideTrace);
            }
            assert_eq!(status(p, &[], 0.0, 0.01), Status::OutsideTrace);
        }
        // NaN uncertainty: the default (0.01 s).
        assert_eq!(
            polarity(&x, 100.0, 200.0, f64::NAN, &pugh).unwrap(),
            pugh_at(&x, 200.0, 0.01)
        );
        // The offset moves the onset time after the pick (eq. 18).
        let late = PolarityParams {
            pick_offset: 1.5,
            ..centred()
        };
        assert_eq!(
            polarity(&x, 100.0, 200.0, 0.02, &late).unwrap(),
            pugh_at(&x, 203.0, 0.02)
        );
        // Non-finite samples: in the noise, the window, or the runs.
        for (at, pick) in [(150, 200.0), (200, 200.0), (203, 200.0)] {
            let mut y = x.clone();
            y[at] = f64::NAN;
            assert_eq!(status(&pugh, &y, pick, 0.01), Status::NotFinite, "{at}");
        }
        let mut y = x.clone();
        y[200] = f64::INFINITY;
        assert_eq!(status(&sign, &y, 199.0, 0.0), Status::NotFinite);
        // A non-finite sample before a run that ends the backward search.
        let mut z: Vec<f64> = (0..400).map(|i| i as f64).collect();
        z[0] = f64::NAN;
        assert_eq!(status(&pugh, &z, 200.0, 0.01), Status::NotFinite);
        z[1] = f64::NAN;
        z[0] = 5.0;
        assert_eq!(status(&pugh, &z, 200.0, 0.01), Status::NotFinite);
        let mut z: Vec<f64> = (0..400).map(|i| i as f64).collect();
        z[399] = f64::NAN;
        assert_eq!(status(&pugh, &z, 200.0, 0.01), Status::NotFinite);
        // Errors.
        assert!(polarity(&x, 0.0, 50.0, 0.0, &pugh).is_err());
        assert!(polarity(&x, 100.0, 50.0, 0.0, &sign_params(0.004)).is_err());
        // Only the method's own window has to fit the rate: at 10 Hz the
        // default sign window is under a sample, the noise window 10.
        assert!(polarity(&x, 10.0, 200.0, 0.0, &pugh).is_ok());
        let short_noise = PolarityParams {
            noise_window: 0.01,
            ..sign_params(0.03)
        };
        assert!(polarity(&x, 100.0, 200.0, 0.0, &short_noise).is_ok());
        for bad in [
            PolarityParams {
                min_probability: 0.49,
                ..Default::default()
            },
            PolarityParams {
                min_probability: f64::NAN,
                ..Default::default()
            },
            PolarityParams {
                pick_uncertainty: -1.0,
                ..Default::default()
            },
            PolarityParams {
                pick_offset: f64::NAN,
                ..Default::default()
            },
            PolarityParams {
                noise_window: 0.0,
                ..Default::default()
            },
            PolarityParams {
                noise_window: 0.01,
                ..Default::default()
            },
            sign_params(f64::NAN),
        ] {
            assert!(polarity(&x, 100.0, 200.0, 0.0, &bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn huge_and_tiny_data_are_scaled() {
        for s in [1.0, -1.0] {
            let mut rng = Normal(3);
            let mut base: Vec<f64> = (0..150).map(|_| 0.0).chain(onset(s)).collect();
            for v in &mut base {
                *v += 0.01 * rng.next();
            }
            let want = pugh_at(&base, 202.0, 0.01);
            assert_eq!(want.polarity, s as i8);
            for k in [2f64.powi(1000), 2f64.powi(-990)] {
                let x: Vec<f64> = base.iter().map(|v| v * k).collect();
                assert_eq!(pugh_at(&x, 202.0, 0.01), want);
                let r = polarity(&x, 100.0, 200.0, 0.0, &sign_params(0.03)).unwrap();
                assert_eq!(r.polarity, s as i8);
            }
        }
    }

    #[test]
    fn batch() {
        let data = vec![onset(1.0), onset(-1.0)];
        let p = sign_params(0.03);
        let r = polarities(
            &data,
            &[100.0, 100.0],
            &[0, 1, 1, 0],
            &[50.0, 50.0, 1e9, 50.0],
            None,
            &p,
        )
        .unwrap();
        let pol: Vec<i8> = r.iter().map(|m| m.polarity).collect();
        assert_eq!(pol, [1, -1, 0, 1]);
        assert_eq!(r[2].status, Status::OutsideTrace);
        let u = [0.0, f64::NAN];
        let r = polarities(
            &data,
            &[100.0; 2],
            &[0, 0],
            &[150.0, 150.0],
            Some(&u),
            &Default::default(),
        )
        .unwrap();
        assert_eq!(
            r[1],
            polarity(&data[0], 100.0, 150.0, 0.01, &Default::default()).unwrap()
        );
        assert!(polarities(&data, &[100.0], &[0], &[50.0], None, &p).is_err());
        assert!(polarities(&data, &[100.0; 2], &[0], &[], None, &p).is_err());
        assert!(polarities(&data, &[100.0; 2], &[0], &[1.0], Some(&[]), &p).is_err());
        assert!(polarities(&data, &[100.0; 2], &[2], &[50.0], None, &p).is_err());
        assert!(polarities(&data, &[100.0; 2], &[-1], &[50.0], None, &p).is_err());
        let e = polarities(&data, &[100.0, 0.0], &[0], &[50.0], None, &p).unwrap_err();
        assert!(e.to_string().starts_with("trace 1:"), "{e}");
        assert!(polarities(&data, &[100.0; 2], &[0], &[50.0], None, &sign_params(0.0)).is_err());
        let none: Vec<Vec<f64>> = Vec::new();
        assert!(
            polarities(&none, &[], &[], &[], None, &p)
                .unwrap()
                .is_empty()
        );
    }

    proptest! {
        #[test]
        fn flipping_the_trace_swaps_up_and_down(
            x in prop::collection::vec(-1e6f64..1e6, 0..300),
            pick in -5.0f64..310.0,
            sigma in prop_oneof![Just(0.0), 0.0f64..0.2],
            q in 0.5f64..=1.0,
            sign in any::<bool>(),
        ) {
            let p = PolarityParams {
                method: if sign { Method::Sign } else { Method::Pugh },
                min_probability: q,
                noise_window: 0.05,
                ..Default::default()
            };
            let a = polarity(&x, 100.0, pick, sigma, &p).unwrap();
            let neg: Vec<f64> = x.iter().map(|v| -v).collect();
            let b = polarity(&neg, 100.0, pick, sigma, &p).unwrap();
            prop_assert_eq!(a.status, b.status);
            prop_assert_eq!(a.polarity, -b.polarity);
            prop_assert_eq!(a.p_up.to_bits(), b.p_down.to_bits());
            prop_assert_eq!(a.p_down.to_bits(), b.p_up.to_bits());
            if a.status != Status::Measured {
                prop_assert_eq!(a.polarity, 0);
            } else if !sign {
                prop_assert!((0.0..=1.0).contains(&a.p_up));
                prop_assert!((a.p_up + a.p_down - 1.0).abs() < 1e-12);
                let want = if a.p_up >= q && a.p_up > a.p_down {
                    1
                } else if a.p_down >= q && a.p_down > a.p_up {
                    -1
                } else {
                    0
                };
                prop_assert_eq!(a.polarity, want);
            }
            // A power of two does not change it.
            let big: Vec<f64> = x.iter().map(|v| v * 2f64.powi(70)).collect();
            let c = polarity(&big, 100.0, pick, sigma, &p).unwrap();
            prop_assert_eq!((c.polarity, c.status), (a.polarity, a.status));
            prop_assert_eq!(c.p_up.to_bits(), a.p_up.to_bits());
        }

        #[test]
        fn never_panics(
            x in prop::collection::vec(prop_oneof![
                Just(f64::NAN), Just(f64::INFINITY), Just(f64::MAX), Just(0.0), -1e3f64..1e3
            ], 0..80),
            pick in prop_oneof![Just(f64::NAN), Just(f64::NEG_INFINITY), -1e20f64..1e20, 0.0f64..80.0],
            sigma in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(1e-300), -1.0f64..1.0],
            rate in prop_oneof![Just(0.0), Just(f64::NAN), 1e-3f64..1e6],
            window in prop_oneof![Just(f64::INFINITY), -1.0f64..10.0],
            sign in any::<bool>(),
        ) {
            let p = PolarityParams {
                method: if sign { Method::Sign } else { Method::Pugh },
                noise_window: window,
                window,
                ..Default::default()
            };
            if let Ok(r) = polarity(&x, rate, pick, sigma, &p) && r.status == Status::Measured && !sign {
                prop_assert!(r.p_up.is_finite() && r.p_down.is_finite());
            }
        }
    }
}
