//! FilterPicker (Lomax, Satriano & Vassallo, 2012), translated from Matteo
//! Bagagli's NumPy implementation (``filterpicker`` 1.1.0, MIT; see
//! ``LICENSE-FILTERPICKER`` and the notice in ``lib.rs``).
//!
//! The signal is differenced once (Lomax et al., eq. 2, with `y(-1)` the
//! mean over the first `T_long`) inside the first of two one-pole
//! high-pass filters, then low-passed (eqs. 3 to 5, with the published
//! erratum to eq. 5), in bands `n = 0 ..= N` with corner periods
//! `T_n = r^n Δt`, `N` the smallest integer with `r^N Δt >= T_filter` (`r`
//! is [`FilterPickerParams::period_ratio`], 2 in the paper). The
//! characteristic function of a band is the excess of the envelope `Y_n²`
//! over its running mean, divided by its running standard deviation (eqs.
//! 6 and 7, averages decaying over [`FilterPickerParams::long_window`]);
//! the summary characteristic function is the maximum over the bands. A
//! trigger is a sample where it exceeds `S1`; a pick is declared when its
//! integral over the following [`FilterPickerParams::up_window`] exceeds
//! `S2 · T_up`. The pick is the last sample before the trigger where the
//! trigger band's characteristic function was below its own running mean
//! (clamped to `0.5 ..= S1 / 2`); the uncertainty is the time from pick to
//! trigger, at least `T_k / 40` and one sample (the trigger sample,
//! strength and polarity are not moved to meet that floor); the polarity
//! comes from the first differences of the trigger band's filtered signal
//! from the pick to the trigger. After a pick no new pick is made until
//! the summary function drops below 2.
//!
//! [`FilterPickerParams::legacy_filterpicker110`] reproduces filterpicker
//! 1.1.0 instead (bands 1 .. N with its floating-point N, its integral
//! window and uncertainty floor, no triggers in the last `T_up`, no reset
//! when the function never drops below 2);
//! ``PORTING.md`` lists each difference.

use crate::error::{PickError, check_finite, non_negative, positive};

/// FilterPicker parameters. Times are in seconds; they become samples as
/// filterpicker 1.1.0 converts them (`round(t / Δt + 0.00111)`, halves to
/// even).
#[derive(Clone, Debug, PartialEq)]
pub struct FilterPickerParams {
    /// Longest filter period `T_filter` (filterpicker ``filter_window``):
    /// there are `ceil(log_r(T_filter / Δt))` bands.
    pub filter_window: f64,
    /// Time scale `T_long` of the running averages (``longterm_window``).
    /// Triggers in the first `T_long` are ignored.
    pub long_window: f64,
    /// Window `T_up` over which the characteristic function is integrated
    /// after a trigger (``t_up``).
    pub up_window: f64,
    /// Trigger threshold `S1` (``threshold_1``).
    pub trigger_threshold: f64,
    /// Pick threshold `S2` on the mean of the characteristic function over
    /// `T_up` (``threshold_2``).
    pub pick_threshold: f64,
    /// Ratio `r` of the corner periods of successive bands (``base``).
    pub period_ratio: u32,
    /// Reproduce filterpicker 1.1.0 (see the module documentation).
    pub legacy_filterpicker110: bool,
}

impl Default for FilterPickerParams {
    /// filterpicker 1.1.0's defaults, Lomax et al.'s Table 1 at 100 Hz.
    fn default() -> Self {
        Self {
            filter_window: 3.0,
            long_window: 5.0,
            up_window: 0.2,
            trigger_threshold: 10.0,
            pick_threshold: 10.0,
            period_ratio: 2,
            legacy_filterpicker110: false,
        }
    }
}

/// One pick.
#[derive(Clone, Debug, PartialEq)]
pub struct FilterPick {
    /// Sample of the pick.
    pub index: usize,
    /// Sample of the trigger (`index <= trigger`).
    pub trigger: usize,
    /// Pick uncertainty (s).
    pub uncertainty: f64,
    /// Polarity: 1 up, -1 down, 0 undecidable.
    pub polarity: i8,
    /// The summary characteristic function at the trigger (pick strength).
    pub strength: f64,
    /// Index `k` of the trigger band.
    pub band: usize,
    /// Corner period `T_k` of the trigger band (s).
    pub period: f64,
}

/// Samples of `seconds` as filterpicker 1.1.0's ``_sec2sample``.
fn samples(name: &'static str, seconds: f64, per_second: f64) -> Result<usize, PickError> {
    let n = (non_negative(name, seconds)? * per_second + 0.00111).round_ties_even();
    if n > crate::error::MAX_WINDOW as f64 {
        return Err(PickError::param(
            name,
            format!("spans {n} samples, more than {}", crate::error::MAX_WINDOW),
        ));
    }
    Ok(n as usize)
}

/// The run's constants, in samples.
struct Setup {
    delta: f64,
    /// Band indices.
    bands: std::ops::Range<usize>,
    long: usize,
    up: usize,
    s1: f64,
    s2: f64,
    ratio: f64,
    legacy: bool,
}

impl Setup {
    fn new(delta: f64, p: &FilterPickerParams) -> Result<Self, PickError> {
        let delta = positive("delta", delta)?;
        let per_second = 1.0 / delta;
        let filter = samples("filter_window", p.filter_window, per_second)?;
        let long = samples("long_window", p.long_window, per_second)?;
        let up = samples("up_window", p.up_window, per_second)?.max(1);
        let s1 = positive("trigger_threshold", p.trigger_threshold)?;
        let s2 = positive("pick_threshold", p.pick_threshold)?;
        if p.period_ratio < 2 {
            return Err(PickError::param("period_ratio", "must be at least 2"));
        }
        if long == 0 {
            return Err(PickError::param(
                "long_window",
                "must span at least one sample",
            ));
        }
        let r = p.period_ratio as usize;
        // N: the exponent of the longest period, `r^N Δt >= T_filter`.
        let n = if p.legacy_filterpicker110 {
            // filterpicker's floating-point count (one more than the
            // smallest such N when the logarithm rounds up past an integer).
            let (f, b) = (filter as f64, r as f64);
            let top = b.powf((f.ln() / b.ln()).ceil());
            let n = (top.ln() / b.ln()).ceil();
            if n.is_finite() && n >= 0.0 {
                n as usize
            } else {
                0
            }
        } else {
            // The smallest N with r^N >= filter samples, in integers.
            let mut n = 0usize;
            let mut t = 1usize;
            while t < filter {
                t = t.saturating_mul(r);
                n += 1;
            }
            n
        };
        if n == 0 {
            return Err(PickError::param(
                "filter_window",
                format!("must span more than one sample, got {filter}"),
            ));
        }
        // Bands 0 ..= N (the paper's worked example and Earthworm's pick_FP;
        // Table 1's count stops at N - 1); filterpicker 1.1.0 runs 1 .. N.
        let bands = if p.legacy_filterpicker110 {
            1..n
        } else {
            0..n + 1
        };
        // filter <= MAX_WINDOW = 2^40 samples, so N <= 40.
        debug_assert!(bands.len() <= 41);
        Ok(Self {
            delta,
            bands,
            long,
            up,
            s1,
            s2,
            ratio: r as f64,
            legacy: p.legacy_filterpicker110,
        })
    }

    /// Corner period of band `n` in samples.
    fn period(&self, n: usize) -> f64 {
        self.ratio.powi(n as i32)
    }
}

/// State of one band's filters and averages.
#[derive(Clone, Default)]
struct Band {
    c_hp: f64,
    c_lp: f64,
    hp1: f64,
    hp2: f64,
    lp: f64,
    avg: f64,
    vrn: f64,
    sig: f64,
    level: f64,
    /// Last sample where the band's function was below its running level.
    below: usize,
    /// Sum and absolute sum of the first differences of the filtered
    /// signal since `below`.
    sum: f64,
    abs_sum: f64,
}

/// A trigger candidate (a sample where the summary function exceeds S1).
struct Candidate {
    trigger: usize,
    band: usize,
    below: usize,
    sum: f64,
    abs_sum: f64,
}

/// FilterPicker on one trace of sample interval `delta` (s). Returns the
/// picks in time order and fills `cf` (when given, of the data's length)
/// with the summary characteristic function, 0 over the first
/// `long_window` (except with `legacy_filterpicker110`).
pub fn filterpicker(
    x: &[f64],
    delta: f64,
    params: &FilterPickerParams,
    cf: Option<&mut [f64]>,
) -> Result<Vec<FilterPick>, PickError> {
    check_finite("data", x)?;
    let setup = Setup::new(delta, params)?;
    let n = x.len();
    let mut owned;
    let fns: &mut [f64] = match cf {
        Some(cf) => {
            if cf.len() != n {
                return Err(PickError::LengthMismatch {
                    name: "cf",
                    got: cf.len(),
                    expected: n,
                });
            }
            cf
        }
        None => {
            owned = vec![0.0; n];
            &mut owned
        }
    };
    if n == 0 {
        return Ok(Vec::new());
    }
    let candidates = characteristic(x, &setup, fns);
    if !params.legacy_filterpicker110 {
        // The warm-up, where no trigger counts, is 0 (as the STA/LTA
        // functions before their long window).
        fns[..setup.long.min(n)].fill(0.0);
    }
    Ok(declare(&setup, fns, &candidates))
}

/// Run the bands over the data: fills `fns` with the summary function and
/// returns the trigger candidates after the first `long` samples.
fn characteristic(x: &[f64], s: &Setup, fns: &mut [f64]) -> Vec<Candidate> {
    let k = crate::util::safe_scale(x);
    let y = |i: usize| x[i] * k;
    let n = x.len();
    let n_avg = s.long.min(n);
    let y0 = (0..n_avg).map(y).sum::<f64>() / n_avg as f64;
    let c_long = 1.0 - 1.0 / s.long as f64;
    let c_new = 1.0 - c_long;
    let mut bands: Vec<Band> = s
        .bands
        .clone()
        .map(|b| {
            let w = (s.period(b) * s.delta) / (2.0 * std::f64::consts::PI);
            Band {
                c_hp: w / (w + s.delta),
                c_lp: s.delta / (w + s.delta),
                level: s.s1 / 2.0,
                ..Band::default()
            }
        })
        .collect();
    let clip = 5.0 * s.s1;
    let mut prev = y0;
    let mut candidates = Vec::new();
    for (i, slot) in fns.iter_mut().enumerate() {
        let yi = y(i);
        let mut best = 0.0f64;
        let mut trigger_band = None;
        for (j, b) in bands.iter_mut().enumerate() {
            // Eqs. 2 and 3: the first high-pass of the data, whose
            // difference y(i) - y(i-1) (y(-1) the mean over T_long) is eq. 2,
            // in filterpicker's order of operations.
            let hp1 = b.c_hp * ((b.hp1 + yi) - prev);
            let hp2 = b.c_hp * ((b.hp2 + hp1) - b.hp1);
            let lp = b.lp + b.c_lp * (hp2 - b.lp);
            let dy = lp - b.lp;
            (b.hp1, b.hp2, b.lp) = (hp1, hp2, lp);
            let mut en = lp * lp;
            let mut f = 0.0;
            if b.sig > f64::MIN_POSITIVE {
                let r = (en - b.avg) / b.sig;
                if r > clip {
                    en = clip * b.sig + b.avg;
                    f = clip;
                } else if r >= 1.0 {
                    f = r;
                }
            }
            b.avg = c_long * b.avg + c_new * en;
            b.vrn = c_long * b.vrn + c_new * ((en - b.avg) * (en - b.avg));
            b.sig = b.vrn.sqrt();
            b.level = (c_long * b.level + c_new * f).min(s.s1 / 2.0).max(0.5);
            if f - b.level < 0.0 {
                (b.below, b.sum, b.abs_sum) = (i, 0.0, 0.0);
            } else {
                b.sum += dy;
                b.abs_sum += dy.abs();
            }
            if f > best {
                best = f;
            }
            if trigger_band.is_none() && f > s.s1 {
                trigger_band = Some(j);
            }
        }
        *slot = best;
        prev = yi;
        if let Some(j) = trigger_band
            && i >= s.long
        {
            let b = &bands[j];
            candidates.push(Candidate {
                trigger: i,
                band: s.bands.start + j,
                below: b.below,
                sum: b.sum,
                abs_sum: b.abs_sum,
            });
        }
    }
    candidates
}

/// Whether the trigger at `t` is confirmed: the integral of the summary
/// function over the `up` samples from `t` (fewer at the end of the data)
/// exceeds `S2 · up`; filterpicker 1.1.0 averages `fns[t + 1 .. t + up - 1]`
/// over `up` samples and needs all `up` samples.
fn confirmed(s: &Setup, fns: &[f64], t: usize) -> bool {
    let n = fns.len();
    if s.legacy {
        if t + s.up > n {
            return false;
        }
        let inv = 1.0 / s.up as f64;
        let mut sum = 0.0;
        for &v in &fns[t + 1..(t + s.up).saturating_sub(1).max(t + 1)] {
            sum += v * inv;
            if sum > s.s2 {
                return true;
            }
        }
        false
    } else {
        let need = s.s2 * s.up as f64;
        let mut sum = 0.0;
        for &v in &fns[t..(t + s.up).min(n)] {
            sum += v;
            if sum > need {
                return true;
            }
        }
        false
    }
}

/// The picks from the candidates.
fn declare(s: &Setup, fns: &[f64], candidates: &[Candidate]) -> Vec<FilterPick> {
    let mut picks = Vec::new();
    // Candidates up to this sample are blocked by the last pick.
    let mut blocked_to: Option<usize> = None;
    for c in candidates {
        let t = c.trigger;
        if blocked_to.is_some_and(|b| t <= b) || !confirmed(s, fns, t) {
            continue;
        }
        // The pick is the last sample where the trigger band's function was
        // below its level, "near the last point with CF within the pre-phase
        // signal or noise" (Lomax et al.): before the trigger, whose
        // function exceeds S1 > the level.
        let index = c.below;
        let back = t - index;
        let period = s.period(c.band);
        // The uncertainty is the half width t_trig - t_pick. The paper's
        // floor T/40 on it is /20 on the full width; filterpicker 1.1.0
        // applies /20 to the half width. One sample at least (in effect
        // already, as the pick precedes the trigger).
        let floor = if s.legacy {
            period / 20.0
        } else {
            (period / 40.0).max(1.0)
        };
        let uncertainty = if (back as f64) < floor {
            floor * s.delta
        } else {
            back as f64 * s.delta
        };
        let polarity = if c.sum.abs() > 0.66 * c.abs_sum {
            c.sum.signum() as i8
        } else {
            0
        };
        picks.push(FilterPick {
            index,
            trigger: t,
            uncertainty,
            polarity,
            strength: fns[t],
            band: c.band,
            period: period * s.delta,
        });
        // No new pick until the summary function drops below 2; if it
        // never does, none for the rest of the data (filterpicker 1.1.0
        // then blocks nothing).
        blocked_to = match fns[t..].iter().position(|&v| v < 2.0) {
            Some(drop) => Some(t + drop),
            None if s.legacy => blocked_to,
            None => Some(usize::MAX),
        };
    }
    picks
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Deterministic noise plus a decaying sinusoid from `onset` on with
    /// first motion `sign`.
    pub(crate) fn event(n: usize, onset: usize, amp: f64, sign: f64, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut x: Vec<f64> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        for (k, v) in x[onset..].iter_mut().enumerate() {
            let t = k as f64 / 100.0;
            *v += sign * amp * (2.0 * std::f64::consts::PI * 5.0 * t).sin() * (-t / 2.0).exp();
        }
        x
    }

    fn run(x: &[f64], p: &FilterPickerParams) -> (Vec<FilterPick>, Vec<f64>) {
        let mut cf = vec![0.0; x.len()];
        let picks = filterpicker(x, 0.01, p, Some(&mut cf)).unwrap();
        (picks, cf)
    }

    #[test]
    fn picks_an_impulsive_onset_with_its_polarity() {
        for legacy in [false, true] {
            let p = FilterPickerParams {
                legacy_filterpicker110: legacy,
                ..Default::default()
            };
            for sign in [1.0, -1.0] {
                let x = event(3000, 1500, 50.0, sign, 1);
                let (picks, cf) = run(&x, &p);
                assert_eq!(picks.len(), 1, "{legacy} {picks:?}");
                let pk = &picks[0];
                assert!(pk.index.abs_diff(1500) <= 2, "{legacy} {pk:?}");
                assert!(pk.index <= pk.trigger && pk.uncertainty > 0.0);
                assert_eq!(pk.polarity as f64, sign, "{legacy} {pk:?}");
                assert_eq!(pk.strength, cf[pk.trigger]);
                assert!(pk.strength > 10.0);
                assert!((pk.period - 0.01 * 2f64.powi(pk.band as i32)).abs() < 1e-15);
                assert!(cf.iter().all(|v| v.is_finite() && *v >= 0.0));
                // The warm-up (500 samples) is 0 only in the fixed mode.
                assert_eq!(cf[..500].iter().all(|v| *v == 0.0), !legacy);
            }
        }
    }

    #[test]
    fn noise_and_short_data_give_no_picks() {
        let p = FilterPickerParams::default();
        let x = event(3000, 2999, 0.0, 1.0, 2);
        assert!(run(&x, &p).0.is_empty());
        // Shorter than the long window: no trigger is considered.
        let x = event(400, 200, 100.0, 1.0, 3);
        assert!(run(&x, &p).0.is_empty());
        assert!(filterpicker(&[], 0.01, &p, None).unwrap().is_empty());
        assert!(run(&[0.0; 700], &p).1.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn scale_does_not_change_the_result() {
        let p = FilterPickerParams::default();
        let x = event(3000, 1500, 50.0, 1.0, 4);
        let (a, ca) = run(&x, &p);
        for k in [-200, -80, 3, 80, 200] {
            let y: Vec<f64> = x.iter().map(|v| v * 2f64.powi(k)).collect();
            let (b, cb) = run(&y, &p);
            assert_eq!(a, b, "{k}");
            assert_eq!(ca, cb, "{k}");
        }
    }

    #[test]
    fn band_counts() {
        let s = |w: f64, r: u32, legacy: bool| {
            Setup::new(
                0.01,
                &FilterPickerParams {
                    filter_window: w,
                    period_ratio: r,
                    legacy_filterpicker110: legacy,
                    ..Default::default()
                },
            )
            .map(|s| s.bands)
        };
        // 300 samples: N = 9 (2^9 = 512 >= 300); ten bands 0 ..= 9 as in
        // the paper's text and Earthworm (Table 1 says nine); 1.1.0 runs
        // 1 .. 9.
        assert_eq!(s(3.0, 2, false), Ok(0..10));
        assert_eq!(s(3.0, 2, true), Ok(1..9));
        assert_eq!(s(0.02, 2, false), Ok(0..2));
        // filterpicker's floating-point N is 4 for 26 samples in base 5
        // (log(125) / log(5) rounds up past 3).
        assert_eq!(s(0.26, 5, false), Ok(0..4));
        assert_eq!(s(0.26, 5, true), Ok(1..4));
        assert!(s(0.01, 2, false).is_err());
        assert!(s(0.0, 2, true).is_err());
        assert!(s(1e30, 2, false).is_err());
        assert!(s(1.0, 1, false).is_err());
        assert!(s(1e15, 2, false).is_err());
    }

    #[test]
    fn validation() {
        let x = [0.0; 10];
        let p = FilterPickerParams::default();
        assert!(filterpicker(&[1.0, f64::NAN], 0.01, &p, None).is_err());
        assert!(filterpicker(&x, 0.0, &p, None).is_err());
        assert!(filterpicker(&x, 0.01, &p, Some(&mut [0.0; 3])).is_err());
        for bad in [
            FilterPickerParams {
                long_window: 0.0,
                ..p.clone()
            },
            FilterPickerParams {
                trigger_threshold: 0.0,
                ..p.clone()
            },
            FilterPickerParams {
                pick_threshold: f64::NAN,
                ..p.clone()
            },
            FilterPickerParams {
                up_window: -1.0,
                ..p.clone()
            },
        ] {
            assert!(filterpicker(&x, 0.01, &bad, None).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn legacy_window_and_blocking() {
        // A summary function that stays high to the end: filterpicker
        // 1.1.0 picks again at every later confirmed trigger.
        let p = FilterPickerParams {
            legacy_filterpicker110: true,
            up_window: 0.03,
            ..Default::default()
        };
        let s = Setup::new(0.01, &p).unwrap();
        let fns = vec![40.0; 20];
        let cands: Vec<Candidate> = (5..18)
            .map(|t| Candidate {
                trigger: t,
                band: 1,
                below: t - 1,
                sum: 1.0,
                abs_sum: 1.0,
            })
            .collect();
        // up = 3 samples: one sample averaged, triggers up to n - up.
        assert_eq!(declare(&s, &fns, &cands).len(), 13);
        let fixed = Setup {
            legacy: false,
            ..Setup::new(0.01, &p).unwrap()
        };
        assert_eq!(declare(&fixed, &fns, &cands).len(), 1);
        // A trigger at the very end is confirmed by the samples it has.
        assert!(confirmed(&fixed, &fns, 19));
        assert!(!confirmed(&s, &fns, 19));
        // Two-sample windows average nothing in filterpicker 1.1.0.
        let two = Setup {
            up: 2,
            ..Setup::new(0.01, &p).unwrap()
        };
        assert!(!confirmed(&two, &fns, 5));
    }

    #[test]
    fn a_step_is_picked_at_the_last_noise_sample() {
        // The pick is the last sample below the level, one before the
        // trigger at the first signal sample, in both modes.
        let mut x = event(3000, 2999, 0.0, 1.0, 5);
        x[1500..].iter_mut().for_each(|v| *v += 30.0);
        for legacy in [false, true] {
            let p = FilterPickerParams {
                legacy_filterpicker110: legacy,
                ..Default::default()
            };
            let picks = run(&x, &p).0;
            assert_eq!(picks.len(), 1, "{legacy}");
            assert_eq!((picks[0].index, picks[0].trigger), (1499, 1500), "{legacy}");
            assert_eq!(picks[0].uncertainty, 0.01, "{legacy}");
            assert_eq!(picks[0].polarity, 1, "{legacy}");
        }
    }

    #[test]
    fn uncertainty_floor_and_polarity() {
        // A pick at its trigger in band 6 (64 samples): the uncertainty is
        // the floor, T/40 (Lomax et al.), T/20 in filterpicker 1.1.0.
        let p = FilterPickerParams::default();
        let fixed = Setup::new(0.01, &p).unwrap();
        let legacy = Setup {
            legacy: true,
            ..Setup::new(0.01, &p).unwrap()
        };
        let fns = vec![40.0; 100];
        let at = |sum: f64| Candidate {
            trigger: 10,
            band: 6,
            below: 10,
            sum,
            abs_sum: 1.0,
        };
        let pick = |s: &Setup, sum: f64| declare(s, &fns, &[at(sum)])[0].clone();
        assert!((pick(&fixed, 1.0).uncertainty - 0.016).abs() < 1e-15);
        assert!((pick(&legacy, 1.0).uncertainty - 0.032).abs() < 1e-15);
        // Band 0's floor T/40 is a fortieth of a sample: one sample instead.
        let band0 = Candidate { band: 0, ..at(1.0) };
        assert_eq!(declare(&fixed, &fns, &[band0])[0].uncertainty, 0.01);
        // Polarity: the sign of the summed first differences when they
        // make up more than 66% of their absolute sum, else undecidable.
        assert_eq!(pick(&fixed, -0.7).polarity, -1);
        assert_eq!(pick(&fixed, 0.66).polarity, 0);
        assert_eq!(pick(&fixed, 1.0).polarity, 1);
    }

    proptest! {
        #[test]
        fn picks_are_ordered_and_bounded(
            x in prop::collection::vec(-1e4f64..1e4, 0..800),
            spike in 0usize..800,
            legacy in any::<bool>(),
            s1 in 1.0f64..20.0,
        ) {
            let mut x = x;
            if spike < x.len() { x[spike] *= 1e3; }
            let p = FilterPickerParams {
                long_window: 1.0,
                filter_window: 0.3,
                up_window: 0.05,
                trigger_threshold: s1,
                legacy_filterpicker110: legacy,
                ..Default::default()
            };
            let mut cf = vec![0.0; x.len()];
            let picks = filterpicker(&x, 0.01, &p, Some(&mut cf)).unwrap();
            prop_assert!(cf.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 5.0 * s1));
            for w in picks.windows(2) {
                prop_assert!(w[0].trigger < w[1].trigger);
            }
            for pk in &picks {
                prop_assert!(pk.index <= pk.trigger && pk.trigger < x.len());
                prop_assert!(pk.trigger >= 100);
                prop_assert!(pk.uncertainty > 0.0 && pk.strength > s1);
            }
        }
    }
}
