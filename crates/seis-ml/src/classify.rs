//! SeisBench's ``picks_from_annotations`` and
//! ``detections_from_annotations``: ObsPy's ``trigger_onset`` on each
//! annotation trace, the lower threshold half the upper.

use rayon::prelude::*;
use seis_pick::trigger_onset;
use seis_waveform::time;

use crate::error::{MlError, Result};

/// What a class gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Picks at the maximum of each trigger.
    Pick,
    /// Detections spanning each trigger.
    Detection,
}

/// One class to trigger on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// The class (annotation label).
    pub label: usize,
    /// The upper threshold; the lower is half of it.
    pub threshold: f64,
    /// Picks or detections.
    pub kind: Kind,
}

/// An annotation trace to classify.
#[derive(Debug, Clone, Copy)]
pub struct Trace<'a> {
    pub label: usize,
    /// Start time (ns).
    pub start: i64,
    pub sampling_rate: f64,
    pub data: &'a [f32],
}

/// One pick or detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    /// The annotation trace it comes from (index).
    pub trace: usize,
    /// The rule that found it (index).
    pub rule: usize,
    /// Trigger on and off times (ns).
    pub start: i64,
    pub end: i64,
    /// Time of the maximum (picks; the start for detections).
    pub peak: i64,
    /// The maximum.
    pub peak_value: f32,
}

/// The picks and detections of `traces` under `rules`, by rule, then trace,
/// then time (SeisBench sorts its picks with a comparison that is no strict
/// order; seis's tables sort by time). The thresholds are compared in
/// float32, as numpy compares a float32 array with a Python float: a
/// threshold beyond float32's range becomes infinite and triggers nowhere.
pub fn classify(traces: &[Trace<'_>], rules: &[Rule]) -> Result<Vec<Found>> {
    check_rules(rules)?;
    for (i, t) in traces.iter().enumerate() {
        if !(t.sampling_rate.is_finite() && t.sampling_rate > 0.0) {
            return Err(MlError::input(format!(
                "annotation {i}: the sampling rate must be finite and positive, got {}",
                t.sampling_rate
            )));
        }
    }
    let per_trace: Vec<Vec<Found>> = traces
        .par_iter()
        .enumerate()
        .map(|(ti, t)| trace_found(ti, t, 0, rules))
        .collect::<Result<_>>()?;
    let mut out: Vec<Found> = per_trace.into_iter().flatten().collect();
    out.sort_by_key(|f| f.rule); // stable: then trace, then time
    Ok(out)
}

/// Checks the thresholds.
pub(crate) fn check_rules(rules: &[Rule]) -> Result<()> {
    match rules
        .iter()
        .find(|r| !(r.threshold.is_finite() && r.threshold >= 0.0))
    {
        Some(r) => Err(MlError::param(
            "threshold",
            format!("must be finite and not negative, got {}", r.threshold),
        )),
        None => Ok(()),
    }
}

impl Rule {
    /// The lower threshold, in float32 as the upper.
    pub(crate) fn off(&self) -> f32 {
        (self.threshold / 2.0) as f32
    }
}

/// The finds of every rule on one trace, its data widened once: those are
/// its samples from `first` on.
pub(crate) fn trace_found(
    ti: usize,
    t: &Trace<'_>,
    first: usize,
    rules: &[Rule],
) -> Result<Vec<Found>> {
    let mut out = Vec::new();
    let mut cf: Option<Vec<f64>> = None;
    for (ri, r) in rules.iter().enumerate() {
        let on = r.threshold as f32;
        if r.label != t.label || on.is_infinite() {
            continue;
        }
        let off = f64::from(r.off());
        let cf = cf.get_or_insert_with(|| t.data.iter().map(|&v| f64::from(v)).collect());
        let at = |s: usize| time::add(t.start, (first + s) as f64 / t.sampling_rate);
        for trig in trigger_onset(cf, f64::from(on), off, None, false)? {
            let seg = &t.data[trig.on..=trig.off];
            // np.argmax: the first maximum.
            let (k, &peak_value) =
                seg.iter().enumerate().fold(
                    (0, &seg[0]),
                    |best, (i, v)| {
                        if *v > *best.1 { (i, v) } else { best }
                    },
                );
            let start = at(trig.on)?;
            out.push(Found {
                trace: ti,
                rule: ri,
                start,
                end: at(trig.off)?,
                peak: match r.kind {
                    Kind::Pick => at(trig.on + k)?,
                    Kind::Detection => start,
                },
                peak_value,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    #[test]
    fn triggers_in_float32() {
        // 0.3 as float32 is 0.30000001192..., above the float64 0.3: a value
        // of exactly float32(0.3) triggers, as in numpy.
        let p = 0.3_f32;
        let data = [0.0, 0.2, p, 0.5, 0.5, 0.16, 0.1, 0.4, 0.0];
        let tr = Trace {
            label: 1,
            start: 10 * S,
            sampling_rate: 2.0,
            data: &data,
        };
        let rules = [
            Rule {
                label: 1,
                threshold: 0.3,
                kind: Kind::Pick,
            },
            Rule {
                label: 1,
                threshold: 0.3,
                kind: Kind::Detection,
            },
            Rule {
                label: 0,
                threshold: 0.3,
                kind: Kind::Pick,
            },
        ];
        let got = classify(&[tr], &rules).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(
            (got[0].start, got[0].end, got[0].peak),
            (11 * S, 12 * S + S / 2, 11 * S + S / 2)
        );
        assert_eq!(got[0].peak_value, 0.5);
        assert_eq!(
            (got[1].start, got[1].peak),
            (13 * S + S / 2, 13 * S + S / 2)
        );
        assert_eq!(got[2].rule, 1);
        assert_eq!(got[2].peak, got[2].start);
        let bad = |threshold| {
            classify(
                &[tr],
                &[Rule {
                    label: 1,
                    threshold,
                    kind: Kind::Pick,
                }],
            )
        };
        assert!(bad(-0.1).is_err());
        assert!(bad(f64::NAN).is_err());
        // Beyond float32: infinite, as numpy casts a Python float.
        assert!(bad(1e40).unwrap().is_empty());
        // ObsPy's trigger_onset compares with >=: float32(0.7) triggers at a
        // threshold of 0.7 (and the off threshold 0.35 holds the next sample).
        let edge = [0.7_f32, 0.35, 0.0, 0.0];
        let tr7 = Trace { data: &edge, ..tr };
        let got = classify(
            &[tr7],
            &[Rule {
                label: 1,
                threshold: 0.7,
                kind: Kind::Pick,
            }],
        )
        .unwrap();
        assert_eq!((got[0].start, got[0].end), (10 * S, 10 * S + S / 2));
        let mut z = tr;
        z.sampling_rate = 0.0;
        assert!(classify(&[z], &rules).is_err());
    }
}
