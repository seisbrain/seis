//! SeisBench's ``picks_from_annotations`` and
//! ``detections_from_annotations``: ObsPy's ``trigger_onset`` on each
//! annotation trace, the lower threshold half the upper.

use rayon::prelude::*;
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
        .map(|(ti, t)| trace_found(ti, t, rules))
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

/// The trigger of a rule on one annotation trace, whose samples may come in
/// parts: ObsPy's ``trigger_onset``, with the lower threshold half the upper.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Trigger {
    /// The samples so far.
    seen: usize,
    /// While it is on: its first sample, and the first of the highest.
    on: Option<(usize, usize, f32)>,
}

/// What a [`Trigger`] needs to know of its annotation trace.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Source {
    /// [`Found::trace`].
    pub(crate) trace: usize,
    /// Start time (ns).
    pub(crate) start: i64,
    pub(crate) sampling_rate: f64,
}

impl Trigger {
    /// Goes on with `values`; `rule` is number `k`.
    pub(crate) fn push(
        &mut self,
        values: &[f32],
        (k, rule): (usize, &Rule),
        source: &Source,
        out: &mut Vec<Found>,
    ) -> Result<()> {
        let (upper, lower) = (rule.threshold as f32, (rule.threshold / 2.0) as f32);
        if upper.is_infinite() {
            return Ok(());
        }
        for &v in values {
            match &mut self.on {
                Some((_, peak, value)) if v >= lower => {
                    if v > *value {
                        (*peak, *value) = (self.seen, v);
                    }
                }
                Some(_) => self.end((k, rule), source, out)?,
                None if v >= upper => self.on = Some((self.seen, self.seen, v)),
                None => {}
            }
            self.seen += 1;
        }
        Ok(())
    }

    /// A trigger that is on is off after the samples so far.
    pub(crate) fn end(
        &mut self,
        (k, rule): (usize, &Rule),
        source: &Source,
        out: &mut Vec<Found>,
    ) -> Result<()> {
        let Some((first, peak, peak_value)) = self.on.take() else {
            return Ok(());
        };
        let at = |sample: usize| time::add(source.start, sample as f64 / source.sampling_rate);
        let start = at(first)?;
        out.push(Found {
            trace: source.trace,
            rule: k,
            start,
            end: at(self.seen - 1)?,
            peak: match rule.kind {
                Kind::Pick => at(peak)?,
                Kind::Detection => start,
            },
            peak_value,
        });
        Ok(())
    }
}

/// The finds of every rule on trace `ti`.
fn trace_found(ti: usize, t: &Trace<'_>, rules: &[Rule]) -> Result<Vec<Found>> {
    let source = Source {
        trace: ti,
        start: t.start,
        sampling_rate: t.sampling_rate,
    };
    let mut out = Vec::new();
    for rule in rules.iter().enumerate().filter(|(_, r)| r.label == t.label) {
        let mut trigger = Trigger::default();
        trigger.push(t.data, rule, &source, &mut out)?;
        trigger.end(rule, &source, &mut out)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::strategy::Strategy;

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

    proptest::proptest! {
        /// ObsPy's triggers and numpy's maxima, in parts of any size.
        #[test]
        fn triggers_as_obspy(
            data in proptest::collection::vec(
                proptest::prop_oneof![
                    (0_u8..6).prop_map(|v| f32::from(v) / 10.0),
                    proptest::strategy::Just(f32::NAN),
                ],
                0..60,
            ),
            threshold in 0_u8..7,
            size in 1_usize..20,
        ) {
            let rule = Rule { label: 0, threshold: f64::from(threshold) / 10.0, kind: Kind::Pick };
            let source = Source { trace: 3, start: 0, sampling_rate: 1.0 };
            let (mut trigger, mut got) = (Trigger::default(), Vec::new());
            for values in data.chunks(size) {
                trigger.push(values, (5, &rule), &source, &mut got).unwrap();
            }
            trigger.end((5, &rule), &source, &mut got).unwrap();
            let cf: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
            let on = rule.threshold as f32;
            let off = (rule.threshold / 2.0) as f32;
            let want: Vec<Found> =
                seis_pick::trigger_onset(&cf, f64::from(on), f64::from(off), None, false)
                    .unwrap()
                    .into_iter()
                    .map(|t| {
                        let of = &data[t.on..=t.off];
                        let top = of.iter().copied().fold(f32::MIN, f32::max);
                        let k = t.on + of.iter().position(|&v| v == top).unwrap();
                        Found {
                            trace: 3,
                            rule: 5,
                            start: t.on as i64 * S,
                            end: t.off as i64 * S,
                            peak: k as i64 * S,
                            peak_value: top,
                        }
                    })
                    .collect();
            proptest::prop_assert_eq!(got, want);
        }
    }
}
