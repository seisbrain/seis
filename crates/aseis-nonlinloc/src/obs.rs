//! Phase observations: the NLLOC_OBS format (`GetNextObs`, `ReadArrival`),
//! phase identification (`LOCPHASEID`, `IsPhaseID`, `EvalPhaseID`) and
//! quality-to-error conversion (`LOCQUAL2ERR`, `Qual2Err`).

use ndarray::Array1;

use crate::error::{NllError, Result};
use crate::locate::Picks;
use aseis_core::time::days_from_civil;

/// Null string field (`ARRIVAL_NULL_STR`).
pub const NULL_STR: &str = "?";

/// One phase arrival as read from an observation file.
#[derive(Clone, Debug, PartialEq)]
pub struct Arrival {
    /// Station label (time grid label).
    pub station: String,
    /// Instrument; a leading `*` marks a pick without absolute timing.
    pub instrument: String,
    /// Component.
    pub component: String,
    /// Onset (`i`, `e`, `?`).
    pub onset: String,
    /// Phase; a leading `*` gives the arrival zero weight.
    pub phase: String,
    /// First motion.
    pub first_motion: String,
    /// Day of the pick (days since 1970-01-01).
    pub day: i64,
    /// Pick time in seconds after the start of `day`.
    pub second: f64,
    /// Error type (`GAU`; `QUAL` input is converted to `GAU`).
    pub error_type: String,
    /// Pick error (s).
    pub error: f64,
    /// Coda duration (-1 if unset).
    pub coda_duration: f64,
    /// Amplitude (-1 if unset).
    pub amplitude: f64,
    /// Period (-1 if unset).
    pub period: f64,
    /// A priori weight (NLL phase format 2; default 1).
    pub prior_weight: f64,
}

impl Arrival {
    /// Arrival with null text fields, error 0 and prior weight 1.
    pub fn new(station: &str, phase: &str, day: i64, second: f64, error: f64) -> Self {
        Self {
            station: station.to_string(),
            instrument: NULL_STR.into(),
            component: NULL_STR.into(),
            onset: NULL_STR.into(),
            phase: phase.to_string(),
            first_motion: NULL_STR.into(),
            day,
            second,
            error_type: "GAU".into(),
            error,
            coda_duration: -1.0,
            amplitude: -1.0,
            period: -1.0,
            prior_weight: 1.0,
        }
    }

    /// Pick time in seconds since 1970-01-01.
    pub fn epoch(&self) -> f64 {
        self.day as f64 * 86400.0 + self.second
    }
}

/// Arrivals of several events, stored flat with event offsets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observations {
    /// All arrivals, event after event.
    pub arrivals: Vec<Arrival>,
    /// `event_offsets[i]..event_offsets[i + 1]` are the arrivals of event
    /// `i`; starts with 0 and has one more entry than there are events.
    pub event_offsets: Vec<usize>,
    /// Event public ids (`PUBLIC_ID` lines), one per event.
    pub public_ids: Vec<Option<String>>,
}

impl Observations {
    /// Single event.
    pub fn single(arrivals: Vec<Arrival>) -> Self {
        let n = arrivals.len();
        Self {
            arrivals,
            event_offsets: vec![0, n],
            public_ids: vec![None],
        }
    }

    /// Number of events.
    pub fn num_events(&self) -> usize {
        self.event_offsets.len().saturating_sub(1)
    }

    /// Arrivals of event `i`.
    pub fn event(&self, i: usize) -> &[Arrival] {
        &self.arrivals[self.event_offsets[i]..self.event_offsets[i + 1]]
    }

    /// Check offsets and public ids.
    /// Pick columns of all arrivals. `BOX` errors (ignored by NLLoc) get
    /// weight 0.
    pub fn picks(&self) -> PickColumns {
        let a = &self.arrivals;
        PickColumns {
            station: a.iter().map(|a| a.station.clone()).collect(),
            phase: a.iter().map(|a| a.phase.clone()).collect(),
            instrument: a.iter().map(|a| a.instrument.clone()).collect(),
            time: a.iter().map(Arrival::epoch).collect(),
            error: a.iter().map(|a| a.error).collect(),
            weight: a
                .iter()
                .map(|a| {
                    if a.error_type == "BOX" {
                        0.0
                    } else {
                        a.prior_weight
                    }
                })
                .collect(),
        }
    }

    /// Event offsets as `i64` (see [`crate::locate::Events`]).
    pub fn offsets(&self) -> Array1<i64> {
        self.event_offsets.iter().map(|&o| o as i64).collect()
    }

    pub fn validate(&self) -> Result<()> {
        let ok = self.event_offsets.first() == Some(&0)
            && self.event_offsets.last() == Some(&self.arrivals.len())
            && self.event_offsets.windows(2).all(|w| w[0] <= w[1])
            && self.public_ids.len() == self.num_events();
        if ok {
            Ok(())
        } else {
            Err(NllError::InvalidParameter(
                "event offsets must rise from 0 to the number of arrivals, with one public id per event"
                    .into(),
            ))
        }
    }
}

/// Phase identification table (`LOCPHASEID phase id1 id2 ...`).
/// Owned pick columns (see [`crate::locate::Picks`] for the meaning).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PickColumns {
    /// Station labels.
    pub station: Vec<String>,
    /// Phases.
    pub phase: Vec<String>,
    /// Instruments.
    pub instrument: Vec<String>,
    /// Times (s since 1970-01-01).
    pub time: Array1<f64>,
    /// Errors (s).
    pub error: Array1<f64>,
    /// A priori weights.
    pub weight: Array1<f64>,
}

impl PickColumns {
    /// Borrowed view for [`crate::locate::locate`].
    pub fn view(&self) -> Picks<'_> {
        Picks {
            station: &self.station,
            phase: &self.phase,
            time: self.time.view(),
            error: self.error.view(),
            weight: Some(self.weight.view()),
            instrument: Some(&self.instrument),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseIds {
    entries: Vec<(String, Vec<String>)>,
}

impl PhaseIds {
    /// Empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// The common `P P p Pn Pg` / `S S s Sn Sg` table.
    pub fn standard() -> Self {
        let mut t = Self::new();
        t.add("P", &["P", "p", "Pn", "Pg"]);
        t.add("S", &["S", "s", "Sn", "Sg"]);
        t
    }

    /// The phases and the labels identified with each, in order.
    pub fn entries(&self) -> &[(String, Vec<String>)] {
        &self.entries
    }

    /// Add a phase and the labels identified with it.
    pub fn add(&mut self, phase: &str, ids: &[&str]) {
        self.entries.push((
            phase.to_string(),
            ids.iter().map(|s| s.to_string()).collect(),
        ));
    }

    /// Parse the arguments of a `LOCPHASEID` line and add them.
    pub fn add_line(&mut self, args: &str) -> Result<()> {
        let mut t = args.split_whitespace();
        let phase = t.next().ok_or_else(|| NllError::Parse {
            line: 0,
            message: "LOCPHASEID needs a phase".into(),
        })?;
        let ids: Vec<&str> = t.collect();
        self.add(phase, &ids);
        Ok(())
    }

    /// True if `phase` is `check` or listed under `check` (`IsPhaseID`).
    pub fn is(&self, phase: &str, check: &str) -> bool {
        let phase: String = phase.split_whitespace().collect();
        if phase.is_empty() {
            return false;
        }
        if phase == check {
            return true;
        }
        self.entries
            .iter()
            .any(|(p, ids)| p == check && ids.contains(&phase))
    }

    /// First table phase that `phase` identifies with, else `phase` itself
    /// (`EvalPhaseID`).
    pub fn eval(&self, phase: &str) -> String {
        self.entries
            .iter()
            .find(|(p, _)| self.is(phase, p))
            .map(|(p, _)| p.clone())
            .unwrap_or_else(|| phase.to_string())
    }
}

/// Options for reading observations.
#[derive(Clone, Debug, PartialEq)]
pub struct ObsOptions {
    /// Pick error (s) for each quality class (`LOCQUAL2ERR`).
    pub qual2err: Vec<f64>,
    /// Phase identification, used to map negative GAU errors to the P (0)
    /// or other (1) quality class.
    pub phase_ids: PhaseIds,
}

impl Default for ObsOptions {
    fn default() -> Self {
        Self {
            qual2err: vec![0.1, 0.5, 1.0, 2.0, 99999.9],
            phase_ids: PhaseIds::standard(),
        }
    }
}

fn qual2err(q: i64, table: &[f64]) -> Result<f64> {
    if table.is_empty() {
        return Err(NllError::InvalidParameter(
            "quality class used but LOCQUAL2ERR table is empty".into(),
        ));
    }
    let i = if q >= 0 && (q as usize) < table.len() {
        q as usize
    } else {
        table.len() - 1
    };
    Ok(table[i])
}

/// Parse one NLLOC_OBS phase line (`ReadArrival`). Returns `Ok(None)` if
/// the line is not a phase line.
pub fn parse_phase_line(line: &str, opts: &ObsOptions) -> Result<Option<Arrival>> {
    let t: Vec<&str> = line.split_whitespace().collect();
    if t.len() < 14 {
        return Ok(None);
    }
    let num = |i: usize| t[i].parse::<f64>().ok();
    let int = |i: usize| t[i].parse::<i64>().ok();
    let (Some(date), Some(hrmn), Some(sec), Some(err), Some(coda), Some(amp), Some(per)) =
        (int(6), int(7), num(8), num(10), num(11), num(12), num(13))
    else {
        return Ok(None);
    };
    let (year, month, dom) = (date / 10000, (date % 10000) / 100, date % 100);
    let (hour, minute) = (hrmn / 100, hrmn % 100);
    if !(0..=99_991_231).contains(&date)
        || !(0..=9999).contains(&hrmn)
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&dom)
        || !sec.is_finite()
    {
        return Err(NllError::Parse {
            line: 0,
            message: format!("invalid date/time in phase line {line:?}"),
        });
    }
    let null = |s: &str| {
        if s.starts_with(|c: char| c.is_ascii_graphic()) {
            s.to_string()
        } else {
            NULL_STR.to_string()
        }
    };
    let mut a = Arrival {
        station: t[0].to_string(),
        instrument: t[1].to_string(),
        component: null(t[2]),
        onset: null(t[3]),
        phase: null(t[4]),
        first_motion: null(t[5]),
        day: days_from_civil(year, month, dom),
        second: (hour * 3600 + minute * 60) as f64 + sec,
        error_type: t[9].to_string(),
        error: err,
        coda_duration: if coda < 1e-30 { -1.0 } else { coda },
        amplitude: if amp < 1e-30 { -1.0 } else { amp },
        period: if per < 1e-30 { -1.0 } else { per },
        prior_weight: t.get(14).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0),
    };
    if a.error_type == "QUAL" {
        a.error = qual2err(a.error.round() as i64, &opts.qual2err)?;
        a.error_type = "GAU".into();
    } else if a.error_type == "GAU" && a.error < 0.0 {
        let q = if opts.phase_ids.is(&a.phase, "P") {
            0
        } else {
            1
        };
        a.error = qual2err(q, &opts.qual2err)?;
    }
    Ok(Some(a))
}

/// Parse NLLOC_OBS text into events. Events are separated by any line that
/// is not a phase line (blank lines, comments); `PUBLIC_ID id` lines before
/// an event's phases set its public id.
pub fn parse_nlloc_obs(text: &str, opts: &ObsOptions) -> Result<Observations> {
    let mut obs = Observations {
        event_offsets: vec![0],
        ..Default::default()
    };
    let mut in_event = false;
    let mut public_id: Option<String> = None;
    for (i, line) in text.lines().enumerate() {
        let mut t = line.split_whitespace();
        let first = t.next();
        if first == Some("PUBLIC_ID") {
            public_id = t.next().map(str::to_string);
            continue;
        }
        if matches!(first, Some("QUALITY") | Some("FOCALMECH")) {
            continue;
        }
        let parsed = parse_phase_line(line, opts).map_err(|e| match e {
            NllError::Parse { message, .. } => NllError::Parse {
                line: i + 1,
                message,
            },
            other => other,
        })?;
        match parsed {
            Some(a) => {
                obs.arrivals.push(a);
                in_event = true;
            }
            None if in_event => {
                obs.event_offsets.push(obs.arrivals.len());
                obs.public_ids.push(public_id.take());
                in_event = false;
            }
            None => {}
        }
    }
    if in_event {
        obs.event_offsets.push(obs.arrivals.len());
        obs.public_ids.push(public_id.take());
    }
    Ok(obs)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OBS: &str = "PUBLIC_ID 1\n\
STA1 ? HHZ ? P ? 20200101 0000 03.0500 GAU 5.000e-02 -1.00e+00 -1.00e+00 -1.00e+00 1.0\n\
STA2 ? HHZ ? S ? 20200101 0000 05.3000 GAU 1.000e-01 0 0 0\n\
\n\
# comment\n\
STA3 *x HHZ ? Pg ? 20200102 2359 59.0000 QUAL 1 0 0 0 0.5\n\
STA4 ? HHZ ? Sn ? 20200102 2359 59.0000 GAU -1 0 0 0\n\
QUALITY ignored\n\
STA4 ? HHZ ? Pn ? 20200102 2359 59.0000 GAU -1 0 0 0\n";

    #[test]
    fn parse_events() {
        let o = parse_nlloc_obs(OBS, &ObsOptions::default()).unwrap();
        o.validate().unwrap();
        assert_eq!(o.num_events(), 2);
        assert_eq!(o.public_ids, vec![Some("1".to_string()), None]);
        let e0 = o.event(0);
        assert_eq!(e0.len(), 2);
        assert_eq!(e0[0].day, days_from_civil(2020, 1, 1));
        assert!((e0[0].second - 3.05).abs() < 1e-12);
        assert_eq!(e0[1].coda_duration, -1.0);
        assert_eq!(e0[1].prior_weight, 1.0);
        let e1 = o.event(1);
        assert_eq!(e1.len(), 3);
        assert_eq!(e1[0].error, 0.5);
        assert_eq!(e1[0].error_type, "GAU");
        assert_eq!(e1[0].prior_weight, 0.5);
        assert!((e1[0].second - 86399.0).abs() < 1e-9);
        assert_eq!(e1[1].error, 0.5, "S class 1");
        assert_eq!(e1[2].error, 0.1, "P class 0");
        assert!((e1[2].epoch() - (e1[2].day * 86400) as f64 - 86399.0).abs() < 1e-6);
        let bad = "STA1 ? HHZ ? P ? 20201301 0000 03.0500 GAU 0.05 0 0 0\n";
        assert!(matches!(
            parse_nlloc_obs(bad, &ObsOptions::default()),
            Err(NllError::Parse { line: 1, .. })
        ));
        let empty_q = ObsOptions {
            qual2err: vec![],
            ..Default::default()
        };
        assert!(parse_nlloc_obs("S ? ? ? P ? 20200101 0000 1.0 QUAL 9 0 0 0\n", &empty_q).is_err());
        let q = parse_nlloc_obs(
            "S ? ? ? P ? 20200101 0000 1.0 QUAL 9 0 0 0\n",
            &ObsOptions::default(),
        )
        .unwrap();
        assert_eq!(q.arrivals[0].error, 99999.9);
        let mut s = Observations::single(vec![Arrival::new("A", "P", 0, 1.0, 0.1)]);
        assert_eq!(s.num_events(), 1);
        s.validate().unwrap();
        s.event_offsets = vec![0, 2];
        assert!(s.validate().is_err());
    }

    #[test]
    fn phase_ids() {
        let mut p = PhaseIds::standard();
        assert!(p.is("Pg", "P"));
        assert!(p.is("P", "P"));
        assert!(!p.is("Pg", "S"));
        assert!(!p.is(" ", "P"));
        assert!(p.is("X", "X"));
        assert_eq!(p.eval("Sn"), "S");
        assert_eq!(p.eval("PKP"), "PKP");
        p.add_line("PKP PKPdf PKiKP").unwrap();
        assert_eq!(p.eval("PKiKP"), "PKP");
        assert!(p.add_line("  ").is_err());
    }
}
