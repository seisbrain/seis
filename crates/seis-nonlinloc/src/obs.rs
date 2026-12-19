//! Phase observations: the NLLOC_OBS format (`GetNextObs`, `ReadArrival`),
//! phase identification (`LOCPHASEID`, `IsPhaseID`, `EvalPhaseID`) and
//! quality-to-error conversion (`LOCQUAL2ERR`, `Qual2Err`).

use ndarray::Array1;

use crate::cfmt::e;
use crate::error::{NllError, Result};
use crate::locate::Picks;
use seis_core::text::lines;
use seis_core::time::{CivilTime, days_from_civil};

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
    for (i, line) in lines(text).enumerate() {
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

/// The NLLOC_OBS phase line of `a` (`WriteArrival`, the observation
/// columns of a hyp phase line): station, instrument, component, onset,
/// phase, first motion, date, hour-minute, seconds (4 decimals), error
/// type, error, coda duration, amplitude, period (`%9.2e`) and prior
/// weight, without a newline. The time is rounded to 0.1 ms before it is
/// split, so the seconds never read 60.0000 (the original's `%9.4f` of
/// the seconds can).
pub fn format_arrival(a: &Arrival) -> String {
    let t = written_time(a);
    format!(
        "{:<12} {:<4} {:<4} {:<1} {:<6} {:<1} {:08} {:04} {:>9.4} {:<3} {:>9} {:>9} {:>9} {:>9} {:>9.4}",
        a.station,
        a.instrument,
        a.component,
        a.onset,
        a.phase,
        a.first_motion,
        t.year * 10000 + t.month * 100 + t.day,
        t.hour * 100 + t.minute,
        t.second,
        a.error_type,
        e(a.error, 2),
        e(a.coda_duration, 2),
        e(a.amplitude, 2),
        e(a.period, 2),
        a.prior_weight
    )
}

/// The time of `a` as written: rounded to the 0.1 ms written before the
/// split into date, minute and seconds, so 59.99996 s is the next minute's
/// 0.0000, not 60.0000.
fn written_time(a: &Arrival) -> CivilTime {
    CivilTime::from_day_offset(a.day, (a.second * 1e4).round() / 1e4)
}

/// NLLOC_OBS text of `obs` that [`parse_nlloc_obs`] reads back (to the
/// precision of the format): per event, a `PUBLIC_ID` line if it has one,
/// its phase lines and a blank line. Fails on invalid offsets, an event
/// without arrivals (the format has no empty events), a text field that is
/// empty or not printable ASCII, a station named like a directive
/// (`PUBLIC_ID`, `QUALITY`, `FOCALMECH`), a public id that is empty or
/// holds whitespace, a number that is not finite (or written as `%9.2e`
/// overflows), a negative `GAU` error (which the format reads as "the
/// error of the phase's quality class") or a time outside the years
/// 0-9999. A `QUAL` error is a quality class, read back as the error of
/// that class (`LOCQUAL2ERR`), as NLLoc reads it.
pub fn format_nlloc_obs(obs: &Observations) -> Result<String> {
    obs.validate()?;
    let bad = NllError::InvalidParameter;
    let word = |name: &str, s: &str, i: usize| -> Result<()> {
        // the reader splits on whitespace and reads a field that does not
        // start with printable ASCII as "?"
        if s.is_empty() || !s.chars().all(|c| c.is_ascii_graphic()) {
            return Err(bad(format!(
                "{name} of arrival {i} is empty or not printable ASCII: {s:?}"
            )));
        }
        Ok(())
    };
    let mut out = String::new();
    for k in 0..obs.num_events() {
        let (lo, hi) = (obs.event_offsets[k], obs.event_offsets[k + 1]);
        if lo == hi {
            return Err(bad(format!("event {k} has no arrivals")));
        }
        if let Some(id) = &obs.public_ids[k] {
            if id.is_empty() || id.chars().any(char::is_whitespace) {
                return Err(bad(format!(
                    "public id of event {k} is empty or holds whitespace: {id:?}"
                )));
            }
            out += &format!("PUBLIC_ID {id}\n");
        }
        for (i, a) in obs.arrivals[lo..hi].iter().enumerate() {
            let i = lo + i;
            word("station", &a.station, i)?;
            if matches!(a.station.as_str(), "PUBLIC_ID" | "QUALITY" | "FOCALMECH") {
                return Err(bad(format!(
                    "station of arrival {i} is {:?}, which the format reads as a directive",
                    a.station
                )));
            }
            word("instrument", &a.instrument, i)?;
            word("component", &a.component, i)?;
            word("onset", &a.onset, i)?;
            word("phase", &a.phase, i)?;
            word("first_motion", &a.first_motion, i)?;
            word("error_type", &a.error_type, i)?;
            let numbers = [
                a.second,
                a.error,
                a.coda_duration,
                a.amplitude,
                a.period,
                a.prior_weight,
            ];
            if numbers.iter().any(|v| !v.is_finite()) {
                return Err(bad(format!("arrival {i} has a number that is not finite")));
            }
            let written = [a.error, a.coda_duration, a.amplitude, a.period];
            if written
                .iter()
                .any(|&v| !e(v, 2).trim().parse::<f64>().is_ok_and(f64::is_finite))
            {
                return Err(bad(format!(
                    "arrival {i} has a number too large for the format"
                )));
            }
            if a.error_type == "GAU" && a.error < 0.0 {
                // read back as "the error of the phase's quality class"
                return Err(bad(format!(
                    "arrival {i} has a negative GAU error, which the format reads as a quality class"
                )));
            }
            let year = written_time(a).year;
            if !(0..=9999).contains(&year) {
                return Err(bad(format!(
                    "arrival {i} is in year {year}, outside the format's 0-9999"
                )));
            }
            out += &format_arrival(a);
            out.push('\n');
        }
        out.push('\n');
    }
    Ok(out)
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

    /// The writer's text reads back to the same observations (QUAL and
    /// negative GAU errors are converted on reading, so the second reading
    /// is of GAU errors), and refuses what the format cannot hold.
    #[test]
    fn format_round_trip_and_errors() {
        let o = parse_nlloc_obs(OBS, &ObsOptions::default()).unwrap();
        // a lone CR ends a line too
        let cr = parse_nlloc_obs(&OBS.replace('\n', "\r"), &ObsOptions::default()).unwrap();
        assert_eq!(cr, o);
        let text = format_nlloc_obs(&o).unwrap();
        assert!(text.starts_with("PUBLIC_ID 1\nSTA1 "), "{text}");
        let back = parse_nlloc_obs(&text, &ObsOptions::default()).unwrap();
        assert_eq!(back.public_ids, o.public_ids);
        assert_eq!(back.event_offsets, o.event_offsets);
        for (a, b) in back.arrivals.iter().zip(&o.arrivals) {
            assert_eq!(
                (&a.station, &a.instrument, &a.phase, a.day, &a.error_type),
                (&b.station, &b.instrument, &b.phase, b.day, &b.error_type)
            );
            assert!((a.second - b.second).abs() < 1e-9);
            assert!((a.error - b.error).abs() <= 0.005 * b.error);
            assert_eq!(a.prior_weight, b.prior_weight);
        }
        assert_eq!(format_nlloc_obs(&back).unwrap(), text);
        // a time that rounds to the next minute is written in that minute
        let mut late = o.clone();
        late.arrivals[0].second = 59.99996;
        let text = format_nlloc_obs(&late).unwrap();
        assert!(text.contains(" 0001    0.0000 GAU"), "{text}");
        let fails = |f: &dyn Fn(&mut Observations), what: &str| {
            let mut x = o.clone();
            f(&mut x);
            let err = format_nlloc_obs(&x).unwrap_err().to_string();
            assert!(err.contains(what), "{err}");
        };
        fails(
            &|x| x.arrivals[0].station = "A B".into(),
            "station of arrival 0",
        );
        fails(
            &|x| x.arrivals[1].phase = String::new(),
            "phase of arrival 1",
        );
        fails(
            &|x| x.arrivals[2].error = f64::NAN,
            "arrival 2 has a number",
        );
        fails(&|x| x.arrivals[3].day = i64::MAX, "arrival 3 is in year");
        fails(
            &|x| x.arrivals[0].error = -1.0,
            "arrival 0 has a negative GAU",
        );
        fails(
            &|x| x.arrivals[1].period = f64::MAX,
            "arrival 1 has a number too large",
        );
        fails(
            &|x| x.arrivals[0].station = "PUBLIC_ID".into(),
            "a directive",
        );
        fails(&|x| x.arrivals[0].phase = "é".into(), "not printable ASCII");
        // a time that rounds into the year 10000
        fails(
            &|x| {
                x.arrivals[0].day = days_from_civil(9999, 12, 31);
                x.arrivals[0].second = 86399.99997;
            },
            "year 10000",
        );
        fails(&|x| x.arrivals[3].second = -1e12, "arrival 3 is in year");
        fails(
            &|x| x.public_ids[0] = Some("a b".into()),
            "public id of event 0",
        );
        fails(
            &|x| {
                x.event_offsets.insert(1, 0);
                x.public_ids.push(None);
            },
            "event 0 has no arrivals",
        );
        fails(&|x| x.event_offsets.push(99), "event offsets");
    }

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
