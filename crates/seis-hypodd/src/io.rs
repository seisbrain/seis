//! Readers and writers of the HypoDD input files documented in the user
//! guide (version 2.1b, Waldhauser, 2012): station.dat, phase.dat,
//! event.dat, dt.ct and dt.cc. Files are free format: fields are separated
//! by white space. The writers reproduce the original ph2dt's event.dat,
//! station.sel and dt.ct lines byte for byte.
//!
//! Readers take the file content as a string; [`read_file`] and
//! [`write_file`] move strings to and from disk. Writers check indices and
//! required values (an error names the row) and write unknown optional
//! values (NaN) as 0, or -999 for an unknown origin time correction.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::data::{
    CatalogDt, CatalogDtRef, CatalogObs, Col, CrossDt, CrossDtRef, Events, EventsRef, NO_ROW,
    Phase, Picks, PicksRef, Stations, StationsRef, phase_at,
};
use crate::error::{Error, Result};
use rayon::prelude::*;
use seis_check::{CheckError, require_len};
use seis_core::time::{CivilTime, checked_days_from_civil, epoch_seconds};

/// The value of an unknown origin time correction in dt.cc.
pub const OTC_UNKNOWN: f64 = -999.0;

/// Read a whole file into a string.
pub fn read_file(path: impl AsRef<std::path::Path>) -> Result<String> {
    let p = path.as_ref();
    std::fs::read_to_string(p).map_err(|source| Error::Io {
        path: p.display().to_string(),
        source,
    })
}

/// Write a string to a file.
pub fn write_file(path: impl AsRef<std::path::Path>, content: &str) -> Result<()> {
    let p = path.as_ref();
    std::fs::write(p, content).map_err(|source| Error::Io {
        path: p.display().to_string(),
        source,
    })
}

/// Non-blank lines of a text as (1-based line number, fields).
pub(crate) fn records(text: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    seis_core::text::lines(text)
        .enumerate()
        .filter_map(|(k, line)| {
            let f: Vec<&str> = line.split_whitespace().collect();
            (!f.is_empty()).then_some((k + 1, f))
        })
}

pub(crate) fn num<T: std::str::FromStr>(
    file: &str,
    line: usize,
    field: &str,
    what: &str,
) -> Result<T> {
    field
        .parse::<T>()
        .map_err(|_| Error::parse(file, line, format!("cannot read {what} from {field:?}")))
}

pub(crate) fn float(file: &str, line: usize, field: &str, what: &str) -> Result<f64> {
    let v: f64 = num(file, line, field, what)?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::parse(file, line, format!("{what} is not finite")))
    }
}

fn phase_field(file: &str, line: usize, field: &str) -> Result<Phase> {
    Phase::from_label(field)
        .ok_or_else(|| Error::parse(file, line, format!("unknown phase {field:?}")))
}

/// A coordinate in decimal degrees or as degrees:minutes (`-122:15` is
/// -122.25).
fn coordinate(file: &str, line: usize, field: &str, what: &str) -> Result<f64> {
    let Some((deg, min)) = field.split_once(':') else {
        return float(file, line, field, what);
    };
    let d = float(file, line, deg, what)?;
    let m = float(file, line, min, what)?;
    if !(0.0..60.0).contains(&m) {
        return Err(Error::parse(
            file,
            line,
            format!("{what}: minutes out of range"),
        ));
    }
    let sign = if deg.trim_start().starts_with('-') {
        -1.0
    } else {
        1.0
    };
    Ok(d + sign * m / 60.0)
}

/// Epoch time of a civil date, checking that the date exists (hypoDD
/// rolls 1985-02-31 over to 1985-03-03; PORTING.md).
pub(crate) fn epoch(
    file: &str,
    line: usize,
    ymd: (i64, u32, u32),
    hms: (u32, u32, f64),
) -> Result<f64> {
    let (year, month, day) = ymd;
    checked_days_from_civil(year, month.into(), day.into()).map_err(|e| {
        let date = format!("{year}-{month:02}-{day:02}");
        Error::parse(file, line, format!("invalid date {date}: {e}"))
    })?;
    Ok(epoch_seconds(
        year,
        month.into(),
        day.into(),
        hms.0.into(),
        hms.1.into(),
        hms.2,
    ))
}

/// A required value of a table to write.
pub(crate) fn required(
    table: &'static str,
    column: &'static str,
    row: usize,
    v: f64,
) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        let e = CheckError::value(format!("{table}.{column}"), "must be finite");
        Err(e.at(row).got(v).into())
    }
}

/// An optional value to write (unknown values as 0).
pub(crate) fn optional(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Row of each station code; with duplicate codes the first row wins.
fn code_index(codes: &[String]) -> HashMap<&str, usize> {
    let mut map = HashMap::with_capacity(codes.len());
    for (i, c) in codes.iter().enumerate() {
        map.entry(c.as_str()).or_insert(i);
    }
    map
}

/// Row of each event id; with duplicate ids the first row wins.
fn id_index(ids: &Col<'_, i64>) -> HashMap<i64, usize> {
    let mut map = HashMap::with_capacity(ids.len());
    for (i, &id) in ids.iter().enumerate() {
        map.entry(id).or_insert(i);
    }
    map
}

/// Read station.dat: `STA LAT LON [ELV [MODID]]` per line (elevation in m,
/// 0 when missing; coordinates in decimal degrees or degrees:minutes).
/// Blank lines and lines starting with `*` or `#` are skipped.
pub fn parse_stations(text: &str) -> Result<Stations> {
    const F: &str = "station file";
    let mut s = Stations::default();
    for (ln, f) in records(text) {
        if f[0].starts_with('*') || f[0].starts_with('#') {
            continue;
        }
        if f.len() < 3 {
            return Err(Error::parse(F, ln, "expected STA LAT LON [ELV]"));
        }
        let lat = coordinate(F, ln, f[1], "latitude")?;
        let lon = coordinate(F, ln, f[2], "longitude")?;
        let elev = match f.get(3) {
            Some(e) => float(F, ln, e, "elevation")?,
            None => 0.0,
        };
        s.push(f[0], lat, lon, elev);
    }
    Ok(s)
}

/// Write station.dat from the station `codes` and coordinates (unknown
/// elevations as 0).
pub fn format_stations(codes: &[String], stations: StationsRef<'_>) -> Result<String> {
    const T: &str = "stations";
    stations.validate()?;
    require_len("stations.code", codes.len(), stations.len())?;
    let mut out = String::new();
    for (i, code) in codes.iter().enumerate() {
        if code.is_empty() || code.chars().any(char::is_whitespace) {
            let e = CheckError::value("stations.code", "must not be empty or hold spaces");
            return Err(e.at(i).got(format!("{code:?}")).into());
        }
        let _ = writeln!(
            out,
            "{:<7} {:12.6} {:12.6} {:9.1}",
            code,
            required(T, "latitude", i, stations.lat[i])?,
            required(T, "longitude", i, stations.lon[i])?,
            optional(stations.elev[i])
        );
    }
    Ok(out)
}

/// Content of a phase.dat file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseFile {
    /// Event headers.
    pub events: Events,
    /// Picks (rows of `events` and of the station codes).
    pub picks: Picks,
    /// Picks at stations missing from the station codes (skipped).
    pub unknown_station_picks: usize,
    /// Those stations' codes, each once, in order of first appearance.
    pub unknown_stations: Vec<String>,
}

/// Read phase.dat: event lines `# YR MO DY HR MN SC LAT LON DEP MAG EH EZ
/// RMS ID` each followed by pick lines `STA TT WGHT PHA`. Picks at
/// stations missing from `codes` are skipped, counted and their stations
/// named.
pub fn parse_phase(text: &str, codes: &[String]) -> Result<PhaseFile> {
    const F: &str = "phase file";
    let index = code_index(codes);
    let mut unknown = std::collections::HashSet::new();
    let mut out = PhaseFile::default();
    for (ln, f) in records(text) {
        if f[0] == "#" {
            if f.len() < 15 {
                return Err(Error::parse(F, ln, "event line needs 14 fields after '#'"));
            }
            let time = epoch(
                F,
                ln,
                (
                    num(F, ln, f[1], "year")?,
                    num(F, ln, f[2], "month")?,
                    num(F, ln, f[3], "day")?,
                ),
                (
                    num(F, ln, f[4], "hour")?,
                    num(F, ln, f[5], "minute")?,
                    float(F, ln, f[6], "second")?,
                ),
            )?;
            let mut vals = [0.0; 7];
            for (v, field) in vals.iter_mut().zip(&f[7..14]) {
                *v = float(F, ln, field, "event value")?;
            }
            out.events.push(num(F, ln, f[14], "event id")?, time, vals);
        } else {
            if out.events.is_empty() {
                return Err(Error::parse(F, ln, "pick before the first event line"));
            }
            if f.len() < 4 {
                return Err(Error::parse(F, ln, "expected STA TT WGHT PHA"));
            }
            let tt = float(F, ln, f[1], "travel time")?;
            let w = float(F, ln, f[2], "weight")?;
            let phase = phase_field(F, ln, f[3])?;
            match index.get(f[0]) {
                Some(&s) => out.picks.push(out.events.len() - 1, s, tt, w, phase),
                None => {
                    out.unknown_station_picks += 1;
                    if unknown.insert(f[0]) {
                        out.unknown_stations.push(f[0].to_string());
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Header fields of an event in phase.dat and event.dat.
struct EventLine {
    civil: CivilTime,
    values: [f64; 7],
    id: i64,
}

fn event_line(events: &EventsRef<'_>, i: usize, decimals: u32) -> Result<EventLine> {
    const T: &str = "events";
    let time = required(T, "time", i, events.time[i])?;
    Ok(EventLine {
        civil: CivilTime::from_epoch_round_seconds(time, decimals),
        values: [
            required(T, "latitude", i, events.lat[i])?,
            required(T, "longitude", i, events.lon[i])?,
            required(T, "depth", i, events.depth[i])?,
            optional(events.mag_at(i)),
            optional(events.eh_at(i)),
            optional(events.ez_at(i)),
            optional(events.rms_at(i)),
        ],
        id: events.id[i],
    })
}

/// A pick weight as phase.dat text: `{:8.4}`, unless that would print a
/// weight that is not 0 as 0, losing ph2dt's flag of a negative weight
/// (a pick to use always) or the weight itself; those are written in full
/// (ph2dt reads the file in free format).
fn pick_weight_text(w: f64) -> String {
    if w == 0.0 || w.abs() >= 5e-5 {
        format!("{w:8.4}")
    } else {
        format!("{w:>8}")
    }
}

/// Write phase.dat; `codes` are the station codes the picks refer to.
/// Weights keep their sign (see [`pick_weight_text`]).
pub fn format_phase(
    events: EventsRef<'_>,
    picks: PicksRef<'_>,
    codes: &[String],
) -> Result<String> {
    events.validate()?;
    picks.validate(events.len(), codes.len())?;
    let mut by_event: Vec<Vec<usize>> = vec![Vec::new(); events.len()];
    for k in 0..picks.len() {
        by_event[picks.event[k] as usize].push(k);
    }
    let mut out = String::new();
    for (i, rows) in by_event.iter().enumerate() {
        let e = event_line(&events, i, 3)?;
        let CivilTime {
            year: y,
            month: mo,
            day: d,
            hour: h,
            minute: mi,
            second: s,
        } = e.civil;
        let [lat, lon, dep, mag, eh, ez, rms] = e.values;
        let _ = writeln!(
            out,
            "# {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:6.3} {lat:10.6} {lon:11.6} {dep:9.3} {mag:5.2} {eh:6.2} {ez:6.2} {rms:6.2} {:10}",
            e.id
        );
        for &k in rows {
            let _ = writeln!(
                out,
                "{:<7} {:10.4} {}   {}",
                codes[picks.station[k] as usize],
                required("picks", "time", k, picks.time[k])?,
                pick_weight_text(required("picks", "weight", k, picks.weight[k])?),
                phase_at(&picks.phase, k).label()
            );
        }
    }
    Ok(out)
}

/// Read event.dat: `DATE TIME LAT LON DEP MAG EH EZ RMS ID` per line, with
/// DATE = YYYYMMDD and TIME = HHMMSSss (hundredths of seconds). Lines
/// starting with `*` are skipped.
pub fn parse_events(text: &str) -> Result<Events> {
    const F: &str = "event file";
    let mut ev = Events::default();
    for (ln, f) in records(text) {
        if f[0].starts_with('*') {
            continue;
        }
        if f.len() < 10 {
            return Err(Error::parse(
                F,
                ln,
                "expected DATE TIME LAT LON DEP MAG EH EZ RMS ID",
            ));
        }
        let date: i64 = num(F, ln, f[0], "date")?;
        let time = float(F, ln, f[1], "time")?;
        if time < 0.0 {
            return Err(Error::parse(F, ln, "negative time"));
        }
        let hour = (time / 1e6).floor();
        let minute = ((time - hour * 1e6) / 1e4).floor();
        let sec = (time - hour * 1e6 - minute * 1e4) / 100.0;
        let t = epoch(
            F,
            ln,
            (date / 10000, (date / 100 % 100) as u32, (date % 100) as u32),
            (hour as u32, minute as u32, sec),
        )?;
        let mut vals = [0.0; 7];
        for (v, field) in vals.iter_mut().zip(&f[2..9]) {
            *v = float(F, ln, field, "event value")?;
        }
        ev.push(num(F, ln, f[9], "event id")?, t, vals);
    }
    Ok(ev)
}

/// Write event.dat in the fixed layout of ph2dt (seconds rounded to
/// hundredths, carried into the minutes and beyond).
pub fn format_events(events: EventsRef<'_>) -> Result<String> {
    events.validate()?;
    let mut out = String::new();
    for i in 0..events.len() {
        let e = event_line(&events, i, 2)?;
        let CivilTime {
            year: y,
            month: mo,
            day: d,
            hour: h,
            minute: mi,
            second: s,
        } = e.civil;
        let hs = (s * 100.0).round() as u32;
        let [lat, lon, dep, mag, eh, ez, rms] = e.values;
        let _ = writeln!(
            out,
            "{y:04}{mo:02}{d:02}  {h:2}{mi:02}{hs:04} {lat:9.4} {lon:10.4} {dep:10.3} {mag:6.2} {eh:7.2} {ez:7.2} {rms:6.2} {:10}",
            e.id
        );
    }
    Ok(out)
}

/// Observations skipped while reading a differential time file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DtSkips {
    /// Observations of pairs with an event missing from the event ids.
    pub unknown_event: usize,
    /// Observations at stations missing from the station codes.
    pub unknown_station: usize,
}

/// Shared reader of dt.ct and dt.cc: calls `obs` with the line number,
/// the pair rows, the pair header fields after the ids, the station row
/// and the observation fields.
fn parse_dt<F>(
    file: &str,
    text: &str,
    ids: Col<'_, i64>,
    codes: &[String],
    obs_fields: usize,
    mut obs: F,
) -> Result<DtSkips>
where
    F: FnMut(usize, (usize, usize), &[&str], usize, &[&str]) -> Result<()>,
{
    let ev_index = id_index(&ids);
    let st_index = code_index(codes);
    let mut skips = DtSkips::default();
    // Current pair: the event rows (None if unknown) and the header fields.
    type Pair<'t> = (Option<(usize, usize)>, Vec<&'t str>);
    let mut pair: Option<Pair<'_>> = None;
    for (ln, f) in records(text) {
        if f[0] == "#" {
            if f.len() < 3 {
                return Err(Error::parse(file, ln, "pair line needs '# ID1 ID2'"));
            }
            let id1: i64 = num(file, ln, f[1], "event id")?;
            let id2: i64 = num(file, ln, f[2], "event id")?;
            let rows = match (ev_index.get(&id1), ev_index.get(&id2)) {
                (Some(&a), Some(&b)) => Some((a, b)),
                _ => None,
            };
            pair = Some((rows, f[3..].to_vec()));
            continue;
        }
        let Some((rows, header)) = &pair else {
            return Err(Error::parse(
                file,
                ln,
                "observation before the first pair line",
            ));
        };
        if f.len() < obs_fields {
            return Err(Error::parse(
                file,
                ln,
                format!("expected {obs_fields} fields"),
            ));
        }
        let Some(rows) = rows else {
            skips.unknown_event += 1;
            continue;
        };
        let Some(&station) = st_index.get(f[0]) else {
            skips.unknown_station += 1;
            continue;
        };
        obs(ln, *rows, header, station, &f)?;
    }
    Ok(skips)
}

/// Read dt.ct: pair lines `# ID1 ID2` followed by `STA TT1 TT2 WGHT PHA`.
/// Observations of unknown events or stations are skipped and counted.
/// The pick rows of the result are [`NO_ROW`].
pub fn parse_dt_ct(
    text: &str,
    ids: Col<'_, i64>,
    codes: &[String],
) -> Result<(CatalogDt, DtSkips)> {
    const F: &str = "dt.ct";
    let mut dt = CatalogDt::default();
    let skips = parse_dt(F, text, ids, codes, 5, |ln, (a, b), _, s, f| {
        dt.push(CatalogObs {
            ev1: a,
            ev2: b,
            station: s,
            tt1: float(F, ln, f[1], "TT1")?,
            tt2: float(F, ln, f[2], "TT2")?,
            weight: float(F, ln, f[3], "weight")?,
            phase: phase_field(F, ln, f[4])?,
            picks: (NO_ROW, NO_ROW),
        });
        Ok(())
    })?;
    Ok((dt, skips))
}

/// Read dt.cc: pair lines `# ID1 ID2 [OTC]` followed by `STA DT WGHT PHA`.
/// A missing OTC is read as 0 and -999 (unknown) as NaN.
pub fn parse_dt_cc(text: &str, ids: Col<'_, i64>, codes: &[String]) -> Result<(CrossDt, DtSkips)> {
    const F: &str = "dt.cc";
    let mut dt = CrossDt::default();
    let skips = parse_dt(F, text, ids, codes, 4, |ln, (a, b), h, s, f| {
        let otc = match h.first() {
            Some(v) => float(F, ln, v, "OTC")?,
            None => 0.0,
        };
        let otc = if otc == OTC_UNKNOWN { f64::NAN } else { otc };
        let d = float(F, ln, f[1], "DT")?;
        let w = float(F, ln, f[2], "weight")?;
        dt.push((a, b, s), d, w, phase_field(F, ln, f[3])?, otc);
        Ok(())
    })?;
    Ok((dt, skips))
}

/// Consecutive runs of observations of the same pair.
fn pair_runs(ev1: &Col<'_, i64>, ev2: &Col<'_, i64>) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = 0;
    for k in 1..=ev1.len() {
        if k == ev1.len() || ev1[k] != ev1[start] || ev2[k] != ev2[start] {
            runs.push((start, k));
            start = k;
        }
    }
    runs
}

/// Append finite `v` exactly as `format!("{v:width$.decimals$}")` would
/// write it, faster: the value is rounded with one multiplication, and the
/// rare values within 1e-6 of a rounding tie, or too large for the
/// multiplication to be exact enough, go to the standard formatter.
fn push_fixed(out: &mut String, v: f64, width: usize, decimals: u32) {
    let scale = 10u64.pow(decimals);
    let t = v.abs() * scale as f64;
    // Below 1e9 the product is within 1.2e-7 of the exact one.
    if !t.is_finite() || t >= 1e9 || (t - t.floor() - 0.5).abs() < 1e-6 {
        let _ = write!(out, "{v:width$.prec$}", prec = decimals as usize);
        return;
    }
    let k = t.round() as u64;
    let mut buf = [0u8; 24];
    let mut at = buf.len();
    let mut rest = k;
    for _ in 0..decimals {
        at -= 1;
        buf[at] = b'0' + (rest % 10) as u8;
        rest /= 10;
    }
    at -= 1;
    buf[at] = b'.';
    loop {
        at -= 1;
        buf[at] = b'0' + (rest % 10) as u8;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    if v.is_sign_negative() {
        at -= 1;
        buf[at] = b'-';
    }
    let text = &buf[at..];
    for _ in text.len()..width {
        out.push(' ');
    }
    // Only ASCII digits, '.' and '-' were written.
    out.push_str(std::str::from_utf8(text).expect("ASCII"));
}

/// Observations per parallel task of the writers.
const WRITE_CHUNK: usize = 4096;

/// Format the pair runs of `ev1`/`ev2` in parallel groups of about
/// [`WRITE_CHUNK`] rows with `write` (one run at a time), concatenated in
/// order; the first error by row is returned.
fn write_runs<F>(ev1: &Col<'_, i64>, ev2: &Col<'_, i64>, write: F) -> Result<String>
where
    F: Fn(&mut String, usize, usize) -> Result<()> + Sync,
{
    let runs = pair_runs(ev1, ev2);
    let mut groups = Vec::new();
    let mut start = 0;
    for (g, run) in runs.iter().enumerate() {
        if run.1 - runs[start].0 >= WRITE_CHUNK || g + 1 == runs.len() {
            groups.push(&runs[start..=g]);
            start = g + 1;
        }
    }
    let parts: Vec<Result<String>> = groups
        .par_iter()
        .map(|group| {
            let mut out = String::with_capacity(48 * (group[group.len() - 1].1 - group[0].0));
            for &(a, b) in *group {
                write(&mut out, a, b)?;
            }
            Ok(out)
        })
        .collect();
    // Sized once; each part is freed as it is copied.
    let len = parts
        .iter()
        .map(|p| p.as_ref().map_or(0, String::len))
        .sum();
    let mut out = String::with_capacity(len);
    for p in parts {
        out.push_str(&p?);
    }
    Ok(out)
}

/// Write dt.ct (`ids` are the event identifiers, `codes` the station codes).
pub fn format_dt_ct(dt: CatalogDtRef<'_>, ids: Col<'_, i64>, codes: &[String]) -> Result<String> {
    const T: &str = "catalog_dt";
    dt.validate(ids.len(), codes.len())?;
    write_runs(&dt.ev1, &dt.ev2, |out, a, b| {
        let _ = writeln!(
            out,
            "# {:9} {:9}",
            ids[dt.ev1[a] as usize], ids[dt.ev2[a] as usize]
        );
        for k in a..b {
            // As `{:<7} `: padded to 7 characters.
            let code = &codes[dt.station[k] as usize];
            out.push_str(code);
            for _ in code.chars().count()..7 {
                out.push(' ');
            }
            out.push(' ');
            push_fixed(out, required(T, "travel_time_1", k, dt.tt1[k])?, 7, 3);
            out.push(' ');
            push_fixed(out, required(T, "travel_time_2", k, dt.tt2[k])?, 7, 3);
            out.push(' ');
            push_fixed(out, required(T, "weight", k, dt.weight[k])?, 6, 4);
            out.push(' ');
            out.push_str(phase_at(&dt.phase, k).label());
            out.push('\n');
        }
        Ok(())
    })
}

/// Write dt.cc. Consecutive observations of a pair with the same OTC
/// share a pair line, so an OTC that changes within a pair starts a new
/// one; unknown (NaN) is written as -999.
pub fn format_dt_cc(dt: CrossDtRef<'_>, ids: Col<'_, i64>, codes: &[String]) -> Result<String> {
    const T: &str = "cross_dt";
    dt.validate(ids.len(), codes.len())?;
    let mut out = String::new();
    let runs = pair_runs(&dt.ev1, &dt.ev2).into_iter().flat_map(|(a, b)| {
        let mut parts = Vec::new();
        let mut start = a;
        for k in a + 1..=b {
            if k == b || dt.otc_at(k).to_bits() != dt.otc_at(start).to_bits() {
                parts.push((start, k));
                start = k;
            }
        }
        parts
    });
    for (a, b) in runs {
        let (id1, id2) = (ids[dt.ev1[a] as usize], ids[dt.ev2[a] as usize]);
        let otc = dt.otc_at(a);
        if otc.is_nan() {
            let _ = writeln!(out, "# {id1:9} {id2:9} -999");
        } else {
            let otc = required(T, "origin_time_correction", a, otc)?;
            let _ = writeln!(out, "# {id1:9} {id2:9} {otc:12.6}");
        }
        for k in a..b {
            let _ = writeln!(
                out,
                "{:<7} {:12.6} {:7.4} {}",
                codes[dt.station[k] as usize],
                required(T, "dt", k, dt.dt[k])?,
                required(T, "weight", k, dt.weight[k])?,
                phase_at(&dt.phase, k).label()
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    const STA: &str = "* comment\nAAA 37.0 -122.0 120\nBBB 37:30 -122:15\n\nCCC 37.2 -122.2 -5 3\n";
    const PHA: &str =
        "# 1985  1 24  2 19 58.71  37.8832 -122.2415    9.80 1.40  0.15  0.51  0.02      38542
AAA       2.850  -1.000   P
ZZZ       2.850  1.000   P
BBB       3.430   0.5   S
# 1991 11 26 14 27 45.55  37.8738 -122.2432    9.95 1.40  0.22  0.53  0.09     238298
AAA       2.920   0.500   P
";

    fn codes() -> Vec<String> {
        parse_stations(STA).unwrap().code
    }

    #[test]
    fn stations_round_trip() {
        let s = parse_stations(STA).unwrap();
        assert_eq!(s.code, vec!["AAA", "BBB", "CCC"]);
        assert_eq!(s.elev, vec![120.0, 0.0, -5.0]);
        assert_eq!((s.lat[1], s.lon[1]), (37.5, -122.25));
        let again = parse_stations(&format_stations(&s.code, s.view()).unwrap()).unwrap();
        assert_eq!(again, s);
        assert!(parse_stations("AAA 1.0\n").is_err());
        assert!(parse_stations("AAA x 1.0\n").is_err());
        assert!(parse_stations("AAA 1.0 2.0 nan\n").is_err());
        assert!(parse_stations("AAA 1:x 2.0\n").is_err());
        assert!(parse_stations("AAA 1:60 2.0\n").is_err());
        assert_eq!(parse_stations("AAA -0:30 2\n").unwrap().lat, vec![-0.5]);
        let mut bad = s.clone();
        bad.lat[0] = f64::NAN;
        assert!(format_stations(&bad.code, bad.view()).is_err());
        let mut bad = s.clone();
        bad.code[1] = "A B".into();
        assert!(format_stations(&bad.code, bad.view()).is_err());
        let mut bad = s.clone();
        bad.code.pop();
        assert!(format_stations(&bad.code, bad.view()).is_err());
        let mut nan_elev = s;
        nan_elev.elev[0] = f64::NAN;
        assert!(
            format_stations(&nan_elev.code, nan_elev.view())
                .unwrap()
                .starts_with("AAA        37.000000  -122.000000       0.0")
        );
    }

    #[test]
    fn phase_round_trip() {
        let c = codes();
        let p = parse_phase(PHA, &c).unwrap();
        assert_eq!(p.events.id, vec![38542, 238298]);
        assert_eq!(p.unknown_station_picks, 1);
        assert_eq!(p.unknown_stations, vec!["ZZZ".to_string()]);
        assert_eq!(p.picks.len(), 3);
        assert_eq!(p.picks.phase, vec![0, 1, 0]);
        assert_eq!(p.picks.event, vec![0, 0, 1]);
        let t = CivilTime::from_epoch(p.events.time[0]);
        assert_eq!(
            (t.year, t.month, t.day, t.hour, t.minute),
            (1985, 1, 24, 2, 19)
        );
        assert_abs_diff_eq!(t.second, 58.71, epsilon = 1e-6);
        let text = format_phase(p.events.view(), p.picks.view(), &c).unwrap();
        let q = parse_phase(&text, &c).unwrap();
        assert_eq!(q.picks, p.picks);
        assert_eq!(q.events.id, p.events.id);
        assert_abs_diff_eq!(q.events.time[1], p.events.time[1], epsilon = 1e-3);
        assert!(parse_phase("AAA 1 1 P\n", &c).is_err());
        assert!(parse_phase("# 1985 1 24\n", &c).is_err());
        let line = |date: &str| format!("# {date} 2 19 58.71 37.8 -122.2 9.8 1.4 0.1 0.5 0.0 1\n");
        assert!(parse_phase(&line("1985 13 24"), &c).is_err());
        assert!(parse_phase(&line("99999999 1 24"), &c).is_err());
        // Dates that do not exist are errors, not rolled over.
        let err = parse_phase(&line("1985 2 31"), &c).unwrap_err().to_string();
        assert!(
            err.contains("invalid date 1985-02-31: day 31 is outside 1..=28 for 1985-02"),
            "{err}"
        );
        assert!(parse_phase(&line("1900 2 29"), &c).is_err());
        assert!(parse_phase(&line("1985 4 31"), &c).is_err());
        assert!(parse_phase(&line("1985 1 0"), &c).is_err());
        assert!(parse_phase(&line("2000 2 29"), &c).is_ok());
        let bad_phase = PHA.replace("   S\n", "   X\n");
        assert!(parse_phase(&bad_phase, &c).is_err());
        assert!(parse_phase(&PHA.replace("2.920   0.500   P", "2.920"), &c).is_err());
        // Writers reject bad rows and write unknown optional values as 0.
        let mut ev = p.events.clone();
        ev.mag[0] = f64::NAN;
        let text = format_phase(ev.view(), p.picks.view(), &c).unwrap();
        assert!(text.lines().next().unwrap().contains(" 0.00 "));
        ev.depth[1] = f64::INFINITY;
        assert!(format_phase(ev.view(), p.picks.view(), &c).is_err());
        let mut pk = p.picks.clone();
        pk.time[2] = f64::NAN;
        assert!(format_phase(p.events.view(), pk.view(), &c).is_err());
        pk.station[2] = 7;
        assert!(format_phase(p.events.view(), pk.view(), &c).is_err());
    }

    #[test]
    fn phase_weights_keep_their_sign() {
        // ph2dt's flag (a negative weight) and a small weight survive the
        // round trip; four decimals would print -0.00001 as -0.0000, which
        // reads back as an unflagged 0.
        let c = codes();
        let mut p = parse_phase(PHA, &c).unwrap();
        p.picks.weight = vec![-0.00001, 0.00002, -0.25];
        let text = format_phase(p.events.view(), p.picks.view(), &c).unwrap();
        let q = parse_phase(&text, &c).unwrap();
        assert_eq!(q.picks.weight, p.picks.weight, "{text}");
        assert!(
            text.contains(" -0.00001   P") && text.contains("-0.2500"),
            "{text}"
        );
        assert_eq!(pick_weight_text(0.0), "  0.0000");
        assert_eq!(pick_weight_text(-0.0), " -0.0000");
    }

    #[test]
    fn times_round_into_the_next_year() {
        // 59.9996 s on New Year's Eve rounds to the next year in both
        // formats, never to second 60 or hour 24.
        let mut e = Events::default();
        let t = epoch_seconds(1999, 12, 31, 23, 59, 59.9996);
        e.push(1, t, [37.0, -122.0, 5.0, 1.0, 0.1, 0.2, 0.01]);
        let ev = format_events(e.view()).unwrap();
        assert!(ev.starts_with("20000101   0000000"), "{ev}");
        let ph = format_phase(e.view(), Picks::default().view(), &[]).unwrap();
        assert!(ph.starts_with("# 2000  1  1  0  0  0.000"), "{ph}");
        let back = parse_events(&ev).unwrap();
        assert_abs_diff_eq!(back.time[0], t, epsilon = 1e-3);
    }

    #[test]
    fn events_round_trip() {
        let text = "19850124   2195871   37.8832  -122.2415      9.800  1.4    0.15    0.51   0.02      38542\n* x\n\n19911126  14274555   37.8738  -122.2432      9.950  1.4    0.22    0.53   0.09     238298\n";
        let e = parse_events(text).unwrap();
        assert_eq!(e.id, vec![38542, 238298]);
        let t = CivilTime::from_epoch(e.time[0]);
        assert_eq!((t.hour, t.minute), (2, 19));
        assert_abs_diff_eq!(t.second, 58.71, epsilon = 1e-6);
        let again = parse_events(&format_events(e.view()).unwrap()).unwrap();
        assert_eq!(again.id, e.id);
        for i in 0..2 {
            assert_abs_diff_eq!(again.time[i], e.time[i], epsilon = 1e-6);
            assert_abs_diff_eq!(again.lat[i], e.lat[i], epsilon = 1e-9);
        }
        // 59.999 s rounds up into the next hour.
        let mut r = e.clone();
        r.time[0] = epoch_seconds(2000, 1, 1, 0, 59, 59.999);
        let line = format_events(r.view()).unwrap();
        assert!(line.starts_with("20000101   1000000"), "{line}");
        r.lat[1] = f64::NAN;
        assert!(format_events(r.view()).is_err());
        assert!(parse_events("19850124 2195871 37.8\n").is_err());
        assert!(parse_events("19851324 2195871 37.8 -122 9.8 1.4 0.1 0.5 0.0 1\n").is_err());
        let err = parse_events("19850231 2195871 37.8 -122 9.8 1.4 0.1 0.5 0.0 1\n")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid date 1985-02-31: day 31 is outside 1..=28"),
            "{err}"
        );
        assert!(parse_events("20000229 2195871 37.8 -122 9.8 1.4 0.1 0.5 0.0 1\n").is_ok());
        assert!(parse_events("19850124 -1 37.8 -122 9.8 1.4 0.1 0.5 0.0 1\n").is_err());
        assert!(parse_events("9999999990101 0 37.8 -122 9.8 1.4 0.1 0.5 0.0 1\n").is_err());
    }

    fn two_events() -> Events {
        parse_events("19850124 2195871 37.88 -122.24 9.8 1.4 0.1 0.5 0.0 1\n19850124 2195871 37.88 -122.24 9.8 1.4 0.1 0.5 0.0 2\n").unwrap()
    }

    #[test]
    fn dt_round_trip() {
        let c = codes();
        let e = two_events();
        let ids = Col::from(&e.id[..]);
        let ct = "#     1     2\nAAA 3.43 3.40 1.0 P\nZZZ 3.43 3.40 1.0 P\nBBB 5.0 5.1 0.5 S\n#   1   9\nAAA 1 1 1 P\n";
        let (dt, skips) = parse_dt_ct(ct, ids, &c).unwrap();
        assert_eq!(dt.len(), 2);
        assert_eq!(dt.pick1, vec![NO_ROW; 2]);
        assert_eq!(
            skips,
            DtSkips {
                unknown_event: 1,
                unknown_station: 1
            }
        );
        let text = format_dt_ct(dt.view(), ids, &c).unwrap();
        let (again, _) = parse_dt_ct(&text, ids, &c).unwrap();
        assert_eq!(again, dt);
        let cc = "# 1 2 -0.015\nAAA 0.0001 0.96 P\nBBB -0.02 0.9 S\n# 2 1\nCCC 0.01 0.5 P\n# 1 2 -999\nAAA 0.0 0.5 P\n";
        let (dt, _) = parse_dt_cc(cc, ids, &c).unwrap();
        assert_eq!(dt.len(), 4);
        assert_eq!(&dt.otc[..3], &[-0.015, -0.015, 0.0]);
        assert!(dt.otc[3].is_nan());
        let text = format_dt_cc(dt.view(), ids, &c).unwrap();
        assert!(text.contains("-999\n"));
        let (again, _) = parse_dt_cc(&text, ids, &c).unwrap();
        assert_eq!(again.ev1, dt.ev1);
        assert_eq!(&again.otc[..3], &dt.otc[..3]);
        assert!(again.otc[3].is_nan());
        // An OTC that changes within a pair starts a new pair line.
        let mut split = dt.clone();
        split.otc[1] = 0.5;
        let text = format_dt_cc(split.view(), ids, &c).unwrap();
        assert_eq!(text.matches('#').count(), 4);
        let (again, _) = parse_dt_cc(&text, ids, &c).unwrap();
        assert_eq!(&again.otc[..3], &[-0.015, 0.5, 0.0]);
        assert!(parse_dt_ct("AAA 1 1 1 P\n", ids, &c).is_err());
        assert!(parse_dt_ct("# 1\n", ids, &c).is_err());
        assert!(parse_dt_ct("# 1 2\nAAA 1 1 P\n", ids, &c).is_err());
        assert!(parse_dt_ct("# 1 2\nAAA 1 1 1 Q\n", ids, &c).is_err());
        assert!(parse_dt_cc("# 1 2 0\nAAA 1 1 Q\n", ids, &c).is_err());
        assert!(parse_dt_cc("# 1 2 x\nAAA 1 1 P\n", ids, &c).is_err());
    }

    /// The parallel dt.ct writer gives the bytes of a plain sequential
    /// formatter, over many write groups and with station codes of 1 to
    /// 10 characters, some not ASCII.
    #[test]
    fn dt_ct_writer_matches_plain_formatting() {
        let mut rng = seis_core::rng::Rng::new(5);
        let codes: Vec<String> = (1..=10)
            .map(|n| "S".repeat(n))
            .chain(["\u{e9}t\u{e9}".to_string(), "ABCDEFG\u{e9}".to_string()])
            .collect();
        let ids: Vec<i64> = (0..300).map(|k| 1_000_000_000 - 7919 * k).collect();
        let n = 3 * WRITE_CHUNK + 17;
        let mut dt = CatalogDt {
            ev1: Vec::new(),
            ev2: Vec::new(),
            station: Vec::new(),
            tt1: Vec::new(),
            tt2: Vec::new(),
            weight: Vec::new(),
            phase: Vec::new(),
            pick1: vec![NO_ROW; n],
            pick2: vec![NO_ROW; n],
        };
        let (mut a, mut b) = (0, 1);
        for _ in 0..n {
            if rng.uniform() < 0.05 {
                a = rng.below(ids.len()) as i64;
                b = (a + 1 + rng.below(ids.len() - 1) as i64) % ids.len() as i64;
            }
            dt.ev1.push(a);
            dt.ev2.push(b);
            dt.station.push(rng.below(codes.len()) as i64);
            dt.tt1.push(rng.uniform() * 40.0 - 1.0);
            dt.tt2.push((rng.below(40_000) as f64 + 0.5) / 1000.0);
            dt.weight.push(rng.uniform());
            dt.phase.push(rng.below(2) as i64);
        }
        let mut plain = String::new();
        for (a, b) in pair_runs(&Col::from(&dt.ev1[..]), &Col::from(&dt.ev2[..])) {
            let _ = writeln!(
                plain,
                "# {:9} {:9}",
                ids[dt.ev1[a] as usize], ids[dt.ev2[a] as usize]
            );
            for k in a..b {
                let _ = writeln!(
                    plain,
                    "{:<7} {:7.3} {:7.3} {:6.4} {}",
                    codes[dt.station[k] as usize],
                    dt.tt1[k],
                    dt.tt2[k],
                    dt.weight[k],
                    ["P", "S"][dt.phase[k] as usize]
                );
            }
        }
        let text = format_dt_ct(dt.view(), Col::from(&ids[..]), &codes).unwrap();
        assert_eq!(text, plain);
    }

    #[test]
    fn dt_writers_check_rows() {
        let c = codes();
        let e = two_events();
        let ids = Col::from(&e.id[..]);
        let (mut ct, _) = parse_dt_ct("# 1 2\nAAA 1 2 1 P\n", ids, &c).unwrap();
        ct.tt2[0] = f64::NAN;
        assert!(format_dt_ct(ct.view(), ids, &c).is_err());
        ct.tt2[0] = 1.0;
        ct.station[0] = 5;
        assert!(format_dt_ct(ct.view(), ids, &c).is_err());
        let (mut cc, _) = parse_dt_cc("# 1 2 0.1\nAAA 1 1 P\n", ids, &c).unwrap();
        cc.otc[0] = f64::INFINITY;
        assert!(format_dt_cc(cc.view(), ids, &c).is_err());
        cc.otc[0] = 0.0;
        cc.weight[0] = f64::NAN;
        assert!(format_dt_cc(cc.view(), ids, &c).is_err());
        cc.weight[0] = 1.0;
        cc.ev2[0] = 2;
        assert!(format_dt_cc(cc.view(), ids, &c).is_err());
        assert_eq!(
            format_dt_cc(CrossDt::default().view(), ids, &c).unwrap(),
            ""
        );
    }

    /// Lines written by the original ph2dt (event.dat, station.sel and
    /// dt.ct of example 1) written back from their values reproduce the
    /// lines byte for byte; dt.cc, which ph2dt does not write, is pinned to
    /// a known line. This pins the column order and units of the writers.
    #[test]
    fn writers_reproduce_oracle_lines() {
        let events = concat!(
            "19850124   2195871   37.8832  -122.2415      9.800   1.40    0.15    0.51   0.02      38542\n",
            "19911126  14274555   37.8738  -122.2432      9.950   1.40    0.22    0.53   0.09     238298\n",
        );
        let e = parse_events(events).unwrap();
        assert_eq!(format_events(e.view()).unwrap(), events);
        let stations = concat!(
            "NCCAD      37.163799  -121.627998       0.0\n",
            "NCCVP      37.861301  -122.430000    1234.5\n",
        );
        let s = parse_stations(stations).unwrap();
        assert_eq!(format_stations(&s.code, s.view()).unwrap(), stations);
        let codes: Vec<String> = ["NCCBW", "NCCSP", "NCCVP"].map(String::from).to_vec();
        let ids = [38542i64, 38520, 484120, 402094];
        let ids = Col::from(&ids[..]);
        let ct = concat!(
            "#     38542     38520\n",
            "NCCBW     3.430   3.430 1.0000 P\n",
            "NCCSP     2.850   2.840 1.0000 P\n",
            "#    484120    402094\n",
            "NCCVP     3.340   3.370 0.1000 S\n",
        );
        let (dt, _) = parse_dt_ct(ct, ids, &codes).unwrap();
        assert_eq!(format_dt_ct(dt.view(), ids, &codes).unwrap(), ct);
        let cc = concat!(
            "#     38542     38520    -0.174000\n",
            "NCCBW      -0.038245  0.6300 P\n",
            "NCCVP       0.012000  0.9100 S\n",
        );
        let (dt, _) = parse_dt_cc(cc, ids, &codes).unwrap();
        assert_eq!(format_dt_cc(dt.view(), ids, &codes).unwrap(), cc);
    }

    /// The fast fixed-point writer gives the standard formatter's bytes,
    /// for magnitudes from 1e-5 to 1e17 and near rounding ties.
    #[test]
    fn fixed_point_matches_the_formatter() {
        let mut rng = seis_core::rng::Rng::new(3);
        let mut values = vec![
            0.0,
            -0.0,
            0.0005,
            -0.0004,
            0.9995,
            1.0005,
            2.5e-4,
            999999.9995,
            1e6,
            1e7,
            -1e12,
            0.125,
            0.0625,
            1e-300,
            -1e-300,
            123.4565,
            7.0,
            1e300,
            // Beyond 2^53 / 10^decimals the scaled value is no longer exact
            // (the large-value fallback): the fast path would print
            // 33000000000000.100 here, the formatter ...102.
            33_000_000_000_000.1,
            98_765_432_100.123_46,
            -4.5e15 - 0.75,
        ];
        for _ in 0..200_000 {
            let mag = 10f64.powf(rng.uniform() * 22.0 - 5.0);
            values.push(if rng.uniform() < 0.5 { -mag } else { mag });
            // Exact and near multiples of half a unit in the last place.
            let k = rng.below(2_000_000) as f64;
            values.push((k + 0.5) / 1000.0);
            values.push((k + 0.5) / 10000.0);
        }
        for v in values {
            for (w, d) in [(7, 3), (6, 4), (12, 6)] {
                let mut s = String::new();
                push_fixed(&mut s, v, w, d);
                assert_eq!(s, format!("{v:w$.p$}", p = d as usize), "{v:e}");
            }
        }
    }

    #[test]
    fn file_helpers() {
        let dir = std::env::temp_dir().join(format!("seis-hypodd-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.txt");
        write_file(&p, "hello").unwrap();
        assert_eq!(read_file(&p).unwrap(), "hello");
        assert!(read_file(dir.join("missing")).is_err());
        assert!(write_file(dir.join("no/such/dir/x"), "a").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
