//! Y2000 archive (phase) files: a summary header line, one line per
//! station channel and a terminator line per event (`hyphs.for`,
//! `hylst.for`, `hysum.for`).

use seis_core::text::fixed::Blanks;

use super::files::{code, degrees_minutes, fit};
use super::fortran::{Line, epoch_minute, lines, minute_text};
use crate::error::{HypoError, format_error};

/// Fields of a Y2000 summary (header) line. Input files use the time,
/// epicenter and depth as an optional trial; output files carry the
/// solution.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArchiveHeader {
    /// Epoch seconds of the minute of the header time.
    pub minute: f64,
    /// Seconds after `minute` (columns 13-16).
    pub seconds: f64,
    /// Latitude, degrees north (0 if blank).
    pub latitude: f64,
    /// Longitude, degrees east (0 if blank).
    pub longitude: f64,
    /// Depth (km, columns 32-36).
    pub depth: f64,
    /// Number of weighted readings (40-42).
    pub n_weighted: i64,
    /// Azimuthal gap (43-45).
    pub gap: f64,
    /// Distance to the closest station (km, 46-48).
    pub min_distance: f64,
    /// RMS residual (s, 49-52).
    pub rms: f64,
    /// Azimuth, dip and size of the two first principal errors, and the
    /// size of the third.
    pub error_axes: [(f64, f64, f64); 3],
    /// Remark (column 82): ` `, `#`, `-`, `X` or `O`.
    pub remark: char,
    /// Number of weighted S readings (83-85).
    pub n_s_weighted: i64,
    /// Horizontal and vertical errors (km, 86-89 and 90-93).
    pub erh: f64,
    pub erz: f64,
    /// Number of valid readings (119-121).
    pub n_valid: i64,
    /// Crust model code (111-113).
    pub crust_model: String,
    /// Event ID (137-146).
    pub event_id: i64,
    /// What `depth` is below (169): 'G' for sea level, 'M' for the model top,
    /// ' ' in a phase file that no location wrote.
    pub depth_type: char,
    /// Depth datum (m, 171-174).
    pub datum: f64,
    /// Geoid depth (km, 175-179).
    pub geoid_depth: f64,
}

/// One phase (P or S) on a station line.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArchiveReading {
    /// Remark columns without trailing blanks: onset, phase and first
    /// motion for P (columns 14-16, e.g. `IPU`), onset and phase for S
    /// (47-48, e.g. `ES`).
    pub remark: String,
    /// Weight code 0-9.
    pub weight_code: i64,
    /// Epoch seconds of the arrival.
    pub time: f64,
    /// Output residual (s).
    pub residual: f64,
    /// Output weight.
    pub weight: f64,
    /// Output station delay (s).
    pub delay: f64,
    /// Output importance.
    pub importance: f64,
}

/// One station line of an archive file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArchivePhase {
    /// Line number in the file.
    pub line: i64,
    pub station: String,
    pub network: String,
    pub component1: String,
    pub channel: String,
    pub location: String,
    /// Epoch seconds of the minute of the line.
    pub minute: f64,
    pub p: Option<ArchiveReading>,
    pub s: Option<ArchiveReading>,
    /// Output epicentral distance (km).
    pub distance: f64,
    /// Output takeoff angle (degrees from down).
    pub takeoff: f64,
    /// Output azimuth (degrees).
    pub azimuth: f64,
}

/// Fields of a Hypoinverse-format terminator line (`H71 x 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ArchiveTerminator {
    pub hour: i64,
    pub minute: i64,
    pub seconds: f64,
    /// Latitude, degrees north (0 if blank).
    pub latitude: f64,
    /// Longitude, degrees east (0 if blank).
    pub longitude: f64,
    /// Depth (0 if blank).
    pub depth: f64,
    /// Fix code (column 35): `-` depth, `X` hypocenter, `O` hypocenter and
    /// origin time.
    pub fix: char,
    /// Event ID (63-72), 0 if blank.
    pub event_id: i64,
}

/// One event of an archive file.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchiveEvent {
    pub header: ArchiveHeader,
    pub phases: Vec<ArchivePhase>,
    pub terminator: Option<ArchiveTerminator>,
}

/// Latitude and longitude from degrees (`I2` and `I3`), hemisphere
/// letters and minutes (`F4.2`) starting at columns `lat` and `lon`.
fn lat_lon(l: &Line, lat: usize, lon: usize) -> Result<(f64, f64), HypoError> {
    Ok((
        l.degrees((lat, lat + 1), lat + 2, (lat + 3, lat + 6), 2, |c| c == 'S')?,
        l.degrees((lon, lon + 2), lon + 3, (lon + 4, lon + 7), 2, |c| c != 'E')?,
    ))
}

fn minute_of(l: &Line, year_col: usize) -> Result<f64, HypoError> {
    let y = l.int(year_col, year_col + 3, Blanks::Zero)?;
    let f = |k: usize| l.int(year_col + 4 + 2 * k, year_col + 5 + 2 * k, Blanks::Zero);
    let (mo, d, h, mi) = (f(0)?, f(1)?, f(2)?, f(3)?);
    if !(1..=12).contains(&mo)
        || !(1..=31).contains(&d)
        || !(0..=24).contains(&h)
        || !(0..60).contains(&mi)
    {
        return Err(format_error(l.number, "invalid date"));
    }
    Ok(epoch_minute(y, mo, d, h, mi))
}

fn parse_header(l: &Line) -> Result<ArchiveHeader, HypoError> {
    let (lat, lon) = lat_lon(l, 17, 24)?;
    let r = |a, b, d| l.real(a, b, d, Blanks::Null);
    let i = |a, b| l.int(a, b, Blanks::Null);
    Ok(ArchiveHeader {
        minute: minute_of(l, 1)?,
        seconds: r(13, 16, 2)?,
        latitude: lat,
        longitude: lon,
        depth: r(32, 36, 2)?,
        n_weighted: i(40, 42)?,
        gap: r(43, 45, 0)?,
        min_distance: r(46, 48, 0)?,
        rms: r(49, 52, 2)?,
        error_axes: [
            (r(53, 55, 0)?, r(56, 57, 0)?, r(58, 61, 2)?),
            (r(62, 64, 0)?, r(65, 66, 0)?, r(67, 70, 2)?),
            (f64::NAN, f64::NAN, r(77, 80, 2)?),
        ],
        remark: l.char(82),
        n_s_weighted: i(83, 85)?,
        erh: r(86, 89, 2)?,
        erz: r(90, 93, 2)?,
        n_valid: i(119, 121)?,
        crust_model: l.text(111, 113).trim().to_string(),
        event_id: i(137, 146)?,
        depth_type: l.char(169),
        datum: r(171, 174, 0)?,
        geoid_depth: r(175, 179, 2)?,
    })
}

fn parse_phase(l: &Line) -> Result<ArchivePhase, HypoError> {
    let minute = minute_of(l, 18)?;
    let r = |a, b, d| l.real(a, b, d, Blanks::Zero);
    let code = |c: usize| -> Result<i64, HypoError> {
        match l.char(c) {
            ' ' => Ok(0),
            ch @ '0'..='9' => Ok(i64::from(ch as u8 - b'0')),
            _ => Err(format_error(
                l.number,
                format!("column {c}: bad weight code"),
            )),
        }
    };
    let p_remark = l.text(14, 16);
    let p = if p_remark.trim().is_empty() {
        None
    } else {
        Some(ArchiveReading {
            remark: p_remark.trim_end().to_string(),
            weight_code: code(17)?,
            time: minute + r(30, 34, 2)?,
            residual: r(35, 38, 2)?,
            weight: r(39, 41, 2)?,
            delay: r(67, 70, 2)?,
            importance: r(101, 104, 3)?,
        })
    };
    let s_remark = l.text(47, 48);
    let s = if s_remark.trim().is_empty() || l.text(42, 46).trim().is_empty() {
        None
    } else {
        Some(ArchiveReading {
            remark: s_remark.trim_end().to_string(),
            weight_code: code(50)?,
            time: minute + r(42, 46, 2)?,
            residual: r(51, 54, 2)?,
            weight: r(64, 66, 2)?,
            delay: r(71, 74, 2)?,
            importance: r(105, 108, 3)?,
        })
    };
    Ok(ArchivePhase {
        line: l.number,
        station: l.text(1, 5).trim_end().to_string(),
        network: l.text(6, 7).trim_end().to_string(),
        component1: l.text(9, 9).trim_end().to_string(),
        channel: l.text(10, 12).trim_end().to_string(),
        location: l.text(112, 113).trim_end().to_string(),
        minute,
        p,
        s,
        distance: r(75, 78, 1)?,
        takeoff: r(79, 81, 0)?,
        azimuth: r(92, 94, 0)?,
    })
}

fn parse_terminator(l: &Line) -> Result<ArchiveTerminator, HypoError> {
    let (lat, lon) = lat_lon(l, 15, 22)?;
    Ok(ArchiveTerminator {
        hour: l.int(7, 8, Blanks::Null)?,
        minute: l.int(9, 10, Blanks::Null)?,
        seconds: l.real(11, 14, 2, Blanks::Null)?,
        latitude: lat,
        longitude: lon,
        depth: l.real(30, 34, 2, Blanks::Null)?,
        fix: l.char(35),
        event_id: l.int(63, 72, Blanks::Null)?,
    })
}

/// Read a Y2000 archive file. Shadow lines (starting with `$`) are
/// skipped. A line with blank columns 1-4 (a blank line too) ends an
/// event; blank lines between events are skipped.
pub fn read_archive(text: &str) -> Result<Vec<ArchiveEvent>, HypoError> {
    let mut events = Vec::new();
    let mut current: Option<ArchiveEvent> = None;
    for l in lines(text) {
        if l.text(1, 1) == "$" {
            continue;
        }
        match current.as_mut() {
            None if l.is_blank() => {}
            None => {
                current = Some(ArchiveEvent {
                    header: parse_header(&l)?,
                    phases: Vec::new(),
                    terminator: None,
                })
            }
            Some(ev) => {
                if l.text(1, 4) == "    " {
                    ev.terminator = Some(parse_terminator(&l)?);
                    events.extend(current.take());
                } else {
                    ev.phases.push(parse_phase(&l)?);
                }
            }
        }
    }
    events.extend(current);
    Ok(events)
}

/// `x` in `width` columns with `d` implied decimals.
fn implied(x: f64, width: usize, d: i32, what: &str) -> Result<String, HypoError> {
    if !x.is_finite() {
        return Err(format_error(0, format!("{what} must be finite")));
    }
    fit(
        format!("{}", (x * 10f64.powi(d)).round() as i64),
        width,
        what,
    )
}

/// Degrees, hemisphere letter and minutes (`F4.2` implied) of a latitude
/// (`deg_width` 2) or longitude (3).
fn write_degrees(x: f64, deg_width: usize, hemi: char, what: &str) -> Result<String, HypoError> {
    if !x.is_finite() {
        return implied(x, 4, 2, what);
    }
    let (deg, min) = degrees_minutes(x, 2);
    Ok(format!(
        "{}{}{}",
        fit(deg.to_string(), deg_width, what)?,
        hemi,
        implied(min, 4, 2, what)?
    ))
}

fn write_lat_lon(lat: f64, lon: f64) -> Result<String, HypoError> {
    Ok(format!(
        "{}{}",
        write_degrees(lat, 2, if lat < 0.0 { 'S' } else { ' ' }, "latitude")?,
        write_degrees(lon, 3, if lon > 0.0 { 'E' } else { ' ' }, "longitude")?,
    ))
}

fn write_minute(minute: f64) -> Result<String, HypoError> {
    minute_text(minute).ok_or_else(|| {
        format_error(
            0,
            format!("{minute} is not a whole minute of the years 0-9999"),
        )
    })
}

/// Write archive events as a Hypoinverse input phase file: the header's
/// time, epicenter, depth and event ID; each phase line's codes, remarks,
/// weight codes and times; and the terminator (a blank one with the
/// header's event ID if there is none). Output fields (residuals,
/// weights, the header's statistics) are not written. Values that do not
/// fit their columns are errors, and so is a station code that would end
/// the event or hide its line (blank in columns 1-4, or starting with `$`).
pub fn write_archive(events: &[ArchiveEvent]) -> Result<String, HypoError> {
    let mut out = String::new();
    for ev in events {
        let h = &ev.header;
        let head = format!(
            "{}{}{}{}",
            write_minute(h.minute)?,
            implied(h.seconds, 4, 2, "seconds")?,
            write_lat_lon(h.latitude, h.longitude)?,
            implied(h.depth, 5, 2, "depth")?,
        );
        out.push_str(&format!(
            "{head:<136}{}\n",
            fit(h.event_id.to_string(), 10, "event ID")?
        ));
        for ph in &ev.phases {
            let minute = write_minute(ph.minute)?;
            let reading = |r: &Option<ArchiveReading>, width: usize| -> Result<_, HypoError> {
                Ok(match r {
                    None => (" ".repeat(width), " ".to_string(), " ".repeat(5)),
                    Some(r) => {
                        if !(0..=9).contains(&r.weight_code) {
                            return Err(format_error(
                                0,
                                format!("weight code {} is not 0-9", r.weight_code),
                            ));
                        }
                        if r.remark.trim().is_empty() {
                            return Err(format_error(0, "a reading needs a remark"));
                        }
                        (
                            code(&r.remark, width, "remark")?,
                            r.weight_code.to_string(),
                            implied(r.time - ph.minute, 5, 2, "phase seconds")?,
                        )
                    }
                })
            };
            let station = code(&ph.station, 5, "station")?;
            // ([`read_archive`] ends the event at the one and skips the other)
            if station.starts_with("    ") || station.starts_with('$') {
                return Err(format_error(
                    0,
                    format!(
                        "station {:?} is blank in its first 4 columns or starts with $",
                        ph.station
                    ),
                ));
            }
            let (p_rmk, p_code, p_sec) = reading(&ph.p, 3)?;
            let (s_rmk, s_code, s_sec) = reading(&ph.s, 2)?;
            out.push_str(&format!(
                "{}{} {}{} {}{}{}{}{:7}{}{} {}{:61}{}\n",
                station,
                code(&ph.network, 2, "network")?,
                code(&ph.component1, 1, "component")?,
                code(&ph.channel, 3, "channel")?,
                p_rmk,
                p_code,
                minute,
                p_sec,
                "",
                s_sec,
                s_rmk,
                s_code,
                "",
                code(&ph.location, 2, "location")?,
            ));
        }
        let term = match &ev.terminator {
            None => format!("{:<62}{}", "", fit(h.event_id.to_string(), 10, "event ID")?),
            Some(t) => {
                if !(0..=99).contains(&t.hour) || !(0..=99).contains(&t.minute) {
                    return Err(format_error(0, "terminator hour and minute must be 0-99"));
                }
                let fix = match t.fix {
                    c @ (' ' | '-' | 'X' | 'O') => c,
                    c => {
                        return Err(format_error(
                            0,
                            format!("fix code {c:?} is not one of ' ', '-', 'X', 'O'"),
                        ));
                    }
                };
                let body = format!(
                    "      {:02}{:02}{}{}{}{}",
                    t.hour,
                    t.minute,
                    implied(t.seconds, 4, 2, "seconds")?,
                    write_lat_lon(t.latitude, t.longitude)?,
                    implied(t.depth, 5, 2, "depth")?,
                    fix,
                );
                format!("{body:<62}{}", fit(t.event_id.to_string(), 10, "event ID")?)
            }
        };
        out.push_str(&term);
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "201001030833077538 4882122W4897  245  0 78 19  1   623776  13 3412  10290GEY   7    2   9  13 85  00 810  0 21GEY JJ D119 D292810   0 00  71329580D290 810   0  003FNC01MH 710  174";
    const PHASE: &str = "SQK  BG  DPZ IPU0201001030833  831   3211    0   0   0      0 0  0  -5   0  1215105  0 46.0 26269  0 185   0JD -- 0DPZ X";
    const S_PHASE: &str = "SB4  BG  DPE    4201001030833    0   0  0  881ES 2  21      0 0 42   0 -18  1215000  0     245  0  0   0  20J  -- 0DPE  ";

    #[test]
    fn reads_testone_lines() {
        let text = format!(
            "\n{HEADER}\n$shadow\n{PHASE}\n{S_PHASE}\n{}71329580\n\n",
            " ".repeat(64)
        );
        let ev = read_archive(&text).unwrap();
        assert_eq!(ev.len(), 1);
        let h = &ev[0].header;
        assert_eq!(h.seconds, 7.75);
        assert!((h.latitude - (38.0 + 48.82 / 60.0)).abs() < 1e-12);
        assert!((h.longitude + 122.0 + 48.97 / 60.0).abs() < 1e-12);
        assert_eq!(h.depth, 2.45);
        assert_eq!(h.n_weighted, 78);
        assert_eq!(h.gap, 19.0);
        assert_eq!(h.min_distance, 1.0);
        assert_eq!(h.rms, 0.06);
        assert_eq!(h.error_axes[0], (237.0, 76.0, 0.13));
        assert_eq!(h.remark, ' ');
        assert_eq!(h.n_s_weighted, 2);
        assert_eq!(h.erh, 0.09);
        assert_eq!(h.erz, 0.13);
        assert_eq!(h.n_valid, 119);
        assert_eq!(h.error_axes[1], (34.0, 12.0, 0.10));
        assert_eq!(h.error_axes[2].2, 0.07);
        assert_eq!(h.crust_model, "GEY");
        assert_eq!(h.event_id, 71_329_580);
        assert_eq!(h.datum, 710.0);
        assert_eq!(h.geoid_depth, 1.74);
        let p = &ev[0].phases[0];
        assert_eq!((p.station.as_str(), p.network.as_str()), ("SQK", "BG"));
        assert_eq!((p.component1.as_str(), p.channel.as_str()), ("", "DPZ"));
        let pr = p.p.as_ref().unwrap();
        assert_eq!(pr.remark, "IPU");
        assert_eq!(pr.weight_code, 0);
        assert_eq!(pr.weight_code, 0);
        assert!((pr.time - (p.minute + 8.31)).abs() < 1e-9);
        assert_eq!(pr.weight, 2.11);
        assert_eq!(pr.residual, 0.03);
        assert_eq!(pr.delay, -0.05);
        assert_eq!(pr.importance, 0.185);
        assert!(p.s.is_none());
        assert_eq!(p.distance, 1.2);
        assert_eq!(p.takeoff, 151.0);
        assert_eq!(p.azimuth, 26.0);
        assert_eq!(p.location, "--");
        let s = &ev[0].phases[1];
        assert!(s.p.is_none());
        let sr = s.s.as_ref().unwrap();
        assert_eq!(sr.remark, "ES");
        assert_eq!(sr.weight_code, 2);
        assert_eq!(sr.residual, 0.21);
        assert_eq!(ev[0].terminator.as_ref().unwrap().event_id, 71_329_580);
    }

    #[test]
    fn terminator_trial_and_errors() {
        let term = format!("{:<62}{:>10}", "      0834123438 30.0122 30.0 6.00X", 42);
        let text = format!("{HEADER}\n{PHASE}\n{term}\n{HEADER}\n{PHASE}\n");
        let ev = read_archive(&text).unwrap();
        assert_eq!(ev.len(), 2);
        assert!(ev[1].terminator.is_none());
        let t = ev[0].terminator.as_ref().unwrap();
        assert_eq!((t.hour, t.minute, t.seconds), (8, 34, 12.34));
        assert!((t.latitude - 38.5).abs() < 1e-12);
        assert!((t.longitude + 122.5).abs() < 1e-12);
        assert_eq!((t.depth, t.fix, t.event_id), (6.0, 'X', 42));
        assert!(read_archive("2010010308x3").is_err());
        assert!(read_archive("201013030833").is_err());
        let bad_code = PHASE.replacen("IPU0", "IPUx", 1);
        assert!(read_archive(&format!("{HEADER}\n{bad_code}\n")).is_err());
        let bad_term = format!("{HEADER}\n      xx\n");
        assert!(read_archive(&bad_term).is_err());
        let bad_phase = PHASE.replacen("  831", "  8x1", 1);
        assert!(read_archive(&format!("{HEADER}\n{bad_phase}\n")).is_err());
    }

    /// Fully blank lines and four blanks end events, as in `hyphs.for`.
    #[test]
    fn blank_terminators() {
        let text = format!("{HEADER}\n{PHASE}\n    \n{HEADER}\n{PHASE}\n\n\n{HEADER}\n{S_PHASE}");
        let ev = read_archive(&text).unwrap();
        assert_eq!(ev.len(), 3);
        assert!(ev.iter().all(|e| e.phases.len() == 1));
        let t = ev[0].terminator.as_ref().unwrap();
        assert_eq!((t.hour, t.latitude, t.fix, t.event_id), (0, 0.0, ' ', 0));
        assert!(ev[1].terminator.is_some() && ev[2].terminator.is_none());
    }

    #[test]
    fn write_round_trip() {
        let term = format!("{:<62}{:>10}", "      0834123438S30.0122E30.0 6.00X", 42);
        let text = format!("{HEADER}\n{PHASE}\n{S_PHASE}\n{term}\n{HEADER}\n{PHASE}\n");
        let mut events = read_archive(&text).unwrap();
        // Readings with both phases on one line, and remarks with blanks.
        let mut both = events[0].phases[0].clone();
        both.s = events[0].phases[1].s.clone();
        both.p.as_mut().unwrap().remark = " P".into();
        events[0].phases.push(both);
        let written = write_archive(&events).unwrap();
        let back = read_archive(&written).unwrap();
        assert_eq!(back.len(), 2);
        for (a, b) in events.iter().zip(&back) {
            let (ha, hb) = (&a.header, &b.header);
            assert_eq!(
                (ha.minute, ha.seconds, ha.depth, ha.event_id),
                (hb.minute, hb.seconds, hb.depth, hb.event_id)
            );
            assert!((ha.latitude - hb.latitude).abs() < 1e-12);
            assert!((ha.longitude - hb.longitude).abs() < 1e-12);
            assert_eq!(a.phases.len(), b.phases.len());
            for (pa, pb) in a.phases.iter().zip(&b.phases) {
                let key = |p: &ArchivePhase| {
                    (
                        p.station.clone(),
                        p.network.clone(),
                        p.component1.clone(),
                        p.channel.clone(),
                        p.location.clone(),
                        p.minute,
                    )
                };
                assert_eq!(key(pa), key(pb));
                for (ra, rb) in [(&pa.p, &pb.p), (&pa.s, &pb.s)] {
                    let read = |r: &Option<ArchiveReading>| {
                        r.as_ref()
                            .map(|r| (r.remark.clone(), r.weight_code, (r.time * 100.0).round()))
                    };
                    assert_eq!(read(ra), read(rb));
                }
            }
        }
        let t = back[0].terminator.as_ref().unwrap();
        assert_eq!(
            (t.hour, t.minute, t.seconds, t.fix, t.event_id),
            (8, 34, 12.34, 'X', 42)
        );
        assert!((t.latitude + 38.5).abs() < 1e-12 && (t.longitude - 122.5).abs() < 1e-12);
        assert_eq!(
            back[1].terminator.as_ref().unwrap().event_id,
            events[1].header.event_id
        );

        let bad = |f: &dyn Fn(&mut ArchiveEvent)| {
            let mut e = events.clone();
            f(&mut e[0]);
            assert!(write_archive(&e).is_err());
        };
        // codes that would read back as the event's end or as a shadow line
        bad(&|e| e.phases[0].station = String::new());
        bad(&|e| e.phases[0].station = "    A".into());
        bad(&|e| e.phases[0].station = "$ABC".into());
        for name in ["   A", " $ABC", "A$", "\u{a0}   A"] {
            let mut e = events.clone();
            e[0].phases[0].station = name.into();
            let back = read_archive(&write_archive(&e).unwrap()).unwrap();
            assert_eq!(back[0].phases.len(), e[0].phases.len());
            assert_eq!(back[0].phases[0].station, name);
        }
        bad(&|e| e.header.minute += 1.0);
        bad(&|e| e.header.depth = f64::NAN);
        bad(&|e| e.header.latitude = 100.0);
        bad(&|e| e.header.latitude = f64::INFINITY);
        bad(&|e| e.header.event_id = 1 << 40);
        bad(&|e| e.phases[0].station = "TOOLONG".into());
        bad(&|e| e.phases[0].p.as_mut().unwrap().weight_code = 10);
        bad(&|e| e.phases[0].p.as_mut().unwrap().remark = " ".into());
        bad(&|e| e.phases[0].p.as_mut().unwrap().time += 2000.0);
        bad(&|e| e.terminator.as_mut().unwrap().fix = 'Q');
        bad(&|e| e.terminator.as_mut().unwrap().hour = 100);
        bad(&|e| e.terminator.as_mut().unwrap().event_id = -(1 << 40));
    }
}
