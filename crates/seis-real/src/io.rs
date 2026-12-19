//! Parsers of REAL's files: its inputs (station list, pick files, travel-
//! time table) read as REAL's `fscanf` reads them (whitespace-separated
//! fields, records regardless of lines), and its outputs
//! (`catalog_sel.txt`, `phase_sel.txt`, `hypolocSA.dat`,
//! `hypophase.dat`) line by line. Errors name the record or line.

use crate::error::{RealError, Result};
use crate::model::Row;

/// A station of REAL's station list: `lon lat net sta channel elev`.
#[derive(Clone, Debug, PartialEq)]
pub struct StationLine {
    /// Longitude (degrees).
    pub longitude: f64,
    /// Latitude (degrees).
    pub latitude: f64,
    /// Network code.
    pub network: String,
    /// Station code.
    pub station: String,
    /// Channel code.
    pub channel: String,
    /// Elevation (km).
    pub elevation: f64,
}

/// A row of REAL's travel-time table and its phase names.
#[derive(Clone, Debug, PartialEq)]
pub struct TableLine {
    /// The row.
    pub row: Row,
    /// Name of the first P phase.
    pub p_phase: String,
    /// Name of the first S phase.
    pub s_phase: String,
}

/// An event line of `catalog_sel.txt` or `phase_sel.txt`.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogLine {
    /// Event number.
    pub number: i64,
    /// Year, month and day (REAL's day may pass the month's end).
    pub date: [i64; 3],
    /// Hour and minute.
    pub hour_minute: [i64; 2],
    /// Second.
    pub second: f64,
    /// Origin time (s after the day of `-D`).
    pub time: f64,
    /// Spread of the residuals (s).
    pub std: f64,
    /// Latitude (degrees).
    pub latitude: f64,
    /// Longitude (degrees).
    pub longitude: f64,
    /// Depth (km).
    pub depth: f64,
    /// Median and spread of the magnitudes.
    pub magnitude: [f64; 2],
    /// P, S and all picks, and stations with both.
    pub counts: [i64; 4],
    /// Azimuthal gap (degrees).
    pub gap: f64,
}

/// A pick line of `phase_sel.txt`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseLine {
    /// Index of its event line.
    pub event: usize,
    /// Network code.
    pub network: String,
    /// Station code.
    pub station: String,
    /// Phase.
    pub phase: String,
    /// Pick time (s after the day of `-D`).
    pub time: f64,
    /// Time after the origin (s).
    pub travel_time: f64,
    /// Amplitude.
    pub amplitude: f64,
    /// Residual (s).
    pub residual: f64,
    /// Pick weight.
    pub weight: f64,
    /// Azimuth from the station to the event (degrees).
    pub backazimuth: f64,
}

/// An event line of `hypolocSA.dat`, or (`picks`, `gap` and `rms` NaN or
/// 0) of `hypophase.dat`.
#[derive(Clone, Debug, PartialEq)]
pub struct HypoLine {
    /// Year, month and day.
    pub date: [i64; 3],
    /// Hour and minute.
    pub hour_minute: [i64; 2],
    /// Second.
    pub second: f64,
    /// Latitude (degrees).
    pub latitude: f64,
    /// Longitude (degrees).
    pub longitude: f64,
    /// Depth (km).
    pub depth: f64,
    /// Magnitude.
    pub magnitude: f64,
    /// Picks.
    pub picks: i64,
    /// Azimuthal gap (degrees).
    pub gap: f64,
    /// Root-mean-square residual (s).
    pub rms: f64,
    /// Event number.
    pub number: i64,
}

/// A pick line of `hypophase.dat`.
#[derive(Clone, Debug, PartialEq)]
pub struct HypoPhaseLine {
    /// Index of its event line.
    pub event: usize,
    /// Station code.
    pub station: String,
    /// Time after the origin (s).
    pub travel_time: f64,
    /// Phase.
    pub phase: String,
}

fn number(token: &str, what: &str, place: &str) -> Result<f64> {
    token
        .parse::<f64>()
        .map_err(|_| RealError::Parse(format!("{place}: {what} {token:?} is not a number")))
}

fn integer(token: &str, what: &str, place: &str) -> Result<i64> {
    token
        .parse::<i64>()
        .map_err(|_| RealError::Parse(format!("{place}: {what} {token:?} is not an integer")))
}

/// Whitespace-separated records of `n` fields.
fn records(text: &str, n: usize, what: &str) -> Result<Vec<Vec<String>>> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if !tokens.len().is_multiple_of(n) {
        return Err(RealError::Parse(format!(
            "{what}: {} fields do not make records of {n}",
            tokens.len()
        )));
    }
    Ok(tokens
        .chunks(n)
        .map(|c| c.iter().map(|s| s.to_string()).collect())
        .collect())
}

/// Parses REAL's station list (records `lon lat net sta channel elev`).
pub fn parse_stations(text: &str) -> Result<Vec<StationLine>> {
    records(text, 6, "station list")?
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let place = format!("station list, station {}", i + 1);
            Ok(StationLine {
                longitude: number(&r[0], "longitude", &place)?,
                latitude: number(&r[1], "latitude", &place)?,
                network: r[2].clone(),
                station: r[3].clone(),
                channel: r[4].clone(),
                elevation: number(&r[5], "elevation", &place)?,
            })
        })
        .collect()
}

/// Parses a pick file of REAL (records `time weight amplitude`).
pub fn parse_picks(text: &str) -> Result<Vec<[f64; 3]>> {
    records(text, 3, "pick file")?
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let place = format!("pick file, pick {}", i + 1);
            Ok([
                number(&r[0], "time", &place)?,
                number(&r[1], "weight", &place)?,
                number(&r[2], "amplitude", &place)?,
            ])
        })
        .collect()
}

/// Parses REAL's travel-time table (records of distance, depth, P and S
/// times, ray parameters and vertical slownesses, and phase names).
pub fn parse_table(text: &str) -> Result<Vec<TableLine>> {
    records(text, 10, "travel-time table")?
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let place = format!("travel-time table, row {}", i + 1);
            let v = |k: usize, what: &str| number(&r[k], what, &place);
            Ok(TableLine {
                row: Row {
                    distance: v(0, "distance")?,
                    depth: v(1, "depth")?,
                    p_time: v(2, "P time")?,
                    s_time: v(3, "S time")?,
                    p_ray_parameter: v(4, "P ray parameter")?,
                    s_ray_parameter: v(5, "S ray parameter")?,
                    p_vertical_slowness: v(6, "P vertical slowness")?,
                    s_vertical_slowness: v(7, "S vertical slowness")?,
                },
                p_phase: r[8].clone(),
                s_phase: r[9].clone(),
            })
        })
        .collect()
}

/// `hh:mm:ss.sss` as hour, minute and second.
fn clock(token: &str, place: &str) -> Result<([i64; 2], f64)> {
    let parts: Vec<&str> = token.split(':').collect();
    if parts.len() != 3 {
        return Err(RealError::Parse(format!(
            "{place}: time {token:?} is not hh:mm:ss.sss"
        )));
    }
    Ok((
        [
            integer(parts[0], "hour", place)?,
            integer(parts[1], "minute", place)?,
        ],
        number(parts[2], "second", place)?,
    ))
}

fn catalog_line(t: &[&str], place: &str) -> Result<CatalogLine> {
    let (hour_minute, second) = clock(t[4], place)?;
    let f = |k: usize, what: &str| number(t[k], what, place);
    let i = |k: usize, what: &str| integer(t[k], what, place);
    Ok(CatalogLine {
        number: i(0, "event number")?,
        date: [i(1, "year")?, i(2, "month")?, i(3, "day")?],
        hour_minute,
        second,
        time: f(5, "origin time")?,
        std: f(6, "spread")?,
        latitude: f(7, "latitude")?,
        longitude: f(8, "longitude")?,
        depth: f(9, "depth")?,
        magnitude: [f(10, "magnitude")?, f(11, "magnitude spread")?],
        counts: [
            i(12, "P count")?,
            i(13, "S count")?,
            i(14, "pick count")?,
            i(15, "P and S count")?,
        ],
        gap: f(16, "gap")?,
    })
}

/// The non-blank lines of `text` with their numbers, split into fields.
fn lines(text: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    seis_core::text::lines(text)
        .enumerate()
        .map(|(i, l)| (i + 1, l.split_whitespace().collect::<Vec<_>>()))
        .filter(|(_, t)| !t.is_empty())
}

/// Parses REAL's `catalog_sel.txt` (17 fields a line).
pub fn parse_catalog(text: &str) -> Result<Vec<CatalogLine>> {
    lines(text)
        .map(|(n, t)| {
            let place = format!("catalog_sel.txt, line {n}");
            if t.len() != 17 {
                return Err(RealError::Parse(format!(
                    "{place}: {} fields, an event line has 17",
                    t.len()
                )));
            }
            catalog_line(&t, &place)
        })
        .collect()
}

/// Parses REAL's `phase_sel.txt`: event lines (17 fields), each followed
/// by its pick lines (9 fields).
pub fn parse_phase_sel(text: &str) -> Result<(Vec<CatalogLine>, Vec<PhaseLine>)> {
    let mut events = Vec::new();
    let mut picks = Vec::new();
    for (n, t) in lines(text) {
        let place = format!("phase_sel.txt, line {n}");
        match t.len() {
            17 => events.push(catalog_line(&t, &place)?),
            9 => {
                if events.is_empty() {
                    return Err(RealError::Parse(format!(
                        "{place}: a pick line before any event line"
                    )));
                }
                let f = |k: usize, what: &str| number(t[k], what, &place);
                picks.push(PhaseLine {
                    event: events.len() - 1,
                    network: t[0].to_string(),
                    station: t[1].to_string(),
                    phase: t[2].to_string(),
                    time: f(3, "pick time")?,
                    travel_time: f(4, "travel time")?,
                    amplitude: f(5, "amplitude")?,
                    residual: f(6, "residual")?,
                    weight: f(7, "weight")?,
                    backazimuth: f(8, "back azimuth")?,
                });
            }
            k => {
                return Err(RealError::Parse(format!(
                    "{place}: {k} fields; event lines have 17 and pick lines 9"
                )));
            }
        }
    }
    Ok((events, picks))
}

fn hypo_line(t: &[&str], place: &str, full: bool) -> Result<HypoLine> {
    let f = |k: usize, what: &str| number(t[k], what, place);
    let i = |k: usize, what: &str| integer(t[k], what, place);
    Ok(HypoLine {
        date: [i(0, "year")?, i(1, "month")?, i(2, "day")?],
        hour_minute: [i(3, "hour")?, i(4, "minute")?],
        second: f(5, "second")?,
        latitude: f(6, "latitude")?,
        longitude: f(7, "longitude")?,
        depth: f(8, "depth")?,
        magnitude: f(9, "magnitude")?,
        picks: if full { i(10, "pick count")? } else { 0 },
        gap: if full { f(11, "gap")? } else { f64::NAN },
        rms: if full { f(12, "rms")? } else { f64::NAN },
        number: i(13, "event number")?,
    })
}

/// Parses REAL's `hypolocSA.dat` (14 fields a line).
pub fn parse_hypoloc(text: &str) -> Result<Vec<HypoLine>> {
    lines(text)
        .map(|(n, t)| {
            let place = format!("hypolocSA.dat, line {n}");
            if t.len() != 14 {
                return Err(RealError::Parse(format!(
                    "{place}: {} fields, an event line has 14",
                    t.len()
                )));
            }
            hypo_line(&t, &place, true)
        })
        .collect()
}

/// Parses REAL's `hypophase.dat`: event lines (`#` and 14 fields), each
/// followed by its pick lines (`station time weight phase`).
pub fn parse_hypophase(text: &str) -> Result<(Vec<HypoLine>, Vec<HypoPhaseLine>)> {
    let mut events = Vec::new();
    let mut picks = Vec::new();
    for (n, t) in lines(text) {
        let place = format!("hypophase.dat, line {n}");
        if t[0] == "#" {
            if t.len() != 15 {
                return Err(RealError::Parse(format!(
                    "{place}: {} fields, an event line has 15",
                    t.len()
                )));
            }
            events.push(hypo_line(&t[1..], &place, false)?);
        } else if t.len() == 4 {
            if events.is_empty() {
                return Err(RealError::Parse(format!(
                    "{place}: a pick line before any event line"
                )));
            }
            picks.push(HypoPhaseLine {
                event: events.len() - 1,
                station: t[0].to_string(),
                travel_time: number(t[1], "travel time", &place)?,
                phase: t[3].to_string(),
            });
        } else {
            return Err(RealError::Parse(format!(
                "{place}: {} fields; pick lines have 4",
                t.len()
            )));
        }
    }
    Ok((events, picks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs() {
        let s =
            parse_stations("13.35 42.97 XO AM05 EHZ 0.464\n12.7 42.5 IV ARRO EHZ\n0.25").unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[1].station, "ARRO");
        assert_eq!(s[1].elevation, 0.25);
        assert!(parse_stations("1 2 XO").is_err());
        assert!(parse_stations("x 2 XO A B 1").is_err());
        let p = parse_picks("1.5 0.9 0\n2.5 0.8 1e-3\n").unwrap();
        assert_eq!(p, vec![[1.5, 0.9, 0.0], [2.5, 0.8, 1e-3]]);
        assert!(parse_picks("1 2").is_err());
        assert!(parse_picks("1 2 a").is_err());
        let t = parse_table("0.01 0 0.2 0.4 20.9 40.4 -0.007 -0.004 P S\n").unwrap();
        assert_eq!(t[0].row.s_vertical_slowness, -0.004);
        assert_eq!(t[0].s_phase, "S");
        assert!(parse_table("0.01 0 0.2").is_err());
    }

    #[test]
    fn outputs() {
        let head = "    1   2016 10 14 00:00:09.048        9.048  0.2871 42.8176  13.2261   8.00  \
                    0.899 0.288  34  32  66  22  29.67";
        let c = parse_catalog(&format!("{head}\n\n")).unwrap();
        assert_eq!(c[0].hour_minute, [0, 0]);
        assert_eq!(c[0].second, 9.048);
        assert_eq!(c[0].counts, [34, 32, 66, 22]);
        assert!(parse_catalog("1 2 3").is_err());
        assert!(parse_catalog(&head.replace("00:00:09.048", "00:09.048")).is_err());
        assert!(parse_catalog(&head.replace("00:00:09.048", "a:00:09.048")).is_err());
        let pick = "   IV    T1202     P      11.6100    2.5620 2.00e-01  0.0539  20.7071   0.4674";
        let (e, p) = parse_phase_sel(&format!("{head}\n{pick}\n")).unwrap();
        assert_eq!((e.len(), p.len()), (1, 1));
        // a lone CR ends a line too
        let (e, p) = parse_phase_sel(&format!("{head}\r{pick}\r\r\n")).unwrap();
        assert_eq!((e.len(), p.len()), (1, 1));
        assert_eq!(p[0].amplitude, 0.2);
        assert!(parse_phase_sel(pick).is_err());
        assert!(parse_phase_sel(&format!("{head}\nIV T P")).is_err());
        let h = "2016 10 14 00 00  9.067 42.8149  13.2131   8.500  0.90   66  29.675  0.243      1";
        let l = parse_hypoloc(h).unwrap();
        assert_eq!(l[0].picks, 66);
        assert_eq!(l[0].rms, 0.243);
        assert!(parse_hypoloc("2016 10").is_err());
        let ph = "# 2016 10 14 00 00  9.067 42.8149  13.2131   8.500  0.90 0 0 0      1\n\
                  T1202   2.543 1 P\nT1202   4.823 1 S\n";
        let (e, p) = parse_hypophase(ph).unwrap();
        assert_eq!(e[0].number, 1);
        assert!(e[0].gap.is_nan());
        assert_eq!(p[1].phase, "S");
        assert!(parse_hypophase("T1202 2.5 1 P").is_err());
        assert!(parse_hypophase("# 2016 10").is_err());
        assert!(parse_hypophase("# 2016 10 14 00 00 9 42 13 8 0.9 0 0 0 1\nT 1 P").is_err());
    }
}
