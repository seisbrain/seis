//! Station (format #2), station delay, CRH and CRT crust model files.

use seis_core::text::fixed::Blanks;

use super::fortran::{Line, lines};
use crate::error::{HypoError, format_error};
use crate::model::{LayeredModel, TableGrid, TravelTimeTable};
use ndarray::{Array2, aview1};

/// One channel of a station file in Hypoinverse station format #2
/// (`hysta.for`, `ISTFMT` 3).
#[derive(Debug, Clone, PartialEq)]
pub struct StationRecord {
    /// Site code (columns 1-5).
    pub station: String,
    /// Network code (7-8).
    pub network: String,
    /// One-letter component (10).
    pub component1: String,
    /// Three-letter component / channel (11-13).
    pub channel: String,
    /// Location code (81-82).
    pub location: String,
    /// Latitude, degrees north.
    pub latitude: f64,
    /// Longitude, degrees east. Stations east of 165 E are moved to the
    /// western hemisphere (longitude - 360), as in the original.
    pub longitude: f64,
    /// Elevation, m.
    pub elevation: f64,
    /// P and S weight factor from 0 to 1 (column 15: digit = tenths, `*` =
    /// 0, otherwise 1).
    pub weight: f64,
}

/// `text` right-aligned in `width` columns, or an error naming `what` if it
/// does not fit.
pub(crate) fn fit(text: String, width: usize, what: &str) -> Result<String, HypoError> {
    if text.chars().count() > width {
        return Err(format_error(
            0,
            format!("{what} {text:?} does not fit {width} columns"),
        ));
    }
    Ok(format!("{text:>width$}"))
}

/// A code left-aligned in `width` columns, or an error if it is longer or
/// holds a control character (a CR or LF would end the record early).
/// Fixed-column fields are blank-padded, so trailing blanks are padding:
/// they are written as given and read back trimmed.
pub(crate) fn code(text: &str, width: usize, what: &str) -> Result<String, HypoError> {
    if text.chars().any(char::is_control) {
        return Err(format_error(
            0,
            format!("{what} {text:?} contains a control character"),
        ));
    }
    if text.chars().count() > width {
        return Err(format_error(
            0,
            format!("{what} {text:?} has more than {width} characters"),
        ));
    }
    Ok(format!("{text:<width$}"))
}

/// A finite value with `d` decimals, written with its decimal point.
fn decimal(x: f64, width: usize, d: usize, what: &str) -> Result<String, HypoError> {
    if !x.is_finite() {
        return Err(format_error(0, format!("{what} must be finite")));
    }
    let full = format!("{x:.d$}");
    if full.len() > width {
        // Readers honour an explicit decimal point, so a wide value may be
        // written with fewer decimals when that loses nothing (260.00 in
        // F5.2 as "260.0").
        let value = |s: &str| s.trim_end_matches('.').parse::<f64>().ok();
        for k in (0..d).rev() {
            let short = if k == 0 {
                format!("{x:.0}.")
            } else {
                format!("{x:.k$}")
            };
            if short.len() <= width && value(&short) == value(&full) {
                return fit(short, width, what);
            }
        }
    }
    fit(full, width, what)
}

/// Degrees and minutes of `|x|`, minutes rounded to `d` decimals.
pub(crate) fn degrees_minutes(x: f64, d: i32) -> (i64, f64) {
    let scale = 10f64.powi(d);
    let total = (x.abs() * 60.0 * scale).round();
    let per_degree = 60.0 * scale;
    let deg = (total / per_degree).floor();
    (deg as i64, (total - deg * per_degree) / scale)
}

/// Read a station file in Hypoinverse station format #2. Blank lines are
/// skipped.
pub fn read_stations(text: &str) -> Result<Vec<StationRecord>, HypoError> {
    let mut out = Vec::new();
    for l in lines(text) {
        if l.is_blank() {
            continue;
        }
        let lat = l.degrees((16, 17), 26, (19, 25), 4, |c| matches!(c, 'S' | 's'))?;
        let mut lon = l.degrees((27, 29), 38, (31, 37), 4, |c| !matches!(c, 'E' | 'e'))?;
        if lon >= 165.0 {
            lon -= 360.0;
        }
        if lat.abs() > 90.0 || lon.abs() > 360.0 {
            return Err(format_error(
                l.number,
                format!("coordinates {lat}, {lon} are off the globe"),
            ));
        }
        let mut elev = l.int(39, 42, Blanks::Null)? as f64;
        if l.char(86) == '-' {
            elev = -elev.abs();
        }
        let weight = match l.char(15) {
            c @ '0'..='9' => f64::from(c as u8 - b'0') / 10.0,
            '*' => 0.0,
            _ => 1.0,
        };
        out.push(StationRecord {
            station: l.text(1, 5).trim_end().to_string(),
            network: l.text(7, 8).trim_end().to_string(),
            component1: l.text(10, 10).trim_end().to_string(),
            channel: l.text(11, 13).trim_end().to_string(),
            location: l.text(81, 82).trim_end().to_string(),
            latitude: lat,
            longitude: lon,
            elevation: elev,
            weight,
        });
    }
    Ok(out)
}

/// Write stations in Hypoinverse station format #2. Coordinates are
/// written to 0.0001 minute, elevations to whole metres; weights must be
/// whole tenths from 0 to 1. Codes longer than their columns, and values
/// that do not fit them, are errors.
pub fn write_stations(stations: &[StationRecord]) -> Result<String, HypoError> {
    let mut out = String::new();
    for s in stations {
        let finite = [s.latitude, s.longitude, s.elevation, s.weight];
        if finite.iter().any(|x| !x.is_finite()) {
            return Err(format_error(
                0,
                format!("station {:?}: values must be finite", s.station),
            ));
        }
        let tenths = (s.weight * 10.0).round();
        if !(0.0..=10.0).contains(&tenths) || (tenths / 10.0 - s.weight).abs() > 1e-9 {
            return Err(format_error(
                0,
                format!(
                    "station {:?}: weight must be whole tenths from 0 to 1",
                    s.station
                ),
            ));
        }
        let weight = if tenths == 10.0 {
            ' '
        } else {
            char::from(b'0' + tenths as u8)
        };
        let (lat_deg, lat_min) = degrees_minutes(s.latitude, 4);
        let (lon_deg, lon_min) = degrees_minutes(s.longitude, 4);
        let elev = s.elevation.round();
        out.push_str(&format!(
            "{} {} {}{} {}{} {}{}{} {}{}{}{:38}{}{:3}{}\n",
            code(&s.station, 5, "station")?,
            code(&s.network, 2, "network")?,
            code(&s.component1, 1, "component")?,
            code(&s.channel, 3, "channel")?,
            weight,
            fit(lat_deg.to_string(), 2, "latitude")?,
            decimal(lat_min, 7, 4, "latitude")?,
            if s.latitude < 0.0 { 'S' } else { 'N' },
            fit(lon_deg.to_string(), 3, "longitude")?,
            decimal(lon_min, 7, 4, "longitude")?,
            if s.longitude > 0.0 { 'E' } else { 'W' },
            fit(format!("{}", elev.abs() as i64), 4, "elevation")?,
            "",
            code(&s.location, 2, "location")?,
            "",
            if elev < 0.0 { '-' } else { ' ' },
        ));
    }
    Ok(out)
}

/// One line of a station delay file (`DEL n`, `hydel.for`).
#[derive(Debug, Clone, PartialEq)]
pub struct DelayRecord {
    pub station: String,
    pub network: String,
    /// Delay (s), applied to every component of the station.
    pub delay: f64,
}

/// Read a station delay file with one delay per station
/// (format `A5,1X,A2,1X,F5.2`). Blank lines are skipped.
pub fn read_delays(text: &str) -> Result<Vec<DelayRecord>, HypoError> {
    let mut out = Vec::new();
    for l in lines(text) {
        if l.is_blank() {
            continue;
        }
        out.push(DelayRecord {
            station: l.text(1, 5).trim_end().to_string(),
            network: l.text(7, 8).trim_end().to_string(),
            delay: (l.real(10, 14, 2, Blanks::Null)? * 100.0).round() / 100.0,
        });
    }
    Ok(out)
}

/// Write a station delay file (delays to 0.01 s).
pub fn write_delays(delays: &[DelayRecord]) -> Result<String, HypoError> {
    let mut out = String::new();
    for d in delays {
        out.push_str(&format!(
            "{} {} {}\n",
            code(&d.station, 5, "station")?,
            code(&d.network, 2, "network")?,
            decimal(d.delay, 5, 2, "delay")?,
        ));
    }
    Ok(out)
}

/// Read a CRH (homogeneous layer) model: a name line, then one
/// `velocity depth-of-top` pair per line (`2F5.2`). Returns the name and
/// the model. Blank lines are skipped.
pub fn read_crh(text: &str) -> Result<(String, LayeredModel), HypoError> {
    let mut it = lines(text);
    let name = it
        .next()
        .ok_or_else(|| format_error(1, "empty CRH file"))?
        .text(1, 30)
        .trim()
        .to_string();
    let mut vel = Vec::new();
    let mut top = Vec::new();
    let mut last = 1;
    for l in it {
        last = l.number;
        if l.is_blank() {
            continue;
        }
        vel.push(l.real(1, 5, 2, Blanks::Null)?);
        top.push(l.real(6, 10, 2, Blanks::Null)?);
    }
    let model = LayeredModel::new(aview1(&vel), aview1(&top))
        .map_err(|e| format_error(last, e.to_string()))?;
    Ok((name, model))
}

/// Write a CRH model (name to 30 characters), the values with three decimals
/// where the five columns hold them, else with two (the original reads a
/// decimal point as it stands).
pub fn write_crh(name: &str, model: &LayeredModel) -> Result<String, HypoError> {
    let number = |x: f64, what: &str| decimal(x, 5, 3, what).or_else(|_| decimal(x, 5, 2, what));
    let text = |model: &LayeredModel| -> Result<String, HypoError> {
        let mut out = code(name, 30, "model name")?.trim_end().to_string();
        out.push('\n');
        for (v, z) in model.velocity().iter().zip(model.top()) {
            out.push_str(&number(*v, "velocity")?);
            out.push_str(&number(*z, "depth")?);
            out.push('\n');
        }
        Ok(out)
    };
    // Rounding can leave a velocity of zero, and neighbours of the same
    // velocity, for which the original finds wrong travel times: the model as
    // read has them as one layer.
    let (_, rounded) = read_crh(&text(model)?).map_err(|e| {
        format_error(
            0,
            format!("the model is invalid after rounding to the CRH format: {e}"),
        )
    })?;
    text(&rounded)
}

const CRT_EOF: &str = "CRT file ends early";

/// Reads `n` values of `width` columns, `per_line` per record, from
/// consecutive lines (Fortran format reversion).
fn values<'a>(
    it: &mut impl Iterator<Item = Line<'a>>,
    n: usize,
    per_line: usize,
    width: usize,
    d: i32,
) -> Result<Vec<f64>, HypoError> {
    let mut out = Vec::new();
    while out.len() < n {
        let l = it.next().ok_or_else(|| format_error(0, CRT_EOF))?;
        for k in 0..per_line.min(n - out.len()) {
            out.push(l.real(k * width + 1, (k + 1) * width, d, Blanks::Null)?);
        }
    }
    Ok(out)
}

/// Read a CRT travel-time table as written by TTGEN (`hycrt.for`).
pub fn read_crt(text: &str) -> Result<TravelTimeTable, HypoError> {
    let mut it = lines(text);
    let eof = || format_error(0, CRT_EOF);
    let head = it.next().ok_or_else(eof)?;
    let name = head.text(1, 20).trim().to_string();
    let lay = head.int(21, 22, Blanks::Null)?;
    let redv = head.real(23, 30, 4, Blanks::Null)?;
    if lay <= 0 {
        return Err(format_error(
            1,
            "CRT model needs at least one velocity point",
        ));
    }
    let lay = lay as usize;
    let depths = values(&mut it, lay, 15, 5, 2)?;
    let velocities = values(&mut it, lay, 15, 5, 2)?;
    let grid_line = |l: Line| -> Result<(f64, i64, f64, i64), HypoError> {
        Ok((
            l.real(1, 7, 4, Blanks::Null)?,
            l.int(8, 10, Blanks::Null)?,
            l.real(11, 17, 4, Blanks::Null)?,
            l.int(18, 20, Blanks::Null)?,
        ))
    };
    let (dd1, nd1, dd2, nd2) = grid_line(it.next().ok_or_else(eof)?)?;
    let (dz1, nz1, dz2, nz2) = grid_line(it.next().ok_or_else(eof)?)?;
    let grid = TableGrid {
        dd1,
        nd1,
        dd2,
        nd2,
        dz1,
        nz1,
        dz2,
        nz2,
    };
    let n = grid.counts().map_err(|e| format_error(0, e.to_string()))?;
    let mut kdhr = Vec::new();
    let mut kt = Vec::new();
    for _ in 0..n.nz() {
        let l = it.next().ok_or_else(eof)?;
        kdhr.push(l.int(21, 30, Blanks::Null)?);
        kt.extend(
            values(&mut it, n.nd(), 15, 6, 0)?
                .into_iter()
                .map(|v| v as i64),
        );
    }
    let kt =
        Array2::from_shape_vec((n.nz(), n.nd()), kt).map_err(|e| format_error(0, e.to_string()))?;
    TravelTimeTable::new(
        &name,
        redv,
        aview1(&depths),
        aview1(&velocities),
        grid,
        aview1(&kdhr),
        kt.view(),
    )
    .map_err(|e| format_error(0, e.to_string()))
}

/// `values` written `per_line` per line, each by `cell`.
fn rows<T>(
    values: &[T],
    per_line: usize,
    mut cell: impl FnMut(&T) -> Result<String, HypoError>,
) -> Result<String, HypoError> {
    let mut out = String::new();
    for chunk in values.chunks(per_line) {
        for v in chunk {
            out.push_str(&cell(v)?);
        }
        out.push('\n');
    }
    Ok(out)
}

/// Write a CRT travel-time table in the layout [`read_crt`] reads.
pub fn write_crt(table: &TravelTimeTable) -> Result<String, HypoError> {
    let g = table.grid();
    let mut out = format!(
        "{}{}{}\n",
        code(table.name(), 20, "model name")?,
        fit(
            table.depths().len().to_string(),
            2,
            "number of velocity points"
        )?,
        decimal(table.redv(), 8, 4, "reducing slowness")?,
    );
    out.push_str(&rows(table.depths(), 15, |z| decimal(*z, 5, 2, "depth"))?);
    out.push_str(&rows(table.velocities(), 15, |v| {
        decimal(*v, 5, 2, "velocity")
    })?);
    for (a, n1, b, n2) in [(g.dd1, g.nd1, g.dd2, g.nd2), (g.dz1, g.nz1, g.dz2, g.nz2)] {
        out.push_str(&format!(
            "{}{}{}{}\n",
            decimal(a, 7, 4, "grid spacing")?,
            fit(n1.to_string(), 3, "grid count")?,
            decimal(b, 7, 4, "grid spacing")?,
            fit(n2.to_string(), 3, "grid count")?,
        ));
    }
    let kt = table.kt();
    for (i, k) in table.kdhr().iter().enumerate() {
        out.push_str(&format!("{:20}{}\n", "", fit(k.to_string(), 10, "KDHR")?));
        let row: Vec<i32> = kt.row(i).to_vec();
        out.push_str(&rows(&row, 15, |t| fit(t.to_string(), 6, "table time"))?);
    }
    // Rounding can leave a grid spacing of zero.
    read_crt(&out).map_err(|e| {
        format_error(
            0,
            format!("the table is invalid after rounding to the CRT format: {e}"),
        )
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_codes_are_padding() {
        // Trailing blanks are the fields' own padding: written as given and
        // read back trimmed (a blank component or SEED location, the
        // 3-column remark "IP ", a padded model name).
        assert_eq!(code("AB", 5, "station").unwrap(), "AB   ");
        assert_eq!(code("  ", 2, "location").unwrap(), "  ");
        assert_eq!(code("IP ", 3, "remark").unwrap(), "IP ");
        assert!(code("ABCDEF", 5, "station").is_err());
    }

    #[test]
    fn control_characters_are_refused() {
        // A CR or LF would split the record (found 2026-12-14 by review:
        // a station "S1\n" wrote two lines, which the reader refused).
        for text in ["S1\n", "S1\r", "\nS1", "S\t1", "S1\0", "\u{85}"] {
            let err = code(text, 5, "station").unwrap_err().to_string();
            assert!(err.contains("contains a control character"), "{err}");
        }
        let station = |name: &str| StationRecord {
            station: name.into(),
            network: "XX".into(),
            component1: String::new(),
            channel: "HHZ".into(),
            location: String::new(),
            latitude: 38.0,
            longitude: -122.0,
            elevation: 10.0,
            weight: 1.0,
        };
        assert!(write_stations(&[station("S1\n")]).is_err());
        let model = LayeredModel::new(aview1(&[5.0, 8.0]), aview1(&[0.0, 15.0])).unwrap();
        assert!(write_crh("GEY\r\n", &model).is_err());
        let text = write_stations(&[station("S1 ")]).unwrap();
        assert_eq!(read_stations(&text).unwrap()[0].station, "S1");
    }

    #[test]
    fn station_format_2() {
        let south = format!("{:<80}01HHZ-", "XYZ   NC  HHZ 312 30.0000S165 30.0000E  50");
        let text = format!(
            "ARC   BK MSHE  40 52.6200 124  4.5000   600.0     0.00  0.00  0.00  0.00 0  1.00--SHE\n\n\
             {south}\nABC   NC  HHZ * 1  0.0000  10  0.0000E1000\n"
        );
        let s = read_stations(&text).unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].station, "ARC");
        assert_eq!(s[0].network, "BK");
        assert_eq!(s[0].component1, "M");
        assert_eq!(s[0].channel, "SHE");
        assert_eq!(s[0].location, "--");
        assert!((s[0].latitude - (40.0 + 52.62 / 60.0)).abs() < 1e-12);
        assert!((s[0].longitude + 124.0 + 4.5 / 60.0).abs() < 1e-12);
        assert_eq!(s[0].elevation, 60.0);
        assert_eq!(s[0].weight, 1.0);
        assert_eq!(s[1].weight, 0.3);
        assert!(s[1].latitude < 0.0);
        assert!((s[1].longitude - (165.5 - 360.0)).abs() < 1e-12);
        assert_eq!(s[1].elevation, -50.0);
        assert_eq!(s[1].location, "01");
        assert_eq!(s[2].weight, 0.0);
        assert_eq!(s[2].longitude, 10.0);
        assert!(read_stations("ARC   BK MSHE  4x").is_err());
    }

    #[test]
    fn delays_and_crh() {
        let d = read_delays("CML   NC  0.11 E\n\nCDV   NC -0.95 E\n").unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d[1].delay, -0.95);
        assert_eq!(d[0].station, "CML");
        assert!(read_delays("CML   NC  x.11").is_err());
        let (name, m) = read_crh("GEY model\n 4.43 0.00\n 5.12 1.50\n\n 7.90 21.0\n").unwrap();
        assert_eq!(name, "GEY model");
        assert_eq!(m.velocity(), &[4.43, 5.12, 7.9]);
        assert_eq!(m.top(), &[0.0, 1.5, 21.0]);
        // Lone CRs (classic Mac OS line ends) end lines too.
        let (name, m) = read_crh("GEY model\r 4.43 0.00\r 5.12 1.50\r\r 7.90 21.0\r").unwrap();
        assert_eq!(name, "GEY model");
        assert_eq!(m.velocity(), &[4.43, 5.12, 7.9]);
        assert!(read_crh("").is_err());
        assert!(read_crh("X\n 5.00 0.00\n 4.00 1.00\n").is_err());
        assert!(read_crh("X\n 5.0x 0.00\n").is_err());
    }

    fn crt_text() -> String {
        let mut s = String::new();
        s.push_str(&format!("{:<20}{:2}{:8.4}\n", "TEST TABLE", 2, 0.1667));
        s.push_str(" 0.0050.00\n 4.5010.0\n");
        s.push_str(&format!("{:7.4}{:3}{:7.4}{:3}\n", 1.0, 2, 0.0, 0));
        s.push_str(&format!("{:7.4}{:3}{:7.4}{:3}\n", 1.0, 2, 0.0, 0));
        for z in 0..3 {
            s.push_str(&format!("{:20}{:10}\n", "", z * 10));
            s.push_str(&format!("{:6}{:6}{:6}\n", -32000 + z, -31000, -30000));
        }
        s
    }

    #[test]
    fn crt_table() {
        let t = read_crt(&crt_text()).unwrap();
        assert_eq!(t.name(), "TEST TABLE");
        assert_eq!(t.kdhr, vec![0, 10, 20]);
        assert_eq!(t.kt().row(2).to_vec(), vec![-31998, -31000, -30000]);
        assert_eq!(t.depths, vec![0.0, 50.0]);
        let text = crt_text();
        let cut: String = text.lines().take(6).collect::<Vec<_>>().join("\n");
        assert!(read_crt(&cut).is_err());
        assert!(read_crt("").is_err());
        let bad = text.replacen(" 2  ", " 0  ", 1);
        assert!(read_crt(&bad).is_err());
        let neg = text.replacen("  2 0.0000  0", " -2 0.0000  0", 1);
        assert!(read_crt(&neg).is_err());
        let inconsistent = text.replacen(" 4.5010.0", " 4.50-1.0", 1);
        assert!(read_crt(&inconsistent).is_err());
        // KDHR beyond 32 bits is an error, not a wrapped value.
        let huge = text.replacen(
            &format!("{:20}{:10}", "", 20),
            &format!("{:20}{:10}", "", 9_999_999_999i64),
            1,
        );
        assert!(read_crt(&huge).is_err());
        let big = text.replacen("  2 0.0000  0", "999 0.0000999", 1);
        assert!(read_crt(&big).is_err());
    }

    #[test]
    fn writers_round_trip() {
        let text = format!(
            "ARC   BK MSHE  40 52.6200 124  4.5000   600.0     0.00  0.00  0.00  0.00 0  1.00--SHE\n\
             {:<80}01HHZ-\nABC   NC  HHZ 3 1  0.0000  10  0.0000E1000\n{:<85}-\n",
            "XYZ   NC  HHZ 312 30.0000S165 30.0000E  50",
            "DEF   NC  HHZ  12 30.0000N 65 30.0000W1228"
        );
        let s = read_stations(&text).unwrap();
        assert_eq!(s[3].elevation, -1228.0);
        let back = read_stations(&write_stations(&s).unwrap()).unwrap();
        assert_eq!(back.len(), 4);
        for (a, b) in s.iter().zip(&back) {
            assert_eq!(
                (
                    &a.station,
                    &a.network,
                    &a.component1,
                    &a.channel,
                    &a.location
                ),
                (
                    &b.station,
                    &b.network,
                    &b.component1,
                    &b.channel,
                    &b.location
                )
            );
            assert!((a.latitude - b.latitude).abs() < 1e-9, "{a:?} {b:?}");
            assert!((a.longitude - b.longitude).abs() < 1e-9, "{a:?} {b:?}");
            assert_eq!((a.elevation, a.weight), (b.elevation, b.weight));
        }
        let bad = |f: &dyn Fn(&mut StationRecord)| {
            let mut r = s[0].clone();
            f(&mut r);
            assert!(write_stations(&[r]).is_err());
        };
        bad(&|r| r.station = "TOOLONG".into());
        bad(&|r| r.weight = 0.35);
        bad(&|r| r.weight = 2.0);
        bad(&|r| r.latitude = f64::NAN);
        bad(&|r| r.elevation = 12_000.0);
        bad(&|r| r.latitude = 100.0);

        let d = read_delays("CML   NC  0.11\nCDV   NC -0.95\n").unwrap();
        assert_eq!(read_delays(&write_delays(&d).unwrap()).unwrap(), d);
        let long = DelayRecord {
            delay: 123.0,
            ..d[0].clone()
        };
        let text = write_delays(std::slice::from_ref(&long)).unwrap();
        assert_eq!(read_delays(&text).unwrap()[0].delay, 123.0);
        let long = DelayRecord {
            delay: 123.45,
            ..long
        };
        assert!(write_delays(&[long]).is_err());

        let (name, m) = read_crh("GEY model\n 4.43 0.00\n 5.12 1.50\n 7.90 21.0\n").unwrap();
        let (name2, m2) = read_crh(&write_crh(&name, &m).unwrap()).unwrap();
        assert_eq!(
            (name2, m2.velocity(), m2.top()),
            (name.clone(), m.velocity(), m.top())
        );
        assert!(write_crh(&"x".repeat(31), &m).is_err());
        let deep = LayeredModel::new(aview1(&[5.0, 8.0]), aview1(&[0.0, 150.0])).unwrap();
        assert_eq!(
            write_crh("deep", &deep).unwrap(),
            "deep\n5.0000.000\n8.000150.0\n"
        );
        let deep = LayeredModel::new(aview1(&[5.0, 8.0]), aview1(&[0.0, 1500.0])).unwrap();
        assert_eq!(
            write_crh("deep", &deep).unwrap(),
            "deep\n5.0000.000\n8.0001500.\n"
        );
        let (_, back) = read_crh(&write_crh("deep", &deep).unwrap()).unwrap();
        assert_eq!(back.top(), deep.top());
        let deep = LayeredModel::new(aview1(&[5.0, 8.0]), aview1(&[0.0, 150.25])).unwrap();
        assert!(write_crh("deep", &deep).is_err());
        // Found by fuzzing: values that round together do not read back
        // (here a layer top written as 0.000).
        let thin = LayeredModel::new(aview1(&[5.0, 6.0]), aview1(&[0.0, 0.0001])).unwrap();
        let e = write_crh("thin", &thin).unwrap_err();
        assert!(e.to_string().contains("after rounding"), "{e}");
        // Three decimals below 10, else two; layers of one velocity in the
        // file are one layer.
        let near = LayeredModel::new(
            aview1(&[6.32, 6.3216, 6.3219, 10.25]),
            aview1(&[0.0, 7.6543, 9.0, 12.346]),
        )
        .unwrap();
        assert_eq!(
            write_crh("near", &near).unwrap(),
            "near\n6.3200.000\n6.3227.654\n10.2512.35\n"
        );
        // Found by fuzzing: 89 degrees 99 minutes is off the globe.
        let e = read_stations("XYZ   NC  HHZ  89 99.0000 120  0.0000E  50\n").unwrap_err();
        assert!(e.to_string().contains("off the globe"), "{e}");
        assert!(read_stations("XYZ   NC  HHZ  12 30.0000 999  0.0000E  50\n").is_err());

        let t = read_crt(&crt_text()).unwrap();
        let t2 = read_crt(&write_crt(&t).unwrap()).unwrap();
        assert_eq!(t2.name(), t.name());
        assert_eq!(
            (t2.depths(), t2.velocities(), t2.kdhr()),
            (t.depths(), t.velocities(), t.kdhr())
        );
        assert_eq!(t2.kt(), t.kt());
        assert_eq!(t2.grid(), t.grid());
        assert_eq!(t2.redv(), t.redv());
        // Found by fuzzing: a spacing written as 0.0000 does not read back.
        let mut grid = t.grid();
        grid.dd1 = 4e-5;
        let kdhr: Vec<i64> = t.kdhr().iter().map(|&k| i64::from(k)).collect();
        let kt = t.kt().mapv(i64::from);
        let fine = TravelTimeTable::new(
            t.name(),
            t.redv(),
            aview1(t.depths()),
            aview1(t.velocities()),
            grid,
            aview1(&kdhr),
            kt.view(),
        )
        .unwrap();
        let e = write_crt(&fine).unwrap_err();
        assert!(e.to_string().contains("after rounding"), "{e}");
    }
}
