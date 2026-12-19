//! Input files: event lists, station lists, differential times (dt.cc) and
//! velocity models.

use std::collections::HashMap;
use std::fmt::Write as _;

use seis_core::text::{
    BOM,
    fixed::{constant, items, records},
    lines,
};

use super::fortran::{
    check_format, date_fields, f_fit, f_sep, fixed_int, fixed_real, id_field, parse_int,
};
use crate::data::{DiffTimes, Events, Stations};
use crate::error::{GrowClustError, Result};
use crate::time::{calendar_ms, file_time};
use crate::velocity::{Phase, VelocityModel};

/// An event list (owned columns).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventList {
    /// Event IDs.
    pub id: Vec<i64>,
    /// Origin times (s since 1970-01-01).
    pub time: Vec<f64>,
    /// Latitudes (degrees).
    pub lat: Vec<f64>,
    /// Longitudes (degrees).
    pub lon: Vec<f64>,
    /// Depths (km).
    pub depth: Vec<f64>,
    /// Magnitudes.
    pub mag: Vec<f64>,
}

impl EventList {
    /// Borrowed view for [`crate::relocate`].
    pub fn view(&self) -> Events<'_> {
        Events {
            time: (&self.time[..]).into(),
            lat: (&self.lat[..]).into(),
            lon: (&self.lon[..]).into(),
            depth: (&self.depth[..]).into(),
        }
    }

    /// Number of events.
    pub fn len(&self) -> usize {
        self.id.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }

    fn push(&mut self, id: i64, time: f64, lat: f64, lon: f64, depth: f64, mag: f64) {
        self.id.push(id);
        self.time.push(time);
        self.lat.push(lat);
        self.lon.push(lon);
        self.depth.push(depth);
        self.mag.push(mag);
    }

    /// Index of each event ID; an error for duplicated IDs.
    pub fn index(&self) -> Result<HashMap<i64, usize>> {
        let mut m = HashMap::with_capacity(self.id.len());
        for (k, &id) in self.id.iter().enumerate() {
            if m.insert(id, k).is_some() {
                return Err(GrowClustError::input(
                    "events.id",
                    k,
                    format!("must be unique, got {id} again"),
                ));
            }
        }
        Ok(m)
    }
}

fn need<T>(v: Option<T>, path: &str, line: usize, what: &str) -> Result<T> {
    v.ok_or_else(|| GrowClustError::parse(path, line, format!("cannot read {what}")))
}

fn time_of(t: Option<f64>, path: &str, line: usize) -> Result<f64> {
    t.ok_or_else(|| {
        GrowClustError::parse(
            path,
            line,
            "date out of range (year 0-9999, fields within 10^6)",
        )
    })
}

/// Parse an event list in format `fmt`: 0 = fixed-column evlist, 1 =
/// phase-file event lines, 2 = GrowClust catalog, 3 = HypoInverse-like.
pub fn parse_event_list(text: &str, fmt: i64, path: &str) -> Result<EventList> {
    check_format("evlist_fmt", fmt, 3)?;
    let mut ev = EventList::default();
    for r in records(text) {
        let ln = r.number();
        if r.is_blank() {
            continue;
        }
        if fmt == 0 {
            let int = |a, b, what| need(fixed_int(&r, a, b), path, ln, what);
            let real = |a, b, d, what| need(fixed_real(&r, a, b, d), path, ln, what);
            let id = int(11, 19, "event id")?;
            let t = file_time(
                int(21, 24, "year")?,
                int(26, 27, "month")?,
                int(29, 30, "day")?,
                int(32, 33, "hour")?,
                int(35, 36, "minute")?,
                real(38, 43, 3, "second")?,
            );
            let t = time_of(t, path, ln)?;
            ev.push(
                id,
                t,
                real(56, 64, 5, "latitude")?,
                real(66, 75, 5, "longitude")?,
                real(77, 83, 3, "depth")?,
                real(48, 52, 2, "magnitude")?,
            );
            continue;
        }
        let t = items(r.line());
        let want = match fmt {
            1 | 3 => 14,
            _ => 11,
        };
        if t.len() < want {
            return Err(GrowClustError::parse(
                path,
                ln,
                format!("expected {want} fields, found {}", t.len()),
            ));
        }
        let int = |k: usize, what| need(parse_int(t[k]), path, ln, what);
        let real = |k: usize, what| need(constant(t[k]).filter(|v| v.is_finite()), path, ln, what);
        // Positions of (year..second), id, lat, lon, depth, mag.
        let (o, id, lat, mag) = match fmt {
            1 => (0, 13, 6, 9),
            2 => (0, 6, 7, 10),
            _ => (1, 0, 7, 13),
        };
        let time = file_time(
            int(o, "year")?,
            int(o + 1, "month")?,
            int(o + 2, "day")?,
            int(o + 3, "hour")?,
            int(o + 4, "minute")?,
            real(o + 5, "second")?,
        );
        let time = time_of(time, path, ln)?;
        ev.push(
            int(id, "event id")?,
            time,
            real(lat, "latitude")?,
            real(lat + 1, "longitude")?,
            real(lat + 2, "depth")?,
            real(mag, "magnitude")?,
        );
    }
    Ok(ev)
}

/// Format an event list in format `fmt` (see [`parse_event_list`]).
/// Unknown fields (event type, errors) are written as blanks or zeros. An
/// ID that does not fit its field (9 characters in format 0, else 10), or a
/// value that does not fit its `Fw.d` field, is an error.
pub fn format_event_list(ev: &EventList, fmt: i64) -> Result<String> {
    check_format("evlist_fmt", fmt, 3)?;
    let mut s = String::new();
    for k in 0..ev.len() {
        let c = calendar_ms(ev.time[k]);
        let date = date_fields(ev.time[k]).concat();
        let mut id = id_field(ev.id[k], if fmt == 0 { 9 } else { 10 }, k)?;
        if fmt != 0 && !id.starts_with(' ') {
            // Formats 1-3 are read by tokens: keep a blank before the ID.
            id.insert(0, ' ');
        }
        // Format 0 is read by columns (a value must fit its field); the
        // others by tokens (a value must be separated from the previous one).
        let fit = |x: f64, w: usize, d: usize| {
            if fmt == 0 {
                f_fit(x, w, d, "event values", k)
            } else {
                Ok(f_sep(x, w, d))
            }
        };
        let loc = format!(
            "{}{}{}",
            fit(ev.lat[k], 10, 5)?,
            fit(ev.lon[k], 11, 5)?,
            fit(ev.depth[k], 8, 3)?
        );
        let _ = match fmt {
            0 => writeln!(
                s,
                "{:10}{} {:04} {:02} {:02} {:02} {:02} {}    {}   {} {} {}",
                "",
                id,
                c.year,
                c.month,
                c.day,
                c.hour,
                c.minute,
                fit(c.second, 6, 3)?,
                fit(ev.mag[k], 5, 2)?,
                fit(ev.lat[k], 9, 5)?,
                fit(ev.lon[k], 10, 5)?,
                fit(ev.depth[k], 7, 3)?
            ),
            1 => writeln!(
                s,
                "{date}{loc}{}  0.000  0.000  0.000 {}",
                fit(ev.mag[k], 8, 2)?,
                id
            ),
            2 => writeln!(s, "{date}{id}{loc}{}", fit(ev.mag[k], 6, 2)?),
            _ => writeln!(
                s,
                "{id} {date}{loc}  0.00  0.00  0.00{}",
                fit(ev.mag[k], 6, 2)?
            ),
        };
    }
    Ok(s)
}

/// A station list (owned columns).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StationList {
    /// Station names.
    pub name: Vec<String>,
    /// Latitudes (degrees).
    pub lat: Vec<f64>,
    /// Longitudes (degrees).
    pub lon: Vec<f64>,
    /// Elevations (m; 0 when the format has none).
    pub elev: Vec<f64>,
}

/// Network code and station name of a free-format station line, with the
/// rest of the line, by the original's rule (`READ_STLIST`): a line whose
/// column 1 is not blank and column 3 is blank starts with a network code
/// in columns 1-2 and the name starts in column 4; otherwise the first
/// field is the name.
fn split_station_line(line: &str) -> Option<(&str, &str)> {
    // (columns are characters, as in the fixed formats)
    let mut columns = line.char_indices();
    let first = columns.next().map_or(' ', |(_, c)| c);
    let third = columns.nth(1).map(|(_, c)| c);
    let rest = if first != ' ' && first != '\t' && third == Some(' ') {
        let rest = columns.as_str();
        if rest.starts_with(char::is_whitespace) || rest.is_empty() {
            return None;
        }
        rest
    } else {
        line.trim_start()
    };
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let name = &rest[..end];
    (!name.is_empty()).then(|| (name, &rest[end..]))
}

impl StationList {
    /// Borrowed view for [`crate::relocate`].
    pub fn view(&self) -> Stations<'_> {
        Stations {
            lat: (&self.lat[..]).into(),
            lon: (&self.lon[..]).into(),
            elev: (&self.elev[..]).into(),
        }
    }

    /// Number of stations.
    pub fn len(&self) -> usize {
        self.name.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }

    /// Index of each station name.
    pub fn index(&self) -> HashMap<&str, usize> {
        self.name
            .iter()
            .enumerate()
            .map(|(k, n)| (n.as_str(), k))
            .collect()
    }
}

/// Parse a station list in format `fmt`: 0 = fixed-column SEED channel
/// lines, 1 = `[net] sta lat lon`, 2 = `[net] sta lat lon elev` (m). A
/// network code is recognized by the original's column rule: two
/// characters in columns 1-2, a blank in column 3 and the name from column
/// 4 (so a name of one or two characters without a network code needs a
/// leading blank). Duplicate names keep their first entry.
pub fn parse_station_list(text: &str, fmt: i64, path: &str) -> Result<StationList> {
    check_format("stlist_fmt", fmt, 2)?;
    let mut st = StationList::default();
    let mut seen = std::collections::HashSet::new();
    for r in records(text) {
        let ln = r.number();
        if r.is_blank() {
            continue;
        }
        let (name, lat, lon, elev) = if fmt == 0 {
            let name = r.text(4, 8).to_string();
            let lat = need(fixed_real(&r, 19, 28, 5), path, ln, "latitude")?;
            let lon = need(fixed_real(&r, 29, 40, 5), path, ln, "longitude")?;
            (name, lat, lon, 0.0)
        } else {
            let (name, rest) = split_station_line(r.line())
                .ok_or_else(|| GrowClustError::parse(path, ln, "no station name"))?;
            let t = items(rest);
            let nval = if fmt == 2 { 3 } else { 2 };
            if t.len() < nval {
                let reason = if fmt == 2 {
                    "format 2 expects name, latitude, longitude, elevation"
                } else {
                    "format 1 expects name, latitude, longitude"
                };
                let hint = if fmt == 2 && t.len() == 2 {
                    " (use format 1 for files without elevation)"
                } else {
                    ""
                };
                return Err(GrowClustError::parse(
                    path,
                    ln,
                    format!("{reason}; got {} fields{hint}", t.len() + 1),
                ));
            }
            let real = |k: usize, what| need(constant(t[k]), path, ln, what);
            let elev = if fmt == 2 { real(2, "elevation")? } else { 0.0 };
            (
                name.to_string(),
                real(0, "latitude")?,
                real(1, "longitude")?,
                elev,
            )
        };
        if name.is_empty() {
            return Err(GrowClustError::parse(path, ln, "empty station name"));
        }
        // Overflowing exponents (e.g. 1D999) parse as infinity.
        if !(lat.is_finite() && lon.is_finite() && elev.is_finite()) {
            return Err(GrowClustError::parse(
                path,
                ln,
                "station coordinates must be finite",
            ));
        }
        if seen.insert(name.clone()) {
            st.name.push(name);
            st.lat.push(lat);
            st.lon.push(lon);
            st.elev.push(elev);
        }
    }
    Ok(st)
}

/// Format a station list in format `fmt` (see [`parse_station_list`]).
/// Names must be non-empty without blanks; format 0 needs at most 5 ASCII
/// characters. Names of one or two characters are written after a `--`
/// network code so that they read back.
pub fn format_station_list(st: &StationList, fmt: i64) -> Result<String> {
    check_format("stlist_fmt", fmt, 2)?;
    let mut s = String::new();
    for k in 0..st.len() {
        let name = &st.name[k];
        // The original reads format 0 by byte columns: names must be ASCII.
        let fixed_ok = name.len() <= 5 && name.is_ascii();
        if name.is_empty() || name.contains(char::is_whitespace) || (fmt == 0 && !fixed_ok) {
            return Err(GrowClustError::input(
                "stations.name",
                k,
                format!(
                    "must be 1-5 ASCII (format 0) or more characters without blanks, got {name:?}"
                ),
            ));
        }
        let name = if name.chars().count() <= 2 {
            format!("-- {name}")
        } else {
            name.clone()
        };
        let field = |x: f64, w: usize, d: usize| f_fit(x, w, d, "station coordinates", k);
        let _ = match fmt {
            0 => {
                let (lat, lon) = (field(st.lat[k], 10, 5)?, field(st.lon[k], 12, 5)?);
                // The original reads (3x, a5, 10x, f10.5, f12.5).
                writeln!(s, "XX {:<5} -- {:<6}{lat}{lon}", st.name[k], "")
            }
            // Formats 1 and 2 are read by tokens.
            1 => {
                let (lat, lon) = (f_sep(st.lat[k], 11, 5), f_sep(st.lon[k], 12, 5));
                writeln!(s, "{name:<6}{lat}{lon}")
            }
            _ => {
                let lat = f_sep(st.lat[k], 11, 5);
                let lon = f_sep(st.lon[k], 12, 5);
                let elev = f_sep(st.elev[k], 10, 1);
                writeln!(s, "{name:<6}{lat}{lon}{elev}")
            }
        };
    }
    Ok(s)
}

/// Differential times as read from a dt.cc file, with event IDs and station
/// names. `dt` is the file's value; its sign convention is
/// [`crate::Config::tdif_fmt`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XcorData {
    /// ID of the first event of each observation's pair.
    pub id1: Vec<i64>,
    /// ID of the second event.
    pub id2: Vec<i64>,
    /// Station name.
    pub station: Vec<String>,
    /// Differential time (s).
    pub dt: Vec<f64>,
    /// Cross-correlation coefficient.
    pub rxcor: Vec<f64>,
    /// Phase (0 = P, 1 = S, [`Phase::index`]; the file's phase letter).
    pub phase: Vec<i64>,
    /// Origin-time correction (s) of each observation's pair line, as
    /// written (0 where the line has none). The original reads and ignores
    /// it; `seis.locate.growclust.io` keeps it for the shared table.
    pub otc: Vec<f64>,
}

/// Differential times resolved to event and station indices (owned).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiffTimeArrays {
    /// First event index.
    pub ev1: Vec<i64>,
    /// Second event index.
    pub ev2: Vec<i64>,
    /// Station index.
    pub station: Vec<i64>,
    /// Phase (0 = P, 1 = S).
    pub phase: Vec<i64>,
    /// Differential time (s).
    pub dt: Vec<f64>,
    /// Weight (correlation coefficient).
    pub rxcor: Vec<f64>,
}

impl DiffTimeArrays {
    fn with_capacity(n: usize) -> Self {
        Self {
            ev1: Vec::with_capacity(n),
            ev2: Vec::with_capacity(n),
            station: Vec::with_capacity(n),
            phase: Vec::with_capacity(n),
            dt: Vec::with_capacity(n),
            rxcor: Vec::with_capacity(n),
        }
    }

    /// Borrowed view for [`crate::relocate`].
    pub fn view(&self) -> DiffTimes<'_> {
        DiffTimes {
            ev1: (&self.ev1[..]).into(),
            ev2: (&self.ev2[..]).into(),
            station: (&self.station[..]).into(),
            phase: (&self.phase[..]).into(),
            dt: (&self.dt[..]).into(),
            rxcor: (&self.rxcor[..]).into(),
        }
    }
}

/// Event IDs and station names to indices.
struct Resolver<'a> {
    events: HashMap<i64, usize>,
    stations: HashMap<&'a str, usize>,
}

impl<'a> Resolver<'a> {
    fn new(events: &EventList, stations: &'a StationList) -> Result<Self> {
        Ok(Self {
            events: events.index()?,
            stations: stations.index(),
        })
    }

    /// Append one observation, resolved, to `out`.
    fn push(&self, o: &XcorObs, out: &mut DiffTimeArrays) -> Result<()> {
        let e1 = *self
            .events
            .get(&o.id1)
            .ok_or(GrowClustError::UnknownEvent(o.id1))?;
        let e2 = *self
            .events
            .get(&o.id2)
            .ok_or(GrowClustError::UnknownEvent(o.id2))?;
        let s = *self
            .stations
            .get(o.station)
            .ok_or_else(|| GrowClustError::UnknownStation(o.station.to_string()))?;
        out.ev1.push(e1 as i64);
        out.ev2.push(e2 as i64);
        out.station.push(s as i64);
        out.phase.push(o.phase);
        out.dt.push(o.dt);
        out.rxcor.push(o.rxcor);
        Ok(())
    }
}

impl XcorData {
    /// Resolve event IDs and station names to indices. With [`parse_xcor`]
    /// this is the in-memory form of [`read_xcor`], kept for data built in
    /// memory, for [`format_xcor`] round trips and as the reference that
    /// tests and the fuzz target compare [`read_xcor`] with.
    pub fn resolve(&self, events: &EventList, stations: &StationList) -> Result<DiffTimeArrays> {
        let r = Resolver::new(events, stations)?;
        let mut out = DiffTimeArrays::with_capacity(self.dt.len());
        for k in 0..self.dt.len() {
            let o = XcorObs {
                id1: self.id1[k],
                id2: self.id2[k],
                station: &self.station[k],
                dt: self.dt[k],
                rxcor: self.rxcor[k],
                phase: self.phase[k],
                otc: self.otc[k],
            };
            r.push(&o, &mut out)?;
        }
        Ok(out)
    }
}

/// One observation line of a dt.cc file.
struct XcorObs<'l> {
    id1: i64,
    id2: i64,
    station: &'l str,
    dt: f64,
    rxcor: f64,
    /// Phase (0 = P, 1 = S).
    phase: i64,
    /// The pair line's origin-time correction (s; 0 where not given).
    otc: f64,
}

/// The line-by-line reader of dt.cc files: `# id1 id2 [otc]` pair lines
/// followed by `sta dt rxcor phase` lines.
#[derive(Default)]
struct XcorScanner {
    pair: Option<(i64, i64, f64)>,
}

impl XcorScanner {
    /// Read line `ln` (1-based): `None` for a blank or pair line.
    fn line<'l>(&mut self, line: &'l str, ln: usize, path: &str) -> Result<Option<XcorObs<'l>>> {
        if line.trim().is_empty() {
            return Ok(None);
        }
        if let Some(rest) = line.strip_prefix('#') {
            let t = items(rest);
            if t.len() < 2 {
                return Err(GrowClustError::parse(
                    path,
                    ln,
                    "pair line needs two event ids",
                ));
            }
            let otc = match t.get(2) {
                Some(v) => need(constant(v), path, ln, "origin-time correction")?,
                None => 0.0,
            };
            self.pair = Some((
                need(parse_int(t[0]), path, ln, "event id")?,
                need(parse_int(t[1]), path, ln, "event id")?,
                otc,
            ));
            return Ok(None);
        }
        let (id1, id2, otc) = self.pair.ok_or_else(|| {
            GrowClustError::parse(path, ln, "observation before the first pair line")
        })?;
        let t = items(line);
        if t.len() < 4 {
            return Err(GrowClustError::parse(
                path,
                ln,
                "expected station, dt, rxcor and phase",
            ));
        }
        let dt = need(constant(t[1]), path, ln, "differential time")?;
        let rxcor = need(constant(t[2]), path, ln, "correlation")?;
        let phase = if t[3].starts_with(['S', 's']) {
            Phase::S
        } else {
            Phase::P
        }
        .index();
        Ok(Some(XcorObs {
            id1,
            id2,
            station: t[0],
            dt,
            rxcor,
            phase,
            otc,
        }))
    }
}

/// Parse a dt.cc file: `# id1 id2 [otc]` pair lines followed by
/// `sta dt rxcor phase` lines. Phases other than `S`/`s` are P, as in the
/// original. The driver reads dt.cc with [`read_xcor`] instead; see
/// [`XcorData::resolve`] for the uses of this form.
pub fn parse_xcor(text: &str, path: &str) -> Result<XcorData> {
    let mut x = XcorData::default();
    let mut scan = XcorScanner::default();
    for r in records(text) {
        if let Some(o) = scan.line(r.line(), r.number(), path)? {
            x.id1.push(o.id1);
            x.id2.push(o.id2);
            x.station.push(o.station.to_string());
            x.dt.push(o.dt);
            x.rxcor.push(o.rxcor);
            x.phase.push(o.phase);
            x.otc.push(o.otc);
        }
    }
    Ok(x)
}

/// [`parse_xcor`] then [`XcorData::resolve`] in one pass over `reader`,
/// without holding the file or the station names in memory (a file with
/// lone CR line endings is held whole). The bytes are decoded as by
/// [`super::read_text`]. Errors are those of reading the
/// whole text and then the two steps: a read error, else the first parse
/// error, else the first resolution error. `path` names the file in all
/// errors.
pub fn read_xcor(
    reader: impl std::io::BufRead,
    path: &str,
    events: &EventList,
    stations: &StationList,
) -> Result<DiffTimeArrays> {
    scan_xcor(reader, std::path::Path::new(path), path, events, stations)?
}

/// [`read_xcor`] with the read and parse errors (outer) apart from the
/// resolution errors (inner). Read errors name `file`, parse errors `name`.
pub(super) fn scan_xcor(
    mut reader: impl std::io::BufRead,
    file: &std::path::Path,
    name: &str,
    events: &EventList,
    stations: &StationList,
) -> Result<Result<DiffTimeArrays>> {
    // Read errors take precedence over parse errors, which take precedence
    // over resolution errors: after a parse error the rest is only read.
    let resolver = Resolver::new(events, stations);
    let mut unresolved: Option<GrowClustError> = None;
    let mut unparsed: Option<GrowClustError> = None;
    let mut out = DiffTimeArrays::default();
    let mut scan = XcorScanner::default();
    let mut buf = Vec::new();
    let mut ln = 0;
    loop {
        buf.clear();
        // (a piece ends at a \n, so it never splits a \r\n)
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|e| GrowClustError::io(file, e))?;
        if n == 0 {
            break;
        }
        if unparsed.is_some() {
            continue;
        }
        let bytes = match buf.strip_prefix(BOM) {
            Some(rest) if ln == 0 => rest,
            _ => &buf,
        };
        for line in lines(&String::from_utf8_lossy(bytes)) {
            ln += 1;
            match scan.line(line, ln, name) {
                Err(e) => {
                    unparsed = Some(e);
                    break;
                }
                Ok(Some(o)) => {
                    if let (Ok(r), None) = (&resolver, &unresolved)
                        && let Err(e) = r.push(&o, &mut out)
                    {
                        unresolved = Some(e);
                    }
                }
                Ok(None) => {}
            }
        }
    }
    if let Some(e) = unparsed {
        return Err(e);
    }
    Ok(match (resolver, unresolved) {
        (Err(e), _) | (Ok(_), Some(e)) => Err(e),
        (Ok(_), None) => Ok(out),
    })
}

/// Format differential times as dt.cc. Consecutive observations of the
/// same pair and origin-time correction share a pair line.
pub fn format_xcor(x: &XcorData) -> String {
    let mut s = String::new();
    let mut last = None;
    for k in 0..x.dt.len() {
        let key = (x.id1[k], x.id2[k], x.otc[k].to_bits());
        if last != Some(key) {
            let _ = writeln!(s, "# {:>9} {:>9} {:?}", key.0, key.1, x.otc[k]);
            last = Some(key);
        }
        let ph = if x.phase[k] == Phase::S.index() {
            'S'
        } else {
            'P'
        };
        // (a `#` in the first column would make it a pair line)
        if x.station[k].starts_with('#') {
            s.push(' ');
        }
        let _ = writeln!(s, "{:>7} {:?} {:?} {ph}", x.station[k], x.dt[k], x.rxcor[k]);
    }
    s
}

/// A velocity model file (owned columns).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VelocityModelData {
    /// Depth (or radius) (km).
    pub depth: Vec<f64>,
    /// Vp (km/s).
    pub vp: Vec<f64>,
    /// Vs (km/s), 0 to derive from Vp.
    pub vs: Vec<f64>,
}

impl VelocityModelData {
    /// Borrowed view.
    pub fn view(&self) -> VelocityModel<'_> {
        VelocityModel::from_slices(&self.depth, &self.vp, &self.vs)
    }
}

/// Parse a velocity model: one `depth vp vs` line per point.
pub fn parse_velocity_model(text: &str, path: &str) -> Result<VelocityModelData> {
    let mut m = VelocityModelData::default();
    for r in records(text) {
        let ln = r.number();
        if r.is_blank() {
            continue;
        }
        let t = items(r.line());
        if t.len() < 3 {
            return Err(GrowClustError::parse(path, ln, "expected depth, vp and vs"));
        }
        let v: Vec<f64> = t[..3]
            .iter()
            .map(|s| need(constant(s), path, ln, "velocity model value"))
            .collect::<Result<_>>()?;
        m.depth.push(v[0]);
        m.vp.push(v[1]);
        m.vs.push(v[2]);
    }
    Ok(m)
}

/// Format a velocity model.
pub fn format_velocity_model(m: &VelocityModelData) -> String {
    let mut s = String::new();
    for k in 0..m.depth.len() {
        let _ = writeln!(s, "{:?} {:?} {:?}", m.depth[k], m.vp[k], m.vs[k]);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::epoch_seconds;

    fn fixture(name: &str) -> String {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/small/IN/");
        std::fs::read_to_string(format!("{dir}{name}")).unwrap()
    }

    fn events() -> EventList {
        let mut e = EventList::default();
        e.push(
            956586,
            epoch_seconds(2012, 10, 13, 5, 53, 3.92),
            39.66333,
            -119.688,
            7.5,
            0.01,
        );
        e.push(
            17,
            epoch_seconds(2013, 1, 2, 23, 0, 59.125),
            -12.5,
            170.25,
            0.0,
            -0.5,
        );
        e
    }

    fn close(a: &EventList, b: &EventList) {
        assert_eq!(a.id, b.id);
        for k in 0..a.len() {
            assert!((a.time[k] - b.time[k]).abs() < 1e-3);
            assert!((a.lat[k] - b.lat[k]).abs() < 1e-5);
            assert!((a.lon[k] - b.lon[k]).abs() < 1e-5);
            assert!((a.depth[k] - b.depth[k]).abs() < 1e-3);
            assert!((a.mag[k] - b.mag[k]).abs() < 1e-2);
        }
    }

    #[test]
    fn event_formats_round_trip() {
        let e = events();
        for fmt in 0..=3 {
            let text = format_event_list(&e, fmt).unwrap();
            let back = parse_event_list(&text, fmt, "x").unwrap();
            close(&e, &back);
        }
        assert!(format_event_list(&e, 4).is_err());
        assert!(parse_event_list("", 9, "x").is_err());
        assert_eq!(e.view().len(), 2);
        assert!(!e.is_empty());
        // IDs must fit the file's field
        let mut wide = events();
        wide.id[1] = 1_000_000_000;
        assert!(format_event_list(&wide, 0).is_err());
        assert!(format_event_list(&wide, 1).is_ok());
        wide.id[1] = 10_000_000_000;
        for fmt in 1..=3 {
            assert!(format_event_list(&wide, fmt).is_err());
        }
    }

    #[test]
    fn example_event_list() {
        let e = parse_event_list(&fixture("evlist.txt"), 1, "evlist").unwrap();
        assert_eq!(e.len(), 251);
        assert_eq!(e.id[0], 956586);
        assert_eq!(e.lat[0], 39.66333);
        assert_eq!(e.index().unwrap()[&e.id[1]], 1);
    }

    #[test]
    fn event_list_errors() {
        assert!(parse_event_list("2012 10 13 5 53 3.9 39.6\n", 1, "x").is_err());
        assert!(parse_event_list("2012 10 13 5 53 3.9 39.6 -119 7 0 0 0 0 abc\n", 1, "x").is_err());
        assert!(parse_event_list(&format!("{:10}xxxxxxxxx\n", ""), 0, "x").is_err());
        // years outside 0-9999 (the original's i4) and huge fields
        for bad in [
            "99999999999999999 10 13 5 53 3.9 39.6 -119 7 0 0 0 0 1\n",
            "-5 10 13 5 53 3.9 39.6 -119 7 0 0 0 0 1\n",
            "2012 10 9999999999 5 53 3.9 39.6 -119 7 0 0 0 0 1\n",
        ] {
            assert!(parse_event_list(bad, 1, "x").is_err(), "{bad}");
        }
        let fixed = format_event_list(&events(), 0)
            .unwrap()
            .replace("2012", "-012");
        assert!(parse_event_list(&fixed, 0, "x").is_err());
        // A blank fixed-column line reads as year 0, month 0, day 0, which
        // normalizes to year -1 and could not be written back (found by
        // fuzz/growclust inputs).
        assert!(parse_event_list("\u{FFFD}\n", 0, "x").is_err());
        // Values too wide for their fields are errors, not asterisks that
        // do not read back (found by fuzz/growclust inputs).
        let mut e = events();
        e.mag[0] = 1e7;
        let err = format_event_list(&e, 0).unwrap_err().to_string();
        assert!(err.contains("must fit an f5.2 field"), "{err}");
        e.depth[1] = -1e9;
        e.id[0] = 1_234_567_890;
        for fmt in 1..=3 {
            // Token formats keep every value and ID separated.
            let text = format_event_list(&e, fmt).unwrap();
            let back = parse_event_list(&text, fmt, "x").unwrap();
            assert_eq!(
                (back.mag[0], back.depth[1], back.id[0]),
                (1e7, -1e9, 1_234_567_890)
            );
            assert_eq!(format_event_list(&back, fmt).unwrap(), text);
        }
        // Non-finite values are rejected (found by fuzz/growclust inputs).
        for bad in ["1D999", "inf", "nan"] {
            let line = format!("2012 10 13 5 53 3.9 {bad} -119 7 0 0 0 0 1\n");
            assert!(parse_event_list(&line, 1, "x").is_err(), "{bad}");
        }
        let fixed = format_event_list(&events(), 0).unwrap();
        let line = fixed.lines().next().unwrap();
        let broken = format!("{}{:>9}{}\n", &line[..55], "1D999", &line[64..]);
        let err = parse_event_list(&broken, 0, "x").unwrap_err().to_string();
        assert!(err.contains("latitude"), "{err}");
        let mut e = events();
        e.id[1] = e.id[0];
        assert!(e.index().is_err());
    }

    /// The network code's columns are characters.
    #[test]
    fn network_columns() {
        for line in [
            "ÉX 123 40.0 -120.0",
            "XX 123 40.0 -120.0",
            "123 40.0 -120.0",
        ] {
            let st = parse_station_list(line, 1, "x").unwrap();
            assert_eq!(
                (&st.name[0][..], st.lat[0], st.lon[0]),
                ("123", 40.0, -120.0)
            );
        }
        let st = StationList {
            name: vec!["ÉX".into(), "ÉXZ".into()],
            lat: vec![40.0; 2],
            lon: vec![-120.0; 2],
            elev: vec![0.0; 2],
        };
        let text = format_station_list(&st, 1).unwrap();
        assert_eq!(parse_station_list(&text, 1, "x").unwrap(), st);
    }

    #[test]
    fn station_formats() {
        let st = StationList {
            name: vec!["PAH".into(), "SRV2".into()],
            lat: vec![39.7106, 39.6533],
            lon: vec![-119.3854, -120.3432],
            elev: vec![1200.0, 0.0],
        };
        for fmt in 0..=2 {
            let back =
                parse_station_list(&format_station_list(&st, fmt).unwrap(), fmt, "x").unwrap();
            assert_eq!(back.name, st.name);
            assert_eq!(back.lat, st.lat);
            assert_eq!(back.lon, st.lon);
            if fmt == 2 {
                assert_eq!(back.elev, st.elev);
            }
        }
        // network prefix, duplicates, blank lines
        let s = parse_station_list("NN PAH 39.7 -119.4\n\nPAH 1 2\nSRV2 39.6 -120.3\n", 1, "x")
            .unwrap();
        assert_eq!(s.name, vec!["PAH", "SRV2"]);
        assert_eq!(s.lat[0], 39.7);
        assert_eq!(s.index()["SRV2"], 1);
        assert_eq!(s.view().len(), 2);
        assert!(!s.is_empty());
        // the original's column rule: numeric names after a network code,
        // short names after a leading blank
        let s = parse_station_list("NN 001 39.7 -119.4 1000\n AB 39.6 -120.3 5\n", 2, "x").unwrap();
        assert_eq!(s.name, vec!["001", "AB"]);
        assert_eq!((s.lat[0], s.elev[0], s.elev[1]), (39.7, 1000.0, 5.0));
        // without the leading blank a two-character name is a network code
        assert!(parse_station_list("AB 39.6 -120.3\n", 1, "x").is_err());
        assert!(parse_station_list("NN  PAH 39.7 -119.4\n", 1, "x").is_err());
        assert!(parse_station_list("NN \n", 1, "x").is_err());
        let err = |text, fmt| parse_station_list(text, fmt, "x").unwrap_err().to_string();
        assert!(
            err("PAH 39.7\n", 1)
                .ends_with("x:1: format 1 expects name, latitude, longitude; got 2 fields")
        );
        assert!(err("PAH 39.7106 -119.3854\n", 2).ends_with(
            "x:1: format 2 expects name, latitude, longitude, elevation; got 3 fields \
             (use format 1 for files without elevation)"
        ));
        assert!(err("PAH 39.7\n", 2).ends_with("elevation; got 2 fields"));
        assert!(parse_station_list("PAH 39.7 abc\n", 1, "x").is_err());
        assert!(parse_station_list("XX       -- abc     39.71060  -119.38540\n", 0, "x").is_err());
        assert!(parse_station_list("XX       --         39.71060  -119.38540\n", 0, "x").is_err());
        assert!(parse_station_list("", 3, "x").is_err());
        let names = |n: &[&str]| StationList {
            name: n.iter().map(|s| s.to_string()).collect(),
            lat: vec![1.0; n.len()],
            lon: vec![2.0; n.len()],
            elev: vec![3.0; n.len()],
        };
        // The original's format 0 columns are bytes (found by
        // fuzz/growclust inputs)...
        assert!(format_station_list(&names(&["\u{FFFD}I"]), 0).is_err());
        assert!(format_station_list(&names(&["\u{FFFD}I"]), 1).is_ok());
        // ...and read here as characters: one byte that is not UTF-8
        // (decoded as U+FFFD) is one column, as in the original.
        let card = |name: &str, lat: &str, lon: &str| format!("{name:18}{lat:>10}{lon:>12}\n");
        let latin = card("XX \u{FFFD}AB", "39.71060", "-119.38540");
        let st = parse_station_list(&latin, 0, "x").unwrap();
        assert_eq!(st.name, ["\u{FFFD}AB"]);
        assert_eq!((st.lat[0], st.lon[0]), (39.7106, -119.3854));
        // Implied decimals count before an exponent too, as in gfortran:
        // 3971D3 in an f10.5 field is 39.71.
        let st = parse_station_list(&card("XX PAH", "3971D3", "-119.4"), 0, "x").unwrap();
        assert_eq!((st.lat[0], st.lon[0]), (39.71, -119.4));
        let long = names(&["TOOLONG"]);
        assert!(format_station_list(&long, 0).is_err());
        assert!(format_station_list(&long, 1).is_ok());
        assert!(format_station_list(&long, 3).is_err());
        assert!(format_station_list(&names(&[""]), 1).is_err());
        assert!(format_station_list(&names(&["A B"]), 2).is_err());
        // Values too wide for their fixed field (found by fuzzing: format 0
        // reads columns 18-27 as 3333333333, i.e. 33333.33333 degrees).
        let parsed =
            parse_station_list("\t.3333333333333333333333333333333333333333\n", 0, "x").unwrap();
        assert_eq!(parsed.lat, vec![33333.33333]);
        assert!(format_station_list(&parsed, 0).is_err());
        // Non-finite coordinates, from overflow or inf/nan tokens (found by
        // fuzz/growclust inputs).
        for (fmt, bad, why) in [
            (
                0,
                format!("{:18}{:10}{:12}\n", "XX ABCDE", "1D999", "1.0"),
                "latitude",
            ),
            (1, "PAH nan -119.4\n".to_string(), "finite"),
            (2, "PAH 39.7 -119.4 inf\n".to_string(), "finite"),
        ] {
            let err = parse_station_list(&bad, fmt, "x").unwrap_err().to_string();
            assert!(err.contains(why), "{bad:?}: {err}");
        }
        // Columns of (3x, a5, 10x, f10.5, f12.5): a longitude that fills its
        // field reads back (found by fuzz/growclust inputs).
        let mut full = names(&["555;5"]);
        full.lon[0] = 555555.55555;
        let text = format_station_list(&full, 0).unwrap();
        assert_eq!(text, "XX 555;5 --          1.00000555555.55555\n");
        assert_eq!(parse_station_list(&text, 0, "x").unwrap().lon, full.lon);
        // Token formats write wide values in full after a blank, including
        // values that exactly fill their field (355526.00000 in f12.5).
        let mut wide = names(&["\u{0}"]);
        wide.lon[0] = 355526.0;
        wide.elev[0] = 1e12;
        for fmt in 1..=2 {
            let text = format_station_list(&wide, fmt).unwrap();
            let back = parse_station_list(&text, fmt, "x").unwrap();
            assert_eq!(format_station_list(&back, fmt).unwrap(), text);
            assert_eq!(back.lon, wide.lon);
        }
        let short = names(&["A", "BC", "001"]);
        for fmt in 0..=2 {
            let text = format_station_list(&short, fmt).unwrap();
            assert_eq!(
                parse_station_list(&text, fmt, "x").unwrap().name,
                short.name
            );
        }
    }

    #[test]
    fn xcor_round_trip_and_resolution() {
        let text = "#   956586   17  0.025\n    PAH -0.05600 0.9300 P\n   SRV2 0.1 0.5 s\n\n# 17 956586\nPAH 0.2 0.8 S\n";
        let x = parse_xcor(text, "x").unwrap();
        // the file's values as they are (the sign convention is a config)
        assert_eq!(x.dt, vec![-0.056, 0.1, 0.2]);
        assert_eq!(x.phase, vec![0, 1, 1]);
        // the pair line's correction, 0 where it has none
        assert_eq!(x.otc, vec![0.025, 0.025, 0.0]);
        assert_eq!(x.id1, vec![956586, 956586, 17]);
        let back = parse_xcor(&format_xcor(&x), "x").unwrap();
        assert_eq!(back, x);
        // a correction that changes within a pair starts a new pair line
        let mut z = x.clone();
        z.otc[1] = 0.5;
        assert_eq!(format_xcor(&z).matches('#').count(), 3);
        assert_eq!(parse_xcor(&format_xcor(&z), "x").unwrap(), z);
        // a long station code that starts with a # does not become a pair line
        z.station[1] = "#STATION".into();
        assert_eq!(parse_xcor(&format_xcor(&z), "x").unwrap(), z);
        let st = parse_station_list("PAH 39.7 -119.4\nSRV2 39.6 -120.3\n", 1, "x").unwrap();
        let d = x.resolve(&events(), &st).unwrap();
        assert_eq!(d.ev1, vec![0, 0, 1]);
        assert_eq!(d.station, vec![0, 1, 0]);
        assert_eq!(d.view().len(), 3);
        let missing = parse_station_list("PAH 39.7 -119.4\n", 1, "x").unwrap();
        assert!(matches!(
            x.resolve(&events(), &missing),
            Err(GrowClustError::UnknownStation(_))
        ));
        let mut y = x.clone();
        y.id2[0] = 5;
        assert!(matches!(
            y.resolve(&events(), &st),
            Err(GrowClustError::UnknownEvent(5))
        ));
        for bad in [
            "PAH 0.1 0.5 P\n",
            "# 1\n",
            "# 1 x\n",
            "# 1 2\nPAH 0.1 0.5\n",
            "# 1 2\nPAH x 0.5 P\n",
            "# 1 2 x\nPAH 0.1 0.5 P\n",
        ] {
            assert!(parse_xcor(bad, "x").is_err(), "{bad}");
        }
    }

    #[test]
    fn streamed_xcor_matches_parse_and_resolve() {
        let st = parse_station_list("PAH 39.7 -119.4\nSRV2 39.6 -120.3\n", 1, "x").unwrap();
        let both = |text: &[u8], ev: &EventList| {
            let lossy = String::from_utf8_lossy(text.strip_prefix(BOM).unwrap_or(text));
            let two = parse_xcor(&lossy, "x").and_then(|x| x.resolve(ev, &st));
            let one = read_xcor(text, "x", ev, &st);
            assert_eq!(format!("{one:?}"), format!("{two:?}"), "{lossy:?}");
        };
        let mut dup = events();
        dup.id[1] = dup.id[0];
        let good: &[u8] = b"#   956586   17  0.000\r\n    PAH -0.05600 0.9300 P\r\n   SRV2 0.1 0.5 s\n\n# 17 956586\nPAH 0.2 0.8 S";
        for text in [
            good,
            b"",
            b"# 17 956586\nPAH 0.2 0.8 S\r",
            // lone CR line endings, a byte order mark and an error in line 3
            b"# 17 956586\rPAH 0.2 0.8 S\r\r\nSRV2 0.1 0.5 s\r",
            b"\xEF\xBB\xBF# 17 956586\nPAH 0.2 0.8 S\n",
            b"# 17 956586\rPAH 0.2 0.8 S\rPAH x 0.8 S\rPAH",
            // invalid UTF-8 in a station name: an unknown station
            b"# 17 956586\nPA\xffH 0.2 0.8 S\n",
            // an unknown event, then a parse error: the parse error wins
            b"# 17 5\nPAH 0.2 0.8 S\n# 1\n",
            b"# 17 5\nPAH 0.2 0.8 S\nXYZ 0.2 0.8 S\n",
            b"# 17 956586\nXYZ 0.2 0.8 S\n# 17 5\nPAH 0.2 0.8 S\n",
        ] {
            both(text, &events());
            // duplicate event ids come after parse errors, before unknown ones
            both(text, &dup);
        }
        // what the file holds, whatever its line endings
        let n = |text: &[u8]| read_xcor(text, "x", &events(), &st).map(|d| d.dt.len());
        assert_eq!(n(good).unwrap(), 3);
        let cr = String::from_utf8_lossy(good)
            .replace("\r\n", "\n")
            .replace('\n', "\r");
        assert_eq!(n(cr.as_bytes()).unwrap(), 3);
        let err = n(b"# 17 956586\rPAH 0.2 0.8 S\rPAH x 0.8 S\r").unwrap_err();
        assert!(err.to_string().contains("x:3"), "{err}");
    }

    /// A read error after a bad line is reported, as when the file is read
    /// whole before it is parsed.
    #[test]
    fn streamed_xcor_read_error_beats_parse_error() {
        struct Fail;
        impl std::io::Read for Fail {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk"))
            }
        }
        let st = parse_station_list("PAH 39.7 -119.4\n", 1, "x").unwrap();
        let reader = std::io::BufReader::new(std::io::Read::chain(&b"# 1\n"[..], Fail));
        match read_xcor(reader, "dt.cc", &events(), &st) {
            Err(GrowClustError::Io { path, .. }) => assert_eq!(path, std::path::Path::new("dt.cc")),
            r => panic!("{r:?}"),
        }
        // without the read error, the parse error
        let err = read_xcor(&b"# 1\n"[..], "dt.cc", &events(), &st).unwrap_err();
        assert!(
            matches!(err, GrowClustError::Parse { line: 1, .. }),
            "{err}"
        );
    }

    #[test]
    fn velocity_model_round_trip() {
        let m = parse_velocity_model(&fixture("vzmodel.txt"), "vz").unwrap();
        assert_eq!(m.depth.len(), 18);
        assert_eq!(m.vp[2], 4.5);
        assert_eq!(
            parse_velocity_model(&format_velocity_model(&m), "vz").unwrap(),
            m
        );
        assert_eq!(m.view().vs.len(), 18);
        assert!(parse_velocity_model("0 3\n", "vz").is_err());
        assert!(parse_velocity_model("0 3 x\n", "vz").is_err());
    }
}
