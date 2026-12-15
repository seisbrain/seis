//! Readers of HASH v1.2's own input files, the formats of its sample
//! drivers (``vendor/hash``):
//!
//! | File (example) | Read by | Function |
//! |---|---|---|
//! | phase cards with rays (`north1.phase`) | hash_driver1 | [`parse_fpfit_phase`] |
//! | phase cards (`north2.phase`) | hash_driver2, hash_driver3 | [`parse_scedc_phase`] |
//! | amplitudes (`north3.amp`) | hash_driver3 | [`parse_amplitudes`] |
//! | S/P ratio corrections (`north3.statcor`) | GET_COR (`station_subs.f`) | [`parse_corrections`] |
//! | polarity reversals (`scsn.reverse`) | CHECK_POL (`station_subs.f`) | [`parse_reversals`] |
//! | stations (`scsn.stations`) | GETSTAT_TRI (`station_subs.f`) | [`parse_stations`] |
//! | stations, 5-character codes (`scsn.stations_5char`) | GETSTAT_SCSN (`station_subs_5char.f`) | [`parse_stations_5char`] |
//! | velocity profile (`vz.socal`) | MK_TABLE (`vel_subs.f`) | [`parse_velocity`] |
//!
//! Columns (1-based, inclusive) are those of the Fortran FORMAT statements,
//! which differ from the manual's tables in places; GET_COR's statement
//! reads one column left of its own comment and of `north3.statcor`, whose
//! columns are read instead (PORTING.md, deviation 17). Numbers read as
//! Fortran reads them from a file (``BLANK='NULL'``): blanks are ignored,
//! an ``Fw.d`` field without a decimal point has ``d`` implied decimals
//! (``1550`` in ``f4.2`` is 15.50), and an exponent (``E``, ``D`` or a
//! bare sign) is allowed. A blank measurement is NaN (HASH reads it as 0),
//! but blank parts of an origin time, latitude or longitude, and a blank
//! FPFIT weight, are 0, as in HASH. Text fields are trimmed. Values that
//! are not numbers, not finite, or not a date are a [`HashError::Format`]
//! naming the line; nothing panics.
//!
//! An event line is followed by its cards up to a card whose station
//! field is blank (the trailer, which also ends at the end of the text);
//! blank lines where an event line is expected are skipped. Free-format
//! (list-directed) lines are split at blanks and commas.

use aseis_core::text::lines;
use aseis_core::time::checked_days_from_civil;

use crate::error::HashError;

const NS_PER_S: i128 = 1_000_000_000;

/// Missing time (``NaT`` in numpy's ``datetime64[ns]``).
pub const NAT: i64 = i64::MIN;

/// A line of a file, with its 1-based number.
struct Line<'a> {
    text: &'a str,
    ascii: bool,
    number: usize,
}

impl<'a> Line<'a> {
    fn new(text: &'a str, number: usize) -> Self {
        Self {
            text,
            ascii: text.is_ascii(),
            number,
        }
    }

    /// Characters in columns `a..=b`; a short line has fewer.
    fn raw(&self, a: usize, b: usize) -> &'a str {
        let (lo, hi) = if self.ascii {
            (a - 1, b)
        } else {
            let mut at = self.text.char_indices().map(|(i, _)| i).skip(a - 1);
            let lo = at.next().unwrap_or(self.text.len());
            let hi = at.nth(b - a).unwrap_or(self.text.len());
            (lo, hi)
        };
        let n = self.text.len();
        &self.text[lo.min(n)..hi.min(n)]
    }

    /// Text in columns `a..=b`, trimmed.
    fn text(&self, a: usize, b: usize) -> String {
        self.raw(a, b).trim().to_string()
    }

    /// The character in column `a` (a blank past the end).
    fn char(&self, a: usize) -> char {
        self.raw(a, a).chars().next().unwrap_or(' ')
    }

    fn is_blank(&self) -> bool {
        self.text.trim().is_empty()
    }

    fn error(&self, reason: impl Into<String>) -> HashError {
        HashError::Format {
            line: self.number,
            reason: reason.into(),
        }
    }

    fn bad(&self, a: usize, b: usize, what: &str) -> HashError {
        self.error(format!(
            "columns {a}-{b} ({what}): {:?} is not a number",
            self.raw(a, b)
        ))
    }

    /// Integer (``Iw``) in columns `a..=b`; None if blank.
    fn int(&self, a: usize, b: usize, what: &str) -> Result<Option<i64>, HashError> {
        integer(self.raw(a, b)).map_err(|()| self.bad(a, b, what))
    }

    /// Real (``Fw.d``) in columns `a..=b`; None if blank.
    fn real(&self, a: usize, b: usize, d: i32, what: &str) -> Result<Option<f64>, HashError> {
        real(self.raw(a, b), d).map_err(|()| self.bad(a, b, what))
    }

    /// A real in columns `a..=b`, NaN if blank.
    fn value(&self, a: usize, b: usize, d: i32, what: &str) -> Result<f64, HashError> {
        Ok(self.real(a, b, d, what)?.unwrap_or(f64::NAN))
    }

    /// An integer in columns `a..=b` as a real, NaN if blank.
    fn int_value(&self, a: usize, b: usize, what: &str) -> Result<f64, HashError> {
        Ok(self.int(a, b, what)?.map_or(f64::NAN, |v| v as f64))
    }

    /// The free-format (list-directed) items of the line.
    fn items(&self) -> Vec<&'a str> {
        self.text
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .collect()
    }
}

/// The lines of `text` with their numbers.
fn numbered(text: &str) -> impl Iterator<Item = Line<'_>> {
    lines(text).enumerate().map(|(i, l)| Line::new(l, i + 1))
}

/// The field without blanks (Fortran ignores them in numbers).
fn squeeze(field: &str) -> String {
    field.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Fortran ``Iw``: an optional sign and digits; blank is None.
fn integer(field: &str) -> Result<Option<i64>, ()> {
    let s = squeeze(field);
    if s.is_empty() {
        return Ok(None);
    }
    let digits = s.strip_prefix(['+', '-']).unwrap_or(&s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    s.parse().map(Some).map_err(drop)
}

/// Fortran ``Fw.d``: an optional sign, digits with at most one decimal
/// point, and an optional exponent (``E``, ``D`` or a bare sign, then
/// digits); without a decimal point the last `d` digits are decimals.
/// Blank is None; a value that is not finite is an error.
fn real(field: &str, d: i32) -> Result<Option<f64>, ()> {
    let s = squeeze(field);
    if s.is_empty() {
        return Ok(None);
    }
    let b = s.as_bytes();
    let mut i = usize::from(matches!(b[0], b'+' | b'-'));
    let negative = b[0] == b'-';
    let mut digits = String::new();
    let mut point = None;
    while i < b.len() {
        match b[i] {
            c @ b'0'..=b'9' => digits.push(char::from(c)),
            b'.' if point.is_none() => point = Some(digits.len()),
            _ => break,
        }
        i += 1;
    }
    if digits.is_empty() {
        return Err(());
    }
    let mut exponent = 0i64;
    if i < b.len() {
        if matches!(b[i], b'E' | b'e' | b'D' | b'd') {
            i += 1;
        }
        let rest = &s[i..];
        let body = rest.strip_prefix(['+', '-']).unwrap_or(rest);
        if body.is_empty() || body.len() > 9 || !body.bytes().all(|c| c.is_ascii_digit()) {
            return Err(());
        }
        exponent = rest.parse().map_err(drop)?;
    }
    let scale = match point {
        Some(p) => exponent - (digits.len() - p) as i64,
        None => exponent - i64::from(d),
    };
    let sign = if negative { "-" } else { "" };
    let v: f64 = format!("{sign}{digits}e{scale}").parse().map_err(drop)?;
    if v.is_finite() { Ok(Some(v)) } else { Err(()) }
}

/// A free-format real (one item of a list-directed read).
fn item(line: &Line, item: &str, what: &str) -> Result<f64, HashError> {
    real(item, 0)
        .ok()
        .flatten()
        .ok_or_else(|| line.error(format!("{what}: {item:?} is not a number")))
}

/// Nanoseconds since 1970-01-01 of a civil date and time of day; the
/// hour, minute and second are added as given (a second of 60 or more
/// carries over).
fn epoch_ns(
    line: &Line,
    date: (i64, i64, i64),
    hour: i64,
    minute: i64,
    second: f64,
) -> Result<i64, HashError> {
    let (year, month, day) = date;
    let days = checked_days_from_civil(year, month, day)
        .map_err(|e| line.error(format!("origin time: {e}")))?;
    let fraction = (second * 1e9).round();
    if fraction.abs() >= 1e18 {
        return Err(line.error(format!("origin time: second {second} out of range")));
    }
    let ns = (i128::from(days) * 86_400 + i128::from(hour) * 3_600 + i128::from(minute) * 60)
        * NS_PER_S
        + fraction as i128;
    i64::try_from(ns)
        .ok()
        .filter(|&t| t != NAT)
        .ok_or_else(|| line.error("origin time out of range"))
}

/// A ``YYYYMMDD`` date (``i8``) as nanoseconds since 1970-01-01, the day's
/// start; blank or 0 is [`NAT`] (an open end).
fn date_ns(line: &Line, a: usize, b: usize, what: &str) -> Result<i64, HashError> {
    let v = line.int(a, b, what)?.unwrap_or(0);
    if v == 0 {
        return Ok(NAT);
    }
    if v < 0 {
        return Err(line.error(format!("{what}: {v} is not a date (YYYYMMDD)")));
    }
    let days = checked_days_from_civil(v / 10_000, v / 100 % 100, v % 100)
        .map_err(|e| line.error(format!("{what}: {v} is not a date (YYYYMMDD): {e}")))?;
    i64::try_from(i128::from(days) * 86_400 * NS_PER_S)
        .ok()
        .filter(|&t| t != NAT)
        .ok_or_else(|| line.error(format!("{what}: {v} is out of range")))
}

/// Degrees and minutes as signed degrees; `flip` is the hemisphere
/// letter that negates the default (`S` for latitudes, north by default;
/// `E` for longitudes, west by default, which HASH stores negated).
fn degrees(
    line: &Line,
    deg: (usize, usize),
    hemisphere: usize,
    minutes: (usize, usize, i32),
    flip: char,
    what: &str,
) -> Result<f64, HashError> {
    let d = line.int(deg.0, deg.1, what)?.unwrap_or(0) as f64;
    let m = line
        .real(minutes.0, minutes.1, minutes.2, what)?
        .unwrap_or(0.0);
    let v = d + m / 60.0;
    let flipped = line.char(hemisphere) == flip;
    Ok(match (flip, flipped) {
        ('S', true) | ('E', false) => -v,
        _ => v,
    })
}

/// Polarity code of a first-motion letter: +1 for ``U``, ``u``, ``+``,
/// -1 for ``D``, ``d``, ``-``, 0 otherwise (not used by HASH).
fn polarity(c: char) -> i64 {
    match c {
        'U' | 'u' | '+' => 1,
        'D' | 'd' | '-' => -1,
        _ => 0,
    }
}

/// Onset codes of [`PhaseCards::onset`].
pub const IMPULSIVE: i64 = 1;
/// See [`IMPULSIVE`].
pub const EMERGENT: i64 = 2;

/// The events of a phase file, one per event line, in file order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseEvents {
    /// Event id (columns 123-138 in FPFIT cards, 150-165 in SCEDC ones).
    pub event_id: Vec<String>,
    /// Origin time, nanoseconds since 1970-01-01 (UTC).
    pub time: Vec<i64>,
    /// Degrees, north positive.
    pub latitude: Vec<f64>,
    /// Degrees, east positive (the files give west longitudes by default).
    pub longitude: Vec<f64>,
    /// Source depth, km.
    pub depth: Vec<f64>,
    pub magnitude: Vec<f64>,
    /// Horizontal location uncertainty, km.
    pub horizontal_uncertainty: Vec<f64>,
    /// Vertical location uncertainty, km.
    pub vertical_uncertainty: Vec<f64>,
}

/// The polarity cards of a phase file, in file order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseCards {
    /// Row of the card's event in [`PhaseEvents`].
    pub event: Vec<i64>,
    pub station: Vec<String>,
    /// SCEDC cards only (empty in FPFIT ones).
    pub network: Vec<String>,
    /// SCEDC cards only.
    pub channel: Vec<String>,
    /// [`IMPULSIVE`], [`EMERGENT`] or 0 (not given). SCEDC: the onset
    /// letter (``I``/``i``, ``E``/``e``); FPFIT: weight 0 impulsive, 1
    /// emergent, others 0 (hash_driver1 skips weights above 1).
    pub onset: Vec<i64>,
    /// +1 (up), -1 (down) or 0 (another letter, which HASH skips).
    pub polarity: Vec<i64>,
    /// FPFIT only: the quality digit (column 8; 0 best).
    pub weight: Vec<i64>,
    /// FPFIT only: epicentral distance, km.
    pub distance: Vec<f64>,
    /// FPFIT only: takeoff angle, degrees from the downward vertical (as
    /// FPFIT writes it; HASH uses ``180 - takeoff``).
    pub takeoff: Vec<f64>,
    /// FPFIT only: source-to-station azimuth, degrees east of north.
    pub azimuth: Vec<f64>,
    /// FPFIT only (hash_driver1's addition): degrees.
    pub takeoff_uncertainty: Vec<f64>,
    /// FPFIT only (hash_driver1's addition): degrees.
    pub azimuth_uncertainty: Vec<f64>,
}

/// A phase file: events and their cards.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseFile {
    pub events: PhaseEvents,
    pub cards: PhaseCards,
}

impl PhaseFile {
    fn push_card(&mut self, station: String) {
        let c = &mut self.cards;
        c.event.push(self.events.event_id.len() as i64 - 1);
        c.station.push(station);
        c.network.push(String::new());
        c.channel.push(String::new());
        c.onset.push(0);
        c.polarity.push(0);
        c.weight.push(0);
        for v in [
            &mut c.distance,
            &mut c.takeoff,
            &mut c.azimuth,
            &mut c.takeoff_uncertainty,
            &mut c.azimuth_uncertainty,
        ] {
            v.push(f64::NAN);
        }
    }

    fn set_last<T>(column: &mut [T], value: T) {
        *column.last_mut().expect("a card was pushed") = value;
    }
}

/// One event line's fields.
struct EventLine {
    id: String,
    time: i64,
    latitude: f64,
    longitude: f64,
    depth: f64,
    magnitude: f64,
    horizontal: f64,
    vertical: f64,
}

/// Events and cards of a phase file whose lines `event` and `card` read.
fn parse_phase(
    text: &str,
    event: fn(&Line) -> Result<EventLine, HashError>,
    card: fn(&Line, &mut PhaseFile) -> Result<(), HashError>,
) -> Result<PhaseFile, HashError> {
    let mut out = PhaseFile::default();
    let mut in_event = false;
    for line in numbered(text) {
        if in_event {
            let station = line.text(1, 4);
            if station.is_empty() {
                in_event = false; // the trailer
            } else {
                out.push_card(station);
                card(&line, &mut out)?;
            }
        } else if !line.is_blank() {
            let e = event(&line)?;
            let ev = &mut out.events;
            ev.event_id.push(e.id);
            ev.time.push(e.time);
            ev.latitude.push(e.latitude);
            ev.longitude.push(e.longitude);
            ev.depth.push(e.depth);
            ev.magnitude.push(e.magnitude);
            ev.horizontal_uncertainty.push(e.horizontal);
            ev.vertical_uncertainty.push(e.vertical);
            in_event = true;
        }
    }
    Ok(out)
}

/// hash_driver1's event line, ``(5i2,f4.2,i2,a1,f4.2,i3,a1,f4.2,f5.2,
/// f2.1,44x,2f4.2,34x,a16)``, with its Y2K rule (years below 50 are 20xx).
fn fpfit_event(line: &Line) -> Result<EventLine, HashError> {
    let int = |a, b, what| Ok::<_, HashError>(line.int(a, b, what)?.unwrap_or(0));
    let year = int(1, 2, "year")?;
    let year = if year < 50 { year + 2000 } else { year + 1900 };
    let date = (year, int(3, 4, "month")?, int(5, 6, "day")?);
    let second = line.real(11, 14, 2, "second")?.unwrap_or(0.0);
    Ok(EventLine {
        time: epoch_ns(
            line,
            date,
            int(7, 8, "hour")?,
            int(9, 10, "minute")?,
            second,
        )?,
        latitude: degrees(line, (15, 16), 17, (18, 21, 2), 'S', "latitude")?,
        longitude: degrees(line, (22, 24), 25, (26, 29, 2), 'E', "longitude")?,
        depth: line.value(30, 34, 2, "depth")?,
        magnitude: line.value(35, 36, 1, "magnitude")?,
        horizontal: line.value(81, 84, 2, "horizontal uncertainty")?,
        vertical: line.value(85, 88, 2, "vertical uncertainty")?,
        id: line.text(123, 138),
    })
}

/// hash_driver1's polarity card, ``(a4,2x,a1,i1,50x,f4.1,i3,10x,i3,1x,
/// i3,1x,i3)``: station 1-4, polarity 7, weight 8, distance 59-62,
/// takeoff 63-65, azimuth 76-78, takeoff and azimuth uncertainties 80-82
/// and 84-86.
fn fpfit_card(line: &Line, out: &mut PhaseFile) -> Result<(), HashError> {
    let weight = line.int(8, 8, "weight")?.unwrap_or(0);
    let c = &mut out.cards;
    PhaseFile::set_last(&mut c.polarity, polarity(line.char(7)));
    PhaseFile::set_last(&mut c.weight, weight);
    let onset = match weight {
        0 => IMPULSIVE,
        1 => EMERGENT,
        _ => 0,
    };
    PhaseFile::set_last(&mut c.onset, onset);
    PhaseFile::set_last(&mut c.distance, line.value(59, 62, 1, "distance")?);
    PhaseFile::set_last(&mut c.takeoff, line.int_value(63, 65, "takeoff")?);
    PhaseFile::set_last(&mut c.azimuth, line.int_value(76, 78, "azimuth")?);
    let sigma = line.int_value(80, 82, "takeoff uncertainty")?;
    PhaseFile::set_last(&mut c.takeoff_uncertainty, sigma);
    let sigma = line.int_value(84, 86, "azimuth uncertainty")?;
    PhaseFile::set_last(&mut c.azimuth_uncertainty, sigma);
    Ok(())
}

/// hash_driver2's (and hash_driver3's) event line, ``(i4,4i2,f5.2,i2,a1,
/// f5.2,i3,a1,f5.2,f5.2,49x,f5.2,1x,f5.2,40x,f4.2,6x,a16)``.
fn scedc_event(line: &Line) -> Result<EventLine, HashError> {
    let int = |a, b, what| Ok::<_, HashError>(line.int(a, b, what)?.unwrap_or(0));
    let date = (int(1, 4, "year")?, int(5, 6, "month")?, int(7, 8, "day")?);
    let second = line.real(13, 17, 2, "second")?.unwrap_or(0.0);
    Ok(EventLine {
        time: epoch_ns(
            line,
            date,
            int(9, 10, "hour")?,
            int(11, 12, "minute")?,
            second,
        )?,
        latitude: degrees(line, (18, 19), 20, (21, 25, 2), 'S', "latitude")?,
        longitude: degrees(line, (26, 28), 29, (30, 34, 2), 'E', "longitude")?,
        depth: line.value(35, 39, 2, "depth")?,
        horizontal: line.value(89, 93, 2, "horizontal uncertainty")?,
        vertical: line.value(95, 99, 2, "vertical uncertainty")?,
        magnitude: line.value(140, 143, 2, "magnitude")?,
        id: line.text(150, 165),
    })
}

/// hash_driver2's polarity card, ``(a4,1x,a2,2x,a3,1x,a1,1x,a1)``:
/// station 1-4, network 6-7, channel 10-12, onset 14, polarity 16.
fn scedc_card(line: &Line, out: &mut PhaseFile) -> Result<(), HashError> {
    let c = &mut out.cards;
    PhaseFile::set_last(&mut c.network, line.text(6, 7));
    PhaseFile::set_last(&mut c.channel, line.text(10, 12));
    let onset = match line.char(14) {
        'I' | 'i' => IMPULSIVE,
        'E' | 'e' => EMERGENT,
        _ => 0,
    };
    PhaseFile::set_last(&mut c.onset, onset);
    PhaseFile::set_last(&mut c.polarity, polarity(line.char(16)));
    Ok(())
}

/// The FPFIT-like phase file of hash_driver1 (``north1.phase``): event
/// lines with the takeoff angle, azimuth, distance and their
/// uncertainties on each card.
pub fn parse_fpfit_phase(text: &str) -> Result<PhaseFile, HashError> {
    parse_phase(text, fpfit_event, fpfit_card)
}

/// The SCEDC phase file of hash_driver2 and hash_driver3
/// (``north2.phase``): event lines and cards of station, network,
/// channel, onset and polarity.
pub fn parse_scedc_phase(text: &str) -> Result<PhaseFile, HashError> {
    parse_phase(text, scedc_event, scedc_card)
}

/// P and S amplitudes of hash_driver3 (``north3.amp``), one row per
/// amplitude line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Amplitudes {
    pub event_id: Vec<String>,
    pub station: Vec<String>,
    pub channel: Vec<String>,
    pub network: Vec<String>,
    /// Noise before the P arrival (columns 29-38).
    pub p_noise: Vec<f64>,
    /// Noise before the S arrival (40-49).
    pub s_noise: Vec<f64>,
    /// P amplitude, signed (51-60).
    pub p_amplitude: Vec<f64>,
    /// S amplitude, in the units of the P amplitude (62-71).
    pub s_amplitude: Vec<f64>,
}

/// hash_driver3's amplitude file: a free-format line ``event_id count``,
/// then `count` lines ``(a4,1x,a3,1x,a2,17x,f10.3,1x,f10.3,1x,f10.3,1x,
/// f10.3)``: station 1-4, channel 6-8, network 10-11, P noise 29-38, S
/// noise 40-49, P amplitude 51-60, S amplitude 62-71 (the manual's table
/// swaps the channel and network and the S noise and P amplitude; this is
/// how the driver reads them and uses them: signal to noise ``|P| / P
/// noise`` and ``S / S noise``).
pub fn parse_amplitudes(text: &str) -> Result<Amplitudes, HashError> {
    let mut out = Amplitudes::default();
    let mut it = numbered(text);
    while let Some(head) = it.next() {
        if head.is_blank() {
            continue;
        }
        let items = head.items();
        let (id, count) = match items[..] {
            [id, count, ..] => (id, count),
            _ => return Err(head.error("expected an event id and a number of amplitude lines")),
        };
        let count = integer(count)
            .ok()
            .flatten()
            .filter(|&n| n >= 0)
            .ok_or_else(|| head.error(format!("{count:?} is not a number of lines")))?;
        for k in 0..count {
            let Some(line) = it.next() else {
                return Err(head.error(format!(
                    "event {id}: {count} amplitude lines announced, {k} found"
                )));
            };
            out.event_id.push(id.to_string());
            out.station.push(line.text(1, 4));
            out.channel.push(line.text(6, 8));
            out.network.push(line.text(10, 11));
            out.p_noise.push(line.value(29, 38, 3, "P noise")?);
            out.s_noise.push(line.value(40, 49, 3, "S noise")?);
            out.p_amplitude.push(line.value(51, 60, 3, "P amplitude")?);
            out.s_amplitude.push(line.value(62, 71, 3, "S amplitude")?);
        }
    }
    Ok(out)
}

/// Station corrections of log10 S/P ratios (``north3.statcor``).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Corrections {
    pub station: Vec<String>,
    pub channel: Vec<String>,
    pub network: Vec<String>,
    /// Subtracted from log10(S/P) by hash_driver3.
    pub correction: Vec<f64>,
}

/// GET_COR's correction file, at the columns of its comment and of
/// ``north3.statcor``: station 1-4, channel 7-9, network 11-12, correction
/// 14-20 (``f7.4``). Blank lines are skipped.
pub fn parse_corrections(text: &str) -> Result<Corrections, HashError> {
    let mut out = Corrections::default();
    for line in numbered(text).filter(|l| !l.is_blank()) {
        out.station.push(line.text(1, 4));
        out.channel.push(line.text(7, 9));
        out.network.push(line.text(11, 12));
        out.correction.push(line.value(14, 20, 4, "correction")?);
    }
    Ok(out)
}

/// Station polarity reversals (``scsn.reverse``).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reversals {
    pub station: Vec<String>,
    /// First day reversed, nanoseconds since 1970-01-01; [`NAT`] if open.
    pub start: Vec<i64>,
    /// Last day reversed (all of it); [`NAT`] if open.
    pub end: Vec<i64>,
}

/// CHECK_POL's reversal file, ``(a4,1x,i8,1x,i8)``: station 1-4, first
/// and last day reversed (``YYYYMMDD``) 6-13 and 15-22, 0 for an open end.
/// Blank lines are skipped.
pub fn parse_reversals(text: &str) -> Result<Reversals, HashError> {
    let mut out = Reversals::default();
    for line in numbered(text).filter(|l| !l.is_blank()) {
        out.station.push(line.text(1, 4));
        out.start.push(date_ns(&line, 6, 13, "start")?);
        out.end.push(date_ns(&line, 15, 22, "end")?);
    }
    Ok(out)
}

/// A station list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stations {
    pub network: Vec<String>,
    pub station: Vec<String>,
    pub channel: Vec<String>,
    /// Degrees.
    pub latitude: Vec<f64>,
    /// Degrees.
    pub longitude: Vec<f64>,
    /// Metres.
    pub elevation: Vec<f64>,
}

/// Columns of a station line: network, station, channel (text), latitude,
/// longitude (``f9.5``, ``f10.5``) and elevation (``i5``).
type StationColumns = [(usize, usize); 6];

fn parse_station_list(text: &str, at: &StationColumns) -> Result<Stations, HashError> {
    let mut out = Stations::default();
    for line in numbered(text).filter(|l| !l.is_blank()) {
        let [net, sta, cha, lat, lon, elev] = *at;
        out.network.push(line.text(net.0, net.1));
        out.station.push(line.text(sta.0, sta.1));
        out.channel.push(line.text(cha.0, cha.1));
        out.latitude.push(line.value(lat.0, lat.1, 5, "latitude")?);
        out.longitude
            .push(line.value(lon.0, lon.1, 5, "longitude")?);
        out.elevation
            .push(line.int_value(elev.0, elev.1, "elevation")?);
    }
    Ok(out)
}

/// GETSTAT_TRI's station list (``scsn.stations``), ``(a4,1x,a3,33x,f9.5,
/// 1x,f10.5,1x,i5,23x,a2)``: station 1-4, channel 6-8, latitude 42-50,
/// longitude 52-61, elevation (m) 63-67, network 91-92. Blank lines are
/// skipped.
pub fn parse_stations(text: &str) -> Result<Stations, HashError> {
    parse_station_list(
        text,
        &[(91, 92), (1, 4), (6, 8), (42, 50), (52, 61), (63, 67)],
    )
}

/// GETSTAT_SCSN's station list (``scsn.stations_5char``), ``(a2,2x,a5,1x,
/// a3,37x,f9.5,1x,f10.5,1x,i5)``: network 1-2, station 5-9, channel 11-13,
/// latitude 51-59, longitude 61-70, elevation (m) 72-76 (its comment's
/// columns are 10 to the right). Blank lines are skipped.
pub fn parse_stations_5char(text: &str) -> Result<Stations, HashError> {
    parse_station_list(
        text,
        &[(1, 2), (5, 9), (11, 13), (51, 59), (61, 70), (72, 76)],
    )
}

/// A velocity profile: points between which MK_TABLE interpolates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    /// km.
    pub depth: Vec<f64>,
    /// P velocity, km/s.
    pub vp: Vec<f64>,
}

/// MK_TABLE's velocity file: free format, ``depth vp`` per line (km, km/s;
/// further items on a line are ignored, as Fortran ignores them). Blank
/// lines are skipped.
pub fn parse_velocity(text: &str) -> Result<Profile, HashError> {
    let mut out = Profile::default();
    for line in numbered(text).filter(|l| !l.is_blank()) {
        let items = line.items();
        let [depth, vp, ..] = items[..] else {
            return Err(line.error("expected a depth and a velocity"));
        };
        out.depth.push(item(&line, depth, "depth")?);
        out.vp.push(item(&line, vp, "velocity")?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::path::PathBuf;

    fn vendor(name: &str) -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vendor/hash");
        std::fs::read_to_string(path.join(name)).unwrap()
    }

    /// 1994-01-21 11:04 UTC in ns.
    const T0: i64 = 759_150_240 * 1_000_000_000;

    #[test]
    fn fortran_numbers() {
        assert_eq!(real("1550", 2), Ok(Some(15.5)));
        assert_eq!(real(" 15.5", 2), Ok(Some(15.5)));
        assert_eq!(real("1 5 5", 1), Ok(Some(15.5)));
        assert_eq!(real("  ", 2), Ok(None));
        assert_eq!(real("-12", 1), Ok(Some(-1.2)));
        assert_eq!(real("+.5", 3), Ok(Some(0.5)));
        assert_eq!(real("15E1", 2), Ok(Some(1.5)));
        assert_eq!(real("1.5D2", 2), Ok(Some(150.0)));
        assert_eq!(real("1.5-1", 2), Ok(Some(0.15)));
        assert_eq!(real("1.5e+1", 0), Ok(Some(15.0)));
        for bad in [
            "x",
            ".",
            "-",
            "1.2.3",
            "1e",
            "1e+",
            "nan",
            "inf",
            "1e999",
            "1x",
            "1e1234567890",
        ] {
            assert_eq!(real(bad, 2), Err(()), "{bad}");
        }
        assert_eq!(integer(" 1 2"), Ok(Some(12)));
        assert_eq!(integer("-7"), Ok(Some(-7)));
        assert_eq!(integer(""), Ok(None));
        for bad in ["1.0", "+", "a", "99999999999999999999"] {
            assert_eq!(integer(bad), Err(()), "{bad}");
        }
    }

    #[test]
    fn columns_count_characters() {
        let l = Line::new("é12 4", 1);
        assert_eq!(l.raw(2, 3), "12");
        assert_eq!(l.char(1), 'é');
        assert_eq!(l.raw(4, 9), " 4");
        assert_eq!(l.raw(7, 9), "");
        assert_eq!(l.char(9), ' ');
        let a = Line::new("ab", 1);
        assert_eq!(a.raw(2, 5), "b");
        assert_eq!(a.raw(5, 6), "");
    }

    #[test]
    fn north1() {
        let p = parse_fpfit_phase(&vendor("north1.phase")).unwrap();
        let (e, c) = (&p.events, &p.cards);
        assert_eq!(e.event_id.len(), 24);
        assert_eq!(e.event_id[0], "3143312");
        // 94 1211104155034 1455118 3706 1813 ...: 1994-01-21 11:04:15.50
        assert_eq!(e.time[0], T0 + 15_500_000_000);
        assert!((e.latitude[0] - (34.0 + 14.55 / 60.0)).abs() < 1e-12);
        assert!((e.longitude[0] + 118.0 + 37.06 / 60.0).abs() < 1e-12);
        assert_eq!(e.depth[0], 18.13);
        assert_eq!(e.magnitude[0], 2.3);
        assert_eq!(e.horizontal_uncertainty[0], 0.07);
        assert_eq!(e.vertical_uncertainty[0], 0.1);
        // IR2 IPD0 ... 258121 ... 51  10   1
        assert_eq!(c.station[0], "IR2");
        assert_eq!((c.polarity[0], c.weight[0], c.onset[0]), (-1, 0, IMPULSIVE));
        assert_eq!(c.distance[0], 25.8);
        assert_eq!((c.takeoff[0], c.azimuth[0]), (121.0, 51.0));
        assert_eq!(
            (c.takeoff_uncertainty[0], c.azimuth_uncertainty[0]),
            (10.0, 1.0)
        );
        assert_eq!(c.event.iter().filter(|&&k| k == 0).count(), 31);
        // the 3 last events leave the uncertainties blank: NaN
        let blank = c.takeoff_uncertainty.iter().filter(|v| v.is_nan()).count();
        assert_eq!(blank, 139);
        assert!(c.network.iter().all(String::is_empty));
        assert!(c.onset.iter().zip(&c.weight).all(|(&o, &w)| o == w + 1));
    }

    #[test]
    fn north2() {
        let p = parse_scedc_phase(&vendor("north2.phase")).unwrap();
        let (e, c) = (&p.events, &p.cards);
        assert_eq!(e.event_id.len(), 24);
        assert_eq!(e.event_id[0], "3143312");
        assert_eq!(e.time[0], T0 + 15_500_000_000);
        assert!((e.latitude[0] - (34.0 + 14.55 / 60.0)).abs() < 1e-12);
        assert!((e.longitude[0] + 118.0 + 37.06 / 60.0).abs() < 1e-12);
        assert_eq!((e.depth[0], e.magnitude[0]), (18.13, 2.3),);
        assert_eq!(
            (e.horizontal_uncertainty[0], e.vertical_uncertainty[0]),
            (0.07, 0.1)
        );
        // IR2  CI  VHZ I D
        assert_eq!(
            (&*c.station[0], &*c.network[0], &*c.channel[0]),
            ("IR2", "CI", "VHZ")
        );
        assert_eq!((c.onset[0], c.polarity[0]), (IMPULSIVE, -1));
        assert!(c.distance.iter().all(|v| v.is_nan()));
        // the events of north1 and north2 are the same 24
        let p1 = parse_fpfit_phase(&vendor("north1.phase")).unwrap();
        assert_eq!(p1.events.event_id, e.event_id);
    }

    #[test]
    fn phase_layout() {
        let head = format!(
            "{:<149}{:>16}",
            "1994 12111 415.5034S14.55118E37.0618.13", "ev1"
        );
        let text =
            format!("\n{head}\nAB   CI  EHZ e +\nCD   NC  EHN   x\n\n{head}\nEF   XX  HHZ I -");
        let p = parse_scedc_phase(&text).unwrap();
        assert_eq!(p.events.event_id, ["ev1", "ev1"]);
        assert!(p.events.latitude[0] < 0.0 && p.events.longitude[0] > 0.0);
        assert!(p.events.magnitude[0].is_nan() && p.events.horizontal_uncertainty[0].is_nan());
        assert_eq!(p.cards.event, [0, 0, 1]);
        assert_eq!(p.cards.onset, [EMERGENT, 0, IMPULSIVE]);
        assert_eq!(p.cards.polarity, [1, 0, -1]);
        // an event line that is not one
        let err = parse_scedc_phase("199413211104 15.50\n").unwrap_err();
        assert!(err.to_string().starts_with("line 1: origin time"), "{err}");
        let err = parse_scedc_phase(&format!("{head}\n")[..30].replace("415", "4x5")).unwrap_err();
        assert!(err.to_string().contains("columns 13-17 (second)"), "{err}");
        // the FPFIT year rule and a bad card
        let fp = format!("{:<122}{}", "05 1211104155034S1455118E3706", "id");
        let p = parse_fpfit_phase(&fp).unwrap();
        assert_eq!(
            p.events.time[0],
            T0 + 15_500_000_000 + 347_155_200 * 1_000_000_000
        );
        assert!(p.events.depth[0].is_nan());
        let bad = format!("{fp}\nAB  IPUx");
        let err = parse_fpfit_phase(&bad).unwrap_err();
        assert!(
            err.to_string().starts_with("line 2: columns 8-8 (weight)"),
            "{err}"
        );
        let card = format!("{fp}\nAB  IPU2{:>54}", "12.5");
        let p = parse_fpfit_phase(&card).unwrap();
        assert_eq!((p.cards.weight[0], p.cards.onset[0]), (2, 0));
        assert_eq!(p.cards.distance[0], 12.5);
        assert!(p.cards.takeoff[0].is_nan());
        assert_eq!(parse_fpfit_phase("").unwrap(), PhaseFile::default());
        // times out of range
        let err = parse_scedc_phase("1994 12111 41E12").unwrap_err();
        assert!(
            err.to_string().contains("second 10000000000 out of range"),
            "{err}"
        );
        let far = "9999 12111 415.50";
        assert!(parse_scedc_phase(far).is_err());
        let far = "2262 4112359 059.";
        assert!(parse_scedc_phase(far).is_err());
    }

    #[test]
    fn north3() {
        let a = parse_amplitudes(&vendor("north3.amp")).unwrap();
        assert_eq!(a.event_id.len(), 196);
        // GRH  EHZ CI   36.53   28.30      0.715     35.705     16.989    124.245
        assert_eq!((&*a.event_id[0], &*a.station[0]), ("2148509", "GRH"));
        assert_eq!((&*a.channel[0], &*a.network[0]), ("EHZ", "CI"));
        assert_eq!(
            (
                a.p_noise[0],
                a.s_noise[0],
                a.p_amplitude[0],
                a.s_amplitude[0]
            ),
            (0.715, 35.705, 16.989, 124.245)
        );
        let c = parse_corrections(&vendor("north3.statcor")).unwrap();
        // BRCY  EHZ XX -0.0550
        assert_eq!(
            (&*c.station[0], &*c.channel[0], &*c.network[0]),
            ("BRCY", "EHZ", "XX")
        );
        assert_eq!((c.correction[0], c.correction[1]), (-0.055, -0.3102));
        assert!(c.correction.iter().all(|v| v.is_finite()));
        assert_eq!(parse_amplitudes("\n").unwrap(), Amplitudes::default());
        for bad in ["1", "1 x", "1 -2"] {
            assert!(parse_amplitudes(bad).is_err(), "{bad}");
        }
        let err = parse_amplitudes("ev 2\nAB\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("2 amplitude lines announced, 1 found"),
            "{err}"
        );
        let err = parse_amplitudes(&format!("ev 1\n{:>38}", "x")).unwrap_err();
        assert!(err.to_string().contains("P noise"), "{err}");
        assert!(parse_corrections("AB    EHZ XX  x").is_err());
    }

    #[test]
    fn reversals() {
        let r = parse_reversals(&vendor("scsn.reverse")).unwrap();
        // AQUA 19920101 19921231, then BAC, then BAHA 19940101 0
        assert_eq!(r.station[..3], ["AQUA", "BAC", "BAHA"]);
        let day = 86_400 * 1_000_000_000i64;
        assert_eq!(r.start[0], 8035 * day);
        assert_eq!(r.end[0], 8400 * day);
        assert_eq!(r.end[2], NAT);
        let r = parse_reversals("AB          0 19700102\n\n").unwrap();
        assert_eq!((r.start[0], r.end[0]), (NAT, day));
        for bad in [
            "AB   19941301 0",
            "AB   -1 0",
            "AB   x 0",
            "AB   99991231 0",
        ] {
            assert!(parse_reversals(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn stations() {
        let s = parse_stations(&vendor("scsn.stations")).unwrap();
        // 14   14  SCSN STATION  544   34.14844 -118.17117   257 ... CI
        assert_eq!(
            (&*s.network[0], &*s.station[0], &*s.channel[0]),
            ("CI", "14", "14")
        );
        assert_eq!(
            (s.latitude[0], s.longitude[0], s.elevation[0]),
            (34.14844, -118.17117, 257.0)
        );
        assert!(s.latitude.iter().all(|v| v.abs() <= 90.0));
        let s = parse_stations_5char(&vendor("scsn.stations_5char")).unwrap();
        // TA  109C  ACE  -- Camp Elliot, ...   32.88890 -117.10510   150
        assert_eq!(
            (&*s.network[0], &*s.station[0], &*s.channel[0]),
            ("TA", "109C", "ACE")
        );
        assert_eq!(
            (s.latitude[0], s.longitude[0], s.elevation[0]),
            (32.8889, -117.1051, 150.0)
        );
        assert!(parse_stations(&format!("{:>50}", "x")).is_err());
        let s = parse_stations("AB   EHZ").unwrap();
        assert!(s.latitude[0].is_nan() && s.elevation[0].is_nan() && s.network[0].is_empty());
    }

    #[test]
    fn velocity() {
        let v = parse_velocity(&vendor("vz.socal")).unwrap();
        assert_eq!(v.depth.len(), 61);
        assert_eq!(
            (v.depth[0], v.vp[0], v.depth[1], v.vp[1]),
            (0.0, 4.7, 1.0, 4.9909)
        );
        let v = parse_velocity("0, 5.5 extra\n\n 2 6.1D0\n").unwrap();
        assert_eq!((v.depth, v.vp), (vec![0.0, 2.0], vec![5.5, 6.1]));
        for bad in ["1", "1 x", "x 1", "1 inf"] {
            let err = parse_velocity(bad).unwrap_err();
            assert!(err.to_string().starts_with("line 1:"), "{err}");
        }
    }

    proptest! {
        /// Every reader takes any text: a result or a Format error.
        #[test]
        fn readers_take_any_text(text in "(?s).{0,400}") {
            for r in [
                parse_fpfit_phase(&text).err(),
                parse_scedc_phase(&text).err(),
                parse_amplitudes(&text).err(),
                parse_corrections(&text).err(),
                parse_reversals(&text).err(),
                parse_stations(&text).err(),
                parse_stations_5char(&text).err(),
                parse_velocity(&text).err(),
            ]
            .into_iter()
            .flatten()
            {
                let is_format = matches!(r, HashError::Format { .. });
                prop_assert!(is_format, "{}", r);
            }
        }

        /// Fixed fields read back what was written.
        #[test]
        fn fields_round_trip(v in -9_999_999i64..9_999_999, d in 0i32..4) {
            let text = format!("{v:>10}");
            let want = v as f64 / 10f64.powi(d);
            prop_assert_eq!(real(&text, d), Ok(Some(want)));
            prop_assert_eq!(integer(&text), Ok(Some(v)));
            let line = format!("AB   {:>8} 0", 19700101 + (v.rem_euclid(28)));
            let r = parse_reversals(&line).unwrap();
            prop_assert_eq!(r.start[0], v.rem_euclid(28) * 86_400 * 1_000_000_000);
        }
    }
}
