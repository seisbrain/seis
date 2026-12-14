//! Column tables of events, stations, picks and differential times.
//!
//! Every table comes as an owned type (`Events`, ...) and a borrowed view
//! (`EventsRef`, ...) of `ndarray` columns with any strides. The
//! algorithms take views, so callers that already hold the columns (for
//! example numpy arrays) pass them without copying. Indices, phase codes
//! and identifiers are `i64`, values `f64`.
//!
//! Rows refer to each other by index: a pick names its event by the row of
//! the event table and its station by the row of the station table. An
//! index outside its table, a bad phase code or columns of different
//! lengths are errors. Non-finite values are not: they fail only the event
//! they belong to (see [`crate::relocate::EventStatus`] and
//! [`crate::ph2dt::Ph2dtStatus`]). "No value" is NaN in value columns and
//! [`NO_ROW`] in index columns.

use ndarray::ArrayView1;

use crate::error::{Error, Result};

/// A borrowed column.
pub type Col<'a, T> = ArrayView1<'a, T>;

/// Index value meaning "no row".
pub const NO_ROW: i64 = -1;

/// Largest number of events per call. Tables are checked against these
/// limits before anything is allocated from their lengths, so columns made
/// with `np.broadcast_to` cannot request more memory than real tables of
/// the same size (conventions 2 and 11).
pub const MAX_EVENTS: usize = 10_000_000;
/// Largest number of stations per call.
pub const MAX_STATIONS: usize = 1_000_000;
/// Largest number of picks per call.
pub const MAX_PICKS: usize = 100_000_000;
/// Largest number of differential times per call, of each kind, read or
/// formed by [`crate::ph2dt()`] (relocation needs a few hundred bytes of
/// working memory per differential time).
pub const MAX_DIFF_TIMES: usize = 50_000_000;

/// A row or column index as u32. Every index the crate stores compactly
/// (event, station, pick and differential-time rows, LSQR columns: four
/// per event, and rays: two per differential time) is kept far below 2^32
/// by the limits above, so this cannot fail on accepted input.
pub(crate) fn index32(v: usize) -> u32 {
    u32::try_from(v).expect("the table limits keep indices within u32")
}

/// Seismic phase of an observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// Compressional wave (code 0).
    P,
    /// Shear wave (code 1).
    S,
}

impl Phase {
    /// Phase of a numeric code (0 = P, 1 = S).
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Phase::P),
            1 => Some(Phase::S),
            _ => None,
        }
    }

    /// Phase of a label ("P" or "S", case-insensitive, first letter).
    pub fn from_label(label: &str) -> Option<Self> {
        match label.chars().next()? {
            'P' | 'p' => Some(Phase::P),
            'S' | 's' => Some(Phase::S),
            _ => None,
        }
    }

    /// Numeric code (0 = P, 1 = S).
    pub fn code(self) -> i64 {
        match self {
            Phase::P => 0,
            Phase::S => 1,
        }
    }

    /// One-letter label.
    pub fn label(self) -> &'static str {
        match self {
            Phase::P => "P",
            Phase::S => "S",
        }
    }
}

/// The phase of a validated code column entry.
pub(crate) fn phase_at(col: &Col<'_, i64>, k: usize) -> Phase {
    if col[k] == 0 { Phase::P } else { Phase::S }
}

/// An error unless a table of `n` rows is within `limit`.
pub(crate) fn check_count(table: &'static str, n: usize, limit: usize) -> Result<()> {
    if n > limit {
        return Err(Error::Limit(format!(
            "{table}: {n} rows exceed the limit of {limit}"
        )));
    }
    Ok(())
}

pub(crate) fn check_len(
    table: &'static str,
    column: &'static str,
    expected: usize,
    got: usize,
) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(Error::LengthMismatch {
            table,
            column,
            expected,
            got,
        })
    }
}

fn check_opt_len(
    table: &'static str,
    column: &'static str,
    expected: usize,
    col: &Option<Col<'_, f64>>,
) -> Result<()> {
    match col {
        Some(c) => check_len(table, column, expected, c.len()),
        None => Ok(()),
    }
}

fn check_index(
    table: &'static str,
    column: &'static str,
    values: &Col<'_, i64>,
    len: usize,
) -> Result<()> {
    match values.iter().position(|&v| v < 0 || v as u64 >= len as u64) {
        Some(row) => Err(Error::IndexOutOfRange {
            table,
            column,
            row,
            index: values[row],
            len,
        }),
        None => Ok(()),
    }
}

fn check_phase(table: &'static str, values: &Col<'_, i64>) -> Result<()> {
    match values.iter().position(|&v| Phase::from_code(v).is_none()) {
        Some(row) => Err(Error::invalid(
            table,
            "phase",
            row,
            "phase code must be 0 (P) or 1 (S)",
        )),
        None => Ok(()),
    }
}

/// Whether a latitude and longitude are finite and in range.
pub(crate) fn valid_latlon(lat: f64, lon: f64) -> bool {
    lat.is_finite() && lon.is_finite() && lat.abs() <= 90.0 && lon.abs() <= 360.0
}

fn opt_at(col: &Option<Col<'_, f64>>, i: usize) -> f64 {
    col.as_ref().map_or(f64::NAN, |c| c[i])
}

/// Borrowed event table (catalog hypocentres).
#[derive(Clone, Copy, Debug)]
pub struct EventsRef<'a> {
    /// Event identifiers (unique).
    pub id: Col<'a, i64>,
    /// Origin time, seconds since 1970-01-01T00:00:00 UTC (no leap seconds).
    pub time: Col<'a, f64>,
    /// Latitude (degrees north).
    pub lat: Col<'a, f64>,
    /// Longitude (degrees east).
    pub lon: Col<'a, f64>,
    /// Depth (km, positive down).
    pub depth: Col<'a, f64>,
    /// Magnitude (optional, NaN = unknown; only written to output files).
    pub mag: Option<Col<'a, f64>>,
    /// Horizontal location error (km; optional, only written to files).
    pub eh: Option<Col<'a, f64>>,
    /// Vertical location error (km; optional, only written to files).
    pub ez: Option<Col<'a, f64>>,
    /// RMS travel-time residual (s; optional, only written to files).
    pub rms: Option<Col<'a, f64>>,
}

impl EventsRef<'_> {
    /// Number of events.
    pub fn len(&self) -> usize {
        self.id.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }

    /// Check column lengths and the uniqueness of the identifiers.
    pub fn validate(&self) -> Result<()> {
        const T: &str = "events";
        let n = self.id.len();
        check_count(T, n, MAX_EVENTS)?;
        check_len(T, "time", n, self.time.len())?;
        check_len(T, "lat", n, self.lat.len())?;
        check_len(T, "lon", n, self.lon.len())?;
        check_len(T, "depth", n, self.depth.len())?;
        check_opt_len(T, "mag", n, &self.mag)?;
        check_opt_len(T, "eh", n, &self.eh)?;
        check_opt_len(T, "ez", n, &self.ez)?;
        check_opt_len(T, "rms", n, &self.rms)?;
        let mut ids: Vec<(i64, usize)> = self.id.iter().copied().zip(0..).collect();
        ids.sort_unstable();
        if let Some(w) = ids.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(Error::invalid(
                T,
                "id",
                w[1].1,
                format!("duplicate event id {}", w[0].0),
            ));
        }
        Ok(())
    }

    /// Whether event `i` has a finite time, depth and coordinates in range.
    pub fn is_valid(&self, i: usize) -> bool {
        valid_latlon(self.lat[i], self.lon[i])
            && self.time[i].is_finite()
            && self.depth[i].is_finite()
    }

    /// Magnitude of event `i` (NaN if unknown).
    pub fn mag_at(&self, i: usize) -> f64 {
        opt_at(&self.mag, i)
    }

    /// Horizontal error of event `i` (km, NaN if unknown).
    pub fn eh_at(&self, i: usize) -> f64 {
        opt_at(&self.eh, i)
    }

    /// Vertical error of event `i` (km, NaN if unknown).
    pub fn ez_at(&self, i: usize) -> f64 {
        opt_at(&self.ez, i)
    }

    /// RMS residual of event `i` (s, NaN if unknown).
    pub fn rms_at(&self, i: usize) -> f64 {
        opt_at(&self.rms, i)
    }
}

/// Owned event table; see [`EventsRef`] for the columns (NaN = unknown).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Events {
    /// Event identifiers.
    pub id: Vec<i64>,
    /// Origin times (s since 1970).
    pub time: Vec<f64>,
    /// Latitudes (degrees).
    pub lat: Vec<f64>,
    /// Longitudes (degrees).
    pub lon: Vec<f64>,
    /// Depths (km).
    pub depth: Vec<f64>,
    /// Magnitudes.
    pub mag: Vec<f64>,
    /// Horizontal errors (km).
    pub eh: Vec<f64>,
    /// Vertical errors (km).
    pub ez: Vec<f64>,
    /// RMS residuals (s).
    pub rms: Vec<f64>,
}

impl Events {
    /// Borrowed view of the table.
    pub fn view(&self) -> EventsRef<'_> {
        EventsRef {
            id: Col::from(&self.id[..]),
            time: Col::from(&self.time[..]),
            lat: Col::from(&self.lat[..]),
            lon: Col::from(&self.lon[..]),
            depth: Col::from(&self.depth[..]),
            mag: Some(Col::from(&self.mag[..])),
            eh: Some(Col::from(&self.eh[..])),
            ez: Some(Col::from(&self.ez[..])),
            rms: Some(Col::from(&self.rms[..])),
        }
    }

    /// Number of events.
    pub fn len(&self) -> usize {
        self.id.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }

    /// Append one event; `values` are latitude, longitude, depth,
    /// magnitude, EH, EZ and RMS, in the order of the HypoDD files.
    pub fn push(&mut self, id: i64, time: f64, values: [f64; 7]) {
        let [lat, lon, depth, mag, eh, ez, rms] = values;
        self.id.push(id);
        self.time.push(time);
        self.lat.push(lat);
        self.lon.push(lon);
        self.depth.push(depth);
        self.mag.push(mag);
        self.eh.push(eh);
        self.ez.push(ez);
        self.rms.push(rms);
    }
}

/// Borrowed station table.
#[derive(Clone, Copy, Debug)]
pub struct StationsRef<'a> {
    /// Latitude (degrees north).
    pub lat: Col<'a, f64>,
    /// Longitude (degrees east).
    pub lon: Col<'a, f64>,
    /// Elevation (m above the model datum; NaN is read as 0).
    pub elev: Col<'a, f64>,
}

impl StationsRef<'_> {
    /// Number of stations.
    pub fn len(&self) -> usize {
        self.lat.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.lat.is_empty()
    }

    /// Check column lengths.
    pub fn validate(&self) -> Result<()> {
        const T: &str = "stations";
        let n = self.lat.len();
        check_count(T, n, MAX_STATIONS)?;
        check_len(T, "lon", n, self.lon.len())?;
        check_len(T, "elev", n, self.elev.len())
    }

    /// Whether station `k` has finite coordinates in range. Data at other
    /// stations are dropped and counted.
    pub fn is_valid(&self, k: usize) -> bool {
        valid_latlon(self.lat[k], self.lon[k])
    }

    /// Elevation of station `k` (m), 0 when unknown or not finite.
    pub fn elev_at(&self, k: usize) -> f64 {
        let e = self.elev[k];
        if e.is_finite() { e } else { 0.0 }
    }
}

/// Owned station table with station codes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stations {
    /// Station codes (up to 7 characters in the original formats).
    pub code: Vec<String>,
    /// Latitudes (degrees).
    pub lat: Vec<f64>,
    /// Longitudes (degrees).
    pub lon: Vec<f64>,
    /// Elevations (m).
    pub elev: Vec<f64>,
}

impl Stations {
    /// Borrowed view of the coordinates.
    pub fn view(&self) -> StationsRef<'_> {
        StationsRef {
            lat: Col::from(&self.lat[..]),
            lon: Col::from(&self.lon[..]),
            elev: Col::from(&self.elev[..]),
        }
    }

    /// Number of stations.
    pub fn len(&self) -> usize {
        self.code.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    /// Append one station.
    pub fn push(&mut self, code: &str, lat: f64, lon: f64, elev: f64) {
        self.code.push(code.to_string());
        self.lat.push(lat);
        self.lon.push(lon);
        self.elev.push(elev);
    }
}

/// Borrowed table of absolute catalog picks (the observations of phase.dat).
#[derive(Clone, Copy, Debug)]
pub struct PicksRef<'a> {
    /// Event row of each pick.
    pub event: Col<'a, i64>,
    /// Station row of each pick.
    pub station: Col<'a, i64>,
    /// Travel time (s, relative to the catalog origin time).
    pub time: Col<'a, f64>,
    /// Pick weight (0-1; a negative weight flags a pick to always use).
    pub weight: Col<'a, f64>,
    /// Phase code (0 = P, 1 = S).
    pub phase: Col<'a, i64>,
}

impl PicksRef<'_> {
    /// Number of picks.
    pub fn len(&self) -> usize {
        self.event.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.event.is_empty()
    }

    /// Check lengths, indices and phase codes.
    pub fn validate(&self, n_events: usize, n_stations: usize) -> Result<()> {
        const T: &str = "picks";
        let n = self.event.len();
        check_count(T, n, MAX_PICKS)?;
        check_len(T, "station", n, self.station.len())?;
        check_len(T, "time", n, self.time.len())?;
        check_len(T, "weight", n, self.weight.len())?;
        check_len(T, "phase", n, self.phase.len())?;
        check_index(T, "event", &self.event, n_events)?;
        check_index(T, "station", &self.station, n_stations)?;
        check_phase(T, &self.phase)
    }

    /// Whether pick `k` has a finite time and weight.
    pub fn is_valid(&self, k: usize) -> bool {
        self.time[k].is_finite() && self.weight[k].is_finite()
    }
}

/// Owned pick table; see [`PicksRef`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picks {
    /// Event rows.
    pub event: Vec<i64>,
    /// Station rows.
    pub station: Vec<i64>,
    /// Travel times (s).
    pub time: Vec<f64>,
    /// Weights.
    pub weight: Vec<f64>,
    /// Phase codes.
    pub phase: Vec<i64>,
}

impl Picks {
    /// Borrowed view.
    pub fn view(&self) -> PicksRef<'_> {
        PicksRef {
            event: Col::from(&self.event[..]),
            station: Col::from(&self.station[..]),
            time: Col::from(&self.time[..]),
            weight: Col::from(&self.weight[..]),
            phase: Col::from(&self.phase[..]),
        }
    }

    /// Number of picks.
    pub fn len(&self) -> usize {
        self.event.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.event.is_empty()
    }

    /// Append one pick.
    pub fn push(&mut self, event: usize, station: usize, time: f64, weight: f64, phase: Phase) {
        self.event.push(event as i64);
        self.station.push(station as i64);
        self.time.push(time);
        self.weight.push(weight);
        self.phase.push(phase.code());
    }
}

/// Borrowed catalog differential times (dt.ct): the absolute travel times
/// of both events of a pair at a common station.
#[derive(Clone, Copy, Debug)]
pub struct CatalogDtRef<'a> {
    /// Event row of the first event.
    pub ev1: Col<'a, i64>,
    /// Event row of the second event.
    pub ev2: Col<'a, i64>,
    /// Station row.
    pub station: Col<'a, i64>,
    /// Travel time of event 1 (s).
    pub tt1: Col<'a, f64>,
    /// Travel time of event 2 (s).
    pub tt2: Col<'a, f64>,
    /// Weight (0-1).
    pub weight: Col<'a, f64>,
    /// Phase code (0 = P, 1 = S).
    pub phase: Col<'a, i64>,
}

impl CatalogDtRef<'_> {
    /// Number of observations.
    pub fn len(&self) -> usize {
        self.ev1.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ev1.is_empty()
    }

    /// Check lengths, indices and phase codes.
    pub fn validate(&self, n_events: usize, n_stations: usize) -> Result<()> {
        const T: &str = "catalog differential times";
        let n = self.ev1.len();
        check_count(T, n, MAX_DIFF_TIMES)?;
        check_len(T, "ev2", n, self.ev2.len())?;
        check_len(T, "station", n, self.station.len())?;
        check_len(T, "tt1", n, self.tt1.len())?;
        check_len(T, "tt2", n, self.tt2.len())?;
        check_len(T, "weight", n, self.weight.len())?;
        check_len(T, "phase", n, self.phase.len())?;
        check_index(T, "ev1", &self.ev1, n_events)?;
        check_index(T, "ev2", &self.ev2, n_events)?;
        check_index(T, "station", &self.station, n_stations)?;
        check_phase(T, &self.phase)
    }

    /// Whether observation `k` has finite values.
    pub fn is_valid(&self, k: usize) -> bool {
        self.tt1[k].is_finite() && self.tt2[k].is_finite() && self.weight[k].is_finite()
    }
}

/// Owned catalog differential times; see [`CatalogDtRef`]. `pick1` and
/// `pick2` are the pick rows the times came from ([`NO_ROW`] when read
/// from a file).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CatalogDt {
    /// First event rows.
    pub ev1: Vec<i64>,
    /// Second event rows.
    pub ev2: Vec<i64>,
    /// Station rows.
    pub station: Vec<i64>,
    /// Travel times of event 1 (s).
    pub tt1: Vec<f64>,
    /// Travel times of event 2 (s).
    pub tt2: Vec<f64>,
    /// Weights.
    pub weight: Vec<f64>,
    /// Phase codes.
    pub phase: Vec<i64>,
    /// Pick row of event 1.
    pub pick1: Vec<i64>,
    /// Pick row of event 2.
    pub pick2: Vec<i64>,
}

/// One catalog differential time, for [`CatalogDt::push`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CatalogObs {
    /// First event row.
    pub ev1: usize,
    /// Second event row.
    pub ev2: usize,
    /// Station row.
    pub station: usize,
    /// Travel time of event 1 (s).
    pub tt1: f64,
    /// Travel time of event 2 (s).
    pub tt2: f64,
    /// Weight.
    pub weight: f64,
    /// Phase.
    pub phase: Phase,
    /// Pick rows of event 1 and 2 ([`NO_ROW`] if unknown).
    pub picks: (i64, i64),
}

impl CatalogDt {
    /// Borrowed view.
    pub fn view(&self) -> CatalogDtRef<'_> {
        CatalogDtRef {
            ev1: Col::from(&self.ev1[..]),
            ev2: Col::from(&self.ev2[..]),
            station: Col::from(&self.station[..]),
            tt1: Col::from(&self.tt1[..]),
            tt2: Col::from(&self.tt2[..]),
            weight: Col::from(&self.weight[..]),
            phase: Col::from(&self.phase[..]),
        }
    }

    /// Number of observations.
    pub fn len(&self) -> usize {
        self.ev1.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ev1.is_empty()
    }

    /// Reserve room for `n` more observations.
    pub fn reserve(&mut self, n: usize) {
        for c in [&mut self.ev1, &mut self.ev2, &mut self.station] {
            c.reserve_exact(n);
        }
        for c in [&mut self.tt1, &mut self.tt2, &mut self.weight] {
            c.reserve_exact(n);
        }
        for c in [&mut self.phase, &mut self.pick1, &mut self.pick2] {
            c.reserve_exact(n);
        }
    }

    /// Append one observation.
    pub fn push(&mut self, o: CatalogObs) {
        self.ev1.push(o.ev1 as i64);
        self.ev2.push(o.ev2 as i64);
        self.station.push(o.station as i64);
        self.tt1.push(o.tt1);
        self.tt2.push(o.tt2);
        self.weight.push(o.weight);
        self.phase.push(o.phase.code());
        self.pick1.push(o.picks.0);
        self.pick2.push(o.picks.1);
    }
}

/// Borrowed cross-correlation differential times (dt.cc).
#[derive(Clone, Copy, Debug)]
pub struct CrossDtRef<'a> {
    /// Event row of the first event.
    pub ev1: Col<'a, i64>,
    /// Event row of the second event.
    pub ev2: Col<'a, i64>,
    /// Station row.
    pub station: Col<'a, i64>,
    /// Differential travel time T1 - T2 (s).
    pub dt: Col<'a, f64>,
    /// Weight (0-1, e.g. squared coherency).
    pub weight: Col<'a, f64>,
    /// Phase code (0 = P, 1 = S).
    pub phase: Col<'a, i64>,
    /// Origin time correction of the pair (s), subtracted from `dt`; NaN
    /// marks an unknown correction (-999 in dt.cc). `None` means 0.
    pub otc: Option<Col<'a, f64>>,
}

impl CrossDtRef<'_> {
    /// Number of observations.
    pub fn len(&self) -> usize {
        self.ev1.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ev1.is_empty()
    }

    /// Check lengths, indices and phase codes.
    pub fn validate(&self, n_events: usize, n_stations: usize) -> Result<()> {
        const T: &str = "cross-correlation differential times";
        let n = self.ev1.len();
        check_count(T, n, MAX_DIFF_TIMES)?;
        check_len(T, "ev2", n, self.ev2.len())?;
        check_len(T, "station", n, self.station.len())?;
        check_len(T, "dt", n, self.dt.len())?;
        check_len(T, "weight", n, self.weight.len())?;
        check_len(T, "phase", n, self.phase.len())?;
        check_opt_len(T, "otc", n, &self.otc)?;
        check_index(T, "ev1", &self.ev1, n_events)?;
        check_index(T, "ev2", &self.ev2, n_events)?;
        check_index(T, "station", &self.station, n_stations)?;
        check_phase(T, &self.phase)
    }

    /// Whether observation `k` has a finite time, weight and correction
    /// (NaN, the unknown correction, is allowed; infinities are not).
    pub fn is_valid(&self, k: usize) -> bool {
        self.dt[k].is_finite() && self.weight[k].is_finite() && !self.otc_at(k).is_infinite()
    }

    /// Origin time correction of observation `k` (NaN if unknown).
    pub fn otc_at(&self, k: usize) -> f64 {
        self.otc.as_ref().map_or(0.0, |c| c[k])
    }
}

/// Owned cross-correlation differential times; see [`CrossDtRef`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrossDt {
    /// First event rows.
    pub ev1: Vec<i64>,
    /// Second event rows.
    pub ev2: Vec<i64>,
    /// Station rows.
    pub station: Vec<i64>,
    /// Differential times (s).
    pub dt: Vec<f64>,
    /// Weights.
    pub weight: Vec<f64>,
    /// Phase codes.
    pub phase: Vec<i64>,
    /// Origin time corrections (s, NaN = unknown).
    pub otc: Vec<f64>,
}

impl CrossDt {
    /// Borrowed view.
    pub fn view(&self) -> CrossDtRef<'_> {
        CrossDtRef {
            ev1: Col::from(&self.ev1[..]),
            ev2: Col::from(&self.ev2[..]),
            station: Col::from(&self.station[..]),
            dt: Col::from(&self.dt[..]),
            weight: Col::from(&self.weight[..]),
            phase: Col::from(&self.phase[..]),
            otc: Some(Col::from(&self.otc[..])),
        }
    }

    /// Number of observations.
    pub fn len(&self) -> usize {
        self.ev1.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.ev1.is_empty()
    }

    /// Append one observation: event and station rows, DT, weight,
    /// phase and OTC.
    pub fn push(
        &mut self,
        rows: (usize, usize, usize),
        dt: f64,
        weight: f64,
        phase: Phase,
        otc: f64,
    ) {
        self.ev1.push(rows.0 as i64);
        self.ev2.push(rows.1 as i64);
        self.station.push(rows.2 as i64);
        self.dt.push(dt);
        self.weight.push(weight);
        self.phase.push(phase.code());
        self.otc.push(otc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events() -> Events {
        let mut e = Events::default();
        e.push(1, 0.0, [37.0, -122.0, 5.0, 1.0, 0.1, 0.2, 0.01]);
        e.push(2, 10.0, [37.01, -122.0, 6.0, f64::NAN, 0.1, 0.2, 0.01]);
        e
    }

    #[test]
    fn phase_codes() {
        assert_eq!(Phase::from_code(0), Some(Phase::P));
        assert_eq!(Phase::from_code(1), Some(Phase::S));
        assert_eq!(Phase::from_code(2), None);
        assert_eq!(Phase::from_code(-1), None);
        assert_eq!(Phase::from_label("s"), Some(Phase::S));
        assert_eq!(Phase::from_label("Pg"), Some(Phase::P));
        assert_eq!(Phase::from_label("X"), None);
        assert_eq!(Phase::from_label(""), None);
        assert_eq!(Phase::S.label(), "S");
        assert_eq!(Phase::P.label(), "P");
        assert_eq!(Phase::S.code(), 1);
        assert_eq!(Phase::P.code(), 0);
    }

    /// Broadcast tables are rejected by their length, before anything is
    /// allocated from it.
    #[test]
    fn table_limits() {
        let (f, i) = ([0.0f64], [0i64]);
        let (f, i) = (ArrayView1::from(&f[..]), ArrayView1::from(&i[..]));
        let fb = |n: usize| f.broadcast(n).unwrap();
        let ib = |n: usize| i.broadcast(n).unwrap();
        let limit = |r: Result<()>| matches!(r, Err(Error::Limit(_)));
        let n = MAX_EVENTS + 1;
        let ev = EventsRef {
            id: ib(n),
            time: fb(n),
            lat: fb(n),
            lon: fb(n),
            depth: fb(n),
            mag: None,
            eh: None,
            ez: None,
            rms: None,
        };
        assert!(limit(ev.validate()));
        let n = MAX_STATIONS + 1;
        let st = StationsRef {
            lat: fb(n),
            lon: fb(n),
            elev: fb(n),
        };
        assert!(limit(st.validate()));
        let n = MAX_PICKS + 1;
        let pk = PicksRef {
            event: ib(n),
            station: ib(n),
            time: fb(n),
            weight: fb(n),
            phase: ib(n),
        };
        assert!(limit(pk.validate(1, 1)));
        let n = MAX_DIFF_TIMES + 1;
        let ct = CatalogDtRef {
            ev1: ib(n),
            ev2: ib(n),
            station: ib(n),
            tt1: fb(n),
            tt2: fb(n),
            weight: fb(n),
            phase: ib(n),
        };
        assert!(limit(ct.validate(1, 1)));
        let cc = CrossDtRef {
            ev1: ib(n),
            ev2: ib(n),
            station: ib(n),
            dt: fb(n),
            weight: fb(n),
            phase: ib(n),
            otc: None,
        };
        assert!(limit(cc.validate(1, 1)));
        // At the limit the checks go on to the contents.
        let ok = PicksRef {
            event: ib(MAX_PICKS),
            ..pk
        };
        assert!(matches!(
            ok.validate(1, 1),
            Err(Error::LengthMismatch { .. })
        ));
    }

    #[test]
    fn event_validation() {
        let mut e = events();
        let v = e.view();
        assert!(v.validate().is_ok());
        assert_eq!(e.len(), 2);
        assert!(!e.is_empty() && !v.is_empty());
        assert!(v.is_valid(0) && v.is_valid(1));
        assert!(v.mag_at(1).is_nan());
        assert_eq!((v.eh_at(0), v.ez_at(0), v.rms_at(0)), (0.1, 0.2, 0.01));
        let bare = EventsRef {
            mag: None,
            eh: None,
            ez: None,
            rms: None,
            ..e.view()
        };
        assert!(bare.validate().is_ok());
        assert!(bare.mag_at(0).is_nan() && bare.rms_at(1).is_nan());
        e.id[1] = 1;
        assert!(matches!(
            e.view().validate(),
            Err(Error::InvalidValue { column: "id", .. })
        ));
        // Bad values fail only that event.
        let mut e = events();
        e.lat[0] = f64::NAN;
        e.lon[1] = 400.0;
        assert!(e.view().validate().is_ok());
        assert!(!e.view().is_valid(0) && !e.view().is_valid(1));
        let mut e = events();
        e.depth[0] = f64::INFINITY;
        e.time[1] = f64::NAN;
        assert!(!e.view().is_valid(0) && !e.view().is_valid(1));
        let mut e = events();
        e.rms.pop();
        assert!(matches!(
            e.view().validate(),
            Err(Error::LengthMismatch { column: "rms", .. })
        ));
        let mut e = events();
        e.depth.pop();
        assert!(e.view().validate().is_err());
    }

    #[test]
    fn station_and_pick_validation() {
        let mut s = Stations::default();
        s.push("AAA", 37.0, -122.0, 100.0);
        s.push("AAA", 37.5, -122.0, f64::NAN);
        assert!(s.view().validate().is_ok());
        assert!(!s.is_empty() && !s.view().is_empty());
        assert_eq!(s.view().elev_at(1), 0.0);
        assert!(s.view().is_valid(1));
        s.lat[1] = 91.0;
        assert!(!s.view().is_valid(1));
        s.elev.pop();
        assert!(s.view().validate().is_err());
        let mut p = Picks::default();
        p.push(0, 1, 2.0, 1.0, Phase::S);
        assert!(p.view().validate(2, 2).is_ok());
        assert!(!p.is_empty() && !p.view().is_empty());
        assert!(matches!(
            p.view().validate(2, 1),
            Err(Error::IndexOutOfRange { .. })
        ));
        p.event[0] = -1;
        assert!(p.view().validate(2, 2).is_err());
        p.event[0] = 0;
        p.phase[0] = 7;
        assert!(p.view().validate(2, 2).is_err());
        p.phase[0] = 0;
        p.time[0] = f64::NAN;
        assert!(p.view().validate(2, 2).is_ok() && !p.view().is_valid(0));
    }

    #[test]
    fn dt_validation() {
        let mut c = CatalogDt::default();
        c.push(CatalogObs {
            ev1: 0,
            ev2: 1,
            station: 0,
            tt1: 1.0,
            tt2: 1.1,
            weight: 0.5,
            phase: Phase::P,
            picks: (NO_ROW, NO_ROW),
        });
        assert!(c.view().validate(2, 1).is_ok());
        assert!(!c.is_empty() && !c.view().is_empty() && c.view().is_valid(0));
        c.tt2[0] = f64::NAN;
        assert!(!c.view().is_valid(0));
        c.weight.pop();
        assert!(c.view().validate(2, 1).is_err());
        let mut x = CrossDt::default();
        x.push((0, 1, 0), 0.01, 0.9, Phase::S, f64::NAN);
        assert!(x.view().validate(2, 1).is_ok());
        assert!(!x.is_empty() && !x.view().is_empty());
        assert!(x.view().is_valid(0) && x.view().otc_at(0).is_nan());
        assert!(x.view().validate(1, 1).is_err());
        x.otc[0] = f64::INFINITY;
        assert!(!x.view().is_valid(0));
        let none = CrossDtRef {
            otc: None,
            ..x.view()
        };
        assert_eq!(none.otc_at(0), 0.0);
        x.otc.clear();
        assert!(x.view().validate(2, 1).is_err());
    }
}
