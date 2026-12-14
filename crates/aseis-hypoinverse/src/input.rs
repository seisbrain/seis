//! Borrowed input arrays.
//!
//! All arrays are `ndarray` views (any strides) of `f64` or `i64`, so that
//! they can be views of numpy arrays.

use std::collections::HashMap;

use aseis_core::limits;
use ndarray::ArrayView1;

use crate::config::MAX_DEPTH;
use crate::error::{HypoError, invalid};
use crate::model::VelocityModel;

/// Largest number of stations ([`Stations`] rows) of one call.
pub const MAX_STATIONS: usize = 1_000_000;

/// Largest number of picks of one call (results take 64 bytes per pick).
pub const MAX_PICKS: usize = 10_000_000;

/// Largest number of events of one call (results take about 500 bytes per
/// event).
pub const MAX_EVENTS: usize = 1_000_000;

/// Largest station elevation (m) above or below sea level.
pub const MAX_ELEVATION: f64 = 20_000.0;

/// Largest station delay and S time offset (s) in size; larger values
/// overflow residuals.
pub const MAX_DELAY: f64 = 3600.0;

/// Phase cards more than this many whole minutes from the reference minute
/// of their event (the trial origin time's, else the first card's) are
/// skipped, as `hyphs.for` skips phase cards "with wrong time". See
/// [`Picks`] for the cards.
pub const PHASE_WINDOW_MINUTES: f64 = 6.0;

/// Centiseconds after its card's minute that an S time on a P pick's card
/// may have: what the card's `F5.2` seconds field holds without its
/// decimal point (-99.99 to 999.99 s).
pub const CARD_CENTISECONDS: (i64, i64) = (-9999, 99999);

/// Whether an S `seconds` after its P's minute fits on the P's card: the
/// time rounded to the nearest centisecond (half away from zero), as the
/// card holds it, is within [`CARD_CENTISECONDS`]. The bounds are compared
/// in centiseconds, as epoch differences are not exact (an S 999.99 s
/// after the minute can come out as 999.9900000095 s).
pub fn fits_card(seconds: f64) -> bool {
    let c = 100.0 * seconds;
    c > CARD_CENTISECONDS.0 as f64 - 0.5 && c < CARD_CENTISECONDS.1 as f64 + 0.5
}

/// Phase codes of [`Picks::phase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// P wave, code 0.
    P = 0,
    /// S wave, code 1.
    S = 1,
}

impl Phase {
    /// Decode the codes 0 (P) and 1 (S).
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::P),
            1 => Some(Self::S),
            _ => None,
        }
    }
}

/// How much of the hypocenter is held fixed for an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixMode {
    /// Solve for everything (code 0).
    Free = 0,
    /// Hold the depth fixed at the trial depth (code 1, terminator `-`).
    Depth = 1,
    /// Hold the trial hypocenter fixed, solve for origin time (code 2,
    /// terminator `X`).
    Hypocenter = 2,
    /// Hold the trial hypocenter and origin time fixed (code 3, terminator `O`).
    All = 3,
}

impl FixMode {
    /// Decode the codes 0-3.
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::Free),
            1 => Some(Self::Depth),
            2 => Some(Self::Hypocenter),
            3 => Some(Self::All),
            _ => None,
        }
    }
}

/// Station (channel) table. Row `j` describes station `j`.
#[derive(Debug, Clone, Copy)]
pub struct Stations<'a> {
    /// Latitude, degrees north.
    pub latitude: ArrayView1<'a, f64>,
    /// Longitude, degrees east.
    pub longitude: ArrayView1<'a, f64>,
    /// Elevation, m above sea level.
    pub elevation: ArrayView1<'a, f64>,
    /// P delays (s), added to calculated P travel times. `None` for zero.
    pub p_delay: Option<ArrayView1<'a, f64>>,
    /// S delays (s). `None` to derive them from the P delays (see
    /// [`crate::SModel`]).
    pub s_delay: Option<ArrayView1<'a, f64>>,
    /// Station weights from 0 to 1 that multiply all reading weights
    /// (the P/S weight code of the station file). `None` for 1.
    pub weight: Option<ArrayView1<'a, f64>>,
    /// Site id (non-negative) of each station: rows with the same site
    /// count once when averaging elevations for the depth datum, as
    /// `hydatum.for` counts each station, network and location once over
    /// its channels. `None` gives rows with identical coordinates and
    /// elevation the same site.
    pub site: Option<ArrayView1<'a, i64>>,
}

impl<'a> Stations<'a> {
    /// Stations with coordinates only (no delays, full weight).
    pub fn new(
        latitude: ArrayView1<'a, f64>,
        longitude: ArrayView1<'a, f64>,
        elevation: ArrayView1<'a, f64>,
    ) -> Self {
        Self {
            latitude,
            longitude,
            elevation,
            p_delay: None,
            s_delay: None,
            weight: None,
            site: None,
        }
    }

    /// Number of stations.
    pub fn len(&self) -> usize {
        self.latitude.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.latitude.is_empty()
    }

    pub(crate) fn validate(&self) -> Result<(), HypoError> {
        let n = limits::check_size("the number of stations", self.len(), MAX_STATIONS)?;
        let same = |name: &str, len: usize| {
            if len == n {
                Ok(())
            } else {
                Err(invalid(format!(
                    "stations.{name} has length {len}, expected {n}"
                )))
            }
        };
        same("longitude", self.longitude.len())?;
        same("elevation", self.elevation.len())?;
        for (name, arr) in [("p_delay", self.p_delay), ("s_delay", self.s_delay)] {
            if let Some(a) = arr {
                same(name, a.len())?;
                if let Some(j) = a.iter().position(|x| x.is_nan() || x.abs() > MAX_DELAY) {
                    return Err(invalid(format!(
                        "stations.{name}[{j}] is not finite or exceeds MAX_DELAY (3600 s) in size"
                    )));
                }
            }
        }
        if let Some(w) = self.weight {
            same("weight", w.len())?;
            if let Some(j) = w.iter().position(|x| !(x.is_finite() && *x >= 0.0)) {
                return Err(invalid(format!(
                    "stations.weight[{j}] must be non-negative and finite"
                )));
            }
        }
        if let Some(s) = self.site {
            same("site", s.len())?;
            if let Some(j) = s.iter().position(|x| *x < 0) {
                return Err(invalid(format!("stations.site[{j}] is negative")));
            }
        }
        for j in 0..n {
            let (lat, lon) = (self.latitude[j], self.longitude[j]);
            if !(lat.is_finite() && lat.abs() <= 90.0 && lon.is_finite() && lon.abs() <= 360.0) {
                return Err(invalid(format!("station {j} has invalid coordinates")));
            }
            if self.elevation[j].is_nan() || self.elevation[j].abs() > MAX_ELEVATION {
                return Err(invalid(format!(
                    "station {j} has an elevation that is not finite or exceeds \
                     MAX_ELEVATION ({MAX_ELEVATION} m) in size"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn p_delay(&self, j: usize) -> f64 {
        self.p_delay.map_or(0.0, |d| d[j])
    }

    pub(crate) fn weight(&self, j: usize) -> f64 {
        self.weight.map_or(1.0, |w| w[j])
    }

    /// Site number of every row (see [`Stations::site`]).
    pub(crate) fn sites(&self) -> Vec<usize> {
        match self.site {
            // Validated non-negative.
            Some(s) => s.iter().map(|&x| x as usize).collect(),
            None => {
                let mut ids: HashMap<[u64; 3], usize> = HashMap::new();
                (0..self.len())
                    .map(|j| {
                        let key = [
                            self.latitude[j].to_bits(),
                            self.longitude[j].to_bits(),
                            self.elevation[j].to_bits(),
                        ];
                        let next = ids.len();
                        *ids.entry(key).or_insert(next)
                    })
                    .collect()
            }
        }
    }
}

/// Arrival times of all events, grouped by event.
///
/// The picks of event `e` are rows `event_offsets[e]..event_offsets[e + 1]`,
/// in the order of a Hypoinverse phase file. As there, they make phase
/// cards: an S pick listed directly after the P pick of the same station is
/// on that P's card when it fits there ([`fits_card`] after the P's minute),
/// and every other pick is a card of its own. A card's minute is its first
/// pick's; the time window ([`PHASE_WINDOW_MINUTES`]) keeps or skips whole
/// cards.
#[derive(Debug, Clone, Copy)]
pub struct Picks<'a> {
    /// Offsets of the events into the pick rows (`n_events + 1` values,
    /// starting at 0, non-decreasing and ending at the number of picks).
    pub event_offsets: ArrayView1<'a, i64>,
    /// Station row of each pick.
    pub station: ArrayView1<'a, i64>,
    /// Phase code of each pick: 0 for P, 1 for S ([`Phase`]).
    pub phase: ArrayView1<'a, i64>,
    /// Arrival time in seconds on any common time scale (for example POSIX
    /// time). Origin times are returned on the same scale.
    pub time: ArrayView1<'a, f64>,
    /// Hypoinverse weight code 0 (full weight) to 3 (lowest weight); codes 4-9
    /// mark readings that are not used.
    pub weight_code: ArrayView1<'a, i64>,
}

impl Picks<'_> {
    /// Number of events.
    pub fn n_events(&self) -> usize {
        self.event_offsets.len().saturating_sub(1)
    }

    /// Number of picks.
    pub fn len(&self) -> usize {
        self.station.len()
    }

    /// Whether there are no picks.
    pub fn is_empty(&self) -> bool {
        self.station.is_empty()
    }

    /// Check the array lengths and the event offsets. The values of the
    /// picks are checked per event ([`Picks::first_invalid`]).
    pub(crate) fn validate(&self) -> Result<(), HypoError> {
        let n = limits::check_size("the number of picks", self.len(), MAX_PICKS)?;
        for (name, len) in [
            ("phase", self.phase.len()),
            ("time", self.time.len()),
            ("weight_code", self.weight_code.len()),
        ] {
            if len != n {
                return Err(invalid(format!(
                    "picks.{name} has length {len}, expected {n}"
                )));
            }
        }
        limits::check_offsets(self.event_offsets.iter().copied(), n, MAX_EVENTS).map_err(|e| {
            match e {
                limits::LimitError::Offsets(m) => invalid(format!(
                    "picks.event_offsets {}",
                    m.replace("the number of rows", "the number of picks")
                )),
                other => other.into(),
            }
        })?;
        Ok(())
    }

    /// Pick rows of event `e` (offsets validated).
    pub(crate) fn range(&self, e: usize) -> std::ops::Range<usize> {
        self.event_offsets[e] as usize..self.event_offsets[e + 1] as usize
    }

    /// The first pick of `range` with an unknown station, a phase code
    /// other than 0 or 1, a non-finite time or a weight code outside 0-9.
    pub(crate) fn first_invalid(
        &self,
        range: std::ops::Range<usize>,
        n_stations: usize,
    ) -> Option<usize> {
        range.into_iter().find(|&i| {
            !(usize::try_from(self.station[i]).is_ok_and(|j| j < n_stations)
                && Phase::from_code(self.phase[i]).is_some()
                && self.time[i].is_finite()
                && (0..=9).contains(&self.weight_code[i]))
        })
    }
}

/// Optional per-event trial hypocenters and fix flags. NaN means "not
/// given": the location then starts below the station with the earliest
/// weighted P, 2 s before that arrival, at the configured trial depths
/// (`hytrl.for`). The trial origin time also sets the event's time window
/// (see [`PHASE_WINDOW_MINUTES`]). (The aseis reference wrapper gives a
/// trial, from the catalog origin or the earliest pick, only with
/// `use_catalog_trial`; otherwise it starts as described here.)
#[derive(Debug, Clone, Copy)]
pub struct Trials<'a> {
    /// Trial latitude (degrees north).
    pub latitude: ArrayView1<'a, f64>,
    /// Trial longitude (degrees east).
    pub longitude: ArrayView1<'a, f64>,
    /// Trial depth (km, model depth: see [`crate::Location::model_depth`]);
    /// overrides the configured trial depths.
    pub depth: ArrayView1<'a, f64>,
    /// Trial origin time on the scale of [`Picks::time`].
    pub origin_time: ArrayView1<'a, f64>,
    /// [`FixMode`] code of each event (0-3).
    pub fix: ArrayView1<'a, i64>,
}

impl Trials<'_> {
    pub(crate) fn validate(&self, n_events: usize) -> Result<(), HypoError> {
        for (name, len) in [
            ("latitude", self.latitude.len()),
            ("longitude", self.longitude.len()),
            ("depth", self.depth.len()),
            ("origin_time", self.origin_time.len()),
            ("fix", self.fix.len()),
        ] {
            if len != n_events {
                return Err(invalid(format!(
                    "trials.{name} has length {len}, expected {n_events}"
                )));
            }
        }
        Ok(())
    }

    /// The trial of event `e`, or `None` if one of its values is invalid:
    /// a fix code outside 0-3, an epicenter off the globe, an infinite value
    /// or a depth above the top of `model`.
    pub(crate) fn get(&self, e: usize, model: &VelocityModel) -> Option<Trial> {
        let (lat, lon) = (self.latitude[e], self.longitude[e]);
        let (depth, ot) = (self.depth[e], self.origin_time[e]);
        let ok = !(lat.is_infinite() || lat.abs() > 90.0)
            && !(lon.is_infinite() || lon.abs() > 360.0)
            && !(depth.is_infinite() || depth < model.min_depth() || depth > MAX_DEPTH)
            && !ot.is_infinite();
        let fix = FixMode::from_code(self.fix[e])?;
        ok.then_some(Trial {
            latitude: lat,
            longitude: lon,
            depth,
            origin_time: ot,
            fix,
        })
    }
}

/// The trial of one event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Trial {
    pub latitude: f64,
    pub longitude: f64,
    pub depth: f64,
    pub origin_time: f64,
    pub fix: FixMode,
}

impl Trial {
    pub(crate) const NONE: Self = Self {
        latitude: f64::NAN,
        longitude: f64::NAN,
        depth: f64::NAN,
        origin_time: f64::NAN,
        fix: FixMode::Free,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LayeredModel;
    use ndarray::aview1;

    #[test]
    fn codes() {
        assert_eq!(Phase::from_code(1), Some(Phase::S));
        assert_eq!(Phase::from_code(0), Some(Phase::P));
        assert_eq!(Phase::from_code(2), None);
        assert_eq!(FixMode::from_code(3), Some(FixMode::All));
        assert_eq!(FixMode::from_code(4), None);
        assert_eq!(FixMode::from_code(-1), None);
    }

    #[test]
    fn station_validation() {
        let lat = [1.0, 2.0, 1.0];
        let lon = [3.0, 4.0, 3.0];
        let el = [0.0, 10.0, 0.0];
        let s = Stations::new(aview1(&lat), aview1(&lon), aview1(&el));
        assert!(s.validate().is_ok());
        assert_eq!(s.len(), 3);
        assert!(!s.is_empty());
        assert_eq!(s.p_delay(1), 0.0);
        assert_eq!(s.weight(1), 1.0);
        // Rows with identical coordinates share a site by default.
        assert_eq!(s.sites(), vec![0, 1, 0]);
        let short = [0.0];
        assert!(
            Stations::new(aview1(&lat), aview1(&short), aview1(&el))
                .validate()
                .is_err()
        );
        let bad = [91.0, 0.0, 0.0];
        assert!(
            Stations::new(aview1(&bad), aview1(&lon), aview1(&el))
                .validate()
                .is_err()
        );
        let nan = [f64::NAN, 0.0, 0.0];
        assert!(
            Stations::new(aview1(&lat), aview1(&lon), aview1(&nan))
                .validate()
                .is_err()
        );
        let mut s2 = s;
        s2.p_delay = Some(aview1(&nan));
        assert!(s2.validate().is_err());
        let mut s3 = s;
        s3.weight = Some(aview1(&[-1.0, 1.0, 1.0]));
        assert!(s3.validate().is_err());
        let mut s4 = s;
        s4.site = Some(aview1(&[0]));
        assert!(s4.validate().is_err());
        let mut s4 = s;
        s4.site = Some(aview1(&[0, -1, 2]));
        assert!(s4.validate().is_err());
        let mut s5 = s;
        s5.site = Some(aview1(&[7, 7, 2]));
        s5.weight = Some(aview1(&[0.5, 1.0, 1.0]));
        s5.p_delay = Some(aview1(&[0.1, 0.2, 0.0]));
        assert!(s5.validate().is_ok());
        assert_eq!(s5.sites(), vec![7, 7, 2]);
        assert_eq!((s5.weight(0), s5.p_delay(1)), (0.5, 0.2));
    }

    #[test]
    fn pick_validation() {
        let off = [0i64, 2];
        let st = [0i64, 1];
        let ph = [0i64, 1];
        let t = [1.0, 2.0];
        let w = [0i64, 1];
        let p = Picks {
            event_offsets: aview1(&off),
            station: aview1(&st),
            phase: aview1(&ph),
            time: aview1(&t),
            weight_code: aview1(&w),
        };
        assert!(p.validate().is_ok());
        assert_eq!((p.n_events(), p.len(), p.is_empty()), (1, 2, false));
        assert_eq!(p.first_invalid(0..2, 2), None);
        assert_eq!(p.first_invalid(0..2, 1), Some(1));
        let mut q = p;
        q.station = aview1(&[-1, 1]);
        assert_eq!(q.first_invalid(0..2, 2), Some(0));
        let mut q = p;
        q.phase = aview1(&[0, 2]);
        assert_eq!(q.first_invalid(0..2, 2), Some(1));
        let mut q = p;
        q.time = aview1(&[1.0, f64::NAN]);
        assert_eq!(q.first_invalid(0..2, 2), Some(1));
        let mut q = p;
        q.weight_code = aview1(&[-1, 1]);
        assert_eq!(q.first_invalid(0..2, 2), Some(0));
        let mut q = p;
        q.weight_code = aview1(&[0, 10]);
        assert_eq!(q.first_invalid(0..2, 2), Some(1));
        let mut q = p;
        q.event_offsets = aview1(&[0, 1]);
        let msg = |q: Picks| q.validate().unwrap_err().to_string();
        // The messages name the argument and the rows (picks).
        assert_eq!(
            msg(q),
            "invalid input: picks.event_offsets must end at the number of picks 2, not 1"
        );
        let mut q = p;
        q.event_offsets = aview1(&[0, 2, 1, 2]);
        assert_eq!(
            msg(q),
            "invalid input: picks.event_offsets must not decrease (offsets[2] = 1 < 2)"
        );
        let mut q = p;
        q.event_offsets = aview1(&[]);
        assert_eq!(
            msg(q),
            "invalid input: picks.event_offsets must have at least one element"
        );
        let mut q = p;
        q.time = aview1(&[1.0]);
        assert!(q.validate().is_err());
    }

    #[test]
    fn trial_validation() {
        let model =
            VelocityModel::Layered(LayeredModel::new(aview1(&[5.0]), aview1(&[0.0])).unwrap());
        let nan = [f64::NAN];
        let fix = [1i64];
        let t = Trials {
            latitude: aview1(&nan),
            longitude: aview1(&nan),
            depth: aview1(&nan),
            origin_time: aview1(&nan),
            fix: aview1(&fix),
        };
        assert!(t.validate(1).is_ok());
        assert_eq!(t.get(0, &model).unwrap().fix, FixMode::Depth);
        assert!(t.validate(2).is_err());
        let mut u = t;
        u.fix = aview1(&[9]);
        assert!(u.get(0, &model).is_none());
        let mut u = t;
        u.latitude = aview1(&[95.0]);
        assert!(u.get(0, &model).is_none());
        let mut u = t;
        u.longitude = aview1(&[f64::INFINITY]);
        assert!(u.get(0, &model).is_none());
        let mut u = t;
        u.depth = aview1(&[f64::INFINITY]);
        assert!(u.get(0, &model).is_none());
        let mut u = t;
        u.depth = aview1(&[-0.1]);
        assert!(u.get(0, &model).is_none());
        let mut u = t;
        u.origin_time = aview1(&[f64::NEG_INFINITY]);
        assert!(u.get(0, &model).is_none());
    }
}
