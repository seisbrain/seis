//! Catalog differential times from absolute picks (the ph2dt step).
//!
//! Following the user guide (version 2.1b, Waldhauser, 2012, section 2
//! and appendix A): each event is linked to its nearest neighbours within `max_sep`, up to
//! `max_ngh` "strong" neighbours (pairs with at least max(`min_lnk`,
//! `min_obs`, 1) observations; weaker pairs are kept but not counted). For
//! a pair, the common P and S picks at the same station are taken from
//! increasingly distant stations until `max_obs` are reached; picks with a
//! negative weight are always taken in addition. Picks lighter than
//! `min_weight` (but not negative) are ignored, and pairs with fewer than
//! `min_obs` observations are dropped. As in the original (probed, see
//! PORTING.md), both counts are of the observations a pair could take
//! before the `max_obs` cap. Delay times larger than the
//! inter-event travel time at 4 km/s (P) or 2.3 km/s (S) plus 0.5 s are
//! removed as outliers.
//!
//! Memory is bounded by the output: neighbours are found per event from a
//! grid and not stored, only the pairs written (and the outliers of all
//! examined pairs) are kept, and the output is limited to
//! [`MAX_DIFF_TIMES`] rows.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::data::{
    CatalogDt, CatalogObs, EventsRef, MAX_DIFF_TIMES, Phase, PicksRef, StationsRef, index32,
    phase_at,
};
use crate::error::Result;
use seis_check::{CheckError, Kind, finite, not_nan};
use seis_core::frame::LocalFrame;
use seis_core::geo::{KM_PER_DEG_HYPODD, flat_xy_km, wrap_dlon};
use seis_core::neighbors::PointGrid;
use seis_core::units::in_m;

/// P velocity (km/s) of the outlier test.
pub const OUTLIER_VP: f64 = 4.0;
/// S velocity (km/s) of the outlier test.
pub const OUTLIER_VS: f64 = 2.3;
/// Time (s) added to the outlier cutoff for errors in the initial locations.
pub const OUTLIER_SLACK: f64 = 0.5;
/// Kilometres per degree of the spherical Earth used for inter-event
/// separations.
pub const KM_PER_DEGREE: f64 = KM_PER_DEG_HYPODD;

/// ph2dt control parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Ph2dtConfig {
    /// MINWGHT: minimum pick weight (picks with a negative weight are always
    /// used).
    pub min_weight: f64,
    /// MAXDIST: maximum distance (km) between the event pair and a station;
    /// not negative (the original then uses no station, PORTING.md).
    pub max_dist: f64,
    /// MAXSEP: maximum hypocentral separation (km) of a pair.
    pub max_sep: f64,
    /// MAXNGH: maximum number of (strong) neighbours per event.
    pub max_ngh: usize,
    /// MINLNK: minimum number of observations of a strong neighbour.
    pub min_lnk: usize,
    /// MINOBS: minimum number of observations of a saved pair. It may
    /// exceed MAXOBS, which caps only the unflagged observations.
    pub min_obs: usize,
    /// MAXOBS: maximum number of observations (with non-negative weight)
    /// per pair.
    pub max_obs: usize,
}

impl Default for Ph2dtConfig {
    /// The values suggested in the user guide, with a MINWGHT that leaves out
    /// the picks of weight 0 and a MINLNK that leaves MINOBS (8, as the
    /// guide's MINLNK) to say when a neighbour is strong.
    fn default() -> Self {
        Self {
            min_weight: 1e-5,
            max_dist: 500.0,
            max_sep: 10.0,
            max_ngh: 10,
            min_lnk: 1,
            min_obs: 8,
            max_obs: 50,
        }
    }
}

impl Ph2dtConfig {
    /// Check the parameters.
    pub fn validate(&self) -> Result<()> {
        finite("MINWGHT", self.min_weight)?;
        not_nan("MAXDIST", self.max_dist)?;
        not_nan("MAXSEP", self.max_sep)?;
        if self.max_dist < 0.0 {
            let rule = "must not be negative (it would keep no station)";
            let got = format!(
                "{} m ({} km in a control file)",
                in_m(self.max_dist),
                self.max_dist
            );
            return Err(CheckError::value("MAXDIST", rule).got(got).into());
        }
        Ok(())
    }
}

/// What became of an event in [`ph2dt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ph2dtStatus {
    /// In at least one written pair (in event.sel).
    Linked,
    /// Valid, but in no written pair.
    Unlinked,
    /// Non-finite time, depth or coordinates, or coordinates out of range.
    InvalidEvent,
    /// One of its picks has a non-finite time or weight (the row is given).
    InvalidPick,
}

impl Ph2dtStatus {
    /// Numeric code: 0 linked, 1 unlinked, 2 invalid event, 3 invalid pick.
    pub fn code(self) -> i64 {
        match self {
            Self::Linked => 0,
            Self::Unlinked => 1,
            Self::InvalidEvent => 2,
            Self::InvalidPick => 3,
        }
    }
}

/// Delay times removed as outliers, one row each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ph2dtOutliers {
    /// First event row.
    pub ev1: Vec<i64>,
    /// Second event row.
    pub ev2: Vec<i64>,
    /// Station row.
    pub station: Vec<i64>,
    /// Phase code.
    pub phase: Vec<i64>,
    /// Hypocentral separation (km).
    pub separation: Vec<f64>,
    /// Travel time of event 1 (s).
    pub tt1: Vec<f64>,
    /// Travel time of event 2 (s).
    pub tt2: Vec<f64>,
    /// Pick row of event 1.
    pub pick1: Vec<i64>,
    /// Pick row of event 2.
    pub pick2: Vec<i64>,
}

/// Run statistics (as reported in ph2dt.log).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ph2dtStats {
    /// Picks dropped for their weight.
    pub low_weight_picks: usize,
    /// Repeated picks (same event, station and phase) after the first.
    pub duplicate_picks: usize,
    /// Picks at stations with invalid coordinates (dropped).
    pub bad_station_picks: usize,
    /// Events that failed (invalid event or pick).
    pub failed_events: usize,
    /// Common P observations of all examined pairs.
    pub p_pairs_total: usize,
    /// Common S observations of all examined pairs.
    pub s_pairs_total: usize,
    /// Observations removed as outliers.
    pub outliers: usize,
    /// Observations at stations farther than MAXDIST from the pair.
    pub far_observations: usize,
    /// P observations written.
    pub p_selected: usize,
    /// S observations written.
    pub s_selected: usize,
    /// Events with fewer than MAXNGH strong neighbours.
    pub weakly_linked_events: usize,
    /// Event pairs written.
    pub linked_pairs: usize,
    /// Mean number of observations per written pair (NaN if none).
    pub avg_links_per_pair: f64,
    /// Mean separation (km) of the written pairs (NaN if none).
    pub avg_offset: f64,
    /// Mean separation (km) of the written pairs with at least MINLNK
    /// observations (NaN if none).
    pub avg_offset_strong: f64,
    /// Largest separation (km) of those pairs (NaN if none).
    pub max_offset_strong: f64,
}

/// Output of [`ph2dt`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ph2dtResult {
    /// Catalog differential times (rows refer to the input event, station
    /// and pick tables).
    pub dt: CatalogDt,
    /// Removed outliers.
    pub outliers: Ph2dtOutliers,
    /// [`Ph2dtStatus`] code of each event.
    pub status: Vec<i64>,
    /// For [`Ph2dtStatus::InvalidPick`]: the first offending pick row;
    /// [`crate::NO_ROW`] otherwise.
    pub invalid_row: Vec<i64>,
    /// Statistics.
    pub stats: Ph2dtStats,
}

#[derive(Clone, Copy, Debug)]
struct Pick {
    station: usize,
    phase: Phase,
    time: f64,
    weight: f64,
    row: usize,
}

/// One selected observation: station, phase, pick of a, pick of b, weight.
type PairObs = (usize, Phase, Pick, Pick, f64);

/// Selected observations of one event pair (a < b).
#[derive(Clone, Debug, Default)]
struct PairSel {
    obs: Vec<PairObs>,
    /// Observations the pair could take before the MAXOBS cap (within
    /// MAXDIST, outliers removed): MINOBS is tested on these.
    n_cand: usize,
    /// (station, phase, pick of a, pick of b).
    outliers: Vec<(usize, Phase, Pick, Pick)>,
    n_p: usize,
    n_s: usize,
    n_far: usize,
}

struct Prepared {
    /// Event positions in the ellipsoidal frame (for station distances).
    xyz: Vec<[f64; 3]>,
    /// Event coordinates for inter-event separations.
    sep_geo: Vec<[f64; 3]>,
    sta_xy: Vec<[f64; 2]>,
    /// Usable picks of each event, sorted by (station, phase).
    picks: Vec<Vec<Pick>>,
    /// Whether the event takes part.
    ok: Vec<bool>,
}

fn prepare(
    events: &EventsRef<'_>,
    stations: &StationsRef<'_>,
    picks: &PicksRef<'_>,
    config: &Ph2dtConfig,
    result: &mut Ph2dtResult,
) -> Prepared {
    let n = events.len();
    let stats = &mut result.stats;
    let mut ok: Vec<bool> = (0..n).map(|i| events.is_valid(i)).collect();
    for (i, &v) in ok.iter().enumerate() {
        if !v {
            result.status[i] = Ph2dtStatus::InvalidEvent.code();
        }
    }
    for k in 0..picks.len() {
        let e = picks.event[k] as usize;
        if ok[e] && !picks.is_valid(k) {
            ok[e] = false;
            result.status[e] = Ph2dtStatus::InvalidPick.code();
            result.invalid_row[e] = k as i64;
        }
    }
    stats.failed_events = ok.iter().filter(|&&v| !v).count();
    let valid = (0..n).filter(|&i| ok[i]);
    let frame = LocalFrame::centroid(valid.map(|i| (events.lat[i], events.lon[i])));
    let xyz = (0..n)
        .map(|i| {
            let (x, y) = frame.to_xy(events.lat[i], events.lon[i]);
            [x, y, events.depth[i]]
        })
        .collect();
    let single = |v: f64| f64::from(v as f32);
    let sep_geo = (0..n)
        .map(|i| {
            [
                single(events.lat[i]),
                single(events.lon[i]),
                single(events.depth[i]),
            ]
        })
        .collect();
    let sta_xy = (0..stations.len())
        .map(|k| {
            let (x, y) = frame.to_xy(stations.lat[k], stations.lon[k]);
            [x, y]
        })
        .collect();
    let mut per_event: Vec<Vec<Pick>> = vec![Vec::new(); n];
    for k in 0..picks.len() {
        let e = picks.event[k] as usize;
        if !ok[e] {
            continue;
        }
        let station = picks.station[k] as usize;
        if !stations.is_valid(station) {
            stats.bad_station_picks += 1;
            continue;
        }
        let w = picks.weight[k];
        // As the original (probed, PORTING.md): a pick is used when its
        // weight is negative (flagged) or at least MINWGHT, weight 0 too.
        if w >= 0.0 && w < config.min_weight {
            stats.low_weight_picks += 1;
            continue;
        }
        per_event[e].push(Pick {
            station,
            phase: phase_at(&picks.phase, k),
            time: picks.time[k],
            weight: w,
            row: k,
        });
    }
    for list in &mut per_event {
        // Of repeated picks (same station and phase) the first in the input
        // wins. (The oracle pairs every duplicate when the event is the
        // first of a pair, writing repeated observations, and the first
        // one when it is the second; see PORTING.md.)
        list.sort_by_key(|p| (p.station, p.phase));
        let before = list.len();
        list.dedup_by_key(|p| (p.station, p.phase));
        stats.duplicate_picks += before - list.len();
    }
    Prepared {
        xyz,
        sep_geo,
        sta_xy,
        picks: per_event,
        ok,
    }
}

/// Distance (km) between two hypocentres given as (lat, lon, depth): a
/// flat projection of a sphere with [`KM_PER_DEGREE`] at the pair's mean
/// latitude. With coordinates rounded to single precision this reproduces
/// the oracle's separations (printed to 1 m in its log, and decisive when
/// two neighbours are nearly equidistant).
fn separation(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let coslat = (0.5 * (a[0] + b[0])).to_radians().cos();
    let (dx, dy) = flat_xy_km(a[0] - b[0], wrap_dlon(a[1] - b[1]), coslat, KM_PER_DEGREE);
    (dx * dx + dy * dy + (a[2] - b[2]).powi(2)).sqrt()
}

/// Events per parallel task of [`ph2dt`].
const EVENTS_PER_TASK: usize = 16;

/// The grid that finds the neighbours of the events (`geo`, those of `ok`)
/// within `max_sep`. East-west positions use the smallest cosine of latitude
/// in the catalog, so they are never further apart than [`separation`]
/// says, and the east axis closes around the globe.
fn event_grid(geo: &[[f64; 3]], ok: &[bool], max_sep: f64) -> PointGrid {
    let valid = || geo.iter().zip(ok).filter(|(_, ok)| **ok).map(|(p, _)| p);
    let km_per_lon = KM_PER_DEGREE
        * valid()
            .map(|p| p[0].to_radians().cos())
            .fold(1.0, f64::min)
            .max(0.0);
    let lon0 = valid().next().map_or(0.0, |p| p[1]);
    let points: Vec<[f64; 3]> = geo
        .iter()
        .zip(ok)
        .map(|(p, ok)| {
            if !ok {
                return [f64::NAN; 3];
            }
            // East of lon0 within +-180 degrees, so the extent of a catalog
            // that straddles the antimeridian stays small.
            let east = wrap_dlon(p[1] - lon0) * km_per_lon;
            [east, p[0] * KM_PER_DEGREE, p[2]]
        })
        .collect();
    PointGrid::new(&points, max_sep, Some(360.0 * km_per_lon))
}

/// Events within MAXSEP of event `i`, nearest first (ties by row).
fn neighbours<'a>(
    grid: &'a PointGrid,
    geo: &'a [[f64; 3]],
    i: usize,
) -> impl Iterator<Item = (usize, f64)> + 'a {
    grid.nearest(i, move |j| separation(&geo[i], &geo[j]))
}

/// Common observations of the pair (`a`, `b`), with `a` < `b`.
fn select_pair(prep: &Prepared, a: usize, b: usize, sep: f64, config: &Ph2dtConfig) -> PairSel {
    let mid = [
        0.5 * (prep.xyz[a][0] + prep.xyz[b][0]),
        0.5 * (prep.xyz[a][1] + prep.xyz[b][1]),
    ];
    let (pa, pb) = (&prep.picks[a], &prep.picks[b]);
    let mut sel = PairSel::default();
    // (flagged, distance, station, phase, pick a, pick b, weight)
    let mut cand: Vec<(bool, f64, usize, Phase, Pick, Pick, f64)> = Vec::new();
    let (mut ia, mut ib) = (0, 0);
    while ia < pa.len() && ib < pb.len() {
        let (x, y) = (pa[ia], pb[ib]);
        let kx = (x.station, x.phase);
        let ky = (y.station, y.phase);
        if kx < ky {
            ia += 1;
            continue;
        }
        if ky < kx {
            ib += 1;
            continue;
        }
        ia += 1;
        ib += 1;
        match x.phase {
            Phase::P => sel.n_p += 1,
            Phase::S => sel.n_s += 1,
        }
        let s = prep.sta_xy[x.station];
        let dist = (s[0] - mid[0]).hypot(s[1] - mid[1]);
        if dist > config.max_dist {
            sel.n_far += 1;
            continue;
        }
        let v = match x.phase {
            Phase::P => OUTLIER_VP,
            Phase::S => OUTLIER_VS,
        };
        if (x.time - y.time).abs() > sep / v + OUTLIER_SLACK {
            sel.outliers.push((x.station, x.phase, x, y));
            continue;
        }
        let flagged = x.weight < 0.0 || y.weight < 0.0;
        let w = 0.5 * (x.weight.abs() + y.weight.abs());
        cand.push((flagged, dist, x.station, x.phase, x, y, w));
    }
    // Flagged observations first, then by distance from the pair.
    cand.sort_by(|p, q| {
        q.0.cmp(&p.0)
            .then(p.1.total_cmp(&q.1))
            .then(p.2.cmp(&q.2))
            // S before P at the same station (matches the oracle's choice
            // when MAXOBS falls between them).
            .then(q.3.cmp(&p.3))
    });
    sel.n_cand = cand.len();
    let mut unflagged = 0;
    for c in cand {
        if !c.0 {
            if unflagged == config.max_obs {
                continue;
            }
            unflagged += 1;
        }
        sel.obs.push((c.2, c.3, c.4, c.5, c.6));
    }
    sel
}

/// Observations a strong neighbour needs.
fn strong_count(config: &Ph2dtConfig) -> usize {
    config.min_lnk.max(config.min_obs).max(1)
}

/// How far event `i` scans its neighbours, nearest first, until it has
/// MAXNGH strong ones: the last neighbour it examines (separation, row),
/// if any, and its number of strong neighbours.
fn scan(prep: &Prepared, grid: &PointGrid, i: usize, config: &Ph2dtConfig) -> Scan {
    let mut out = Scan {
        last: None,
        strong: 0,
    };
    if !prep.ok[i] {
        return out;
    }
    for (j, sep) in neighbours(grid, &prep.sep_geo, i) {
        if out.strong >= config.max_ngh {
            break;
        }
        let sel = select_pair(prep, i.min(j), i.max(j), sep, config);
        if sel.n_cand >= strong_count(config) {
            out.strong += 1;
        }
        out.last = Some((sep, j));
    }
    out
}

/// What pass 1 of [`ph2dt`] keeps per event (no neighbour lists, so that
/// memory stays bounded by the output; pass 2 replays the search).
#[derive(Clone, Copy, Debug)]
struct Scan {
    /// The last neighbour examined (separation, row).
    last: Option<(f64, usize)>,
    /// Number of strong neighbours found.
    strong: usize,
}

/// A written observation, compactly (24 bytes instead of the 104 of a
/// [`PairObs`]): the pick times are looked up by row when the output is
/// assembled.
#[derive(Clone, Copy)]
struct Kept {
    weight: f64,
    station: u32,
    /// Pick rows of the lower and the higher event row of the pair.
    rows: [u32; 2],
    phase: Phase,
}

impl Kept {
    fn new(&(station, phase, a, b, weight): &PairObs) -> Self {
        Self {
            weight,
            station: index32(station),
            rows: [index32(a.row), index32(b.row)],
            phase,
        }
    }
}

/// What one event contributes to the output: the pairs it owns that are
/// written (neighbour row, separation, observations), the outliers of all
/// pairs it owns (neighbour row, separation, station, phase, picks), and
/// the counts of all pairs it owns. Rejected pairs keep only their counts,
/// and pass 1 keeps no neighbour lists ([`Scan`]), so what outlives one
/// event's search is bounded by the output
/// (`ph2dt::tests::memory_is_bounded_by_the_output`).
#[derive(Default)]
struct Owned {
    pairs: Vec<(usize, f64, Vec<Kept>)>,
    outliers: Vec<(usize, f64, usize, Phase, Pick, Pick)>,
    n_p: usize,
    n_s: usize,
    n_far: usize,
}

/// Form catalog differential times from absolute picks.
///
/// Column lengths, indices and phase codes are checked (errors); events
/// with invalid values, or with a pick with a non-finite time or weight,
/// fail alone and are reported in [`Ph2dtResult::status`].
pub fn ph2dt(
    events: EventsRef<'_>,
    stations: StationsRef<'_>,
    picks: PicksRef<'_>,
    config: &Ph2dtConfig,
) -> Result<Ph2dtResult> {
    ph2dt_limited(events, stations, picks, config, MAX_DIFF_TIMES)
}

/// [`ph2dt`] keeping at most `max_rows` differential times and outliers.
fn ph2dt_limited(
    events: EventsRef<'_>,
    stations: StationsRef<'_>,
    picks: PicksRef<'_>,
    config: &Ph2dtConfig,
    max_rows: usize,
) -> Result<Ph2dtResult> {
    events.validate()?;
    stations.validate()?;
    picks.validate(events.len(), stations.len())?;
    config.validate()?;
    let n = events.len();
    let mut result = Ph2dtResult {
        status: vec![Ph2dtStatus::Unlinked.code(); n],
        invalid_row: vec![crate::data::NO_ROW; n],
        ..Default::default()
    };
    let prep = prepare(&events, &stations, &picks, config, &mut result);
    let grid = event_grid(&prep.sep_geo, &prep.ok, config.max_sep);

    // Each event independently scans its neighbours, nearest first, until
    // MAXNGH strong neighbours are found. The pair content does not depend
    // on which event examines it; a pair belongs to the first event (by
    // row) that examines it. Pass 1 finds how far each event scans; pass 2
    // keeps the pairs each event owns.
    // (Events per task: one event is a few microseconds of work.)
    let first: Vec<Scan> = (0..n)
        .into_par_iter()
        .with_min_len(EVENTS_PER_TASK)
        .map(|i| scan(&prep, &grid, i, config))
        .collect();
    let examined_by = |j: usize, i: usize, sep: f64| match first[j].last {
        Some((s, k)) => sep.total_cmp(&s).then(i.cmp(&k)).is_le(),
        None => false,
    };
    // Output rows kept so far, over all events: once past the limit the
    // events stop keeping rows and the call fails (the total only grows,
    // so the outcome does not depend on the order of the events).
    let rows = AtomicUsize::new(0);
    let owned: Vec<Owned> = (0..n)
        .into_par_iter()
        .with_min_len(EVENTS_PER_TASK)
        .map(|i| {
            let mut own = Owned::default();
            let Some(last) = first[i].last else {
                return own;
            };
            // The neighbours pass 1 examined, up to and including `last`.
            let examined = neighbours(&grid, &prep.sep_geo, i).scan(false, |done, (j, sep)| {
                (!*done).then(|| {
                    *done = (sep, j) == last;
                    (j, sep)
                })
            });
            for (j, sep) in examined {
                if !(j > i || !examined_by(j, i, sep)) {
                    continue;
                }
                let sel = select_pair(&prep, i.min(j), i.max(j), sep, config);
                own.n_p += sel.n_p;
                own.n_s += sel.n_s;
                own.n_far += sel.n_far;
                let written = sel.n_cand >= config.min_obs && !sel.obs.is_empty();
                let new = sel.outliers.len() + if written { sel.obs.len() } else { 0 };
                if rows.fetch_add(new, Ordering::Relaxed) + new > max_rows {
                    continue;
                }
                own.outliers.extend(
                    sel.outliers
                        .into_iter()
                        .map(|(station, phase, a, b)| (j, sep, station, phase, a, b)),
                );
                if written {
                    own.pairs
                        .push((j, sep, sel.obs.iter().map(Kept::new).collect()));
                }
            }
            own
        })
        .collect();
    let total = rows.into_inner();
    if total > max_rows {
        let rule = format!(
            "ph2dt must keep at most {max_rows}, outliers included; lower max_neighbors, \
             max_observations or max_separation"
        );
        return Err(CheckError::new(Kind::TooLarge, "differential times", rule).into());
    }

    let kept: usize = owned
        .iter()
        .flat_map(|o| o.pairs.iter().map(|p| p.2.len()))
        .sum();
    result.dt.reserve(kept);
    let stats = &mut result.stats;
    let mut in_pair = vec![false; n];
    let (mut n_obs, mut sum_off, mut n_strong, mut sum_off_strong) = (0usize, 0.0, 0usize, 0.0);
    let mut max_strong = f64::NAN;
    // (Each event's selections are freed once copied.)
    for (i, own) in owned.into_iter().enumerate() {
        if prep.ok[i] && first[i].strong < config.max_ngh {
            stats.weakly_linked_events += 1;
        }
        stats.p_pairs_total += own.n_p;
        stats.s_pairs_total += own.n_s;
        stats.far_observations += own.n_far;
        stats.outliers += own.outliers.len();
        // Selections hold the lower row first; orient them as (i, j).
        let orient = |j: usize, a: Pick, b: Pick| if i > j { (b, a) } else { (a, b) };
        for &(j, sep, station, phase, a, b) in &own.outliers {
            let (p1, p2) = orient(j, a, b);
            let o = &mut result.outliers;
            o.ev1.push(i as i64);
            o.ev2.push(j as i64);
            o.station.push(station as i64);
            o.phase.push(phase.code());
            o.separation.push(sep);
            o.tt1.push(p1.time);
            o.tt2.push(p2.time);
            o.pick1.push(p1.row as i64);
            o.pick2.push(p2.row as i64);
        }
        for (j, sep, obs) in &own.pairs {
            let (j, sep) = (*j, *sep);
            // Pick rows as (i, j).
            let swap = usize::from(i > j);
            in_pair[i] = true;
            in_pair[j] = true;
            stats.linked_pairs += 1;
            n_obs += obs.len();
            sum_off += sep;
            if obs.len() >= config.min_lnk {
                n_strong += 1;
                sum_off_strong += sep;
                max_strong = if max_strong.is_nan() {
                    sep
                } else {
                    max_strong.max(sep)
                };
            }
            for k in obs {
                let (r1, r2) = (k.rows[swap] as usize, k.rows[1 - swap] as usize);
                result.dt.push(CatalogObs {
                    ev1: i,
                    ev2: j,
                    station: k.station as usize,
                    tt1: picks.time[r1],
                    tt2: picks.time[r2],
                    weight: k.weight,
                    phase: k.phase,
                    picks: (r1 as i64, r2 as i64),
                });
                match k.phase {
                    Phase::P => stats.p_selected += 1,
                    Phase::S => stats.s_selected += 1,
                }
            }
        }
    }
    let ratio = |a: f64, b: usize| if b > 0 { a / b as f64 } else { f64::NAN };
    stats.avg_links_per_pair = ratio(n_obs as f64, stats.linked_pairs);
    stats.avg_offset = ratio(sum_off, stats.linked_pairs);
    stats.avg_offset_strong = ratio(sum_off_strong, n_strong);
    stats.max_offset_strong = max_strong;
    for (i, linked) in in_pair.iter().enumerate() {
        if *linked {
            result.status[i] = Ph2dtStatus::Linked.code();
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Events, Picks, Stations};
    use crate::error::Error;
    use approx::assert_abs_diff_eq;

    /// Events on a line at 1 km spacing, stations on a ring, exact picks in
    /// a 6 km/s half space.
    fn setup(n_ev: usize, n_sta: usize) -> (Events, Stations, Picks) {
        let frame = LocalFrame::new(36.0, -120.0);
        let mut ev = Events::default();
        for i in 0..n_ev {
            let (lat, lon) = frame.to_latlon(i as f64, 0.0);
            ev.push(100 + i as i64, 0.0, [lat, lon, 8.0, 1.0, 0.0, 0.0, 0.0]);
        }
        let mut st = Stations::default();
        for k in 0..n_sta {
            let az = k as f64 / n_sta as f64 * std::f64::consts::TAU;
            let r = 10.0 + 5.0 * k as f64;
            let (lat, lon) = frame.to_latlon(r * az.sin(), r * az.cos());
            st.push(&format!("S{k}"), lat, lon, 0.0);
        }
        let mut pk = Picks::default();
        for i in 0..n_ev {
            for k in 0..n_sta {
                let (x, y) = frame.to_xy(st.lat[k], st.lon[k]);
                let d = ((x - i as f64).powi(2) + y * y + 64.0).sqrt();
                pk.push(i, k, d / 6.0, 1.0, Phase::P);
                pk.push(i, k, d / 3.5, 0.5, Phase::S);
            }
        }
        (ev, st, pk)
    }

    #[test]
    fn all_pairs_small_cluster() {
        let (ev, st, pk) = setup(4, 6);
        let cfg = Ph2dtConfig {
            max_sep: 5.0,
            max_ngh: 10,
            min_lnk: 1,
            min_obs: 1,
            max_obs: 100,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
        assert_eq!(r.stats.linked_pairs, 6);
        assert_eq!(r.dt.len(), 6 * 12);
        assert_eq!(r.stats.p_selected, 36);
        assert_eq!(r.stats.s_selected, 36);
        assert_eq!(r.status, vec![0, 0, 0, 0]);
        assert_eq!(r.invalid_row, vec![-1; 4]);
        assert!(r.outliers.ev1.is_empty());
        assert_eq!(r.stats.weakly_linked_events, 4);
        // Weights average the two picks.
        let s = r.dt.phase.iter().position(|&p| p == 1).unwrap();
        assert_abs_diff_eq!(r.dt.weight[s], 0.5);
        // Travel times are carried in the pair orientation, with the pick
        // rows they came from.
        for k in 0..r.dt.len() {
            let (a, b) = (r.dt.ev1[k], r.dt.ev2[k]);
            assert_ne!(a, b);
            let (p1, p2) = (r.dt.pick1[k] as usize, r.dt.pick2[k] as usize);
            assert_eq!((pk.event[p1], pk.event[p2]), (a, b));
            assert_eq!(pk.station[p1], r.dt.station[k]);
            assert_eq!(pk.phase[p2], r.dt.phase[k]);
            assert_eq!((pk.time[p1], pk.time[p2]), (r.dt.tt1[k], r.dt.tt2[k]));
        }
        assert_abs_diff_eq!(r.stats.avg_links_per_pair, 12.0);
        // Separations use a spherical Earth; the events were placed on the
        // ellipsoid, 0.3% apart in scale.
        assert_abs_diff_eq!(
            r.stats.avg_offset,
            (3.0 * 1.0 + 2.0 * 2.0 + 3.0) / 6.0,
            epsilon = 5e-3
        );
        assert_abs_diff_eq!(r.stats.max_offset_strong, 3.0, epsilon = 1e-2);
    }

    #[test]
    fn neighbour_limits_and_max_obs() {
        let (ev, st, pk) = setup(8, 10);
        let cfg = Ph2dtConfig {
            max_sep: 100.0,
            max_ngh: 2,
            min_lnk: 8,
            min_obs: 8,
            max_obs: 9,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
        // Every pair keeps the nine observations nearest to it.
        assert_eq!(r.dt.len(), r.stats.linked_pairs * 9);
        assert_eq!(r.stats.weakly_linked_events, 0);
        // Each event examines its two nearest neighbours; on a line with 1
        // km spacing the union is (0, 2), (5, 7) and the seven adjacent
        // pairs.
        assert_eq!(r.stats.linked_pairs, 9);
        let mut pairs: Vec<(i64, i64)> =
            r.dt.ev1
                .iter()
                .zip(&r.dt.ev2)
                .map(|(a, b)| (*a.min(b), *a.max(b)))
                .collect();
        pairs.dedup();
        assert!(pairs.contains(&(0, 2)) && pairs.contains(&(5, 7)));
        assert!(r.stats.max_offset_strong <= 2.0 + 1e-6);
        // MINOBS above MAXOBS: as in the original ph2dt, MINOBS and the
        // strong-neighbour count apply to the 20 observations a pair could
        // take, not to the 3 it keeps, so each event still finds its two
        // strong neighbours and the same 9 pairs keep 3 observations each.
        let r3 = ph2dt(
            ev.view(),
            st.view(),
            pk.view(),
            &Ph2dtConfig {
                min_obs: 12,
                max_obs: 3,
                ..cfg.clone()
            },
        )
        .unwrap();
        assert_eq!(r3.stats.linked_pairs, 9);
        assert_eq!(r3.stats.weakly_linked_events, 0);
        assert_eq!(r3.dt.len(), 9 * 3);
        // MINOBS above the available count drops every pair.
        let cfg2 = Ph2dtConfig {
            min_obs: 30,
            max_obs: 50,
            ..cfg
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg2).unwrap();
        assert!(r.dt.is_empty());
        assert_eq!(r.status, vec![1; 8]);
        assert_eq!(r.stats.weakly_linked_events, 8);
        assert!(r.stats.avg_offset.is_nan() && r.stats.max_offset_strong.is_nan());
    }

    /// Picks of any weight are used from MINWGHT 0 on, those of weight 0
    /// and below 1e-5 too, as by the original (probed with ph2dt,
    /// PORTING.md); with a positive MINWGHT those below it are not.
    #[test]
    fn light_picks_are_used_from_min_weight_on() {
        let (ev, st, mut pk) = setup(2, 4);
        let n = pk.len();
        let cfg = Ph2dtConfig {
            max_sep: 5.0,
            min_lnk: 1,
            min_obs: 1,
            ..Default::default()
        };
        for (weight, min_weight, used) in [
            (0.0, 0.0, true),
            (-0.0, 0.0, true),
            (9e-6, 0.0, true),
            (9e-6, 9e-6, true),
            (1e-5, 0.0, true),
            (0.0, 1e-9, false),
            (0.0, cfg.min_weight, false),
            (9e-6, 1e-5, false),
        ] {
            pk.weight.fill(weight);
            let cfg = Ph2dtConfig { min_weight, ..cfg };
            let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
            let want = if used { (0, n / 2) } else { (n, 0) };
            let got = (r.stats.low_weight_picks, r.dt.weight.len());
            assert_eq!(got, want, "{weight} at MINWGHT {min_weight}");
            assert!(r.dt.weight.iter().all(|&w| w == weight));
        }
    }

    #[test]
    fn flagged_weights_outliers_and_filters() {
        let (ev, st, mut pk) = setup(2, 4);
        // Event 0, station 0, P: flagged. Station 1 P of event 1: outlier.
        // Station 2 S of event 0: weight below MINWGHT.
        let find = |pk: &Picks, e: i64, s: i64, ph: i64| {
            (0..pk.len())
                .find(|&k| pk.event[k] == e && pk.station[k] == s && pk.phase[k] == ph)
                .unwrap()
        };
        let k = find(&pk, 0, 0, 0);
        pk.weight[k] = -0.3;
        let outlier = find(&pk, 1, 1, 0);
        pk.time[outlier] += 2.0;
        let k = find(&pk, 0, 2, 1);
        pk.weight[k] = 0.05;
        // A duplicate pick and a zero-weight pick.
        pk.push(0, 3, 1.0, 1.0, Phase::P);
        pk.push(1, 3, 1.0, 0.0, Phase::S);
        let cfg = Ph2dtConfig {
            min_weight: 0.1,
            max_sep: 5.0,
            min_lnk: 1,
            min_obs: 1,
            max_obs: 1,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
        assert_eq!(r.stats.low_weight_picks, 2);
        assert_eq!(r.stats.duplicate_picks, 1);
        assert_eq!(r.outliers.ev1.len(), 1);
        assert_eq!(r.outliers.station[0], 1);
        assert_eq!(r.outliers.pick2[0], outlier as i64);
        assert_eq!(pk.event[r.outliers.pick1[0] as usize], 0);
        assert_abs_diff_eq!(r.outliers.separation[0], 1.0, epsilon = 5e-3);
        // The flagged pick plus MAXOBS = 1 other observation.
        assert_eq!(r.dt.len(), 2);
        assert_eq!(r.dt.station[0], 0);
        assert_abs_diff_eq!(r.dt.weight[0], 0.65);
        // MINOBS above MAXOBS is reachable through flagged picks.
        let r2 = ph2dt(
            ev.view(),
            st.view(),
            pk.view(),
            &Ph2dtConfig {
                min_obs: 2,
                ..cfg.clone()
            },
        )
        .unwrap();
        assert_eq!(r2.dt.len(), 2);
        // MINOBS is tested on the 6 observations the pair could take (the
        // 8 common ones less the outlier and the light pick), not on the 2
        // it keeps.
        for (min_obs, kept) in [(3, 2), (6, 2), (7, 0)] {
            let r3 = ph2dt(
                ev.view(),
                st.view(),
                pk.view(),
                &Ph2dtConfig {
                    min_obs,
                    ..cfg.clone()
                },
            )
            .unwrap();
            assert_eq!(r3.dt.len(), kept, "MINOBS {min_obs}");
        }
        // A negative MAXDIST is an error (the original keeps no station).
        let negative = Ph2dtConfig {
            max_dist: -1.0,
            ..cfg.clone()
        };
        let err = ph2dt(ev.view(), st.view(), pk.view(), &negative).unwrap_err();
        assert_eq!(
            err.to_string(),
            "MAXDIST: must not be negative (it would keep no station), got -1000 m \
             (-1 km in a control file)"
        );
        // MAXDIST excludes every station.
        let cfg2 = Ph2dtConfig {
            max_dist: 1.0,
            ..cfg
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg2).unwrap();
        assert!(r.dt.is_empty());
        assert!(r.stats.far_observations > 0);
    }

    #[test]
    fn invalid_data_fail_single_events() {
        let (mut ev, mut st, mut pk) = setup(4, 6);
        ev.depth[1] = f64::NAN;
        let bad = (0..pk.len()).find(|&k| pk.event[k] == 2).unwrap() + 3;
        pk.weight[bad] = f64::INFINITY;
        pk.time[bad + 1] = f64::NAN;
        st.lat[5] = f64::NAN;
        let cfg = Ph2dtConfig {
            max_sep: 5.0,
            min_lnk: 1,
            min_obs: 1,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
        assert_eq!(r.status, vec![0, 2, 3, 0]);
        assert_eq!(r.invalid_row, vec![-1, -1, bad as i64, -1]);
        assert_eq!(r.stats.failed_events, 2);
        // Station 5 is dropped for the two valid events (P and S each).
        assert_eq!(r.stats.bad_station_picks, 4);
        assert_eq!(r.stats.linked_pairs, 1);
        assert!(r.dt.station.iter().all(|&s| s != 5));
        assert!(r.dt.ev1.iter().chain(&r.dt.ev2).all(|&e| e == 0 || e == 3));
    }

    #[test]
    fn errors_and_degenerate_input() {
        let (ev, st, pk) = setup(3, 3);
        let bad = Ph2dtConfig {
            max_sep: f64::NAN,
            ..Default::default()
        };
        assert!(ph2dt(ev.view(), st.view(), pk.view(), &bad).is_err());
        let zero = Ph2dtConfig {
            max_sep: 0.0,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &zero).unwrap();
        assert!(r.dt.is_empty());
        // A tiny MAXSEP must not overflow the grid.
        let tiny = Ph2dtConfig {
            max_sep: 1e-310,
            ..Default::default()
        };
        assert!(
            ph2dt(ev.view(), st.view(), pk.view(), &tiny)
                .unwrap()
                .dt
                .is_empty()
        );
        let empty = Events::default();
        let none = Picks::default();
        let r = ph2dt(
            empty.view(),
            st.view(),
            none.view(),
            &Ph2dtConfig::default(),
        )
        .unwrap();
        assert!(r.dt.is_empty() && r.status.is_empty());
        let mut bad_pk = pk.clone();
        bad_pk.event[0] = 99;
        assert!(ph2dt(ev.view(), st.view(), bad_pk.view(), &Ph2dtConfig::default()).is_err());
    }

    #[test]
    fn output_limit() {
        let (ev, st, pk) = setup(6, 8);
        let c = Ph2dtConfig {
            max_ngh: 10,
            ..Default::default()
        };
        let full = ph2dt(ev.view(), st.view(), pk.view(), &c).unwrap();
        let rows = full.dt.len() + full.outliers.ev1.len();
        assert!(rows > 0);
        let exact = ph2dt_limited(ev.view(), st.view(), pk.view(), &c, rows).unwrap();
        assert_eq!(exact, full);
        assert!(matches!(
            ph2dt_limited(ev.view(), st.view(), pk.view(), &c, rows - 1),
            Err(Error::Check(e)) if e.kind == Kind::TooLarge
        ));
    }

    /// Memory stays bounded by the output: colocated events that never
    /// find a strong neighbour each examine every other event, but nothing
    /// of those searches outlives them. Peak bytes held, counted exactly by
    /// the test allocator on one thread: 419,180 B at 1,000 events and
    /// 837,140 B at 2,000. (Keeping the examined lists, 16 B per examined
    /// pair, took 16.8 MB and 66.4 MB.) Caps 30% above, and linear growth.
    #[test]
    fn memory_is_bounded_by_the_output() {
        let run = |n: usize| {
            let mut ev = Events::default();
            let mut pk = Picks::default();
            for i in 0..n {
                let d = 0.1 * (i as f64 / n as f64);
                ev.push(i as i64, 0.0, [36.0, -120.0, 8.0 + d, 1.0, 0.0, 0.0, 0.0]);
                pk.push(i, 0, 1.0, 1.0, Phase::P);
            }
            let mut st = Stations::default();
            st.push("A", 36.1, -120.0, 0.0);
            let (r, peak) = crate::test_alloc::peak_bytes(|| {
                ph2dt(ev.view(), st.view(), pk.view(), &Default::default())
            });
            let r = r.unwrap();
            assert_eq!((r.dt.len(), r.outliers.ev1.len()), (0, 0));
            assert_eq!(r.stats.weakly_linked_events, n);
            peak
        };
        let (small, large) = (run(1000), run(2000));
        eprintln!("peak bytes: {small} at 1,000 events, {large} at 2,000");
        assert!(small < 545_000 && large < 1_089_000, "{small} {large}");
        assert!(large < 3 * small, "{small} {large}");
    }

    #[test]
    fn neighbours_across_the_antimeridian() {
        // Events at equal latitude and depth; the last pair straddles the
        // antimeridian 0.222 km apart, the others are over 1 km apart.
        let mut ev = Events::default();
        for (k, lon) in [0.0, 179.98, 179.999, -179.999].into_iter().enumerate() {
            ev.push(k as i64, 0.0, [0.0, lon, 5.0, f64::NAN, 0.0, 0.0, 0.0]);
        }
        let mut st = Stations::default();
        st.push("A", 0.0, 180.0, 0.0);
        let mut pk = Picks::default();
        for e in 0..4 {
            pk.push(e, 0, 1.0, 1.0, Phase::P);
        }
        let cfg = Ph2dtConfig {
            max_sep: 1.0,
            min_lnk: 1,
            min_obs: 1,
            ..Default::default()
        };
        let r = ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap();
        let mut pairs: Vec<(i64, i64)> =
            r.dt.ev1
                .iter()
                .zip(&r.dt.ev2)
                .map(|(a, b)| (*a, *b))
                .collect();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(2, 3)]);
        assert_eq!(r.status, vec![1, 1, 0, 0]);
        // 0.002 degrees, with coordinates rounded to single precision.
        assert_abs_diff_eq!(r.stats.avg_offset, 0.224, epsilon = 2e-3);
    }

    /// The neighbours are exactly the events within MAXSEP in (separation,
    /// row) order, as a sort of all pairs would give them: dense and sparse
    /// catalogs, the antimeridian, the poles, one around the globe, invalid
    /// events, coincident events and a MAXSEP of zero.
    #[test]
    fn neighbours_match_a_full_sort() {
        let check = |geo: &[[f64; 3]], ok: &[bool], max_sep: f64, what: &str| {
            let grid = event_grid(geo, ok, max_sep);
            for i in (0..geo.len()).filter(|&i| ok[i]) {
                let mut all: Vec<(usize, f64)> = (0..geo.len())
                    .filter(|&j| ok[j] && j != i)
                    .map(|j| (j, separation(&geo[i], &geo[j])))
                    .filter(|p| p.1 <= max_sep)
                    .collect();
                all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                let found: Vec<(usize, f64)> = neighbours(&grid, geo, i).collect();
                assert_eq!(found, all, "{what}, max_sep {max_sep}");
            }
        };
        let mut rng = seis_core::rng::Rng::new(11);
        // Centre and spread of the latitudes, of the longitudes (degrees),
        // and depth spread (km).
        let shapes = [
            ((37.0, 0.05), (-122.0, 0.05), 10.0),
            ((0.0, 0.02), (179.99, 0.02), 2.0),
            ((89.99, 0.02), (10.0, 0.02), 1.0),
            ((-60.0, 2.0), (0.0, 2.0), 600.0),
            ((60.0, 30.0), (0.0, 360.0), 10.0),
        ];
        for (k, (lat, lon, dspread)) in shapes.into_iter().enumerate() {
            let n = 150;
            let mut geo: Vec<[f64; 3]> = (0..n)
                .map(|_| {
                    let p = [
                        (lat.0 + lat.1 * (rng.uniform() - 0.5)).clamp(-90.0, 90.0),
                        lon.0 + lon.1 * (rng.uniform() - 0.5),
                        dspread * rng.uniform(),
                    ];
                    p.map(|v| f64::from(v as f32))
                })
                .collect();
            // Coincident events and events at equal separation.
            geo[1] = geo[0];
            geo[2] = geo[0];
            let ok: Vec<bool> = (0..n).map(|i| i % 17 != 5).collect();
            for max_sep in [0.0, 0.3, 2.0, 50.0, 1000.0] {
                check(&geo, &ok, max_sep, &format!("shape {k}"));
            }
        }
        // Latitudes and depths on a lattice, and a column of depths. As they
        // fill no volume, the cells are an eighth of MAXSEP wide: here one to
        // three steps, so that events lie on their boundaries, and many
        // separations tie at whole widths.
        for step in [0.1, 0.3, 0.7, 1.0 / 3.0, 0.05] {
            let lattice: Vec<[f64; 3]> = (0..64)
                .map(|k| (f64::from(k / 8), f64::from(k % 8)))
                .map(|(a, b)| [10.0 + a * step / KM_PER_DEGREE, 20.0, b * step])
                .collect();
            let column: Vec<[f64; 3]> = (0..400)
                .rev()
                .map(|k| [10.0, 20.0, f64::from(k) * step])
                .collect();
            for m in 1..=3 {
                let max_sep = 8.0 * f64::from(m) * step;
                check(&lattice, &[true; 64], max_sep, "lattice");
                check(&column, &[true; 400], max_sep, "column");
            }
        }
    }

    #[test]
    fn thread_count_determinism() {
        let (ev, st, pk) = setup(30, 12);
        let cfg = Ph2dtConfig {
            max_sep: 6.0,
            max_ngh: 4,
            min_lnk: 6,
            min_obs: 4,
            max_obs: 10,
            ..Default::default()
        };
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| ph2dt(ev.view(), st.view(), pk.view(), &cfg).unwrap())
        };
        // Debug strings compare NaN statistics as equal.
        assert_eq!(format!("{:?}", run(1)), format!("{:?}", run(4)));
    }
}
