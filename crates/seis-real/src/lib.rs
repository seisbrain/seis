//! A Rust port of REAL, the Rapid Earthquake Association and Location of
//! Zhang et al. (2019, Seismological Research Letters 90(6)).
//!
//! REAL is Copyright (c) 2019 Miao Zhang and released under the MIT
//! license (`LICENSE-REAL` in this crate); this port follows REAL.c at
//! commit 6435ace552d1efe72e633e8f82a5f9d8467f1049 of
//! <https://github.com/Dal-mzhang/REAL>. The great-circle metric is
//! written from Bullen's formulas and the random numbers of the simulated
//! annealing come from `seis_core::rng`, not from REAL's code.
//!
//! Each P pick, earliest first, starts a search: a grid around its station
//! (or around a fixed centre) is scanned, and at each node the picks inside
//! a window around the predicted P and S arrivals at every station are
//! counted; the node with the most picks (then the smallest spread of the
//! origin times they imply) gives a candidate event. Candidates closer in
//! time than `min_interevent_time` are thinned, each event takes its picks
//! again with a residual bound, outliers and picks claimed by two events
//! are resolved, and every event is relocated by very fast simulated
//! annealing (Ingber, 1989).
//!
//! Units are REAL's: degrees, km, s and km/s; seis's Python API converts.
//! `Config::legacy_real` reproduces REAL's results exactly; the default
//! mode fixes the deviations listed in `PORTING.md`.

#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod geo;
pub mod io;
pub mod model;
pub mod picks;

mod anneal;
mod search;
mod select;

use ndarray::ArrayView1;
use rayon::prelude::*;

pub use config::Config;
pub use error::{RealError, Result};
pub use model::{Model, Phase, Row, Table};

use geo::{KM_PER_DEG, Point};
use picks::{MAXTIME, Pick, StationPicks};

/// A station: position (degrees), elevation (km, up) and the network and
/// station codes REAL compares picks by (legacy mode) and writes.
#[derive(Clone, Debug, PartialEq)]
pub struct Station {
    /// Latitude (degrees).
    pub latitude: f64,
    /// Longitude (degrees).
    pub longitude: f64,
    /// Elevation (km, positive up).
    pub elevation: f64,
    /// Network code.
    pub network: String,
    /// Station code.
    pub code: String,
}

/// The picks, one row each: time (s), station (index into the stations),
/// phase (0 for P, 1 for S) and weight.
#[derive(Clone, Copy, Debug)]
pub struct Picks<'a> {
    /// Times (s after a reference; REAL's: the day of `-D`).
    pub time: ArrayView1<'a, f64>,
    /// Station of each pick.
    pub station: ArrayView1<'a, i64>,
    /// Phase of each pick: 0 for P, 1 for S.
    pub phase: ArrayView1<'a, i64>,
    /// Weight of each pick (e.g. a picker's probability).
    pub weight: ArrayView1<'a, f64>,
}

/// The settings an association used, with the computed defaults filled in.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    /// Half-width of the grid in latitude (degrees).
    pub search_radius: f64,
    /// Latitude spacing of the grid (degrees).
    pub grid_spacing: f64,
    /// Longitude spacing of the grid (degrees).
    pub longitude_spacing: f64,
    /// Latitude of equal spacing (degrees).
    pub latitude_center: f64,
    /// Only stations within this distance take part (degrees).
    pub association_cutoff_distance: f64,
    /// Average P velocity (km/s).
    pub vp0: f64,
    /// Average S velocity (km/s).
    pub vs0: f64,
    /// Velocity of the P elevation correction (km/s).
    pub surface_p_velocity: f64,
    /// Velocity of the S elevation correction (km/s).
    pub surface_s_velocity: f64,
    /// Travel time of P across one grid cell (s; REAL's `ptw`).
    pub p_window: f64,
    /// Travel time of S across one grid cell (s; `stw`).
    pub s_window: f64,
    /// The interevent time used (s; at least `nrt` S windows).
    pub min_interevent_time: f64,
    /// Events whose nearest station is farther are dropped (km; `dxmin`;
    /// infinite without `nxd`).
    pub max_nearest_distance: f64,
    /// The deepest depth searched (km): `max_depth` with the relocation, else
    /// the deepest node.
    pub max_depth: f64,
    /// Grid nodes in latitude, longitude and depth.
    pub grid_shape: (usize, usize, usize),
    /// Candidate events of the search (before any selection).
    pub n_candidates: usize,
    /// Events after the time selection (before the pick selection).
    pub n_selected: usize,
    /// Events left out only because the origin times of their picks spread by
    /// more than `std0`, in the search (those within the P travel time across
    /// the grid count as one, and as none beside a selected event) or after
    /// the pick selection.
    pub n_spread: usize,
    /// Selected events dropped because their nearest station is beyond
    /// `max_nearest_distance`.
    pub n_too_far: usize,
}

/// One pick of an event.
#[derive(Clone, Debug, PartialEq)]
pub struct EventPick {
    /// Row of the pick in the input.
    pub row: usize,
    /// Station (index).
    pub station: usize,
    /// Phase.
    pub phase: Phase,
    /// Time (s).
    pub time: f64,
    /// Weight of the pick.
    pub weight: f64,
    /// Residual at the grid origin (s; REAL's `phase_sel.txt`).
    pub grid_residual: f64,
    /// Azimuth from the station to the grid node (degrees; REAL's).
    pub grid_backazimuth: f64,
    /// Residual at the refined origin (s).
    pub residual: f64,
    /// Epicentral distance from the refined epicentre (degrees).
    pub distance: f64,
    /// Azimuth from the station to the refined epicentre (degrees).
    pub backazimuth: f64,
}

/// An event: REAL's grid origin (`catalog_sel.txt`) and its refined
/// origin (`hypolocSA.dat`), with its picks.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    /// Origin time of the grid node (s).
    pub grid_time: f64,
    /// Latitude of the grid node (degrees).
    pub grid_latitude: f64,
    /// Longitude of the grid node (degrees, in [−180, 180]).
    pub grid_longitude: f64,
    /// Depth of the grid node (km).
    pub grid_depth: f64,
    /// Standard deviation of the picks' residuals about their median (s).
    pub std: f64,
    /// Largest azimuthal gap (degrees).
    pub gap: f64,
    /// P picks.
    pub n_p: usize,
    /// S picks.
    pub n_s: usize,
    /// Stations with both a P and an S pick.
    pub n_p_and_s: usize,
    /// Picks weighted by distance (REAL's `psweig`).
    pub weight: f64,
    /// Refined origin time (s).
    pub time: f64,
    /// Refined latitude (degrees).
    pub latitude: f64,
    /// Refined longitude (degrees).
    pub longitude: f64,
    /// Refined depth (km).
    pub depth: f64,
    /// Distance-weighted root-mean-square residual at the refined origin
    /// (s).
    pub rms: f64,
    /// The picks, in REAL's order (by azimuth).
    pub picks: Vec<EventPick>,
}

/// The result of an association.
#[derive(Clone, Debug, PartialEq)]
pub struct Association {
    /// The events, by grid origin time.
    pub events: Vec<Event>,
    /// The settings used.
    pub resolved: Resolved,
}

/// Everything the stages share.
pub(crate) struct Ctx<'a> {
    pub legacy: bool,
    pub model: &'a Model,
    pub config: &'a Config,
    pub points: Vec<Point>,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub elev: Vec<f64>,
    /// Network and station codes as REAL's byte buffers (legacy), and the
    /// group of each station's codes.
    pub group: Vec<usize>,
    pub picks: Vec<StationPicks>,
    pub r: Resolved,
    pub rh: f64,
    pub dh: f64,
    pub center: Option<(f64, f64)>,
}

impl Ctx<'_> {
    /// The arc (degrees) from station `k` to `node`.
    #[inline]
    pub fn distance(&self, k: usize, node: &Point) -> f64 {
        self.points[k].distance(node, !self.legacy)
    }

    /// The travel time of `phase` from depth `depth` to station `k` at
    /// distance `distance`, with the station's elevation correction.
    #[inline]
    pub fn time(&self, phase: Phase, k: usize, distance: f64, depth: f64) -> f64 {
        let v = match phase {
            Phase::P => self.r.surface_p_velocity,
            Phase::S => self.r.surface_s_velocity,
        };
        self.model.time(phase, distance, depth, self.legacy, false) + self.elev[k] / v
    }

    /// REAL's distance weight of a station at `distance` (1 near, 0.5 at
    /// the cutoff).
    #[inline]
    pub fn weight(&self, distance: f64) -> f64 {
        (distance * std::f64::consts::PI / 3.0 / self.r.association_cutoff_distance).cos()
    }

    /// `t` clamped to REAL's [0, MAXTIME] in legacy mode.
    #[inline]
    pub fn lower(&self, t: f64) -> f64 {
        if self.legacy && t < 0.0 { 0.0 } else { t }
    }

    /// See [`Ctx::lower`].
    #[inline]
    pub fn upper(&self, t: f64) -> f64 {
        if self.legacy && t > MAXTIME {
            MAXTIME
        } else {
            t
        }
    }
}

/// The median of `values` (the mean of the middle two for an even count);
/// NaN for none.
pub(crate) fn median(values: &[f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    if n % 2 == 1 {
        v[n.div_ceil(2) - 1]
    } else {
        (v[n / 2] + v[n / 2 - 1]) / 2.0
    }
}

/// REAL's spread: `sqrt(Σ (x − center)² / (n − 1))`, summed in order.
pub(crate) fn spread(values: &[f64], center: f64) -> f64 {
    let mut sum = 0.0;
    for &x in values {
        sum += (x - center) * (x - center);
    }
    (sum / (values.len() as f64 - 1.0)).sqrt()
}

/// REAL's azimuthal gap of the sorted azimuths `backazimuth` (degrees).
pub(crate) fn gap(backazimuth: &[f64]) -> f64 {
    let mut gap0 = -100.0;
    for w in backazimuth.windows(2) {
        let g = w[1] - w[0];
        if g > gap0 {
            gap0 = g;
        }
    }
    if let (Some(first), Some(last)) = (backazimuth.first(), backazimuth.last()) {
        let g = 360.0 + first - last;
        if g > gap0 {
            gap0 = g;
        }
    }
    gap0
}

/// The P and S picks of each station, unsorted.
type Grouped = Vec<(Vec<Pick>, Vec<Pick>)>;

/// Checks the picks against the stations and groups them by station.
fn group_picks(stations: &[Station], picks: &Picks, legacy: bool) -> Result<Grouped> {
    let n = picks.time.len();
    if picks.station.len() != n || picks.phase.len() != n || picks.weight.len() != n {
        return Err(RealError::Input(format!(
            "pick arrays differ in length: time {}, station {}, phase {}, weight {}",
            n,
            picks.station.len(),
            picks.phase.len(),
            picks.weight.len()
        )));
    }
    let mut raw: Grouped = vec![(Vec::new(), Vec::new()); stations.len()];
    for row in 0..n {
        let time = picks.time[row];
        let weight = picks.weight[row];
        let k = picks.station[row];
        if !time.is_finite() || !weight.is_finite() {
            return Err(RealError::Input(format!(
                "pick {row} has a time or weight that is not finite"
            )));
        }
        let Some(k) = usize::try_from(k).ok().filter(|&k| k < stations.len()) else {
            return Err(RealError::Input(format!(
                "pick {row} refers to station {k}, but there are {} stations",
                stations.len()
            )));
        };
        // the default mode has no MAXTIME (legacy: see `legacy_prefix`)
        let pick = Pick { time, weight, row };
        match picks.phase[row] {
            0 => raw[k].0.push(pick),
            1 => raw[k].1.push(pick),
            other => {
                return Err(RealError::Input(format!(
                    "pick {row} has phase {other}; phases are 0 (P) and 1 (S)"
                )));
            }
        }
    }
    if legacy {
        legacy_prefix(&mut raw);
    }
    Ok(raw)
}

/// REAL's reading of picks after its `MAXTIME`: they become sentinels in
/// file order (REAL.c 366-367, 385-386), and `DetermineNg` (1667-1695)
/// then reads every station's list only up to one past the largest index
/// at which some list turns from a pick to a sentinel (its end included),
/// before the sort (496). So a station's picks listed after a late pick
/// may be left out too. The sentinels themselves are dropped.
fn legacy_prefix(raw: &mut Grouped) {
    let late = |p: &Pick| p.time > MAXTIME;
    let turn = |list: &[Pick]| {
        (1..=list.len()).find(|&j| list.get(j).is_none_or(late) && !late(&list[j - 1]))
    };
    let nps = raw
        .iter()
        .flat_map(|(p, s)| [turn(p), turn(s)])
        .flatten()
        .max()
        .unwrap_or(0)
        + 1;
    for (p, s) in raw.iter_mut() {
        for list in [p, s] {
            list.truncate(nps);
            list.retain(|x| !late(x));
        }
    }
}

/// The picks of each station sorted by time and thinned with the windows.
fn station_picks(raw: Grouped, p_window: f64, s_window: f64, legacy: bool) -> Vec<StationPicks> {
    raw.into_par_iter()
        .map(|(p, s)| {
            let p = picks::thin(p, p_window, legacy);
            let s = picks::thin(s, s_window, legacy);
            let p_time = p.iter().map(|x| x.time).collect();
            let s_time = s.iter().map(|x| x.time).collect();
            StationPicks {
                p,
                s,
                p_time,
                s_time,
            }
        })
        .collect()
}

/// Twice the median distance (degrees) from a station to its nearest
/// neighbour, or `None` with fewer than two stations or all co-located.
fn default_radius(points: &[Point]) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    let nearest: Vec<f64> = (0..points.len())
        .into_par_iter()
        .map(|i| {
            (0..points.len())
                .filter(|&j| j != i)
                .map(|j| points[i].distance(&points[j], true))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let r = 2.0 * median(&nearest);
    (r > 0.0).then_some(r)
}

/// The stations' extent (degrees): the distance between the corners of
/// their latitude and longitude ranges, REAL's (`legacy`), or with the
/// longitudes taken about their circular mean, so that a network across
/// the antimeridian has its own extent rather than the distance between
/// its two stations nearest to it.
fn extent(stations: &[Station], legacy: bool) -> f64 {
    let lon: Vec<f64> = if legacy {
        stations.iter().map(|s| s.longitude).collect()
    } else {
        let rad = std::f64::consts::PI / 180.0;
        let (sin, cos) = stations.iter().fold((0.0, 0.0), |(s, c), st| {
            (
                s + (st.longitude * rad).sin(),
                c + (st.longitude * rad).cos(),
            )
        });
        let mean = sin.atan2(cos) / rad;
        stations
            .iter()
            .map(|s| mean + (s.longitude - mean + 180.0).rem_euclid(360.0) - 180.0)
            .collect()
    };
    let lat_min = stations.iter().map(|s| s.latitude).fold(1.0e8, f64::min);
    let lat_max = stations.iter().map(|s| s.latitude).fold(-1.0e8, f64::max);
    let lon_min = lon.iter().copied().fold(1.0e8, f64::min);
    let lon_max = lon.iter().copied().fold(-1.0e8, f64::max);
    geo::distaz(lat_min, lon_min, lat_max, lon_max, !legacy).0
}

/// Associates `picks` recorded at `stations` into events with REAL's
/// method, using the travel times of `model`.
pub fn associate(
    stations: &[Station],
    picks: Picks,
    model: &Model,
    config: &Config,
) -> Result<Association> {
    let config = config.clone().checked()?;
    let legacy = config.legacy_real;
    for (i, s) in stations.iter().enumerate() {
        if !((-90.0..=90.0).contains(&s.latitude)
            && s.longitude.is_finite()
            && s.elevation.is_finite())
        {
            return Err(RealError::Input(format!(
                "station {i} needs a latitude in [-90, 90] and a finite longitude and elevation"
            )));
        }
    }
    let (vp0, vs0, surface) = match model {
        Model::Homogeneous { vp, vs } => {
            if !(vp.is_finite() && *vp > 0.0 && vs.is_finite() && *vs > 0.0) {
                return Err(RealError::Config(
                    "the velocities must be finite and positive".into(),
                ));
            }
            (
                config.vp0.unwrap_or(*vp),
                config.vs0.unwrap_or(*vs),
                Some((*vp, *vs)),
            )
        }
        Model::Table(t) if !(legacy || t.is_regular()) => {
            return Err(RealError::Table(
                "the travel-time table is not a regular grid; only legacy_real reads such \
                 tables (as REAL does)"
                    .into(),
            ));
        }
        Model::Table(t) if legacy && !t.is_complete() => {
            return Err(RealError::Table(
                "the travel-time table has nodes without an arrival (NaN); legacy_real reads \
                 only complete tables, as REAL has no such nodes"
                    .into(),
            ));
        }
        Model::Table(_) => match (config.vp0, config.vs0) {
            (Some(vp0), Some(vs0)) => (vp0, vs0, None),
            _ => {
                return Err(RealError::Config(
                    "vp0 and vs0 (average velocities for the windows) are required with a \
                     travel-time table"
                        .into(),
                ));
            }
        },
    };
    // the picks are checked before any shortcut
    let grouped = group_picks(stations, &picks, legacy)?;
    let (svp, svs) = surface.unwrap_or((vp0, vs0));
    let s_vp0 = config.surface_p_velocity.unwrap_or(svp);
    let s_vs0 = config.surface_s_velocity.unwrap_or(svs);

    let points: Vec<Point> = stations
        .iter()
        .map(|s| Point::new(s.latitude, s.longitude))
        .collect();
    let empty = |resolved| {
        Ok(Association {
            events: Vec::new(),
            resolved,
        })
    };
    let latcenter = config.latitude_center.unwrap_or_else(|| {
        stations.iter().map(|s| s.latitude).sum::<f64>() / stations.len().max(1) as f64
    });
    let Some(rx) = config.search_radius.or_else(|| default_radius(&points)) else {
        if stations.is_empty() {
            let r = Resolved {
                search_radius: f64::NAN,
                grid_spacing: f64::NAN,
                longitude_spacing: f64::NAN,
                latitude_center: latcenter,
                association_cutoff_distance: f64::NAN,
                vp0,
                vs0,
                surface_p_velocity: s_vp0,
                surface_s_velocity: s_vs0,
                p_window: f64::NAN,
                s_window: f64::NAN,
                min_interevent_time: f64::NAN,
                max_nearest_distance: f64::NAN,
                max_depth: config.max_depth,
                grid_shape: (0, 0, 0),
                n_candidates: 0,
                n_selected: 0,
                n_spread: 0,
                n_too_far: 0,
            };
            return empty(r);
        }
        return Err(RealError::Config(
            "search_radius has no default with fewer than two separate stations; give it".into(),
        ));
    };
    let dx = config.grid_spacing.unwrap_or(rx / 5.0);
    let (rh, dh) = (config.max_depth, config.depth_spacing);
    // REAL reads past its table for deeper nodes (zeros); refuse them
    if let Model::Table(t) = model
        && !legacy
        && rh > t.extent().1 + 1e-9
    {
        return Err(RealError::Config(format!(
            "max_depth ({rh} km) is deeper than the travel-time table ({} km)",
            t.extent().1
        )));
    }

    // the cutoff distance: REAL's 180 degrees unless given, within the
    // table (REAL: 0.05 degrees inside its -G extent, REAL.c:316; by
    // default the table's own extent), within the stations' extent
    // (REAL caps a given cutoff too; the default mode uses it as given)
    // Infinite is no limit: REAL's 180 degrees too, as its time windows are
    // multiples of the cutoff.
    let given = config
        .association_cutoff_distance
        .map(|d| if d.is_infinite() { 180.0 } else { d });
    let mut gcarc0 = given.unwrap_or(180.0);
    if legacy {
        if let Some(trx) = model.trx()
            && trx > 0.0
            && (gcarc0 == 180.0 || gcarc0 > trx - 0.05)
        {
            gcarc0 = trx - 0.05;
        }
    } else if let Model::Table(t) = model {
        let reach = t.extent().0;
        if reach <= 0.0 {
            return Err(RealError::Table(
                "the travel-time table reaches no distance beyond 0".into(),
            ));
        }
        // (the cutoff and the reach in m, rounded apart in degrees)
        if given.is_some_and(|g| g > reach * (1.0 + 1e-9)) {
            return Err(RealError::Config(
                "max_station_distance is beyond the travel-time table; give at most \
                 the table's largest distance"
                    .into(),
            ));
        }
        gcarc0 = gcarc0.min(reach);
    }
    let distmax = extent(stations, legacy);
    if (legacy || given.is_none()) && distmax < gcarc0 {
        gcarc0 = distmax;
    }

    let cos = (latcenter * std::f64::consts::PI / 180.0).cos();
    let dx2 = dx / cos;
    let rx2 = rx / cos;
    let cell =
        ((dx * KM_PER_DEG) * (dx * KM_PER_DEG) + (dx * KM_PER_DEG) * (dx * KM_PER_DEG) + dh * dh)
            .sqrt();
    let ptw = cell / vp0;
    let stw = cell / vs0;
    let mut tint = config.min_interevent_time;
    if tint < config.nrt * stw {
        tint = config.nrt * stw;
    }
    let nxd = config.nxd.or(legacy.then_some(0.5));
    let dxmin = nxd.map_or(f64::INFINITY, |nxd| nxd * gcarc0 * KM_PER_DEG);
    let nlat = (2.0 * rx / dx + 1.0) as i64;
    let nlon = (2.0 * rx2 / dx2 + 1.0) as i64;
    let ndep = (rh / dh + 1.0) as i64;
    let shape = [nlat, nlon, ndep].map(|n| n.max(0) as usize);
    seis_check::checked_product("the number of grid nodes", &shape, config::MAX_NODES)?;
    if tint >= 1.0e7 {
        return Err(RealError::Config(
            "min_interevent_time: must be below 1e7 s".into(),
        ));
    }

    let elev: Vec<f64> = stations
        .iter()
        .map(|s| {
            if config.use_elevation {
                s.elevation
            } else {
                0.0
            }
        })
        .collect();
    let mut groups = std::collections::HashMap::new();
    let group = stations
        .iter()
        .map(|s| {
            let next = groups.len();
            *groups
                .entry((s.network.clone(), s.code.clone()))
                .or_insert(next)
        })
        .collect();
    let station_picks = station_picks(grouped, ptw, stw, legacy);
    let resolved = Resolved {
        search_radius: rx,
        grid_spacing: dx,
        longitude_spacing: dx2,
        latitude_center: latcenter,
        association_cutoff_distance: gcarc0,
        vp0,
        vs0,
        surface_p_velocity: s_vp0,
        surface_s_velocity: s_vs0,
        p_window: ptw,
        s_window: stw,
        min_interevent_time: tint,
        max_nearest_distance: dxmin,
        max_depth: if config.sanum > 0 {
            rh
        } else {
            (ndep - 1) as f64 * dh
        },
        grid_shape: (shape[0], shape[1], shape[2]),
        n_candidates: 0,
        n_selected: 0,
        n_spread: 0,
        n_too_far: 0,
    };
    let mut ctx = Ctx {
        legacy,
        model,
        config: &config,
        points,
        lat: stations.iter().map(|s| s.latitude).collect(),
        lon: stations.iter().map(|s| s.longitude).collect(),
        elev,
        group,
        picks: station_picks,
        r: resolved,
        rh,
        dh,
        center: config.search_center,
    };
    if gcarc0.is_nan() || gcarc0 <= 0.0 || shape.contains(&0) {
        return empty(ctx.r);
    }
    let (candidates, spread) = search::search(&ctx);
    ctx.r.n_candidates = candidates.len();
    let selected = select::reselect_final(&ctx, candidates);
    ctx.r.n_selected = selected.len();
    // A stray pick beside an event may start the search at a node far from it,
    // whose origin time is off by up to the travel time across the grid.
    let across = 2.0 * rx * KM_PER_DEG / vp0;
    ctx.r.n_spread = select::count_apart(spread, &selected, tint.max(across));
    let (events, far, spread) = select::collect(&ctx, &selected, stations);
    ctx.r.n_too_far = far;
    ctx.r.n_spread += spread;
    let events = anneal::relocate(&ctx, events);
    Ok(Association {
        events,
        resolved: ctx.r,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics() {
        assert!(median(&[]).is_nan());
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(spread(&[1.0, 3.0], 2.0), 2.0f64.sqrt());
        assert_eq!(gap(&[10.0, 100.0, 200.0]), 170.0);
        assert_eq!(gap(&[]), -100.0);
    }
}
