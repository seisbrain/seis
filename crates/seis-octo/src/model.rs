//! Stations and velocity models (`VelocityModel.h`/`VelocityModel.cpp`).
//!
//! A model answers two questions: whether a pick can come from an event
//! anywhere in a space-time box ([`VelocityModel::contains`], used by the
//! octree search with the association model), and the travel time from a
//! point to a station ([`VelocityModel::travel_time`], used to locate
//! events and match picks with the location model).

use std::sync::Arc;

use crate::error::{PyOctoError, Result};
use crate::table::TravelTimeTable;
use crate::volume::{Volume, min_max_dist};
use seis_core::units::in_m;

/// The phase of a pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// P wave.
    P,
    /// S wave.
    S,
}

/// A station: position (km; `z` positive down, so `-elevation / 1000`)
/// and additive travel-time corrections (s) per phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    /// x (km).
    pub x: f64,
    /// y (km).
    pub y: f64,
    /// Depth (km, positive down; negative above the datum).
    pub z: f64,
    /// Added to predicted P travel times (s).
    pub p_residual: f64,
    /// Added to predicted S travel times (s).
    pub s_residual: f64,
}

impl Station {
    /// The correction of `phase` (`Station::residual`).
    #[inline]
    pub fn residual(&self, phase: Phase) -> f64 {
        match phase {
            Phase::P => self.p_residual,
            Phase::S => self.s_residual,
        }
    }
}

/// A homogeneous half-space (`VelocityModel0D`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Homogeneous {
    /// P velocity (km/s).
    pub p_velocity: f64,
    /// S velocity (km/s).
    pub s_velocity: f64,
    /// Arrival-time tolerance of [`VelocityModel::contains`] (s).
    pub tolerance: f64,
    /// Picks at stations farther than this (km, hypocentral) from a box
    /// are not in it.
    pub association_cutoff_distance: f64,
    /// Travel times to stations farther than this (km, hypocentral) are
    /// NaN.
    pub location_cutoff_distance: f64,
}

/// A 1D model of a travel-time table (`VelocityModel1D`): times by
/// epicentral distance and depth below the datum (the table's top, at
/// z = `datum`), with stations moved to the datum by an elevation
/// correction at the surface velocities.
#[derive(Clone, Debug)]
pub struct TableModel {
    /// The travel-time table (shared, not copied).
    pub table: Arc<TravelTimeTable>,
    /// Arrival-time tolerance of [`VelocityModel::contains`] (s).
    pub tolerance: f64,
    /// Picks at stations farther than this (km, epicentral) from a box are
    /// not in it.
    pub association_cutoff_distance: f64,
    /// Travel times to stations farther than this (km, epicentral) are
    /// NaN.
    pub location_cutoff_distance: f64,
    /// P velocity of the elevation correction (km/s).
    pub surface_p_velocity: f64,
    /// S velocity of the elevation correction (km/s).
    pub surface_s_velocity: f64,
    /// Depth (km, positive down) of the table's top, where the stations
    /// are put: the original's is 0 (sea level). Boxes above it are not
    /// reached and points above it have no travel time (NaN).
    pub datum: f64,
}

/// One travel-time table per station (`StationSpecificVelocityModel1D`):
/// each table has the station at depth `n_padding * delta` below its top,
/// so that events above the station are covered.
#[derive(Clone, Debug)]
pub struct StationTables {
    /// The table of each station, by station index (shared, not copied).
    pub tables: Vec<Arc<TravelTimeTable>>,
    /// Padding nodes above the station in every table.
    pub n_padding: u32,
    /// Arrival-time tolerance of [`VelocityModel::contains`] (s).
    pub tolerance: f64,
    /// Picks at stations farther than this (km, epicentral) from a box are
    /// not in it.
    pub association_cutoff_distance: f64,
}

/// A velocity model.
#[derive(Clone, Debug)]
pub enum VelocityModel {
    /// Constant velocities.
    Homogeneous(Homogeneous),
    /// A 1D travel-time table.
    Table(TableModel),
    /// A 1D travel-time table per station.
    StationTables(StationTables),
}

/// Picks to compute travel times for from many boxes (the location
/// search), with what depends only on their stations computed once per
/// box: their stations, each pick's station slot, phase and corrections.
#[derive(Default)]
pub(crate) struct PickSet {
    /// The stations, in order of first pick.
    stations: Vec<u32>,
    /// Per station index, its slot in `stations` (`u32::MAX` if none).
    slot_of: Vec<u32>,
    /// Per pick: slot, phase, the elevation correction (table models)
    /// and the station correction.
    picks: Vec<(u32, Phase, f64, f64)>,
}

/// Scratch of [`VelocityModel::travel_times`] for one box: per station
/// slot, the distance or the table cell.
pub(crate) type Parts = Vec<(f64, Option<(usize, f64)>)>;

impl PickSet {
    /// The set of the picks of `phases` at `pick_stations` (indices into
    /// `stations`), for `model`.
    pub(crate) fn fill(
        &mut self,
        model: &VelocityModel,
        pick_stations: impl Iterator<Item = (u32, Phase)>,
        stations: &[Station],
    ) {
        if self.slot_of.len() != stations.len() {
            self.slot_of = vec![u32::MAX; stations.len()];
        }
        for &s in &self.stations {
            self.slot_of[s as usize] = u32::MAX;
        }
        self.stations.clear();
        self.picks.clear();
        for (s, phase) in pick_stations {
            let slot = &mut self.slot_of[s as usize];
            if *slot == u32::MAX {
                *slot = self.stations.len() as u32;
                self.stations.push(s);
            }
            let st = &stations[s as usize];
            let elevation = match model {
                VelocityModel::Table(m) => m.lookup(st).elevation(phase),
                _ => 0.0,
            };
            self.picks
                .push((*slot, phase, elevation, st.residual(phase)));
        }
    }

    /// The travel time of each pick from a row of travel times by station
    /// and phase (`row[2 * station + phase]`), into `out`.
    pub(crate) fn gather(&self, row: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(self.picks.iter().map(|&(slot, phase, _, _)| {
            row[2 * self.stations[slot as usize] as usize + phase as usize]
        }));
    }
}

/// The original's cutoff when none is given (km).
pub(crate) const NO_CUTOFF: f64 = 1e9;

/// Check a velocity (km/s; the message in seis's m/s: models are built
/// from m/s in Python, the compatibility layer's km/s converted).
fn positive(name: &str, v: f64) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(PyOctoError::Config(format!(
            "{name} must be positive and finite, not {} m/s",
            in_m(v)
        )))
    }
}

/// Check a distance (km; the message in m, as [`positive`]).
fn non_negative(name: &str, v: f64) -> Result<()> {
    if v >= 0.0 && !v.is_nan() {
        Ok(())
    } else {
        Err(PyOctoError::Config(format!(
            "{name} must not be negative or NaN, not {} m",
            in_m(v)
        )))
    }
}

impl Homogeneous {
    /// A model with the original's defaults for the cutoffs (1e9 km).
    pub fn new(p_velocity: f64, s_velocity: f64, tolerance: f64) -> Self {
        Self {
            p_velocity,
            s_velocity,
            tolerance,
            association_cutoff_distance: NO_CUTOFF,
            location_cutoff_distance: NO_CUTOFF,
        }
    }

    /// The model, if its values are valid: positive finite velocities, a
    /// finite non-negative tolerance and non-negative cutoffs.
    pub fn checked(self) -> Result<Self> {
        positive("p_velocity", self.p_velocity)?;
        positive("s_velocity", self.s_velocity)?;
        check_tolerance(self.tolerance)?;
        non_negative(
            "association_cutoff_distance",
            self.association_cutoff_distance,
        )?;
        non_negative("location_cutoff_distance", self.location_cutoff_distance)?;
        Ok(self)
    }

    #[inline]
    fn velocity(&self, phase: Phase) -> f64 {
        match phase {
            Phase::P => self.p_velocity,
            Phase::S => self.s_velocity,
        }
    }

    /// The travel-time terms of `VelocityModel0D::contains` that depend
    /// on the box's space only (from its nearest and farthest points),
    /// or None beyond the association cutoff.
    #[inline]
    fn reach(&self, v: &Volume, phase: Phase, st: &Station) -> Option<(f64, f64)> {
        let (x0, x1) = min_max_dist(v.x, v.wx, st.x);
        let (y0, y1) = min_max_dist(v.y, v.wy, st.y);
        let (z0, z1) = min_max_dist(v.z, v.wz, st.z);
        let min_dist = (x0 * x0 + y0 * y0 + z0 * z0).sqrt();
        let mut max_dist = (x1 * x1 + y1 * y1 + z1 * z1).sqrt();
        // (finite inputs cannot give NaN distances; the original's check
        // of max_dist and the centroid distance for NaN is not needed)
        if min_dist > self.association_cutoff_distance {
            return None;
        }
        // std::min(max_dist, cutoff)
        if self.association_cutoff_distance < max_dist {
            max_dist = self.association_cutoff_distance;
        }
        let velocity = self.velocity(phase);
        Some((min_dist / velocity, max_dist / velocity))
    }

    /// The arrival-time window of `VelocityModel0D::contains`, from
    /// [`Homogeneous::reach`] (the original's sums, in its order).
    #[inline]
    fn window(&self, v: &Volume, (lo, hi): (f64, f64), phase: Phase, st: &Station) -> (f64, f64) {
        let residual = st.residual(phase);
        let t0 = v.t - v.wt / 2.0 + residual - self.tolerance + lo;
        let t1 = v.t + v.wt / 2.0 + residual + self.tolerance + hi;
        (t0, t1)
    }

    /// `VelocityModel0D::travel_time`.
    fn travel_time(&self, v: &Volume, phase: Phase, st: &Station) -> f64 {
        let velocity = self.velocity(phase);
        let dx = v.x - st.x;
        let dy = v.y - st.y;
        let dz = v.z - st.z;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > self.location_cutoff_distance {
            f64::NAN
        } else {
            dist / velocity + st.residual(phase)
        }
    }
}

fn check_tolerance(tolerance: f64) -> Result<()> {
    if tolerance.is_finite() && tolerance >= 0.0 {
        Ok(())
    } else {
        Err(PyOctoError::Config(format!(
            "tolerance must be finite and not negative, not {tolerance}"
        )))
    }
}

/// The parameters of a 1D table lookup for one station.
struct TableLookup<'a> {
    table: &'a TravelTimeTable,
    tolerance: f64,
    association_cutoff_distance: f64,
    location_cutoff_distance: f64,
    /// The elevation correction (s) of each phase is `-depth / velocity`
    /// (computed when needed).
    depth: f64,
    surface_p_velocity: f64,
    surface_s_velocity: f64,
}

impl TableLookup<'_> {
    #[inline]
    fn elevation(&self, phase: Phase) -> f64 {
        match phase {
            Phase::P => -self.depth / self.surface_p_velocity,
            Phase::S => -self.depth / self.surface_s_velocity,
        }
    }

    /// `VelocityModel1D::travel_time_for_station` with the station at
    /// (`sx`, `sy`).
    #[inline]
    fn travel_time(&self, v: &Volume, phase: Phase, sx: f64, sy: f64, residual: f64) -> f64 {
        let dx = v.x - sx;
        let dy = v.y - sy;
        let x = (dx * dx + dy * dy).sqrt();
        if x > self.location_cutoff_distance {
            return f64::NAN;
        }
        self.table.interpolate(x, v.z, phase) + self.elevation(phase) + residual
    }

    /// The extreme travel times of `VelocityModel1D::contains` from box
    /// `v` to the station at (`sx`, `sy`), which depend on the box's space
    /// only; None if the box cannot reach it.
    #[inline]
    fn reach(&self, v: &Volume, phase: Phase, sx: f64, sy: f64) -> Option<(f64, f64)> {
        let (x0, x1) = min_max_dist(v.x, v.wx, sx);
        let (y0, y1) = min_max_dist(v.y, v.wy, sy);
        let min_dist = (x0 * x0 + y0 * y0).sqrt();
        let mut max_dist = (x1 * x1 + y1 * y1).sqrt();
        if min_dist > self.association_cutoff_distance {
            return None;
        }
        if self.association_cutoff_distance < max_dist {
            max_dist = self.association_cutoff_distance;
        }
        // Boxes entirely above the datum cannot be reached.
        if v.z_max() < 0.0 {
            return None;
        }
        self.table.extreme_times(v, min_dist, max_dist, phase)
    }

    /// The arrival-time window of `VelocityModel1D::contains`, from
    /// [`TableLookup::reach`].
    #[inline]
    fn window(
        &self,
        v: &Volume,
        (min_tt, max_tt): (f64, f64),
        phase: Phase,
        residual: f64,
    ) -> (f64, f64) {
        let elevation = self.elevation(phase);
        let t0 = v.t_min() + min_tt + elevation + residual - self.tolerance;
        let t1 = v.t_max() + max_tt + elevation + residual + self.tolerance;
        (t0, t1)
    }
}

impl TableModel {
    /// A model of `table` with the original's defaults (no cutoffs,
    /// surface velocities 5.3 and 3.1 km/s).
    pub fn new(table: Arc<TravelTimeTable>, tolerance: f64) -> Self {
        Self {
            table,
            tolerance,
            association_cutoff_distance: NO_CUTOFF,
            location_cutoff_distance: NO_CUTOFF,
            surface_p_velocity: 5.3,
            surface_s_velocity: 3.1,
            datum: 0.0,
        }
    }

    /// The model, if its values are valid.
    pub fn checked(self) -> Result<Self> {
        if !self.datum.is_finite() {
            return Err(PyOctoError::Config(format!(
                "datum must be finite, not {}",
                self.datum
            )));
        }
        check_tolerance(self.tolerance)?;
        non_negative(
            "association_cutoff_distance",
            self.association_cutoff_distance,
        )?;
        non_negative("location_cutoff_distance", self.location_cutoff_distance)?;
        positive("surface_p_velocity", self.surface_p_velocity)?;
        positive("surface_s_velocity", self.surface_s_velocity)?;
        Ok(self)
    }

    /// The table lookup of station `st`, whose depth is taken from the
    /// datum (`st.z - 0.0` is `st.z`: the original's at datum 0).
    #[inline]
    fn lookup(&self, st: &Station) -> TableLookup<'_> {
        TableLookup {
            table: &self.table,
            tolerance: self.tolerance,
            association_cutoff_distance: self.association_cutoff_distance,
            location_cutoff_distance: self.location_cutoff_distance,
            depth: st.z - self.datum,
            surface_p_velocity: self.surface_p_velocity,
            surface_s_velocity: self.surface_s_velocity,
        }
    }

    /// Box `v` in the table's depth frame (exact at datum 0).
    #[inline]
    fn shifted(&self, v: &Volume) -> Volume {
        let mut shifted = *v;
        shifted.z = v.z - self.datum;
        shifted
    }
}

impl StationTables {
    /// The model, if its values are valid.
    pub fn checked(self) -> Result<Self> {
        check_tolerance(self.tolerance)?;
        non_negative(
            "association_cutoff_distance",
            self.association_cutoff_distance,
        )?;
        Ok(self)
    }

    /// The table lookup of station `i` and the box shifted into its
    /// table's depth frame.
    #[inline]
    fn lookup(&self, i: usize, v: &Volume, st: &Station) -> (TableLookup<'_>, Volume) {
        let table = &self.tables[i];
        let mut shifted = *v;
        shifted.z = v.z + (-st.z + f64::from(self.n_padding) * table.delta());
        // Each station's own model has the station at z = 0 and surface
        // velocities of 1e10 km/s: the elevation correction is -0 / 1e10.
        let lookup = TableLookup {
            table,
            tolerance: self.tolerance,
            association_cutoff_distance: self.association_cutoff_distance,
            location_cutoff_distance: NO_CUTOFF,
            depth: 0.0,
            surface_p_velocity: 1e10,
            surface_s_velocity: 1e10,
        };
        (lookup, shifted)
    }
}

impl VelocityModel {
    /// Whether a pick at `time` of `phase` at station `i` can come from an
    /// event anywhere in box `v` (with the model's tolerance).
    #[inline]
    pub fn contains(
        &self,
        v: &Volume,
        time: f64,
        phase: Phase,
        i: usize,
        stations: &[Station],
    ) -> bool {
        let (t0, t1) = self.window(v, self.reach(v, phase, i, stations), phase, i, stations);
        t0 < time && time < t1
    }

    /// The part of [`VelocityModel::contains`] that depends on the box's
    /// space only (the same for boxes that differ in time).
    #[inline]
    pub(crate) fn reach(
        &self,
        v: &Volume,
        phase: Phase,
        i: usize,
        stations: &[Station],
    ) -> Option<(f64, f64)> {
        let st = &stations[i];
        match self {
            Self::Homogeneous(m) => m.reach(v, phase, st),
            Self::Table(m) => m.lookup(st).reach(&m.shifted(v), phase, st.x, st.y),
            Self::StationTables(m) => {
                let (lookup, shifted) = m.lookup(i, v, st);
                lookup.reach(&shifted, phase, st.x, st.y)
            }
        }
    }

    /// The arrival times `(t0, t1)` of the picks of `phase` at station
    /// `i` that box `v` contains, `t0 < time < t1`, from
    /// [`VelocityModel::reach`]; an empty window when it is None.
    #[inline]
    pub(crate) fn window(
        &self,
        v: &Volume,
        reach: Option<(f64, f64)>,
        phase: Phase,
        i: usize,
        stations: &[Station],
    ) -> (f64, f64) {
        let Some(reach) = reach else {
            return (f64::INFINITY, f64::NEG_INFINITY);
        };
        let st = &stations[i];
        match self {
            Self::Homogeneous(m) => m.window(v, reach, phase, st),
            Self::Table(m) => m.lookup(st).window(v, reach, phase, st.residual(phase)),
            // (the shift is in depth: the times of the box are its own)
            Self::StationTables(m) => {
                let (lookup, _) = m.lookup(i, v, st);
                lookup.window(v, reach, phase, st.residual(phase))
            }
        }
    }

    /// Travel time (s) of `phase` from the centre of `v` to station `i`,
    /// with the station's correction; NaN beyond the cutoff or outside a
    /// table.
    #[inline]
    pub fn travel_time(&self, v: &Volume, phase: Phase, i: usize, stations: &[Station]) -> f64 {
        let st = &stations[i];
        match self {
            Self::Homogeneous(m) => m.travel_time(v, phase, st),
            Self::Table(m) => {
                m.lookup(st)
                    .travel_time(&m.shifted(v), phase, st.x, st.y, st.residual(phase))
            }
            Self::StationTables(m) => {
                let (lookup, shifted) = m.lookup(i, v, st);
                lookup.travel_time(&shifted, phase, st.x, st.y, st.residual(phase))
            }
        }
    }

    /// [`VelocityModel::travel_time`] of each pick of `set` from the
    /// centre of `v`, into `out` (the same values, computed once per
    /// station where they do not depend on the phase).
    pub(crate) fn travel_times(
        &self,
        v: &Volume,
        set: &PickSet,
        parts: &mut Parts,
        stations: &[Station],
        out: &mut Vec<f64>,
    ) {
        out.clear();
        match self {
            Self::Homogeneous(m) => {
                parts.clear();
                for &s in &set.stations {
                    let st = &stations[s as usize];
                    let dx = v.x - st.x;
                    let dy = v.y - st.y;
                    let dz = v.z - st.z;
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    parts.push((dist, None));
                }
                for &(slot, phase, _, residual) in &set.picks {
                    let dist = parts[slot as usize].0;
                    out.push(if dist > m.location_cutoff_distance {
                        f64::NAN
                    } else {
                        dist / m.velocity(phase) + residual
                    });
                }
            }
            Self::Table(m) => {
                let cz = m.table.cell_z(v.z - m.datum);
                parts.clear();
                for &s in &set.stations {
                    let st = &stations[s as usize];
                    let dx = v.x - st.x;
                    let dy = v.y - st.y;
                    let x = (dx * dx + dy * dy).sqrt();
                    let cx = if x > m.location_cutoff_distance {
                        None
                    } else {
                        m.table.cell_x(x)
                    };
                    parts.push((x, cx));
                }
                for &(slot, phase, elevation, residual) in &set.picks {
                    out.push(match (parts[slot as usize].1, cz) {
                        (Some(cx), Some(cz)) => {
                            m.table.bilinear(cx, cz, phase) + elevation + residual
                        }
                        _ => f64::NAN,
                    });
                }
            }
            Self::StationTables(_) => {
                for &(slot, phase, _, _) in &set.picks {
                    let s = set.stations[slot as usize] as usize;
                    out.push(self.travel_time(v, phase, s, stations));
                }
            }
        }
    }

    /// The model, if its values are valid and it fits `n_stations`
    /// stations.
    pub fn checked(self, n_stations: usize) -> Result<Self> {
        Ok(match self {
            Self::Homogeneous(m) => Self::Homogeneous(m.checked()?),
            Self::Table(m) => Self::Table(m.checked()?),
            Self::StationTables(m) => {
                if m.tables.len() != n_stations {
                    return Err(PyOctoError::Config(format!(
                        "a station-specific model needs one table per station: {} tables for \
                         {n_stations} stations",
                        m.tables.len()
                    )));
                }
                Self::StationTables(m.checked()?)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn station(x: f64, y: f64, z: f64) -> Station {
        Station {
            x,
            y,
            z,
            p_residual: 0.5,
            s_residual: -0.5,
        }
    }

    #[test]
    fn homogeneous_travel_times_and_cutoff() {
        let st = [station(3.0, 4.0, 0.0)];
        let mut m = Homogeneous::new(5.0, 2.5, 1.0);
        let model = VelocityModel::Homogeneous(m);
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(model.travel_time(&v, Phase::P, 0, &st), 1.5);
        assert_eq!(model.travel_time(&v, Phase::S, 0, &st), 1.5);
        m.location_cutoff_distance = 4.0;
        let model = VelocityModel::Homogeneous(m);
        assert!(model.travel_time(&v, Phase::P, 0, &st).is_nan());
    }

    #[test]
    fn homogeneous_contains() {
        let st = [station(10.0, 0.0, 0.0)];
        let mut m = Homogeneous::new(5.0, 2.5, 0.5);
        // box around the origin, 2 km wide, times 0..2 s
        let v = Volume::new(0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0);
        let model = VelocityModel::Homogeneous(m);
        // P from 9..(sqrt(11^2+1+1)) km: arrivals 1.8 + 0.5 - 0.5 .. 2 + 2.22 + 0.5 + 0.5
        assert!(model.contains(&v, 2.0, Phase::P, 0, &st));
        assert!(!model.contains(&v, 1.7, Phase::P, 0, &st));
        assert!(!model.contains(&v, 5.3, Phase::P, 0, &st));
        m.association_cutoff_distance = 8.0;
        let model = VelocityModel::Homogeneous(m);
        assert!(!model.contains(&v, 2.0, Phase::P, 0, &st));
        // a cutoff inside the box truncates the farthest distance
        m.association_cutoff_distance = 9.5;
        let model = VelocityModel::Homogeneous(m);
        assert!(model.contains(&v, 2.0, Phase::P, 0, &st));
        assert!(!model.contains(&v, 4.9, Phase::P, 0, &st));
    }

    #[test]
    fn checks_values() {
        assert!(Homogeneous::new(5.0, 3.0, 1.0).checked().is_ok());
        assert!(Homogeneous::new(0.0, 3.0, 1.0).checked().is_err());
        assert!(Homogeneous::new(5.0, f64::NAN, 1.0).checked().is_err());
        assert!(Homogeneous::new(5.0, 3.0, -1.0).checked().is_err());
        let mut m = Homogeneous::new(5.0, 3.0, 1.0);
        m.association_cutoff_distance = -1.0;
        assert!(m.checked().is_err());
        let mut m = Homogeneous::new(5.0, 3.0, 1.0);
        m.location_cutoff_distance = f64::NAN;
        assert!(m.checked().is_err());
        let table = Arc::new(TravelTimeTable::homogeneous(5.0, 3.0, 1.0, 10, 10).unwrap());
        let mut t = TableModel::new(table.clone(), 1.0);
        assert!(t.clone().checked().is_ok());
        t.surface_p_velocity = 0.0;
        assert!(t.checked().is_err());
        let s = StationTables {
            tables: vec![table],
            n_padding: 0,
            tolerance: 1.0,
            association_cutoff_distance: NO_CUTOFF,
        };
        assert!(VelocityModel::StationTables(s.clone()).checked(1).is_ok());
        assert!(VelocityModel::StationTables(s.clone()).checked(2).is_err());
        let mut bad = s;
        bad.tolerance = f64::INFINITY;
        assert!(VelocityModel::StationTables(bad).checked(1).is_err());
        assert!(
            VelocityModel::Table(TableModel::new(
                Arc::new(TravelTimeTable::homogeneous(5.0, 3.0, 1.0, 10, 10).unwrap()),
                -2.0
            ))
            .checked(0)
            .is_err()
        );
        assert!(
            VelocityModel::Homogeneous(Homogeneous::new(5.0, 3.0, 1.0))
                .checked(0)
                .is_ok()
        );
    }

    #[test]
    fn table_model_matches_homogeneous_on_grid_nodes() {
        // A table of a homogeneous half-space, read at grid nodes, gives the
        // homogeneous times plus the elevation correction.
        let table = Arc::new(TravelTimeTable::homogeneous(6.0, 3.5, 1.0, 50, 30).unwrap());
        let mut tm = TableModel::new(table, 0.5);
        tm.surface_p_velocity = 6.0;
        tm.surface_s_velocity = 3.5;
        let st = [station(3.0, 4.0, -1.0)];
        let model = VelocityModel::Table(tm.clone());
        let v = Volume::new(0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let dist = (25.0f64 + 144.0).sqrt();
        let tt = model.travel_time(&v, Phase::P, 0, &st);
        assert!((tt - (dist / 6.0 + 1.0 / 6.0 + 0.5)).abs() < 1e-9, "{tt}");
        // beyond the table: NaN
        let far = Volume::new(100.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert!(model.travel_time(&far, Phase::S, 0, &st).is_nan());
        tm.location_cutoff_distance = 4.0;
        let model = VelocityModel::Table(tm);
        assert!(model.travel_time(&v, Phase::P, 0, &st).is_nan());
    }

    #[test]
    fn table_model_contains() {
        let table = Arc::new(TravelTimeTable::homogeneous(6.0, 3.5, 1.0, 60, 30).unwrap());
        let mut tm = TableModel::new(table, 0.5);
        let st = [station(20.0, 0.0, 0.0)];
        // box 0..4 km in x, -2..2 in y, 8..12 km depth, times 0..2 s
        let v = Volume::new(2.0, 0.0, 10.0, 1.0, 4.0, 4.0, 4.0, 2.0);
        let model = VelocityModel::Table(tm.clone());
        // nearest: 16 km away at 8 km depth: 17.9 km, 2.98 s; farthest:
        // hypot(20, 2) at 12 km: 23.4 km, 3.9 s; +-0.5 s, +0.5 s residual
        assert!(model.contains(&v, 4.0, Phase::P, 0, &st));
        assert!(!model.contains(&v, 2.5, Phase::P, 0, &st));
        assert!(!model.contains(&v, 7.5, Phase::P, 0, &st));
        // above the datum
        let up = Volume::new(2.0, 0.0, -10.0, 1.0, 4.0, 4.0, 4.0, 2.0);
        assert!(!model.contains(&up, 4.0, Phase::P, 0, &st));
        // beyond the association cutoff
        tm.association_cutoff_distance = 10.0;
        assert!(!VelocityModel::Table(tm.clone()).contains(&v, 4.0, Phase::P, 0, &st));
        tm.association_cutoff_distance = 17.0;
        assert!(VelocityModel::Table(tm).contains(&v, 4.0, Phase::P, 0, &st));
    }

    #[test]
    fn table_model_datum_shifts_sources_and_stations() {
        // The table's top 2 km above sea level: a source 1 km above sea
        // level is 1 km below the top, and a station 1.5 km above sea
        // level 0.5 km below it (an elevation correction of -0.5 / 6 s).
        let table = Arc::new(TravelTimeTable::homogeneous(6.0, 3.5, 1.0, 50, 30).unwrap());
        let mut tm = TableModel::new(table, 0.5);
        tm.surface_p_velocity = 6.0;
        tm.surface_s_velocity = 3.5;
        tm.datum = -2.0;
        let st = [station(3.0, 4.0, -1.5)];
        let model = VelocityModel::Table(tm.clone().checked().unwrap());
        let v = Volume::new(0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let tt = model.travel_time(&v, Phase::P, 0, &st);
        let want = 26f64.sqrt() / 6.0 - 0.5 / 6.0 + 0.5;
        assert!((tt - want).abs() < 1e-9, "{tt} {want}");
        // the location search's form gives the same times
        let mut set = PickSet::default();
        set.fill(&model, [(0, Phase::P), (0, Phase::S)].into_iter(), &st);
        let (mut parts, mut out) = (Parts::new(), Vec::new());
        model.travel_times(&v, &set, &mut parts, &st, &mut out);
        assert_eq!(out[0], tt);
        assert_eq!(out[1], model.travel_time(&v, Phase::S, 0, &st));
        // above the table's top: no time, and boxes there are not reached
        let up = Volume::new(0.0, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert!(model.travel_time(&up, Phase::P, 0, &st).is_nan());
        let bx = Volume::new(0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0);
        assert!(model.contains(&bx, tt, Phase::P, 0, &st));
        let bx_up = Volume::new(0.0, 0.0, -3.0, 0.0, 1.0, 1.0, 1.0, 0.0);
        assert!(!model.contains(&bx_up, tt, Phase::P, 0, &st));
        tm.datum = f64::NAN;
        assert!(tm.checked().is_err());
    }

    #[test]
    fn station_tables_shift_by_the_station_depth() {
        // Station 1 km above the datum, 2 padding nodes of 1 km: the table
        // depth of an event at datum depth 5 is 5 + 1 + 2 = 8.
        let table = Arc::new(TravelTimeTable::homogeneous(6.0, 3.5, 1.0, 50, 30).unwrap());
        let st = [station(0.0, 0.0, -1.0)];
        let model = VelocityModel::StationTables(StationTables {
            tables: vec![table.clone()],
            n_padding: 2,
            tolerance: 0.5,
            association_cutoff_distance: NO_CUTOFF,
        });
        let v = Volume::new(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let tt = model.travel_time(&v, Phase::P, 0, &st);
        assert!((tt - (8.0 / 6.0 + 0.5)).abs() < 1e-9, "{tt}");
        let bx = Volume::new(0.0, 0.0, 5.0, 0.0, 2.0, 2.0, 2.0, 0.0);
        assert!(model.contains(&bx, 8.0 / 6.0 + 0.5, Phase::P, 0, &st));
        assert!(!model.contains(&bx, 4.0, Phase::P, 0, &st));
    }
}
