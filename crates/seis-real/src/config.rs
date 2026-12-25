//! Settings of the association, in REAL's units (degrees, km, s, km/s),
//! with the defaults of seis's main API (LOC-FLOW's settings for machine-
//! learning picks, but for the depth, 40 km and not 20, and the S picks and
//! `nxd`, which seis does not ask for); settings that depend on the stations or the model are
//! `None` and computed from them, and `search_radius` must be given.

use crate::error::{RealError, Result};

/// Most grid nodes of one search (latitude × longitude × depth).
pub const MAX_NODES: usize = 1 << 20;

/// Most iterations of each stage of the simulated annealing.
pub const MAX_ANNEALING_ITERATIONS: usize = 10_000_000;

/// The association's settings. Every field but `search_radius` has a
/// default ([`Config::default`]); the other `None` fields are computed from
/// the stations and the model ([`crate::associate`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Half-width of the grid around the initiating station, in latitude
    /// (degrees; REAL's `rx`). Required.
    pub search_radius: Option<f64>,
    /// Deepest grid node (km; `rh`).
    pub max_depth: f64,
    /// Grid spacing in latitude (degrees; `dx`); longitude spacing is
    /// `dx / cos(latitude_center)`. Default a fifth of `search_radius`.
    pub grid_spacing: Option<f64>,
    /// Grid spacing in depth (km; `dh`).
    pub depth_spacing: f64,
    /// Of two events closer in time than this (s; `tint`), the one with
    /// fewer weighted picks is dropped; at least `nrt` S windows.
    pub min_interevent_time: f64,
    /// Largest azimuthal gap (degrees; `GAPTH`).
    pub max_gap: f64,
    /// Only stations within this distance (degrees; `GCarc0`) take part.
    /// Default the diagonal of the stations' extent; with `legacy_real` at
    /// most that and the table's largest distance less 0.05 degrees.
    pub association_cutoff_distance: Option<f64>,
    /// Latitude of a fixed grid centre (degrees), with `lonref0`; default the
    /// initiating station.
    pub latref0: Option<f64>,
    /// See `latref0`.
    pub lonref0: Option<f64>,
    /// Latitude (degrees) at which longitude spacing matches latitude
    /// spacing (`-D`'s `lat_center`). Default the stations' mean latitude.
    pub latitude_center: Option<f64>,
    /// Average P velocity (km/s; `vp0`) of the window widths. Default the
    /// homogeneous model's P velocity; required with a table.
    pub vp0: Option<f64>,
    /// Average S velocity (km/s; `vs0`), as `vp0`.
    pub vs0: Option<f64>,
    /// P velocity (km/s; `s_vp0`) of the station elevation correction.
    /// Default `vp0`.
    pub surface_p_velocity: Option<f64>,
    /// S velocity (km/s; `s_vs0`), as `surface_p_velocity`.
    pub surface_s_velocity: Option<f64>,
    /// Use station elevations (REAL's `ielev`); off, every station is at
    /// depth 0.
    pub use_elevation: bool,
    /// Fewest P picks of an event (`np0`).
    pub n_p_picks: usize,
    /// Fewest S picks (`ns0`).
    pub n_s_picks: usize,
    /// Fewest picks (`nps0`; at least 1).
    pub n_picks: usize,
    /// Fewest stations with both a P and an S pick (`npsboth0`).
    pub n_p_and_s_picks: usize,
    /// Largest standard deviation (s) of the origin times the picks give
    /// (`std0`).
    pub std0: f64,
    /// Smallest S − P time (s; `dtps`).
    pub dtps: f64,
    /// Arrival windows are `nrt` times the travel time across one grid
    /// cell wide (`nrt`).
    pub nrt: f64,
    /// After an event, P picks within `drt` P windows of its predictions
    /// no longer start searches (`drt`; 0 keeps them all).
    pub drt: f64,
    /// Events whose nearest station is farther than `nxd` times the
    /// cutoff distance are dropped (`nxd`). Default none, and REAL's 0.5
    /// with `legacy_real`.
    pub nxd: Option<f64>,
    /// Picks with residuals beyond `rsel` standard deviations are dropped
    /// (`rsel`).
    pub rsel: f64,
    /// Events with at most `rnps · n_picks` picks need a distance-weighted
    /// pick count of at least `rweig` times their picks (`rweig`).
    pub rweig: f64,
    /// See `rweig` (`rnps`).
    pub rnps: f64,
    /// Cooling factor of the simulated annealing (temperature
    /// `sacoef^iteration`; `SAcoef`).
    pub sacoef: f64,
    /// Iterations of each of the two annealing stages (`SAnum`; 0 keeps
    /// the grid locations).
    pub sanum: usize,
    /// Seed of the annealing's random numbers.
    pub seed: u64,
    /// Reproduce REAL's results exactly (`PORTING.md`).
    pub legacy_real: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            search_radius: None,
            max_depth: 40.0,
            grid_spacing: None,
            depth_spacing: 2.0,
            min_interevent_time: 0.0,
            max_gap: 360.0,
            association_cutoff_distance: None,
            latref0: None,
            lonref0: None,
            latitude_center: None,
            vp0: None,
            vs0: None,
            surface_p_velocity: None,
            surface_s_velocity: None,
            use_elevation: true,
            n_p_picks: 3,
            n_s_picks: 0,
            n_picks: 8,
            n_p_and_s_picks: 0,
            std0: 0.5,
            dtps: 0.1,
            nrt: 1.2,
            drt: 0.0,
            nxd: None,
            rsel: 4.0,
            rweig: 0.85,
            rnps: 2.0,
            sacoef: 0.99,
            sanum: 1000,
            seed: 0,
            legacy_real: false,
        }
    }
}

impl Config {
    /// The settings, if they are valid. Messages about lengths give no
    /// values: seis's API passes them in m, the compatibility layer in
    /// REAL's degrees and km.
    pub fn checked(self) -> Result<Self> {
        let err = |m: &str| Err(RealError::Config(m.to_string()));
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let non_negative = |v: f64| v.is_finite() && v >= 0.0;
        match self.search_radius {
            None => {
                return err(
                    "search_radius: must be given, the half-width (m) of the grid of trial \
                     sources around the first station with a pick; about the distance between \
                     stations, such as 40000 for a regional network",
                );
            }
            Some(v) if !positive(v) => {
                return err("search_radius: must be finite and positive");
            }
            _ => {}
        }
        if !self.grid_spacing.is_none_or(positive) {
            return err("horizontal_spacing: must be finite and positive");
        }
        if !non_negative(self.max_depth) {
            return err("max_depth: must be finite and not negative");
        }
        if !positive(self.depth_spacing) {
            return err("depth_spacing: must be finite and positive");
        }
        if !non_negative(self.min_interevent_time) {
            return err("tint: must be finite and not negative");
        }
        if self.max_gap.is_nan() || self.max_gap < 0.0 {
            return err("gap: must not be negative or NaN");
        }
        if !self.association_cutoff_distance.is_none_or(|v| v > 0.0) {
            return err("max_station_distance: must be positive");
        }
        match (self.latref0, self.lonref0) {
            (None, None) => {}
            (Some(lat), Some(lon)) if (-90.0..=90.0).contains(&lat) && lon.is_finite() => {}
            _ => {
                return err(
                    "latref0, lonref0: must be given together, a latitude in [-90, 90] and a \
                     finite longitude",
                );
            }
        }
        if !self
            .latitude_center
            .is_none_or(|v| v.is_finite() && v.abs() < 89.0)
        {
            return err("latitude_center: must be within 89 degrees of the equator");
        }
        for (name, v) in [
            ("vp0", self.vp0),
            ("vs0", self.vs0),
            ("s_vp0", self.surface_p_velocity),
            ("s_vs0", self.surface_s_velocity),
        ] {
            if !v.is_none_or(positive) {
                return err(&format!("{name}: must be finite and positive"));
            }
        }
        if self.n_picks < 1 {
            return err("min_picks: must be at least 1");
        }
        if !(non_negative(self.std0) && self.std0 < 1e7) {
            return err("max_rms: must be finite, not negative and below 1e7 s");
        }
        if !self.dtps.is_finite() {
            return err("dtps: must be finite");
        }
        if !positive(self.nrt) {
            return err("nrt: must be finite and positive");
        }
        for (name, v) in [
            ("drt", self.drt),
            ("nxd", self.nxd.unwrap_or(0.0)),
            ("rnps", self.rnps),
        ] {
            if !non_negative(v) {
                return err(&format!("{name}: must be finite and not negative"));
            }
        }
        if !positive(self.rsel) {
            return err("rsel: must be finite and positive");
        }
        if !self.rweig.is_finite() {
            return err("rweig: must be finite");
        }
        if !(self.sacoef > 0.0 && self.sacoef <= 1.0) {
            return err("SAcoef: must be in (0, 1]");
        }
        if self.sanum > MAX_ANNEALING_ITERATIONS {
            return err(&format!(
                "SAnum: must be at most {MAX_ANNEALING_ITERATIONS}"
            ));
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_bad_values_refused() {
        let good = Config {
            search_radius: Some(0.4),
            ..Config::default()
        };
        assert!(good.clone().checked().is_ok());
        type Change = Box<dyn Fn(&mut Config)>;
        let bad: Vec<Change> = vec![
            Box::new(|c| c.search_radius = None),
            Box::new(|c| c.search_radius = Some(0.0)),
            Box::new(|c| c.grid_spacing = Some(f64::NAN)),
            Box::new(|c| c.max_depth = -1.0),
            Box::new(|c| c.depth_spacing = 0.0),
            Box::new(|c| c.min_interevent_time = -1.0),
            Box::new(|c| c.max_gap = f64::NAN),
            Box::new(|c| c.association_cutoff_distance = Some(-1.0)),
            Box::new(|c| (c.latref0, c.lonref0) = (Some(91.0), Some(0.0))),
            Box::new(|c| (c.latref0, c.lonref0) = (Some(0.0), Some(f64::NAN))),
            Box::new(|c| c.latref0 = Some(0.0)),
            Box::new(|c| c.latitude_center = Some(89.5)),
            Box::new(|c| c.vp0 = Some(0.0)),
            Box::new(|c| c.surface_s_velocity = Some(-3.0)),
            Box::new(|c| c.n_picks = 0),
            Box::new(|c| c.std0 = 1e9),
            Box::new(|c| c.dtps = f64::NAN),
            Box::new(|c| c.nrt = 0.0),
            Box::new(|c| c.drt = -0.1),
            Box::new(|c| c.rsel = 0.0),
            Box::new(|c| c.rweig = f64::NAN),
            Box::new(|c| c.sacoef = 0.0),
            Box::new(|c| c.sanum = MAX_ANNEALING_ITERATIONS + 1),
        ];
        for (i, f) in bad.iter().enumerate() {
            let mut c = good.clone();
            f(&mut c);
            assert!(c.checked().is_err(), "case {i}");
        }
    }
}
