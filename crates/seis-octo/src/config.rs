//! Settings of the associator (`OctoTreeConfig`, with the defaults of
//! PyOcto's Python `OctoAssociator` but for the fewest picks).

use crate::error::{PyOctoError, Result};
use crate::volume::Volume;

/// Most levels of [`Config::location_split_depth`]: each location step
/// evaluates `2^location_split_depth` boxes.
pub const MAX_LOCATION_SPLIT_DEPTH: u32 = 20;

/// Most time slices of one call (see [`Config::time_slicing`]).
pub const MAX_SLICES: usize = 1 << 24;

/// The associator's settings. [`Config::new`] takes the search volume and
/// the time overlap, which have no defaults; every other field has the
/// default of PyOcto's `OctoAssociator`, but for the fewest picks: 8 and not 10,
/// and no S picks.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Search volume in x (km).
    pub xlim: (f64, f64),
    /// Search volume in y (km).
    pub ylim: (f64, f64),
    /// Search volume in depth (km, positive down).
    pub zlim: (f64, f64),
    /// Overlap of consecutive time slices (s); at least the longest travel
    /// time through the network.
    pub time_before: f64,
    /// Length of a time slice (s).
    pub time_slicing: f64,
    /// Octree nodes no larger than this (km; a second counts as 5 km)
    /// start the event creation.
    pub min_node_size: f64,
    /// Size (km) at which the location search stops.
    pub min_node_size_location: f64,
    /// Largest difference between a predicted and an observed arrival
    /// for matching a pick to an event (s).
    pub pick_match_tolerance: f64,
    /// Events closer in time are merged, keeping the one with more picks
    /// (s).
    pub min_interevent_time: f64,
    /// Use the exponential (Gaussian) EDT loss for locations.
    pub exponential_edt: bool,
    /// Standard deviation of the exponential EDT loss (s).
    pub edt_pick_std: f64,
    /// Most picks two events may share; above it the smaller event is
    /// removed.
    pub max_pick_overlap: u32,
    /// Fewest picks of an event.
    pub n_picks: u32,
    /// Fewest stations with a P pick.
    pub n_p_picks: u32,
    /// Fewest stations with an S pick.
    pub n_s_picks: u32,
    /// Fewest stations with both a P and an S pick.
    pub n_p_and_s_picks: u32,
    /// Rounds of locating an event and matching picks to it (at least 1).
    pub refinement_iterations: u32,
    /// Nodes beyond this many in the priority queue are searched depth
    /// first.
    pub queue_memory_protection_dfs_size: u32,
    /// Nodes no larger than this (km) are searched depth first (not public
    /// in PyOcto; 0).
    pub dfs_node_size: f64,
    /// Levels each location step looks ahead (at most
    /// [`MAX_LOCATION_SPLIT_DEPTH`]).
    pub location_split_depth: u32,
    /// Of those, the levels only sampled, not descended (at least 1, less
    /// than `location_split_depth`).
    pub location_split_return: u32,
    /// Picks of a station are dropped when fewer than this fraction of the
    /// stations closer to the node have picks.
    pub min_pick_fraction: f64,
    /// Buckets of the cache of tried pick groups in legacy mode (not
    /// public in PyOcto; 10000).
    pub pick_cache_hash_size: u32,
    /// Reproduce PyOcto 0.2.2's results exactly: its cache of tried pick
    /// groups and its pairwise EDT sums (`PORTING.md`, deviations 1, 2
    /// and 4).
    pub legacy_pyocto: bool,
}

impl Config {
    /// The settings with their defaults for the search volume `xlim`,
    /// `ylim`, `zlim` (km) and slice overlap `time_before` (s).
    pub fn new(xlim: (f64, f64), ylim: (f64, f64), zlim: (f64, f64), time_before: f64) -> Self {
        Self {
            xlim,
            ylim,
            zlim,
            time_before,
            time_slicing: 1200.0,
            min_node_size: 10.0,
            min_node_size_location: 1.5,
            pick_match_tolerance: 1.5,
            min_interevent_time: 3.0,
            exponential_edt: false,
            edt_pick_std: 1.0,
            max_pick_overlap: 4,
            n_picks: 8,
            n_p_picks: 3,
            n_s_picks: 0,
            n_p_and_s_picks: 0,
            refinement_iterations: 3,
            queue_memory_protection_dfs_size: 500_000,
            dfs_node_size: 0.0,
            location_split_depth: 6,
            location_split_return: 4,
            min_pick_fraction: 0.25,
            pick_cache_hash_size: 10_000,
            legacy_pyocto: false,
        }
    }

    /// The settings, if they are valid. Messages about lengths give no
    /// values: seis's API passes them in m, the compatibility layer in
    /// PyOcto's km.
    pub fn checked(self) -> Result<Self> {
        let err = |m: String| Err(PyOctoError::Config(m));
        for (name, (lo, hi)) in [
            ("xlim", self.xlim),
            ("ylim", self.ylim),
            ("zlim", self.zlim),
        ] {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return err(format!("{name}: must be finite with the lower limit first"));
            }
        }
        // name, value, positive (not only non-negative), a length
        let finite = [
            ("time_before", self.time_before, false, false),
            ("time_slicing", self.time_slicing, true, false),
            ("min_node_size", self.min_node_size, true, true),
            (
                "min_node_size_location",
                self.min_node_size_location,
                true,
                true,
            ),
            (
                "pick_match_tolerance",
                self.pick_match_tolerance,
                false,
                false,
            ),
            ("edt_pick_std", self.edt_pick_std, true, false),
            ("min_pick_fraction", self.min_pick_fraction, false, false),
        ];
        for (name, v, strict, length) in finite {
            let ok = v.is_finite() && if strict { v > 0.0 } else { v >= 0.0 };
            if !ok {
                let need = if strict { "positive" } else { "not negative" };
                let value = if length {
                    String::new()
                } else {
                    format!(", got {v}")
                };
                return err(format!("{name}: must be finite and {need}{value}"));
            }
        }
        for (name, v) in [
            ("min_interevent_time", self.min_interevent_time),
            ("dfs_node_size", self.dfs_node_size),
        ] {
            seis_check::finite(name, v)?;
        }
        if self.n_picks == 0 {
            return err("min_picks: must be at least 1".into());
        }
        if self.refinement_iterations == 0 {
            return err("refinement_iterations: must be at least 1".into());
        }
        if self.pick_cache_hash_size == 0 {
            return err("pick_cache_hash_size: must be at least 1".into());
        }
        let (depth, ret) = (self.location_split_depth, self.location_split_return);
        if !(ret >= 1 && ret < depth && depth <= MAX_LOCATION_SPLIT_DEPTH) {
            return err(format!(
                "location_split_return ({ret}) must be at least 1 and less than \
                 location_split_depth ({depth}), which must be at most \
                 {MAX_LOCATION_SPLIT_DEPTH}"
            ));
        }
        Ok(self)
    }

    /// The search volume at time 0 with no time width
    /// (`OctoTreeConfig::root_volume`).
    pub(crate) fn root_volume(&self) -> Volume {
        Volume::new(
            (self.xlim.0 + self.xlim.1) / 2.0,
            (self.ylim.0 + self.ylim.1) / 2.0,
            (self.zlim.0 + self.zlim.1) / 2.0,
            0.0,
            self.xlim.1 - self.xlim.0,
            self.ylim.1 - self.ylim.0,
            self.zlim.1 - self.zlim.0,
            0.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Config {
        Config::new((0.0, 10.0), (0.0, 20.0), (0.0, 30.0), 60.0)
    }

    #[test]
    fn defaults_are_valid() {
        let c = base().checked().unwrap();
        let v = c.root_volume();
        assert_eq!(
            (v.x, v.y, v.z, v.wx, v.wy, v.wz),
            (5.0, 10.0, 15.0, 10.0, 20.0, 30.0)
        );
        assert_eq!((v.t, v.wt), (0.0, 0.0));
    }

    #[test]
    fn rejects_invalid_settings() {
        type Change = Box<dyn Fn(&mut Config)>;
        let bad: Vec<Change> = vec![
            Box::new(|c| c.xlim = (1.0, 0.0)),
            Box::new(|c| c.ylim = (f64::NAN, 0.0)),
            Box::new(|c| c.zlim = (0.0, f64::INFINITY)),
            Box::new(|c| c.time_before = -1.0),
            Box::new(|c| c.time_slicing = 0.0),
            Box::new(|c| c.min_node_size = 0.0),
            Box::new(|c| c.min_node_size_location = f64::NAN),
            Box::new(|c| c.pick_match_tolerance = -0.1),
            Box::new(|c| c.edt_pick_std = 0.0),
            Box::new(|c| c.min_pick_fraction = -1.0),
            Box::new(|c| c.min_interevent_time = f64::NAN),
            Box::new(|c| c.dfs_node_size = f64::INFINITY),
            Box::new(|c| c.n_picks = 0),
            Box::new(|c| c.refinement_iterations = 0),
            Box::new(|c| c.pick_cache_hash_size = 0),
            Box::new(|c| c.location_split_return = 0),
            Box::new(|c| c.location_split_return = 6),
            Box::new(|c| {
                c.location_split_depth = 21;
                c.location_split_return = 4;
            }),
        ];
        for (i, f) in bad.iter().enumerate() {
            let mut c = base();
            f(&mut c);
            assert!(c.checked().is_err(), "case {i}");
        }
    }
}
