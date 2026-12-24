//! Probabilistic earthquake location (NLLoc: `NLLoc1.c`, `NLLocLib.c`).
//!
//! [`locate`] takes columnar picks ([`Picks`]) split into events
//! ([`Events`]) and borrowed travel-time grids ([`TravelTimeGrid`]), and
//! returns columns ([`Locations`]). [`locate_events`] returns the same
//! results as one [`EventLocation`] per event.

mod eval;
mod octree;
mod output;
pub mod stats;

use std::collections::HashMap;

use ndarray::ArrayView1;
use rayon::prelude::*;
use seis_check::{
    all_finite, check_offsets, check_size, checked_product, finite, nonnegative, positive, require,
    require_len,
};
use seis_core::grid::interp::ROUNDOFF;
use seis_core::rng::Rng;

use crate::GridGeometry;
use crate::Projection;
use crate::angles::resolve_2d_azimuth;
use crate::error::{Result, invalid};
use crate::grid::TravelTimeGrid;
use crate::grid2time::{Station, TimeGridMode};
use crate::obs::PhaseIds;
use eval::{ArrivalData, Evaluator};
use octree::OctTree;
pub use output::Locations;
use stats::{DELTA_CHI_SQR_68_2, DELTA_CHI_SQR_68_3};
pub use stats::{Ellipse, Ellipsoid};

const VERY_SMALL_DOUBLE: f64 = 1.0e-30;
const SMALL_DOUBLE: f64 = 1.0e-20;
const ARRIVAL_ERROR_NULL_TEST: f64 = 9998.0;
const LARGE_FLOAT: f64 = 1.0e20;

/// Largest number of nodes of a grid search (`LOCSEARCH GRID`): 2^24.
pub const MAX_SEARCH_NODES: usize = 1 << 24;
/// Largest number of oct-tree cells, initial or evaluated: 2^22.
pub const MAX_OCTREE_NODES: usize = 1 << 22;
/// Largest number of scatter samples per event.
pub const MAX_SCATTER: usize = 1_000_000;
/// Largest number of events per call (per-event results are allocated
/// before locating; callers chunk larger catalogs).
pub const MAX_EVENTS: usize = 1 << 20;
/// Largest number of arrivals used to locate one event (the weight
/// matrices hold `n^2` values); later arrivals are ignored as for
/// `max_num_arrivals`.
pub const MAX_ARRIVALS: usize = 2000;

/// Likelihood function (`LOCMETH`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Equal differential time.
    Edt,
    /// EDT weighted by origin-time variance.
    EdtOtWt,
    /// EDT weighted by maximum-likelihood origin-time variance.
    EdtOtWtMl,
    /// L2 Gaussian with analytic origin time (Tarantola & Valette 1982).
    GauAnalytic,
}

impl Method {
    /// Parse a `LOCMETH` method name.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "EDT" => Ok(Self::Edt),
            "EDT_OT_WT" => Ok(Self::EdtOtWt),
            "EDT_OT_WT_ML" => Ok(Self::EdtOtWtMl),
            "GAU_ANALYTIC" => Ok(Self::GauAnalytic),
            _ => invalid(format!("location method {s} not supported")),
        }
    }

    /// The `LOCMETH` name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Edt => "EDT",
            Self::EdtOtWt => "EDT_OT_WT",
            Self::EdtOtWtMl => "EDT_OT_WT_ML",
            Self::GauAnalytic => "GAU_ANALYTIC",
        }
    }

    fn is_edt(self) -> bool {
        self != Self::GauAnalytic
    }
}

/// Oct-tree search parameters (`LOCSEARCH OCT`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctTreeParams {
    /// Initial number of cells along x, y, z.
    pub init_num_cells: [usize; 3],
    /// Minimum cell side (km).
    pub min_node_size: f64,
    /// Maximum number of evaluated cells.
    pub max_num_nodes: usize,
    /// Number of scatter samples.
    pub num_scatter: usize,
    /// Stop when a cell smaller than `min_node_size` is created.
    pub stop_on_min_node_size: bool,
}

impl Default for OctTreeParams {
    /// `LOCSEARCH OCT 10 10 5 0.01 20000 1000 0 1`.
    fn default() -> Self {
        Self {
            init_num_cells: [10, 10, 5],
            min_node_size: 0.01,
            max_num_nodes: 20000,
            num_scatter: 1000,
            stop_on_min_node_size: true,
        }
    }
}

/// Search algorithm (`LOCSEARCH`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Search {
    /// Oct-tree importance sampling.
    OctTree(OctTreeParams),
    /// Exhaustive grid search over the location grid nodes.
    Grid {
        /// Number of scatter samples.
        num_scatter: usize,
    },
}

impl Search {
    fn num_scatter(&self) -> usize {
        match self {
            Search::OctTree(p) => p.num_scatter,
            Search::Grid { num_scatter } => *num_scatter,
        }
    }
}

/// Gaussian model error (`LOCGAU sigma_t corr_len`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian {
    /// Travel-time error (s).
    pub sigma_t: f64,
    /// Correlation length (km).
    pub corr_len: f64,
}

impl Default for Gaussian {
    /// `LOCGAU 0.2 0.0`.
    fn default() -> Self {
        Self {
            sigma_t: 0.2,
            corr_len: 0.0,
        }
    }
}

/// Travel-time dependent model error (`LOCGAU2 fraction min max`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian2 {
    /// Error as a fraction of the travel time.
    pub fraction: f64,
    /// Minimum error (s).
    pub min: f64,
    /// Maximum error (s).
    pub max: f64,
}

impl Default for Gaussian2 {
    /// `LOCGAU2 0.02 0.05 2.0`.
    fn default() -> Self {
        Self {
            fraction: 0.02,
            min: 0.05,
            max: 2.0,
        }
    }
}

/// Handling of repeated station-phase picks (`LOCMETH` last value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplicatePolicy {
    /// Reject any later pick of the same station and phase.
    RejectAll,
    /// Reject a later pick only if it falls in the same minute and the
    /// times agree within the mean error (`IsDuplicateArrival`).
    RejectSameTime,
    /// Keep duplicates.
    Keep,
}

impl DuplicatePolicy {
    /// From the `iRejectDuplicateArrivals` integer.
    pub fn from_flag(flag: i64) -> Self {
        match flag {
            0 => Self::RejectSameTime,
            f if f <= -2 => Self::Keep,
            _ => Self::RejectAll,
        }
    }

    /// The `iRejectDuplicateArrivals` integer.
    pub fn flag(self) -> i64 {
        match self {
            Self::RejectSameTime => 0,
            Self::Keep => -2,
            Self::RejectAll => 1,
        }
    }
}

/// A station time correction (`LOCDELAY label phase n delay`): subtracted
/// from the observed times of matching picks.
#[derive(Clone, Debug, PartialEq)]
pub struct StationDelay {
    /// Station label.
    pub station: String,
    /// Phase (matched before and after `LOCPHASEID` mapping).
    pub phase: String,
    /// Delay (s).
    pub delay: f64,
}

/// An excluded station-phase (`LOCEXCLUDE label phase`): matching picks are
/// ignored. The label matches as a prefix (e.g. a network code) and the
/// phase `*` matches any phase.
#[derive(Clone, Debug, PartialEq)]
pub struct Exclude {
    /// Station label or label prefix.
    pub station: String,
    /// Phase or `*`.
    pub phase: String,
}

/// Location parameters (NLLoc control statements).
#[derive(Clone, Debug, PartialEq)]
pub struct LocateConfig {
    /// Search grid (`LOCGRID`).
    pub grid: GridGeometry,
    /// Search algorithm (`LOCSEARCH`).
    pub search: Search,
    /// Likelihood (`LOCMETH`).
    pub method: Method,
    /// Model error (`LOCGAU`).
    pub gaussian: Gaussian,
    /// Travel-time dependent model error (`LOCGAU2`).
    pub gaussian2: Option<Gaussian2>,
    /// Phase identification (`LOCPHASEID`).
    pub phase_ids: PhaseIds,
    /// Ignore stations farther than this from the grid centre (km; infinite or <= 0: off).
    pub max_dist_sta_grid: f64,
    /// Ignore stations nearer than this to the grid centre (km; <= 0: off).
    pub min_dist_sta_grid: f64,
    /// Minimum number of arrivals to locate.
    pub min_num_arrivals: usize,
    /// Maximum number of arrivals used (at most [`MAX_ARRIVALS`]).
    pub max_num_arrivals: usize,
    /// Minimum number of S arrivals to locate.
    pub min_num_s_arrivals: usize,
    /// `LOCMETH` `VpVsRatio`: S travel times are the P grids' times this
    /// many times, as NLLoc computes them (`None`, NLLoc's ratio <= 0:
    /// S picks need S grids). An S pick takes the P grid of the first
    /// earlier P pick of its station when that pick is used, else its own
    /// grid, else the station's P grid; take-off angles come from the P
    /// grid it uses.
    pub vp_vs_ratio: Option<f64>,
    /// Duplicate pick handling.
    pub duplicates: DuplicatePolicy,
    /// Use the a priori weights of the picks.
    pub use_prior_weights: bool,
    /// Compute take-off angles (`LOCANGLES ANGLES_YES`).
    pub angles: bool,
    /// Projection of the rectangular coordinates (`TRANS`).
    pub projection: Projection,
    /// Station corrections (`LOCDELAY`).
    pub delays: Vec<StationDelay>,
    /// Excluded station-phases (`LOCEXCLUDE`).
    pub exclude: Vec<Exclude>,
    /// Random seed; each event uses the stream given in [`Events`].
    pub seed: u64,
    /// Return the scatter samples (the expectation, covariance and
    /// ellipsoid are computed either way).
    pub keep_scatter: bool,
    /// Return the location pdf: the oct-tree leaf cells or all grid-search
    /// nodes.
    pub keep_pdf: bool,
    /// Reproduce the original's defects listed in `PORTING.md`
    /// (minimum-misfit grid search, adjacent-label station count and
    /// distances, non-orthogonal QuakeML rotation, Vp/Vs weights,
    /// original `prob_max`).
    pub legacy_nonlinloc: bool,
}

impl LocateConfig {
    /// Configuration on `grid` with this crate's defaults: oct-tree search
    /// ([`OctTreeParams::default`]), `EDT_OT_WT`, [`Gaussian::default`],
    /// [`Gaussian2::default`] and at least 4 arrivals; the other values as
    /// in [`Self::new`].
    pub fn with_defaults(grid: GridGeometry) -> Self {
        let mut c = Self::new(
            grid,
            Search::OctTree(OctTreeParams::default()),
            Method::EdtOtWt,
            Gaussian::default(),
        );
        c.gaussian2 = Some(Gaussian2::default());
        c.min_num_arrivals = 4;
        c
    }

    /// Configuration with NLLoc defaults for the optional parameters.
    pub fn new(grid: GridGeometry, search: Search, method: Method, gaussian: Gaussian) -> Self {
        Self {
            grid,
            search,
            method,
            gaussian,
            gaussian2: None,
            phase_ids: PhaseIds::standard(),
            max_dist_sta_grid: f64::INFINITY,
            min_dist_sta_grid: 0.0,
            min_num_arrivals: 0,
            max_num_arrivals: MAX_ARRIVALS,
            min_num_s_arrivals: 0,
            vp_vs_ratio: None,
            duplicates: DuplicatePolicy::RejectAll,
            use_prior_weights: true,
            angles: true,
            projection: Projection::identity(),
            delays: Vec::new(),
            exclude: Vec::new(),
            seed: 0,
            keep_scatter: false,
            keep_pdf: false,
            legacy_nonlinloc: false,
        }
    }

    /// Check the parameters and the memory limits.
    pub fn validate(&self) -> Result<()> {
        self.grid.validate()?;
        let g = &self.gaussian;
        nonnegative("sigma_time", g.sigma_t)?;
        finite("corr_len", g.corr_len)?;
        if let Some(g) = self.gaussian2
            && !(g.fraction >= 0.0 && g.min >= 0.0 && g.max >= g.min && g.max.is_finite())
        {
            return invalid(
                "model_uncertainty: (fraction, min, max) needs fraction >= 0 and 0 <= min <= max \
                 (finite)",
            );
        }
        if let Some(r) = self.vp_vs_ratio {
            positive("vp_vs_ratio", r)?;
        }
        for (name, v) in [
            ("max_dist_sta_grid", self.max_dist_sta_grid),
            ("min_dist_sta_grid", self.min_dist_sta_grid),
        ] {
            require(name, v, !v.is_nan(), "must be a number")?;
        }
        check_size("max_num_phases", self.max_num_arrivals, MAX_ARRIVALS)?;
        check_size("num_scatter", self.search.num_scatter(), MAX_SCATTER)?;
        all_finite("delays", self.delays.iter().map(|d| &d.delay))?;
        match self.search {
            Search::OctTree(p) => {
                if p.init_num_cells.contains(&0)
                    || !(p.min_node_size > 0.0 && p.min_node_size.is_finite())
                {
                    return invalid("init_num_cells must be >= 1 and min_node_size finite and > 0");
                }
                let cells = &p.init_num_cells;
                checked_product("the number of initial cells", cells, MAX_OCTREE_NODES)?;
                check_size("max_num_nodes", p.max_num_nodes, MAX_OCTREE_NODES)?;
                if self.grid.shape.iter().any(|&n| n < 2) {
                    return invalid("oct-tree search grid needs >= 2 nodes per axis");
                }
            }
            Search::Grid { .. } => {
                check_size(
                    "the number of search grid nodes",
                    self.grid.len(),
                    MAX_SEARCH_NODES,
                )?;
            }
        }
        Ok(())
    }
}

/// Columnar picks of all events. Row `i` of every column is pick `i`.
#[derive(Clone, Copy, Debug)]
pub struct Picks<'a> {
    /// Station label (time grid label).
    pub station: &'a [String],
    /// Phase. A leading `*` gives the pick zero weight; `$` phases are
    /// dropped.
    pub phase: &'a [String],
    /// Pick time (s since 1970-01-01, no leap seconds).
    pub time: ArrayView1<'a, f64>,
    /// Pick error (s, Gaussian standard deviation; >= 9998 means unused).
    pub error: ArrayView1<'a, f64>,
    /// A priori weight (default 1; 0 ignores the pick).
    pub weight: Option<ArrayView1<'a, f64>>,
    /// Instrument; a leading `*` marks a pick without absolute timing,
    /// paired only with picks of the same station and instrument.
    pub instrument: Option<&'a [String]>,
}

impl Picks<'_> {
    /// Number of picks.
    pub fn len(&self) -> usize {
        self.station.len()
    }

    /// True without picks.
    pub fn is_empty(&self) -> bool {
        self.station.is_empty()
    }

    fn validate(&self) -> Result<()> {
        let n = self.len();
        for (name, len) in [
            ("picks.phase", self.phase.len()),
            ("picks.time", self.time.len()),
            ("picks.error", self.error.len()),
            ("picks.weight", self.weight.map_or(n, |w| w.len())),
            ("picks.instrument", self.instrument.map_or(n, |i| i.len())),
        ] {
            require_len(name, len, n)?;
        }
        Ok(())
    }

    fn weight(&self, i: usize) -> f64 {
        self.weight.map_or(1.0, |w| w[i])
    }

    fn instrument(&self, i: usize) -> &str {
        self.instrument.map_or("?", |s| s[i].as_str())
    }
}

/// Events as ranges of picks.
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    /// `n_events + 1` offsets: event `e` has picks `offsets[e]..offsets[e+1]`.
    pub offsets: ArrayView1<'a, i64>,
    /// Random stream of each event (default: the event index), so that an
    /// event's result does not depend on the rest of the batch.
    pub stream: Option<ArrayView1<'a, i64>>,
}

impl Events<'_> {
    /// Number of events.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// True without events.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn validate(&self, n_picks: usize) -> Result<()> {
        let offsets = self.offsets.iter().copied();
        let n_events = check_offsets("offsets", offsets, n_picks, MAX_EVENTS)?;
        if let Some(stream) = self.stream {
            require_len("stream", stream.len(), n_events)?;
        }
        Ok(())
    }
}

/// Outcome of one event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Location completed (`LOCATED`).
    Located = 0,
    /// Maximum-likelihood point on the search grid boundary (`REJECTED`).
    Rejected = 1,
    /// The event could not be located; see [`Reason`].
    NotLocated = 2,
    /// The event's picks are invalid; see [`Reason`] and the failure index.
    Invalid = 3,
}

impl Status {
    /// Every status with its name (`located`, `rejected`, ...).
    pub const NAMES: [(Status, &'static str); 4] = [
        (Status::Located, "located"),
        (Status::Rejected, "rejected"),
        (Status::NotLocated, "not_located"),
        (Status::Invalid, "invalid"),
    ];
}

/// Why an event was not located or is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Located.
    None = 0,
    /// No pick left after `$` phases and duplicates.
    NoPicks = 1,
    /// No pick has a travel-time grid for its station and phase.
    NoGrid = 2,
    /// Fewer used arrivals than `min_num_arrivals` (or none).
    TooFewArrivals = 3,
    /// Fewer S arrivals than `min_num_s_arrivals`.
    TooFewS = 4,
    /// No search point has travel times for all used arrivals.
    NoTravelTimes = 5,
    /// The arrival covariance matrix is singular.
    SingularCovariance = 6,
    /// The origin time is not representable.
    OriginTime = 7,
    /// No pick has a usable travel-time grid, and the grids of some picks
    /// do not cover the search grid ([`DropReason::GridTooSmall`]).
    GridTooSmall = 8,
    /// A pick time, error or weight is not finite, or an error is negative.
    InvalidPick = 10,
}

impl Reason {
    /// Every reason with its name.
    pub const NAMES: [(Reason, &'static str); 10] = [
        (Reason::None, "none"),
        (Reason::NoPicks, "no_picks"),
        (Reason::NoGrid, "no_grid"),
        (Reason::TooFewArrivals, "too_few_phases"),
        (Reason::TooFewS, "too_few_s_phases"),
        (Reason::NoTravelTimes, "no_travel_times"),
        (Reason::SingularCovariance, "singular_covariance"),
        (Reason::OriginTime, "origin_time"),
        (Reason::GridTooSmall, "grid_too_small"),
        (Reason::InvalidPick, "invalid_pick"),
    ];
}

/// Why a pick was dropped (not listed with the event's arrivals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropReason {
    /// `$` phase.
    Dollar = 1,
    /// Duplicate of an earlier pick ([`DuplicatePolicy`]).
    Duplicate = 2,
    /// No travel-time grid for the station and phase.
    NoGrid = 3,
    /// The travel-time grid does not cover the search grid.
    GridTooSmall = 4,
}

impl DropReason {
    /// Every drop reason with its name.
    pub const NAMES: [(DropReason, &'static str); 4] = [
        (DropReason::Dollar, "dollar_phase"),
        (DropReason::Duplicate, "duplicate"),
        (DropReason::NoGrid, "no_grid"),
        (DropReason::GridTooSmall, "grid_too_small"),
    ];
}

/// Why an arrival was not used (`0` in [`LocatedArrival::ignored`] means used).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IgnoreReason {
    /// Used.
    Used = 0,
    /// Zero weight: `*` phase, weight below 1e-30 or error >= 9998.
    ZeroWeight = 1,
    /// Station outside the distance limits from the grid centre.
    Distance = 2,
    /// No absolute timing and a non-EDT method.
    Relative = 3,
    /// Beyond `max_num_arrivals`.
    MaxArrivals = 4,
    /// Excluded (`LOCEXCLUDE`).
    Excluded = 5,
}

/// An arrival with its location results (hyp file phase line).
#[derive(Clone, Debug, PartialEq)]
pub struct LocatedArrival {
    /// Index of the input pick.
    pub pick: usize,
    /// Whether and why it was not used.
    pub ignored: IgnoreReason,
    /// Predicted travel time (s; NaN if none).
    pub travel_time: f64,
    /// Observed minus predicted time (s; NaN without absolute timing or
    /// travel time).
    pub residual: f64,
    /// Location weight.
    pub weight: f64,
    /// Station coordinates (km).
    pub station: [f64; 3],
    /// Epicentral distance (km).
    pub distance: f64,
    /// Azimuth from the epicentre to the station (degrees, geographic).
    pub azimuth: f64,
    /// Ray take-off azimuth (degrees, geographic; NaN if unknown).
    pub ray_azimuth: f64,
    /// Ray take-off dip (degrees, 0 down; NaN if unknown).
    pub ray_dip: f64,
    /// Take-off angle quality 0-10.
    pub ray_quality: i64,
    /// Travel-time error used (s).
    pub tt_error: f64,
    /// Station correction subtracted from the observed time (s).
    pub delay: f64,
}

/// Search summary (`SEARCH` hyp line).
#[derive(Clone, Debug, PartialEq)]
pub enum SearchInfo {
    /// Not searched.
    None,
    /// Oct-tree.
    OctTree {
        /// Initial cells.
        n_initial: usize,
        /// Evaluated cells.
        n_evaluated: usize,
        /// Smallest cell sides (km).
        smallest: [f64; 3],
        /// Integral of the pdf over the leaves (relative to the maximum).
        integral: f64,
        /// Volume of the leaves visited by the scatter sampling.
        scatter_volume: Option<f64>,
    },
    /// Grid search.
    Grid {
        /// Number of nodes.
        n_points: usize,
    },
}

impl SearchInfo {
    /// The text of the hyp `SEARCH` line.
    pub fn text(&self) -> String {
        match self {
            SearchInfo::None => String::new(),
            SearchInfo::OctTree {
                n_initial,
                n_evaluated,
                smallest,
                integral,
                scatter_volume,
            } => {
                let mut s = format!(
                    "OCTREE nInitial {n_initial} nEvaluated {n_evaluated} smallestNodeSide {:.6}/{:.6}/{:.6} oct_tree_integral {}",
                    smallest[0],
                    smallest[1],
                    smallest[2],
                    crate::cfmt::e(*integral, 6)
                );
                if let Some(v) = scatter_volume {
                    s += &format!(" scatter_volume {}", crate::cfmt::e(*v, 6));
                }
                s
            }
            SearchInfo::Grid { n_points } => format!("GRID nPts {n_points}"),
        }
    }
}

/// The location of one event.
#[derive(Clone, Debug, PartialEq)]
pub struct EventLocation {
    /// Outcome.
    pub status: Status,
    /// Why not located or invalid.
    pub reason: Reason,
    /// Index of the offending input pick for [`Status::Invalid`].
    pub failure_index: Option<usize>,
    /// Maximum-likelihood hypocenter (km).
    pub hypocenter: [f64; 3],
    /// Origin time (s since 1970-01-01).
    pub origin_time: f64,
    /// Standard deviation of the origin time (s): its spread over the scatter
    /// samples and the error of the mean of the picks (see PORTING.md); NaN
    /// without samples.
    pub origin_time_uncertainty: f64,
    /// Latitude (deg).
    pub latitude: f64,
    /// Longitude (deg).
    pub longitude: f64,
    /// The maximum of the pdf (km^-3) normalized to unit integral over the
    /// search grid, that of `keep_pdf` (the grid search's largest node
    /// value, the oct-tree's largest leaf value); NaN if the pdf cannot be
    /// normalized. With `legacy_nonlinloc`, the original's value: the
    /// re-evaluated exp(ln pdf) at the hypocenter, normalized by the grid
    /// search, unnormalized by the oct-tree (where it overflows to
    /// infinity for many precise picks).
    pub prob_max: f64,
    /// Misfit at the maximum-likelihood point.
    pub misfit: f64,
    /// Largest misfit found.
    pub misfit_max: f64,
    /// RMS residual (s).
    pub rms: f64,
    /// Number of arrivals used.
    pub nphs: usize,
    /// Primary azimuthal gap (deg).
    pub gap: f64,
    /// Secondary azimuthal gap (deg).
    pub gap_secondary: f64,
    /// Number of picks after `$` phases and duplicates.
    pub associated_phase_count: usize,
    /// Number of distinct stations used.
    pub used_station_count: usize,
    /// Distance to the nearest used station (km).
    pub min_distance: f64,
    /// Distance to the farthest used station (km).
    pub max_distance: f64,
    /// Median station distance (km).
    pub median_distance: f64,
    /// Vp/Vs ratio estimated from S-P pairs (NaN with fewer than two).
    pub vp_vs: f64,
    /// Number of S-P pairs.
    pub vp_vs_pairs: usize,
    /// Range of the S-P times (s; NaN without pairs).
    pub ts_tp_range: f64,
    /// Expectation (mean) hypocenter (km).
    pub expectation: [f64; 3],
    /// Expectation latitude, longitude (deg).
    pub expectation_latlon: [f64; 2],
    /// Covariance of the hypocenter pdf (km^2).
    pub covariance: [[f64; 3]; 3],
    /// 68% confidence ellipsoid.
    pub ellipsoid: Ellipsoid,
    /// 68% horizontal confidence ellipse.
    pub ellipse: Ellipse,
    /// Search summary.
    pub search: SearchInfo,
    /// Arrivals with a travel-time grid, in distance order.
    pub arrivals: Vec<LocatedArrival>,
    /// Dropped picks.
    pub dropped: Vec<(usize, DropReason)>,
    /// Pdf samples `[x, y, z, ln pdf]`, if requested. The ln pdf is not
    /// normalized: oct-tree values are those of the sampled cells (ln of
    /// the likelihood times the weight-matrix sum), grid-search values are
    /// normalized ln pdf of the sampled nodes; only differences within one
    /// event are meaningful.
    pub scatter: Vec<[f64; 4]>,
    /// Pdf cells `[x, y, z, dx, dy, dz, ln pdf]` (normalized to unit
    /// integral; NaN for nodes without travel times), if requested.
    pub pdf: Vec<[f64; 7]>,
}

impl EventLocation {
    pub(crate) fn failed(status: Status, reason: Reason) -> Self {
        let nan3 = [f64::NAN; 3];
        Self {
            status,
            reason,
            failure_index: None,
            hypocenter: nan3,
            origin_time: f64::NAN,
            origin_time_uncertainty: f64::NAN,
            latitude: f64::NAN,
            longitude: f64::NAN,
            prob_max: f64::NAN,
            misfit: f64::NAN,
            misfit_max: f64::NAN,
            rms: f64::NAN,
            nphs: 0,
            gap: f64::NAN,
            gap_secondary: f64::NAN,
            associated_phase_count: 0,
            used_station_count: 0,
            min_distance: f64::NAN,
            max_distance: f64::NAN,
            median_distance: f64::NAN,
            vp_vs: f64::NAN,
            vp_vs_pairs: 0,
            ts_tp_range: f64::NAN,
            expectation: nan3,
            expectation_latlon: [f64::NAN; 2],
            covariance: [nan3; 3],
            ellipsoid: Ellipsoid::NULL,
            ellipse: Ellipse::NULL,
            search: SearchInfo::None,
            arrivals: Vec::new(),
            dropped: Vec::new(),
            scatter: Vec::new(),
            pdf: Vec::new(),
        }
    }

    /// True for [`Status::Located`] and [`Status::Rejected`].
    pub fn has_location(&self) -> bool {
        matches!(self.status, Status::Located | Status::Rejected)
    }
}

/// Locate all events in parallel and return the results as columns.
/// Grids are found by station label and phase (first the pick phase, then
/// its `LOCPHASEID` phase; the first grid of a label and phase wins).
/// Parameter errors fail the call; bad picks fail only their event.
pub fn locate(
    picks: &Picks,
    events: &Events,
    grids: &[TravelTimeGrid],
    config: &LocateConfig,
) -> Result<Locations> {
    let events = locate_events(picks, events, grids, config)?;
    Ok(Locations::from_events(&events, config.legacy_nonlinloc))
}

/// [`locate`], returning one [`EventLocation`] per event.
pub fn locate_events(
    picks: &Picks,
    events: &Events,
    grids: &[TravelTimeGrid],
    config: &LocateConfig,
) -> Result<Vec<EventLocation>> {
    picks.validate()?;
    events.validate(picks.len())?;
    config.validate()?;
    let mut index: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, g) in grids.iter().enumerate() {
        index
            .entry((g.station.label.as_str(), g.phase.as_str()))
            .or_insert(i);
    }
    let checks: Vec<GridCheck> = grids.iter().map(|g| check_grid(config, g)).collect();
    let shared = Shared {
        picks,
        grids,
        index,
        checks,
        cfg: config,
    };
    Ok((0..events.len())
        .into_par_iter()
        .map(|e| {
            let stream = events.stream.map_or(e as u64, |s| s[e] as u64);
            let mut rng = Rng::for_stream(config.seed, stream);
            let lo = events.offsets[e] as usize;
            let hi = events.offsets[e + 1] as usize;
            locate_event(&shared, lo..hi, &mut rng)
        })
        .collect())
}

/// Read-only inputs shared by the events.
struct Shared<'a, 'p, 'g> {
    picks: &'a Picks<'p>,
    grids: &'a [TravelTimeGrid<'g>],
    index: HashMap<(&'a str, &'a str), usize>,
    checks: Vec<GridCheck>,
    cfg: &'a LocateConfig,
}

/// Working state of one arrival.
struct Work {
    pick: usize,
    /// `IsPhaseID(phase, "P")` / `"S"`, for the Vp/Vs estimate.
    is_p: bool,
    is_s: bool,
    error: f64,
    obs_time: f64,
    abs_time: bool,
    grid: usize,
    /// Factor of the grid's travel times: the Vp/Vs ratio for an S pick
    /// on a P grid, else 1 (NLLoc's `tfact`).
    tfact: f64,
    /// An S pick on its companion's P grid (NLLoc's `n_companion >= 0`).
    companion: bool,
    ignored: IgnoreReason,
    delay: f64,
    pred: f64,
    pred_best: f64,
    weight: f64,
    tt_error: f64,
    residual: f64,
    dist: f64,
    azim: f64,
    ray: (f64, f64, i64),
}

impl Work {
    fn used(&self) -> bool {
        self.ignored == IgnoreReason::Used
    }
}

fn dist_ok(cfg: &LocateConfig, sta: &Station, cx: f64, cy: f64) -> bool {
    let (dmin, dmax) = (cfg.min_dist_sta_grid, cfg.max_dist_sta_grid);
    let d = sta.distance(cx, cy);
    if dmin < dmax {
        !((dmin > SMALL_DOUBLE && d < dmin) || (dmax > SMALL_DOUBLE && d > dmax))
    } else {
        !(dmin > SMALL_DOUBLE && dmax > SMALL_DOUBLE && d < dmin && d > dmax)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GridCheck {
    Ok,
    Ignore,
    Reject,
}

/// `IsGridInside`, `IsDistStaGridOK`, `IsGrid2DBigEnough`.
fn check_grid(cfg: &LocateConfig, g: &TravelTimeGrid) -> GridCheck {
    let s = &cfg.grid;
    let (cx, cy) = (
        (s.origin[0] + s.max(0)) / 2.0,
        (s.origin[1] + s.max(1)) / 2.0,
    );
    let near = dist_ok(cfg, &g.station, cx, cy);
    match g.mode {
        TimeGridMode::Grid3D => {
            if !s.is_inside(&g.geometry) {
                GridCheck::Reject
            } else if !near {
                GridCheck::Ignore
            } else {
                GridCheck::Ok
            }
        }
        TimeGridMode::Grid2D => {
            if !near {
                return GridCheck::Ignore;
            }
            let t = &g.geometry;
            // (as `is_inside` allows for a 3D grid)
            let roundoff = [1, 2].map(|a| ROUNDOFF * t.spacing[a]);
            let extent = t.max(1) - t.origin[1] + roundoff[0];
            let corners = [
                (s.origin[0], s.origin[1]),
                (s.origin[0], s.max(1)),
                (s.max(0), s.max(1)),
                (s.max(0), s.origin[1]),
            ];
            let too_far = corners
                .iter()
                .any(|&(x, y)| g.station.distance(x, y) > extent);
            let above = s.origin[2] < t.origin[2] - roundoff[1];
            if too_far || above || s.max(2) > t.max(2) + roundoff[1] {
                GridCheck::Reject
            } else {
                GridCheck::Ok
            }
        }
    }
}

/// Station correction of a pick (`ApplyTimeDelays`): the first delay whose
/// label matches and whose phase equals the pick phase or its mapped phase.
fn station_delay(cfg: &LocateConfig, station: &str, phase: &str, mapped: &str) -> f64 {
    cfg.delays
        .iter()
        .find(|d| d.station == station && (d.phase == mapped || d.phase == phase))
        .map_or(0.0, |d| d.delay)
}

/// `isExcluded` (without `LOCINCLUDE`).
fn excluded(cfg: &LocateConfig, station: &str, phase: &str) -> bool {
    cfg.exclude.iter().any(|x| {
        let n = station.len().min(x.station.len());
        station.as_bytes()[..n] == x.station.as_bytes()[..n] && (x.phase == phase || x.phase == "*")
    })
}

fn locate_event(
    sh: &Shared<'_, '_, '_>,
    range: std::ops::Range<usize>,
    rng: &mut Rng,
) -> EventLocation {
    let (p, cfg, ids) = (sh.picks, sh.cfg, &sh.cfg.phase_ids);
    // Bad pick values fail the event (lowest index first).
    for i in range.clone() {
        let w = p.weight(i);
        if !(p.time[i].is_finite() && p.error[i] >= 0.0 && p.error[i].is_finite() && w.is_finite())
        {
            let mut out = EventLocation::failed(Status::Invalid, Reason::InvalidPick);
            out.failure_index = Some(i);
            return out;
        }
    }
    // checkObs: drop `$` phases and duplicates.
    let mut dropped = Vec::new();
    let mut read: Vec<usize> = Vec::new();
    for i in range {
        if ids.is(&p.phase[i], "$") {
            dropped.push((i, DropReason::Dollar));
            continue;
        }
        let dup = read.iter().any(|&j| {
            p.station[j] == p.station[i]
                && p.phase[j] == p.phase[i]
                && match cfg.duplicates {
                    DuplicatePolicy::RejectAll => true,
                    DuplicatePolicy::RejectSameTime => {
                        (p.time[j] / 60.0).floor() == (p.time[i] / 60.0).floor()
                            && (p.time[j] - p.time[i]).abs() <= (p.error[i] + p.error[j]) / 2.0
                    }
                    DuplicatePolicy::Keep => false,
                }
        });
        if dup {
            dropped.push((i, DropReason::Duplicate));
        } else {
            read.push(i);
        }
    }
    let associated = read.len();
    let fail = |reason: Reason, dropped: Vec<(usize, DropReason)>| {
        let mut out = EventLocation::failed(Status::NotLocated, reason);
        out.associated_phase_count = associated;
        out.dropped = dropped;
        out
    };
    if read.is_empty() {
        return fail(Reason::NoPicks, dropped);
    }
    // HomogDateTime / SortArrivalsTime: times relative to the first day.
    let t_ref = read
        .iter()
        .map(|&i| (p.time[i] / 86400.0).floor() * 86400.0)
        .fold(f64::INFINITY, f64::min);
    // NLLoc leaves picks at the same time in the order of its input, and the
    // origin-time weight of EDT_OT_WT depends on that order; by station and
    // phase, the order of the input does not count.
    read.sort_by(|&a, &b| {
        p.time[a]
            .total_cmp(&p.time[b])
            .then_with(|| p.station[a].cmp(&p.station[b]))
            .then_with(|| p.phase[a].cmp(&p.phase[b]))
    });
    let mut work: Vec<Work> = Vec::new();
    // every pick checked so far, dropped ones included: (station, P phase,
    // grid if used), the arrivals NLLoc's `IsSameArrival` searches for the
    // companion of an S pick
    let mut checked: Vec<(&str, bool, Option<usize>)> = Vec::new();
    let mut n_loc = 0usize;
    let mut n_s = 0usize;
    for i in read {
        let raw = p.phase[i].as_str();
        let zero_weight = raw.starts_with('*')
            || p.weight(i) < VERY_SMALL_DOUBLE
            || p.error[i] >= ARRIVAL_ERROR_NULL_TEST;
        let phase = raw.strip_prefix('*').unwrap_or(raw);
        let mapped = ids.eval(phase);
        let station = p.station[i].as_str();
        let is_p = ids.is(raw, "P");
        // VpVsRatio > 0: an S pick takes the P grid of its companion (the
        // first earlier P pick of the station, if used), else its own
        // grid, else the station's P grid
        let ratio = cfg.vp_vs_ratio.filter(|_| ids.is(phase, "S"));
        let companion = ratio.and_then(|_| {
            checked
                .iter()
                .find(|c| c.0 == station && c.1)
                .and_then(|c| c.2)
        });
        let own = || {
            sh.index
                .get(&(station, phase))
                .or_else(|| sh.index.get(&(station, mapped.as_str())))
                .copied()
        };
        let has_companion = companion.is_some() && ratio.is_some();
        let (grid, tfact) = match (companion, ratio) {
            (Some(g), Some(r)) => (Some(g), r),
            (_, Some(r)) => match own() {
                Some(g) => (Some(g), 1.0),
                None => (sh.index.get(&(station, "P")).copied(), r),
            },
            _ => (own(), 1.0),
        };
        let Some(grid) = grid else {
            dropped.push((i, DropReason::NoGrid));
            checked.push((station, is_p, None));
            continue;
        };
        let check = sh.checks[grid];
        if check == GridCheck::Reject {
            dropped.push((i, DropReason::GridTooSmall));
            checked.push((station, is_p, None));
            continue;
        }
        let abs_time = !p.instrument(i).starts_with('*');
        let ignored = if zero_weight {
            IgnoreReason::ZeroWeight
        } else if excluded(cfg, station, raw) {
            IgnoreReason::Excluded
        } else if check == GridCheck::Ignore {
            IgnoreReason::Distance
        } else if !abs_time && !cfg.method.is_edt() {
            IgnoreReason::Relative
        } else if n_loc >= cfg.max_num_arrivals {
            IgnoreReason::MaxArrivals
        } else {
            IgnoreReason::Used
        };
        if ignored == IgnoreReason::Used {
            n_loc += 1;
            n_s += usize::from(ids.is(raw, "S"));
        }
        checked.push((
            station,
            is_p,
            (ignored == IgnoreReason::Used).then_some(grid),
        ));
        let delay = station_delay(cfg, station, raw, &mapped);
        work.push(Work {
            pick: i,
            is_p,
            is_s: ids.is(raw, "S"),
            error: p.error[i],
            obs_time: p.time[i] - t_ref - delay,
            abs_time,
            grid,
            tfact,
            companion: has_companion,
            ignored,
            delay,
            pred: f64::NAN,
            pred_best: -1.0e20,
            weight: 0.0,
            tt_error: 0.0,
            residual: f64::NAN,
            dist: 0.0,
            azim: 0.0,
            ray: (f64::NAN, f64::NAN, 0),
        });
    }
    dropped.sort_unstable_by_key(|d| d.0);
    if work.is_empty() {
        // Name the grids that exist but are too small: the original reports
        // no usable grid either way.
        let too_small = dropped.iter().any(|d| d.1 == DropReason::GridTooSmall);
        let reason = if too_small {
            Reason::GridTooSmall
        } else {
            Reason::NoGrid
        };
        return fail(reason, dropped);
    }
    if n_loc < cfg.min_num_arrivals || n_loc == 0 {
        return fail(Reason::TooFewArrivals, dropped);
    }
    if n_s < cfg.min_num_s_arrivals {
        return fail(Reason::TooFewS, dropped);
    }
    // SortArrivalsIgnore, then SortArrivalsTime (both stable): the used
    // arrivals first, by time with the station delays subtracted. Epoch
    // seconds resolve 0.24 us, so equal times can come out of the subtraction
    // in either order, by the date; rounded to 1 us they stay equal.
    work.sort_by_key(|w| !w.used());
    work[..n_loc].sort_by_key(|w| (w.obs_time * 1e6).round() as i64);
    if cfg.vp_vs_ratio.is_some() {
        // NLLoc resolves the companions again in that order: the first P
        // pick of the station
        for k in 0..work.len() {
            if work[k].companion {
                let station = &p.station[work[k].pick];
                let first = (0..work.len())
                    .find(|&j| j != k && work[j].is_p && p.station[work[j].pick] == *station);
                // the companion found when the pick was read is among them
                work[k].grid = work[first.expect("companion arrival")].grid;
            }
        }
    }
    let used = &work[..n_loc];
    let data = ArrivalData {
        obs: used.iter().map(|w| w.obs_time).collect(),
        error: used.iter().map(|w| p.error[w.pick]).collect(),
        prior: used.iter().map(|w| p.weight(w.pick)).collect(),
        abs_time: used.iter().map(|w| w.abs_time).collect(),
        sta_inst: used
            .iter()
            .map(|w| (p.station[w.pick].clone(), p.instrument(w.pick).to_string()))
            .collect(),
        phase: used.iter().map(|w| p.phase[w.pick].clone()).collect(),
        station: used
            .iter()
            .map(|w| sh.grids[w.grid].station.position())
            .collect(),
    };
    let ev = match Evaluator::new(
        data,
        cfg.method,
        cfg.gaussian,
        cfg.gaussian2,
        cfg.use_prior_weights,
    ) {
        Ok(ev) => ev,
        Err(_) => return fail(Reason::SingularCovariance, dropped),
    };
    for (i, w) in work[..n_loc].iter_mut().enumerate() {
        w.weight = ev.weight[i];
        w.tt_error = ev.tt_error[i];
    }
    let mut ctx = Ctx {
        cfg,
        grids: sh.grids,
        work,
        n_loc,
        ev,
    };
    let found = match cfg.search {
        Search::OctTree(params) => ctx.octree(&params, rng),
        Search::Grid { num_scatter } => ctx.grid_search(num_scatter, rng),
    };
    let Some(mut loc) = found else {
        return fail(Reason::NoTravelTimes, dropped);
    };
    loc.dropped = dropped;
    loc.associated_phase_count = associated;
    if !ctx.finish(&mut loc, t_ref) {
        let mut out = fail(Reason::OriginTime, loc.dropped);
        out.associated_phase_count = associated;
        return out;
    }
    loc
}

struct Ctx<'a, 'g> {
    cfg: &'a LocateConfig,
    grids: &'a [TravelTimeGrid<'g>],
    work: Vec<Work>,
    n_loc: usize,
    ev: Evaluator,
}

/// Search output before post-processing.
struct Best {
    x: [f64; 3],
    misfit: f64,
    misfit_max: f64,
}

impl Ctx<'_, '_> {
    /// `getTravelTimes`: predicted times of the used arrivals at `p`;
    /// returns the number of arrivals without a time.
    fn travel_times(&mut self, p: [f64; 3]) -> usize {
        let mut n_rej = 0;
        for i in 0..self.n_loc {
            let w = &self.work[i];
            // tfact is 1 but for S picks on P grids (`vp_vs_ratio`)
            let t = self.grids[w.grid]
                .travel_time(p[0], p[1], p[2])
                .map_or(-1.0e30, |t| t * w.tfact);
            if t < 0.0 {
                n_rej += 1;
            }
            self.ev.pred[i] = t;
        }
        n_rej
    }

    /// Keep the current predicted times as those of the best point.
    fn keep_best_times(&mut self) {
        for w in 0..self.n_loc {
            self.work[w].pred_best = self.ev.pred[w];
        }
    }

    fn octree(&mut self, p: &OctTreeParams, rng: &mut Rng) -> Option<EventLocation> {
        let mut tree = OctTree::new(&self.cfg.grid, p);
        let log_wt = self.ev.wt_sum.ln();
        let mut n_samples = 0usize;
        let mut smallest = [0.0; 3];
        // Cells where an arrival has no travel time are not candidates
        // (as in the grid search; see PORTING.md): zero probability.
        let evaluate = |ctx: &mut Self, tree: &mut OctTree, i: usize| {
            let c = tree.nodes[i].center;
            if ctx.travel_times(c) > 0 {
                tree.add_result(i, -LARGE_FLOAT);
                return None;
            }
            let q = ctx.ev.evaluate(false);
            tree.add_result(i, log_wt + q.value);
            Some(q)
        };
        let mut best_root: Option<(f64, usize, f64)> = None;
        for i in 0..tree.num_roots() {
            let q = evaluate(self, &mut tree, i);
            n_samples += 1;
            smallest = tree.nodes[i].ds;
            if let Some(q) = q
                && best_root.is_none_or(|(v, _, _)| q.value >= v)
            {
                best_root = Some((q.value, i, q.misfit));
            }
        }
        // no cell has times for every arrival
        best_root?;
        let n_initial = n_samples;
        let mut value_max = -1.0e30;
        let mut best: Option<(usize, f64)> = None;
        let mut misfit_max = -1.0e30;
        let min_size = p.min_node_size;
        while n_samples < p.max_num_nodes {
            let leaf = tree.best_leaf(if p.stop_on_min_node_size {
                None
            } else {
                Some(min_size)
            });
            let Some(parent) = leaf else { break };
            let pc = tree.nodes[parent].center;
            let pds = tree.nodes[parent].ds;
            for nb in 0..7 {
                let target = if nb == 0 {
                    parent
                } else {
                    let a = (nb - 1) / 2;
                    let sign = if nb % 2 == 1 { 1.0 } else { -1.0 };
                    let mut c = pc;
                    c[a] += sign * (pds[a] + smallest[a]) / 2.0;
                    match tree.leaf_containing(c) {
                        Some(n) if tree.nodes[n].ds[2] >= 0.99 * pds[2] => n,
                        _ => continue,
                    }
                };
                let first = tree.subdivide(target);
                for k in first..first + 8 {
                    for (s, d) in smallest.iter_mut().zip(tree.nodes[k].ds) {
                        *s = f64::min(*s, d);
                    }
                    let q = evaluate(self, &mut tree, k);
                    n_samples += 1;
                    let Some(q) = q else { continue };
                    if q.value >= value_max {
                        value_max = q.value;
                        best = Some((k, q.misfit));
                        self.keep_best_times();
                    }
                    if q.misfit > 0.0 && q.misfit > misfit_max {
                        misfit_max = q.misfit;
                    }
                }
            }
            if p.stop_on_min_node_size && smallest.iter().any(|&s| s < min_size) {
                break;
            }
        }
        // Without any subdivision the original keeps an undefined
        // hypocenter; use the best initial cell instead.
        let (node, misfit) = match best {
            Some(b) => b,
            None => {
                let (_, i, m) = best_root.expect("at least one root");
                let c = tree.nodes[i].center;
                self.travel_times(c);
                self.keep_best_times();
                (i, m)
            }
        };
        let hypo = tree.nodes[node].center;
        let hds = tree.nodes[node].ds;
        let rejected = on_boundary(&self.cfg.grid, hypo, hds[0], hds[2]);
        let vmax = tree.nodes[node].value;
        let integral = tree.integral(vmax);
        let (mut loc, _) = self.save_best(Best {
            x: hypo,
            misfit,
            misfit_max,
        });
        if !self.cfg.legacy_nonlinloc {
            // The largest leaf value of the pdf normalized to unit integral
            // (that of `keep_pdf` and the scatter), as for the grid search;
            // the original reports exp(ln pdf) at the hypocenter,
            // unnormalized (see PORTING.md).
            let leaf_max = tree
                .leaves()
                .map(|i| tree.nodes[i].value)
                .fold(f64::NEG_INFINITY, f64::max);
            loc.prob_max = if integral.is_finite() && integral > 0.0 {
                (leaf_max - vmax).exp() / integral
            } else {
                f64::NAN
            };
        }
        if rejected {
            loc.status = Status::Rejected;
        }
        let mut scatter_volume = None;
        let normal = integral.is_finite() && integral > 0.0;
        if p.num_scatter > 0 && normal {
            let (s, vol) = tree.scatter(p.num_scatter, vmax, integral, rng);
            scatter_volume = Some(vol);
            loc.scatter = s;
        }
        if loc.scatter.len() >= 4 {
            let mean = stats::sample_mean(&loc.scatter);
            let cov = stats::sample_covariance(&loc.scatter, mean);
            self.set_statistics(&mut loc, mean, cov);
            loc.origin_time_uncertainty = self.origin_time_uncertainty(&loc.scatter);
        } else if normal {
            // Fewer samples than a covariance in space needs: integrate over
            // the leaves (see PORTING.md).
            let (mean, cov) = tree.moments(vmax, integral);
            self.set_statistics(&mut loc, mean, cov);
        }
        if !self.cfg.keep_scatter {
            loc.scatter = Vec::new();
        }
        if self.cfg.keep_pdf {
            let norm = vmax + integral.ln();
            loc.pdf = tree
                .leaves()
                .map(|i| {
                    let n = &tree.nodes[i];
                    let [x, y, z] = n.center;
                    let [dx, dy, dz] = n.ds;
                    [x, y, z, dx, dy, dz, n.value - norm]
                })
                .collect();
        }
        loc.search = SearchInfo::OctTree {
            n_initial,
            n_evaluated: n_samples,
            smallest,
            integral,
            scatter_volume,
        };
        Some(loc)
    }

    fn grid_search(&mut self, num_scatter: usize, rng: &mut Rng) -> Option<EventLocation> {
        let g = self.cfg.grid;
        let legacy = self.cfg.legacy_nonlinloc;
        let mut values = vec![0.0; g.len()];
        let mut valid = vec![false; g.len()];
        let mut misfit_min = 1.0e30;
        let mut misfit_max = -1.0e30;
        // Maximum-likelihood node (or, legacy, minimum-misfit node).
        let mut best: Option<([f64; 3], f64, f64)> = None;
        let mut k = 0;
        for ix in 0..g.shape[0] {
            for iy in 0..g.shape[1] {
                for iz in 0..g.shape[2] {
                    let p = g.node([ix, iy, iz]);
                    if self.travel_times(p) > 0 {
                        // zero probability; the original's sentinel
                        // (legacy) can exceed the valid values of very
                        // inconsistent picks
                        values[k] = if legacy {
                            -LARGE_FLOAT
                        } else {
                            f64::NEG_INFINITY
                        };
                    } else {
                        let q = self.ev.evaluate(false);
                        values[k] = q.value;
                        valid[k] = true;
                        let better = match best {
                            None => true,
                            Some(_) if legacy => q.misfit < misfit_min,
                            Some((_, v, _)) => v.is_nan() || q.value > v,
                        };
                        if better {
                            best = Some((p, q.value, q.misfit));
                            self.keep_best_times();
                        }
                        misfit_min = f64::min(misfit_min, q.misfit);
                        if q.misfit > misfit_max {
                            misfit_max = q.misfit;
                        }
                    }
                    k += 1;
                }
            }
        }
        let (x, _, misfit) = best?;
        let (mut loc, value_best) = self.save_best(Best {
            x,
            misfit,
            misfit_max,
        });
        loc.search = SearchInfo::Grid { n_points: g.len() };
        // CalcConfidenceIntrvl / GenEventScatterGrid / CalcExpectation /
        // CalcCovariance, with values shifted by their maximum to avoid
        // underflow.
        let vmax = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let dv = g.spacing[0] * g.spacing[1] * g.spacing[2];
        let sum: f64 = values.iter().map(|v| (v - vmax).exp()).sum();
        let norm = sum * dv;
        // The maximum of the normalized pdf (that of `keep_pdf`), as for the
        // oct-tree. The original (legacy) normalizes exp(ln pdf) at the
        // hypocenter as `save_best` re-evaluates it with the origin time:
        // for EDT_OT_WT that uses the maximum-likelihood origin-time
        // variance, so it differs from the searched node value (see
        // PORTING.md).
        loc.prob_max = if legacy {
            (value_best - vmax).exp() / norm
        } else {
            1.0 / norm
        };
        let mut mean = [0.0; 3];
        let mut second = [[0.0; 3]; 3];
        let mut samples = Vec::new();
        let mut k = 0;
        for ix in 0..g.shape[0] {
            for iy in 0..g.shape[1] {
                for iz in 0..g.shape[2] {
                    let pdf = (values[k] - vmax).exp() / norm;
                    let i = [ix, iy, iz];
                    let p = g.node(i);
                    if self.cfg.keep_pdf {
                        let ln = if valid[k] { pdf.ln() } else { f64::NAN };
                        let [dx, dy, dz] = g.spacing;
                        loc.pdf.push([p[0], p[1], p[2], dx, dy, dz, ln]);
                    }
                    k += 1;
                    for a in 0..3 {
                        mean[a] += pdf * i[a] as f64;
                        for b in 0..3 {
                            second[a][b] += pdf * p[a] * p[b];
                        }
                    }
                    let mut xn = num_scatter as f64 * dv * pdf;
                    while xn > 0.0 {
                        if xn > 1.0 || xn - xn.trunc() > rng.uniform() {
                            let s: [f64; 3] = std::array::from_fn(|a| {
                                p[a] + (rng.uniform() - 0.5) * g.spacing[a]
                            });
                            samples.push([s[0], s[1], s[2], pdf.ln()]);
                        }
                        xn -= 1.0;
                    }
                }
            }
        }
        let mean: [f64; 3] = std::array::from_fn(|a| g.origin[a] + mean[a] * g.spacing[a] * dv);
        let cov: [[f64; 3]; 3] =
            std::array::from_fn(|a| std::array::from_fn(|b| second[a][b] * dv - mean[a] * mean[b]));
        if self.cfg.keep_scatter {
            loc.scatter = samples;
        }
        self.set_statistics(&mut loc, mean, cov);
        Some(loc)
    }

    fn set_statistics(&self, loc: &mut EventLocation, mean: [f64; 3], cov: [[f64; 3]; 3]) {
        loc.expectation = mean;
        let (lat, lon) = self.cfg.projection.to_latlon(mean[0], mean[1]);
        loc.expectation_latlon = [lat, lon];
        loc.covariance = cov;
        loc.ellipsoid = stats::error_ellipsoid(&cov, DELTA_CHI_SQR_68_3);
        loc.ellipse = stats::horizontal_ellipse(&cov, DELTA_CHI_SQR_68_2);
    }

    /// The standard deviation of the origin time (s), from its spread over the
    /// `samples` and the error of the weighted mean of the picks at the best
    /// point (whose weights and errors `save_best` has set).
    fn origin_time_uncertainty(&mut self, samples: &[[f64; 4]]) -> f64 {
        let (mut variance, mut total) = (0.0, 0.0);
        for w in &self.work[..self.n_loc] {
            variance += w.weight * w.weight * (w.error * w.error + w.tt_error * w.tt_error);
            total += w.weight;
        }
        let mut times = Vec::with_capacity(samples.len());
        for s in samples {
            if self.travel_times([s[0], s[1], s[2]]) == 0 {
                times.push(self.ev.evaluate(true).otime);
            }
        }
        let n = times.len() as f64;
        let mean = times.iter().sum::<f64>() / n;
        let spread = times.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / n;
        (spread + variance / (total * total)).sqrt()
    }

    /// `SaveBestLocation`: predicted times, angles and origin time at the
    /// maximum-likelihood point; also returns ln(pdf) there.
    fn save_best(&mut self, best: Best) -> (EventLocation, f64) {
        let [x, y, z] = best.x;
        for w in self.work.iter_mut() {
            let g = &self.grids[w.grid];
            w.dist = g.station.distance(x, y);
            w.azim = g.station.azimuth_from(x, y);
            w.pred = if w.pred_best > 0.0 {
                w.pred_best
            } else {
                g.travel_time(x, y, z).map_or(0.0, |t| t * w.tfact)
            };
            if self.cfg.angles {
                // Without an angle grid, outside it or at its edge (null
                // angles), the angles stay unknown (the original writes
                // -1, -1, 0 or the null angles 400, 200, 0).
                if let Some(t) = g.take_off(x, y, z).filter(|t| !t.is_null()) {
                    let az = if g.mode == TimeGridMode::Grid2D {
                        resolve_2d_azimuth(t.azimuth, w.azim)
                    } else {
                        t.azimuth
                    };
                    w.ray = (az, t.dip, t.quality);
                }
            }
        }
        for i in 0..self.n_loc {
            self.ev.pred[i] = self.work[i].pred;
        }
        let q = self.ev.evaluate(true);
        for i in 0..self.n_loc {
            self.work[i].weight = self.ev.weight[i];
            self.work[i].tt_error = self.ev.tt_error[i];
        }
        let (lat, lon) = self.cfg.projection.to_latlon(x, y);
        let mut loc = EventLocation::failed(Status::Located, Reason::None);
        loc.hypocenter = best.x;
        loc.origin_time = q.otime;
        loc.latitude = lat;
        loc.longitude = lon;
        loc.prob_max = q.value.exp();
        loc.misfit = best.misfit;
        loc.misfit_max = best.misfit_max;
        loc.rms = if q.otime_var > 0.0 {
            q.otime_var.sqrt()
        } else {
            f64::NAN
        };
        loc.nphs = self.n_loc;
        (loc, q.value)
    }

    /// `StdDateTime`, `CalcAzimuthGap`, `SortArrivalsDist`,
    /// `CalcArrivalCounts`, `CalcArrivalDistances`. Returns false if the
    /// origin time is not representable.
    fn finish(&mut self, loc: &mut EventLocation, t_ref: f64) -> bool {
        let otime = loc.origin_time;
        if !otime.is_finite() || otime.abs() >= 1.0e12 {
            return false;
        }
        let (mut rs, mut ws) = (0.0, 0.0);
        for w in self.work.iter_mut() {
            if w.abs_time && w.pred > 0.0 {
                w.residual = w.obs_time - otime - w.pred;
                rs += w.weight * w.residual * w.residual;
                ws += w.weight;
            }
        }
        if loc.rms.is_nan() && ws > 0.0 {
            loc.rms = (rs / ws).sqrt();
        }
        loc.origin_time = t_ref + otime;
        let used = |w: &Work| w.used() && w.weight > VERY_SMALL_DOUBLE;
        let az: Vec<f64> = self
            .work
            .iter()
            .filter(|w| used(w))
            .map(|w| w.azim)
            .collect();
        (loc.gap, loc.gap_secondary) = azimuth_gap(az);
        self.work.sort_by(|a, b| {
            a.dist
                .total_cmp(&b.dist)
                .then(a.obs_time.total_cmp(&b.obs_time))
        });
        let grids = self.grids;
        let label = |w: &Work| grids[w.grid].station.label.as_str();
        let n_sta = count_stations(
            self.work.iter().filter(|w| w.used()).map(label),
            self.cfg.legacy_nonlinloc,
        );
        loc.used_station_count = n_sta;
        (loc.min_distance, loc.max_distance, loc.median_distance) = distances(
            self.work
                .iter()
                .filter(|w| used(w))
                .map(|w| (label(w), w.dist)),
            n_sta,
            self.cfg.legacy_nonlinloc,
        );
        let pairs: Vec<[f64; 4]> = self
            .work
            .windows(2)
            .filter(|w| label(&w[0]) == label(&w[1]) && w[0].is_p && w[1].is_s)
            .map(|w| {
                // DELAY_CORR: the observed times, delays added back
                let t = |a: &Work| a.obs_time + a.delay;
                [t(&w[0]), w[0].error, t(&w[1]), w[1].error]
            })
            .collect();
        (loc.vp_vs, loc.vp_vs_pairs, loc.ts_tp_range) =
            vp_vs_estimate(&pairs, self.cfg.legacy_nonlinloc);
        let proj = &self.cfg.projection;
        loc.arrivals = self
            .work
            .iter()
            .map(|w| LocatedArrival {
                pick: w.pick,
                ignored: w.ignored,
                travel_time: if w.pred > 0.0 { w.pred } else { f64::NAN },
                residual: w.residual,
                weight: w.weight,
                station: grids[w.grid].station.position(),
                distance: w.dist,
                azimuth: proj.rect_to_geog_azimuth(w.azim),
                ray_azimuth: if w.ray.0 >= 0.0 {
                    proj.rect_to_geog_azimuth(w.ray.0)
                } else {
                    f64::NAN
                },
                ray_dip: w.ray.1,
                ray_quality: w.ray.2,
                tt_error: w.tt_error,
                delay: w.delay,
            })
            .collect();
        true
    }
}

/// Vp/Vs ratio from S-P pairs `[tp, error_p, ts, error_s]` of the same
/// station, consecutive in distance order (`CalculateVpVsEstimate`, after
/// Lahr, 1989, HYPOELLIPSE, USGS OFR 89-116, ch. 5): the ratio `B` that
/// minimizes the weighted scatter of the centred `ts - B tp`, by a
/// shrinking 7-point search from 2.0. Returns the ratio (NaN with fewer
/// than two pairs), the number of pairs and the range of `ts - tp` (NaN
/// without pairs). The original leaves the first pair out of the sums and
/// weights by `1 / (es^2 + B ep^2)`; this uses every pair and the variance
/// `es^2 + B^2 ep^2` of `ts - B tp` unless `legacy`.
fn vp_vs_estimate(pairs: &[[f64; 4]], legacy: bool) -> (f64, usize, f64) {
    let n = pairs.len();
    let tsp = pairs.iter().map(|p| p[2] - p[0]);
    let range = if n == 0 {
        f64::NAN
    } else {
        tsp.clone().fold(f64::NEG_INFINITY, f64::max) - tsp.fold(f64::INFINITY, f64::min)
    };
    if n < 2 {
        return (f64::NAN, n, range);
    }
    let used = if legacy { &pairs[1..] } else { pairs };
    let misfit = |b: f64| {
        let w: Vec<f64> = used
            .iter()
            .map(|p| 1.0 / (p[3] * p[3] + if legacy { b } else { b * b } * p[1] * p[1]))
            .collect();
        let ws: f64 = w.iter().sum();
        let pc: f64 = used.iter().zip(&w).map(|(p, w)| w * p[0]).sum::<f64>() / ws;
        let sc: f64 = used.iter().zip(&w).map(|(p, w)| w * p[2]).sum::<f64>() / ws;
        used.iter()
            .zip(&w)
            .map(|(p, w)| {
                let r = (p[2] - sc) - b * (p[0] - pc);
                w * r * r
            })
            .sum::<f64>()
    };
    let (mut b, mut db, mut tmin) = (2.0, 0.5, f64::INFINITY);
    while db > 1e-5 {
        let mut bmin = b;
        for k in -3..4 {
            let bt = b + f64::from(k) * db;
            let t = misfit(bt);
            if t < tmin {
                (tmin, bmin) = (t, bt);
            }
        }
        b = bmin;
        db *= 0.4;
    }
    (b, n, range)
}

/// Number of used stations (`CalcArrivalCounts`). The original counts label
/// changes between consecutive arrivals in distance order, which counts a
/// station twice when another station's arrival sorts between its own;
/// this counts distinct labels unless `legacy`.
fn count_stations<'a>(labels: impl Iterator<Item = &'a str>, legacy: bool) -> usize {
    let mut seen: Vec<&str> = Vec::new();
    let mut last: Option<&str> = None;
    let mut n = 0;
    for l in labels {
        let new = if legacy {
            last != Some(l)
        } else {
            !seen.contains(&l)
        };
        if new {
            n += 1;
            seen.push(l);
        }
        last = Some(l);
    }
    n
}

/// Minimum, maximum and median station distance (`CalcArrivalDistances`)
/// over arrivals in distance order; the median is over the first arrival
/// of each station (see [`count_stations`] for `legacy`).
fn distances<'a>(
    arrivals: impl Iterator<Item = (&'a str, f64)>,
    n_sta: usize,
    legacy: bool,
) -> (f64, f64, f64) {
    let (mut dmin, mut dmax, mut dmed) = (f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
    let mut count = 0;
    let mut seen: Vec<&str> = Vec::new();
    let mut last: Option<&str> = None;
    for (l, d) in arrivals {
        dmin = dmin.min(d);
        dmax = dmax.max(d);
        let new = if legacy {
            last != Some(l)
        } else {
            !seen.contains(&l)
        };
        if new {
            seen.push(l);
            count += 1;
            if n_sta % 2 == 1 {
                if count == 1 + n_sta / 2 {
                    dmed = d;
                }
            } else if count == n_sta / 2 {
                dmed = d;
            } else if count == 1 + n_sta / 2 {
                dmed = (dmed + d) / 2.0;
            }
        }
        last = Some(l);
    }
    if count == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    (dmin, dmax, dmed)
}

/// `isOnGridBoundary` (top not checked).
fn on_boundary(g: &GridGeometry, p: [f64; 3], tol_xy: f64, tol_z: f64) -> bool {
    (p[0] - g.origin[0]).abs() <= tol_xy
        || (p[0] - g.max(0)).abs() <= tol_xy
        || (p[1] - g.origin[1]).abs() <= tol_xy
        || (p[1] - g.max(1)).abs() <= tol_xy
        || (p[2] - g.max(2)).abs() <= tol_z
}

/// Primary and secondary azimuthal gaps (`CalcAzimuthGap`); 360 for fewer
/// than two (distinct) azimuths.
fn azimuth_gap(mut az: Vec<f64>) -> (f64, f64) {
    az.sort_by(f64::total_cmp);
    let n = az.len();
    if n < 2 {
        return (360.0, 360.0);
    }
    let mut last2 = az[n - 2] - 360.0;
    let mut last = az[n - 1] - 360.0;
    let mut k = 3;
    while last2 == last && k <= n {
        last2 = az[n - k] - 360.0;
        k += 1;
    }
    let (mut g1, mut g2) = (-1.0f64, -1.0f64);
    for &a in &az {
        if a == last {
            continue;
        }
        g1 = g1.max(a - last);
        g2 = g2.max(a - last2);
        last2 = last;
        last = a;
    }
    if g1 < 0.0 { (360.0, 360.0) } else { (g1, g2) }
}

#[cfg(test)]
mod tests;
