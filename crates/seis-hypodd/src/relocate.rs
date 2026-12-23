//! Double-difference relocation (Waldhauser & Ellsworth, 2000).
//!
//! For an event pair (i, j) observed at station k the double difference
//! dr = (t_i - t_j)_obs - (t_i - t_j)_cal is linearized in the hypocentral
//! adjustments of both events (equation 6 of the paper). All equations of a
//! cluster form the weighted system W G m = W d (equation 7), whose columns
//! are scaled to unit length. It is solved by SVD, with four rows that hold
//! the mean shift of the cluster at zero (equation 8), or by damped LSQR
//! (equation 9). Iteration updates the locations, travel times and partial
//! derivatives; data are reweighted by their misfit and the inter-event
//! distance as the user guide documents.
//!
//! Bad data fail only the events they belong to, and a numerical failure
//! fails only its cluster: every event gets an [`EventStatus`].

use rayon::prelude::*;
use seis_check::{CheckError, Kind, finite, not_nan};
use seis_core::frame::LocalFrame;
use seis_core::geom;
use seis_core::lsqr::{LsqrOptions, SparseMatrix, lsqr_op};
use seis_core::units::in_m;

use crate::cluster::{DataTypes, cluster_events};
use crate::data::{
    CatalogDtRef, CrossDtRef, EventsRef, NO_ROW, Phase, StationsRef, index32, phase_at,
};
use crate::error::{Error, Result};
use crate::solver::{DdSystem, svd_solve};
use crate::velocity::{LayeredModel, Ray};

/// Input data weights below this value are not used, and in an iteration
/// set with any cutoff, and in an iteration repeated without its air
/// quakes, observations whose weight falls below it are removed for the
/// rest of the run (black-box calibration, see PORTING.md).
pub const MIN_DATA_WEIGHT: f64 = 1e-5;
/// MAD of unit Gaussian noise (Waldhauser & Ellsworth, 2000, eq. 15).
pub use seis_core::stats::MAD_GAUSSIAN;
/// Factor from standard deviations to the reported location errors: the
/// oracle reports 1.96 standard deviations (the 95% normal quantile), found
/// by black-box comparison, not the 2σ of the user guide's Figure 2.
pub const ERROR_SCALE: f64 = 1.96;
/// Singular values at or below this fraction of the largest are treated as
/// zero.
pub const SVD_RCOND: f64 = 1e-10;
/// Shallowest source depth (km). Shallower sources, air quakes included,
/// are moved to this depth before each iteration, as the original does
/// (black-box finding).
pub const MIN_SOURCE_DEPTH: f64 = 0.01;
/// Largest cluster (events) the SVD solver takes. Its dense factorization
/// needs O((4 N)^2) memory and O((4 N)^3) time: on one core a synthetic
/// catalog of 200 events took 88 s with 12 iterations (PORTING.md). A
/// larger cluster with SVD is an [`Error::Check`] (the original's compiled
/// limit, MAXEVE0, is 215 in the seis build).
pub const MAX_SVD_EVENTS: usize = 200;
/// Clusters up to this size are relocated concurrently; larger ones one
/// after another (their inner steps are parallel), which bounds memory to
/// that of one large cluster.
const SMALL_CLUSTER: usize = 64;

/// Which phases to use (IPHA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSelection {
    /// P only (1).
    P,
    /// S only (2).
    S,
    /// P and S (3).
    Both,
}

impl PhaseSelection {
    /// From the IPHA code.
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            1 => Some(Self::P),
            2 => Some(Self::S),
            3 => Some(Self::Both),
            _ => None,
        }
    }

    /// The IPHA code.
    pub fn code(self) -> i64 {
        match self {
            Self::P => 1,
            Self::S => 2,
            Self::Both => 3,
        }
    }

    fn accepts(self, phase: Phase) -> bool {
        match self {
            Self::P => phase == Phase::P,
            Self::S => phase == Phase::S,
            Self::Both => true,
        }
    }
}

/// Initial locations (ISTART).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartLocations {
    /// All events at the cluster centroid (1).
    Centroid,
    /// Catalog locations (2).
    Catalog,
}

impl StartLocations {
    /// From the ISTART code.
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            1 => Some(Self::Centroid),
            2 => Some(Self::Catalog),
            _ => None,
        }
    }

    /// The ISTART code.
    pub fn code(self) -> i64 {
        match self {
            Self::Centroid => 1,
            Self::Catalog => 2,
        }
    }
}

/// Least-squares solver (ISOLV).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Singular value decomposition (1).
    Svd,
    /// Damped LSQR (2).
    Lsqr,
}

impl Solver {
    /// From the ISOLV code.
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            1 => Some(Self::Svd),
            2 => Some(Self::Lsqr),
            _ => None,
        }
    }

    /// The ISOLV code.
    pub fn code(self) -> i64 {
        match self {
            Self::Svd => 1,
            Self::Lsqr => 2,
        }
    }
}

/// Weighting parameters of one set of iterations, as in hypoDD.inp.
///
/// Cutoffs and distances that are not positive switch the item off.
/// Type weights behave as in the original (black-box findings): a weight
/// of 0 leaves the data unused for the set, but counted in M, the number
/// of data (they come back in later sets unless a set with a cutoff or an
/// air quake removes them), and a negative weight weights
/// the data by its magnitude, the sign cancelling in the least-squares
/// system, with -9 read as -999. In a set with any cutoff (WRCC, WDCC,
/// WRCT or WDCT), and in an iteration repeated without its air quakes,
/// data of either type whose weight is below [`MIN_DATA_WEIGHT`], 0 and
/// negative weights included, are removed for the rest of the run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterationSet {
    /// NITER: number of iterations with these parameters.
    pub niter: usize,
    /// WTCCP: weight of cross-correlation P data.
    pub wt_ccp: f64,
    /// WTCCS: weight of cross-correlation S data.
    pub wt_ccs: f64,
    /// WRCC: residual cutoff of cross-correlation data (s if below 1, else
    /// a multiple of the MAD-based standard deviation). A cutoff that is
    /// infinite or not positive is off.
    pub wr_cc: f64,
    /// WDCC: maximum inter-event distance (km) of cross-correlation data.
    pub wd_cc: f64,
    /// WTCTP: weight of catalog P data.
    pub wt_ctp: f64,
    /// WTCTS: weight of catalog S data.
    pub wt_cts: f64,
    /// WRCT: residual cutoff of catalog data.
    pub wr_ct: f64,
    /// WDCT: maximum inter-event distance (km) of catalog data.
    pub wd_ct: f64,
    /// DAMP: LSQR damping.
    pub damp: f64,
}

impl Default for IterationSet {
    /// One iteration with P weight 1 and S weight 0.5 for both data types,
    /// no cutoffs and no damping.
    fn default() -> Self {
        Self {
            niter: 1,
            wt_ccp: 1.0,
            wt_ccs: 0.5,
            wr_cc: f64::INFINITY,
            wd_cc: f64::INFINITY,
            wt_ctp: 1.0,
            wt_cts: 0.5,
            wr_ct: f64::INFINITY,
            wd_ct: f64::INFINITY,
            damp: 0.0,
        }
    }
}

impl IterationSet {
    /// A-priori weight of a data kind (1 = cc P, 2 = cc S, 3 = ct P, 4 =
    /// ct S), with -9 read as -999.
    fn type_weight(&self, kind: i64) -> f64 {
        let w = [self.wt_ccp, self.wt_ccs, self.wt_ctp, self.wt_cts][kind as usize - 1];
        if w == -9.0 { -999.0 } else { w }
    }

    /// Whether any residual or distance cutoff is on.
    fn has_cutoff(&self) -> bool {
        [self.wr_cc, self.wd_cc, self.wr_ct, self.wd_ct]
            .iter()
            .any(|&c| is_on(c))
    }
}

/// Whether the cutoff `c` leaves anything out.
fn is_on(c: f64) -> bool {
    c > 0.0 && c < f64::INFINITY
}

/// Whether a separation (km) is beyond the distance cutoff `wd`, by more
/// than a micrometre: rounding does not decide on a pair at the cutoff.
fn is_beyond(separation: f64, wd: f64) -> bool {
    separation > wd + 1e-9
}

/// Default iteration sets for the data used: three (catalog or
/// cross-correlation data) or four (both) sets of four iterations, adapted
/// from the HypoDD examples. Each set tightens the residual cutoff (none,
/// 6 and 4 times the MAD-based spread); with both data types the catalog
/// data dominate the first two sets (weights 1 and 0.5 against 0.01 and
/// 0.005) and the cross-correlation data the last two. DAMP is 70.
pub fn default_iterations(data: DataTypes) -> Vec<IterationSet> {
    let set = |cc: (f64, f64, f64), ct: (f64, f64, f64)| IterationSet {
        niter: 4,
        wt_ccp: cc.0,
        wt_ccs: cc.1,
        wr_cc: cc.2,
        wd_cc: f64::INFINITY,
        wt_ctp: ct.0,
        wt_cts: ct.1,
        wr_ct: ct.2,
        wd_ct: f64::INFINITY,
        damp: 70.0,
    };
    let none = f64::INFINITY;
    let off = (0.0, 0.0, none);
    match data {
        DataTypes::Catalog => [none, 6.0, 4.0]
            .iter()
            .map(|&wr| set(off, (1.0, 0.5, wr)))
            .collect(),
        DataTypes::Cross => [none, 6.0, 4.0]
            .iter()
            .map(|&wr| set((1.0, 0.5, wr), off))
            .collect(),
        DataTypes::Both => vec![
            set((0.01, 0.005, none), (1.0, 0.5, none)),
            set((0.01, 0.005, none), (1.0, 0.5, 6.0)),
            set((1.0, 0.5, 6.0), (0.01, 0.005, 6.0)),
            set((1.0, 0.5, 4.0), (0.01, 0.005, 4.0)),
        ],
    }
}

/// hypoDD control parameters (the content of hypoDD.inp without file
/// names).
#[derive(Clone, Debug, PartialEq)]
pub struct HypoddConfig {
    /// IDAT: data types.
    pub data: DataTypes,
    /// IPHA: phases.
    pub phases: PhaseSelection,
    /// DIST: maximum distance (km) between the centroid of the selected
    /// events (ID) and a station; infinite or negative: no limit, and 0: no
    /// station, as the original reads them (probed; PORTING.md).
    pub max_dist: f64,
    /// OBSCC: minimum cross-correlation observations per linked pair.
    pub obs_cc: usize,
    /// OBSCT: minimum catalog observations per linked pair.
    pub obs_ct: usize,
    /// MINDS: minimum pair-station distance (km; not positive: off).
    pub min_ds: f64,
    /// MAXDS: maximum pair-station distance (km; infinite or not positive: off).
    pub max_ds: f64,
    /// MAXGAP: maximum azimuthal gap (degrees) of the stations of a pair
    /// (not in (0, 360): off).
    pub max_gap: f64,
    /// ISTART: initial locations.
    pub start: StartLocations,
    /// ISOLV: solver.
    pub solver: Solver,
    /// IAQ: remove air quakes (true) or reset their depths (false).
    pub remove_airquakes: bool,
    /// Iteration sets, applied in order. Errors name a set by its position
    /// counted from 1 ("iteration set 2" is the second).
    pub iterations: Vec<IterationSet>,
    /// Layered velocity model.
    pub model: LayeredModel,
    /// CID: cluster to relocate (1-based; 0 = all).
    pub cluster: usize,
    /// ID: events to relocate (empty = all).
    pub event_ids: Vec<i64>,
}

impl HypoddConfig {
    /// Defaults with the model `model`: both data types and phases, DIST
    /// 150 km (the user guide's example), OBSCC 0, OBSCT 8, no pair-station or gap limits, catalog
    /// start, SVD, air quakes removed and one default iteration set.
    pub fn new(model: LayeredModel) -> Self {
        Self {
            data: DataTypes::Both,
            phases: PhaseSelection::Both,
            max_dist: 150.0,
            obs_cc: 0,
            obs_ct: 8,
            min_ds: 0.0,
            max_ds: f64::INFINITY,
            max_gap: f64::INFINITY,
            start: StartLocations::Catalog,
            solver: Solver::Svd,
            remove_airquakes: true,
            iterations: vec![IterationSet::default()],
            model,
            cluster: 0,
            event_ids: Vec::new(),
        }
    }

    /// Check the parameters.
    pub fn validate(&self) -> Result<()> {
        not_nan("DIST", self.max_dist)?;
        finite("MINDS", self.min_ds)?;
        not_nan("MAXDS", self.max_ds)?;
        not_nan("MAXGAP", self.max_gap)?;
        if self.iterations.iter().all(|s| s.niter == 0) {
            return Err(Error::Config(
                "at least one iteration is needed (NITER of every set is 0)".into(),
            ));
        }
        for (k, s) in self.iterations.iter().enumerate() {
            let weights = [s.wt_ccp, s.wt_ccs, s.wt_ctp, s.wt_cts, s.damp];
            let cutoffs = [s.wr_cc, s.wd_cc, s.wr_ct, s.wd_ct];
            if weights.iter().any(|x| !x.is_finite()) || cutoffs.iter().any(|x| x.is_nan()) {
                return Err(Error::Config(format!(
                    "iteration set {}: values must be finite (a cutoff may be infinite)",
                    k + 1
                )));
            }
            if self.solver == Solver::Lsqr && s.damp < 0.0 {
                return Err(Error::Config(format!(
                    "iteration set {}: DAMP must not be negative",
                    k + 1
                )));
            }
        }
        Ok(())
    }
}

/// What became of an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventStatus {
    /// Relocated (0).
    Relocated,
    /// Excluded by the ID list or the CID cluster selection (1).
    NotSelected,
    /// Non-finite time, depth or coordinates, or coordinates out of range
    /// (2).
    InvalidEvent,
    /// A catalog differential time of the event has a non-finite value
    /// (3; its row is given).
    InvalidCatalogDt,
    /// A cross-correlation differential time of the event has a non-finite
    /// value (4; its row is given).
    InvalidCrossDt,
    /// No differential times left after data selection (5).
    Unlinked,
    /// Data, but too few to link it into a cluster (OBSCC, OBSCT) (6).
    Isolated,
    /// Lost all its data to the residual and distance cutoffs, or because
    /// their weights were below 1e-5 ([`MIN_DATA_WEIGHT`]) (7).
    RemovedByCutoff,
    /// Relocated above the surface and removed (IAQ = 1) (8).
    AirQuake,
    /// Its cluster could not be relocated (9; see the cluster message).
    ClusterFailed,
    /// Lost all its data because every event it was still linked to left
    /// the cluster (as an air quake or by losing its own data), not to the
    /// cutoffs (10).
    PartnersRemoved,
}

impl EventStatus {
    /// Numeric code (0-10, in the order of the variants).
    pub fn code(self) -> i64 {
        self as i64
    }
}

/// Results per input event, one row each. Values are NaN (counts 0,
/// indices [`NO_ROW`]) for events that were not relocated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventResults {
    /// [`EventStatus`] code.
    pub status: Vec<i64>,
    /// For the invalid-data statuses: the first offending row of the
    /// differential time table; [`NO_ROW`] otherwise.
    pub invalid_row: Vec<i64>,
    /// Cluster number (1-based), or [`NO_ROW`].
    pub cluster: Vec<i64>,
    /// Latitude (degrees).
    pub lat: Vec<f64>,
    /// Longitude (degrees).
    pub lon: Vec<f64>,
    /// Depth (km).
    pub depth: Vec<f64>,
    /// Origin time (s since 1970).
    pub time: Vec<f64>,
    /// East offset (m) from the cluster centroid.
    pub x: Vec<f64>,
    /// North offset (m).
    pub y: Vec<f64>,
    /// Depth offset (m).
    pub z: Vec<f64>,
    /// Initial east offset (m) from the cluster centroid (hypoDD.loc);
    /// set for every event of a relocated cluster.
    pub initial_x: Vec<f64>,
    /// Initial north offset (m).
    pub initial_y: Vec<f64>,
    /// Initial depth offset (m).
    pub initial_z: Vec<f64>,
    /// East error (m; SVD only, NaN with LSQR).
    pub ex: Vec<f64>,
    /// North error (m).
    pub ey: Vec<f64>,
    /// Depth error (m).
    pub ez: Vec<f64>,
    /// Origin time error (s).
    pub et: Vec<f64>,
    /// Cross-correlation P observations used.
    pub n_cc_p: Vec<i64>,
    /// Cross-correlation S observations used.
    pub n_cc_s: Vec<i64>,
    /// Catalog P observations used.
    pub n_ct_p: Vec<i64>,
    /// Catalog S observations used.
    pub n_ct_s: Vec<i64>,
    /// RMS residual of cross-correlation data (s).
    pub rms_cc: Vec<f64>,
    /// RMS residual of catalog data (s).
    pub rms_ct: Vec<f64>,
}

impl EventResults {
    fn new(n: usize) -> Self {
        let nan = vec![f64::NAN; n];
        Self {
            status: vec![EventStatus::Unlinked.code(); n],
            invalid_row: vec![NO_ROW; n],
            cluster: vec![NO_ROW; n],
            lat: nan.clone(),
            lon: nan.clone(),
            depth: nan.clone(),
            time: nan.clone(),
            x: nan.clone(),
            y: nan.clone(),
            z: nan.clone(),
            initial_x: nan.clone(),
            initial_y: nan.clone(),
            initial_z: nan.clone(),
            ex: nan.clone(),
            ey: nan.clone(),
            ez: nan.clone(),
            et: nan.clone(),
            n_cc_p: vec![0; n],
            n_cc_s: vec![0; n],
            n_ct_p: vec![0; n],
            n_ct_s: vec![0; n],
            rms_cc: nan.clone(),
            rms_ct: nan,
        }
    }
}

/// Cluster status codes of [`Clusters::status`].
pub mod cluster_status {
    /// Relocated: at least one of its events was relocated.
    pub const RELOCATED: i64 = 0;
    /// Not selected by CID.
    pub const NOT_SELECTED: i64 = 1;
    /// Failed, with the reason in the message: a numerical failure (its
    /// events have [`EventStatus::ClusterFailed`](super::EventStatus)), or
    /// none of its events was relocated (they keep their own statuses).
    pub const FAILED: i64 = 2;
}

/// The clusters found, one row each (largest first).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clusters {
    /// Cluster number (1-based).
    pub number: Vec<i64>,
    /// Number of events.
    pub n_events: Vec<i64>,
    /// Status ([`cluster_status`]).
    pub status: Vec<i64>,
    /// Centroid latitude of the initial locations (NaN unless relocated).
    pub lat: Vec<f64>,
    /// Centroid longitude.
    pub lon: Vec<f64>,
    /// Centroid depth (km).
    pub depth: Vec<f64>,
    /// Failure message (empty unless failed).
    pub message: Vec<String>,
}

/// Station residual statistics of the last iteration (hypoDD.sta).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StationResiduals {
    /// Station row.
    pub station: Vec<i64>,
    /// Cross-correlation P observations.
    pub n_cc_p: Vec<i64>,
    /// Cross-correlation S observations.
    pub n_cc_s: Vec<i64>,
    /// Catalog P observations.
    pub n_ct_p: Vec<i64>,
    /// Catalog S observations.
    pub n_ct_s: Vec<i64>,
    /// RMS residual of cross-correlation data (s; NaN if none).
    pub rms_cc: Vec<f64>,
    /// RMS residual of catalog data (s; NaN if none).
    pub rms_ct: Vec<f64>,
    /// Cluster number.
    pub cluster: Vec<i64>,
}

/// Residuals of the data used in the last iteration (hypoDD.res).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DataResiduals {
    /// Station row.
    pub station: Vec<i64>,
    /// First event row.
    pub ev1: Vec<i64>,
    /// Second event row.
    pub ev2: Vec<i64>,
    /// Data type: 1 = cc P, 2 = cc S, 3 = ct P, 4 = ct S.
    pub kind: Vec<i64>,
    /// Row of the observation in its input table (cc or ct).
    pub input_row: Vec<i64>,
    /// Observed differential time (s; for cc data after the origin time
    /// correction).
    pub dt: Vec<f64>,
    /// A priori weight from the input.
    pub weight_apriori: Vec<f64>,
    /// Residual at the final locations (s).
    pub residual: Vec<f64>,
    /// Weight of the last iteration.
    pub weight: Vec<f64>,
    /// Inter-event distance (km).
    pub separation: Vec<f64>,
    /// Cluster number.
    pub cluster: Vec<i64>,
}

/// The iteration log (the hypoDD screen output), one row per iteration of
/// each cluster. Values without data are NaN.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IterationLog {
    /// Cluster number.
    pub cluster: Vec<i64>,
    /// Iteration count, including repeated iterations.
    pub iteration: Vec<i64>,
    /// Count of successful iterations (without air quakes removed).
    pub successful: Vec<i64>,
    /// Percentage of the cluster's events still used.
    pub events_pct: Vec<f64>,
    /// Percentage of catalog data still used.
    pub ct_pct: Vec<f64>,
    /// Percentage of cross-correlation data still used.
    pub cc_pct: Vec<f64>,
    /// Weighted RMS residual of catalog data after the iteration (s).
    pub rms_ct: Vec<f64>,
    /// Its change (percent) from the previous iteration.
    pub rms_ct_change: Vec<f64>,
    /// Weighted RMS residual of cross-correlation data (s).
    pub rms_cc: Vec<f64>,
    /// Its change (percent).
    pub rms_cc_change: Vec<f64>,
    /// Largest station RMS residual (s).
    pub rms_station: Vec<f64>,
    /// Station row of that residual, or [`NO_ROW`].
    pub rms_station_row: Vec<i64>,
    /// Mean absolute adjustment east (m).
    pub dx: Vec<f64>,
    /// Mean absolute adjustment north (m).
    pub dy: Vec<f64>,
    /// Mean absolute adjustment down (m).
    pub dz: Vec<f64>,
    /// Mean absolute origin time adjustment (s).
    pub dt: Vec<f64>,
    /// Largest component of the shift of the cluster centroid (m).
    pub os: Vec<f64>,
    /// Air quakes found.
    pub airquakes: Vec<i64>,
    /// Condition number (largest over smallest retained singular value for
    /// SVD, the LSQR estimate otherwise).
    pub cnd: Vec<f64>,
    /// Mean east error (m) of the events (NaN without error estimates).
    pub mean_ex: Vec<f64>,
    /// Mean north error (m).
    pub mean_ey: Vec<f64>,
    /// Mean depth error (m).
    pub mean_ez: Vec<f64>,
    /// Mean origin time error (s).
    pub mean_et: Vec<f64>,
}

/// Counts of the data selection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionStats {
    /// Stations within DIST of the centroid.
    pub stations_used: usize,
    /// Cross-correlation observations read.
    pub cc_read: usize,
    /// Catalog observations read.
    pub ct_read: usize,
    /// Cross-correlation observations kept.
    pub cc_kept: usize,
    /// Catalog observations kept.
    pub ct_kept: usize,
    /// Cross-correlation observations dropped for an unknown origin time
    /// correction (-999 in dt.cc).
    pub cc_unknown_otc: usize,
    /// Observations at stations with invalid coordinates (dropped).
    pub bad_station: usize,
    /// Observations dropped for MINDS/MAXDS.
    pub pair_station_distance: usize,
    /// Observations dropped for MAXGAP.
    pub gap: usize,
}

/// Selection counts beyond [`SelectionStats`], from [`relocate_counted`].
/// They are kept out of [`Relocation`], whose `Debug` text the golden
/// results pin.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionDetail {
    /// Observations dropped only because their station is farther than
    /// DIST from the centroid: of usable event pairs (two different
    /// events), a valid station, a phase that `phases` takes, a usable
    /// weight and, for cross-correlation data, a known origin time
    /// correction.
    pub station_distance: usize,
    /// Observations dropped because their events are farther apart than the
    /// distance cutoff of the first iteration set (WDCC, WDCT).
    pub distance_cutoff: usize,
}

/// Result of [`relocate`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Relocation {
    /// One row per input event.
    pub events: EventResults,
    /// One row per cluster.
    pub clusters: Clusters,
    /// Station statistics.
    pub stations: StationResiduals,
    /// Data residuals.
    pub residuals: DataResiduals,
    /// Iteration log.
    pub iterations: IterationLog,
    /// Data selection counts.
    pub selection: SelectionStats,
}

/// One differential time.
#[derive(Clone, Copy, Debug)]
struct Obs {
    ev1: usize,
    ev2: usize,
    station: usize,
    phase: Phase,
    cc: bool,
    dt: f64,
    weight: f64,
    input_row: usize,
}

impl Obs {
    /// Data kind: 1 = cc P, 2 = cc S, 3 = ct P, 4 = ct S.
    fn kind(&self) -> i64 {
        1 + 2 * i64::from(!self.cc) + self.phase.code()
    }

    /// Double-difference residual for travel times `t1`, `t2` and origin
    /// time adjustments `tau1`, `tau2`.
    fn residual(&self, t1: f64, t2: f64, tau1: f64, tau2: f64) -> f64 {
        self.dt - (t1 + tau1 - t2 - tau2)
    }
}

/// Tricube misfit weight of a residual for a cutoff. With a zero cutoff
/// (all residuals of the class equal), exact fits keep their weight.
pub fn misfit_weight(residual: f64, cutoff: f64) -> f64 {
    let x = if cutoff > 0.0 {
        residual.abs() / cutoff
    } else if residual == 0.0 {
        0.0
    } else {
        1.0
    };
    if x >= 1.0 {
        0.0
    } else {
        let t = 1.0 - x * x * x;
        t * t * t
    }
}

/// Residual cutoff (s) of a class of data: `wr` seconds when below 1,
/// else `wr` times the MAD-based standard deviation of `residuals`.
pub fn residual_cutoff(wr: f64, residuals: &[f64]) -> f64 {
    if wr < 1.0 {
        wr
    } else {
        wr * seis_core::stats::mad(residuals) / MAD_GAUSSIAN
    }
}

/// Weighted RMS of residuals `r` with weights `w`, as hypoDD reports it:
/// sqrt(n sum (w r)^2) / sum |w| (NaN without data).
fn weighted_rms(r: &[f64], w: &[f64]) -> f64 {
    let sw: f64 = w.iter().map(|v| v.abs()).sum();
    if sw <= 0.0 {
        return f64::NAN;
    }
    let s2: f64 = r.iter().zip(w).map(|(a, b)| (a * b) * (a * b)).sum();
    (r.len() as f64 * s2).sqrt() / sw
}

fn azimuthal_gap(mut az: Vec<f64>) -> f64 {
    if az.len() < 2 {
        return 360.0;
    }
    az.sort_by(f64::total_cmp);
    let mut gap = az[0] + 360.0 - az[az.len() - 1];
    for w in az.windows(2) {
        gap = gap.max(w[1] - w[0]);
    }
    gap
}

/// Mark `e` failed with `status` unless it already is.
fn fail(out: &mut EventResults, e: usize, status: EventStatus, row: usize) {
    if out.status[e] == EventStatus::Unlinked.code() {
        out.status[e] = status.code();
        out.invalid_row[e] = row as i64;
    }
}

/// Apply the distance cutoffs of the first iteration set (WDCC, WDCT) to
/// `obs` at the catalog locations, before the clusters are formed, as hypoDD
/// does while it reads the data (black-box finding, PORTING.md, *First
/// distance cutoff*): the pairs beyond the cutoff of a data type lose their
/// observations of that type for good, also when the set has no iterations.
/// Events left without any get the status [`EventStatus::RemovedByCutoff`].
/// Returns the number of observations dropped.
fn first_distance_cutoff(
    events: &EventsRef<'_>,
    sets: &[IterationSet],
    obs: &mut Vec<Obs>,
    res: &mut EventResults,
) -> usize {
    let Some((wd_cc, wd_ct)) = sets
        .first()
        .map(|s| (s.wd_cc, s.wd_ct))
        .filter(|&(cc, ct)| is_on(cc) || is_on(ct))
    else {
        return 0;
    };
    // In a frame about the pair, so that the distance is true wherever the
    // pair is in the catalog.
    let separation = |a: usize, b: usize| {
        let at = [a, b].map(|e| (events.lat[e], events.lon[e]));
        let frame = LocalFrame::centroid(at.into_iter());
        let [p, q] = at.map(|(lat, lon)| frame.to_xy(lat, lon));
        geom::norm(&[p.0 - q.0, p.1 - q.1, events.depth[a] - events.depth[b]])
    };
    let mut had = vec![false; events.len()];
    let mut has = vec![false; events.len()];
    let before = obs.len();
    // The rows of a pair follow each other, so its separation is kept.
    let mut last = (usize::MAX, usize::MAX, 0.0);
    obs.retain(|o| {
        let wd = if o.cc { wd_cc } else { wd_ct };
        let kept = !is_on(wd) || {
            if (last.0, last.1) != (o.ev1, o.ev2) {
                last = (o.ev1, o.ev2, separation(o.ev1, o.ev2));
            }
            !is_beyond(last.2, wd)
        };
        for e in [o.ev1, o.ev2] {
            had[e] = true;
            has[e] |= kept;
        }
        kept
    });
    for e in 0..events.len() {
        if had[e] && !has[e] {
            res.status[e] = EventStatus::RemovedByCutoff.code();
        }
    }
    before - obs.len()
}

/// Relocate events with double differences.
///
/// `ct` and `cc` are the catalog and cross-correlation differential times
/// (either may be absent); their event and station columns are rows of
/// `events` and `stations`. Column lengths, indices, phase codes and the
/// configuration are checked (errors). Bad values fail only their events,
/// and a numerical failure only its cluster; see [`EventStatus`].
pub fn relocate(
    events: EventsRef<'_>,
    stations: StationsRef<'_>,
    ct: Option<CatalogDtRef<'_>>,
    cc: Option<CrossDtRef<'_>>,
    config: &HypoddConfig,
) -> Result<Relocation> {
    relocate_counted(events, stations, ct, cc, config).map(|(r, _)| r)
}

/// [`relocate`], and the [`SelectionDetail`] counts of its data selection.
pub fn relocate_counted(
    events: EventsRef<'_>,
    stations: StationsRef<'_>,
    ct: Option<CatalogDtRef<'_>>,
    cc: Option<CrossDtRef<'_>>,
    config: &HypoddConfig,
) -> Result<(Relocation, SelectionDetail)> {
    events.validate()?;
    stations.validate()?;
    config.validate()?;
    if let Some(ct) = &ct {
        ct.validate(events.len(), stations.len())?;
    }
    if let Some(cc) = &cc {
        cc.validate(events.len(), stations.len())?;
    }
    let ct = ct.filter(|_| config.data.uses_catalog());
    let cc = cc.filter(|_| config.data.uses_cross());
    let n = events.len();
    let mut out = Relocation {
        events: EventResults::new(n),
        ..Default::default()
    };
    let res = &mut out.events;

    // Event validity and selection (ID).
    let ids: std::collections::HashSet<i64> = config.event_ids.iter().copied().collect();
    for i in 0..n {
        if !events.is_valid(i) {
            res.status[i] = EventStatus::InvalidEvent.code();
        } else if !ids.is_empty() && !ids.contains(&events.id[i]) {
            res.status[i] = EventStatus::NotSelected.code();
        }
    }
    let pending = |res: &EventResults, e: usize| res.status[e] == EventStatus::Unlinked.code();
    // Bad data rows fail both of their events, unless they are too light to
    // be used or one of the events takes no part. Which events do is settled
    // before the first row, so that the order of the rows doesn't matter.
    let candidate: Vec<bool> = (0..n).map(|i| pending(res, i)).collect();
    if let Some(ct) = &ct {
        for k in 0..ct.len() {
            let (a, b) = (ct.ev1[k] as usize, ct.ev2[k] as usize);
            let light = ct.weight[k] < MIN_DATA_WEIGHT;
            if !light && !ct.is_valid(k) && candidate[a] && candidate[b] {
                fail(res, a, EventStatus::InvalidCatalogDt, k);
                fail(res, b, EventStatus::InvalidCatalogDt, k);
            }
        }
    }
    if let Some(cc) = &cc {
        for k in 0..cc.len() {
            let (a, b) = (cc.ev1[k] as usize, cc.ev2[k] as usize);
            let light = cc.weight[k] < MIN_DATA_WEIGHT;
            if !light && !cc.is_valid(k) && candidate[a] && candidate[b] {
                fail(res, a, EventStatus::InvalidCrossDt, k);
                fail(res, b, EventStatus::InvalidCrossDt, k);
            }
        }
    }
    let usable: Vec<bool> = (0..n).map(|i| pending(res, i)).collect();

    // Stations within DIST of the centroid of the selected events.
    let frame = LocalFrame::centroid(
        (0..n)
            .filter(|&i| usable[i])
            .map(|i| (events.lat[i], events.lon[i])),
    );
    let sta_ok: Vec<bool> = (0..stations.len())
        .map(|k| {
            let (x, y) = frame.to_xy(stations.lat[k], stations.lon[k]);
            stations.is_valid(k) && (config.max_dist < 0.0 || x.hypot(y) <= config.max_dist)
        })
        .collect();
    out.selection.stations_used = sta_ok.iter().filter(|&&b| b).count();

    // Gather observations.
    let mut obs: Vec<Obs> = Vec::new();
    let sel = &mut out.selection;
    let mut detail = SelectionDetail::default();
    // (`known`: the row could be used but for its station: false for an
    // unknown origin time correction, which `relocate` drops after this)
    let mut keep = |e1: usize, e2: usize, s: usize, ph: Phase, w: f64, known: bool| {
        if !stations.is_valid(s) && usable[e1] && usable[e2] {
            sel.bad_station += 1;
        }
        let other = usable[e1]
            && usable[e2]
            && e1 != e2
            && config.phases.accepts(ph)
            && w >= MIN_DATA_WEIGHT;
        if other && known && stations.is_valid(s) && !sta_ok[s] {
            detail.station_distance += 1;
        }
        other && sta_ok[s]
    };
    if let Some(cc) = &cc {
        sel.cc_read = cc.len();
        for k in 0..cc.len() {
            let ph = phase_at(&cc.phase, k);
            let (e1, e2, s) = (
                cc.ev1[k] as usize,
                cc.ev2[k] as usize,
                cc.station[k] as usize,
            );
            let otc = cc.otc_at(k);
            if !keep(e1, e2, s, ph, cc.weight[k], !otc.is_nan()) {
                continue;
            }
            // hypoDD drops an unknown OTC with any data selection (probed
            // with cross-correlation data only: see PORTING.md).
            if otc.is_nan() {
                sel.cc_unknown_otc += 1;
                continue;
            }
            obs.push(Obs {
                ev1: e1,
                ev2: e2,
                station: s,
                phase: ph,
                cc: true,
                dt: cc.dt[k] - otc,
                weight: cc.weight[k],
                input_row: k,
            });
        }
    }
    if let Some(ct) = &ct {
        sel.ct_read = ct.len();
        for k in 0..ct.len() {
            let ph = phase_at(&ct.phase, k);
            let (e1, e2, s) = (
                ct.ev1[k] as usize,
                ct.ev2[k] as usize,
                ct.station[k] as usize,
            );
            if !keep(e1, e2, s, ph, ct.weight[k], true) {
                continue;
            }
            obs.push(Obs {
                ev1: e1,
                ev2: e2,
                station: s,
                phase: ph,
                cc: false,
                dt: ct.tt1[k] - ct.tt2[k],
                weight: ct.weight[k],
                input_row: k,
            });
        }
    }

    // Pair-station distance and azimuthal gap.
    let ev_xy: Vec<(f64, f64)> = (0..n)
        .map(|i| frame.to_xy(events.lat[i], events.lon[i]))
        .collect();
    let st_xy: Vec<(f64, f64)> = (0..stations.len())
        .map(|k| frame.to_xy(stations.lat[k], stations.lon[k]))
        .collect();
    let pair_station = |o: &Obs| -> (f64, f64) {
        let mx = 0.5 * (ev_xy[o.ev1].0 + ev_xy[o.ev2].0);
        let my = 0.5 * (ev_xy[o.ev1].1 + ev_xy[o.ev2].1);
        let (sx, sy) = st_xy[o.station];
        (
            (sx - mx).hypot(sy - my),
            (sx - mx).atan2(sy - my).to_degrees().rem_euclid(360.0),
        )
    };
    if config.min_ds > 0.0 || config.max_ds > 0.0 {
        let before = obs.len();
        obs.retain(|o| {
            let d = pair_station(o).0;
            !(config.min_ds > 0.0 && d < config.min_ds)
                && !(config.max_ds > 0.0 && d > config.max_ds)
        });
        out.selection.pair_station_distance = before - obs.len();
    }
    detail.distance_cutoff =
        first_distance_cutoff(&events, &config.iterations, &mut obs, &mut out.events);
    if config.max_gap > 0.0 && config.max_gap < 360.0 {
        let mut az: std::collections::HashMap<(usize, usize), Vec<f64>> =
            std::collections::HashMap::new();
        for o in &obs {
            az.entry((o.ev1.min(o.ev2), o.ev1.max(o.ev2)))
                .or_default()
                .push(pair_station(o).1);
        }
        let bad: std::collections::HashSet<(usize, usize)> = az
            .into_iter()
            .filter(|(_, a)| azimuthal_gap(a.clone()) > config.max_gap)
            .map(|(k, _)| k)
            .collect();
        let before = obs.len();
        obs.retain(|o| !bad.contains(&(o.ev1.min(o.ev2), o.ev1.max(o.ev2))));
        out.selection.gap = before - obs.len();
    }
    out.selection.cc_kept = obs.iter().filter(|o| o.cc).count();
    out.selection.ct_kept = obs.len() - out.selection.cc_kept;
    for o in &obs {
        stations.elev_at(o.station)?;
    }

    // Clustering.
    let pairs = |is_cc: bool| -> Vec<(usize, usize)> {
        obs.iter()
            .filter(|o| o.cc == is_cc)
            .map(|o| (o.ev1, o.ev2))
            .collect()
    };
    let clustering = cluster_events(
        events.id.view(),
        &pairs(true),
        &pairs(false),
        config.data,
        config.obs_cc,
        config.obs_ct,
    );
    for &e in &clustering.isolated {
        out.events.status[e] = EventStatus::Isolated.code();
    }
    if config.cluster > clustering.clusters.len() {
        return Err(Error::Config(format!(
            "CID {} requested but only {} clusters found",
            config.cluster,
            clustering.clusters.len()
        )));
    }
    let mut cluster_of = vec![usize::MAX; n];
    let ncl = clustering.clusters.len();
    let cl = &mut out.clusters;
    for (c, members) in clustering.clusters.iter().enumerate() {
        let selected = config.cluster == 0 || config.cluster == c + 1;
        for &e in members {
            cluster_of[e] = c;
            out.events.cluster[e] = c as i64 + 1;
            if !selected {
                out.events.status[e] = EventStatus::NotSelected.code();
            }
        }
        cl.number.push(c as i64 + 1);
        cl.n_events.push(members.len() as i64);
        cl.status.push(if selected {
            cluster_status::RELOCATED
        } else {
            cluster_status::NOT_SELECTED
        });
        cl.lat.push(f64::NAN);
        cl.lon.push(f64::NAN);
        cl.depth.push(f64::NAN);
        cl.message.push(String::new());
    }
    let mut cluster_obs: Vec<Vec<Obs>> = vec![Vec::new(); ncl];
    for o in obs {
        let c = cluster_of[o.ev1];
        if c != usize::MAX && c == cluster_of[o.ev2] {
            cluster_obs[c].push(o);
        }
    }
    let todo: Vec<(usize, Vec<Obs>)> = cluster_obs
        .into_iter()
        .enumerate()
        .filter(|(c, _)| out.clusters.status[*c] == cluster_status::RELOCATED)
        .collect();
    if config.solver == Solver::Svd
        && let Some((c, _)) = todo
            .iter()
            .find(|(c, _)| clustering.clusters[*c].len() > MAX_SVD_EVENTS)
    {
        let rule = format!(
            "must have at most {MAX_SVD_EVENTS} events with solver=\"svd\" (give \
             solver=\"lsqr\", which states no location errors, and choose its damping)"
        );
        let e = CheckError::new(Kind::TooLarge, format!("cluster {}", c + 1), rule);
        return Err(e.got(clustering.clusters[*c].len()).into());
    }
    let ctx = Context {
        events: &events,
        stations: &stations,
        config,
    };
    let run = |(c, cobs): (usize, Vec<Obs>)| {
        (
            c,
            relocate_cluster(&ctx, c + 1, &clustering.clusters[c], cobs),
        )
    };
    let (small, large): (Vec<_>, Vec<_>) = todo
        .into_iter()
        .partition(|(c, _)| clustering.clusters[*c].len() <= SMALL_CLUSTER);
    let mut results: Vec<(usize, Result<ClusterOutput>)> = small.into_par_iter().map(run).collect();
    results.extend(large.into_iter().map(run));
    results.sort_by_key(|r| r.0);
    for (c, r) in results {
        match r {
            Ok(o) => {
                let n = o.events.len();
                let relocated = o.events.iter().any(|e| e.status == EventStatus::Relocated);
                o.append_to(&mut out);
                if !relocated {
                    // Every event left the cluster (air quakes, cutoffs): the
                    // events keep their own statuses.
                    out.clusters.status[c] = cluster_status::FAILED;
                    out.clusters.message[c] = format!("none of its {n} events was relocated");
                    out.clusters.lat[c] = f64::NAN;
                    out.clusters.lon[c] = f64::NAN;
                    out.clusters.depth[c] = f64::NAN;
                }
            }
            Err(e) => {
                out.clusters.status[c] = cluster_status::FAILED;
                out.clusters.message[c] = e.to_string();
                for &k in &clustering.clusters[c] {
                    out.events.status[k] = EventStatus::ClusterFailed.code();
                }
            }
        }
    }
    Ok((out, detail))
}

struct Context<'a, 'e, 's> {
    events: &'a EventsRef<'e>,
    stations: &'a StationsRef<'s>,
    config: &'a HypoddConfig,
}

/// Per-event output of one cluster.
struct EventRow {
    row: usize,
    status: EventStatus,
    initial: [f64; 3],
    /// Relocated values: lat, lon, depth, time, x, y, z, ex, ey, ez, et.
    values: Option<[f64; 11]>,
    counts: [i64; 4],
    rms: [f64; 2],
}

/// Results of one cluster, merged into [`Relocation`] in cluster order.
struct ClusterOutput {
    number: usize,
    centroid: (f64, f64, f64),
    events: Vec<EventRow>,
    stations: StationResiduals,
    residuals: DataResiduals,
    iterations: IterationLog,
}

impl ClusterOutput {
    fn append_to(self, out: &mut Relocation) {
        let c = self.number - 1;
        out.clusters.lat[c] = self.centroid.0;
        out.clusters.lon[c] = self.centroid.1;
        out.clusters.depth[c] = self.centroid.2;
        let ev = &mut out.events;
        for r in self.events {
            let i = r.row;
            ev.status[i] = r.status.code();
            ev.initial_x[i] = r.initial[0];
            ev.initial_y[i] = r.initial[1];
            ev.initial_z[i] = r.initial[2];
            if let Some(v) = r.values {
                for (col, val) in [
                    &mut ev.lat,
                    &mut ev.lon,
                    &mut ev.depth,
                    &mut ev.time,
                    &mut ev.x,
                    &mut ev.y,
                    &mut ev.z,
                    &mut ev.ex,
                    &mut ev.ey,
                    &mut ev.ez,
                    &mut ev.et,
                ]
                .into_iter()
                .zip(v)
                {
                    col[i] = val;
                }
                ev.n_cc_p[i] = r.counts[0];
                ev.n_cc_s[i] = r.counts[1];
                ev.n_ct_p[i] = r.counts[2];
                ev.n_ct_s[i] = r.counts[3];
                ev.rms_cc[i] = r.rms[0];
                ev.rms_ct[i] = r.rms[1];
            }
        }
        macro_rules! extend {
            ($dst:expr, $src:expr, $($f:ident),*) => { $( $dst.$f.extend($src.$f); )* };
        }
        extend!(
            out.stations,
            self.stations,
            station,
            n_cc_p,
            n_cc_s,
            n_ct_p,
            n_ct_s,
            rms_cc,
            rms_ct,
            cluster
        );
        extend!(
            out.residuals,
            self.residuals,
            station,
            ev1,
            ev2,
            kind,
            input_row,
            dt,
            weight_apriori,
            residual,
            weight,
            separation,
            cluster
        );
        extend!(
            out.iterations,
            self.iterations,
            cluster,
            iteration,
            successful,
            events_pct,
            ct_pct,
            cc_pct,
            rms_ct,
            rms_ct_change,
            rms_cc,
            rms_cc_change,
            rms_station,
            rms_station_row,
            dx,
            dy,
            dz,
            dt,
            os,
            airquakes,
            cnd,
            mean_ex,
            mean_ey,
            mean_ez,
            mean_et
        );
    }
}

/// Per-iteration weights and residuals of the observations of a cluster.
struct Weighting {
    residual: Vec<f64>,
    weight: Vec<f64>,
}

/// State of a cluster during the iterations.
struct ClusterState {
    pos: Vec<[f64; 3]>,
    tau: Vec<f64>,
    active: Vec<bool>,
    /// Events that the last attempt at the current iteration removed as air
    /// quakes: their data still count in the next residual cutoff.
    just_removed: Vec<bool>,
    /// Why an inactive event left the cluster.
    removed: Vec<Option<EventStatus>>,
    /// Observations not yet removed by a residual or distance cutoff;
    /// removal is permanent, as in the original.
    alive: Vec<bool>,
    err: Vec<[f64; 4]>,
}

impl ClusterState {
    fn deactivate(&mut self, k: usize, why: EventStatus) {
        self.active[k] = false;
        self.removed[k] = Some(why);
    }

    /// Whether observation `o` (index `l`) can still be used.
    fn usable(&self, l: usize, o: &Obs) -> bool {
        self.alive[l] && self.active[o.ev1] && self.active[o.ev2]
    }

    /// Whether observation `o` (index `l`) was in use before the current
    /// attempt at an iteration: usable, or of an air quake just removed.
    fn in_use_before(&self, l: usize, o: &Obs) -> bool {
        let was = |e: usize| self.active[e] || self.just_removed[e];
        self.alive[l] && was(o.ev1) && was(o.ev2)
    }
}

/// Mean over the events `act` of `f`.
fn mean_of(act: &[usize], f: impl Fn(usize) -> f64) -> f64 {
    act.iter().map(|&k| f(k)).sum::<f64>() / act.len() as f64
}

fn relocate_cluster(
    ctx: &Context<'_, '_, '_>,
    number: usize,
    members: &[usize],
    obs: Vec<Obs>,
) -> Result<ClusterOutput> {
    let ev = ctx.events;
    let cfg = ctx.config;
    let n = members.len();
    debug_assert!(cfg.solver == Solver::Lsqr || n <= MAX_SVD_EVENTS);
    let frame = LocalFrame::centroid(members.iter().map(|&i| (ev.lat[i], ev.lon[i])));
    let z0 = members.iter().map(|&i| ev.depth[i]).sum::<f64>() / n as f64;
    let mut local = std::collections::HashMap::with_capacity(n);
    for (k, &e) in members.iter().enumerate() {
        local.insert(e, k);
    }
    // Stations of the cluster.
    let mut st_rows: Vec<usize> = obs.iter().map(|o| o.station).collect();
    st_rows.sort_unstable();
    st_rows.dedup();
    let st_local: std::collections::HashMap<usize, usize> =
        st_rows.iter().enumerate().map(|(k, &s)| (s, k)).collect();
    let st_pos: Vec<[f64; 3]> = st_rows
        .iter()
        .map(|&s| {
            let (x, y) = frame.to_xy(ctx.stations.lat[s], ctx.stations.lon[s]);
            Ok([x, y, -ctx.stations.elev_at(s)?.max(0.0) / 1000.0])
        })
        .collect::<Result<_>>()?;
    let obs: Vec<Obs> = obs
        .into_iter()
        .map(|o| Obs {
            ev1: local[&o.ev1],
            ev2: local[&o.ev2],
            station: st_local[&o.station],
            ..o
        })
        .collect();
    // Unique (event, station, phase) rays.
    let mut keys: Vec<(usize, usize, Phase)> = obs
        .iter()
        .flat_map(|o| [(o.ev1, o.station, o.phase), (o.ev2, o.station, o.phase)])
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let key_index = |k: (usize, usize, Phase)| keys.binary_search(&k).unwrap_or(0);
    let ray_of: Vec<(usize, usize)> = obs
        .iter()
        .map(|o| {
            (
                key_index((o.ev1, o.station, o.phase)),
                key_index((o.ev2, o.station, o.phase)),
            )
        })
        .collect();

    let initial_pos: Vec<[f64; 3]> = members
        .iter()
        .map(|&e| {
            let (x, y) = frame.to_xy(ev.lat[e], ev.lon[e]);
            [x, y, ev.depth[e]]
        })
        .collect();
    let mut state = ClusterState {
        pos: match cfg.start {
            StartLocations::Catalog => initial_pos.clone(),
            StartLocations::Centroid => vec![[0.0, 0.0, z0]; n],
        },
        tau: vec![0.0; n],
        active: vec![true; n],
        just_removed: vec![false; n],
        removed: vec![None; n],
        alive: vec![true; obs.len()],
        err: vec![[f64::NAN; 4]; n],
    };
    let start_pos = state.pos.clone();
    let total_cc = obs.iter().filter(|o| o.cc).count();
    let total_ct = obs.len() - total_cc;
    let mut log = IterationLog::default();
    let (mut iteration, mut successful) = (0usize, 0usize);
    let (mut prev_rms_ct, mut prev_rms_cc) = (None::<f64>, None::<f64>);
    let mut last_weights: Option<Weighting> = None;

    'sets: for set in &cfg.iterations {
        for _ in 0..set.niter {
            let mut repeated = false;
            loop {
                iteration += 1;
                for k in 0..n {
                    if state.active[k] && state.pos[k][2] < MIN_SOURCE_DEPTH {
                        state.pos[k][2] = MIN_SOURCE_DEPTH;
                    }
                }
                let rays = {
                    let mut needed = vec![false; keys.len()];
                    for (l, o) in obs.iter().enumerate() {
                        if state.in_use_before(l, o) {
                            needed[ray_of[l].0] = true;
                            needed[ray_of[l].1] = true;
                        }
                    }
                    compute_rays(&cfg.model, &keys, &state, &st_pos, Some(&needed))
                };
                // Before the cutoffs: the events with usable data, and those
                // whose data link them only to events that left the cluster.
                let mut had = vec![false; n];
                let mut orphaned = vec![false; n];
                for (l, o) in obs.iter().enumerate() {
                    if !state.alive[l] {
                        continue;
                    }
                    let (a, b) = (state.active[o.ev1], state.active[o.ev2]);
                    if a && b {
                        had[o.ev1] = true;
                        had[o.ev2] = true;
                    } else {
                        orphaned[o.ev1] |= a;
                        orphaned[o.ev2] |= b;
                    }
                }
                let light = repeated || set.has_cutoff();
                let mut w = weigh(
                    &obs,
                    &ray_of,
                    &rays,
                    &mut state,
                    set,
                    successful == 0,
                    light,
                );
                // Events that lost all their data leave the cluster: with the
                // events they were linked to, when they had no usable data
                // left before the cutoffs, else to the cutoffs.
                let mut linked = vec![false; n];
                for (l, o) in obs.iter().enumerate() {
                    if state.usable(l, o) {
                        linked[o.ev1] = true;
                        linked[o.ev2] = true;
                    }
                }
                for k in 0..n {
                    if state.active[k] && !linked[k] {
                        state.deactivate(
                            k,
                            if !had[k] && orphaned[k] {
                                EventStatus::PartnersRemoved
                            } else {
                                EventStatus::RemovedByCutoff
                            },
                        );
                    }
                }
                let n_active = state.active.iter().filter(|&&a| a).count();
                if n_active < 2 {
                    break 'sets;
                }
                let before_pos = state.pos.clone();
                let before_tau = state.tau.clone();
                let cnd = solve_iteration(&obs, &ray_of, &rays, &w, &mut state, set, cfg)?;
                if let Some(k) = (0..n).find(|&k| state.active[k] && !frame.maps(state.pos[k])) {
                    return Err(Error::Numerical(format!(
                        "event {} moved to ({:.0}, {:.0}) m, beyond the range of the local \
                         projection",
                        ev.id[members[k]],
                        in_m(state.pos[k][0]),
                        in_m(state.pos[k][1])
                    )));
                }
                // Air quakes.
                let aq: Vec<usize> = (0..n)
                    .filter(|&k| state.active[k] && state.pos[k][2] < 0.0)
                    .collect();
                let used = |is_cc: bool| {
                    obs.iter()
                        .enumerate()
                        .filter(|(l, o)| o.cc == is_cc && state.usable(*l, o))
                        .count()
                };
                let (ct_pct, cc_pct) = (pct(used(false), total_ct), pct(used(true), total_cc));
                log.cluster.push(number as i64);
                log.iteration.push(iteration as i64);
                log.events_pct.push(100.0 * n_active as f64 / n as f64);
                log.ct_pct.push(ct_pct);
                log.cc_pct.push(cc_pct);
                log.airquakes.push(aq.len() as i64);
                log.cnd.push(cnd);
                if cfg.remove_airquakes && !aq.is_empty() {
                    // Undo, drop the air quakes and repeat the iteration.
                    state.pos = before_pos;
                    state.tau = before_tau;
                    for &k in &aq {
                        state.deactivate(k, EventStatus::AirQuake);
                        state.just_removed[k] = true;
                    }
                    log.successful.push(successful as i64);
                    for col in [
                        &mut log.rms_ct,
                        &mut log.rms_ct_change,
                        &mut log.rms_cc,
                        &mut log.rms_cc_change,
                        &mut log.rms_station,
                        &mut log.dx,
                        &mut log.dy,
                        &mut log.dz,
                        &mut log.dt,
                        &mut log.os,
                        &mut log.mean_ex,
                        &mut log.mean_ey,
                        &mut log.mean_ez,
                        &mut log.mean_et,
                    ] {
                        col.push(f64::NAN);
                    }
                    log.rms_station_row.push(NO_ROW);
                    repeated = true;
                    continue;
                }
                for &k in &aq {
                    state.pos[k][2] = before_pos[k][2];
                }
                successful += 1;
                log.successful.push(successful as i64);
                // Residuals after the update, predicted from the linearized
                // system.
                let mut post = w.residual.clone();
                for (l, o) in obs.iter().enumerate() {
                    if w.weight[l] != 0.0 {
                        let (r1, r2) = ray_of[l];
                        let d1 = sub(&state.pos[o.ev1], &before_pos[o.ev1]);
                        let d2 = sub(&state.pos[o.ev2], &before_pos[o.ev2]);
                        let pred = geom::dot(&rays[r1].slowness(), &d1)
                            + (state.tau[o.ev1] - before_tau[o.ev1])
                            - geom::dot(&rays[r2].slowness(), &d2)
                            - (state.tau[o.ev2] - before_tau[o.ev2]);
                        post[l] -= pred;
                    }
                }
                let live: Vec<usize> = (0..obs.len())
                    .filter(|&l| state.usable(l, &obs[l]))
                    .collect();
                let (rct, rcc) = class_rms(&obs, &post, &w.weight, &live);
                let (rct0, rcc0) = class_rms(&obs, &w.residual, &w.weight, &live);
                log.rms_ct.push(rct);
                log.rms_cc.push(rcc);
                log.rms_ct_change
                    .push(change(prev_rms_ct.unwrap_or(rct0), rct));
                log.rms_cc_change
                    .push(change(prev_rms_cc.unwrap_or(rcc0), rcc));
                prev_rms_ct = Some(rct);
                prev_rms_cc = Some(rcc);
                let (rs, row) = station_rms_max(&obs, &post, &live, st_rows.len());
                log.rms_station.push(rs);
                log.rms_station_row
                    .push(row.map_or(NO_ROW, |s| st_rows[s] as i64));
                let act: Vec<usize> = (0..n).filter(|&k| state.active[k]).collect();
                for (c, col) in [&mut log.dx, &mut log.dy, &mut log.dz]
                    .into_iter()
                    .enumerate()
                {
                    col.push(
                        mean_of(&act, |k| (state.pos[k][c] - before_pos[k][c]).abs()) * 1000.0,
                    );
                }
                log.dt
                    .push(mean_of(&act, |k| (state.tau[k] - before_tau[k]).abs()));
                log.os.push(
                    (0..3)
                        .map(|c| {
                            (mean_of(&act, |k| state.pos[k][c] - start_pos[k][c]) * 1000.0).abs()
                        })
                        .fold(0.0, f64::max),
                );
                for (c, col) in [
                    &mut log.mean_ex,
                    &mut log.mean_ey,
                    &mut log.mean_ez,
                    &mut log.mean_et,
                ]
                .into_iter()
                .enumerate()
                {
                    let unit = if c < 3 { 1000.0 } else { 1.0 };
                    col.push(mean_of(&act, |k| state.err[k][c]) * unit);
                }
                w.residual = post;
                last_weights = Some(w);
                break;
            }
        }
    }

    // Final residuals at the final locations, with the weights of the last
    // successful iteration.
    let rays = compute_rays(&cfg.model, &keys, &state, &st_pos, None);
    let weights = last_weights
        .map(|w| w.weight)
        .unwrap_or_else(|| vec![0.0; obs.len()]);
    let mut out = ClusterOutput {
        number,
        centroid: (frame.lat0, frame.lon0, z0),
        events: Vec::with_capacity(n),
        stations: StationResiduals::default(),
        residuals: DataResiduals::default(),
        iterations: log,
    };
    let mut counts = vec![[0i64; 4]; n];
    let mut sq = vec![[0.0f64; 2]; n];
    let mut st_counts = vec![[0i64; 4]; st_rows.len()];
    let mut st_sq = vec![[0.0f64; 2]; st_rows.len()];
    for (l, o) in obs.iter().enumerate() {
        if !state.usable(l, o) {
            continue;
        }
        let (r1, r2) = ray_of[l];
        let res = o.residual(
            rays[r1].time,
            rays[r2].time,
            state.tau[o.ev1],
            state.tau[o.ev2],
        );
        let kind = o.kind();
        let class = usize::from(!o.cc);
        for e in [o.ev1, o.ev2] {
            counts[e][kind as usize - 1] += 1;
            sq[e][class] += res * res;
        }
        st_counts[o.station][kind as usize - 1] += 1;
        st_sq[o.station][class] += res * res;
        let r = &mut out.residuals;
        r.station.push(st_rows[o.station] as i64);
        r.ev1.push(members[o.ev1] as i64);
        r.ev2.push(members[o.ev2] as i64);
        r.kind.push(kind);
        r.input_row.push(o.input_row as i64);
        r.dt.push(o.dt);
        r.weight_apriori.push(o.weight);
        r.residual.push(res);
        r.weight.push(weights[l]);
        r.separation
            .push(geom::norm(&sub(&state.pos[o.ev1], &state.pos[o.ev2])));
        r.cluster.push(number as i64);
    }
    let rms = |s: f64, c: i64| {
        if c > 0 {
            (s / c as f64).sqrt()
        } else {
            f64::NAN
        }
    };
    for (k, &e) in members.iter().enumerate() {
        let p = state.pos[k];
        let values = state.active[k].then(|| {
            let (lat, lon) = frame.to_latlon(p[0], p[1]);
            let err = state.err[k];
            [
                lat,
                lon,
                p[2],
                ev.time[e] + state.tau[k],
                p[0] * 1000.0,
                p[1] * 1000.0,
                (p[2] - z0) * 1000.0,
                err[0] * 1000.0,
                err[1] * 1000.0,
                err[2] * 1000.0,
                err[3],
            ]
        });
        out.events.push(EventRow {
            row: e,
            status: state.removed[k].unwrap_or(EventStatus::Relocated),
            initial: [
                initial_pos[k][0] * 1000.0,
                initial_pos[k][1] * 1000.0,
                (initial_pos[k][2] - z0) * 1000.0,
            ],
            values,
            counts: counts[k],
            rms: [
                rms(sq[k][0], counts[k][0] + counts[k][1]),
                rms(sq[k][1], counts[k][2] + counts[k][3]),
            ],
        });
    }
    for (s, &row) in st_rows.iter().enumerate() {
        let c = st_counts[s];
        if c.iter().sum::<i64>() == 0 {
            continue;
        }
        let r = &mut out.stations;
        r.station.push(row as i64);
        r.n_cc_p.push(c[0]);
        r.n_cc_s.push(c[1]);
        r.n_ct_p.push(c[2]);
        r.n_ct_s.push(c[3]);
        r.rms_cc.push(rms(st_sq[s][0], c[0] + c[1]));
        r.rms_ct.push(rms(st_sq[s][1], c[2] + c[3]));
        r.cluster.push(number as i64);
    }
    Ok(out)
}

fn pct(a: usize, b: usize) -> f64 {
    if b == 0 {
        f64::NAN
    } else {
        100.0 * a as f64 / b as f64
    }
}

fn change(old: f64, new: f64) -> f64 {
    if old > 0.0 {
        100.0 * (new - old) / old
    } else {
        f64::NAN
    }
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Rays of the keys; with `needed`, only of the keys it marks (the others
/// are NaN), and without takeoff angles and azimuths.
fn compute_rays(
    model: &LayeredModel,
    keys: &[(usize, usize, Phase)],
    state: &ClusterState,
    st_pos: &[[f64; 3]],
    needed: Option<&[bool]>,
) -> Vec<Ray> {
    const NONE: Ray = Ray {
        time: f64::NAN,
        dtdx: f64::NAN,
        dtdy: f64::NAN,
        dtdz: f64::NAN,
        takeoff: f64::NAN,
        azimuth: f64::NAN,
        refracted: false,
    };
    keys.par_iter()
        .enumerate()
        .with_min_len(256)
        .map_init(
            crate::velocity::RayScratch::default,
            |scratch, (i, &(e, s, ph))| {
                if needed.is_some_and(|n| !n[i]) {
                    return NONE;
                }
                let p = state.pos[e];
                model.ray_with(
                    ph,
                    [p[0], p[1], model.source_depth(p[2])],
                    st_pos[s],
                    scratch,
                    needed.is_none(),
                )
            },
        )
        .collect()
}

/// Weighted RMS (s) of the catalog and cross-correlation residuals of the
/// rows `live`, those of weight 0 included (PORTING.md, *Weight of 0*).
fn class_rms(obs: &[Obs], r: &[f64], w: &[f64], live: &[usize]) -> (f64, f64) {
    let mut out = [0.0; 2];
    for (c, is_cc) in [(0, false), (1, true)] {
        let (rr, ww): (Vec<f64>, Vec<f64>) = live
            .iter()
            .filter(|&&l| obs[l].cc == is_cc)
            .map(|&l| (r[l], w[l]))
            .unzip();
        out[c] = weighted_rms(&rr, &ww);
    }
    (out[0], out[1])
}

/// Largest per-station, per-class unweighted RMS residual (s) of the rows
/// `live` and its station (NaN and none without data).
fn station_rms_max(obs: &[Obs], r: &[f64], live: &[usize], n_st: usize) -> (f64, Option<usize>) {
    let mut acc = vec![[(0.0f64, 0usize); 2]; n_st];
    for &l in live {
        let a = &mut acc[obs[l].station][usize::from(obs[l].cc)];
        a.0 += r[l] * r[l];
        a.1 += 1;
    }
    let mut best = (f64::NAN, None);
    for (s, a) in acc.iter().enumerate() {
        for &(sum, c) in a {
            if c > 0 {
                let v = (sum / c as f64).sqrt();
                if best.1.is_none() || v > best.0 {
                    best = (v, Some(s));
                }
            }
        }
    }
    best
}

/// Distance weight of a pair at `ratio` = separation / WDCC or WDCT once
/// an iteration has succeeded (black-box finding, PORTING.md):
/// (1 - ratio^5)^5 for cross-correlation data, the tricube
/// (1 - ratio^3)^3 for catalog data; 0 from `ratio` 1 on.
fn distance_weight(ratio: f64, cc: bool) -> f64 {
    let e = if cc { 5 } else { 3 };
    (1.0 - ratio.powi(e)).max(0.0).powi(e)
}

/// Residuals, separations and weights of all observations for one
/// iteration; applies the distance and residual cutoffs (permanently).
/// The MAD of a residual cutoff is taken over the data that were in use
/// before, those of air quakes just removed included, and those that the
/// distance cutoff removes in this call unless `first` (black-box finding,
/// PORTING.md, *Cutoff c*).
/// The distance cutoff WDCC or WDCT removes the pairs beyond it. Until an
/// iteration of the cluster has succeeded (`first`; an iteration repeated
/// without its air quakes is still the first) it leaves the weights of the
/// others alone, then it tapers them ([`distance_weight`]). With
/// `remove_light` (in a set with any cutoff, and in an iteration repeated
/// without its air quakes), the data of either type whose weight then falls
/// below [`MIN_DATA_WEIGHT`] (negative weights included) are removed for
/// good.
fn weigh(
    obs: &[Obs],
    ray_of: &[(usize, usize)],
    rays: &[Ray],
    state: &mut ClusterState,
    set: &IterationSet,
    first: bool,
    remove_light: bool,
) -> Weighting {
    let m = obs.len();
    let mut residual = vec![0.0; m];
    let mut weight = vec![0.0; m];
    // The rows that the residual cutoffs are taken over.
    let mut counts = vec![false; m];
    for (l, o) in obs.iter().enumerate() {
        if !state.in_use_before(l, o) {
            continue;
        }
        let (r1, r2) = ray_of[l];
        residual[l] = o.residual(
            rays[r1].time,
            rays[r2].time,
            state.tau[o.ev1],
            state.tau[o.ev2],
        );
        let prior = o.weight * set.type_weight(o.kind());
        counts[l] = prior > 0.0;
        if !state.usable(l, o) {
            continue;
        }
        let wd = if o.cc { set.wd_cc } else { set.wd_ct };
        let mut taper = 1.0;
        if is_on(wd) {
            let separation = geom::norm(&sub(&state.pos[o.ev1], &state.pos[o.ev2]));
            if is_beyond(separation, wd) {
                state.alive[l] = false;
                counts[l] &= !first;
                continue;
            }
            if !first {
                taper = distance_weight(separation / wd, o.cc);
            }
        }
        weight[l] = prior * taper;
    }
    state.just_removed.fill(false);
    for is_cc in [true, false] {
        let wr = if is_cc { set.wr_cc } else { set.wr_ct };
        if !is_on(wr) {
            continue;
        }
        let class: Vec<usize> = (0..m)
            .filter(|&l| obs[l].cc == is_cc && counts[l])
            .collect();
        reweight(&residual, &mut weight, &class, wr);
    }
    if remove_light {
        for (l, o) in obs.iter().enumerate() {
            if state.usable(l, o) && weight[l] < MIN_DATA_WEIGHT {
                weight[l] = 0.0;
                state.alive[l] = false;
            }
        }
    }
    Weighting { residual, weight }
}

/// Misfit reweighting of one class of data with the cutoff parameter `wr`
/// (WRCC or WRCT): the cutoff comes from the residuals of the rows `class`,
/// and each weight is multiplied by the tricube of its uncentred residual
/// (as the residual enters eq. 15 of Waldhauser & Ellsworth, 2000).
fn reweight(residual: &[f64], weight: &mut [f64], class: &[usize], wr: f64) {
    let res: Vec<f64> = class.iter().map(|&l| residual[l]).collect();
    let cutoff = residual_cutoff(wr, &res);
    for &l in class {
        weight[l] *= misfit_weight(residual[l], cutoff);
    }
}

/// Build the scaled system, solve it and update the state; returns the
/// condition number.
fn solve_iteration(
    obs: &[Obs],
    ray_of: &[(usize, usize)],
    rays: &[Ray],
    w: &Weighting,
    state: &mut ClusterState,
    set: &IterationSet,
    cfg: &HypoddConfig,
) -> Result<f64> {
    let n = state.pos.len();
    let mut col_of = vec![usize::MAX; n];
    let mut act = Vec::new();
    for k in 0..n {
        if state.active[k] {
            col_of[k] = 4 * act.len();
            act.push(k);
        }
    }
    let ncols = 4 * act.len();
    // Data of weight 0 stay in as rows of zeros: the original counts them
    // in M, in the damping and in the degrees of freedom (black-box
    // finding, PORTING.md, *Weight of 0*).
    let used: Vec<usize> = (0..obs.len())
        .filter(|&l| state.usable(l, &obs[l]))
        .collect();
    let mut d: Vec<f64> = used.iter().map(|&l| w.weight[l] * w.residual[l]).collect();
    let m_data = used.len();
    let inv = |norms: &[f64]| -> Vec<f64> {
        norms
            .iter()
            .map(|&s| if s > 0.0 { 1.0 / s } else { 1.0 })
            .collect()
    };

    let (x, err_scaled, cnd, norms, scale) = match cfg.solver {
        Solver::Svd => {
            let rows: Vec<[(usize, f64); 8]> = used
                .par_iter()
                .with_min_len(256)
                .map(|&l| {
                    let o = &obs[l];
                    let wt = w.weight[l];
                    let (r1, r2) = ray_of[l];
                    let (a, b) = (&rays[r1], &rays[r2]);
                    let (c1, c2) = (col_of[o.ev1], col_of[o.ev2]);
                    [
                        (c1, wt * a.dtdx),
                        (c1 + 1, wt * a.dtdy),
                        (c1 + 2, wt * a.dtdz),
                        (c1 + 3, wt),
                        (c2, -wt * b.dtdx),
                        (c2 + 1, -wt * b.dtdy),
                        (c2 + 2, -wt * b.dtdz),
                        (c2 + 3, -wt),
                    ]
                })
                .collect();
            let mut g = SparseMatrix::new(ncols);
            for row in &rows {
                g.push_row(row)?;
            }
            let norms = g.column_norms();
            // Mean-shift constraint (equation 8): the sum over the events
            // of each adjustment, in km and s, is zero with weight 1, as
            // the original's (black-box finding, PORTING.md, *Mean-shift
            // constraint*).
            for c in 0..4 {
                let row: Vec<(usize, f64)> = act.iter().map(|&k| (col_of[k] + c, 1.0)).collect();
                g.push_row(&row)?;
                d.push(0.0);
            }
            let scale = inv(&g.column_norms());
            g.scale_columns(&scale);
            let s = svd_solve(&g, &d, SVD_RCOND)?;
            // Variance of the weighted data residuals (eq. 13).
            let pred = g.matvec(&s.x);
            let r: Vec<f64> = (0..m_data).map(|i| d[i] - pred[i]).collect();
            let mean = r.iter().sum::<f64>() / m_data.max(1) as f64;
            let ss: f64 = r.iter().map(|v| (v - mean) * (v - mean)).sum();
            let dof = if m_data > ncols {
                (m_data - ncols) as f64
            } else {
                1.0
            };
            let var = ss / dof;
            let err: Vec<f64> = s
                .cov_diag
                .iter()
                .map(|c| ERROR_SCALE * (c * var).sqrt())
                .collect();
            (s.x, err, s.condition, norms, scale)
        }
        Solver::Lsqr => {
            let rows = used
                .iter()
                .map(|&l| {
                    let o = &obs[l];
                    let (r1, r2) = ray_of[l];
                    (
                        w.weight[l],
                        [index32(r1), index32(r2)],
                        [index32(col_of[o.ev1]), index32(col_of[o.ev2])],
                    )
                })
                .collect::<Vec<_>>();
            let slow: Vec<[f64; 3]> = rays.iter().map(|r| [r.dtdx, r.dtdy, r.dtdz]).collect();
            let mut sys = DdSystem::new(ncols, &rows, slow);
            drop(rows);
            let norms = sys.column_norms();
            let scale = inv(&norms);
            sys.set_scale(scale.clone());
            let l = lsqr_op(
                &sys,
                &d,
                &LsqrOptions {
                    // The oracle's damping acts on columns scaled to unit
                    // RMS rather than unit norm (black-box calibration):
                    // with unit-norm columns that is DAMP / sqrt(M).
                    damp: set.damp / (m_data.max(1) as f64).sqrt(),
                    ..Default::default()
                },
            )?;
            // No errors: LSQR's own standard errors are far too small
            // (PORTING.md, *LSQR errors*).
            (l.x, vec![f64::NAN; ncols], l.acond, norms, scale)
        }
    };
    for (j, &k) in act.iter().enumerate() {
        let c = 4 * j;
        for a in 0..4 {
            let delta = x[c + a] * scale[c + a];
            if a < 3 {
                state.pos[k][a] += delta;
            } else {
                state.tau[k] += delta;
            }
            // Events without data in this iteration have no error estimate.
            state.err[k][a] = if norms[c + a] > 0.0 {
                err_scaled[c + a] * scale[c + a]
            } else {
                f64::NAN
            };
        }
    }
    if state.pos.iter().any(|p| p.iter().any(|v| !v.is_finite()))
        || state.tau.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("non-finite location update".into()));
    }
    Ok(cnd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{CatalogDt, CrossDt, Events, Stations};
    use crate::synthetic::{Synthetic, SyntheticConfig, generate};
    use approx::assert_abs_diff_eq;

    #[test]
    fn weighting_functions() {
        assert_abs_diff_eq!(misfit_weight(0.0, 1.0), 1.0);
        assert_abs_diff_eq!(misfit_weight(-0.5, 1.0), (1.0f64 - 0.125).powi(3));
        assert_abs_diff_eq!(misfit_weight(1.0, 1.0), 0.0);
        assert_abs_diff_eq!(misfit_weight(2.0, 1.0), 0.0);
        // A zero cutoff keeps exact fits only.
        assert_abs_diff_eq!(misfit_weight(0.0, 0.0), 1.0);
        assert_abs_diff_eq!(misfit_weight(1e-9, 0.0), 0.0);
        assert_abs_diff_eq!(residual_cutoff(0.2, &[5.0, 6.0]), 0.2);
        assert_abs_diff_eq!(residual_cutoff(6.0, &[1.0, 2.0, 3.0]), 6.0 / MAD_GAUSSIAN);
        assert_abs_diff_eq!(weighted_rms(&[1.0, -1.0], &[1.0, 1.0]), 1.0);
        assert_abs_diff_eq!(weighted_rms(&[1.0, -1.0], &[-1.0, -1.0]), 1.0);
        assert!(weighted_rms(&[1.0], &[0.0]).is_nan());
        assert_abs_diff_eq!(azimuthal_gap(vec![10.0, 100.0, 200.0]), 170.0);
        assert_abs_diff_eq!(azimuthal_gap(vec![10.0]), 360.0);
        assert!(change(0.0, 1.0).is_nan());
        assert_abs_diff_eq!(change(2.0, 1.0), -50.0);
        assert!(pct(1, 0).is_nan());
        let s = IterationSet {
            wt_ccs: -9.0,
            wt_ctp: -2.0,
            ..Default::default()
        };
        assert_eq!(s.type_weight(1), 1.0);
        assert_eq!(s.type_weight(2), -999.0);
        assert_eq!(s.type_weight(3), -2.0);
        assert_eq!(s.type_weight(4), 0.5);
    }

    /// The misfit weight takes the residual itself, not its distance from
    /// the class median (eq. 15 of the paper; PORTING.md): a class whose
    /// residuals are all near 0.3 s with a spread of 0.01 s gets weight 0.
    #[test]
    fn reweighting_uses_uncentred_residuals() {
        let residual = [0.30, 0.31, 0.29, 0.30, 0.32, 0.5];
        let mut weight = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        // Row 5 is not in the class: untouched.
        reweight(&residual, &mut weight, &[0, 1, 2, 3, 4], 3.0);
        assert_eq!(weight, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        // Residuals around 0 with the same spread are kept.
        let residual = [0.0, 0.01, -0.01, 0.0, 0.02];
        let mut weight = [1.0; 5];
        reweight(&residual, &mut weight, &[0, 1, 2, 3, 4], 3.0);
        assert!(weight.iter().all(|&w| w > 0.7));
    }

    /// The cutoff is a multiple of the MAD of the rows it is given, and
    /// leaves the others alone.
    #[test]
    fn reweighting_cutoff() {
        let residual = [0.0, 0.01, -0.01, 0.02, -0.02, 5.0];
        let mut weight = [1.0; 6];
        reweight(&residual, &mut weight, &[0, 1, 2, 3, 4], 3.0);
        // MAD 0.01 s over the five rows (0.015 s with the outlier).
        let cutoff = 3.0 * 0.01 / MAD_GAUSSIAN;
        assert_abs_diff_eq!(weight[3], misfit_weight(0.02, cutoff), epsilon = 1e-12);
        assert_abs_diff_eq!(
            weight[3],
            (1.0f64 - (0.02 / cutoff).powi(3)).powi(3),
            epsilon = 1e-12
        );
        assert_eq!(weight[5], 1.0);
        // A cutoff below 1 is in seconds, whatever the residuals.
        let mut weight = [1.0; 6];
        reweight(&residual, &mut weight, &[0, 1, 2, 3, 4, 5], 0.04);
        assert_abs_diff_eq!(weight[3], misfit_weight(0.02, 0.04), epsilon = 1e-12);
    }

    /// The MAD of a residual cutoff is taken over the data in use before the
    /// iteration (black-box finding, PORTING.md, *Cutoff c*): those that the
    /// distance cutoff removes in it, except in the first iteration, and
    /// those of air quakes just removed count; those without a weight, or
    /// removed before, do not.
    #[test]
    fn residual_cutoff_counts_the_data_dropped_in_the_iteration() {
        // Events 0 and 1 are 0.1 km apart, 2 is 3 km away, 3 near 0. The S
        // data have a type weight of 0.
        let row = |ev1, ev2, dt, phase| Obs {
            ev1,
            ev2,
            station: 0,
            phase,
            cc: true,
            dt,
            weight: 1.0,
            input_row: 0,
        };
        let obs = [
            row(0, 1, 0.01, Phase::P),
            row(0, 1, -0.01, Phase::P),
            row(0, 1, 0.02, Phase::P),
            row(0, 2, 0.3, Phase::P),  // beyond the distance cutoff
            row(1, 2, -0.4, Phase::P), // beyond it
            row(0, 3, 0.2, Phase::P),  // of the event removed as an air quake
            row(0, 1, 7.0, Phase::S),  // without a weight
            row(0, 1, 9.0, Phase::P),  // removed before
        ];
        let ray = Ray {
            time: 1.0,
            dtdx: 0.0,
            dtdy: 0.0,
            dtdz: 0.1,
            takeoff: 90.0,
            azimuth: 0.0,
            refracted: false,
        };
        let set = IterationSet {
            wt_ccs: 0.0,
            wr_cc: 6.0,
            wd_cc: 0.5,
            ..Default::default()
        };
        let state = |just_removed| ClusterState {
            pos: vec![
                [0.0, 0.0, 5.0],
                [0.1, 0.0, 5.0],
                [3.0, 0.0, 5.0],
                [0.0, 0.1, 5.0],
            ],
            tau: vec![0.0; 4],
            active: vec![true, true, true, false],
            just_removed: vec![false, false, false, just_removed],
            removed: vec![None; 4],
            alive: vec![true, true, true, true, true, true, true, false],
            err: vec![[f64::NAN; 4]; 4],
        };
        let ray_of = vec![(0, 0); obs.len()];
        for (first, just_removed, counted) in [
            (false, true, vec![0.01, -0.01, 0.02, 0.3, -0.4, 0.2]),
            (false, false, vec![0.01, -0.01, 0.02, 0.3, -0.4]),
            // The first iteration drops the pairs beyond WDCC beforehand.
            (true, true, vec![0.01, -0.01, 0.02, 0.2]),
        ] {
            let mut state = state(just_removed);
            let w = weigh(&obs, &ray_of, &[ray], &mut state, &set, first, true);
            let taper = if first {
                1.0
            } else {
                distance_weight(0.2, true)
            };
            let cutoff = residual_cutoff(6.0, &counted);
            let kept = [0.01, -0.01, 0.02].map(|r| taper * misfit_weight(r, cutoff));
            for (got, want) in w.weight.iter().zip(kept) {
                assert_abs_diff_eq!(*got, want, epsilon = 1e-12);
            }
            assert_eq!(w.weight[3..], [0.0; 5]);
            // The air quake's data count once.
            assert_eq!(state.just_removed, [false; 4]);
            assert_eq!(state.alive[..5], [true, true, true, false, false]);
        }
    }

    #[test]
    fn codes() {
        for c in 1..=3 {
            assert_eq!(PhaseSelection::from_code(c).unwrap().code(), c);
        }
        for c in 1..=2 {
            assert_eq!(StartLocations::from_code(c).unwrap().code(), c);
            assert_eq!(Solver::from_code(c).unwrap().code(), c);
        }
        assert!(PhaseSelection::from_code(0).is_none());
        assert!(StartLocations::from_code(3).is_none() && Solver::from_code(0).is_none());
        assert!(PhaseSelection::P.accepts(Phase::P) && !PhaseSelection::P.accepts(Phase::S));
        assert!(PhaseSelection::S.accepts(Phase::S) && !PhaseSelection::S.accepts(Phase::P));
        assert!(PhaseSelection::Both.accepts(Phase::S));
        assert_eq!(EventStatus::ClusterFailed.code(), 9);
        assert_eq!(EventStatus::Relocated.code(), 0);
    }

    fn set(niter: usize, damp: f64) -> IterationSet {
        IterationSet {
            niter,
            damp,
            ..Default::default()
        }
    }

    fn config(solver: Solver, data: DataTypes, sets: Vec<IterationSet>) -> HypoddConfig {
        HypoddConfig {
            data,
            max_dist: 500.0,
            solver,
            iterations: sets,
            ..HypoddConfig::new(SyntheticConfig::default().model)
        }
    }

    fn scenario(n: usize) -> Synthetic {
        generate(&SyntheticConfig {
            n_events: n,
            n_stations: 12,
            ..Default::default()
        })
        .unwrap()
    }

    fn cross_of(ct: &CatalogDt) -> CrossDt {
        let mut cc = CrossDt::default();
        for k in 0..ct.len() {
            cc.push(
                (
                    ct.ev1[k] as usize,
                    ct.ev2[k] as usize,
                    ct.station[k] as usize,
                ),
                ct.tt1[k] - ct.tt2[k],
                1.0,
                Phase::from_code(ct.phase[k]).unwrap(),
                0.0,
            );
        }
        cc
    }

    fn run(
        s: &Synthetic,
        ct: Option<&CatalogDt>,
        cc: Option<&CrossDt>,
        cfg: &HypoddConfig,
    ) -> Relocation {
        relocate(
            s.catalog.view(),
            s.stations.view(),
            ct.map(|c| c.view()),
            cc.map(|c| c.view()),
            cfg,
        )
        .unwrap()
    }

    fn relocated(r: &Relocation) -> Vec<usize> {
        r.events.columns().relocated_rows()
    }

    /// Largest 3-D distance (km) between relocated and true hypocentres.
    fn max_error(r: &Relocation, truth: &Events) -> f64 {
        let frame = LocalFrame::new(truth.lat[0], truth.lon[0]);
        let mut worst: f64 = 0.0;
        for e in relocated(r) {
            let (x0, y0) = frame.to_xy(truth.lat[e], truth.lon[e]);
            let (x1, y1) = frame.to_xy(r.events.lat[e], r.events.lon[e]);
            let d = ((x1 - x0).powi(2)
                + (y1 - y0).powi(2)
                + (r.events.depth[e] - truth.depth[e]).powi(2))
            .sqrt();
            worst = worst.max(d);
        }
        worst
    }

    #[test]
    fn svd_recovers_exact_locations() {
        let s = scenario(10);
        let ct = s.catalog_dt();
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(6, 0.0)]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(relocated(&r).len(), 10);
        assert!(
            max_error(&r, &s.truth) < 1e-5,
            "{}",
            max_error(&r, &s.truth)
        );
        for k in 0..10 {
            assert!((r.events.time[k] - s.truth.time[k]).abs() < 1e-6);
        }
        assert!(r.residuals.residual.iter().all(|v| v.abs() < 1e-6));
        let last = r.iterations.cnd.len() - 1;
        assert!(r.iterations.rms_ct[last] < 1e-6 && r.iterations.cnd[last] > 1.0);
        assert_eq!(r.iterations.airquakes[last], 0);
        // No cross-correlation data: their columns have no value.
        assert!(r.iterations.rms_cc[last].is_nan() && r.iterations.cc_pct[last].is_nan());
        assert!(r.events.rms_cc.iter().all(|v| v.is_nan()));
        assert!(r.events.ex.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(r.events.et.iter().all(|v| v.is_finite()));
        assert_eq!(r.clusters.number, vec![1]);
        assert_eq!(r.clusters.status, vec![cluster_status::RELOCATED]);
        assert!(r.events.initial_x.iter().all(|v| v.is_finite()));
        assert_eq!(r.events.cluster, vec![1; 10]);
        assert_eq!(r.stations.station.len(), 12);
        assert_eq!(r.selection.ct_kept, ct.len());
    }

    #[test]
    fn origin_times_follow_the_data() {
        // Shift the catalog origin time of event 3 by 0.25 s: the relocated
        // time must return to the truth, so the adjustment's sign matters.
        let mut s = scenario(8);
        let ct = s.catalog_dt();
        s.catalog.time[3] += 0.25;
        let mut ct2 = ct.clone();
        for k in 0..ct2.len() {
            // Picks are travel times from the catalog origin: keep the
            // absolute arrival times fixed.
            if ct2.ev1[k] == 3 {
                ct2.tt1[k] -= 0.25;
            }
            if ct2.ev2[k] == 3 {
                ct2.tt2[k] -= 0.25;
            }
        }
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(5, 0.0)]);
        let r = run(&s, Some(&ct2), None, &cfg);
        // The mean-shift constraint holds the mean origin time adjustment
        // at zero, so only relative times are recovered.
        for k in 1..8 {
            let rel = (r.events.time[k] - r.events.time[0]) - (s.truth.time[k] - s.truth.time[0]);
            assert!(rel.abs() < 1e-5, "{k}: {rel}");
        }
    }

    #[test]
    fn lsqr_matches_svd() {
        let s = scenario(10);
        let ct = s.catalog_dt();
        let cc = cross_of(&ct);
        let svd = config(Solver::Svd, DataTypes::Both, vec![set(6, 0.0)]);
        let lsq = config(Solver::Lsqr, DataTypes::Both, vec![set(10, 0.01)]);
        let a = run(&s, Some(&ct), Some(&cc), &svd);
        let b = run(&s, Some(&ct), Some(&cc), &lsq);
        assert!(max_error(&a, &s.truth) < 1e-5);
        assert!(
            max_error(&b, &s.truth) < 1e-4,
            "{}",
            max_error(&b, &s.truth)
        );
        assert_eq!(
            b.residuals.kind.iter().filter(|&&k| k <= 2).count(),
            cc.len()
        );
        assert!(b.events.n_cc_p.iter().all(|&n| n > 0));
        assert!(b.iterations.cnd.iter().all(|&c| c > 0.0));
        // LSQR gives no errors.
        assert!(b.events.ex.iter().all(|v| v.is_nan()));
        assert!(b.iterations.mean_ex.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn centroid_start_and_cutoffs() {
        let s = scenario(8);
        let mut ct = s.catalog_dt();
        // One gross outlier that the dynamic cutoff must remove.
        ct.tt1[5] += 1.5;
        let mut it = set(4, 0.0);
        it.wr_ct = 5.0;
        it.wd_ct = 100.0;
        let mut cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(2, 0.0), it]);
        cfg.start = StartLocations::Centroid;
        let r = run(&s, Some(&ct), None, &cfg);
        assert!(!r.residuals.input_row.contains(&5));
        assert!(
            max_error(&r, &s.truth) < 1e-3,
            "{}",
            max_error(&r, &s.truth)
        );
        // Static cutoff in seconds.
        let mut it = set(3, 0.0);
        it.wr_ct = 0.5;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(3, 0.0), it]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert!(!r.residuals.input_row.contains(&5));
    }

    #[test]
    fn tricube_taper_downweights_moderate_residuals() {
        // Noise-free data plus moderate offsets on a few observations: the
        // tapered weights fall strictly between 0 and 1 for them, so a hard
        // cutoff would be caught.
        let s = scenario(8);
        let mut ct = s.catalog_dt();
        for k in (0..ct.len()).step_by(37) {
            ct.tt1[k] += 0.02;
        }
        let mut it = set(1, 0.0);
        it.wr_ct = 0.1;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![it]);
        let r = run(&s, Some(&ct), None, &cfg);
        let partial = r
            .residuals
            .weight
            .iter()
            .zip(&r.residuals.weight_apriori)
            .filter(|(w, a)| {
                let t = type_w(&cfg.iterations[0]);
                let f = **w / (**a * t);
                f > 0.05 && f < 0.95
            })
            .count();
        assert!(partial > 0);
    }

    fn type_w(s: &IterationSet) -> f64 {
        s.wt_ctp
    }

    #[test]
    fn distance_cutoff_removes_unlinked_events() {
        let s = scenario(8);
        let ct = s.catalog_dt();
        let mut it = set(2, 0.0);
        it.wd_ct = 1e-4;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![it]);
        let r = run(&s, Some(&ct), None, &cfg);
        // Every pair is farther apart than the cutoff: all events are lost.
        assert_eq!(
            r.events.status,
            vec![EventStatus::RemovedByCutoff.code(); 8]
        );
        assert!(r.events.lat.iter().all(|v| v.is_nan()));
        assert!(r.iterations.cluster.is_empty());
    }

    /// Catalog data of every pair plus cross-correlation data linking
    /// event 0 only to event `n - 1`.
    fn permanence_setup() -> (Synthetic, CatalogDt, CrossDt) {
        let s = scenario(8);
        let all = s.catalog_dt();
        let mut ct = CatalogDt::default();
        let mut cc = CrossDt::default();
        for k in 0..all.len() {
            let (a, b) = (all.ev1[k], all.ev2[k]);
            if a == 7 || b == 7 {
                if a == 0 {
                    cc.push(
                        (0, 7, all.station[k] as usize),
                        all.tt1[k] - all.tt2[k],
                        1.0,
                        Phase::from_code(all.phase[k]).unwrap(),
                        0.0,
                    );
                }
                continue;
            }
            ct.push(crate::data::CatalogObs {
                ev1: a as usize,
                ev2: b as usize,
                station: all.station[k] as usize,
                tt1: all.tt1[k],
                tt2: all.tt2[k],
                weight: all.weight[k],
                phase: Phase::from_code(all.phase[k]).unwrap(),
                picks: (all.pick1[k], all.pick2[k]),
            });
        }
        (s, ct, cc)
    }

    #[test]
    fn zero_type_weights_suspend_data_for_one_set() {
        let (s, ct, cc) = permanence_setup();
        // Set 1 turns the cross-correlation data off; set 2 back on. Event
        // 7 (cc data only) must stay and be relocated by set 2.
        let mut off = set(2, 0.0);
        off.wt_ccp = 0.0;
        off.wt_ccs = 0.0;
        let mut cfg = config(Solver::Svd, DataTypes::Both, vec![off, set(3, 0.0)]);
        cfg.obs_ct = 0;
        let r = run(&s, Some(&ct), Some(&cc), &cfg);
        assert_eq!(r.events.status[7], EventStatus::Relocated.code());
        assert!(
            max_error(&r, &s.truth) < 1e-4,
            "{}",
            max_error(&r, &s.truth)
        );
        assert!(r.events.n_cc_p[7] > 0);
        // In set 1 the cc data are not used but still counted as present.
        assert_eq!(r.iterations.cc_pct[0], 100.0);
        assert!(r.iterations.rms_cc[0].is_nan());
        // With a residual cutoff on, zero-weight data are removed for good,
        // and event 7 with them.
        off.wr_cc = 6.0;
        cfg.iterations = vec![off, set(3, 0.0)];
        let r = run(&s, Some(&ct), Some(&cc), &cfg);
        assert_eq!(r.events.status[7], EventStatus::RemovedByCutoff.code());
        assert_eq!(r.iterations.cc_pct[0], 0.0);
        // So they are with any other cutoff on, of either data type: a
        // catalog residual cutoff, or a distance cutoff that removes no pair
        // (black-box finding, PORTING.md).
        let others: [fn(&mut IterationSet); 3] =
            [|s| s.wr_ct = 6.0, |s| s.wd_ct = 1e6, |s| s.wd_cc = 1e6];
        for edit in others {
            let mut other = off;
            other.wr_cc = -9.0;
            edit(&mut other);
            cfg.iterations = vec![other, set(3, 0.0)];
            let r = run(&s, Some(&ct), Some(&cc), &cfg);
            assert_eq!(r.events.status[7], EventStatus::RemovedByCutoff.code());
            assert_eq!(r.iterations.cc_pct[0], 0.0);
        }
        // Negative weights use the data with the magnitude of the weight.
        let mut neg = set(3, 0.0);
        neg.wt_ccp = -1.0;
        neg.wt_ccs = -0.5;
        cfg.iterations = vec![neg];
        let a = run(&s, Some(&ct), Some(&cc), &cfg);
        cfg.iterations = vec![set(3, 0.0)];
        let b = run(&s, Some(&ct), Some(&cc), &cfg);
        assert_eq!(a.events.status[7], EventStatus::Relocated.code());
        for k in 0..8 {
            assert_abs_diff_eq!(a.events.depth[k], b.events.depth[k], epsilon = 1e-9);
            assert_abs_diff_eq!(a.events.ez[k], b.events.ez[k], epsilon = 1e-9);
        }
        // In a set with any cutoff, negative weights are removed for good as
        // 0 is, not kept by their magnitude (black-box finding, PORTING.md),
        // and event 7 with them.
        for edit in others {
            let mut other = neg;
            edit(&mut other);
            cfg.iterations = vec![other, set(3, 0.0)];
            let r = run(&s, Some(&ct), Some(&cc), &cfg);
            assert_eq!(r.events.status[7], EventStatus::RemovedByCutoff.code());
            assert_eq!(r.iterations.cc_pct[0], 0.0);
        }
    }

    #[test]
    fn distance_cutoff_removal_is_permanent() {
        // Set 2 cuts cc data beyond 1 m (all of it); set 3 has no cutoff.
        // Event 7's data must not come back. (A cutoff in set 1 acts before
        // the clusters: `first_distance_cutoff_comes_before_the_clusters`.)
        let (s, ct, cc) = permanence_setup();
        let mut cut = set(1, 0.0);
        cut.wd_cc = 1e-3;
        let sets = vec![set(1, 0.0), cut, set(3, 0.0)];
        let mut cfg = config(Solver::Svd, DataTypes::Both, sets);
        cfg.obs_ct = 0;
        let r = run(&s, Some(&ct), Some(&cc), &cfg);
        assert_eq!(r.events.status[7], EventStatus::RemovedByCutoff.code());
        assert!(r.residuals.kind.iter().all(|&k| k > 2));
        assert_eq!(*r.iterations.cc_pct.last().unwrap(), 0.0);
    }

    #[test]
    fn first_distance_cutoff_comes_before_the_clusters() {
        // Events 0 to 3 moved 5 km north, so that no pair across the gap is
        // within 3 km and every other one is.
        let mut s = scenario(8);
        let (lat, lon) = (s.catalog.lat[0], s.catalog.lon[0]);
        for e in 0..8 {
            s.catalog.lat[e] = lat + if e < 4 { 0.045 } else { 0.0 } + 1e-3 * e as f64;
            s.catalog.lon[e] = lon;
            s.catalog.depth[e] = 8.0;
        }
        let ct = s.catalog_dt();
        let cc = cross_of(&ct);
        let across = |a: i64, b: i64| (a < 4) != (b < 4);
        let n = (0..ct.len())
            .filter(|&k| across(ct.ev1[k], ct.ev2[k]))
            .count();
        let go = |cc_too: bool, cfg: &HypoddConfig| {
            relocate_counted(
                s.catalog.view(),
                s.stations.view(),
                Some(ct.view()),
                cc_too.then(|| cc.view()),
                cfg,
            )
            .unwrap()
        };
        let cut = |wd_cc: f64, wd_ct: f64| IterationSet {
            wd_cc,
            wd_ct,
            ..set(1, 1.0)
        };
        let clusters = |r: &Relocation| r.clusters.n_events.clone();
        let with = |sets| config(Solver::Lsqr, DataTypes::Catalog, sets);

        // Without a cutoff, and with it in the second set only, one cluster.
        for sets in [vec![set(1, 1.0)], vec![set(1, 1.0), cut(-9.0, 3.0)]] {
            let (r, detail) = go(false, &with(sets));
            assert_eq!((clusters(&r), detail.distance_cutoff), (vec![8], 0));
        }
        // In the first set two, also when that set has no iterations, and with
        // no cutoff after it the dropped pairs stay away.
        for niter in [1, 0] {
            let first = IterationSet {
                niter,
                ..cut(-9.0, 3.0)
            };
            let (r, detail) = go(false, &with(vec![first, set(1, 1.0)]));
            assert_eq!((clusters(&r), detail.distance_cutoff), (vec![4, 4], n));
            let used = &r.residuals;
            assert!((0..used.ev1.len()).all(|k| !across(used.ev1[k], used.ev2[k])));
        }
        // Each cutoff acts on its own data: WDCC leaves catalog pairs alone.
        let mut both = with(vec![cut(3.0, -9.0)]);
        both.data = DataTypes::Both;
        let (r, detail) = go(true, &both);
        assert_eq!((clusters(&r), detail.distance_cutoff), (vec![8], n));
        both.iterations = vec![cut(3.0, 3.0)];
        let (r, detail) = go(true, &both);
        assert_eq!((clusters(&r), detail.distance_cutoff), (vec![4, 4], 2 * n));
        // A pair at the cutoff stays: events 0 and 7, the nearest across the
        // gap; just below it goes too.
        let ends = [0, 7].map(|e| (s.catalog.lat[e], s.catalog.lon[e]));
        let frame = LocalFrame::centroid(ends.into_iter());
        let [p, q] = ends.map(|(lat, lon)| frame.to_xy(lat, lon));
        let apart = geom::norm(&[p.0 - q.0, p.1 - q.1, 0.0]);
        let pair = (0..ct.len())
            .filter(|&k| (ct.ev1[k], ct.ev2[k]) == (0, 7))
            .count();
        assert!(pair > 0);
        for (wd, dropped) in [(apart, n - pair), (apart * (1.0 - 1e-9), n)] {
            let (_, detail) = go(false, &with(vec![cut(-9.0, wd)]));
            assert_eq!(detail.distance_cutoff, dropped);
        }
        // Permanence and the class, where the clusters do not decide: the
        // pairs across keep the other class, so that all stay one cluster,
        // and the second set has no cutoff.
        for (wd_cc, wd_ct, left) in [(3.0, -9.0, [3, 4]), (-9.0, 3.0, [1, 2])] {
            let first = IterationSet {
                niter: 0,
                ..cut(wd_cc, wd_ct)
            };
            both.iterations = vec![first, set(1, 1.0)];
            let (r, _) = go(true, &both);
            assert_eq!(clusters(&r), vec![8]);
            let d = &r.residuals;
            let mut rows: Vec<i64> = (0..d.kind.len())
                .filter(|&k| across(d.ev1[k], d.ev2[k]))
                .inspect(|&k| assert!(left.contains(&d.kind[k])))
                .map(|k| d.input_row[k])
                .collect();
            rows.sort_unstable();
            let want = (0..ct.len()).filter(|&k| across(ct.ev1[k], ct.ev2[k]));
            assert_eq!(rows, want.map(|k| k as i64).collect::<Vec<_>>());
        }
        // Rounding decides nothing: 300 m between depths stay within 0.3 km
        // in any datum.
        let mut deep = s.clone();
        for shift in [0.0, 1.5, -0.7] {
            for e in 0..8 {
                (deep.catalog.lat[e], deep.catalog.lon[e]) = (lat, lon);
                deep.catalog.depth[e] = shift + if e < 4 { 2.6 } else { 2.9 };
            }
            let cfg = with(vec![cut(-9.0, 0.3)]);
            let (_, detail) = relocate_counted(
                deep.catalog.view(),
                s.stations.view(),
                Some(ct.view()),
                None,
                &cfg,
            )
            .unwrap();
            assert_eq!(detail.distance_cutoff, 0, "{shift}");
        }
        // Events that lose all their data say so, and are in no cluster.
        let (r, detail) = go(false, &with(vec![cut(-9.0, 1e-3)]));
        assert_eq!(detail.distance_cutoff, ct.len());
        assert!(clusters(&r).is_empty());
        assert_eq!(
            r.events.status,
            vec![EventStatus::RemovedByCutoff.code(); 8]
        );
    }

    #[test]
    fn residual_removal_threshold_is_permanent() {
        // Catalog weights of 1e-6 survive without a residual cutoff and
        // are removed (below 1e-5) as soon as one is on, for good.
        let s = scenario(8);
        let ct = s.catalog_dt();
        let mut tiny = set(1, 0.0);
        tiny.wt_ctp = 1e-6;
        tiny.wt_cts = 1e-6;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![tiny, set(2, 0.0)]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(r.iterations.ct_pct, vec![100.0; 3]);
        assert_eq!(relocated(&r).len(), 8);
        let mut cut = tiny;
        cut.wr_ct = 6.0;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![cut, set(2, 0.0)]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(
            r.events.status,
            vec![EventStatus::RemovedByCutoff.code(); 8]
        );
        // A weight just above the threshold survives the same cutoff.
        let mut ok = cut;
        ok.wt_ctp = 2e-5;
        ok.wt_cts = 2e-5;
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![ok, set(2, 0.0)]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(relocated(&r).len(), 8);
    }

    #[test]
    fn zero_spread_residuals_keep_exact_fits() {
        // Two colocated events with identical travel times: every residual
        // is 0 and so is the MAD; the events must survive the cutoff.
        let mut s = scenario(2);
        s.catalog.lat[1] = s.catalog.lat[0];
        s.catalog.lon[1] = s.catalog.lon[0];
        s.catalog.depth[1] = s.catalog.depth[0];
        let mut ct = s.catalog_dt();
        ct.tt2 = ct.tt1.clone();
        let mut it = set(2, 0.0);
        it.wr_ct = 5.0;
        let mut cfg = config(Solver::Lsqr, DataTypes::Catalog, vec![it]);
        cfg.iterations[0].damp = 1.0;
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(relocated(&r).len(), 2);
        assert!(r.residuals.weight.iter().all(|&w| w > 0.0));
    }

    #[test]
    fn shallow_and_boundary_sources() {
        // A catalog depth above 0.01 km is moved down to 0.01 km (the
        // black-box value).
        let mut s = scenario(6);
        let ct = s.catalog_dt();
        s.catalog.depth[2] = -0.3;
        let mut it = set(1, 1e6);
        it.damp = 1e9;
        let cfg = HypoddConfig {
            remove_airquakes: false,
            ..config(Solver::Lsqr, DataTypes::Catalog, vec![it])
        };
        let r = run(&s, Some(&ct), None, &cfg);
        assert_abs_diff_eq!(r.events.depth[2], 0.01, epsilon = 1e-6);
    }

    /// Eight events at 0.1 km whose event 0 is truly 0.4 km above the
    /// surface: it relocates as an air quake.
    fn shallow_airquake() -> Synthetic {
        let shallow = SyntheticConfig {
            n_events: 8,
            n_stations: 12,
            depth: 0.1,
            cluster_radius: 0.05,
            location_error: 0.0,
            ..Default::default()
        };
        let mut s = generate(&shallow).unwrap();
        // True depth of event 0 is above the surface: recompute its picks.
        let model = shallow.model.clone();
        let frame = LocalFrame::new(shallow.lat0, shallow.lon0);
        let (x, y) = frame.to_xy(s.truth.lat[0], s.truth.lon[0]);
        for st in 0..s.stations.len() {
            let (sx, sy) = frame.to_xy(s.stations.lat[st], s.stations.lon[st]);
            for ph in 0..2 {
                let phase = Phase::from_code(ph).unwrap();
                let t = model
                    .ray(phase, [x, y, -0.4], [sx, sy, -s.stations.elev[st] / 1000.0])
                    .time;
                s.picks.time[st * 2 + ph as usize] = t;
            }
        }
        s
    }

    #[test]
    fn airquakes_are_removed_or_reset() {
        let s = shallow_airquake();
        let ct = s.catalog_dt();
        let mut cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(3, 0.0)]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(r.events.status[0], EventStatus::AirQuake.code());
        assert!(r.iterations.airquakes.iter().any(|&a| a > 0));
        assert!(r.events.lat[0].is_nan());
        cfg.remove_airquakes = false;
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(r.events.status[0], EventStatus::Relocated.code());
        assert!(r.events.depth.iter().all(|&d| d >= 0.0));
    }

    #[test]
    fn distance_weights() {
        assert_eq!(distance_weight(0.0, true), 1.0);
        assert_eq!(distance_weight(0.0, false), 1.0);
        assert_eq!(distance_weight(0.5, true), (1.0 - 0.5f64.powi(5)).powi(5));
        assert_eq!(distance_weight(0.5, false), 0.875f64.powi(3));
        assert_eq!(distance_weight(1.0, true), 0.0);
        assert_eq!(distance_weight(1.0, false), 0.0);
        assert_eq!(distance_weight(1.5, true), 0.0);
        assert_eq!(distance_weight(1.5, false), 0.0);
    }

    /// Final weights of catalog data over WGHT x WTCTP, and the taper their
    /// final separations would give at a distance cutoff `wd`.
    fn weight_ratios(r: &Relocation, wd: f64, set: &IterationSet) -> Vec<(f64, f64)> {
        let d = &r.residuals;
        (0..d.weight.len())
            .map(|i| {
                let t = set.type_weight(d.kind[i]);
                let ratio = d.weight[i] / (d.weight_apriori[i] * t);
                (ratio, distance_weight(d.separation[i] / wd, false))
            })
            .collect()
    }

    /// WDCT removes the pairs beyond it, and once an iteration has
    /// succeeded tapers the others by the tricube of their separation at
    /// the locations the iteration starts from (issue #37; PORTING.md).
    #[test]
    fn distance_cutoff_tapers_after_a_successful_iteration() {
        let s = scenario(8);
        let ct = s.catalog_dt();
        let catalog = |it: IterationSet| {
            run(
                &s,
                Some(&ct),
                None,
                &config(Solver::Svd, DataTypes::Catalog, vec![it]),
            )
        };
        let probe = catalog(set(1, 0.0));
        let mut it = set(1, 0.0);
        it.wd_ct = 1.2
            * probe
                .residuals
                .separation
                .iter()
                .copied()
                .fold(0.0, f64::max);
        let first = catalog(it);
        // The cutoff removes some pairs at the catalog locations, not most.
        let (n0, n1) = (probe.residuals.weight.len(), first.residuals.weight.len());
        assert!(n1 < n0 && 2 * n1 > n0, "{n1} of {n0}");
        assert!(
            weight_ratios(&first, it.wd_ct, &it)
                .iter()
                .all(|(ratio, _)| (ratio - 1.0).abs() < 1e-12)
        );
        // Iteration 2 starts where iteration 1 ended.
        let start: std::collections::HashMap<i64, f64> = first
            .residuals
            .input_row
            .iter()
            .copied()
            .zip(first.residuals.separation.iter().copied())
            .collect();
        it.niter = 2;
        let second = catalog(it);
        let d = &second.residuals;
        assert!(!d.weight.is_empty());
        let mut light = 0;
        for i in 0..d.weight.len() {
            let ratio = d.weight[i] / (d.weight_apriori[i] * it.type_weight(d.kind[i]));
            let taper = distance_weight(start[&d.input_row[i]] / it.wd_ct, false);
            assert_abs_diff_eq!(ratio, taper, epsilon = 1e-12);
            light += usize::from(ratio < 0.5);
        }
        assert!(light > 0);
    }

    /// An iteration repeated without its air quakes is still the first: no
    /// taper (black-box finding, PORTING.md).
    #[test]
    fn repeated_first_iteration_is_not_tapered() {
        let s = shallow_airquake();
        let ct = s.catalog_dt();
        let mut it = set(1, 0.0);
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![it]);
        let probe = run(&s, Some(&ct), None, &cfg);
        it.wd_ct = 1.5
            * probe
                .residuals
                .separation
                .iter()
                .cloned()
                .fold(0.0, f64::max);
        let cfg = config(Solver::Svd, DataTypes::Catalog, vec![it]);
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(r.residuals.weight.len(), probe.residuals.weight.len());
        assert!(r.iterations.airquakes[0] > 0);
        assert_eq!(r.iterations.iteration, vec![1, 2]);
        assert_eq!(r.iterations.successful, vec![0, 1]);
        let ratios = weight_ratios(&r, it.wd_ct, &it);
        assert!(!ratios.is_empty());
        assert!(ratios.iter().all(|(ratio, _)| (ratio - 1.0).abs() < 1e-12));
        assert!(ratios.iter().any(|(_, taper)| *taper < 0.999));
    }

    /// An iteration repeated without its air quakes removes the light data
    /// for good, also in a set without a cutoff (black-box finding,
    /// PORTING.md, *Light data*).
    #[test]
    fn repeated_iteration_removes_light_data() {
        let quake = shallow_airquake();
        let quiet = scenario(8);
        for (s, weight, kept) in [
            (&quake, 0.0, false),
            (&quake, 1e-6, false),
            (&quake, -1.0, false),
            (&quake, 1e-4, true),
            (&quiet, 0.0, true),
        ] {
            let mut light = set(1, 0.0);
            (light.wt_ccp, light.wt_ccs) = (weight, weight);
            let cfg = config(Solver::Svd, DataTypes::Both, vec![light, set(1, 0.0)]);
            let ct = s.catalog_dt();
            let cc = cross_of(&ct);
            let r = run(s, Some(&ct), Some(&cc), &cfg);
            assert_eq!(r.iterations.airquakes[0] > 0, std::ptr::eq(s, &quake));
            let cc_rows = r.residuals.kind.iter().filter(|&&k| k <= 2).count();
            assert_eq!(cc_rows > 0, kept, "weight {weight}");
        }
    }

    /// Two events at 0.5 km whose only data are five P pairs: the second
    /// relocates above the surface (issue #35).
    fn stranded_pair() -> (Events, Stations, CatalogDt, HypoddConfig) {
        let mut ev = Events::default();
        for (id, time) in [(1, 1e9), (2, 1e9 + 100.0)] {
            ev.push(id, time, [39.0, -111.0, 0.5, 1.0, 0.0, 0.0, 0.0]);
        }
        let mut st = Stations::default();
        for (code, lat, lon) in [
            ("A", 39.01, -111.0),
            ("B", 39.1, -111.0),
            ("C", 38.9, -111.0),
            ("D", 39.0, -111.1),
            ("E", 39.0, -110.9),
        ] {
            st.push(code, lat, lon, 0.0);
        }
        let mut ct = CatalogDt::default();
        for (station, (tt1, tt2)) in [(0.6, 0.2), (2.0, 2.0), (2.0, 2.0), (1.5, 1.5), (1.5, 1.5)]
            .into_iter()
            .enumerate()
        {
            ct.push(crate::data::CatalogObs {
                ev1: 0,
                ev2: 1,
                station,
                tt1,
                tt2,
                weight: 1.0,
                phase: Phase::P,
                picks: (NO_ROW, NO_ROW),
            });
        }
        let mut cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(1, 70.0)]);
        cfg.obs_ct = 4;
        cfg.model = LayeredModel::new(&[0.0], &[6.0], &[6.0 / 3.5]).unwrap();
        (ev, st, ct, cfg)
    }

    /// A cluster none of whose events was relocated has failed, and an
    /// event that lost its data with its partner says so, not that the
    /// cutoffs (all off here) removed it (issue #35).
    #[test]
    fn a_cluster_without_relocated_events_fails() {
        let (ev, st, ct, cfg) = stranded_pair();
        let r = relocate(ev.view(), st.view(), Some(ct.view()), None, &cfg).unwrap();
        assert_eq!(
            r.events.status,
            vec![
                EventStatus::PartnersRemoved.code(),
                EventStatus::AirQuake.code()
            ]
        );
        assert_eq!(r.clusters.status, vec![cluster_status::FAILED]);
        assert_eq!(
            r.clusters.message,
            vec!["none of its 2 events was relocated"]
        );
        assert_eq!(r.clusters.n_events, vec![2]);
        assert!(r.clusters.lat[0].is_nan() && r.clusters.depth[0].is_nan());
        assert!(r.events.depth.iter().all(|d| d.is_nan()));
        // With a residual cutoff that removes all their data before they
        // move, the cutoffs are the reason.
        let mut misfit = ct.clone();
        misfit.tt2.iter_mut().for_each(|t| *t += 0.3);
        let mut cut = cfg.clone();
        cut.iterations[0].wr_ct = 1e-6;
        let r = relocate(ev.view(), st.view(), Some(misfit.view()), None, &cut).unwrap();
        assert_eq!(
            r.events.status,
            vec![EventStatus::RemovedByCutoff.code(); 2]
        );
        assert_eq!(r.clusters.status, vec![cluster_status::FAILED]);
        // Kept above the surface, both relocate and the cluster with them.
        let mut kept = cfg.clone();
        kept.remove_airquakes = false;
        let r = relocate(ev.view(), st.view(), Some(ct.view()), None, &kept).unwrap();
        assert_eq!(r.events.status, vec![EventStatus::Relocated.code(); 2]);
        assert_eq!(r.clusters.status, vec![cluster_status::RELOCATED]);
        assert_eq!(r.clusters.message, vec![String::new()]);
        assert!(r.clusters.lat[0].is_finite());
    }

    #[test]
    fn selection_filters() {
        let s = scenario(8);
        let ct = s.catalog_dt();
        let cc = cross_of(&ct);
        let base = config(Solver::Svd, DataTypes::Both, vec![set(1, 0.0)]);
        let go = |cfg: &HypoddConfig| run(&s, Some(&ct), Some(&cc), cfg);
        // Event ids.
        let mut cfg = base.clone();
        cfg.event_ids = vec![1, 2, 3, 4];
        let r = go(&cfg);
        assert_eq!(relocated(&r), vec![0, 1, 2, 3]);
        assert_eq!(r.events.status[5], EventStatus::NotSelected.code());
        cfg.event_ids = vec![999];
        let r = go(&cfg);
        assert!(relocated(&r).is_empty() && r.clusters.number.is_empty());
        assert_eq!(r.events.status, vec![EventStatus::NotSelected.code(); 8]);
        // Station distance: no data left.
        let mut cfg = base.clone();
        cfg.max_dist = 1e-3;
        let r = go(&cfg);
        assert_eq!(r.events.status, vec![EventStatus::Unlinked.code(); 8]);
        assert_eq!(r.selection.stations_used, 0);
        // DIST 0 keeps no station, a negative DIST every one, as the
        // original (PORTING.md).
        cfg.max_dist = 0.0;
        assert_eq!(go(&cfg).selection.stations_used, 0);
        cfg.max_dist = -1.0;
        let all = go(&cfg).selection.stations_used;
        assert!(all > 0);
        cfg.max_dist = f64::INFINITY;
        assert_eq!(go(&cfg).selection.stations_used, all);
        cfg.max_dist = 1e9;
        assert_eq!(go(&cfg).selection.stations_used, all);
        // The observations that DIST alone drops: all of them with DIST 0,
        // none without a limit; the relocation is that of `relocate`.
        let counted = |cfg: &HypoddConfig| {
            relocate_counted(
                s.catalog.view(),
                s.stations.view(),
                Some(ct.view()),
                Some(cc.view()),
                cfg,
            )
            .unwrap()
        };
        cfg.max_dist = 0.0;
        let (r, detail) = counted(&cfg);
        assert_eq!(format!("{r:?}"), format!("{:?}", go(&cfg)));
        assert_eq!(detail.station_distance, ct.len() + cc.len());
        assert_eq!(r.selection.ct_kept + r.selection.cc_kept, 0);
        cfg.max_dist = -1.0;
        assert_eq!(counted(&cfg).1, SelectionDetail::default());
        // A row of unknown origin time correction is not counted: it is
        // unusable at any distance.
        let mut unknown = cc.clone();
        unknown.otc[0] = f64::NAN;
        cfg.max_dist = 0.0;
        let (_, detail) = relocate_counted(
            s.catalog.view(),
            s.stations.view(),
            Some(ct.view()),
            Some(unknown.view()),
            &cfg,
        )
        .unwrap();
        assert_eq!(detail.station_distance, ct.len() + cc.len() - 1);
        // Phases.
        let mut cfg = base.clone();
        cfg.phases = PhaseSelection::S;
        let r = go(&cfg);
        assert!(r.residuals.kind.iter().all(|&k| k == 2 || k == 4));
        cfg.phases = PhaseSelection::P;
        let r = go(&cfg);
        assert!(r.residuals.kind.iter().all(|&k| k == 1 || k == 3));
        // Pair-station distance and gap.
        let mut cfg = base.clone();
        cfg.min_ds = 30.0;
        cfg.max_ds = 50.0;
        let r = go(&cfg);
        assert!(r.selection.pair_station_distance > 0);
        let mut cfg = base.clone();
        cfg.max_gap = 1.0;
        let r = go(&cfg);
        assert_eq!(r.selection.cc_kept + r.selection.ct_kept, 0);
        cfg.max_gap = 359.0;
        assert_eq!(go(&cfg).selection.gap, 0);
        // hypoDD's -9 is no limit and no cutoff, as an infinite one.
        let mut nines = base.clone();
        nines.min_ds = -9.0;
        nines.max_ds = -9.0;
        nines.max_gap = -9.0;
        for set in &mut nines.iterations {
            (set.wr_cc, set.wd_cc, set.wr_ct, set.wd_ct) = (-9.0, -9.0, -9.0, -9.0);
        }
        assert_eq!(format!("{:?}", go(&nines)), format!("{:?}", go(&base)));
        // Isolated events: OBSCT above the available count.
        let mut cfg = base.clone();
        cfg.data = DataTypes::Catalog;
        cfg.obs_ct = 1000;
        let r = go(&cfg);
        assert_eq!(r.events.status, vec![EventStatus::Isolated.code(); 8]);
        // Unknown origin time corrections are dropped with any data
        // selection; the sign of known ones matters.
        let mut cc2 = cc.clone();
        cc2.otc[0] = f64::NAN;
        let r = run(&s, Some(&ct), Some(&cc2), &base);
        assert_eq!(r.selection.cc_unknown_otc, 1);
        let mut cfg = base.clone();
        cfg.data = DataTypes::Cross;
        cfg.obs_cc = 4;
        let r = run(&s, None, Some(&cc2), &cfg);
        assert_eq!(r.selection.cc_unknown_otc, 1);
        assert_eq!(r.selection.cc_kept, cc2.len() - 1);
        let mut cc3 = cc.clone();
        for k in 0..cc3.len() {
            cc3.otc[k] = 0.1;
            cc3.dt[k] += 0.1;
        }
        let mut cfg = base.clone();
        cfg.data = DataTypes::Cross;
        cfg.iterations = vec![set(4, 0.0)];
        let r = run(&s, None, Some(&cc3), &cfg);
        assert!(
            max_error(&r, &s.truth) < 1e-5,
            "{}",
            max_error(&r, &s.truth)
        );
        // Clusters and CID.
        let mut cfg = base.clone();
        cfg.cluster = 1;
        assert_eq!(go(&cfg).clusters.status, vec![cluster_status::RELOCATED]);
        cfg.cluster = 2;
        assert!(matches!(
            relocate(
                s.catalog.view(),
                s.stations.view(),
                Some(ct.view()),
                None,
                &cfg
            ),
            Err(Error::Config(_))
        ));
    }

    #[test]
    fn bad_values_fail_single_events() {
        let mut s = scenario(8);
        let mut ct = s.catalog_dt();
        let cc = cross_of(&ct);
        s.catalog.lat[0] = f64::NAN;
        let row = (0..ct.len())
            .find(|&k| ct.ev1[k] == 2 && ct.ev2[k] == 3)
            .unwrap();
        ct.tt1[row] = f64::INFINITY;
        let mut cc = cc.clone();
        let crow = (0..cc.len())
            .find(|&k| cc.ev1[k] == 4 && cc.ev2[k] == 5)
            .unwrap();
        cc.dt[crow] = f64::NAN;
        s.stations.lat[3] = f64::NAN;
        let cfg = config(Solver::Svd, DataTypes::Both, vec![set(3, 0.0)]);
        let r = run(&s, Some(&ct), Some(&cc), &cfg);
        let st = &r.events.status;
        assert_eq!(st[0], EventStatus::InvalidEvent.code());
        assert_eq!((st[2], st[3]), (3, 3));
        assert_eq!(
            (r.events.invalid_row[2], r.events.invalid_row[3]),
            (row as i64, row as i64)
        );
        assert_eq!((st[4], st[5]), (4, 4));
        assert_eq!(r.events.invalid_row[4], crow as i64);
        assert_eq!(relocated(&r), vec![1, 6, 7]);
        assert!(r.selection.bad_station > 0);
        assert!(r.residuals.station.iter().all(|&k| k != 3));
        // A second bad row of event 2 fails its other event too, whichever
        // of the two rows comes first, in one table or in both; the bad row
        // with event 0, which takes no part, fails nothing.
        let mut twice = ct.clone();
        for (a, b) in [(2, 6), (0, 7)] {
            let k = (0..ct.len())
                .find(|&k| ct.ev1[k] == a && ct.ev2[k] == b)
                .unwrap();
            twice.tt1[k] = f64::NAN;
        }
        let mut backwards = twice.clone();
        let b = &mut backwards;
        for column in [&mut b.tt1, &mut b.tt2, &mut b.weight] {
            column.reverse();
        }
        for column in [&mut b.ev1, &mut b.ev2, &mut b.station, &mut b.phase] {
            column.reverse();
        }
        let mut across = cc.clone();
        across.dt[(0..cc.len())
            .find(|&k| cc.ev1[k] == 2 && cc.ev2[k] == 6)
            .unwrap()] = f64::NAN;
        for (ct, cc, code) in [
            (twice, &cc, 3),
            (backwards, &cc, 3),
            (ct.clone(), &across, 4),
        ] {
            let r = run(&s, Some(&ct), Some(cc), &cfg);
            assert_eq!(relocated(&r), vec![1, 7]);
            assert_eq!(r.events.status[2..7], [3, 3, 4, 4, code]);
        }
        // Rows too light to be used fail nothing.
        ct.weight[row] = 9e-6;
        cc.weight[crow] = 0.0;
        let r = run(&s, Some(&ct), Some(&cc), &cfg);
        assert_eq!(relocated(&r), (1..8).collect::<Vec<_>>());
    }

    #[test]
    fn invalid_configurations() {
        let s = scenario(4);
        let ct = s.catalog_dt();
        let go = |cfg: &HypoddConfig| {
            relocate(
                s.catalog.view(),
                s.stations.view(),
                Some(ct.view()),
                None,
                cfg,
            )
        };
        let base = config(Solver::Lsqr, DataTypes::Catalog, vec![set(1, 1.0)]);
        let mut cfg = base.clone();
        cfg.iterations.clear();
        assert!(go(&cfg).is_err());
        let mut cfg = base.clone();
        cfg.iterations[0].niter = 0;
        assert!(go(&cfg).is_err());
        // Errors number the sets from 1, as the Python warnings do.
        let second = |cfg: &HypoddConfig| go(cfg).unwrap_err().to_string();
        let mut cfg = base.clone();
        cfg.iterations.push(set(1, 1.0));
        cfg.iterations[1].damp = -1.0;
        assert!(second(&cfg).contains("iteration set 2: DAMP"));
        let mut cfg = base.clone();
        cfg.iterations.push(set(1, 1.0));
        cfg.iterations[1].wt_ctp = f64::NAN;
        assert!(second(&cfg).contains("iteration set 2: values"));
        let mut cfg = base.clone();
        cfg.max_dist = f64::NAN;
        assert!(go(&cfg).is_err());
        let mut bad = ct.clone();
        bad.station[0] = 99;
        assert!(
            relocate(
                s.catalog.view(),
                s.stations.view(),
                Some(bad.view()),
                None,
                &base
            )
            .is_err()
        );
        let cc = cross_of(&ct);
        let mut badc = cc.clone();
        badc.ev1[0] = 99;
        assert!(
            relocate(
                s.catalog.view(),
                s.stations.view(),
                None,
                Some(badc.view()),
                &base
            )
            .is_err()
        );
        // No data: every event is unlinked, without an error.
        let empty = Stations::default();
        let r = relocate(s.catalog.view(), empty.view(), None, None, &base).unwrap();
        assert_eq!(r.events.status, vec![EventStatus::Unlinked.code(); 4]);
    }

    #[test]
    fn oversized_svd_clusters_are_errors() {
        let s = generate(&SyntheticConfig {
            n_events: MAX_SVD_EVENTS + 1,
            n_stations: 4,
            ..Default::default()
        })
        .unwrap();
        // Chain the events pairwise so that they form one cluster cheaply.
        let mut ct = CatalogDt::default();
        let all = s.catalog_dt_pairs(&(0..MAX_SVD_EVENTS).map(|i| (i, i + 1)).collect::<Vec<_>>());
        ct.clone_from(&all);
        let mut cfg = config(Solver::Svd, DataTypes::Catalog, vec![set(1, 0.0)]);
        cfg.obs_ct = 1;
        let e = relocate(
            s.catalog.view(),
            s.stations.view(),
            Some(ct.view()),
            None,
            &cfg,
        );
        assert!(matches!(e, Err(Error::Check(e)) if e.rule.contains("give solver=\"lsqr\"")));
        // LSQR takes it.
        cfg.solver = Solver::Lsqr;
        let r = run(&s, Some(&ct), None, &cfg);
        assert_eq!(r.clusters.status, vec![cluster_status::RELOCATED]);
    }

    #[test]
    fn events_leaving_the_projection_fail_their_cluster() {
        // Fuzz regression: four cross-correlation times of four events at
        // one station, under-determined, moved an event 23 500 km north,
        // which had no latitude, yet was reported as relocated.
        let mut ev = Events::default();
        for (id, time, lat, lon, depth) in [
            (1, 0.0, 40.0, -120.0, 0.0),
            (2, 0.0, 40.0, -120.0, -0.749),
            (3, 0.0, 40.0, -120.0, -1.0),
            (4, 0.0, f64::INFINITY, f64::NAN, 0.0),
            (5, -1.0, 39.0, -121.0, 15.0),
            (6, 1e9, 40.05, -119.95, 15.0),
        ] {
            ev.push(id, time, [lat, lon, depth, 1.0, 1.0, 1.0, 1.0]);
        }
        let mut st = Stations::default();
        st.push("S0", 40.0, -120.4137, -500.0);
        let mut cc = CrossDt::default();
        for (rows, dt, w, ph, otc) in [
            ((3, 3, 0), -0.398, 0.102, Phase::S, 0.0969),
            ((4, 2, 0), 0.484, 0.984, Phase::S, 0.0969),
            ((2, 5, 0), 0.378, 0.878, Phase::P, 0.0757),
            ((0, 4, 0), -0.398, 0.102, Phase::P, -0.0796),
        ] {
            cc.push(rows, dt, w, ph, otc);
        }
        // (With SVD the constraint's weight, 1, now bounds the steps.)
        let mut cfg = config(Solver::Lsqr, DataTypes::Cross, vec![set(1, 0.0)]);
        cfg.obs_cc = 1;
        cfg.max_dist = 43.1;
        cfg.min_ds = 10.0;
        cfg.max_ds = 99.9;
        cfg.iterations[0].wt_ccp = -0.796;
        cfg.iterations[0].wt_ccs = -0.796;
        cfg.model =
            LayeredModel::new(&[0.0, 0.9588, 20.0], &[3.3059, 6.0, 7.0], &[1.73; 3]).unwrap();
        let r = relocate(ev.view(), st.view(), None, Some(cc.view()), &cfg).unwrap();
        for (i, &s) in r.events.status.iter().enumerate() {
            if s == EventStatus::Relocated.code() {
                assert!(r.events.lat[i].is_finite() && r.events.lon[i].is_finite());
            }
        }
        assert_eq!(r.clusters.status, vec![cluster_status::FAILED]);
        // positions in m, as everywhere in seis's API
        let message = &r.clusters.message[0];
        assert!(
            message.starts_with("numerical failure: event 1 moved to (")
                && message.ends_with(") m, beyond the range of the local projection"),
            "{:?}",
            r.clusters
        );
    }

    #[test]
    fn thread_count_does_not_change_results() {
        let s = generate(&SyntheticConfig {
            n_events: 14,
            n_stations: 10,
            pick_noise: 0.01,
            ..Default::default()
        })
        .unwrap();
        let ct = s.catalog_dt();
        let cc = cross_of(&ct);
        let mut it = set(3, 0.0);
        it.wr_ct = 6.0;
        it.wr_cc = 6.0;
        for solver in [Solver::Svd, Solver::Lsqr] {
            let cfg = config(solver, DataTypes::Both, vec![set(2, 5.0), it]);
            let go = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| run(&s, Some(&ct), Some(&cc), &cfg))
            };
            // Debug strings compare NaN entries as equal.
            let one = format!("{:?}", go(1));
            assert_eq!(one, format!("{:?}", go(4)));
            assert_eq!(one, format!("{:?}", go(3)));
        }
    }
}
