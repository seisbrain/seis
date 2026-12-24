//! Event driver: observation filtering, Monte-Carlo trials of the rays,
//! grid search, preferred solutions and quality grades for many events
//! (equivalent to ``vendor/hash/seis_driver.f``, which combines HASH's
//! hash_driver1, hash_driver2 and hash_driver3).

use crate::error::HashError;
use crate::grid::RotationGrid;
use crate::misfit::{amplitude_misfit_unchecked, gaps, polarity_misfit_unchecked};
use crate::prob::{Solution, probability};
use crate::search::{
    AmplitudeCriteria, PolarityCriteria, amplitude_search, polarity_search, sample_acceptable,
};
use crate::table::TakeoffTable;
use ndarray::{Array1, Array2, ArrayView1};
use rayon::prelude::*;
use seis_check::{
    CheckError, Kind, check_offsets, finite, nonnegative, require, require_len, within,
};
use seis_core::rng::Rng;

/// Largest accepted number of trial rays of one event (``n_trials`` times
/// the event's observations): 2^24, about 16.8 million. Each costs about
/// 64 bytes while the event is searched, so about 1 GB per event searched
/// at a time (events run in parallel, one per thread). HASH v1.2 allows at
/// most 500 trials of 1000 observations.
pub const MAX_TRIAL_RAYS: usize = 1 << 24;

/// Largest accepted number of events in one call: 2^22, about 4.2 million.
/// Each costs a few hundred bytes of results and bookkeeping, so about
/// 1 GB in all.
pub const MAX_EVENTS: usize = 1 << 22;

/// Source depth uncertainty (km) that a `depth_sigma` not above zero
/// stands for, as in HASH (`if (sez.le.0.) sez=1.`).
const DEFAULT_DEPTH_SIGMA: f64 = 1.0;

/// Largest accepted number of acceptable-mechanism rows that a call may
/// return: 2^25, about 33 million rows of 32 bytes (1 GB). Checked before
/// the search as the number of events with at least ``min_observations``
/// observations times ``max_output`` (at most the grid size).
pub const MAX_OUTPUT_ROWS: usize = 1 << 25;

/// Control parameters of [`focal_mechanisms`]. The defaults are those
/// suggested by the HASH example drivers.
#[derive(Clone, Debug, PartialEq)]
pub struct HashParams {
    /// Minimum number of usable observations (HASH ``npolmin``): polarities,
    /// plus S/P ratios when ``use_sp_ratios`` is set.
    pub min_observations: usize,
    /// Maximum azimuthal gap (degrees).
    pub max_azimuthal_gap: f64,
    /// Maximum takeoff angle gap (degrees).
    pub max_takeoff_gap: f64,
    /// Grid spacing of the mechanism search (degrees, at least 1).
    pub grid_spacing: f64,
    /// Number of Monte-Carlo trials of the rays (the first is unperturbed),
    /// 1 to [`MAX_TRIAL_RAYS`] divided by the largest event's observations.
    pub n_trials: usize,
    /// Number of acceptable mechanisms used for the preferred solution; a
    /// random subset is drawn when there are more (HASH ``nmax0``).
    pub max_mechanisms: usize,
    /// Number of acceptable mechanisms reported per event (HASH ``maxout``).
    pub max_output: usize,
    /// Assumed fraction of wrong polarities (HASH ``badfrac``), 0 to 1.
    pub bad_fraction: f64,
    /// Maximum source-station distance (km).
    pub max_distance: f64,
    /// Angle (degrees) within which mechanisms count as close to the
    /// preferred one (HASH ``cangle``).
    pub cutoff_angle: f64,
    /// Probability threshold for reporting multiple solutions (HASH
    /// ``prob_max``).
    pub min_multiple_probability: f64,
    /// Use S/P amplitude ratios as well as polarities (hash_driver3). Only
    /// impulsive polarities are used then.
    pub use_sp_ratios: bool,
    /// Assumed noise of the log10 S/P ratios (HASH ``qbadfac``).
    pub sp_noise: f64,
    /// Seed of the random numbers; event ``i`` uses stream
    /// ``Events::stream[i]`` (default ``i``).
    pub seed: u64,
    /// Reproduce HASH v1.2's results: integer-truncated gaps, the
    /// GET_MISF/GET_MISF_AMP amplitude weights of the wrong mechanism and
    /// MECH_PROB's integer-truncated largest rotation (PORTING.md
    /// deviations 1 to 3). Off by default.
    pub legacy_hash_v12: bool,
}

impl HashParams {
    /// Check the parameters on their own, as [`focal_mechanisms`] checks
    /// them before it reads the observations (without building the
    /// mechanism grid).
    pub fn validate(&self) -> Result<(), HashError> {
        check_params(self)?;
        crate::grid::check_spacing(self.grid_spacing)
    }
}

impl Default for HashParams {
    fn default() -> Self {
        Self {
            min_observations: 8,
            max_azimuthal_gap: 90.0,
            max_takeoff_gap: 60.0,
            grid_spacing: 5.0,
            n_trials: 30,
            max_mechanisms: 500,
            max_output: 500,
            bad_fraction: 0.1,
            max_distance: 120.0,
            cutoff_angle: 45.0,
            min_multiple_probability: 0.1,
            use_sp_ratios: false,
            sp_noise: 0.3,
            seed: 0,
            legacy_hash_v12: false,
        }
    }
}

/// Per-observation input, all arrays of equal length, events stored
/// contiguously (see [`Events`]). Arrays may have any strides.
#[derive(Clone, Copy, Debug)]
pub struct Observations<'a> {
    /// Source-to-station azimuth (degrees east of north).
    pub azimuth: ArrayView1<'a, f64>,
    /// Epicentral distance (km).
    pub distance: ArrayView1<'a, f64>,
    /// +1 (up), -1 (down), 0 for an S/P ratio; other codes are skipped.
    pub polarity: ArrayView1<'a, i64>,
    /// Impulsive (true) or emergent onset.
    pub impulsive: ArrayView1<'a, bool>,
    /// log10 S/P amplitude ratio, read where ``polarity`` is 0. Needed
    /// when ``use_sp_ratios`` is set.
    pub log_sp_ratio: Option<ArrayView1<'a, f64>>,
}

/// Grouping of observations into events. Event ``i`` owns observations
/// ``offsets[i]..offsets[i + 1]``.
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    /// ``n_events + 1`` non-decreasing offsets from 0 to the number of
    /// observations.
    pub offsets: ArrayView1<'a, i64>,
    /// Random stream of each event (default: the event's index). Giving
    /// each event a stable id (such as its position in the full catalog)
    /// makes its result independent of the other events in the call.
    pub stream: Option<ArrayView1<'a, i64>>,
}

/// Where the rays of the trials come from.
#[derive(Clone, Copy, Debug)]
pub enum RaySource<'a> {
    /// The given azimuth and takeoff angle of each observation, perturbed
    /// by Gaussian errors of the given standard deviations (degrees) in
    /// every trial but the first (hash_driver1). Takeoff angles are in
    /// degrees from the downward vertical (QuakeML, as in the rest of
    /// seis); the driver converts them to HASH's angle from the upward
    /// vertical, ``180 - takeoff``, which the search modules use.
    Given {
        takeoff: ArrayView1<'a, f64>,
        azimuth_sigma: ArrayView1<'a, f64>,
        takeoff_sigma: ArrayView1<'a, f64>,
    },
    /// Takeoff angles from these tables at the observation's distance. In
    /// every trial but the first the source ``depth`` (km, per event) is
    /// perturbed by ``depth_sigma`` (km; values not above zero mean
    /// 1 km as in HASH) and the tables are cycled through (hash_driver2). Trial
    /// depths outside a table are clamped to it, as in `seis_driver.f`, and counted in
    /// [`FocalMechanisms::n_depth_above_table`] and
    /// [`FocalMechanisms::n_depth_below_table`]. Depths are on the tables'
    /// scale (see [`TakeoffTable::new`]).
    Tables {
        tables: &'a [&'a TakeoffTable],
        depth: ArrayView1<'a, f64>,
        depth_sigma: ArrayView1<'a, f64>,
    },
}

/// Quality grade of a solution (hash_driver2 grades with polarities only,
/// hash_driver3 grades with S/P ratios).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    A,
    B,
    C,
    D,
}

impl Quality {
    /// The grade letter.
    pub fn code(self) -> char {
        match self {
            Quality::A => 'A',
            Quality::B => 'B',
            Quality::C => 'C',
            Quality::D => 'D',
        }
    }
}

/// Why an event got no mechanism. The discriminant is the code in
/// [`FocalMechanisms::failure`] (0 for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum Failure {
    /// Fewer usable observations than ``min_observations`` (HASH code F).
    TooFewObservations = 1,
    /// Azimuthal or takeoff gap too large (HASH code E).
    LargeGap = 2,
    /// A used observation or the event has a value that cannot be used
    /// (NaN or negative distance, non-finite angle, uncertainty, S/P ratio
    /// or depth, or a perturbed ray that overflows); see
    /// [`FocalMechanisms::invalid_observation`]. Code F.
    InvalidData = 3,
}

impl Failure {
    /// HASH's quality code for the failure.
    pub fn code(self) -> char {
        match self {
            Failure::LargeGap => 'E',
            _ => 'F',
        }
    }

    /// The failure with the given [`FocalMechanisms::failure`] code.
    pub fn from_code(code: i64) -> Option<Self> {
        [
            Failure::TooFewObservations,
            Failure::LargeGap,
            Failure::InvalidData,
        ]
        .into_iter()
        .find(|f| *f as i64 == code)
    }
}

/// One preferred solution of an event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mechanism {
    pub strike: f64,
    pub dip: f64,
    pub rake: f64,
    /// RMS angle (degrees) between the acceptable and preferred fault plane.
    pub fault_plane_uncertainty: f64,
    /// RMS angle (degrees) between the acceptable and preferred auxiliary
    /// plane.
    pub aux_plane_uncertainty: f64,
    /// Fraction of acceptable mechanisms within ``cutoff_angle``.
    pub probability: f64,
    /// Weighted fraction of misfit polarities.
    pub misfit_fraction: f64,
    /// Mean absolute log10 S/P misfit (0 without S/P ratios).
    pub sp_misfit: f64,
    /// Station distribution ratio.
    pub station_distribution_ratio: f64,
    pub quality: Quality,
}

/// Result of one event, gathered from [`FocalMechanisms`] by
/// [`FocalMechanisms::event`].
#[derive(Clone, Debug, PartialEq)]
pub struct EventResult {
    /// Why there is no mechanism, if there is none.
    pub failure: Option<Failure>,
    /// Preferred solution first, then up to four multiples.
    pub mechanisms: Vec<Mechanism>,
    pub n_polarities: usize,
    pub n_sp_ratios: usize,
    pub azimuthal_gap: f64,
    pub takeoff_gap: f64,
    pub n_acceptable: usize,
    pub n_depth_above_table: usize,
    pub n_depth_below_table: usize,
    pub invalid_observation: Option<usize>,
    /// Up to ``max_output`` acceptable mechanisms as (strike, dip, rake).
    pub acceptable: Vec<[f64; 3]>,
    /// Indices (into the observation arrays) of the observations used.
    pub used: Vec<usize>,
    /// First-trial azimuth of each used observation.
    pub azimuth: Vec<f64>,
    /// First-trial takeoff angle of each used observation (degrees from
    /// the downward vertical).
    pub takeoff: Vec<f64>,
}

impl EventResult {
    /// HASH's one-letter quality of the event: that of the preferred
    /// solution, or the failure code.
    pub fn quality_code(&self) -> char {
        match (self.failure, self.mechanisms.first()) {
            (Some(f), _) => f.code(),
            (None, Some(m)) => m.quality.code(),
            (None, None) => 'F',
        }
    }
}

/// Results of [`focal_mechanisms`] as columns, ready to be moved into
/// numpy arrays. Event columns have one entry per event; solution,
/// acceptable-mechanism and used-observation columns have one entry per
/// row, in event order, with the event index in their ``*_event`` column.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FocalMechanisms {
    /// [`Failure`] code of each event, 0 if it has a mechanism.
    pub failure: Vec<i64>,
    /// HASH quality letter (ASCII) of each event: that of its preferred
    /// solution, E or F.
    pub quality: Vec<u8>,
    /// Number of polarities used.
    pub n_polarities: Vec<i64>,
    /// Number of S/P ratios used.
    pub n_sp_ratios: Vec<i64>,
    /// Largest azimuthal gap (degrees) of the used observations.
    pub azimuthal_gap: Vec<f64>,
    /// Largest takeoff angle gap (degrees) of the used observations.
    pub takeoff_gap: Vec<f64>,
    /// Number of acceptable grid mechanisms over all trials.
    pub n_acceptable: Vec<i64>,
    /// Number of trials whose source depth was above the takeoff table
    /// (its first depth, the model's surface) and was clamped to it (0 with
    /// given rays).
    pub n_depth_above_table: Vec<i64>,
    /// Number of trials whose source depth was below the takeoff table and
    /// was clamped to its last depth (0 with given rays). A clamped first
    /// trial means the event lies outside the table.
    pub n_depth_below_table: Vec<i64>,
    /// For [`Failure::InvalidData`]: the offending observation, or -1 if
    /// the event's depth or depth uncertainty is invalid. -1 otherwise.
    pub invalid_observation: Vec<i64>,

    pub solution_event: Vec<i64>,
    pub strike: Vec<f64>,
    pub dip: Vec<f64>,
    pub rake: Vec<f64>,
    pub fault_plane_uncertainty: Vec<f64>,
    pub aux_plane_uncertainty: Vec<f64>,
    pub probability: Vec<f64>,
    pub misfit_fraction: Vec<f64>,
    pub sp_misfit: Vec<f64>,
    pub station_distribution_ratio: Vec<f64>,
    /// Quality letter (ASCII) of each solution.
    pub solution_quality: Vec<u8>,

    pub acceptable_event: Vec<i64>,
    pub acceptable_strike: Vec<f64>,
    pub acceptable_dip: Vec<f64>,
    pub acceptable_rake: Vec<f64>,

    pub used_event: Vec<i64>,
    /// Index into the observation arrays.
    pub used_observation: Vec<i64>,
    /// First-trial azimuth (degrees).
    pub used_azimuth: Vec<f64>,
    /// First-trial takeoff angle (degrees from the downward vertical).
    pub used_takeoff: Vec<f64>,
}

fn rows(events: &[i64], i: usize) -> std::ops::Range<usize> {
    let i = i as i64;
    events.partition_point(|&e| e < i)..events.partition_point(|&e| e <= i)
}

impl FocalMechanisms {
    /// Number of events.
    pub fn len(&self) -> usize {
        self.failure.len()
    }

    /// True if there are no events.
    pub fn is_empty(&self) -> bool {
        self.failure.is_empty()
    }

    /// The result of event ``i`` gathered into one struct.
    pub fn event(&self, i: usize) -> EventResult {
        let sol = rows(&self.solution_event, i);
        let acc = rows(&self.acceptable_event, i);
        let used = rows(&self.used_event, i);
        let grade = |q: u8| match q {
            b'A' => Quality::A,
            b'B' => Quality::B,
            b'C' => Quality::C,
            _ => Quality::D,
        };
        EventResult {
            failure: Failure::from_code(self.failure[i]),
            mechanisms: sol
                .map(|k| Mechanism {
                    strike: self.strike[k],
                    dip: self.dip[k],
                    rake: self.rake[k],
                    fault_plane_uncertainty: self.fault_plane_uncertainty[k],
                    aux_plane_uncertainty: self.aux_plane_uncertainty[k],
                    probability: self.probability[k],
                    misfit_fraction: self.misfit_fraction[k],
                    sp_misfit: self.sp_misfit[k],
                    station_distribution_ratio: self.station_distribution_ratio[k],
                    quality: grade(self.solution_quality[k]),
                })
                .collect(),
            n_polarities: self.n_polarities[i] as usize,
            n_sp_ratios: self.n_sp_ratios[i] as usize,
            azimuthal_gap: self.azimuthal_gap[i],
            takeoff_gap: self.takeoff_gap[i],
            n_acceptable: self.n_acceptable[i] as usize,
            n_depth_above_table: self.n_depth_above_table[i] as usize,
            n_depth_below_table: self.n_depth_below_table[i] as usize,
            invalid_observation: usize::try_from(self.invalid_observation[i]).ok(),
            acceptable: acc
                .map(|k| {
                    [
                        self.acceptable_strike[k],
                        self.acceptable_dip[k],
                        self.acceptable_rake[k],
                    ]
                })
                .collect(),
            used: self.used_observation[used.clone()]
                .iter()
                .map(|&k| k as usize)
                .collect(),
            azimuth: self.used_azimuth[used.clone()].to_vec(),
            takeoff: self.used_takeoff[used].to_vec(),
        }
    }

    fn push(&mut self, ev: usize, r: EventResult) {
        let e = ev as i64;
        self.failure.push(r.failure.map_or(0, |f| f as i64));
        self.quality.push(r.quality_code() as u8);
        self.n_polarities.push(r.n_polarities as i64);
        self.n_sp_ratios.push(r.n_sp_ratios as i64);
        self.azimuthal_gap.push(r.azimuthal_gap);
        self.takeoff_gap.push(r.takeoff_gap);
        self.n_acceptable.push(r.n_acceptable as i64);
        self.n_depth_above_table.push(r.n_depth_above_table as i64);
        self.n_depth_below_table.push(r.n_depth_below_table as i64);
        self.invalid_observation
            .push(r.invalid_observation.map_or(-1, |k| k as i64));
        for m in &r.mechanisms {
            self.solution_event.push(e);
            self.strike.push(m.strike);
            self.dip.push(m.dip);
            self.rake.push(m.rake);
            self.fault_plane_uncertainty.push(m.fault_plane_uncertainty);
            self.aux_plane_uncertainty.push(m.aux_plane_uncertainty);
            self.probability.push(m.probability);
            self.misfit_fraction.push(m.misfit_fraction);
            self.sp_misfit.push(m.sp_misfit);
            self.station_distribution_ratio
                .push(m.station_distribution_ratio);
            self.solution_quality.push(m.quality.code() as u8);
        }
        for a in &r.acceptable {
            self.acceptable_event.push(e);
            self.acceptable_strike.push(a[0]);
            self.acceptable_dip.push(a[1]);
            self.acceptable_rake.push(a[2]);
        }
        for (k, &i) in r.used.iter().enumerate() {
            self.used_event.push(e);
            self.used_observation.push(i as i64);
            self.used_azimuth.push(r.azimuth[k]);
            self.used_takeoff.push(r.takeoff[k]);
        }
    }
}

fn check_params(p: &HashParams) -> Result<(), HashError> {
    within("bad_fraction", p.bad_fraction, 0.0, 1.0)?;
    nonnegative("qbadfac", p.sp_noise)?;
    nonnegative("cangle", p.cutoff_angle)?;
    finite("prob_max", p.min_multiple_probability)?;
    for (name, v) in [
        ("max_azimuthal_gap", p.max_azimuthal_gap),
        ("max_takeoff_gap", p.max_takeoff_gap),
        ("max_station_distance", p.max_distance),
    ] {
        require(name, v, !v.is_nan(), "must be a number")?;
    }
    within("n_trials", p.n_trials, 1, MAX_TRIAL_RAYS)?;
    let some = p.max_mechanisms > 0;
    require("nmax0", p.max_mechanisms, some, "must be at least 1")?;
    Ok(())
}

/// Checks the shapes of the input (not the values of individual
/// observations, which only fail their own event) and returns the event
/// ranges.
fn check_input(
    obs: &Observations,
    events: &Events,
    rays: &RaySource,
    p: &HashParams,
) -> Result<Vec<(usize, usize)>, HashError> {
    let n = obs.azimuth.len();
    require_len("distance", obs.distance.len(), n)?;
    require_len("polarity", obs.polarity.len(), n)?;
    require_len("impulsive", obs.impulsive.len(), n)?;
    match obs.log_sp_ratio {
        Some(sp) => require_len("log_sp_ratio", sp.len(), n)?,
        None if p.use_sp_ratios => {
            return Err(HashError::param(
                "log_sp_ratio",
                "must be given when use_sp_ratios is set",
            ));
        }
        None => {}
    }
    let off = &events.offsets;
    let n_events = check_offsets("offsets", off.iter().copied(), n, MAX_EVENTS)?;
    let ranges: Vec<(usize, usize)> = off
        .windows(2)
        .into_iter()
        .map(|w| (w[0] as usize, w[1] as usize))
        .collect();
    if let Some(stream) = events.stream {
        require_len("stream", stream.len(), n_events)?;
    }
    match rays {
        RaySource::Given {
            takeoff,
            azimuth_sigma,
            takeoff_sigma,
        } => {
            require_len("takeoff", takeoff.len(), n)?;
            require_len("azimuth_sigma", azimuth_sigma.len(), n)?;
            require_len("takeoff_sigma", takeoff_sigma.len(), n)?;
        }
        RaySource::Tables {
            tables,
            depth,
            depth_sigma,
        } => {
            if tables.is_empty() {
                return Err(HashError::param("tables", "must have at least one table"));
            }
            require_len("depth", depth.len(), n_events)?;
            require_len("depth_sigma", depth_sigma.len(), n_events)?;
        }
    }
    let largest = ranges.iter().map(|(a, b)| b - a).max().unwrap_or(0);
    if largest.saturating_mul(p.n_trials) > MAX_TRIAL_RAYS {
        let rule = format!(
            "must give at most {MAX_TRIAL_RAYS} rays for an event of {largest} observations"
        );
        let e = CheckError::new(Kind::TooLarge, "n_trials", rule);
        return Err(e.got(p.n_trials).into());
    }
    Ok(ranges)
}

/// Focal mechanisms of many events, in parallel.
///
/// For each event: observations with polarity codes other than +1/-1/0,
/// beyond ``max_distance``, S/P ratios when ``use_sp_ratios`` is off,
/// emergent polarities when it is on, and (with tables) observations
/// without a takeoff angle in some trial are dropped. Events with too few
/// observations fail with code F and events whose gaps are too large with
/// code E; an event whose used observations hold unusable values fails
/// with [`Failure::InvalidData`]. Otherwise the acceptable mechanisms of
/// all trials are found, the preferred solution(s) and their uncertainties
/// computed from (a random subset of) them, and each solution is graded A
/// to D.
///
/// Errors are returned only for invalid parameters, inconsistent array
/// shapes and an invalid ``SEIS_HASH_KERNEL`` (see [`crate::fit_kernel`]).
/// Results do not depend on the number of threads: event ``i`` draws its
/// random numbers from stream ``Events::stream[i]`` (default ``i``) of
/// ``seed``.
pub fn focal_mechanisms(
    obs: &Observations,
    events: &Events,
    rays: &RaySource,
    params: &HashParams,
) -> Result<FocalMechanisms, HashError> {
    check_params(params)?;
    let ranges = check_input(obs, events, rays, params)?;
    let grid = &RotationGrid::new(params.grid_spacing)?;
    let candidates = ranges
        .iter()
        .filter(|(a, b)| b - a >= params.min_observations)
        .count();
    let rows = candidates.saturating_mul(params.max_output.min(grid.len()));
    if rows > MAX_OUTPUT_ROWS {
        let rule = format!(
            "must give at most {MAX_OUTPUT_ROWS} rows of acceptable mechanisms for the \
             {candidates} events"
        );
        let e = CheckError::new(Kind::TooLarge, "max_output", rule);
        return Err(e.got(params.max_output).into());
    }
    let results: Vec<EventResult> = ranges
        .par_iter()
        .enumerate()
        .map(|(ev, &range)| {
            let stream = events.stream.map_or(ev as u64, |s| s[ev] as u64);
            run_event(ev, range, stream, obs, rays, params, grid)
        })
        .collect();
    let mut out = FocalMechanisms::default();
    for (ev, r) in results.into_iter().enumerate() {
        out.push(ev, r);
    }
    Ok(out)
}

/// Polarity and amplitude search limits of an event with ``n_pol``
/// polarities and ``n_sp`` S/P ratios, as seis_driver.f sets them.
#[doc(hidden)]
pub fn search_criteria(
    n_pol: usize,
    n_sp: usize,
    p: &HashParams,
) -> (PolarityCriteria, AmplitudeCriteria) {
    let bad = n_pol as f64 * p.bad_fraction;
    let pc = PolarityCriteria {
        max_misfits: (bad.round() as usize).max(2),
        extra_misfits: ((bad * 0.5).round() as usize).max(2),
    };
    // A huge sp_noise accepts every misfit; keep the limit finite.
    let q = (n_sp as f64 * p.sp_noise).min(f64::MAX);
    let ac = AmplitudeCriteria {
        max_misfits: pc.max_misfits,
        extra_misfits: pc.extra_misfits,
        max_sp_misfit: q.max(2.0),
        extra_sp_misfit: (q * 0.5).max(2.0),
    };
    (pc, ac)
}

fn empty_result() -> EventResult {
    EventResult {
        failure: None,
        mechanisms: Vec::new(),
        n_polarities: 0,
        n_sp_ratios: 0,
        azimuthal_gap: 360.0,
        takeoff_gap: 90.0,
        n_acceptable: 0,
        n_depth_above_table: 0,
        n_depth_below_table: 0,
        invalid_observation: None,
        acceptable: Vec::new(),
        used: Vec::new(),
        azimuth: Vec::new(),
        takeoff: Vec::new(),
    }
}

fn invalid(observation: Option<usize>) -> EventResult {
    EventResult {
        failure: Some(Failure::InvalidData),
        invalid_observation: observation,
        ..empty_result()
    }
}

/// Source depth, table and clamping of each trial (tables only).
struct Trials {
    depth: Vec<f64>,
    table: Vec<usize>,
    n_above: usize,
    n_below: usize,
}

fn table_trials(
    tables: &[&TakeoffTable],
    depth: f64,
    sigma: f64,
    ntr: usize,
    rng: &mut Rng,
) -> Trials {
    let sigma = if sigma > 0.0 {
        sigma
    } else {
        DEFAULT_DEPTH_SIGMA
    };
    let mut out = Trials {
        depth: vec![depth; ntr],
        table: vec![0; ntr],
        n_above: 0,
        n_below: 0,
    };
    for t in 0..ntr {
        if t > 0 {
            out.depth[t] = depth + sigma * rng.normal();
            out.table[t] = (t + 1) % tables.len();
        }
        let d = tables[out.table[t]].depths();
        let (top, bottom) = (d[0], d[d.len() - 1]);
        if out.depth[t] < top {
            out.n_above += 1;
            out.depth[t] = top;
        } else if out.depth[t] > bottom {
            out.n_below += 1;
            out.depth[t] = bottom;
        }
    }
    out
}

/// Rays of an event's trials: given (takeoff and uncertainties) or from
/// tables at the trial depths.
enum Source<'a> {
    Given(
        ArrayView1<'a, f64>,
        ArrayView1<'a, f64>,
        ArrayView1<'a, f64>,
    ),
    Tables(&'a [&'a TakeoffTable], Trials),
}

/// The observations of an event that count, and their rays, stored
/// observation-major.
struct Kept {
    used: Vec<usize>,
    az: Vec<f64>,
    to: Vec<f64>,
}

/// The observations `start..end` that count; the error is one with a value
/// that cannot be used.
fn keep(
    (start, end): (usize, usize),
    source: &Source,
    obs: &Observations,
    p: &HashParams,
    rng: &mut Rng,
) -> Result<Kept, usize> {
    let ntr = p.n_trials;
    let (mut used, mut az, mut to) = (Vec::new(), Vec::new(), Vec::new());
    for i in start..end {
        let pol = obs.polarity[i];
        if !(-1..=1).contains(&pol)
            || (pol == 0 && !p.use_sp_ratios)
            || (p.use_sp_ratios && pol != 0 && !obs.impulsive[i])
        {
            continue;
        }
        let dist = obs.distance[i];
        if dist.is_nan() || dist < 0.0 {
            return Err(i);
        }
        if dist > p.max_distance {
            continue;
        }
        let sp_bad = pol == 0 && obs.log_sp_ratio.is_some_and(|sp| !sp[i].is_finite());
        if !obs.azimuth[i].is_finite() || sp_bad {
            return Err(i);
        }
        match source {
            Source::Tables(tables, tr) => {
                let k = to.len();
                for t in 0..ntr {
                    match tables[tr.table[t]].takeoff(dist, tr.depth[t]) {
                        Some((angle, _)) => to.push(angle),
                        None => break,
                    }
                }
                if to.len() - k < ntr {
                    to.truncate(k);
                    continue; // no takeoff angle in some trial
                }
                az.extend(std::iter::repeat_n(obs.azimuth[i], ntr));
            }
            Source::Given(takeoff, azimuth_sigma, takeoff_sigma) => {
                let (a0, t0) = (obs.azimuth[i], 180.0 - takeoff[i]);
                let (sa, st) = (azimuth_sigma[i], takeoff_sigma[i]);
                if !(t0.is_finite() && sa.is_finite() && sa >= 0.0 && st.is_finite() && st >= 0.0) {
                    return Err(i);
                }
                az.push(a0);
                to.push(t0);
                for _ in 1..ntr {
                    let (a, t) = (a0 + sa * rng.normal(), t0 + st * rng.normal());
                    if !(a.is_finite() && t.is_finite()) {
                        return Err(i);
                    }
                    az.push(a);
                    to.push(t);
                }
            }
        }
        used.push(i);
    }
    Ok(Kept { used, az, to })
}

fn run_event(
    ev: usize,
    (start, end): (usize, usize),
    stream: u64,
    obs: &Observations,
    rays: &RaySource,
    p: &HashParams,
    grid: &RotationGrid,
) -> EventResult {
    let mut rng = Rng::for_stream(p.seed, stream);
    let ntr = p.n_trials;
    let source = match *rays {
        RaySource::Tables {
            tables,
            depth,
            depth_sigma,
        } => {
            if !(depth[ev].is_finite() && depth_sigma[ev].is_finite()) {
                return invalid(None);
            }
            let trials = table_trials(tables, depth[ev], depth_sigma[ev], ntr, &mut rng);
            Source::Tables(tables, trials)
        }
        RaySource::Given {
            takeoff,
            azimuth_sigma,
            takeoff_sigma,
        } => Source::Given(takeoff, azimuth_sigma, takeoff_sigma),
    };

    // An event without a usable ratio is one of polarities alone, its draws
    // included; HASH v1.2 treats every event of a run with ratios alike.
    let before = rng.clone();
    let polarities_only = HashParams {
        use_sp_ratios: false,
        ..p.clone()
    };
    let mut p = p;
    let mut kept = keep((start, end), &source, obs, p, &mut rng);
    if let Ok(k) = &kept
        && p.use_sp_ratios
        && !p.legacy_hash_v12
        && k.used.iter().all(|&i| obs.polarity[i] != 0)
    {
        p = &polarities_only;
        rng = before;
        kept = keep((start, end), &source, obs, p, &mut rng);
    }
    let Kept { used, az, to } = match kept {
        Ok(kept) => kept,
        Err(i) => return invalid(Some(i)),
    };
    let npol = used.len();
    let polarity: Array1<i64> = used.iter().map(|&i| obs.polarity[i]).collect();
    let impulsive: Array1<bool> = used.iter().map(|&i| obs.impulsive[i]).collect();
    let log_sp_ratio: Array1<f64> = used
        .iter()
        .map(|&i| match obs.log_sp_ratio {
            Some(sp) if obs.polarity[i] == 0 => sp[i],
            _ => 0.0,
        })
        .collect();
    // (observation, trial) arrays; the searches take their transposes.
    let az = Array2::from_shape_vec((npol, ntr), az).expect("rays are npol x ntr");
    let to = Array2::from_shape_vec((npol, ntr), to).expect("rays are npol x ntr");
    let first_az = az.column(0).to_owned();
    let first_to = to.column(0).to_owned();
    let n_sp = polarity.iter().filter(|&&q| q == 0).count();
    let n_pol = npol - n_sp;
    let (mut agap, mut pgap) = gaps(first_az.view(), first_to.view()).expect("rays are finite");
    if p.legacy_hash_v12 {
        // GET_GAP's results are INTEGER in HASH v1.2.
        (agap, pgap) = (agap.trunc(), pgap.trunc());
    }
    let mut result = EventResult {
        n_polarities: n_pol,
        n_sp_ratios: n_sp,
        azimuthal_gap: agap,
        takeoff_gap: pgap,
        n_depth_above_table: match &source {
            Source::Tables(_, tr) => tr.n_above,
            Source::Given(..) => 0,
        },
        n_depth_below_table: match &source {
            Source::Tables(_, tr) => tr.n_below,
            Source::Given(..) => 0,
        },
        used,
        azimuth: first_az.to_vec(),
        takeoff: first_to.iter().map(|t| 180.0 - t).collect(),
        ..empty_result()
    };
    if npol < p.min_observations.max(1) {
        result.failure = Some(Failure::TooFewObservations);
        return result;
    }
    if agap > p.max_azimuthal_gap || pgap > p.max_takeoff_gap {
        result.failure = Some(Failure::LargeGap);
        return result;
    }

    let (pc, ac) = search_criteria(n_pol, n_sp, p);
    let accepted = if p.use_sp_ratios {
        amplitude_search(
            grid,
            az.t(),
            to.t(),
            polarity.view(),
            log_sp_ratio.view(),
            &ac,
        )
    } else {
        polarity_search(grid, az.t(), to.t(), polarity.view(), impulsive.view(), &pc)
    }
    .expect("inputs are validated");
    // Each trial accepts at least the mechanism that fits it best.
    debug_assert!(!accepted.is_empty());
    result.n_acceptable = accepted.len();
    let sample = sample_acceptable(&accepted, p.max_mechanisms, &mut rng);
    let normals: Vec<_> = sample.iter().map(|&i| grid.normal(i)).collect();
    let slips: Vec<_> = sample.iter().map(|&i| grid.slip(i)).collect();
    result.acceptable = sample
        .iter()
        .take(p.max_output)
        .map(|&i| {
            let (s, d, r) = grid.sdr(i);
            [s, d, r]
        })
        .collect();

    let solutions = probability(
        &normals,
        &slips,
        p.cutoff_angle,
        p.min_multiple_probability,
        p.legacy_hash_v12,
    );
    for sol in solutions {
        result.mechanisms.push(grade(
            &sol,
            p,
            first_az.view(),
            first_to.view(),
            polarity.view(),
            impulsive.view(),
            log_sp_ratio.view(),
        ));
    }
    result
}

/// Misfit and quality of a solution.
fn grade(
    sol: &Solution,
    p: &HashParams,
    azimuth: ArrayView1<f64>,
    takeoff: ArrayView1<f64>,
    polarity: ArrayView1<i64>,
    impulsive: ArrayView1<bool>,
    log_sp_ratio: ArrayView1<f64>,
) -> Mechanism {
    let mech = [sol.strike, sol.dip, sol.rake];
    let var_avg = (sol.rms_fault + sol.rms_aux) / 2.0;
    let (mfrac, mavg, stdr, quality);
    if p.use_sp_ratios {
        let m = amplitude_misfit_unchecked(
            &azimuth,
            &takeoff,
            &polarity,
            &log_sp_ratio,
            mech,
            p.legacy_hash_v12,
        );
        (mfrac, mavg, stdr) = (m.misfit_fraction, m.sp_misfit, m.station_distribution_ratio);
        quality = grade_with_ratios(sol.probability, var_avg);
    } else {
        let m = polarity_misfit_unchecked(
            &azimuth,
            &takeoff,
            &polarity,
            &impulsive,
            mech,
            p.legacy_hash_v12,
        );
        (mfrac, mavg, stdr) = (m.misfit_fraction, 0.0, m.station_distribution_ratio);
        quality = grade_polarities(sol.probability, var_avg, mfrac, stdr);
    }
    Mechanism {
        strike: sol.strike,
        dip: sol.dip,
        rake: sol.rake,
        fault_plane_uncertainty: sol.rms_fault,
        aux_plane_uncertainty: sol.rms_aux,
        probability: sol.probability,
        misfit_fraction: mfrac,
        sp_misfit: mavg,
        station_distribution_ratio: stdr,
        quality,
    }
}

/// Quality grade of hash_driver2 (polarities only).
pub fn grade_polarities(prob: f64, var_avg: f64, mfrac: f64, stdr: f64) -> Quality {
    if prob > 0.8 && var_avg <= 25.0 && mfrac <= 0.15 && stdr >= 0.5 {
        Quality::A
    } else if prob > 0.6 && var_avg <= 35.0 && mfrac <= 0.2 && stdr >= 0.4 {
        Quality::B
    } else if prob > 0.5 && var_avg <= 45.0 && mfrac <= 0.3 && stdr >= 0.3 {
        Quality::C
    } else {
        Quality::D
    }
}

/// Quality grade of hash_driver3 (polarities and S/P ratios).
pub fn grade_with_ratios(prob: f64, var_avg: f64) -> Quality {
    if prob > 0.8 && var_avg <= 25.0 {
        Quality::A
    } else if prob > 0.6 && var_avg <= 35.0 {
        Quality::B
    } else if prob > 0.5 && var_avg <= 45.0 {
        Quality::C
    } else {
        Quality::D
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::misfit::predicted_sp_ratio;
    use crate::table::TableGrid;
    use crate::testutil::polarities;
    use seis_testsupport::on_threads;

    use ndarray::{Array1, aview1};

    type Data = crate::testutil::Columns;

    #[test]
    fn validate_checks_the_parameters_alone() {
        assert!(HashParams::default().validate().is_ok());
        for p in [
            HashParams {
                grid_spacing: 0.5,
                ..HashParams::default()
            },
            HashParams {
                bad_fraction: 2.0,
                ..HashParams::default()
            },
            HashParams {
                n_trials: 0,
                ..HashParams::default()
            },
        ] {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    /// ``n_events`` events of ``n_obs`` observations each, polarities from
    /// mechanism ``mech`` (every ``sp_every``-th observation an S/P ratio
    /// instead, if nonzero).
    fn data(n_events: usize, n_obs: usize, mech: [f64; 3], sp_every: usize) -> Data {
        let (mut azi, mut the, mut dist) = (vec![], vec![], vec![]);
        let (mut offsets, mut depth, mut depth_sigma) = (vec![0i64], vec![], vec![]);
        for e in 0..n_events {
            for k in 0..n_obs {
                azi.push((k as f64 * 137.508 + e as f64 * 11.0) % 360.0);
                the.push(25.0 + (k as f64 * 61.8) % 130.0);
                dist.push(5.0 + (k as f64 * 7.3) % 100.0);
            }
            offsets.push(azi.len() as i64);
            depth.push(8.0 + e as f64);
            depth_sigma.push(if e % 2 == 0 { 0.0 } else { 2.0 });
        }
        let n = azi.len();
        let (azimuth, takeoff) = (Array1::from(azi), Array1::from(the));
        let mut polarity = polarities(
            azimuth.as_slice().unwrap(),
            takeoff.as_slice().unwrap(),
            mech,
        );
        let mut log_sp_ratio = Array1::zeros(n);
        for i in 0..n {
            if sp_every > 0 && (i % n_obs.max(1)).is_multiple_of(sp_every) {
                polarity[i] = 0;
                log_sp_ratio[i] = predicted_sp_ratio(takeoff[i], azimuth[i], mech);
            }
        }
        Data {
            takeoff: takeoff.mapv(|t| 180.0 - t),
            azimuth,
            azimuth_sigma: Array1::from_elem(n, 5.0),
            takeoff_sigma: Array1::from_elem(n, 8.0),
            distance: Array1::from(dist),
            polarity,
            impulsive: (0..n).map(|i| i % 4 != 0).collect(),
            log_sp_ratio,
            offsets: Array1::from(offsets),
            depth: Array1::from(depth),
            depth_sigma: Array1::from(depth_sigma),
        }
    }

    fn params() -> HashParams {
        HashParams {
            grid_spacing: 10.0,
            n_trials: 6,
            max_azimuthal_gap: 360.0,
            max_takeoff_gap: 90.0,
            max_distance: 1000.0,
            ..HashParams::default()
        }
    }

    fn socal_tables() -> [TakeoffTable; 2] {
        let z = [0.0, 5.5, 5.5, 16.0, 16.0, 32.0, 32.0, 60.0];
        let v = [5.5, 5.5, 6.3, 6.3, 6.7, 6.7, 7.8, 7.8];
        let grid = TableGrid {
            depth_max: 40.0,
            distance_max: 120.0,
            n_rays: 3000,
            ..TableGrid::default()
        };
        let v2: Vec<f64> = v.iter().map(|x| x * 1.05).collect();
        [
            TakeoffTable::new(aview1(&z), aview1(&v), &grid).unwrap(),
            TakeoffTable::new(aview1(&z), aview1(&v2), &grid).unwrap(),
        ]
    }

    #[test]
    fn recovers_the_true_mechanism_with_given_rays() {
        let mech = [40.0, 60.0, 80.0];
        let d = data(3, 40, mech, 0);
        let res = d.run(&params()).unwrap();
        assert_eq!(res.len(), 3);
        for ev in 0..3 {
            let r = res.event(ev);
            assert!(r.failure.is_none());
            let m = &r.mechanisms[0];
            let (n1, s1) = seis_core::geom::sdr_to_vectors(mech[0], mech[1], mech[2]);
            let (n2, s2) = seis_core::geom::sdr_to_vectors(m.strike, m.dip, m.rake);
            let rot = crate::prob::mech_rot(&n1, &s1, &n2, &s2).0;
            // 10-degree grid, 8-degree takeoff errors: RMS uncertainty ~25 degrees.
            assert!(rot < 30.0, "{rot} {m:?}");
            assert!(m.probability > 0.5 && m.misfit_fraction < 0.1);
            assert!(m.station_distribution_ratio > 0.3);
            assert_eq!(m.sp_misfit, 0.0);
            assert_eq!(r.n_polarities, 40);
            assert_eq!(r.used, (ev * 40..ev * 40 + 40).collect::<Vec<_>>());
            assert!(r.n_acceptable >= r.acceptable.len());
            assert_eq!((r.n_depth_above_table, r.n_depth_below_table), (0, 0));
            assert_eq!(res.quality[ev], r.quality_code() as u8);
            assert!(matches!(r.quality_code(), 'A'..='D'));
        }
        // Column lengths agree.
        assert_eq!(res.solution_event.len(), res.strike.len());
        assert_eq!(res.used_event.len(), 120);
        assert_eq!(res.acceptable_event.len(), res.acceptable_rake.len());
    }

    #[test]
    fn an_event_without_ratios_is_one_of_polarities() {
        // The ratios of event 1 are beyond the largest distance; those of
        // event 0 stay. HASH v1.2 searches both by the amplitudes.
        let mut d = data(2, 40, [40.0, 60.0, 80.0], 5);
        for i in 40..80 {
            if d.polarity[i] == 0 {
                d.distance[i] = 5000.0;
            }
        }
        let with = HashParams {
            use_sp_ratios: true,
            ..params()
        };
        let (alone, both) = (d.run(&params()).unwrap(), d.run(&with).unwrap());
        assert_eq!(both.event(1), alone.event(1));
        assert_ne!(both.event(0), alone.event(0));
        let legacy = HashParams {
            legacy_hash_v12: true,
            ..with
        };
        let emergent = (40..80).filter(|&i| d.polarity[i] != 0 && !d.impulsive[i]);
        assert_eq!(emergent.clone().count(), 8);
        let n = d.run(&legacy).unwrap().n_polarities[1] as usize;
        assert_eq!(n + emergent.count(), alone.n_polarities[1] as usize);
    }

    #[test]
    fn no_mechanism_from_no_observation() {
        let mut d = data(2, 20, [40.0, 60.0, 80.0], 0);
        d.distance.slice_mut(ndarray::s![..20]).fill(5000.0);
        for use_sp_ratios in [false, true] {
            let p = HashParams {
                min_observations: 0,
                use_sp_ratios,
                ..params()
            };
            let r = d.run(&p).unwrap();
            assert_eq!(r.event(0).failure, Some(Failure::TooFewObservations));
            assert_eq!(r.event(1).failure, None);
        }
    }

    #[test]
    fn huge_misfit_limits_accept_everything() {
        // Found by fuzzing: n_sp * sp_noise overflowed to an infinite limit.
        let d = data(1, 30, [120.0, 45.0, -90.0], 3);
        let p = HashParams {
            use_sp_ratios: true,
            sp_noise: f64::MAX,
            bad_fraction: 1.0,
            n_trials: 2,
            ..params()
        };
        let res = d.run(&p).unwrap();
        let grid = RotationGrid::new(p.grid_spacing).unwrap();
        assert_eq!(res.n_acceptable[0] as usize, grid.len());
    }

    #[test]
    fn tables_and_amplitudes() {
        let [t1, t2] = socal_tables();
        let tables = [&t1, &t2];
        let mut d = data(3, 30, [120.0, 45.0, -90.0], 3);
        d.distance[0] = 500.0; // beyond the table: extrapolated, kept
        d.depth[1] = 100.0; // below the table: every trial clamped
        d.depth[2] = 0.1; // near the surface: some trials above the table
        d.depth_sigma[2] = 5.0;
        let p = HashParams {
            use_sp_ratios: true,
            ..params()
        };
        let res = focal_mechanisms(&d.observations(), &d.events(), &d.tables(&tables), &p).unwrap();
        for ev in 0..3 {
            let r = res.event(ev);
            assert!(r.failure.is_none(), "{r:?}");
            assert!(r.n_sp_ratios > 0);
            // Emergent polarities are dropped with S/P ratios.
            assert!(r.n_polarities + r.n_sp_ratios < 30);
            let m = &r.mechanisms[0];
            assert!(m.sp_misfit >= 0.0 && m.sp_misfit.is_finite());
        }
        assert_eq!(res.n_depth_below_table[1], 6);
        assert_eq!(res.n_depth_above_table[1], 0);
        assert!(res.n_depth_below_table[0] < 6);
        assert_eq!(res.n_depth_below_table[2], 0);
        assert!(res.n_depth_above_table[2] > 0);
        // Without S/P ratios they are dropped and emergent polarities used.
        let res = focal_mechanisms(
            &d.observations(),
            &d.events(),
            &d.tables(&tables),
            &params(),
        )
        .unwrap();
        assert_eq!(res.n_sp_ratios[0], 0);
        assert_eq!(res.n_polarities[0], 20);
        // Takeoff angles are not read with tables (none given).
        let mut no_takeoff = d.clone();
        no_takeoff.takeoff.fill(f64::NAN);
        let again = focal_mechanisms(
            &no_takeoff.observations(),
            &d.events(),
            &d.tables(&tables),
            &params(),
        )
        .unwrap();
        assert_eq!(again, res);
        // An unusable depth fails its own event only.
        let mut bad = d.clone();
        bad.depth_sigma[2] = f64::INFINITY;
        let res = focal_mechanisms(
            &bad.observations(),
            &bad.events(),
            &bad.tables(&tables),
            &params(),
        )
        .unwrap();
        assert_eq!(res.failure[2], Failure::InvalidData as i64);
        assert_eq!(res.invalid_observation[2], -1);
        assert_eq!(res.failure[0], 0);
    }

    #[test]
    fn failure_codes() {
        let d = data(1, 6, [10.0, 50.0, 0.0], 0);
        let r = d.run(&params()).unwrap().event(0);
        assert_eq!(r.failure, Some(Failure::TooFewObservations));
        assert_eq!(r.quality_code(), 'F');
        assert!(r.mechanisms.is_empty());
        let d = data(1, 20, [10.0, 50.0, 0.0], 0);
        let p = HashParams {
            max_azimuthal_gap: 5.0,
            ..params()
        };
        let r = d.run(&p).unwrap().event(0);
        assert_eq!(r.failure, Some(Failure::LargeGap));
        assert_eq!(r.quality_code(), 'E');
        // Too far, bad polarity codes: dropped, whatever their values.
        let mut d = data(1, 10, [10.0, 50.0, 0.0], 0);
        d.distance[0] = 2000.0;
        d.azimuth[0] = f64::NAN;
        d.polarity[1] = 5;
        d.takeoff[1] = f64::NAN;
        let r = d.run(&params()).unwrap().event(0);
        assert_eq!(r.used.len(), 8);
        assert!(!r.used.contains(&0) && !r.used.contains(&1));
        for f in [
            Failure::TooFewObservations,
            Failure::LargeGap,
            Failure::InvalidData,
        ] {
            assert_eq!(Failure::from_code(f as i64), Some(f));
        }
        assert_eq!(Failure::from_code(0), None);
        let mut empty = FocalMechanisms::default();
        empty.push(0, invalid(None));
        assert_eq!(empty.event(0).quality_code(), 'F');
        assert_eq!(
            EventResult {
                failure: None,
                ..empty_result()
            }
            .quality_code(),
            'F'
        );
    }

    #[test]
    fn invalid_observations_fail_their_event() {
        let d = data(3, 12, [10.0, 50.0, 0.0], 0);
        let good = d.run(&params()).unwrap();
        for edit in 0..8 {
            let mut b = d.clone();
            let i = 12 + 5; // event 1
            match edit {
                0 => b.azimuth[i] = f64::NAN,
                1 => b.distance[i] = f64::NAN,
                2 => b.distance[i] = -1.0,
                3 => b.takeoff[i] = f64::INFINITY,
                4 => b.azimuth_sigma[i] = -1.0,
                5 => b.takeoff_sigma[i] = f64::NAN,
                // a perturbed ray overflows
                6 => b.takeoff_sigma[i] = f64::MAX,
                _ => {
                    b.polarity[i] = 0;
                    b.log_sp_ratio[i] = f64::NAN;
                }
            }
            let p = HashParams {
                use_sp_ratios: edit == 7,
                ..params()
            };
            let res = b.run(&p).unwrap();
            assert_eq!(res.failure[1], Failure::InvalidData as i64, "edit {edit}");
            assert_eq!(res.invalid_observation[1], i as i64);
            assert_eq!(res.event(1).invalid_observation, Some(i));
            assert_eq!(res.quality[1], b'F');
            if edit != 7 {
                assert_eq!(res.event(0), good.event(0));
                assert_eq!(res.event(2), good.event(2));
            }
        }
    }

    #[test]
    fn subsets_and_output_limits() {
        // Few, noisy polarities: many acceptable mechanisms.
        let mut d = data(2, 10, [10.0, 50.0, 0.0], 0);
        for k in [0, 3, 7] {
            d.polarity[k] = -d.polarity[k];
        }
        let p = HashParams {
            max_mechanisms: 50,
            max_output: 20,
            ..params()
        };
        let r = d.run(&p).unwrap().event(0);
        assert!(r.n_acceptable > 50);
        assert_eq!(r.acceptable.len(), 20);
        // Different seeds draw different subsets.
        let p2 = HashParams { seed: 99, ..p };
        let r2 = d.run(&p2).unwrap().event(0);
        assert_ne!(r.acceptable, r2.acceptable);
    }

    #[test]
    fn independent_of_thread_count() {
        let mut d = data(6, 16, [200.0, 30.0, 120.0], 4);
        d.polarity[2] = -d.polarity[2];
        for use_sp_ratios in [false, true] {
            let p = HashParams {
                use_sp_ratios,
                max_mechanisms: 40,
                ..params()
            };
            let run = |threads: usize| on_threads(threads, || d.run(&p)).unwrap();
            let one = run(1);
            assert_eq!(one, run(4));
            assert_eq!(one, run(3));
        }
    }

    #[test]
    fn stream_ids_make_events_independent_of_the_batch() {
        let d = data(3, 14, [200.0, 30.0, 120.0], 0);
        let stream = aview1(&[10i64, 11, 12]);
        let events = Events {
            offsets: d.offsets.view(),
            stream: Some(stream),
        };
        let all = focal_mechanisms(&d.observations(), &events, &d.given(), &params()).unwrap();
        // The last event alone, with its stream id.
        let s = ndarray::s![28..];
        let obs = Observations {
            azimuth: d.azimuth.slice(s),
            distance: d.distance.slice(s),
            polarity: d.polarity.slice(s),
            impulsive: d.impulsive.slice(s),
            log_sp_ratio: None,
        };
        let rays = RaySource::Given {
            takeoff: d.takeoff.slice(s),
            azimuth_sigma: d.azimuth_sigma.slice(s),
            takeoff_sigma: d.takeoff_sigma.slice(s),
        };
        let off = aview1(&[0i64, 14]);
        let one = |stream| {
            let ev = Events {
                offsets: off,
                stream,
            };
            focal_mechanisms(&obs, &ev, &rays, &params())
                .unwrap()
                .event(0)
        };
        let mut expect = all.event(2);
        expect.used = expect.used.iter().map(|i| i - 28).collect();
        assert_eq!(one(Some(aview1(&[12i64]))), expect);
        assert_ne!(one(None), expect);
        // Wrong number of stream ids.
        let bad = Events {
            offsets: d.offsets.view(),
            stream: Some(aview1(&[1i64])),
        };
        assert!(focal_mechanisms(&d.observations(), &bad, &d.given(), &params()).is_err());
    }

    #[test]
    fn strided_inputs_match_contiguous_ones() {
        let d = data(2, 12, [70.0, 40.0, -30.0], 0);
        // Interleave every array with junk and take every second element.
        let spread =
            |a: &Array1<f64>| -> Array1<f64> { a.iter().flat_map(|&x| [x, f64::NAN]).collect() };
        let (az2, dist2, to2) = (spread(&d.azimuth), spread(&d.distance), spread(&d.takeoff));
        let (sa2, st2) = (spread(&d.azimuth_sigma), spread(&d.takeoff_sigma));
        let pol2: Array1<i64> = d.polarity.iter().flat_map(|&x| [x, 7]).collect();
        let imp2: Array1<bool> = d.impulsive.iter().flat_map(|&x| [x, false]).collect();
        let st = ndarray::s![..;2];
        let obs = Observations {
            azimuth: az2.slice(st),
            distance: dist2.slice(st),
            polarity: pol2.slice(st),
            impulsive: imp2.slice(st),
            log_sp_ratio: None,
        };
        let rays = RaySource::Given {
            takeoff: to2.slice(st),
            azimuth_sigma: sa2.slice(st),
            takeoff_sigma: st2.slice(st),
        };
        let strided = focal_mechanisms(&obs, &d.events(), &rays, &params()).unwrap();
        assert_eq!(strided, d.run(&params()).unwrap());
    }

    #[test]
    fn legacy_hash_v12() {
        // A gap of 90.7 degrees: HASH truncates it to 90 and accepts it.
        let mut d = data(1, 16, [30.0, 50.0, 60.0], 0);
        for k in 0..16 {
            d.azimuth[k] = [0.0, 90.7, 180.0, 270.0][k % 4] + (k / 4) as f64 * 0.1;
        }
        let p = HashParams {
            max_azimuthal_gap: 90.0,
            ..params()
        };
        let fixed = d.run(&p).unwrap();
        let legacy = d
            .run(&HashParams {
                legacy_hash_v12: true,
                ..p.clone()
            })
            .unwrap();
        assert_eq!(fixed.failure[0], Failure::LargeGap as i64);
        assert!(fixed.azimuthal_gap[0] > 90.0);
        assert_eq!(legacy.failure[0], 0);
        assert_eq!(legacy.azimuthal_gap[0], 90.0);
        // The legacy misfit is GET_MISF's, at the legacy solution.
        let r = legacy.event(0);
        let m = r.mechanisms[0];
        let pol: Array1<i64> = r.used.iter().map(|&i| d.polarity[i]).collect();
        let imp: Array1<bool> = r.used.iter().map(|&i| d.impulsive[i]).collect();
        let (az, to) = (
            Array1::from(r.azimuth.clone()),
            r.takeoff.iter().map(|t| 180.0 - t).collect::<Array1<f64>>(),
        );
        let v12 = crate::misfit::polarity_misfit(
            az.view(),
            to.view(),
            pol.view(),
            imp.view(),
            [m.strike, m.dip, m.rake],
            true,
        )
        .unwrap();
        assert_eq!(m.misfit_fraction, v12.misfit_fraction);
        assert_eq!(m.station_distribution_ratio, v12.station_distribution_ratio);
        // With S/P ratios the legacy misfit is GET_MISF_AMP's.
        let d = data(1, 24, [30.0, 50.0, 60.0], 3);
        let p = HashParams {
            use_sp_ratios: true,
            legacy_hash_v12: true,
            ..params()
        };
        let r = d.run(&p).unwrap().event(0);
        let m = r.mechanisms[0];
        let pol: Array1<i64> = r.used.iter().map(|&i| d.polarity[i]).collect();
        let sp: Array1<f64> = r.used.iter().map(|&i| d.log_sp_ratio[i]).collect();
        let (az, to) = (
            Array1::from(r.azimuth.clone()),
            r.takeoff.iter().map(|t| 180.0 - t).collect::<Array1<f64>>(),
        );
        let v12 = crate::misfit::amplitude_misfit(
            az.view(),
            to.view(),
            pol.view(),
            sp.view(),
            [m.strike, m.dip, m.rake],
            true,
        )
        .unwrap();
        assert_eq!(m.sp_misfit, v12.sp_misfit);
    }

    #[test]
    fn grades() {
        assert_eq!(grade_polarities(0.9, 20.0, 0.1, 0.6), Quality::A);
        assert_eq!(grade_polarities(0.9, 20.0, 0.1, 0.45), Quality::B);
        assert_eq!(grade_polarities(0.55, 40.0, 0.25, 0.35), Quality::C);
        assert_eq!(grade_polarities(0.55, 40.0, 0.35, 0.35), Quality::D);
        // Boundaries of hash_driver2: prob strictly above, the others
        // inclusive.
        assert_eq!(grade_polarities(0.8, 25.0, 0.15, 0.5), Quality::B);
        assert_eq!(grade_polarities(0.81, 25.0, 0.15, 0.5), Quality::A);
        assert_eq!(grade_polarities(0.81, 25.01, 0.15, 0.5), Quality::B);
        assert_eq!(grade_polarities(0.61, 35.0, 0.2, 0.4), Quality::B);
        assert_eq!(grade_polarities(0.6, 35.0, 0.2, 0.4), Quality::C);
        assert_eq!(grade_polarities(0.61, 35.0, 0.21, 0.4), Quality::C);
        assert_eq!(grade_polarities(0.51, 45.0, 0.3, 0.3), Quality::C);
        assert_eq!(grade_polarities(0.51, 45.0, 0.3, 0.29), Quality::D);
        // hash_driver3.
        assert_eq!(grade_with_ratios(0.81, 25.0), Quality::A);
        assert_eq!(grade_with_ratios(0.81, 25.01), Quality::B);
        assert_eq!(grade_with_ratios(0.61, 35.0), Quality::B);
        assert_eq!(grade_with_ratios(0.6, 35.0), Quality::C);
        assert_eq!(grade_with_ratios(0.61, 35.01), Quality::C);
        assert_eq!(grade_with_ratios(0.51, 45.0), Quality::C);
        assert_eq!(grade_with_ratios(0.5, 45.0), Quality::D);
        assert_eq!(grade_with_ratios(0.51, 45.01), Quality::D);
        let codes: String = [Quality::A, Quality::B, Quality::C, Quality::D]
            .iter()
            .map(|q| q.code())
            .collect();
        assert_eq!(codes, "ABCD");
    }

    #[test]
    fn event_and_output_counts_are_bounded() {
        // Offsets broadcast from one value describe many empty events in a
        // few bytes; they are rejected before anything is allocated.
        let zero = aview1(&[0i64]);
        let many = zero.broadcast(MAX_EVENTS + 2).unwrap();
        let none = Array1::<f64>::zeros(0);
        let (pol, imp) = (Array1::<i64>::zeros(0), Array1::<bool>::from_elem(0, true));
        let obs = Observations {
            azimuth: none.view(),
            distance: none.view(),
            polarity: pol.view(),
            impulsive: imp.view(),
            log_sp_ratio: None,
        };
        let rays = RaySource::Given {
            takeoff: none.view(),
            azimuth_sigma: none.view(),
            takeoff_sigma: none.view(),
        };
        let ev = Events {
            offsets: many,
            stream: None,
        };
        let err = focal_mechanisms(&obs, &ev, &rays, &params()).unwrap_err();
        assert!(matches!(
            err,
            HashError::Check(e) if e.kind == Kind::TooLarge
        ));
        // Acceptable-mechanism rows: events times max_output (at most the
        // grid size) is checked before the search.
        let grid = RotationGrid::new(params().grid_spacing).unwrap();
        let n = MAX_OUTPUT_ROWS / grid.len() + 1;
        let d = data(n, 1, [10.0, 50.0, 0.0], 0);
        let p = HashParams {
            min_observations: 1,
            max_output: usize::MAX,
            ..params()
        };
        let err = d.run(&p).unwrap_err();
        assert!(matches!(
            err,
            HashError::Check(e) if e.name == "max_output"
        ));
        let p = HashParams {
            max_output: 0,
            n_trials: 1,
            max_mechanisms: 1,
            ..p
        };
        assert!(d.run(&p).is_ok());
    }

    #[test]
    fn invalid_input() {
        let d = data(2, 10, [10.0, 50.0, 0.0], 0);
        let ok = params();
        assert!(d.run(&ok).is_ok());
        for bad in [
            HashParams {
                bad_fraction: -0.1,
                ..ok.clone()
            },
            HashParams {
                bad_fraction: 1e30,
                ..ok.clone()
            },
            HashParams {
                sp_noise: f64::NAN,
                ..ok.clone()
            },
            HashParams {
                cutoff_angle: f64::INFINITY,
                ..ok.clone()
            },
            HashParams {
                min_multiple_probability: f64::NAN,
                ..ok.clone()
            },
            HashParams {
                max_takeoff_gap: f64::NAN,
                ..ok.clone()
            },
            HashParams {
                n_trials: 0,
                ..ok.clone()
            },
            HashParams {
                n_trials: usize::MAX,
                ..ok.clone()
            },
            // 10 observations per event: 10 x 2^21 rays is too many.
            HashParams {
                n_trials: 1 << 21,
                ..ok.clone()
            },
            HashParams {
                max_mechanisms: 0,
                ..ok.clone()
            },
            HashParams {
                grid_spacing: 0.1,
                ..ok.clone()
            },
        ] {
            assert!(d.run(&bad).is_err(), "{bad:?}");
        }
        let sp = HashParams {
            use_sp_ratios: true,
            ..ok.clone()
        };
        let mut no_sp = d.observations();
        no_sp.log_sp_ratio = None;
        assert!(focal_mechanisms(&no_sp, &d.events(), &d.given(), &sp).is_err());
        assert!(focal_mechanisms(&no_sp, &d.events(), &d.given(), &ok).is_ok());
        for edit in 0..13 {
            let mut b = d.clone();
            match edit {
                0 => b.offsets[2] = 19,
                1 => b.offsets[0] = 1,
                // decreasing, with consistent lengths elsewhere
                2 => b.offsets = Array1::from(vec![0, 12, 10, 20]),
                3 => b.offsets = Array1::from(vec![]),
                4 => b.takeoff = b.takeoff.slice(ndarray::s![1..]).to_owned(),
                5 => b.azimuth_sigma = Array1::zeros(3),
                6 => b.takeoff_sigma = Array1::zeros(3),
                7 => b.distance = Array1::zeros(3),
                8 => b.polarity = Array1::zeros(3),
                9 => b.impulsive = Array1::from_elem(3, true),
                10 => b.log_sp_ratio = Array1::zeros(3),
                11 => b.offsets[1] = -1,
                _ => b.azimuth = Array1::zeros(3),
            }
            let err = b.run(&ok).unwrap_err();
            if edit == 2 {
                assert_eq!(
                    err.to_string(),
                    "offsets[2]: must not decrease from 12, got 10"
                );
            }
        }
        // Tables: at least one, and one depth per event.
        assert!(focal_mechanisms(&d.observations(), &d.events(), &d.tables(&[]), &ok).is_err());
        let [t, _] = socal_tables();
        let tables = [&t];
        let mut b = d.clone();
        b.depth = Array1::zeros(1);
        assert!(focal_mechanisms(&b.observations(), &b.events(), &b.tables(&tables), &ok).is_err());
        let mut b = d.clone();
        b.depth_sigma = Array1::zeros(3);
        assert!(focal_mechanisms(&b.observations(), &b.events(), &b.tables(&tables), &ok).is_err());
    }

    #[test]
    fn no_events() {
        let d = data(0, 0, [0.0, 45.0, 0.0], 0);
        let res = d.run(&params()).unwrap();
        assert!(res.is_empty());
        // Events without observations fail.
        let d = Data {
            offsets: Array1::from(vec![0, 0, 0]),
            ..d
        };
        let res = d.run(&params()).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res.event(1).failure, Some(Failure::TooFewObservations));
        assert_eq!((res.azimuthal_gap[1], res.takeoff_gap[1]), (360.0, 90.0));
    }
}
