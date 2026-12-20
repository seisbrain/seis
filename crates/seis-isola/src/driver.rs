//! The whole inversion of one event: processing, the data covariance and
//! its iterations, the grid search, the best solution and its
//! uncertainty.

use ndarray::{
    Array2, Array3, ArrayView1, ArrayView2, ArrayView3, ArrayView4, ArrayView5, Axis, s,
};
use rayon::prelude::*;
use seis_waveform::butterworth::Filter;

use crate::basis::{double_couple, tensor, tensor_covariance};
use crate::covariance::dot as dotv;
use crate::covariance::{self, Kind, Operator};
use crate::error::{IsolaError, Result};
use crate::linalg::{cholesky, solve};
use crate::search::{Blocks, Cell, Event, Mode, Scoring, Sums, cell, check_point, synthetic};
use crate::signal::{Motion, process, station_filter};
use crate::uncertainty::{Candidate, allocate, bootstrap_weights, pack, rank, sample};

/// Largest number of trial sources times time shifts.
pub const MAX_CELLS: usize = 2_000_000;
/// Largest number of time shifts.
pub const MAX_SHIFTS: usize = 100_000;
/// Largest number of posterior samples.
pub const MAX_SAMPLES: usize = 10_000_000;
/// Largest number of bootstrap replicates.
pub const MAX_BOOTSTRAP: usize = 100_000;
/// Largest number of bootstrap solutions kept in all.
pub const MAX_KEPT: usize = 20_000_000;
/// Largest record (samples).
pub const MAX_RECORD: usize = 1 << 20;
/// ISOLA's correlation length of `exponential` (samples).
pub const CORRELATION_SAMPLES: f64 = 100.0;
/// ISOLA's moving window of `nonstationary` (samples).
pub const WINDOW_SAMPLES: usize = 301;

/// The parameters (`None` takes the documented default).
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// The constraint on the tensor.
    pub mode: Mode,
    /// Strike, dip, rake (degrees) of the `Fixed` mode.
    pub mechanism: Vec<f64>,
    /// Ground motion of data and elementary seismograms.
    pub motion: Motion,
    /// The first time shift of the centroid from the records' start (s).
    pub time_shift_min: f64,
    /// The last time shift (s).
    pub time_shift_max: f64,
    /// The step of the shifts (s); one sample if `None`. Shifts are
    /// rounded to whole samples.
    pub time_shift_step: Option<f64>,
    /// The data covariance.
    pub covariance: Kind,
    /// `sigma^2` (m², per sample) of `Kind::None`, for the posterior; if
    /// `None`, the
    /// square of the largest filtered displacement of the farthest used
    /// station (ISOLA's guide), or of the weakest without distances.
    pub data_variance: Option<f64>,
    /// Correlation time of `exponential` (s); 100 samples if `None`.
    pub correlation_time: Option<f64>,
    /// Moving window of `nonstationary` (s); 301 samples if `None`.
    pub moving_window: Option<f64>,
    /// Diagonal loading of `Cd` as a fraction of the station's largest
    /// variance (ISOLA's 1/100).
    pub regularization: f64,
    /// Inversions with a covariance from the previous residual.
    pub covariance_iterations: usize,
    /// Posterior samples (full and deviatoric modes).
    pub n_samples: usize,
    /// Bayesian-bootstrap replicates.
    pub n_bootstrap: usize,
    /// Solutions kept per replicate, by correlation.
    pub n_best: usize,
    /// Repeat the search without each station.
    pub jackknife: bool,
    /// Seed of the random streams.
    pub seed: u64,
    /// ISOLA's unshifted Gram matrix for every shift, with a covariance
    /// its fit of the plain data (correlation, double-couple and fixed
    /// solutions), and its `dt` in the posterior's misfit and `Cm`.
    pub legacy_isola: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mode: Mode::Deviatoric,
            mechanism: Vec::new(),
            motion: Motion::Velocity,
            time_shift_min: -10.0,
            time_shift_max: 10.0,
            time_shift_step: None,
            covariance: Kind::None,
            data_variance: None,
            correlation_time: None,
            moving_window: None,
            regularization: 0.01,
            covariance_iterations: 1,
            n_samples: 3000,
            n_bootstrap: 100,
            n_best: 1,
            jackknife: false,
            seed: 0,
            legacy_isola: false,
        }
    }
}

impl Params {
    /// Check the parameters that do not depend on the records.
    pub fn validate(&self) -> Result<()> {
        if self.mode == Mode::Fixed
            && (self.mechanism.len() != 3 || !self.mechanism.iter().all(|v| v.is_finite()))
        {
            return Err(IsolaError::invalid(
                "the fixed mode needs a mechanism of strike, dip and rake (degrees)",
            ));
        }
        let positive = |name: &str, v: Option<f64>| match v {
            Some(x) if !(x.is_finite() && x > 0.0) => Err(IsolaError::invalid(format!(
                "{name} must be positive, not {x}"
            ))),
            _ => Ok(()),
        };
        positive("data_variance", self.data_variance)?;
        positive("correlation_time", self.correlation_time)?;
        positive("moving_window", self.moving_window)?;
        if !(self.regularization.is_finite() && self.regularization >= 0.0) {
            return Err(IsolaError::invalid(format!(
                "regularization must be non-negative, not {}",
                self.regularization
            )));
        }
        if self.covariance.from_residual() && self.covariance_iterations == 0 {
            return Err(IsolaError::invalid(
                "a covariance from residuals needs covariance_iterations of at least 1",
            ));
        }
        if self.n_samples > MAX_SAMPLES || self.n_bootstrap > MAX_BOOTSTRAP || self.n_best == 0 {
            return Err(IsolaError::invalid(format!(
                "n_samples must be at most {MAX_SAMPLES}, n_bootstrap at most {MAX_BOOTSTRAP} \
             and n_best at least 1"
            )));
        }
        if !(self.time_shift_min.is_finite() && self.time_shift_max.is_finite())
            || self.time_shift_max < self.time_shift_min
        {
            return Err(IsolaError::invalid(format!(
                "time_shift_min ({}) and time_shift_max ({}) must be finite and ordered",
                self.time_shift_min, self.time_shift_max
            )));
        }
        if let Some(step) = self.time_shift_step
            && !(step.is_finite() && step > 0.0)
        {
            return Err(IsolaError::invalid(format!(
                "time_shift_step must be positive, not {step}"
            )));
        }
        Ok(())
    }
}

/// The event's records.
#[derive(Debug, Clone, Copy)]
pub struct Inputs<'a> {
    /// (station, component, time): the records, starting at the time of
    /// the elementary seismograms' origin.
    pub data: ArrayView3<'a, f64>,
    /// (station, component) weights, zero for unused components.
    pub weights: ArrayView2<'a, f64>,
    /// Per station (Hz).
    pub freq_min: ArrayView1<'a, f64>,
    /// Per station (Hz).
    pub freq_max: ArrayView1<'a, f64>,
    /// Per station epicentral distance (m), for the default data variance.
    pub distance: Option<ArrayView1<'a, f64>>,
    /// (station, component, time): noise before the event for
    /// `Kind::Noise`.
    pub noise: Option<ArrayView3<'a, f64>>,
    /// Hz.
    pub sampling_rate: f64,
}

/// The elementary seismograms of the trial sources, delivered in chunks.
pub trait Elementary {
    /// Number of trial sources.
    fn n_points(&self) -> usize;
    /// Trial sources per chunk.
    fn chunk_points(&self) -> usize;
    /// Call `f` with the element seismograms (trial source, station,
    /// component, element `Mrr..Mtp`, time) of trial sources
    /// `start..stop`, 1 N·m each.
    fn chunk(
        &mut self,
        start: usize,
        stop: usize,
        f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> Result<()> + Send),
    ) -> Result<()>;
}

/// Elementary seismograms in one array.
pub struct Arrays<'a>(pub ArrayView5<'a, f64>);

impl Elementary for Arrays<'_> {
    fn n_points(&self) -> usize {
        self.0.shape()[0]
    }
    fn chunk_points(&self) -> usize {
        self.n_points().max(1)
    }
    fn chunk(
        &mut self,
        start: usize,
        stop: usize,
        f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> Result<()> + Send),
    ) -> Result<()> {
        f(self.0.slice(s![start..stop, .., .., .., ..]))
    }
}

/// Solutions of replicates, one row each.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Replicates {
    /// Replicate (bootstrap) or left-out station (jackknife).
    pub replicate: Vec<usize>,
    /// Trial source.
    pub point: Vec<usize>,
    /// Time shift index.
    pub shift: Vec<usize>,
    /// Tensors (N·m, QuakeML's order).
    pub tensor: Vec<[f64; 6]>,
    /// Correlation.
    pub correlation: Vec<f64>,
    /// Variance reduction.
    pub variance_reduction: Vec<f64>,
}

impl Replicates {
    fn push(&mut self, r: usize, c: &Candidate) {
        self.replicate.push(r);
        self.point.push(c.point);
        self.shift.push(c.shift);
        self.tensor.push(tensor(&c.a));
        self.correlation.push(c.correlation);
        self.variance_reduction.push(c.variance_reduction);
    }
}

/// The result.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The time shifts (s).
    pub shifts: Vec<f64>,
    /// (point, shift, 6): ISOLA's coefficients.
    pub coefficients: Array3<f64>,
    /// (point, shift, 6): tensors (N·m, QuakeML's order).
    pub tensor: Array3<f64>,
    /// (point, shift).
    pub correlation: Array2<f64>,
    /// (point, shift).
    pub variance_reduction: Array2<f64>,
    /// (point, shift).
    pub condition_number: Array2<f64>,
    /// (point, shift): the double-couple constraint was accepted.
    pub constrained: Array2<bool>,
    /// (point, shift): posterior probability (NaN unless full or
    /// deviatoric).
    pub probability: Array2<f64>,
    /// Per point: the shift of highest correlation.
    pub point_shift: Vec<usize>,
    /// The best trial source.
    pub best_point: usize,
    /// Its shift index.
    pub best_shift: usize,
    /// Variance reduction of the best solution weighted by `Cd^-1`
    /// (`1 - r^T Cd^-1 r / d^T Cd^-1 d`).
    pub variance_reduction_cd: f64,
    /// (6, 6): covariance of the best tensor (QuakeML's order,
    /// `sigma^2 (G^T Cd^-1 G)^-1`; ISOLA's, over `dt`, with
    /// `legacy_isola`); NaN unless full or deviatoric.
    pub model_covariance: Array2<f64>,
    /// (station, component, time): the processed data (filtered
    /// displacement).
    pub data: Array3<f64>,
    /// (station, component, time): the synthetic of the best solution.
    pub synthetic: Array3<f64>,
    /// (station, component): `1 - |d - s|^2 / |d|^2`, NaN without data.
    pub station_variance_reduction: Array2<f64>,
    /// `sigma^2` of `Kind::None` (m²); NaN for other covariances.
    pub data_variance: f64,
    /// Searches run (covariance iterations plus one).
    pub passes: usize,
    /// Posterior samples: cell (point, shift) and tensor.
    pub samples: Replicates,
    /// Bootstrap solutions.
    pub bootstrap: Replicates,
    /// Jackknife solutions.
    pub jackknife: Replicates,
}

/// What a point contributes to a pass.
struct PointOut {
    cells: Vec<Cell>,
    log_weight: Vec<f64>,
    factors: Vec<[f64; 21]>,
    boot: Vec<Vec<Candidate>>,
    jack: Vec<Option<Candidate>>,
}

/// The extra work of the final pass.
struct Extras<'a> {
    scoring: Scoring,
    keep_factors: bool,
    boot: &'a [Vec<f64>],
    n_best: usize,
    jack: &'a [(usize, Vec<f64>)],
}

fn best_by_correlation(cells: impl Iterator<Item = (usize, usize, Cell)>) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    for (point, shift, c) in cells {
        if c.valid() && best.is_none_or(|b| c.correlation > b.correlation) {
            best = Some(Candidate {
                point,
                shift,
                a: c.a,
                correlation: c.correlation,
                variance_reduction: c.variance_reduction,
            });
        }
    }
    best
}

fn search_point(ev: &Event<'_>, g: ArrayView4<'_, f64>, point: usize, x: &Extras<'_>) -> PointOut {
    let w = ev.elementary(g, true);
    let blocks = Blocks::new(ev, &w);
    let sums = Sums::new(ev, &blocks, None);
    let nt = ev.shifts.len();
    let mut cells = Vec::with_capacity(nt);
    let mut log_weight = Vec::new();
    let mut factors = Vec::new();
    for t in 0..nt {
        let (c, post) = cell(ev, &sums, t, x.scoring);
        cells.push(c);
        if x.scoring.posterior.is_some() {
            log_weight.push(post.map_or(f64::NEG_INFINITY, |p| p.log_weight));
            if x.keep_factors {
                factors.push(post.map_or([0.0; 21], |p| pack(&p.l)));
            }
        }
    }
    let quiet = Scoring {
        condition_number: false,
        posterior: None,
    };
    let solve_all = |u: &[f64]| {
        let sums = Sums::new(ev, &blocks, Some(u));
        (0..nt)
            .map(move |t| (t, cell(ev, &sums, t, quiet).0))
            .collect::<Vec<_>>()
    };
    let boot = x
        .boot
        .iter()
        .map(|u| {
            let mut c: Vec<Candidate> = solve_all(u)
                .into_iter()
                .filter(|(_, c)| c.valid())
                .map(|(t, c)| Candidate {
                    point,
                    shift: t,
                    a: c.a,
                    correlation: c.correlation,
                    variance_reduction: c.variance_reduction,
                })
                .collect();
            rank(&mut c);
            c.truncate(x.n_best);
            c.shrink_to_fit();
            c
        })
        .collect();
    let jack = x
        .jack
        .iter()
        .map(|(_, u)| best_by_correlation(solve_all(u).into_iter().map(|(t, c)| (point, t, c))))
        .collect();
    PointOut {
        cells,
        log_weight,
        factors,
        boot,
        jack,
    }
}

fn pass(ev: &Event<'_>, source: &mut dyn Elementary, x: &Extras<'_>) -> Result<Vec<PointOut>> {
    let np = source.n_points();
    let step = source.chunk_points().max(1);
    let ns = ev.n_stations();
    let n = ev.n;
    let mut out: Vec<PointOut> = Vec::with_capacity(np);
    let mut start = 0;
    while start < np {
        let stop = (start + step).min(np);
        source.chunk(start, stop, &mut |view: ArrayView5<'_, f64>| {
            if view.shape()[0] != stop - start {
                return Err(IsolaError::invalid(format!(
                    "a chunk of trial sources {start}..{stop} has {} of them",
                    view.shape()[0]
                )));
            }
            for i in 0..stop - start {
                check_point(&view.index_axis(Axis(0), i), ns, n, start + i)?;
            }
            let chunk: Vec<PointOut> = (0..stop - start)
                .into_par_iter()
                .map(|i| search_point(ev, view.index_axis(Axis(0), i), start + i, x))
                .collect();
            out.extend(chunk);
            Ok(())
        })?;
        start = stop;
    }
    Ok(out)
}

/// The unweighted elementary seismograms of one trial source.
fn fetch(
    ev: &Event<'_>,
    source: &mut dyn Elementary,
    point: usize,
) -> Result<Vec<[[Vec<f64>; 6]; 3]>> {
    let mut g = Vec::new();
    let (ns, n) = (ev.n_stations(), ev.n);
    source.chunk(point, point + 1, &mut |view: ArrayView5<'_, f64>| {
        if view.shape()[0] != 1 {
            return Err(IsolaError::invalid(format!(
                "trial source {point} was asked for and {} delivered",
                view.shape()[0]
            )));
        }
        let one = view.index_axis(Axis(0), 0);
        check_point(&one, ns, n, point)?;
        g = ev.elementary(one, false);
        Ok(())
    })?;
    Ok(g)
}

fn residual(data: &[[Vec<f64>; 3]], syn: &[[Vec<f64>; 3]]) -> Vec<[Vec<f64>; 3]> {
    data.iter()
        .zip(syn)
        .map(|(d, s)| std::array::from_fn(|c| d[c].iter().zip(&s[c]).map(|(x, y)| x - y).collect()))
        .collect()
}

fn time_shifts(p: &Params, dt: f64, n: usize) -> Result<Vec<i64>> {
    // finite, ordered and a positive step (Params::validate)
    let step = p
        .time_shift_step
        .map_or(1, |s| ((s / dt).round() as i64).max(1));
    let lo = (p.time_shift_min / dt).round();
    let hi = (p.time_shift_max / dt).round();
    if lo.abs() >= n as f64 || hi.abs() >= n as f64 {
        return Err(IsolaError::invalid(format!(
            "time shifts must be shorter than the records ({} s)",
            n as f64 * dt
        )));
    }
    let (lo, hi) = (lo as i64, hi as i64);
    let count = ((hi - lo) / step + 1) as usize;
    if count > MAX_SHIFTS {
        return Err(IsolaError::TooLarge(format!(
            "{count} time shifts are more than {MAX_SHIFTS}; use a larger step"
        )));
    }
    Ok((0..count as i64).map(|i| lo + i * step).collect())
}

fn check_inputs(inp: &Inputs<'_>, p: &Params) -> Result<(usize, usize)> {
    let sh = inp.data.shape();
    let (ns, n) = (sh[0], sh[2]);
    if sh[1] != 3 || ns == 0 || !(2..=MAX_RECORD).contains(&n) {
        return Err(IsolaError::invalid(format!(
            "data must be (station, 3, time) with stations and 2 to {MAX_RECORD} samples, not {sh:?}"
        )));
    }
    if !inp.data.iter().all(|v| v.is_finite()) {
        return Err(IsolaError::invalid("data must be finite"));
    }
    if inp.weights.shape() != [ns, 3] {
        return Err(IsolaError::invalid(format!(
            "weights must be (station, 3) = ({ns}, 3), not {:?}",
            inp.weights.shape()
        )));
    }
    if !inp.weights.iter().all(|w| w.is_finite() && *w >= 0.0) {
        return Err(IsolaError::invalid(
            "weights must be finite and non-negative",
        ));
    }
    for (name, a) in [("freqmin", &inp.freq_min), ("freqmax", &inp.freq_max)] {
        if a.len() != ns {
            return Err(IsolaError::invalid(format!(
                "{name} must have one value per station ({ns}), not {}",
                a.len()
            )));
        }
    }
    if let Some(d) = &inp.distance
        && (d.len() != ns || !d.iter().all(|v| v.is_finite() && *v >= 0.0))
    {
        return Err(IsolaError::invalid(format!(
            "distance must be {ns} finite non-negative values"
        )));
    }
    if !(inp.sampling_rate.is_finite() && inp.sampling_rate > 0.0) {
        return Err(IsolaError::invalid(format!(
            "sampling_rate must be positive, not {}",
            inp.sampling_rate
        )));
    }
    p.validate()?;
    match (p.covariance, &inp.noise) {
        (Kind::Noise, None) => {
            return Err(IsolaError::invalid(
                "the noise covariance needs noise records",
            ));
        }
        (Kind::Noise, Some(z)) => {
            let zs = z.shape();
            if zs[0] != ns || zs[1] != 3 || zs[2] < 2 || !z.iter().all(|v| v.is_finite()) {
                return Err(IsolaError::invalid(format!(
                    "noise must be finite (station, 3, time) with {ns} stations and 2 or more \
                     samples, not {zs:?}"
                )));
            }
        }
        _ => {}
    }
    Ok((ns, n))
}

/// The data variance of `Kind::None` by ISOLA's guide.
fn default_variance(
    data: &[[Vec<f64>; 3]],
    used: &[[bool; 3]],
    distance: Option<ArrayView1<'_, f64>>,
) -> f64 {
    let peak = |s: usize| {
        (0..3)
            .filter(|&c| used[s][c])
            .flat_map(|c| data[s][c].iter())
            .fold(0.0f64, |m, v| m.max(v.abs()))
    };
    let stations: Vec<usize> = (0..data.len())
        .filter(|&s| used[s].iter().any(|u| *u))
        .collect();
    let pick = match distance {
        Some(d) => stations
            .iter()
            .copied()
            .fold(stations[0], |b, s| if d[s] > d[b] { s } else { b }),
        None => stations
            .iter()
            .copied()
            .fold(stations[0], |b, s| if peak(s) < peak(b) { s } else { b }),
    };
    let a = peak(pick);
    a * a
}

/// Invert one event.
pub fn run(inp: &Inputs<'_>, source: &mut dyn Elementary, p: &Params) -> Result<Output> {
    let (ns, n) = check_inputs(inp, p)?;
    let dt = 1.0 / inp.sampling_rate;
    let shifts = time_shifts(p, dt, n)?;
    let np = source.n_points();
    let nt = shifts.len();
    if np == 0 {
        return Err(IsolaError::invalid("there are no trial sources"));
    }
    let cells = np.saturating_mul(nt);
    if cells > MAX_CELLS {
        return Err(IsolaError::TooLarge(format!(
            "{np} trial sources times {nt} time shifts are more than {MAX_CELLS}"
        )));
    }
    let kept = p
        .n_bootstrap
        .saturating_mul(np)
        .saturating_mul(p.n_best.min(nt));
    if kept > MAX_KEPT {
        return Err(IsolaError::TooLarge(format!(
            "the bootstrap would keep {kept} solutions, more than {MAX_KEPT}"
        )));
    }
    let filters: Vec<Option<Filter>> = (0..ns)
        .map(|s| station_filter(inp.freq_min[s], inp.freq_max[s], inp.sampling_rate, n))
        .collect::<Result<_>>()?;
    let weights: Vec<[f64; 3]> = (0..ns)
        .map(|s| std::array::from_fn(|c| inp.weights[[s, c]]))
        .collect();
    let used: Vec<[bool; 3]> = weights.iter().map(|w| w.map(|v| v > 0.0)).collect();
    let processed = |rec: ArrayView3<'_, f64>| -> Vec<[Vec<f64>; 3]> {
        (0..ns)
            .map(|s| {
                std::array::from_fn(|c| {
                    let mut x = rec.slice(s![s, c, ..]).to_vec();
                    process(&mut x, filters[s].as_ref(), p.motion, dt);
                    x
                })
            })
            .collect()
    };
    let data = processed(inp.data);
    let signal =
        (0..ns).any(|s| (0..3).any(|c| used[s][c] && data[s][c].iter().any(|v| *v != 0.0)));
    if !signal {
        return Err(IsolaError::invalid(
            "no used component has a signal (all weights zero or all data zero)",
        ));
    }
    let fixed = if p.mode == Mode::Fixed {
        double_couple(p.mechanism[0], p.mechanism[1], p.mechanism[2], 1.0)
    } else {
        [0.0; 6]
    };
    let settings = covariance::Settings {
        kind: p.covariance,
        correlation_samples: p.correlation_time.map_or(CORRELATION_SAMPLES, |t| t / dt),
        window_samples: p
            .moving_window
            .map_or(WINDOW_SAMPLES, |w| ((w / dt).round() as usize).max(1)),
        regularization: p.regularization,
        taper: !p.legacy_isola,
    };
    let identity = vec![[Operator::Identity, Operator::Identity, Operator::Identity]; ns];
    let mut ops = match (p.covariance, inp.noise) {
        (Kind::Noise, Some(z)) => covariance::stations(&settings, &processed(z), &used, n)?,
        _ => identity,
    };
    let passes = if p.covariance.from_residual() {
        p.covariance_iterations + 1
    } else {
        1
    };
    let full_or_dev = matches!(p.mode, Mode::Full | Mode::Deviatoric);
    let variance = if p.covariance == Kind::None {
        p.data_variance
            .unwrap_or_else(|| default_variance(&data, &used, inp.distance))
    } else {
        f64::NAN
    };
    let noise = if p.covariance == Kind::None {
        variance
    } else {
        1.0
    };
    let posterior = full_or_dev && noise > 0.0;
    // replicate weights
    let station_used: Vec<bool> = used.iter().map(|u| u.iter().any(|v| *v)).collect();
    let boot: Vec<Vec<f64>> = (0..p.n_bootstrap as u64)
        .map(|r| bootstrap_weights(p.seed, r, &station_used))
        .collect();
    let n_used = station_used.iter().filter(|u| **u).count();
    let jack: Vec<(usize, Vec<f64>)> = if p.jackknife && n_used > 1 {
        (0..ns)
            .filter(|&s| station_used[s])
            .map(|s| {
                let mut u = vec![1.0; ns];
                u[s] = 0.0;
                (s, u)
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut done = 0;
    loop {
        done += 1;
        let last = done == passes;
        let ev = Event::new(
            &data,
            dt,
            &shifts,
            &filters,
            p.motion,
            &weights,
            p.mode,
            fixed,
            !p.legacy_isola,
            p.legacy_isola,
            &ops,
        );
        let none: [Vec<f64>; 0] = [];
        let extras = Extras {
            scoring: Scoring {
                condition_number: last,
                posterior: (last && posterior).then_some(noise),
            },
            keep_factors: last && posterior && p.n_samples > 0,
            boot: if last { &boot } else { &none },
            n_best: p.n_best,
            jack: if last { &jack } else { &[] },
        };
        let outs = pass(&ev, source, &extras)?;
        let best = best_by_correlation(
            outs.iter()
                .enumerate()
                .flat_map(|(i, o)| o.cells.iter().enumerate().map(move |(t, c)| (i, t, *c))),
        )
        .ok_or_else(|| IsolaError::invalid("no trial source and time shift gives a solution"))?;
        let g = fetch(&ev, source, best.point)?;
        let syn = synthetic(&g, &best.a, shifts[best.shift], n);
        if !last {
            let res = residual(&data, &syn);
            ops = covariance::stations(&settings, &res, &used, n)?;
            continue;
        }
        return Ok(finish(
            &ev, &data, p, outs, best, &g, &syn, &shifts, np, done, variance, noise, posterior,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    ev: &Event<'_>,
    data: &[[Vec<f64>; 3]],
    p: &Params,
    outs: Vec<PointOut>,
    best: Candidate,
    g: &[[[Vec<f64>; 6]; 3]],
    syn: &[[Vec<f64>; 3]],
    shifts: &[i64],
    np: usize,
    passes: usize,
    variance: f64,
    noise: f64,
    posterior: bool,
) -> Output {
    let (ns, n, nt) = (ev.n_stations(), ev.n, shifts.len());
    let mut coefficients = Array3::from_elem((np, nt, 6), f64::NAN);
    let mut tens = Array3::from_elem((np, nt, 6), f64::NAN);
    let mut correlation = Array2::from_elem((np, nt), f64::NAN);
    let mut vr = Array2::from_elem((np, nt), f64::NAN);
    let mut cn = Array2::from_elem((np, nt), f64::NAN);
    let mut constrained = Array2::from_elem((np, nt), false);
    let mut point_shift = Vec::with_capacity(np);
    for (i, o) in outs.iter().enumerate() {
        for (t, c) in o.cells.iter().enumerate() {
            if c.valid() {
                let m = tensor(&c.a);
                for k in 0..6 {
                    coefficients[[i, t, k]] = c.a[k];
                    tens[[i, t, k]] = m[k];
                }
            }
            correlation[[i, t]] = c.correlation;
            vr[[i, t]] = c.variance_reduction;
            cn[[i, t]] = c.condition_number;
            constrained[[i, t]] = c.constrained;
        }
        let b = best_by_correlation(o.cells.iter().enumerate().map(|(t, c)| (i, t, *c)));
        point_shift.push(b.map_or(0, |b| b.shift));
    }
    // posterior
    let k = p.mode.n_coefficients();
    let scale = noise / ev.interval();
    let mut probability = Array2::from_elem((np, nt), f64::NAN);
    let mut samples = Replicates::default();
    if posterior {
        let lw: Vec<f64> = outs
            .iter()
            .flat_map(|o| o.log_weight.iter().copied())
            .collect();
        if let Some((counts, prob)) = allocate(&lw, p.n_samples, p.seed) {
            for (i, v) in prob.iter().enumerate() {
                probability[[i / nt, i % nt]] = *v;
            }
            if p.n_samples > 0 {
                let a: Vec<[f64; 6]> = outs
                    .iter()
                    .flat_map(|o| o.cells.iter().map(|c| c.a))
                    .collect();
                let factors: Vec<[f64; 21]> = outs
                    .iter()
                    .flat_map(|o| o.factors.iter().copied())
                    .collect();
                let (cells, draws) = sample(&counts, &a, &factors, k, scale, p.seed);
                for (c, m) in cells.into_iter().zip(draws) {
                    samples.replicate.push(0);
                    samples.point.push(c / nt);
                    samples.shift.push(c % nt);
                    samples.tensor.push(m);
                    samples.correlation.push(correlation[[c / nt, c % nt]]);
                    samples.variance_reduction.push(vr[[c / nt, c % nt]]);
                }
            }
        }
    }
    // bootstrap and jackknife
    let mut bootstrap = Replicates::default();
    for r in 0..p.n_bootstrap {
        let mut all: Vec<Candidate> = outs
            .iter()
            .flat_map(|o| o.boot[r].iter().copied())
            .collect();
        rank(&mut all);
        for c in all.iter().take(p.n_best) {
            bootstrap.push(r, c);
        }
    }
    let mut jackknife = Replicates::default();
    let n_jack = outs.first().map_or(0, |o| o.jack.len());
    let left: Vec<usize> = (0..ns)
        .filter(|&s| ev.weights[s].iter().any(|w| *w > 0.0))
        .collect();
    for j in 0..n_jack {
        let mut best: Option<Candidate> = None;
        for o in &outs {
            if let Some(c) = o.jack[j]
                && best.is_none_or(|b| c.correlation > b.correlation)
            {
                best = Some(c);
            }
        }
        if let Some(b) = best {
            jackknife.push(left[j], &b);
        }
    }
    // the best solution's fit and covariance
    let mut data_out = Array3::zeros((ns, 3, n));
    let mut syn_out = Array3::zeros((ns, 3, n));
    let mut station_vr = Array2::from_elem((ns, 3), f64::NAN);
    let mut rcr = 0.0;
    for s in 0..ns {
        for c in 0..3 {
            let (d, y) = (&data[s][c], &syn[s][c]);
            for t in 0..n {
                data_out[[s, c, t]] = d[t];
                syn_out[[s, c, t]] = y[t];
            }
            let dd = dotv(d, d);
            if dd > 0.0 {
                let rr: f64 = d.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum();
                station_vr[[s, c]] = 1.0 - rr / dd;
            }
            let w = ev.weights[s][c];
            if w > 0.0 {
                let r: Vec<f64> = d.iter().zip(y).map(|(a, b)| (a - b) * w).collect();
                rcr += ev.ops[s][c].quadratic(&r);
            }
        }
    }
    let vr_cd = 1.0 - rcr / ev.dcd.iter().sum::<f64>();
    let mut model_covariance = Array2::from_elem((6, 6), f64::NAN);
    if posterior {
        let gw: Vec<[[Vec<f64>; 6]; 3]> = g
            .iter()
            .zip(ev.weights)
            .map(|(st, w)| {
                std::array::from_fn(|c| {
                    std::array::from_fn(|e| {
                        if w[c] > 0.0 {
                            st[c][e].iter().map(|v| v * w[c]).collect()
                        } else {
                            Vec::new()
                        }
                    })
                })
            })
            .collect();
        let blocks = Blocks::new(ev, &gw);
        let sums = Sums::new(ev, &blocks, None);
        if let Some(l) = cholesky(sums.gram(ev, best.shift), k) {
            let mut cm = [0.0; 36];
            for j in 0..k {
                let mut e = [0.0; 6];
                e[j] = 1.0;
                let col = solve(&l, k, &e);
                for i in 0..k {
                    cm[i * 6 + j] = scale * col[i];
                }
            }
            let m = tensor_covariance(&cm);
            for i in 0..6 {
                for j in 0..6 {
                    model_covariance[[i, j]] = m[i * 6 + j];
                }
            }
        }
    }
    Output {
        shifts: shifts.iter().map(|&t| t as f64 * ev.dt).collect(),
        coefficients,
        tensor: tens,
        correlation,
        variance_reduction: vr,
        condition_number: cn,
        constrained,
        probability,
        point_shift,
        best_point: best.point,
        best_shift: best.shift,
        variance_reduction_cd: vr_cd,
        model_covariance,
        data: data_out,
        synthetic: syn_out,
        station_variance_reduction: station_vr,
        data_variance: variance,
        passes,
        samples,
        bootstrap,
        jackknife,
    }
}
