//! The whole inversion of one event: processing, the data covariance and
//! its iterations, the grid search, the best solution and its
//! uncertainty.

use ndarray::{
    Array2, Array3, ArrayView1, ArrayView2, ArrayView3, ArrayView4, ArrayView5, Axis, s,
};
use rayon::prelude::*;
use seis_check::{nonnegative, positive};
use seis_waveform::butterworth::Filter;

use crate::basis::{double_couple, tensor};
use crate::covariance::{self, Kind, Operator};
use crate::error::{IsolaError, Result};
use crate::search::{Blocks, Cell, Event, Mode, Scoring, Sums, cell, check_point, synthetic};
use crate::signal::{Motion, process, station_filter};
use crate::uncertainty::{allocate, bootstrap_weights, pack, sample};

/// Largest number of trial sources times time shifts.
pub const MAX_CELLS: usize = 2_000_000;
/// Largest number of time shifts.
pub const MAX_SHIFTS: usize = 100_000;
/// Largest number of posterior samples.
pub const MAX_SAMPLES: usize = 10_000_000;
/// Largest number of bootstrap replicates.
pub const MAX_BOOTSTRAP: usize = 100_000;
/// Largest number of bootstrap replicates times trial sources.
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
    /// Strike, dip, rake (degrees) of the `Fixed` mode, and of no other.
    pub mechanism: Option<[f64; 3]>,
    /// Ground motion of data and elementary seismograms.
    pub motion: Motion,
    /// The first and last time shift of the centroid from the records'
    /// start (s).
    pub time_shift: [f64; 2],
    /// The step of the shifts (s); one sample if `None`. Shifts are
    /// rounded to whole samples.
    pub time_shift_step: Option<f64>,
    /// The data covariance.
    pub covariance: Kind,
    /// `sigma^2` (m², per sample) of `Kind::None`, for the posterior; if
    /// `None`, the square of the largest filtered displacement of the
    /// farthest used station (ISOLA's guide).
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
            mechanism: None,
            motion: Motion::Velocity,
            time_shift: [-10.0, 10.0],
            time_shift_step: None,
            covariance: Kind::None,
            data_variance: None,
            correlation_time: None,
            moving_window: None,
            regularization: 0.01,
            covariance_iterations: 1,
            n_samples: 3000,
            n_bootstrap: 100,
            seed: 0,
            legacy_isola: false,
        }
    }
}

impl Params {
    /// Check the parameters that do not depend on the records.
    pub fn validate(&self) -> Result<()> {
        match (self.mode, self.mechanism) {
            (Mode::Fixed, Some(m)) if m.iter().all(|v| v.is_finite()) => {}
            (Mode::Fixed, _) => {
                return Err(IsolaError::invalid(
                    "mechanism: mode=\"fixed\" needs this setting: strike, dip and rake (degrees)",
                ));
            }
            (_, Some(_)) => {
                return Err(IsolaError::invalid(
                    "mechanism: has no effect but with mode=\"fixed\"",
                ));
            }
            (_, None) => {}
        }
        for (name, value) in [
            ("data_variance", self.data_variance),
            ("correlation_time", self.correlation_time),
            ("moving_window", self.moving_window),
            ("time_shift_step", self.time_shift_step),
        ] {
            if let Some(value) = value {
                positive(name, value)?;
            }
        }
        nonnegative("regularization", self.regularization)?;
        if self.covariance.from_residual() && self.covariance_iterations == 0 {
            return Err(IsolaError::invalid(
                "a covariance from residuals needs covariance_iterations of at least 1",
            ));
        }
        for (name, value, most) in [
            ("n_samples", self.n_samples, MAX_SAMPLES),
            ("n_bootstrap", self.n_bootstrap, MAX_BOOTSTRAP),
        ] {
            if value > most {
                return Err(IsolaError::invalid(format!(
                    "{name}: must be at most {most}, got {value}"
                )));
            }
        }
        let [first, last] = self.time_shift;
        if !(first.is_finite() && last.is_finite()) || last < first {
            return Err(IsolaError::invalid(format!(
                "time_shift: must be finite and in order, got ({first}, {last})"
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
    pub distance: ArrayView1<'a, f64>,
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

/// Solutions, one row each.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Solutions {
    /// Trial source.
    pub point: Vec<usize>,
    /// Time shift index.
    pub shift: Vec<usize>,
    /// Tensors (N·m, QuakeML's order).
    pub tensor: Vec<[f64; 6]>,
}

/// The solution of a cell.
#[derive(Debug, Clone, Copy)]
struct Best {
    point: usize,
    shift: usize,
    a: [f64; 6],
    correlation: f64,
}

/// The result.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The time shifts (s).
    pub shifts: Vec<f64>,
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
    /// The best trial source.
    pub best_point: usize,
    /// Its shift index.
    pub best_shift: usize,
    /// (station, component, time): the processed data (filtered
    /// displacement).
    pub data: Array3<f64>,
    /// (station, component, time): the synthetic of the best solution.
    pub synthetic: Array3<f64>,
    /// Posterior samples.
    pub samples: Solutions,
    /// The best solution of each bootstrap replicate that has one.
    pub bootstrap: Solutions,
}

/// What a point contributes to a pass.
struct PointOut {
    cells: Vec<Cell>,
    log_weight: Vec<f64>,
    factors: Vec<[f64; 21]>,
    boot: Vec<Option<Best>>,
}

/// The extra work of the final pass.
struct Extras<'a> {
    scoring: Scoring,
    keep_factors: bool,
    boot: &'a [Vec<f64>],
}

/// The first solution of highest correlation.
fn highest(all: impl Iterator<Item = Best>) -> Option<Best> {
    all.reduce(|b, c| if c.correlation > b.correlation { c } else { b })
}

/// The first of the cells (point, shift, cell) of highest correlation.
fn best_cell(cells: impl Iterator<Item = (usize, usize, Cell)>) -> Option<Best> {
    let solved = cells.filter(|(_, _, c)| c.valid());
    highest(solved.map(|(point, shift, c)| Best {
        point,
        shift,
        a: c.a,
        correlation: c.correlation,
    }))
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
    let boot = x
        .boot
        .iter()
        .map(|u| {
            let sums = Sums::new(ev, &blocks, Some(u));
            best_cell((0..nt).map(|t| (point, t, cell(ev, &sums, t, quiet).0)))
        })
        .collect();
    PointOut {
        cells,
        log_weight,
        factors,
        boot,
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
    let [lo, hi] = p.time_shift.map(|t| (t / dt).round());
    if lo.abs() >= n as f64 || hi.abs() >= n as f64 {
        return Err(IsolaError::invalid(format!(
            "time_shift: must be shorter than the records ({} s)",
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
    if inp.distance.len() != ns || !inp.distance.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(IsolaError::invalid(format!(
            "distance must be {ns} finite non-negative values"
        )));
    }
    positive("sampling_rate", inp.sampling_rate)?;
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

/// The data variance of `Kind::None` by ISOLA's guide: the squared peak of
/// the farthest used station.
fn default_variance(
    data: &[[Vec<f64>; 3]],
    used: &[[bool; 3]],
    distance: ArrayView1<'_, f64>,
) -> f64 {
    let far = (0..data.len())
        .filter(|&s| used[s].iter().any(|u| *u))
        .reduce(|b, s| if distance[s] > distance[b] { s } else { b })
        .unwrap_or(0); // (a station is used: `run` has checked for a signal)
    let peak = (0..3)
        .filter(|&c| used[far][c])
        .flat_map(|c| data[far][c].iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    peak * peak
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
    let kept = p.n_bootstrap.saturating_mul(np);
    if kept > MAX_KEPT {
        return Err(IsolaError::TooLarge(format!(
            "n_bootstrap ({}) times {np} trial sources is more than {MAX_KEPT}",
            p.n_bootstrap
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
    // (given in the fixed mode alone: Params::validate)
    let fixed = p.mechanism.map_or([0.0; 6], |[strike, dip, rake]| {
        double_couple(strike, dip, rake, 1.0)
    });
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
        };
        let outs = pass(&ev, source, &extras)?;
        let best = best_cell(
            outs.iter()
                .enumerate()
                .flat_map(|(i, o)| o.cells.iter().enumerate().map(move |(t, c)| (i, t, *c))),
        )
        .ok_or_else(|| {
            IsolaError::invalid(if p.mode == Mode::DoubleCouple {
                "no trial source and time shift gives a double couple that keeps half of the \
                 deviatoric tensor's fit"
            } else {
                "no trial source and time shift gives a solution"
            })
        })?;
        let g = fetch(&ev, source, best.point)?;
        let syn = synthetic(&g, &best.a, shifts[best.shift], n);
        if !last {
            let res = residual(&data, &syn);
            ops = covariance::stations(&settings, &res, &used, n)?;
            continue;
        }
        return Ok(finish(
            &ev, &data, p, &outs, best, &syn, &shifts, noise, posterior,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    ev: &Event<'_>,
    data: &[[Vec<f64>; 3]],
    p: &Params,
    outs: &[PointOut],
    best: Best,
    syn: &[[Vec<f64>; 3]],
    shifts: &[i64],
    noise: f64,
    posterior: bool,
) -> Output {
    let (np, ns, n, nt) = (outs.len(), ev.n_stations(), ev.n, shifts.len());
    let mut tens = Array3::from_elem((np, nt, 6), f64::NAN);
    let mut correlation = Array2::from_elem((np, nt), f64::NAN);
    let mut vr = Array2::from_elem((np, nt), f64::NAN);
    let mut cn = Array2::from_elem((np, nt), f64::NAN);
    let mut constrained = Array2::from_elem((np, nt), false);
    for (i, o) in outs.iter().enumerate() {
        for (t, c) in o.cells.iter().enumerate() {
            if c.valid() {
                let m = tensor(&c.a);
                for k in 0..6 {
                    tens[[i, t, k]] = m[k];
                }
            }
            correlation[[i, t]] = c.correlation;
            vr[[i, t]] = c.variance_reduction;
            cn[[i, t]] = c.condition_number;
            constrained[[i, t]] = c.constrained;
        }
    }
    // posterior
    let k = p.mode.n_coefficients();
    let scale = noise / ev.interval();
    let mut probability = Array2::from_elem((np, nt), f64::NAN);
    let mut samples = Solutions::default();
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
                    samples.point.push(c / nt);
                    samples.shift.push(c % nt);
                    samples.tensor.push(m);
                }
            }
        }
    }
    let mut bootstrap = Solutions::default();
    for r in 0..p.n_bootstrap {
        if let Some(b) = highest(outs.iter().filter_map(|o| o.boot[r])) {
            bootstrap.point.push(b.point);
            bootstrap.shift.push(b.shift);
            bootstrap.tensor.push(tensor(&b.a));
        }
    }
    let stack = |x: &[[Vec<f64>; 3]]| Array3::from_shape_fn((ns, 3, n), |(s, c, t)| x[s][c][t]);
    Output {
        shifts: shifts.iter().map(|&t| t as f64 * ev.dt).collect(),
        tensor: tens,
        correlation,
        variance_reduction: vr,
        condition_number: cn,
        constrained,
        probability,
        best_point: best.point,
        best_shift: best.shift,
        data: stack(data),
        synthetic: stack(syn),
        samples,
        bootstrap,
    }
}
