//! ``Trace.remove_response`` on many traces: ObsPy's pipeline (float64,
//! demean, SAC cosine taper, real FFT of ObsPy's length, pre-filter, water
//! level, Nyquist magnitude, inverse FFT), with each distinct inverted
//! response computed once and shared by every trace that needs it.
//!
//! A response is a scalar times shapes ([`crate::plan`]); the inverse
//! spectrum is computed for the shapes (a "key": shapes, unit conversion
//! and frequency grid), and each trace divides by its own scalar. The water
//! level scales with the response, so this equals inverting the whole
//! response (to rounding). Traces run in key order and an inverse spectrum
//! is dropped after its last trace, so memory stays near one spectrum per
//! thread however many distinct responses there are. A removal that is kept
//! for traces to come ([`Removal::keeping`]) holds those last used instead.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

use dasrust_core::kernels::sum::pairwise;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use seis_waveform::nfft::npts_to_nfft;
use seis_waveform::window::cosine_taper_apply;

use crate::error::{ResponseError, Result};
use crate::grid::Grid;
use crate::model::{C, Response};
use crate::plan::{Options, Polynomial, plan};
use crate::shape::cdiv;
use crate::spectrum::{Diagnostics, Plans, product};

/// Bytes of stage spectra kept for sharing between distinct responses.
pub const SHAPE_CACHE_BYTES: usize = 1 << 30;

/// Bytes of inverse spectra, with their transforms, that a removal holds
/// between its traces ([`Removal::keeping`]): three channels of a day at
/// 100 Hz, or some hundreds of an hour.
pub const KEPT_BYTES: usize = 1 << 29;

/// The FFT buffers of the traces processed at the same time take at most
/// about this many bytes (but at least two traces run at once). Long FFTs
/// are bound by memory bandwidth: past a few concurrent ones, more threads
/// only evict each other's buffers from the caches and the whole call gets
/// slower (1000 one-hour traces at 100 Hz on 8 cores: 4.4 s on 4 threads,
/// 7.3 s on 16). Only the scheduling changes, not the results.
pub const CONCURRENT_FFT_BYTES: usize = 64 << 20;

/// Bytes of the buffers one trace with an FFT of `nfft` points uses.
fn fft_bytes(nfft: usize) -> usize {
    // Input (f64), spectrum (complex, nfft / 2 + 1) and scratch (complex,
    // up to the spectrum's length).
    nfft.saturating_mul(3 * size_of::<f64>())
}

/// A counting semaphore bounding the traces processed at once.
struct Permits {
    free: Mutex<usize>,
    released: Condvar,
}

impl Permits {
    fn new(n: usize) -> Self {
        Self {
            free: Mutex::new(n),
            released: Condvar::new(),
        }
    }

    fn acquire(&self) {
        let mut free = lock(&self.free);
        while *free == 0 {
            free = self
                .released
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
    }

    fn release(&self) {
        *lock(&self.free) += 1;
        self.released.notify_one();
    }
}

/// The parameters of ``Trace.remove_response``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveOptions {
    /// Output units and stage selection.
    pub eval: Options,
    /// Water level in dB below the response's peak (``None``: plain
    /// inversion with 0 at 0 Hz).
    pub water_level: Option<f64>,
    /// Corner frequencies of the frequency-domain cosine taper.
    pub pre_filt: Option<[f64; 4]>,
    /// Subtract the mean first.
    pub zero_mean: bool,
    /// Apply a SAC cosine taper first.
    pub taper: bool,
    /// The tapered fraction of the trace (both ends together).
    pub taper_fraction: f64,
}

impl Default for RemoveOptions {
    fn default() -> Self {
        Self {
            eval: Options::default(),
            water_level: Some(60.0),
            pre_filt: None,
            zero_mean: true,
            taper: true,
            taper_fraction: 0.05,
        }
    }
}

impl RemoveOptions {
    /// Checks the parameters (seis checks what ObsPy would compute NaNs
    /// from or fail on halfway).
    pub fn validate(&self) -> Result<()> {
        if let Some(w) = self.water_level
            && !w.is_finite()
        {
            return Err(ResponseError::invalid(format!(
                "water_level must be finite or None, got {w}"
            )));
        }
        if let Some([f1, f2, f3, f4]) = self.pre_filt
            && !([f1, f2, f3, f4].iter().all(|f| f.is_finite()) && f1 < f2 && f2 <= f3 && f3 < f4)
        {
            return Err(ResponseError::invalid(format!(
                "pre_filt must be four finite frequencies f1 < f2 <= f3 < f4, got \
                 ({f1}, {f2}, {f3}, {f4})"
            )));
        }
        if self.taper && !(0.0..=1.0).contains(&self.taper_fraction) {
            return Err(ResponseError::invalid(format!(
                "taper_fraction must be between 0 and 1, got {}",
                self.taper_fraction
            )));
        }
        Ok(())
    }
}

/// A trace to process: its response, number of samples and sample interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSpec {
    /// Index of the trace's response.
    pub response: usize,
    /// Number of samples.
    pub npts: usize,
    /// Sample interval in seconds.
    pub delta: f64,
}

/// What an inverse spectrum depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    shapes: Vec<usize>,
    power: i32,
    grid: usize,
    /// The response's scalar when it cannot be divided out (0 or not
    /// finite), as bits.
    folded: Option<u64>,
}

/// An inverse spectrum while traces still need it.
#[derive(Debug, Default)]
struct Slot {
    inverse: Option<Arc<Vec<C>>>,
    remaining: usize,
}

/// FFT buffers of one trace at a time, reused by the next trace (large
/// allocations freed and made again per trace would cost page faults and
/// memory bandwidth on every thread).
#[derive(Default)]
struct Workspace {
    buf: Vec<f64>,
    spec: Vec<C>,
    scratch: Vec<C>,
}

type Forward = Arc<dyn RealToComplex<f64>>;
type Inverse = Arc<dyn ComplexToReal<f64>>;

/// The inverse spectra held for traces to come.
struct Kept {
    /// Bytes they may take; the last one used stays whatever it takes.
    budget: usize,
    /// Their keys, the last used at the end.
    keys: Vec<usize>,
}

/// The frequencies of a transform, held only while they are used: with clocks
/// that drift every file can have its own.
struct FftGrid {
    delta: f64,
    nfft: usize,
    span: (f64, f64),
    held: Mutex<Weak<Grid<'static>>>,
}

impl FftGrid {
    fn new(delta: f64, nfft: usize) -> Result<Self> {
        let span = Grid::fft_span(delta, nfft)?;
        let held = Mutex::default();
        Ok(FftGrid {
            delta,
            nfft,
            span,
            held,
        })
    }

    fn len(&self) -> usize {
        self.nfft / 2 + 1
    }

    fn get(&self) -> Arc<Grid<'static>> {
        let mut held = lock(&self.held);
        held.upgrade().unwrap_or_else(|| {
            let grid = Grid::fft(self.delta, self.nfft).expect("checked when planned");
            let grid = Arc::new(grid);
            *held = Arc::downgrade(&grid);
            grid
        })
    }
}

/// What removes the response from a trace.
enum Work {
    /// The inverse spectrum of this key, times a factor.
    Spectrum { key: usize, multiplier: f64 },
    /// A polynomial of the samples themselves: no mean is subtracted, and
    /// nothing is tapered or filtered.
    Polynomial(Arc<Polynomial>),
}

/// How the traces of one response are processed.
#[derive(Clone)]
enum Way {
    /// By the plan of this index.
    Plan(usize),
    Polynomial(Arc<Polynomial>),
}

/// A prepared ``remove_response`` of many traces.
pub struct Removal {
    opts: RemoveOptions,
    plans: Plans,
    grids: Vec<FftGrid>,
    keys: Vec<Key>,
    work: Vec<Work>,
    slots: Vec<Mutex<Slot>>,
    /// Shared stage spectra, by (shape, grid).
    cached: HashMap<(usize, usize), Arc<Vec<C>>>,
    /// The transforms of each length in use, planned for its first trace.
    ffts: Mutex<HashMap<usize, (Forward, Inverse)>>,
    /// None: each trace is processed once, and a spectrum dropped after its
    /// last one.
    kept: Option<Mutex<Kept>>,
    diagnostics: Vec<Diagnostics>,
    /// Idle workspaces (at most one per thread that processed a trace).
    workspaces: Mutex<Vec<Workspace>>,
    /// Bounds the traces processed at once ([`CONCURRENT_FFT_BYTES`]).
    permits: Permits,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// ObsPy's ``invert_spectrum`` (water level `wl` dB below the peak), or
/// plain inversion with 0 at 0 Hz.
fn invert(h: &mut [C], water_level: Option<f64>) {
    let one = C::new(1.0, 0.0);
    let Some(wl) = water_level else {
        if let Some(z) = h.first_mut() {
            *z = C::new(0.0, 0.0);
        }
        for z in h.iter_mut().skip(1) {
            *z = cdiv(one, *z);
        }
        return;
    };
    // np.abs(spec).max() (NaN propagates).
    let peak = h.iter().fold(f64::NEG_INFINITY, |m, z| {
        let a = z.norm();
        if m.is_nan() || a.is_nan() {
            f64::NAN
        } else {
            m.max(a)
        }
    });
    let swamp = peak * 10f64.powf(-wl / 20.0);
    for z in h.iter_mut() {
        let len = z.norm();
        if len < swamp && len > 0.0 {
            *z *= swamp / len;
        }
        // NaN stays NaN (neither branch, as in ObsPy).
        let len = z.norm();
        if len > 0.0 {
            *z = cdiv(one, *z);
        } else if len == 0.0 {
            *z = C::new(0.0, 0.0);
        }
    }
}

/// ObsPy's ``cosine_sac_taper(freqs, flimit)`` (later ranges overwrite
/// earlier ones, as its numpy assignments do).
fn sac_taper(f: f64, [f1, f2, f3, f4]: [f64; 4]) -> f64 {
    use std::f64::consts::PI;
    let mut t = 0.0;
    if f1 <= f && f <= f2 {
        t = 0.5 * (1.0 - (PI * (f - f1) / (f2 - f1)).cos());
    }
    if f2 < f && f < f3 {
        t = 1.0;
    }
    if f3 <= f && f <= f4 {
        t = 0.5 * (1.0 + (PI * (f - f3) / (f4 - f3)).cos());
    }
    t
}

impl Removal {
    /// Checks everything and plans the work; nothing is computed yet. An
    /// error names the first failing trace (a response's error, the first
    /// trace that uses it).
    pub fn new(responses: &[Response], traces: &[TraceSpec], opts: &RemoveOptions) -> Result<Self> {
        opts.validate()?;
        let mut grid_index: HashMap<(usize, u64), usize> = HashMap::new();
        let mut grids: Vec<FftGrid> = Vec::new();
        let mut trace_grid = Vec::with_capacity(traces.len());
        let mut way_of: Vec<Option<Way>> = vec![None; responses.len()];
        let mut plans = Vec::new();
        for (t, spec) in traces.iter().enumerate() {
            let err = |m: String| ResponseError::Trace {
                index: t,
                message: m,
            };
            if spec.response >= responses.len() {
                return Err(err(format!(
                    "response index {} out of range for {} responses",
                    spec.response,
                    responses.len()
                )));
            }
            if spec.npts == 0 {
                return Err(err("the trace has no samples".into()));
            }
            let nfft =
                npts_to_nfft(spec.npts).ok_or_else(|| err("the trace is too long".into()))?;
            let g = match grid_index.get(&(nfft, spec.delta.to_bits())) {
                Some(&g) => g,
                None => {
                    let grid = FftGrid::new(spec.delta, nfft);
                    grids.push(grid.map_err(|e| err(e.message().into()))?);
                    grid_index.insert((nfft, spec.delta.to_bits()), grids.len() - 1);
                    grids.len() - 1
                }
            };
            trace_grid.push(g);
            if way_of[spec.response].is_none() {
                let response = &responses[spec.response];
                let way = Polynomial::of(response, &opts.eval).and_then(|p| match p {
                    Some(polynomial) => Ok(Way::Polynomial(Arc::new(polynomial))),
                    None => {
                        plans.push(plan(response, &opts.eval)?);
                        Ok(Way::Plan(plans.len() - 1))
                    }
                });
                way_of[spec.response] = Some(way.map_err(|e| err(e.message().into()))?);
            }
        }
        let plans = Plans::from_plans(plans);
        let mut key_index: HashMap<Key, usize> = HashMap::new();
        let mut keys = Vec::new();
        let mut work = Vec::with_capacity(traces.len());
        let mut diagnostics = Vec::with_capacity(traces.len());
        for (t, spec) in traces.iter().enumerate() {
            let p = match way_of[spec.response].clone().expect("planned above") {
                Way::Plan(p) => p,
                Way::Polynomial(polynomial) => {
                    diagnostics.push(Diagnostics {
                        sensitivity_mismatch: polynomial.sensitivity_mismatch,
                        ..Diagnostics::default()
                    });
                    work.push(Work::Polynomial(polynomial));
                    continue;
                }
            };
            let plan = &plans.plans[p];
            let nfft = grids[trace_grid[t]].nfft as f64;
            let divisible = plan.scalar.is_finite() && plan.scalar != 0.0;
            let key = Key {
                shapes: plans.shape_ids[p].clone(),
                power: plan.power,
                grid: trace_grid[t],
                folded: (!divisible).then_some(plan.scalar.to_bits()),
            };
            let k = *key_index.entry(key.clone()).or_insert_with(|| {
                keys.push(key);
                keys.len() - 1
            });
            let scalar = if divisible { plan.scalar } else { 1.0 };
            work.push(Work::Spectrum {
                key: k,
                multiplier: 1.0 / scalar / nfft,
            });
            diagnostics.push(Diagnostics::of(
                plan,
                &plans.shapes_of(p),
                grids[trace_grid[t]].span,
            ));
        }
        let mut slots: Vec<Mutex<Slot>> = keys.iter().map(|_| Mutex::default()).collect();
        for w in &work {
            if let Work::Spectrum { key, .. } = w {
                let slot = slots[*key].get_mut();
                slot.unwrap_or_else(PoisonError::into_inner).remaining += 1;
            }
        }
        let largest = grids.iter().map(|grid| grid.nfft).max().unwrap_or(0);
        let concurrent = (CONCURRENT_FFT_BYTES / fft_bytes(largest).max(1)).max(2);
        Ok(Self {
            opts: *opts,
            plans,
            grids,
            keys,
            work,
            slots,
            cached: HashMap::new(),
            ffts: Mutex::default(),
            kept: None,
            diagnostics,
            workspaces: Mutex::default(),
            permits: Permits::new(concurrent),
        })
    }

    /// The removal of traces that come in any order, each as often as it is
    /// asked for: the inverse spectra last used stay, up to `budget` bytes.
    #[must_use]
    pub fn keeping(mut self, budget: usize) -> Self {
        let keys = vec![];
        self.kept = Some(Mutex::new(Kept { budget, keys }));
        self
    }

    /// The order to process traces in (by inverse spectrum), so that each
    /// spectrum is needed by one stretch of traces.
    #[must_use]
    pub fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.work.len()).collect();
        order.sort_by_key(|&t| match self.work[t] {
            Work::Spectrum { key, .. } => key,
            Work::Polynomial(_) => usize::MAX,
        });
        order
    }

    /// The diagnostics of each trace's response on its grid.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostics] {
        &self.diagnostics
    }

    /// Evaluates the stage spectra worth sharing: all of them when they fit
    /// in [`SHAPE_CACHE_BYTES`], else those used by several inverse
    /// spectra (in order, while they fit). With `parallel`, in the current
    /// rayon pool.
    pub fn precompute(&mut self, parallel: bool) {
        self.precompute_within(parallel, SHAPE_CACHE_BYTES);
    }

    /// [`Removal::precompute`] within `budget` bytes.
    fn precompute_within(&mut self, parallel: bool, budget: usize) {
        let mut uses: HashMap<(usize, usize), usize> = HashMap::new();
        let mut pairs = Vec::new();
        for key in &self.keys {
            for &s in &key.shapes {
                let n = uses.entry((s, key.grid)).or_insert(0);
                if *n == 0 {
                    pairs.push((s, key.grid));
                }
                *n += 1;
            }
        }
        let bytes = |&(_, g): &(usize, usize)| self.grids[g].len() * size_of::<C>();
        let total: usize = pairs.iter().map(bytes).sum();
        if total > budget {
            let mut budget = budget;
            pairs.retain(|p| {
                let b = bytes(p);
                let keep = uses[p] > 1 && b <= budget;
                if keep {
                    budget -= b;
                }
                keep
            });
        }
        let eval = |&(s, g): &(usize, usize)| {
            (
                (s, g),
                Arc::new(self.plans.shapes[s].on(&self.grids[g].get())),
            )
        };
        self.cached = if parallel {
            pairs.par_iter().map(eval).collect()
        } else {
            pairs.iter().map(eval).collect()
        };
    }

    /// The inverse spectrum of key `k`, computed on first use.
    fn inverse(&self, k: usize) -> Arc<Vec<C>> {
        let mut slot = lock(&self.slots[k]);
        if let Some(inv) = &slot.inverse {
            return Arc::clone(inv);
        }
        let key = &self.keys[k];
        let grid = &*self.grids[key.grid].get();
        let owned: Vec<Arc<Vec<C>>> = key
            .shapes
            .iter()
            .map(|&s| {
                self.cached
                    .get(&(s, key.grid))
                    .cloned()
                    .unwrap_or_else(|| Arc::new(self.plans.shapes[s].on(grid)))
            })
            .collect();
        let parts: Vec<&[C]> = owned.iter().map(|v| v.as_slice()).collect();
        let scalar = key.folded.map_or(1.0, f64::from_bits);
        let mut h = product(&parts, scalar, key.power, grid);
        invert(&mut h, self.opts.water_level);
        if let Some(limits) = self.opts.pre_filt {
            for (z, &f) in h.iter_mut().zip(grid.frequencies()) {
                *z *= sac_taper(f, limits);
            }
        }
        let inv = Arc::new(h);
        slot.inverse = Some(Arc::clone(&inv));
        inv
    }

    /// The transforms of `nfft` points.
    fn transforms(&self, nfft: usize) -> (Forward, Inverse) {
        let mut ffts = lock(&self.ffts);
        let planned = ffts.entry(nfft).or_insert_with(|| {
            let mut planner = RealFftPlanner::<f64>::new();
            let forward = planner.plan_fft_forward(nfft);
            (forward, planner.plan_fft_inverse(nfft))
        });
        planned.clone()
    }

    /// Ends a trace's use of key `k`: its last use drops the spectrum, or
    /// those used the longest ago go, past what is kept.
    fn release(&self, k: usize) {
        if let Some(kept) = &self.kept {
            return self.make_room(&mut lock(kept), k);
        }
        let mut slot = lock(&self.slots[k]);
        slot.remaining = slot.remaining.saturating_sub(1);
        if slot.remaining == 0 {
            slot.inverse = None;
        }
    }

    /// Drops what is held past the budget, with `k` the last used.
    fn make_room(&self, kept: &mut Kept, k: usize) {
        kept.keys.retain(|&other| other != k);
        kept.keys.push(k);
        let length = |k: usize| self.grids[self.keys[k].grid].nfft;
        // (a spectrum, and about as much for the transforms)
        let bytes = |k: &usize| 2 * size_of::<C>() * (length(*k) / 2 + 1);
        let mut held: usize = kept.keys.iter().map(bytes).sum();
        let mut gone = 0;
        while held > kept.budget && gone + 1 < kept.keys.len() {
            let oldest = kept.keys[gone];
            held -= bytes(&oldest);
            lock(&self.slots[oldest]).inverse = None;
            gone += 1;
        }
        if gone > 0 {
            kept.keys.drain(..gone);
            let in_use = |nfft: &usize| kept.keys.iter().any(|&k| length(k) == *nfft);
            lock(&self.ffts).retain(|nfft, _| in_use(nfft));
        }
    }

    /// Removes the response from trace `t`, whose float64 samples `data`
    /// (as many as the trace's `npts`) are replaced by the result.
    pub fn process(&self, t: usize, data: &mut [f64]) {
        let (k, mult) = match &self.work[t] {
            Work::Spectrum { key, multiplier } => (*key, *multiplier),
            Work::Polynomial(polynomial) => return polynomial.apply(data),
        };
        let nfft = self.grids[self.keys[k].grid].nfft;
        let n = data.len();
        assert!(
            n > 0 && npts_to_nfft(n) == Some(nfft),
            "trace {t} has another length"
        );
        // Nothing from here to the release may use rayon: a thread waiting
        // in a rayon join could steal another trace and block on a permit.
        self.permits.acquire();
        let inv = self.inverse(k);
        if self.opts.zero_mean {
            let m = pairwise(data) / n as f64;
            data.iter_mut().for_each(|x| *x -= m);
        }
        if self.opts.taper {
            cosine_taper_apply(data, self.opts.taper_fraction, false, true);
        }
        let (forward, backward) = self.transforms(nfft);
        let mut ws = lock(&self.workspaces).pop().unwrap_or_default();
        let Workspace { buf, spec, scratch } = &mut ws;
        buf.clear();
        buf.extend_from_slice(data);
        buf.resize(nfft, 0.0);
        spec.resize(nfft / 2 + 1, C::new(0.0, 0.0));
        let scratch_len = forward.get_scratch_len().max(backward.get_scratch_len());
        scratch.resize(scratch_len, C::new(0.0, 0.0));
        forward
            .process_with_scratch(buf, spec, &mut scratch[..forward.get_scratch_len()])
            .expect("buffer lengths from the plan");
        for (z, v) in spec.iter_mut().zip(inv.iter()) {
            *z = *z * v * mult;
        }
        debug_assert_eq!(spec.len(), inv.len());
        let last = spec.len() - 1;
        spec[last] = C::new(spec[last].norm(), 0.0);
        spec[0].im = 0.0;
        drop(inv);
        self.release(k);
        backward
            .process_with_scratch(spec, buf, &mut scratch[..backward.get_scratch_len()])
            .expect("buffer lengths from the plan, zero imaginary ends");
        data.copy_from_slice(&buf[..n]);
        lock(&self.workspaces).push(ws);
        self.permits.release();
    }
}

/// [`Removal`] of every trace in `data` (one float64 vector per trace),
/// with `parallel` in the current rayon pool.
pub fn remove_response(
    responses: &[Response],
    traces: &[TraceSpec],
    data: &mut [Vec<f64>],
    opts: &RemoveOptions,
    parallel: bool,
) -> Result<Vec<Diagnostics>> {
    if data.len() != traces.len() || data.iter().zip(traces).any(|(d, s)| d.len() != s.npts) {
        return Err(ResponseError::invalid(
            "the data do not match the trace specifications",
        ));
    }
    let mut removal = Removal::new(responses, traces, opts)?;
    removal.precompute(parallel);
    let mut work: Vec<(usize, &mut Vec<f64>)> = data.iter_mut().enumerate().collect();
    let order = removal.order();
    let mut ordered: Vec<Option<(usize, &mut Vec<f64>)>> = work.drain(..).map(Some).collect();
    let mut queue: Vec<(usize, &mut Vec<f64>)> = order
        .iter()
        .map(|&t| ordered[t].take().expect("each trace once"))
        .collect();
    let run = |(t, d): &mut (usize, &mut Vec<f64>)| removal.process(*t, d);
    if parallel {
        queue.par_iter_mut().for_each(run);
    } else {
        queue.iter_mut().for_each(run);
    }
    Ok(removal.diagnostics().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Filter, PzTransfer, Sensitivity, Stage, Symmetry};
    use crate::spectrum::spectra;
    use crate::units::Unit;
    use rustfft::FftPlanner;
    use seis_waveform::window::cosine_taper;

    fn sensor(gain: f64, corner: f64) -> Stage {
        let p = 2.0 * std::f64::consts::PI * corner;
        Stage::new(
            1,
            Filter::PolesZeros {
                transfer: PzTransfer::LaplaceRadians,
                normalization_factor: 1.0,
                normalization_frequency: 1.0,
                zeros: vec![C::new(0.0, 0.0); 2],
                poles: vec![C::new(-p, p), C::new(-p, -p)],
            },
        )
        .with_gain(gain, 1.0)
        .with_input_units(Unit::parse(Some("M/S")))
    }

    fn fir(seq: i64, n: usize) -> Stage {
        let taps: Vec<f64> = (0..n).map(|i| 1.0 + 0.3 * ((i * 5 % 11) as f64)).collect();
        Stage::new(
            seq,
            Filter::Fir {
                symmetry: Symmetry::None,
                coefficients: taps,
            },
        )
        .with_gain(1.0, 1.0)
        .with_decimation(400.0, 0.002)
    }

    fn response(gain: f64, corner: f64) -> Response {
        Response {
            stages: vec![sensor(gain, corner), fir(2, 64)],
            sensitivity: Some(Sensitivity {
                value: gain,
                frequency: 1.0,
            }),
            polynomial: vec![],
        }
    }

    fn data(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|i| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1000.0 + i as f64 * 0.01
            })
            .collect()
    }

    /// ObsPy's pipeline step by step with a full complex FFT and the whole
    /// response inverted.
    fn reference(r: &Response, x: &[f64], delta: f64, o: &RemoveOptions) -> Vec<f64> {
        let n = x.len();
        let mut y = x.to_vec();
        if o.zero_mean {
            let m = pairwise(&y) / n as f64;
            y.iter_mut().for_each(|v| *v -= m);
        }
        if o.taper {
            let w = cosine_taper(n, o.taper_fraction, false, true);
            y.iter_mut().zip(&w).for_each(|(v, w)| *v *= w);
        }
        let nfft = npts_to_nfft(n).unwrap();
        let grid = Grid::fft(delta, nfft).unwrap();
        let mut planner = FftPlanner::<f64>::new();
        let mut buf: Vec<C> = (0..nfft)
            .map(|i| C::new(if i < n { y[i] } else { 0.0 }, 0.0))
            .collect();
        planner.plan_fft_forward(nfft).process(&mut buf);
        let m = nfft / 2 + 1;
        let mut spec = buf[..m].to_vec();
        if let Some(l) = o.pre_filt {
            for (z, &f) in spec.iter_mut().zip(grid.frequencies()) {
                *z *= sac_taper(f, l);
            }
        }
        let (mut h, _) = spectra(std::slice::from_ref(r), &grid, &o.eval, false).unwrap();
        invert(&mut h, o.water_level);
        for (z, v) in spec.iter_mut().zip(&h) {
            *z *= v;
        }
        spec[m - 1] = C::new(spec[m - 1].norm(), 0.0);
        let mut full = vec![C::new(0.0, 0.0); nfft];
        full[..m].copy_from_slice(&spec);
        full[0].im = 0.0;
        for k in 1..nfft - m + 1 {
            full[nfft - k] = spec[k].conj();
        }
        planner.plan_fft_inverse(nfft).process(&mut full);
        full[..n].iter().map(|z| z.re / nfft as f64).collect()
    }

    fn assert_close(a: &[f64], b: &[f64], tol: f64) {
        let peak = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol * peak, "{i}: {x} {y} (peak {peak})");
        }
    }

    fn options(
        wl: Option<f64>,
        pre_filt: Option<[f64; 4]>,
        zero_mean: bool,
        taper: bool,
    ) -> RemoveOptions {
        RemoveOptions {
            water_level: wl,
            pre_filt,
            zero_mean,
            taper,
            taper_fraction: 0.1,
            ..RemoveOptions::default()
        }
    }

    #[test]
    fn matches_the_step_by_step_pipeline() {
        let responses = vec![
            response(1500.0, 1.0),
            response(1600.0, 1.0),
            response(800.0, 0.2),
        ];
        let specs = [
            (0, 1000, 0.01),
            (1, 1001, 0.01),
            (2, 777, 0.005),
            (0, 3, 0.01),
            (1, 1, 0.01),
        ];
        let traces: Vec<TraceSpec> = specs
            .iter()
            .map(|&(response, npts, delta)| TraceSpec {
                response,
                npts,
                delta,
            })
            .collect();
        for o in [
            options(Some(60.0), None, true, true),
            options(None, None, true, true),
            options(Some(0.0), Some([0.05, 0.1, 20.0, 40.0]), false, true),
            options(Some(200.0), Some([0.05, 0.1, 0.1, 40.0]), true, false),
            RemoveOptions {
                eval: Options {
                    output: crate::plan::Output::Displacement,
                    ..Options::default()
                },
                ..options(Some(30.0), None, true, true)
            },
        ] {
            let mut d: Vec<Vec<f64>> = traces
                .iter()
                .enumerate()
                .map(|(i, s)| data(s.npts, i as u64))
                .collect();
            let input = d.clone();
            let diag = remove_response(&responses, &traces, &mut d, &o, false).unwrap();
            assert_eq!(diag.len(), traces.len());
            for (i, s) in traces.iter().enumerate() {
                let want = reference(&responses[s.response], &input[i], s.delta, &o);
                assert!(want.iter().all(|v| v.is_finite()));
                assert_close(&d[i], &want, 1e-11);
            }
        }
    }

    #[test]
    fn results_do_not_depend_on_threads_or_order() {
        let responses = vec![
            response(1500.0, 1.0),
            response(1501.0, 1.0),
            response(800.0, 0.2),
        ];
        let traces: Vec<TraceSpec> = (0..24)
            .map(|i| TraceSpec {
                response: (i * 7) % 3,
                npts: 500 + 37 * (i % 5),
                delta: if i % 4 == 0 { 0.005 } else { 0.01 },
            })
            .collect();
        let o = RemoveOptions::default();
        let base: Vec<Vec<f64>> = traces
            .iter()
            .enumerate()
            .map(|(i, s)| data(s.npts, i as u64))
            .collect();
        let mut serial = base.clone();
        remove_response(&responses, &traces, &mut serial, &o, false).unwrap();
        for threads in [1, 2, 5] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut par = base.clone();
            pool.install(|| remove_response(&responses, &traces, &mut par, &o, true).unwrap());
            assert_eq!(par, serial, "{threads} threads");
        }
        // The traces reversed and the responses rotated: the same results.
        let rotated: Vec<Response> = (0..3).map(|k| responses[(k + 1) % 3].clone()).collect();
        let order: Vec<usize> = (0..traces.len()).rev().collect();
        let moved: Vec<TraceSpec> = order
            .iter()
            .map(|&i| TraceSpec {
                response: (traces[i].response + 2) % 3,
                ..traces[i]
            })
            .collect();
        let mut par: Vec<Vec<f64>> = order.iter().map(|&i| base[i].clone()).collect();
        remove_response(&rotated, &moved, &mut par, &o, true).unwrap();
        for (k, &i) in order.iter().enumerate() {
            assert_eq!(par[k], serial[i]);
        }
    }

    #[test]
    fn inverse_spectra_are_shared_and_released() {
        // Two calibrations of one instrument share the inverse spectrum.
        let responses = vec![
            response(1500.0, 1.0),
            response(1600.0, 1.0),
            response(800.0, 0.2),
        ];
        let traces: Vec<TraceSpec> = [2, 0, 1, 2]
            .iter()
            .map(|&response| TraceSpec {
                response,
                npts: 100,
                delta: 0.01,
            })
            .collect();
        let mut r = Removal::new(&responses, &traces, &RemoveOptions::default()).unwrap();
        assert_eq!(r.keys.len(), 2);
        let key = |w: &Work| match w {
            Work::Spectrum { key, .. } => Some(*key),
            Work::Polynomial(_) => None,
        };
        let of: Vec<_> = r.work.iter().filter_map(key).collect();
        assert_eq!(of, vec![0, 1, 1, 0]);
        assert_eq!(r.order(), vec![0, 3, 1, 2]);
        r.precompute(false);
        // Three distinct stage spectra on one grid: sensor, sensor, FIR.
        assert_eq!(r.cached.len(), 3);
        for t in r.order() {
            let mut d = data(100, t as u64);
            r.process(t, &mut d);
        }
        assert!(r.slots.iter().all(|s| lock(s).inverse.is_none()));
        // Nor are the frequencies kept.
        assert!(r.grids.iter().all(|g| lock(&g.held).strong_count() == 0));
        // Processing again recomputes the released spectrum.
        let mut d = data(100, 9);
        r.process(0, &mut d);
        // Within a small budget only the shared FIR spectrum is kept.
        let m = r.grids[0].len() * size_of::<C>();
        r.precompute_within(false, m);
        assert_eq!(r.cached.len(), 1);
        r.precompute_within(true, 0);
        assert!(r.cached.is_empty());
        // Uncached shapes are evaluated when needed, to the same result.
        let mut a = data(100, 4);
        let mut b = a.clone();
        r.process(1, &mut a);
        r.precompute(false);
        r.process(1, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn a_kept_removal_holds_the_spectra_last_used() {
        let responses = vec![
            response(1500.0, 1.0),
            response(800.0, 0.2),
            response(700.0, 0.1),
        ];
        let traces: Vec<TraceSpec> = [0, 1, 2, 0]
            .iter()
            .zip([100, 100, 300, 300])
            .map(|(&response, npts)| TraceSpec {
                response,
                npts,
                delta: 0.01,
            })
            .collect();
        let o = RemoveOptions::default();
        let base: Vec<Vec<f64>> = (traces.iter().zip(0..))
            .map(|(s, seed)| data(s.npts, seed))
            .collect();
        let mut once = base.clone();
        remove_response(&responses, &traces, &mut once, &o, false).unwrap();
        let held = |r: &Removal| -> Vec<bool> {
            let each = r.slots.iter().map(|s| lock(s).inverse.is_some());
            each.collect()
        };
        // what the two spectra of 100 samples take, or one of 300
        for (budget, left) in [(0, 1), (2 * 2 * 16 * 101, 2), (1 << 20, 4)] {
            let kept = Removal::new(&responses, &traces, &o)
                .unwrap()
                .keeping(budget);
            for t in [2, 3, 0, 1, 1, 3, 2, 0, 1] {
                let mut d = base[t].clone();
                kept.process(t, &mut d);
                assert_eq!(d, once[t], "trace {t}, {budget} bytes");
                let Work::Spectrum { key, .. } = kept.work[t] else {
                    panic!("no spectrum");
                };
                assert!(held(&kept)[key]);
            }
            let spectra = held(&kept).into_iter().filter(|&held| held).count();
            assert_eq!(spectra, left, "{budget} bytes");
            let lengths = lock(&kept.ffts).len();
            assert_eq!(lengths, if left == 4 { 2 } else { 1 });
        }
    }

    #[test]
    fn zero_and_infinite_gains() {
        let traces = [TraceSpec {
            response: 0,
            npts: 64,
            delta: 0.01,
        }];
        // A zero gain is refused; a response that is 0 (A0 = 0) is not.
        let zero_gain = vec![Response {
            stages: vec![sensor(0.0, 1.0)],
            sensitivity: None,
            polynomial: vec![],
        }];
        let mut d = vec![data(64, 1)];
        let opts = RemoveOptions::default();
        assert!(remove_response(&zero_gain, &traces, &mut d, &opts, false).is_err());
        let mut st = sensor(1.0, 1.0);
        if let Filter::PolesZeros {
            normalization_factor,
            ..
        } = &mut st.filter
        {
            *normalization_factor = 0.0;
        }
        let zero = vec![Response {
            stages: vec![st],
            sensitivity: None,
            polynomial: vec![],
        }];
        remove_response(&zero, &traces, &mut d, &opts, false).unwrap();
        assert!(d[0].iter().all(|&v| v == 0.0));
        let mut d = vec![data(64, 1)];
        remove_response(
            &zero,
            &traces,
            &mut d,
            &options(None, None, true, true),
            false,
        )
        .unwrap();
        assert!(d[0].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn water_level_inversion() {
        // Peak 10, 20 dB: swamp 1.
        let mut h = vec![
            C::new(10.0, 0.0),
            C::new(0.0, 0.5),
            C::new(0.0, 0.0),
            C::new(f64::NAN, 0.0),
        ];
        invert(&mut h, Some(20.0));
        // A NaN peak disables the water level (numpy: NaN comparisons).
        assert_eq!(h[0], C::new(0.1, 0.0));
        assert_eq!(h[1], C::new(0.0, -2.0));
        assert_eq!(h[2], C::new(0.0, 0.0));
        assert!(h[3].is_nan());
        let mut h = vec![
            C::new(10.0, 0.0),
            C::new(0.0, 0.5),
            C::new(0.0, 0.0),
            C::new(2.0, 0.0),
        ];
        invert(&mut h, Some(20.0));
        assert_eq!(h[0], C::new(0.1, 0.0));
        assert!((h[1] - C::new(0.0, -1.0)).norm() < 1e-15);
        assert_eq!(h[2], C::new(0.0, 0.0));
        assert_eq!(h[3], C::new(0.5, 0.0));
        // No water level: 0 at 0 Hz, plain inversion elsewhere.
        let mut h = vec![C::new(4.0, 0.0), C::new(0.0, 2.0), C::new(0.0, 0.0)];
        invert(&mut h, None);
        assert_eq!(h[0], C::new(0.0, 0.0));
        assert_eq!(h[1], C::new(0.0, -0.5));
        assert!(h[2].re.is_infinite());
        let mut empty: Vec<C> = vec![];
        invert(&mut empty, None);
    }

    #[test]
    fn frequency_domain_taper() {
        let l = [1.0, 2.0, 4.0, 6.0];
        assert_eq!(sac_taper(0.5, l), 0.0);
        assert_eq!(sac_taper(1.0, l), 0.0);
        assert!((sac_taper(1.5, l) - 0.5).abs() < 1e-15);
        assert_eq!(sac_taper(3.0, l), 1.0);
        assert!((sac_taper(5.0, l) - 0.5).abs() < 1e-15);
        assert!(sac_taper(6.0, l).abs() < 1e-16);
        assert_eq!(sac_taper(7.0, l), 0.0);
        // f2 == f3: the falling half wins at the shared corner.
        assert_eq!(sac_taper(2.0, [1.0, 2.0, 2.0, 3.0]), 1.0);
    }

    #[test]
    fn parameters_and_traces_are_checked() {
        let bad = [
            RemoveOptions {
                water_level: Some(f64::NAN),
                ..RemoveOptions::default()
            },
            RemoveOptions {
                pre_filt: Some([1.0, 1.0, 2.0, 3.0]),
                ..RemoveOptions::default()
            },
            RemoveOptions {
                pre_filt: Some([1.0, 2.0, 3.0, f64::INFINITY]),
                ..RemoveOptions::default()
            },
            RemoveOptions {
                taper_fraction: 1.5,
                ..RemoveOptions::default()
            },
        ];
        for o in bad {
            assert!(o.validate().is_err(), "{o:?}");
        }
        let no_taper = RemoveOptions {
            taper: false,
            taper_fraction: 7.0,
            ..RemoveOptions::default()
        };
        assert!(no_taper.validate().is_ok());
        let responses = vec![response(1.0, 1.0), Response::default()];
        let o = RemoveOptions::default();
        let t = |response, npts, delta| {
            [TraceSpec {
                response,
                npts,
                delta,
            }]
        };
        for (spec, want) in [
            (t(2, 10, 0.01), "out of range"),
            (t(0, 0, 0.01), "no samples"),
            (t(0, 10, 0.0), "sample interval"),
            (t(1, 10, 0.01), "no stages"),
            (t(0, usize::MAX, 0.01), "too long"),
        ] {
            let e = Removal::new(&responses, &spec, &o).err().unwrap();
            assert!(matches!(e, ResponseError::Trace { index: 0, .. }), "{e}");
            assert!(e.to_string().contains(want), "{e}");
        }
        let mut d = vec![vec![0.0; 5]];
        assert!(remove_response(&responses, &t(0, 6, 0.01), &mut d, &o, false).is_err());
        assert!(remove_response(&responses, &[], &mut d, &o, false).is_err());
    }

    #[test]
    fn concurrency_follows_the_fft_size() {
        let responses = vec![response(1.0, 1.0)];
        let o = RemoveOptions::default();
        let r = Removal::new(
            &responses,
            &[TraceSpec {
                response: 0,
                npts: 100,
                delta: 0.01,
            }],
            &o,
        )
        .unwrap();
        assert_eq!(
            *lock(&r.permits.free),
            CONCURRENT_FFT_BYTES / fft_bytes(200)
        );
        let long = [TraceSpec {
            response: 0,
            npts: 2_000_000,
            delta: 0.01,
        }];
        let r = Removal::new(&responses, &long, &o).unwrap();
        assert_eq!(*lock(&r.permits.free), 2);
        let none = Removal::new(&responses, &[], &o).unwrap();
        assert_eq!(*lock(&none.permits.free), CONCURRENT_FFT_BYTES);
        // Permits block until released.
        let p = Arc::new(Permits::new(1));
        p.acquire();
        let q = Arc::clone(&p);
        let waiter = std::thread::spawn(move || {
            q.acquire();
            q.release();
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        p.release();
        waiter.join().unwrap();
        assert_eq!(*lock(&p.free), 1);
    }

    /// Traces of polynomial responses among others: each is processed as it is
    /// alone, whatever the options for the spectra say.
    #[test]
    fn polynomials_beside_spectra() {
        let sensor = Filter::Polynomial {
            coefficients: vec![3.0, 0.5],
        };
        let barometer = Response {
            stages: vec![Stage::new(1, sensor)],
            sensitivity: None,
            polynomial: vec![],
        };
        let responses = [response(1500.0, 0.1), barometer];
        let specs: Vec<TraceSpec> = [1, 0, 1, 0]
            .map(|response| TraceSpec {
                response,
                npts: 300,
                delta: 0.01,
            })
            .to_vec();
        let raw: Vec<Vec<f64>> = (0..4).map(|k| data(300, k)).collect();
        let opts = RemoveOptions::default();
        for parallel in [false, true] {
            let mut d = raw.clone();
            let seen = remove_response(&responses, &specs, &mut d, &opts, parallel).unwrap();
            let moves: Vec<bool> = seen.iter().map(|d| d.ground_motion).collect();
            assert_eq!(moves, [false, true, false, true]);
            for k in 0..4 {
                let mut alone = vec![raw[k].clone()];
                remove_response(&responses, &specs[k..=k], &mut alone, &opts, false).unwrap();
                assert_eq!(d[k], alone[0]);
            }
            let want: Vec<f64> = raw[2].iter().map(|x| 3.0 + 0.5 * x).collect();
            for (got, want) in d[2].iter().zip(&want) {
                assert!((got - want).abs() <= 1e-12 * want.abs());
            }
        }
    }
}
