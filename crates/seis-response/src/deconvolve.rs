//! ``Trace.remove_response`` on many traces: ObsPy's pipeline (float64,
//! demean, SAC cosine taper, real FFT of ObsPy's length, pre-filter, water
//! level, Nyquist magnitude, inverse FFT), with each distinct inverted
//! response computed once and shared by every trace that needs it.
//!
//! A response is a scalar times shapes ([`crate::plan`]); the inverse
//! spectrum is computed for the shapes (a "key": shapes, unit conversion
//! and frequency grid), and each trace divides by its own scalar. The water
//! level scales with the response, so this equals inverting the whole
//! response (to rounding). Traces may come in any order and more than once:
//! the inverse spectra last used stay ([`KEPT_BYTES`]), with those of the
//! stages behind the first one where several responses share them (one
//! datalogger behind many sensors).

use std::collections::{HashMap, HashSet};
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
use crate::spectrum::{Diagnostics, Plans, convert};

/// About how many bytes of spectra, transforms and idle FFT buffers a removal
/// holds between its traces: those of 90 responses for records of an hour at
/// 100 Hz. What the last trace used stays whatever it takes (0.55 GB for a day
/// at 100 Hz, 0.7 GB where others share its stages behind the first), but for
/// its buffers. The size of the transforms is an estimate: some lengths take
/// more. A trace being processed has its buffers, spectrum and transforms
/// besides.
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
                "water_level: must be finite or None, got {w}"
            )));
        }
        if let Some([f1, f2, f3, f4]) = self.pre_filt
            && !([f1, f2, f3, f4].iter().all(|f| f.is_finite()) && f1 < f2 && f2 <= f3 && f3 < f4)
        {
            return Err(ResponseError::invalid(format!(
                "pre_filt: must be four finite frequencies f1 < f2 <= f3 < f4, got \
                 ({f1}, {f2}, {f3}, {f4})"
            )));
        }
        if self.taper && !(0.0..=1.0).contains(&self.taper_fraction) {
            return Err(ResponseError::invalid(format!(
                "taper_fraction: must be between 0 and 1, got {}",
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

impl Key {
    /// The first stage, which is the sensor, and those behind it.
    fn split(&self) -> (&[usize], &[usize]) {
        self.shapes.split_at(self.shapes.len().min(1))
    }
}

/// A value that its first user makes and that lasts while anyone holds it.
struct Lent<T>(Mutex<Weak<T>>);

impl<T> Default for Lent<T> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<T> Lent<T> {
    fn get(&self, make: impl FnOnce() -> T) -> Arc<T> {
        let mut lent = lock(&self.0);
        lent.upgrade().unwrap_or_else(|| {
            let made = Arc::new(make());
            *lent = Arc::downgrade(&made);
            made
        })
    }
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

impl Workspace {
    fn bytes(&self) -> usize {
        size_of::<f64>() * self.buf.capacity()
            + size_of::<C>() * (self.spec.capacity() + self.scratch.capacity())
    }
}

type Forward = Arc<dyn RealToComplex<f64>>;
type Inverse = Arc<dyn ComplexToReal<f64>>;
/// A spectrum and its place in [`Shared::spectra`].
type Held = (usize, Arc<Vec<C>>);

/// The frequencies of a transform.
struct FftGrid {
    delta: f64,
    nfft: usize,
    span: (f64, f64),
}

/// What the threads that process traces share (see [`Removal::shared`]).
pub struct Shared {
    /// The inverse spectrum of each key, then what several keys have in common
    /// ([`Removal::common`]).
    spectra: Vec<Lent<Vec<C>>>,
    /// The spectra held for traces to come, by their places, the last used at
    /// the end.
    held: Mutex<Vec<Held>>,
    /// The frequencies of each grid, held only while they are used: with
    /// clocks that drift every file can have its own.
    grids: Vec<Lent<Grid<'static>>>,
    /// The transforms of each length in use, planned for its first trace.
    ffts: Mutex<HashMap<usize, (Forward, Inverse)>>,
    /// Idle workspaces (at most one per thread that processed a trace).
    workspaces: Mutex<Vec<Workspace>>,
    /// Bounds the traces processed at once ([`CONCURRENT_FFT_BYTES`]).
    permits: Permits,
}

impl Shared {
    /// For so many spectra on these grids.
    fn new(spectra: usize, grids: &[FftGrid]) -> Self {
        let largest = grids.iter().map(|grid| grid.nfft).max().unwrap_or(0);
        let concurrent = (CONCURRENT_FFT_BYTES / fft_bytes(largest).max(1)).max(2);
        Self {
            spectra: (0..spectra).map(|_| Lent::default()).collect(),
            held: Mutex::default(),
            grids: grids.iter().map(|_| Lent::default()).collect(),
            ffts: Mutex::default(),
            workspaces: Mutex::default(),
            permits: Permits::new(concurrent),
        }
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

    /// Holds a spectrum as the last used.
    fn hold(&self, place: usize, spectrum: Arc<Vec<C>>) {
        let mut held = lock(&self.held);
        held.retain(|&(other, _)| other != place);
        held.push((place, spectrum));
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
    /// The place in [`Shared::spectra`] of what is behind the first stage of
    /// each key, where several keys share it.
    common: Vec<Option<usize>>,
    /// Whether several traces use the spectrum at each place of
    /// [`Shared::spectra`].
    again: Vec<bool>,
    /// The transform lengths that several traces use.
    lengths: HashSet<usize>,
    work: Vec<Work>,
    diagnostics: Vec<Diagnostics>,
    /// See [`KEPT_BYTES`]; the inverse spectrum last used stays whatever it
    /// takes, with what it has in common with others.
    budget: usize,
    /// With the process that made it (see [`Removal::shared`]).
    shared: Mutex<(u32, Arc<Shared>)>,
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
                    let span = Grid::fft_span(spec.delta, nfft);
                    grids.push(FftGrid {
                        delta: spec.delta,
                        nfft,
                        span: span.map_err(|e| err(e.message().into()))?,
                    });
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
        let mut again = Vec::new();
        let (mut seen, mut lengths) = (HashSet::new(), HashSet::new());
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
            if !seen.insert(grids[trace_grid[t]].nfft) {
                lengths.insert(grids[trace_grid[t]].nfft);
            }
            let k = match key_index.get(&key) {
                Some(&k) => {
                    again[k] = true;
                    k
                }
                None => {
                    keys.push(key.clone());
                    again.push(false);
                    key_index.insert(key, keys.len() - 1);
                    keys.len() - 1
                }
            };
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
        let mut users: HashMap<(&[usize], usize), Vec<usize>> = HashMap::new();
        for (k, key) in keys.iter().enumerate() {
            users.entry((key.split().1, key.grid)).or_default().push(k);
        }
        let (mut common, mut spectra) = (vec![None; keys.len()], keys.len());
        for ((rest, _), of) in users {
            if of.len() > 1 && !rest.is_empty() {
                of.iter().for_each(|&k| common[k] = Some(spectra));
                spectra += 1;
                again.push(true);
            }
        }
        let shared = Shared::new(spectra, &grids);
        Ok(Self {
            opts: *opts,
            plans,
            grids,
            keys,
            common,
            again,
            lengths,
            work,
            diagnostics,
            budget: KEPT_BYTES,
            shared: Mutex::new((std::process::id(), Arc::new(shared))),
        })
    }

    /// The diagnostics of each trace's response on its grid.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostics] {
        &self.diagnostics
    }

    /// What the threads of this process share. A forked child makes its own:
    /// it has none of the threads that hold the locks and permits of its
    /// parent, so it would wait forever. Python calls this before it lets go
    /// of its interpreter lock, which a thread that forks holds: so no fork
    /// finds the lock in here taken.
    pub fn shared(&self) -> Arc<Shared> {
        let mut made = lock(&self.shared);
        let process = std::process::id();
        if made.0 != process {
            let own = Shared::new(made.1.spectra.len(), &self.grids);
            // (what was inherited goes, unless a thread of the parent was using
            // it: that thread's own Arc then stays for good)
            *made = (process, Arc::new(own));
        }
        Arc::clone(&made.1)
    }

    /// The inverse spectrum of key `k`, computed on first use.
    fn inverse(&self, shared: &Shared, k: usize) -> Arc<Vec<C>> {
        shared.spectra[k].get(|| {
            let key = &self.keys[k];
            let FftGrid { delta, nfft, .. } = self.grids[key.grid];
            let fft = || Grid::fft(delta, nfft).expect("checked when planned");
            let grid = &*shared.grids[key.grid].get(fft);
            let multiply = |h: &mut Vec<C>, stages: &[usize]| {
                for &s in stages {
                    let stage = self.plans.shapes[s].on(grid);
                    h.iter_mut().zip(&stage).for_each(|(z, v)| *z *= v);
                }
            };
            // (the first stage comes last, whether others share the rest or not:
            // the order of the products changes their last bits)
            let (first, rest) = key.split();
            let behind = || {
                let mut h = vec![C::new(1.0, 0.0); grid.len()];
                multiply(&mut h, rest);
                h
            };
            let mut h = match self.common[k] {
                None => behind(),
                Some(place) => {
                    let common = shared.spectra[place].get(behind);
                    shared.hold(place, Arc::clone(&common));
                    common.to_vec()
                }
            };
            multiply(&mut h, first);
            if let Some(scalar) = key.folded {
                h.iter_mut().for_each(|z| *z *= f64::from_bits(scalar));
            }
            convert(&mut h, grid.frequencies(), key.power);
            invert(&mut h, self.opts.water_level);
            if let Some(limits) = self.opts.pre_filt {
                for (z, &f) in h.iter_mut().zip(grid.frequencies()) {
                    *z *= sac_taper(f, limits);
                }
            }
            h
        })
    }

    /// Holds what a trace of key `k` used for traces to come. Past an eighth of
    /// the budget lets go of the spectra that only one trace uses, which serve
    /// a patch that is used again; past the budget of the workspaces, then of
    /// the spectra used the longest ago.
    fn keep(
        &self,
        shared: &Shared,
        k: usize,
        inverse: Arc<Vec<C>>,
        transforms: (Forward, Inverse),
        workspace: Workspace,
    ) {
        // (one lock from here on: what is held last is what this trace used)
        let mut held = lock(&shared.held);
        let common = held.iter().position(|&(p, _)| Some(p) == self.common[k]);
        let common = common.map(|i| held.remove(i));
        held.retain(|&(place, _)| place != k);
        held.push((k, inverse));
        held.extend(common);
        let least = held.iter().rev().position(|&(p, _)| p == k).unwrap_or(0) + 1;
        let mut ffts = lock(&shared.ffts);
        // (another thread may have let go of them since)
        ffts.entry(self.grids[self.keys[k].grid].nfft)
            .or_insert(transforms);
        let bytes = |held: &[Held], ffts: &HashMap<usize, (Forward, Inverse)>| {
            let spectra: usize = held.iter().map(|(_, s)| s.len()).sum();
            // (the transforms of a length take about as much as three spectra)
            let transforms: usize = ffts.keys().map(|nfft| 3 * (nfft / 2 + 1)).sum();
            size_of::<C>() * (spectra + transforms)
        };
        let of_held =
            |held: &[Held], nfft: usize| held.iter().any(|(_, s)| s.len() == nfft / 2 + 1);
        while bytes(&held, &ffts) > self.budget / 8 {
            let before = held.len() - least;
            let Some(i) = held[..before].iter().position(|&(p, _)| !self.again[p]) else {
                break;
            };
            held.remove(i);
            ffts.retain(|nfft, _| self.lengths.contains(nfft) || of_held(&held, *nfft));
        }
        let mut workspaces = lock(&shared.workspaces);
        workspaces.push(workspace);
        let idle = |all: &[Workspace]| all.iter().map(Workspace::bytes).sum::<usize>();
        while bytes(&held, &ffts) + idle(&workspaces) > self.budget {
            if workspaces.pop().is_some() {
                continue;
            }
            let more = held.len() > least;
            if more {
                held.remove(0);
            }
            ffts.retain(|nfft, _| of_held(&held, *nfft));
            if !more {
                break;
            }
        }
    }

    /// Removes the response from trace `t`, whose float64 samples `data`
    /// (as many as the trace's `npts`) are replaced by the result.
    pub fn process(&self, shared: &Shared, t: usize, data: &mut [f64]) {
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
        shared.permits.acquire();
        let inv = self.inverse(shared, k);
        if self.opts.zero_mean {
            let m = pairwise(data) / n as f64;
            data.iter_mut().for_each(|x| *x -= m);
        }
        if self.opts.taper {
            cosine_taper_apply(data, self.opts.taper_fraction, false, true);
        }
        let (forward, backward) = shared.transforms(nfft);
        let mut ws = lock(&shared.workspaces).pop().unwrap_or_default();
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
        backward
            .process_with_scratch(spec, buf, &mut scratch[..backward.get_scratch_len()])
            .expect("buffer lengths from the plan, zero imaginary ends");
        data.copy_from_slice(&buf[..n]);
        self.keep(shared, k, inv, (forward, backward), ws);
        shared.permits.release();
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
    let removal = Removal::new(responses, traces, opts)?;
    let shared = removal.shared();
    let run = |(t, d): (usize, &mut Vec<f64>)| removal.process(&shared, t, d);
    if parallel {
        data.par_iter_mut().enumerate().for_each(run);
    } else {
        data.iter_mut().enumerate().for_each(run);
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

    /// The places of the spectra held, the last used at the end.
    fn held(r: &Removal) -> Vec<usize> {
        lock(&r.shared().held).iter().map(|&(p, _)| p).collect()
    }

    #[test]
    fn spectra_are_shared() {
        // Two calibrations of one instrument, another sensor on its
        // datalogger, and one that has nothing in common with them.
        let mut other = response(700.0, 0.1);
        other.stages[1] = fir(2, 32);
        let responses = vec![
            response(1500.0, 1.0),
            response(1600.0, 1.0),
            response(800.0, 0.2),
            other,
        ];
        let traces: Vec<TraceSpec> = [2, 0, 1, 2, 3]
            .iter()
            .map(|&response| TraceSpec {
                response,
                npts: 100,
                delta: 0.01,
            })
            .collect();
        let o = RemoveOptions::default();
        let r = Removal::new(&responses, &traces, &o).unwrap();
        let key = |w: &Work| match w {
            Work::Spectrum { key, .. } => Some(*key),
            Work::Polynomial(_) => None,
        };
        let of: Vec<_> = r.work.iter().filter_map(key).collect();
        assert_eq!(of, vec![0, 1, 1, 0, 2]);
        assert_eq!(r.common, [Some(3), Some(3), None]);
        let mut made = vec![];
        for (t, want) in [
            (0, vec![0, 3]),
            (2, vec![0, 1, 3]),
            (1, vec![0, 1, 3]),
            (4, vec![0, 1, 3, 2]),
            (3, vec![1, 2, 0, 3]),
        ] {
            let mut d = data(100, t as u64);
            let mut alone = vec![d.clone()];
            r.process(&r.shared(), t, &mut d);
            remove_response(&responses, &traces[t..=t], &mut alone, &o, false).unwrap();
            assert_eq!(d, alone[0], "trace {t}");
            assert_eq!(held(&r), want, "trace {t}");
            // (computed once, for the first trace)
            made.push(r.shared().spectra[3].get(|| unreachable!()).as_ptr());
        }
        assert!(made.iter().all(|&at| at == made[0]));
        // The frequencies are not kept.
        let in_use = |grid: &Lent<_>| lock(&grid.0).strong_count() > 0;
        assert!(!r.shared().grids.iter().any(in_use));
    }

    #[test]
    fn the_spectra_last_used_are_held() {
        let responses = vec![
            response(1500.0, 1.0),
            response(800.0, 0.2),
            response(700.0, 0.1),
        ];
        // (each twice: what one trace alone uses is not held)
        let traces: Vec<TraceSpec> = [0, 1, 2, 0, 0, 1, 2, 0]
            .iter()
            .zip([100, 100, 300, 300, 100, 100, 300, 300])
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
        // Of 100 samples two inverse spectra, what they share and the
        // transforms, which take three; and of 300.
        for (budget, left, lengths) in [(0, 2, 1), (6 * 16 * 101, 3, 1), (1 << 20, 6, 2)] {
            let mut r = Removal::new(&responses, &traces, &o).unwrap();
            r.budget = budget;
            for t in [2, 3, 0, 1, 1, 3, 2, 0, 1] {
                let mut d = base[t].clone();
                r.process(&r.shared(), t, &mut d);
                assert_eq!(d, once[t], "trace {t}, {budget} bytes");
                let Work::Spectrum { key, .. } = r.work[t] else {
                    panic!("no spectrum");
                };
                let places = held(&r);
                assert_eq!(places[places.len() - 2..], [key, r.common[key].unwrap()]);
            }
            assert_eq!(held(&r).len(), left, "{budget} bytes");
            assert_eq!(lock(&r.shared().ffts).len(), lengths);
        }
    }

    /// Records of a data centre seldom have one length: each has its own
    /// spectrum and transforms, which are held only while they are small.
    #[test]
    fn what_one_trace_uses_goes_first() {
        let responses = vec![response(1500.0, 1.0)];
        let lengths = [100, 200, 300, 400, 400];
        let traces: Vec<TraceSpec> = lengths
            .iter()
            .map(|&npts| TraceSpec {
                response: 0,
                npts,
                delta: 0.01,
            })
            .collect();
        let o = RemoveOptions::default();
        let mut r = Removal::new(&responses, &traces, &o).unwrap();
        // (the budget is enough for all, an eighth of it for none)
        r.budget = 1 << 17;
        for (t, spectra) in [(0, 1), (1, 1), (3, 1), (2, 2), (4, 1), (0, 2)] {
            r.process(&r.shared(), t, &mut data(lengths[t], 1));
            assert_eq!(held(&r).len(), spectra, "after trace {t}");
            assert_eq!(lock(&r.shared().ffts).len(), spectra, "after trace {t}");
        }
        let r = Removal::new(&responses, &traces, &o).unwrap();
        for (t, &npts) in lengths.iter().enumerate() {
            r.process(&r.shared(), t, &mut data(npts, 1));
        }
        assert_eq!(held(&r).len(), 4);
    }

    /// Two traces that have the stages behind the sensor in common, whatever
    /// another thread let go of before one of them is held.
    #[test]
    fn what_a_trace_used_is_held_after_others_let_go_of_it() {
        let responses = vec![response(1500.0, 1.0), response(800.0, 0.2)];
        let spec = |response| TraceSpec {
            response,
            npts: 100,
            delta: 0.01,
        };
        let o = RemoveOptions::default();
        let mut r = Removal::new(&responses, &[spec(0), spec(1)], &o).unwrap();
        r.budget = 0;
        let shared = r.shared();
        let (a, plans) = (r.inverse(&shared, 0), shared.transforms(200));
        r.process(&shared, 1, &mut data(100, 1));
        assert_eq!(held(&r), [1, 2]);
        lock(&shared.ffts).clear();
        r.keep(
            &shared,
            0,
            Arc::clone(&a),
            plans.clone(),
            Workspace::default(),
        );
        assert_eq!(held(&r), [0, 2]);
        assert!(Arc::ptr_eq(&shared.transforms(200).0, &plans.0));
        // (and where what they share has gone too)
        lock(&shared.held).clear();
        r.keep(&shared, 0, a, plans, Workspace::default());
        assert_eq!(held(&r), [0]);
    }

    #[test]
    fn results_are_the_same_to_the_bit_while_threads_let_go() {
        let responses = vec![response(1500.0, 1.0), response(800.0, 0.2)];
        let traces: Vec<TraceSpec> = (0..24)
            .map(|t| TraceSpec {
                response: t % 2,
                npts: 100 + 37 * (t / 3),
                delta: 0.01,
            })
            .collect();
        let o = RemoveOptions::default();
        let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let alone: Vec<_> = (traces.iter().enumerate())
            .map(|(t, s)| {
                let mut one = vec![data(s.npts, t as u64)];
                let spec = std::slice::from_ref(s);
                remove_response(&responses, spec, &mut one, &o, false).unwrap();
                bits(&one[0])
            })
            .collect();
        for budget in [0, 1 << 14, KEPT_BYTES] {
            let mut r = Removal::new(&responses, &traces, &o).unwrap();
            r.budget = budget;
            (0..24 * 40).into_par_iter().for_each(|i| {
                let t = i * 7 % 24;
                let mut x = data(traces[t].npts, t as u64);
                r.process(&r.shared(), t, &mut x);
                assert_eq!(bits(&x), alone[t], "trace {t}, {budget} bytes");
            });
        }
    }

    #[test]
    fn idle_buffers_count_as_held() {
        let responses = vec![response(1500.0, 1.0)];
        let spec = || TraceSpec {
            response: 0,
            npts: 100,
            delta: 0.01,
        };
        let o = RemoveOptions::default();
        // the spectrum and the transforms of 200 points, and the buffers
        let spectra = 4 * 16 * 101;
        for (budget, idle) in [(0, 0), (spectra, 0), (spectra + (1 << 14), 1)] {
            let mut r = Removal::new(&responses, &[spec(), spec()], &o).unwrap();
            r.budget = budget;
            for t in [0, 1, 0] {
                r.process(&r.shared(), t, &mut data(100, 1));
                let shared = r.shared();
                assert_eq!(lock(&shared.workspaces).len(), idle, "{budget} bytes");
                assert_eq!((held(&r).len(), lock(&shared.ffts).len()), (1, 1));
            }
        }
    }

    /// As a child that is forked while threads of its parent are at work: it
    /// inherits what they hold, but not them.
    #[test]
    fn another_process_does_not_wait_for_threads_of_this_one() {
        let responses = [response(1500.0, 1.0)];
        let trace = [TraceSpec {
            response: 0,
            npts: 100,
            delta: 0.01,
        }];
        let r = Removal::new(&responses, &trace, &RemoveOptions::default()).unwrap();
        let mut once = data(100, 1);
        r.process(&r.shared(), 0, &mut once);
        // What no thread is using is not kept beside the child's own.
        let idle = Arc::downgrade(&r.shared());
        lock(&r.shared).0 += 1;
        drop(r.shared());
        assert!(idle.upgrade().is_none());
        let parent = r.shared();
        let _spectrum = lock(&parent.spectra[0].0);
        let _transforms = lock(&parent.ffts);
        *lock(&parent.permits.free) = 0;
        lock(&r.shared).0 += 1;
        let mut d = data(100, 1);
        r.process(&r.shared(), 0, &mut d);
        assert_eq!(d, once);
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
            *lock(&r.shared().permits.free),
            CONCURRENT_FFT_BYTES / fft_bytes(200)
        );
        let long = [TraceSpec {
            response: 0,
            npts: 2_000_000,
            delta: 0.01,
        }];
        let r = Removal::new(&responses, &long, &o).unwrap();
        assert_eq!(*lock(&r.shared().permits.free), 2);
        let none = Removal::new(&responses, &[], &o).unwrap();
        assert_eq!(*lock(&none.shared().permits.free), CONCURRENT_FFT_BYTES);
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
