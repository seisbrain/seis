//! Green's functions of a layered earth by wavenumber integration: a Rust
//! port of `hspec96` (with the parts of `hprep96` and `hpulse96` it needs)
//! from Computer Programs in Seismology by Robert B. Herrmann.
//!
//! Herrmann, R. B. (2013). Computer Programs in Seismology: An evolving
//! tool for instruction and research. Seismological Research Letters, 84,
//! 1081-1088, doi:10.1785/0220110096.
//!
//! The original is distributed under the MIT License
//! (<https://github.com/rbherrmann/ComputerProgramsSeismology>), whose
//! notice is kept here and in `LICENSE-CPS`:
//!
//! > Copyright (c) 2024 Robert B. Herrmann
//! >
//! > Permission is hereby granted, free of charge, to any person obtaining
//! > a copy of this software and associated documentation files (the
//! > "Software"), to deal in the Software without restriction, including
//! > without limitation the rights to use, copy, modify, merge, publish,
//! > distribute, sublicense, and/or sell copies of the Software, and to
//! > permit persons to whom the Software is furnished to do so, subject to
//! > the following conditions:
//! >
//! > The above copyright notice and this permission notice shall be
//! > included in all copies or substantial portions of the Software.
//! >
//! > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! > EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//! > MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//! > IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! > CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! > TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//! > SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//!
//! The rest of seis is GPL-3.0-only, and so is this crate as a whole.
//!
//! The Bessel functions, the FFT and the first-arrival times are not ported
//! (hspec96's Bessel functions are Abramowitz and Stegun's polynomial
//! approximations, its FFT is Brenner's routine): they are written from the
//! mathematics or come from `realfft`. See `PORTING.md`.
//!
//! [`compute`] returns, for every (source depth, receiver depth, distance),
//! the displacement for a unit step source in seis's basis convention (see
//! [`Component`]), in m per N·m or m per N.

mod bessel;
mod integrate;
mod kernel;
mod model;

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex64 as C;
use std::f64::consts::PI;

pub use kernel::Boundary;
pub use model::Model;

use integrate::{PairModel, Plan};
use model::{Layer, insert, layer_index, slowest};

/// Errors of [`compute`].
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum Error {
    /// The velocity model is invalid.
    #[error("{0}")]
    Model(String),
    /// A request or parameter is invalid.
    #[error("{0}")]
    Input(String),
}

/// One basis trace: the response at azimuth 0 (north) to one elementary
/// source, with Z up, R away from the source and T 90° clockwise from R
/// seen from above. Moment tensors are in x north, y east, z down.
///
/// | Basis | Response |
/// |---|---|
/// | ZSS, RSS | to Mxx = 1, Myy = -1 |
/// | TSS | T to Mxy = -1 |
/// | ZDS, RDS | to Mxz = 1 |
/// | TDS | T to Myz = -1 |
/// | ZDD, RDD | to Mzz = 2, Mxx = Myy = -1 |
/// | ZEX, REX | to Mxx = Myy = Mzz = 1 |
/// | ZVF, RVF | to a unit upward force |
/// | ZHF, RHF | to a unit force along R (north) |
/// | THF | to a unit force along T (east) |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Component {
    Zss,
    Rss,
    Tss,
    Zds,
    Rds,
    Tds,
    Zdd,
    Rdd,
    Zex,
    Rex,
    Zvf,
    Rvf,
    Zhf,
    Rhf,
    Thf,
}

impl Component {
    /// Every component, in seis's order.
    pub const ALL: [Component; 15] = [
        Component::Zss,
        Component::Rss,
        Component::Tss,
        Component::Zds,
        Component::Rds,
        Component::Tds,
        Component::Zdd,
        Component::Rdd,
        Component::Zex,
        Component::Rex,
        Component::Zvf,
        Component::Rvf,
        Component::Zhf,
        Component::Rhf,
        Component::Thf,
    ];

    /// The name, e.g. `"ZSS"`.
    pub fn name(self) -> &'static str {
        NAMES[self as usize]
    }

    /// The component named `name` (upper case).
    pub fn from_name(name: &str) -> Option<Component> {
        NAMES
            .iter()
            .position(|n| *n == name)
            .map(|i| Component::ALL[i])
    }

    /// Where hspec96 puts it (its order ZDD RDD ZDS RDS TDS ZSS RSS TSS ZEX
    /// REX ZVF RVF ZHF RHF THF) and the factor from hspec96's units (cm for
    /// 1e20 dyne-cm or 1e15 dyne, with a model in km, km/s and g/cm³) and
    /// signs (a downward vertical force; T for a force along +T is -THF) to
    /// seis's.
    fn cps_index(self) -> (usize, f64) {
        const M: f64 = 1.0e-15;
        const F: f64 = 1.0e-12;
        match self {
            Component::Zdd => (0, M),
            Component::Rdd => (1, M),
            Component::Zds => (2, M),
            Component::Rds => (3, M),
            Component::Tds => (4, M),
            Component::Zss => (5, M),
            Component::Rss => (6, M),
            Component::Tss => (7, M),
            Component::Zex => (8, M),
            Component::Rex => (9, M),
            Component::Zvf => (10, -F),
            Component::Rvf => (11, -F),
            Component::Zhf => (12, F),
            Component::Rhf => (13, F),
            Component::Thf => (14, -F),
        }
    }
}

const NAMES: [&str; 15] = [
    "ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD", "ZEX", "REX", "ZVF", "RVF", "ZHF",
    "RHF", "THF",
];

/// The controls of the computation (hprep96's and hspec96's options), in SI
/// units.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Time-domain damping: the imaginary frequency is `alp / T`, T the FFT
    /// period (hprep96 `-ALP`), padded as `seis_greens::band::fft_length`
    /// says unless legacy.
    pub alp: f64,
    /// Bouchon's source spacing L in m: the wavenumber step is 2π/L
    /// (hprep96 `-XL`); `None` to choose it from the distances and the
    /// window (hprep96's `estlen`).
    pub xleng: Option<f64>,
    /// The upper wavenumber at high frequency, as a multiple of ω/vmin
    /// (hprep96 `-XF`).
    pub xfac: f64,
    /// The top of the flat band, in Hz: the spectrum is tapered to zero
    /// between it and twice it (with `legacy_hspec96`, hspec96's highest
    /// frequency, cut off there); at most half the Nyquist frequency
    /// (unless legacy), which is the default (the Nyquist frequency if
    /// legacy).
    pub max_frequency: Option<f64>,
    /// Futterman's causal attenuation; false for the non-causal operator
    /// (hspec96 `-N`).
    pub causal_q: bool,
    /// The reference frequency of the causal attenuation, in Hz.
    pub reference_frequency: f64,
    /// The boundary condition at the top of the model (hprep96 `-TF`,
    /// `-TH`, `-TR`).
    pub top_boundary: Boundary,
    /// The boundary condition at the bottom (hprep96 `-BH`, `-BF`, `-BR`).
    pub bottom_boundary: Boundary,
    /// The time (s, at least 0) from the start of each trace to its first
    /// P arrival, or to distance / `reduction_velocity` when that is set
    /// (hprep96's `TSHIFT` is `-lead`); `None` for
    /// `seis_greens::band::LEAD_PERIODS` periods of `max_frequency`.
    pub lead: Option<f64>,
    /// The reduction velocity in m/s (hprep96's `VRED`; infinity for traces
    /// that all start at `-lead`), `None` to start at the first P arrival.
    pub reduction_velocity: Option<f64>,
    /// Reproduce hprep96, hspec96 and hpulse96 where the rewrite improves
    /// them (see `PORTING.md`): no taper at the top of the band, no
    /// correction of the static offset aliased from the following FFT
    /// windows, hprep96's automatic `xleng`, and wavenumbers up to hspec96's
    /// limits at every frequency.
    pub legacy_hspec96: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            alp: 2.5,
            xleng: None,
            xfac: 4.0,
            max_frequency: None,
            causal_q: true,
            reference_frequency: 1.0,
            top_boundary: Boundary::Free,
            bottom_boundary: Boundary::Halfspace,
            lead: None,
            reduction_velocity: None,
            legacy_hspec96: false,
        }
    }
}

impl Params {
    /// Check the values.
    pub fn validate(&self) -> Result<(), Error> {
        let positive = |v: f64, name: &str| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(Error::Input(format!("{name}: must be finite and positive")))
            }
        };
        positive(self.alp, "alp")?;
        if self.alp > MAX_ALP {
            return Err(Error::Input(format!(
                "alp: must be at most {MAX_ALP}: the damping is undone by a factor up to \
                 exp(alp), which amplifies rounding errors"
            )));
        }
        positive(self.xfac, "xfac")?;
        positive(self.reference_frequency, "reference_frequency")?;
        if let Some(v) = self.xleng {
            positive(v, "xleng")?;
        }
        if let Some(v) = self.max_frequency {
            positive(v, "max_frequency")?;
        }
        if let Some(v) = self.reduction_velocity
            && v.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return Err(Error::Input(
                "reduction_velocity: must be positive (infinity: t0 = -lead)".into(),
            ));
        }
        if let Some(v) = self.lead
            && !(v.is_finite() && v >= 0.0)
        {
            return Err(Error::Input("lead: must be finite and at least 0".into()));
        }
        Ok(())
    }
}

/// What to compute: the grid, the sampling and the components.
#[derive(Clone, Debug)]
pub struct Request<'a> {
    /// Source depths in m, below the model's first top (the store
    /// convention).
    pub source_depths: &'a [f64],
    /// Receiver depths in m, as the source depths.
    pub receiver_depths: &'a [f64],
    /// Horizontal distances in m.
    pub distances: &'a [f64],
    /// Sampling interval in s.
    pub dt: f64,
    /// Samples per trace.
    pub n: usize,
    /// The components, in output order.
    pub components: &'a [Component],
}

/// The fraction of the computed band, at its top, over which the
/// half-cosine taper of `seis_greens::band::band` takes the response to
/// zero: the traces are flat to half the band, `max_frequency`. A narrower
/// taper rings longer before each arrival, and that ringing wraps to the
/// end of the window, amplified by the damping, where it spoils the static
/// displacement (see `PORTING.md`).
pub const TAPER: f64 = 0.5;

/// The periods of `max_frequency` the FFT keeps between the window's end
/// and the static displacement's sample, and between that sample and the
/// first arrival wrapped around from the next period, whose band-limited
/// onset reaches back that far (the windows may start one period before
/// their first arrival). At most `seis_greens::band::MAX_PADDED_SAMPLES` samples, as
/// the band's own padding: a band below 1/16384 of the sampling rate keeps
/// fewer periods.
const STATIC_GUARD_PERIODS: f64 = 4.0;

/// The largest `alp` accepted.
pub const MAX_ALP: f64 = 10.0;

/// The most kernel evaluations and Bessel sums (over wavenumber,
/// frequency, depth pair and distance) a call may need: some minutes on
/// one core.
pub const MAX_WORK: f64 = 1.0e10;

/// The largest grid and trace accepted (a guard against requests that
/// cannot fit in memory).
pub const MAX_SAMPLES: usize = 1 << 24;

/// The most float64 values the output (and so the spectra) or the layer
/// models of a call may hold (16 GB each).
pub const MAX_VALUES: f64 = 2.0e9;

/// The result of [`compute`].
#[derive(Clone, Debug)]
pub struct Output {
    /// The step-response displacement, shape `(ns, nr, nd, nc, n)`.
    pub data: Vec<f64>,
    /// The time of sample 0 after the origin time, shape `(ns, nr, nd)`.
    pub t0: Vec<f64>,
    /// The displacement after the window (halfway from its end to the end of
    /// the FFT period; at the end with `legacy_hspec96`), shape
    /// `(ns, nr, nd, nc)`.
    pub static_: Vec<f64>,
    /// The top of the flat band of the traces (Hz), as requested (with
    /// `legacy_hspec96`, the highest frequency computed, on the FFT grid).
    pub max_frequency: f64,
    /// The wavenumber spacing parameter used (m).
    pub xleng: f64,
    /// The FFT length (a power of two, at least `n`; padded as
    /// `seis_greens::band::fft_length` says unless legacy).
    pub nfft: usize,
    /// The damping (1/s).
    pub alpha: f64,
    /// Per depth pair, shape `(ns, nr)`: whether the low-frequency
    /// wavenumber cap ends the sum below what the static displacement
    /// needs, so that the static and the late displacement may be far off
    /// (source and receiver at one depth under a free surface, or near it
    /// with one of them on it; PORTING.md 16). Never with `legacy_hspec96`.
    pub cap_limited: Vec<bool>,
}

fn check_request(req: &Request) -> Result<(), Error> {
    let depth_ok = |d: &f64| d.is_finite() && *d >= 0.0;
    let distance_ok = |d: &f64| d.is_finite() && *d >= 0.0;
    if req.source_depths.is_empty() || req.receiver_depths.is_empty() || req.distances.is_empty() {
        return Err(Error::Input(
            "source_depths, receiver_depths and distances must not be empty".into(),
        ));
    }
    if !req.source_depths.iter().all(depth_ok) || !req.receiver_depths.iter().all(depth_ok) {
        return Err(Error::Input(
            "depths: must be finite and not negative (below the model top)".into(),
        ));
    }
    if !req.distances.iter().all(distance_ok) {
        return Err(Error::Input(
            "distances: must be finite and non-negative".into(),
        ));
    }
    if !(req.dt.is_finite() && req.dt > 0.0) {
        return Err(Error::Input("dt: must be finite and positive".into()));
    }
    if req.n < 2 || req.n > MAX_SAMPLES {
        return Err(Error::Input(format!(
            "a trace needs 2 to {MAX_SAMPLES} samples, not {}",
            req.n
        )));
    }
    if req.components.is_empty() {
        return Err(Error::Input("no components requested".into()));
    }
    let traces = req.source_depths.len() as f64
        * req.receiver_depths.len() as f64
        * req.distances.len() as f64
        * req.components.len() as f64;
    if traces * req.n.next_power_of_two() as f64 > MAX_VALUES {
        return Err(Error::Input(
            "the request is too large: split it into several calls".into(),
        ));
    }
    Ok(())
}

/// Whether two layers have the same properties (their boundary reflects
/// nothing).
fn same_properties(a: &Layer, b: &Layer) -> bool {
    (a.a, a.b, a.rho, a.qa, a.qb) == (b.a, b.b, b.rho, b.qa, b.qb)
}

/// The layers with identical neighbours merged (a half-space that
/// continues the layer above it stays a half-space).
fn distinct_layers(layers: &[Layer]) -> Vec<Layer> {
    let mut out: Vec<Layer> = Vec::with_capacity(layers.len());
    for l in layers {
        match out.last_mut() {
            Some(last) if same_properties(last, l) => {
                last.d = if l.d == 0.0 { 0.0 } else { last.d + l.d };
            }
            _ => out.push(*l),
        }
    }
    out
}

/// The first P arrival (s) between depths `hs` and `hr` at distance `x`
/// (km), hspec96's `frstar` (`seis_greens::traveltime`, shared with the
/// other engines).
fn first_p(model: &Model, hs: f64, hr: f64, x: f64) -> f64 {
    seis_greens::traveltime::first_p(&model.top, &model.vp, hs * 1000.0, hr * 1000.0, x * 1000.0)
}

/// hprep96's `estlen`: the smallest L >= 2 r_max for which the first
/// arrival from the nearest periodic image (at L - r_max) comes after the
/// last sample of every trace.
fn estimate_xleng(model: &Model, sd: &[f64], rd: &[f64], rmax: f64, tmax: f64) -> f64 {
    let vmax = model.vp.iter().fold(0.0, |m: f64, v| m.max(v / 1000.0));
    let mut xleng = (2.0 * rmax).max(tmax * vmax);
    for _ in 0..200 {
        let mut tfirst = f64::INFINITY;
        for &hs in sd {
            for &hr in rd {
                tfirst = tfirst.min(first_p(model, hs, hr, xleng - rmax));
            }
        }
        if tfirst >= tmax {
            break;
        }
        xleng *= 1.25;
    }
    xleng.max(2.0 * rmax)
}

/// Compute the step-response basis traces of a layered model.
///
/// Parallel over frequencies, then over traces; the result does not depend
/// on the number of threads.
pub fn compute(model: &Model, req: &Request, params: &Params) -> Result<Output, Error> {
    model.validate()?;
    params.validate()?;
    check_request(req)?;
    let base = model.layers();
    // what grows with the layers before the work estimate: the first
    // arrivals (quadratic in the layers, per trace and per xleng trial)
    // and a model per depth pair
    let nl = base.len() as f64 + 2.0;
    let npairs = (req.source_depths.len() * req.receiver_depths.len()) as f64;
    let ntraces = npairs * req.distances.len() as f64;
    if (ntraces + 200.0 * npairs) * nl * nl > MAX_WORK || npairs * nl * 6.0 > MAX_VALUES {
        return Err(Error::Input(
            "too many depth pairs and distances for this many layers: split the request".into(),
        ));
    }
    // working units: km and s
    let sd: Vec<f64> = req.source_depths.iter().map(|d| d / 1000.0).collect();
    let rd: Vec<f64> = req.receiver_depths.iter().map(|d| d / 1000.0).collect();
    let dist: Vec<f64> = req.distances.iter().map(|d| d / 1000.0).collect();
    let (ns, nr, nd, nc, n) = (sd.len(), rd.len(), dist.len(), req.components.len(), req.n);
    let dt = req.dt;
    let legacy = params.legacy_hspec96;
    // the top of the flat band (not legacy)
    let fmax = params
        .max_frequency
        .unwrap_or(seis_greens::band::MAX_FREQUENCY_FRACTION / dt);
    if !legacy && fmax > seis_greens::band::MAX_FREQUENCY_FRACTION / dt * (1.0 + 1e-9) {
        return Err(Error::Input(format!(
            "max_frequency: must be at most half the Nyquist frequency ({} Hz): the taper \
             above it reaches twice it",
            0.25 / dt
        )));
    }
    // trace start times
    let lead = params
        .lead
        .unwrap_or(seis_greens::band::LEAD_PERIODS / fmax);
    let least = seis_greens::band::MIN_LEAD_PERIODS / fmax;
    let mut t0 = Vec::with_capacity(ns * nr * nd);
    for &hs in &sd {
        for &hr in &rd {
            for &r in &dist {
                let tp = first_p(model, hs, hr, r);
                let start = params.reduction_velocity.map_or(tp, |v| r / (v / 1000.0)) - lead;
                // the band-limited response rings before the arrival, and
                // the inverse FFT wraps what comes before a trace into it,
                // amplified by the damping (the original allows it)
                // (beyond rounding)
                if !legacy && start + least > tp + 1e-9 * tp.max(1.0) {
                    return Err(Error::Input(format!(
                        "a trace would start at {start:.3} s, less than 1 / max_frequency \
                         ({least:.3} s) before its first P arrival at {tp:.3} s (source depth {} \
                         m, receiver depth {} m, distance {} m): raise lead or \
                         reduction_velocity, as the band-limited response rings before the arrival",
                        hs * 1000.0,
                        hr * 1000.0,
                        r * 1000.0
                    )));
                }
                t0.push(start);
            }
        }
    }
    let end = t0.iter().copied().fold(f64::NEG_INFINITY, f64::max) + (n - 1) as f64 * dt;
    if !(end.is_finite() && (2 * n) as f64 * dt < f64::MAX) {
        return Err(Error::Input(
            "the traces must end at a finite time after the origin time: lower lead or \
             the number of samples, or raise the sampling rate"
                .into(),
        ));
    }
    // the time from each trace's start to the settling of its step
    // response, after which its static is read (not legacy)
    let vs_min = model.vs.iter().copied().fold(f64::INFINITY, f64::min);
    let mut settle = Vec::with_capacity(t0.len());
    for &hs in &sd {
        for &hr in &rd {
            for &r in &dist {
                let at = seis_greens::band::settle_time(1000.0 * r.hypot(hs - hr), vs_min);
                settle.push(at - t0[settle.len()]);
            }
        }
    }
    // the FFT: hspec96's, the window's next power of two, if legacy;
    // otherwise padded as `seis_greens::band::fft_length` says, so that the
    // damping undone after the band limit hardly weights it, the errors of
    // the spectra are not amplified at the end of late windows and the
    // waves after the windows do not wrap into them, and by
    // STATIC_GUARD_PERIODS on either side of the window, before the static
    // sample. The period reaches the settling; the static sample keeps the
    // guard before the period's end, so it may come up to the guard before
    // the settling (four periods of the band, against three travel times).
    let guard = (STATIC_GUARD_PERIODS / (fmax * dt))
        .ceil()
        .min(seis_greens::band::MAX_PADDED_SAMPLES as f64) as usize;
    let nfft = if legacy {
        n.next_power_of_two()
    } else {
        let cover = settle.iter().copied().fold(f64::NEG_INFINITY, f64::max) + dt;
        if !cover.is_finite() {
            return Err(Error::Input(
                "the step responses do not settle at a finite time: the S velocities are \
                 too small for the distances"
                    .into(),
            ));
        }
        seis_greens::band::fft_length(n + 2 * guard, dt, fmax, params.alp, end, cover).ok_or_else(
            || {
                Error::Input(format!(
                    "a trace ending {end:.3} s after the origin time, or settling {cover:.3} \
                     s after its start, needs an FFT of more than {} samples (to undo its \
                     damping by at most e^alp, between {} and twice that, and to keep the \
                     waves after it from wrapping in): start it nearer the origin time, \
                     lower the sampling rate or lower alp",
                    seis_greens::band::MAX_FFT_SAMPLES,
                    seis_greens::band::MAX_UNDAMPING
                ))
            },
        )?
    };
    let window = nfft as f64 * dt;
    let alpha = params.alp / window;
    let df = 1.0 / window;
    let nyq = nfft / 2 + 1;
    // the frequencies computed: up to twice the flat band (not legacy) or
    // the legacy cut-off (bounded before the conversion, which saturates)
    let top_frequency = match params.max_frequency {
        Some(f) if legacy => Some(f),
        _ if legacy => None,
        _ => Some(2.0 * fmax),
    };
    let n2 = match top_frequency {
        Some(f) => (f / df + 1e-9).floor().min((nyq - 1) as f64) as usize + 1,
        None => nyq,
    };
    if n2 < 3 {
        // (only legacy: the period holds the lead, 1 / max_frequency or more)
        return Err(Error::Input(format!(
            "max_frequency: must be at least two frequency steps ({:.3e} Hz; a step is 1 / \
             ({nfft} dt)): raise it or lengthen the traces",
            2.0 * df
        )));
    }
    // the spectra kept until the inverse transforms: a complex value per
    // trace and frequency, as many as the output for unpadded windows
    let traces = (ns * nr * nd * nc) as f64;
    if traces * n2 as f64 * 2.0 > MAX_VALUES {
        return Err(Error::Input(format!(
            "the request is too large: its spectra need {:.1e} values (at most \
             {MAX_VALUES:.0e}), split it into several calls or lower max_frequency",
            traces * n2 as f64 * 2.0
        )));
    }
    let fu = (n2 - 1) as f64 * df;
    let rmax = dist.iter().copied().fold(0.0, f64::max);
    let xleng = match params.xleng {
        Some(x) => x / 1000.0,
        None => {
            let mut tmax =
                t0.iter().copied().fold(f64::NEG_INFINITY, f64::max) + (nfft - 1) as f64 * dt;
            if !params.legacy_hspec96 {
                // the periodic images of the source arrive after enough
                // more periods that the damping has made them negligible
                // (`seis_greens::band::image_periods`; at least that long
                // after the origin time)
                tmax = tmax.max(0.0) + seis_greens::band::image_periods(params.alp) * window;
            }
            estimate_xleng(model, &sd, &rd, rmax, tmax)
        }
    };
    if !(xleng.is_finite() && xleng > 0.0) {
        return Err(Error::Input(
            "the traces end before the origin time at distance 0, which leaves no source \
             spacing to choose: give xleng or a shorter lead"
                .into(),
        ));
    }
    // the average thickness of the layers (`deep` of wvlimit): hspec96's
    // is that of the model with every requested depth inserted, so that
    // each trace depends on the other depths requested; seis's is that of
    // the model's distinct layers
    let deep = if params.legacy_hspec96 {
        let mut all = base.clone();
        for &d in sd.iter().chain(&rd) {
            insert(&mut all, d);
        }
        all.iter().map(|l| l.d).sum::<f64>() / all.len() as f64
    } else {
        let distinct = distinct_layers(&base);
        distinct.iter().map(|l| l.d).sum::<f64>() / distinct.len() as f64
    };
    // the depths (km) of the interfaces where a property changes, and of
    // the boundaries that reflect
    let mut reflectors = Vec::new();
    let mut z = 0.0;
    if params.top_boundary != Boundary::Halfspace {
        reflectors.push(0.0);
    }
    for w in base.windows(2) {
        z += w[0].d;
        if !same_properties(&w[0], &w[1]) {
            reflectors.push(z);
        }
    }
    if params.bottom_boundary != Boundary::Halfspace {
        // the bottom is the last top (the last row only closes the model)
        if z <= 0.0 {
            return Err(Error::Input(
                "a free or rigid bottom_boundary is at the last top, so the model needs \
                 at least two layers"
                    .into(),
            ));
        }
        if sd.iter().chain(&rd).any(|&d| d > z * (1.0 + 1e-9)) {
            return Err(Error::Input(format!(
                "depths: must not be below the free or rigid bottom at the last top ({} m)",
                z * 1000.0
            )));
        }
        reflectors.push(z);
    }
    let mut pairs = Vec::with_capacity(ns * nr);
    for &hs in &sd {
        for &hr in &rd {
            let mut layers = base.clone();
            insert(&mut layers, hs);
            insert(&mut layers, hr);
            let ls = layer_index(&layers, hs);
            let lr = layer_index(&layers, hr);
            let z = (hs - hr).abs();
            let paths: Vec<f64> = reflectors
                .iter()
                .map(|r| (hs - r).abs() + (hr - r).abs())
                .collect();
            // (a path is at least z; within rounding, a reflector is on the
            // way)
            let longer = |p: &f64| *p > z * (1.0 + 1e-9) + 1e-12;
            pairs.push(PairModel {
                layers,
                ls,
                lr,
                z,
                reflector: paths.iter().copied().fold(f64::INFINITY, f64::min),
                longer_reflector: paths
                    .iter()
                    .copied()
                    .filter(longer)
                    .fold(f64::INFINITY, f64::min),
                on_reflector: paths.iter().any(|p| !longer(p)),
            });
        }
    }
    let plan = Plan {
        pairs: &pairs,
        distances: &dist,
        dk: 2.0 * PI / xleng,
        xfac: params.xfac,
        deep,
        vmin: slowest(&base, params.legacy_hspec96),
        fu,
        df,
        att: kernel::Attenuation {
            causal: params.causal_q,
            reference_frequency: params.reference_frequency,
            alpha,
        },
        bounds: (params.top_boundary, params.bottom_boundary),
        cap_wavenumbers: !params.legacy_hspec96,
        one_depth_trends: !params.legacy_hspec96,
    };
    let cap_limited = pairs
        .iter()
        .map(|pm| integrate::cap_limited(&plan, pm))
        .collect();
    // per wavenumber: the layer matrices and a Bessel sum per distance
    let layers = pairs.iter().map(|p| p.layers.len()).sum::<usize>() as f64 / npairs;
    let work = integrate::work(&plan, n2) * (layers + nd as f64);
    if work > MAX_WORK {
        return Err(Error::Input(format!(
            "the request needs about {work:.1e} wavenumber evaluations (at most \
             {MAX_WORK:.0e}): lower max_frequency or the distances, raise the slowest \
             velocity, or split the request"
        )));
    }
    let map: Vec<(usize, f64)> = req.components.iter().map(|c| c.cps_index()).collect();
    // the requested components of every trace, per frequency (bounded
    // with n2 above)
    let spectra: Vec<Vec<C>> = (1..=n2)
        .into_par_iter()
        .map(|ii| {
            integrate::frequency(&plan, ii)
                .iter()
                .flat_map(|s| map.iter().map(|&(idx, _)| s[idx]))
                .collect()
        })
        .collect();
    let q = (-alpha * window).exp();
    // flat to max_frequency and a half-cosine taper to zero at twice it,
    // at the requested max_frequency whatever the FFT grid (hpulse96 cuts
    // the band off, which rings around every arrival)
    let taper: Vec<f64> = (0..n2)
        .map(|i| {
            if legacy {
                1.0
            } else {
                seis_greens::band::band(i as f64 * df, fmax)
            }
        })
        .collect();
    let ntr = ns * nr * nd;
    let mut data = vec![0.0; ntr * nc * n];
    let mut statics = vec![0.0; ntr * nc];
    let planner = RealFftPlanner::<f64>::new().plan_fft_inverse(nfft);
    data.par_chunks_mut(nc * n)
        .zip(statics.par_chunks_mut(nc))
        .enumerate()
        .for_each_init(
            || {
                (
                    planner.make_input_vec(),
                    planner.make_output_vec(),
                    planner.make_scratch_vec(),
                )
            },
            |(spec, out, scratch), (it, (traces, stat))| {
                let tt0 = t0[it];
                let (pair, d) = (it / nd, it % nd);
                for (ic, &(_, scale)) in map.iter().enumerate() {
                    for (i, z) in spec.iter_mut().enumerate() {
                        *z = C::new(0.0, 0.0);
                        if i >= n2 {
                            continue;
                        }
                        let mut freq = i as f64 * df;
                        let omega = 2.0 * PI * freq;
                        if freq < df {
                            freq = 0.01 * df;
                        }
                        let shift = C::from_polar(1.0, 2.0 * PI * freq * tt0);
                        let g = spectra[i][(pair * nd + d) * nc + ic] * shift * taper[i];
                        *z = g / C::new(alpha, omega);
                    }
                    spec[0].im = 0.0;
                    spec[nfft / 2].im = 0.0;
                    planner
                        .process_with_scratch(spec, out, scratch)
                        .expect("FFT lengths match the plan");
                    let fac0 = (alpha * tt0).exp() * df * scale;
                    let step = (alpha * dt).exp();
                    let mut fac = fac0;
                    for x in out.iter_mut() {
                        *x *= fac;
                        fac *= step;
                    }
                    // the static and the correction of the static aliased
                    // from the following periods (`q` times it): the last
                    // sample of the FFT if legacy; otherwise the sample
                    // halfway from the window's end to it, or the first
                    // after the settling if later, before the period's
                    // end, where the errors of the spectra at the origin
                    // time wrap in, amplified by up to exp(alp)
                    // (PORTING.md)
                    let at = if legacy {
                        nfft - 1
                    } else {
                        let settled = (settle[it] / dt).ceil().max(0.0) as usize;
                        ((n + nfft) / 2 - 1).max(settled).min(nfft - 1 - guard)
                    };
                    let last = out[at];
                    let correction = if legacy { 0.0 } else { q * last };
                    let trace = &mut traces[ic * n..(ic + 1) * n];
                    for (t, x) in trace.iter_mut().zip(out.iter()) {
                        *t = x - correction;
                    }
                    stat[ic] = last - correction;
                }
            },
        );
    Ok(Output {
        data,
        t0,
        static_: statics,
        max_frequency: if legacy { fu } else { fmax },
        xleng: xleng * 1000.0,
        nfft,
        alpha,
        cap_limited,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_names_round_trip() {
        for c in Component::ALL {
            assert_eq!(Component::from_name(c.name()), Some(c));
        }
        assert_eq!(Component::from_name("ZZZ"), None);
        for b in [Boundary::Free, Boundary::Halfspace, Boundary::Rigid] {
            assert_eq!(Boundary::from_name(b.name()), Some(b));
        }
        assert_eq!(Boundary::from_name("open"), None);
    }

    #[test]
    fn params_validation() {
        assert!(Params::default().validate().is_ok());
        let bad = [
            Params {
                alp: 0.0,
                ..Params::default()
            },
            Params {
                xleng: Some(-1.0),
                ..Params::default()
            },
            Params {
                max_frequency: Some(f64::NAN),
                ..Params::default()
            },
            Params {
                reduction_velocity: Some(0.0),
                ..Params::default()
            },
            Params {
                lead: Some(-1.0),
                ..Params::default()
            },
        ];
        for p in bad {
            assert!(p.validate().is_err());
        }
    }
}
