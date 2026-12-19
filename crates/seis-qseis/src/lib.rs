//! Green's functions of a layered, attenuating half-space by the
//! reflectivity method of QSEIS.
//!
//! This crate is a Rust port of the numerics of QSEIS (version 2006a) by
//! Rongjiang Wang, GeoForschungsZentrum Potsdam (GFZ), as distributed by
//! the Pyrocko project in `fomosto-qseis`
//! (<https://github.com/pyrocko/fomosto-qseis>, commit 48f2b6b), under the
//! GNU General Public License, version 3. The method is described in
//! Wang, R. (1999), A simple orthonormalization method for stable and
//! efficient computation of Green's functions, Bull. Seismol. Soc. Am.
//! 89(3), 733–741. This port is a derivative work under the same licence
//! (GPL-3.0-only).
//!
//! The Numerical Recipes routines bundled with QSEIS (the Bessel functions
//! and the FFT) were neither read nor ported: Bessel functions come from
//! the `libm` crate (a port of musl's, MIT) and the inverse FFT from
//! `realfft`. Deliberate differences from the original are listed in this
//! crate's `PORTING.md`.
//!
//! # What it computes
//!
//! [`compute`] returns, for every source depth, receiver depth and
//! epicentral distance, the displacement of the 15 basis sources of
//! [`COMPONENTS`] for a unit step source (Heaviside at the origin time),
//! in m per N·m (moment tensors) or m per N (forces). Z is up, R
//! horizontal away from the source and T R turned 90° clockwise seen
//! from above (ObsPy's `NE->RT`). The traces are point samples of a
//! zero-phase response, flat to [`Output::max_frequency`] and tapered to
//! zero at twice it by a half-cosine ([`band`]), as the other engines of
//! `seis.greens` define it. With [`Params::legacy_qseis`] they are band-limited
//! by QSEIS's wavelet instead, a normalised squared half-sine of duration
//! τ.
//!
//! The work runs in parallel over frequencies and traces on the current
//! rayon pool. Every value is computed by one task in a fixed order, so the
//! results do not depend on the number of threads.

mod fftinv;
mod kernel;
mod model;
mod wvint;

use ndarray::{Array3, Array4, Array5, ArrayView3};
use thiserror::Error;

pub use model::Model;
/// The band limit, its highest `max_frequency` and the FFT length, shared
/// with `seis-hspec96` (`seis_greens::band`): non-legacy runs pad their
/// windows to [`MIN_WINDOW_PERIODS`] periods of `max_frequency` and so
/// that the damping undone at their end stays below [`MAX_UNDAMPING`].
pub use seis_greens::band::{MAX_FREQUENCY_FRACTION, MAX_UNDAMPING, MIN_WINDOW_PERIODS, band};

/// `f·τ` at which QSEIS's wavelet of duration τ, a normalised squared
/// half-sine, attenuates by 2 %: its spectrum `sinc(fτ) / (1 − (fτ)²)` is
/// 0.98 there (and 0.5 at `fτ = 1`). With [`Params::legacy_qseis`],
/// [`Output::max_frequency`] is this over τ.
pub const MAX_FREQUENCY_TAU: f64 = 0.176_812_262_765_858_8;

/// The duration in samples of QSEIS's wavelet with
/// [`Params::legacy_qseis`] when [`Params::wavelet_duration_samples`] is
/// None.
pub const LEGACY_WAVELET_SAMPLES: f64 = 4.0;

/// The shortest time from a trace's first sample to its first P arrival,
/// in periods of [`Output::max_frequency`] (not with
/// [`Params::legacy_qseis`]). The band-limited response rings before each
/// arrival, and the traces are the running sum of their velocity from the
/// first sample: whatever rings before it is lost from every later
/// sample, 28 % of a step at no lead, 6 % at half a period and 1.5 % at
/// one (`tests::leads_of_a_period_keep_the_step`).
pub const MIN_LEAD_PERIODS: f64 = 1.0;

/// The basis components, in the order of [`Output::data`].
///
/// `SS`, `DS`, `DD` and `EX` are the strike-slip, dip-slip, 45° dip-slip
/// and explosion responses of the moment-tensor basis; `VF` a unit upward
/// force, `HF` a unit horizontal force. See the crate's `PORTING.md` for
/// how each is made from QSEIS's own source types.
pub const COMPONENTS: [&str; 15] = [
    "ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD", "ZEX", "REX", "ZVF", "RVF", "ZHF",
    "RHF", "THF",
];

/// The wavenumber sampling factor of [`Params::legacy_qseis`] runs
/// without [`Params::wavenumber_sampling`] (QSEIS reads one from its input
/// file and has no automatic step).
pub const LEGACY_WAVENUMBER_SAMPLING: f64 = 10.0;

/// The most samples per trace.
pub const MAX_SAMPLES: usize = 1 << 22;
/// The most values of the Bessel-function table of one run (wavenumber
/// samples times distances times five orders), 1 GiB.
pub const MAX_BESSEL_VALUES: usize = 1 << 27;
/// The most frequency-domain values of one run (frequencies times
/// distances), each 18 complex numbers.
pub const MAX_SPECTRUM_VALUES: usize = 1 << 22;
/// The most wavenumber samples of a scan for the integration limits.
pub const MAX_WAVENUMBER_SCAN: usize = 1 << 22;
/// The most wavenumber samples per frequency, each 18 complex values of
/// scratch per thread (288 MiB at the limit, twice that with
/// [`Params::sw_algorithm`]).
pub const MAX_WAVENUMBERS: usize = 1 << 20;
/// The most work of one run (a source and a receiver depth): frequencies
/// times wavenumber samples times sublayers and distances, an upper bound
/// on the kernel solutions and Bessel sums. The crate's tests do 2 to 4
/// million a second on one core, so this is some hours.
pub const MAX_WORK: usize = 100_000_000_000;
/// The most sublayers a model is divided into.
pub const MAX_SUBLAYERS: usize = 1 << 16;
/// The most values of an output (source depths times receiver depths
/// times distances times components times samples), 2 GiB.
pub const MAX_OUTPUT_VALUES: usize = 1 << 28;

/// Errors of [`compute`].
#[derive(Debug, Error, PartialEq)]
pub enum QseisError {
    /// An input or parameter is invalid; the message says which and why.
    #[error("{0}")]
    Invalid(String),
    /// A size limit was exceeded.
    #[error("{what} would be {value}, more than the limit {limit}")]
    TooLarge {
        what: &'static str,
        value: usize,
        limit: usize,
    },
    /// The computation cannot proceed (QSEIS would stop).
    #[error("{0}")]
    Failed(String),
}

pub type Result<T> = std::result::Result<T, QseisError>;

fn invalid(msg: impl Into<String>) -> QseisError {
    QseisError::Invalid(msg.into())
}

/// QSEIS's own controls. Names follow QSEIS's input file where there is
/// no common seis name; values are in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Start of the time window in s after the origin time (QSEIS's
    /// `t_start`), at distance zero when [`Params::t_reduce`] is set.
    pub t_start: f64,
    /// Reduction velocity in m/s (QSEIS's `t_reduce`): the window of a
    /// trace at distance `r` starts at `t_start + r / t_reduce`; 0 for
    /// none.
    pub t_reduce: f64,
    /// QSEIS's `sw_algorithm`: the number (0 to 4) of differential
    /// transforms applied to the wavenumber integrand to speed up its
    /// convergence; 0 for full wave fields.
    pub sw_algorithm: usize,
    /// Slowness cut-offs in s/m (QSEIS's `slw(1-4)`): a cosine taper up
    /// from the first to the second and down from the third to the fourth.
    /// All zero for the full wave field (the limits are then found by a
    /// scan of the integrand).
    pub slowness_window: [f64; 4],
    /// Wavenumber sampling relative to the spatial Nyquist rate of the
    /// largest source-receiver distance r (QSEIS's `sample_rate`), at least
    /// 1: the wavenumber step is `π / (sampling × r)` (r the largest
    /// distance with [`Params::legacy_qseis`], as in QSEIS). If None, the
    /// step follows from the windows: the wavenumber sum repeats the source
    /// on rings `2π / dk` apart, and their first arrival comes
    /// `seis_greens::band::image_periods` FFT periods after the latest
    /// window's end, damped by 1e-3 (three periods at the default
    /// `aliasing_suppression`, ten at 0.5); with
    /// [`Params::legacy_qseis`], which reproduces QSEIS and its fixed step,
    /// None is [`LEGACY_WAVENUMBER_SAMPLING`].
    pub wavenumber_sampling: Option<f64>,
    /// Factor (0 to 1, exclusive) to which waves wrapped around from
    /// after the window are damped at its start (QSEIS's `supp_factor`,
    /// the complex-frequency technique).
    pub aliasing_suppression: f64,
    /// QSEIS's `isurf`: 0 with the free surface, 1 without it (the model
    /// continues upward as its top layer: a whole space for a
    /// homogeneous model), 2 without it but with the amplitude and wave
    /// form of a surface receiver corrected.
    pub filter_surface_effects: usize,
    /// The top of the flat band in Hz: the traces are tapered to zero at
    /// twice it ([`band`]), so at most half the Nyquist frequency (the
    /// default, if None; [`MAX_FREQUENCY_FRACTION`]). Not with
    /// [`Params::legacy_qseis`].
    pub max_frequency: Option<f64>,
    /// Duration τ of QSEIS's wavelet in samples (QSEIS's
    /// `wavelet_duration`), at least 1; [`LEGACY_WAVELET_SAMPLES`] if None.
    /// With [`Params::legacy_qseis`] only.
    pub wavelet_duration_samples: Option<f64>,
    /// Apply the earth-flattening transformation for a spherical
    /// Earth (QSEIS's `sw_flat_earth_transform`).
    pub flat_earth: bool,
    /// Gradient resolution of vp, vs and density as fractions (QSEIS's
    /// `vp_res`, `vs_res`, `ro_res`, there in percent): the most a value
    /// changes over a sublayer of a gradient layer.
    pub gradient_resolution: [f64; 3],
    /// Band-limit with QSEIS's wavelet at real frequencies, integrate with
    /// its running sum and cut the near field as the original does, for
    /// comparisons with it only (PORTING.md): no taper, no check of the
    /// window start against the first arrival.
    pub legacy_qseis: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            t_start: 0.0,
            t_reduce: 0.0,
            sw_algorithm: 0,
            slowness_window: [0.0; 4],
            wavenumber_sampling: None,
            aliasing_suppression: 0.1,
            filter_surface_effects: 0,
            max_frequency: None,
            wavelet_duration_samples: None,
            flat_earth: false,
            gradient_resolution: [0.001; 3],
            legacy_qseis: false,
        }
    }
}

impl Params {
    /// Check the values, with a message naming the parameter.
    pub fn validate(&self) -> Result<()> {
        if !self.t_start.is_finite() {
            return Err(invalid("t_start must be finite"));
        }
        if !(self.t_reduce.is_finite() && self.t_reduce >= 0.0) {
            return Err(invalid("t_reduce must be a velocity >= 0 (0 for none)"));
        }
        if self.sw_algorithm > 4 {
            return Err(invalid(format!(
                "sw_algorithm must be 0 to 4, got {}",
                self.sw_algorithm
            )));
        }
        if self.sw_algorithm > 0 && !self.legacy_qseis {
            return Err(invalid(
                "sw_algorithm > 0 needs legacy_qseis: QSEIS's differential transforms are \
                 off by factors near the source and, for forces, by tens of percent at \
                 regional distances (in QSEIS too); the plain wavenumber sum (0) is \
                 accurate",
            ));
        }
        let s = self.slowness_window;
        if s.iter().any(|v| !v.is_finite()) {
            return Err(invalid("slowness_window values must be finite"));
        }
        if !(s == [0.0; 4]
            || (s[0] >= 0.0 && s[0] <= s[1] && s[1] <= s[2] && s[2] <= s[3] && s[2] > 0.0))
        {
            return Err(invalid(
                "slowness_window must be four slownesses 0 <= s1 <= s2 <= s3 <= s4 with \
                 s3 > 0 (s/m), or all zero for the full wave field",
            ));
        }
        if let Some(w) = self.wavenumber_sampling
            && !(w.is_finite() && w >= 1.0)
        {
            return Err(invalid("wavenumber_sampling must be at least 1"));
        }
        if !(self.aliasing_suppression > 0.0 && self.aliasing_suppression < 1.0) {
            return Err(invalid(
                "aliasing_suppression must be between 0 and 1 (exclusive)",
            ));
        }
        if self.filter_surface_effects > 2 {
            return Err(invalid(format!(
                "filter_surface_effects must be 0, 1 or 2, got {}",
                self.filter_surface_effects
            )));
        }
        if let Some(f) = self.max_frequency {
            if !(f.is_finite() && f > 0.0) {
                return Err(invalid(format!(
                    "max_frequency must be positive and finite, got {f}"
                )));
            }
            if self.legacy_qseis {
                return Err(invalid(
                    "max_frequency does not apply with legacy_qseis, which band-limits with \
                     QSEIS's wavelet: give wavelet_duration_samples",
                ));
            }
        }
        if let Some(w) = self.wavelet_duration_samples {
            if !(w.is_finite() && w >= 1.0) {
                return Err(invalid(format!(
                    "wavelet_duration_samples must be at least 1, got {w}"
                )));
            }
            if !self.legacy_qseis {
                return Err(invalid(
                    "wavelet_duration_samples applies only with legacy_qseis: give \
                     max_frequency",
                ));
            }
        }
        if self
            .gradient_resolution
            .iter()
            .any(|v| !(v.is_finite() && *v > 0.0))
        {
            return Err(invalid("gradient_resolution values must be positive"));
        }
        Ok(())
    }

    fn full_wave(&self) -> bool {
        self.slowness_window == [0.0; 4]
    }
}

/// The sampling of the traces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Sample interval in s.
    pub dt: f64,
    /// Samples per trace, at least 2.
    pub n: usize,
}

/// The result of [`compute`].
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    /// Step-response displacement, `(source_depth, receiver_depth,
    /// distance, component, time)`, components as requested.
    pub data: Array5<f64>,
    /// Time of sample 0 in s after the origin time, `(source_depth,
    /// receiver_depth, distance)`.
    pub t0: Array3<f64>,
    /// The displacement after the window (the last sample),
    /// `(source_depth, receiver_depth, distance, component)`.
    pub static_: Array4<f64>,
    /// Sample interval in s.
    pub dt: f64,
    /// The top of the flat band (Hz); with [`Params::legacy_qseis`], the
    /// frequency up to which QSEIS's wavelet attenuates by less than 2 %
    /// ([`MAX_FREQUENCY_TAU`] over its duration).
    pub max_frequency: f64,
}

/// The indices in [`COMPONENTS`] of the component names `names`.
pub fn component_indices<S: AsRef<str>>(names: &[S]) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let name = name.as_ref();
        let Some(i) = COMPONENTS.iter().position(|c| *c == name) else {
            return Err(invalid(format!(
                "unknown component {name:?}; components are {}",
                COMPONENTS.join(", ")
            )));
        };
        if out.contains(&i) {
            return Err(invalid(format!("component {name:?} is given twice")));
        }
        out.push(i);
    }
    if out.is_empty() {
        return Err(invalid("at least one component is needed"));
    }
    Ok(out)
}

/// Step-response Green's functions of `model` for every combination of
/// `source_depths`, `receiver_depths` and `distances` (m; depths from the
/// model top, distances > 0), components `components` (indices into
/// [`COMPONENTS`]) and `sampling`.
///
/// The window of each trace starts at `t_start + distance / t_reduce` of
/// `params`; [`compute_with_starts`] takes one start per trace.
///
/// Each pair of source and receiver depths is one QSEIS run over all
/// distances; runs follow one another and each runs in parallel over
/// frequencies and traces.
pub fn compute(
    model: &Model,
    source_depths: &[f64],
    receiver_depths: &[f64],
    distances: &[f64],
    components: &[usize],
    sampling: Sampling,
    params: &Params,
) -> Result<Output> {
    compute_with_starts(
        model,
        source_depths,
        receiver_depths,
        distances,
        components,
        sampling,
        None,
        params,
    )
}

/// [`compute`] with the window of each trace starting at `starts[[source
/// depth, receiver depth, distance]]` (s after the origin time), if
/// given; `t_start` and `t_reduce` of `params` must then be 0.
#[allow(clippy::too_many_arguments)]
pub fn compute_with_starts(
    model: &Model,
    source_depths: &[f64],
    receiver_depths: &[f64],
    distances: &[f64],
    components: &[usize],
    sampling: Sampling,
    starts: Option<ArrayView3<f64>>,
    params: &Params,
) -> Result<Output> {
    params.validate()?;
    if let Some(s) = &starts {
        let want = (source_depths.len(), receiver_depths.len(), distances.len());
        if s.dim() != want {
            return Err(invalid(format!(
                "starts must have shape {want:?}, not {:?}",
                s.dim()
            )));
        }
        if s.iter().any(|t| !t.is_finite()) {
            return Err(invalid("starts must be finite"));
        }
        if params.t_start != 0.0 || params.t_reduce != 0.0 {
            return Err(invalid("give starts or t_start and t_reduce, not both"));
        }
    }
    // the frequencies of the pair that needs the most, which bound every
    // run's
    let widest = check_request(
        model,
        params,
        source_depths,
        receiver_depths,
        distances,
        components,
        sampling,
        starts.as_ref(),
    )?;
    // The first P arrivals the windows must start before (the original
    // does not check).
    let first = if params.legacy_qseis {
        None
    } else {
        Some(model::PLayers::new(model, params, Some(0.5 / sampling.dt))?)
    };
    let (ns, nr, nd, nc, n) = (
        source_depths.len(),
        receiver_depths.len(),
        distances.len(),
        components.len(),
        sampling.n,
    );
    let mut data = Array5::<f64>::zeros((ns, nr, nd, nc, n));
    let mut t0 = Array3::<f64>::zeros((ns, nr, nd));
    let mut static_ = Array4::<f64>::zeros((ns, nr, nd, nc));
    // Distances in increasing order, as QSEIS needs them.
    let mut order: Vec<usize> = (0..nd).collect();
    order.sort_by(|&a, &b| distances[a].total_cmp(&distances[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| distances[i]).collect();
    for (is, &zs) in source_depths.iter().enumerate() {
        for (ir, &zr) in receiver_depths.iter().enumerate() {
            let t0_run: Vec<f64> = match &starts {
                Some(s) => order.iter().map(|&id| s[[is, ir, id]]).collect(),
                None => {
                    let slw0 = if params.t_reduce > 0.0 {
                        1.0 / params.t_reduce
                    } else {
                        0.0
                    };
                    sorted.iter().map(|r| params.t_start + r * slw0).collect()
                }
            };
            // Whether a first arrival falls within its window: then the
            // layers down to the deeper end are kept (the original keeps
            // them only for arrivals from below).
            let mut arrives = false;
            if let Some(first) = &first {
                let lead = MIN_LEAD_PERIODS / band_top(params, sampling.dt);
                let twindow = sampling.dt * (sampling.n - 1) as f64;
                for (&r, &t) in sorted.iter().zip(&t0_run) {
                    let tp = first.first_p(zs, zr, r);
                    if !tp.is_finite() {
                        return Err(not_finite());
                    }
                    arrives |= tp < t + twindow;
                    if t + lead > tp + 1e-9 * tp.abs().max(1.0) {
                        return Err(invalid(format!(
                            "a trace would start at {t:.3} s, less than {MIN_LEAD_PERIODS} / \
                             max_frequency ({lead:.3} s) before its first P arrival at \
                             {tp:.3} s (source depth {zs} m, receiver depth {zr} m, \
                             distance {r} m): start it earlier, as the band-limited \
                             response rings before the arrival"
                        )));
                    }
                }
            }
            // each pair's own frequencies: its windows' end and settling
            let pair_grid;
            let frequencies = if params.legacy_qseis {
                &widest
            } else {
                let window = sampling.dt * (sampling.n - 1) as f64;
                let end = t0_run.iter().fold(f64::NEG_INFINITY, |a, &t| a.max(t)) + window;
                let settle = pair_settle(model, zs, zr, &sorted, &t0_run);
                pair_grid = grid(params, sampling, end, settle)?;
                &pair_grid
            };
            let run = run(
                model,
                zs,
                zr,
                &sorted,
                t0_run,
                arrives,
                components,
                sampling,
                frequencies,
                params,
            )?;
            for (j, &id) in order.iter().enumerate() {
                t0[[is, ir, id]] = run.t0[j];
                for ic in 0..components.len() {
                    let trace = &run.traces[ic][j];
                    if trace.iter().any(|v| !v.is_finite()) {
                        return Err(QseisError::Failed(format!(
                            "non-finite values in the traces of source depth {zs} m, \
                             receiver depth {zr} m, distance {} m (a window starting \
                             long after the origin with strong aliasing_suppression \
                             overflows the undamping)",
                            distances[id]
                        )));
                    }
                    data.slice_mut(ndarray::s![is, ir, id, ic, ..])
                        .iter_mut()
                        .zip(trace)
                        .for_each(|(d, v)| *d = *v);
                    static_[[is, ir, id, ic]] = trace[n - 1];
                }
            }
        }
    }
    Ok(Output {
        data,
        t0,
        static_,
        dt: sampling.dt,
        max_frequency: band_top(params, sampling.dt),
    })
}

/// The first P arrival (s after the origin time) of every source depth,
/// receiver depth and distance (m) of `model`, `(source depth, receiver
/// depth, distance)`: the arrival the windows of [`compute_with_starts`]
/// must start before. Direct ray and head waves
/// (`seis_greens::traveltime::first_p`) through the model's layers,
/// flattened with [`Params::flat_earth`]. With the sample interval `dt`
/// (s), its gradients are cut into the sublayers of a run at that
/// sampling, so the times are those [`compute_with_starts`] checks; without
/// it, into sublayers at most 1 % apart.
pub fn first_p_times(
    model: &Model,
    source_depths: &[f64],
    receiver_depths: &[f64],
    distances: &[f64],
    params: &Params,
    dt: Option<f64>,
) -> Result<Array3<f64>> {
    params.validate()?;
    for (name, v) in [
        ("source_depths", source_depths),
        ("receiver_depths", receiver_depths),
        ("distances", distances),
    ] {
        if v.iter().any(|z| !(z.is_finite() && *z >= 0.0)) {
            return Err(invalid(format!("{name} must be finite and >= 0 (m)")));
        }
    }
    if dt.is_some_and(|dt| !(dt.is_finite() && dt > 0.0)) {
        return Err(invalid("dt must be finite and > 0"));
    }
    let shape = (source_depths.len(), receiver_depths.len(), distances.len());
    let values = shape
        .0
        .checked_mul(shape.1)
        .and_then(|v| v.checked_mul(shape.2))
        .unwrap_or(usize::MAX);
    if values > MAX_OUTPUT_VALUES {
        return Err(QseisError::TooLarge {
            what: "the first P times (depths x depths x distances)",
            value: values,
            limit: MAX_OUTPUT_VALUES,
        });
    }
    let first = model::PLayers::new(model, params, dt.map(|dt| 0.5 / dt))?;
    first.check_depths(source_depths.iter().chain(receiver_depths))?;
    let mut out = Array3::zeros(shape);
    for ((is, ir, id), t) in out.indexed_iter_mut() {
        *t = first.first_p(source_depths[is], receiver_depths[ir], distances[id]);
    }
    if out.iter().any(|t| !t.is_finite()) {
        return Err(not_finite());
    }
    Ok(out)
}

fn not_finite() -> QseisError {
    invalid("a first P arrival is not finite: the velocities are too small for the distances")
}

/// The legacy wavelet's duration in samples.
fn wavelet_samples(params: &Params) -> f64 {
    params
        .wavelet_duration_samples
        .unwrap_or(LEGACY_WAVELET_SAMPLES)
}

/// The top of the flat band (Hz) of traces sampled at `dt`.
fn band_top(params: &Params, dt: f64) -> f64 {
    if params.legacy_qseis {
        MAX_FREQUENCY_TAU / (wavelet_samples(params) * dt)
    } else {
        params.max_frequency.unwrap_or(MAX_FREQUENCY_FRACTION / dt)
    }
}

/// Check a request and return the frequencies of its runs.
#[allow(clippy::too_many_arguments)]
fn check_request(
    model: &Model,
    params: &Params,
    source_depths: &[f64],
    receiver_depths: &[f64],
    distances: &[f64],
    components: &[usize],
    sampling: Sampling,
    starts: Option<&ArrayView3<f64>>,
) -> Result<Grid> {
    if source_depths.is_empty() || receiver_depths.is_empty() || distances.is_empty() {
        return Err(invalid(
            "at least one source depth, receiver depth and distance is needed",
        ));
    }
    if components.is_empty() || components.iter().any(|&c| c >= COMPONENTS.len()) {
        return Err(invalid("components must be indices of COMPONENTS"));
    }
    for (name, v) in [
        ("source_depths", source_depths),
        ("receiver_depths", receiver_depths),
    ] {
        if v.iter().any(|z| !(z.is_finite() && *z >= 0.0)) {
            return Err(invalid(format!(
                "{name} must be finite and >= 0 (m below the model top)"
            )));
        }
    }
    if distances.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return Err(invalid("distances must be finite and > 0 (m)"));
    }
    if params.flat_earth
        && distances
            .iter()
            .any(|r| *r >= std::f64::consts::PI * model::EARTH_RADIUS)
    {
        return Err(invalid(
            "with flat_earth, distances must be shorter than half the Earth's circumference",
        ));
    }
    if params.filter_surface_effects == 2 && receiver_depths.iter().any(|z| *z > 0.0) {
        return Err(invalid(
            "filter_surface_effects=2 corrects surface receivers only: every receiver \
             depth must be 0",
        ));
    }
    if !(sampling.dt.is_finite() && sampling.dt > 0.0) {
        return Err(invalid("dt must be finite and > 0"));
    }
    if sampling.n < 2 {
        return Err(invalid("a trace needs at least 2 samples"));
    }
    if sampling.n > MAX_SAMPLES {
        return Err(QseisError::TooLarge {
            what: "the number of samples",
            value: sampling.n,
            limit: MAX_SAMPLES,
        });
    }
    let window = sampling.dt * (sampling.n - 1) as f64;
    let fmax = band_top(params, sampling.dt);
    if params.legacy_qseis {
        let tau = wavelet_samples(params) * sampling.dt;
        if tau > window {
            return Err(invalid(format!(
                "the wavelet ({tau} s) is longer than the window ({window} s)"
            )));
        }
    } else {
        let highest = MAX_FREQUENCY_FRACTION / sampling.dt;
        if !highest.is_finite() {
            return Err(invalid("dt is too small"));
        }
        if fmax > highest * (1.0 + 1e-9) {
            return Err(invalid(format!(
                "max_frequency must be at most half the Nyquist frequency ({highest} Hz): \
                 the taper above it reaches twice it"
            )));
        }
    }
    // The latest end of a window (s after the origin time).
    let start = match starts {
        Some(s) => s.iter().fold(f64::NEG_INFINITY, |a, &t| a.max(t)),
        None if params.t_reduce > 0.0 => {
            let far = distances.iter().fold(0.0, |a: f64, &r| a.max(r));
            params.t_start + far / params.t_reduce
        }
        None => params.t_start,
    };
    let end = start + window;
    if !end.is_finite() {
        return Err(invalid(
            "dt is out of range: the windows do not end at a finite time",
        ));
    }
    let values = [
        source_depths.len(),
        receiver_depths.len(),
        distances.len(),
        components.len(),
    ]
    .iter()
    .try_fold(sampling.n, |acc, &k| acc.checked_mul(k))
    .unwrap_or(usize::MAX);
    if values > MAX_OUTPUT_VALUES {
        return Err(QseisError::TooLarge {
            what: "the output (depths x depths x distances x components x samples)",
            value: values,
            limit: MAX_OUTPUT_VALUES,
        });
    }
    // The longest time from a window's start to the settling of its step
    // response, which the FFT period covers (of the pair with the longest:
    // each run takes its own, `pair_settle`). Without starts, the largest
    // depth difference settles last at every distance.
    let settle = if params.legacy_qseis {
        0.0
    } else {
        let slowest = model.slowest();
        match starts {
            Some(s) => s
                .indexed_iter()
                .map(|((is, ir, id), &t)| {
                    let span = distances[id].hypot(source_depths[is] - receiver_depths[ir]);
                    seis_greens::band::settle_time(span, slowest) - t
                })
                .fold(f64::NEG_INFINITY, f64::max),
            None => {
                let (smin, smax) = bounds(source_depths);
                let (rmin, rmax) = bounds(receiver_depths);
                let dz = (smax - rmin).max(rmax - smin);
                distances
                    .iter()
                    .map(|&r| {
                        seis_greens::band::settle_time(r.hypot(dz), slowest)
                            - window_start(params, r)
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
            }
        }
    };
    if !settle.is_finite() {
        return Err(invalid(
            "the step responses do not settle at a finite time: the velocities are too \
             small for the distances",
        ));
    }
    let grid = grid(params, sampling, end, settle)?;
    if !params.legacy_qseis && fmax < grid.df {
        return Err(invalid(format!(
            "max_frequency must be at least one frequency step ({:.3e} Hz, the inverse \
             of the padded window): raise it or lower the sampling rate",
            grid.df
        )));
    }
    let values = grid.nf.saturating_mul(distances.len());
    if values > MAX_SPECTRUM_VALUES {
        return Err(QseisError::TooLarge {
            what: "frequencies times distances",
            value: values,
            limit: MAX_SPECTRUM_VALUES,
        });
    }
    Ok(grid)
}

/// The smallest and largest of `values`.
fn bounds(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        })
}

/// QSEIS's start of a window at distance `r` (m), without starts.
fn window_start(params: &Params, r: f64) -> f64 {
    if params.t_reduce > 0.0 {
        params.t_start + r / params.t_reduce
    } else {
        params.t_start
    }
}

/// The longest time (s) from the start `t0` of a window of one depth pair
/// (source depth `zs`, receiver depth `zr`, m) to the settling of its step
/// response, over its distances (m).
fn pair_settle(model: &Model, zs: f64, zr: f64, distances: &[f64], t0: &[f64]) -> f64 {
    let slowest = model.slowest();
    distances
        .iter()
        .zip(t0)
        .map(|(&r, &t)| seis_greens::band::settle_time(r.hypot(zs - zr), slowest) - t)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The frequencies of a run.
struct Grid {
    /// Half the length of the inverse FFT.
    nt: usize,
    /// Frequency step (Hz).
    df: f64,
    /// The frequencies computed, from zero.
    nf: usize,
    /// Imaginary part of the complex frequencies (Hz).
    fi: f64,
}

/// The frequencies of runs at `sampling` whose windows end by `end` (s
/// after the origin time) and settle at most `settle` s after they start:
/// QSEIS's (every frequency below the Nyquist frequency, damped over the
/// window) with [`Params::legacy_qseis`]; otherwise those up to twice
/// `max_frequency`, over an FFT padded as `seis_greens::band::fft_length`
/// says and damped over its period.
fn grid(params: &Params, sampling: Sampling, end: f64, settle: f64) -> Result<Grid> {
    let dt = sampling.dt;
    let fmax = band_top(params, dt);
    let (fft, damped) = if params.legacy_qseis {
        (sampling.n.next_power_of_two(), sampling.n - 1)
    } else {
        let damping = -params.aliasing_suppression.ln();
        let fft = seis_greens::band::fft_length(sampling.n, dt, fmax, damping, end, settle)
            .ok_or_else(|| {
                invalid(format!(
                    "a window ending {end:.3} s after the origin time, or settling \
                         {settle:.3} s after its start, needs an FFT of more than {} samples \
                         (to undo its damping by less than {MAX_UNDAMPING}, which amplifies \
                         the errors of the spectra, and to keep the waves after it from \
                         wrapping in): start it nearer the origin time or lower the \
                         sampling rate",
                    seis_greens::band::MAX_FFT_SAMPLES
                ))
            })?;
        (fft, fft)
    };
    let nt = fft / 2;
    let df = 1.0 / (fft as f64 * dt);
    let fi = params.aliasing_suppression.ln() / (std::f64::consts::TAU * dt * damped as f64);
    if !(df.is_finite() && df > 0.0 && fi.is_finite()) {
        return Err(invalid(
            "dt is out of range: the frequencies of the window are not finite",
        ));
    }
    // QSEIS computes every frequency below the Nyquist frequency; the band
    // ends at twice max_frequency.
    let nf = if params.legacy_qseis {
        nt
    } else {
        (2.0 * fmax / df + 1e-9).floor().min((nt - 1) as f64) as usize + 1
    };
    Ok(Grid { nt, df, nf, fi })
}

/// One QSEIS run: all distances (increasing) of one source and receiver
/// depth.
struct Run {
    /// `traces[component][distance]`, the requested components.
    traces: Vec<Vec<Vec<f64>>>,
    t0: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run(
    model: &Model,
    zs: f64,
    zr: f64,
    distances: &[f64],
    t0: Vec<f64>,
    arrives: bool,
    components: &[usize],
    sampling: Sampling,
    grid: &Grid,
    params: &Params,
) -> Result<Run> {
    let twindow = sampling.dt * (sampling.n - 1) as f64;
    let &Grid { nt, df, nf, fi } = grid;
    let fmax = band_top(params, sampling.dt);
    // Legacy zero phase: each trace is QSEIS's trace started half a
    // wavelet later, less half a sample, so that the wavelet is centred on
    // time zero and QSEIS's running sum (which reaches half a sample past
    // each sample) ends at the sample. The band limit is zero phase and
    // the integration exact without a shift.
    let tau = wavelet_samples(params) * sampling.dt;
    let shift = if params.legacy_qseis {
        0.5 * (tau - sampling.dt)
    } else {
        0.0
    };
    let t0_shifted: Vec<f64> = t0.iter().map(|t| t + shift).collect();
    // No periodic image of the source arrives before this (s after the
    // origin time) with the automatic wavenumber step.
    let end = t0_shifted.iter().fold(f64::NEG_INFINITY, |a, &t| a.max(t)) + twindow;
    let damping = -params.aliasing_suppression.ln();
    let image_time = end.max(0.0) + seis_greens::band::image_periods(damping) / df;
    let structure = model::Structure::new(
        model,
        zs,
        zr,
        distances,
        &t0_shifted,
        twindow,
        sampling.dt,
        arrives,
        params,
    )?;
    let freq = wvint::Frequencies {
        nf,
        nt,
        df,
        fi,
        image_time,
        full_wave: params.full_wave(),
    };
    let grns = wvint::integrate(&structure, distances, &freq, params)?;
    let traces = fftinv::traces(
        &grns,
        &freq,
        &fftinv::Window {
            dt: sampling.dt,
            n: sampling.n,
            starts: t0.iter().map(|t| t + shift).collect(),
            filter: if params.legacy_qseis {
                fftinv::Filter::Wavelet(tau)
            } else {
                fftinv::Filter::Band(fmax)
            },
        },
        components,
    );
    Ok(Run { traces, t0 })
}

#[cfg(test)]
mod tests;
