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
//! from above (ObsPy's `NE->RT`). The traces are band-limited by QSEIS's
//! wavelet, a normalised squared half-sine of duration τ, which
//! attenuates frequencies up to [`Output::max_frequency`]
//! ([`MAX_FREQUENCY_TAU`]` / τ`) by less than 2 %, and made zero phase (the
//! wavelet is centred on time zero).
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

/// The shortest wavelet, in samples. A shorter one does not vanish at the
/// Nyquist frequency, where the spectrum is cut off, so the step responses
/// ring at the Nyquist frequency long after the arrivals (with 2 samples
/// the last sample of an explosion's trace is 8 % of its static
/// displacement); at 4 samples the wavelet's first zero is the Nyquist
/// frequency.
pub const MIN_WAVELET_SAMPLES: f64 = 4.0;

/// `f·τ` at which QSEIS's wavelet of duration τ, a normalised squared
/// half-sine, attenuates by 2 %: its spectrum `sinc(fτ) / (1 − (fτ)²)` is
/// 0.98 there (and 0.5 at `fτ = 1`). [`Output::max_frequency`] is this
/// over τ.
pub const MAX_FREQUENCY_TAU: f64 = 0.176_812_262_765_858_8;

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
    /// largest distance (QSEIS's `sample_rate`), at least 1.
    pub wavenumber_sampling: f64,
    /// Factor (0 to 1, exclusive) to which waves wrapped around from
    /// after the window are damped at its start (QSEIS's `supp_factor`,
    /// the complex-frequency technique).
    pub aliasing_suppression: f64,
    /// QSEIS's `isurf`: 0 with the free surface, 1 without it (the model
    /// continues upward as its top layer: a whole space for a
    /// homogeneous model), 2 without it but with the amplitude and wave
    /// form of a surface receiver corrected.
    pub filter_surface_effects: usize,
    /// Duration τ of the wavelet (the anti-alias filter) in samples
    /// (QSEIS's `wavelet_duration`), at least [`MIN_WAVELET_SAMPLES`]. It
    /// attenuates frequencies below [`MAX_FREQUENCY_TAU`]` / τ` by less
    /// than 2 %.
    pub wavelet_duration_samples: f64,
    /// Apply the earth-flattening transformation for a spherical
    /// Earth (QSEIS's `sw_flat_earth_transform`).
    pub flat_earth: bool,
    /// Gradient resolution of vp, vs and density as fractions (QSEIS's
    /// `vp_res`, `vs_res`, `ro_res`, there in percent): the most a value
    /// changes over a sublayer of a gradient layer.
    pub gradient_resolution: [f64; 3],
    /// Evaluate the wavelet at real frequencies as QSEIS does, which
    /// weights it by `exp(2 pi |fi| s)` at its time `s` once the damping
    /// of the complex frequencies is undone; for comparisons with the
    /// original only (PORTING.md).
    pub legacy_qseis: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            t_start: 0.0,
            t_reduce: 0.0,
            sw_algorithm: 0,
            slowness_window: [0.0; 4],
            wavenumber_sampling: 10.0,
            aliasing_suppression: 0.1,
            filter_surface_effects: 0,
            wavelet_duration_samples: 4.0,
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
        if !(self.wavenumber_sampling.is_finite() && self.wavenumber_sampling >= 1.0) {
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
        if !(self.wavelet_duration_samples.is_finite()
            && self.wavelet_duration_samples >= MIN_WAVELET_SAMPLES)
        {
            return Err(invalid(format!(
                "wavelet_duration_samples must be at least {MIN_WAVELET_SAMPLES}, got {}",
                self.wavelet_duration_samples
            )));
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
    /// The frequency (Hz) up to which the wavelet attenuates by less than
    /// 2 %: [`MAX_FREQUENCY_TAU`] over its duration.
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
    check_request(
        params,
        source_depths,
        receiver_depths,
        distances,
        components,
        sampling,
    )?;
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
            let run = run(model, zs, zr, &sorted, t0_run, components, sampling, params)?;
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
        max_frequency: MAX_FREQUENCY_TAU / (params.wavelet_duration_samples * sampling.dt),
    })
}

fn check_request(
    params: &Params,
    source_depths: &[f64],
    receiver_depths: &[f64],
    distances: &[f64],
    components: &[usize],
    sampling: Sampling,
) -> Result<()> {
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
    let tau = params.wavelet_duration_samples * sampling.dt;
    if tau > sampling.dt * (sampling.n - 1) as f64 {
        return Err(invalid(format!(
            "the wavelet ({tau} s) is longer than the window ({} s)",
            sampling.dt * (sampling.n - 1) as f64
        )));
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
    let nf = sampling.n.next_power_of_two() / 2;
    let values = nf.saturating_mul(distances.len());
    if values > MAX_SPECTRUM_VALUES {
        return Err(QseisError::TooLarge {
            what: "frequencies times distances",
            value: values,
            limit: MAX_SPECTRUM_VALUES,
        });
    }
    Ok(())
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
    components: &[usize],
    sampling: Sampling,
    params: &Params,
) -> Result<Run> {
    let twindow = sampling.dt * (sampling.n - 1) as f64;
    let nf = sampling.n.next_power_of_two() / 2;
    let df = 1.0 / (2.0 * nf as f64 * sampling.dt);
    let fi = params.aliasing_suppression.ln() / (std::f64::consts::TAU * twindow);
    // Zero phase: each trace is QSEIS's trace started half a wavelet
    // later, less half a sample, so that the wavelet is centred on time
    // zero and the integration of the impulse response (QSEIS's running
    // sum, which reaches half a sample past each sample) ends at the
    // sample.
    let tau = params.wavelet_duration_samples * sampling.dt;
    let shift = 0.5 * (tau - sampling.dt);
    let t0_shifted: Vec<f64> = t0.iter().map(|t| t + shift).collect();
    let structure = model::Structure::new(
        model,
        zs,
        zr,
        distances,
        &t0_shifted,
        twindow,
        sampling.dt,
        params,
    )?;
    // The traces are integrated from the start of the window, so an
    // arrival before it would be lost and offset every sample.
    // TODO(first-p): check against the first P arrival of the shared
    // `seis_greens::traveltime::first_p` (direct ray and head waves above
    // and below, fast lids included) once hspec96's PR #29 moves it into
    // `crates/seis-greens`; the straight path only catches starts that
    // are certainly late.
    for (r, t) in distances.iter().zip(&t0) {
        let latest = structure.straight_p_time(*r);
        if *t > latest {
            return Err(invalid(format!(
                "the window at distance {r} m starts at {t} s, after the P wave from \
                 source depth {zs} m to receiver depth {zr} m arrives (by {latest:.3} s \
                 along the straight path); start it earlier"
            )));
        }
    }
    let freq = wvint::Frequencies {
        nf,
        df,
        fi,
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
            tau,
            legacy: params.legacy_qseis,
        },
        components,
    );
    Ok(Run { traces, t0 })
}

#[cfg(test)]
mod tests;
