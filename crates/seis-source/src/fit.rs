//! Fitting a source model with whole-path attenuation to displacement
//! spectra (Brune, 1970, by default; any [`Shape`]), and the source
//! parameters of each fit, following SourceSpec (Satriano, 2025;
//! `ssp_inversion.py`, `ssp_radiated_energy.py`).
//!
//! For each spectrum:
//!
//! 1. The displacement spectrum `U(f)` (m·s) becomes a moment spectrum,
//!    `M(f) = C G(r, f) U(f)` (N·m), with the geometric spreading `G`
//!    ([`Spreading`]) and the moment coefficient `C` ([`moment_coefficient`]),
//!    and then magnitudes, `Y(f) = (2/3)(log10 M(f) - 9.1)`.
//! 2. [`Shape::magnitude`] is fitted to `Y` in weighted least squares, the
//!    weights those of the spectra (noise weighting) or 1, within
//!    SourceSpec's bounds and from its initial values: `fc0` the first
//!    maximum of the weight above 0.5, `Mw0` the mean of `Y` from the
//!    first weight above 0.5 up to it (bounds the extremes there widened by
//!    `mw_variability`), `fc` within a decade of `fc0`, `t*` within
//!    `[t_star_min, t_star_max]`; equal bounds fix a parameter, which
//!    the fit then leaves out. The minimum is the lowest of those that
//!    bounded Levenberg-Marquardt finds from the local minima of a grid
//!    over `(fc, t*)`, `Mw` solved in closed form; SourceSpec uses SciPy's
//!    truncated Newton from the initial values.
//! 3. Uncertainties are the square roots of the diagonal of SciPy
//!    ``curve_fit``'s covariance (`sigma = 1/sqrt(weight)`, not absolute),
//!    `(Jᵀ W J)⁻¹ Σ w r² / (n - p)` over the `p` free parameters, as
//!    SourceSpec reports them (`p = 3`); a fixed parameter's is 0.
//! 4. Derived parameters: `M0`, the source radius, the static stress drop,
//!    the quality factor `T / t*`, the radiated energy (Boatwright et al.
//!    2002; Lancieri et al. 2012) with the finite-bandwidth correction, the
//!    apparent stress and the energy magnitude. The finite-bandwidth
//!    correction of the energy is that of the fitted shape
//!    ([`Shape::energy_fraction`]).

use seis_check::{check_size, nonnegative, positive, require_len};
use std::f64::consts::PI;

use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::error::{Result, SourceError};
use crate::model::{
    S_TO_P_ENERGY, Shape, Spreading, apparent_stress, energy_magnitude, moment_coefficient,
    quality_factor, seismic_moment, source_radius, static_stress_drop,
};
use crate::spectrum::{MAX_CELLS, MAX_FREQUENCIES, MAX_ROWS};

/// Default density at the source and the stations (kg/m³), SourceSpec's
/// ``rho_source``.
pub const DENSITY: f64 = 2500.0;

/// Status codes of the radiated energy of a fit (0 is success); without
/// it the energy, Me and apparent stress are NaN.
pub const ENERGY_STATUS: [(i64, &str); 6] = [
    (0, "energy computed"),
    (1, "no fit (status 1, 2 or 6)"),
    (
        2,
        "fewer than 2 fitted frequencies with a finite noise spectrum in the energy band",
    ),
    (
        3,
        "not positive: the noise energy is at least the signal energy",
    ),
    (4, "not finite: the integrals overflow"),
    (
        5,
        "no finite-bandwidth correction: the shape's energy is infinite (n <= 1.5) \
         or its share in the band cannot be evaluated (n just above 1.5, gamma below 2e-8)",
    ),
];

/// Status codes of a fit (0 is success).
pub const STATUS: [(i64, &str); 7] = [
    (0, "fitted"),
    (1, "fewer than 4 usable frequencies"),
    (
        2,
        "no frequency range with a signal-to-noise weight above 0.5",
    ),
    (3, "corner frequency within 10% of its lower bound"),
    (4, "corner frequency at its upper bound"),
    (5, "misfit above max_misfit"),
    (
        6,
        "invalid distance, velocity, density or radiation pattern",
    ),
];

/// The wave of the spectra.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// P waves.
    P,
    /// S waves.
    S,
}

/// The weights of the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weighting {
    /// The weights of the spectra (SourceSpec's noise weighting).
    Noise,
    /// Equal weights (SourceSpec's ``no_weight``).
    Uniform,
}

/// The geometric spreading model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpreadingModel {
    /// `r^n` ([`Spreading::PowerLaw`]).
    PowerLaw,
    /// Boatwright et al. (2002) ([`Spreading::Boatwright`]).
    Boatwright,
}

/// Parameters of [`fit_spectra`].
#[derive(Debug, Clone, PartialEq)]
pub struct FitParams {
    /// The wave of the spectra.
    pub phase: Phase,
    /// The weights of the fit.
    pub weighting: Weighting,
    /// The geometric spreading model.
    pub geometric_spreading: SpreadingModel,
    /// Exponent `n` of `r^n` spreading.
    pub spreading_exponent: f64,
    /// Cutoff distance of Boatwright spreading (m).
    pub spreading_cutoff: f64,
    /// Free-surface amplification `F`.
    pub free_surface: f64,
    /// Average P radiation pattern (Boore & Boatwright, 1984).
    pub radiation_p: f64,
    /// Average S radiation pattern (Boore & Boatwright, 1984).
    pub radiation_s: f64,
    /// Constant `k` of the source radius `k β / fc`; `None`: 0.38 for P
    /// (Kaneko & Shearer, 2014) and 0.3724 for S (Brune, 1970).
    pub radius_constant: Option<f64>,
    /// Lower bound of t* (s); equal to `t_star_max` it fixes t*.
    pub t_star_min: f64,
    /// Upper bound of t* (s).
    pub t_star_max: f64,
    /// Lower bound of fc (Hz); `None`: a decade below its initial value;
    /// equal to `fc_max` it fixes fc.
    pub fc_min: Option<f64>,
    /// Upper bound of fc (Hz); `None`: a decade above its initial value.
    pub fc_max: Option<f64>,
    /// High-frequency fall-off `n` of the source spectrum ([`Shape`]).
    pub n: f64,
    /// Corner sharpness `γ` of the source spectrum ([`Shape`]).
    pub gamma: f64,
    /// Relative widening of the Mw bounds.
    pub mw_variability: f64,
    /// Largest misfit of a fit; `None` for no limit.
    pub max_misfit: Option<f64>,
    /// Lowest frequency of the energy integral (Hz); `None`: the spectrum's.
    pub energy_freq_min: Option<f64>,
    /// Highest frequency of the energy integral (Hz); `None`: the spectrum's.
    pub energy_freq_max: Option<f64>,
}

impl Default for FitParams {
    fn default() -> Self {
        Self {
            phase: Phase::S,
            weighting: Weighting::Noise,
            geometric_spreading: SpreadingModel::PowerLaw,
            spreading_exponent: 1.0,
            spreading_cutoff: 50_000.0,
            free_surface: 2.0,
            radiation_p: 0.52,
            radiation_s: 0.62,
            radius_constant: None,
            t_star_min: 0.001,
            t_star_max: 0.25,
            fc_min: None,
            fc_max: None,
            n: Shape::BRUNE.n,
            gamma: Shape::BRUNE.gamma,
            mw_variability: 0.1,
            max_misfit: None,
            energy_freq_min: None,
            energy_freq_max: None,
        }
    }
}

impl FitParams {
    /// Check the parameters.
    ///
    /// # Errors
    /// For a value out of range.
    pub fn validate(&self) -> Result<()> {
        nonnegative("spreading_exponent", self.spreading_exponent)?;
        positive("spreading_cutoff", self.spreading_cutoff)?;
        positive("free_surface", self.free_surface)?;
        positive("p_radiation", self.radiation_p)?;
        positive("s_radiation", self.radiation_s)?;
        if let Some(k) = self.radius_constant {
            positive("radius_constant", k)?;
        }
        nonnegative("t_star_min", self.t_star_min)?;
        nonnegative("t_star_max", self.t_star_max)?;
        if self.t_star_max < self.t_star_min {
            return Err(SourceError::invalid(
                "t_star_max must be at least t_star_min",
            ));
        }
        for (name, v) in [("fc_min", self.fc_min), ("fc_max", self.fc_max)] {
            if let Some(v) = v {
                positive(name, v)?;
            }
        }
        if let (Some(a), Some(b)) = (self.fc_min, self.fc_max)
            && b < a
        {
            return Err(SourceError::invalid("fc_max must be at least fc_min"));
        }
        self.shape().validate()?;
        nonnegative("mw_variability", self.mw_variability)?;
        if let Some(m) = self.max_misfit {
            positive("max_misfit", m)?;
        }
        for (name, v) in [
            ("energy_freqmin", self.energy_freq_min),
            ("energy_freqmax", self.energy_freq_max),
        ] {
            if let Some(v) = v {
                nonnegative(name, v)?;
            }
        }
        if let (Some(a), Some(b)) = (self.energy_freq_min, self.energy_freq_max)
            && b <= a
        {
            return Err(SourceError::invalid(
                "energy_freqmax must be above energy_freqmin",
            ));
        }
        Ok(())
    }

    /// The spreading model with its parameter.
    #[must_use]
    pub fn spreading(&self) -> Spreading {
        match self.geometric_spreading {
            SpreadingModel::PowerLaw => Spreading::PowerLaw {
                exponent: self.spreading_exponent,
            },
            SpreadingModel::Boatwright => Spreading::Boatwright {
                cutoff: self.spreading_cutoff,
            },
        }
    }

    /// The shape of the source spectrum.
    #[must_use]
    pub fn shape(&self) -> Shape {
        Shape {
            n: self.n,
            gamma: self.gamma,
        }
    }

    /// The average radiation pattern of the phase.
    #[must_use]
    pub fn average_radiation(&self) -> f64 {
        match self.phase {
            Phase::P => self.radiation_p,
            Phase::S => self.radiation_s,
        }
    }

    /// The source radius constant of the phase.
    #[must_use]
    pub fn radius_k(&self) -> f64 {
        self.radius_constant.unwrap_or(match self.phase {
            Phase::P => 0.38,
            Phase::S => 0.3724,
        })
    }
}

/// The spectra and, per spectrum, the path and medium (SI units).
#[derive(Debug, Clone, Copy)]
pub struct FitInputs<'a> {
    /// Frequencies (Hz), increasing.
    pub frequency: ArrayView1<'a, f64>,
    /// Signal displacement amplitude spectra (m·s), `(spectra, frequencies)`.
    pub signal: ArrayView2<'a, f64>,
    /// Noise displacement amplitude spectra (m·s), for the energy.
    pub noise: ArrayView2<'a, f64>,
    /// Weights of the fit.
    pub weight: ArrayView2<'a, f64>,
    /// Hypocentral distance (m).
    pub distance: ArrayView1<'a, f64>,
    /// Travel time of the phase (s), for the quality factor.
    pub travel_time: ArrayView1<'a, f64>,
    /// Density at the source (kg/m³).
    pub source_density: ArrayView1<'a, f64>,
    /// Velocity of the phase at the source (m/s).
    pub source_velocity: ArrayView1<'a, f64>,
    /// S velocity at the source (m/s), for the radius and the rigidity.
    pub source_shear_velocity: ArrayView1<'a, f64>,
    /// Density at the station (kg/m³).
    pub station_density: ArrayView1<'a, f64>,
    /// Velocity of the phase at the station (m/s).
    pub station_velocity: ArrayView1<'a, f64>,
    /// Radiation pattern coefficient of each spectrum.
    pub radiation: ArrayView1<'a, f64>,
}

/// One value with its lower and upper uncertainties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounded {
    /// The value.
    pub value: f64,
    /// Value minus the lower end of its interval.
    pub lower: f64,
    /// Upper end of its interval minus the value.
    pub upper: f64,
}

impl Bounded {
    const NAN: Self = Self {
        value: f64::NAN,
        lower: f64::NAN,
        upper: f64::NAN,
    };

    fn new(value: f64, low: f64, high: f64) -> Self {
        Self {
            value,
            lower: value - low,
            upper: high - value,
        }
    }
}

/// The fit of one spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// Status code ([`STATUS`]).
    pub status: i64,
    /// Usable frequencies.
    pub n_frequencies: i64,
    /// Moment magnitude.
    pub mw: Bounded,
    /// Corner frequency (Hz).
    pub fc: Bounded,
    /// Attenuation t* (s).
    pub t_star: Bounded,
    /// Whether a free t* is at a bound of its search: the spectrum asks for
    /// less (or more) attenuation, and fc makes up for it.
    pub t_star_at_bound: bool,
    /// Weighted RMS misfit (magnitude units).
    pub misfit: f64,
    /// Seismic moment (N·m).
    pub m0: Bounded,
    /// Source radius (m).
    pub radius: Bounded,
    /// Static stress drop (Pa).
    pub stress_drop: Bounded,
    /// Quality factor.
    pub quality_factor: Bounded,
    /// Radiated energy (J), all waves.
    pub energy: f64,
    /// Status code of the energy ([`ENERGY_STATUS`]).
    pub energy_status: i64,
    /// Apparent stress (Pa).
    pub apparent_stress: Bounded,
    /// Energy magnitude.
    pub me: f64,
}

impl Fit {
    fn failed(status: i64, n: usize) -> Self {
        Self {
            status,
            n_frequencies: n as i64,
            mw: Bounded::NAN,
            fc: Bounded::NAN,
            t_star: Bounded::NAN,
            t_star_at_bound: false,
            misfit: f64::NAN,
            m0: Bounded::NAN,
            radius: Bounded::NAN,
            stress_drop: Bounded::NAN,
            quality_factor: Bounded::NAN,
            energy: f64::NAN,
            energy_status: 1,
            apparent_stress: Bounded::NAN,
            me: f64::NAN,
        }
    }
}

/// The optimum of a weighted fit with its standard errors and misfit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Optimum {
    /// `(Mw, fc, t*)`.
    pub params: [f64; 3],
    /// Standard errors of the parameters.
    pub errors: [f64; 3],
    /// Weighted RMS misfit.
    pub misfit: f64,
    /// The bounds used, `[(min, max); 3]`.
    pub bounds: [(f64, f64); 3],
}

/// The weighted sum of squared residuals at `(mw, fc, t*)`.
fn cost(f: &[f64], y: &[f64], w: &[f64], q: [f64; 3], shape: Shape) -> f64 {
    f.iter()
        .zip(y)
        .zip(w)
        .map(|((&f, &y), &w)| w * (y - shape.magnitude(f, q[0], q[1], q[2])).powi(2))
        .sum()
}

/// Solve the symmetric 3x3 system `a x = b` for the free parameters
/// (`free[i]`), others 0; `None` if singular.
fn solve(a: &[[f64; 3]; 3], b: &[f64; 3], free: &[bool; 3]) -> Option<[f64; 3]> {
    let idx: Vec<usize> = (0..3).filter(|&i| free[i]).collect();
    let m = idx.len();
    let mut aug = vec![vec![0.0; m + 1]; m];
    for (r, &i) in idx.iter().enumerate() {
        for (c, &j) in idx.iter().enumerate() {
            aug[r][c] = a[i][j];
        }
        aug[r][m] = b[i];
    }
    for c in 0..m {
        let p = (c..m).max_by(|&x, &y| aug[x][c].abs().total_cmp(&aug[y][c].abs()))?;
        if aug[p][c].abs() < 1e-300 || !aug[p][c].is_finite() {
            return None;
        }
        aug.swap(c, p);
        for r in 0..m {
            if r != c {
                let factor = aug[r][c] / aug[c][c];
                for k in c..=m {
                    aug[r][k] -= factor * aug[c][k];
                }
            }
        }
    }
    let mut x = [0.0; 3];
    for (r, &i) in idx.iter().enumerate() {
        x[i] = aug[r][m] / aug[r][r];
    }
    Some(x)
}

/// The inverse of the block of the free parameters (`free[i]`) of a
/// symmetric 3x3 matrix, 0 elsewhere, or `None` if singular.
fn invert(a: &[[f64; 3]; 3], free: &[bool; 3]) -> Option<[[f64; 3]; 3]> {
    let mut inv = [[0.0; 3]; 3];
    for k in (0..3).filter(|&k| free[k]) {
        let mut e = [0.0; 3];
        e[k] = 1.0;
        let col = solve(a, &e, free)?;
        for i in 0..3 {
            inv[i][k] = col[i];
        }
    }
    Some(inv)
}

/// `Jᵀ W J` and `Jᵀ W r` at `q`, by `(Mw, ln fc, t*)` when `log_fc`.
fn normal(
    f: &[f64],
    y: &[f64],
    w: &[f64],
    q: [f64; 3],
    log_fc: bool,
    shape: Shape,
) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for ((&f, &y), &w) in f.iter().zip(y).zip(w) {
        let mut g = shape.gradient(f, q[1]);
        if log_fc {
            g[1] *= q[1];
        }
        let r = y - shape.magnitude(f, q[0], q[1], q[2]);
        for i in 0..3 {
            b[i] += w * g[i] * r;
            for j in 0..3 {
                a[i][j] += w * g[i] * g[j];
            }
        }
    }
    (a, b)
}

/// Whether the symmetric `a` is positive definite over the `free`
/// parameters: every pivot of its elimination is positive.
fn positive_definite(mut a: [[f64; 3]; 3], free: &[bool; 3]) -> bool {
    for i in (0..3).filter(|&i| free[i]) {
        if !(a[i][i] > 0.0 && a[i][i].is_finite()) {
            return false;
        }
        for j in (i + 1..3).filter(|&j| free[j]) {
            let factor = a[i][j] / a[i][i];
            for k in j..3 {
                a[j][k] -= factor * a[i][k];
            }
        }
    }
    true
}

/// Bounded Levenberg-Marquardt in `(Mw, ln fc, t*)` from `x`, whose cost
/// is `s`, projected onto `lower` and `upper`: the refined cost and point.
///
/// The matrix is `Jᵀ W J` or, with `full`, the full second derivative of
/// the cost: without the curvature of the model in ln fc, a spectrum that
/// resolves fc and t* poorly takes a thousand steps and more. Far from a
/// minimum the full one can be indefinite, and its step no descent:
/// `lambda` grows until it is positive definite.
fn refine(
    f: &[f64],
    y: &[f64],
    w: &[f64],
    (mut s, mut x): (f64, [f64; 3]),
    [lower, upper]: [[f64; 3]; 2],
    shape: Shape,
    full: bool,
) -> (f64, [f64; 3]) {
    let mut lambda = 1e-3;
    for _ in 0..200 {
        let q = [x[0], x[1].exp(), x[2]];
        let (mut a, b) = normal(f, y, w, q, true, shape);
        let scale: [f64; 3] = std::array::from_fn(|i| a[i][i].max(1e-12));
        if full {
            for ((&f, &y), &w) in f.iter().zip(y).zip(w) {
                let r = y - shape.magnitude(f, q[0], q[1], q[2]);
                a[1][1] -= w * r * shape.curvature(f, q[1]);
            }
        }
        // Fixed parameters, and those at a bound with the descent pointing
        // out, stay there.
        let free: [bool; 3] = std::array::from_fn(|i| {
            !(lower[i] == upper[i]
                || (x[i] <= lower[i] && b[i] < 0.0)
                || (x[i] >= upper[i] && b[i] > 0.0))
        });
        let mut improved = false;
        while lambda < 1e12 {
            let mut damped = a;
            for i in 0..3 {
                damped[i][i] += lambda * scale[i];
            }
            let step = (!full || positive_definite(damped, &free))
                .then(|| solve(&damped, &b, &free))
                .flatten();
            let Some(step) = step else {
                lambda *= 10.0;
                continue;
            };
            let trial: [f64; 3] =
                std::array::from_fn(|i| (x[i] + step[i]).clamp(lower[i], upper[i]));
            let st = cost(f, y, w, [trial[0], trial[1].exp(), trial[2]], shape);
            if st < s {
                let gain = (s - st) / s.max(1e-300);
                x = trial;
                s = st;
                lambda = (lambda / 10.0).max(1e-12);
                improved = gain > 1e-15;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (s, x)
}

/// The cells of a grid of `rows` rows (`cost`, row by row) whose cost is
/// below that of their (up to 8) neighbours, lowest first; of equal
/// neighbours the first counts as the lower.
fn grid_minima(cost: &[f64], rows: usize) -> Vec<usize> {
    let columns = cost.len() / rows;
    let lower = |a: usize, b: usize| cost[a] < cost[b] || (cost[a] == cost[b] && a < b);
    let mut minima: Vec<usize> = (0..cost.len())
        .filter(|&k| {
            let (r, c) = (k / columns, k % columns);
            (r.saturating_sub(1)..(r + 2).min(rows)).all(|i| {
                (c.saturating_sub(1)..(c + 2).min(columns))
                    .map(|j| i * columns + j)
                    .all(|n| n == k || lower(k, n))
            })
        })
        .collect();
    minima.sort_by(|&a, &b| cost[a].total_cmp(&cost[b]));
    minima
}

/// The weighted least-squares fit of the `shape` ([`Shape::magnitude`])
/// to `(f, y, w)` within `bounds` (`[(Mw), (fc), (t*)]`, fc bounds
/// positive): a grid search over `(fc, t*)` with the best `Mw` in closed
/// form, each local minimum of the grid refined by bounded
/// Levenberg-Marquardt in `(Mw, ln fc, t*)`, and the lowest kept: fc and
/// t* trade off, and a spectrum can have a minimum at a low fc and one at a
/// high fc or its bound whose misfits differ by less than the grid's error.
/// A parameter with equal bounds is fixed: it has no grid, no step and an
/// error of 0, and it does not count in the degrees of freedom.
#[must_use]
pub fn fit_shape(
    f: &[f64],
    y: &[f64],
    w: &[f64],
    bounds: [(f64, f64); 3],
    shape: Shape,
) -> Optimum {
    let [(m_lo, m_hi), (f_lo, f_hi), (t_lo, t_hi)] = bounds;
    let total: f64 = w.iter().sum();
    let fixed = bounds.map(|(lo, hi)| lo == hi);
    // Grid fractions of a parameter's range: none for a fixed one.
    let steps = |fixed: bool| -> Vec<f64> {
        let n_grid = if fixed { 1 } else { 80 };
        (0..n_grid)
            .map(|a| a as f64 / (n_grid - 1).max(1) as f64)
            .collect()
    };
    let (f_steps, t_steps) = (steps(fixed[1]), steps(fixed[2]));
    let mut costs = Vec::with_capacity(f_steps.len() * t_steps.len());
    let mut points = Vec::with_capacity(costs.capacity());
    let mut g = vec![0.0; f.len()];
    for &a in &f_steps {
        let fc = f_lo * (f_hi / f_lo).powf(a);
        for &b in &t_steps {
            let ts = t_lo + (t_hi - t_lo) * b;
            let mut num = 0.0;
            for (k, &fk) in f.iter().enumerate() {
                g[k] = shape.magnitude(fk, 0.0, fc, ts);
                num += w[k] * (y[k] - g[k]);
            }
            let mw = (num / total).clamp(m_lo, m_hi);
            let s: f64 = (0..f.len())
                .map(|k| w[k] * (y[k] - mw - g[k]).powi(2))
                .sum();
            costs.push(s);
            points.push([mw, fc.ln(), ts]);
        }
    }
    let lower = [m_lo, f_lo.ln(), t_lo];
    let upper = [m_hi, f_hi.ln(), t_hi];
    let (mut s, mut x) = (f64::INFINITY, points[0]);
    let minima = grid_minima(&costs, f_steps.len());
    // The full second derivative from every minimum; and `Jᵀ W J` from the
    // best cell, whose longer steps get past the kinks of a very sharp corner.
    let best = (0..costs.len())
        .filter(|&k| costs[k] < f64::INFINITY)
        .min_by(|&i, &j| costs[i].total_cmp(&costs[j]));
    let starts = minima.iter().map(|&k| (k, true));
    for (k, full) in starts.chain(best.map(|k| (k, false))) {
        let start = (costs[k], points[k]);
        let (sk, xk) = refine(f, y, w, start, [lower, upper], shape, full);
        if sk < s {
            (s, x) = (sk, xk);
        }
    }
    // exp(ln fc) can round past a bound (or off a fixed fc).
    let params = [x[0], x[1].exp().clamp(f_lo, f_hi), x[2]];
    let n = f.len();
    let free = fixed.map(|v| !v);
    let n_free = free.iter().filter(|&&v| v).count();
    let (a, _) = normal(f, y, w, params, false, shape);
    let errors = match invert(&a, &free) {
        Some(inv) if n > n_free => {
            let s2 = s / (n - n_free) as f64;
            std::array::from_fn(|i| (inv[i][i] * s2).max(0.0).sqrt())
        }
        _ => free.map(|v| if v { f64::INFINITY } else { 0.0 }),
    };
    Optimum {
        params,
        errors,
        misfit: (s / total).sqrt(),
        bounds,
    }
}

/// SourceSpec's initial values and bounds of a fit of `y` with weights
/// `w` (on frequencies `f`): `None` when the weights give no range.
fn start(f: &[f64], y: &[f64], w: &[f64], p: &FitParams) -> Option<[(f64, f64); 3]> {
    let n = f.len();
    // Equal weights (SourceSpec's fallback for a noise window of zeros)
    // have no maximum to start from: start as for uniform weighting.
    let equal = w.iter().all(|&v| v == 1.0);
    let (i0, i1) = match p.weighting {
        Weighting::Noise if !equal => {
            let i0 = w.iter().position(|&v| v > 0.5)?;
            let maxima: Vec<usize> = (1..n - 1)
                .filter(|&i| w[i] > w[i - 1] && w[i] > w[i + 1] && w[i] > 0.5)
                .collect();
            let first = *maxima.first()?;
            let i1 = if first == i0 {
                maxima.get(1).copied().unwrap_or(i0 + 5)
            } else {
                first
            };
            (i0, i1)
        }
        _ => (0, n / 2),
    };
    let seg = &y[i0..i1.min(n)];
    if seg.is_empty() {
        return None;
    }
    let fc0 = f[i1.min(n - 1)];
    let lo = seg.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = seg.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let v = if p.mw_variability > 0.0 {
        p.mw_variability
    } else {
        1e-6
    };
    let mut mw = (lo - lo.abs() * v, hi + hi.abs() * v);
    // A corner more gradual than Brune's (γ < 1) lowers the spectrum below
    // fc by up to (2/3) log10(2) (1/γ - 1) more: room for its plateau.
    let gamma = p.gamma;
    if gamma < 1.0 {
        mw.1 += 2.0 / 3.0 * std::f64::consts::LOG10_2 * (1.0 / gamma - 1.0);
    }
    if !(mw.0.is_finite() && mw.1.is_finite() && fc0.is_finite() && fc0 > 0.0) {
        return None;
    }
    // Explicit bounds hold; a missing one is a decade from the start (or
    // from the other bound when the start is outside it).
    let fc = (
        p.fc_min
            .unwrap_or_else(|| (fc0 / 10.0).min(p.fc_max.map_or(f64::INFINITY, |b| b / 10.0))),
        p.fc_max
            .unwrap_or_else(|| (fc0 * 10.0).max(p.fc_min.map_or(0.0, |a| a * 10.0))),
    );
    Some([mw, fc, (p.t_star_min, p.t_star_max)])
}

/// The spectral integral of the radiated energy (m⁴/s): the trapezoid
/// integral over `f` (Hz) of `(2π f G(f) U(f) exp(π f t*))²`, with `g` the
/// spreading factors and `u` the displacement spectrum.
fn energy_integral(f: &[f64], g: &[f64], u: &[f64], t_star: f64) -> f64 {
    let v: Vec<f64> = (0..f.len())
        .map(|k| (2.0 * PI * f[k] * g[k] * u[k] * (PI * f[k] * t_star).exp()).powi(2))
        .collect();
    (1..f.len())
        .map(|k| 0.5 * (v[k] + v[k - 1]) * (f[k] - f[k - 1]))
        .sum()
}

/// Fit one spectrum (row `i`).
fn fit_one(x: &FitInputs<'_>, i: usize, p: &FitParams) -> Fit {
    let r = x.distance[i];
    let medium = [
        x.source_density[i],
        x.source_velocity[i],
        x.source_shear_velocity[i],
        x.station_density[i],
        x.station_velocity[i],
        x.radiation[i],
    ];
    if !(r.is_finite() && r > 0.0 && medium.iter().all(|v| v.is_finite() && *v > 0.0)) {
        return Fit::failed(6, 0);
    }
    let coeff = moment_coefficient(
        medium[0],
        medium[1],
        medium[3],
        medium[4],
        p.free_surface,
        medium[5],
    );
    let spreading = p.spreading();
    let (mut f, mut y, mut w, mut g, mut u, mut un) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (k, &fk) in x.frequency.iter().enumerate() {
        let (s, wk) = (x.signal[[i, k]], x.weight[[i, k]]);
        let wk = match p.weighting {
            Weighting::Noise => wk,
            Weighting::Uniform => 1.0,
        };
        if !(s.is_finite() && s > 0.0 && wk.is_finite() && wk > 0.0) {
            continue;
        }
        let gk = spreading.factor(r, fk);
        let yk = ((coeff * gk * s).log10() - 9.1) / 1.5;
        if !yk.is_finite() {
            continue;
        }
        f.push(fk);
        y.push(yk);
        w.push(wk);
        g.push(gk);
        u.push(s);
        un.push(x.noise[[i, k]]);
    }
    let n = f.len();
    if n < 4 {
        return Fit::failed(1, n);
    }
    let Some(bounds) = start(&f, &y, &w, p) else {
        return Fit::failed(2, n);
    };
    let shape = p.shape();
    let opt = fit_shape(&f, &y, &w, bounds, shape);
    let [mw, fc, ts] = opt.params;
    let [e_mw, e_fc, e_ts] = opt.errors;
    // A fixed fc or t* (equal bounds) is not at a bound.
    let (fc_lo, fc_hi) = bounds[1];
    let fc_free = fc_lo < fc_hi;
    let (ts_lo, ts_hi) = bounds[2];
    let near = |bound: f64| (ts - bound).abs() <= 1e-8 + 1e-4 * bound;
    let t_star_at_bound = ts_lo < ts_hi && (near(ts_lo) || near(ts_hi));
    let status = if fc_free && (fc - fc_lo).abs() <= 1e-8 + 0.1 * fc_lo {
        3
    } else if fc_free && (fc - fc_hi).abs() <= 1e-8 + 1e-4 * fc_hi {
        4
    } else if p.max_misfit.is_some_and(|m| opt.misfit > m) {
        5
    } else {
        0
    };
    // Derived parameters and their intervals (SourceSpec's propagation).
    let m0 = seismic_moment(mw);
    let (m0_lo, m0_hi) = (seismic_moment(mw - e_mw), seismic_moment(mw + e_mw));
    let (beta, k) = (medium[2], p.radius_k());
    // (Where the interval of fc reaches zero, the lowest frequency stands for its
    // end; below that the radius has no upper bound.)
    let fc_low = match fc - e_fc {
        low if low <= 0.0 && fc > f[0] => f[0],
        low if low <= 0.0 => 0.0,
        low => low,
    };
    let radius = source_radius(fc, beta, k);
    let (r_lo, r_hi) = (
        source_radius(fc + e_fc, beta, k),
        source_radius(fc_low, beta, k),
    );
    let ts_low = ts - e_ts;
    let tt = x.travel_time[i];
    // A fixed t* (equal bounds, 0 included: Q infinite) fixes Q.
    let quality = if bounds[2].0 == bounds[2].1 {
        Bounded {
            value: quality_factor(tt, ts),
            lower: 0.0,
            upper: 0.0,
        }
    } else {
        let value = quality_factor(tt, ts);
        Bounded {
            value,
            lower: value - quality_factor(tt, ts + e_ts),
            // No upper bound where the interval of t* reaches zero (NaN without
            // a travel time).
            upper: if ts_low <= 0.0 {
                value + f64::INFINITY
            } else {
                quality_factor(tt, ts_low) - value
            },
        }
    };
    // Radiated energy, with the noise energy subtracted. A limit that is a
    // frequency of the grid keeps it, whichever way the grid rounded it.
    let (e_lo, e_hi) = (
        p.energy_freq_min.unwrap_or(f64::NEG_INFINITY) * (1.0 - 1e-9),
        p.energy_freq_max.unwrap_or(f64::INFINITY) * (1.0 + 1e-9),
    );
    let band: Vec<usize> = (0..n)
        .filter(|&k| f[k] >= e_lo && f[k] <= e_hi && un[k].is_finite())
        .collect();
    let pick = |v: &[f64]| band.iter().map(|&k| v[k]).collect::<Vec<f64>>();
    let (energy, energy_status) = if band.len() >= 2 {
        let (fb, gb) = (pick(&f), pick(&g));
        let integral =
            energy_integral(&fb, &gb, &pick(&u), ts) - energy_integral(&fb, &gb, &pick(&un), ts);
        let c = p.average_radiation() / (medium[5] * p.free_surface);
        let total = match p.phase {
            Phase::P => 1.0 + S_TO_P_ENERGY,
            Phase::S => 1.0 + 1.0 / S_TO_P_ENERGY,
        };
        let fraction = shape.energy_fraction(fb[fb.len() - 1], fc);
        let er = 8.0 * PI * c * c * medium[3] * medium[4] * total * integral / fraction;
        // Brune's fraction is positive for any finite fc (an infinite fc
        // gives an energy that is not finite, status 4, for every shape).
        if !shape.is_brune() && fc.is_finite() && (fraction.is_nan() || fraction <= 0.0) {
            (f64::NAN, 5)
        } else if !er.is_finite() {
            (f64::NAN, 4)
        } else if er > 0.0 {
            (er, 0)
        } else {
            (f64::NAN, 3)
        }
    } else {
        (f64::NAN, 2)
    };
    let mu = medium[0] * beta * beta;
    Fit {
        status,
        n_frequencies: n as i64,
        mw: Bounded {
            value: mw,
            lower: e_mw,
            upper: e_mw,
        },
        fc: Bounded {
            value: fc,
            lower: e_fc,
            upper: e_fc,
        },
        t_star: Bounded {
            value: ts,
            lower: e_ts,
            upper: e_ts,
        },
        t_star_at_bound,
        misfit: opt.misfit,
        m0: Bounded::new(m0, m0_lo, m0_hi),
        radius: Bounded::new(radius, r_lo, r_hi),
        stress_drop: Bounded::new(
            static_stress_drop(m0, radius),
            static_stress_drop(m0_lo, r_hi),
            static_stress_drop(m0_hi, r_lo),
        ),
        quality_factor: quality,
        energy,
        energy_status,
        apparent_stress: Bounded::new(
            apparent_stress(mu, energy, m0),
            apparent_stress(mu, energy, m0_hi),
            apparent_stress(mu, energy, m0_lo),
        ),
        me: energy_magnitude(energy),
    }
}

/// Fit every spectrum of `x` (in parallel; results do not depend on the
/// number of threads).
///
/// # Errors
/// For invalid parameters or arrays of inconsistent shapes.
pub fn fit_spectra(x: &FitInputs<'_>, p: &FitParams) -> Result<Vec<Fit>> {
    p.validate()?;
    let (n, nf) = x.signal.dim();
    check_size("the number of spectra", n, MAX_ROWS)?;
    check_size("the number of frequencies", nf, MAX_FREQUENCIES)?;
    check_size("spectra times frequencies", n.saturating_mul(nf), MAX_CELLS)?;
    require_len("frequency", x.frequency.len(), nf)?;
    for (name, a) in [("noise", &x.noise), ("weight", &x.weight)] {
        if a.dim() != (n, nf) {
            return Err(SourceError::invalid(format!(
                "{name} has shape {:?}, signal {:?}",
                a.dim(),
                (n, nf)
            )));
        }
    }
    for (name, len) in [
        ("distance", x.distance.len()),
        ("travel_time", x.travel_time.len()),
        ("source_density", x.source_density.len()),
        ("source_velocity", x.source_velocity.len()),
        ("source_shear_velocity", x.source_shear_velocity.len()),
        ("station_density", x.station_density.len()),
        ("station_velocity", x.station_velocity.len()),
        ("radiation", x.radiation.len()),
    ] {
        require_len(name, len, n)?;
    }
    if x.frequency.iter().any(|f| !(f.is_finite() && *f > 0.0))
        || x.frequency.windows(2).into_iter().any(|w| w[1] <= w[0])
    {
        return Err(SourceError::invalid(
            "frequency must be positive, finite and increasing",
        ));
    }
    Ok((0..n).into_par_iter().map(|i| fit_one(x, i, p)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{brune_magnitude, moment_magnitude};
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2};
    use proptest::prelude::*;

    const BOUNDS: [(f64, f64); 3] = [(2.0, 3.0), (0.4, 40.0), (0.001, 0.25)];

    fn grid() -> Vec<f64> {
        (0..60).map(|k| 0.5 * 10f64.powf(k as f64 * 0.04)).collect()
    }

    #[test]
    fn grid_minima_are_ordered_and_a_plateau_counts_once() {
        // Two basins (0.5 and 0.2) and a corner on a plateau of 1.
        let cost = [
            1.0, 1.0, 1.0, 1.0, //
            1.0, 0.5, 0.9, 0.8, //
            1.0, 0.9, 0.7, 0.2,
        ];
        assert_eq!(grid_minima(&cost, 3), [11, 5]);
        assert_eq!(grid_minima(&[1.0; 12], 3), [0]);
        assert_eq!(grid_minima(&[3.0, 1.0, 2.0, 1.0], 1), [1, 3]);
        assert_eq!(grid_minima(&[4.0], 1), [0]);
    }

    /// The S spectrum of CI.CLC of ci41134935 (M 1.5, near Trona), SCSN
    /// data: `(first index of the 0.04-decade grid from 0.5 Hz, Y, w)`.
    #[rustfmt::skip]
    const TWO_MINIMA: (usize, [f64; 37], [f64; 37]) = (8, [
        1.4188, 1.4171, 1.4164, 1.4195, 1.4266, 1.4464, 1.4724, 1.5040, 1.5299, 1.5197, 1.4685,
        1.4217, 1.4244, 1.4407, 1.4400, 1.4181, 1.4135, 1.4175, 1.3993, 1.3625, 1.3771, 1.4056,
        1.3678, 1.3229, 1.3530, 1.3740, 1.3341, 1.2687, 1.2142, 1.1860, 1.1941, 1.1955, 1.1747,
        1.1593, 1.1468, 1.1241, 1.0020,
    ], [
        0.0540, 0.1707, 0.2772, 0.3730, 0.4664, 0.5517, 0.6181, 0.6631, 0.7077, 0.7382, 0.7348,
        0.7004, 0.6534, 0.6200, 0.6211, 0.6706, 0.7419, 0.8013, 0.8312, 0.8430, 0.8554, 0.8773,
        0.8977, 0.9091, 0.9165, 0.9211, 0.9181, 0.9114, 0.9114, 0.9225, 0.9410, 0.9622, 0.9824,
        0.9966, 1.0000, 0.9780, 0.9141,
    ]);

    /// As [`TWO_MINIMA`], of CI.SRT of ci40183866.
    #[rustfmt::skip]
    const MW_AT_ITS_BOUND: (usize, [f64; 27], [f64; 27]) = (18, [
        1.4011, 1.4139, 1.4083, 1.3871, 1.3499, 1.2877, 1.2386, 1.2020, 1.2030, 1.2311, 1.2335,
        1.2031, 1.1579, 1.0763, 1.0083, 0.9971, 0.9683, 0.8993, 0.8325, 0.7858, 0.7467, 0.6840,
        0.5749, 0.4577, 0.3881, 0.3693, 0.3307,
    ], [
        0.2541, 0.3525, 0.4390, 0.4789, 0.4740, 0.4507, 0.4392, 0.4526, 0.4989, 0.5735, 0.6609,
        0.7436, 0.8003, 0.8167, 0.8160, 0.8218, 0.8212, 0.8143, 0.8340, 0.8891, 0.9552, 1.0000,
        0.9980, 0.9612, 0.9311, 0.8999, 0.8233,
    ]);

    /// The frequencies of `n` values from index `first` of the spectra's
    /// default grid.
    fn frequencies(first: usize, n: usize) -> Vec<f64> {
        (first..first + n)
            .map(|k| 0.5 * 10f64.powf(k as f64 * 0.04))
            .collect()
    }

    /// Two minima, at 16.3 Hz and at the upper fc bound, whose misfits
    /// differ by 0.4 %, less than the error of the grid's cells: the cell
    /// with the lowest cost is beside the higher minimum (issue #85).
    #[test]
    fn the_lower_of_two_minima_is_found() {
        let (first, y, w) = TWO_MINIMA;
        let f = frequencies(first, y.len());
        let fit = |lo: f64, hi: f64| {
            let bounds = [(1.3018, 1.6829), (lo, hi), (0.001, 0.25)];
            fit_shape(&f, &y, &w, bounds, Shape::BRUNE)
        };
        let (whole, low, high) = (fit(0.2393, 23.93), fit(0.2393, 20.0), fit(20.0, 23.93));
        assert!(low.misfit < high.misfit * (1.0 - 3e-3));
        assert_relative_eq!(whole.misfit, low.misfit, max_relative = 1e-9);
        assert!((whole.params[1] - 16.34).abs() < 0.05, "{whole:?}");
        assert_eq!(high.params[1], 23.93);
    }

    /// Exact spectra of sharp corners are fitted exactly.
    #[test]
    fn exact_spectra_of_sharp_corners_are_recovered() {
        let recovered = |n: f64, gamma: f64, f: &[f64], fc: f64, t_star: f64, range| {
            let shape = Shape { n, gamma };
            let y: Vec<f64> = f
                .iter()
                .map(|&f| shape.magnitude(f, 2.0, fc, t_star))
                .collect();
            let bounds = [(1.7, 2.2), range, (0.001, 0.25)];
            let o = fit_shape(f, &y, &vec![1.0; f.len()], bounds, shape);
            assert!(o.misfit < 1e-9, "n {n}, gamma {gamma}, fc {fc}: {o:?}");
        };
        recovered(2.5, 4.0, &[1.0, 2.0, 3.0, 4.0], 6.2, 0.035, (0.3, 30.0));
        // The full second derivative alone stops at a kink of some of these.
        let f: Vec<f64> = (0..16).map(|k| 0.5 * 1.25f64.powi(k)).collect();
        for k in 0..60 {
            let fc = 1.02 * 1.03f64.powi(k);
            recovered(3.0, 20.0, &f, fc, 0.01, (0.3, 30.0));
        }
        recovered(3.0, 1e308, &[0.5, 1.0, 2.0, 4.0], 1.0, 0.05, (1.0, 10.0));
    }

    /// Cells without a cost around the best one hide it from
    /// `grid_minima`; it is refined all the same.
    #[test]
    fn the_best_cell_is_refined_beside_cells_without_a_cost() {
        let f = [1.0, 2.0, 3.0, 4.0];
        let y = f.map(|f| Shape::BRUNE.magnitude(f, 2.0, 3e-154, 0.05));
        let bounds = [(2.0, 2.0), (1e-155, 1e-153), (0.05, 0.05)];
        let o = fit_shape(&f, &y, &[1.0, 1.0, 1.0, 0.0], bounds, Shape::BRUNE);
        assert!(o.misfit < 1e-9, "{o:?}");
    }

    /// Where the full second derivative is indefinite, its step pointed out
    /// of the bounds in fc, and the refinement stopped there.
    #[test]
    fn the_full_second_derivative_descends_from_afar() {
        let shape = Shape { n: 2.5, gamma: 4.0 };
        let f = [1.0, 2.0, 3.0, 4.0];
        let y = f.map(|f| shape.magnitude(f, 2.0, 6.2, 0.035));
        let w = [1.0; 4];
        let bounds = [[1.7, 0.3f64.ln(), 0.001], [2.2, 30f64.ln(), 0.25]];
        for fc in (0..12).map(|k| 2.0 * 1.25f64.powi(k)) {
            for t_star in (0..20).map(|k| 0.001 + 0.005 * f64::from(k)) {
                // The best Mw there, as a cell of the grid has it.
                let level = |k: usize| y[k] - shape.magnitude(f[k], 0.0, fc, t_star);
                let mw = ((0..4).map(level).sum::<f64>() / 4.0).clamp(1.7, 2.2);
                let s = cost(&f, &y, &w, [mw, fc, t_star], shape);
                let start = (s, [mw, fc.ln(), t_star]);
                let (s, x) = refine(&f, &y, &w, start, bounds, shape, true);
                assert!(s < 1e-18, "from fc {fc}, t* {t_star}: {s:e} at {x:?}");
            }
        }
    }

    /// fc and t* trade off along a valley of nearly equal misfit: from its
    /// far end the refinement must still reach the minimum (issue #85).
    #[test]
    fn a_poorly_resolved_corner_converges() {
        let (first, y, w) = MW_AT_ITS_BOUND;
        let f = frequencies(first, y.len());
        let (lower, upper) = (
            [1.0421, 0.8689f64.ln(), 0.001],
            [1.35685, 86.89f64.ln(), 0.25],
        );
        let from = |fc: f64, t_star: f64| {
            let x = [1.35685, fc.ln(), t_star];
            let s = cost(&f, &y, &w, [x[0], fc, x[2]], Shape::BRUNE);
            refine(&f, &y, &w, (s, x), [lower, upper], Shape::BRUNE, true)
        };
        let (a, b) = (from(8.0, 0.01), from(14.0, 0.023));
        assert_eq!((a.1[0], b.1[0]), (1.35685, 1.35685));
        assert_relative_eq!(a.0, b.0, max_relative = 1e-12);
        assert_relative_eq!(a.1[1], b.1[1], max_relative = 1e-5);
    }

    #[test]
    fn fit_recovers_an_exact_model() {
        let f = grid();
        let y: Vec<f64> = f
            .iter()
            .map(|&f| brune_magnitude(f, 2.5, 4.0, 0.02))
            .collect();
        let w = vec![1.0; f.len()];
        let o = fit_shape(&f, &y, &w, BOUNDS, Shape::BRUNE);
        assert_relative_eq!(o.params[0], 2.5, epsilon = 1e-8);
        assert_relative_eq!(o.params[1], 4.0, max_relative = 1e-7);
        assert_relative_eq!(o.params[2], 0.02, epsilon = 1e-9);
        assert!(o.misfit < 1e-8);
        // Bounds hold: a t* above the truth's upper bound is clamped.
        let o = fit_shape(
            &f,
            &y,
            &w,
            [(2.0, 3.0), (0.4, 40.0), (0.03, 0.25)],
            Shape::BRUNE,
        );
        assert_relative_eq!(o.params[2], 0.03, epsilon = 1e-12);
    }

    #[test]
    fn start_bounds_hold_negative_magnitudes() {
        // SourceSpec's `Mw_0_min * 0.9`, `Mw_0_max * 1.1` would give the
        // empty interval (-0.45, -0.55) for a plateau at -0.5.
        let f = grid();
        let y: Vec<f64> = f
            .iter()
            .map(|&f| brune_magnitude(f, -0.5, 1e6, 0.0))
            .collect();
        let w = vec![1.0; f.len()];
        let p = FitParams {
            weighting: Weighting::Uniform,
            ..FitParams::default()
        };
        let [mw, _, _] = start(&f, &y, &w, &p).unwrap();
        assert!(mw.0 < -0.5 && mw.1 > -0.5, "{mw:?}");
        assert_relative_eq!(mw.0, -0.55, epsilon = 1e-6);
    }

    #[test]
    fn errors_follow_curve_fit() {
        // Residuals of ±e on alternating points: s² = Σ w r² / (n - 3).
        let f = grid();
        let y: Vec<f64> = f
            .iter()
            .enumerate()
            .map(|(k, &f)| {
                brune_magnitude(f, 2.5, 4.0, 0.02) + if k % 2 == 0 { 0.01 } else { -0.01 }
            })
            .collect();
        let w = vec![1.0; f.len()];
        let o = fit_shape(&f, &y, &w, BOUNDS, Shape::BRUNE);
        assert!(o.errors.iter().all(|e| e.is_finite() && *e > 0.0));
        assert_relative_eq!(o.misfit, 0.01, max_relative = 0.05);
        // Too few points for errors.
        let o = fit_shape(&f[..3], &y[..3], &w[..3], BOUNDS, Shape::BRUNE);
        assert!(o.errors.iter().all(|e| e.is_infinite()));
    }

    #[test]
    fn solve_detects_singular_matrices() {
        let a = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(solve(&a, &[1.0, 1.0, 1.0], &[true; 3]).is_none());
        assert!(invert(&a, &[true; 3]).is_none());
        let x = solve(&a, &[2.0, 0.0, 3.0], &[true, false, true]).unwrap();
        assert_eq!(x, [2.0, 0.0, 3.0]);
    }

    /// Inputs of `n` spectra of the model `(mw, fc, t*)` seen at `r` (m) by
    /// a medium of 2700 kg/m³ and 3500 m/s.
    struct Case {
        f: Array1<f64>,
        signal: Array2<f64>,
        noise: Array2<f64>,
        weight: Array2<f64>,
        r: Array1<f64>,
        tt: Array1<f64>,
        rho: Array1<f64>,
        v: Array1<f64>,
        rad: Array1<f64>,
    }

    fn case(mw: f64, fc: f64, ts: f64, r: f64, n: usize) -> Case {
        shaped_case(mw, fc, ts, r, n, Shape::BRUNE)
    }

    /// [`case`] with spectra of the given shape.
    fn shaped_case(mw: f64, fc: f64, ts: f64, r: f64, n: usize, shape: Shape) -> Case {
        let f = Array1::from(grid());
        let p = FitParams::default();
        let coeff = moment_coefficient(2700.0, 3500.0, 2700.0, 3500.0, 2.0, 0.62);
        let row: Vec<f64> = f
            .iter()
            .map(|&f| {
                seismic_moment(shape.magnitude(f, mw, fc, ts))
                    / (coeff * p.spreading().factor(r, f))
            })
            .collect();
        let mut signal = Array2::zeros((n, f.len()));
        for i in 0..n {
            signal.row_mut(i).assign(&Array1::from(row.clone()));
        }
        let weight = Array2::from_elem((n, f.len()), 1.0);
        let noise = &signal * 1e-6;
        Case {
            f,
            signal,
            noise,
            weight,
            r: Array1::from_elem(n, r),
            tt: Array1::from_elem(n, r / 3500.0),
            rho: Array1::from_elem(n, 2700.0),
            v: Array1::from_elem(n, 3500.0),
            rad: Array1::from_elem(n, 0.62),
        }
    }

    fn inputs(c: &Case) -> FitInputs<'_> {
        FitInputs {
            frequency: c.f.view(),
            signal: c.signal.view(),
            noise: c.noise.view(),
            weight: c.weight.view(),
            distance: c.r.view(),
            travel_time: c.tt.view(),
            source_density: c.rho.view(),
            source_velocity: c.v.view(),
            source_shear_velocity: c.v.view(),
            station_density: c.rho.view(),
            station_velocity: c.v.view(),
            radiation: c.rad.view(),
        }
    }

    #[test]
    fn equal_noise_weights_start_as_uniform_ones() {
        // SourceSpec's fallback for a noise window of zeros gives equal
        // weights, which have no maximum to start a noise-weighted fit from.
        let c = case(3.0, 6.0, 0.02, 1e4, 1);
        let fits = fit_spectra(&inputs(&c), &FitParams::default()).unwrap();
        assert_eq!(fits[0].status, 0);
        assert_relative_eq!(fits[0].fc.value, 6.0, max_relative = 1e-3);
    }

    #[test]
    fn explicit_corner_frequency_bounds_hold() {
        let c = case(3.0, 6.0, 0.02, 1e4, 1);
        for (lo, hi) in [
            (Some(9.0), Some(12.0)),
            (Some(9.0), None),
            (None, Some(3.0)),
        ] {
            let p = FitParams {
                fc_min: lo,
                fc_max: hi,
                ..FitParams::default()
            };
            let fit = &fit_spectra(&inputs(&c), &p).unwrap()[0];
            let fc = fit.fc.value;
            assert!(
                fc >= lo.unwrap_or(0.0) * (1.0 - 1e-12)
                    && fc <= hi.unwrap_or(f64::INFINITY) * (1.0 + 1e-12),
                "{lo:?} {hi:?}: {fc}"
            );
            assert_ne!(fit.status, 0, "{lo:?} {hi:?}: {fc}");
        }
    }

    #[test]
    fn equal_bounds_fix_a_parameter() {
        let c = case(3.0, 6.0, 0.02, 1e4, 1);
        let fit_with = |p: FitParams| fit_spectra(&inputs(&c), &p).unwrap()[0];
        // t* fixed at the truth: fc recovered, t* exact with no error, its Q
        // with no interval, the free parameters' errors finite.
        let fit = fit_with(FitParams {
            t_star_min: 0.02,
            t_star_max: 0.02,
            ..FitParams::default()
        });
        assert_eq!(fit.status, 0);
        assert_eq!(fit.t_star.value, 0.02);
        assert_eq!((fit.t_star.lower, fit.t_star.upper), (0.0, 0.0));
        assert_eq!(fit.quality_factor.lower, 0.0);
        assert_eq!(fit.quality_factor.upper, 0.0);
        assert_relative_eq!(fit.fc.value, 6.0, max_relative = 1e-6);
        assert!(fit.mw.lower.is_finite() && fit.fc.lower.is_finite());
        // t* fixed below the truth: fc drops to take up the high-frequency
        // decay (the fc-t* trade-off).
        let low = fit_with(FitParams {
            t_star_min: 0.005,
            t_star_max: 0.005,
            ..FitParams::default()
        });
        assert_eq!(low.t_star.value, 0.005);
        assert!(low.fc.value < 6.0, "{}", low.fc.value);
        // No attenuation: t* fixed at 0, Q infinite with no interval.
        let none = fit_spectra(
            &inputs(&case(3.0, 6.0, 0.0, 1e4, 1)),
            &FitParams {
                t_star_min: 0.0,
                t_star_max: 0.0,
                ..FitParams::default()
            },
        )
        .unwrap()[0];
        assert_eq!(none.status, 0);
        assert_eq!(none.t_star.value, 0.0);
        assert_relative_eq!(none.fc.value, 6.0, max_relative = 1e-6);
        assert_eq!(none.quality_factor.value, f64::INFINITY);
        assert_eq!(
            (none.quality_factor.lower, none.quality_factor.upper),
            (0.0, 0.0)
        );
        // fc fixed: neither status 3 nor 4 (at a bound), t* recovered.
        for fc in [6.0, 2.0, 20.0] {
            let fit = fit_with(FitParams {
                fc_min: Some(fc),
                fc_max: Some(fc),
                ..FitParams::default()
            });
            assert_eq!(fit.status, 0, "{fc}");
            assert_eq!(fit.fc.value, fc);
            assert_eq!((fit.fc.lower, fit.fc.upper), (0.0, 0.0));
            assert_eq!(fit.radius.lower, 0.0);
        }
        // Both fixed: Mw alone is fitted.
        let fit = fit_with(FitParams {
            t_star_min: 0.02,
            t_star_max: 0.02,
            fc_min: Some(6.0),
            fc_max: Some(6.0),
            ..FitParams::default()
        });
        assert_relative_eq!(fit.mw.value, 3.0, epsilon = 1e-9);
        // Reversed bounds are still refused.
        for p in [
            FitParams {
                t_star_min: 0.03,
                t_star_max: 0.02,
                ..FitParams::default()
            },
            FitParams {
                fc_min: Some(3.0),
                fc_max: Some(2.0),
                ..FitParams::default()
            },
        ] {
            assert!(fit_spectra(&inputs(&c), &p).is_err());
        }
    }

    #[test]
    fn fixed_parameters_leave_the_degrees_of_freedom() {
        // With t* fixed the covariance is that of the 2-parameter problem,
        // s² = Σ w r² / (n - 2), and t*'s error is 0.
        let f = grid();
        let y: Vec<f64> = f
            .iter()
            .enumerate()
            .map(|(k, &f)| {
                brune_magnitude(f, 2.5, 4.0, 0.02) + if k % 2 == 0 { 0.01 } else { -0.01 }
            })
            .collect();
        let w = vec![1.0; f.len()];
        let bounds = [(2.0, 3.0), (0.4, 40.0), (0.02, 0.02)];
        let o = fit_shape(&f, &y, &w, bounds, Shape::BRUNE);
        assert_eq!(o.params[2], 0.02);
        assert_eq!(o.errors[2], 0.0);
        let (a, _) = normal(&f, &y, &w, o.params, false, Shape::BRUNE);
        let free = [true, true, false];
        let inv = invert(&a, &free).unwrap();
        let s = cost(&f, &y, &w, o.params, Shape::BRUNE);
        let n = f.len() as f64;
        for i in 0..2 {
            assert_relative_eq!(
                o.errors[i],
                (inv[i][i] * s / (n - 2.0)).sqrt(),
                max_relative = 1e-12
            );
        }
        // Too few points: the free parameters' errors are infinite.
        let o = fit_shape(&f[..2], &y[..2], &w[..2], bounds, Shape::BRUNE);
        assert_eq!(o.errors, [f64::INFINITY, f64::INFINITY, 0.0]);
    }

    #[test]
    fn intervals_that_reach_zero_have_no_upper_bound() {
        // Spectra with a ripple of `size` magnitude units.
        let fit = |fc: f64, ts: f64, size: f64| {
            let mut c = case(3.0, fc, ts, 1e4, 1);
            for (k, s) in c.signal.iter_mut().enumerate() {
                *s *= 10f64.powf(1.5 * size * (k as f64).sin());
            }
            let p = FitParams {
                weighting: Weighting::Uniform,
                t_star_min: 0.0,
                fc_min: Some(0.01),
                ..FitParams::default()
            };
            let one = fit_spectra(&inputs(&c), &p).unwrap()[0];
            assert_eq!(one.status, 0);
            one
        };
        // Q, where the interval of t* does.
        for ts in [5e-4, 0.0] {
            let one = fit(6.0, ts, 0.1);
            assert!(one.t_star.value < one.t_star.lower);
            assert_eq!(one.quality_factor.upper, f64::INFINITY);
            assert_eq!(one.quality_factor.value.is_infinite(), ts == 0.0);
        }
        let one = fit(6.0, 2e-3, 0.02);
        let (q, t, tt) = (one.quality_factor, one.t_star, 1e4 / 3500.0);
        assert_eq!(q.upper, tt / (t.value - t.lower) - q.value);
        assert_eq!(q.lower, q.value - tt / (t.value + t.upper));
        // The radius, where the interval of a corner below the band (0.5 Hz
        // on) does; in the band, the lowest frequency bounds it.
        let one = fit(0.1, 2e-3, 0.3);
        assert!(one.fc.value < one.fc.lower && one.fc.value < 0.5);
        assert_eq!(one.radius.upper, f64::INFINITY);
        assert_eq!(one.stress_drop.lower, one.stress_drop.value);
        let one = fit(1.1, 2e-3, 1.2);
        assert!(one.fc.value < one.fc.lower && one.fc.value > 0.5);
        let widest = one.radius.value + one.radius.upper;
        assert_relative_eq!(widest, 0.3724 * 3500.0 / 0.5, max_relative = 1e-12);
    }

    #[test]
    fn overflowing_coefficients_fail_the_fit() {
        // Found by fuzzing: an infinite moment coefficient gave NaN bounds.
        let mut c = case(3.0, 4.0, 0.02, 1e4, 1);
        c.v.fill(f64::MAX);
        let fits = fit_spectra(&inputs(&c), &FitParams::default()).unwrap();
        assert_eq!(fits[0].status, 1);
    }

    #[test]
    fn spectra_fits_recover_the_source_and_its_energy() {
        let c = case(2.8, 3.0, 0.015, 20_000.0, 2);
        let p = FitParams {
            weighting: Weighting::Uniform,
            ..FitParams::default()
        };
        let fits = fit_spectra(&inputs(&c), &p).unwrap();
        let fit = fits[0];
        assert_eq!(fit.status, 0);
        assert_relative_eq!(fit.mw.value, 2.8, epsilon = 1e-7);
        assert_relative_eq!(fit.fc.value, 3.0, max_relative = 1e-6);
        assert_relative_eq!(fit.t_star.value, 0.015, epsilon = 1e-8);
        assert_relative_eq!(fit.m0.value, seismic_moment(2.8), max_relative = 1e-6);
        assert_relative_eq!(
            fit.quality_factor.value,
            20_000.0 / 3500.0 / 0.015,
            max_relative = 1e-6
        );
        let radius = 0.3724 * 3500.0 / 3.0;
        assert_relative_eq!(fit.radius.value, radius, max_relative = 1e-6);
        assert_relative_eq!(
            fit.stress_drop.value,
            7.0 / 16.0 * fit.m0.value / radius.powi(3),
            max_relative = 1e-5
        );
        // The energy of the band, corrected for its finite width, is the
        // closed form of the whole ω² spectrum: S waves, 8π C² ρ β (1 + 1/15.6) π³ Ω0² fc³
        // (C = 1/2: the average radiation pattern over the ray's, both 0.62,
        // divided by F = 2, so C² = 0.25; Ω0 the distance-corrected
        // plateau), less the 1e-12 noise energy.
        let omega0 =
            seismic_moment(2.8) / moment_coefficient(2700.0, 3500.0, 2700.0, 3500.0, 2.0, 0.62);
        let closed = 8.0
            * PI
            * 0.25
            * 2700.0
            * 3500.0
            * (1.0 + 1.0 / 15.6)
            * crate::model::brune_velocity_integral(omega0, 3.0);
        assert_relative_eq!(fit.energy, closed * (1.0 - 1e-12), max_relative = 2e-3);
        assert_relative_eq!(fit.me, energy_magnitude(closed), epsilon = 1e-3);
        let mu = 2700.0 * 3500.0f64.powi(2);
        assert_relative_eq!(
            fit.apparent_stress.value,
            mu * fit.energy / fit.m0.value,
            max_relative = 1e-12
        );
        assert_eq!(fits[1], fit);
    }

    #[test]
    fn fits_recover_each_shape_and_its_energy() {
        let shapes = [
            Shape::BRUNE,
            Shape::BOATWRIGHT,
            Shape { n: 3.0, gamma: 1.0 },
            Shape { n: 2.5, gamma: 2.0 },
            Shape { n: 1.8, gamma: 1.5 },
        ];
        let fit_with = |c: &Case, s: Shape| {
            let p = FitParams {
                weighting: Weighting::Uniform,
                n: s.n,
                gamma: s.gamma,
                ..FitParams::default()
            };
            fit_spectra(&inputs(c), &p).unwrap()[0]
        };
        for truth in shapes {
            let c = shaped_case(2.8, 3.0, 0.015, 20_000.0, 1, truth);
            let fit = fit_with(&c, truth);
            assert_eq!((fit.status, fit.energy_status), (0, 0), "{truth:?}");
            assert_relative_eq!(fit.mw.value, 2.8, epsilon = 1e-7);
            assert_relative_eq!(fit.fc.value, 3.0, max_relative = 1e-6);
            assert_relative_eq!(fit.t_star.value, 0.015, epsilon = 1e-8);
            // The band's energy, corrected with the shape's fraction, is the
            // whole spectrum's: ∫ (2π f Ω(f))² df = 4π² Ω0² fc³ B(a, b) / (γn).
            let gn = truth.gamma * truth.n;
            let (a, b) = (3.0 / gn, (2.0 * truth.n - 3.0) / gn);
            let beta = (libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b)).exp();
            let omega0 =
                seismic_moment(2.8) / moment_coefficient(2700.0, 3500.0, 2700.0, 3500.0, 2.0, 0.62);
            let integral = 4.0 * PI * PI * omega0 * omega0 * 27.0 * beta / gn;
            let closed = 8.0 * PI * 0.25 * 2700.0 * 3500.0 * (1.0 + 1.0 / 15.6) * integral;
            // The band 0.5 Hz to fmax holds R(fmax) - R(0.5 Hz) of it;
            // the correction divides by R(fmax), so the energy below the
            // band stays missing. Less the 1e-12 noise energy; the
            // trapezoids on the 0.04-decade grid are 0.1-0.15% high.
            let fmax = *c.f.last().unwrap();
            let kept = 1.0 - truth.energy_fraction(0.5, 3.0) / truth.energy_fraction(fmax, 3.0);
            assert_relative_eq!(
                fit.energy,
                closed * kept * (1.0 - 1e-12),
                max_relative = 2e-3
            );
            // The shape of the truth has the smallest misfit: fixed shapes
            // compared by misfit recover n and γ.
            let best = shapes
                .iter()
                .min_by(|x, y| {
                    fit_with(&c, **x)
                        .misfit
                        .total_cmp(&fit_with(&c, **y).misfit)
                })
                .unwrap();
            assert_eq!(*best, truth);
        }
        // Brune's closed form agrees with the general one.
        let omega0 = 1e-3;
        assert_relative_eq!(
            crate::model::brune_velocity_integral(omega0, 3.0),
            4.0 * PI * PI * omega0 * omega0 * 27.0 * (PI / 4.0),
            max_relative = 1e-12
        );
    }

    #[test]
    fn default_params_are_the_brune_shape() {
        // The fit reaches the model only through `Shape`, whose Brune case
        // is the Brune functions bit for bit (`model::tests`), so the
        // default fit is unchanged.
        let p = FitParams {
            n: 2.0,
            gamma: 1.0,
            ..FitParams::default()
        };
        assert_eq!(p, FitParams::default());
        assert!(p.shape().is_brune());
    }

    #[test]
    fn gradual_corners_reach_their_plateau() {
        // Below fc a gradual corner is further below its plateau than the
        // Mw bounds of SourceSpec's start allow; the shape widens them.
        for gamma in [0.5, 0.3, 0.25] {
            let s = Shape { n: 2.0, gamma };
            let c = shaped_case(2.0, 3.0, 0.015, 20_000.0, 1, s);
            let p = FitParams {
                weighting: Weighting::Uniform,
                n: s.n,
                gamma,
                ..FitParams::default()
            };
            let fit = fit_spectra(&inputs(&c), &p).unwrap()[0];
            assert_eq!(fit.status, 0, "{gamma}");
            assert_relative_eq!(fit.mw.value, 2.0, epsilon = 1e-6);
            assert_relative_eq!(fit.fc.value, 3.0, max_relative = 1e-5);
        }
    }

    #[test]
    fn divergent_shapes_have_no_energy() {
        // n <= 1.5: the energy of the whole spectrum is infinite, so the
        // band's energy cannot be corrected; the fit itself stands.
        let s = Shape { n: 1.4, gamma: 1.0 };
        let c = shaped_case(2.8, 3.0, 0.015, 20_000.0, 1, s);
        let p = FitParams {
            weighting: Weighting::Uniform,
            n: s.n,
            gamma: s.gamma,
            ..FitParams::default()
        };
        let fit = fit_spectra(&inputs(&c), &p).unwrap()[0];
        assert_eq!((fit.status, fit.energy_status), (0, 5));
        assert!(fit.energy.is_nan() && fit.me.is_nan());
        assert_relative_eq!(fit.fc.value, 3.0, max_relative = 1e-6);
    }

    #[test]
    fn statuses() {
        let mut c = case(2.0, 3.0, 0.02, 10_000.0, 6);
        c.r[0] = f64::NAN; // invalid geometry
        for k in 3..c.f.len() {
            c.signal[[1, k]] = f64::NAN; // too few frequencies
        }
        c.weight.row_mut(2).fill(0.3); // no weight above 0.5
        let p = FitParams {
            max_misfit: Some(1e-30),
            ..FitParams::default()
        };
        // A weight with one maximum at 5 Hz.
        for i in 3..6 {
            for (k, &f) in c.f.clone().iter().enumerate() {
                c.weight[[i, k]] = 1.0 / (1.0 + (f.ln() - 5f64.ln()).powi(2));
            }
        }
        let fits = fit_spectra(&inputs(&c), &p).unwrap();
        assert_eq!(fits[0].status, 6);
        assert_eq!(fits[1].status, 1);
        assert_eq!(fits[2].status, 2);
        assert_eq!(fits[3].status, 5);
        // fc bounds: the truth (3 Hz) below a given lower bound of 2.9 Hz...
        let p = FitParams {
            fc_min: Some(2.9),
            ..FitParams::default()
        };
        assert_eq!(fit_spectra(&inputs(&c), &p).unwrap()[3].status, 3);
        // ... and above an upper bound (the weight's maximum, fc0, at 1.5 Hz
        // below it, so that the bound holds).
        for (k, &f) in c.f.clone().iter().enumerate() {
            c.weight[[4, k]] = 1.0 / (1.0 + (f.ln() - 1.5f64.ln()).powi(2));
        }
        let p = FitParams {
            fc_max: Some(2.0),
            fc_min: Some(0.1),
            ..FitParams::default()
        };
        assert_eq!(fit_spectra(&inputs(&c), &p).unwrap()[4].status, 4);
        // Boatwright spreading, P waves and an energy band.
        let p = FitParams {
            geometric_spreading: SpreadingModel::Boatwright,
            phase: Phase::P,
            radius_constant: Some(0.32),
            energy_freq_min: Some(1.0),
            energy_freq_max: Some(10.0),
            ..FitParams::default()
        };
        let fits = fit_spectra(&inputs(&c), &p).unwrap();
        let fit = fits[3];
        assert_eq!((fit.status, fit.energy_status), (0, 0));
        assert!(fit.energy > 0.0);
        // A fit that failed has no energy either.
        assert_eq!((fits[1].status, fits[1].energy_status), (1, 1));
        // An energy band without two frequencies: status 2.
        let last = *c.f.last().unwrap();
        let band = FitParams {
            energy_freq_min: Some(last),
            energy_freq_max: None,
            ..p
        };
        let fit = fit_spectra(&inputs(&c), &band).unwrap()[3];
        assert!(fit.energy.is_nan());
        assert_eq!((fit.status, fit.energy_status), (0, 2));
        // Energy below the noise is NaN, status 3; the fit is unaffected.
        // Equal noise (zero energy) is refused too (SourceSpec: below zero).
        for scale in [2.0, 1.0] {
            c.noise = &c.signal * scale;
            let fit = fit_spectra(&inputs(&c), &p).unwrap()[3];
            assert!(fit.energy.is_nan() && fit.me.is_nan() && fit.apparent_stress.value.is_nan());
            assert_eq!((fit.status, fit.energy_status), (0, 3));
        }
        // Integrals that overflow: status 4, not a false energy.
        c.signal.row_mut(3).mapv_inplace(|v| v * 1e200);
        c.noise.row_mut(3).fill(0.0);
        let fit = fit_spectra(&inputs(&c), &p).unwrap()[3];
        assert!(fit.energy.is_nan() && fit.mw.value.is_finite());
        assert_eq!(fit.energy_status, 4);
    }

    /// A free t* at a bound is marked and leaves the status alone; a fixed
    /// one is at none, nor is that of a fit without values.
    #[test]
    fn t_star_at_a_bound_is_marked() {
        let mut c = case(2.0, 3.0, 0.02, 10_000.0, 2);
        c.r[1] = f64::NAN;
        let fit = |t_star_min, t_star_max, max_misfit| {
            let p = FitParams {
                t_star_min,
                t_star_max,
                max_misfit,
                ..FitParams::default()
            };
            let fits = fit_spectra(&inputs(&c), &p).unwrap();
            assert_eq!((fits[1].status, fits[1].t_star_at_bound), (6, false));
            (fits[0].status, fits[0].t_star_at_bound)
        };
        assert_eq!(fit(0.001, 0.25, None), (0, false));
        assert_eq!(fit(0.03, 0.25, None), (0, true));
        assert_eq!(fit(0.001, 0.01, None), (0, true));
        assert_eq!(fit(0.001, 0.01, Some(1e-30)), (5, true));
        assert_eq!(fit(0.02, 0.02, None), (0, false));
        assert_eq!(fit(0.01, 0.01, None), (0, false));
    }

    /// A limit of the energy band that is a frequency of the grid keeps it
    /// however the two were rounded: 5 Hz is 4.999999999999999 Hz on the
    /// grid of the default `SpectraParams`.
    #[test]
    fn energy_band_keeps_the_grid_frequencies_at_its_limits() {
        let c = case(3.0, 6.0, 0.02, 1e4, 1);
        let energy = |lo: f64, hi: f64| {
            let p = FitParams {
                energy_freq_min: Some(lo),
                energy_freq_max: Some(hi),
                ..FitParams::default()
            };
            fit_spectra(&inputs(&c), &p).unwrap()[0].energy
        };
        let (lo, hi) = (c.f[25], c.f[40]);
        let want = energy(lo, hi);
        assert_eq!(energy(lo.next_up(), hi.next_down()), want);
        // half a grid step inside the band they are out
        assert_ne!(energy(lo * 1.05, hi), want);
        assert_ne!(energy(lo, hi * 0.95), want);
    }

    #[test]
    fn invalid_inputs() {
        let c = case(2.0, 3.0, 0.02, 10_000.0, 2);
        let mut x = inputs(&c);
        let short = Array1::from(vec![1.0]);
        x.distance = short.view();
        assert!(fit_spectra(&x, &FitParams::default()).is_err());
        let mut x = inputs(&c);
        let w = Array2::from_elem((1, c.f.len()), 1.0);
        x.weight = w.view();
        assert!(fit_spectra(&x, &FitParams::default()).is_err());
        let mut x = inputs(&c);
        let mut f = c.f.clone();
        f[3] = f[2];
        x.frequency = f.view();
        assert!(fit_spectra(&x, &FitParams::default()).is_err());
        for p in [
            FitParams {
                t_star_max: 0.0,
                ..FitParams::default()
            },
            FitParams {
                t_star_min: 0.3,
                ..FitParams::default()
            },
            FitParams {
                fc_min: Some(5.0),
                fc_max: Some(1.0),
                ..FitParams::default()
            },
            FitParams {
                fc_min: Some(-1.0),
                ..FitParams::default()
            },
            FitParams {
                radius_constant: Some(0.0),
                ..FitParams::default()
            },
            FitParams {
                max_misfit: Some(0.0),
                ..FitParams::default()
            },
            FitParams {
                energy_freq_min: Some(5.0),
                energy_freq_max: Some(1.0),
                ..FitParams::default()
            },
            FitParams {
                energy_freq_min: Some(-1.0),
                ..FitParams::default()
            },
            FitParams {
                free_surface: 0.0,
                ..FitParams::default()
            },
            FitParams {
                n: 0.0,
                ..FitParams::default()
            },
            FitParams {
                gamma: -1.0,
                ..FitParams::default()
            },
            FitParams {
                gamma: f64::NAN,
                ..FitParams::default()
            },
            FitParams {
                n: f64::INFINITY,
                ..FitParams::default()
            },
        ] {
            assert!(p.validate().is_err(), "{p:?}");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn fits_recover_synthetic_sources(mw in 2.0f64..5.0, fc in 1.0f64..12.0, ts in 0.005f64..0.08,
                                          r in 2e3f64..1e5) {
            let c = case(mw, fc, ts, r, 1);
            let p = FitParams { weighting: Weighting::Uniform, ..FitParams::default() };
            let fit = fit_spectra(&inputs(&c), &p).unwrap()[0];
            prop_assert_eq!(fit.status, 0);
            prop_assert!((fit.mw.value - mw).abs() < 1e-5, "{fit:?}");
            prop_assert!((fit.fc.value / fc - 1.0).abs() < 1e-4);
            prop_assert!((fit.t_star.value - ts).abs() < 1e-5);
            prop_assert!((moment_magnitude(fit.m0.value) - mw).abs() < 1e-5);
        }
    }
}
