//! The exact response of a homogeneous, isotropic, unbounded elastic
//! medium to a point force (Aki and Richards, 2002, eq. 4.23) and to a
//! point moment tensor (the spatial derivative of eq. 4.23 with respect
//! to the source position, of which eqs. 4.29–4.33 are the double-couple
//! case), with the near-, intermediate- and far-field terms, for a step
//! source time function.
//!
//! With γ the unit vector from the source to the receiver, r the
//! distance, tp = r/α, ts = r/β and H the Heaviside step, the
//! displacement of a step moment tensor M is
//!
//! ```text
//! 4πρ u_n = (15 γn γp γq - 3 γn δpq - 3 γp δnq - 3 γq δnp) M_pq I(t) / r^4
//!         + (6 γn γp γq - γn δpq - γp δnq - γq δnp) M_pq H(t - tp) / (α² r²)
//!         - (6 γn γp γq - γn δpq - γp δnq - 2 γq δnp) M_pq H(t - ts) / (β² r²)
//!         + γn γp γq M_pq δ(t - tp) / (α³ r)
//!         - (γn γp - δnp) γq M_pq δ(t - ts) / (β³ r)
//! ```
//!
//! and that of a step force f
//!
//! ```text
//! 4πρ u_n = (3 γn γp - δnp) f_p I(t) / r³ + γn γp f_p H(t - tp) / (α² r)
//!         - (γn γp - δnp) f_p H(t - ts) / (β² r),
//! ```
//!
//! where I(t) = ∫ τ H(t - τ) dτ over [tp, ts] is 0 before tp,
//! (t² - tp²)/2 between tp and ts and (ts² - tp²)/2 after. The far-field
//! terms of a step moment are impulses, so each sample is a mean of the
//! response over [t - dt, t + dt], weighted by the triangle (hat) of unit
//! area that is 0 at both ends: exact, with an impulse between two
//! samples divided between them in proportion, which keeps its area and
//! its time. (A plain mean over [t - dt/2, t + dt/2] puts it on the
//! nearest sample, up to dt/2 from its time.) After ts + dt every sample
//! is the static displacement.

use ndarray::{Array3, Array4, Array5};
use rayon::prelude::*;
use seis_check::{all_finite, nonnegative, positive};

use crate::basis::{N_SLOTS, Tensor};
use crate::error::{Result, invalid};
use crate::synth::MAX_SAMPLES;

/// A homogeneous medium: P and S velocities (m/s) and density (kg/m³).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// P velocity α (m/s).
    pub vp: f64,
    /// S velocity β (m/s).
    pub vs: f64,
    /// Density ρ (kg/m³).
    pub density: f64,
}

impl Medium {
    /// Checks that the medium is elastic and stable: positive, finite
    /// values and a positive bulk modulus (vp² > 4/3 vs²).
    pub fn validate(&self) -> Result<()> {
        positive("velocity_p", self.vp)?;
        positive("velocity_s", self.vs)?;
        positive("density", self.density)?;
        if 3.0 * self.vp * self.vp <= 4.0 * self.vs * self.vs {
            return Err(invalid(
                "velocity_p: must exceed velocity_s * sqrt(4/3) (a positive bulk modulus)",
            ));
        }
        Ok(())
    }
}

/// The coefficients of the five time functions of the response, per
/// component (x north, y east, z down).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Terms {
    /// Of I(t), the near field.
    pub near: [f64; 3],
    /// Of H(t - tp).
    pub ip: [f64; 3],
    /// Of H(t - ts).
    pub is: [f64; 3],
    /// Of δ(t - tp).
    pub fp: [f64; 3],
    /// Of δ(t - ts).
    pub fs: [f64; 3],
}

/// The geometry of a source-receiver pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Unit vector from the source to the receiver (north, east, down).
    pub gamma: [f64; 3],
    /// Distance (m).
    pub r: f64,
    /// P time (s).
    pub tp: f64,
    /// S time (s).
    pub ts: f64,
}

impl Ray {
    /// The ray to a receiver at `offset` (m, north, east, down) from the
    /// source.
    pub fn new(medium: &Medium, offset: [f64; 3]) -> Result<Self> {
        all_finite("offset", &offset)?;
        let r = offset.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(r > 0.0 && r.is_finite()) {
            return Err(invalid(
                "the receiver is at the source (distance 0), where the response is singular",
            ));
        }
        Ok(Self {
            gamma: offset.map(|x| x / r),
            r,
            tp: r / medium.vp,
            ts: r / medium.vs,
        })
    }
}

/// The response terms of a step moment tensor (N·m, x north, y east,
/// z down).
pub fn moment_terms(medium: &Medium, m: &Tensor, ray: &Ray) -> Terms {
    let [xx, yy, zz, xy, xz, yz] = *m;
    let full = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]];
    let g = ray.gamma;
    let mg: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| full[i][j] * g[j]).sum());
    let gmg: f64 = (0..3).map(|i| g[i] * mg[i]).sum();
    let tr = xx + yy + zz;
    let k = 1.0 / (4.0 * std::f64::consts::PI * medium.density);
    let (a, b, r) = (medium.vp, medium.vs, ray.r);
    let mut t = Terms::default();
    for n in 0..3 {
        t.near[n] = k * (15.0 * gmg * g[n] - 3.0 * tr * g[n] - 6.0 * mg[n]) / r.powi(4);
        t.ip[n] = k * (6.0 * gmg * g[n] - tr * g[n] - 2.0 * mg[n]) / (a * a * r * r);
        t.is[n] = -k * (6.0 * gmg * g[n] - tr * g[n] - 3.0 * mg[n]) / (b * b * r * r);
        t.fp[n] = k * gmg * g[n] / (a.powi(3) * r);
        t.fs[n] = -k * (gmg * g[n] - mg[n]) / (b.powi(3) * r);
    }
    t
}

/// The response terms of a step force (N, x north, y east, z down).
pub fn force_terms(medium: &Medium, f: &[f64; 3], ray: &Ray) -> Terms {
    let g = ray.gamma;
    let gf: f64 = (0..3).map(|i| g[i] * f[i]).sum();
    let k = 1.0 / (4.0 * std::f64::consts::PI * medium.density);
    let (a, b, r) = (medium.vp, medium.vs, ray.r);
    let mut t = Terms::default();
    for n in 0..3 {
        t.near[n] = k * (3.0 * g[n] * gf - f[n]) / r.powi(3);
        t.ip[n] = k * g[n] * gf / (a * a * r);
        t.is[n] = -k * (g[n] * gf - f[n]) / (b * b * r);
    }
    t
}

/// The hat-weighted mean of the impulse δ(s) around `x` = s / dt, times
/// dt.
fn hat_impulse(x: f64) -> f64 {
    (1.0 - x.abs()).max(0.0)
}

/// The hat-weighted mean of the step H(s) around `x` = s / dt.
fn hat_step(x: f64) -> f64 {
    let outside = hat_impulse(x).powi(2) / 2.0;
    if x > 0.0 { 1.0 - outside } else { outside }
}

/// The hat-weighted mean of ((t + s)² - t²)/2 H(s) = (t s + s²/2) H(s)
/// around `s`, with `t` the time of the arrival.
fn hat_growth(s: f64, t: f64, dt: f64) -> f64 {
    if s >= dt {
        // (The hat's variance is dt²/6.)
        return t * s + s * s / 2.0 + dt * dt / 12.0;
    }
    // The second difference of the second integral.
    let twice = |s: f64| s.max(0.0).powi(3) * (t / 6.0 + s / 24.0);
    (twice(s + dt) - 2.0 * twice(s)) / (dt * dt)
}

/// The hat-weighted means around `t` of the five time functions: the near
/// field, the P and S steps and the P and S impulses.
fn sampled(t: f64, ray: &Ray, dt: f64) -> [f64; 5] {
    let (tp, ts) = (ray.tp, ray.ts);
    let (p, s) = (t - tp, t - ts);
    let near = if s >= dt {
        0.5 * (ts - tp) * (ts + tp)
    } else {
        hat_growth(p, tp, dt) - hat_growth(s, ts, dt)
    };
    [
        near,
        hat_step(p / dt),
        hat_step(s / dt),
        hat_impulse(p / dt) / dt,
        hat_impulse(s / dt) / dt,
    ]
}

/// The static displacement (north, east, down) of `terms`.
pub fn static_displacement(terms: &Terms, ray: &Ray) -> [f64; 3] {
    let near = 0.5 * (ray.ts * ray.ts - ray.tp * ray.tp);
    std::array::from_fn(|n| terms.near[n] * near + terms.ip[n] + terms.is[n])
}

/// The displacement (north, east, down) of `terms` at `n` samples from
/// `t0` (s after the origin time) every `dt`, each a hat-weighted mean
/// (see the module docs).
pub fn displacement(terms: &Terms, ray: &Ray, t0: f64, dt: f64, n: usize) -> [Vec<f64>; 3] {
    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for k in 0..n {
        let f = sampled(t0 + k as f64 * dt, ray, dt);
        for (c, trace) in out.iter_mut().enumerate() {
            trace[k] = terms.near[c] * f[0]
                + terms.ip[c] * f[1]
                + terms.is[c] * f[2]
                + terms.fp[c] * f[3]
                + terms.fs[c] * f[4];
        }
    }
    out
}

/// Samples before the P time in each trace of [`compute`] by default:
/// `t0` is `tp - LEAD * dt`.
pub const LEAD: f64 = 2.0;

/// The smallest number of samples, from `lead` (s) before the P time,
/// that reaches the static displacement (the last sample after
/// `ts + dt`) for a ray; at most [`MAX_SAMPLES`]` + 1`.
pub fn samples_needed(ray: &Ray, dt: f64, lead: f64) -> usize {
    // Snapped: a quotient a rounding error above a whole number is it.
    let n = ((ray.ts - ray.tp + lead) / dt + 1.0 - 1e-9).ceil() + 1.0;
    n.min((MAX_SAMPLES + 1) as f64) as usize
}

/// The grid of a whole-space store.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid<'a> {
    /// Source depths (m, positive down).
    pub source_depths: &'a [f64],
    /// Receiver depths (m, positive down).
    pub receiver_depths: &'a [f64],
    /// Horizontal distances (m).
    pub distances: &'a [f64],
    /// The basis slots to compute (see [`crate::basis::COMPONENTS`]).
    pub slots: &'a [usize],
    /// Sampling interval (s).
    pub dt: f64,
    /// Samples per trace; the fewest that reach every static if `None`.
    pub n: Option<usize>,
    /// Time from each trace's first sample to its P time (s); `LEAD * dt`
    /// if `None`. Interpolation aligns traces on their first samples, so
    /// blocks at different rates should share one lead.
    pub lead: Option<f64>,
}

/// The basis traces of a whole-space store.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// Displacement (m per N·m, m per N): (source depth, receiver depth,
    /// distance, component, time).
    pub data: Array5<f64>,
    /// Time of the first sample after the origin time (s): (source depth,
    /// receiver depth, distance).
    pub t0: Array3<f64>,
    /// The static displacement: (source depth, receiver depth, distance,
    /// component).
    pub statics: Array4<f64>,
}

/// The defining source of a slot: a moment tensor or a force (north,
/// east, down), and the component read (0 Z up, 1 R, 2 T).
enum Defining {
    Moment(Tensor, usize),
    Force([f64; 3], usize),
}

fn defining_source(slot: usize) -> Defining {
    use Defining::{Force, Moment};
    match slot {
        0 | 1 => Moment([1.0, -1.0, 0.0, 0.0, 0.0, 0.0], slot),
        2 => Moment([0.0, 0.0, 0.0, -1.0, 0.0, 0.0], 2),
        3 | 4 => Moment([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], slot - 3),
        5 => Moment([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], 2),
        6 | 7 => Moment([-1.0, -1.0, 2.0, 0.0, 0.0, 0.0], slot - 6),
        8 | 9 => Moment([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], slot - 8),
        10 | 11 => Force([0.0, 0.0, -1.0], slot - 10),
        12 | 13 => Force([1.0, 0.0, 0.0], slot - 12),
        _ => Force([0.0, 1.0, 0.0], 2),
    }
}

/// The value of component `c` (0 Z up, 1 R, 2 T) of a north, east, down
/// vector at azimuth 0.
fn zrt(c: usize, ned: &[f64; 3]) -> f64 {
    match c {
        0 => -ned[2],
        1 => ned[0],
        _ => ned[1],
    }
}

fn check_axis(values: &[f64], name: &str) -> Result<()> {
    if values.is_empty() {
        return Err(invalid(format!("{name}: must not be empty")));
    }
    all_finite(name, values)?;
    if values.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(format!("{name}: must increase strictly")));
    }
    Ok(())
}

/// The basis traces of a whole-space store (see the module docs).
pub fn compute(medium: &Medium, grid: &Grid<'_>) -> Result<Output> {
    medium.validate()?;
    check_axis(grid.source_depths, "source_depths")?;
    check_axis(grid.receiver_depths, "receiver_depths")?;
    check_axis(grid.distances, "distances")?;
    if grid.distances[0] < 0.0 {
        return Err(invalid("distances: must not be negative"));
    }
    if grid.slots.is_empty() || grid.slots.iter().any(|&s| s >= N_SLOTS) {
        return Err(invalid("components: must name basis components"));
    }
    let mut seen = [false; N_SLOTS];
    for &s in grid.slots {
        if std::mem::replace(&mut seen[s], true) {
            return Err(invalid("components: must not repeat"));
        }
    }
    positive("dt", grid.dt)?;
    let lead = nonnegative("lead", grid.lead.unwrap_or(LEAD * grid.dt))?;
    let (ns, nr, nd) = (
        grid.source_depths.len(),
        grid.receiver_depths.len(),
        grid.distances.len(),
    );
    let nodes = [ns, nr, nd, grid.slots.len()]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b));
    if nodes.is_none_or(|v| v > MAX_SAMPLES) {
        return Err(invalid(format!(
            "the store would hold more than {MAX_SAMPLES} samples"
        )));
    }
    let nodes: Vec<(usize, usize, usize)> = (0..ns)
        .flat_map(|i| (0..nr).flat_map(move |j| (0..nd).map(move |k| (i, j, k))))
        .collect();
    let rays = nodes
        .iter()
        .map(|&(i, j, k)| {
            let dz = grid.receiver_depths[j] - grid.source_depths[i];
            Ray::new(medium, [grid.distances[k], 0.0, dz])
        })
        .collect::<Result<Vec<_>>>()?;
    let needed = rays
        .iter()
        .map(|r| samples_needed(r, grid.dt, lead))
        .max()
        .unwrap_or(1);
    let n = grid.n.unwrap_or(needed);
    let values = [ns, nr, nd, grid.slots.len(), n]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b));
    if values.is_none_or(|v| v > MAX_SAMPLES) {
        return Err(invalid(format!(
            "the store would hold more than {MAX_SAMPLES} samples"
        )));
    }
    if n < needed {
        return Err(invalid(format!(
            "{n} samples do not reach the static displacement: the longest trace \
             needs {needed} ({:.6} s)",
            (needed - 1) as f64 * grid.dt
        )));
    }
    let nc = grid.slots.len();
    let mut data = vec![0.0; nodes.len() * nc * n];
    let mut statics = vec![0.0; nodes.len() * nc];
    let t0: Vec<f64> = rays.iter().map(|ray| ray.tp - lead).collect();
    data.par_chunks_mut(nc * n)
        .zip(statics.par_chunks_mut(nc))
        .zip(rays.par_iter().zip(&t0))
        .for_each(|((traces, statics), (ray, &t0))| {
            let of_slots = traces.chunks_mut(n).zip(statics).zip(grid.slots);
            for ((trace, fixed), &s) in of_slots {
                let (terms, c) = match defining_source(s) {
                    Defining::Moment(m, c) => (moment_terms(medium, &m, ray), c),
                    Defining::Force(f, c) => (force_terms(medium, &f, ray), c),
                };
                let u = displacement(&terms, ray, t0, grid.dt, n);
                for (k, v) in trace.iter_mut().enumerate() {
                    *v = zrt(c, &[u[0][k], u[1][k], u[2][k]]);
                }
                *fixed = zrt(c, &static_displacement(&terms, ray));
            }
        });
    let shaped = "as many values as the shape has";
    let data = Array5::from_shape_vec((ns, nr, nd, nc, n), data).expect(shaped);
    let t0 = Array3::from_shape_vec((ns, nr, nd), t0).expect(shaped);
    let statics = Array4::from_shape_vec((ns, nr, nd, nc), statics).expect(shaped);
    // Extreme media or nodes very close to the source overflow; stores
    // hold float32.
    let fits = |v: &f64| v.abs() <= f64::from(f32::MAX);
    if !(t0.iter().all(|t| t.is_finite()) && data.iter().all(fits) && statics.iter().all(fits)) {
        return Err(invalid(
            "the response overflows for this medium and grid (a node too close to the source?)",
        ));
    }
    Ok(Output { data, t0, statics })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::prop;
    use seis_testsupport::on_threads;

    const MEDIUM: Medium = Medium {
        vp: 6000.0,
        vs: 3464.0,
        density: 2700.0,
    };

    fn ray(offset: [f64; 3]) -> Ray {
        Ray::new(&MEDIUM, offset).unwrap()
    }

    #[test]
    fn medium_checks() {
        assert!(MEDIUM.validate().is_ok());
        let bad = |vp, vs, density| Medium { vp, vs, density }.validate().is_err();
        assert!(bad(f64::NAN, 1.0, 1.0));
        assert!(bad(6000.0, 0.0, 2700.0));
        assert!(bad(6000.0, 3000.0, 0.0));
        assert!(bad(3000.0, 3000.0, 2700.0));
        assert!(bad(-6000.0, 3000.0, 2700.0));
        assert!(Ray::new(&MEDIUM, [0.0; 3]).is_err());
        assert!(Ray::new(&MEDIUM, [f64::INFINITY, 0.0, 0.0]).is_err());
    }

    /// Kelvin's solution: the static displacement of a point force.
    #[test]
    fn force_static_is_kelvin() {
        let mu = MEDIUM.density * MEDIUM.vs * MEDIUM.vs;
        let lambda = MEDIUM.density * MEDIUM.vp * MEDIUM.vp - 2.0 * mu;
        let nu = lambda / (2.0 * (lambda + mu));
        let ray = ray([300.0, -400.0, 1200.0]);
        let f = [0.3, -1.1, 0.7];
        let u = static_displacement(&force_terms(&MEDIUM, &f, &ray), &ray);
        let gf: f64 = (0..3).map(|i| ray.gamma[i] * f[i]).sum();
        let k = 1.0 / (16.0 * std::f64::consts::PI * mu * (1.0 - nu) * ray.r);
        for n in 0..3 {
            let want = k * ((3.0 - 4.0 * nu) * f[n] + ray.gamma[n] * gf);
            assert_relative_eq!(u[n], want, max_relative = 1e-12);
        }
    }

    /// The moment tensor's static displacement is the derivative of the
    /// force's with respect to the source position.
    #[test]
    fn moment_static_is_force_derivative() {
        let m: Tensor = [1.3, -0.4, 0.2, 0.7, -0.9, 0.5];
        let full = [[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]];
        let x = [800.0, 300.0, -500.0];
        let got = {
            let ray = ray(x);
            static_displacement(&moment_terms(&MEDIUM, &m, &ray), &ray)
        };
        let h = 1e-3;
        let mut want = [0.0; 3];
        for p in 0..3 {
            let mut f = [0.0; 3];
            f[p] = 1.0;
            for q in 0..3 {
                // ∂/∂ξ_q: moving the source by +h moves the receiver by -h.
                let (mut a, mut b) = (x, x);
                a[q] -= h;
                b[q] += h;
                let (ra, rb) = (ray(a), ray(b));
                let ua = static_displacement(&force_terms(&MEDIUM, &f, &ra), &ra);
                let ub = static_displacement(&force_terms(&MEDIUM, &f, &rb), &rb);
                for n in 0..3 {
                    want[n] += full[p][q] * (ua[n] - ub[n]) / (2.0 * h);
                }
            }
        }
        for n in 0..3 {
            assert_relative_eq!(got[n], want[n], max_relative = 1e-6);
        }
    }

    /// Aki and Richards eq. 4.29: the radial terms of a double couple
    /// (M13 = M31 = 1, x3 = z) are 9, 4, -3 and 1 times sin 2θ cos φ.
    #[test]
    fn double_couple_radiation() {
        let m: Tensor = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (theta, phi) = (0.6_f64, 0.3_f64);
        let g = [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ];
        let r = 1000.0;
        let ray = ray(g.map(|v| v * r));
        let t = moment_terms(&MEDIUM, &m, &ray);
        let radial = |v: [f64; 3]| (0..3).map(|i| v[i] * g[i]).sum::<f64>();
        let k = 1.0 / (4.0 * std::f64::consts::PI * MEDIUM.density);
        let p = (2.0 * theta).sin() * phi.cos();
        assert_relative_eq!(
            radial(t.near),
            k * 9.0 * p / r.powi(4),
            max_relative = 1e-12
        );
        let (a, b) = (MEDIUM.vp, MEDIUM.vs);
        assert_relative_eq!(
            radial(t.ip),
            k * 4.0 * p / (a * a * r * r),
            max_relative = 1e-12
        );
        assert_relative_eq!(
            radial(t.is),
            k * -3.0 * p / (b * b * r * r),
            max_relative = 1e-12
        );
        assert_relative_eq!(radial(t.fp), k * p / (a.powi(3) * r), max_relative = 1e-12);
        assert_relative_eq!(radial(t.fs), 0.0, epsilon = 1e-30);
    }

    #[test]
    fn samples_average_the_response() {
        let ray = ray([5000.0, 0.0, 2000.0]);
        let terms = force_terms(&MEDIUM, &[0.0, 0.0, 1.0], &ray);
        let dt = 0.01;
        let n = samples_needed(&ray, dt, LEAD * dt);
        let t0 = ray.tp - LEAD * dt;
        let u = displacement(&terms, &ray, t0, dt, n);
        let s = static_displacement(&terms, &ray);
        assert_eq!(u[2][0], 0.0);
        assert_relative_eq!(*u[2].last().unwrap(), s[2], max_relative = 1e-12);
    }

    /// The hat-weighted means against numerical integration of the time
    /// functions, around each arrival and between them, with the S wave
    /// far behind P and within the same sample.
    #[test]
    fn the_hat_means_are_exact() {
        for (tp, ts, dt) in [(1.0, 1.7, 0.01), (0.002, 0.0035, 0.01), (5.0, 8.6, 0.5)] {
            let ray = Ray {
                tp,
                ts,
                ..ray([1.0, 0.0, 0.0])
            };
            let near = |t: f64| {
                let grow = |from: f64| {
                    if t > from {
                        0.5 * (t * t - from * from)
                    } else {
                        0.0
                    }
                };
                grow(tp) - grow(ts)
            };
            for x in [-1.2, -1.0, -0.7, 0.0, 0.3, 1.0, 1.4] {
                for t in [tp + x * dt, ts + x * dt, 0.5 * (tp + ts) + x * dt] {
                    let n = 20_000;
                    let (mut i, mut p, mut s) = (0.0, 0.0, 0.0);
                    for k in 0..n {
                        let y = (k as f64 + 0.5) / n as f64 * 2.0 - 1.0;
                        let w = (1.0 - y.abs()) * 2.0 / n as f64;
                        let at = t + y * dt;
                        i += w * near(at);
                        p += w * f64::from(at > tp);
                        s += w * f64::from(at > ts);
                    }
                    let got = sampled(t, &ray, dt);
                    let scale = 0.5 * (ts * ts - tp * tp);
                    assert!((got[0] - i).abs() < 1e-7 * scale, "{t}: {} {i}", got[0]);
                    assert!((got[1] - p).abs() < 1e-4, "{t}: {} {p}", got[1]);
                    assert!((got[2] - s).abs() < 1e-4, "{t}: {} {s}", got[2]);
                }
            }
        }
    }

    proptest::proptest! {
        /// The impulses keep their area and their time at any offset and
        /// sampling, and fall on two samples at most.
        #[test]
        fn impulses_keep_their_area_and_time(
            r in 1.0f64..20_000.0,
            rate in prop::sample::select(vec![10.0, 20.0, 40.0, 50.0, 100.0, 200.0]),
            lead in 0usize..4,
        ) {
            let medium = Medium { vp: 6000.0, vs: 3000.0, density: 2700.0 };
            let ray = Ray::new(&medium, [r, 0.0, 0.0]).unwrap();
            let dt = 1.0 / rate;
            let terms = Terms { fp: [1.0, 0.0, 0.0], fs: [0.0, 1.0, 0.0], ..Terms::default() };
            let n = samples_needed(&ray, dt, lead as f64 * dt);
            let t0 = ray.tp - lead as f64 * dt;
            let u = displacement(&terms, &ray, t0, dt, n);
            for (u, arrival) in u.iter().zip([ray.tp, ray.ts]) {
                let area = u.iter().sum::<f64>() * dt;
                proptest::prop_assert!((area - 1.0).abs() < 1e-9, "{area}");
                let time = |(k, v): (usize, &f64)| (t0 + k as f64 * dt) * v * dt;
                let time: f64 = u.iter().enumerate().map(time).sum();
                proptest::prop_assert!((time - arrival).abs() < 1e-9 * (1.0 + arrival), "{time}");
                proptest::prop_assert!(u.iter().filter(|v| **v > 1e-6).count() <= 2);
            }
        }
    }

    #[test]
    fn basis_combines_to_any_source() {
        use crate::basis::{force_weights, moment_weights, ne_to_rt};
        let grid = Grid {
            source_depths: &[1000.0],
            receiver_depths: &[0.0],
            distances: &[700.0],
            slots: &(0..N_SLOTS).collect::<Vec<_>>(),
            dt: 0.01,
            n: None,
            lead: None,
        };
        let out = compute(&MEDIUM, &grid).unwrap();
        let az: f64 = 37.0;
        let (n, e) = (700.0 * az.to_radians().cos(), 700.0 * az.to_radians().sin());
        let r = ray([n, e, -1000.0]);
        let m: Tensor = [1.0, -2.0, 0.5, 0.3, -0.7, 1.1];
        let f = [0.4, -0.9, 1.3]; // east, north, up
        let direct = [
            static_displacement(&moment_terms(&MEDIUM, &m, &r), &r),
            static_displacement(&force_terms(&MEDIUM, &[f[1], f[0], -f[2]], &r), &r),
        ];
        let weights = [moment_weights(&m, az), force_weights(&f, az)];
        for (w, u) in weights.iter().zip(&direct) {
            let (radial, transverse) = ne_to_rt(u[0], u[1], az);
            let want = [-u[2], radial, transverse];
            for (c, want) in want.iter().enumerate() {
                let got: f64 = (0..N_SLOTS)
                    .map(|s| w[c][s] * out.statics[[0, 0, 0, s]])
                    .sum();
                assert_relative_eq!(got, *want, epsilon = 1e-9 * want.abs().max(1e-20));
            }
        }
    }

    /// Each node's traces lie in their own place, the same to the bit for any
    /// number of threads and whatever other nodes the store has.
    #[test]
    fn compute_puts_each_node_in_its_place() {
        let grid = Grid {
            source_depths: &[1000.0, 2000.0],
            receiver_depths: &[0.0, 50.0],
            distances: &[0.0, 500.0, 3000.0],
            slots: &[14, 0, 9],
            dt: 0.005,
            n: Some(400),
            lead: None,
        };
        let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let on = |threads| on_threads(threads, || compute(&MEDIUM, &grid).unwrap());
        let (one, many) = (on(1), on(5));
        assert_eq!(
            bits(one.data.as_slice().unwrap()),
            bits(many.data.as_slice().unwrap())
        );
        for (i, j, k) in [(0, 0, 0), (1, 0, 2), (0, 1, 1), (1, 1, 2)] {
            let node = Grid {
                source_depths: &grid.source_depths[i..=i],
                receiver_depths: &grid.receiver_depths[j..=j],
                distances: &grid.distances[k..=k],
                ..grid.clone()
            };
            let alone = compute(&MEDIUM, &node).unwrap();
            for c in 0..3 {
                for l in 0..400 {
                    let (a, b) = (one.data[[i, j, k, c, l]], alone.data[[0, 0, 0, c, l]]);
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                assert_eq!(one.statics[[i, j, k, c]], alone.statics[[0, 0, 0, c]]);
            }
            assert_eq!(one.t0[[i, j, k]], alone.t0[[0, 0, 0]]);
        }
    }

    #[test]
    fn compute_layout_and_errors() {
        let grid = Grid {
            source_depths: &[1000.0, 2000.0],
            receiver_depths: &[0.0],
            distances: &[0.0, 500.0, 3000.0],
            slots: &[0, 2, 9, 14],
            dt: 0.005,
            n: None,
            lead: None,
        };
        let out = compute(&MEDIUM, &grid).unwrap();
        assert_eq!(out.data.shape()[..4], [2, 1, 3, 4]);
        assert_eq!(out.statics.shape(), &[2, 1, 3, 4]);
        // On the axis below the source, the strike-slip terms vanish.
        assert_relative_eq!(out.statics[[0, 0, 0, 0]], 0.0, epsilon = 1e-30);
        let ray = ray([3000.0, 0.0, -2000.0]);
        assert_relative_eq!(out.t0[[1, 0, 2]], ray.tp - LEAD * grid.dt);
        let short = Grid {
            n: Some(3),
            ..grid.clone()
        };
        assert!(compute(&MEDIUM, &short).is_err());
        let bad = |g: Grid<'_>| compute(&MEDIUM, &g).is_err();
        assert!(bad(Grid {
            source_depths: &[0.0],
            distances: &[1e-200],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            n: Some(MAX_SAMPLES),
            ..grid.clone()
        }));
        assert!(bad(Grid {
            dt: 1e-300,
            ..grid.clone()
        }));
        assert!(bad(Grid {
            slots: &[],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            slots: &[15],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            slots: &[1, 1],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            dt: 0.0,
            ..grid.clone()
        }));
        assert!(bad(Grid {
            distances: &[],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            distances: &[-1.0, 0.0],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            distances: &[1.0, 1.0],
            ..grid.clone()
        }));
        assert!(bad(Grid {
            receiver_depths: &[1000.0],
            ..grid.clone()
        }));
        let fluid = Medium { vs: 0.0, ..MEDIUM };
        assert!(compute(&fluid, &grid).is_err());
    }
}
