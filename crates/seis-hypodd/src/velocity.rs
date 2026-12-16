//! Travel times, partial derivatives and takeoff geometry in a 1D layered
//! velocity model (HypoDD IMOD 0 and 1).
//!
//! Layers have constant velocity between the depths of their tops; the
//! first layer extends upward without limit (so receivers above the model
//! datum sit in the first layer) and the last downward. The first arrival
//! is the faster of the direct ray, found by solving for the ray parameter,
//! and the head waves along the top of every deeper layer that is faster
//! than all layers above it (the textbook layered-earth solutions, e.g.
//! Lay & Wallace 1995, ch. 3).

use crate::data::{Col, Phase};
use crate::error::{Error, Result};
use seis_core::units::in_m;

/// Slowest velocity accepted (km/s): slower ones are no rock velocities,
/// and extreme ones overflow the travel times.
pub const MIN_VELOCITY: f64 = 1e-3;
/// Fastest velocity accepted (km/s).
pub const MAX_VELOCITY: f64 = 1e3;
/// Largest distance of a layer top from the datum (km).
pub const MAX_DEPTH: f64 = 1e4;

/// Largest tangent of the ray angle in the fastest layer that the direct
/// ray search tries.
const MAX_TAN: f64 = 1e150;

/// Travel time and its derivatives for one source-receiver path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Travel time (s).
    pub time: f64,
    /// Partial derivative of the travel time with respect to the source
    /// east coordinate (s/km).
    pub dtdx: f64,
    /// Partial derivative with respect to the source north coordinate (s/km).
    pub dtdy: f64,
    /// Partial derivative with respect to the source depth (s/km).
    pub dtdz: f64,
    /// Takeoff angle at the source, degrees from the downward vertical
    /// (0 = down, 90 = horizontal, 180 = up).
    pub takeoff: f64,
    /// Azimuth from source to receiver, degrees east of north in [0, 360).
    pub azimuth: f64,
    /// Whether the first arrival is a head wave.
    pub refracted: bool,
}

impl Ray {
    /// Gradient (dtdx, dtdy, dtdz) of the travel time with respect to the
    /// source position (s/km).
    pub fn slowness(&self) -> [f64; 3] {
        [self.dtdx, self.dtdy, self.dtdz]
    }
}

/// Sources closer than this (km) to a layer top are moved up by
/// [`BOUNDARY_SHIFT`] for ray tracing in the relocation, as the original
/// does (black-box finding, see PORTING.md).
pub const BOUNDARY_TOLERANCE: f64 = 1e-4;
/// Upward shift (km) of a source near a layer top; see
/// [`BOUNDARY_TOLERANCE`].
pub const BOUNDARY_SHIFT: f64 = 1e-3;

/// 1D model of constant-velocity layers.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredModel {
    top: Vec<f64>,
    vp: Vec<f64>,
    vs: Vec<f64>,
}

impl LayeredModel {
    /// Model from layer-top depths (km, increasing), P velocities (km/s)
    /// and one Vp/Vs ratio per layer (IMOD 1).
    pub fn new(top: &[f64], vp: &[f64], vp_vs: &[f64]) -> Result<Self> {
        if vp_vs.len() != top.len() {
            return Err(Error::Model(format!(
                "{} layer tops but {} Vp/Vs ratios",
                top.len(),
                vp_vs.len()
            )));
        }
        if !vp_vs.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Error::Model(
                "Vp/Vs ratios must be finite and positive".into(),
            ));
        }
        let vs = vp.iter().zip(vp_vs).map(|(v, r)| v / r).collect();
        Self::build(top.to_vec(), vp.to_vec(), vs)
    }

    /// Model from layer-top depths (km, increasing) and the P and S
    /// velocities (km/s) of each layer.
    pub fn from_velocities(top: Col<'_, f64>, vp: Col<'_, f64>, vs: Col<'_, f64>) -> Result<Self> {
        Self::build(top.to_vec(), vp.to_vec(), vs.to_vec())
    }

    fn build(top: Vec<f64>, vp: Vec<f64>, vs: Vec<f64>) -> Result<Self> {
        if top.is_empty() {
            return Err(Error::Model("the model needs at least one layer".into()));
        }
        if vp.len() != top.len() || vs.len() != top.len() {
            return Err(Error::Model(format!(
                "{} layer tops but {} P and {} S velocities",
                top.len(),
                vp.len(),
                vs.len()
            )));
        }
        if top.iter().any(|t| !(-MAX_DEPTH..=MAX_DEPTH).contains(t))
            || top.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(Error::Model(format!(
                "layer tops must be strictly increasing and within {} m of the datum \
                 ({MAX_DEPTH} km in a control file)",
                in_m(MAX_DEPTH)
            )));
        }
        let ok = |v: &f64| (MIN_VELOCITY..=MAX_VELOCITY).contains(v);
        if !vp.iter().all(ok) || !vs.iter().all(ok) {
            return Err(Error::Model(format!(
                "velocities must be between {} and {} m/s ({MIN_VELOCITY} and {MAX_VELOCITY} km/s \
                 in a control file)",
                in_m(MIN_VELOCITY),
                in_m(MAX_VELOCITY)
            )));
        }
        Ok(Self { top, vp, vs })
    }

    /// Model with one Vp/Vs ratio for all layers (IMOD 0).
    pub fn with_ratio(top: &[f64], vp: &[f64], vp_vs: f64) -> Result<Self> {
        Self::new(top, vp, &vec![vp_vs; vp.len()])
    }

    /// Depths of the layer tops (km).
    pub fn top(&self) -> &[f64] {
        &self.top
    }

    /// P velocities (km/s).
    pub fn vp(&self) -> &[f64] {
        &self.vp
    }

    /// S velocities (km/s).
    pub fn vs(&self) -> &[f64] {
        &self.vs
    }

    /// Velocities of a phase.
    pub fn velocities(&self, phase: Phase) -> &[f64] {
        match phase {
            Phase::P => &self.vp,
            Phase::S => &self.vs,
        }
    }

    /// The depth from which the relocation traces rays of a source at
    /// depth `z`: `z` moved up by [`BOUNDARY_SHIFT`] when it lies within
    /// [`BOUNDARY_TOLERANCE`] of a layer top, else `z`.
    pub fn source_depth(&self, z: f64) -> f64 {
        if self.top.iter().any(|t| (z - t).abs() < BOUNDARY_TOLERANCE) {
            z - BOUNDARY_SHIFT
        } else {
            z
        }
    }

    /// Index of the layer containing depth `z` (a depth on a boundary
    /// belongs to the layer above it).
    fn layer_of(&self, z: f64) -> usize {
        self.top.partition_point(|&t| t < z).saturating_sub(1)
    }

    /// Bottom depth of layer `k` (infinite for the last layer).
    fn bottom(&self, k: usize) -> f64 {
        self.top.get(k + 1).copied().unwrap_or(f64::INFINITY)
    }

    /// (thickness, velocity) of the layer pieces between depths `a` < `b`.
    fn segments(&self, v: &[f64], a: f64, b: f64, out: &mut Vec<(f64, f64)>) {
        out.clear();
        if b <= a {
            return;
        }
        for k in self.layer_of(a)..=self.layer_of(b) {
            let lo = if k == 0 { a } else { self.top[k].max(a) };
            let hi = self.bottom(k).min(b);
            if hi > lo {
                out.push((hi - lo, v[k]));
            }
        }
    }

    /// First-arrival ray of `phase` from `source` to `receiver`, both given
    /// as (east km, north km, depth km).
    pub fn ray(&self, phase: Phase, source: [f64; 3], receiver: [f64; 3]) -> Ray {
        self.ray_with(phase, source, receiver, &mut RayScratch::default(), true)
    }

    /// [`Self::ray`] with reusable buffers; without `angles` the takeoff
    /// angle and azimuth are NaN (the time and derivatives are the same).
    pub fn ray_with(
        &self,
        phase: Phase,
        source: [f64; 3],
        receiver: [f64; 3],
        scratch: &mut RayScratch,
        angles: bool,
    ) -> Ray {
        let v = self.velocities(phase);
        let ex = receiver[0] - source[0];
        let ny = receiver[1] - source[1];
        let delta = ex.hypot(ny);
        let (zs, zr) = (source[2], receiver[2]);
        let source_below = zs >= zr;
        let (upper, lower) = if source_below { (zr, zs) } else { (zs, zr) };

        let RayScratch { segs, leg } = scratch;
        self.segments(v, upper, lower, segs);
        // Direct ray. The ray leaves the source in a layer of velocity
        // `vsrc` at an angle with cosine `cos_src`, upward if `up`.
        let (mut time, mut p, mut vsrc, mut cos_src, mut up) = if segs.is_empty() {
            // Both ends at the same depth: a horizontal ray.
            let vh = v[self.layer_of(zs)];
            (delta / vh, 1.0 / vh, vh, 0.0, false)
        } else {
            let d = direct(segs, delta);
            if source_below {
                (d.time, d.p, segs[segs.len() - 1].1, d.cos_last, true)
            } else {
                (d.time, d.p, segs[0].1, d.cos_first, false)
            }
        };
        let mut refracted = false;

        // Head waves along the top of each layer below the deeper end that
        // is faster than every layer above it. A point on a boundary lies in
        // the layer above it, so a head wave may run along that boundary.
        let first = self.layer_of(lower) + 1;
        let mut vmax_above = v[..first].iter().copied().fold(0.0, f64::max);
        for m in first..self.top.len() {
            let vm = v[m];
            // t = delta pm + vert >= delta pm: no faster than `time` then.
            if vm > vmax_above && delta * (1.0 / vm) < time {
                let pm = 1.0 / vm;
                let mut crit = 0.0;
                let mut vert = 0.0;
                for end in [upper, lower] {
                    self.segments(v, end, self.top[m], leg);
                    for &(h, vk) in leg.iter() {
                        let s = vk * pm;
                        let c = (1.0 - s * s).sqrt();
                        crit += h * s / c;
                        vert += h * c / vk;
                    }
                }
                let t = delta * pm + vert;
                if delta >= crit && t < time {
                    time = t;
                    p = pm;
                    refracted = true;
                    // The head wave leaves the source downward, in the
                    // source's layer; a source on a boundary lies in the
                    // layer above it (black-box finding, PORTING.md).
                    vsrc = v[self.layer_of(zs)];
                    let s = vsrc * pm;
                    cos_src = (1.0 - s * s).sqrt();
                    up = false;
                }
            }
            vmax_above = vmax_above.max(vm);
        }

        let (dtdx, dtdy) = if delta > 0.0 {
            (-p * ex / delta, -p * ny / delta)
        } else {
            (0.0, 0.0)
        };
        let eta = cos_src / vsrc;
        let dtdz = if up { eta } else { -eta };
        if !angles {
            return Ray {
                time,
                dtdx,
                dtdy,
                dtdz,
                takeoff: f64::NAN,
                azimuth: f64::NAN,
                refracted,
            };
        }
        let ang = (p * vsrc).atan2(cos_src).to_degrees();
        let takeoff = if up { 180.0 - ang } else { ang };
        let azimuth = if delta > 0.0 {
            ex.atan2(ny).to_degrees().rem_euclid(360.0)
        } else {
            0.0
        };
        Ray {
            time,
            dtdx,
            dtdy,
            dtdz,
            takeoff,
            azimuth,
            refracted,
        }
    }
}

/// Reusable buffers of [`LayeredModel::ray_with`].
#[derive(Clone, Debug, Default)]
pub struct RayScratch {
    segs: Vec<(f64, f64)>,
    leg: Vec<(f64, f64)>,
}

/// Direct ray: travel time, ray parameter and the cosines of the ray
/// angle in the first (shallowest) and last (deepest) layer piece.
struct Direct {
    time: f64,
    p: f64,
    cos_first: f64,
    cos_last: f64,
}

/// Direct ray through the (non-empty) stack `segs` of (thickness,
/// velocity) over horizontal distance `delta`.
///
/// The unknown is t = tan(theta) of the ray angle in the fastest layer, in
/// which the horizontal distance is X(t) = sum h r t / sqrt(1 + (1 - r^2)
/// t^2) with r = v / vmax: increasing, concave and at least h_fast * t. The
/// root is bracketed and found by Newton steps with geometric bisection as
/// the fallback, which also handles near-horizontal rays in thin fast
/// layers.
fn direct(segs: &[(f64, f64)], delta: f64) -> Direct {
    if delta == 0.0 {
        return Direct {
            time: segs.iter().map(|(h, v)| h / v).sum(),
            p: 0.0,
            cos_first: 1.0,
            cos_last: 1.0,
        };
    }
    let vmax = segs.iter().map(|s| s.1).fold(0.0, f64::max);
    let h_fast: f64 = segs.iter().filter(|s| s.1 == vmax).map(|s| s.0).sum();
    let x_of = |t: f64| -> (f64, f64) {
        let mut x = 0.0;
        let mut dx = 0.0;
        for &(h, v) in segs {
            let r = v / vmax;
            let a = 1.0 + (1.0 - r * r) * t * t;
            let sa = a.sqrt();
            x += h * r * t / sa;
            dx += h * r / (a * sa);
        }
        (x, dx)
    };
    // The bracket is capped where t^2 stays finite: a ray that would need a
    // larger t (a fast layer far thinner than the distance) runs along
    // that layer, which the time below (T = p X + sum h cos / v, exact on
    // the ray and stationary in p) handles in the limit.
    let (mut lo, mut hi) = (0.0, (delta / h_fast).min(MAX_TAN));
    let thick: f64 = segs.iter().map(|s| s.0).sum();
    let mut t = (delta / thick).min(hi);
    for it in 0..500 {
        let (x, dx) = x_of(t);
        let f = x - delta;
        if f.abs() <= 1e-14 * delta {
            break;
        }
        if f > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
        if hi - lo <= 1e-15 * hi {
            break;
        }
        let newton = t - f / dx;
        t = if it % 8 != 7 && newton > lo && newton < hi {
            newton
        } else if lo > 0.0 {
            (lo * hi).sqrt()
        } else {
            0.5 * hi
        };
    }
    let tt = t * t;
    let sec = (1.0 + tt).sqrt();
    let cos_in = |v: f64| {
        let r = v / vmax;
        (1.0 + (1.0 - r * r) * tt).sqrt() / sec
    };
    let p = t / (sec * vmax);
    Direct {
        time: p * delta + segs.iter().map(|&(h, v)| h * cos_in(v) / v).sum::<f64>(),
        p,
        cos_first: cos_in(segs[0].1),
        cos_last: cos_in(segs[segs.len() - 1].1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    fn model() -> LayeredModel {
        LayeredModel::with_ratio(
            &[0.0, 1.0, 3.0, 6.0, 14.0, 25.0],
            &[3.77, 4.64, 5.34, 5.75, 6.22, 7.98],
            1.73,
        )
        .unwrap()
    }

    #[test]
    fn validation() {
        assert!(LayeredModel::new(&[], &[], &[]).is_err());
        assert!(LayeredModel::new(&[0.0, 1.0], &[5.0], &[1.7, 1.7]).is_err());
        assert_eq!(
            LayeredModel::new(&[0.0, 0.0], &[5.0, 6.0], &[1.7, 1.7])
                .unwrap_err()
                .to_string(),
            "invalid velocity model: layer tops must be strictly increasing and within \
             10000000 m of the datum (10000 km in a control file)"
        );
        assert_eq!(
            LayeredModel::new(&[0.0], &[-5.0], &[1.7])
                .unwrap_err()
                .to_string(),
            "invalid velocity model: velocities must be between 1 and 1000000 m/s (0.001 and \
             1000 km/s in a control file)"
        );
        assert!(LayeredModel::new(&[0.0], &[5.0], &[f64::NAN]).is_err());
        let c = |v: &[f64]| Col::from(v).to_owned();
        let (t, p, v) = (c(&[0.0, 2.0]), c(&[5.0, 6.0]), c(&[3.0, 3.5]));
        let m = LayeredModel::from_velocities(t.view(), p.view(), v.view()).unwrap();
        assert_eq!(m.vs(), &[3.0, 3.5]);
        let bad = c(&[3.0, 0.0]);
        assert!(LayeredModel::from_velocities(t.view(), p.view(), bad.view()).is_err());
        let short = c(&[3.0]);
        assert!(LayeredModel::from_velocities(t.view(), p.view(), short.view()).is_err());
        // Fuzz regression: a receiver 1e-308 km below the source, 100 km
        // away, made a NaN time; the ray runs horizontally.
        let one = LayeredModel::new(&[40.0], &[9.0], &[1.8]).unwrap();
        let r = one.ray(Phase::P, [-100.0, 0.0, 0.0], [0.0, 0.0, f64::MIN_POSITIVE]);
        assert_abs_diff_eq!(r.time, 100.0 / 9.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.takeoff, 90.0, epsilon = 1e-9);
        // The same with a thin fast layer under a thick slow one.
        let two = LayeredModel::new(&[0.0, 5.0], &[4.0, 8.0], &[1.8, 1.8]).unwrap();
        let r = two.ray(Phase::P, [0.0, 0.0, 5.0 + 1e-300], [100.0, 0.0, 0.0]);
        assert!(r.time.is_finite() && r.time > 0.0, "{r:?}");
        // Fuzz regression: a velocity of 1e-308 km/s made infinite times.
        assert!(LayeredModel::new(&[0.0], &[f64::MIN_POSITIVE], &[1.7]).is_err());
        assert!(LayeredModel::new(&[0.0], &[2e3], &[1.7]).is_err());
        assert!(LayeredModel::new(&[-2e4, 0.0], &[5.0, 6.0], &[1.7, 1.7]).is_err());
        let slow = LayeredModel::new(&[0.0], &[MIN_VELOCITY * 1.7], &[1.7]).unwrap();
        let r = slow.ray(Phase::S, [0.0, 0.0, 1e6], [1e6, 1e6, -1e6]);
        assert!(
            r.time.is_finite() && r.dtdx.is_finite() && r.dtdz.is_finite(),
            "{r:?}"
        );
        let m = model();
        assert_eq!(m.top().len(), 6);
        assert_abs_diff_eq!(m.vs()[0], 3.77 / 1.73);
        assert_eq!(m.velocities(Phase::P), m.vp());
    }

    #[test]
    fn half_space_is_straight_line() {
        let m = LayeredModel::with_ratio(&[0.0], &[5.0], 1.75).unwrap();
        let r = m.ray(Phase::P, [0.0, 0.0, 4.0], [3.0, 0.0, 0.0]);
        assert_abs_diff_eq!(r.time, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.dtdx, -0.6 / 5.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.dtdz, 0.8 / 5.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.azimuth, 90.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.takeoff, 180.0 - 36.869_897_645_844_02, epsilon = 1e-9);
        assert!(!r.refracted);
        let s = m.ray(Phase::S, [0.0, 0.0, 4.0], [3.0, 0.0, 0.0]);
        assert_abs_diff_eq!(s.time, 1.75, epsilon = 1e-12);
        // Vertical and horizontal limits.
        let r = m.ray(Phase::P, [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]);
        assert_abs_diff_eq!(r.time, 0.8, epsilon = 1e-12);
        assert_abs_diff_eq!(r.takeoff, 180.0);
        let r = m.ray(Phase::P, [0.0, 0.0, 2.0], [0.0, 5.0, 2.0]);
        assert_abs_diff_eq!(r.time, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.dtdz, 0.0);
        assert_abs_diff_eq!(r.takeoff, 90.0);
        // Receiver below the source: the ray goes down.
        let r = m.ray(Phase::P, [0.0, 0.0, 0.0], [3.0, 0.0, 4.0]);
        assert_abs_diff_eq!(r.time, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(r.dtdz, -0.8 / 5.0, epsilon = 1e-12);
        assert!(r.takeoff < 90.0);
    }

    #[test]
    fn head_wave_two_layers() {
        // Layer over a half space: v1 = 4 over 10 km, v2 = 8.
        let m = LayeredModel::with_ratio(&[0.0, 10.0], &[4.0, 8.0], 1.73).unwrap();
        let src = [0.0, 0.0, 5.0];
        let far = m.ray(Phase::P, src, [200.0, 0.0, 0.0]);
        assert!(far.refracted);
        let c = (1.0f64 - 0.25).sqrt();
        let expected = 200.0 / 8.0 + (10.0 + 5.0) * c / 4.0;
        assert_abs_diff_eq!(far.time, expected, epsilon = 1e-12);
        assert_abs_diff_eq!(far.dtdx, -1.0 / 8.0, epsilon = 1e-12);
        assert_abs_diff_eq!(far.dtdz, -c / 4.0, epsilon = 1e-12);
        assert_abs_diff_eq!(far.takeoff, 30.0, epsilon = 1e-9);
        let near = m.ray(Phase::P, src, [10.0, 0.0, 0.0]);
        assert!(!near.refracted);
        assert_abs_diff_eq!(near.time, (125.0f64).sqrt() / 4.0, epsilon = 1e-12);
        // Source below the interface: direct ray through both layers.
        let deep = m.ray(Phase::P, [0.0, 0.0, 15.0], [30.0, 0.0, 0.0]);
        assert!(!deep.refracted);
        assert!(deep.dtdz > 0.0);
    }

    /// Head-wave pruning is exact: with small velocity contrasts, where
    /// head waves overtake the direct ray only slightly, the traced time is
    /// never later than any head wave computed independently (time X/v_m
    /// plus h cos/v over both legs, where X reaches the critical distance),
    /// and a refracted ray has the time of one of them. Without angles
    /// the time and derivatives are the same.
    #[test]
    fn head_waves_are_never_missed() {
        let top = [0.0, 3.0, 8.0, 20.0, 31.0];
        let vp = [5.9, 6.1, 6.4, 6.6, 6.75];
        let m = LayeredModel::with_ratio(&top, &vp, 1.73).unwrap();
        let mut scratch = RayScratch::default();
        let mut refracted = 0;
        for zs in [0.5, 2.0, 4.0, 7.9, 12.0, 25.0] {
            for k in 0..200 {
                let x = 1.0 + 2.0 * k as f64;
                let (src, rcv) = ([0.0, 0.0, zs], [x, 0.0, 0.0]);
                let ray = m.ray(Phase::P, src, rcv);
                // Independent head waves along each layer top below the
                // source that is faster than every layer above it.
                let mut heads = Vec::new();
                for r in 1..top.len() {
                    if top[r] < zs || vp[..r].iter().any(|&v| v >= vp[r]) {
                        continue;
                    }
                    let (mut crit, mut vert) = (0.0, 0.0);
                    for end in [0.0, zs] {
                        for l in 0..r {
                            let h = (top[l + 1].min(top[r]) - top[l].max(end)).max(0.0);
                            let s = vp[l] / vp[r];
                            let c = (1.0 - s * s).sqrt();
                            crit += h * s / c;
                            vert += h * c / vp[l];
                        }
                    }
                    if x >= crit {
                        heads.push(x / vp[r] + vert);
                    }
                }
                let tol = 1e-12 * ray.time;
                for &t in &heads {
                    assert!(
                        ray.time <= t + tol,
                        "zs {zs}, x {x}: {} > head {t}",
                        ray.time
                    );
                }
                if ray.refracted {
                    refracted += 1;
                    assert!(heads.iter().any(|&t| (t - ray.time).abs() <= tol));
                }
                let bare = m.ray_with(Phase::P, src, rcv, &mut scratch, false);
                assert_eq!(
                    (bare.time, bare.dtdx, bare.dtdy, bare.dtdz, bare.refracted),
                    (ray.time, ray.dtdx, ray.dtdy, ray.dtdz, ray.refracted)
                );
                assert!(bare.takeoff.is_nan() && bare.azimuth.is_nan());
            }
        }
        assert!(refracted > 300, "{refracted}");
    }

    #[test]
    fn low_velocity_layer_has_no_head_wave() {
        let m = LayeredModel::with_ratio(&[0.0, 5.0, 10.0], &[5.0, 4.0, 4.5], 1.73).unwrap();
        let r = m.ray(Phase::P, [0.0, 0.0, 2.0], [300.0, 0.0, 0.0]);
        assert!(!r.refracted);
        assert!(r.time.is_finite());
    }

    #[test]
    fn source_on_boundary_and_above_datum() {
        let m = model();
        let a = m.ray(Phase::P, [0.0, 0.0, 3.0], [5.0, 5.0, -0.5]);
        let b = m.ray(Phase::P, [0.0, 0.0, 3.0 + 1e-9], [5.0, 5.0, -0.5]);
        assert_abs_diff_eq!(a.time, b.time, epsilon = 1e-8);
        // On the boundary the depth derivative is that of the layer above,
        // matching a one-sided difference from above.
        let far = [60.0, 0.0, 0.0];
        let on = m.ray(Phase::P, [0.0, 0.0, 3.0], far);
        let above = m.ray(Phase::P, [0.0, 0.0, 3.0 - 1e-7], far);
        assert!(on.refracted && above.refracted);
        assert_abs_diff_eq!(on.dtdz, (on.time - above.time) / 1e-7, epsilon = 1e-6);
        assert_abs_diff_eq!(on.dtdz, above.dtdz, epsilon = 1e-9);
        assert_abs_diff_eq!(on.takeoff, above.takeoff, epsilon = 1e-6);
        assert!(on.dtdz < 0.0);
        // Sources within 0.1 m of a layer top are traced from 1 m above.
        assert_abs_diff_eq!(m.source_depth(3.0), 2.999);
        assert_abs_diff_eq!(m.source_depth(3.00009), 2.99909, epsilon = 1e-12);
        assert_abs_diff_eq!(m.source_depth(2.99991), 2.99891, epsilon = 1e-12);
        assert_eq!(m.source_depth(3.00011), 3.00011);
        assert_eq!(m.source_depth(2.5), 2.5);
        assert_eq!(on.slowness(), [on.dtdx, on.dtdy, on.dtdz]);
        // A receiver 500 m above the datum adds time in the first layer.
        let c = m.ray(Phase::P, [0.0, 0.0, 3.0], [0.0, 0.0, -0.5]);
        assert_abs_diff_eq!(
            c.time,
            0.5 / 3.77 + 1.0 / 3.77 + 2.0 / 4.64,
            epsilon = 1e-12
        );
    }

    /// Finite-difference check of the derivatives with respect to the source.
    fn fd_check(
        m: &LayeredModel,
        phase: Phase,
        src: [f64; 3],
        rcv: [f64; 3],
    ) -> std::result::Result<(), TestCaseError> {
        let r = m.ray(phase, src, rcv);
        let h = 1e-6;
        for (axis, d) in [(0, r.dtdx), (1, r.dtdy), (2, r.dtdz)] {
            let mut a = src;
            let mut b = src;
            a[axis] += h;
            b[axis] -= h;
            let ta = m.ray(phase, a, rcv);
            let tb = m.ray(phase, b, rcv);
            // Skip points where the first arrival switches branch.
            if ta.refracted != tb.refracted || ta.refracted != r.refracted {
                return Ok(());
            }
            let fd = (ta.time - tb.time) / (2.0 * h);
            prop_assert!(
                (fd - d).abs() < 1e-5,
                "axis {} fd {} analytic {}",
                axis,
                fd,
                d
            );
        }
        Ok(())
    }

    proptest! {
        #[test]
        fn derivatives_match_finite_differences(
            x in -80.0f64..80.0, y in -80.0f64..80.0, z in 0.05f64..30.0,
            elev in 0.0f64..2.0, s in proptest::bool::ANY,
        ) {
            let m = model();
            // Keep the source away from layer boundaries.
            let near_boundary = m.top().iter().any(|t| (t - z).abs() < 1e-3);
            prop_assume!(!near_boundary);
            let phase = if s { Phase::S } else { Phase::P };
            fd_check(&m, phase, [0.0, 0.0, z], [x, y, -elev])?;
        }

        #[test]
        fn time_is_at_least_straight_line_in_fastest_layer(
            x in -100.0f64..100.0, z in 0.0f64..30.0,
        ) {
            let m = model();
            let r = m.ray(Phase::P, [0.0, 0.0, z], [x, 3.0, 0.0]);
            let dist = (x * x + 9.0 + z * z).sqrt();
            prop_assert!(r.time >= dist / 7.98 - 1e-12);
            prop_assert!(r.time.is_finite());
            // The slowness vector has the magnitude of a layer slowness.
            let slow = (r.dtdx * r.dtdx + r.dtdy * r.dtdy + r.dtdz * r.dtdz).sqrt();
            prop_assert!(m.vp().iter().any(|v| (slow - 1.0 / v).abs() < 1e-9));
        }
    }
}
