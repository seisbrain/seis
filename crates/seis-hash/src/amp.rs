//! Double-couple radiation pattern: predicted first-motion polarity, P and
//! S amplitudes and the predicted S/P amplitude ratio (HASH FOCALMC,
//! GET_MISF, FOCALAMP_MC and GET_MISF_AMP).

use seis_core::geom::{Vec3, acos_clamped, dot};
use std::sync::OnceLock;

/// log10 S/P ratio used when the predicted P amplitude is zero.
pub const SP_RATIO_P_NODAL: f64 = 4.0;
/// log10 S/P ratio used when the predicted S amplitude is zero.
pub const SP_RATIO_S_NODAL: f64 = -2.0;
/// Factor of the predicted S/P amplitude ratio: HASH's 4.9
/// (`fmamp_subs.f`), `(Vp/Vs)^3` for `Vp/Vs` of about 1.70, since far-field
/// P and S displacements scale as `1/α^3` and `1/β^3` (Aki & Richards,
/// 2002, eq. 4.32); the radiation patterns enter unaveraged. Hardebeck &
/// Shearer (2003) do not state the value.
const SP_FACTOR: f64 = 4.9;
/// Amplitudes (at most 1) at or below this count as exactly zero: rays
/// computed from angles in degrees miss a nodal plane by rounding residuals
/// of about 1e-16 (``sin(pi)`` is not 0), which would otherwise give
/// ratios of 12 or more instead of the nodal values.
const NODAL_TOLERANCE: f64 = 1e-12;

/// Predicted first-motion polarity (+1 up, -1 down) of ray ``a`` for fault
/// normal ``n`` and slip ``s``: the sign of the radiated P displacement,
/// proportional to ``(a . n)(a . s)``. A zero product is up when
/// ``zero_is_up`` (GET_MISF) and down otherwise (FOCALMC, FOCALAMP_MC).
#[inline]
pub(crate) fn polarity(a: &Vec3, n: &Vec3, s: &Vec3, zero_is_up: bool) -> i64 {
    let prod = dot(a, n) * dot(a, s);
    if prod > 0.0 || (zero_is_up && prod == 0.0) {
        1
    } else {
        -1
    }
}

/// Ray ``a`` in the frame of slip ``b1``, null axis ``b2`` and normal
/// ``b3``: ``cos_theta = a . b3`` (theta from the normal), ``sin_theta``
/// the length of the projection of ``a`` on the fault plane, and
/// ``(proj_b1, proj_b2) = (cos phi, sin phi)`` from that projection made
/// unit (phi from the slip towards the null axis). For a ray along the
/// normal phi is undefined and set to zero (the P amplitude is zero there
/// for every phi).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RayInFrame {
    pub(crate) cos_theta: f64,
    pub(crate) sin_theta: f64,
    pub(crate) proj_b1: f64,
    pub(crate) proj_b2: f64,
}

#[inline]
pub(crate) fn ray_in_frame(a: &Vec3, b1: &Vec3, b2: &Vec3, b3: &Vec3) -> RayInFrame {
    let f = NormalFrame::new(a, b3);
    let (proj_b1, proj_b2) = f.projections(b1, b2);
    RayInFrame {
        cos_theta: f.cos_theta,
        sin_theta: f.len,
        proj_b1,
        proj_b2,
    }
}

/// The part of [`ray_in_frame`] that depends only on the fault normal
/// ``b3``: ``cos_theta``, the projection ``p`` of the ray on the fault
/// plane and its length. The fit kernels compute it once per normal for
/// all slip directions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NormalFrame {
    pub(crate) cos_theta: f64,
    p: Vec3,
    len: f64,
}

impl NormalFrame {
    #[inline(always)]
    pub(crate) fn new(a: &Vec3, b3: &Vec3) -> Self {
        let cos_theta = dot(a, b3);
        let p = [
            a[0] - cos_theta * b3[0],
            a[1] - cos_theta * b3[1],
            a[2] - cos_theta * b3[2],
        ];
        Self {
            cos_theta,
            p,
            len: dot(&p, &p).sqrt(),
        }
    }

    /// ``(proj_b1, proj_b2)`` for slip ``b1`` and null axis ``b2``.
    #[inline(always)]
    pub(crate) fn projections(&self, b1: &Vec3, b2: &Vec3) -> (f64, f64) {
        if self.len > 0.0 {
            (dot(b1, &self.p) / self.len, dot(b2, &self.p) / self.len)
        } else {
            (1.0, 0.0)
        }
    }
}

/// P amplitude ``|sin 2 theta cos phi|`` and S amplitude
/// ``sqrt((cos 2 theta cos phi)^2 + (cos theta sin phi)^2)`` from the sines
/// and cosines of the polar angles.
#[inline]
fn amplitudes(sin_t: f64, cos_t: f64, sin_p: f64, cos_p: f64) -> (f64, f64) {
    let p = (2.0 * sin_t * cos_t * cos_p).abs();
    let s1 = (cos_t * cos_t - sin_t * sin_t) * cos_p;
    let s2 = cos_t * sin_p;
    (p, (s1 * s1 + s2 * s2).sqrt())
}

impl RayInFrame {
    /// ``(theta, phi)`` in radians.
    #[cfg(test)]
    pub(crate) fn angles(&self) -> (f64, f64) {
        (
            acos_clamped(self.cos_theta),
            self.proj_b2.atan2(self.proj_b1),
        )
    }

    /// Predicted P and S amplitudes.
    #[inline]
    pub(crate) fn amplitudes(&self) -> (f64, f64) {
        let c = self.cos_theta.clamp(-1.0, 1.0);
        amplitudes(self.sin_theta.min(1.0), c, self.proj_b2, self.proj_b1)
    }
}

/// Predicted log10 S/P ratio from P and S amplitudes, with HASH's values
/// for zero amplitudes.
#[inline]
pub(crate) fn log_sp_ratio(p_amp: f64, s_amp: f64) -> f64 {
    if p_amp <= NODAL_TOLERANCE {
        SP_RATIO_P_NODAL
    } else if s_amp <= NODAL_TOLERANCE {
        SP_RATIO_S_NODAL
    } else {
        (SP_FACTOR * s_amp / p_amp).log10()
    }
}

/// HASH's FOCALAMP_MC lookup of the predicted log10 S/P ratio: the polar
/// angles are rounded to 1/180 in their cosines, then to whole degrees, and
/// the ratio is read from a 1-degree table.
pub(crate) struct AmpTable {
    /// Whole-degree theta index (0..180) of each rounded cos(theta).
    theta_index: Vec<u16>,
    /// Whole-degree phi index (0..360) of each rounded (sin, cos) pair,
    /// indexed ``[i_b2 * N + i_b1]``.
    phi_index: Vec<u16>,
    /// Predicted log10 S/P ratio indexed ``[theta * 360 + phi]``.
    ratio: Vec<f64>,
}

/// Number of steps of the direction-cosine grid in [-1, 1] is ``2 * NTAB``.
const NTAB: usize = 180;
const NCOS: usize = 2 * NTAB + 1;

/// Sine and cosine of a whole number of degrees, exact at multiples of 90.
fn sincos_deg(deg: i64) -> (f64, f64) {
    match deg.rem_euclid(360) {
        0 => (0.0, 1.0),
        90 => (1.0, 0.0),
        180 => (0.0, -1.0),
        270 => (-1.0, 0.0),
        d => (d as f64).to_radians().sin_cos(),
    }
}

impl AmpTable {
    fn new() -> Self {
        let step = 1.0 / NTAB as f64;
        let grid = |i: usize| -1.0 + i as f64 * step;
        let theta_index = (0..NCOS)
            .map(|i| {
                let deg = acos_clamped(grid(i)).to_degrees().round() as usize;
                (if deg >= NTAB { 0 } else { deg }) as u16
            })
            .collect();
        let mut phi_index = vec![0u16; NCOS * NCOS];
        for i in 0..NCOS {
            for j in 0..NCOS {
                let mut phi = grid(i).atan2(grid(j));
                if phi < 0.0 {
                    phi += std::f64::consts::TAU;
                }
                let deg = phi.to_degrees().round() as usize;
                phi_index[i * NCOS + j] = (if deg >= 2 * NTAB { 0 } else { deg }) as u16;
            }
        }
        let mut ratio = vec![0.0; NTAB * 2 * NTAB];
        for t in 0..NTAB {
            let (st, ct) = sincos_deg(t as i64);
            for p in 0..2 * NTAB {
                let (sp, cp) = sincos_deg(p as i64);
                let (p_amp, s_amp) = amplitudes(st, ct, sp, cp);
                ratio[t * 2 * NTAB + p] = log_sp_ratio(p_amp, s_amp);
            }
        }
        Self {
            theta_index,
            phi_index,
            ratio,
        }
    }

    /// The shared table, built on first use.
    pub(crate) fn get() -> &'static Self {
        static TABLE: OnceLock<AmpTable> = OnceLock::new();
        TABLE.get_or_init(Self::new)
    }

    /// Index of ``x`` in the direction-cosine grid: ``(x + 1) * NTAB``
    /// rounded half away from zero like Fortran NINT, and clamped so that
    /// values slightly outside [-1, 1] (or NaN) stay in the table.
    ///
    /// ``f64::round`` is a libm call on baseline x86-64, so the rounding is
    /// done by hand: for ``v >= 0``, ``v - trunc(v)`` is exact, so adding 1
    /// when it is at least 0.5 is exactly ``round``. Negative and NaN ``v``
    /// truncate to 0 and stay 0, as ``round(v).max(0)`` gives.
    #[inline(always)]
    fn cos_index(x: f64) -> usize {
        let v = (x + 1.0) * NTAB as f64;
        let t = v as usize;
        t.saturating_add(usize::from(v - t as f64 >= 0.5))
            .min(NCOS - 1)
    }

    /// Offset of the row of ``ratio`` for a ray with ``cos_theta``.
    #[inline(always)]
    pub(crate) fn theta_row(&self, cos_theta: f64) -> usize {
        self.theta_index[Self::cos_index(cos_theta)] as usize * 2 * NTAB
    }

    /// Predicted log10 S/P ratio in row ``row`` (from [`Self::theta_row`])
    /// for projections ``proj_b1`` and ``proj_b2``.
    #[inline(always)]
    pub(crate) fn ratio_at(&self, row: usize, proj_b1: f64, proj_b2: f64) -> f64 {
        let i = Self::cos_index(proj_b2);
        let j = Self::cos_index(proj_b1);
        self.ratio[row + self.phi_index[i * NCOS + j] as usize]
    }

    /// ``cos_index`` as it was before the fit kernels (commit fdbfd96),
    /// with libm ``round``. Test oracle.
    #[cfg(test)]
    fn cos_index_round(x: f64) -> usize {
        (((x + 1.0) * NTAB as f64).round().max(0.0) as usize).min(NCOS - 1)
    }

    /// Predicted log10 S/P ratio of a ray, as looked up by FOCALAMP_MC.
    /// This is the lookup as it was before the fit kernels (commit
    /// fdbfd96), kept as a test oracle: it shares no code with
    /// ``cos_index``, ``theta_row`` or ``ratio_at``.
    #[cfg(test)]
    pub(crate) fn lookup(&self, ray: &RayInFrame) -> f64 {
        let t = self.theta_index[Self::cos_index_round(ray.cos_theta)] as usize;
        let i = Self::cos_index_round(ray.proj_b2);
        let j = Self::cos_index_round(ray.proj_b1);
        let p = self.phi_index[i * NCOS + j] as usize;
        self.ratio[t * 2 * NTAB + p]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::geom::{cross, ray_vector, sdr_to_vectors};

    fn ray(theta: f64, phi: f64) -> RayInFrame {
        RayInFrame {
            cos_theta: theta.cos(),
            sin_theta: theta.sin(),
            proj_b1: phi.cos(),
            proj_b2: phi.sin(),
        }
    }

    #[test]
    fn cos_index_rounds_like_libm() {
        let step = 1.0 / NTAB as f64;
        let mut xs = vec![
            f64::NAN,
            f64::INFINITY,
            -f64::INFINITY,
            1e300,
            -1e300,
            0.0,
            -0.0,
        ];
        for k in -10..=(2 * NTAB as i64 + 10) {
            // Grid points, half-way points and their neighbours.
            for off in [0.0, 0.5, -0.5, 0.25] {
                let x = -1.0 + (k as f64 + off) * step;
                xs.extend([x, x.next_up(), x.next_down()]);
            }
        }
        // Exact half-way values of v = (x + 1) * NTAB.
        for k in 0..=2 * NTAB {
            let v = k as f64 + 0.5;
            let x = v / NTAB as f64 - 1.0;
            xs.extend([x, x.next_up(), x.next_down()]);
        }
        let mut rng = seis_core::rng::Rng::new(3);
        xs.extend((0..100_000).map(|_| 2.2 * rng.uniform() - 1.1));
        for x in xs {
            assert_eq!(
                AmpTable::cos_index(x),
                AmpTable::cos_index_round(x),
                "{x:e}"
            );
        }
    }

    #[test]
    fn amplitudes_on_nodal_planes() {
        use std::f64::consts::FRAC_PI_2;
        assert!(ray(0.0, 0.3).amplitudes().0 < 1e-15);
        assert!(ray(0.4, FRAC_PI_2).amplitudes().0 < 1e-15);
        assert!((ray(FRAC_PI_2 / 2.0, 0.0).amplitudes().0 - 1.0).abs() < 1e-15);
        assert!((ray(0.0, 0.7).amplitudes().1 - 1.0).abs() < 1e-15);
        assert_eq!(log_sp_ratio(0.0, 1.0), SP_RATIO_P_NODAL);
        assert_eq!(log_sp_ratio(1e-13, 1.0), SP_RATIO_P_NODAL);
        assert_eq!(log_sp_ratio(1.0, 0.0), SP_RATIO_S_NODAL);
        assert!((log_sp_ratio(1.0, 1.0) - 4.9f64.log10()).abs() < 1e-15);
        assert!(log_sp_ratio(1e-6, 1.0) > SP_RATIO_P_NODAL);
    }

    #[test]
    fn antipodal_rays_have_equal_ratios() {
        // Takeoff 180 misses the nodal plane of a horizontal fault by
        // sin(pi) ~ 1e-16; takeoff 0 hits it exactly.
        let (n, s) = sdr_to_vectors(0.0, 0.0, 0.0);
        let b2 = cross(&n, &s);
        for (t, a) in [(0.0, 0.0), (180.0, 0.0), (90.0, 0.0), (90.0, 90.0)] {
            let r = ray_in_frame(&ray_vector(t, a), &s, &b2, &n);
            let (p, sa) = r.amplitudes();
            assert_eq!(log_sp_ratio(p, sa), SP_RATIO_P_NODAL, "{t} {a}");
        }
    }

    #[test]
    fn amplitudes_match_angle_formulas() {
        let (n, s) = sdr_to_vectors(35.0, 55.0, 80.0);
        let b2 = cross(&n, &s);
        for k in 0..200 {
            let a = ray_vector((k as f64 * 13.7) % 180.0, (k as f64 * 31.1) % 360.0);
            let r = ray_in_frame(&a, &s, &b2, &n);
            let (theta, phi) = r.angles();
            let (p, sa) = r.amplitudes();
            let p_angles = ((2.0 * theta).sin() * phi.cos()).abs();
            let s1 = (2.0 * theta).cos() * phi.cos();
            let s2 = theta.cos() * phi.sin();
            assert!((p - p_angles).abs() < 1e-12);
            assert!((sa - (s1 * s1 + s2 * s2).sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn table_has_exact_nodal_values() {
        let t = AmpTable::get();
        // theta = 90 (on the fault plane) and phi = 90 (on the auxiliary
        // plane) give zero P amplitude.
        assert_eq!(t.ratio[90 * 360 + 10], SP_RATIO_P_NODAL);
        assert_eq!(t.ratio[30 * 360 + 90], SP_RATIO_P_NODAL);
        assert_eq!(t.ratio[45 * 360], SP_RATIO_S_NODAL);
        assert_eq!(t.theta_index[0], 0); // cos = -1 -> 180 deg -> wraps to 0
        assert_eq!(t.theta_index[NCOS - 1], 0);
        assert_eq!(t.theta_index[NTAB], 90);
    }

    #[test]
    fn lookup_follows_exact_ratio() {
        let table = AmpTable::get();
        let (n, s) = sdr_to_vectors(35.0, 55.0, 80.0);
        let b2 = cross(&n, &s);
        let mut worst: f64 = 0.0;
        let mut total = 0.0;
        let mut count = 0;
        for k in 0..400 {
            let a = ray_vector(5.0 + (k as f64 * 13.7) % 170.0, (k as f64 * 31.1) % 360.0);
            let ray = ray_in_frame(&a, &s, &b2, &n);
            let (p_amp, s_amp) = ray.amplitudes();
            if p_amp < 0.2 {
                continue; // near a P nodal plane the 1-degree table is coarse
            }
            let err = (table.lookup(&ray) - log_sp_ratio(p_amp, s_amp)).abs();
            worst = worst.max(err);
            total += err;
            count += 1;
        }
        // The direction cosines are rounded to 1/180 before the angles, so
        // rays within a few degrees of the normal snap by up to 3 degrees.
        assert!(count > 100);
        assert!(worst < 0.3, "{worst}");
        assert!(total / (count as f64) < 0.03, "{}", total / count as f64);
    }

    #[test]
    fn ray_along_normal() {
        let n = [0.0, 0.0, 1.0];
        let s = [1.0, 0.0, 0.0];
        let b2 = cross(&n, &s);
        let ray = ray_in_frame(&n, &s, &b2, &n);
        assert_eq!(ray.angles(), (0.0, 0.0));
        assert_eq!(AmpTable::get().lookup(&ray), SP_RATIO_P_NODAL);
        let (p, _) = ray.amplitudes();
        assert_eq!(p, 0.0);
    }

    #[test]
    fn polarity_ties() {
        let (n, s) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let horizontal = [0.0, 1.0, 0.0];
        assert_eq!(polarity(&horizontal, &n, &s, true), 1);
        assert_eq!(polarity(&horizontal, &n, &s, false), -1);
        let a = [0.6, 0.0, 0.8];
        assert_eq!(polarity(&a, &n, &s, false), 1);
        let b = [-0.6, 0.0, 0.8];
        assert_eq!(polarity(&b, &n, &s, true), -1);
    }
}
