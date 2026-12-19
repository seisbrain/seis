//! The wavenumber integration at one frequency: the upper wavenumber limit
//! and the asymptotic removal of the static trend (`wvlimit`, `solu`,
//! `gasym`, `setup`, `intini`), and the Bessel sums (`wvint`, `wwint`),
//! as in `hspec96.f`. Bouchon's discrete wavenumber sampling
//! k = (i - 1 + 0.218) dk is summed from the largest wavenumber down.

use realfft::num_complex::Complex64 as C;
use std::f64::consts::PI;

use crate::bessel::j0_j1;
use crate::kernel::{Attenuation, Boundary, Pair, Scratch, kernel};
use crate::model::Layer;

/// A distance below this (km) is zero (`rlim`).
pub(crate) const RLIM: f64 = 1.0e-7;

const ZERO: C = C::new(0.0, 0.0);

/// hspec96's fit of each kernel for the asymptotic trend (`imap` of
/// `solu`): 2 for (a + b k) exp(-k h), 3 for (b + c k) k exp(-k h); with
/// `legacy_hspec96` only.
const FIT: [u8; 15] = [2, 2, 3, 2, 3, 3, 2, 3, 2, 2, 2, 3, 2, 2, 3];

/// The fits by default, with form 1 for (d / k + a) exp(-k h). Where
/// source and receiver are at one depth, the kernels of form 3 tend to a
/// constant, which (b + c k) k cannot follow, and ZVF's (8) to d / k
/// (PORTING.md).
const ONE_DEPTH_FIT: [u8; 15] = [2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2];

/// Where the sums sample each wavenumber step: at (i + `OFFSET`) dk.
const OFFSET: f64 = 0.218;

/// The largest k |omega|^-1 vmin at which the kernels are evaluated when
/// source and receiver are close in depth (see `PORTING.md`).
const KCAP: f64 = 1000.0;

/// One source-receiver depth pair on its own layered model (both depths
/// inserted as layer tops).
pub(crate) struct PairModel {
    pub layers: Vec<Layer>,
    pub ls: usize,
    pub lr: usize,
    /// |source depth - receiver depth| in km.
    pub z: f64,
    /// The vertical length (km) of the shortest path from the source to
    /// the receiver by way of a reflector (an interface of the model, or a
    /// boundary that is not a half-space): the wavenumber scale of the
    /// slowest-decaying part of the kernel that the trend does not remove.
    pub reflector: f64,
    /// The shortest such path longer than `z` (infinite if none): of the
    /// reflections that decay faster than the direct wave.
    pub longer_reflector: f64,
    /// Whether a reflector lies on the way from source to receiver, at
    /// either end or between them (a path as long as `z`), as a free
    /// surface does for a receiver on it.
    pub on_reflector: bool,
}

/// Everything the frequency loop needs.
pub(crate) struct Plan<'a> {
    pub pairs: &'a [PairModel],
    /// Distances in km.
    pub distances: &'a [f64],
    pub dk: f64,
    pub xfac: f64,
    /// Average layer thickness of the model with every depth inserted.
    pub deep: f64,
    /// The slowest velocity (km/s).
    pub vmin: f64,
    /// The highest frequency computed (Hz).
    pub fu: f64,
    pub df: f64,
    pub att: Attenuation,
    pub bounds: (Boundary, Boundary),
    /// Limit the wavenumbers at low frequency (false: hspec96's limits).
    pub cap_wavenumbers: bool,
    /// Fit the trends as [`ONE_DEPTH_FIT`] says (false: hspec96's [`FIT`]).
    pub one_depth_trends: bool,
}

/// The analytic integrals int exp(-k z) k^m J_n(k r) dk (`setup`).
#[derive(Clone, Copy, Default)]
struct Jnk {
    j0k0: f64,
    j0k1: f64,
    j0k2: f64,
    j0k3: f64,
    j1k1: f64,
    j1k2: f64,
    j1k3: f64,
    j1km1r: f64,
    j1k0r: f64,
    j1k1r: f64,
    j1k2r: f64,
    j2k0: f64,
    j2k1: f64,
    j2k2: f64,
    j2k3: f64,
}

fn setup(r: f64, z: f64) -> Jnk {
    let mut dist = (r * r + z * z).sqrt();
    if dist <= RLIM {
        dist = RLIM;
    }
    let (dist3, dist5, dist7) = (dist.powi(3), dist.powi(5), dist.powi(7));
    let zdist = z + dist;
    let (z2, r2) = (z * z, r * r);
    let z3 = z * z2;
    let zor = z / dist;
    let mut j = Jnk {
        j0k0: 1.0 / dist,
        j0k1: z / dist3,
        j0k2: (2.0 * z2 - r2) / dist5,
        j0k3: (6.0 * z3 - 9.0 * z * r2) / dist7,
        j2k2: 3.0 * r2 / dist5,
        j2k3: 15.0 * z * r2 / dist7,
        ..Jnk::default()
    };
    if r <= RLIM {
        if z <= RLIM {
            j.j1km1r = 1.0 / zdist;
            j.j1k0r = 0.5 / (dist * dist);
        } else {
            j.j1km1r = 0.5 / z;
            j.j1k0r = 0.5 / z2;
        }
        j.j1k1r = 1.0 / dist3;
        j.j1k2r = 3.0 * z / dist5;
    } else {
        j.j1k1 = r / dist3;
        j.j1k2 = 3.0 * z * r / dist5;
        j.j1k3 = 3.0 * r * (4.0 * z2 - r2) / dist7;
        j.j1km1r = 1.0 / zdist;
        j.j1k0r = 1.0 / (dist * zdist);
        j.j1k1r = j.j1k1 / r;
        j.j1k2r = j.j1k2 / r;
        j.j2k0 = (1.0 - zor) * (1.0 - zor) * (dist / r2);
        j.j2k1 = (1.0 - zor) * (1.0 - zor) * (2.0 + zor) / r2;
    }
    j
}

/// The asymptotic trend (d / k + a + b k + c k^2) exp(-k h) of each kernel
/// (d of ZVF's alone).
#[derive(Clone, Copy)]
struct Trend {
    a: [C; 15],
    b: [C; 15],
    c: [C; 15],
    d: C,
}

impl Trend {
    /// The trend of kernel `j` at wavenumber `k`, without exp(-k h).
    fn at(&self, j: usize, k: f64) -> C {
        let d = if j == 8 { self.d / k } else { ZERO };
        d + self.a[j] + k * (self.b[j] + k * self.c[j])
    }
}

/// `solu`: fit the trend through the kernel values `y1`, `y2` at `x1`,
/// `x2`, of the forms `fit`.
fn solu(y1: &[C; 15], y2: &[C; 15], x1: f64, x2: f64, h: f64, fit: &[u8; 15]) -> Trend {
    let mut t = Trend {
        a: [ZERO; 15],
        b: [ZERO; 15],
        c: [ZERO; 15],
        d: ZERO,
    };
    let (e1, e2) = ((x1 * h).exp(), (x2 * h).exp());
    let det = x2 - x1;
    for j in 0..15 {
        let (u1, u2) = (y1[j] * e1, y2[j] * e2);
        if fit[j] == 1 {
            assert_eq!(j, 8, "only ZVF's kernel takes form 1");
            t.d = (u1 - u2) * (x1 * x2 / det);
            t.a[j] = u1 - t.d / x1;
        } else if fit[j] == 2 {
            t.a[j] = (x2 * u1 - x1 * u2) / det;
            t.b[j] = (u2 - u1) / det;
        } else {
            t.b[j] = (x2 * u1 / x1 - x1 * u2 / x2) / det;
            t.c[j] = (u2 / x2 - u1 / x1) / det;
        }
    }
    t
}

/// The sums of one (pair, distance) at one frequency, in output order:
/// ZDD RDD ZDS RDS TDS ZSS RSS TSS ZEX REX ZVF RVF ZHF RHF THF.
type Sums = [C; 15];

/// `intini`: start the sums at the analytic integrals of the trend, and add
/// back what the sums subtract of it in excess at k = 0 (`dk` the step).
fn initial(t: &Trend, j: &Jnk, r: f64, dk: f64) -> Sums {
    let (a, b, c) = (&t.a, &t.b, &t.c);
    let j0 = |i: usize| a[i] * j.j0k1 + b[i] * j.j0k2 + c[i] * j.j0k3;
    let j1 = |i: usize| a[i] * j.j1k1 + b[i] * j.j1k2 + c[i] * j.j1k3;
    let mut s = [ZERO; 15];
    s[0] = j0(0);
    s[1] = j1(1);
    s[2] = j1(2);
    let near = -((a[3] + a[12]) * j.j1k0r + (b[3] + b[12]) * j.j1k1r + (c[3] + c[12]) * j.j1k2r);
    s[3] = near + j0(3);
    s[4] = near + j0(12);
    s[5] = a[4] * j.j2k1 + b[4] * j.j2k2 + c[4] * j.j2k3;
    let near = if r > RLIM {
        -2.0 * ((a[5] + a[13]) * j.j2k0 + (b[5] + b[13]) * j.j2k1 + (c[5] + c[13]) * j.j2k2) / r
    } else {
        ZERO
    };
    s[6] = near + j1(5);
    s[7] = near + j1(13);
    s[8] = j0(6);
    s[9] = j1(7);
    s[10] = j0(8) + t.d * j.j0k0;
    s[11] = j1(9);
    s[12] = j1(10);
    let near =
        -((a[11] + a[14]) * j.j1km1r + (b[11] + b[14]) * j.j1k0r + (c[11] + c[14]) * j.j1k1r);
    s[13] = near + a[11] * j.j0k0 + b[11] * j.j0k1 + c[11] * j.j0k2;
    s[14] = near + a[14] * j.j0k0 + b[14] * j.j0k1 + c[14] * j.j0k2;
    // The sums sample at (i + OFFSET) dk, which exceeds the integral of an
    // integrand f by (1/2 - OFFSET) dk f(0) (Euler-Maclaurin). The
    // kernels' integrands tend to zero there (RHF's and THF's,
    // +-(g11 - g14) / 2, as R and T are alike at k = 0), but not those of
    // a trend of form 2 for g11 and g14, or of form 1 for ZVF (d): the
    // sums of kernel less trend subtract that much too much of the trend,
    // which this adds back
    let end = (0.5 - OFFSET) * dk;
    s[10] += end * t.d;
    s[13] += end * 0.5 * (a[11] - a[14]);
    s[14] -= end * 0.5 * (a[11] - a[14]);
    s
}

/// One term of `wvint` (`wwint`, the Bessel branch) added to the sums.
fn accumulate(s: &mut Sums, g: &[C; 15], k: f64, dk: f64, r: f64, j0: f64, j1: f64) {
    let t = k * r;
    let j2 = if t == 0.0 { 0.0 } else { 2.0 * j1 / t - j0 };
    let kg = |i: usize| g[i] * k * dk;
    s[0] += kg(0) * j0;
    s[1] += kg(1) * j1;
    s[2] += kg(2) * j1;
    let gds = (g[3] + g[12]) * dk;
    let near = if r <= RLIM {
        -(gds * 0.5) * k
    } else {
        -(gds * j1) / r
    };
    s[3] += kg(3) * j0;
    s[3] += near;
    s[4] += kg(12) * j0;
    s[4] += near;
    s[5] += kg(4) * j2;
    let gss = (g[5] + g[13]) * dk;
    let near = if r <= RLIM {
        ZERO
    } else {
        -2.0 * (gss * j2) / r
    };
    s[6] += kg(5) * j1;
    s[6] += near;
    s[7] += kg(13) * j1;
    s[7] += near;
    s[8] += kg(6) * j0;
    s[9] += kg(7) * j1;
    s[10] += kg(8) * j0;
    s[11] += kg(9) * j1;
    s[12] += kg(10) * j1;
    let ghf = (g[11] + g[14]) * dk;
    let near = if r <= RLIM {
        -(ghf * 0.5)
    } else {
        -(ghf * j1) / (r * k)
    };
    s[13] += g[11] * dk * j0;
    s[13] += near;
    s[14] += g[14] * dk * j0;
    s[14] += near;
}

/// The spectra of every (pair, distance) at frequency index `ii` (1-based,
/// f = (ii - 1) df, the zero frequency replaced by 0.01 df), before the
/// time shift: `[pair][distance]` sums in output order.
/// The complex frequency of index `ii` (1-based; DC at 0.01 df).
fn complex_frequency(plan: &Plan, ii: usize) -> (f64, C) {
    let mut freq = (ii - 1) as f64 * plan.df;
    if freq < plan.df {
        freq = 0.01 * plan.df;
    }
    let omega = 2.0 * PI * freq;
    (omega, C::new(omega, -plan.att.alpha))
}

/// hspec96's `wvlimit` for one pair at one frequency: the wavenumbers of
/// the trend fit, the number of wavenumbers summed, and whether the cap
/// ended the sum.
fn limits(plan: &Plan, pm: &PairModel, omega: f64, om: C) -> (f64, f64, usize, bool) {
    let wvfu = 2.0 * PI * plan.fu / plan.vmin;
    let wvbm = omega / plan.vmin;
    let depth = pm.z;
    // hspec96 integrates to 5 / max(depth, average layer thickness), a
    // proxy for the reflections, which decay as exp(-k reflector): a nearer
    // reflector needs larger wavenumbers
    let deep = if plan.cap_wavenumbers {
        plan.deep.min(pm.reflector)
    } else {
        plan.deep
    };
    let dpth = if depth < deep { deep } else { depth };
    let wvmm = 5.0 / dpth + plan.xfac * wvbm;
    // beyond k = KCAP |omega| / vmin the propagators lose their precision
    // (gam = 2 (beta k / omega)^2 cancels in its square): a pair close in
    // depth is summed as one at the same depth. The kernels of a pair z
    // apart decay as exp(-k z), and so does that loss: the cap rises by
    // exp(k z / 4) (at most e^2), since the loss grows as k^4 (PORTING.md)
    let kp = KCAP * om.norm() / plan.vmin;
    let kp = kp * (0.25 * (kp * depth).min(8.0)).exp();
    let capped = plan.cap_wavenumbers && wvmm > kp;
    let (wave1, wave2, m, at_cap) = if wvmm * depth > 5.0 && !capped {
        (6.0 / depth, 2.5 / depth, wvmm / plan.dk, false)
    } else {
        let (mut w1, mut w2) = (20.0 * wvfu, 5.0 * wvfu);
        let mut at_cap = false;
        if plan.cap_wavenumbers && w1 > kp {
            w1 = kp;
            w2 = kp / 4.0;
            at_cap = true;
        }
        if w1 * depth > 5.0 {
            w1 = 6.0 / depth;
            w2 = 5.0 / dpth + 4.0 * wvbm;
            at_cap = false;
        }
        (w1, w2, w2 / plan.dk, at_cap)
    };
    // (a float beyond usize saturates; the caller refuses such work)
    (wave1, wave2, (m as usize).max(1), at_cap)
}

/// Whether the cap ends the sum of a pair at the lowest frequency below the
/// wavenumbers its static displacement needs: 10 over the path of its
/// nearest reflection that is longer than the direct path, and, with a
/// reflector on the way (as for a pair on a free surface), 5 over the
/// nearest distance (and at most 5 / z). The trend, fitted below the
/// reflection's decay, then takes part of it in, and what of the trend is
/// integrated beyond the sum's end is not corrected; at the surface, the
/// kernels beyond it do not follow the trend. Against closed forms of a
/// Poisson half-space (`tests/free_surface.rs`) the statics of flagged
/// stores were 14 % to several times off, of the others within 1.3 %
/// (PORTING.md 16).
pub(crate) fn cap_limited(plan: &Plan, pm: &PairModel) -> bool {
    let (omega, om) = complex_frequency(plan, 1);
    let (_, _, m, at_cap) = limits(plan, pm, omega, om);
    if !at_cap {
        return false;
    }
    let mut need = 10.0 / pm.longer_reflector;
    let nearest = plan
        .distances
        .iter()
        .copied()
        .filter(|&r| r > 0.0)
        .fold(f64::INFINITY, f64::min);
    if pm.on_reflector {
        need = need.max((5.0 / nearest).min(5.0 / pm.z));
    }
    (m as f64) * plan.dk < need
}

/// The kernel evaluations of all frequencies up to `n2`, an estimate of
/// the work.
pub(crate) fn work(plan: &Plan, n2: usize) -> f64 {
    (1..=n2)
        .map(|ii| {
            let (omega, om) = complex_frequency(plan, ii);
            plan.pairs
                .iter()
                .map(|pm| limits(plan, pm, omega, om).2 as f64)
                .sum::<f64>()
        })
        .sum()
}

pub(crate) fn frequency(plan: &Plan, ii: usize) -> Vec<Sums> {
    let (omega, om) = complex_frequency(plan, ii);
    let dk = plan.dk;
    let mut scratch = Scratch::default();
    let pairs: Vec<Pair> = plan
        .pairs
        .iter()
        .map(|p| Pair {
            layers: &p.layers,
            ls: p.ls,
            lr: p.lr,
        })
        .collect();
    // wvlimit: the number of wavenumbers and the trend of each pair
    let mut mk = Vec::with_capacity(pairs.len());
    let mut trends: Vec<Option<Trend>> = Vec::with_capacity(pairs.len());
    for (pm, pair) in plan.pairs.iter().zip(&pairs) {
        let depth = pm.z;
        let (wave1, wave2, m, _) = limits(plan, pm, omega, om);
        let wv = (m as f64 - 1.0) * dk + OFFSET * dk;
        let trend = (wv <= wave1).then(|| {
            let g1 = kernel(pair, wave1, om, &plan.att, plan.bounds, &mut scratch);
            let g2 = kernel(pair, wave2, om, &plan.att, plan.bounds, &mut scratch);
            let fit = if plan.one_depth_trends {
                &ONE_DEPTH_FIT
            } else {
                &FIT
            };
            solu(&g1, &g2, wave1, wave2, depth, fit)
        });
        mk.push(m);
        trends.push(trend);
    }
    let nk = mk.iter().copied().max().unwrap_or(0);
    let nd = plan.distances.len();
    let mut sums: Vec<Sums> = Vec::with_capacity(pairs.len() * nd);
    for (pm, trend) in plan.pairs.iter().zip(&trends) {
        for &r in plan.distances {
            sums.push(match trend {
                Some(t) => initial(t, &setup(r, pm.z), r, dk),
                None => [ZERO; 15],
            });
        }
    }
    let mut g = vec![[ZERO; 15]; pairs.len()];
    for ik in (1..=nk).rev() {
        let k = (ik as f64 - 1.0) * dk + OFFSET * dk;
        for (p, pair) in pairs.iter().enumerate() {
            if ik > mk[p] {
                continue;
            }
            g[p] = kernel(pair, k, om, &plan.att, plan.bounds, &mut scratch);
            if let Some(t) = &trends[p] {
                let ex = (-k * plan.pairs[p].z).exp();
                for (j, v) in g[p].iter_mut().enumerate() {
                    *v -= ex * t.at(j, k);
                }
            }
        }
        for (d, &r) in plan.distances.iter().enumerate() {
            let (j0, j1) = j0_j1(k * r);
            for p in 0..pairs.len() {
                if ik <= mk[p] {
                    accumulate(&mut sums[p * nd + d], &g[p], k, dk, r, j0, j1);
                }
            }
        }
    }
    // the sign of the k J(-1) terms (`smmflp`)
    for s in &mut sums {
        for i in [1, 9, 11] {
            s[i] = -s[i];
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_integrals_at_zero_distance() {
        for z in [0.0, 2.0] {
            let j = setup(0.0, z);
            assert_eq!(j.j1k1, 0.0);
            assert_eq!(j.j2k0, 0.0);
            assert!(j.j1km1r > 0.0 && j.j1k0r > 0.0);
        }
        // int_0^inf exp(-k z) J0(k r) dk = 1/sqrt(r^2 + z^2)
        let j = setup(3.0, 4.0);
        assert!((j.j0k0 - 0.2).abs() < 1e-15);
    }

    #[test]
    fn trend_fit_reproduces_its_points() {
        let y1 = [C::new(1.0, 0.5); 15];
        let y2 = [C::new(0.3, -0.2); 15];
        let (x1, x2, h) = (2.0, 1.0, 0.5);
        for fit in [&FIT, &ONE_DEPTH_FIT] {
            let t = solu(&y1, &y2, x1, x2, h, fit);
            for j in 0..15 {
                for (x, y) in [(x1, y1[j]), (x2, y2[j])] {
                    let v = (-x * h).exp() * t.at(j, x);
                    assert!((v - y).norm() < 1e-12);
                }
            }
        }
    }

    /// Trends whose ZVF, RHF and THF integrands are not zero at k = 0 (of
    /// forms 1 and 2): their samples, summed as the kernels are, cancel
    /// their analytic integrals (without the end terms, by 0.28 dk of each
    /// integrand at 0).
    #[test]
    fn trend_samples_cancel_the_trend_from_zero_wavenumber() {
        let mut t = Trend {
            a: [ZERO; 15],
            b: [ZERO; 15],
            c: [ZERO; 15],
            d: C::new(0.7, 0.0),
        };
        t.a[11] = C::new(1.0, 0.0);
        t.a[14] = C::new(-1.5, 0.0);
        let (z, dk) = (1.0, 0.01);
        let mut s = initial(&t, &setup(0.0, z), 0.0, dk);
        // the integrals: d / z, and (a11 - a14) / (2 z) and its negative
        let end = (0.5 - OFFSET) * dk;
        assert!((s[10].re - 0.7 * (1.0 + end)).abs() < 1e-12);
        assert!((s[13].re - 1.25 * (1.0 + end)).abs() < 1e-12);
        for i in 0..5000 {
            let k = (i as f64 + OFFSET) * dk;
            let g: [C; 15] = std::array::from_fn(|j| -(-k * z).exp() * t.at(j, k));
            accumulate(&mut s, &g, k, dk, 0.0, 1.0, 0.0);
        }
        for i in [10, 13, 14] {
            assert!(s[i].norm() < 1e-5, "{i}: {}", s[i]);
        }
    }

    #[test]
    fn near_field_terms_at_zero_distance() {
        let g = [C::new(1.0, 0.0); 15];
        let mut s = [ZERO; 15];
        accumulate(&mut s, &g, 2.0, 0.1, 0.0, 1.0, 0.0);
        assert!((s[3] - C::new(0.2 * 1.0 + -0.1 * 2.0, 0.0)).norm() < 1e-15);
        assert_eq!(s[6], ZERO);
        assert!((s[13] - C::new(0.1 - 0.1, 0.0)).norm() < 1e-15);
    }
}
