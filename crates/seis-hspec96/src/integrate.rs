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

/// The largest k vs / |omega| of a layer's inertia (`kernel::aten`): an error
/// of 1/2500 beyond it, and of rounding about 1e-9 below it.
pub(crate) const STATIC_RATIO: f64 = 50.0;

/// The sum ends at `DECAY` (hspec96: 5) times the wavenumber it has to cover
/// (`limits`). Its last half fades out (PORTING.md 18), which 5 is too short
/// for.
const DECAY: f64 = 7.0;

/// The decay of the kernels at the end of the sum, in nepers, beyond which
/// no trend is subtracted: what is left there is negligible, and the trend's
/// fit would overflow.
const NO_TREND: f64 = 30.0;

/// One source-receiver depth pair on its own layered model (both depths
/// inserted as layer tops).
pub(crate) struct PairModel {
    pub layers: Vec<Layer>,
    pub ls: usize,
    pub lr: usize,
    /// |source depth - receiver depth| in km.
    pub z: f64,
    /// The vertical length (km) of the shortest path from the source to the
    /// receiver by way of an interface at neither depth, or back and forth
    /// between two reflectors at both (infinite if none).
    pub interface: f64,
    /// The same by way of a reflecting boundary at neither depth.
    pub image: f64,
    /// The vertical length (km) of the shortest path by way of any
    /// interface, one at either depth too.
    pub nearest_interface: f64,
}

/// Everything the frequency loop needs.
pub(crate) struct Plan<'a> {
    pub pairs: &'a [PairModel],
    /// Distances in km.
    pub distances: &'a [f64],
    pub dk: f64,
    pub xfac: f64,
    /// Average layer thickness of the model with every depth inserted
    /// (legacy).
    pub deep: f64,
    /// The slowest velocity (km/s).
    pub vmin: f64,
    /// The highest frequency computed (Hz).
    pub fu: f64,
    pub df: f64,
    pub att: Attenuation,
    pub bounds: (Boundary, Boundary),
    /// Reproduce hspec96: its wavenumber limits, its trends ([`FIT`]) and
    /// matrices at the frequency itself.
    pub legacy: bool,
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

/// hspec96's `wvlimit` for one pair and distance `r` (km) at one frequency: the wavenumbers of
/// the trend fit and the number of wavenumbers summed.
fn limits(plan: &Plan, pm: &PairModel, r: f64, omega: f64) -> (f64, f64, usize) {
    let wvfu = 2.0 * PI * plan.fu / plan.vmin;
    let wvbm = omega / plan.vmin;
    let depth = pm.z;
    let (wave1, wave2, end) = if plan.legacy {
        let dpth = if depth < plan.deep { plan.deep } else { depth };
        let wvmm = 5.0 / dpth + plan.xfac * wvbm;
        if wvmm * depth > 5.0 {
            // (no trend where the sum goes beyond 6 / depth)
            (6.0 / depth, 2.5 / depth, wvmm)
        } else {
            let (mut w1, mut w2) = (20.0 * wvfu, 5.0 * wvfu);
            if w1 * depth > 5.0 {
                w1 = 6.0 / depth;
                w2 = 5.0 / dpth + 4.0 * wvbm;
            }
            (w1, w2, w2)
        }
    } else {
        // Where the fade begins, at half the end, the reflections are gone,
        // exp(-k reflector); so is the inertia of the band's waves, but for
        // what the trend follows. Or the kernels are gone at the end.
        // An interface's reflections can exceed the sum (soft ground on rock);
        // a boundary's image is of the direct wave's size, and a distance
        // sees it by its slant, as far as no interface is nearer.
        let image = pm.image.hypot(r.min(pm.nearest_interface) / 2.0);
        let far = (2.0 / pm.interface.min(image)).max(wvfu);
        if far * depth < 1.0 {
            let end = DECAY * far + plan.xfac * wvbm;
            (20.0 / DECAY * end, end, end)
        } else {
            let end = DECAY / depth + plan.xfac * wvbm;
            if end * depth < NO_TREND {
                (1.2 * end, 0.5 * end, end)
            } else {
                (0.0, 0.0, end)
            }
        }
    };
    // (a float beyond usize saturates; the caller refuses such work)
    (wave1, wave2, ((end / plan.dk) as usize).max(1))
}

/// The kernel evaluations (by layer) and Bessel sums of all frequencies up
/// to `n2`, an estimate of the work.
pub(crate) fn work(plan: &Plan, n2: usize) -> f64 {
    (1..=n2)
        .map(|ii| {
            let (omega, _) = complex_frequency(plan, ii);
            let mut work = 0.0;
            for pm in plan.pairs {
                let ends = plan
                    .distances
                    .iter()
                    .map(|&r| limits(plan, pm, r, omega).2 as f64);
                let (most, all) = ends.fold((0.0f64, 0.0), |(m, a), n| (m.max(n), a + n));
                work += most * pm.layers.len() as f64 + all;
            }
            work
        })
        .sum()
}

/// The sum of a depth pair at distances that share its end and trend.
struct Part {
    pair: usize,
    distances: std::ops::Range<usize>,
    /// The number of wavenumbers summed.
    m: usize,
    trend: Option<Trend>,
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
    let nd = plan.distances.len();
    let mut parts: Vec<Part> = Vec::with_capacity(pairs.len());
    let mut sums: Vec<Sums> = Vec::with_capacity(pairs.len() * nd);
    for (p, (pm, pair)) in plan.pairs.iter().zip(&pairs).enumerate() {
        let mut last = None;
        for (d, &r) in plan.distances.iter().enumerate() {
            // wvlimit: the number of wavenumbers and the trend
            let ends = limits(plan, pm, r, omega);
            if last != Some(ends) {
                last = Some(ends);
                let (wave1, wave2, m) = ends;
                let wv = (m as f64 - 1.0) * dk + OFFSET * dk;
                let trend = (wv <= wave1).then(|| {
                    let g1 = kernel(pair, wave1, om, &plan.att, plan.bounds, &mut scratch);
                    let g2 = kernel(pair, wave2, om, &plan.att, plan.bounds, &mut scratch);
                    let fit = if plan.legacy { &FIT } else { &ONE_DEPTH_FIT };
                    solu(&g1, &g2, wave1, wave2, pm.z, fit)
                });
                parts.push(Part {
                    pair: p,
                    distances: d..d,
                    m,
                    trend,
                });
            }
            let part = parts.last_mut().expect("the first distance makes one");
            part.distances.end = d + 1;
            sums.push(match &part.trend {
                Some(t) => initial(t, &setup(r, pm.z), r, dk),
                None => [ZERO; 15],
            });
        }
    }
    let nk = parts.iter().map(|p| p.m).max().unwrap_or(0);
    let mut bessel = vec![(0.0, 0.0); nd];
    let mut done = vec![false; nd];
    for ik in (1..=nk).rev() {
        let k = (ik as f64 - 1.0) * dk + OFFSET * dk;
        done.fill(false);
        let mut current = None;
        for part in parts.iter().filter(|p| ik <= p.m) {
            // (the parts of a pair follow each other)
            let whole = match current {
                Some((p, g)) if p == part.pair => g,
                _ => kernel(
                    &pairs[part.pair],
                    k,
                    om,
                    &plan.att,
                    plan.bounds,
                    &mut scratch,
                ),
            };
            current = Some((part.pair, whole));
            let mut g = whole;
            if let Some(t) = &part.trend {
                let ex = (-k * plan.pairs[part.pair].z).exp();
                for (j, v) in g.iter_mut().enumerate() {
                    *v -= ex * t.at(j, k);
                }
            }
            // An abrupt end leaves an error of the last term's size, which
            // far from a shallow source exceeds the sum itself. The fade
            // begins beyond xfac / 2 times ω / v_min: with the default 4,
            // beyond every surface and guided wave of a half-space (below 2
            // it cuts those of the slowest layer).
            let x = ik as f64 / part.m as f64;
            if !plan.legacy && x > 0.5 {
                let fade = (PI * (x - 0.5)).cos().powi(2);
                g.iter_mut().for_each(|v| *v *= fade);
            }
            for d in part.distances.clone() {
                let r = plan.distances[d];
                if !done[d] {
                    bessel[d] = j0_j1(k * r);
                    done[d] = true;
                }
                let (j0, j1) = bessel[d];
                accumulate(&mut sums[part.pair * nd + d], &g, k, dk, r, j0, j1);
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
