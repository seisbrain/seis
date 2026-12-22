//! The period equations of Love and Rayleigh waves in a stack of layers:
//! Haskell's 2×2 matrices of SH waves (`dltar1`) and Dunkin's 5×5 compound
//! matrices of P-SV waves (`dltar4`, `var`, `dnka` of `srfdis96.f`).
//!
//! A row vector is carried from the half-space up to the surface; its
//! product with a vector that says what the surface is vanishes at a mode.
//! Lengths are in units of 1/wavenumber, so that the wavenumber is 1 and
//! ω² is c² (the originals carry both).
//!
//! The same vectors say how many modes are slower than the velocity they
//! were computed for; see [`Waves::negatives`].

use std::f64::consts::PI;

use crate::jet::Number;

/// One layer in km, km/s and g/cm³.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Layer<T> {
    /// P velocity.
    pub a: T,
    /// S velocity (0 in water).
    pub b: T,
    /// Density.
    pub rho: T,
    /// Thickness (not used in the half-space).
    pub d: T,
}

impl<T: Copy> Layer<T> {
    /// `f` of each property.
    pub fn map<S>(&self, f: impl Fn(T) -> S) -> Layer<S> {
        Layer {
            a: f(self.a),
            b: f(self.b),
            rho: f(self.rho),
            d: f(self.d),
        }
    }
}

/// Where the period equation is evaluated.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Point<T> {
    /// Phase velocity in km/s.
    pub c: T,
    /// Angular frequency in rad/s.
    pub omega: T,
}

impl<T: Number> Point<T> {
    /// 1 - (c/v)²: the square of the vertical decay of a wave of velocity
    /// `v`, negative where it oscillates.
    fn decay2(&self, v: T) -> T {
        let r = self.c * v.recip();
        T::constant(1.0) - r * r
    }

    /// The thickness `d` in units of 1/wavenumber.
    fn thickness(&self, d: T) -> T {
        self.omega * d * self.c.recip()
    }
}

/// The layers above the half-space from the surface down, and the
/// half-space.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stack {
    /// The water on top, if any.
    pub water: Option<Layer<f64>>,
    pub solid: Vec<Layer<f64>>,
    pub halfspace: Layer<f64>,
}

/// cosh √u and sinh √u / √u, both times e^-p, and p: the real part of √u.
/// (Of negative `u` they are cos √-u and sin √-u / √-u, and p is 0.)
///
/// The factor is one number: it has no derivatives, and none are needed,
/// because it multiplies a function that is 0 where they are taken.
fn cosh_sinhc<T: Number>(u: T) -> (T, T, f64) {
    let x = u.value();
    let r = x.abs().sqrt();
    let (cosh, sinh, p) = if x > 0.0 {
        let e = (-2.0 * r).exp();
        (0.5 * (1.0 + e), 0.5 * (1.0 - e), r)
    } else {
        (r.cos(), r.sin(), 0.0)
    };
    // sinhc and its two derivatives: near 0 from the series of u^k/(2k+1)!
    let [s, s1, s2] = if r < 1.0 {
        let mut sum = [0.0; 3];
        for k in (0..10).rev() {
            let n = k as f64;
            let next = 1.0 / ((2.0 * n + 2.0) * (2.0 * n + 3.0));
            // Horner's rule for f = 1 + x next f, and its derivatives
            sum = [
                1.0 + x * next * sum[0],
                next * (sum[0] + x * sum[1]),
                next * (2.0 * sum[1] + x * sum[2]),
            ];
        }
        sum.map(|v| v * (-p).exp())
    } else {
        let s = sinh / r;
        let s1 = (cosh - s) / (2.0 * x);
        [s, s1, (0.5 * s - 3.0 * s1) / (2.0 * x)]
    };
    (
        u.chain(cosh, || [0.5 * s, 0.5 * s1]),
        u.chain(s, || [s1, s2]),
        p,
    )
}

/// The product of a row vector and a matrix.
pub(crate) fn row_times<T: Number, const N: usize>(e: &[T; N], m: &[[T; N]; N]) -> [T; N] {
    std::array::from_fn(|j| dot(e, &std::array::from_fn(|i| m[i][j])))
}

/// The scalar product of two vectors.
pub(crate) fn dot<T: Number, const N: usize>(a: &[T; N], b: &[T; N]) -> T {
    (1..N).fold(a[0] * b[0], |sum, i| sum + a[i] * b[i])
}

/// `v` divided by its largest value, and the logarithm of that value.
pub(crate) fn normalize<T: Number, const N: usize>(v: [T; N]) -> ([T; N], f64) {
    let largest = v.iter().map(|x| x.value().abs()).fold(0.0, f64::max);
    if largest > 0.0 {
        (v.map(|x| x * (1.0 / largest)), largest.ln())
    } else {
        (v, 0.0)
    }
}

/// The equations of one kind of wave, with vectors of `N` values.
pub(crate) trait Waves<const N: usize> {
    /// The row vector at the top of the half-space.
    fn halfspace<T: Number>(at: &Point<T>, l: &Layer<T>) -> [T; N];

    /// The matrix of a layer, times e^-x, and x.
    fn layer<T: Number>(at: &Point<T>, l: &Layer<T>) -> ([[T; N]; N], f64);

    /// The vector of the surface: free, or under water.
    fn surface<T: Number>(at: &Point<T>, water: Option<&Layer<T>>) -> [T; N];

    /// Where the count of modes changes. The stiffness of the layers on
    /// either side of an interface sums to a matrix with as many negative
    /// eigenvalues as this returns, `below` and `above` being the row
    /// vectors under and over the upper layer, of matrix `m`. Summed over
    /// the interfaces and the surface they are the number of modes slower
    /// than the velocity (Wittrick and Williams, 1971), if no layer is as
    /// thick as half a vertical wavelength of its S wave: thinner layers
    /// can't oscillate with both faces held.
    fn negatives(below: &[f64; N], m: &[[f64; N]; N], above: &[f64; N]) -> usize;

    /// The same at the surface, `g` being its vector and `e` the row
    /// vector there, with the modes of the water over a held bottom.
    fn surface_negatives(
        at: &Point<f64>,
        water: Option<&Layer<f64>>,
        e: &[f64; N],
        g: &[f64; N],
    ) -> usize;
}

/// SH waves: the row vector holds traction and displacement.
pub(crate) struct Love;

impl Waves<2> for Love {
    fn halfspace<T: Number>(at: &Point<T>, l: &Layer<T>) -> [T; 2] {
        let rb = at.decay2(l.b).sqrt();
        [l.rho * l.b * l.b * rb, T::constant(1.0)]
    }

    fn layer<T: Number>(at: &Point<T>, l: &Layer<T>) -> ([[T; 2]; 2], f64) {
        let (sb, d) = (at.decay2(l.b), at.thickness(l.d));
        let mu = l.rho * l.b * l.b;
        let (cosq, sinhc, q) = cosh_sinhc(sb * d * d);
        let y = d * sinhc;
        ([[cosq, y * mu.recip()], [mu * sb * y, cosq]], q)
    }

    fn surface<T: Number>(_: &Point<T>, _: Option<&Layer<T>>) -> [T; 2] {
        // no SH wave enters the water
        [T::constant(1.0), T::constant(0.0)]
    }

    fn negatives(below: &[f64; 2], _: &[[f64; 2]; 2], above: &[f64; 2]) -> usize {
        usize::from(above[1] * below[1] < 0.0)
    }

    fn surface_negatives(
        _: &Point<f64>,
        _: Option<&Layer<f64>>,
        e: &[f64; 2],
        _: &[f64; 2],
    ) -> usize {
        usize::from(e[0] * e[1] < 0.0)
    }
}

/// P-SV waves: the row vector holds the 2×2 minors of the tractions and
/// displacements of the two waves that decay downward.
pub(crate) struct Rayleigh;

/// The negative eigenvalues of a symmetric 2×2 matrix.
fn negatives2(negative_determinant: bool, trace: f64) -> usize {
    if negative_determinant {
        1
    } else if trace < 0.0 {
        2
    } else {
        0
    }
}

impl Waves<5> for Rayleigh {
    fn halfspace<T: Number>(at: &Point<T>, l: &Layer<T>) -> [T; 5] {
        let one = T::constant(1.0);
        let (ra, rb) = (at.decay2(l.a).sqrt(), at.decay2(l.b).sqrt());
        let (gam, kappa) = (gamma(at, l), kappa(l));
        // 1 - ra rb, which is about 1 / gam where the wave is slow
        let slow = gam.recip() * 2.0;
        let r = slow * (one + kappa - slow * kappa) * (one + ra * rb).recip();
        [
            l.rho * l.rho * (one - gam * 2.0 + gam * gam * r),
            -(l.rho * ra),
            l.rho * (gam * r - one),
            l.rho * rb,
            r,
        ]
    }

    /// The matrix of `dnka` in other terms. Its elements are sums of terms
    /// in gam⁴ that all but cancel where the wave is slower than the
    /// layer's S waves: gam is then large. Here two differences, `f` and
    /// `g`, take up what cancels, and are computed without it.
    fn layer<T: Number>(at: &Point<T>, l: &Layer<T>) -> ([[T; 5]; 5], f64) {
        let one = T::constant(1.0);
        let d = at.thickness(l.d);
        let (sa, sb) = (at.decay2(l.a), at.decay2(l.b));
        let (gam, kappa) = (gamma(at, l), kappa(l));
        let igam = gam.recip();
        let (cosp, wd, p) = cosh_sinhc(sa * d * d);
        let (cosq, yd, q) = cosh_sinhc(sb * d * d);
        // `var`: w is sinh p / ra, and y the same of q
        let (w, y) = (d * wd, d * yd);
        let exponent = p + q;
        let a0 = T::constant((-exponent).exp());
        let (cpcq, cpy, cqw, wy) = (cosp * cosq, cosp * y, cosq * w, w * y);

        // f = (ra² + rb²) wy - 2 (cosh p cosh q - 1) and g = cpy - cqw
        let (f, g) = if sb.value() > 0.5 {
            let (ra, rb) = (sa.sqrt(), sb.sqrt());
            let sum = ra + rb;
            let squares = (one - kappa) * igam * 2.0; // ra² - rb²
            let difference = squares * sum.recip();
            let sinhc = |x: T| {
                let (_, sinhc, e) = cosh_sinhc(x * x);
                (sinhc, e)
            };
            let scaled = |(y, e): (T, f64)| y * (e - exponent).exp();
            let of_sum = scaled(sinhc(sum * d));
            let of_difference = scaled(sinhc(difference * d));
            let (half, e) = sinhc(difference * d * 0.5);
            let of_half = scaled((half * half, 2.0 * e));
            (
                difference * difference * (wy - d * d * of_half),
                squares * d * (of_sum - of_difference) * (ra * rb).recip() * 0.5,
            )
        } else {
            // cosh x - 1 as sinh² x / (cosh x + 1), which keeps the digits
            // of a thin layer
            let less_one = |u: T, cosh: T, sinhc: T, x: f64| {
                let one = T::constant((-x).exp());
                if cosh.value() > 0.0 {
                    u * sinhc * sinhc * (cosh + one).recip()
                } else {
                    cosh - one
                }
            };
            let p_less = less_one(sa * d * d, cosp, wd, p);
            let q_less = less_one(sb * d * d, cosq, yd, q);
            let cpcq_less = p_less * cosq + q_less * (-p).exp();
            ((sa + sb) * wy - cpcq_less * 2.0, cpy - cqw)
        };

        let gamm1 = gam - one;
        let (gm1sq, gmgm1) = (gamm1 * gamm1, gam * gamm1);
        let big = gam * (one - kappa) * 2.0 - one; // gamm1² - gam² ra²
        let small = one - kappa * 2.0; // gam ra² - gamm1
        let rho = l.rho;
        let irho = rho.recip();
        let less = gmgm1 * f - small * wy;
        let c11 = cpcq - less;
        let c12 = (g + igam * kappa * cqw * 2.0) * irho;
        let c13 = -((gam - T::constant(0.5)) * f + (kappa * 3.0 - one) * igam * wy) * irho;
        let c14 = (g - igam * cpy * 2.0) * irho;
        let c15 = -(f + igam * igam * kappa * wy * 4.0) * irho * irho;
        let c21 = (gm1sq * g - cpy) * rho;
        let c23 = gamm1 * g - cpy;
        let c41 = (gm1sq * g - big * cqw) * rho;
        let c43 = gamm1 * g - small * cqw;
        let c51 = (big * wy - gmgm1 * gmgm1 * f) * rho * rho;
        let c53 = ((gam * (one - kappa) - kappa) * wy - gmgm1 * (gam - T::constant(0.5)) * f) * rho;
        let c33 = a0 + less * 2.0;
        (
            [
                [c11, c12, c13, c14, c15],
                [c21, cpcq, c23, -(sb * wy), c14],
                [c53 * -2.0, c43 * -2.0, c33, c23 * -2.0, c13 * -2.0],
                [c41, -(sa * wy), c43, cpcq, c12],
                [c51, c41, c53, c21, c11],
            ],
            exponent,
        )
    }

    fn surface<T: Number>(at: &Point<T>, water: Option<&Layer<T>>) -> [T; 5] {
        let zero = T::constant(0.0);
        let Some(l) = water else {
            return [T::constant(1.0), zero, zero, zero, zero];
        };
        let d = at.thickness(l.d);
        let (cosp, wd, _) = cosh_sinhc(at.decay2(l.a) * d * d);
        [cosp, -(l.rho * d * wd), zero, zero, zero]
    }

    fn negatives(below: &[f64; 5], m: &[[f64; 5]; 5], above: &[f64; 5]) -> usize {
        // the stiffness is [[-e2, e3], [e3, e4]] / e5 below, and the
        // layer's [[-m12, -m13], [-m13, m14]] / m15, each times ω²
        let [_, m12, _, m14, m15] = m[0];
        let trace = (m14 - m12) / m15 + (below[3] - below[1]) / below[4];
        negatives2(above[4] * below[4] < 0.0, trace)
    }

    fn surface_negatives(
        at: &Point<f64>,
        water: Option<&Layer<f64>>,
        e: &[f64; 5],
        g: &[f64; 5],
    ) -> usize {
        // water adds g2 / g1 (times ω²) to the vertical stiffness
        let trace = (e[3] - e[1]) / e[4] + g[1] / g[0];
        // and between a free and a held face it has a mode at each odd
        // number of quarter wavelengths
        let held = water.map_or(0.0, |l| (half_waves(at, l.a, l.d) + 0.5).floor());
        held as usize + negatives2(dot(e, g) * g[0] * e[4] > 0.0, trace)
    }
}

/// `gam` = 2 (β/c)².
fn gamma<T: Number>(at: &Point<T>, l: &Layer<T>) -> T {
    let r = l.b * at.c.recip();
    r * r * 2.0
}

/// (β/α)².
fn kappa<T: Number>(l: &Layer<T>) -> T {
    let r = l.b * l.a.recip();
    r * r
}

/// How often half a vertical wavelength of a wave of velocity `v` fits in
/// `d` at the phase velocity `c`: 0 if the wave doesn't oscillate.
pub(crate) fn half_waves(at: &Point<f64>, v: f64, d: f64) -> f64 {
    at.thickness(d) * (-at.decay2(v)).max(0.0).sqrt() / PI
}

/// The number of modes slower than `c`, and a function of `c` that is 0 at
/// each mode and changes its sign there.
pub(crate) fn count<W: Waves<N>, const N: usize>(
    stack: &Stack,
    omega: f64,
    c: f64,
) -> (usize, f64) {
    let at = Point { c, omega };
    let mut e = W::halfspace(&at, &stack.halfspace);
    let mut n = 0;
    for l in stack.solid.iter().rev() {
        let pieces = half_waves(&at, l.b, l.d).floor() + 1.0;
        let (m, _) = W::layer(
            &at,
            &Layer {
                d: l.d / pieces,
                ..*l
            },
        );
        for _ in 0..pieces as usize {
            let above = normalize(row_times(&e, &m)).0;
            n += W::negatives(&e, &m, &above);
            e = above;
        }
    }
    let g = W::surface(&at, stack.water.as_ref());
    n += W::surface_negatives(&at, stack.water.as_ref(), &e, &g);
    (n, dot(&e, &g))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The vector of the half-space and the matrix of a layer, times
    /// e^-x, in the terms of `dltar4`, `var` and `dnka`.
    fn original(at: &Point<f64>, l: &Layer<f64>) -> ([f64; 5], [[f64; 5]; 5]) {
        let d = at.thickness(l.d);
        let (sa, sb) = (at.decay2(l.a), at.decay2(l.b));
        let (cosp, wd, p) = cosh_sinhc(sa * d * d);
        let (cosq, yd, q) = cosh_sinhc(sb * d * d);
        let (w, y) = (d * wd, d * yd);
        let (x, z) = (sa * w, sb * y);
        let a0 = (-p - q).exp();
        let (cpcq, cpy, cpz) = (cosp * cosq, cosp * y, cosp * z);
        let (cqw, cqx) = (cosq * w, cosq * x);
        let (xy, xz, wy, wz) = (x * y, x * z, w * y, w * z);
        let (rho, gam) = (l.rho, gamma(at, l));
        let gamm1 = gam - 1.0;
        let (gam2, gm1sq, gmgm1) = (gam * gam, gamm1 * gamm1, gam * gamm1);
        let twgm1 = gam + gamm1;
        let a0pq = a0 - cpcq;
        let c11 = cpcq - 2.0 * gmgm1 * a0pq - gam2 * xz - gm1sq * wy;
        let c12 = (cpy - cqx) / rho;
        let c13 = -(twgm1 * a0pq + gam * xz + gamm1 * wy) / rho;
        let c14 = (cpz - cqw) / rho;
        let c15 = -(2.0 * a0pq + xz + wy) / (rho * rho);
        let c21 = (gam2 * cpz - gm1sq * cqw) * rho;
        let c23 = gam * cpz - gamm1 * cqw;
        let c41 = (gm1sq * cpy - gam2 * cqx) * rho;
        let c43 = gamm1 * cpy - gam * cqx;
        let c51 = -(2.0 * gam2 * gm1sq * a0pq + gam2 * gam2 * xz + gm1sq * gm1sq * wy) * rho * rho;
        let c53 = -(gmgm1 * twgm1 * a0pq + gam * gam2 * xz + gamm1 * gm1sq * wy) * rho;
        let c33 = a0 + 2.0 * (cpcq - c11);
        let (ra, rb) = (sa.sqrt(), sb.sqrt());
        (
            [
                rho * rho * (gm1sq - gam2 * ra * rb),
                -rho * ra,
                rho * (gamm1 - gam * ra * rb),
                rho * rb,
                1.0 - ra * rb,
            ],
            [
                [c11, c12, c13, c14, c15],
                [c21, cpcq, c23, -wz, c14],
                [-2.0 * c53, -2.0 * c43, c33, -2.0 * c23, -2.0 * c13],
                [c41, -xy, c43, cpcq, c12],
                [c51, c41, c53, c21, c11],
            ],
        )
    }

    proptest! {
        /// Where the original's terms don't cancel much, it's the same
        /// matrix.
        #[test]
        fn the_matrix_is_that_of_the_original(
            b in 0.4f64..4.0, ratio in 1.45f64..3.0, rho in 1.0f64..3.5, d in 0.1f64..20.0,
            omega in 0.1f64..10.0,
        ) {
            let l = Layer { a: b * ratio, b, rho, d };
            let at = Point { c: 1.0, omega };
            let (e, m) = original(&at, &l);
            let (ours, _) = Rayleigh::layer(&at, &l);
            let size = |v: &[f64]| v.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let largest = size(m.as_flattened());
            for (x, y) in ours.as_flattened().iter().zip(m.as_flattened()) {
                prop_assert!((x - y).abs() < 1e-9 * largest, "{} {}", x, y);
            }
            if b > 1.0 {
                for (x, y) in Rayleigh::halfspace(&at, &l).iter().zip(e) {
                    prop_assert!((x - y).abs() < 1e-11 * size(&e), "{} {}", x, y);
                }
            }
        }
    }
}
