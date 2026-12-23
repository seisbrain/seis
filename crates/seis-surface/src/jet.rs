//! Numbers that carry derivatives, so that the period equation is written
//! once: with `f64` for its roots, with [`Jet`] for its derivatives.

use std::array::from_fn;
use std::ops::{Add, Mul, Neg, Sub};

/// What the period equation needs of a number.
pub(crate) trait Number:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + Neg<Output = Self>
{
    /// A number that depends on nothing.
    fn constant(x: f64) -> Self;

    /// The number without its derivatives.
    fn value(self) -> f64;

    /// A function of this number: its value `f`, and its first and second
    /// derivatives, which `df` gives if they are needed.
    fn chain(self, f: f64, df: impl FnOnce() -> [f64; 2]) -> Self;

    fn sqrt(self) -> Self {
        let r = self.value().sqrt();
        self.chain(r, || [0.5 / r, -0.25 / (r * r * r)])
    }

    fn recip(self) -> Self {
        let r = 1.0 / self.value();
        self.chain(r, || [-r * r, 2.0 * r * r * r])
    }
}

impl Number for f64 {
    fn constant(x: f64) -> Self {
        x
    }

    fn value(self) -> f64 {
        self
    }

    fn chain(self, f: f64, _: impl FnOnce() -> [f64; 2]) -> Self {
        f
    }
}

/// A value with its derivatives to `t` and to each of `P` variables `p`,
/// and the mixed second derivatives `tp` of the first `M` of them: of all,
/// or none where they are not needed. A derivative has the same bits for any
/// `P` and `M`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Jet<const P: usize = 1, const M: usize = P> {
    pub v: f64,
    pub t: f64,
    pub p: [f64; P],
    pub tp: [f64; M],
}

impl<const P: usize, const M: usize> Jet<P, M> {
    /// The number, held fixed as each of `Q` variables `p` changes.
    pub fn without_p<const Q: usize>(self) -> Jet<Q> {
        Jet {
            v: self.v,
            t: self.t,
            p: [0.0; Q],
            tp: [0.0; Q],
        }
    }
}

impl<const P: usize, const M: usize> Add for Jet<P, M> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Jet {
            v: self.v + b.v,
            t: self.t + b.t,
            p: from_fn(|i| self.p[i] + b.p[i]),
            tp: from_fn(|i| self.tp[i] + b.tp[i]),
        }
    }
}

impl<const P: usize, const M: usize> Neg for Jet<P, M> {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.0
    }
}

impl<const P: usize, const M: usize> Sub for Jet<P, M> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}

impl<const P: usize, const M: usize> Mul<f64> for Jet<P, M> {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Jet {
            v: self.v * b,
            t: self.t * b,
            p: self.p.map(|p| p * b),
            tp: self.tp.map(|tp| tp * b),
        }
    }
}

impl<const P: usize, const M: usize> Mul for Jet<P, M> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Jet {
            v: self.v * b.v,
            t: self.v * b.t + self.t * b.v,
            p: from_fn(|i| self.v * b.p[i] + self.p[i] * b.v),
            tp: from_fn(|i| {
                self.v * b.tp[i] + self.t * b.p[i] + self.p[i] * b.t + self.tp[i] * b.v
            }),
        }
    }
}

impl<const P: usize, const M: usize> Number for Jet<P, M> {
    fn constant(x: f64) -> Self {
        Jet {
            v: x,
            t: 0.0,
            p: [0.0; P],
            tp: [0.0; M],
        }
    }

    fn value(self) -> f64 {
        self.v
    }

    fn chain(self, f: f64, df: impl FnOnce() -> [f64; 2]) -> Self {
        let [d1, d2] = df();
        Jet {
            v: f,
            t: d1 * self.t,
            p: self.p.map(|p| d1 * p),
            tp: from_fn(|i| d2 * self.t * self.p[i] + d1 * self.tp[i]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// f(x, y) = sqrt(x y² + 3) / x - x y, in any number.
    fn f<T: Number>(x: T, y: T) -> T {
        (x * y * y + T::constant(3.0)).sqrt() * x.recip() - x * y * 1.0
    }

    #[test]
    fn derivatives_are_those_of_differences() {
        let (x, y, h) = (1.7, 0.6, 1e-4);
        let jet: Jet = f(
            Jet {
                v: x,
                t: 1.0,
                ..Jet::constant(0.0)
            },
            Jet {
                v: y,
                p: [1.0],
                ..Jet::constant(0.0)
            },
        );
        assert_eq!(jet.v, f(x, y));
        assert_relative_eq!(
            jet.t,
            (f(x + h, y) - f(x - h, y)) / (2.0 * h),
            max_relative = 1e-7
        );
        assert_relative_eq!(
            jet.p[0],
            (f(x, y + h) - f(x, y - h)) / (2.0 * h),
            max_relative = 1e-7
        );
        let mixed =
            (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4.0 * h * h);
        assert_relative_eq!(jet.tp[0], mixed, max_relative = 1e-6);
        let fixed = jet.without_p::<1>();
        assert_eq!(
            (fixed.v, fixed.t, fixed.p, fixed.tp),
            (jet.v, jet.t, [0.0], [0.0])
        );
    }

    #[test]
    fn derivatives_have_the_same_bits_with_more_or_fewer_of_them() {
        fn jet<const P: usize, const M: usize>(v: f64, p: [f64; 2]) -> Jet<P, M> {
            Jet {
                t: 0.3,
                p: from_fn(|i| p[i]),
                ..Jet::constant(v)
            }
        }
        let both: Jet<2> = f(jet(1.7, [0.4, 0.0]), jet(0.6, [0.0, -1.1]));
        let one: Jet = f(jet(1.7, [0.4, 0.0]), jet(0.6, [0.0, -1.1]));
        let first: Jet<2, 0> = f(jet(1.7, [0.4, 0.0]), jet(0.6, [0.0, -1.1]));
        let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&[both.v, both.t, both.p[0], both.tp[0]]),
            bits(&[one.v, one.t, one.p[0], one.tp[0]])
        );
        assert_eq!(
            bits(&[both.v, both.t, both.p[0], both.p[1]]),
            bits(&[first.v, first.t, first.p[0], first.p[1]])
        );
    }
}
