//! Numbers that carry derivatives, so that the period equation is written
//! once: with `f64` for its roots, with [`Jet`] for its derivatives.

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

/// A value with its derivatives to two variables, `t` and `p`, and the
/// mixed second derivative `tp`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Jet {
    pub v: f64,
    pub t: f64,
    pub p: f64,
    pub tp: f64,
}

impl Jet {
    /// The number, held fixed as `p` changes.
    pub fn without_p(self) -> Self {
        Jet {
            p: 0.0,
            tp: 0.0,
            ..self
        }
    }
}

impl Add for Jet {
    type Output = Jet;
    fn add(self, b: Jet) -> Jet {
        Jet {
            v: self.v + b.v,
            t: self.t + b.t,
            p: self.p + b.p,
            tp: self.tp + b.tp,
        }
    }
}

impl Neg for Jet {
    type Output = Jet;
    fn neg(self) -> Jet {
        self * -1.0
    }
}

impl Sub for Jet {
    type Output = Jet;
    fn sub(self, b: Jet) -> Jet {
        self + -b
    }
}

impl Mul<f64> for Jet {
    type Output = Jet;
    fn mul(self, b: f64) -> Jet {
        Jet {
            v: self.v * b,
            t: self.t * b,
            p: self.p * b,
            tp: self.tp * b,
        }
    }
}

impl Mul for Jet {
    type Output = Jet;
    fn mul(self, b: Jet) -> Jet {
        Jet {
            v: self.v * b.v,
            t: self.v * b.t + self.t * b.v,
            p: self.v * b.p + self.p * b.v,
            tp: self.v * b.tp + self.t * b.p + self.p * b.t + self.tp * b.v,
        }
    }
}

impl Number for Jet {
    fn constant(x: f64) -> Self {
        Jet {
            v: x,
            ..Jet::default()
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
            p: d1 * self.p,
            tp: d2 * self.t * self.p + d1 * self.tp,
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
        let jet = f(
            Jet {
                v: x,
                t: 1.0,
                ..Jet::default()
            },
            Jet {
                v: y,
                p: 1.0,
                ..Jet::default()
            },
        );
        assert_eq!(jet.v, f(x, y));
        assert_relative_eq!(
            jet.t,
            (f(x + h, y) - f(x - h, y)) / (2.0 * h),
            max_relative = 1e-7
        );
        assert_relative_eq!(
            jet.p,
            (f(x, y + h) - f(x, y - h)) / (2.0 * h),
            max_relative = 1e-7
        );
        let mixed =
            (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4.0 * h * h);
        assert_relative_eq!(jet.tp, mixed, max_relative = 1e-6);
        let fixed = jet.without_p();
        assert_eq!(
            (fixed.v, fixed.t, fixed.p, fixed.tp),
            (jet.v, jet.t, 0.0, 0.0)
        );
    }
}
