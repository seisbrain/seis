//! The complex arithmetic of numpy that SciPy's filter design uses, with
//! numpy's operation order (Smith's division, ``csqrt``) so designs match.

use std::ops::{Add, Mul, Neg, Sub};

/// A complex number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct C {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C {
    /// `re + i im`.
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// A real number.
    #[must_use]
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// The complex conjugate.
    #[must_use]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// ``np.abs`` (``hypot``).
    #[must_use]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// ``np.isreal``: the imaginary part is exactly zero.
    #[must_use]
    pub fn is_real(self) -> bool {
        self.im == 0.0
    }

    /// numpy's complex division (Smith's algorithm, ``nc_quot``).
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, b: Self) -> Self {
        let (ar, ai, br, bi) = (self.re, self.im, b.re, b.im);
        let (abs_br, abs_bi) = (br.abs(), bi.abs());
        if abs_br >= abs_bi {
            if abs_br == 0.0 && abs_bi == 0.0 {
                Self::new(ar / abs_br, ai / abs_bi)
            } else {
                let rat = bi / br;
                let scl = 1.0 / (br + bi * rat);
                Self::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
            }
        } else {
            let rat = br / bi;
            let scl = 1.0 / (bi + br * rat);
            Self::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
        }
    }

    /// The principal square root (C99 ``csqrt``).
    #[must_use]
    pub fn sqrt(self) -> Self {
        let (a, b) = (self.re, self.im);
        if a == 0.0 && b == 0.0 {
            return Self::new(0.0, b);
        }
        let t = ((a.abs() + self.abs()) / 2.0).sqrt();
        if a >= 0.0 {
            Self::new(t, b / (2.0 * t))
        } else {
            Self::new(b.abs() / (2.0 * t), t.copysign(b))
        }
    }

    /// ``exp(i y)`` for a real `y` (numpy's ``cexp`` of ``0 + i y``).
    #[must_use]
    pub fn expi(y: f64) -> Self {
        Self::new(y.cos(), y.sin())
    }
}

impl Add for C {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self::new(self.re + b.re, self.im + b.im)
    }
}

impl Sub for C {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self::new(self.re - b.re, self.im - b.im)
    }
}

impl Mul for C {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self::new(
            self.re * b.re - self.im * b.im,
            self.re * b.im + self.im * b.re,
        )
    }
}

impl Neg for C {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

/// ``np.prod`` of complex values (sequential, from 1).
pub fn prod(v: &[C]) -> C {
    v.iter().fold(C::real(1.0), |acc, &x| acc * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic() {
        let a = C::new(1.0, 2.0);
        let b = C::new(3.0, -4.0);
        assert_eq!(a + b, C::new(4.0, -2.0));
        assert_eq!(a - b, C::new(-2.0, 6.0));
        assert_eq!(a * b, C::new(11.0, 2.0));
        assert_eq!(-a, C::new(-1.0, -2.0));
        let q = a.div(b);
        assert!((q.re + 0.2).abs() < 1e-15 && (q.im - 0.4).abs() < 1e-15);
        let q = a.div(C::new(0.5, 4.0));
        let back = q * C::new(0.5, 4.0);
        assert!((back.re - 1.0).abs() < 1e-15 && (back.im - 2.0).abs() < 1e-15);
        assert!(a.div(C::real(0.0)).re.is_infinite());
        assert_eq!(C::new(-4.0, 0.0).sqrt(), C::new(0.0, 2.0));
        assert_eq!(C::new(-4.0, -0.0).sqrt(), C::new(0.0, -2.0));
        assert_eq!(C::new(4.0, 0.0).sqrt(), C::new(2.0, 0.0));
        assert_eq!(C::new(0.0, 0.0).sqrt(), C::new(0.0, 0.0));
        let s = C::new(3.0, 4.0).sqrt();
        assert!((s.re - 2.0).abs() < 1e-15 && (s.im - 1.0).abs() < 1e-15);
        assert_eq!(prod(&[]), C::real(1.0));
        assert_eq!(a.conj(), C::new(1.0, -2.0));
        assert_eq!(C::new(3.0, 4.0).abs(), 5.0);
        assert!(C::real(2.0).is_real());
        assert_eq!(C::expi(0.0), C::real(1.0));
    }
}
