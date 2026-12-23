//! numpy's complex division (Smith's algorithm).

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divides_by_the_larger_part() {
        let a = C::new(1.0, 2.0);
        for (b, want) in [
            (C::new(3.0, -4.0), C::new(-0.2, 0.4)),
            (C::new(4.0, 3.0), C::new(0.4, 0.2)),
        ] {
            let q = a.div(b);
            assert!((q.re - want.re).abs() < 1e-15 && (q.im - want.im).abs() < 1e-15);
        }
        assert!(a.div(C::new(0.0, 0.0)).re.is_infinite());
    }
}
