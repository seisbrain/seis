//! The frequency dependence of a stage without its scalar gain (its
//! "shape"), evaluated at a frequency or on a grid, and a content key that
//! lets identical shapes of different stages and responses be evaluated
//! once.

use std::f64::consts::PI;

use aseis_waveform::complex::C as NpC;

use crate::fir;
use crate::grid::Grid;
use crate::model::C;
use crate::spline::Spline;

/// FIR filters with at least this many taps are evaluated on a uniform grid
/// of at least [`CHIRP_MIN_FREQUENCIES`] by a chirp-z transform.
const CHIRP_MIN_TAPS: usize = 48;
/// See [`CHIRP_MIN_TAPS`].
const CHIRP_MIN_FREQUENCIES: usize = 1024;

/// numpy's complex division (Smith's algorithm).
#[must_use]
pub fn cdiv(a: C, b: C) -> C {
    let q = NpC::new(a.re, a.im).div(NpC::new(b.re, b.im));
    C::new(q.re, q.im)
}

/// The shape of a stage.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// `prod(s - z) / prod(s - p)` with `s = 2 pi i f` (or `i f` when
    /// `hertz`); 0 where the denominator is 0.
    Laplace {
        /// `s = i f` rather than `2 pi i f`.
        hertz: bool,
        /// The zeros.
        zeros: Vec<C>,
        /// The poles.
        poles: Vec<C>,
    },
    /// `prod(z - zero) / prod(z - pole)` with `z = exp(2 pi i f / rate)`;
    /// 0 where the denominator is 0.
    ZPlane {
        /// The input sampling rate.
        rate: f64,
        /// The zeros.
        zeros: Vec<C>,
        /// The poles.
        poles: Vec<C>,
    },
    /// `sum taps[n] exp(-i n w)`, `w = 2 pi f / rate`: zero-phase (its real
    /// part after removing the delay of the centre tap) for symmetric
    /// filters, else times `exp(2 pi i f correction)`.
    Fir {
        /// The input sampling rate.
        rate: f64,
        /// All coefficients.
        taps: Vec<f64>,
        /// Evaluate as a zero-phase filter.
        zero_phase: bool,
        /// The delay correction in seconds (0 for zero-phase filters).
        correction: f64,
    },
    /// `N(z^-1) / D(z^-1)` (ascending powers), `z = exp(2 pi i f / rate)`;
    /// 0 where the denominator is 0.
    Rational {
        /// The input sampling rate.
        rate: f64,
        /// Numerator coefficients.
        numerator: Vec<f64>,
        /// Denominator coefficients.
        denominator: Vec<f64>,
    },
    /// `N(s) / D(s)` (ascending powers), `s = 2 pi i f` (or `i f`); 0 where
    /// the denominator is 0.
    AnalogRational {
        /// `s = i f` rather than `2 pi i f`.
        hertz: bool,
        /// Numerator coefficients.
        numerator: Vec<f64>,
        /// Denominator coefficients (empty: 1).
        denominator: Vec<f64>,
    },
    /// Interpolated amplitude times `exp(i phase)`, phase in degrees.
    List {
        /// The amplitude spline.
        amplitude: Spline,
        /// The phase spline (degrees).
        phase: Spline,
    },
}

/// `num / den`, 0 where `den` is 0 (as evalresp).
fn ratio(num: C, den: C) -> C {
    if den.re == 0.0 && den.im == 0.0 {
        C::new(0.0, 0.0)
    } else {
        cdiv(num, den)
    }
}

fn roots_ratio(x: C, zeros: &[C], poles: &[C]) -> C {
    let num = zeros.iter().fold(C::new(1.0, 0.0), |acc, z| acc * (x - z));
    let den = poles.iter().fold(C::new(1.0, 0.0), |acc, p| acc * (x - p));
    ratio(num, den)
}

fn horner(coefficients: &[f64], x: C) -> C {
    coefficients
        .iter()
        .rev()
        .fold(C::new(0.0, 0.0), |acc, &c| acc * x + c)
}

/// `2 pi f / rate`, as evalresp computes the digital frequency (`rate` is
/// passed to it as the sampling interval `1 / rate`).
fn omega(f: f64, rate: f64) -> f64 {
    2.0 * PI * f * (1.0 / rate)
}

/// `exp(i a)`.
fn cis(a: f64) -> C {
    let (s, c) = a.sin_cos();
    C::new(c, s)
}

impl Shape {
    /// The shape at frequency `f` (Hz).
    #[must_use]
    pub fn at(&self, f: f64) -> C {
        match self {
            Self::Laplace {
                hertz,
                zeros,
                poles,
            } => {
                let s = C::new(0.0, if *hertz { f } else { 2.0 * PI * f });
                roots_ratio(s, zeros, poles)
            }
            Self::ZPlane { rate, zeros, poles } => roots_ratio(cis(omega(f, *rate)), zeros, poles),
            Self::Fir {
                rate,
                taps,
                zero_phase,
                correction,
            } => {
                let w = omega(f, *rate);
                let h = fir::at(taps, w);
                if *zero_phase {
                    let centre = (taps.len() - 1) as f64 / 2.0;
                    C::new((h * cis(w * centre)).re, 0.0)
                } else if *correction != 0.0 {
                    h * cis(2.0 * PI * f * correction)
                } else {
                    h
                }
            }
            Self::Rational {
                rate,
                numerator,
                denominator,
            } => {
                let w = omega(f, *rate);
                let zinv = C::new(w.cos(), -w.sin());
                ratio(horner(numerator, zinv), horner(denominator, zinv))
            }
            Self::AnalogRational {
                hertz,
                numerator,
                denominator,
            } => {
                let s = C::new(0.0, if *hertz { f } else { 2.0 * PI * f });
                let den = if denominator.is_empty() {
                    C::new(1.0, 0.0)
                } else {
                    horner(denominator, s)
                };
                ratio(horner(numerator, s), den)
            }
            Self::List { amplitude, phase } => {
                // The unwrapped phase wrapped back to [-180, 180) as ObsPy PR
                // #3803 (numpy's `%`), then np.deg2rad (f64::to_radians).
                let p = (phase.at(f) + 180.0).rem_euclid(360.0) - 180.0;
                amplitude.at(f) * cis(p.to_radians())
            }
        }
    }

    /// The shape at every frequency of `grid`.
    #[must_use]
    pub fn on(&self, grid: &Grid<'_>) -> Vec<C> {
        let f = grid.frequencies();
        if let Self::Fir {
            rate,
            taps,
            zero_phase,
            correction,
        } = self
            && let Some(step) = grid.step()
            && taps.len() >= CHIRP_MIN_TAPS
            && f.len() >= CHIRP_MIN_FREQUENCIES
            && fir::chirp_exact(taps.len(), f.len(), rate / step)
        {
            let period = rate / step;
            let mut h = fir::chirp(taps, f.len(), period);
            if *zero_phase {
                let rot = fir::rotation(f.len(), taps.len() - 1, period);
                for (z, r) in h.iter_mut().zip(rot) {
                    *z = C::new((*z * r).re, 0.0);
                }
            } else if *correction != 0.0 {
                for (z, &fk) in h.iter_mut().zip(f) {
                    *z *= cis(2.0 * PI * fk * correction);
                }
            }
            return h;
        }
        f.iter().map(|&fk| self.at(fk)).collect()
    }

    /// A key equal for equal shapes (bit patterns of every value).
    #[must_use]
    pub fn key(&self) -> Vec<u64> {
        fn push_c(k: &mut Vec<u64>, v: &[C]) {
            k.push(v.len() as u64);
            k.extend(v.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
        }
        fn push_f(k: &mut Vec<u64>, v: &[f64]) {
            k.push(v.len() as u64);
            k.extend(v.iter().map(|x| x.to_bits()));
        }
        let mut k = Vec::new();
        match self {
            Self::Laplace {
                hertz,
                zeros,
                poles,
            } => {
                k.push(u64::from(*hertz));
                push_c(&mut k, zeros);
                push_c(&mut k, poles);
            }
            Self::ZPlane { rate, zeros, poles } => {
                k.extend([2, rate.to_bits()]);
                push_c(&mut k, zeros);
                push_c(&mut k, poles);
            }
            Self::Fir {
                rate,
                taps,
                zero_phase,
                correction,
            } => {
                k.extend([
                    3,
                    rate.to_bits(),
                    u64::from(*zero_phase),
                    correction.to_bits(),
                ]);
                push_f(&mut k, taps);
            }
            Self::Rational {
                rate,
                numerator,
                denominator,
            } => {
                k.extend([4, rate.to_bits()]);
                push_f(&mut k, numerator);
                push_f(&mut k, denominator);
            }
            Self::AnalogRational {
                hertz,
                numerator,
                denominator,
            } => {
                k.extend([5, u64::from(*hertz)]);
                push_f(&mut k, numerator);
                push_f(&mut k, denominator);
            }
            Self::List { amplitude, phase } => {
                k.push(6);
                for s in [amplitude, phase] {
                    let (x, y) = s.points();
                    push_f(&mut k, x);
                    push_f(&mut k, y);
                }
            }
        }
        k
    }

    /// The frequency range of a response list (where it is not
    /// extrapolated).
    #[must_use]
    pub fn list_range(&self) -> Option<(f64, f64)> {
        match self {
            Self::List { amplitude, .. } => Some(amplitude.range()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: C, b: C, tol: f64) -> bool {
        (a - b).norm() <= tol * b.norm().max(1.0)
    }

    #[test]
    fn complex_division_like_numpy() {
        let q = cdiv(C::new(1.0, 0.0), C::new(0.0, 0.0));
        assert!(q.re.is_infinite() && q.im.is_nan());
        assert_eq!(cdiv(C::new(4.0, 2.0), C::new(2.0, 0.0)), C::new(2.0, 1.0));
    }

    #[test]
    fn analog_poles_and_zeros() {
        // s / (s + 1) with s = 2 pi i f, and with s = i f.
        let z = vec![C::new(0.0, 0.0)];
        let p = vec![C::new(-1.0, 0.0)];
        for hertz in [false, true] {
            let sh = Shape::Laplace {
                hertz,
                zeros: z.clone(),
                poles: p.clone(),
            };
            let f = 0.7;
            let s = C::new(0.0, if hertz { f } else { 2.0 * PI * f });
            assert!(close(sh.at(f), s / (s + 1.0), 1e-15));
        }
        // A pole at 0 evaluated at 0 Hz: 0 (as evalresp), not infinity.
        let sh = Shape::Laplace {
            hertz: false,
            zeros: vec![],
            poles: vec![C::new(0.0, 0.0)],
        };
        assert_eq!(sh.at(0.0), C::new(0.0, 0.0));
        assert_eq!(sh.list_range(), None);
    }

    #[test]
    fn digital_poles_zeros_and_rational() {
        let rate = 50.0;
        let f = 3.0;
        let w = 2.0 * PI * f / rate;
        let z = C::new(w.cos(), w.sin());
        let sh = Shape::ZPlane {
            rate,
            zeros: vec![C::new(1.0, 0.0)],
            poles: vec![C::new(0.5, 0.0)],
        };
        assert!(close(sh.at(f), (z - 1.0) / (z - 0.5), 1e-14));
        // (1 - z^-1) / (1 - 0.5 z^-1) is the same filter.
        let sh = Shape::Rational {
            rate,
            numerator: vec![1.0, -1.0],
            denominator: vec![1.0, -0.5],
        };
        assert!(close(sh.at(f), (z - 1.0) / (z - 0.5), 1e-14));
        // A zero denominator gives 0.
        let sh = Shape::Rational {
            rate,
            numerator: vec![1.0],
            denominator: vec![0.0],
        };
        assert_eq!(sh.at(f), C::new(0.0, 0.0));
    }

    #[test]
    fn analog_rational() {
        // (1 + 2 s) / (3 + s) with s = 2 pi i f or i f; no denominator: 1.
        let f = 0.4;
        for hertz in [false, true] {
            let s = C::new(0.0, if hertz { f } else { 2.0 * PI * f });
            let sh = Shape::AnalogRational {
                hertz,
                numerator: vec![1.0, 2.0],
                denominator: vec![3.0, 1.0],
            };
            assert!(close(sh.at(f), (s * 2.0 + 1.0) / (s + 3.0), 1e-15));
            let sh = Shape::AnalogRational {
                hertz,
                numerator: vec![1.0, 2.0],
                denominator: vec![],
            };
            assert!(close(sh.at(f), s * 2.0 + 1.0, 1e-15));
        }
    }

    #[test]
    fn fir_phase_handling() {
        let rate = 10.0;
        let f = 1.3;
        let w = 2.0 * PI * f / rate;
        // Symmetric [0.25, 0.5, 0.25]: zero-phase 0.5 + 0.5 cos w.
        let sym = Shape::Fir {
            rate,
            taps: vec![0.25, 0.5, 0.25],
            zero_phase: true,
            correction: 0.0,
        };
        let h = sym.at(f);
        assert!((h.re - (0.5 + 0.5 * w.cos())).abs() < 1e-15 && h.im == 0.0);
        // Asymmetric with a delay correction.
        let taps = vec![0.6, 0.3, 0.1];
        let plain = Shape::Fir {
            rate,
            taps: taps.clone(),
            zero_phase: false,
            correction: 0.0,
        };
        let shifted = Shape::Fir {
            rate,
            taps,
            zero_phase: false,
            correction: 0.05,
        };
        let rot = C::new(0.0, 2.0 * PI * f * 0.05).exp();
        assert!(close(shifted.at(f), plain.at(f) * rot, 1e-15));
    }

    fn long_taps(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f64 - 50.0) / 400.0)
            .collect()
    }

    #[test]
    fn chirp_path_matches_direct_evaluation() {
        let grid = Grid::linspace(50.0, 2001);
        assert!(grid.step().is_some());
        let taps = long_taps(97);
        let mut sym = taps.clone();
        sym.extend(taps.iter().rev());
        for (taps, zero_phase, correction) in [
            (taps.clone(), false, 0.0),
            (taps.clone(), false, 0.0123),
            (sym, true, 0.0),
        ] {
            let sh = Shape::Fir {
                rate: 100.0,
                taps,
                zero_phase,
                correction,
            };
            let fast = sh.on(&grid);
            let scale: f64 = match &sh {
                Shape::Fir { taps, .. } => taps.iter().map(|t| t.abs()).sum(),
                _ => unreachable!(),
            };
            for (k, &f) in grid.frequencies().iter().enumerate() {
                assert!((fast[k] - sh.at(f)).norm() < 1e-12 * scale, "{k}");
            }
        }
        // Short filters, short or irregular grids: direct evaluation.
        let short = Shape::Fir {
            rate: 100.0,
            taps: long_taps(5),
            zero_phase: false,
            correction: 0.0,
        };
        let irregular = Grid::from_frequencies(std::borrow::Cow::Owned(vec![0.5, 1.0, 7.0]));
        for (sh, grid) in [(&short, &grid), (&short, &irregular)] {
            let v = sh.on(grid);
            for (k, &f) in grid.frequencies().iter().enumerate() {
                assert_eq!(v[k], sh.at(f));
            }
        }
    }

    #[test]
    fn response_list_wraps_the_phase_back() {
        let f = [1.0, 2.0, 3.0, 4.0, 5.0];
        let amp = [1.0, 2.0, 3.0, 4.0, 5.0];
        // Linear phase: 100 degrees per Hz (unwrapped by the caller).
        let ph = [100.0, 200.0, 300.0, 400.0, 500.0];
        let sh = Shape::List {
            amplitude: Spline::new(&f, &amp).unwrap(),
            phase: Spline::new(&f, &ph).unwrap(),
        };
        let h = sh.at(2.5);
        assert!((h.norm() - 2.5).abs() < 1e-12);
        // 250 degrees is -110 after wrapping: the same point.
        let want = C::new(0.0, 250f64.to_radians()).exp() * 2.5;
        assert!(close(h, want, 1e-12));
        assert_eq!(sh.list_range(), Some((1.0, 5.0)));
    }

    #[test]
    fn keys_tell_shapes_apart() {
        let s = |sp: &[f64]| Spline::new(&[1.0, 2.0, 3.0, 4.0], sp).unwrap();
        let shapes = vec![
            Shape::Laplace {
                hertz: false,
                zeros: vec![C::new(0.0, 0.0)],
                poles: vec![],
            },
            Shape::Laplace {
                hertz: true,
                zeros: vec![C::new(0.0, 0.0)],
                poles: vec![],
            },
            Shape::Laplace {
                hertz: false,
                zeros: vec![],
                poles: vec![C::new(0.0, 0.0)],
            },
            Shape::ZPlane {
                rate: 1.0,
                zeros: vec![],
                poles: vec![],
            },
            Shape::Fir {
                rate: 1.0,
                taps: vec![1.0],
                zero_phase: false,
                correction: 0.0,
            },
            Shape::Fir {
                rate: 1.0,
                taps: vec![1.0],
                zero_phase: true,
                correction: 0.0,
            },
            Shape::Rational {
                rate: 1.0,
                numerator: vec![1.0],
                denominator: vec![],
            },
            Shape::Rational {
                rate: 1.0,
                numerator: vec![],
                denominator: vec![1.0],
            },
            Shape::AnalogRational {
                hertz: false,
                numerator: vec![1.0],
                denominator: vec![],
            },
            Shape::List {
                amplitude: s(&[1.0, 2.0, 3.0, 4.0]),
                phase: s(&[0.0; 4]),
            },
            Shape::List {
                amplitude: s(&[1.0, 2.0, 3.0, 5.0]),
                phase: s(&[0.0; 4]),
            },
        ];
        for (i, a) in shapes.iter().enumerate() {
            assert_eq!(a.key(), a.clone().key());
            for b in &shapes[i + 1..] {
                assert_ne!(a.key(), b.key(), "{a:?} {b:?}");
            }
        }
    }
}
