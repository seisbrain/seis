//! Lanczos interpolation of evenly sampled traces.

use rayon::prelude::*;

use crate::error::{Result, WaveformError};

/// The half width of the Lanczos kernel, in samples.
pub const LANCZOS_A: usize = 20;

/// The Lanczos kernel, `sinc(u) sinc(u / a)` for `|u| < a`
/// ([`LANCZOS_A`]).
pub fn lanczos(u: f64) -> f64 {
    let a = LANCZOS_A as f64;
    if u == 0.0 {
        return 1.0;
    }
    if u.abs() >= a {
        return 0.0;
    }
    let p = std::f64::consts::PI * u;
    a * p.sin() * (p / a).sin() / (p * p)
}

/// The trace whose sample `i` is `at(i)`, at `x` samples: the Lanczos sum
/// over the [`LANCZOS_A`] samples on either side.
pub fn interpolate(x: f64, at: impl Fn(i64) -> f64) -> f64 {
    let (a, base) = (LANCZOS_A as i64, x.floor() as i64);
    (base - a + 1..=base + a)
        .map(|i| at(i) * lanczos(x - i as f64))
        .sum()
}

/// `n` samples of `data`, interpolated every `step` (at least 1) of its
/// samples from the first one ([`lanczos_at`]).
pub fn lanczos_resample(data: &[f64], step: f64, n: usize) -> Result<Vec<f64>> {
    if !(step.is_finite() && step >= 1.0) || n > data.len() {
        return Err(WaveformError::invalid(format!(
            "{n} samples every {step} samples (at least 1) do not lie within a trace of {}",
            data.len()
        )));
    }
    let places: Vec<f64> = (0..n).map(|m| m as f64 * step).collect();
    lanczos_at(data, &places)
}

/// `data` at `places`, in its samples from the first one, interpolated (0
/// outside the trace, as ObsPy's `lanczos_interpolation`). No low-pass: for a
/// slower rate band-limit the trace below the new Nyquist frequency first.
pub fn lanczos_at(data: &[f64], places: &[f64]) -> Result<Vec<f64>> {
    let last = data.len() as f64 - 1.0;
    // (a sample of rounding beyond the last one, as `floor(.. + 1e-9)` gives)
    let outside = |x: &f64| !(-1e-6..=last + 1e-6).contains(x);
    if let Some(x) = places.iter().find(|x| outside(x)) {
        return Err(WaveformError::invalid(format!(
            "sample {x} does not lie within a trace of {}",
            data.len()
        )));
    }
    let at = |i: i64| {
        usize::try_from(i)
            .ok()
            .and_then(|i| data.get(i))
            .map_or(0.0, |v| *v)
    };
    Ok(places.par_iter().map(|&x| interpolate(x, at)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn kernel() {
        assert_eq!(lanczos(0.0), 1.0);
        assert_eq!(lanczos(20.0), 0.0);
        assert_relative_eq!(lanczos(1.0), 0.0, epsilon = 1e-15);
        assert!(lanczos(0.5) > 0.6);
    }

    #[test]
    fn a_sine_at_another_rate() {
        let x: Vec<f64> = (0..400).map(|k| (0.3 * k as f64).sin()).collect();
        let y = lanczos_resample(&x, 2.5, 160).unwrap();
        for (m, v) in y.iter().enumerate().take(150).skip(10) {
            assert_relative_eq!(*v, (0.75 * m as f64).sin(), epsilon = 1e-3);
        }
        // the trace's own samples
        for (a, b) in x.iter().zip(lanczos_resample(&x, 1.0, 400).unwrap()) {
            assert_relative_eq!(*a, b, epsilon = 1e-14);
        }
    }

    #[test]
    fn limits() {
        assert_eq!(lanczos_resample(&[], 1.0, 0).unwrap(), Vec::<f64>::new());
        assert!(lanczos_resample(&[], 1.0, 1).is_err());
        assert!(lanczos_resample(&[1.0; 3], 1.0, 4).is_err());
        assert!(lanczos_resample(&[1.0; 3], 0.5, 2).is_err());
        assert!(lanczos_resample(&[1.0; 3], f64::NAN, 2).is_err());
        assert_eq!(lanczos_resample(&[2.0], 5.0, 1).unwrap(), [2.0]);
        assert_eq!(lanczos_at(&[2.0; 3], &[2.0, 0.0]).unwrap(), [2.0; 2]);
        for x in [-0.1, 2.1, f64::NAN] {
            assert!(lanczos_at(&[1.0; 3], &[x]).is_err());
        }
    }
}
