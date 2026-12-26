//! Error type of the pickers.

use thiserror::Error;

/// Invalid input to a picker. Every entry point validates its data and
/// parameters and returns one of these instead of panicking.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum PickError {
    /// A parameter is outside its valid range.
    #[error("invalid parameter {name}: {reason}")]
    InvalidParameter { name: &'static str, reason: String },
    /// The data hold a NaN or an infinity.
    #[error("{name} is not finite at sample {index}")]
    NonFinite { name: &'static str, index: usize },
    /// Arrays that must have the same length do not.
    #[error("length mismatch: {name} has length {got}, expected {expected}")]
    LengthMismatch {
        name: &'static str,
        got: usize,
        expected: usize,
    },
    /// An error in one trace of a batch.
    #[error("trace {trace}: {source}")]
    InTrace {
        trace: usize,
        #[source]
        source: Box<PickError>,
    },
}

impl PickError {
    pub(crate) fn param(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name,
            reason: reason.into(),
        }
    }

    /// This error, as the error of trace `trace` of a batch.
    pub fn in_trace(self, trace: usize) -> Self {
        Self::InTrace {
            trace,
            source: Box::new(self),
        }
    }
}

/// Error unless every value of `x` is finite.
pub(crate) fn check_finite(name: &'static str, x: &[f64]) -> Result<(), PickError> {
    // Blocks without a branch per value (vectorized), then the first
    // non-finite value of the first block that has one.
    const BLOCK: usize = 256;
    for (b, block) in x.chunks(BLOCK).enumerate() {
        if !block.iter().fold(true, |ok, v| ok & v.is_finite()) {
            let i = block.iter().position(|v| !v.is_finite());
            let index = b * BLOCK + i.expect("a non-finite value in the block");
            return Err(PickError::NonFinite { name, index });
        }
    }
    Ok(())
}

/// Error unless `value` is finite and positive.
pub fn positive(name: &'static str, value: f64) -> Result<f64, PickError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(PickError::param(
            name,
            format!("must be finite and positive, got {value}"),
        ))
    }
}

/// Error unless `value` is finite and not negative.
pub(crate) fn non_negative(name: &'static str, value: f64) -> Result<f64, PickError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(PickError::param(
            name,
            format!("must be finite and not negative, got {value}"),
        ))
    }
}

/// Error unless `value` is finite.
pub(crate) fn finite(name: &'static str, value: f64) -> Result<f64, PickError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PickError::param(
            name,
            format!("must be finite, got {value}"),
        ))
    }
}

/// Largest number of samples a window may span (2^40, on 32 bits 2^30: far
/// beyond any trace that fits in memory); keeps sample counts exact in f64.
pub const MAX_WINDOW: usize = if usize::BITS > 40 { 1 << 40 } else { 1 << 30 };

/// `seconds * sampling_rate` samples, rounded to the nearest integer (half
/// away from zero), checked to be in `min..=MAX_WINDOW`.
pub fn samples(
    name: &'static str,
    seconds: f64,
    sampling_rate: f64,
    min: usize,
) -> Result<usize, PickError> {
    window(
        name,
        (non_negative(name, seconds)? * sampling_rate).round(),
        min,
        sampling_rate,
    )
}

/// `seconds * sampling_rate` samples, truncated (as ObsPy's C pickers
/// convert seconds; a slack of 1e-6 samples absorbs binary rounding, so
/// 0.1 s at 100 Hz is 10 samples), checked to be in `min..=MAX_WINDOW`.
pub(crate) fn samples_truncated(
    name: &'static str,
    seconds: f64,
    sampling_rate: f64,
    min: usize,
) -> Result<usize, PickError> {
    let n = non_negative(name, seconds)? * sampling_rate;
    window(name, (n + 1e-6).floor(), min, sampling_rate)
}

fn window(name: &'static str, n: f64, min: usize, rate: f64) -> Result<usize, PickError> {
    if !(n >= min as f64 && n <= MAX_WINDOW as f64) {
        return Err(PickError::param(
            name,
            format!(
                "must span {min} to {MAX_WINDOW} samples, so at least {} s at {rate} Hz, got {n}",
                min as f64 / rate
            ),
        ));
    }
    Ok(n as usize)
}

/// Error unless `sampling_rate` is finite and positive.
pub fn rate(sampling_rate: f64) -> Result<f64, PickError> {
    positive("sampling_rate", sampling_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        assert_eq!(samples("w", 0.5, 100.0, 1), Ok(50));
        assert_eq!(samples("w", 0.004, 100.0, 0), Ok(0));
        assert!(samples("w", 0.004, 100.0, 1).is_err());
        assert!(samples("w", -1.0, 100.0, 0).is_err());
        assert!(samples("w", f64::NAN, 100.0, 0).is_err());
        assert!(samples("w", 1e300, 100.0, 0).is_err());
        assert_eq!(samples_truncated("w", 0.1, 100.0, 1), Ok(10));
        assert_eq!(samples_truncated("w", 0.019, 100.0, 1), Ok(1));
        assert!(rate(0.0).is_err());
        assert!(finite("x", f64::INFINITY).is_err());
        assert_eq!(finite("x", -2.0), Ok(-2.0));
        let e = check_finite("data", &[1.0, f64::NAN]).unwrap_err();
        assert_eq!(e.to_string(), "data is not finite at sample 1");
        let e = e.in_trace(3);
        assert_eq!(e.to_string(), "trace 3: data is not finite at sample 1");
        let e = PickError::LengthMismatch {
            name: "n",
            got: 1,
            expected: 2,
        };
        assert!(e.to_string().contains("length 1, expected 2"));
    }
}
