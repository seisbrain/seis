//! Error type of the HASH rewrite.

use ndarray::ArrayView1;
use thiserror::Error;

/// Invalid input to a HASH routine. Entry points that take observations,
/// models or parameters validate them and return one of these;
/// [`crate::prob::mech_rot`] and the [`crate::RotationGrid`] accessors do
/// not validate.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum HashError {
    /// A scalar parameter is outside its valid range.
    #[error("invalid parameter {name}: {reason}")]
    InvalidParameter { name: &'static str, reason: String },
    /// Arrays that must have matching lengths or shapes do not.
    #[error("length mismatch: {name} has length {got}, expected {expected}")]
    LengthMismatch {
        name: &'static str,
        got: usize,
        expected: usize,
    },
    /// An array holds a value that is not allowed (non-finite, out of range).
    #[error("invalid value in {name} at index {index}: {reason}")]
    InvalidValue {
        name: &'static str,
        index: usize,
        reason: String,
    },
    /// A size beyond its limit, or event offsets that do not split the
    /// observations into events (``aseis_core::limits``).
    #[error(transparent)]
    Limit(#[from] aseis_core::limits::LimitError),
    /// The 1D velocity model cannot be used for ray tracing.
    #[error("invalid velocity model: {0}")]
    VelocityModel(String),
    /// The environment variable ``ASEIS_HASH_KERNEL`` names an unknown
    /// fit kernel, or one this CPU cannot run.
    #[error("invalid ASEIS_HASH_KERNEL: {0}")]
    Kernel(String),
    /// A line of a HASH input file ([`crate::files`]) cannot be read.
    #[error("line {line}: {reason}")]
    Format { line: usize, reason: String },
}

impl HashError {
    pub(crate) fn param(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name,
            reason: reason.into(),
        }
    }

    pub(crate) fn value(name: &'static str, index: usize, reason: impl Into<String>) -> Self {
        Self::InvalidValue {
            name,
            index,
            reason: reason.into(),
        }
    }
}

/// Error unless ``got == expected``.
pub(crate) fn check_len(name: &'static str, got: usize, expected: usize) -> Result<(), HashError> {
    if got == expected {
        Ok(())
    } else {
        Err(HashError::LengthMismatch {
            name,
            got,
            expected,
        })
    }
}

/// Error unless every value is finite.
pub(crate) fn check_finite<'a>(
    name: &'static str,
    values: impl IntoIterator<Item = &'a f64>,
) -> Result<(), HashError> {
    for (index, v) in values.into_iter().enumerate() {
        if !v.is_finite() {
            return Err(HashError::value(name, index, format!("{v} is not finite")));
        }
    }
    Ok(())
}

/// Error unless every named scalar is finite.
pub(crate) fn check_finite_params(params: &[(&'static str, f64)]) -> Result<(), HashError> {
    for &(name, v) in params {
        if !v.is_finite() {
            return Err(HashError::param(name, format!("{v} is not finite")));
        }
    }
    Ok(())
}

/// Error unless every polarity is +1 or -1.
pub(crate) fn check_polarities(polarity: &ArrayView1<i64>) -> Result<(), HashError> {
    match polarity.iter().position(|&p| p != 1 && p != -1) {
        Some(i) => Err(HashError::value("polarity", i, "must be +1 or -1")),
        None => Ok(()),
    }
}

/// Error unless every observation is a polarity (+1, -1) or a finite S/P
/// ratio (polarity 0). ``log_sp_ratio`` must have the length of ``polarity``.
pub(crate) fn check_sp_observations(
    polarity: &ArrayView1<i64>,
    log_sp_ratio: &ArrayView1<f64>,
) -> Result<(), HashError> {
    for (i, (&p, &sp)) in polarity.iter().zip(log_sp_ratio).enumerate() {
        match p {
            1 | -1 => {}
            0 if sp.is_finite() => {}
            0 => {
                return Err(HashError::value(
                    "log_sp_ratio",
                    i,
                    "S/P ratio is not finite",
                ));
            }
            _ => return Err(HashError::value("polarity", i, "must be +1, -1 or 0")),
        }
    }
    Ok(())
}
