//! Error type of the HASH rewrite.

use ndarray::ArrayView1;
use seis_check::{CheckError, each};
use thiserror::Error;

/// Invalid input to a HASH routine. Entry points that take observations,
/// models or parameters validate them and return one of these;
/// [`crate::prob::mech_rot`] and the [`crate::RotationGrid`] accessors do
/// not validate.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum HashError {
    /// A parameter or an input array is invalid: a value, a length, a size
    /// beyond its limit, or event offsets that do not split the observations
    /// into events.
    #[error(transparent)]
    Check(#[from] CheckError),
    /// The 1D velocity model cannot be used for ray tracing.
    #[error("invalid velocity model: {0}")]
    VelocityModel(String),
    /// The environment variable ``SEIS_HASH_KERNEL`` names an unknown
    /// fit kernel, or one this CPU cannot run.
    #[error("invalid SEIS_HASH_KERNEL: {0}")]
    Kernel(String),
    /// A line of a HASH input file ([`crate::files`]) cannot be read.
    #[error("line {line}: {reason}")]
    Format { line: usize, reason: String },
}

impl HashError {
    /// The parameter `name` breaks `rule`.
    pub(crate) fn param(name: &str, rule: impl Into<String>) -> Self {
        CheckError::value(name, rule).into()
    }
}

/// Error unless every polarity is +1 or -1.
pub(crate) fn check_polarities(polarity: &ArrayView1<i64>) -> Result<(), CheckError> {
    each("polarity", polarity, "must be +1 or -1", |p| {
        matches!(p, 1 | -1)
    })
}

/// Error unless every observation is a polarity (+1, -1) or a finite S/P
/// ratio (polarity 0). ``log_sp_ratio`` must have the length of ``polarity``.
pub(crate) fn check_sp_observations(
    polarity: &ArrayView1<i64>,
    log_sp_ratio: &ArrayView1<f64>,
) -> Result<(), CheckError> {
    each("polarity", polarity, "must be +1, -1 or 0", |p| {
        (-1..=1).contains(p)
    })?;
    let missing = |(p, sp): (&i64, &f64)| *p == 0 && !sp.is_finite();
    match polarity.iter().zip(log_sp_ratio).position(missing) {
        Some(i) => {
            let rule = "must be finite where the polarity is 0";
            let e = CheckError::value("log_sp_ratio", rule);
            Err(e.at(i).got(log_sp_ratio[i]))
        }
        None => Ok(()),
    }
}
