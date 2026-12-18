//! Errors of the crate.

use thiserror::Error;

/// Everything that can go wrong in building a model or computing times.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum TaupError {
    /// A model file or profile that cannot be read.
    #[error("{0}")]
    Parse(String),
    /// A velocity model that TauP cannot use.
    #[error("{0}")]
    Model(String),
    /// A slowness sampling that went wrong (ObsPy's `SlownessModelError`).
    #[error("slowness model: {0}")]
    Slowness(String),
    /// A tau model that went wrong (ObsPy's `TauModelError`).
    #[error("tau model: {0}")]
    Tau(String),
    /// A phase name that cannot be read or does not exist in the model.
    #[error("{0}")]
    Phase(String),
    /// An input value out of range.
    #[error("{0}")]
    Input(String),
    /// More points than the limit of a call of ray paths or pierce points.
    #[error("more than {0} points; ask for fewer queries or phases")]
    TooManyPoints(usize),
}

/// Result of the crate.
pub type Result<T> = std::result::Result<T, TaupError>;

pub(crate) fn slowness_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(TaupError::Slowness(msg.into()))
}

pub(crate) fn tau_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(TaupError::Tau(msg.into()))
}
