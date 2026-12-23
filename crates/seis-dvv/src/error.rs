//! Errors of the dv/v measurements.

/// An invalid parameter or input; the bindings raise it as ``ValueError``.
/// Bad data in one current trace (non-finite samples, a flat trace, too
/// few usable windows, ...) is not an error: it fails that trace only,
/// with a status code ([`crate::Status`]).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DvvError {
    /// A parameter or an input is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
    /// A single value is out of range.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
}

impl DvvError {
    /// [`DvvError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// Result of the measurement functions.
pub type Result<T> = std::result::Result<T, DvvError>;
