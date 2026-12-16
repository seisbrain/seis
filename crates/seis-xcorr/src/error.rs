//! Errors of the cross-correlation measurement.

/// An invalid parameter or input; the bindings raise it as ``ValueError``.
/// Bad data in one row (a window outside its trace, NaN samples, ...) is
/// not an error: it fails that row only, with a status code
/// ([`crate::Status`]).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum XcorrError {
    /// A parameter is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
}

impl XcorrError {
    /// [`XcorrError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// Result of the measurement functions.
pub type Result<T> = std::result::Result<T, XcorrError>;
