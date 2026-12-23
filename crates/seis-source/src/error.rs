//! Errors of the source computations.

/// An invalid parameter or input; the bindings raise it as ``ValueError``.
/// Bad data in one row (a window outside its trace, NaN samples, too few
/// frequencies, ...) is not an error: it fails that row only, with a status
/// code.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    /// A parameter or an input is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
}

impl From<seis_check::CheckError> for SourceError {
    fn from(e: seis_check::CheckError) -> Self {
        Self::Invalid(e.to_string())
    }
}

impl SourceError {
    /// [`SourceError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// Result of the source functions.
pub type Result<T> = std::result::Result<T, SourceError>;
