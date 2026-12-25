//! Errors of the inversion.

/// What went wrong.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum IsolaError {
    /// An input or parameter is invalid; the message says which and why.
    #[error("{0}")]
    Invalid(String),
}

impl From<seis_check::CheckError> for IsolaError {
    fn from(e: seis_check::CheckError) -> Self {
        Self::Invalid(e.to_string())
    }
}

impl IsolaError {
    /// [`IsolaError::Invalid`] with a message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, IsolaError>;
