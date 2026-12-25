//! Errors of the crate.

/// An error of a Green's-function computation or retrieval.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GreensError {
    /// An input or parameter is invalid; the message says which and why.
    #[error("{0}")]
    Invalid(String),
    /// A value is not finite or out of range.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, GreensError>;

pub(crate) fn invalid(message: impl Into<String>) -> GreensError {
    GreensError::Invalid(message.into())
}
