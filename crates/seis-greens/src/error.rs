//! Errors of the crate.

/// An error of a Green's-function computation or retrieval.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GreensError {
    /// An input is malformed (shape, value, missing component).
    #[error("{0}")]
    Invalid(String),
    /// A value is not finite or out of range.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
    /// A requested point lies outside the store.
    #[error("{0}")]
    OutOfRange(String),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, GreensError>;

pub(crate) fn invalid(message: impl Into<String>) -> GreensError {
    GreensError::Invalid(message.into())
}
