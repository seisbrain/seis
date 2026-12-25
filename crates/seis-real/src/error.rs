//! Errors of the association, the travel-time tables and REAL's files.

use thiserror::Error;

/// Everything that can go wrong; no input makes the crate panic.
#[derive(Debug, Error)]
pub enum RealError {
    /// An input or parameter is invalid; the message says which and why.
    #[error("{0}")]
    Input(String),
    /// A size beyond a documented limit.
    #[error(transparent)]
    Limit(#[from] seis_check::CheckError),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, RealError>;
