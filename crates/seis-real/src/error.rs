//! Errors of the association, the travel-time tables and REAL's files.

use thiserror::Error;

/// Everything that can go wrong; no input makes the crate panic.
#[derive(Debug, Error)]
pub enum RealError {
    /// A setting of [`crate::Config`] is invalid.
    #[error("{0}")]
    Config(String),
    /// Stations or picks are invalid (lengths, values, indices).
    #[error("{0}")]
    Input(String),
    /// A travel-time table is invalid.
    #[error("{0}")]
    Table(String),
    /// A file of REAL's cannot be parsed.
    #[error("{0}")]
    Parse(String),
    /// A size beyond a documented limit.
    #[error(transparent)]
    Limit(#[from] seis_core::limits::LimitError),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, RealError>;
