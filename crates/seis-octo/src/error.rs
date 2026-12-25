//! Errors of the associator, the velocity models and the table files.

use thiserror::Error;

/// Everything that can go wrong; no input makes the crate panic.
#[derive(Debug, Error)]
pub enum PyOctoError {
    /// An input or parameter is invalid; the message says which and why.
    #[error("{0}")]
    Input(String),
    /// A single value out of range, or a size beyond a documented limit.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
    /// Reading or writing a table file failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// The eikonal solver refused the velocity model.
    #[error(transparent)]
    Eikonal(#[from] seis_eikonal::EikonalError),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, PyOctoError>;
