//! Errors of the associator, the velocity models and the table files.

use thiserror::Error;

/// Everything that can go wrong; no input makes the crate panic.
#[derive(Debug, Error)]
pub enum PyOctoError {
    /// A setting of [`crate::Config`] or of a velocity model is invalid.
    #[error("{0}")]
    Config(String),
    /// Stations or picks are invalid (lengths, values, indices).
    #[error("{0}")]
    Input(String),
    /// A travel-time table is invalid, or its file cannot be read.
    #[error("{0}")]
    Table(String),
    /// A size beyond a documented limit.
    #[error(transparent)]
    Limit(#[from] aseis_core::limits::LimitError),
    /// Reading or writing a table file failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// The eikonal solver refused the velocity model.
    #[error(transparent)]
    Eikonal(#[from] aseis_nonlinloc::NllError),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, PyOctoError>;
