//! Error type of the crate.

use seis_check::CheckError;
use seis_core::lsqr::LsqrError;
use thiserror::Error;

/// Errors returned by the public API. Every invalid user input yields an
/// error; nothing in the crate panics on user data.
#[derive(Debug, Error)]
pub enum Error {
    /// A parameter (named as in the control file) or a column of an input
    /// table is invalid, or a size limit that protects memory would be
    /// exceeded.
    #[error(transparent)]
    Check(#[from] CheckError),
    /// Control parameters that do not fit together, or the data.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// Invalid velocity model.
    #[error("invalid velocity model: {0}")]
    Model(String),
    /// A text file could not be parsed.
    #[error("{file}, line {line}: {message}")]
    Parse {
        /// File (or format) name.
        file: String,
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// File input or output failed.
    #[error("{path}: {source}")]
    Io {
        /// Path of the file.
        path: String,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A numerical step failed.
    #[error("numerical failure: {0}")]
    Numerical(String),
}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, Error>;

impl From<LsqrError> for Error {
    fn from(error: LsqrError) -> Self {
        Error::Numerical(error.to_string())
    }
}

impl Error {
    pub(crate) fn parse(file: &str, line: usize, message: impl Into<String>) -> Self {
        Error::Parse {
            file: file.to_string(),
            line,
            message: message.into(),
        }
    }
}
