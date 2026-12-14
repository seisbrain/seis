//! Error type of the crate.

use thiserror::Error;

/// Errors returned by the public API. Every invalid user input yields an
/// error; nothing in the crate panics on user data.
#[derive(Debug, Error)]
pub enum Error {
    /// Arrays of one table have different lengths.
    #[error("{table}: column {column} has length {got}, expected {expected}")]
    LengthMismatch {
        /// Table name, e.g. "events".
        table: &'static str,
        /// Column name.
        column: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// A value is NaN, infinite or outside its valid range.
    #[error("{table}: invalid {column} at row {row}: {reason}")]
    InvalidValue {
        /// Table name.
        table: &'static str,
        /// Column name.
        column: &'static str,
        /// Row index.
        row: usize,
        /// What is wrong.
        reason: String,
    },
    /// An index refers past the end of the table it points into.
    #[error("{table}: {column} index {index} at row {row} is out of range (len {len})")]
    IndexOutOfRange {
        /// Table name.
        table: &'static str,
        /// Column name.
        column: &'static str,
        /// Row index.
        row: usize,
        /// Offending index.
        index: i64,
        /// Length of the referenced table.
        len: usize,
    },
    /// Invalid control parameter.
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
    /// A size limit that protects memory would be exceeded.
    #[error("size limit exceeded: {0}")]
    Limit(String),
    /// A numerical step failed.
    #[error("numerical failure: {0}")]
    Numerical(String),
}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn parse(file: &str, line: usize, message: impl Into<String>) -> Self {
        Error::Parse {
            file: file.to_string(),
            line,
            message: message.into(),
        }
    }

    pub(crate) fn invalid(
        table: &'static str,
        column: &'static str,
        row: usize,
        reason: impl Into<String>,
    ) -> Self {
        Error::InvalidValue {
            table,
            column,
            row,
            reason: reason.into(),
        }
    }
}
