//! Error type of the crate.

/// Errors returned for invalid inputs, models or files.
///
/// Problems with a single event (too few readings, a travel time that cannot
/// be computed) are not errors: they are reported in [`crate::Status`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum HypoError {
    /// An input array or parameter is inconsistent or out of range.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// A velocity model is not usable.
    #[error("invalid velocity model: {0}")]
    InvalidModel(String),
    /// An input size beyond its documented limit, or event offsets that do
    /// not split the picks into events (``aseis_core::limits``).
    #[error("invalid input: {0}")]
    Limit(#[from] aseis_core::limits::LimitError),
    /// A line of a Hypoinverse file could not be read.
    #[error("line {line}: {message}")]
    Format {
        /// 1-based line number in the file.
        line: i64,
        /// What is wrong with the line.
        message: String,
    },
}

pub(crate) fn invalid(msg: impl Into<String>) -> HypoError {
    HypoError::InvalidInput(msg.into())
}

pub(crate) fn bad_model(msg: impl Into<String>) -> HypoError {
    HypoError::InvalidModel(msg.into())
}

pub(crate) fn format_error(line: i64, message: impl Into<String>) -> HypoError {
    HypoError::Format {
        line,
        message: message.into(),
    }
}
