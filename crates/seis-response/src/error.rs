//! Errors of response evaluation and removal.

/// An invalid response, parameter or trace; the bindings raise it as
/// ``ValueError``.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResponseError {
    /// A parameter is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
    /// A trace cannot be processed; `index` is its position in the batch.
    #[error("trace {index}: {message}")]
    Trace {
        /// Position of the trace in the batch.
        index: usize,
        /// What was wrong.
        message: String,
    },
}

impl From<seis_check::CheckError> for ResponseError {
    fn from(e: seis_check::CheckError) -> Self {
        Self::Invalid(e.to_string())
    }
}

impl ResponseError {
    /// [`ResponseError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// The message without the batch position.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(m) | Self::Trace { message: m, .. } => m,
        }
    }
}

/// Result of the response functions.
pub type Result<T> = std::result::Result<T, ResponseError>;
