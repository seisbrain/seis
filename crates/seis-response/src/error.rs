//! Errors of response evaluation and removal.

/// An invalid response, parameter or trace; the bindings raise it as
/// ``ValueError``.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResponseError {
    /// A parameter is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
    /// A response cannot be evaluated; `index` is its position in the batch.
    #[error("response {index}: {message}")]
    Response {
        /// Position of the response in the batch.
        index: usize,
        /// What was wrong.
        message: String,
    },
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
            Self::Invalid(m)
            | Self::Response { message: m, .. }
            | Self::Trace { message: m, .. } => m,
        }
    }

    /// The error attributed to response `index` of a batch.
    #[must_use]
    pub fn at_response(self, index: usize) -> Self {
        match self {
            Self::Invalid(message) => Self::Response { index, message },
            other => other,
        }
    }

    /// The error attributed to trace `index` of a batch.
    #[must_use]
    pub fn at_trace(self, index: usize) -> Self {
        match self {
            Self::Invalid(message) => Self::Trace { index, message },
            other => other,
        }
    }
}

/// Result of the response functions.
pub type Result<T> = std::result::Result<T, ResponseError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribution() {
        let e = ResponseError::invalid("bad");
        assert_eq!(e.message(), "bad");
        let r = e.clone().at_response(2);
        assert_eq!(r.to_string(), "response 2: bad");
        assert_eq!(r.clone().at_trace(5), r);
        assert_eq!(r.message(), "bad");
        let t = e.at_trace(3);
        assert_eq!(t.to_string(), "trace 3: bad");
        assert_eq!(t.clone().at_response(1), t);
        assert_eq!(t.message(), "bad");
    }
}
