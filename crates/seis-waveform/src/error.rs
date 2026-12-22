//! Errors of the waveform processing functions.

/// An invalid parameter or input; the bindings raise it as ``ValueError``.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WaveformError {
    /// A parameter is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
    /// One trace of a batch failed; `index` is its position in the batch.
    #[error("trace {index}: {message}")]
    Trace {
        /// Position of the trace in the batch.
        index: usize,
        /// What was wrong.
        message: String,
    },
}

impl WaveformError {
    /// [`WaveformError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// The error attributed to trace `index` of a batch.
    #[must_use]
    pub fn at(self, index: usize) -> Self {
        match self {
            Self::Invalid(message) => Self::Trace { index, message },
            other => other,
        }
    }
}

/// Result of the waveform functions.
pub type Result<T> = std::result::Result<T, WaveformError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_names_its_trace_once() {
        let e = WaveformError::invalid("bad");
        assert_eq!(e.to_string(), "bad");
        assert_eq!(e.at(1).at(2).to_string(), "trace 1: bad");
    }
}
