//! Error type of the deep-learning pickers.

use thiserror::Error;

/// Invalid input or a failure of the network. Every entry point validates
/// its data, parameters and graph and returns one of these instead of
/// panicking.
#[derive(Debug, Error)]
pub enum MlError {
    /// A parameter is outside its valid range.
    #[error("invalid parameter {name}: {reason}")]
    InvalidParameter { name: &'static str, reason: String },
    /// Input data of the wrong shape or content.
    #[error("{0}")]
    InvalidInput(String),
    /// An ONNX graph that is not a network seis-ml can run, or weights that
    /// do not fit its template.
    #[error("invalid network: {0}")]
    InvalidNetwork(String),
    /// tract failed to load or run the network.
    #[error("network failed: {0}")]
    Network(String),
    /// A waveform operation (merge, filter, time arithmetic) failed.
    #[error(transparent)]
    Waveform(#[from] seis_waveform::WaveformError),
}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, MlError>;

impl MlError {
    pub(crate) fn param(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            name,
            reason: reason.into(),
        }
    }

    /// The error of a waveform operation, attributed to trace `index`.
    pub(crate) fn at(self, index: usize) -> Self {
        match self {
            Self::Waveform(e) => Self::Waveform(e.at(index)),
            other => other,
        }
    }

    pub(crate) fn input(reason: impl Into<String>) -> Self {
        Self::InvalidInput(reason.into())
    }

    pub(crate) fn network(reason: impl std::fmt::Display) -> Self {
        Self::Network(reason.to_string())
    }

    pub(crate) fn graph(reason: impl Into<String>) -> Self {
        Self::InvalidNetwork(reason.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages() {
        assert_eq!(
            MlError::param("overlap", "too large").to_string(),
            "invalid parameter overlap: too large"
        );
        assert_eq!(MlError::input("no traces").to_string(), "no traces");
        assert_eq!(
            MlError::graph("no input").to_string(),
            "invalid network: no input"
        );
        assert_eq!(MlError::network("boom").to_string(), "network failed: boom");
        let e: MlError = seis_waveform::WaveformError::invalid("bad").into();
        assert_eq!(e.to_string(), "bad");
    }
}
