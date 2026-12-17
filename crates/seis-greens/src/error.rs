//! Errors of the crate.

/// An error of a Green's-function computation or retrieval.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GreensError {
    /// An input is malformed (shape, value, missing component).
    #[error("{0}")]
    Invalid(String),
    /// A requested point lies outside the store.
    #[error("{0}")]
    OutOfRange(String),
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, GreensError>;

pub(crate) fn invalid(message: impl Into<String>) -> GreensError {
    GreensError::Invalid(message.into())
}

/// Checks that every value is finite.
pub(crate) fn finite(values: &[f64], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be finite")))
    }
}
