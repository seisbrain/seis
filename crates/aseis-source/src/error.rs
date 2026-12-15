//! Errors of the source computations.

/// An invalid parameter or input; the bindings raise it as ``ValueError``.
/// Bad data in one row (a window outside its trace, NaN samples, too few
/// frequencies, ...) is not an error: it fails that row only, with a status
/// code.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    /// A parameter or an input is out of range or inconsistent.
    #[error("{0}")]
    Invalid(String),
}

impl SourceError {
    /// [`SourceError::Invalid`] with a formatted message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// Result of the source functions.
pub type Result<T> = std::result::Result<T, SourceError>;

/// `Err` naming `name` unless `value` is finite and positive.
pub(crate) fn positive(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(SourceError::invalid(format!(
            "{name} must be a finite positive number, got {value}"
        )))
    }
}

/// `Err` naming `name` unless `value` is finite and not negative.
pub(crate) fn non_negative(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(SourceError::invalid(format!(
            "{name} must be a finite number >= 0, got {value}"
        )))
    }
}

/// `Err` unless every array length in `lengths` equals `n`.
pub(crate) fn same_len(n: usize, lengths: &[(&str, usize)]) -> Result<()> {
    for (name, len) in lengths {
        if *len != n {
            return Err(SourceError::invalid(format!(
                "{name} has {len} values, expected {n}"
            )));
        }
    }
    Ok(())
}

/// `Err` naming `what` if `n` is above `max` (inputs broadcast to lengths
/// with no memory behind them must not size the outputs).
pub(crate) fn at_most(what: &str, n: usize, max: usize) -> Result<()> {
    if n <= max {
        Ok(())
    } else {
        Err(SourceError::invalid(format!(
            "{what}: {n} is more than {max}"
        )))
    }
}
