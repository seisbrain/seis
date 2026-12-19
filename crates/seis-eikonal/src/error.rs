//! Error type of the crate.

/// Why a solver refused its input. Invalid input never panics.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum EikonalError {
    /// The grid is too small, or a slowness value cannot be used.
    #[error("eikonal solver: {0}")]
    Eikonal(String),
    /// A parameter is out of range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// The source lies outside the grid.
    #[error("point outside grid: {0}")]
    OutsideGrid(String),
}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, EikonalError>;
