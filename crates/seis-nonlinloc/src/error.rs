//! Error type of the crate.

/// Errors returned by NonLinLoc routines. Invalid user input never panics.
#[derive(Debug, thiserror::Error)]
pub enum NllError {
    /// A parameter or an input column is invalid.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
    /// A parameter, control statement or observation is out of range or
    /// inconsistent.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// A grid is malformed (shape, spacing, values).
    #[error("invalid grid: {0}")]
    InvalidGrid(String),
    /// A source or station lies outside the grid it must be inside.
    #[error("point outside grid: {0}")]
    OutsideGrid(String),
    /// The eikonal solver failed.
    #[error("eikonal solver: {0}")]
    Eikonal(String),
    /// Text input could not be parsed.
    #[error("parse error (line {line}): {message}")]
    Parse {
        /// 1-based line number, 0 if unknown.
        line: usize,
        /// Description of the problem.
        message: String,
    },
    /// The covariance matrix of the arrivals is singular.
    #[error("singular arrival covariance matrix")]
    SingularMatrix,
    /// An event could not be located (too few usable arrivals, ...).
    #[error("event not located: {0}")]
    NotLocated(String),
    /// File system error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<seis_eikonal::EikonalError> for NllError {
    /// The errors of the travel-time solvers keep their kind.
    fn from(e: seis_eikonal::EikonalError) -> Self {
        use seis_eikonal::EikonalError as E;
        match e {
            E::Eikonal(m) => NllError::Eikonal(m),
            E::InvalidParameter(m) => NllError::InvalidParameter(m),
            E::OutsideGrid(m) => NllError::OutsideGrid(m),
        }
    }
}

impl From<seis_core::grid::GridError> for NllError {
    /// Grid errors keep their kind: invalid grids, header parse errors
    /// (with the line), I/O; a projection error is an invalid parameter.
    fn from(e: seis_core::grid::GridError) -> Self {
        use seis_core::grid::GridError as G;
        match e {
            G::InvalidGrid(m) => NllError::InvalidGrid(m),
            G::Parse { line, message } => NllError::Parse { line, message },
            G::Io(e) => NllError::Io(e),
            G::Proj(e) => e.into(),
        }
    }
}

impl From<seis_core::proj::ProjError> for NllError {
    /// A projection (`TRANS`) error is an invalid parameter.
    fn from(e: seis_core::proj::ProjError) -> Self {
        NllError::InvalidParameter(format!("TRANS: {e}"))
    }
}

/// Result alias of the crate.
pub type Result<T> = std::result::Result<T, NllError>;

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(NllError::InvalidParameter(msg.into()))
}

pub(crate) fn parse_err<T>(line: usize, msg: impl Into<String>) -> Result<T> {
    Err(NllError::Parse {
        line,
        message: msg.into(),
    })
}
