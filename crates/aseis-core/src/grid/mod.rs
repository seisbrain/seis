//! Regular grids shared by the program rewrites, moved from NonLinLoc's
//! port: geometry ([`GridGeometry`]), values borrowed without a copy
//! ([`GridValues`]), NonLinLoc grid headers ([`GridHeader`]) and `.buf`
//! files ([`buf`], memory-mapped with [`MappedFile`]), trilinear
//! interpolation with NonLinLoc's rules ([`interp`]: no value outside the
//! grid) and packed take-off angles ([`angles`]).
//!
//! Interpolation is not shared with GrowClust, whose kernel extrapolates
//! outside the grid as Interpolations.jl does and differs in the last bit
//! inside it; program-specific grid types (NonLinLoc's and GrowClust's
//! travel-time grids) stay in the programs.

pub mod angles;
pub mod buf;
mod geometry;
mod header;
pub mod interp;
mod values;

pub use angles::{AngleGrid, AngleValues, NULL_ANGLES, TakeOff};
pub use buf::{MappedFile, MappedValue, read_grid, write_grid};
pub use geometry::GridGeometry;
pub use header::{FloatType, GRID_TYPES, GridHeader, Source};
pub use values::{GridData, GridValues, MAX_GRID_NODES, check_alloc};

use crate::proj::ProjError;

/// Errors of grids and grid files.
#[derive(Debug, thiserror::Error)]
pub enum GridError {
    /// A grid that is not valid (geometry, shapes, sizes).
    #[error("invalid grid: {0}")]
    InvalidGrid(String),
    /// Header text that cannot be read.
    #[error("grid header line {line}: {message}")]
    Parse {
        /// Line number (from 1).
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// File input or output.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The header's projection.
    #[error(transparent)]
    Proj(#[from] ProjError),
}

/// Result of this module.
pub type Result<T> = std::result::Result<T, GridError>;
