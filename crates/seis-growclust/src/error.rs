//! Error type of the GrowClust rewrite.

use std::path::PathBuf;

use seis_check::CheckError;
use seis_core::units::in_m;

/// Everything that can go wrong in GrowClust. The original program printed a
/// message and stopped; the rewrite returns one of these instead.
#[derive(Debug, thiserror::Error)]
pub enum GrowClustError {
    /// A parameter (named as in the control file or namelist) or an input
    /// array is invalid.
    #[error(transparent)]
    Check(#[from] CheckError),
    /// The velocity model is unusable.
    #[error("invalid velocity model: {0}")]
    InvalidVelocityModel(String),
    /// A travel time was requested outside the travel-time table.
    #[error(
        "position outside the travel-time table (distance {} m, depth {} m below the datum); \
         extend max_distance or max_depth",
        in_m(*.distance_km),
        in_m(*.depth_km)
    )]
    OutsideTable {
        /// Source-station distance (km).
        distance_km: f64,
        /// Source depth (km below the top of the velocity model).
        depth_km: f64,
    },
    /// A travel time was requested above a travel-time grid with
    /// [`crate::ShallowMode::Error`], or at a non-finite position.
    #[error(
        "no travel time for station {station} at x {} m, y {} m, depth {} m (above the grid \
         with shallow mode 'throw', or outside the table)",
        in_m(*.x_km),
        in_m(*.y_km),
        in_m(*.depth_km)
    )]
    OutsideGrid {
        /// Station index.
        station: usize,
        /// Projected source x (km).
        x_km: f64,
        /// Projected source y (km).
        y_km: f64,
        /// Source depth (km).
        depth_km: f64,
    },
    /// The data or catalog are inconsistent with the travel-time table or
    /// velocity model (the checks the original runs before relocating).
    #[error("inconsistent input: {0}")]
    Inconsistent(String),
    /// An origin-time correction exceeded 50 s, which the original treats as
    /// a sign of corrupt differential times or a wrong event list.
    #[error(
        "origin time correction of {offset_s} s exceeds 50 s while joining events {event1} and \
         {event2}; check the differential times and the event list"
    )]
    OriginTimeCorrection {
        /// The offending correction (s).
        offset_s: f64,
        /// Index of the first event of the pair being processed.
        event1: usize,
        /// Index of the second event of the pair being processed.
        event2: usize,
    },
    /// A text file could not be parsed.
    #[error("{path}:{line}: {reason}")]
    Parse {
        /// File (or `<string>` for in-memory text).
        path: String,
        /// One-based line number (0 if not applicable).
        line: usize,
        /// What went wrong.
        reason: String,
    },
    /// A station named in the differential times is missing from the
    /// station list.
    #[error("station {0:?} is not in the station list")]
    UnknownStation(String),
    /// An event ID named in the differential times is missing from the
    /// event list.
    #[error("event id {0} is not in the event list")]
    UnknownEvent(i64),
    /// I/O failure.
    #[error("{path}: {source}")]
    Io {
        /// The file involved.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
}

/// Result alias.
pub type Result<T> = std::result::Result<T, GrowClustError>;

impl GrowClustError {
    /// The parameter `name` breaks `rule`.
    pub(crate) fn param(name: &str, rule: impl Into<String>) -> Self {
        CheckError::value(name, rule).into()
    }

    /// The entry `index` of the array `name` breaks `rule`.
    pub(crate) fn input(name: &str, index: usize, rule: impl Into<String>) -> Self {
        CheckError::value(name, rule).at(index).into()
    }

    pub(crate) fn parse(path: &str, line: usize, reason: impl Into<String>) -> Self {
        Self::Parse {
            path: path.to_string(),
            line,
            reason: reason.into(),
        }
    }

    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
