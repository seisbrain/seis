//! Hypoinverse: earthquake location by iterative damped least squares with
//! station-distance and residual weighting.
//!
//! This crate is a Rust rewrite of the location engine of Hypoinverse 1.41
//! (Fred W. Klein, U.S. Geological Survey; "User's Guide to HYPOINVERSE-2000",
//! USGS Open-File Report 02-171). The original Fortran is a US Government
//! public domain work.
//!
//! The entry point is [`locate`]. It takes borrowed column views
//! ([`Stations`], [`Picks`] and optional per-event [`Trials`]), a [`CrustModel`]
//! and a [`Config`], locates the events in parallel and returns owned columns
//! ([`Locations`]): one row per event and one `pick_*` row per input pick.
//!
//! The [`formats`] module reads and writes the Hypoinverse files needed to
//! run the original examples: station format #2, CRH and CRT crust models,
//! station delays and Y2000 archive (phase) files.
//!
//! Differences from the original are listed in `PORTING.md`.

pub mod config;
pub mod error;
pub mod formats;
pub mod input;
mod locate;
pub mod model;
pub mod result;
mod solve;
pub mod travel;
mod utm;

pub use config::{
    Config, Damping, DistanceWeighting, MAX_DEPTH, MAX_ITERATIONS, MAX_TRIAL_DEPTHS,
    ResidualWeighting,
};
pub use error::HypoError;
pub use input::{
    CARD_CENTISECONDS, FixMode, MAX_DELAY, MAX_ELEVATION, MAX_EVENTS, MAX_PICKS, MAX_STATIONS,
    PHASE_WINDOW_MINUTES, Phase, Picks, Stations, Trials, fits_card,
};
pub use locate::{check, locate, trial_datums};
pub use model::{
    CrustModel, GradientOverHalfspace, LayeredModel, LinearGradient, MAX_TABLE_ELEMENTS,
    MAX_TABLE_POINTS, MAX_VP_VS, MIN_VELOCITY, SModel, TableGrid, TravelTimeTable, VelocityModel,
};
pub use result::{ErrorAxis, Location, Locations, Remark, Status};
pub use travel::Ray;
pub use utm::distance_azimuth;
