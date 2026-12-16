//! Rust rewrite of GrowClust, the hierarchical-clustering relative
//! relocation program of Trugman and Shearer (2017).
//!
//! GrowClust is Copyright 2016-2024 Daniel T. Trugman (with Peter M.
//! Shearer), distributed under the GNU General Public License v3; see
//! Trugman, D. T., and P. M. Shearer (2017), GrowClust: A hierarchical
//! clustering algorithm for relative earthquake relocation, with application
//! to the Spanish Springs and Sheldon, Nevada, earthquake sequences,
//! Seismological Research Letters, 88(2A), 379-391,
//! doi:10.1785/0220160188. This crate is a derivative work of the Fortran 90
//! version (`vendor/growclust`) and is likewise licensed under the GNU
//! General Public License (GPL-3.0-only).
//!
//! [`relocate_3d`] ports GrowClust3D.jl, Copyright Daniel T. Trugman, with
//! Calum J. Chamberlain, Alexandros Savvaidis and Anthony Lomax,
//! distributed under the GNU General Public License v3; see Trugman, D. T.,
//! C. J. Chamberlain, A. Savvaidis, and A. Lomax (2023), GrowClust3D.jl: A
//! Julia package for the relative relocation of earthquake hypocenters
//! using 3D velocity models, Seismological Research Letters, 94(1),
//! 443-456, doi:10.1785/0220220193 (`vendor/growclust3d`). That part is
//! likewise a derivative work licensed under GPL-3.0-only.
//!
//! # Overview
//!
//! * [`relocate`] runs the whole algorithm on in-memory flat arrays
//!   ([`Events`], [`Stations`], [`DiffTimes`], [`VelocityModel`]) with the
//!   parameters of a [`Config`], returning an owned [`Output`].
//! * [`TravelTimeTables`] interpolates the velocity model and ray-traces the
//!   P and S travel-time tables.
//! * [`relocate_3d`] runs the GrowClust3D algorithm in projected
//!   coordinates ([`Projection`], the shared `aseis_core::proj`) with 1-D
//!   tables or travel-time grids ([`TravelTimeModel`], [`StationGrids`],
//!   [`TravelTimeGrid`] on the shared [`GridValues`]).
//! * [`io`] reads and writes the original's file formats, and
//!   [`io::run_control_file`] reproduces the command-line program.
//!
//! See `PORTING.md` for the differences from the original.

mod cartesian;
mod cluster;
mod config;
mod data;
mod error;
mod geo;
mod grid;
pub mod io;
mod links;
mod relocate;
mod run;
mod stats;
pub mod time;
mod velocity;

pub use aseis_core::proj::{Ellipsoid, Projection, ProjectionKind};
pub use cartesian::{GrowClust3DOptions, StationGrids, TravelTimeModel, relocate_3d};
pub use config::{
    Config, Datum, MAX_BOOT, MAX_BOOT_VALUES, Norm, SampleType, TdifFormat, VzModelType,
};
pub use data::{DiffTimes, Events, MAX_DIFF_TIMES, MAX_EVENTS, MAX_STATIONS, Stations};
pub use error::{GrowClustError, Result};
pub use geo::DEGKM;
pub use grid::{
    GridKind, GridValues, MAX_GRID_EXTENT_KM, MAX_GRID_SCALE, MAX_GRID_TIME, MAX_TIME_GRID_NODES,
    MIN_GRID_SPACING_KM, ShallowMode, TravelTimeGrid,
};
pub use run::{
    Bootstrap, Clusters, Merges, Output, RelocatedEvents, Summary, relocate, relocate_with_tables,
};
pub use velocity::{
    EARTH_RADIUS_KM, FineModel, MAX_FINE_POINTS, N_RAYS, Phase, TravelTimeTable, TravelTimeTables,
    VelocityModel, interpolate_model,
};
