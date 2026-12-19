//! NonLinLoc: probabilistic, non-linear earthquake location.
//!
//! A Rust port of the core of NonLinLoc (Vel2Grid, Grid2Time and NLLoc).
//!
//! Original software and copyright:
//!
//! * NonLinLoc, Copyright (C) 1999-2026 Anthony Lomax (ALomax Scientific,
//!   <http://alomax.net/nlloc>) and contributors, distributed under the
//!   GNU General Public License, version 3.
//! * Map projections adapted by A. Lomax from GMT (`map_project.c`,
//!   "Copyright (c) 1991-1995 by P. Wessel and W. H. F. Smith. See README
//!   file for copying and redistribution conditions").
//!
//! * The Podvin-Lecomte travel-time solver ([`plfd`]) implements the
//!   method of P. Podvin's Time_3d (`Time_3d_NLL.c`, "Copyright (C) 1993
//!   Pascal Podvin", incorporated in NonLinLoc by A. Lomax) without
//!   translating it:
//!   P. Podvin & I. Lecomte, 1991, Finite difference computation of
//!   traveltimes in very contrasted velocity models: a massively parallel
//!   approach and its associated tools, Geophys. J. Int. 105, 271-284.
//!   Time_3d's header asks: "Please contact P. Podvin if you intend to use
//!   this code for use other than with the NonLinLoc software package".
//!   P. Podvin died in 2024, so the request can no longer be honoured;
//!   Time_3d is distributed in NonLinLoc under the GPL-3, which allows no
//!   further restrictions, and this solver, written from the paper and
//!   from reading Time_3d, is distributed under this crate's GPL-3.0-only
//!   licence with this attribution (see `PORTING.md`).
//!
//! The default travel-time solver is Podvin-Lecomte ([`plfd`]); the other,
//! [`fmm`], is an independent fast-marching implementation. Both are
//! validated against NonLinLoc's C Grid2Time and analytic solutions.
//!
//! This port is distributed under the GNU General Public License, version 3.
//! Deliberate differences from the original are listed in `PORTING.md`.
//!
//! # Pipeline
//!
//! 1. [`velocity::vel2grid`] builds a model grid from a 1D layered model.
//! 2. [`grid2time::grid2time`] computes travel-time (and take-off angle)
//!    grids for each station (Podvin-Lecomte or fast marching).
//! 3. [`locate::locate`] locates events with the oct-tree or grid search,
//!    reading borrowed `f32` or `f64` travel-time grids
//!    ([`grid::TravelTimeGrid`]).
//!
//! No file I/O is needed. [`io`] reads and writes NonLinLoc grid and
//! scatter files, [`hyp`] the hypocenter-phase format, [`control`] control
//! files and [`obs`] NLLOC_OBS picks, for interoperability.

pub mod angles;
mod cfmt;
pub mod control;
pub mod error;
pub mod grid;
pub mod grid2time;
pub mod hyp;
pub mod io;
pub mod locate;
pub mod obs;
pub mod velocity;

#[cfg(test)]
mod testutil;

pub use error::{NllError, Result};
pub use grid::{GridValues, MAX_GRID_NODES, TravelTimeGrid};
pub use grid2time::{
    Station, TimeGrid, TimeGridMode, TimeGridOptions, grid2time, station_from_latlon,
};
pub use locate::{
    DropReason, DuplicatePolicy, EventLocation, Events, Exclude, Gaussian, Gaussian2, IgnoreReason,
    LocateConfig, LocatedArrival, Locations, Method, OctTreeParams, Picks, Reason, Search,
    StationDelay, Status, locate, locate_events,
};
pub use obs::{Arrival, ObsOptions, Observations, PhaseIds, PickColumns, parse_nlloc_obs};
pub use seis_core::grid::GridGeometry;
/// Trilinear interpolation with NonLinLoc's rules (shared).
pub use seis_core::grid::interp;
/// Map projections (`TRANS`; shared).
pub use seis_core::proj::Projection;
/// The travel-time solvers (shared with `seis-octo`).
pub use seis_eikonal::{Solver, fmm, plfd};
pub use velocity::{Layer, ModelGridType, WaveType, vel2grid};
