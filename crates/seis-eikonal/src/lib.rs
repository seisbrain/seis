//! First-arrival travel times on 2D and 3D grids of cell slowness, as in
//! NonLinLoc's Grid2Time: the Podvin-Lecomte finite differences ([`plfd`])
//! and an independent fast-marching solver ([`fmm`]). The travel-time grids
//! of `seis-nonlinloc` and the tables of `seis-octo` are computed with
//! them.
//!
//! The solvers were written for `seis-nonlinloc`. `PORTING.md` in their
//! documentation is that crate's, which also holds the tests against
//! analytic solutions and the original programs (`tests/accuracy.rs`,
//! `tests/grids.rs` and `tests/plfd.rs`).
//!
//! Original software and copyright:
//!
//! * NonLinLoc, Copyright (C) 1999-2026 Anthony Lomax (ALomax Scientific,
//!   <http://alomax.net/nlloc>) and contributors, distributed under the
//!   GNU General Public License, version 3.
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
//!   licence with this attribution.
//!
//! This crate is distributed under the GNU General Public License,
//! version 3.

mod eikonal;
mod error;
pub mod fmm;
pub mod plfd;
mod solver;

pub use eikonal::check_slowness;
pub use error::{EikonalError, Result};
pub use solver::Solver;
