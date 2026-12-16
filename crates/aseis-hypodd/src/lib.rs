//! Double-difference earthquake relocation.
//!
//! A clean-room implementation of the method of HypoDD by Felix Waldhauser
//! (Waldhauser & Ellsworth, 2000, "A double-difference earthquake location
//! algorithm: method and application to the northern Hayward fault,
//! California", BSSA 90(6), 1353-1368; "User Guide to HypoDD Version
//! 2.1b", Waldhauser, 06/2012, extending USGS Open-File Report 01-113,
//! 2001), with the LSQR solver of Paige & Saunders
//! (1982, ACM TOMS 8(1), 43-71, and 8(2), 195-209).
//!
//! HypoDD's source code carries no license and its author asks that
//! modified code not be redistributed. No HypoDD or ph2dt source was read,
//! translated or consulted for this crate. It was written from the papers,
//! the user guide and the example data, and calibrated against the compiled
//! `hypoDD` and `ph2dt` programs used only as black boxes (inputs in,
//! outputs compared).
//! See PORTING.md for the sources and every black-box finding.
//!
//! Modules: [`ph2dt`] (catalog differential times from picks), [`cluster`]
//! (linkage clustering), [`velocity`] (1-D layered travel times and
//! derivatives), [`solver`] (sparse LSQR and SVD), [`relocate`] (the
//! double-difference inversion), [`io`], [`control`] and [`output`] (the
//! original text formats), and [`synthetic`] (deterministic test catalogs).

pub mod cluster;
pub mod control;
pub mod data;
pub mod error;
pub mod geo;
pub mod io;
pub mod output;
pub mod ph2dt;
pub mod relocate;
pub mod solver;
pub mod synthetic;
#[cfg(test)]
mod test_alloc;
pub mod velocity;

pub use cluster::DataTypes;
pub use data::*;
pub use error::{Error, Result};
pub use ph2dt::{Ph2dtConfig, Ph2dtResult, Ph2dtStatus, ph2dt};
pub use relocate::{
    EventStatus, HypoddConfig, IterationSet, PhaseSelection, Relocation, SelectionDetail, Solver,
    StartLocations, relocate, relocate_counted,
};
pub use velocity::{LayeredModel, Ray};
