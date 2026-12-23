//! Statistics of earthquake catalogs.
//!
//! * [`magnitude`]: the completeness magnitude (maximum curvature, goodness
//!   of fit, stability of b), and the b-value of the Gutenberg-Richter law
//!   by maximum likelihood, from magnitudes above the completeness
//!   magnitude or from positive magnitude differences.
//! * [`decluster`]: which events are main shocks and which belong to one, by
//!   windows, by links or by nearest neighbours.
//! * [`etas`]: the ETAS model of background events and aftershocks, fitted to
//!   a catalog, and random catalogs of it.
//! * [`planes`]: a plane through the events around each event, with its
//!   uncertainty from the location errors.
//! * [`faults`]: the planes that groups of events lie on, and which event is
//!   on which.
//!
//! The methods are written from the papers each function names. [`planes`] is
//! also from the program of its authors (Sandro Truttmann, hypo_fault_imaging
//! 0.1.1, GPL-3.0), and so are [`faults`] (FaultNVC 0.2.0, Copyright (c) 2024
//! National Institute of Advanced Industrial Science and Technology (AIST),
//! BSD-3-Clause, `LICENSE-FAULTNVC` in this crate) and [`etas`] (etas 4.1.0 by
//! Leila Mizrahi and others, MIT, `LICENSE-ETAS`). What differs from them is in
//! this crate's `PORTING.md`. Bad input is a [`CheckError`].

pub mod decluster;
pub mod etas;
pub mod faults;
mod hdbscan;
pub mod magnitude;
pub mod planes;

pub use magnitude::{
    BPositive, BValue, Completeness, Method, Params, b_positive, b_value, completeness_magnitude,
};
pub use seis_check::{CheckError, Result};
