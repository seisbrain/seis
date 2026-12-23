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
//!
//! The methods are written from the papers each function names, and
//! [`planes`] also from the program of its authors (Sandro Truttmann,
//! hypo_fault_imaging 0.1.1, GPL-3.0), and [`etas`] from that of Leila
//! Mizrahi and others (etas 4.1.0, MIT). What differs from them is in this
//! crate's `PORTING.md`. Bad input is a [`CheckError`].

pub mod decluster;
pub mod etas;
pub mod magnitude;
pub mod planes;

pub use magnitude::{
    BPositive, BValue, Completeness, Method, Params, b_positive, b_value, completeness_magnitude,
};
pub use seis_check::{CheckError, Result};
