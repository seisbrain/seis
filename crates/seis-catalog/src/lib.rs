//! Statistics of earthquake catalogs.
//!
//! * [`magnitude`]: the completeness magnitude (maximum curvature, goodness
//!   of fit, stability of b), and the b-value of the Gutenberg-Richter law
//!   by maximum likelihood, from magnitudes above the completeness
//!   magnitude or from positive magnitude differences.
//! * [`decluster`]: which events are main shocks and which belong to one, by
//!   windows, by links or by nearest neighbours.
//!
//! The methods are written from the papers each function names. What
//! differs from them is in this crate's `PORTING.md`. Bad input is a
//! [`CheckError`].

pub mod decluster;
pub mod magnitude;

pub use magnitude::{
    BPositive, BValue, Completeness, Method, Params, b_positive, b_value, completeness_magnitude,
};
pub use seis_check::{CheckError, Result};
