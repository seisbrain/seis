//! Green's-function stores: the exact whole-space engine and synthetic
//! seismograms from the basis traces of a layered store.
//!
//! A store holds displacement for a step source, in basis components
//! ([`basis`]: ``ZSS RSS TSS ZDS RDS TDS ZDD RDD ZEX REX`` for moment
//! tensors, ``ZVF RVF ZHF RHF THF`` for forces) on a grid of source depth,
//! receiver depth and distance. This crate computes such traces for a
//! homogeneous whole space ([`wholespace`], Aki and Richards, 2002), and
//! turns stored traces into seismograms ([`synth`]): interpolation
//! ([`interp`]), resampling ([`resample`]), combination for a moment
//! tensor or force at an azimuth, convolution with a source time function
//! ([`stf`]), differentiation and rotation. Engines share first-arrival
//! times ([`traveltime`]) and their band limit and FFT length
//! ([`band`]). The store itself (blocks, index, files) lives in Python
//! (``seis.synthetic``).
//!
//! Reference: Aki, K. and Richards, P. G. (2002). Quantitative
//! Seismology, 2nd ed. University Science Books. Eqs. 4.23 and 4.29–4.33.

pub mod band;
pub mod basis;
pub mod error;
pub mod interp;
pub mod resample;
pub mod stf;
pub mod synth;
pub mod traveltime;
pub mod wholespace;

pub use error::{GreensError, Result};
