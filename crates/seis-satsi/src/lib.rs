//! SATSI: the stress tensor of a group of focal mechanisms, or of many groups
//! with the stresses of neighbours drawn together.
//!
//! A Rust rewrite of the inversion of pySATSI 0.2.6 by Robert Skoumal,
//! Jeanne Hardebeck and Andrew Michael (U.S. Geological Survey), which is in
//! the public domain in the United States and under CC0 1.0 elsewhere
//! (<https://code.usgs.gov/esc/pySATSI>). `PORTING.md` lists what was
//! translated, what was written from the papers, and every deliberate
//! difference. This crate is under the repository's GPL-3.0-only licence.
//!
//! The method:
//!
//! * Michael, A. J. (1984). Determination of stress from slip data: faults
//!   and folds. *J. Geophys. Res.* 89, 11517-11526 (the linear inversion).
//! * Michael, A. J. (1987). Use of focal mechanisms to determine stress: a
//!   control study. *J. Geophys. Res.* 92, 357-368 (the bootstrap, with
//!   either nodal plane as the fault).
//! * Hardebeck, J. L. & Michael, A. J. (2006). Damped regional-scale stress
//!   inversions. *J. Geophys. Res.* 111, B11310 (SATSI).
//! * Vavryčuk, V. (2014). Iterative joint inversion for stress and fault
//!   orientations from focal mechanisms. *Geophys. J. Int.* 199, 69-77 (the
//!   fault instability).
//! * Lund, B. & Townend, J. (2007). Calculating horizontal stress
//!   orientations with full or partial knowledge of the tectonic stress
//!   tensor. *Geophys. J. Int.* 170, 1328-1335 (SHmax).
//!
//! # Layout
//!
//! * [`run`] and [`run_field`]: checks, bootstrap samples, iterations and
//!   averages, for one group and for many.
//! * `field`: the least squares of many groups at once, and the choice of the
//!   damping between neighbours.
//! * [`stress`]: the least squares of a set of fault planes, and the axes and
//!   shape of a stress tensor.
//! * [`planes`]: the instability of a plane and the probability that it is
//!   the fault.
//!
//! Vectors are north, east, down ([`seis_core::geom`]); tensors are in
//! QuakeML's order `rr, tt, pp, rt, rp, tp` ([`seis_core::tensor`]), with
//! tension positive. Bootstrap samples run in parallel on the current rayon
//! pool, each with a random stream of its own, so results do not depend on
//! the number of threads.

mod driver;
mod field;
pub mod planes;
pub mod stress;

pub use driver::{
    FieldOutput, GroupStress, MAX_BOOTSTRAP, MAX_MECHANISMS, MeanAxis, Mechanisms, Output, Params,
    Planes, SatsiError, run, run_field,
};
pub use field::{Groups, MAX_GROUPS, Trial};
