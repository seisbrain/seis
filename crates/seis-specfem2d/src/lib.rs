//! Waves in a vertical section by spectral elements, as SPECFEM2D computes
//! them: P-SV and SH waves in solids, fluids coupled to them, attenuation,
//! absorbing edges and a free surface over topography.
//!
//! SPECFEM2D 8.1.0, main historical authors Dimitri Komatitsch and Jeroen
//! Tromp, CNRS, France and Princeton University, USA (and many others, see
//! the authors in the original's distribution).
//!
//! > This program is free software; you can redistribute it and/or modify it
//! > under the terms of the GNU General Public License as published by the
//! > Free Software Foundation; either version 3 of the License, or (at your
//! > option) any later version.
//!
//! <https://github.com/SPECFEM/specfem2d>. This is a modified version,
//! rewritten in Rust for seis in 2026; `PORTING.md` lists what is ported and
//! every difference.
//!
//! Komatitsch, D., & Vilotte, J.-P. (1998). The spectral element method: An
//! efficient tool to simulate the seismic response of 2D and 3D geological
//! structures. Bulletin of the Seismological Society of America, 88(2),
//! 368-392.
//!
//! The section is the plane of `x` (horizontal) and `z` (up), and nothing
//! changes across it: a source is an endless line.
//!
//! * [`Mesh`]: elements between a flat bottom and the topography.
//! * [`simulate`]: the motion at places of a mesh from sources in it.

pub mod attenuation;
pub mod gll;
pub mod mesh;
mod run;
mod solver;

pub use mesh::{Material, Mesh, Place, Side};
pub use run::{
    MAX_COURANT, MAX_STEPS, MAX_VALUES, Probe, Quantity, Settings, Source, memory, simulate,
};
pub use solver::Band;

/// Errors of this crate.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A value is not allowed.
    #[error(transparent)]
    Check(#[from] seis_check::CheckError),
    /// The mesh cannot be.
    #[error("{0}")]
    Mesh(String),
    /// A source or a receiver is where it cannot be.
    #[error("{0}")]
    Place(String),
    /// Quality factors that no Zener bodies give.
    #[error("{0}")]
    Attenuation(String),
    /// The motion grew without bound.
    #[error("the simulation became unstable at {time} s: the time step of {step} s is too long")]
    Unstable {
        /// When it was noticed (s after the first step).
        time: String,
        /// The time step (s).
        step: String,
    },
}

/// The result of this crate's functions.
pub type Result<T> = std::result::Result<T, Error>;

/// Which waves are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waves {
    /// P and SV waves, moving in the section.
    Psv,
    /// SH waves, moving across it. Fluids do not carry them.
    Sh,
}
