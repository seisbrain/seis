//! ISOLA: moment tensors from full waveforms.
//!
//! A Rust rewrite of the inversion of ISOLA by Jiří Zahradník and
//! Efthimios Sokos (Charles University, Prague, and University of Patras),
//! translated from the Fortran and MATLAB of ISOLA-BaBoo 2024:
//!
//! > Zahradník, J. & Sokos, E. (2025). ISOLA-BaBoo codes and data of two
//! > 2025 Anydros earthquake examples. Zenodo.
//! > doi:10.5281/zenodo.16745285. Licensed under the Creative Commons
//! > Attribution 4.0 International licence
//! > (<https://creativecommons.org/licenses/by/4.0/>).
//!
//! The code was translated to Rust and modified (see `PORTING.md` and
//! `LICENSE-ISOLA`); this crate is distributed under the repository's
//! GPL-3.0-only licence. Routines of others that ISOLA bundles (Numerical
//! Recipes, XAPIIR, the decomposition and plotting routines) were not
//! used: their parts here are written from the published mathematics.
//!
//! The method:
//!
//! * Sokos, E. & Zahradník, J. (2008). ISOLA a Fortran code and a Matlab
//!   GUI to perform multiple-point source inversion of seismic data.
//!   *Computers & Geosciences* 34, 967-977.
//! * Zahradník, J. & Sokos, E. (2018). ISOLA code for multiple-point
//!   source modeling: review. In *Moment Tensor Solutions*, Springer.
//! * Zahradník, J. & Sokos, E. (2025). ISOLA 2024. *Seismological Research
//!   Letters* (data covariance types 1-4).
//! * Vackář, J., Burjánek, J., Gallovič, F., Zahradník, J. & Clinton, J.
//!   (2017). Bayesian ISOLA. *Geophys. J. Int.* 210, 693-705 (posterior
//!   and pre-event noise covariance).
//! * Zahradník, J., Sokos, E. & Turhan, F. (2026). ISOLA-BaBoo, a code
//!   for full moment tensor inversion with uncertainty estimation.
//!   *Seismica* 5(1) (Bayesian bootstrap).
//!
//! # Layout
//!
//! * [`driver::run`]: one event, from records and elementary seismograms
//!   (delivered in chunks by an [`driver::Elementary`]) to the best
//!   solution, the space-time grid and the uncertainty.
//! * [`search`]: the grid search (ONEINV, CNSINV, FIXINV).
//! * [`dc`]: the double-couple constraint (LAGRA).
//! * [`covariance`]: data covariance matrices.
//! * [`uncertainty`]: posterior samples, bootstrap weights.
//! * [`basis`]: ISOLA's elementary tensors and QuakeML's order.
//! * [`signal`]: filtering and integration.
//!
//! Trial sources run in parallel on the current rayon pool; random draws
//! come from per-replicate and per-cell streams, so results do not depend
//! on the number of threads.

pub mod basis;
pub mod covariance;
pub mod dc;
pub mod driver;
pub mod error;
pub mod linalg;
pub mod search;
pub mod signal;
pub mod uncertainty;

pub use covariance::Kind;
pub use driver::{Arrays, Elementary, Inputs, Output, Params, Replicates, run};
pub use error::{IsolaError, Result};
pub use search::Mode;
pub use signal::Motion;
