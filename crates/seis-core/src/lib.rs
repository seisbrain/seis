//! Shared numerical building blocks of the seis program rewrites. Each
//! program is a crate of its own (``seis-hash``, ``seis-growclust``, ...)
//! and uses these modules instead of private copies:
//!
//! * [`geom`]: vector geometry and focal mechanism parameterizations.
//! * [`geo`]: flat-earth distances, kilometres-per-degree constants and
//!   angle wrapping, with each port's exact expressions; WGS84 geodesic
//!   distances and azimuths.
//! * [`time`]: civil dates and times (proleptic Gregorian, UTC).
//! * [`stats`]: median and MAD.
//! * [`env`]: the on/off rule of the environment switches of the tests.
//! * [`limits`]: size and offset checks before allocating.
//! * [`rng`]: the deterministic random number generator.
//! * [`ray`]: `LAYERTRACE`, a ray through one layer of a 1D model.
//! * [`proj`]: map projections (NonLinLoc's `TRANS` transforms and
//!   GrowClust3D's PROJ projections) and their text forms.
//! * [`grid`]: regular grids: geometry, borrowed values, NonLinLoc grid
//!   headers and `.buf` files, trilinear interpolation and packed take-off
//!   angles.
//! * [`text`]: decoding and line endings of text files, and atomic writes.
//! * [`units`]: lengths in messages, in seis's metres.

pub mod env;
pub mod geo;
pub mod geom;
pub mod grid;
pub mod limits;
pub mod proj;
pub mod ray;
pub mod rng;
pub mod stats;
pub mod text;
pub mod time;
pub mod units;
