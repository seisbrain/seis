//! Shared numerical building blocks of the aseis program rewrites. Each
//! program is a crate of its own (``aseis-hash``, ``aseis-growclust``, ...)
//! and uses these modules instead of private copies:
//!
//! * [`geom`]: vector geometry and focal mechanism parameterizations.
//! * [`geo`]: flat-earth distances, kilometres-per-degree constants and
//!   angle wrapping, with each port's exact expressions; WGS84 geodesic
//!   distances and azimuths.
//! * [`time`]: civil dates and times (proleptic Gregorian, UTC).
//! * [`stats`]: median and MAD.
//! * [`limits`]: size and offset checks before allocating.
//! * [`rng`]: the deterministic random number generator.

pub mod geo;
pub mod geom;
pub mod limits;
pub mod rng;
pub mod stats;
pub mod time;
