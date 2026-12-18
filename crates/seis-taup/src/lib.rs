//! Travel times, ray parameters and angles of seismic phases in spherical
//! 1D models: a Rust port of ObsPy's TauP (`obspy.taup`).
//!
//! ObsPy's TauP is Copyright The ObsPy Development Team, distributed under
//! the GNU Lesser General Public License v3; it started as a port of the
//! Java TauP Toolkit of Crotwell, H. P., T. J. Owens, and J. Ritsema
//! (1999), The TauP Toolkit: Flexible seismic travel-time and ray-path
//! utilities, Seismological Research Letters, 70(2), 154-160,
//! doi:10.1785/gssrl.70.2.154, itself under the GNU Lesser General Public
//! License. The method is that of Buland, R., and C. H. Chapman (1983),
//! The computation of seismic travel times, Bulletin of the Seismological
//! Society of America, 73(5), 1271-1302. This crate is a derivative work
//! of ObsPy's TauP, licensed, as the LGPL permits, under the GNU General
//! Public License (GPL-3.0-only).
//!
//! # Overview
//!
//! * [`velocity`] reads `.nd` and `.tvel` files into a [`Profile`] and
//!   builds the [`VelocityModel`] of its layers.
//! * [`slowness`] samples the model in slowness ([`SlownessModel`]),
//!   [`branch`] and [`model`] build the tau branches ([`TauModel`]) and
//!   correct them for a source and receiver depth.
//! * [`phase`] reads phase names into branch sequences
//!   ([`SeismicPhase`]) and computes their arrivals.
//! * [`Model`] ties these together with a cache of depth-corrected
//!   models, and [`travel_times`] and [`first_arrivals`] compute many
//!   at once in parallel.
//!
//! Units are TauP's: depths in km, distances in degrees (input) or radians
//! (purist distance), ray parameters in s/rad, angles in degrees. See
//! `PORTING.md` for the differences from ObsPy.
//!
//! Ray paths and pierce points are not ported yet; they would follow
//! ObsPy's `TauBranch.path` and `SeismicPhase.calc_path_from_arrival` on
//! the same [`SeismicPhase`].

pub mod branch;
mod brent;
pub mod error;
pub mod model;
pub mod phase;
pub mod slowness;
mod travel;
mod util;
pub mod velocity;

pub use error::{Result, TaupError};
pub use model::TauModel;
pub use phase::{Arrival, RAY_PARAM_TOL, SeismicPhase};
pub use slowness::{Sampling, SlownessModel};
pub use travel::{
    BUILTIN, FirstArrivals, Model, Query, Row, TravelTimes, builtin, first_arrivals,
    first_arrivals_by, phase_names, travel_times, travel_times_by,
};
pub use velocity::{Profile, VelocityModel, Wave, parse_nd, parse_tvel};
