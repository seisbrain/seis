//! Shared numerical building blocks of the seis program rewrites. Each
//! program is a crate of its own (``seis-hash``, ``seis-growclust``, ...)
//! and uses these modules instead of private copies:
//!
//! * [`geom`]: vector geometry, the eigenvectors of a symmetric 3x3 matrix
//!   and focal mechanism parameterizations.
//! * [`tensor`]: moment tensors, those of double couples and their parts,
//!   planes and axes.
//! * [`geo`]: flat-earth distances, kilometres-per-degree constants and
//!   angle wrapping, with each port's exact expressions; WGS84 geodesic
//!   distances and azimuths.
//! * [`frame`]: a local frame in kilometres.
//! * [`neighbors`]: the neighbors of points in space, nearest first.
//! * [`groups`]: points joined into groups, pair by pair.
//! * [`lsqr`]: a sparse matrix and LSQR.
//! * [`time`]: civil dates and times (proleptic Gregorian, UTC).
//! * [`stats`]: median and MAD.
//! * [`brent`]: Brent's root finder, as SciPy's `brentq`.
//! * [`rng`]: the deterministic random number generator.
//! * [`ray`]: rays through 1D models: `LAYERTRACE`, tables of first
//!   arrivals from a fan of rays, and first arrivals in constant layers.
//! * [`proj`]: map projections (NonLinLoc's `TRANS` transforms and
//!   GrowClust3D's PROJ projections) and their text forms.
//! * [`grid`]: regular grids: geometry, borrowed values, NonLinLoc grid
//!   headers and `.buf` files, trilinear interpolation and packed take-off
//!   angles.
//! * [`text`]: decoding and line endings of text files, fixed-column
//!   records and the numbers in them, and atomic writes.
//! * [`units`]: lengths in messages, in seis's metres.
//!
//! Original software and copyright of the code moved here from the ports:
//!
//! * NonLinLoc, Copyright (C) 1999-2026 Anthony Lomax (ALomax Scientific,
//!   <http://alomax.net/nlloc>) and contributors, distributed under the
//!   GNU General Public License, version 3: the `TRANS` projections and
//!   their text forms ([`proj`]; `GridLib.c`, and NonLinLoc's
//!   `map_project.c`, a subset of GMT's `gmt_map.c` selected and adapted by
//!   A. Lomax, "Copyright (c) 1991-1995 by P. Wessel and W. H. F. Smith.
//!   See README file for copying and redistribution conditions"), the grid
//!   header, `.buf` file and packed take-off angle formats and the grid
//!   interpolation ([`grid`]).
//! * GrowClust3D.jl, Copyright Daniel T. Trugman, with Calum J.
//!   Chamberlain, Alexandros Savvaidis and Anthony Lomax, distributed under
//!   the GNU General Public License v3: the choice, parameters and
//!   rotation of the PROJ projections it uses (`projection.jl`) and its
//!   reading of NonLinLoc projections (`nllgrid.jl`; [`proj`]).
//! * GrowClust, Copyright 2016-2024 Daniel T. Trugman (with Peter M.
//!   Shearer), distributed under the GNU General Public License v3, and
//!   HASH v1.2 by Jeanne L. Hardebeck and Peter M. Shearer, a US Government
//!   public domain work: `LAYERTRACE` and what their tables of first
//!   arrivals share (`DEPTABLE`, `GET_TT_FAST`; `MK_TABLE`, `GET_TTS`)
//!   ([`ray`]; `vel_subs.f90`, `growclust.f90` and `vel_subs.f`); from HASH also the fault-vector conversions and the
//!   minimum rotation angle (`FPCOOR`, `TO_CAR`, `CROSS` in `util_subs.f`,
//!   `MECH_ROT` in `uncert_subs.f`; [`geom`]).
//!
//! [`geo`], [`stats`] and [`time`] keep the expressions and rules of each
//! port (GrowClust, NonLinLoc, Hypoinverse, a US Government public domain
//! work, and seis's clean-room HypoDD), with Howard Hinnant's public domain
//! calendar algorithms. [`frame`], [`neighbors`], [`groups`] and [`lsqr`] are
//! seis's own, from its clean-room HypoDD. The projection formulas of [`proj`]
//! follow Karney (2011) and Snyder (1987), with PROJ's ellipsoid
//! constants, and
//! [`rng`] follows D. Blackman and S. Vigna's public domain xoshiro256**
//! and SplitMix64 reference code. The parts from GPL-3 programs are
//! derivative works, and this crate is distributed under the GNU General
//! Public License, version 3 (GPL-3.0-only).

pub mod brent;
pub mod frame;
pub mod geo;
pub mod geom;
pub mod grid;
pub mod groups;
pub mod lsqr;
pub mod neighbors;
pub mod proj;
pub mod ray;
pub mod rng;
pub mod stats;
pub mod tensor;
pub mod text;
pub mod time;
pub mod units;
