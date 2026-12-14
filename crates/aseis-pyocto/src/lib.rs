//! Rust port of PyOcto, the high-throughput seismic phase associator of
//! Jannes Münchmeyer: Münchmeyer, J. (2024), PyOcto: A high-throughput
//! seismic phase associator, Seismica 3(1)
//! (<https://seismica.library.mcgill.ca/article/view/1130>).
//! This crate is a translation of PyOcto 0.2.2 (the PyPI package
//! `pyocto==0.2.2`: its C++ core `OctoAssociator.cpp`, `VelocityModel.cpp`
//! and `types.cpp`), whose license follows. The translation is distributed with aseis under the
//! GNU General Public License (GPL-3.0-only); the MIT notice below applies
//! to the original and is kept with it (`LICENSE-PYOCTO`).
//!
//! ```text
//! MIT License
//!
//! Copyright (c) 2023 Jannes Münchmeyer
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.
//! ```
//!
//! # Overview
//!
//! * [`associate`] groups picks ([`Picks`]) recorded at [`Station`]s into
//!   events ([`Association`]) with the settings of a [`Config`], by an
//!   octree (space-time partitioning) search in each time slice.
//! * [`VelocityModel`] predicts arrival times: a homogeneous model
//!   ([`Homogeneous`]), a 1D travel-time table ([`TableModel`] of a
//!   [`TravelTimeTable`]) or one table per station ([`StationTables`]).
//! * [`TravelTimeTable`] reads and writes the original's binary table
//!   files and builds tables from 1D velocity profiles with aseis's 2D
//!   eikonal solvers ([`Solver`]).
//!
//! Time slices are independent and run in parallel on rayon; within a
//! slice the search is sequential, so results are identical for any number
//! of threads. See `PORTING.md` for the differences from the original.

mod associate;
mod config;
mod error;
mod heap;
mod model;
mod picks;
mod table;
mod volume;

pub use associate::{Association, Picks, associate};
pub use config::{Config, MAX_LOCATION_SPLIT_DEPTH, MAX_SLICES};
pub use error::{PyOctoError, Result};
pub use model::{Homogeneous, Phase, Station, StationTables, TableModel, VelocityModel};
pub use table::{MAX_TABLE_NODES, Solver, TravelTimeTable};
pub use volume::Volume;
