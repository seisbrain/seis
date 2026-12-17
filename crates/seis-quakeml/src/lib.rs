//! A QuakeML 1.2 reader and writer that reproduce ObsPy's.
//!
//! [`read`] parses a QuakeML document into a [`Store`]: one table per class
//! of ObsPy's event objects (``Catalog``, ``Event``, ``Origin``, ``Pick``,
//! ``Arrival``, ``Magnitude``, ``FocalMechanism``, ``MomentTensor``,
//! ``QuantityError``, ...; [`schema`]), with every field of the basic
//! event description (BED) and the elements and attributes of other
//! namespaces (``extra``). Events are parsed in parallel; the result does
//! not depend on the number of threads. [`write`] writes a store as
//! QuakeML. The Python bindings build ObsPy objects or seis's event tables
//! from a store, and a store from ObsPy objects.
//!
//! Each value follows ObsPy 1.5.2's QuakeML reader and writer
//! (``obspy.io.quakeml.core``), Copyright The ObsPy Development Team,
//! licensed under the GNU Lesser General Public License v3 (LGPL-3.0); see
//! Krischer, L., et al. (2015), ObsPy: a bridge for seismology into the
//! scientific Python ecosystem, Computational Science & Discovery, 8,
//! 014003, doi:10.1088/1749-4699/8/1/014003. This crate is distributed under
//! the repository's GPL-3.0-only license.
//!
//! Text the reader does not convert exactly as Python would (numbers and
//! times in unusual forms, or ones Python refuses) is kept as text
//! ([`store::Cell::Text`]) for the caller to convert with Python, with
//! ObsPy's warnings. Where ObsPy raises, [`read`] returns
//! [`ErrorKind::Invalid`]; documents it does not read as ObsPy would (other
//! encodings, document type declarations) give [`ErrorKind::Unsupported`].
//! The differences from ObsPy are listed in `PORTING.md`.

pub mod dom;
pub mod error;
pub mod pyfmt;
pub mod read;
pub mod schema;
pub mod store;
pub mod write;

#[cfg(test)]
mod tests;

pub use error::{Error, ErrorKind, Result};
pub use read::read;
pub use store::Store;
pub use write::write;
