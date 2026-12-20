//! An FDSN StationXML reader that reproduces ObsPy's, and a writer.
//!
//! [`read`] parses a StationXML 1.0, 1.1 or 1.2 document into a
//! [`Document`]: network, station and channel epochs with the attributes
//! seis needs (codes, epochs, coordinates, sample rates), every response
//! as ObsPy's reader would hold it ([`model::Response`]), and where each
//! is in the text. [`compile::compile`] turns a response into the columns of
//! seis's response evaluation (`seis-response`). Stations are parsed in
//! parallel; the result does not depend on the number of threads. What is
//! not kept is not checked. [`write()`] writes a document that was
//! read, or some of its networks, stations and channels, with everything
//! the file says about them; [`write_new`] writes a new document of
//! networks, stations and channels with coordinates.
//!
//! Each value follows ObsPy 1.5.2's reader (``obspy.io.stationxml.core``,
//! and the ``Response._attempt_to_fix_units`` and response compilation
//! rules), Copyright The ObsPy Development Team, licensed under the GNU
//! Lesser General Public License v3 (LGPL-3.0); see Krischer, L., et al.
//! (2015), ObsPy: a bridge for seismology into the scientific Python
//! ecosystem, Computational Science & Discovery, 8, 014003,
//! doi:10.1088/1749-4699/8/1/014003. This crate is distributed under the
//! repository's GPL-3.0-only license.
//!
//! Where ObsPy raises, [`read`] returns [`ErrorKind::Invalid`]; where ObsPy
//! warns, or where this reader does not decide what ObsPy would do (other
//! encodings, DTDs, non-ASCII numbers, unusual enumeration values), it
//! returns [`ErrorKind::Unsupported`]. Callers read such documents with
//! ObsPy. See `PORTING.md`.

pub mod compile;
pub mod error;
pub mod index;
pub mod model;
pub mod parse;
pub mod text;
pub mod time;
pub mod write;

#[cfg(test)]
mod tests;

use std::borrow::Cow;

pub use error::{Error, ErrorKind, Result};
pub use model::Document;
pub use write::{write, write_new};

/// Read the StationXML document `bytes`: its text (decoded, without a byte
/// order mark) and the [`Document`]. Stations are read in parallel on the
/// current rayon pool when `parallel` is set.
pub fn read(bytes: &[u8], parallel: bool) -> Result<(Cow<'_, str>, Document)> {
    let text = seis_xml::decode::<ErrorKind>(bytes)?;
    let doc = parse::parse(&text, parallel)?;
    Ok((text, doc))
}
