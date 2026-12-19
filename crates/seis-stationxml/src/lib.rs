//! An FDSN StationXML reader that reproduces ObsPy's, and a writer.
//!
//! [`read`] parses a StationXML 1.0, 1.1 or 1.2 document into a
//! [`Document`]: network, station and channel epochs with the attributes
//! seis needs (codes, epochs, coordinates, sample rates), every response
//! as ObsPy's reader would hold it ([`model::Response`]), and the byte
//! range of every element. [`compile::compile`] turns a response into the
//! columns of seis's response evaluation (`seis-response`), and
//! [`fragment`] cuts a network, station or channel out of the document so
//! that ObsPy's own reader can build that part (seis's lazy
//! ``Inventory``). Stations are parsed in parallel; the result does not
//! depend on the number of threads. [`write()`] writes a document that was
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

/// What [`fragment`] cuts out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The root without its networks (``Source``, ``Created``, ...).
    Root,
    /// A network without its stations.
    Network(usize),
    /// A station without its channels.
    Station(usize),
    /// A channel.
    Channel(usize),
}

/// `text[range]` without the ranges `holes` (sorted, inside `range`).
fn without(
    text: &[u8],
    range: std::ops::Range<usize>,
    holes: &[std::ops::Range<usize>],
    out: &mut Vec<u8>,
) {
    let mut at = range.start;
    for h in holes {
        out.extend_from_slice(&text[at..h.start]);
        at = h.end;
    }
    out.extend_from_slice(&text[at..range.end]);
}

/// A well-formed XML document (UTF-8, without a declaration) holding
/// `part` of `doc`, read from `text` (the UTF-8 text [`read`] returned),
/// inside the start tags of its ancestors, so that it has the namespace
/// declarations it has in the document. The part is the only child of
/// each ancestor.
///
/// # Panics
///
/// If the index in `part` is out of range.
#[must_use]
pub fn fragment(text: &[u8], doc: &Document, part: Part) -> Vec<u8> {
    let mut out = Vec::new();
    let root = &doc.root;
    let mut ancestors = vec![root];
    match part {
        Part::Root => {
            without(text, root.element.clone(), &doc.root_children, &mut out);
            return out;
        }
        Part::Network(i) => {
            let n = &doc.networks[i];
            out.extend_from_slice(&text[root.tag.clone()]);
            without(text, n.place.element.clone(), &n.children, &mut out);
        }
        Part::Station(i) => {
            let s = &doc.stations[i];
            let n = &doc.networks[s.network].place;
            out.extend_from_slice(&text[root.tag.clone()]);
            out.extend_from_slice(&text[n.tag.clone()]);
            ancestors.push(n);
            without(text, s.place.element.clone(), &s.children, &mut out);
        }
        Part::Channel(i) => {
            let c = &doc.channels[i];
            let s = &doc.stations[c.station];
            let n = &doc.networks[s.network].place;
            for p in [root, n, &s.place] {
                out.extend_from_slice(&text[p.tag.clone()]);
            }
            ancestors.extend([n, &s.place]);
            out.extend_from_slice(&text[c.place.element.clone()]);
        }
    }
    for p in ancestors.iter().rev() {
        out.extend_from_slice(b"</");
        out.extend_from_slice(p.qname.as_bytes());
        out.push(b'>');
    }
    out
}
