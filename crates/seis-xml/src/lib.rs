//! What the readers and writers of XML formats (StationXML, QuakeML) share:
//! the text of a document ([`decode`]), a pull reader with namespaces and
//! lxml's checks ([`Xml`]), the error of a document that was not read
//! ([`XmlError`]), numbers, text and dates converted as Python and ObsPy
//! convert them, from text ([`text`], [`date`]) and to text ([`pyfmt`]),
//! and text as lxml escapes it ([`escape_text`], [`escape_attribute`]).
//!
//! A format is its enumeration of the kinds of error ([`Format`]).
//!
//! The readers reproduce ObsPy 1.5.2's, Copyright The ObsPy Development
//! Team, licensed under the GNU Lesser General Public License v3
//! (LGPL-3.0); see Krischer, L., et al. (2015), ObsPy: a bridge for
//! seismology into the scientific Python ecosystem, Computational Science &
//! Discovery, 8, 014003, doi:10.1088/1749-4699/8/1/014003. This crate is
//! distributed under the repository's GPL-3.0-only license.

pub mod date;
mod decode;
mod error;
mod escape;
pub mod pyfmt;
mod reader;
pub mod text;

#[cfg(test)]
mod tests;

pub use decode::decode;
pub use error::{Format, Result, XmlError};
pub use escape::{escape_attribute, escape_text};
pub use reader::{Binding, Elem, Tok, Xml, check_document, xml_char};
