//! The error of a document that was not read, shared by the XML formats.

use std::fmt::{Debug, Display};

/// An XML document format, named by its kinds of error, whose `Display`
/// starts the message (``not StationXML``).
pub trait Format: Copy + Debug + Display {
    /// Not well-formed XML (lxml would fail too).
    const MALFORMED: Self;
    /// A document this reader does not read as the original would (an
    /// encoding, a document type declaration): the caller falls back.
    const UNSUPPORTED: Self;
    /// The namespace of the format's elements.
    const NAMESPACE: &'static str;
}

/// A document that was not read (or not written), with the byte offset of
/// the cause (0 for a writer).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{kind}: {message} (at byte {position})")]
pub struct XmlError<K> {
    /// What kind of problem.
    pub kind: K,
    /// The byte offset in the document.
    pub position: usize,
    /// What was wrong.
    pub message: String,
}

impl<K> XmlError<K> {
    /// An error of `kind` at `position`.
    pub fn new(kind: K, position: usize, message: impl Into<String>) -> Self {
        Self {
            kind,
            position,
            message: message.into(),
        }
    }
}

/// Result of reading a document of the format `K`.
pub type Result<T, K> = std::result::Result<T, XmlError<K>>;
