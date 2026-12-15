//! Errors of the StationXML reader.

/// Why a document was not read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Not well-formed XML (lxml would fail too).
    Malformed,
    /// Not an FDSN StationXML document (no ``FDSNStationXML`` root).
    NotStationXml,
    /// Well-formed StationXML that ObsPy's reader refuses (a missing code,
    /// station coordinates, a stage number, ...).
    Invalid,
    /// Something this reader does not reproduce exactly: an encoding other
    /// than UTF-8 or ISO-8859-1, a DTD, non-ASCII numbers, values ObsPy
    /// reads with a warning, ... The caller reads such documents with
    /// ObsPy.
    Unsupported,
}

/// A document that was not read, with the byte offset of the cause.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}: {message} (at byte {position})", kind_name(*kind))]
pub struct Error {
    /// What kind of problem.
    pub kind: ErrorKind,
    /// The byte offset in the document.
    pub position: usize,
    /// What was wrong.
    pub message: String,
}

fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Malformed => "malformed XML",
        ErrorKind::NotStationXml => "not StationXML",
        ErrorKind::Invalid => "invalid StationXML",
        ErrorKind::Unsupported => "unsupported StationXML",
    }
}

impl Error {
    /// An error of `kind` at `position`.
    pub fn new(kind: ErrorKind, position: usize, message: impl Into<String>) -> Self {
        Self {
            kind,
            position,
            message: message.into(),
        }
    }
}

/// Result of the reader.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display() {
        let cases = [
            (ErrorKind::Malformed, "malformed XML: x (at byte 3)"),
            (ErrorKind::NotStationXml, "not StationXML: x (at byte 3)"),
            (ErrorKind::Invalid, "invalid StationXML: x (at byte 3)"),
            (
                ErrorKind::Unsupported,
                "unsupported StationXML: x (at byte 3)",
            ),
        ];
        for (kind, text) in cases {
            assert_eq!(Error::new(kind, 3, "x").to_string(), text);
        }
    }
}
