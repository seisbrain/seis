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

impl std::fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed XML",
            Self::NotStationXml => "not StationXML",
            Self::Invalid => "invalid StationXML",
            Self::Unsupported => "unsupported StationXML",
        })
    }
}

impl seis_xml::Format for ErrorKind {
    const MALFORMED: Self = Self::Malformed;
    const UNSUPPORTED: Self = Self::Unsupported;
    const NAMESPACE: &'static str = "http://www.fdsn.org/xml/station/1";
}

/// A document that was not read, with the byte offset of the cause.
pub type Error = seis_xml::XmlError<ErrorKind>;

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
