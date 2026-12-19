//! Errors of the QuakeML reader and writer.

/// Why a document was not read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Not well-formed XML (lxml would fail too).
    Malformed,
    /// Not a QuakeML document (no ``quakeml`` root of the QuakeML
    /// namespace, or no ``eventParameters``).
    NotQuakeMl,
    /// QuakeML that ObsPy's reader refuses (more than one creation info,
    /// quality or uncertainty), or a catalog the writer cannot write
    /// (text XML cannot hold, a bad name or namespace in ``extra``).
    Invalid,
    /// A document this reader does not read as ObsPy would (an encoding
    /// other than UTF-8 or ISO-8859-1, a document type declaration): the
    /// caller reads it with ObsPy.
    Unsupported,
}

impl std::fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed XML",
            Self::NotQuakeMl => "not QuakeML",
            Self::Invalid => "invalid QuakeML",
            Self::Unsupported => "unsupported QuakeML",
        })
    }
}

impl seis_xml::Format for ErrorKind {
    const MALFORMED: Self = Self::Malformed;
    const UNSUPPORTED: Self = Self::Unsupported;
    const NAMESPACE: &'static str = crate::write::BED_NS;
}

/// A document that was not read (or a catalog not written), with the byte
/// offset of the cause in the document (0 for the writer).
pub type Error = seis_xml::XmlError<ErrorKind>;

/// Result of the reader and writer.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display() {
        let e = Error::new(ErrorKind::NotQuakeMl, 3, "no root");
        assert_eq!(e.to_string(), "not QuakeML: no root (at byte 3)");
        for (k, name) in [
            (ErrorKind::Malformed, "malformed XML"),
            (ErrorKind::Invalid, "invalid QuakeML"),
            (ErrorKind::Unsupported, "unsupported QuakeML"),
        ] {
            assert!(Error::new(k, 0, "x").to_string().starts_with(name));
        }
    }
}
