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

/// A document that was not read (or a catalog not written), with the byte
/// offset of the cause in the document (0 for the writer).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}: {message} (at byte {position})", kind_name(*kind))]
pub struct Error {
    pub kind: ErrorKind,
    pub position: usize,
    pub message: String,
}

fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Malformed => "malformed XML",
        ErrorKind::NotQuakeMl => "not QuakeML",
        ErrorKind::Invalid => "invalid QuakeML",
        ErrorKind::Unsupported => "unsupported QuakeML",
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

impl From<seis_stationxml::Error> for Error {
    fn from(e: seis_stationxml::Error) -> Self {
        let kind = match e.kind {
            seis_stationxml::ErrorKind::Unsupported => ErrorKind::Unsupported,
            _ => ErrorKind::Malformed,
        };
        Self::new(kind, e.position, e.message)
    }
}

/// Result of the reader and writer.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_and_conversion() {
        let e = Error::new(ErrorKind::NotQuakeMl, 3, "no root");
        assert_eq!(e.to_string(), "not QuakeML: no root (at byte 3)");
        for (k, name) in [
            (ErrorKind::Malformed, "malformed XML"),
            (ErrorKind::Invalid, "invalid QuakeML"),
            (ErrorKind::Unsupported, "unsupported QuakeML"),
        ] {
            assert!(Error::new(k, 0, "x").to_string().starts_with(name));
        }
        let s = seis_stationxml::Error::new(seis_stationxml::ErrorKind::Unsupported, 1, "enc");
        assert_eq!(Error::from(s).kind, ErrorKind::Unsupported);
        let s = seis_stationxml::Error::new(seis_stationxml::ErrorKind::Invalid, 1, "x");
        assert_eq!(Error::from(s).kind, ErrorKind::Malformed);
    }
}
