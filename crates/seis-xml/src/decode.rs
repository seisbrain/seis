//! The text of a document, by its declared encoding.

use std::borrow::Cow;

use crate::error::{Format, Result, XmlError};

/// The declared encoding of `bytes` (from an XML declaration at the start).
fn declared_encoding(bytes: &[u8]) -> Option<String> {
    if !bytes.starts_with(b"<?xml") {
        return None;
    }
    let end = bytes.windows(2).position(|w| w == b"?>")?;
    let decl = std::str::from_utf8(&bytes[..end]).ok()?;
    let i = decl.find("encoding")?;
    let rest = decl[i + "encoding".len()..]
        .trim_start()
        .strip_prefix('=')?
        .trim_start();
    let quote = rest.chars().next().filter(|c| *c == '"' || *c == '\'')?;
    let value = &rest[1..];
    Some(value[..value.find(quote)?].to_ascii_lowercase())
}

/// `bytes` as text, decoded as lxml would decode it: UTF-8 (the default),
/// ISO-8859-1 (which IRIS's web services declare) or ASCII. A UTF-8 byte
/// order mark is skipped.
pub fn decode<K: Format>(bytes: &[u8]) -> Result<Cow<'_, str>, K> {
    let malformed = |at, message| XmlError::new(K::MALFORMED, at, message);
    let unsupported = |message: String| XmlError::new(K::UNSUPPORTED, 0, message);
    if bytes.starts_with(&[0xfe, 0xff]) || bytes.starts_with(&[0xff, 0xfe]) {
        return Err(unsupported("UTF-16 documents are not supported".into()));
    }
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        // (Character data before the root, which quick-xml would skip.)
        return Err(malformed(0, "a second byte order mark"));
    }
    let utf8 = || {
        std::str::from_utf8(bytes)
            .map(Cow::Borrowed)
            .map_err(|e| malformed(e.valid_up_to(), "invalid UTF-8"))
    };
    match declared_encoding(bytes).as_deref() {
        None | Some("utf-8" | "utf8") => utf8(),
        Some("iso-8859-1" | "iso8859-1" | "iso_8859-1" | "latin-1" | "latin1" | "l1") => {
            Ok(if bytes.is_ascii() {
                // (ASCII is valid UTF-8.)
                utf8()?
            } else {
                Cow::Owned(bytes.iter().map(|&b| char::from(b)).collect())
            })
        }
        Some("us-ascii" | "ascii") if bytes.is_ascii() => utf8(),
        Some(other) => Err(unsupported(format!("encoding {other:?} is not supported"))),
    }
}
