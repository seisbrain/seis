//! Text as lxml writes it in a document.

use crate::reader::xml_char;

/// Append `s` to `out` as the text of an element; the first character XML
/// does not allow is the error.
pub fn escape_text(out: &mut String, s: &str) -> Result<(), char> {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => out.push_str("&#13;"),
            c if xml_char(c) => out.push(c),
            c => return Err(c),
        }
    }
    Ok(())
}

/// Append `s` to `out` as the value of an attribute in double quotes; the
/// first character XML does not allow is the error.
pub fn escape_attribute(out: &mut String, s: &str) -> Result<(), char> {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' => out.push_str("&#9;"),
            c if xml_char(c) => out.push(c),
            c => return Err(c),
        }
    }
    Ok(())
}
