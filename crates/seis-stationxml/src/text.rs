//! The patterns ObsPy's StationXML reader checks with regular expressions,
//! and Python's conversions of strings ([`seis_xml::text`]).

pub use seis_xml::text::*;

/// Whether ``re.match(r"[\w\.\-_]+@[\w\.\-_]+", s)`` matches (ObsPy's
/// e-mail check); `None` for non-ASCII text, where Python's ``\w`` takes
/// Unicode letters.
pub fn py_email(s: &str) -> Option<bool> {
    if !s.is_ascii() {
        return None;
    }
    let word = |c: &u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-');
    let b = s.as_bytes();
    let n = b.iter().take_while(|c| word(c)).count();
    Some(n > 0 && b.get(n) == Some(&b'@') && b.get(n + 1).is_some_and(word))
}

/// Whether ``re.match("^[0-9]+-[0-9]+$", s)`` matches (ObsPy's phone
/// number check; ``$`` also matches before a final newline).
pub fn py_phone(s: &str) -> bool {
    let s = s.strip_suffix('\n').unwrap_or(s);
    let Some((a, b)) = s.split_once('-') else {
        return false;
    };
    let digits = |x: &str| !x.is_empty() && x.bytes().all(|c| c.is_ascii_digit());
    digits(a) && digits(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emails_and_phones() {
        assert_eq!(py_email("a.b-c_d@x.org"), Some(true));
        assert_eq!(py_email("a@b trailing"), Some(true));
        assert_eq!(py_email("@x"), Some(false));
        assert_eq!(py_email("a@"), Some(false));
        assert_eq!(py_email("a b@x"), Some(false));
        assert_eq!(py_email("é@x"), None);
        assert!(py_phone("123-4567"));
        assert!(py_phone("1-2\n"));
        assert!(!py_phone("1-2\n\n"));
        assert!(!py_phone("12-"));
        assert!(!py_phone("-1"));
        assert!(!py_phone("1-2-3"));
        assert!(!py_phone("12"));
    }
}
