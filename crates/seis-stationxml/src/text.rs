//! The patterns ObsPy's StationXML reader checks with regular expressions,
//! and Python's conversions of strings ([`seis_xml::text`]).

pub use seis_xml::text::*;

/// Whether ``re.match(r"[\w\.\-_]+@[\w\.\-_]+", s)`` matches (ObsPy's
/// e-mail check). Letters and digits are Unicode's, as for Python's
/// ``\w``, which leaves out some of the marks that Rust counts as letters.
pub fn py_email(s: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '-');
    let domain = s.trim_start_matches(word).strip_prefix('@');
    s.starts_with(word) && domain.is_some_and(|d| d.starts_with(word))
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
        for good in ["a.b-c_d@x.org", "a@b trailing", "é@x", "a@\u{661}", "a@b@c"] {
            assert!(py_email(good), "{good}");
        }
        for bad in ["@x", "a@", "a b@x", "é", "a@ b", "", "a«@x"] {
            assert!(!py_email(bad), "{bad}");
        }
        assert!(py_phone("123-4567"));
        assert!(py_phone("1-2\n"));
        assert!(!py_phone("1-2\n\n"));
        assert!(!py_phone("12-"));
        assert!(!py_phone("-1"));
        assert!(!py_phone("1-2-3"));
        assert!(!py_phone("12"));
    }
}
