//! Python's ``float()`` and ``int()`` of a string, and ``str.strip()``, as
//! ObsPy's StationXML reader applies them to element text and attributes.
//!
//! Only ASCII input is decided here. Python also accepts non-ASCII digits
//! and whitespace (``float("１")`` is 1.0), which this module reports as
//! [`Num::Unsure`] so that the reader can leave such a document to ObsPy.

/// The outcome of parsing a number as Python would.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Num<T> {
    /// Python returns this value.
    Ok(T),
    /// Python raises ``ValueError``.
    Invalid,
    /// Not decided here (non-ASCII text, or an integer beyond `i64`).
    Unsure,
}

/// Python's ``str.isspace()`` for ASCII characters.
pub fn is_py_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f)
}

/// ``s.strip()`` for ASCII whitespace, and whether `s` is ASCII (Python
/// strips Unicode whitespace too, so non-ASCII text is not decided).
fn strip_ascii(s: &str) -> Option<&str> {
    if !s.is_ascii() {
        return None;
    }
    let b = s.as_bytes();
    let start = b.iter().position(|&c| !is_py_space(c)).unwrap_or(b.len());
    let end = b
        .iter()
        .rposition(|&c| !is_py_space(c))
        .map_or(start, |e| e + 1);
    Some(&s[start..end])
}

/// Python's ``str.strip()`` (``None`` for non-ASCII text, which Python
/// strips with its own Unicode tables).
pub fn py_strip(s: &str) -> Option<&str> {
    strip_ascii(s)
}

/// The end of a run of digits with single underscores between them
/// (Python's ``digitpart``) starting at `i`, or `None`.
fn digitpart(b: &[u8], mut i: usize) -> Option<usize> {
    if i >= b.len() || !b[i].is_ascii_digit() {
        return None;
    }
    i += 1;
    loop {
        match b.get(i) {
            Some(c) if c.is_ascii_digit() => i += 1,
            Some(b'_') if b.get(i + 1).is_some_and(u8::is_ascii_digit) => i += 2,
            _ => return Some(i),
        }
    }
}

/// Python's ``float(s)`` for a ``str``.
pub fn py_float(s: &str) -> Num<f64> {
    let b = s.as_bytes();
    // One pass over the common form (ASCII digits, sign, point, exponent,
    // no underscores), else the general grammar.
    let (mut lo, mut hi) = (0, b.len());
    while lo < hi && is_py_space(b[lo]) {
        lo += 1;
    }
    while hi > lo && is_py_space(b[hi - 1]) {
        hi -= 1;
    }
    let t = &b[lo..hi];
    let simple = t
        .iter()
        .all(|c| c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.' | b'e' | b'E'));
    if simple && grammar(t) {
        // (Only ASCII bytes: a valid str slice.)
        return s[lo..hi].parse::<f64>().map_or(Num::Unsure, Num::Ok);
    }
    py_float_general(s)
}

/// Whether `t` is Python's float grammar without underscores, words or
/// whitespace: [sign] (digits [. [digits]] | . digits) [(e|E) [sign] digits].
fn grammar(t: &[u8]) -> bool {
    let mut i = usize::from(matches!(t.first(), Some(b'+' | b'-')));
    let int_digits = t[i..].iter().take_while(|c| c.is_ascii_digit()).count();
    i += int_digits;
    let mut frac_digits = 0;
    if t.get(i) == Some(&b'.') {
        i += 1;
        frac_digits = t[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        i += frac_digits;
    }
    if int_digits + frac_digits == 0 {
        return false;
    }
    if matches!(t.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(t.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_digits = t[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        if exp_digits == 0 {
            return false;
        }
        i += exp_digits;
    }
    i == t.len()
}

fn py_float_general(s: &str) -> Num<f64> {
    let Some(t) = strip_ascii(s) else {
        return Num::Unsure;
    };
    let b = t.as_bytes();
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let word = &t[i..];
    if ["inf", "infinity", "nan"]
        .iter()
        .any(|w| word.eq_ignore_ascii_case(w))
    {
        let v = if word.as_bytes()[0].eq_ignore_ascii_case(&b'n') {
            f64::NAN
        } else {
            f64::INFINITY
        };
        return Num::Ok(if b[0] == b'-' { -v } else { v });
    }
    // digitpart ["." [digitpart]] | "." digitpart, then [exponent].
    let mantissa = match digitpart(b, i) {
        Some(j) => {
            i = j;
            if b.get(i) == Some(&b'.') {
                i = digitpart(b, i + 1).unwrap_or(i + 1);
            }
            true
        }
        None if b.get(i) == Some(&b'.') => match digitpart(b, i + 1) {
            Some(j) => {
                i = j;
                true
            }
            None => false,
        },
        None => false,
    };
    if !mantissa {
        return Num::Invalid;
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        let mut j = i + 1;
        if matches!(b.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        match digitpart(b, j) {
            Some(k) => i = k,
            None => return Num::Invalid,
        }
    }
    if i != b.len() {
        return Num::Invalid;
    }
    // (Valid numbers that are not words reach this point only with
    // underscores; the grammar above is Rust's once they are removed.)
    t.replace('_', "")
        .parse::<f64>()
        .map_or(Num::Unsure, Num::Ok)
}

/// Python's ``int(s)`` for a ``str`` (base 10).
pub fn py_int(s: &str) -> Num<i64> {
    let Some(t) = strip_ascii(s) else {
        return Num::Unsure;
    };
    let b = t.as_bytes();
    let i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    if digitpart(b, i) != Some(b.len()) {
        return Num::Invalid;
    }
    let parsed = if t.contains('_') {
        t.replace('_', "").parse::<i64>()
    } else {
        t.parse::<i64>()
    };
    parsed.map_or(Num::Unsure, Num::Ok)
}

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
    fn floats_like_python() {
        let ok = [
            ("1", 1.0),
            (" 1.5 ", 1.5),
            ("\t-2e3\n", -2000.0),
            ("1.", 1.0),
            (".5", 0.5),
            ("+.5E-1", 0.05),
            ("1_000.5", 1000.5),
            (".5_0", 0.5),
            ("1_0.0_1e1_0", 10.01e10),
            ("inf", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
            ("+INF", f64::INFINITY),
        ];
        for (s, v) in &ok {
            assert_eq!(py_float(s), Num::Ok(*v), "{s:?}");
        }
        assert!(matches!(py_float("nan"), Num::Ok(v) if v.is_nan()));
        assert!(matches!(py_float("-NaN"), Num::Ok(v) if v.is_nan() && v.is_sign_negative()));
        for s in [
            "", " ", "abc", "1e", "1e+", "e5", ".", "-", "+.", "1__0", "_1", "1_", "1_.5", "1._5",
            "1e_5", "1 2", "0x10", "1.2.3", "--1", "infinite", "na", "1e5_",
        ] {
            assert_eq!(py_float(s), Num::Invalid, "{s:?}");
        }
        assert_eq!(py_float("١"), Num::Unsure);
        assert_eq!(py_float("1\u{a0}"), Num::Unsure);
        // Correctly rounded, as Python's.
        assert_eq!(py_float("0.1"), Num::Ok(0.1));
        assert_eq!(
            py_float("2.2250738585072011e-308"),
            Num::Ok(2.225_073_858_507_201e-308)
        );
    }

    #[test]
    fn ints_like_python() {
        assert_eq!(py_int(" 007 "), Num::Ok(7));
        assert_eq!(py_int("-1_000"), Num::Ok(-1000));
        assert_eq!(py_int("+5"), Num::Ok(5));
        for s in ["", "1.0", "1e3", "a", "1__0", "_1", "1_", "- 1", "0x1"] {
            assert_eq!(py_int(s), Num::Invalid, "{s:?}");
        }
        assert_eq!(py_int("99999999999999999999"), Num::Unsure);
        assert_eq!(py_int("٣"), Num::Unsure);
    }

    #[test]
    fn strip_emails_and_phones() {
        assert_eq!(py_strip(" \t a b \n"), Some("a b"));
        assert_eq!(py_strip("  "), Some(""));
        assert_eq!(py_strip("é"), None);
        assert!(is_py_space(0x1c) && !is_py_space(b'a'));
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
