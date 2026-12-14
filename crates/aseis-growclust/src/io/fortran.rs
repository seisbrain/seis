//! Emulation of the Fortran edit descriptors and list-directed input used
//! by the original's files.

use crate::error::{GrowClustError, Result};
use crate::time::calendar_ms;

/// Fields of a list-directed record: separated by blanks or commas.
pub(crate) fn tokens(line: &str) -> Vec<&str> {
    line.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect()
}

/// A Fortran real constant (`1.5`, `1.`, `.5`, `1e3`, `1.0d0`, `-2`).
pub(crate) fn parse_real(tok: &str) -> Option<f64> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    let t = t.replace(['d', 'D'], "e");
    t.parse::<f64>().ok()
}

/// A Fortran integer constant (optional sign).
pub(crate) fn parse_int(tok: &str) -> Option<i64> {
    let t = tok.trim();
    let t = t.strip_prefix('+').unwrap_or(t);
    t.parse::<i64>().ok()
}

/// Columns `start..start + width` (0-based) of a record, blank padded.
pub(crate) fn field(line: &[u8], start: usize, width: usize) -> String {
    let end = (start + width).min(line.len());
    if start >= end {
        return String::new();
    }
    String::from_utf8_lossy(&line[start..end]).into_owned()
}

/// Value of an `Iw` field: blanks are ignored, an empty field is 0.
pub(crate) fn fixed_int(f: &str) -> Option<i64> {
    let s: String = f.chars().filter(|c| *c != ' ').collect();
    if s.is_empty() { Some(0) } else { parse_int(&s) }
}

/// Value of an `Fw.d` field: blanks are ignored, an empty field is 0, and
/// digits without a decimal point have `d` implied decimals.
pub(crate) fn fixed_real(f: &str, d: i32) -> Option<f64> {
    let s: String = f.chars().filter(|c| *c != ' ').collect();
    if s.is_empty() {
        return Some(0.0);
    }
    if s.contains(['.', 'e', 'E', 'd', 'D']) {
        parse_real(&s)
    } else {
        parse_int(&s).map(|v| v as f64 / 10f64.powi(d))
    }
}

/// Output of an `Fw.d` edit descriptor: right-justified, the leading zero
/// dropped if needed, asterisks if the value does not fit.
pub(crate) fn f(x: f64, w: usize, d: usize) -> String {
    let mut s = plain(x, d);
    if s.len() > w {
        if let Some(rest) = s.strip_prefix("0.") {
            s = format!(".{rest}");
        } else if let Some(rest) = s.strip_prefix("-0.") {
            s = format!("-.{rest}");
        }
    }
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

/// `x` with `d` decimals and no padding (gfortran's text for NaN and
/// infinities).
fn plain(x: f64, d: usize) -> String {
    if x.is_finite() {
        format!("{x:.d$}")
    } else if x.is_nan() {
        "NaN".to_string()
    } else if x > 0.0 {
        "Infinity".to_string()
    } else {
        "-Infinity".to_string()
    }
}

/// [`f`], except that a value filling or overflowing its field is written
/// in full after a blank, instead of running into the previous field or
/// becoming asterisks, so that whitespace-separated files read back.
pub(crate) fn f_sep(x: f64, w: usize, d: usize) -> String {
    let s = f(x, w, d);
    if s.starts_with(' ') {
        s
    } else {
        format!(" {}", plain(x, d))
    }
}

/// Year, month, day, hour, minute and second of `t` as the original
/// writes them (`i4, 4i3, f7.3`).
pub(crate) fn date_fields(t: f64) -> [String; 6] {
    let c = calendar_ms(t);
    [
        i(c.year, 4),
        i(c.month, 3),
        i(c.day, 3),
        i(c.hour, 3),
        i(c.minute, 3),
        f(c.second, 7, 3),
    ]
}

/// A value written with `Fw.d` in an input file; an error when it does not
/// fit (asterisks would not read back).
pub(crate) fn f_fit(
    x: f64,
    w: usize,
    d: usize,
    name: &'static str,
    index: usize,
) -> Result<String> {
    let s = f(x, w, d);
    if s.starts_with('*') {
        Err(GrowClustError::input(
            name,
            index,
            format!("{x} does not fit an f{w}.{d} field"),
        ))
    } else {
        Ok(s)
    }
}

/// An event ID written with `Iw`; an error when it does not fit (the
/// original rejects IDs above 10^8 on input, so its files never overflow).
pub(crate) fn id_field(id: i64, w: usize, index: usize) -> Result<String> {
    let s = i(id, w);
    if s.starts_with('*') {
        Err(GrowClustError::input(
            "event id",
            index,
            format!("id {id} does not fit the {w}-character field of the file"),
        ))
    } else {
        Ok(s)
    }
}

/// Check a file-format code: an error unless it is in `0..=max`.
pub(crate) fn check_format(name: &'static str, code: i64, max: i64) -> Result<()> {
    if (0..=max).contains(&code) {
        Ok(())
    } else {
        Err(GrowClustError::param(
            name,
            format!("must be 0-{max}, got {code}"),
        ))
    }
}

/// Output of an `Iw` edit descriptor.
pub(crate) fn i(n: i64, w: usize) -> String {
    let s = n.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separated_fields() {
        assert_eq!(f_sep(1.5, 8, 4), "  1.5000");
        // Full fields would run into the previous one (fuzz/growclust
        // outputs): they get a blank and keep all digits.
        assert_eq!(f(111.0, 8, 4), "111.0000");
        assert_eq!(f_sep(111.0, 8, 4), " 111.0000");
        assert_eq!(f_sep(-12345.0, 8, 4), " -12345.0000");
        assert_eq!(f_sep(f64::NEG_INFINITY, 8, 4), " -Infinity");
    }

    #[test]
    fn ids_and_codes() {
        assert_eq!(id_field(-12, 4, 0).unwrap(), " -12");
        assert!(id_field(12345, 4, 3).is_err());
        assert!(id_field(-1234, 4, 3).is_err());
        assert!(check_format("evlist_fmt", 3, 3).is_ok());
        assert!(check_format("evlist_fmt", 4, 3).is_err());
        assert!(check_format("evlist_fmt", -1, 3).is_err());
    }

    #[test]
    fn list_directed() {
        assert_eq!(tokens("  1, 2.5  x\t3 "), vec!["1", "2.5", "x", "3"]);
        assert_eq!(parse_real("1.0d0"), Some(1.0));
        assert_eq!(parse_real("2.5E-1"), Some(0.25));
        assert_eq!(parse_real(" 8. "), Some(8.0));
        assert_eq!(parse_real(".5"), Some(0.5));
        assert_eq!(parse_real(""), None);
        assert_eq!(parse_real("abc"), None);
        assert_eq!(parse_int("+12"), Some(12));
        assert_eq!(parse_int("1.0"), None);
    }

    #[test]
    fn fixed_fields() {
        let line = b"abc 12 3.5";
        assert_eq!(field(line, 4, 2), "12");
        assert_eq!(field(line, 7, 10), "3.5");
        assert_eq!(field(line, 20, 3), "");
        assert_eq!(fixed_int(" 1 2"), Some(12));
        assert_eq!(fixed_int("   "), Some(0));
        assert_eq!(fixed_int("x"), None);
        assert_eq!(fixed_real("  3.5", 3), Some(3.5));
        assert_eq!(fixed_real("  3500", 3), Some(3.5));
        assert_eq!(fixed_real("     ", 3), Some(0.0));
        assert_eq!(fixed_real("1e2", 3), Some(100.0));
        assert_eq!(fixed_real("a.b", 3), None);
    }

    #[test]
    fn edit_descriptors() {
        assert_eq!(f(3.8121, 7, 3), "  3.812");
        assert_eq!(f(-119.68911, 11, 5), " -119.68911");
        assert_eq!(f(0.5, 4, 3), ".500");
        assert_eq!(f(-0.5, 5, 3), "-.500");
        assert_eq!(f(123.0, 5, 3), "*****");
        assert_eq!(f(f64::NAN, 6, 2), "   NaN");
        assert_eq!(f(f64::INFINITY, 10, 2), "  Infinity");
        assert_eq!(f(f64::NEG_INFINITY, 4, 2), "****");
        assert_eq!(i(42, 5), "   42");
        assert_eq!(i(123_456, 5), "*****");
    }
}
