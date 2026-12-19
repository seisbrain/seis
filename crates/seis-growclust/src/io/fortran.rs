//! The numbers of the original's files: fixed-column and list-directed
//! input ([`seis_core::text::fixed`]), with a blank field read as 0, and
//! the Fortran edit descriptors that write them.

use seis_core::text::fixed::Record;

use seis_check::within;

use crate::error::{GrowClustError, Result};
use crate::time::calendar_ms;

/// The integer of a list-directed item.
pub(crate) fn parse_int(item: &str) -> Option<i64> {
    item.parse().ok()
}

/// Columns `a..=b` of `r` as an `Iw` field; a blank field is 0.
pub(crate) fn fixed_int(r: &Record, a: usize, b: usize) -> Option<i64> {
    r.integer(a, b).ok().map(Option::unwrap_or_default)
}

/// Columns `a..=b` of `r` as an `Fw.d` field; a blank field is 0. An
/// exponent needs its letter, though gfortran also takes a bare sign: in
/// `39.665-11` two columns have run together.
pub(crate) fn fixed_real(r: &Record, a: usize, b: usize, d: i32) -> Option<f64> {
    let mut previous = ' ';
    let run_together = r.raw(a, b).chars().filter(|c| *c != ' ').any(|c| {
        let after = std::mem::replace(&mut previous, c);
        matches!(c, '+' | '-') && (after.is_ascii_digit() || after == '.')
    });
    if run_together {
        return None;
    }
    r.real(a, b, d).ok().map(Option::unwrap_or_default)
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
            format!("must fit an f{w}.{d} field, got {x}"),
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
            "events.id",
            index,
            format!("must fit the {w}-character field of the file, got {id}"),
        ))
    } else {
        Ok(s)
    }
}

/// Check a file-format code: an error unless it is in `0..=max`.
pub(crate) fn check_format(name: &'static str, code: i64, max: i64) -> Result<()> {
    within(name, code, 0, max)?;
    Ok(())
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
    fn input_fields() {
        assert_eq!((parse_int("+12"), parse_int("1.0")), (Some(12), None));
        let r = Record::new("abc 12 3.5  350012D2x", 1);
        assert_eq!(fixed_int(&r, 5, 6), Some(12));
        assert_eq!(fixed_int(&r, 4, 4), Some(0));
        assert_eq!(fixed_int(&r, 30, 35), Some(0));
        assert_eq!(fixed_int(&r, 1, 3), None);
        assert_eq!(fixed_real(&r, 8, 11, 3), Some(3.5));
        assert_eq!(fixed_real(&r, 12, 16, 3), Some(3.5));
        assert_eq!(fixed_real(&r, 11, 12, 3), Some(0.0));
        // gfortran's value of 12D2 in an f4.2 field
        assert_eq!(fixed_real(&r, 17, 20, 2), Some(12.0));
        assert_eq!(fixed_real(&r, 1, 4, 3), None);
        for (text, want) in [
            ("39.665-11", None),
            ("39.665 -1", None),
            ("3.+1", None),
            ("-1.5E-1", Some(-0.15)),
            ("-1.5d+1", Some(-15.0)),
        ] {
            assert_eq!(fixed_real(&Record::new(text, 1), 1, 9, 5), want, "{text}");
        }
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
