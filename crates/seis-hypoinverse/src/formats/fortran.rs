//! Fixed-column field reading with Fortran semantics.

use seis_core::time;

use crate::error::{HypoError, format_error};

/// Blank handling of a Fortran numeric read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Blanks {
    /// `BN`: blanks are ignored (the default for files).
    Null,
    /// `BZ`: blanks are zeros (phase records).
    Zero,
}

/// A line padded with blanks so that any column can be read.
pub(crate) struct Line<'a> {
    text: &'a str,
    /// Whether columns are bytes (the usual case), which are sliced.
    ascii: bool,
    pub number: i64,
}

impl<'a> Line<'a> {
    pub(crate) fn new(text: &'a str, number: i64) -> Self {
        Self {
            text,
            ascii: text.is_ascii(),
            number,
        }
    }

    /// Characters `a..=b` (1-based columns) with missing columns as blanks.
    /// Non-ASCII text is read character by character.
    pub(crate) fn text(&self, a: usize, b: usize) -> String {
        if self.ascii {
            let lo = (a - 1).min(self.text.len());
            let hi = b.min(self.text.len()).max(lo);
            let mut out = String::with_capacity(b + 1 - a);
            out.push_str(&self.text[lo..hi]);
            out.extend(std::iter::repeat_n(' ', b + 1 - a - (hi - lo)));
            return out;
        }
        let rest: String = self.text.chars().skip(a - 1).collect();
        pad_chars(&rest, b + 1 - a)
    }

    /// Whether the line holds only blanks.
    pub(crate) fn is_blank(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// Degrees and minutes in columns `deg` (an integer field) and `min`
    /// (an `F` field with `d` implied decimals), negated if `negate` holds
    /// for the hemisphere letter in column `hemi`.
    pub(crate) fn degrees(
        &self,
        deg: (usize, usize),
        hemi: usize,
        min: (usize, usize),
        d: i32,
        negate: impl Fn(char) -> bool,
    ) -> Result<f64, HypoError> {
        let v = self.int(deg.0, deg.1, Blanks::Null)? as f64
            + self.real(min.0, min.1, d, Blanks::Null)? / 60.0;
        Ok(if negate(self.char(hemi)) { -v } else { v })
    }

    /// Single character at column `a`.
    pub(crate) fn char(&self, a: usize) -> char {
        if self.ascii {
            return self
                .text
                .as_bytes()
                .get(a - 1)
                .map_or(' ', |&c| char::from(c));
        }
        self.text.chars().nth(a - 1).unwrap_or(' ')
    }

    fn error(&self, a: usize, b: usize, what: &str) -> HypoError {
        format_error(
            self.number,
            format!("columns {a}-{b}: {what}: {:?}", self.text(a, b)),
        )
    }

    /// Integer in columns `a..=b`; blank is 0.
    pub(crate) fn int(&self, a: usize, b: usize, blanks: Blanks) -> Result<i64, HypoError> {
        let v = self.real(a, b, 0, blanks)?;
        if v.fract() != 0.0 {
            return Err(self.error(a, b, "expected an integer"));
        }
        Ok(v as i64)
    }

    /// Real number in columns `a..=b` read with an `F` edit descriptor with
    /// `d` implied decimals; blank is 0.
    pub(crate) fn real(
        &self,
        a: usize,
        b: usize,
        d: i32,
        blanks: Blanks,
    ) -> Result<f64, HypoError> {
        parse_real(&self.text(a, b), d, blanks).ok_or_else(|| self.error(a, b, "bad number"))
    }
}

/// The first `n` characters of `s`, padded with blanks to `n`.
pub(crate) fn pad_chars(s: &str, n: usize) -> String {
    let mut out: String = s.chars().take(n).collect();
    let len = out.chars().count();
    out.extend(std::iter::repeat_n(' ', n - len));
    out
}

/// The lines of `text` with their 1-based numbers, split at `\n`, `\r\n`
/// and a lone `\r` ([`seis_core::text::lines`]).
pub(crate) fn lines(text: &str) -> impl Iterator<Item = Line<'_>> {
    seis_core::text::lines(text)
        .enumerate()
        .map(|(i, l)| Line::new(l, i as i64 + 1))
}

/// Parse a Fortran `F` field. Returns `None` for malformed text.
pub(crate) fn parse_real(field: &str, d: i32, blanks: Blanks) -> Option<f64> {
    let trimmed = field.trim();
    if trimmed.is_empty() {
        return Some(0.0);
    }
    // Leading blanks never matter; trailing and embedded ones depend on the
    // blank mode.
    let body = field.trim_start();
    let digits: String = match blanks {
        Blanks::Null => body.chars().filter(|c| *c != ' ').collect(),
        Blanks::Zero => body
            .chars()
            .map(|c| if c == ' ' { '0' } else { c })
            .collect(),
    };
    let (neg, rest) = match digits.as_bytes()[0] {
        b'-' => (true, &digits[1..]),
        b'+' => (false, &digits[1..]),
        _ => (false, &digits[..]),
    };
    if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    let dots = rest.matches('.').count();
    let value = match dots {
        0 => rest.parse::<f64>().ok()? / 10f64.powi(d),
        1 if rest != "." => {
            let s = if rest.ends_with('.') {
                format!("{rest}0")
            } else {
                rest.to_string()
            };
            let s = if s.starts_with('.') {
                format!("0{s}")
            } else {
                s
            };
            s.parse::<f64>().ok()?
        }
        _ => return None,
    };
    Some(if neg { -value } else { value })
}

/// `yyyymmddhhmm` of a whole minute given in epoch seconds, or `None` if
/// it is not a whole minute of the years 0-9999.
pub(crate) fn minute_text(minute: f64) -> Option<String> {
    let lo = time::days_from_civil(0, 1, 1) as f64 * 86_400.0;
    let hi = time::days_from_civil(10_000, 1, 1) as f64 * 86_400.0;
    if !(lo..hi).contains(&minute) || minute % 60.0 != 0.0 {
        return None;
    }
    let m = (minute / 60.0) as i64;
    let (days, rest) = (m.div_euclid(1440), m.rem_euclid(1440));
    let (y, mo, d) = time::civil_from_days(days);
    Some(format!(
        "{y:04}{mo:02}{d:02}{:02}{:02}",
        rest / 60,
        rest % 60
    ))
}

/// Seconds since 1970 of a date and time to the minute.
pub(crate) fn epoch_minute(y: i64, mo: i64, d: i64, h: i64, mi: i64) -> f64 {
    time::epoch_seconds(y, mo, d, h, mi, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reals() {
        assert_eq!(parse_real("  826", 2, Blanks::Zero), Some(8.26));
        assert_eq!(parse_real("82 6 ", 2, Blanks::Zero), Some(820.60));
        assert_eq!(parse_real("82 6 ", 2, Blanks::Null), Some(8.26));
        assert_eq!(parse_real(" 4.43", 2, Blanks::Null), Some(4.43));
        assert_eq!(parse_real(" -16", 2, Blanks::Zero), Some(-0.16));
        assert_eq!(parse_real("+12", 1, Blanks::Zero), Some(1.2));
        assert_eq!(parse_real("     ", 2, Blanks::Zero), Some(0.0));
        assert_eq!(parse_real(" 5.", 2, Blanks::Null), Some(5.0));
        assert_eq!(parse_real(" .5", 2, Blanks::Null), Some(0.5));
        assert_eq!(parse_real("1.2.3", 2, Blanks::Null), None);
        assert_eq!(parse_real("  .", 2, Blanks::Null), None);
        assert_eq!(parse_real("  -", 2, Blanks::Null), None);
        assert_eq!(parse_real(" ab", 2, Blanks::Null), None);
    }

    #[test]
    fn line_fields() {
        let l = Line::new("AB  12.5", 3);
        assert_eq!(l.text(1, 4), "AB  ");
        assert_eq!(l.text(7, 12), ".5    ");
        assert_eq!(l.char(2), 'B');
        assert_eq!(l.char(20), ' ');
        assert_eq!(l.real(3, 8, 2, Blanks::Null).unwrap(), 12.5);
        assert_eq!(l.int(9, 12, Blanks::Null).unwrap(), 0);
        let e = l.int(1, 2, Blanks::Null).unwrap_err();
        assert!(matches!(e, HypoError::Format { line: 3, .. }));
        assert!(l.int(3, 8, Blanks::Null).is_err());
    }

    proptest::proptest! {
        /// ASCII lines are sliced by byte; the result is that of reading
        /// character by character.
        #[test]
        fn columns_match_characters(
            text in "[ -~é]{0,24}",
            a in 1usize..30,
            width in 0usize..12,
        ) {
            let l = Line::new(&text, 1);
            let b = a + width - 1;
            let rest: String = text.chars().skip(a - 1).collect();
            proptest::prop_assert_eq!(l.text(a, b), pad_chars(&rest, width));
            proptest::prop_assert_eq!(l.char(a), text.chars().nth(a - 1).unwrap_or(' '));
        }
    }

    #[test]
    fn dates() {
        assert_eq!(epoch_minute(1970, 1, 1, 1, 1), 3660.0);
        assert_eq!(epoch_minute(2010, 1, 3, 24, 0), 14_613.0 * 86_400.0);
        assert_eq!(minute_text(14_612.0 * 86_400.0).unwrap(), "201001030000");
        assert_eq!(minute_text(3660.0).unwrap(), "197001010101");
        assert_eq!(minute_text(-60.0).unwrap(), "196912312359");
        assert_eq!(minute_text(30.0), None);
        assert_eq!(minute_text(f64::NAN), None);
        assert_eq!(minute_text(1e15), None);
    }

    #[test]
    fn helpers() {
        assert_eq!(pad_chars("abc", 2), "ab");
        assert_eq!(pad_chars("é", 3), "é  ");
        assert!(Line::new("   ", 1).is_blank());
        assert!(!Line::new("  x", 1).is_blank());
        let l = Line::new("12S3000", 1);
        let south = l.degrees((1, 2), 3, (4, 7), 2, |c| c == 'S').unwrap();
        assert_eq!(south, -12.5);
        let numbered: Vec<i64> = lines("a\r\nb").map(|l| l.number).collect();
        assert_eq!(numbered, vec![1, 2]);
        // A lone CR (the classic Mac OS ending) ends a line too.
        let split: Vec<(i64, String)> = lines("a\rb\r\nc\n")
            .map(|l| (l.number, l.text(1, 1)))
            .collect();
        assert_eq!(
            split,
            [(1, "a"), (2, "b"), (3, "c")].map(|(n, t)| (n, t.to_string()))
        );
    }
}
