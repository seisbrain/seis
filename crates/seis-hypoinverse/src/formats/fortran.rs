//! The columns and numbers of Hypoinverse's records
//! ([`seis_core::text::fixed`]), with a blank field read as 0 as in
//! Fortran. The records hold plain decimals, so an exponent in a number is
//! an error.

use seis_core::text::fixed::{self, Blanks, Record};
use seis_core::time;

use crate::error::{HypoError, format_error};

/// A line of a file; columns past its end are blanks.
pub(crate) struct Line<'a> {
    record: Record<'a>,
    pub number: i64,
}

impl<'a> Line<'a> {
    pub(crate) fn new(record: Record<'a>) -> Self {
        Self {
            record,
            number: record.number() as i64,
        }
    }

    /// Characters `a..=b` (1-based columns), blank-padded.
    pub(crate) fn text(&self, a: usize, b: usize) -> String {
        self.record.padded(a, b)
    }

    /// Whether the line holds only blanks.
    pub(crate) fn is_blank(&self) -> bool {
        self.record.is_blank()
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
        self.record.char(a)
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
        let v = self.record.decimal(a, b, d, blanks);
        Ok(v.map_err(|_| self.error(a, b, "bad number"))?
            .unwrap_or(0.0))
    }
}

/// The lines of `text`.
pub(crate) fn lines(text: &str) -> impl Iterator<Item = Line<'_>> {
    fixed::records(text).map(Line::new)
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
    fn line_fields() {
        let line = |text, number| Line::new(Record::new(text, number));
        let l = line("AB  12.5", 3);
        assert_eq!(l.text(1, 4), "AB  ");
        assert_eq!(l.text(7, 12), ".5    ");
        assert_eq!(l.char(2), 'B');
        assert_eq!(l.char(20), ' ');
        assert_eq!(l.real(3, 8, 2, Blanks::Null).unwrap(), 12.5);
        assert_eq!(l.int(9, 12, Blanks::Null).unwrap(), 0);
        let e = l.int(1, 2, Blanks::Null).unwrap_err();
        assert!(matches!(e, HypoError::Format { line: 3, .. }));
        assert!(l.int(3, 8, Blanks::Null).is_err());
        // a hemisphere letter in a number's columns is not an exponent
        let e = line("0E3000", 1).real(1, 6, 2, Blanks::Null).unwrap_err();
        assert!(e.to_string().contains("columns 1-6: bad number"), "{e}");
        assert_eq!(line("82", 1).real(1, 4, 2, Blanks::Zero).unwrap(), 82.0);
        assert_eq!(line("82", 1).real(1, 4, 2, Blanks::Null).unwrap(), 0.82);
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
        assert!(Line::new(Record::new("   ", 1)).is_blank());
        assert!(!Line::new(Record::new("  x", 1)).is_blank());
        let l = Line::new(Record::new("12S3000", 1));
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
