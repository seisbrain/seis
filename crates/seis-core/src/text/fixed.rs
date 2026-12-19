//! Fixed-column records and the numbers in them, as Fortran reads them.
//!
//! The programs' files put each value in columns of its own. A [`Record`]
//! is one line of such a file: columns are 1-based, inclusive and count
//! characters, and a column past the end of a short line is blank. Each
//! program's reader keeps its file's layout and the wording of its errors,
//! and takes the columns and numbers from here:
//!
//! * [`real`] reads `Fw.d` with every form of exponent;
//! * [`decimal`] reads `Fw.d` of plain decimals, for records that never
//!   hold an exponent, where one means misaligned columns (a hemisphere
//!   letter or two values run together);
//! * [`integer`] reads `Iw`.
//!
//! In each, a field without a decimal point has `d` implied decimals (also
//! before an exponent, as in gfortran: `12D2` in `F4.2` is 12), blanks in a
//! number follow [`Blanks`], and a blank field is `None`: whether it counts
//! as 0 (Fortran's rule) or as missing is the reader's choice. A tab is
//! blank at either end of a field (only before the number with
//! [`Blanks::Zero`]) and an error inside a number, where it means that the
//! columns are not where they should be. [`items`] and [`constant`] read
//! free-format (list-directed) text.

use std::fmt;

use super::{Lines, lines};

/// What a blank inside a fixed-column number means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blanks {
    /// `BLANK='NULL'` (`BN`): nothing, the default for files.
    Null,
    /// `BLANK='ZERO'` (`BZ`): a zero, except before the number.
    Zero,
}

/// The text of a field is not a number of the kind read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadNumber;

impl fmt::Display for BadNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("not a number")
    }
}

impl std::error::Error for BadNumber {}

/// One line of a fixed-column file, with its 1-based number.
#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    line: &'a str,
    /// Whether columns are bytes (the usual case), which are sliced.
    ascii: bool,
    number: usize,
}

impl<'a> Record<'a> {
    /// The record of `line`, the `number`th of its file.
    pub fn new(line: &'a str, number: usize) -> Self {
        Self {
            line,
            ascii: line.is_ascii(),
            number,
        }
    }

    /// The whole line.
    pub fn line(&self) -> &'a str {
        self.line
    }

    /// The 1-based number of the line in its file.
    pub fn number(&self) -> usize {
        self.number
    }

    /// Whether the line holds only blanks.
    pub fn is_blank(&self) -> bool {
        self.line.trim().is_empty()
    }

    /// The last column that is not blank; 0 in a blank line.
    pub fn end(&self) -> usize {
        let text = self.line.trim_end();
        if self.ascii {
            text.len()
        } else {
            text.chars().count()
        }
    }

    /// The characters in columns `a..=b`, as they are; a line that ends
    /// before column `b` has fewer, or none.
    pub fn raw(&self, a: usize, b: usize) -> &'a str {
        debug_assert!(a >= 1 && b + 1 >= a, "columns {a}-{b}");
        if self.ascii {
            let n = self.line.len();
            return &self.line[(a - 1).min(n)..b.min(n)];
        }
        let at = |column: usize| {
            self.line
                .char_indices()
                .nth(column)
                .map_or(self.line.len(), |(i, _)| i)
        };
        &self.line[at(a - 1)..at(b)]
    }

    /// The text in columns `a..=b` without the blanks around it.
    pub fn text(&self, a: usize, b: usize) -> &'a str {
        self.raw(a, b).trim()
    }

    /// The characters in columns `a..=b`, all `b + 1 - a` of them: columns
    /// past the end of the line are blanks.
    pub fn padded(&self, a: usize, b: usize) -> String {
        pad(self.raw(a, b), b + 1 - a)
    }

    /// The character in column `a`.
    pub fn char(&self, a: usize) -> char {
        self.raw(a, a).chars().next().unwrap_or(' ')
    }

    /// [`integer`] of columns `a..=b`.
    pub fn integer(&self, a: usize, b: usize) -> Result<Option<i64>, BadNumber> {
        integer(self.raw(a, b))
    }

    /// [`real`] of columns `a..=b`.
    pub fn real(&self, a: usize, b: usize, d: i32) -> Result<Option<f64>, BadNumber> {
        real(self.raw(a, b), d)
    }

    /// [`decimal`] of columns `a..=b`; the columns past the end of the line
    /// are blanks, so zeros with [`Blanks::Zero`].
    pub fn decimal(
        &self,
        a: usize,
        b: usize,
        d: i32,
        blanks: Blanks,
    ) -> Result<Option<f64>, BadNumber> {
        match blanks {
            Blanks::Null => decimal(self.raw(a, b), d, blanks),
            Blanks::Zero => decimal(&self.padded(a, b), d, blanks),
        }
    }
}

/// The records of `text`, numbered from 1, split at every line ending
/// ([`lines`]).
pub fn records(text: &str) -> Records<'_> {
    Records {
        lines: lines(text),
        number: 0,
    }
}

/// The iterator of [`records`].
#[derive(Clone, Debug)]
pub struct Records<'a> {
    lines: Lines<'a>,
    number: usize,
}

impl<'a> Iterator for Records<'a> {
    type Item = Record<'a>;

    fn next(&mut self) -> Option<Record<'a>> {
        let line = self.lines.next()?;
        self.number += 1;
        Some(Record::new(line, self.number))
    }
}

/// The first `width` characters of `text`, filled up with blanks.
pub fn pad(text: &str, width: usize) -> String {
    let mut out = String::with_capacity(width);
    out.extend(text.chars().take(width));
    let n = if out.is_ascii() {
        out.len()
    } else {
        out.chars().count()
    };
    out.extend(std::iter::repeat_n(' ', width - n));
    out
}

/// `field` without its blanks; None if there is nothing else.
fn squeeze(field: &str) -> Option<String> {
    let s: String = field.trim().chars().filter(|c| *c != ' ').collect();
    (!s.is_empty()).then_some(s)
}

/// An `Iw` field: an optional sign and digits, blanks ignored; a blank
/// field is None.
pub fn integer(field: &str) -> Result<Option<i64>, BadNumber> {
    squeeze(field)
        .map(|s| s.parse().map_err(|_| BadNumber))
        .transpose()
}

/// An `Fw.d` field: an optional sign, digits with at most one decimal
/// point, and an optional exponent (`E`, `D` or a bare sign, then digits),
/// blanks ignored; without a decimal point the last `d` digits are
/// decimals. A blank field is None, and a value that is not finite is an
/// error.
pub fn real(field: &str, d: i32) -> Result<Option<f64>, BadNumber> {
    squeeze(field).map(|s| scan(&s, d, true)).transpose()
}

/// [`real`] without exponents, with a choice of [`Blanks`].
pub fn decimal(field: &str, d: i32, blanks: Blanks) -> Result<Option<f64>, BadNumber> {
    match blanks {
        Blanks::Null => squeeze(field),
        Blanks::Zero if field.trim().is_empty() => None,
        Blanks::Zero => Some(field.trim_start().replace(' ', "0")),
    }
    .map(|s| scan(&s, d, false))
    .transpose()
}

/// The number `s` (not empty, without blanks) with `d` implied decimals.
fn scan(s: &str, d: i32, exponents: bool) -> Result<f64, BadNumber> {
    let unsigned = s.strip_prefix(['+', '-']).unwrap_or(s);
    let end = unsigned
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(unsigned.len());
    let (mantissa, rest) = unsigned.split_at(end);
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if whole.len() + fraction.len() == 0 || fraction.contains('.') {
        return Err(BadNumber);
    }
    let mut exponent = match rest {
        "" => 0,
        _ if exponents => {
            let e = rest.strip_prefix(['E', 'e', 'D', 'd']).unwrap_or(rest);
            // (i32 holds any exponent that matters, with room for the
            // digits after the point)
            i64::from(e.parse::<i32>().map_err(|_| BadNumber)?)
        }
        _ => return Err(BadNumber),
    };
    exponent -= if mantissa.contains('.') {
        fraction.len() as i64
    } else {
        i64::from(d)
    };
    // One correctly rounded conversion of the decimal digits.
    let sign = if s.starts_with('-') { "-" } else { "" };
    let v: f64 = format!("{sign}{whole}{fraction}e{exponent}")
        .parse()
        .map_err(|_| BadNumber)?;
    if v.is_finite() { Ok(v) } else { Err(BadNumber) }
}

/// The items of a free-format (list-directed) line: separated by blanks or
/// commas.
pub fn items(line: &str) -> Vec<&str> {
    line.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect()
}

/// A free-format real: a decimal number with an optional `E` or `D`
/// exponent, an infinity or a NaN. An exponent needs its letter (Fortran
/// also takes a bare sign): `35.2-118` is two values run together.
pub fn constant(item: &str) -> Option<f64> {
    item.replace(['d', 'D'], "e").parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// What gfortran reads, except that it gives 0 for a lone point and
    /// takes the text of NaN and infinities and of values out of range.
    #[test]
    fn reals() {
        let ok = |s, d| real(s, d).unwrap().unwrap();
        assert_eq!(ok("1550", 2), 15.5);
        assert_eq!(ok(" 15.5", 2), 15.5);
        assert_eq!(ok("1 5 5", 1), 15.5);
        assert_eq!(ok("-12", 1), -1.2);
        assert_eq!(ok("+.5", 3), 0.5);
        assert_eq!(ok(" 5.", 2), 5.0);
        // the implied decimals apply before an exponent too
        assert_eq!(ok("15E1", 2), 1.5);
        assert_eq!(ok("12D2", 2), 12.0);
        assert_eq!(ok("1e2", 2), 1.0);
        assert_eq!(ok("12-1", 2), 0.012);
        assert_eq!(ok("1.5D2", 2), 150.0);
        assert_eq!(ok("1.5-1", 2), 0.15);
        assert_eq!(ok("1.5e+1", 0), 15.0);
        assert_eq!(ok("1E 2", 2), 1.0);
        assert_eq!(ok("0e999", 2), 0.0);
        assert!(ok("-0", 2).is_sign_negative());
        assert_eq!(real("", 2), Ok(None));
        assert_eq!(real(" \t ", 2), Ok(None));
        assert_eq!(real("\t12 \t", 0), Ok(Some(12.0)));
        for bad in [
            "x",
            ".",
            "-",
            "--1",
            "1.2.3",
            "1..2",
            "1e",
            "1e+",
            "1e-+2",
            "e5",
            "nan",
            "inf",
            "1e999",
            "1x",
            "1\t2",
            "1e1234567890123",
            "\u{661}",
        ] {
            assert_eq!(real(bad, 2), Err(BadNumber), "{bad}");
        }
        assert_eq!(BadNumber.to_string(), "not a number");
    }

    #[test]
    fn integers() {
        assert_eq!(integer(" 1 2"), Ok(Some(12)));
        assert_eq!(integer("-7"), Ok(Some(-7)));
        assert_eq!(integer("+7 "), Ok(Some(7)));
        assert_eq!(integer("   "), Ok(None));
        for bad in ["1.0", "+", "a", "+-1", "1\t2", "99999999999999999999"] {
            assert_eq!(integer(bad), Err(BadNumber), "{bad}");
        }
    }

    #[test]
    fn decimals() {
        let zero = |s, d| decimal(s, d, Blanks::Zero);
        let null = |s, d| decimal(s, d, Blanks::Null);
        assert_eq!(zero("  826", 2), Ok(Some(8.26)));
        assert_eq!(zero("82 6 ", 2), Ok(Some(820.60)));
        assert_eq!(null("82 6 ", 2), Ok(Some(8.26)));
        assert_eq!(null(" 4.43", 2), Ok(Some(4.43)));
        assert_eq!(zero(" -16", 2), Ok(Some(-0.16)));
        assert_eq!(zero("+12", 1), Ok(Some(1.2)));
        assert_eq!(zero("     ", 2), Ok(None));
        assert_eq!(null("     ", 2), Ok(None));
        assert_eq!(null("82\t", 2), Ok(Some(0.82)));
        for bad in [
            "1.2.3", "  .", "  -", " ab", "1E2", "1.5-1", "0E30", "1 \t2",
        ] {
            assert_eq!(null(bad, 2), Err(BadNumber), "{bad}");
            assert_eq!(zero(bad, 2), Err(BadNumber), "{bad}");
        }
    }

    #[test]
    fn record_columns() {
        let r = Record::new("AB  12.5", 3);
        assert_eq!((r.line(), r.number(), r.end()), ("AB  12.5", 3, 8));
        assert_eq!(r.raw(1, 4), "AB  ");
        assert_eq!(r.text(1, 4), "AB");
        assert_eq!(r.raw(7, 12), ".5");
        assert_eq!(r.padded(7, 12), ".5    ");
        assert_eq!((r.raw(9, 12), r.raw(20, 21)), ("", ""));
        assert_eq!((r.char(2), r.char(20)), ('B', ' '));
        assert_eq!(r.real(3, 8, 2), Ok(Some(12.5)));
        assert_eq!(r.integer(5, 6), Ok(Some(12)));
        assert_eq!(r.integer(9, 12), Ok(None));
        // columns past the end are zeros with BZ
        assert_eq!(r.decimal(5, 6, 0, Blanks::Zero), Ok(Some(12.0)));
        assert_eq!(
            Record::new("12", 1).decimal(1, 4, 0, Blanks::Zero),
            Ok(Some(1200.0))
        );
        assert_eq!(
            Record::new("12", 1).decimal(1, 4, 0, Blanks::Null),
            Ok(Some(12.0))
        );
        // columns count characters
        let r = Record::new("é12 4 ", 1);
        assert_eq!((r.raw(2, 3), r.raw(4, 9), r.raw(7, 9)), ("12", " 4 ", ""));
        assert_eq!((r.char(1), r.char(9), r.end()), ('é', ' ', 5));
        assert_eq!((pad("é", 3), pad("abc", 2)), ("é  ".into(), "ab".into()));
        assert!(Record::new(" \t", 1).is_blank() && !Record::new(" x", 1).is_blank());
        assert_eq!(Record::new("  ", 1).end(), 0);
    }

    #[test]
    fn records_are_numbered_lines() {
        let all: Vec<_> = records("a\r\n\rb\n")
            .map(|r| (r.number(), r.line()))
            .collect();
        assert_eq!(all, [(1, "a"), (2, ""), (3, "b")]);
        assert_eq!(records("").count(), 0);
        assert!(format!("{:?}", records("x").clone()).contains("number: 0"));
    }

    #[test]
    fn free_format() {
        assert_eq!(items("  1, 2.5  x\t3 "), ["1", "2.5", "x", "3"]);
        assert!(items(" , ").is_empty());
        assert_eq!(constant("1.0d0"), Some(1.0));
        assert_eq!(constant("2.5E-1"), Some(0.25));
        assert_eq!(constant("8."), Some(8.0));
        assert_eq!(constant(".5"), Some(0.5));
        assert_eq!(constant("-Inf"), Some(f64::NEG_INFINITY));
        assert!(constant("NaN").unwrap().is_nan());
        for bad in ["", "abc", "35.2-118"] {
            assert_eq!(constant(bad), None, "{bad}");
        }
    }

    proptest! {
        /// Fields read back what was written, whatever the blanks.
        #[test]
        fn fields_round_trip(v in -9_999_999i64..9_999_999, d in 0i32..4, at in 0usize..10) {
            let mut text = format!("{v:>10}");
            let want = v as f64 / 10f64.powi(d);
            prop_assert_eq!(integer(&text), Ok(Some(v)));
            prop_assert_eq!(real(&text, d), Ok(Some(want)));
            prop_assert_eq!(decimal(&text, d, Blanks::Null), Ok(Some(want)));
            prop_assert_eq!(decimal(&text, d, Blanks::Zero), Ok(Some(want)));
            let point = format!("{want:>12.*}", d as usize + 1);
            prop_assert_eq!(real(&point, 2), Ok(Some(want)));
            text.insert(at, ' ');
            prop_assert_eq!(real(&text, d), Ok(Some(want)));
        }

        /// Any text is a number, a blank field or an error, and the plain
        /// decimals are the reals without an exponent.
        #[test]
        fn any_field(field in "[-+0-9.eEdD \tx]{0,8}", d in 0i32..4) {
            let r = real(&field, d);
            let exponent = field.trim_start().trim_start_matches(['+', '-'])
                .contains(['e', 'E', 'd', 'D', '+', '-']);
            let want = if exponent { Err(BadNumber) } else { r };
            prop_assert_eq!(decimal(&field, d, Blanks::Null), want);
            prop_assert!(r.ok().flatten().is_none_or(f64::is_finite));
            if let Ok(Some(i)) = integer(&field) {
                prop_assert_eq!(real(&field, 0), Ok(Some(i as f64)));
            }
        }

        /// Columns are characters: slicing by byte gives the same.
        #[test]
        fn columns_match_characters(
            line in "[ -~é]{0,24}",
            a in 1usize..30,
            width in 0usize..12,
        ) {
            let r = Record::new(&line, 1);
            let b = a + width - 1;
            let want: String = line.chars().skip(a - 1).take(width).collect();
            prop_assert_eq!(r.raw(a, b), &want);
            prop_assert_eq!(r.text(a, b), want.trim());
            prop_assert_eq!(r.padded(a, b), format!("{want:<width$}"));
            prop_assert_eq!(r.char(a), line.chars().nth(a - 1).unwrap_or(' '));
            prop_assert_eq!(r.end(), line.trim_end().chars().count());
        }
    }
}
