//! Checks on user input, shared by the seis crates.
//!
//! Every check returns a [`CheckError`], whose message has one form:
//! `<name>[<row>]: <rule>, got <value>`, e.g.
//! `stations.latitude[3]: must be finite, got NaN`. A crate's error enum
//! holds it as `#[error(transparent)] Check(#[from] CheckError)`, and the
//! bindings raise it as ``ValueError``.
//!
//! * Scalars: [`finite`], [`positive`], [`nonnegative`], [`within`],
//!   [`between`], or [`require`] with any other rule.
//! * Columns: [`require_len`], [`all_finite`], [`check_indices`], or
//!   [`each`] with any other rule. [`Rows`] checks the columns of a table
//!   against its number of rows, and that number against a limit.
//! * Sizes, before allocating: [`check_size`], [`checked_product`] and
//!   [`check_offsets`]. A failed allocation aborts the Python process, so
//!   it must never be reachable from user input.
//!
//! The crate depends on thiserror only, so that any crate can use it.

use std::fmt::{self, Display};

/// What a check found wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A column or array has the wrong number of values.
    Length,
    /// A value is not finite, out of range or otherwise not allowed.
    Value,
    /// An index does not point into the table it refers to.
    Index,
    /// A size is beyond its limit.
    TooLarge,
}

/// Invalid user input: what is wrong, where, and with which value.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub struct CheckError {
    /// What was found wrong.
    pub kind: Kind,
    /// The parameter or column.
    pub name: String,
    /// The row of the column, if one row is wrong.
    pub row: Option<usize>,
    /// What the value must be ("must be finite").
    pub rule: String,
    /// The value given.
    pub got: Option<String>,
}

impl Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)?;
        if let Some(row) = self.row {
            write!(f, "[{row}]")?;
        }
        write!(f, ": {}", self.rule)?;
        match &self.got {
            Some(got) => write!(f, ", got {got}"),
            None => Ok(()),
        }
    }
}

impl CheckError {
    /// An error of `name`, which breaks `rule`; see [`CheckError::at`] and
    /// [`CheckError::got`].
    pub fn new(kind: Kind, name: impl Into<String>, rule: impl Into<String>) -> Self {
        Self {
            kind,
            name: name.into(),
            row: None,
            rule: rule.into(),
            got: None,
        }
    }

    /// [`CheckError::new`] of [`Kind::Value`], for rules without a check of
    /// their own.
    pub fn value(name: impl Into<String>, rule: impl Into<String>) -> Self {
        Self::new(Kind::Value, name, rule)
    }

    /// The error, of row `row`.
    #[must_use]
    pub fn at(self, row: usize) -> Self {
        Self {
            row: Some(row),
            ..self
        }
    }

    /// The error, with the value given.
    #[must_use]
    pub fn got(self, value: impl Display) -> Self {
        Self {
            got: Some(value.to_string()),
            ..self
        }
    }
}

/// Result of a check.
pub type Result<T> = std::result::Result<T, CheckError>;

const FINITE: &str = "must be finite";

/// `value`, if `ok`.
pub fn require<T: Display>(name: &str, value: T, ok: bool, rule: &str) -> Result<T> {
    if ok {
        Ok(value)
    } else {
        Err(CheckError::value(name, rule).got(value))
    }
}

/// `value`, if it is finite.
pub fn finite(name: &str, value: f64) -> Result<f64> {
    require(name, value, value.is_finite(), FINITE)
}

/// `value`, if it is not NaN: a limit, which may be infinite.
pub fn not_nan(name: &str, value: f64) -> Result<f64> {
    require(name, value, !value.is_nan(), "must not be NaN")
}

/// `value`, if it is finite and above 0.
pub fn positive(name: &str, value: f64) -> Result<f64> {
    let ok = value.is_finite() && value > 0.0;
    require(name, value, ok, "must be finite and positive")
}

/// `value`, if it is finite and at least 0.
pub fn nonnegative(name: &str, value: f64) -> Result<f64> {
    let ok = value.is_finite() && value >= 0.0;
    require(name, value, ok, "must be finite and not negative")
}

/// `value`, if it is from `low` to `high`, both included (NaN is not).
pub fn within<T: PartialOrd + Display>(name: &str, value: T, low: T, high: T) -> Result<T> {
    if low <= value && value <= high {
        Ok(value)
    } else {
        Err(CheckError::value(name, format!("must be from {low} to {high}")).got(value))
    }
}

/// `value`, if it is above `low` and below `high` (NaN is not).
pub fn between<T: PartialOrd + Display>(name: &str, value: T, low: T, high: T) -> Result<T> {
    let rule = format!("must be above {low} and below {high}");
    let ok = low < value && value < high;
    require(name, value, ok, &rule)
}

/// Error unless the `len` values of `name` are `expected`.
pub fn require_len(name: &str, len: usize, expected: usize) -> Result<()> {
    if len == expected {
        return Ok(());
    }
    let rule = format!("must have length {expected}");
    Err(CheckError::new(Kind::Length, name, rule).got(len))
}

/// Error naming the first of `values` that is not `ok`.
pub fn each<'a, T: Display + 'a>(
    name: &str,
    values: impl IntoIterator<Item = &'a T>,
    rule: &str,
    ok: impl Fn(&T) -> bool,
) -> Result<()> {
    match values.into_iter().enumerate().find(|(_, v)| !ok(v)) {
        Some((row, v)) => Err(CheckError::value(name, rule).at(row).got(v)),
        None => Ok(()),
    }
}

/// Error unless every one of `values` is finite.
pub fn all_finite<'a>(name: &str, values: impl IntoIterator<Item = &'a f64>) -> Result<()> {
    each(name, values, FINITE, |v| v.is_finite())
}

/// Error unless every one of `values` is a row of a table of `n_rows` rows.
pub fn check_indices<'a>(
    name: &str,
    values: impl IntoIterator<Item = &'a i64>,
    n_rows: usize,
) -> Result<()> {
    let rule = format!("must be at least 0 and below {n_rows}");
    each(name, values, &rule, |&v| {
        usize::try_from(v).is_ok_and(|v| v < n_rows)
    })
    .map_err(|e| CheckError {
        kind: Kind::Index,
        ..e
    })
}

/// The rows of a table: their number, and the table's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows<'a> {
    table: &'a str,
    n: usize,
}

impl<'a> Rows<'a> {
    /// The `n` rows of `table`, at most `limit`.
    pub fn checked(table: &'a str, n: usize, limit: usize) -> Result<Self> {
        check_size(&format!("the number of {table}"), n, limit)?;
        Ok(Self { table, n })
    }

    /// The `n` rows of `table`, however many.
    pub fn unlimited(table: &'a str, n: usize) -> Self {
        Self { table, n }
    }

    /// The number of rows.
    pub fn count(self) -> usize {
        self.n
    }

    /// Error unless the column `<table>.<column>` has a value per row.
    pub fn column(self, column: &str, len: usize) -> Result<()> {
        require_len(&format!("{}.{column}", self.table), len, self.n)
    }
}

/// `size`, if it is at most `limit`.
pub fn check_size(name: &str, size: usize, limit: usize) -> Result<usize> {
    if size <= limit {
        return Ok(size);
    }
    let rule = format!("must be at most {limit}");
    Err(CheckError::new(Kind::TooLarge, name, rule).got(size))
}

/// Product of `dims` (e.g. grid nodes), if it is at most `limit`. The
/// product saturates instead of overflowing.
pub fn checked_product(name: &str, dims: &[usize], limit: usize) -> Result<usize> {
    let size = dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d));
    check_size(name, size, limit)
}

/// Number of events described by the column `name` of `offsets`, the rows
/// of event `i` being `offsets[i]..offsets[i + 1]`: the offsets must start
/// at 0, never decrease and end at `n_rows`, and there must be at most
/// `max_events` events. This is checked before anything is allocated per
/// event, so an `offsets` array made with `np.broadcast_to` cannot claim
/// more events than allowed.
pub fn check_offsets(
    name: &str,
    offsets: impl ExactSizeIterator<Item = i64>,
    n_rows: usize,
    max_events: usize,
) -> Result<usize> {
    let Some(last) = offsets.len().checked_sub(1) else {
        let rule = "must have at least one value";
        return Err(CheckError::new(Kind::Length, name, rule));
    };
    let n_events = check_size("the number of events", last, max_events)?;
    let mut previous = 0;
    for (i, offset) in offsets.enumerate() {
        let rule = if i == 0 && offset != 0 {
            "must be 0".to_string()
        } else if offset < previous {
            format!("must not decrease from {previous}")
        } else if i == last && usize::try_from(offset) != Ok(n_rows) {
            format!("must be the number of rows {n_rows}")
        } else {
            previous = offset;
            continue;
        };
        return Err(CheckError::value(name, rule).at(i).got(offset));
    }
    Ok(n_events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn message<T: std::fmt::Debug>(r: Result<T>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn scalars() {
        assert_eq!(finite("x", -2.0), Ok(-2.0));
        assert_eq!(not_nan("x", f64::INFINITY), Ok(f64::INFINITY));
        assert_eq!(
            message(not_nan("x", f64::NAN)),
            "x: must not be NaN, got NaN"
        );
        assert_eq!(positive("x", 2.0), Ok(2.0));
        assert_eq!(nonnegative("x", 0.0), Ok(0.0));
        assert_eq!(within("x", 1, 1, 3), Ok(1));
        assert_eq!(within("x", 0.5, 0.0, 0.5), Ok(0.5));
        assert_eq!(between("x", 1, 0, 2), Ok(1));
        for level in [0.95, 100.0, f64::NAN] {
            let rule = "confidence_level: must be above 1 and below 100, got";
            assert_eq!(
                message(between("confidence_level", level, 1.0, 100.0)),
                format!("{rule} {level}")
            );
        }
        assert_eq!(message(finite("x", f64::NAN)), "x: must be finite, got NaN");
        assert_eq!(
            message(positive("dt", 0.0)),
            "dt: must be finite and positive, got 0"
        );
        assert!(positive("dt", f64::INFINITY).is_err());
        assert_eq!(
            message(nonnegative("cutoff", -0.5)),
            "cutoff: must be finite and not negative, got -0.5"
        );
        assert!(nonnegative("cutoff", f64::INFINITY).is_err());
        assert_eq!(
            message(within("n_trials", 0, 1, 30)),
            "n_trials: must be from 1 to 30, got 0"
        );
        assert!(within("x", f64::NAN, 0.0, 1.0).is_err());
    }

    #[test]
    fn columns() {
        assert_eq!(require_len("time", 3, 3), Ok(()));
        let e = require_len("time", 2, 3).unwrap_err();
        assert_eq!(e.kind, Kind::Length);
        assert_eq!(e.to_string(), "time: must have length 3, got 2");
        assert_eq!(all_finite("time", &[1.0, 2.0]), Ok(()));
        let e = all_finite("time", &[1.0, f64::NEG_INFINITY]).unwrap_err();
        assert_eq!((e.kind, e.row), (Kind::Value, Some(1)));
        assert_eq!(e.to_string(), "time[1]: must be finite, got -inf");
        assert_eq!(check_indices("event", &[0, 4], 5), Ok(()));
        for bad in [-1, 5, i64::MIN, i64::MAX] {
            let e = check_indices("event", &[0, 4, bad], 5).unwrap_err();
            assert_eq!((e.kind, e.row), (Kind::Index, Some(2)));
            assert_eq!(
                e.to_string(),
                format!("event[2]: must be at least 0 and below 5, got {bad}")
            );
        }
        let phases = each("phase", &[0, 1, 2], "must be 0 (P) or 1 (S)", |p| *p < 2);
        assert_eq!(message(phases), "phase[2]: must be 0 (P) or 1 (S), got 2");
        assert_eq!(
            CheckError::value("grids", "need one per station").to_string(),
            "grids: need one per station"
        );
    }

    #[test]
    fn tables() {
        let rows = Rows::checked("events", 4, 4).unwrap();
        assert_eq!(rows.count(), 4);
        assert_eq!(rows.column("time", 4), Ok(()));
        assert_eq!(
            message(rows.column("time", 0)),
            "events.time: must have length 4, got 0"
        );
        let e = Rows::checked("events", 5, 4).unwrap_err();
        assert_eq!(e.kind, Kind::TooLarge);
        assert_eq!(
            e.to_string(),
            "the number of events: must be at most 4, got 5"
        );
    }

    #[test]
    fn sizes() {
        assert_eq!(check_size("n", 3, 3), Ok(3));
        assert_eq!(
            message(check_size("grid nodes", 4, 3)),
            "grid nodes: must be at most 3, got 4"
        );
        assert_eq!(checked_product("n", &[2, 3, 4], 24), Ok(24));
        assert!(checked_product("n", &[usize::MAX, 2], usize::MAX - 1).is_err());
        assert_eq!(checked_product("n", &[], 1), Ok(1));
    }

    #[test]
    fn offsets() {
        let check = |o: &[i64], n| check_offsets("offsets", o.iter().copied(), n, 2);
        assert_eq!(check(&[0, 2, 5], 5), Ok(2));
        assert_eq!(check(&[0, 2, 2], 2), Ok(2));
        assert_eq!(check(&[0], 0), Ok(0));
        for (o, n, expected) in [
            (&[][..], 0, "offsets: must have at least one value"),
            (&[1, 2], 2, "offsets[0]: must be 0, got 1"),
            (&[-1, 2], 2, "offsets[0]: must be 0, got -1"),
            (&[0, 2, 1], 2, "offsets[2]: must not decrease from 2, got 1"),
            (
                &[0, 1],
                2,
                "offsets[1]: must be the number of rows 2, got 1",
            ),
            (&[0], 2, "offsets[0]: must be the number of rows 2, got 0"),
            (
                &[0, 0, 0, 0],
                0,
                "the number of events: must be at most 2, got 3",
            ),
        ] {
            assert_eq!(message(check(o, n)), expected);
        }
    }

    proptest! {
        #[test]
        fn valid_offsets(sizes in proptest::collection::vec(0usize..5, 0..20)) {
            let mut offsets = vec![0i64];
            for s in &sizes {
                offsets.push(offsets.last().unwrap() + *s as i64);
            }
            let n = *offsets.last().unwrap() as usize;
            let check = |n| check_offsets("offsets", offsets.iter().copied(), n, 100);
            prop_assert_eq!(check(n), Ok(sizes.len()));
            prop_assert!(check(n + 1).is_err());
        }
    }
}
