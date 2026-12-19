//! Pins: every value of named output columns, in a text fixture, compared
//! element by element. Exact values (integers, text, flags) must be equal;
//! floats match within the tolerance that the test of each program states.

use std::collections::HashMap;
use std::fmt::{Debug, Write as _};

/// Named columns of values, in order.
pub type Columns<T> = Vec<(String, Vec<T>)>;

/// The change of a float that pins must catch: every tolerance is below
/// it ([`compare`] fails otherwise).
pub const CHANGE: f64 = 1e-6;

/// A pinned value.
pub trait Pinned: Clone + PartialEq {
    /// The value as a fixture writes it.
    fn text(&self) -> String;

    /// The value that [`text`](Self::text) wrote.
    fn parse(text: &str) -> Self;

    /// The float compared within a tolerance; `None` for an exact value.
    fn float(&self) -> Option<f64>;

    /// A changed value: a float plus [`CHANGE`], else any other value.
    fn changed(&self, by: f64) -> Self;
}

impl Pinned for i64 {
    fn text(&self) -> String {
        self.to_string()
    }

    fn parse(text: &str) -> Self {
        text.parse().unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    fn float(&self) -> Option<f64> {
        None
    }

    fn changed(&self, _: f64) -> Self {
        self ^ 1
    }
}

/// Floats are written as shortest round-trip decimals.
impl Pinned for f64 {
    fn text(&self) -> String {
        format!("{self:?}")
    }

    fn parse(text: &str) -> Self {
        text.parse().unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    fn float(&self) -> Option<f64> {
        Some(*self)
    }

    fn changed(&self, by: f64) -> Self {
        self + by
    }
}

/// The first mismatch of column `name`, as a message.
fn mismatch<T: Pinned>(
    name: &str,
    got: &[T],
    want: &[T],
    tolerance: &impl Fn(&str, f64) -> f64,
) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{name}: {} values != {}", got.len(), want.len()));
    }
    got.iter().zip(want).enumerate().find_map(|(k, (g, w))| {
        let ok = match (g.float(), w.float()) {
            (Some(g), Some(w)) if !w.is_nan() => {
                let tol = tolerance(name, w);
                if tol.is_nan() || tol >= CHANGE {
                    return Some(format!(
                        "{name}[{k}]: the pin of {w:?} is too loose, {tol:e}"
                    ));
                }
                g == w || (g - w).abs() <= tol
            }
            (Some(g), Some(_)) => g.is_nan(),
            _ => g == w,
        };
        (!ok).then(|| format!("{name}[{k}]: {} != {}", g.text(), w.text()))
    })
}

/// The mismatches of `got` (computed) against `want` (a fixture), as
/// messages (none: they match): the first of each column. A float matches
/// within `tolerance(column, pinned value)`, and NaN matches only NaN.
pub fn compare<T: Pinned>(
    got: &Columns<T>,
    want: &Columns<T>,
    tolerance: impl Fn(&str, f64) -> f64,
) -> Vec<String> {
    let mut bad = Vec::new();
    if got.len() != want.len() {
        bad.push(format!("{} columns != {}", got.len(), want.len()));
    }
    for ((name, g), (wname, w)) in got.iter().zip(want) {
        if name == wname {
            bad.extend(mismatch(name, g, w, &tolerance));
        } else {
            bad.push(format!("column {name} != {wname}"));
        }
    }
    bad
}

/// The pins of one result: its exact and its float columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pins {
    pub exact: Columns<i64>,
    pub values: Columns<f64>,
}

impl Pins {
    /// Append the exact column `name`.
    pub fn exact<T: Copy + TryInto<i64, Error: Debug>>(&mut self, name: &str, v: &[T]) {
        let v = v.iter().map(|&x| x.try_into().unwrap()).collect();
        self.exact.push((name.to_string(), v));
    }

    /// Append the float column `name`.
    pub fn value(&mut self, name: &str, v: &[f64]) {
        self.values.push((name.to_string(), v.to_vec()));
    }

    /// [`compare`] of both kinds of column.
    pub fn mismatches(&self, want: &Pins, tolerance: impl Fn(&str, f64) -> f64) -> Vec<String> {
        let mut bad = compare(&self.exact, &want.exact, &tolerance);
        bad.extend(compare(&self.values, &want.values, &tolerance));
        bad
    }

    /// [`assert_catches_changes`] of both kinds of column.
    pub fn assert_catches_changes(
        &self,
        case: &str,
        want: &Pins,
        tolerance: impl Fn(&str, f64) -> f64,
    ) -> usize {
        assert_catches_changes(case, &self.exact, &want.exact, &tolerance)
            + assert_catches_changes(case, &self.values, &want.values, &tolerance)
    }

    /// Append the fixture text: the rows `exact <name> <values>`, then the
    /// rows `value <name> <values>`.
    pub fn write_rows(&self, text: &mut String) {
        fn rows<T: Pinned>(text: &mut String, kind: &str, columns: &Columns<T>) {
            for (name, v) in columns {
                let v: Vec<String> = v.iter().map(T::text).collect();
                writeln!(text, "{kind} {name} {}", v.join(" ")).unwrap();
            }
        }
        rows(text, "exact", &self.exact);
        rows(text, "value", &self.values);
    }

    /// The pins that [`write_rows`](Self::write_rows) wrote; lines that
    /// start with `#` are comments.
    pub fn read_rows(text: &str) -> Self {
        let mut pins = Self::default();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let mut words = line.split_whitespace();
            let (kind, name) = (words.next(), words.next().unwrap_or_default().to_string());
            match kind {
                Some("exact") => pins.exact.push((name, words.map(i64::parse).collect())),
                Some("value") => pins.values.push((name, words.map(f64::parse).collect())),
                _ => panic!("unknown fixture line: {line}"),
            }
        }
        pins
    }
}

/// Sum of `column` with weights `1 + k / n` (NaN left out): a
/// position-weighted sum, which the swaps of [`cancelling_swap`] fool.
fn linear_sum(column: &[f64]) -> f64 {
    let n = column.len() as f64;
    let terms = column.iter().enumerate().filter(|(_, x)| !x.is_nan());
    terms.map(|(k, x)| (1.0 + k as f64 / n) * x).sum()
}

/// Rows `(i, j, k, l)` of `column` whose two swaps (i with j, k with l)
/// leave its sum and its position-weighted sum unchanged: `j - i == l - k`,
/// values `a` at `i` and `l` and `b` at `j` and `k`, at least 1e-4 apart (a
/// real change). `None` if the column has no such rows.
pub fn cancelling_swap(column: &[f64]) -> Option<[usize; 4]> {
    let n = column.len();
    for d in 1..n.min(64) {
        // Rows k of the pairs (k, k + d), by their values.
        let mut pairs: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
        for k in 0..n - d {
            let (a, b) = (column[k], column[k + d]);
            if a.is_finite() && b.is_finite() && (a - b).abs() >= 1e-4 {
                let key = (a.to_bits(), b.to_bits());
                pairs.entry(key).or_default().push(k);
            }
        }
        let mut keys: Vec<_> = pairs.keys().copied().collect();
        keys.sort_unstable();
        for (a, b) in keys {
            let Some(back) = pairs.get(&(b, a)) else {
                continue;
            };
            for &i in &pairs[&(a, b)] {
                if let Some(&k) = back.iter().find(|&&k| k.abs_diff(i) > d) {
                    return Some([i, i + d, k, k + d]);
                }
            }
        }
    }
    None
}

/// Assert that `got`, which matches the fixture `want`, no longer does
/// ([`compare`] names the changed column) after each of these changes of
/// any one column: [`CHANGE`] added to its
/// first or its last finite value, or added to one value and taken from
/// another; a value turned NaN; an exact value changed; the rows reversed;
/// two rows swapped; and two swaps that keep its sums
/// ([`cancelling_swap`]). Returns the number of columns with such swaps.
pub fn assert_catches_changes<T: Pinned>(
    case: &str,
    got: &Columns<T>,
    want: &Columns<T>,
    tolerance: impl Fn(&str, f64) -> f64,
) -> usize {
    assert_eq!(compare(got, want, &tolerance), [""; 0], "{case}");
    // (A real change: at least what the pins must catch.)
    let differ = |a: &T, b: &T| match (a.float(), b.float()) {
        (Some(a), Some(b)) => a.is_nan() != b.is_nan() || (a - b).abs() >= CHANGE,
        _ => a != b,
    };
    let mut cancelling = 0;
    let mut changed = got.clone();
    for (c, (name, column)) in got.iter().enumerate() {
        // The whole comparison finds the change, in its column alone.
        let row = format!("{name}[");
        let mut caught = |what: &str, change: &dyn Fn(&mut Vec<T>)| {
            change(&mut changed[c].1);
            let bad = compare(&changed, want, &tolerance);
            let found = !bad.is_empty() && bad.iter().all(|b| b.starts_with(&row));
            assert!(found, "{case}: {name}, {what}: not caught ({bad:?})");
            changed[c].1.clone_from(column);
        };
        let n = column.len();
        let is_finite = |k: &usize| column[*k].float().is_none_or(f64::is_finite);
        let rows: Vec<usize> = (0..n).filter(is_finite).collect();
        let (Some(&first), Some(&last)) = (rows.first(), rows.last()) else {
            continue;
        };
        for k in [first, last] {
            caught(&format!("[{k}] changed"), &|v| v[k] = v[k].changed(CHANGE));
        }
        if column[first].float().is_some() {
            caught(&format!("[{first}] turned NaN"), &|v| {
                v[first] = v[first].changed(f64::NAN);
            });
        }
        let (i, j) = (rows[rows.len() / 3], rows[2 * rows.len() / 3]);
        if i != j {
            caught(&format!("[{i}] and [{j}] changed"), &|v| {
                v[i] = v[i].changed(CHANGE);
                v[j] = v[j].changed(-CHANGE);
            });
        }
        if (0..n).any(|k| differ(&column[k], &column[n - 1 - k])) {
            caught("reversed", &|v| v.reverse());
        }
        if let Some(&j) = rows
            .iter()
            .rev()
            .find(|&&j| differ(&column[first], &column[j]))
        {
            caught(&format!("[{first}] and [{j}] swapped"), &|v| {
                v.swap(first, j)
            });
        }
        let floats =
            |v: &[T]| -> Vec<f64> { v.iter().map(|x| x.float().unwrap_or(f64::NAN)).collect() };
        let x = floats(column);
        if let Some([i, j, k, l]) = cancelling_swap(&x) {
            let mut y = x.clone();
            y.swap(i, j);
            y.swap(k, l);
            let (before, after) = (linear_sum(&x), linear_sum(&y));
            let rounding = 1e-9 * before.abs().max(1.0);
            assert!((after - before).abs() <= rounding, "{case}: {name}");
            caught(&format!("[{i}]-[{j}] and [{k}]-[{l}] swapped"), &|v| {
                v.swap(i, j);
                v.swap(k, l);
            });
            cancelling += 1;
        }
    }
    cancelling
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pins() -> Pins {
        let mut p = Pins::default();
        p.exact("n", &[3_usize, 0, 7]);
        p.exact("none", &[0_i64; 0]);
        p.value("x", &[1.5, f64::NAN, -2e-300, f64::INFINITY]);
        p.value("swaps", &[1.0, 2.0, 0.0, 2.0, 1.0]);
        p.value("empty", &[]);
        p
    }

    fn close(_: &str, want: f64) -> f64 {
        1e-9 * want.abs().min(1.0)
    }

    #[test]
    fn rows_round_trip() {
        let mut text = String::from("# a comment\n");
        pins().write_rows(&mut text);
        let want = "# a comment\nexact n 3 0 7\nexact none \n\
                    value x 1.5 NaN -2e-300 inf\nvalue swaps 1.0 2.0 0.0 2.0 1.0\nvalue empty \n";
        assert_eq!(text, want);
        let back = Pins::read_rows(&text);
        assert_eq!(back.mismatches(&pins(), |_, _| 0.0), [""; 0]);
        let mut again = String::from("# a comment\n");
        back.write_rows(&mut again);
        assert_eq!(again, want);
    }

    #[test]
    #[should_panic(expected = "unknown fixture line: mode legacy")]
    fn unknown_rows_are_refused() {
        Pins::read_rows("mode legacy\n");
    }

    #[test]
    fn mismatches_name_the_first_value_of_each_column() {
        let mut p = pins();
        p.exact[0].1[2] = 8;
        p.values[0].1[0] = 1.5 + 2e-9;
        p.values[0].1[1] = 0.0;
        p.values[1].1.pop();
        p.values[2].0 = "other".into();
        let want = [
            "n[2]: 8 != 7",
            "x[0]: 1.500000002 != 1.5",
            "swaps: 4 values != 5",
            "column other != empty",
        ];
        assert_eq!(p.mismatches(&pins(), close), want);
        p.exact.pop();
        let bad = compare(&p.exact, &pins().exact, close);
        assert_eq!(bad, ["1 columns != 2", "n[2]: 8 != 7"]);
        // NaN matches NaN only, infinity itself; a tolerance applies to
        // the finite values and must be able to catch a change of 1e-6.
        let one = |x: f64| vec![("x".to_string(), vec![x])];
        assert!(compare(&one(1.0 + 5e-10), &one(1.0), close).is_empty());
        assert_eq!(compare(&one(1.0), &one(f64::NAN), close).len(), 1);
        assert_eq!(compare(&one(1.0), &one(f64::INFINITY), close).len(), 1);
        let loose = compare(&one(1.0), &one(1.0), |_, _| CHANGE);
        assert_eq!(loose, ["x[0]: the pin of 1.0 is too loose, 1e-6"]);
    }

    #[test]
    fn changes_are_caught_and_counted() {
        let p = pins();
        assert_eq!(p.assert_catches_changes("pins", &p, close), 1);
    }

    #[test]
    #[should_panic(expected = "pins: x, [0] changed: not caught")]
    fn a_change_that_is_not_caught_fails() {
        // (A value that absorbs the change.)
        let x = vec![("x".to_string(), vec![1e12])];
        assert_catches_changes("pins", &x, &x, close);
    }

    #[test]
    fn cancelling_swaps_keep_the_sums() {
        let x = [5.0, 1.0, 2.0, 0.0, 2.0, 1.0];
        assert_eq!(cancelling_swap(&x), Some([1, 2, 4, 5]));
        let y = [5.0, 2.0, 1.0, 0.0, 1.0, 2.0];
        assert!((linear_sum(&x) - linear_sum(&y)).abs() < 1e-12);
        assert_eq!(cancelling_swap(&[1.0, 2.0, 3.0]), None);
    }
}
