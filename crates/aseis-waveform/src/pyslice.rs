//! Python's slice semantics (``a[start:stop]``) on an index range.

use std::ops::Range;

/// The indices ``a[start:stop]`` selects from a sequence of `len`.
#[must_use]
pub fn range(len: usize, start: Option<i64>, stop: Option<i64>) -> Range<usize> {
    let n = i64::try_from(len).unwrap_or(i64::MAX);
    let clamp = |v: i64| {
        let v = if v < 0 { v.saturating_add(n) } else { v };
        v.clamp(0, n) as usize
    };
    let a = start.map_or(0, clamp);
    let b = stop.map_or(len, clamp);
    a..b.max(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices() {
        assert_eq!(range(5, Some(1), Some(3)), 1..3);
        assert_eq!(range(5, Some(-2), None), 3..5);
        assert_eq!(range(5, None, Some(-1)), 0..4);
        assert_eq!(range(5, Some(4), Some(2)), 4..4);
        assert_eq!(range(5, Some(-9), Some(9)), 0..5);
        assert_eq!(range(0, Some(0), Some(-1)), 0..0);
    }
}
