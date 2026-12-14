//! Checks on sizes that come from user input, done before allocating: a
//! failed allocation aborts the Python process, so it must never be
//! reachable from user input (AGENTS.md: "Never panic across the FFI
//! boundary on user input").

use thiserror::Error;

/// An input size beyond a documented limit, or invalid event offsets.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum LimitError {
    /// A size (or a product of sizes) is larger than its limit.
    #[error("{name} is {size}, more than the limit {limit}")]
    TooLarge {
        /// What is counted.
        name: String,
        /// The size (saturated at `usize::MAX` on overflow).
        size: usize,
        /// The limit.
        limit: usize,
    },
    /// Event offsets that do not split the rows into events.
    #[error("offsets {0}")]
    Offsets(String),
}

/// `size`, if it is at most `limit`.
pub fn check_size(name: &str, size: usize, limit: usize) -> Result<usize, LimitError> {
    if size > limit {
        return Err(LimitError::TooLarge {
            name: name.to_string(),
            size,
            limit,
        });
    }
    Ok(size)
}

/// Product of `dims` (e.g. grid nodes), if it is at most `limit`. The
/// product saturates instead of overflowing.
pub fn checked_product(name: &str, dims: &[usize], limit: usize) -> Result<usize, LimitError> {
    let size = dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d));
    check_size(name, size, limit)
}

/// Number of events described by `offsets`, the rows of event `i` being
/// `offsets[i]..offsets[i + 1]`: the offsets must start at 0, never
/// decrease and end at `n_rows`, and there must be at most `max_events`
/// events. This is checked before anything is allocated per event, so an
/// `offsets` array made with `np.broadcast_to` cannot claim more events
/// than allowed.
pub fn check_offsets(
    offsets: impl ExactSizeIterator<Item = i64>,
    n_rows: usize,
    max_events: usize,
) -> Result<usize, LimitError> {
    let len = offsets.len();
    if len == 0 {
        return Err(LimitError::Offsets("must have at least one element".into()));
    }
    let n_events = check_size("the number of events", len - 1, max_events)?;
    let mut prev = None;
    for (i, o) in offsets.enumerate() {
        match prev {
            None if o != 0 => {
                return Err(LimitError::Offsets(format!("must start at 0, not {o}")));
            }
            Some(p) if o < p => {
                return Err(LimitError::Offsets(format!(
                    "must not decrease (offsets[{i}] = {o} < {p})"
                )));
            }
            _ => {}
        }
        prev = Some(o);
    }
    let last = prev.unwrap_or(0);
    if usize::try_from(last).ok() != Some(n_rows) {
        return Err(LimitError::Offsets(format!(
            "must end at the number of rows {n_rows}, not {last}"
        )));
    }
    Ok(n_events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn sizes() {
        assert_eq!(check_size("n", 3, 3), Ok(3));
        let e = check_size("grid nodes", 4, 3).unwrap_err();
        assert_eq!(e.to_string(), "grid nodes is 4, more than the limit 3");
        assert_eq!(checked_product("n", &[2, 3, 4], 24), Ok(24));
        assert!(checked_product("n", &[usize::MAX, 2], usize::MAX - 1).is_err());
        assert_eq!(checked_product("n", &[], 1), Ok(1));
    }

    #[test]
    fn offsets() {
        assert_eq!(check_offsets([0i64, 2, 2, 5].into_iter(), 5, 10), Ok(3));
        assert_eq!(check_offsets([0i64].into_iter(), 0, 10), Ok(0));
        let err = |o: &[i64], n| {
            check_offsets(o.iter().copied(), n, 2)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(err(&[], 0), "offsets must have at least one element");
        assert_eq!(err(&[1, 2], 2), "offsets must start at 0, not 1");
        assert_eq!(
            err(&[0, 2, 1], 2),
            "offsets must not decrease (offsets[2] = 1 < 2)"
        );
        assert_eq!(
            err(&[0, 1], 2),
            "offsets must end at the number of rows 2, not 1"
        );
        assert_eq!(
            err(&[0, 0, 0, 0], 0),
            "the number of events is 3, more than the limit 2"
        );
    }

    proptest! {
        #[test]
        fn valid_offsets(sizes in proptest::collection::vec(0usize..5, 0..20)) {
            let mut offsets = vec![0i64];
            for s in &sizes {
                offsets.push(offsets.last().unwrap() + *s as i64);
            }
            let n = *offsets.last().unwrap() as usize;
            prop_assert_eq!(check_offsets(offsets.iter().copied(), n, 100), Ok(sizes.len()));
            prop_assert!(check_offsets(offsets.iter().copied(), n + 1, 100).is_err());
        }
    }
}
