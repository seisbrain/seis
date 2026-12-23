//! Points joined into groups, pair by pair (a union-find).
//!
//! `parent` has a point of its group for each one, and the root of the group
//! for itself: `(0..n).collect()` at the start. The caller joins two groups by
//! making one root the parent of the other, and so decides which one stays.

/// The root of the group of point `i`. Shortens the way to it.
#[inline]
pub fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_has_one_root_and_gets_shorter() {
        let mut parent = vec![0, 0, 1, 2, 3, 5];
        assert_eq!(root(&mut parent, 4), 0);
        assert_eq!(parent, [0, 0, 0, 2, 2, 5]);
        assert_eq!(root(&mut parent, 5), 5);
    }
}
