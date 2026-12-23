//! Agglomerative hierarchical clustering of a condensed distance matrix,
//! in SciPy's linkage-matrix format.
//!
//! [`linkage`] takes the `n (n - 1) / 2` distances of `n` items in
//! SciPy's condensed order (pairs `(i, j)`, `i < j`, row by row;
//! [`condensed_index`]) and returns `n - 1` merges `[a, b, distance,
//! count]`: items are clusters `0..n`, the merge of row `k` is cluster `n
//! + k`, `a < b`, and rows are in order of increasing distance, as
//! ``scipy.cluster.hierarchy.linkage`` returns (so its ``dendrogram`` and
//! ``fcluster`` take it). Single linkage is Prim's minimum spanning tree;
//! the others are the nearest-neighbour chain (Müllner, 2011, Modern
//! hierarchical, agglomerative clustering algorithms, arXiv:1109.2378),
//! both `O(n^2)` in time and over the matrix in memory.

use crate::error::{Result, XcorrError};

/// How the distance of a merged cluster to the others is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// The smallest distance between their members.
    Single,
    /// The largest distance between their members.
    Complete,
    /// The mean distance between their members (UPGMA).
    Average,
    /// The mean of the two merged clusters' distances (WPGMA).
    Weighted,
}

impl Method {
    /// The names, as SciPy's ``method``.
    pub const NAMES: [&'static str; 4] = ["single", "complete", "average", "weighted"];

    /// The method named `name` ([`Method::NAMES`]).
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "single" => Ok(Self::Single),
            "complete" => Ok(Self::Complete),
            "average" => Ok(Self::Average),
            "weighted" => Ok(Self::Weighted),
            _ => Err(XcorrError::invalid(format!(
                "linkage: must be one of {:?}, got {name:?}",
                Self::NAMES
            ))),
        }
    }

    /// The method's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    /// The distance of the merge of `x` and `y` (sizes `nx`, `ny`) to a
    /// third cluster at `dx` from `x` and `dy` from `y`.
    fn update(self, dx: f64, dy: f64, nx: f64, ny: f64) -> f64 {
        match self {
            Self::Single => dx.min(dy),
            Self::Complete => dx.max(dy),
            Self::Average => (nx * dx + ny * dy) / (nx + ny),
            Self::Weighted => 0.5 * (dx + dy),
        }
    }
}

/// The position of the pair `(i, j)` (`i != j`, both below `n`) in a
/// condensed matrix of `n` items.
#[must_use]
pub fn condensed_index(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i < j { (i, j) } else { (j, i) };
    n * i - i * (i + 1) / 2 + (j - i - 1)
}

/// One merge of the linkage matrix: clusters `a < b` at `distance`,
/// making a cluster of `count` items.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Merge {
    /// The first cluster (the smaller id).
    pub a: usize,
    /// The second cluster.
    pub b: usize,
    /// The distance between them.
    pub distance: f64,
    /// Items in the merged cluster.
    pub count: usize,
}

/// The linkage of `n` items from their condensed `distances`
/// (`n (n - 1) / 2` of them, finite and not negative).
///
/// # Errors
///
/// When `distances` does not have `n (n - 1) / 2` values, or one is not
/// finite or is negative.
pub fn linkage(distances: &[f64], n: usize, method: Method) -> Result<Vec<Merge>> {
    let pairs = n.saturating_mul(n.saturating_sub(1)) / 2;
    if distances.len() != pairs {
        return Err(XcorrError::invalid(format!(
            "{} distances given for {n} items, which have {pairs} pairs",
            distances.len()
        )));
    }
    if let Some((k, d)) = distances
        .iter()
        .enumerate()
        .find(|(_, d)| !(d.is_finite() && **d >= 0.0))
    {
        return Err(XcorrError::invalid(format!(
            "distance {k} is {d}; distances must be finite and not negative"
        )));
    }
    if n < 2 {
        return Ok(Vec::new());
    }
    let mut raw = match method {
        Method::Single => minimum_spanning_tree(distances, n),
        _ => nearest_neighbour_chain(distances, n, method),
    };
    // A stable sort by distance, then labels by union-find, as SciPy.
    raw.sort_by(|x, y| x.2.total_cmp(&y.2));
    Ok(label(&raw, n))
}

/// Checks that `merges` is a dendrogram of `n` items, as [`linkage`]
/// makes: `n - 1` merges (none for fewer than two items), merge `k` of two
/// different clusters below `n + k` not merged before, with its count the
/// sum of theirs, at a distance not negative (nor NaN) and not below the
/// previous merge's.
///
/// # Errors
///
/// The first merge that breaks a rule, named.
pub fn check(merges: &[Merge], n: usize) -> Result<()> {
    let expected = n.saturating_sub(1);
    if merges.len() != expected {
        return Err(XcorrError::invalid(format!(
            "the linkage has {} merges but {n} traces have {expected}",
            merges.len()
        )));
    }
    let mut size = vec![1usize; n];
    size.reserve(expected);
    let mut used = vec![false; n + expected];
    let mut previous = 0.0;
    for (k, m) in merges.iter().enumerate() {
        let next = n + k;
        let valid = m.a < next && m.b < next && m.a != m.b && !used[m.a] && !used[m.b];
        // (Not `<`: NaN fails too.)
        let ordered = m.distance >= previous;
        if !valid || m.count != size[m.a] + size[m.b] || !ordered {
            return Err(XcorrError::invalid(format!(
                "linkage row {k} ({}, {}, {}, {}) is not a merge of a dendrogram of {n} traces",
                m.a, m.b, m.distance, m.count
            )));
        }
        used[m.a] = true;
        used[m.b] = true;
        size.push(m.count);
        previous = m.distance;
    }
    Ok(())
}

/// Single linkage by Prim's algorithm: the `n - 1` tree edges in the order
/// they are added.
fn minimum_spanning_tree(distances: &[f64], n: usize) -> Vec<(usize, usize, f64)> {
    let mut merged = vec![false; n];
    let mut nearest = vec![f64::INFINITY; n];
    let mut out = Vec::with_capacity(n - 1);
    let mut x = 0;
    for _ in 0..n - 1 {
        merged[x] = true;
        let (mut y, mut best) = (x, f64::INFINITY);
        for i in 0..n {
            if merged[i] {
                continue;
            }
            let d = distances[condensed_index(n, x, i)];
            if d < nearest[i] {
                nearest[i] = d;
            }
            // (The first candidate even at an infinite distance.)
            if nearest[i] < best || y == x {
                (y, best) = (i, nearest[i]);
            }
        }
        out.push((x, y, best));
        x = y;
    }
    out
}

/// The nearest-neighbour chain: merges of reciprocal nearest neighbours,
/// each cluster kept at the position of its larger member id.
fn nearest_neighbour_chain(
    distances: &[f64],
    n: usize,
    method: Method,
) -> Vec<(usize, usize, f64)> {
    let mut d = distances.to_vec();
    let mut size = vec![1usize; n];
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n - 1);
    for _ in 0..n - 1 {
        if chain.is_empty() {
            let first = (0..n).find(|&i| size[i] > 0);
            chain.push(first.expect("a cluster is left while merges remain"));
        }
        let (x, y, dist) = loop {
            let x = chain[chain.len() - 1];
            let previous = (chain.len() > 1).then(|| chain[chain.len() - 2]);
            // Prefer the previous element on ties, so the chain cannot cycle.
            let (mut y, mut best) = match previous {
                Some(p) => (p, d[condensed_index(n, x, p)]),
                None => (x, f64::INFINITY),
            };
            for i in 0..n {
                if size[i] == 0 || i == x {
                    continue;
                }
                let di = d[condensed_index(n, x, i)];
                // (The first candidate even at an infinite distance.)
                if di < best || y == x {
                    (y, best) = (i, di);
                }
            }
            if previous == Some(y) {
                break (x, y, best);
            }
            chain.push(y);
        };
        chain.truncate(chain.len() - 2);
        let (x, y) = if x < y { (x, y) } else { (y, x) };
        let (nx, ny) = (size[x], size[y]);
        out.push((x, y, dist));
        size[x] = 0;
        size[y] = nx + ny;
        for (i, &ni) in size.iter().enumerate() {
            if ni == 0 || i == y {
                continue;
            }
            let (ix, iy) = (condensed_index(n, i, x), condensed_index(n, i, y));
            d[iy] = method.update(d[ix], d[iy], nx as f64, ny as f64);
        }
    }
    out
}

/// Linkage rows from merges of item ids (sorted by distance): each item
/// replaced by the id of its current cluster, the smaller first.
fn label(raw: &[(usize, usize, f64)], n: usize) -> Vec<Merge> {
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut size = vec![1usize; 2 * n - 1];
    let find = |parent: &mut Vec<usize>, mut x: usize| {
        let mut root = x;
        while parent[root] != root {
            root = parent[root];
        }
        while parent[x] != root {
            let next = parent[x];
            parent[x] = root;
            x = next;
        }
        root
    };
    raw.iter()
        .enumerate()
        .map(|(k, &(x, y, distance))| {
            let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
            let (a, b) = if rx < ry { (rx, ry) } else { (ry, rx) };
            let id = n + k;
            parent[a] = id;
            parent[b] = id;
            size[id] = size[a] + size[b];
            Merge {
                a,
                b,
                distance,
                count: size[id],
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The linkage by the textbook O(n^3) algorithm: merge the closest
    /// pair of clusters (the first in (a, b) order on ties), recomputing
    /// cluster distances from the members.
    fn naive(points: &[f64], method: Method) -> Vec<(Vec<usize>, Vec<usize>, f64)> {
        let n = points.len();
        let dist = |i: usize, j: usize| (points[i] - points[j]).abs();
        let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let mut out = Vec::new();
        let between = |a: &[usize], b: &[usize]| {
            let all: Vec<f64> = a
                .iter()
                .flat_map(|&i| b.iter().map(move |&j| dist(i, j)))
                .collect();
            match method {
                Method::Single => all.iter().copied().fold(f64::INFINITY, f64::min),
                Method::Complete => all.iter().copied().fold(0.0, f64::max),
                Method::Average => all.iter().sum::<f64>() / all.len() as f64,
                Method::Weighted => unreachable!("not checked naively"),
            }
        };
        while clusters.len() > 1 {
            let mut best = (0, 1, f64::INFINITY);
            for a in 0..clusters.len() {
                for b in a + 1..clusters.len() {
                    let d = between(&clusters[a], &clusters[b]);
                    if d < best.2 {
                        best = (a, b, d);
                    }
                }
            }
            let (a, b, d) = best;
            let cb = clusters.remove(b);
            let ca = clusters[a].clone();
            clusters[a].extend(&cb);
            out.push((ca, cb, d));
        }
        out
    }

    fn condensed(points: &[f64]) -> Vec<f64> {
        let n = points.len();
        let mut d = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                d.push((points[i] - points[j]).abs());
            }
        }
        d
    }

    /// The members of every cluster of a linkage.
    fn members(z: &[Merge], n: usize) -> Vec<Vec<usize>> {
        let mut m: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        for row in z {
            let mut both = [m[row.a].clone(), m[row.b].clone()].concat();
            both.sort_unstable();
            m.push(both);
        }
        m
    }

    #[test]
    fn small_example_matches_scipy() {
        // scipy.cluster.hierarchy.linkage([1, 3, 7, 2, 6, 4], method=...):
        // the points 0, 1, 3, 7 (distances |a - b|).
        let d = condensed(&[0.0, 1.0, 3.0, 7.0]);
        assert_eq!(d, vec![1.0, 3.0, 7.0, 2.0, 6.0, 4.0]);
        let rows = |z: Vec<Merge>| -> Vec<(usize, usize, f64, usize)> {
            z.iter().map(|m| (m.a, m.b, m.distance, m.count)).collect()
        };
        assert_eq!(
            rows(linkage(&d, 4, Method::Single).unwrap()),
            vec![(0, 1, 1.0, 2), (2, 4, 2.0, 3), (3, 5, 4.0, 4)]
        );
        assert_eq!(
            rows(linkage(&d, 4, Method::Complete).unwrap()),
            vec![(0, 1, 1.0, 2), (2, 4, 3.0, 3), (3, 5, 7.0, 4)]
        );
        assert_eq!(
            rows(linkage(&d, 4, Method::Average).unwrap()),
            vec![(0, 1, 1.0, 2), (2, 4, 2.5, 3), (3, 5, 5.666666666666667, 4)]
        );
        assert_eq!(
            rows(linkage(&d, 4, Method::Weighted).unwrap()),
            vec![(0, 1, 1.0, 2), (2, 4, 2.5, 3), (3, 5, 5.25, 4)]
        );
    }

    #[test]
    fn check_accepts_linkages_and_names_bad_rows() {
        let z = linkage(&[1.0, 3.0, 2.0, 0.5, 4.0, 6.0], 4, Method::Average).unwrap();
        check(&z, 4).unwrap();
        check(&[], 0).unwrap();
        check(&[], 1).unwrap();
        assert!(
            check(&z, 5)
                .unwrap_err()
                .to_string()
                .contains("3 merges but 5")
        );
        let row = |a, b, distance, count| Merge {
            a,
            b,
            distance,
            count,
        };
        for bad in [
            row(0, 0, 1.0, 2),      // a cluster with itself
            row(0, 9, 1.0, 2),      // not made yet
            row(0, 1, 1.0, 3),      // wrong count
            row(0, 1, f64::NAN, 2), // NaN distance
        ] {
            let e = check(&[bad, row(2, 3, 1.0, 3)], 3).unwrap_err();
            assert!(e.to_string().contains("linkage row 0"), "{e}");
        }
        // A cluster merged twice.
        let e = check(&[row(0, 1, 1.0, 2), row(0, 2, 1.0, 2)], 3).unwrap_err();
        assert!(e.to_string().contains("linkage row 1"), "{e}");
        // Merges out of order; infinite distances are in order (SciPy's
        // averages may overflow to them).
        let e = check(&[row(0, 1, 1.0, 2), row(2, 3, 0.5, 3)], 3).unwrap_err();
        assert!(e.to_string().contains("linkage row 1"), "{e}");
        check(&[row(0, 1, 1.0, 2), row(2, 3, f64::INFINITY, 3)], 3).unwrap();
    }

    #[test]
    fn degenerate_inputs() {
        assert!(linkage(&[], 0, Method::Single).unwrap().is_empty());
        assert!(linkage(&[], 1, Method::Average).unwrap().is_empty());
        let z = linkage(&[0.5], 2, Method::Complete).unwrap();
        assert_eq!(
            z,
            vec![Merge {
                a: 0,
                b: 1,
                distance: 0.5,
                count: 2
            }]
        );
        // Huge distances average to infinity (as in SciPy): still n - 1
        // merges of distinct clusters.
        let huge = [f64::MAX; 6];
        for method in [Method::Single, Method::Average, Method::Weighted] {
            let z = linkage(&huge, 4, method).unwrap();
            assert_eq!(z.len(), 3);
            assert!(z.iter().all(|m| m.a < m.b) && z[2].count == 4, "{z:?}");
        }
        assert!(linkage(&[0.5, 1.0], 3, Method::Single).is_err());
        assert!(linkage(&[f64::NAN], 2, Method::Single).is_err());
        assert!(linkage(&[-1.0], 2, Method::Single).is_err());
        assert!(Method::from_name("ward").is_err());
        for name in Method::NAMES {
            assert_eq!(Method::from_name(name).unwrap().name(), name);
        }
        assert_eq!(condensed_index(4, 2, 1), condensed_index(4, 1, 2));
    }

    proptest! {
        #[test]
        fn matches_the_textbook_algorithm(
            points in prop::collection::vec(0.0..100.0f64, 2..14),
        ) {
            let n = points.len();
            let d = condensed(&points);
            for method in [Method::Single, Method::Complete, Method::Average] {
                let z = linkage(&d, n, method).unwrap();
                let slow = naive(&points, method);
                prop_assert_eq!(z.len(), n - 1);
                let m = members(&z, n);
                // Distances agree in order; each merge is of clusters
                // that exist, and its count is their total.
                let mut seen = vec![false; 2 * n - 1];
                for (k, (row, (_, _, ds))) in z.iter().zip(&slow).enumerate() {
                    prop_assert!((row.distance - ds).abs() <= 1e-9 * (1.0 + ds));
                    prop_assert!(row.a < row.b && row.b < n + k);
                    prop_assert!(!seen[row.a] && !seen[row.b]);
                    seen[row.a] = true;
                    seen[row.b] = true;
                    prop_assert_eq!(row.count, m[n + k].len());
                }
                prop_assert_eq!(m[2 * n - 2].len(), n);
                for w in z.windows(2) {
                    prop_assert!(w[0].distance <= w[1].distance);
                }
            }
            let w = linkage(&d, n, Method::Weighted).unwrap();
            prop_assert_eq!(w.len(), n - 1);
        }
    }
}
