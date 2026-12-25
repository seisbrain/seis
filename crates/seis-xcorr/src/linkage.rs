//! Single-linkage clustering of a condensed distance matrix, in SciPy's
//! linkage-matrix format.
//!
//! [`linkage`] takes the `n (n - 1) / 2` distances of `n` items in
//! SciPy's condensed order (pairs `(i, j)`, `i < j`, row by row;
//! [`condensed_index`]) and returns `n - 1` merges `[a, b, distance,
//! count]`: items are clusters `0..n`, the merge of row `k` is cluster `n
//! + k`, `a < b`, and rows are in order of increasing distance, as
//! ``scipy.cluster.hierarchy.linkage`` returns (so its ``dendrogram`` and
//! ``fcluster`` take it). The distance of two clusters is that of their
//! closest members, as in Detex; the merges are Prim's minimum spanning
//! tree, `O(n^2)` in time and over the matrix in memory.

use crate::error::{Result, XcorrError};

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
pub fn linkage(distances: &[f64], n: usize) -> Result<Vec<Merge>> {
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
    let mut raw = minimum_spanning_tree(distances, n);
    // A stable sort by distance, then labels by union-find, as SciPy.
    raw.sort_by(|x, y| x.2.total_cmp(&y.2));
    Ok(label(&raw, n))
}

/// Prim's algorithm: the `n - 1` tree edges in the order they are added.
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
            if nearest[i] < best {
                (y, best) = (i, nearest[i]);
            }
        }
        out.push((x, y, best));
        x = y;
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
    fn naive(points: &[f64]) -> Vec<(Vec<usize>, Vec<usize>, f64)> {
        let n = points.len();
        let dist = |i: usize, j: usize| (points[i] - points[j]).abs();
        let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let mut out = Vec::new();
        let between = |a: &[usize], b: &[usize]| {
            a.iter()
                .flat_map(|&i| b.iter().map(move |&j| dist(i, j)))
                .fold(f64::INFINITY, f64::min)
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
        // scipy.cluster.hierarchy.linkage([1, 3, 7, 2, 6, 4]):
        // the points 0, 1, 3, 7 (distances |a - b|).
        let d = condensed(&[0.0, 1.0, 3.0, 7.0]);
        assert_eq!(d, vec![1.0, 3.0, 7.0, 2.0, 6.0, 4.0]);
        let z = linkage(&d, 4).unwrap();
        let rows: Vec<_> = z.iter().map(|m| (m.a, m.b, m.distance, m.count)).collect();
        assert_eq!(rows, vec![(0, 1, 1.0, 2), (2, 4, 2.0, 3), (3, 5, 4.0, 4)]);
    }

    #[test]
    fn degenerate_inputs() {
        assert!(linkage(&[], 0).unwrap().is_empty());
        assert!(linkage(&[], 1).unwrap().is_empty());
        let z = linkage(&[0.5], 2).unwrap();
        assert_eq!(
            z,
            vec![Merge {
                a: 0,
                b: 1,
                distance: 0.5,
                count: 2
            }]
        );
        assert!(linkage(&[0.5, 1.0], 3).is_err());
        assert!(linkage(&[f64::NAN], 2).is_err());
        assert!(linkage(&[-1.0], 2).is_err());
        assert_eq!(condensed_index(4, 2, 1), condensed_index(4, 1, 2));
    }

    proptest! {
        #[test]
        fn matches_the_textbook_algorithm(
            points in prop::collection::vec(0.0..100.0f64, 2..14),
        ) {
            let n = points.len();
            let d = condensed(&points);
            let z = linkage(&d, n).unwrap();
            prop_assert_eq!(z.len(), n - 1);
            let m = members(&z, n);
            // Distances agree in order; each merge is of clusters
            // that exist, and its count is their total.
            let mut seen = vec![false; 2 * n - 1];
            for (k, (row, (_, _, ds))) in z.iter().zip(&naive(&points)).enumerate() {
                prop_assert_eq!(row.distance, *ds);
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
    }
}
