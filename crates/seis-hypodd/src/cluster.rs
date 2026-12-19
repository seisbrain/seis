//! Grouping events into clusters of well-linked events.
//!
//! An event pair is a link when it has at least a threshold number of
//! observations (OBSCC for cross-correlation data, OBSCT for catalog data;
//! with both data types their sum is compared with the total count, as the
//! user guide documents). Clusters are the connected components of the
//! link graph, reported by decreasing size. Clusters of one size come in
//! the original's order (black-box finding, PORTING.md, *Cluster
//! numbers*): a cluster's key is the smallest, over its links, of the
//! larger event id of the link, and the largest key comes first. A
//! threshold of zero disables clustering: every event with data forms one
//! cluster.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::data::Col;

/// Which differential time data a run uses (IDAT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataTypes {
    /// Cross-correlation data only (IDAT 1).
    Cross,
    /// Catalog data only (IDAT 2).
    Catalog,
    /// Both (IDAT 3).
    Both,
}

impl DataTypes {
    /// From the IDAT code.
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            1 => Some(Self::Cross),
            2 => Some(Self::Catalog),
            3 => Some(Self::Both),
            _ => None,
        }
    }

    /// The IDAT code.
    pub fn code(self) -> i64 {
        match self {
            Self::Cross => 1,
            Self::Catalog => 2,
            Self::Both => 3,
        }
    }

    /// Whether cross-correlation data are used.
    pub fn uses_cross(self) -> bool {
        self != Self::Catalog
    }

    /// Whether catalog data are used.
    pub fn uses_catalog(self) -> bool {
        self != Self::Cross
    }

    /// The cross-correlation value, the catalog value or their sum,
    /// according to the data used.
    pub(crate) fn combine(self, cc: usize, ct: usize) -> usize {
        match self {
            Self::Cross => cc,
            Self::Catalog => ct,
            Self::Both => cc + ct,
        }
    }
}

/// Result of [`cluster_events`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Clustering {
    /// Event rows of each cluster (ascending), largest cluster first;
    /// equal sizes in the original's order (see the module's doc).
    pub(crate) clusters: Vec<Vec<usize>>,
    /// Events with data but no link strong enough to join a cluster.
    pub(crate) isolated: Vec<usize>,
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Cluster the events with the (unique) identifiers `ids` from the event
/// pairs (rows) of the cross-correlation observations (`cc`) and of the
/// catalog observations (`ct`), one entry per observation.
pub(crate) fn cluster_events(
    ids: Col<'_, i64>,
    cc: &[(usize, usize)],
    ct: &[(usize, usize)],
    data: DataTypes,
    obs_cc: usize,
    obs_ct: usize,
) -> Clustering {
    let n_events = ids.len();
    let mut counts: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut has_data = vec![false; n_events];
    let key = |a: usize, b: usize| (a.min(b), a.max(b));
    if data.uses_cross() {
        for &(a, b) in cc {
            counts.entry(key(a, b)).or_default().0 += 1;
            has_data[a] = true;
            has_data[b] = true;
        }
    }
    if data.uses_catalog() {
        for &(a, b) in ct {
            counts.entry(key(a, b)).or_default().1 += 1;
            has_data[a] = true;
            has_data[b] = true;
        }
    }
    let threshold = data.combine(obs_cc, obs_ct);
    let members: Vec<usize> = (0..n_events).filter(|&i| has_data[i]).collect();
    if threshold == 0 {
        return Clustering {
            clusters: if members.is_empty() {
                Vec::new()
            } else {
                vec![members]
            },
            isolated: Vec::new(),
        };
    }
    let mut parent: Vec<usize> = (0..n_events).collect();
    // Per event with links, the smallest over them of the larger event id.
    let mut first: Vec<Option<i64>> = vec![None; n_events];
    for ((a, b), (ncc, nct)) in counts {
        if data.combine(ncc, nct) >= threshold && a != b {
            let larger = ids[a].max(ids[b]);
            for e in [a, b] {
                first[e] = Some(first[e].map_or(larger, |v| v.min(larger)));
            }
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut isolated = Vec::new();
    for &i in &members {
        if first[i].is_some() {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(i);
        } else {
            isolated.push(i);
        }
    }
    let mut clusters: Vec<Vec<usize>> = groups.into_values().collect();
    // The key is the id of an event of the cluster, so no two are equal.
    clusters.sort_by_cached_key(|c| Reverse((c.len(), c.iter().filter_map(|&e| first[e]).min())));
    Clustering { clusters, isolated }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        for c in 1..=3 {
            assert_eq!(DataTypes::from_code(c).unwrap().code(), c);
        }
        assert_eq!(DataTypes::from_code(4), None);
        assert!(DataTypes::Both.uses_cross() && DataTypes::Both.uses_catalog());
        assert!(!DataTypes::Cross.uses_catalog() && !DataTypes::Catalog.uses_cross());
    }

    #[test]
    fn components_and_thresholds() {
        // 0-1 strongly linked (3 obs), 1-2 weakly (1 obs), 3-4 strongly, 5 none.
        let ct = vec![
            (0, 1),
            (1, 0),
            (0, 1),
            (1, 2),
            (3, 4),
            (4, 3),
            (3, 4),
            (3, 4),
        ];
        let ids = Col::from(&[10, 11, 12, 13, 14, 15]);
        let r = cluster_events(ids, &[], &ct, DataTypes::Catalog, 0, 3);
        assert_eq!(r.clusters, vec![vec![3, 4], vec![0, 1]]);
        assert_eq!(r.isolated, vec![2]);
        // Threshold 1 joins 2.
        let r = cluster_events(ids, &[], &ct, DataTypes::Catalog, 0, 1);
        assert_eq!(r.clusters, vec![vec![0, 1, 2], vec![3, 4]]);
        // No clustering.
        let r = cluster_events(ids, &[], &ct, DataTypes::Catalog, 5, 0);
        assert_eq!(r.clusters, vec![vec![0, 1, 2, 3, 4]]);
        assert!(r.isolated.is_empty());
        // Catalog data ignored for cross-correlation-only runs.
        let r = cluster_events(ids, &[], &ct, DataTypes::Cross, 0, 0);
        assert!(r.clusters.is_empty());
        // Both: the counts add up.
        let cc = vec![(1, 2), (2, 1)];
        let r = cluster_events(ids, &cc, &ct, DataTypes::Both, 1, 2);
        assert_eq!(r.clusters, vec![vec![0, 1, 2], vec![3, 4]]);
        let r = cluster_events(ids, &cc, &[], DataTypes::Cross, 2, 0);
        assert_eq!(r.clusters, vec![vec![1, 2]]);
        // Self pairs never link.
        let r = cluster_events(
            Col::from(&[1, 2]),
            &[],
            &[(0, 0), (0, 0)],
            DataTypes::Catalog,
            0,
            1,
        );
        assert_eq!(r.isolated, vec![0]);
    }

    /// Clusters of one size come by the smallest larger event id of their
    /// links, the largest first, as hypoDD lists them (black-box finding,
    /// PORTING.md, *Cluster numbers*).
    #[test]
    fn equal_sizes_are_ordered_by_their_first_link() {
        // Rows 0-2 and 3-5: chains of three events, 0-1-2 and 3-4-5.
        let ct = [(0, 1), (2, 1), (4, 3), (4, 5)];
        let first = |ids: [i64; 6], ct: &[(usize, usize)]| {
            let r = cluster_events(Col::from(&ids), &[], ct, DataTypes::Catalog, 0, 1);
            assert_eq!(r.clusters.len(), 2);
            assert!(r.clusters.contains(&vec![0, 1, 2]) && r.clusters.contains(&vec![3, 4, 5]));
            r.clusters[0][0]
        };
        // Larger ids first, whatever the order of rows and observations.
        assert_eq!(first([1, 2, 3, 11, 12, 13], &ct), 3);
        assert_eq!(first([11, 12, 13, 1, 2, 3], &ct), 0);
        let reversed: Vec<_> = ct.iter().rev().map(|&(a, b)| (b, a)).collect();
        assert_eq!(first([1, 2, 3, 11, 12, 13], &reversed), 3);
        // Neither the largest id nor the smallest decides: keys 2 (of 1-2)
        // and 12 (of 11-12), then 6 (of 5-6) and 12 (of 1-12).
        assert_eq!(first([1, 2, 99, 11, 12, 13], &ct), 3);
        assert_eq!(first([5, 6, 99, 1, 12, 13], &ct), 3);
        // The larger id of a link decides, not its smaller id or their
        // sum: keys 6 (of 5-6) and 7 (of 1-7), then 7 (of 6-7) and 5 (of
        // 1-5).
        assert_eq!(first([5, 6, 99, 1, 7, 13], &ct), 3);
        assert_eq!(first([6, 7, 99, 1, 5, 13], &ct), 0);
        // A pair with too few observations is no link: with two needed, the
        // pair of ids 1 and 2 does not lower the key 20 (of 1-20, 2-20).
        let ids = Col::from(&[10, 11, 12, 1, 2, 20]);
        let twice: Vec<_> = [(0, 1), (1, 2), (3, 5), (4, 5)].repeat(2);
        let weak = [twice, vec![(3, 4)]].concat();
        let r = cluster_events(ids, &[], &weak, DataTypes::Catalog, 0, 2);
        assert_eq!(r.clusters, vec![vec![3, 4, 5], vec![0, 1, 2]]);
        // Size comes first.
        let r = cluster_events(
            Col::from(&[1, 2, 3, 98, 99]),
            &[],
            &[(0, 1), (1, 2), (3, 4)],
            DataTypes::Catalog,
            0,
            1,
        );
        assert_eq!(r.clusters, vec![vec![0, 1, 2], vec![3, 4]]);
    }
}
