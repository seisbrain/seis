//! Grouping events into clusters of well-linked events.
//!
//! An event pair is a link when it has at least a threshold number of
//! observations (OBSCC for cross-correlation data, OBSCT for catalog data;
//! with both data types their sum is compared with the total count, as the
//! user guide documents). Clusters are the connected components of the
//! link graph, reported by decreasing size. A threshold of zero disables
//! clustering: every event with data forms one cluster.

use std::collections::HashMap;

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
    /// Event rows of each cluster (ascending), largest cluster first.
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

/// Cluster `n_events` events from the event pairs of the cross-correlation
/// observations (`cc`) and of the catalog observations (`ct`), one entry
/// per observation.
pub(crate) fn cluster_events(
    n_events: usize,
    cc: &[(usize, usize)],
    ct: &[(usize, usize)],
    data: DataTypes,
    obs_cc: usize,
    obs_ct: usize,
) -> Clustering {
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
    let mut linked = vec![false; n_events];
    let mut pairs: Vec<_> = counts.into_iter().collect();
    pairs.sort_unstable();
    for ((a, b), (ncc, nct)) in pairs {
        if data.combine(ncc, nct) >= threshold && a != b {
            linked[a] = true;
            linked[b] = true;
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut isolated = Vec::new();
    for &i in &members {
        if linked[i] {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(i);
        } else {
            isolated.push(i);
        }
    }
    let mut clusters: Vec<Vec<usize>> = groups.into_values().collect();
    clusters.sort_by(|a, b| b.len().cmp(&a.len()).then(a[0].cmp(&b[0])));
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
        let r = cluster_events(6, &[], &ct, DataTypes::Catalog, 0, 3);
        assert_eq!(r.clusters, vec![vec![0, 1], vec![3, 4]]);
        assert_eq!(r.isolated, vec![2]);
        // Threshold 1 joins 2.
        let r = cluster_events(6, &[], &ct, DataTypes::Catalog, 0, 1);
        assert_eq!(r.clusters, vec![vec![0, 1, 2], vec![3, 4]]);
        // No clustering.
        let r = cluster_events(6, &[], &ct, DataTypes::Catalog, 5, 0);
        assert_eq!(r.clusters, vec![vec![0, 1, 2, 3, 4]]);
        assert!(r.isolated.is_empty());
        // Catalog data ignored for cross-correlation-only runs.
        let r = cluster_events(6, &[], &ct, DataTypes::Cross, 0, 0);
        assert!(r.clusters.is_empty());
        // Both: the counts add up.
        let cc = vec![(1, 2), (2, 1)];
        let r = cluster_events(6, &cc, &ct, DataTypes::Both, 1, 2);
        assert_eq!(r.clusters, vec![vec![0, 1, 2], vec![3, 4]]);
        let r = cluster_events(6, &cc, &[], DataTypes::Cross, 2, 0);
        assert_eq!(r.clusters, vec![vec![1, 2]]);
        // Self pairs never link.
        let r = cluster_events(2, &[], &[(0, 0), (0, 0)], DataTypes::Catalog, 0, 1);
        assert_eq!(r.isolated, vec![0]);
    }
}
