//! The search for the best pairs linking two clusters, shared by the
//! Fortran driver (`grow_clusters`, ten pairs) and the GrowClust3D driver
//! (`cluster_tree`, `maxlink` pairs).

use crate::data::PairData;

/// The usable pairs touching each event, as `(key, pair)`, best (lowest
/// key) first. Keys are distinct. `u32`: pairs are at most
/// [`crate::data::MAX_DIFF_TIMES`].
pub(crate) struct PairLists {
    lists: Vec<Vec<(u32, u32)>>,
    /// Number of pairs in the lists.
    n_pairs: usize,
}

impl PairLists {
    /// The lists of `n_events` events from `(key, pair)` entries with
    /// distinct keys.
    pub fn new(
        n_events: usize,
        pairs: &PairData,
        entries: impl IntoIterator<Item = (usize, usize)>,
    ) -> Self {
        let mut lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_events];
        let mut n_pairs = 0;
        for (key, ip) in entries {
            n_pairs += 1;
            let entry = (key as u32, ip as u32);
            lists[pairs.ev1[ip]].push(entry);
            if pairs.ev2[ip] != pairs.ev1[ip] {
                lists[pairs.ev2[ip]].push(entry);
            }
        }
        for l in &mut lists {
            l.sort_unstable();
        }
        Self { lists, n_pairs }
    }

    /// The (at most) `max` best pairs with key at least `from` that link
    /// clusters `a` and `b` (`tree[e]` is the cluster of event `e`), written
    /// to `out` as `(key, pair)`, best first. `members` are the events of
    /// one of the two clusters: every linking pair has exactly one event in
    /// each. The result is that of sorting all linking pairs and keeping
    /// the first `max`. Returns the work done, as the number of list
    /// entries read plus the number of elements handled by the selections
    /// and the final sort, and the most candidates held at once (at most
    /// twice `max` capped at the number of pairs; any `max`, up to
    /// `usize::MAX`, is accepted). The work is linear in the entries read, and the early
    /// exit stops reading a list at the first entry worse than the
    /// `max`-th best found (bounds the tests check).
    #[allow(clippy::too_many_arguments)]
    pub fn best_links(
        &self,
        members: &[usize],
        tree: &[usize],
        pairs: &PairData,
        (a, b): (usize, usize),
        from: usize,
        max: usize,
        out: &mut Vec<(usize, usize)>,
    ) -> (usize, usize) {
        assert!(max >= 1, "at least one linking pair is kept");
        // No more than all pairs can be kept, so `2 * max` cannot overflow
        // (pairs are at most `MAX_DIFF_TIMES`).
        let max = max.min(self.n_pairs.max(1));
        out.clear();
        let (mut work, mut peak) = (0, 0);
        // A key no better than the max-th best found so far, once `max` are
        // found: each list is sorted, so the rest of a list past it can be
        // skipped.
        let mut bound: Option<usize> = None;
        for &e in members {
            let list = &self.lists[e];
            let first = list.partition_point(|&(k, _)| (k as usize) < from);
            for &(k, ip) in &list[first..] {
                let (k, ip) = (k as usize, ip as usize);
                work += 1;
                if bound.is_some_and(|bd| k > bd) {
                    break;
                }
                let (t1, t2) = (tree[pairs.ev1[ip]], tree[pairs.ev2[ip]]);
                if !((t1 == a && t2 == b) || (t1 == b && t2 == a)) {
                    continue;
                }
                out.push((k, ip));
                peak = peak.max(out.len());
                if bound.is_none() && out.len() == max {
                    bound = out.iter().map(|c| c.0).max();
                    work += max;
                } else if out.len() == 2 * max {
                    // Keep the best `max`: amortized constant work per pair.
                    out.select_nth_unstable(max - 1);
                    out.truncate(max);
                    bound = Some(out[max - 1].0);
                    work += 2 * max;
                }
            }
        }
        work += out.len();
        out.sort_unstable();
        out.truncate(max);
        (work, peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ObsData;
    use proptest::prelude::*;

    fn pair_data(ev1: Vec<usize>, ev2: Vec<usize>) -> PairData {
        let n = ev1.len();
        PairData {
            ev1,
            ev2,
            start: vec![0; n],
            end: vec![0; n],
            obs: ObsData::default(),
            slat: Vec::new(),
            slon: Vec::new(),
        }
    }

    /// All linking pairs with key >= `from`, sorted, the first `max`.
    fn brute(
        pairs: &PairData,
        keys: &[usize],
        tree: &[usize],
        (a, b): (usize, usize),
        from: usize,
        max: usize,
    ) -> Vec<(usize, usize)> {
        let mut all: Vec<(usize, usize)> = (0..keys.len())
            .filter(|&ip| keys[ip] >= from)
            .filter(|&ip| {
                let (t1, t2) = (tree[pairs.ev1[ip]], tree[pairs.ev2[ip]]);
                (t1 == a && t2 == b) || (t1 == b && t2 == a)
            })
            .map(|ip| (keys[ip], ip))
            .collect();
        all.sort_unstable();
        all.truncate(max);
        all
    }

    proptest! {
        /// Random events in up to four clusters, random pairs (including
        /// pairs inside a cluster and to other clusters), keys a random
        /// permutation, any `from`, and `max` 1, 2, 10, 12 or unlimited.
        #[test]
        fn best_links_is_sort_and_truncate(
            tree_raw in prop::collection::vec(0usize..4, 2..30),
            raw in prop::collection::vec((0usize..30, 0usize..30, any::<u32>()), 1..120),
            from_frac in 0.0..1.0f64,
            max in prop_oneof![
                Just(1usize),
                Just(2),
                Just(10),
                Just(12),
                Just(10_000),
                Just(usize::MAX / 2 + 2),
                Just(usize::MAX),
            ],
        ) {
            let n = tree_raw.len();
            let tree: Vec<usize> = tree_raw;
            let (ev1, ev2): (Vec<usize>, Vec<usize>) =
                raw.iter().map(|&(i, j, _)| (i % n, j % n)).unzip();
            let pairs = pair_data(ev1, ev2);
            // Distinct keys: the order of the random tags.
            let mut order: Vec<usize> = (0..raw.len()).collect();
            order.sort_by_key(|&ip| (raw[ip].2, ip));
            let mut keys = vec![0; raw.len()];
            for (k, &ip) in order.iter().enumerate() {
                keys[ip] = k;
            }
            let lists = PairLists::new(n, &pairs, (0..raw.len()).map(|ip| (keys[ip], ip)));
            let from = (from_frac * raw.len() as f64) as usize;
            let mut out = Vec::new();
            for (a, b) in [(0, 1), (1, 0), (2, 3), (0, 3)] {
                let members: Vec<usize> = (0..n).filter(|&e| tree[e] == a).collect();
                lists.best_links(&members, &tree, &pairs, (a, b), from, max, &mut out);
                prop_assert_eq!(&out, &brute(&pairs, &keys, &tree, (a, b), from, max));
            }
        }
    }

    /// Two 120-event clusters linked by all 14400 pairs, with the keys in
    /// blocks by member of the smaller cluster: in reverse member order
    /// (each member's pairs rank above all pairs of the members before it,
    /// the case in which inserting into a sorted list shifts every
    /// candidate found so far), in member order (the early exit reads one
    /// entry of each member after the first), and with the worst block
    /// first (the exit must use the best found so far, not the first
    /// `max`). The work stays linear in the entries read for every `max`,
    /// and at most `2 * max` candidates are held.
    #[test]
    fn best_links_is_linear_in_the_linking_pairs() {
        let m = 120;
        let tree: Vec<usize> = (0..2 * m).map(|e| e / m).collect();
        let (mut ev1, mut ev2) = (Vec::new(), Vec::new());
        for i in 0..m {
            for j in 0..m {
                ev1.push(i);
                ev2.push(m + j);
            }
        }
        let n = m * m;
        let pairs = pair_data(ev1, ev2);
        let members: Vec<usize> = (0..m).collect();
        let mut out = Vec::new();
        for order in ["reverse", "forward", "worst first"] {
            let block = |i: usize| match order {
                "reverse" => m - 1 - i,
                "forward" => i,
                _ => (i + m - 1) % m,
            };
            let keys: Vec<usize> = (0..n).map(|ip| block(ip / m) * m + ip % m).collect();
            let lists = PairLists::new(2 * m, &pairs, (0..n).map(|ip| (keys[ip], ip)));
            for max in [1, 10, 12, 1000, n, usize::MAX / 2 + 2, usize::MAX] {
                let (work, peak) =
                    lists.best_links(&members, &tree, &pairs, (0, 1), 0, max, &mut out);
                assert_eq!(
                    out,
                    brute(&pairs, &keys, &tree, (0, 1), 0, max),
                    "max {max}"
                );
                assert!(peak <= 2 * max.min(n), "{order}, max {max}: peak {peak}");
                // Entries read: all of them in reverse order; otherwise the
                // first block or two whole, then one entry per member.
                let reads = if order == "reverse" || max >= m {
                    n
                } else {
                    3 * m + max
                };
                // Each entry read, two selected per entry kept past `max`,
                // `max` for the first bound and `2 * max` sorted at the end.
                let cap = 3 * reads + 3 * max.min(n);
                assert!(work <= cap, "{order}, max {max}: work {work} > {cap}");
            }
        }
    }
}
