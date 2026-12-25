//! Pick bookkeeping of one time slice (`OctoAssociator.cpp`:
//! `PickContainer`, `PickGrouper`, `PickGroupCache`).

use std::collections::{HashMap, HashSet};

use crate::model::Phase;

/// A pick of a slice: its row in the input, time, station index and
/// phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pick {
    pub(crate) idx: u32,
    pub(crate) time: f64,
    pub(crate) station: u32,
    pub(crate) phase: Phase,
}

/// The counts of `PickContainer`: picks, stations with a P pick, with an
/// S pick, and with both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) picks: usize,
    pub(crate) p: usize,
    pub(crate) s: usize,
    pub(crate) both: usize,
}

/// Scratch space over the stations for counting picks per station.
pub(crate) struct Stations {
    /// Per station: bit 0 a P pick, bit 1 an S pick (cleared after use).
    marks: Vec<u8>,
    /// The stations marked, in order of first mark.
    touched: Vec<u32>,
}

impl Stations {
    pub(crate) fn new(n_stations: usize) -> Self {
        Self {
            marks: vec![0; n_stations],
            touched: Vec::new(),
        }
    }

    fn mark(&mut self, picks: &[u32], all: &[Pick]) {
        for &i in picks {
            let p = &all[i as usize];
            let m = &mut self.marks[p.station as usize];
            if *m == 0 {
                self.touched.push(p.station);
            }
            *m |= match p.phase {
                Phase::P => 1,
                Phase::S => 2,
            };
        }
    }

    fn reset(&mut self) {
        for &s in &self.touched {
            self.marks[s as usize] = 0;
        }
        self.touched.clear();
    }

    /// The counts of the picks `picks` (indices into `all`).
    pub(crate) fn count(&mut self, picks: &[u32], all: &[Pick]) -> Counts {
        let c = self.mark_count(picks, all);
        self.reset();
        c
    }

    /// The counts of `picks`, leaving their stations marked (see
    /// [`Stations::has`], [`Stations::n_marked`]) until [`Stations::clear`].
    pub(crate) fn mark_count(&mut self, picks: &[u32], all: &[Pick]) -> Counts {
        self.mark(picks, all);
        let mut c = Counts {
            picks: picks.len(),
            ..Counts::default()
        };
        for &s in &self.touched {
            let m = self.marks[s as usize];
            c.p += usize::from(m & 1 != 0);
            c.s += usize::from(m & 2 != 0);
            c.both += usize::from(m == 3);
        }
        c
    }

    /// Whether station `s` is marked.
    #[inline]
    pub(crate) fn has(&self, s: u32) -> bool {
        self.marks[s as usize] != 0
    }

    /// The stations marked, in order of first mark.
    pub(crate) fn marked(&self) -> &[u32] {
        &self.touched
    }

    /// The number of stations marked.
    pub(crate) fn n_marked(&self) -> usize {
        self.touched.len()
    }

    /// Unmark the stations.
    pub(crate) fn clear(&mut self) {
        self.reset();
    }

    /// The stations of `picks`, sorted and unique, into `out`
    /// (`VelocityModel::get_active_stations`).
    pub(crate) fn sorted(&mut self, picks: &[u32], all: &[Pick], out: &mut Vec<u32>) {
        self.mark(picks, all);
        out.clear();
        out.extend_from_slice(&self.touched);
        out.sort_unstable();
        self.reset();
    }
}

/// The picks of each station of a slice, in time order (`PickGrouper`).
pub(crate) struct Grouper {
    /// Per station, indices into the slice's picks.
    groups: Vec<Vec<u32>>,
}

impl Grouper {
    /// Groups of `all`, which is in time order (ties in input order, so
    /// the groups need no sort of their own).
    pub(crate) fn new(all: &[Pick], n_stations: usize) -> Self {
        let mut groups = vec![Vec::new(); n_stations];
        for (i, p) in all.iter().enumerate() {
            groups[p.station as usize].push(i as u32);
        }
        Self { groups }
    }

    /// The chronologically first pick of `phase` at `station` between
    /// `time - tolerance` and `time + tolerance` (`PickGrouper::pick_at_time`),
    /// for a station with picks. The upper bound is excluded; a pick at the
    /// lower bound is found only if it is the last pick at or before
    /// `time + tolerance`, as in the original.
    pub(crate) fn pick_at_time(
        &self,
        station: u32,
        phase: Phase,
        time: f64,
        tolerance: f64,
        all: &[Pick],
    ) -> Option<u32> {
        let group = &self.groups[station as usize];
        debug_assert!(!group.is_empty());
        let t = |k: usize| all[group[k] as usize].time;
        let mut p0 = bin_search(time + tolerance, group.len(), t);
        if t(p0) < time - tolerance {
            return None;
        }
        while p0 > 0 && t(p0 - 1) > time - tolerance {
            p0 -= 1;
        }
        for &i in &group[p0..] {
            let p = &all[i as usize];
            if p.time >= time + tolerance {
                break;
            }
            if p.phase == phase {
                return Some(i);
            }
        }
        None
    }
}

/// Index of the last of `n` times (ascending, read by `time_at`) at or
/// before `time`, or 0 (`bin_search`).
pub(crate) fn bin_search(time: f64, n: usize, time_at: impl Fn(usize) -> f64) -> usize {
    let (mut p0, mut p1) = (0usize, n);
    while p1 - p0 > 1 {
        let m = (p0 + p1) / 2;
        if time_at(m) > time {
            p1 = m;
        } else {
            p0 = m;
        }
    }
    p0
}

/// The pick groups whose event creation was tried (`PickGroupCache`).
pub(crate) enum GroupCache {
    /// The groups tried; a group is skipped when it was tried before.
    Exact(HashSet<Vec<u32>>),
    /// PyOcto 0.2.2's cache: one group per hash bucket, and a group is
    /// skipped when its bucket holds a *different* group (its
    /// `contains_group` has the comparison inverted).
    Legacy {
        buckets: HashMap<u32, Vec<u32>>,
        size: u32,
    },
}

/// The buckets of PyOcto's cache (its default, which its Python has no option for).
pub(crate) const LEGACY_CACHE_SIZE: u32 = 10_000;

/// Factors of the legacy hash.
const PRIMES: [u32; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

impl GroupCache {
    pub(crate) fn new(legacy: bool, size: u32) -> Self {
        if legacy {
            Self::Legacy {
                buckets: HashMap::new(),
                size,
            }
        } else {
            Self::Exact(HashSet::new())
        }
    }

    /// `PickGroupCache::hash_picks`, in 32-bit unsigned arithmetic.
    fn hash(idx: &[u32], size: u32) -> u32 {
        let mut h = 0u32;
        for (i, &v) in idx.iter().enumerate() {
            h = h.wrapping_add(v.wrapping_mul(PRIMES[i % PRIMES.len()]));
        }
        h % size
    }

    /// Whether the group of sorted pick rows `idx` is skipped; if not, it
    /// is recorded (`contains_group`, then `insert_group`).
    pub(crate) fn skip(&mut self, idx: Vec<u32>) -> bool {
        match self {
            Self::Exact(seen) => !seen.insert(idx),
            Self::Legacy { buckets, size } => {
                let h = Self::hash(&idx, *size);
                match buckets.get(&h) {
                    Some(g) if *g != idx => true,
                    _ => {
                        buckets.insert(h, idx);
                        false
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick(idx: u32, time: f64, station: u32, phase: Phase) -> Pick {
        Pick {
            idx,
            time,
            station,
            phase,
        }
    }

    #[test]
    fn counts_stations_by_phase() {
        let all = [
            pick(0, 0.0, 0, Phase::P),
            pick(1, 1.0, 0, Phase::S),
            pick(2, 2.0, 1, Phase::P),
            pick(3, 3.0, 1, Phase::P),
            pick(4, 4.0, 2, Phase::S),
        ];
        let mut st = Stations::new(3);
        let c = st.count(&[0, 1, 2, 3, 4], &all);
        assert_eq!(
            c,
            Counts {
                picks: 5,
                p: 2,
                s: 2,
                both: 1
            }
        );
        // the scratch space is clean again
        assert_eq!(
            st.count(&[2], &all),
            Counts {
                picks: 1,
                p: 1,
                s: 0,
                both: 0
            }
        );
        let mut out = Vec::new();
        st.sorted(&[4, 0, 3], &all, &mut out);
        assert_eq!(out, vec![0, 1, 2]);
    }

    #[test]
    fn finds_the_first_pick_in_the_window() {
        let all = [
            pick(0, 10.0, 0, Phase::P),
            pick(1, 11.0, 0, Phase::S),
            pick(2, 11.5, 0, Phase::P),
            pick(3, 20.0, 0, Phase::S),
            pick(4, 5.0, 1, Phase::P),
        ];
        let g = Grouper::new(&all, 2);
        assert_eq!(g.pick_at_time(0, Phase::P, 11.0, 1.5, &all), Some(0));
        assert_eq!(g.pick_at_time(0, Phase::P, 11.0, 0.9, &all), Some(2));
        assert_eq!(g.pick_at_time(0, Phase::S, 11.0, 0.5, &all), Some(1));
        // exactly at the upper edge is outside, at the lower one inside
        assert_eq!(g.pick_at_time(0, Phase::S, 19.0, 1.0, &all), None);
        assert_eq!(g.pick_at_time(0, Phase::S, 21.0, 1.0, &all), Some(3));
        assert_eq!(g.pick_at_time(0, Phase::S, 20.5, 1.0, &all), Some(3));
        // before the first and after the last pick
        assert_eq!(g.pick_at_time(0, Phase::P, 0.0, 1.0, &all), None);
        assert_eq!(g.pick_at_time(0, Phase::P, 30.0, 1.0, &all), None);
        assert_eq!(g.pick_at_time(1, Phase::S, 5.0, 1.0, &all), None);
        assert_eq!(g.pick_at_time(1, Phase::P, 5.0, 1.0, &all), Some(4));
    }

    #[test]
    fn binary_search_finds_the_last_time_at_or_before() {
        let times = [1.0, 2.0, 2.0, 3.0];
        let at = |k: usize| times[k];
        assert_eq!(bin_search(0.0, 4, at), 0);
        assert_eq!(bin_search(2.0, 4, at), 2);
        assert_eq!(bin_search(2.5, 4, at), 2);
        assert_eq!(bin_search(9.0, 4, at), 3);
        assert_eq!(bin_search(9.0, 0, at), 0);
    }

    #[test]
    fn exact_cache_skips_repeats() {
        let mut c = GroupCache::new(false, 10);
        assert!(!c.skip(vec![1, 2, 3]));
        assert!(c.skip(vec![1, 2, 3]));
        assert!(!c.skip(vec![1, 2]));
    }

    #[test]
    fn legacy_cache_skips_collisions_not_repeats() {
        assert_eq!(GroupCache::hash(&[1, 2, 3], 10_000), 2 + 6 + 15);
        assert_eq!(
            GroupCache::hash(&[u32::MAX, 1], 7),
            u32::MAX.wrapping_mul(2).wrapping_add(3) % 7
        );
        let mut c = GroupCache::new(true, 10);
        assert!(!c.skip(vec![1, 2, 3])); // bucket 23 % 10 = 3
        assert!(!c.skip(vec![1, 2, 3])); // the same group is not skipped
        assert!(!c.skip(vec![3, 0, 0])); // bucket 6
        assert!(c.skip(vec![13])); // bucket 26 % 10 = 6 holds another group
    }
}
