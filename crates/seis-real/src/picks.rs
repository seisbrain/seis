//! The picks of each station: sorted by time and thinned of near
//! duplicates (REAL's `SortTriggers0`), with the searches of REAL's
//! windows over them.

use crate::model::Phase;

/// REAL's latest usable pick time (s after the day of `-D`): later picks
/// are dropped, and windows end there (`MAXTIME`, one month).
pub const MAXTIME: f64 = 2_700_000.0;

/// One pick of a station: its time (s), REAL's weight and its input row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    /// Time (s).
    pub time: f64,
    /// Weight (REAL's pick weight, e.g. a picker's probability).
    pub weight: f64,
    /// Row of the pick in the input.
    pub row: usize,
}

/// The P and S picks of one station, sorted by time, with their times
/// alone for the window searches.
#[derive(Clone, Debug, Default)]
pub struct StationPicks {
    /// P picks.
    pub p: Vec<Pick>,
    /// S picks.
    pub s: Vec<Pick>,
    /// Times of `p`.
    pub p_time: Vec<f64>,
    /// Times of `s`.
    pub s_time: Vec<f64>,
}

impl StationPicks {
    /// The picks of `phase`.
    pub fn of(&self, phase: Phase) -> (&[Pick], &[f64]) {
        match phase {
            Phase::P => (&self.p, &self.p_time),
            Phase::S => (&self.s, &self.s_time),
        }
    }
}

/// REAL's exchange sort (for each position, swap with every later pick
/// that is earlier): the order it leaves picks of equal times in.
pub fn exchange_sort(picks: &mut [Pick]) {
    let n = picks.len();
    for i in 0..n {
        for k in i + 1..n {
            if picks[i].time > picks[k].time {
                picks.swap(i, k);
            }
        }
    }
}

/// `picks` (one station, one phase, in input order) sorted by time (equal
/// times in input order) and thinned: a pick is left out when another closer
/// than `window` s has a larger weight, or the same and is earlier.
///
/// `legacy` compares each pick only with the one before it in time, kept or
/// not, as REAL does: the later is kept only if its weight is larger, and
/// then replaces the earlier. Equal times are in the order that REAL's
/// exchange sort leaves them in.
pub fn thin(mut picks: Vec<Pick>, window: f64, legacy: bool) -> Vec<Pick> {
    picks.sort_by(|a, b| a.time.total_cmp(&b.time));
    if legacy && picks.windows(2).any(|w| w[0].time == w[1].time) {
        // the exchange sort from the input order (rows are in input order)
        picks.sort_by_key(|p| p.row);
        exchange_sort(&mut picks);
    }
    let mut keep = vec![true; picks.len()];
    for j in 1..picks.len() {
        let near = |i: &usize| picks[j].time - picks[*i].time < window;
        for i in (0..j).rev().take_while(near) {
            if picks[j].weight > picks[i].weight {
                keep[i] = false;
            } else {
                keep[j] = false;
            }
            if legacy {
                break;
            }
        }
    }
    picks
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| k.then_some(p))
        .collect()
}

/// The first index of `times` (sorted) whose time is above `lo`.
#[inline]
pub fn first_above(times: &[f64], lo: f64) -> usize {
    times.partition_point(|&t| t <= lo)
}

/// The index of the first time of `times` (sorted) in the open window
/// (`lo`, `hi`) that also passes `ok`, scanning from the first time above
/// `lo` up to `end`; `ok` must hold for a contiguous run of times (REAL's
/// conditions: a residual bound, a lower bound).
#[inline]
pub fn first_in(
    times: &[f64],
    lo: f64,
    hi: f64,
    start: usize,
    end: usize,
    ok: impl Fn(f64) -> bool,
) -> Option<usize> {
    let end = end.min(times.len());
    let mut j = first_above(times, lo).max(start);
    while j < end {
        let t = times[j];
        if t >= hi {
            return None;
        }
        // `t > lo` also when `start` is below the window
        if t > lo && ok(t) {
            return Some(j);
        }
        j += 1;
    }
    None
}

/// REAL's scan bounds of one station for one initiating pick
/// (`DetermineNps0range`): from one pick below `tmin` up to the first pick
/// above `tmax`, both found as "a pick above the bound right after one
/// below it". A pick exactly at `tmin` leaves the scan from the start; one
/// exactly at `tmax` (or no pick below it) leaves no scan at all.
pub fn legacy_range(times: &[f64], tmin: f64, tmax: f64) -> (usize, usize) {
    let crossing = |bound: f64| -> Option<usize> {
        let a = times.partition_point(|&t| t < bound);
        (a >= 1 && times.get(a).is_none_or(|&t| t > bound)).then_some(a)
    };
    let start = crossing(tmin).map_or(0, |a| a - 1);
    let end = crossing(tmax).unwrap_or(0);
    (start, end)
}

/// The index REAL's crossing search finds in the remaining picks of a
/// station for `tmax` (`DetermineNprange`), if any.
pub fn legacy_crossing(times: &[f64], tmax: f64) -> Option<usize> {
    let a = times.partition_point(|&t| t < tmax);
    (a >= 1 && times.get(a).is_none_or(|&t| t > tmax)).then_some(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn p(time: f64, weight: f64, row: usize) -> Pick {
        Pick { time, weight, row }
    }

    /// REAL's `SortTriggers0` for one phase of one station, literally:
    /// exchange sort, thinning against the previous raw pick with 1e8 for
    /// removed picks, exchange sort again.
    fn literal(picks: &[Pick], window: f64) -> Vec<Pick> {
        let mut t = picks.to_vec();
        exchange_sort(&mut t);
        let n = t.len();
        let mut out: Vec<Pick> = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        out.push(t[0]);
        for j in 1..n {
            if t[j].time - t[j - 1].time < window {
                if t[j].weight > t[j - 1].weight {
                    out.push(t[j]);
                    out[j - 1].time = 1e8;
                } else {
                    out.push(Pick { time: 1e8, ..t[j] });
                }
            } else {
                out.push(t[j]);
            }
        }
        exchange_sort(&mut out);
        out.retain(|p| p.time < 1e8);
        out
    }

    proptest! {
        #[test]
        fn thinning_matches_real(
            raw in prop::collection::vec((0u32..40, 0u32..4), 0..40),
            window in 0.5f64..3.0,
        ) {
            let picks: Vec<Pick> = raw
                .iter()
                .enumerate()
                .map(|(i, &(t, w))| p(t as f64 * 0.5, w as f64, i))
                .collect();
            let want = literal(&picks, window);
            let got = thin(picks.clone(), window, true);
            prop_assert_eq!(&got, &want);
            // with equal weights the default mode keeps the same times
            let times = |v: Vec<Pick>| v.iter().map(|q| q.time).collect::<Vec<_>>();
            let equal: Vec<Pick> = picks.iter().map(|q| Pick { weight: 1.0, ..*q }).collect();
            prop_assert_eq!(times(thin(equal.clone(), window, false)), times(literal(&equal, window)));
        }

        #[test]
        fn the_heaviest_pick_is_kept_in_any_order(
            raw in prop::collection::vec((0u32..20, 0u32..4), 1..20),
            window in 0.5f64..3.0,
        ) {
            let picks: Vec<Pick> = raw
                .iter()
                .enumerate()
                .map(|(i, &(t, w))| p(t as f64 * 0.5, w as f64, i))
                .collect();
            let kept = |v: Vec<Pick>| {
                thin(v, window, false).iter().map(|q| (q.time, q.weight)).collect::<Vec<_>>()
            };
            let got = kept(picks.clone());
            prop_assert_eq!(&got, &kept(picks.iter().rev().copied().collect()));
            for q in &picks {
                let near = |r: &&Pick| (r.time - q.time).abs() < window;
                let heaviest = picks.iter().filter(near).all(|r| r.weight < q.weight || r == q);
                prop_assert!(!heaviest || got.contains(&(q.time, q.weight)));
            }
        }

        #[test]
        fn legacy_range_matches_real(
            raw in prop::collection::vec(0u32..30, 0..30),
            tmin in 0u32..30,
            width in 0u32..20,
        ) {
            let mut times: Vec<f64> = raw.iter().map(|&t| t as f64).collect();
            times.sort_by(f64::total_cmp);
            times.dedup();
            let (lo, hi) = (tmin as f64, (tmin + width) as f64);
            // REAL's arrays: the picks, then 1e8
            let mut row = times.clone();
            row.push(1e8);
            let scan = |bound: f64, back: usize| {
                (1..row.len())
                    .find(|&j| row[j] > bound && row[j - 1] < bound)
                    .map_or(0, |j| j - back)
            };
            prop_assert_eq!(legacy_range(&times, lo, hi), (scan(lo, 1), scan(hi, 0)));
            let want = (1..row.len()).find(|&j| row[j] > hi && row[j - 1] < hi);
            prop_assert_eq!(legacy_crossing(&times, hi), want);
        }
    }

    #[test]
    fn windows() {
        let t = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(first_above(&t, 2.0), 2);
        assert_eq!(first_in(&t, 1.5, 3.5, 0, 4, |_| true), Some(1));
        assert_eq!(first_in(&t, 1.5, 3.5, 0, 4, |x| x > 2.5), Some(2));
        assert_eq!(first_in(&t, 1.5, 3.5, 0, 4, |x| x > 3.5), None);
        assert_eq!(first_in(&t, 1.5, 3.5, 0, 1, |_| true), None);
        assert_eq!(first_in(&t, 1.0, 1.5, 0, 4, |_| true), None);
        assert_eq!(first_in(&t, 3.5, 9.0, 0, 9, |_| true), Some(3));
        let s = StationPicks {
            p: vec![p(1.0, 1.0, 0)],
            s: vec![],
            p_time: vec![1.0],
            s_time: vec![],
        };
        assert_eq!(s.of(Phase::P).1, &[1.0]);
        assert!(s.of(Phase::S).0.is_empty());
    }

    #[test]
    fn thinning_examples() {
        // equal weights keep the first, and each pick leaves out the next
        let picks = vec![p(0.0, 1.0, 0), p(0.5, 1.0, 1), p(1.2, 1.0, 2)];
        let got: Vec<f64> = thin(picks, 1.0, false).iter().map(|q| q.time).collect();
        assert_eq!(got, vec![0.0]);
        // a heavier later pick replaces the earlier
        let picks = vec![p(0.0, 1.0, 0), p(0.5, 2.0, 1)];
        let got: Vec<f64> = thin(picks, 1.0, false).iter().map(|q| q.time).collect();
        assert_eq!(got, vec![0.5]);
        // REAL keeps a and c although they are within the window of each other
        let picks = vec![p(0.0, 2.0, 0), p(0.5, 1.0, 1), p(0.9, 3.0, 2)];
        let got = |legacy| -> Vec<f64> {
            thin(picks.clone(), 1.0, legacy)
                .iter()
                .map(|q| q.time)
                .collect()
        };
        assert_eq!(got(true), vec![0.0, 0.9]);
        assert_eq!(got(false), vec![0.9]);
    }

    #[test]
    fn equal_times_keep_the_input_order_by_default() {
        // three picks at one time, then an earlier one: the default mode
        // sorts the ties in input order and keeps the heaviest; REAL's
        // exchange sort reorders them, and its chain of raw neighbours
        // keeps two
        let picks = vec![
            p(10.0, 0.9, 0),
            p(10.0, 0.8, 1),
            p(10.0, 0.2, 2),
            p(9.0, 0.5, 3),
        ];
        let rows = |legacy| -> Vec<usize> {
            thin(picks.clone(), 2.0, legacy)
                .iter()
                .map(|q| q.row)
                .collect()
        };
        assert_eq!(rows(false), vec![0]);
        assert_eq!(rows(true), vec![1, 0]);
    }
}
