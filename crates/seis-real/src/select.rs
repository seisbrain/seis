//! The selections after the search: one event per time window
//! (`ReselectFinal`, REAL.c lines 1389-1514), each event's picks
//! (`main`, 706-851), outliers, distant events and picks claimed twice
//! (`ReselectClear`, 1170-1386) and the final thresholds (860).

use std::cmp::Ordering;
use std::collections::HashMap;

use rayon::prelude::*;

use crate::geo::Point;
use crate::model::Phase;
use crate::picks;
use crate::search::Candidate;
use crate::{Ctx, Station, gap, median, spread};

/// A station's network and station codes, as REAL's fixed-size buffers.
type Codes = (Box<[u8]>, Box<[u8]>);

/// One pick of an event, as REAL keeps it (a `PICK` slot).
#[derive(Clone, Debug)]
pub(crate) struct Slot {
    pub row: usize,
    pub station: usize,
    pub phase: Phase,
    /// Pick time (s).
    pub abs: f64,
    /// Pick time after the grid origin (s).
    pub pk: f64,
    /// Residual at the grid node (s).
    pub res: f64,
    /// Azimuth from the station to the grid node (degrees).
    pub backazimuth: f64,
    /// Pick weight.
    pub weight: f64,
    /// Elevation of the slot's station (km); REAL's azimuth sort leaves it
    /// in place (legacy).
    pub elev: f64,
    /// REAL's network and station code buffers (legacy).
    pub net: Box<[u8]>,
    pub sta: Box<[u8]>,
}

/// An event after the search: its grid origin and its picks (a
/// `CLEARUP`). `count` is REAL's `pscount`; slots past it are stale.
#[derive(Clone, Debug)]
pub(crate) struct Clear {
    pub c: Candidate,
    pub slots: Vec<Slot>,
    pub count: isize,
    pub n_p: usize,
    pub n_s: usize,
    pub n_both: usize,
    pub weight: f64,
    pub std: f64,
    pub gap: f64,
}

impl Clear {
    /// The kept picks.
    pub fn picks(&self) -> &[Slot] {
        &self.slots[..self.count.max(0) as usize]
    }

    /// Removes the pick in slot `j` as REAL does: later slots move down
    /// and the last keeps its stale copy.
    fn remove(&mut self, j: usize) {
        self.count -= 1;
        let mut k = j;
        while (k as isize) < self.count {
            self.slots[k] = self.slots[k + 1].clone();
            k += 1;
        }
    }
}

/// One event per window of `min_interevent_time` (`ReselectFinal`): the
/// candidates sorted by origin time, the weaker of two close candidates
/// dropped, then REAL's thresholds.
pub(crate) fn reselect_final(ctx: &Ctx, candidates: Vec<Candidate>) -> Vec<Candidate> {
    let m = candidates.len();
    // the candidates and REAL's count of stations with P and S
    let mut recs: Vec<(Candidate, usize)> = candidates.into_iter().map(|c| (c, c.n_both)).collect();
    if ctx.legacy {
        // REAL's exchange sort, which leaves each position's count of
        // stations with P and S in place and copies it forward
        for i in 0..m {
            for k in i + 1..m {
                if recs[i].0.time > recs[k].0.time {
                    let both = recs[i].1;
                    let c = recs[i].0;
                    recs[i].0 = recs[k].0;
                    recs[k].0 = c;
                    recs[k].1 = both;
                }
            }
        }
    } else {
        recs.sort_by(|a, b| a.0.time.total_cmp(&b.0.time));
    }
    let tint = ctx.r.min_interevent_time;
    let times: Vec<f64> = recs.iter().map(|r| r.0.time).collect();
    let mut removed = vec![false; m];
    for i in 1..m {
        if removed[i] {
            continue;
        }
        let t = times[i];
        // a superset of the window, then REAL's test
        let lo = times.partition_point(|&x| x < t - 2.0 * tint);
        let hi = times.partition_point(|&x| x <= t + 2.0 * tint);
        for k in lo..hi {
            if k == i || removed[k] || (t - times[k]).abs() >= tint {
                continue;
            }
            let (a, b) = (&recs[i].0, &recs[k].0);
            if a.weight > b.weight || ((a.weight - b.weight).abs() < 1.0 && a.std < b.std) {
                removed[k] = true;
            } else {
                removed[i] = true;
                break;
            }
        }
    }
    let c = ctx.config;
    recs.into_iter()
        .zip(removed)
        .filter(|((r, both), removed)| {
            let n = r.n as f64;
            !(*removed
                || r.n_p < c.n_p_picks
                || r.n_s < c.n_s_picks
                || r.n < c.n_picks
                || *both < c.n_p_and_s_picks
                || (r.weight < c.rweig * n && n <= c.rnps * c.n_picks as f64))
        })
        .map(|((r, _), _)| r)
        .collect()
}

/// REAL's code buffer: `code`, NUL-padded to at least `size` bytes.
fn buffer(code: &str, size: usize) -> Box<[u8]> {
    let mut b = vec![0u8; size.max(code.len() + 1)];
    b[..code.len()].copy_from_slice(code.as_bytes());
    b.into_boxed_slice()
}

/// `strcpy(dst, src)`: the string of `src` and its NUL over `dst`.
fn strcpy(dst: &mut [u8], src: &[u8]) {
    let n = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    dst[..n].copy_from_slice(&src[..n]);
    if n < dst.len() {
        dst[n] = 0;
    }
}

impl Ctx<'_> {
    /// The picks of candidate `c` (REAL.c lines 706-851): at each station
    /// within the cutoff, the first P and the first S in their windows
    /// with residuals below `rsel` spreads and after the origin.
    fn take_picks(&self, c: &Candidate, codes: &[Codes]) -> Clear {
        let node = Point::new(c.lat, c.lon);
        let gcarc0 = self.r.association_cutoff_distance;
        let nrt = self.config.nrt;
        let (ptw, stw) = (self.r.p_window, self.r.s_window);
        let bound = self.config.rsel * c.std;
        let mut slots = Vec::new();
        let (mut n_p, mut n_s, mut both) = (0, 0, 0);
        let mut weight = 0.0;
        for k in 0..self.points.len() {
            let d = self.distance(k, &node);
            // REAL skips stations beyond the cutoff and takes no pick at it
            if d.is_nan() || d >= gcarc0 {
                continue;
            }
            let sp = &self.picks[k];
            if sp.p.is_empty() && sp.s.is_empty() {
                continue;
            }
            let weig = self.weight(d);
            let tp_pre = c.time + self.time(Phase::P, k, d, c.dep);
            let ts_pre = c.time + self.time(Phase::S, k, d, c.dep);
            let tp_b = self.lower(tp_pre - nrt * ptw / 2.0);
            let tp_e = self.upper(tp_pre + nrt * ptw / 2.0);
            let ts_b = self.lower(ts_pre - nrt * stw / 2.0);
            let ts_e = self.upper(ts_pre + nrt * stw / 2.0);
            let backazimuth = self.points[k].azimuth(&node);
            let slot = |pick: &picks::Pick, phase: Phase, pre: f64| Slot {
                row: pick.row,
                station: k,
                phase,
                abs: pick.time,
                pk: pick.time - c.time,
                res: pick.time - pre,
                backazimuth,
                weight: pick.weight,
                elev: self.elev[k],
                net: codes[k].0.clone(),
                sta: codes[k].1.clone(),
            };
            // (no P pick: REAL's -100 s, none in the default mode)
            let mut ptemp = if self.legacy {
                -100.0
            } else {
                f64::NEG_INFINITY
            };
            let mut puse = false;
            let ok_p = |p: f64| (p - tp_pre).abs() < bound && p > c.time;
            if tp_pre.is_finite()
                && let Some(j) = picks::first_in(&sp.p_time, tp_b, tp_e, 0, usize::MAX, ok_p)
            {
                slots.push(slot(&sp.p[j], Phase::P, tp_pre));
                n_p += 1;
                weight += weig;
                puse = true;
                ptemp = sp.p_time[j];
            }
            let dtps = self.config.dtps;
            let ok_s = |s: f64| (s - ptemp) > dtps && (s - ts_pre).abs() < bound && s > c.time;
            if (ts_pre - tp_pre) > dtps
                && let Some(j) = picks::first_in(&sp.s_time, ts_b, ts_e, 0, usize::MAX, ok_s)
            {
                slots.push(slot(&sp.s[j], Phase::S, ts_pre));
                n_s += 1;
                weight += weig;
                if puse {
                    both += 1;
                }
            }
        }
        let count = slots.len() as isize;
        Clear {
            c: *c,
            slots,
            count,
            n_p,
            n_s,
            n_both: both,
            weight,
            std: c.std,
            gap: -100.0,
        }
    }

    /// The two outlier passes of `ReselectClear` (lines 1185-1238): an
    /// event whose nearest station is too far is dropped; picks far beyond
    /// the median time (P times scaled to S) are removed. Whether the
    /// station was too far.
    fn outliers(&self, e: &mut Clear) -> bool {
        let scaled = |s: &Slot| {
            if s.phase == Phase::P {
                s.pk * 1.731
            } else {
                s.pk
            }
        };
        let rsel = self.config.rsel;
        for pass in 0..2 {
            let n = e.count.max(0) as usize;
            let mut ts: Vec<f64> = e.slots[..n].iter().map(scaled).collect();
            let (mut ts_min, mut ts_max, mut imax) = (1.0e8, -1.0e8, 0);
            for (j, &t) in ts.iter().enumerate() {
                if t < ts_min {
                    ts_min = t;
                }
                if t > ts_max {
                    ts_max = t;
                    imax = j;
                }
            }
            // (no picks: REAL's median and spread of nothing leave none)
            let far = pass == 0 && ts_min * self.r.vs0 > self.r.max_nearest_distance;
            if n == 0 || far {
                e.count = 0;
                return n > 0;
            }
            let med = median(&ts);
            ts[imax] = med;
            let std = spread(&ts, med);
            let limit = med + 0.75 * rsel * std;
            if self.legacy {
                // REAL's loop skips the pick after each removed one
                let mut j = 0;
                while (j as isize) < e.count {
                    if scaled(&e.slots[j]) > limit {
                        e.remove(j);
                    }
                    j += 1;
                }
            } else {
                e.slots.truncate(n);
                // (a NaN limit, of one pick, keeps it)
                e.slots
                    .retain(|s| scaled(s).partial_cmp(&limit) != Some(Ordering::Greater));
                e.count = e.slots.len() as isize;
            }
            if e.count < 2 {
                e.count = 0;
                return false;
            }
        }
        false
    }

    /// Sorts the picks by azimuth: REAL's exchange sort copies the codes
    /// with `strcpy` and leaves the elevations in place (legacy).
    fn sort_azimuths(&self, e: &mut Clear) {
        let n = e.count.max(0) as usize;
        if !self.legacy {
            e.slots.truncate(n);
            e.slots
                .sort_by(|a, b| a.backazimuth.total_cmp(&b.backazimuth));
            return;
        }
        for j in 0..n {
            for k in j..n {
                if e.slots[j].backazimuth > e.slots[k].backazimuth {
                    let a = e.slots[j].clone();
                    let b = e.slots[k].clone();
                    for (dst, src) in [(j, &b), (k, &a)] {
                        let s = &mut e.slots[dst];
                        strcpy(&mut s.net, &src.net);
                        strcpy(&mut s.sta, &src.sta);
                        s.row = src.row;
                        s.station = src.station;
                        s.phase = src.phase;
                        s.abs = src.abs;
                        s.pk = src.pk;
                        s.res = src.res;
                        s.backazimuth = src.backazimuth;
                        s.weight = src.weight;
                    }
                }
            }
        }
    }

    /// Recounts an event's picks (lines 1320-1385): counts, weight, spread
    /// of the residuals about their median, stations with both phases and
    /// the azimuthal gap.
    fn recount(&self, e: &mut Clear) {
        if e.count < 2 {
            e.count = 0;
            return;
        }
        let node = Point::new(e.c.lat, e.c.lon);
        let picks = e.picks();
        let (mut n_p, mut n_s, mut both) = (0, 0, 0);
        let mut weight = 0.0;
        for (j, s) in picks.iter().enumerate() {
            let w = self.weight(self.distance(s.station, &node));
            match s.phase {
                Phase::P => n_p += 1,
                Phase::S => n_s += 1,
            }
            weight += w;
            let paired = picks[j + 1..].iter().any(|o| {
                if self.legacy {
                    o.net == s.net && o.sta == s.sta && o.phase != s.phase
                } else {
                    o.station == s.station && o.phase != s.phase
                }
            });
            if paired {
                both += 1;
            }
        }
        let res: Vec<f64> = picks.iter().map(|s| s.res).collect();
        let backazimuth: Vec<f64> = picks.iter().map(|s| s.backazimuth).collect();
        e.std = spread(&res, median(&res));
        e.n_p = n_p;
        e.n_s = n_s;
        e.n_both = both;
        e.weight = weight;
        e.gap = gap(&backazimuth);
    }

    /// Whether an event passes REAL's final thresholds (line 860) but `std0`.
    fn passes_but_spread(&self, e: &Clear) -> bool {
        e.count > 0
            && self.counts_pass(e.n_p, e.n_s, e.count as usize, e.n_both, e.weight)
            && e.gap <= self.config.max_gap
    }
}

/// Whether two slots hold the same pick for REAL (`memcmp` of the code
/// buffers, the phase and the time within 1e-5 s).
fn same_pick(a: &Slot, b: &Slot) -> bool {
    a.net == b.net && a.sta == b.sta && a.phase == b.phase && (a.abs - b.abs).abs() < 1.0e-5
}

/// REAL's resolution of picks claimed by two events (lines 1288-1318),
/// literally: removing a pick from the earlier event goes on comparing the
/// pick moved into its slot (or the stale copy), and the pick after a
/// removed one is skipped.
fn resolve_legacy(events: &mut [Clear], group: &[usize]) {
    // the events that held each pick at the start, by code group and phase
    let mut index: HashMap<(usize, Phase), Vec<(f64, usize)>> = HashMap::new();
    for (l, e) in events.iter().enumerate() {
        for s in e.picks() {
            index
                .entry((group[s.station], s.phase))
                .or_default()
                .push((s.abs, l));
        }
    }
    for v in index.values_mut() {
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    // later events that may hold the pick in `s` (a superset)
    let holders = |s: &Slot, after: usize| -> Vec<usize> {
        // every slot holds a pick some event held at the start
        let v = &index[&(group[s.station], s.phase)];
        let lo = v.partition_point(|x| x.0 < s.abs - 2.0e-5);
        let mut out: Vec<usize> = v[lo..]
            .iter()
            .take_while(|x| x.0 <= s.abs + 2.0e-5)
            .map(|x| x.1)
            .filter(|&l| l > after)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };
    for i in 0..events.len() {
        let mut j = 0;
        while (j as isize) < events[i].count {
            let mut cands = holders(&events[i].slots[j], i);
            let mut ci = 0;
            while ci < cands.len() {
                let l = cands[ci];
                let mut m = 0;
                while (m as isize) < events[l].count {
                    let (head, tail) = events.split_at_mut(l);
                    let (ei, el) = (&mut head[i], &mut tail[0]);
                    if same_pick(&ei.slots[j], &el.slots[m]) {
                        if ei.weight < el.weight && el.slots[m].res < 2.0 * el.std {
                            ei.remove(j);
                            // the slot now holds another pick: its holders
                            // after this event
                            let next = holders(&ei.slots[j], l);
                            cands.truncate(ci + 1);
                            cands.extend(next);
                        } else {
                            el.remove(m);
                        }
                    }
                    m += 1;
                }
                ci += 1;
            }
            j += 1;
        }
        if events[i].count < 2 {
            events[i].count = 0;
        }
    }
}

/// The resolution of picks claimed by two events, in REAL's order but
/// without its in-loop removal accidents: each pick of an event, against
/// each later event holding it, goes to the later event if the earlier has
/// the smaller distance-weighted count and the pick fits the later event
/// (residual below twice its spread), otherwise stays.
fn resolve(events: &mut [Clear]) {
    // the events holding each pick, kept up to date
    let mut holders: HashMap<usize, Vec<usize>> = HashMap::new();
    for (l, e) in events.iter().enumerate() {
        for s in &e.slots {
            holders.entry(s.row).or_default().push(l);
        }
    }
    for i in 0..events.len() {
        let rows: Vec<usize> = events[i].slots.iter().map(|s| s.row).collect();
        for row in rows {
            let later: Vec<usize> = holders[&row].iter().copied().filter(|&l| l > i).collect();
            for l in later {
                let (head, tail) = events.split_at_mut(l);
                let (ei, el) = (&mut head[i], &mut tail[0]);
                let m = el
                    .slots
                    .iter()
                    .position(|s| s.row == row)
                    .expect("a holder of the pick");
                let lost = if ei.weight < el.weight && el.slots[m].res < 2.0 * el.std {
                    ei.slots.retain(|s| s.row != row);
                    ei.count = ei.slots.len() as isize;
                    i
                } else {
                    el.slots.remove(m);
                    el.count = el.slots.len() as isize;
                    l
                };
                holders.entry(row).or_default().retain(|&k| k != lost);
                if lost == i {
                    break;
                }
            }
        }
        if events[i].count < 2 {
            events[i].count = 0;
            events[i].slots.clear();
        }
    }
}

/// The number of events among the origin times `times` of candidates left
/// out: a run of them closer than `apart` to each other counts as one, and one
/// as close to a `selected` event (in time order) not at all.
pub(crate) fn count_apart(mut times: Vec<f64>, selected: &[Candidate], apart: f64) -> usize {
    times.sort_by(f64::total_cmp);
    let mut last = f64::NEG_INFINITY;
    times.retain(|&t| {
        let next = selected.partition_point(|e| e.time <= t - apart);
        let new = t - last >= apart && selected.get(next).is_none_or(|e| e.time >= t + apart);
        last = t;
        new
    });
    times.len()
}

/// The events of the selected candidates: their picks, after REAL's
/// outlier, distance and duplicate selections, that pass its thresholds;
/// longitudes in [−180, 180]. And the numbers of those dropped because their
/// nearest station is too far, and because of `std0` alone.
pub(crate) fn collect(
    ctx: &Ctx,
    selected: &[Candidate],
    stations: &[Station],
) -> (Vec<Clear>, usize, usize) {
    let codes: Vec<Codes> = if ctx.legacy {
        let wn = stations
            .iter()
            .map(|s| s.network.len() + 1)
            .max()
            .unwrap_or(0);
        let ws = stations.iter().map(|s| s.code.len() + 1).max().unwrap_or(0);
        stations
            .iter()
            .map(|s| (buffer(&s.network, wn.max(5)), buffer(&s.code, ws.max(8))))
            .collect()
    } else {
        vec![(Box::default(), Box::default()); stations.len()]
    };
    let (mut events, far): (Vec<Clear>, Vec<bool>) = selected
        .par_iter()
        .map(|c| {
            let mut e = ctx.take_picks(c, &codes);
            let far = ctx.outliers(&mut e);
            ctx.sort_azimuths(&mut e);
            (e, far)
        })
        .unzip();
    if ctx.legacy {
        resolve_legacy(&mut events, &ctx.group);
    } else {
        resolve(&mut events);
    }
    events.par_iter_mut().for_each(|e| ctx.recount(e));
    events.retain(|e| ctx.passes_but_spread(e));
    let candidates = events.len();
    events.retain(|e| e.std <= ctx.config.std0);
    let spread = candidates - events.len();
    let events = events
        .into_iter()
        .map(|mut e| {
            // (REAL relocates from the wrapped node; the default mode from
            // the node the picks were selected at, wrapping its output)
            if ctx.legacy {
                e.c.lon = wrap_longitude(e.c.lon, true);
            }
            e
        })
        .collect();
    (events, far.into_iter().filter(|&f| f).count(), spread)
}

/// `lon` in [-180, 180), seis's convention; with `legacy`, REAL's one
/// turn into [-180, 180] (REAL.c 862-867).
pub(crate) fn wrap_longitude(lon: f64, legacy: bool) -> f64 {
    if !legacy {
        if (-180.0..180.0).contains(&lon) {
            return lon;
        }
        // (a remainder just below 0 rounds to 360)
        let w = (lon + 180.0).rem_euclid(360.0) - 180.0;
        if w >= 180.0 { w - 360.0 } else { w }
    } else if lon > 180.0 {
        lon - 360.0
    } else if lon < -180.0 {
        lon + 360.0
    } else {
        lon
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn events_left_out_are_counted_once() {
        let event = |time| Candidate {
            time,
            ..Candidate::default()
        };
        let selected = [event(100.0), event(200.0)];
        // three at 50 s, one beside each event, one after both
        let times = vec![250.0, 50.0, 51.5, 53.0, 101.0, 199.5];
        assert_eq!(count_apart(times.clone(), &selected, 2.0), 2);
        assert_eq!(count_apart(times, &[], 2.0), 4);
        assert_eq!(count_apart(vec![], &selected, 2.0), 0);
    }

    #[test]
    fn longitudes_wrap_into_seis_range() {
        use super::wrap_longitude;
        for (lon, seis, real) in [
            (180.0, -180.0, 180.0),
            (-180.0, -180.0, -180.0),
            (373.1, 13.1, 13.1),
            (1093.1, 13.1, 733.1),
            (-540.0, -180.0, -180.0),
            (12.5, 12.5, 12.5),
            (-180.00000000000003, -180.0, 180.0),
            (179.99999999999997, 179.99999999999997, 179.99999999999997),
        ] {
            assert!((wrap_longitude(lon, false) - seis).abs() < 1e-9, "{lon}");
            assert!((wrap_longitude(lon, true) - real).abs() < 1e-9, "{lon}");
        }
        // in range: untouched, to the bit
        for lon in [-180.0, -179.123456789, 0.1, 179.99999999999997] {
            assert_eq!(wrap_longitude(lon, false).to_bits(), lon.to_bits());
        }
        assert_eq!(wrap_longitude(-180.00000000000003, false), -180.0);
    }

    use super::*;

    #[test]
    fn strcpy_leaves_the_tail() {
        let mut b = buffer("ABCDE", 8).to_vec();
        strcpy(&mut b, &buffer("XY", 8));
        assert_eq!(&b, b"XY\0DE\0\0\0");
        let mut c = vec![0u8; 3];
        strcpy(&mut c, b"ABC");
        assert_eq!(&c, b"ABC");
    }
}
