//! The octree association (`OctoAssociator.cpp`: `associate`,
//! `process_tree`, `create_event`, `locate_edt`, `edt_loss`, the pick
//! filters and `deduplicate_events`).
//!
//! The picks are cut into overlapping time slices. In each slice a
//! space-time octree search keeps the nodes that could hold the source of
//! enough picks ([`VelocityModel::contains`] of the association model),
//! visiting the nodes with the most picks first. A node that is small
//! enough starts the event creation: the event is located by the EDT
//! (equal differential time) loss over the whole search volume with the
//! location model, the picks within `pick_match_tolerance` of the
//! predicted arrivals are matched to it, and the two steps repeat. The
//! picks of an event are not used again in the slice. Events of all
//! slices are sorted by time and duplicates are removed.
//!
//! Slices are independent: they run in parallel and their events are
//! concatenated in slice order before the (stable) sort, so the result
//! does not depend on the number of threads.

use std::collections::{HashMap, VecDeque};

use ndarray::ArrayView1;
use rayon::prelude::*;

use crate::config::{Config, MAX_SLICES};
use crate::error::{PyOctoError, Result};
use crate::heap::StdHeap;
use crate::model::{Parts, Phase, PickSet, Station, VelocityModel};
use crate::picks::{Counts, GroupCache, Grouper, Pick, Stations, bin_search};
use crate::volume::{Volume, min_max_dist};

/// The picks to associate, one row each: time (s, any epoch), station
/// index (a row of the stations, or -1 to leave the pick out) and phase (0
/// for P, 1 for S).
#[derive(Clone, Copy, Debug)]
pub struct Picks<'a> {
    /// Arrival times (s).
    pub time: ArrayView1<'a, f64>,
    /// Station indices, -1 for none.
    pub station: ArrayView1<'a, i64>,
    /// 0 (P) or 1 (S).
    pub phase: ArrayView1<'a, i64>,
}

/// The events found, in time order, and the picks associated with them
/// (`assignment_*`, grouped by event; a pick may belong to more than one
/// event, at most `max_pick_overlap` shared between two events).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Association {
    /// Origin times (s).
    pub time: Vec<f64>,
    /// Epicentre x (km).
    pub x: Vec<f64>,
    /// Epicentre y (km).
    pub y: Vec<f64>,
    /// Depth (km).
    pub z: Vec<f64>,
    /// Number of picks of each event.
    pub n_picks: Vec<usize>,
    /// The event of each assignment.
    pub assignment_event: Vec<usize>,
    /// The pick row of each assignment.
    pub assignment_pick: Vec<usize>,
    /// Observed minus predicted arrival time of each assignment (s).
    pub assignment_residual: Vec<f64>,
}

/// An event of a slice (`Event`): origin, pick rows and residuals.
#[derive(Clone, Debug)]
struct Event {
    time: f64,
    x: f64,
    y: f64,
    z: f64,
    picks: Vec<u32>,
    residuals: Vec<f64>,
}

/// An octree node: a space-time box and the slice picks (indices) that
/// could come from it.
struct Node {
    volume: Volume,
    picks: Vec<u32>,
}

/// A station and its distance to a node, for the distance criterion.
#[derive(Clone, Copy)]
struct Distance {
    station: u32,
    dist: f64,
    has_pick: bool,
}

/// Scratch space of the location search.
#[derive(Default)]
struct Locator {
    groups: Vec<Volume>,
    children: Vec<Volume>,
    bounds: Vec<usize>,
    /// The picks located: their stations and phases, and times.
    set: PickSet,
    times: Vec<f64>,
    losses: Vec<f64>,
    scratch: BoxScratch,
}

/// Scratch of the loss of one box.
#[derive(Default)]
struct BoxScratch {
    parts: Parts,
    tts: Vec<f64>,
    arrivals: Vec<f64>,
}

/// Arrival times `(t0, t1)` of the picks a box contains, `t0 < t < t1`.
type Window = (f64, f64);

/// Scratch space of a node split: the arrival-time windows of both
/// halves per station and phase, computed once per split (`stamp`).
struct Windows {
    stamp: u32,
    entries: Vec<(u32, Window, Window)>,
}

impl Windows {
    fn new(n_stations: usize) -> Self {
        Self {
            stamp: 0,
            entries: vec![(0, (0.0, 0.0), (0.0, 0.0)); 2 * n_stations],
        }
    }

    /// A stamp no entry has.
    fn next(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.entries.iter_mut().for_each(|e| e.0 = 0);
            self.stamp = 0;
        }
        self.stamp += 1;
        self.stamp
    }
}

/// Scratch space of the distance criterion.
struct Filter {
    heap: StdHeap<Distance>,
    /// Per station: kept (cleared after use).
    keep: Vec<bool>,
    /// The kept stations, and those popped since the fraction was last
    /// met.
    kept: Vec<u32>,
    pending: Vec<u32>,
    /// Distances and stations of the stations with picks, and how many
    /// stations without picks fall before each of them.
    near: Vec<(f64, u32)>,
    before: Vec<u32>,
}

/// One search: the settings, models and stations shared by the slices.
struct Search<'a> {
    config: &'a Config,
    association: &'a VelocityModel,
    location: &'a VelocityModel,
    stations: &'a [Station],
    root: Volume,
    /// The first steps of every location search (None if too large).
    steps: Option<Step>,
}

/// The bytes of travel times cached for the first location steps.
const STEP_CACHE_BYTES: usize = 4 << 20;

/// A step of the location search from a fixed box: the groups and boxes
/// of its split, the travel times of the location model from each box
/// to every station and phase (`2 * n_stations` per box), and the next
/// steps from each group as far as they are cached. Every location
/// search starts at the root, so its first steps visit the same boxes.
struct Step {
    groups: Vec<Volume>,
    children: Vec<Volume>,
    bounds: Vec<usize>,
    times: Vec<f64>,
    next: Vec<Step>,
}

impl Step {
    /// The steps from `volume` down to `levels` levels, if the box is
    /// split there.
    fn build(
        volume: &Volume,
        levels: u32,
        c: &Config,
        model: &VelocityModel,
        stations: &[Station],
    ) -> Option<Step> {
        if levels == 0 || volume.maxw_wo_time() < c.min_node_size_location {
            return None;
        }
        let mut step = Step {
            groups: Vec::new(),
            children: Vec::new(),
            bounds: Vec::new(),
            times: Vec::new(),
            next: Vec::new(),
        };
        volume.grouped_multisplit(
            c.location_split_depth,
            c.location_split_return,
            c.min_node_size_location,
            &mut step.groups,
            &mut step.children,
            &mut step.bounds,
        );
        // exactly the size that `Step::levels` counts (pushing would
        // round the capacity up to a power of two)
        step.times = Vec::with_capacity(step.children.len() * stations.len() * 2);
        for child in &step.children {
            for s in 0..stations.len() {
                for phase in [Phase::P, Phase::S] {
                    step.times
                        .push(model.travel_time(child, phase, s, stations));
                }
            }
        }
        let next: Vec<Option<Step>> = step
            .groups
            .iter()
            .map(|g| Step::build(g, levels - 1, c, model, stations))
            .collect();
        if next.iter().all(Option::is_some) {
            step.next = next.into_iter().flatten().collect();
        }
        Some(step)
    }

    /// The levels whose travel times fit in `bytes`: a level has the
    /// groups of the one above, each split into as many boxes.
    fn levels(c: &Config, n_stations: usize, bytes: usize) -> u32 {
        let Some(per_box) = n_stations.checked_mul(2 * std::mem::size_of::<f64>()) else {
            return 0;
        };
        let children = 1usize << c.location_split_depth;
        let groups = 1usize << (c.location_split_depth - c.location_split_return);
        let (mut total, mut level_boxes, mut levels) = (0usize, children, 0u32);
        loop {
            let Some(size) = level_boxes.checked_mul(per_box) else {
                return levels;
            };
            match total.checked_add(size) {
                Some(t) if t <= bytes => {
                    total = t;
                    levels += 1;
                }
                _ => return levels,
            }
            let Some(b) = level_boxes.checked_mul(groups) else {
                return levels;
            };
            level_boxes = b;
        }
    }
}

/// Associate `picks` recorded at `stations` into events with the
/// association model `association` (octree search) and the location model
/// `location` (event locations and pick matching; often the same).
///
/// Stations must have finite coordinates and corrections, picks finite
/// times, station indices from -1 to `stations.len() - 1` and phases 0
/// or 1; the settings and models are checked too.
pub fn associate(
    stations: &[Station],
    picks: Picks<'_>,
    config: &Config,
    association: &VelocityModel,
    location: &VelocityModel,
) -> Result<Association> {
    let config = config.clone().checked()?;
    let association = association.clone().checked(stations.len())?;
    let location = location.clone().checked(stations.len())?;
    let all = checked_picks(stations, picks)?;
    if all.is_empty() {
        return Ok(Association::default());
    }
    let slices = slices(&all, &config)?;
    let search = Search {
        config: &config,
        association: &association,
        location: &location,
        stations,
        root: config.root_volume(),
        steps: Step::build(
            &config.root_volume(),
            Step::levels(&config, stations.len(), STEP_CACHE_BYTES),
            &config,
            &location,
            stations,
        ),
    };
    let per_slice: Vec<Vec<Event>> = slices
        .par_iter()
        .map(|&(p0, p1, volume)| search.slice(&all[p0..=p1], volume))
        .collect();
    let mut events: Vec<Event> = per_slice.into_iter().flatten().collect();
    // (time, x, y, z) as `Event::operator<`; ties keep slice order.
    // (finite values: partial_cmp is total, and -0 equals 0 as with `<`)
    let cmp = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal);
    events.sort_by(|a, b| {
        cmp(a.time, b.time)
            .then(cmp(a.x, b.x))
            .then(cmp(a.y, b.y))
            .then(cmp(a.z, b.z))
    });
    let events = deduplicate(events, &config);
    Ok(output(events))
}

/// The picks with a station, in time order (ties in row order), after
/// checking every row.
fn checked_picks(stations: &[Station], picks: Picks<'_>) -> Result<Vec<Pick>> {
    let n = picks.time.len();
    if picks.station.len() != n || picks.phase.len() != n {
        return Err(PyOctoError::Input(format!(
            "pick_time, pick_station and pick_phase must have one length, not {n}, {} and {}",
            picks.station.len(),
            picks.phase.len()
        )));
    }
    if n > u32::MAX as usize {
        return Err(PyOctoError::Input(format!(
            "at most {} picks, not {n}",
            u32::MAX
        )));
    }
    for (i, s) in stations.iter().enumerate() {
        let values = [s.x, s.y, s.z, s.p_residual, s.s_residual];
        if !values.iter().all(|v| v.is_finite()) {
            return Err(PyOctoError::Input(format!(
                "station {i} has a value that is not finite: {values:?}"
            )));
        }
    }
    let n_stations = stations.len() as i64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (time, station, phase) = (picks.time[i], picks.station[i], picks.phase[i]);
        if !time.is_finite() {
            return Err(PyOctoError::Input(format!(
                "pick {i} has a time that is not finite: {time}"
            )));
        }
        if !(-1..n_stations).contains(&station) {
            return Err(PyOctoError::Input(format!(
                "pick {i} has station {station}, not -1 to {}",
                n_stations - 1
            )));
        }
        let phase = match phase {
            0 => Phase::P,
            1 => Phase::S,
            _ => {
                return Err(PyOctoError::Input(format!(
                    "pick {i} has phase {phase}, not 0 (P) or 1 (S)"
                )));
            }
        };
        if station >= 0 {
            out.push(Pick {
                idx: i as u32,
                time,
                station: station as u32,
                phase,
            });
        }
    }
    out.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(out)
}

/// The time slices (first and last pick, root node) with at least
/// `n_picks` picks: slices of `time_slicing` that start every
/// `time_slicing` seconds from the first pick, each extended
/// `time_before` back, from the first pick to `time_before` after the
/// last (the loop of `associate`). A slice starts at the last pick at or
/// before its start, as the original's.
fn slices(all: &[Pick], c: &Config) -> Result<Vec<(usize, usize, Volume)>> {
    let n = all.len();
    let time = |k: usize| all[k].time;
    let (first, last) = (all[0].time, all[n - 1].time);
    let span = last + c.time_before - first;
    let too_many = || {
        PyOctoError::Config(format!(
            "the picks span {span} s, more than {MAX_SLICES} time slices of {} s",
            c.time_slicing
        ))
    };
    if span / c.time_slicing > MAX_SLICES as f64 {
        return Err(too_many());
    }
    let mut out = Vec::new();
    let mut t = first;
    let mut steps = 0usize;
    while t < last + c.time_before {
        let t0 = t - c.time_before;
        let t1 = t + c.time_slicing;
        let p0 = bin_search(t0, n, time);
        let p1 = bin_search(t1, n, time);
        if p1 + 1 - p0 >= c.n_picks as usize {
            let v = Volume::new(
                (c.xlim.0 + c.xlim.1) / 2.0,
                (c.ylim.0 + c.ylim.1) / 2.0,
                (c.zlim.0 + c.zlim.1) / 2.0,
                (t0 + t1) / 2.0,
                c.xlim.1 - c.xlim.0,
                c.ylim.1 - c.ylim.0,
                c.zlim.1 - c.zlim.0,
                t1 - t0,
            );
            out.push((p0, p1, v));
        }
        t += c.time_slicing;
        steps += 1;
        // A slice length below the time resolution never advances.
        if steps > MAX_SLICES {
            return Err(too_many());
        }
    }
    Ok(out)
}

impl Search<'_> {
    /// `picks_sufficient`.
    fn sufficient(&self, c: Counts) -> bool {
        let k = self.config;
        c.picks >= k.n_picks as usize
            && c.p >= k.n_p_picks as usize
            && c.s >= k.n_s_picks as usize
            && c.both >= k.n_p_and_s_picks as usize
    }

    /// The events of one slice (`process_tree` for one base node).
    fn slice(&self, all: &[Pick], volume: Volume) -> Vec<Event> {
        let n_stations = self.stations.len();
        let mut stations = Stations::new(n_stations);
        let grouper = Grouper::new(all, n_stations);
        let every: Vec<u32> = (0..all.len() as u32).collect();
        let mut active = Vec::new();
        stations.sorted(&every, all, &mut active);
        let mut used = vec![false; all.len()];
        let mut cache =
            GroupCache::new(self.config.legacy_pyocto, self.config.pick_cache_hash_size);
        let mut filter = Filter {
            heap: StdHeap::new(),
            keep: vec![false; n_stations],
            kept: Vec::new(),
            pending: Vec::new(),
            near: Vec::new(),
            before: Vec::new(),
        };
        let mut locator = Locator::default();
        let mut windows = Windows::new(n_stations);
        let mut events = Vec::new();

        // The queue orders (pick count, slot) keys by count only, as the
        // original orders nodes; the nodes wait in `slots`.
        let by_picks = |a: &(u32, u32), b: &(u32, u32)| a.0 < b.0;
        let mut queue: StdHeap<(u32, u32)> = StdHeap::new();
        let mut slots: Vec<Option<Node>> = Vec::new();
        let mut free: Vec<u32> = Vec::new();
        let mut dfs: VecDeque<Node> = VecDeque::new();
        let mut next = Some(Node {
            volume,
            picks: every,
        });
        loop {
            let mut node = if let Some(n) = next.take() {
                n
            } else if let Some(n) = dfs.pop_front() {
                n
            } else if let Some((_, slot)) = queue.pop(by_picks) {
                free.push(slot);
                slots[slot as usize].take().expect("a queued node")
            } else {
                break;
            };
            node.picks.retain(|&i| !used[i as usize]);
            let enough = self.filtered_enough(
                &node.volume,
                &mut node.picks,
                &active,
                all,
                &mut stations,
                &mut filter,
            );
            if !enough {
                continue;
            }
            if node.volume.maxw() <= self.config.min_node_size {
                let created = self.create_event(
                    &node.picks,
                    all,
                    &active,
                    &grouper,
                    &mut used,
                    &mut cache,
                    &mut stations,
                    &mut filter,
                    &mut locator,
                );
                if let Some(e) = created {
                    events.push(e);
                }
                continue;
            }
            // Node::split2 and push_nodes: the child with more picks is
            // queued last, so taken first from the depth-first deque.
            let [a, b] = node.volume.split_space_time();
            let b_picks = self.split_picks(&a, &b, &mut node.picks, all, &mut windows);
            let a = Node {
                picks: node.picks,
                volume: a,
            };
            let b = Node {
                picks: b_picks,
                volume: b,
            };
            let children = if a.picks.len() > b.picks.len() {
                [b, a]
            } else {
                [a, b]
            };
            let maxw = node.volume.maxw();
            for child in children {
                // queue_choice
                if maxw > self.config.dfs_node_size
                    && queue.len() < self.config.queue_memory_protection_dfs_size as usize
                {
                    let count = child.picks.len() as u32;
                    let slot = if let Some(slot) = free.pop() {
                        slots[slot as usize] = Some(child);
                        slot
                    } else {
                        slots.push(Some(child));
                        (slots.len() - 1) as u32
                    };
                    queue.push((count, slot), by_picks);
                } else {
                    dfs.push_front(child);
                }
            }
        }
        events
    }

    /// The halves `a` and `b` of a node split (`Node::split2`): keeps in
    /// `picks` those that `a` contains ([`VelocityModel::contains`] of the
    /// association model) and returns those that `b` contains, both in
    /// the node's order. Each half's window is computed once per station
    /// and phase, and once for both halves when they differ in time only.
    fn split_picks(
        &self,
        a: &Volume,
        b: &Volume,
        picks: &mut Vec<u32>,
        all: &[Pick],
        w: &mut Windows,
    ) -> Vec<u32> {
        let same_space =
            a.x == b.x && a.y == b.y && a.z == b.z && a.wx == b.wx && a.wy == b.wy && a.wz == b.wz;
        let stamp = w.next();
        let model = self.association;
        let mut in_b = Vec::with_capacity(picks.len());
        picks.retain(|&i| {
            let p = &all[i as usize];
            let (s, phase) = (p.station as usize, p.phase);
            let e = &mut w.entries[2 * s + phase as usize];
            if e.0 != stamp {
                let reach_a = model.reach(a, phase, s, self.stations);
                let reach_b = if same_space {
                    reach_a
                } else {
                    model.reach(b, phase, s, self.stations)
                };
                e.1 = model.window(a, reach_a, phase, s, self.stations);
                e.2 = model.window(b, reach_b, phase, s, self.stations);
                e.0 = stamp;
            }
            let ((a0, a1), (b0, b1)) = (e.1, e.2);
            if b0 < p.time && p.time < b1 {
                in_b.push(i);
            }
            a0 < p.time && p.time < a1
        });
        in_b
    }

    /// Applies the distance criterion to `picks` and tells whether enough
    /// remain (`filter_distance_criterion`, then `picks_sufficient`). The
    /// criterion only removes picks, so picks that are not enough before
    /// it are not filtered, and the counts are taken again only when it
    /// removed some.
    fn filtered_enough(
        &self,
        volume: &Volume,
        picks: &mut Vec<u32>,
        active: &[u32],
        all: &[Pick],
        stations: &mut Stations,
        f: &mut Filter,
    ) -> bool {
        if picks.len() < self.config.n_picks as usize {
            return false;
        }
        let counts = stations.mark_count(picks, all);
        if !self.sufficient(counts) {
            stations.clear();
            return false;
        }
        let removed = self.filter_distance(volume, picks, active, all, stations, f);
        stations.clear();
        !removed || self.sufficient(stations.count(picks, all))
    }

    /// The distance criterion (`filter_distance_criterion`): among the
    /// stations with picks in the slice, ordered by distance from the box
    /// (nearest point for stations with picks in `picks`, farthest for the
    /// others), the picks of a station are removed when fewer than
    /// `min_pick_fraction` of the stations up to it have picks, unless the
    /// fraction recovers further out. Nothing is removed when the stations
    /// of `picks` (marked in `stations`) are at least that fraction of
    /// all. Returns whether picks were removed.
    ///
    /// The original takes the stations from a priority queue. The
    /// stations kept are those with picks up to the last place where the
    /// fraction is met, which is after the `k`-th nearest station with
    /// picks for the largest `k` with `k / (k + c_k) >= fraction`, `c_k`
    /// being the number of stations without picks nearer than it. This
    /// needs only the order of the stations with picks and a count of
    /// the others before each: the order of ties among stations with
    /// picks, or among the others, cannot change it (the fraction rises
    /// along a run of stations with picks). A station without picks at the
    /// same distance as one with picks is a tie whose order matters; then
    /// the queue is used ([`Search::filter_distance_queue`]).
    fn filter_distance(
        &self,
        volume: &Volume,
        picks: &mut Vec<u32>,
        active: &[u32],
        all: &[Pick],
        stations: &Stations,
        f: &mut Filter,
    ) -> bool {
        let fraction = self.config.min_pick_fraction;
        if fraction == 0.0 {
            return false;
        }
        let k = stations.n_marked();
        // (the original's last step has this fraction and keeps all)
        if k as f64 / active.len() as f64 >= fraction {
            return false;
        }
        f.near.clear();
        for &s in stations.marked() {
            let st = &self.stations[s as usize];
            let (x0, _) = min_max_dist(volume.x, volume.wx, st.x);
            let (y0, _) = min_max_dist(volume.y, volume.wy, st.y);
            f.near.push(((x0 * x0 + y0 * y0).sqrt(), s));
        }
        // (distances are finite)
        f.near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let farthest = f.near[k - 1].0;
        f.before.clear();
        f.before.resize(k + 1, 0);
        for &s in active {
            if stations.has(s) {
                continue;
            }
            let st = &self.stations[s as usize];
            let (_, x1) = min_max_dist(volume.x, volume.wx, st.x);
            let (_, y1) = min_max_dist(volume.y, volume.wy, st.y);
            // The distance is at least x1 and y1 (sqrt(x * x) is x
            // without underflow): beyond every station with picks.
            if (x1 > farthest && x1 >= 1e-150) || (y1 > farthest && y1 >= 1e-150) {
                continue;
            }
            let d = (x1 * x1 + y1 * y1).sqrt();
            let mut at = 0;
            let mut tie = false;
            for n in &f.near {
                at += usize::from(n.0 < d);
                tie |= n.0 == d;
            }
            if tie {
                return self.filter_distance_queue(volume, picks, active, all, stations, f);
            }
            f.before[at] += 1;
        }
        // the largest number of stations with picks to keep
        let (mut keep, mut nearer) = (0, 0u32);
        for n in 1..=k {
            nearer += f.before[n - 1];
            if n as f64 / (n as f64 + f64::from(nearer)) >= fraction {
                keep = n;
            }
        }
        if keep == k {
            return false;
        }
        for &(_, s) in &f.near[..keep] {
            f.keep[s as usize] = true;
        }
        picks.retain(|&i| f.keep[all[i as usize].station as usize]);
        for &(_, s) in &f.near[..keep] {
            f.keep[s as usize] = false;
        }
        true
    }

    /// [`Search::filter_distance`] with the original's priority queue,
    /// for ties between stations with and without picks. The stations
    /// are taken only until the fraction can no longer recover (with `k`
    /// stations of `picks`, after `n` stations it is at most `k / (n + 1)`
    /// further out, and rounded division keeps that order).
    fn filter_distance_queue(
        &self,
        volume: &Volume,
        picks: &mut Vec<u32>,
        active: &[u32],
        all: &[Pick],
        stations: &Stations,
        f: &mut Filter,
    ) -> bool {
        let fraction = self.config.min_pick_fraction;
        let k = stations.n_marked() as f64;
        // std::priority_queue ordered by ascending distance.
        let nearer = |a: &Distance, b: &Distance| a.dist > b.dist;
        f.heap.clear();
        for &s in active {
            let st = &self.stations[s as usize];
            let (x0, x1) = min_max_dist(volume.x, volume.wx, st.x);
            let (y0, y1) = min_max_dist(volume.y, volume.wy, st.y);
            let has_pick = stations.has(s);
            let dist = if has_pick {
                (x0 * x0 + y0 * y0).sqrt()
            } else {
                (x1 * x1 + y1 * y1).sqrt()
            };
            f.heap.push(
                Distance {
                    station: s,
                    dist,
                    has_pick,
                },
                nearer,
            );
        }
        f.kept.clear();
        f.pending.clear();
        let (mut with_picks, mut total) = (0.0f64, 0.0f64);
        while let Some(e) = f.heap.pop(nearer) {
            total += 1.0;
            if e.has_pick {
                with_picks += 1.0;
                f.pending.push(e.station);
            }
            if with_picks / total >= fraction {
                f.kept.append(&mut f.pending);
            } else if k / (total + 1.0) < fraction {
                break;
            }
        }
        if f.kept.len() as f64 == k {
            return false;
        }
        for &s in &f.kept {
            f.keep[s as usize] = true;
        }
        picks.retain(|&i| f.keep[all[i as usize].station as usize]);
        for &s in &f.kept {
            f.keep[s as usize] = false;
        }
        true
    }

    /// `create_event`: locate the node's picks, then match and relocate
    /// `refinement_iterations` times; the event if enough picks remain.
    #[allow(clippy::too_many_arguments)]
    fn create_event(
        &self,
        node_picks: &[u32],
        all: &[Pick],
        active: &[u32],
        grouper: &Grouper,
        used: &mut [bool],
        cache: &mut GroupCache,
        stations: &mut Stations,
        filter: &mut Filter,
        locator: &mut Locator,
    ) -> Option<Event> {
        let c = self.config;
        let mut rows: Vec<u32> = node_picks.iter().map(|&i| all[i as usize].idx).collect();
        rows.sort_unstable();
        if cache.skip(rows) {
            return None;
        }
        let mut volume = self.locate(node_picks, all, locator);
        // Deviation 3: no picks are matched to an origin time of NaN.
        if !c.legacy_pyocto && volume.t.is_nan() {
            return None;
        }
        let mut picks = Vec::new();
        // the picks of the current location, in order
        let mut located = node_picks.to_vec();
        for _ in 0..c.refinement_iterations {
            picks.clear();
            for &s in active {
                for phase in [Phase::P, Phase::S] {
                    let tt = self
                        .location
                        .travel_time(&volume, phase, s as usize, self.stations);
                    if tt.is_nan() {
                        continue;
                    }
                    let found =
                        grouper.pick_at_time(s, phase, volume.t + tt, c.pick_match_tolerance, all);
                    if let Some(p) = found
                        && !used[p as usize]
                    {
                        picks.push(p);
                    }
                }
            }
            if !self.filtered_enough(&volume, &mut picks, active, all, stations, filter) {
                return None;
            }
            // Locating the same picks gives the same box, from which the
            // same picks are matched: the remaining iterations change
            // nothing (the original runs them). The original rejects the
            // relocated box's origin time of NaN (in legacy mode the
            // first location's NaN time is kept and can match picks).
            if picks == located {
                if volume.t.is_nan() {
                    return None;
                }
                break;
            }
            volume = self.locate(&picks, all, locator);
            if volume.t.is_nan() {
                return None;
            }
            located.clone_from(&picks);
        }
        let residuals = picks
            .iter()
            .map(|&i| {
                let p = &all[i as usize];
                let tt =
                    self.location
                        .travel_time(&volume, p.phase, p.station as usize, self.stations);
                p.time - (volume.t + tt)
            })
            .collect();
        for &p in &picks {
            used[p as usize] = true;
        }
        Some(Event {
            time: volume.t,
            x: volume.x,
            y: volume.y,
            z: volume.z,
            picks: picks.iter().map(|&i| all[i as usize].idx).collect(),
            residuals,
        })
    }

    /// The box of the search volume with the least EDT loss of `picks`,
    /// with its origin time (`locate_edt`): each step splits the box into
    /// groups `location_split_depth - location_split_return` levels down,
    /// scores each group by the best of its boxes another
    /// `location_split_return` levels down and continues in the best
    /// group, until the box is smaller than `min_node_size_location`.
    fn locate(&self, picks: &[u32], all: &[Pick], l: &mut Locator) -> Volume {
        let c = self.config;
        l.set.fill(
            self.location,
            picks.iter().map(|&i| {
                let p = &all[i as usize];
                (p.station, p.phase)
            }),
            self.stations,
        );
        l.times.clear();
        l.times.extend(picks.iter().map(|&i| all[i as usize].time));
        let mut volume = self.root;
        let mut step = self.steps.as_ref();
        loop {
            if volume.maxw_wo_time() < c.min_node_size_location {
                self.edt_loss(&mut volume, &l.set, &l.times, &mut l.scratch, None);
                return volume;
            }
            let (groups, children, bounds, times) = if let Some(cached) = step {
                (
                    &cached.groups,
                    &cached.children,
                    &cached.bounds,
                    Some(cached.times.as_slice()),
                )
            } else {
                l.groups.clear();
                l.children.clear();
                l.bounds.clear();
                volume.grouped_multisplit(
                    c.location_split_depth,
                    c.location_split_return,
                    c.min_node_size_location,
                    &mut l.groups,
                    &mut l.children,
                    &mut l.bounds,
                );
                (&l.groups, &l.children, &l.bounds, None)
            };
            self.box_losses(
                children,
                times,
                &l.set,
                &l.times,
                &mut l.scratch,
                &mut l.losses,
            );
            // the first group with the least loss of a box, as the
            // original's search with `<`
            let (mut best, mut best_loss) = (0, f64::INFINITY);
            let mut start = 0;
            for (g, &end) in bounds.iter().enumerate() {
                for &loss in &l.losses[start..end] {
                    if loss < best_loss {
                        best = g;
                        best_loss = loss;
                    }
                }
                start = end;
            }
            volume = groups[best];
            step = step.and_then(|s| s.next.get(best));
        }
    }

    /// The loss of each box of `children` into `out` (with travel times
    /// from `times`, by box, when given). (Computing them in parallel when
    /// threads are idle for lack of slices was measured slower: a loss
    /// takes well under a microsecond.)
    fn box_losses(
        &self,
        children: &[Volume],
        times: Option<&[f64]>,
        set: &PickSet,
        pick_times: &[f64],
        scratch: &mut BoxScratch,
        out: &mut Vec<f64>,
    ) {
        let per_box = 2 * self.stations.len();
        let loss = |k: usize, s: &mut BoxScratch| {
            let mut child = children[k];
            let row = times.map(|t| &t[k * per_box..(k + 1) * per_box]);
            self.edt_loss(&mut child, set, pick_times, s, row)
        };
        out.clear();
        out.extend((0..children.len()).map(|k| loss(k, scratch)));
    }

    /// The EDT loss of the picks `set` (arrival times `times`) for a
    /// source at the centre of `volume` (`edt_loss`): the mean over pick
    /// pairs of the squared difference between the predicted and the
    /// observed arrival-time differences (or, with `exponential_edt`,
    /// minus the mean of the Gaussian of that difference). Picks without a
    /// travel time are left out; sets the origin time (mean observed minus
    /// predicted arrival). Infinite without picks, NaN with one. With
    /// `row`, the travel times are taken from it (by station and phase).
    fn edt_loss(
        &self,
        volume: &mut Volume,
        set: &PickSet,
        times: &[f64],
        s: &mut BoxScratch,
        row: Option<&[f64]>,
    ) -> f64 {
        let c = self.config;
        match row {
            Some(row) => set.gather(row, &mut s.tts),
            None => {
                self.location
                    .travel_times(volume, set, &mut s.parts, self.stations, &mut s.tts)
            }
        }
        debug_assert_eq!(s.tts.len(), times.len());
        if !c.exponential_edt && !c.legacy_pyocto {
            // centred_edt in the same pass as the origin time: the same
            // operations in the same order
            let (mut n, mut origin_time, mut sum) = (0, 0.0, 0.0);
            let mut t0 = 0.0;
            for k in 0..s.tts.len() {
                let tt = s.tts[k];
                if tt.is_nan() {
                    continue;
                }
                let time = times[k];
                if n == 0 {
                    t0 = time;
                }
                let d = tt - (time - t0);
                s.tts[n] = d;
                n += 1;
                origin_time += time - tt;
                sum += d;
            }
            s.tts.truncate(n);
            volume.t = origin_time / n as f64;
            if n == 0 {
                return f64::INFINITY;
            }
            return centred_loss(&s.tts, sum);
        }
        // drop the picks without a travel time
        s.arrivals.clear();
        let mut n = 0;
        let mut origin_time = 0.0;
        for k in 0..s.tts.len() {
            let tt = s.tts[k];
            if tt.is_nan() {
                continue;
            }
            let time = times[k];
            s.tts[n] = tt;
            n += 1;
            s.arrivals.push(time);
            origin_time += time - tt;
        }
        s.tts.truncate(n);
        volume.t = origin_time / n as f64;
        if n == 0 {
            return f64::INFINITY;
        }
        if c.exponential_edt {
            exponential_edt(&s.tts, &s.arrivals, c.edt_pick_std)
        } else {
            pairwise_edt(&s.tts, &s.arrivals)
        }
    }
}

/// Minus the mean over pick pairs of the Gaussian (standard deviation
/// `std`) of the difference between predicted (`tts`) and observed
/// (`arrivals`) arrival-time differences.
fn exponential_edt(tts: &[f64], arrivals: &[f64], std: f64) -> f64 {
    let n = tts.len();
    let double_sigma_squared = 2.0 * std * std;
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..i {
            let d = (tts[i] - tts[j]) - (arrivals[i] - arrivals[j]);
            sum += (-(d * d) / double_sigma_squared).exp();
        }
    }
    -sum / ((n * (n - 1)) / 2) as f64
}

/// The mean over pick pairs of the squared difference between predicted
/// and observed arrival-time differences, summed pair by pair as PyOcto
/// 0.2.2 does (O(n^2)).
fn pairwise_edt(tts: &[f64], arrivals: &[f64]) -> f64 {
    let n = tts.len();
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..i {
            let d = (tts[i] - tts[j]) - (arrivals[i] - arrivals[j]);
            sum += d * d;
        }
    }
    sum / ((n * (n - 1)) / 2) as f64
}

/// [`pairwise_edt`] in O(n) (deviation 2): the sum over pairs of
/// `(d_i - d_j)^2` is `n * sum (d_i - mean)^2` with
/// `d_i = tt_i - (t_i - t_0)`; `t_i - t_0` is exact for the times of one
/// slice (Sterbenz), so `d_i` keeps full precision. Overwrites `tts` with
/// the `d_i`. (`Search::edt_of_times` does the same in its pass over the
/// picks.)
#[cfg(test)]
fn centred_edt(tts: &mut [f64], arrivals: &[f64]) -> f64 {
    let t0 = arrivals[0];
    let mut sum = 0.0;
    for (tt, t) in tts.iter_mut().zip(arrivals) {
        *tt -= t - t0;
        sum += *tt;
    }
    centred_loss(tts, sum)
}

/// The loss of [`centred_edt`] from the `d_i` and their sum.
fn centred_loss(d: &[f64], sum: f64) -> f64 {
    let n = d.len();
    let mean = sum / n as f64;
    let ss: f64 = d.iter().map(|d| (d - mean) * (d - mean)).sum();
    (n as f64 * ss) / ((n * (n - 1)) / 2) as f64
}

/// `deduplicate_events`: of two events sharing more than
/// `max_pick_overlap` picks, the one with fewer picks (the later on ties)
/// is removed; then of events within `min_interevent_time` of the
/// previous kept one, only the one with more picks is kept.
fn deduplicate(events: Vec<Event>, c: &Config) -> Vec<Event> {
    // (pick, event) for every assignment, grouped by pick
    let mut owners: Vec<(u32, u32)> = events
        .iter()
        .enumerate()
        .flat_map(|(e, ev)| ev.picks.iter().map(move |&p| (p, e as u32)))
        .collect();
    owners.sort_unstable();
    let mut shared: HashMap<(u32, u32), u32> = HashMap::new();
    for group in owners.chunk_by(|a, b| a.0 == b.0) {
        for i in 0..group.len() {
            for j in 0..i {
                *shared.entry((group[i].1, group[j].1)).or_insert(0) += 1;
            }
        }
    }
    let mut delete = vec![false; events.len()];
    for (&(e1, e2), &count) in &shared {
        if count <= c.max_pick_overlap {
            continue;
        }
        let (a, b) = (&events[e1 as usize], &events[e2 as usize]);
        if a.picks.len() > b.picks.len() || (a.picks.len() == b.picks.len() && a.time < b.time) {
            delete[e2 as usize] = true;
        } else {
            delete[e1 as usize] = true;
        }
    }
    let mut out: Vec<Event> = Vec::new();
    for (e, ev) in events.into_iter().enumerate() {
        if delete[e] {
            continue;
        }
        match out.last_mut() {
            Some(last) if ev.time - last.time <= c.min_interevent_time => {
                if ev.picks.len() > last.picks.len() {
                    *last = ev;
                }
            }
            _ => out.push(ev),
        }
    }
    out
}

fn output(events: Vec<Event>) -> Association {
    let mut out = Association::default();
    for (e, ev) in events.into_iter().enumerate() {
        out.time.push(ev.time);
        out.x.push(ev.x);
        out.y.push(ev.y);
        out.z.push(ev.z);
        out.n_picks.push(ev.picks.len());
        out.assignment_event
            .extend(std::iter::repeat_n(e, ev.picks.len()));
        out.assignment_pick
            .extend(ev.picks.iter().map(|&p| p as usize));
        out.assignment_residual.extend(ev.residuals);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The O(n) EDT loss equals PyOcto's pairwise sum up to rounding.
        #[test]
        fn centred_edt_is_the_pairwise_sum(
            rows in prop::collection::vec((0.0..120.0f64, -2.0..2.0f64), 2..60),
            t0 in 0.0..2e9f64,
        ) {
            let tts: Vec<f64> = rows.iter().map(|r| r.0).collect();
            let arrivals: Vec<f64> = rows.iter().map(|r| t0 + r.0 + r.1).collect();
            let pairwise = pairwise_edt(&tts, &arrivals);
            let centred = centred_edt(&mut tts.clone(), &arrivals);
            prop_assert!((pairwise - centred).abs() <= 1e-9 * (1.0 + pairwise), "{pairwise} {centred}");
        }
    }

    /// PyOcto 0.2.2's `filter_distance_criterion` as written: all stations
    /// through the priority queue, deleting and restoring as it goes.
    /// Returns the picks kept.
    fn original_filter(
        stations: &[Station],
        volume: &Volume,
        picks: &[u32],
        all: &[Pick],
        active: &[u32],
        fraction: f64,
    ) -> Vec<u32> {
        let mut node_stations: Vec<u32> = picks.iter().map(|&i| all[i as usize].station).collect();
        node_stations.sort_unstable();
        node_stations.dedup();
        if node_stations.len() as f64 / active.len() as f64 > fraction {
            return picks.to_vec();
        }
        let nearer = |a: &Distance, b: &Distance| a.dist > b.dist;
        let mut heap = StdHeap::new();
        for &s in active {
            let st = &stations[s as usize];
            let (x0, x1) = min_max_dist(volume.x, volume.wx, st.x);
            let (y0, y1) = min_max_dist(volume.y, volume.wy, st.y);
            let has_pick = node_stations.binary_search(&s).is_ok();
            let dist = if has_pick {
                (x0 * x0 + y0 * y0).sqrt()
            } else {
                (x1 * x1 + y1 * y1).sqrt()
            };
            heap.push(
                Distance {
                    station: s,
                    dist,
                    has_pick,
                },
                nearer,
            );
        }
        let mut delete = vec![false; stations.len()];
        let mut deleted = Vec::new();
        let (mut with_picks, mut total) = (0.0f64, 0.0f64);
        while let Some(e) = heap.pop(nearer) {
            total += 1.0;
            if e.has_pick {
                with_picks += 1.0;
                if with_picks / total < fraction && !delete[e.station as usize] {
                    delete[e.station as usize] = true;
                    deleted.push(e.station);
                }
            }
            if with_picks / total >= fraction {
                deleted.iter().for_each(|&s| delete[s as usize] = false);
                deleted.clear();
            }
        }
        picks
            .iter()
            .copied()
            .filter(|&i| !delete[all[i as usize].station as usize])
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(400))]

        /// The distance criterion keeps the same picks as the original's
        /// pass through all stations, with and without ties (stations on
        /// a 2 km grid, boxes on a 1 km grid), on both of its paths.
        #[test]
        fn distance_criterion_is_the_originals(
            coords in prop::collection::vec((0u8..12, 0u8..12), 2..40),
            picked in prop::collection::vec((0usize..40, any::<bool>()), 1..40),
            (x, y, wx, wy) in (0u8..24, 0u8..24, 0u8..12, 0u8..12),
            fraction in prop_oneof![Just(0.25), Just(0.5), 0.05..0.95f64],
            queue in any::<bool>(),
        ) {
            let stations: Vec<Station> = coords
                .iter()
                .map(|&(a, b)| Station {
                    x: 2.0 * f64::from(a),
                    y: 2.0 * f64::from(b),
                    z: 0.0,
                    p_residual: 0.0,
                    s_residual: 0.0,
                })
                .collect();
            let n = stations.len();
            let all: Vec<Pick> = picked
                .iter()
                .enumerate()
                .map(|(i, &(s, p))| Pick {
                    idx: i as u32,
                    time: i as f64,
                    station: (s % n) as u32,
                    phase: if p { Phase::P } else { Phase::S },
                })
                .collect();
            // every station is active: picks of the slice at all of them
            let active: Vec<u32> = (0..n as u32).collect();
            let picks: Vec<u32> = (0..all.len() as u32).collect();
            let volume = Volume::new(
                f64::from(x), f64::from(y), 5.0, 0.0,
                f64::from(wx), f64::from(wy), 10.0, 10.0,
            );
            let mut config = Config::new((0.0, 30.0), (0.0, 30.0), (0.0, 10.0), 10.0);
            config.min_pick_fraction = fraction;
            let model = VelocityModel::Homogeneous(crate::model::Homogeneous::new(6.0, 3.5, 1.0));
            let search = Search {
                config: &config,
                association: &model,
                location: &model,
                stations: &stations,
                root: config.root_volume(),
                steps: None,
            };
            let mut marks = Stations::new(n);
            let mut f = Filter {
                heap: StdHeap::new(),
                keep: vec![false; n],
                kept: Vec::new(),
                pending: Vec::new(),
                near: Vec::new(),
                before: Vec::new(),
            };
            let expected = original_filter(&stations, &volume, &picks, &all, &active, fraction);
            let mut got = picks.clone();
            marks.mark_count(&got, &all);
            let removed = if queue {
                search.filter_distance_queue(&volume, &mut got, &active, &all, &marks, &mut f)
            } else {
                search.filter_distance(&volume, &mut got, &active, &all, &marks, &mut f)
            };
            marks.clear();
            prop_assert_eq!(removed, got.len() < picks.len());
            prop_assert_eq!(got, expected);
        }
    }

    #[test]
    fn window_stamps_wrap() {
        let mut w = Windows::new(2);
        assert_eq!(w.next(), 1);
        w.entries[0].0 = 1;
        w.stamp = u32::MAX;
        assert_eq!(w.next(), 1);
        assert!(w.entries.iter().all(|e| e.0 == 0));
    }

    #[test]
    fn cached_steps_fit_the_budget() {
        let c = Config::new((0.0, 100.0), (0.0, 100.0), (0.0, 30.0), 10.0);
        // 64 boxes of 2 * 10 stations: 10 KiB, then 4 times more per level
        let level = 64 * 20 * 8;
        assert_eq!(Step::levels(&c, 10, level - 1), 0);
        assert_eq!(Step::levels(&c, 10, level), 1);
        assert_eq!(Step::levels(&c, 10, level * 5), 2);
        // as many levels as fit in the address space, for any pointer width
        let fit = (0..)
            .scan(0u128, |total, l| {
                *total += u128::from(level as u64) << (2 * l);
                Some(*total)
            })
            .take_while(|&t| t <= usize::MAX as u128)
            .count();
        assert_eq!(Step::levels(&c, 10, usize::MAX) as usize, fit);
        assert_eq!(Step::levels(&c, usize::MAX / 8, usize::MAX), 0);
        let none = VelocityModel::Homogeneous(crate::model::Homogeneous::new(6.0, 3.5, 1.0));
        assert!(Step::build(&c.root_volume(), 0, &c, &none, &[]).is_none());
    }

    /// The cached travel times allocate no more than the budget.
    #[test]
    fn cached_steps_allocate_the_budget() {
        fn bytes(step: &Step) -> usize {
            assert_eq!(step.times.capacity(), step.times.len());
            step.times.capacity() * std::mem::size_of::<f64>()
                + step.next.iter().map(bytes).sum::<usize>()
        }
        let c = Config::new((0.0, 100.0), (0.0, 100.0), (0.0, 30.0), 10.0);
        let stations = vec![
            Station {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                p_residual: 0.0,
                s_residual: 0.0,
            };
            800
        ];
        let model = VelocityModel::Homogeneous(crate::model::Homogeneous::new(6.0, 3.5, 1.0));
        let levels = Step::levels(&c, stations.len(), STEP_CACHE_BYTES);
        assert_eq!(levels, 2);
        let step = Step::build(&c.root_volume(), levels, &c, &model, &stations).unwrap();
        assert_eq!(step.next.len(), 4);
        assert!(bytes(&step) <= STEP_CACHE_BYTES);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// Locations with the first steps cached are those without, for
        /// both models and loss forms.
        #[test]
        fn cached_steps_locate_the_same(
            rows in prop::collection::vec((0.0..60.0f64, 0usize..9, any::<bool>()), 2..30),
            levels in 1u32..4,
            table in any::<bool>(),
            legacy in any::<bool>(),
        ) {
            let stations: Vec<Station> = (0..9)
                .map(|i| Station {
                    x: f64::from(i % 3) * 30.0,
                    y: f64::from(i / 3) * 30.0,
                    z: -0.5,
                    p_residual: 0.1,
                    s_residual: -0.1,
                })
                .collect();
            let all: Vec<Pick> = rows
                .iter()
                .enumerate()
                .map(|(i, &(t, s, p))| Pick {
                    idx: i as u32,
                    time: 100.0 + t,
                    station: s as u32,
                    phase: if p { Phase::P } else { Phase::S },
                })
                .collect();
            let picks: Vec<u32> = (0..all.len() as u32).collect();
            let mut config = Config::new((-10.0, 70.0), (-10.0, 70.0), (0.0, 30.0), 10.0);
            config.legacy_pyocto = legacy;
            let model = if table {
                let t = crate::table::TravelTimeTable::homogeneous(6.0, 3.5, 1.0, 120, 40).unwrap();
                VelocityModel::Table(crate::model::TableModel {
                    location_cutoff_distance: 70.0,
                    ..crate::model::TableModel::new(std::sync::Arc::new(t), 1.0)
                })
            } else {
                VelocityModel::Homogeneous(crate::model::Homogeneous {
                    location_cutoff_distance: 70.0,
                    ..crate::model::Homogeneous::new(6.0, 3.5, 1.0)
                })
            };
            let mut search = Search {
                config: &config,
                association: &model,
                location: &model,
                stations: &stations,
                root: config.root_volume(),
                steps: None,
            };
            let mut l = Locator::default();
            let plain = search.locate(&picks, &all, &mut l);
            search.steps = Step::build(&search.root, levels, &config, &model, &stations);
            prop_assert!(search.steps.is_some());
            let cached = search.locate(&picks, &all, &mut l);
            prop_assert_eq!(format!("{plain:?}"), format!("{cached:?}"));
        }
    }

    #[test]
    fn edt_examples() {
        // one pick: no pairs
        assert!(pairwise_edt(&[1.0], &[2.0]).is_nan());
        assert!(centred_edt(&mut [1.0], &[2.0]).is_nan());
        // consistent picks: zero loss, the exponential loss is -1
        let tts = [1.0, 2.0, 4.0];
        let arrivals = [11.0, 12.0, 14.0];
        assert_eq!(pairwise_edt(&tts, &arrivals), 0.0);
        assert_eq!(centred_edt(&mut tts.clone(), &arrivals), 0.0);
        assert_eq!(exponential_edt(&tts, &arrivals, 1.0), -1.0);
        // one pick 1 s late: two pairs off by 1 s of three
        let late = [11.0, 12.0, 15.0];
        assert!((pairwise_edt(&tts, &late) - 2.0 / 3.0).abs() < 1e-12);
        assert!((centred_edt(&mut tts.clone(), &late) - 2.0 / 3.0).abs() < 1e-12);
        let e = exponential_edt(&tts, &late, 1.0);
        assert!((e + (1.0 + 2.0 * (-0.5f64).exp()) / 3.0).abs() < 1e-12);
    }
}
