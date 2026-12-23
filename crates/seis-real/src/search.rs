//! The grid search of each initiating P pick (REAL.c `main`, lines
//! 526-697; `Accounttriggers_homo/_layer`, 1950-2259; `Sortpscounts`,
//! 1909).

use rayon::prelude::*;

use crate::geo::{KM_PER_DEG, Point};
use crate::model::Phase;
use crate::picks::{self, MAXTIME};
use crate::{Ctx, gap, median, spread};

/// The spread and gap of a node with too few picks.
const INVALID: f64 = 1.0e8;

/// The score of one grid node (REAL's `pscounts` row).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Node {
    pub lat: f64,
    pub lon: f64,
    pub dep: f64,
    /// Origin time (median of the picks' origin times), −1e8 if invalid.
    pub time: f64,
    pub n_p: usize,
    pub n_s: usize,
    /// Spread of the origin times, 1e8 if invalid.
    pub std: f64,
    pub n: usize,
    /// Azimuthal gap, 1e8 if invalid.
    pub gap: f64,
    pub n_both: usize,
    pub weight: f64,
}

/// A candidate event: its best node.
pub(crate) type Candidate = Node;

/// Per initiating pick: the window bounds of the legacy scan.
struct Scan {
    tpmin0: f64,
    /// Initiating station, its position and elevation, the grid centre.
    m: usize,
    latref0: f64,
    lonref0: f64,
    /// REAL's scan ranges per station (legacy), P and S.
    p_range: Vec<(usize, usize)>,
    s_range: Vec<(usize, usize)>,
}

impl Ctx<'_> {
    /// Whether REAL's thresholds pass for these counts (`Accounttriggers`,
    /// line 2050).
    pub(crate) fn counts_pass(
        &self,
        n_p: usize,
        n_s: usize,
        n: usize,
        both: usize,
        w: f64,
    ) -> bool {
        let c = self.config;
        let n_f = n as f64;
        let rn = c.rnps * c.n_picks as f64;
        n_p >= c.n_p_picks
            && n_s >= c.n_s_picks
            && n >= c.n_picks
            && both >= c.n_p_and_s_picks
            && (n_f > rn || (n_f <= rn && w >= c.rweig * n_f))
    }

    /// The node `l` of the grid around (`latref0`, `lonref0`).
    fn node_position(&self, l: usize, latref0: f64, lonref0: f64) -> (f64, f64, f64) {
        let (_, nlon, ndep) = self.r.grid_shape;
        let i = l / (nlon * ndep);
        let j = (l - i * nlon * ndep) / ndep;
        let k = l - i * nlon * ndep - j * ndep;
        let (rx1, dx1) = (self.r.search_radius, self.r.grid_spacing);
        let dx2 = self.r.longitude_spacing;
        let rx2 = rx1 / (self.r.latitude_center * std::f64::consts::PI / 180.0).cos();
        let lat0 = latref0 - rx1 + i as f64 * dx1 + 0.01234 * dx1;
        let lon0 = lonref0 - rx2 + j as f64 * dx2 + 0.01234 * dx2;
        let dep = k as f64 * self.dh;
        (lat0, lon0, dep)
    }

    /// Scores node `l` for the initiating pick of `scan`.
    fn score(
        &self,
        l: usize,
        scan: &Scan,
        torg: &mut Vec<f64>,
        backazimuth: &mut Vec<f64>,
    ) -> Node {
        let (lat0, lon0, dep) = self.node_position(l, scan.latref0, scan.lonref0);
        let node = Point::new(lat0, lon0);
        let m = scan.m;
        let gcarc0 = self.r.association_cutoff_distance;
        let nrt = self.config.nrt;
        let (ptw, stw) = (self.r.p_window, self.r.s_window);
        let d0 = self.distance(m, &node);
        let tp0_cal = self.model.time(Phase::P, d0, dep, self.legacy, true)
            + self.elev[m] / self.r.surface_p_velocity;
        torg.clear();
        backazimuth.clear();
        let (mut n_p, mut n_s, mut both) = (0, 0, 0);
        let mut weight = 0.0;
        for k in 0..self.points.len() {
            let d = self.distance(k, &node);
            if d > gcarc0 {
                continue;
            }
            let sp = &self.picks[k];
            if sp.p_time.is_empty() && sp.s_time.is_empty() {
                continue;
            }
            let tp_cal = self.time(Phase::P, k, d, dep);
            let ts_cal = self.time(Phase::S, k, d, dep);
            let tp_pre = scan.tpmin0 - tp0_cal + tp_cal;
            let ts_pre = scan.tpmin0 - tp0_cal + ts_cal;
            let tp_b = self.lower(tp_pre - nrt * ptw / 2.0);
            let tp_e = self.upper(tp_pre + nrt * ptw / 2.0);
            let ts_b = self.lower(ts_pre - nrt * stw / 2.0);
            let ts_e = self.upper(ts_pre + nrt * stw / 2.0);
            let weig = self.weight(d);
            let inside = d < gcarc0;
            let (p0, p1) = if self.legacy {
                scan.p_range[k]
            } else {
                (0, usize::MAX)
            };
            let (s0, s1) = if self.legacy {
                scan.s_range[k]
            } else {
                (0, usize::MAX)
            };
            // the P pick an S pick must follow: REAL's -100 s when there is
            // none, which binds picks before -100 s; none in the default mode
            let mut ptemp = if self.legacy {
                -100.0
            } else {
                f64::NEG_INFINITY
            };
            let mut puse = false;
            let mut azimuth = None;
            // (no predicted time: a table node without the arrival)
            if inside
                && tp_pre.is_finite()
                && let Some(j) = picks::first_in(&sp.p_time, tp_b, tp_e, p0, p1, |_| true)
            {
                let a = self.points[k].azimuth(&node);
                azimuth = Some(a);
                torg.push(sp.p_time[j] - tp_cal);
                backazimuth.push(a);
                n_p += 1;
                weight += weig;
                puse = true;
                ptemp = sp.p_time[j];
            }
            let dtps = self.config.dtps;
            if inside
                && (ts_pre - tp_pre) > dtps
                && let Some(j) =
                    picks::first_in(&sp.s_time, ts_b, ts_e, s0, s1, |s| (s - ptemp) > dtps)
            {
                torg.push(sp.s_time[j] - ts_cal);
                backazimuth.push(azimuth.unwrap_or_else(|| self.points[k].azimuth(&node)));
                n_s += 1;
                weight += weig;
                if puse {
                    both += 1;
                }
            }
        }
        let n = n_p + n_s;
        if self.counts_pass(n_p, n_s, n, both, weight) {
            let time = median(torg);
            let std = spread(torg, time);
            backazimuth.sort_by(f64::total_cmp);
            Node {
                lat: lat0,
                lon: lon0,
                dep,
                time,
                n_p,
                n_s,
                std,
                n,
                gap: gap(backazimuth),
                n_both: both,
                weight,
            }
        } else {
            Node {
                lat: lat0,
                lon: lon0,
                dep,
                time: -1.0e8,
                n_p,
                n_s,
                std: INVALID,
                n,
                gap: INVALID,
                n_both: both,
                weight,
            }
        }
    }

    /// Whether the best node makes an event (line 619).
    fn accepted(&self, b: &Node) -> bool {
        self.counts_pass(b.n_p, b.n_s, b.n, b.n_both, b.weight)
            && b.std <= self.config.std0
            && b.gap <= self.config.max_gap
    }
}

/// REAL's order of nodes (`Sortpscounts`): `a` sorts after `b`.
fn after(a: &Node, b: &Node) -> bool {
    a.n > b.n || (a.n == b.n && a.std < b.std)
}

/// The node REAL's exchange sort leaves last.
fn exchange_last(nodes: &[Node]) -> usize {
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    let n = order.len();
    for i in 0..n {
        for j in i + 1..n {
            if after(&nodes[order[i]], &nodes[order[j]]) {
                order.swap(i, j);
            }
        }
    }
    order[n - 1]
}

/// The best node: the most picks, then the smallest spread. REAL's exchange
/// sort decides between equal nodes (legacy); otherwise the first node.
pub(crate) fn best(nodes: &[Node], legacy: bool, std0: f64) -> usize {
    let most = nodes.iter().map(|n| n.n).max().unwrap_or(0);
    let mut best: Option<usize> = None;
    // a NaN spread among the best, or two equal smallest spreads
    let (mut nan, mut tie) = (false, false);
    for (i, n) in nodes.iter().enumerate() {
        if n.n != most {
            continue;
        }
        if n.std.is_nan() {
            nan = true;
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if n.std < nodes[b].std => {
                best = Some(i);
                tie = false;
            }
            Some(b) if n.std == nodes[b].std => tie = true,
            _ => {}
        }
    }
    match best {
        // only NaN spreads, or a rejected spread: any is rejected
        None => nodes.iter().position(|n| n.n == most).unwrap_or(0),
        Some(b) if (nan || tie) && legacy && nodes[b].std <= std0 => exchange_last(nodes),
        Some(b) => b,
    }
}

/// Runs the search over every initiating P pick, earliest first, and
/// returns the candidate events in the order found, and the origin times of
/// those left out only because their origin times spread by more than `std0`.
pub(crate) fn search(ctx: &Ctx) -> (Vec<Candidate>, Vec<f64>) {
    let nst = ctx.points.len();
    let mut ptrig: Vec<Vec<f64>> = ctx.picks.iter().map(|s| s.p_time.clone()).collect();
    let maxt0 = ptrig
        .iter()
        .flat_map(|v| v.last())
        .fold(-1.0e8, |a: f64, &b| a.max(b));
    let (nlat, nlon, ndep) = ctx.r.grid_shape;
    let nnn = nlat * nlon * ndep;
    let gcarc0 = ctx.r.association_cutoff_distance;
    let (vp0, vs0) = (ctx.r.vp0, ctx.r.vs0);
    let (ptw, stw) = (ctx.r.p_window, ctx.r.s_window);
    let nrt = ctx.config.nrt;
    let drt = ctx.config.drt;
    let (mut out, mut spread) = (Vec::new(), Vec::new());
    loop {
        // the earliest remaining P pick (the first station of equal ones)
        let mut first: Option<(f64, usize)> = None;
        for (k, v) in ptrig.iter().enumerate() {
            if let Some(&t) = v.first()
                && first.is_none_or(|(f, _)| t < f)
            {
                first = Some((t, k));
            }
        }
        let Some((tpmin0, m)) = first else { break };
        // REAL stops before the latest P pick (`while Find_min < Maxt0`)
        if ctx.legacy && tpmin0 >= maxt0 {
            break;
        }
        let (latref0, lonref0) = ctx.center.unwrap_or((ctx.lat[m], ctx.lon[m]));
        let mut scan = Scan {
            tpmin0,
            m,
            latref0,
            lonref0,
            p_range: Vec::new(),
            s_range: Vec::new(),
        };
        let mut nps2 = usize::MAX;
        if ctx.legacy {
            let mut tpmin = tpmin0 - 0.5 * (gcarc0 * KM_PER_DEG / vp0) - nrt * ptw;
            let mut tpmax = tpmin0 + (gcarc0 * KM_PER_DEG / vp0) + nrt * ptw;
            let mut tsmin = tpmin0 - 0.5 * (gcarc0 * KM_PER_DEG / vs0) - nrt * stw;
            let mut tsmax = tpmin0 + (gcarc0 * KM_PER_DEG / vs0) + nrt * stw;
            nps2 = 1 + ptrig
                .iter()
                .filter_map(|v| picks::legacy_crossing(v, tpmax))
                .max()
                .unwrap_or(0);
            tpmin = tpmin.max(0.0);
            tsmin = tsmin.max(0.0);
            tpmax = tpmax.min(MAXTIME);
            tsmax = tsmax.min(MAXTIME);
            scan.p_range = ctx
                .picks
                .iter()
                .map(|s| picks::legacy_range(&s.p_time, tpmin, tpmax))
                .collect();
            scan.s_range = ctx
                .picks
                .iter()
                .map(|s| picks::legacy_range(&s.s_time, tsmin, tsmax))
                .collect();
        }
        let nodes: Vec<crate::search::Node> = (0..nnn)
            .into_par_iter()
            .map_init(
                || (Vec::with_capacity(2 * nst), Vec::with_capacity(2 * nst)),
                |(torg, backazimuth), l| ctx.score(l, &scan, torg, backazimuth),
            )
            .collect();
        let b = nodes[best(&nodes, ctx.legacy, ctx.config.std0)];
        let mut removed_any = false;
        if ctx.accepted(&b) {
            out.push(b);
            if drt > 1.0e-5 {
                let node = Point::new(b.lat, b.lon);
                for (k, v) in ptrig.iter_mut().enumerate() {
                    let d = ctx.distance(k, &node);
                    let tp_pre = b.time + ctx.time(Phase::P, k, d, b.dep);
                    let lo = ctx.lower(tp_pre - drt * ptw / 2.0);
                    let hi = ctx.upper(tp_pre + drt * ptw / 2.0);
                    let end = if ctx.legacy { nps2 } else { usize::MAX };
                    if tp_pre.is_finite()
                        && let Some(j) = picks::first_in(v, lo, hi, 0, end, |_| true)
                    {
                        v.remove(j);
                        removed_any = true;
                    }
                }
            }
        } else if b.std > ctx.config.std0 && b.std < INVALID && b.gap <= ctx.config.max_gap {
            spread.push(b.time);
        }
        // the initiating pick: REAL keeps it when the window removal took
        // other picks (legacy)
        if !(ctx.legacy && removed_any) {
            let v = &mut ptrig[m];
            if let Ok(j) = v.binary_search_by(|t| t.total_cmp(&tpmin0)) {
                v.remove(j);
            }
        }
    }
    (out, spread)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: usize, std: f64) -> Node {
        Node {
            lat: 0.0,
            lon: 0.0,
            dep: 0.0,
            time: 0.0,
            n_p: 0,
            n_s: 0,
            std,
            n,
            gap: 0.0,
            n_both: 0,
            weight: 0.0,
        }
    }

    #[test]
    fn best_node_matches_the_exchange_sort() {
        let mut rng = seis_core::rng::Rng::for_stream(7, 0);
        for case in 0..3000 {
            let len = 1 + rng.below(12);
            let nodes: Vec<Node> = (0..len)
                .map(|_| {
                    let std = match rng.below(6) {
                        0 => f64::NAN,
                        1 => 1.0e8,
                        k => k as f64 * 0.1,
                    };
                    node(rng.below(3), std)
                })
                .collect();
            let want = exchange_last(&nodes);
            let got = best(&nodes, true, 0.5);
            let w = &nodes[want];
            let g = &nodes[got];
            // the same node, or one rejected as REAL's would be
            if w.std <= 0.5 || g.std <= 0.5 {
                assert_eq!(got, want, "case {case}: {nodes:?}");
            } else {
                assert_eq!(g.n, w.n, "case {case}");
            }
        }
        // the default mode takes the first of equal nodes
        let nodes = [node(3, 0.2), node(3, 0.2), node(2, 0.1)];
        assert_eq!(best(&nodes, false, 0.5), 0);
        assert_eq!(best(&[node(1, f64::NAN)], false, 0.5), 0);
    }
}
