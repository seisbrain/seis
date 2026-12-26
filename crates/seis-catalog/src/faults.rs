//! The planes that the events of a catalog lie on, and which event is on
//! which, by the method of Sawaki and others (2025).
//!
//! Events are close if their positions are, and if the planes through the
//! events around each of them have the same orientation. The groups of close
//! events are those of [`crate::hdbscan`], and a plane is fitted to each. The
//! steps are those of `clustering.py` and `utils.py` of FaultNVC 0.2.0
//! (BSD-3-Clause, `LICENSE-FAULTNVC`), but for the events far from the others of
//! a group, which are not on its plane here.
//!
//! How sure the planes and their events are is found by trials, as Hennig
//! (2007) does for clusters of any kind: each takes a random half of the
//! events, moves them within their location errors, and starts again.
//!
//! The location errors make a cloud of events thicker, most of all in depth,
//! which turns the plane through it. So their covariance is taken off that of
//! the events of a group before its plane is found.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;
use seis_check::{Result, positive, require, within};
use seis_core::geo::{WGS84_A as A, WGS84_E2 as E2, local_axes};
use seis_core::geom::{Vec3, cross, dot, norm};
use seis_core::neighbors::PointGrid;
use seis_core::rng::Rng;
use seis_core::stats::median_in_place;

use crate::hdbscan;
use crate::planes::{
    CONFIDENCE_LEVEL, Events, Hypocentre, MAX_TRIALS, MIN_FRACTION, MIN_TRIALS, Scatter, axes,
    cone, hypocentres, strike_and_dip,
};

/// The least ratio of the middle to the smallest eigenvalue of the events
/// around one, for these to have a normal.
const MIN_FLATNESS: f64 = 1.25;
/// All events are one plane only if the median of their squared distances from
/// it is no more than this many times the median variance of the events around
/// one across the plane of these. On one fault it is less than 1.
const MAX_THICKNESS: f64 = 2.0;
/// They are one plane, too, if that median is no more than this part of the
/// middle eigenvalue: events without scatter are off the plane by the curvature
/// of the Earth.
const FLAT: f64 = 1e-4;
/// The least density of an event of a plane beside others, as a part of that
/// which half of its events have. On a plane it goes with the square root of the
/// events per area, so the plane ends where these are nine times sparser.
const LEAST_DENSITY: f64 = 1.0 / 3.0;
/// The event of no plane.
const NONE: usize = usize::MAX;

/// Settings of [`fault_planes`].
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// The most events that give the normal at one of them, its own included.
    pub max_neighbors: usize,
    /// The longest distance (m) between an event and these; may be infinite.
    pub max_separation: f64,
    /// The fewest events of a plane, and those that make a place dense.
    pub min_events: usize,
    /// The least ratio of the middle to the smallest eigenvalue of the
    /// covariance of the events of a plane.
    pub min_planarity: f64,
    pub n_trials: usize,
    /// The part of the trials that must find a plane again.
    pub min_plane_fraction: f64,
    pub seed: u64,
    /// Whether the groups and planes are those of FaultNVC, for comparisons:
    /// each group has all events nearer to it than to another, all events are
    /// never one, and the location errors stay in the planes.
    pub as_original: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_neighbors: 50,
            max_separation: f64::INFINITY,
            min_events: 10,
            min_planarity: 5.0,
            n_trials: 200,
            min_plane_fraction: MIN_FRACTION,
            seed: 0,
            as_original: false,
        }
    }
}

impl Params {
    /// Check the values.
    pub fn validate(&self) -> Result<()> {
        let n = self.min_events;
        require("min_events", n, n >= 4, "must be at least 4")?;
        let k = self.max_neighbors;
        require("max_neighbors", k, k >= n, "must be at least min_events")?;
        let far = self.max_separation;
        require("max_separation", far, far > 0.0, "must be positive")?;
        positive("min_planarity", self.min_planarity)?;
        within("n_trials", self.n_trials, MIN_TRIALS, MAX_TRIALS)?;
        let least = self.min_plane_fraction;
        let ok = least > 0.0 && least <= 1.0;
        let rule = "must be above 0 and at most 1";
        require("min_plane_fraction", least, ok, rule).map(drop)
    }
}

/// The result of [`fault_planes`]: values of each plane, the one with the most
/// events first, and of each event in the order given.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FaultPlanes {
    /// The mean of the events (degrees, and m), the centre of a rectangle.
    pub latitude: Vec<f64>,
    pub longitude: Vec<f64>,
    pub depth: Vec<f64>,
    /// Strike and dip (degrees, right-hand rule).
    pub strike: Vec<f64>,
    pub dip: Vec<f64>,
    /// The sides (m) of the rectangle, along the strike and the dip, if the
    /// events fill it evenly: the square root of 12 times their standard
    /// deviation without the location errors (Ouillon and others, 2008).
    pub length: Vec<f64>,
    pub width: Vec<f64>,
    pub n_events: Vec<i64>,
    /// The ratio that `min_planarity` limits.
    pub planarity: Vec<f64>,
    /// The root mean square of the distances (m) of the events from the plane.
    pub thickness: Vec<f64>,
    /// The angle (degrees) about the normal that holds 95
    /// percent of the normals of the trials that found the plane.
    pub normal_uncertainty: Vec<f64>,
    /// The part of the trials that found the plane.
    pub plane_fraction: Vec<f64>,
    /// The plane of each event, -1 for none.
    pub plane_id: Vec<i64>,
    /// The part of these trials in which the event, if drawn, was on it; NaN
    /// for an event on none.
    pub membership: Vec<f64>,
}

/// The settings of one search for planes.
#[derive(Clone, Copy)]
struct Search {
    /// Both as in [`Params`].
    max_neighbors: usize,
    min_events: usize,
    min_planarity: f64,
    /// In km.
    max_separation: f64,
    as_original: bool,
}

impl Search {
    /// The groups of events at these positions (km), each a list of events.
    fn groups(self, at: &[Vec3]) -> Vec<Vec<usize>> {
        let offset = |i: usize, j: usize| [0, 1, 2].map(|k| at[j][k] - at[i][k]);
        let grid = PointGrid::new(at, self.max_separation, None);
        let (mut events, mut features, mut across) = (Vec::new(), Vec::new(), Vec::new());
        // The total variance is that of all events with enough neighbours.
        let mut variance = Scatter::default();
        let mut first = None;
        for (i, position) in at.iter().enumerate() {
            let mut around = Scatter::default();
            for (j, _) in grid
                .nearest(i, |j| norm(&offset(i, j)))
                .take(self.max_neighbors - 1)
            {
                around.add(&offset(i, j));
            }
            if around.count() < self.min_events {
                continue;
            }
            match first {
                None => first = Some(i),
                Some(first) => variance.add(&offset(first, i)),
            }
            let (normal, small, middle) = around.plane();
            if middle > 0.0 && middle >= MIN_FLATNESS * small {
                events.push(i);
                features.push((*position, normal));
                across.push(small);
            }
        }
        let scale = variance.total().sqrt().max(f64::MIN_POSITIVE);
        for (position, _) in &mut features {
            *position = position.map(|x| x / scale);
        }
        let square = |i: usize, j: usize| {
            let ((x, n), (y, m)) = (&features[i], &features[j]);
            let d = [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
            dot(&d, &d) + 2.0 * (1.0 - dot(n, m).abs()).max(0.0)
        };
        // All events are one plane if they are flat, and as close to it as the
        // events around one are to theirs: two faults that cross are not.
        let is_one = |group: &[usize]| {
            let mut across: Vec<f64> = group.iter().map(|&k| across[k]).collect();
            let group: Vec<usize> = group.iter().map(|&k| events[k]).collect();
            let scatter = scatter(at, &group);
            let ((normal, small, middle), mean) = (scatter.plane(), scatter.mean());
            let from_plane = |&i: &usize| dot(&offset(group[0], i), &normal) - dot(&mean, &normal);
            let mut off: Vec<f64> = group.iter().map(|i| from_plane(i).powi(2)).collect();
            let most = (MAX_THICKNESS * median_in_place(&mut across)).max(FLAT * middle);
            !self.as_original
                && middle > self.min_planarity * small
                && median_in_place(&mut off) <= most
        };
        let least = if self.as_original { 0.0 } else { LEAST_DENSITY };
        let mut groups = hdbscan::clusters(events.len(), self.min_events, least, square, is_one);
        for i in groups.iter_mut().flatten() {
            *i = events[*i];
        }
        groups
    }

    /// The covariance that the location errors of these events add to that of
    /// their positions, which have the errors `times` times.
    fn errors<'a>(self, events: impl Iterator<Item = &'a Hypocentre>, times: f64) -> [Vec3; 3] {
        let events: Vec<_> = events.collect();
        let times = if self.as_original { 0.0 } else { times };
        let of = |a: usize, b: usize| {
            let errors = events.iter().flat_map(|event| &event.errors);
            times * errors.map(|x| x[a] * x[b]).sum::<f64>() / events.len() as f64
        };
        [0, 1, 2].map(|a| [0, 1, 2].map(|b| of(a, b)))
    }
}

/// `x^T matrix y`.
fn product(x: &Vec3, matrix: &[Vec3; 3], y: &Vec3) -> f64 {
    dot(x, &matrix.each_ref().map(|row| dot(row, y)))
}

/// What the location errors have added to the covariance `located` of events:
/// all of `errors`, or as much as leaves no variance below 0. So errors that
/// are all too large by the same factor don't turn a thin plane.
fn added(located: &[Vec3; 3], errors: &[Vec3; 3]) -> [Vec3; 3] {
    // The most that the errors have of the variance in any direction.
    let (values, vectors) = axes(located);
    let unit = [0, 1, 2].map(|k| {
        // (Events exactly on a plane have a variance of 0 across it.)
        let deviation = values[k].max(f64::EPSILON * values[2]).sqrt();
        vectors[k].map(|x| x / deviation)
    });
    let scaled = unit.map(|x| unit.map(|y| product(&x, errors, &y)));
    let part = 1.0 / axes(&scaled).0[2].max(1.0);
    errors.map(|row| row.map(|x| part * x))
}

/// The matrix `a - b`.
fn less(a: &[Vec3; 3], b: &[Vec3; 3]) -> [Vec3; 3] {
    [0, 1, 2].map(|i| [0, 1, 2].map(|k| a[i][k] - b[i][k]))
}

/// The scatter of the events of a group about the first.
fn scatter(at: &[Vec3], group: &[usize]) -> Scatter {
    let mut scatter = Scatter::default();
    for &i in &group[1..] {
        scatter.add(&[0, 1, 2].map(|k| at[i][k] - at[group[0]][k]));
    }
    scatter
}

/// Latitude, longitude (degrees) and depth (km) of a position, by Bowring's
/// formula (1976), good to a few millimetres at any depth of an earthquake.
fn geographic([x, y, z]: Vec3) -> [f64; 3] {
    let (b, from_axis) = (A * (1.0 - E2).sqrt(), x.hypot(y));
    let (sin, cos) = (z * A).atan2(from_axis * b).sin_cos();
    let latitude = (z + E2 / (1.0 - E2) * b * sin.powi(3)).atan2(from_axis - E2 * A * cos.powi(3));
    let (sin, cos) = latitude.sin_cos();
    let height = from_axis * cos + z * sin - A * (1.0 - E2 * sin * sin).sqrt();
    [latitude.to_degrees(), y.atan2(x).to_degrees(), -height]
}

/// How many trials that found the plane of an event have drawn the event, and
/// had it on the plane.
type Counts = [AtomicU32; 2];

/// The planes that a trial finds again, and their normals in it. `plane_of`
/// has the plane of each event, of `n_planes`.
fn trial(
    catalog: &[Hypocentre],
    plane_of: &[usize],
    n_planes: usize,
    search: Search,
    rng: &mut Rng,
    counts: &[Counts],
) -> Vec<(usize, Vec3)> {
    let n = catalog.len();
    let mut rows: Vec<usize> = (0..n).collect();
    for i in 0..n / 2 {
        rows.swap(i, i + rng.below(n - i));
    }
    rows.truncate(n / 2);
    rows.sort_unstable();
    let at: Vec<Vec3> = rows.iter().map(|&i| catalog[i].moved(rng)).collect();
    // Half the events are as dense as all are with half the neighbours.
    let groups = search.groups(&at);
    let mut size = vec![0; n_planes];
    for &i in &rows {
        if plane_of[i] != NONE {
            size[plane_of[i]] += 1;
        }
    }
    let mut group_of = vec![NONE; rows.len()];
    let mut found = vec![NONE; n_planes];
    let mut normals = Vec::new();
    for (g, group) in groups.iter().enumerate() {
        let mut shared = vec![0; n_planes];
        for &k in group {
            group_of[k] = g;
            if plane_of[rows[k]] != NONE {
                shared[plane_of[rows[k]]] += 1;
            }
        }
        // More than half of the events of both are in both. That holds for
        // one plane and one group at most.
        let same = |p: &usize| 2 * shared[*p] > size[*p] + group.len() - shared[*p];
        if let Some(p) = (0..n_planes).find(same) {
            found[p] = g;
            // (The catalog has the errors once, and the trial adds them again.)
            let errors = search.errors(group.iter().map(|&k| &catalog[rows[k]]), 2.0);
            let located = scatter(&at, group).covariance();
            let shape = less(&located, &added(&located, &errors));
            normals.push((p, axes(&shape).1[0]));
        }
    }
    for (&i, &group) in rows.iter().zip(&group_of) {
        if plane_of[i] != NONE && found[plane_of[i]] != NONE {
            let member = u32::from(group == found[plane_of[i]]);
            counts[i][0].fetch_add(1, Relaxed);
            counts[i][1].fetch_add(member, Relaxed);
        }
    }
    normals
}

/// The planes that events lie on, and the events of each.
///
/// The normal at each event is that of the plane through the `max_neighbors`
/// nearest events, up to `max_separation` from it. Two events are apart by
/// `sqrt(d^2 + 2 (1 - |cos a|))`, where `d` is their distance over the total
/// standard deviation of the positions, and `a` the angle between their
/// normals. The clusters in these distances of which the events are flat enough
/// (`min_planarity`) are planes, if at least `min_plane_fraction` of the trials
/// find them again: a group with more than half of the events of both in common.
/// An event of less than a third of the density that half of a cluster has is
/// not of it. All events that are dense enough can be one cluster, too.
///
/// The plane of a cluster is that of the covariance of its events less the mean
/// covariance of their location errors. Clusters that are no longer or no wider
/// than their errors make them, such as events along a line, are no planes.
///
/// The order of the events doesn't matter, but for those of the same place and
/// time.
pub fn fault_planes(events: &Events, params: &Params) -> Result<FaultPlanes> {
    params.validate()?;
    // The random numbers are drawn for the events in an order that is made
    // from their values, or the rows of a catalog would decide on planes that
    // about `min_plane_fraction` of the trials find.
    let mut catalog: Vec<_> = hypocentres(events)?.into_iter().enumerate().collect();
    let columns = [
        events.latitude,
        events.longitude,
        events.depth,
        events.time,
        events.major_error,
        events.minor_error,
        events.error_azimuth,
        events.depth_error,
    ];
    catalog.sort_by(|(i, _), (j, _)| {
        let of = |row: usize| columns.iter().map(move |column| column[row]);
        of(*i).zip(of(*j)).fold(Ordering::Equal, |order, (a, b)| {
            order.then_with(|| a.total_cmp(&b))
        })
    });
    let (rows, catalog): (Vec<usize>, Vec<Hypocentre>) = catalog.into_iter().unzip();
    let at: Vec<Vec3> = catalog.iter().map(|e| e.position).collect();
    let search = Search {
        max_neighbors: params.max_neighbors,
        min_events: params.min_events,
        min_planarity: params.min_planarity,
        max_separation: params.max_separation / 1000.0,
        as_original: params.as_original,
    };
    let plane = |mut group: Vec<usize>| {
        group.sort_unstable();
        let scatter = scatter(&at, &group);
        let located = scatter.covariance();
        let errors = search.errors(group.iter().map(|&i| &catalog[i]), 1.0);
        let added = added(&located, &errors);
        let (_, small, middle) = scatter.plane();
        let ([rest, ..], [normal, sides @ ..]) = axes(&less(&located, &added));
        // Events along a line are spread to its sides by their errors only. (If
        // that is farther than the line is long, their axis is the longest.)
        let wide = |x: &Vec3| product(x, &located, x) > 2.0 * product(x, &errors, x);
        let is_plane = middle > params.min_planarity * small && sides.iter().all(wide);
        is_plane.then_some((group, scatter, added, middle / small, rest, normal))
    };
    let mut flat: Vec<_> = search.groups(&at).into_iter().filter_map(plane).collect();
    flat.sort_by_key(|(group, ..)| (std::cmp::Reverse(group.len()), group[0]));
    let mut plane_of = vec![NONE; catalog.len()];
    for (p, (group, ..)) in flat.iter().enumerate() {
        for &i in group {
            plane_of[i] = p;
        }
    }
    let half = Search {
        max_neighbors: search.max_neighbors.div_ceil(2),
        min_events: search.min_events.div_ceil(2),
        ..search
    };
    // (Nothing is drawn where there is nothing to find.)
    let n_trials = if flat.is_empty() { 0 } else { params.n_trials };
    let counts: Vec<Counts> = catalog.iter().map(|_| Counts::default()).collect();
    let found: Vec<(usize, Vec3)> = (0..n_trials)
        .into_par_iter()
        .flat_map_iter(|t| {
            let mut rng = Rng::for_stream(params.seed, t as u64);
            trial(&catalog, &plane_of, flat.len(), half, &mut rng, &counts)
        })
        .collect();
    let mut normals = vec![Vec::new(); flat.len()];
    for (p, normal) in found {
        normals[p].push(normal);
    }
    let mut out = FaultPlanes {
        plane_id: vec![-1; catalog.len()],
        membership: vec![f64::NAN; catalog.len()],
        ..FaultPlanes::default()
    };
    for ((group, scatter, added, planarity, rest, normal), normals) in flat.iter().zip(&normals) {
        let fraction = normals.len() as f64 / params.n_trials as f64;
        if fraction < params.min_plane_fraction {
            continue;
        }
        for &i in group {
            out.plane_id[rows[i]] = out.strike.len() as i64;
            let [drawn, member] = counts[i].each_ref().map(|n| f64::from(n.load(Relaxed)));
            out.membership[rows[i]] = member / drawn;
        }
        let mean = scatter.mean();
        let mean = [0, 1, 2].map(|k| at[group[0]][k] + mean[k]);
        let [latitude, longitude, depth] = geographic(mean);
        let local = local_axes(latitude, longitude);
        let [strike, dip] = strike_and_dip(normal, &local);
        let (sin, cos) = strike.to_radians().sin_cos();
        let along = [0, 1, 2].map(|k| sin * local[0][k] + cos * local[1][k]);
        let down = cross(&along, normal);
        let of_errors = |direction: &Vec3| product(direction, added, direction);
        let side = |direction: &Vec3| {
            let of = |&i: &usize| dot(&[0, 1, 2].map(|k| at[i][k] - mean[k]), direction);
            let square: f64 = group.iter().map(|i| of(i).powi(2)).sum();
            let located = 12.0 * square / (group.len() - 1) as f64;
            // (Rounding can leave a variance of 0 below it.)
            (located - 12.0 * of_errors(direction)).max(0.0).sqrt()
        };
        out.latitude.push(latitude);
        out.longitude.push(longitude);
        out.depth.push(1000.0 * depth);
        out.strike.push(strike);
        out.dip.push(dip);
        out.length.push(1000.0 * side(&along));
        out.width.push(1000.0 * side(&down));
        out.n_events.push(group.len() as i64);
        out.planarity.push(*planarity);
        let located = (rest + of_errors(normal)).max(0.0);
        let mean_square = located * (1.0 - 1.0 / group.len() as f64);
        out.thickness.push(1000.0 * mean_square.sqrt());
        out.normal_uncertainty
            .push(cone(normals.iter().copied(), normal, CONFIDENCE_LEVEL));
        out.plane_fraction.push(fraction);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planes::tests::{Catalog, angle};
    use seis_core::geom::sdr_to_vectors;
    use seis_testsupport::on_threads;

    /// Strike, dip and centre (m to the north, to the east and down) of
    /// three faults.
    const FAULTS: [([f64; 2], Vec3); 3] = [
        ([20.0, 85.0], [0.0, 0.0, 0.0]),
        ([110.0, 50.0], [900.0, 1300.0, 200.0]),
        ([250.0, 15.0], [-1300.0, -700.0, 600.0]),
    ];
    const HALF: f64 = 600.0;
    const SIGMA: f64 = 10.0;

    /// `n` events on each of the faults and `scattered` ones anywhere among
    /// them, observed with errors, and the fault of each.
    fn events(n: usize, scattered: usize, seed: u64) -> (Vec<Vec3>, Vec<usize>) {
        let mut rng = Rng::for_stream(seed, 0);
        let (mut at, mut of) = (Vec::new(), Vec::new());
        for (f, ([strike, dip], centre)) in FAULTS.iter().enumerate() {
            let along = |rake: f64| sdr_to_vectors(*strike, *dip, rake).1;
            let (u, v) = (along(0.0), along(90.0));
            for _ in 0..n {
                let mut within = || HALF * (rng.uniform() * 2.0 - 1.0);
                let (a, b) = (within(), within());
                at.push([0, 1, 2].map(|k| centre[k] + a * u[k] + b * v[k]));
                of.push(f);
            }
        }
        for _ in 0..scattered {
            at.push([0; 3].map(|_| 2000.0 * (rng.uniform() * 2.0 - 1.0)));
            of.push(NONE);
        }
        for x in &mut at {
            for (k, x) in x.iter_mut().enumerate() {
                *x += rng.normal() * SIGMA * [1.0, 1.0, 2.0][k];
            }
        }
        (at, of)
    }

    fn params() -> Params {
        Params {
            max_neighbors: 30,
            n_trials: 40,
            ..Params::default()
        }
    }

    /// The angle (degrees) between a plane found and a fault.
    fn off(planes: &FaultPlanes, p: usize, fault: [f64; 2]) -> f64 {
        angle(fault, [planes.strike[p], planes.dip[p]])
    }

    /// The fault that most events of a plane are on, and how many are.
    fn fault(planes: &FaultPlanes, p: usize, of: &[usize]) -> (usize, usize) {
        let on = |f: usize| {
            let both = |(plane, fault): (&i64, &usize)| *plane == p as i64 && *fault == f;
            planes.plane_id.iter().zip(of).filter(|x| both(*x)).count()
        };
        (0..3).map(|f| (f, on(f))).max_by_key(|x| x.1).unwrap()
    }

    /// Faults come back as they were made, anywhere on the Earth.
    #[test]
    fn known_faults() {
        let (at, of) = events(100, 0, 0);
        for place in [[37.0, 7.4], [-20.0, 180.0], [0.0, -90.0], [-80.0, 540.0]] {
            let catalog = Catalog::new(&at, place, SIGMA);
            let planes = fault_planes(&catalog.events(), &params()).unwrap();
            assert_eq!(planes.strike.len(), 3, "{place:?}");
            assert!(planes.n_events.is_sorted_by(|a, b| a >= b));
            let mut seen = Vec::new();
            for p in 0..3 {
                let (f, right) = fault(&planes, p, &of);
                seen.push(f);
                let on = planes.plane_id.iter().filter(|x| **x == p as i64);
                assert_eq!(planes.n_events[p] as usize, on.count());
                let size = planes.n_events[p] as usize;
                assert!(right == size && size >= 97, "{right} of {size}");
                let (truth, centre) = FAULTS[f];
                assert!(off(&planes, p, truth) < 1.0);
                assert!(planes.normal_uncertainty[p] < 5.0 && planes.planarity[p] > 100.0);
                for side in [planes.length[p], planes.width[p]] {
                    assert!((1100.0..1300.0).contains(&side), "{side}");
                }
                let middle = Catalog::new(&[centre], place, 0.0).0;
                let north = (planes.latitude[p] - middle[1][0]).to_radians() * 6.37e6;
                let east = (planes.longitude[p] - middle[2][0] + 180.0).rem_euclid(360.0) - 180.0;
                let east = east.to_radians() * 6.37e6 * place[0].to_radians().cos();
                let away = norm(&[north, east, planes.depth[p] - middle[3][0]]);
                assert!(away < 60.0, "{away}");
            }
            seen.sort_unstable();
            assert_eq!(seen, [0, 1, 2]);
        }
    }

    /// The cone holds the true normal at least as often as it says, and the
    /// surer an event is on a plane, the more often it is.
    #[test]
    fn as_sure_as_it_says() {
        let (mut found, mut held) = (0, 0);
        let mut sure = [[0usize; 2]; 2];
        for seed in 0..12 {
            let (at, of) = events(60, 20, seed);
            let catalog = Catalog::new(&at, [46.0, 7.4], SIGMA);
            let planes = fault_planes(&catalog.events(), &params()).unwrap();
            for p in 0..planes.strike.len() {
                let (f, _) = fault(&planes, p, &of);
                found += 1;
                held += usize::from(off(&planes, p, FAULTS[f].0) <= planes.normal_uncertainty[p]);
                for i in (0..of.len()).filter(|&i| planes.plane_id[i] == p as i64) {
                    let class = &mut sure[usize::from(planes.membership[i] >= 0.95)];
                    class[0] += 1;
                    class[1] += usize::from(of[i] == f);
                }
            }
        }
        assert!(found >= 24, "{found}");
        assert!(held as f64 >= 0.95 * found as f64, "{held} of {found}");
        let [unsure, sure] = sure.map(|[n, right]| right as f64 / n as f64);
        assert!(sure > 0.95 && unsure < 0.9, "{sure} {unsure}");
    }

    /// A cloud, a line and a single place have no plane.
    #[test]
    fn no_planes() {
        let mut rng = Rng::new(1);
        let mut draw = |scale: Vec3| -> Vec<Vec3> {
            (0..150)
                .map(|_| scale.map(|x| x * (rng.uniform() - 0.5) + SIGMA * rng.normal()))
                .collect()
        };
        for at in [draw([2000.0; 3]), draw([2000.0, 0.0, 0.0]), draw([0.0; 3])] {
            let catalog = Catalog::new(&at, [46.0, 7.4], SIGMA);
            let planes = fault_planes(&catalog.events(), &params()).unwrap();
            assert!(planes.strike.is_empty());
            assert!(planes.plane_id.iter().all(|x| *x == -1));
            assert!(planes.membership.iter().all(|x| x.is_nan()));
        }
        let same = Catalog::new(&[[1.0; 3]; 40], [46.0, 7.4], 0.0);
        assert!(
            fault_planes(&same.events(), &params())
                .unwrap()
                .strike
                .is_empty()
        );
    }

    /// The errors of a flat cloud come off whole. Stated too large, they come
    /// off as far as they can be there, and don't turn it.
    #[test]
    fn errors_come_off() {
        let (normal, along) = sdr_to_vectors(30.0, 60.0, 0.0);
        let down = cross(&normal, &along);
        let sum = |parts: [(f64, Vec3); 3]| {
            let of = |a: usize, b: usize| parts.iter().map(|(v, x)| v * x[a] * x[b]).sum::<f64>();
            [0, 1, 2].map(|a| [0, 1, 2].map(|b| of(a, b)))
        };
        let (north, east, up) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let errors = |times: f64| sum([(times, north), (2.0 * times, east), (30.0 * times, up)]);
        for (across, stated) in [(0.0, 1.0), (3.0, 1.0), (0.0, 0.0), (0.0, 4.0)] {
            let cloud = sum([(across, normal), (50.0, down), (200.0, along)]);
            let there = errors(f64::min(stated, 1.0));
            let located = [0, 1, 2].map(|a| [0, 1, 2].map(|b| cloud[a][b] + there[a][b]));
            let left = less(&located, &added(&located, &errors(stated)));
            for (x, truth) in left.as_flattened().iter().zip(cloud.as_flattened()) {
                assert!((x - truth).abs() < 1e-9, "{across} {stated}: {left:?}");
            }
        }
    }

    /// Without location errors nothing is taken off: the planes are those of
    /// the positions as they are, to the last bit.
    #[test]
    fn nothing_comes_off_without_errors() {
        let (mut offsets, _) = events(100, 30, 2);
        // (From south to north, the order in which the events are taken.)
        offsets.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let catalog = Catalog::new(&offsets, [46.0, 7.4], 0.0);
        let planes = fault_planes(&catalog.events(), &params()).unwrap();
        assert_eq!(planes.strike.len(), 3);
        let at = hypocentres(&catalog.events()).unwrap();
        let at: Vec<Vec3> = at.iter().map(|event| event.position).collect();
        for p in 0..3 {
            let on = |i: &usize| planes.plane_id[*i] == p as i64;
            let group: Vec<usize> = (0..at.len()).filter(on).collect();
            let scatter = scatter(&at, &group);
            let (normal, small, middle) = scatter.plane();
            let local = local_axes(planes.latitude[p], planes.longitude[p]);
            let angles = strike_and_dip(&normal, &local);
            assert_eq!([planes.strike[p], planes.dip[p]], angles);
            assert_eq!(planes.planarity[p], middle / small);
            let mean_square = small * (1.0 - 1.0 / group.len() as f64);
            assert_eq!(planes.thickness[p], 1000.0 * mean_square.sqrt());
        }
    }

    /// Events exactly on a vertical plane, whose errors are along it, are not
    /// off it by the rounding of their variance across it.
    #[test]
    fn errors_along_a_plane_only() {
        for seed in 0..20 {
            let mut rng = Rng::for_stream(seed, 0);
            let mut within = || HALF * (rng.uniform() * 2.0 - 1.0);
            let offsets: Vec<Vec3> = (0..50).map(|_| [within(), 0.0, within()]).collect();
            let mut catalog = Catalog::new(&offsets, [46.0, 7.4], 0.0);
            catalog.0[7].fill(SIGMA);
            let planes = fault_planes(&catalog.events(), &params()).unwrap();
            assert_eq!(planes.dip.len(), 1);
            let thickness = planes.thickness[0];
            assert!((0.0..1e-3).contains(&thickness), "{seed}: {thickness}");
        }
    }

    /// Neither the order of the events nor the threads change the planes; the
    /// trials are those of the seed.
    #[test]
    fn order_threads_and_seeds() {
        let (mut at, _) = events(100, 30, 1);
        let run = |at: &[Vec3], params: &Params| {
            let catalog = Catalog::new(at, [46.0, 7.4], SIGMA);
            fault_planes(&catalog.events(), params).unwrap()
        };
        let planes = run(&at, &params());
        let alone = on_threads(1, || run(&at, &params()));
        assert_eq!(format!("{alone:?}"), format!("{planes:?}")); // (NaN is NaN)
        let other = run(
            &at,
            &Params {
                seed: 1,
                ..params()
            },
        );
        assert_eq!(other.strike, planes.strike);
        assert_ne!(other.normal_uncertainty, planes.normal_uncertainty);
        at.reverse();
        let mut back = run(&at, &params());
        back.plane_id.reverse();
        back.membership.reverse();
        assert_eq!(format!("{back:?}"), format!("{planes:?}"));
    }

    /// `min_events` that lie on a fault are enough, alone in the catalog.
    #[test]
    fn the_smallest_fault() {
        let mut rng = Rng::new(3);
        let flat: Vec<Vec3> = (0..12)
            .map(|_| [200.0 * rng.uniform(), 200.0 * rng.uniform(), 0.0])
            .collect();
        for (n, planes) in [(9, 0), (10, 1), (11, 1), (12, 1)] {
            let catalog = Catalog::new(&flat[..n], [46.0, 7.4], 0.0);
            let found = fault_planes(&catalog.events(), &Params::default()).unwrap();
            assert_eq!(found.strike.len(), planes, "{n} events");
        }
    }

    /// Events farther than `max_separation` are no neighbours.
    #[test]
    fn a_longest_distance() {
        let (at, _) = events(100, 0, 0);
        let catalog = Catalog::new(&at, [46.0, 7.4], SIGMA);
        for (max_separation, n) in [(5.0, 0), (400.0, 3)] {
            let params = Params {
                max_separation,
                ..params()
            };
            let planes = fault_planes(&catalog.events(), &params).unwrap();
            assert_eq!(planes.strike.len(), n);
        }
    }

    #[test]
    fn geographic_round_trip() {
        let at = [[0.0, 0.0, -4000.0], [100.0, 5.0, 20.0], [0.0, 0.0, 6e5]];
        for place in [[89.9, 10.0], [46.0, -179.0], [0.0, 0.0], [-33.0, 120.0]] {
            let catalog = Catalog::new(&at, place, 0.0);
            for (i, event) in hypocentres(&catalog.events()).unwrap().iter().enumerate() {
                let [latitude, longitude, depth] = geographic(event.position);
                assert!((latitude - catalog.0[1][i]).abs() < 5e-8); // (6 mm)
                assert!((longitude - catalog.0[2][i]).abs() < 1e-8);
                assert!((depth - catalog.0[3][i] / 1000.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn bad_input() {
        let (at, _) = events(9, 0, 0);
        let catalog = Catalog::new(&at, [46.0, 7.4], SIGMA);
        let ok = Params::default;
        for (name, params) in [
            (
                "min_events",
                Params {
                    min_events: 3,
                    ..ok()
                },
            ),
            (
                "max_neighbors",
                Params {
                    max_neighbors: 9,
                    ..ok()
                },
            ),
            (
                "max_separation",
                Params {
                    max_separation: 0.0,
                    ..ok()
                },
            ),
            (
                "max_separation",
                Params {
                    max_separation: f64::NAN,
                    ..ok()
                },
            ),
            (
                "min_planarity",
                Params {
                    min_planarity: 0.0,
                    ..ok()
                },
            ),
            (
                "n_trials",
                Params {
                    n_trials: MIN_TRIALS - 1,
                    ..ok()
                },
            ),
            (
                "min_plane_fraction",
                Params {
                    min_plane_fraction: 0.0,
                    ..ok()
                },
            ),
            (
                "min_plane_fraction",
                Params {
                    min_plane_fraction: 1.01,
                    ..ok()
                },
            ),
        ] {
            let error = fault_planes(&catalog.events(), &params).unwrap_err();
            assert!(error.to_string().starts_with(name), "{name}");
        }
        let mut bad = catalog.clone();
        bad.0[1][2] = 91.0;
        assert!(fault_planes(&bad.events(), &ok()).is_err());
        let none = Catalog(std::array::from_fn(|_| Vec::new()));
        let planes = fault_planes(&none.events(), &ok()).unwrap();
        assert_eq!(planes, FaultPlanes::default());
    }
}
