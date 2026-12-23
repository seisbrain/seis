//! A plane through the events around each event of a catalog, by the method of
//! Truttmann, Diehl and Herwegh (2023).
//!
//! Every sample moves all events at random within their location errors and
//! fits a plane to the neighbours of each one. An event has a plane if most
//! samples gave one. The rules are those of `fault_network.py` of
//! hypo_fault_imaging 0.1.1 (Sandro Truttmann, GPL-3.0).

use rayon::prelude::*;
use seis_check::{Result, all_finite, each, positive, require, require_len, within};
use seis_core::geo::{unit_vector, wrap360};
use seis_core::geom::{Vec3, cross, dot, mean_axis, norm, symmetric_eigen3};
use seis_core::neighbors::PointGrid;
use seis_core::rng::Rng;

/// The part of the samples that must give an event a plane.
pub(crate) const MIN_FRACTION: f64 = 0.8;
/// Most planes of samples held at a time (32 bytes each). A large catalog
/// takes its turn in blocks of events.
const MAX_HELD: usize = 10 << 20;
/// The equatorial radius (km) and squared eccentricity of WGS84.
pub(crate) const A: f64 = 6378.137;
pub(crate) const E2: f64 = 6.694_379_990_14e-3;
/// Where a sample gave no plane.
const NO_PLANE: [f64; 4] = [f64::NAN; 4];

/// The events of a catalog, one value per event in any order.
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    /// Origin times (s) after any instant; read with a longest time
    /// difference only.
    pub time: &'a [f64],
    /// Latitudes and longitudes (degrees, WGS84), and depths (m).
    pub latitude: &'a [f64],
    pub longitude: &'a [f64],
    pub depth: &'a [f64],
    /// The ellipse of one standard deviation of the epicentre: its semi-axes
    /// (m), and the azimuth (degrees) of the first.
    pub major_error: &'a [f64],
    pub minor_error: &'a [f64],
    pub error_azimuth: &'a [f64],
    /// One standard deviation of the depth (m).
    pub depth_error: &'a [f64],
}

/// Settings of [`event_planes`].
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// The longest time (s) between an event and its neighbours; infinite
    /// for no limit.
    pub max_time_difference: f64,
    /// The fewest events of a plane, the one in the middle included: at least
    /// 4, as any three are on one.
    pub min_events: usize,
    /// The least ratio of the middle to the smallest eigenvalue of the
    /// covariance of the events of a plane.
    pub min_planarity: f64,
    pub n_samples: usize,
    pub seed: u64,
    /// The percentage of the normals that the cone about their mean holds.
    pub confidence_level: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_time_difference: f64::INFINITY,
            min_events: 8,
            min_planarity: 5.0,
            n_samples: 1000,
            seed: 0,
            confidence_level: 95.0,
        }
    }
}

impl Params {
    /// Check the values, and the `max_distance` (m) that goes with them.
    pub fn validate(&self, max_distance: f64) -> Result<()> {
        let ok = max_distance > 0.0;
        require("max_separation", max_distance, ok, "must be positive")?;
        let time = self.max_time_difference;
        require(
            "max_time_difference",
            time,
            time >= 0.0,
            "must not be negative",
        )?;
        let n = self.min_events;
        require("min_events", n, n >= 4, "must be at least 4")?;
        positive("min_planarity", self.min_planarity)?;
        within("n_trials", self.n_samples, 1, 1_000_000)?;
        within("confidence_level", self.confidence_level, 1.0, 100.0).map(drop)
    }
}

/// The result of [`event_planes`], in the order of the events given. An event
/// without a plane has NaN, but for `n_events` and `plane_fraction`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventPlanes {
    /// Strike and dip (degrees, right-hand rule) of the mean plane.
    pub strike: Vec<f64>,
    pub dip: Vec<f64>,
    /// The angle (degrees) about the mean normal that holds
    /// `confidence_level` percent of the normals of the samples.
    pub normal_uncertainty: Vec<f64>,
    /// The median over the samples of the ratio that `min_planarity` limits.
    pub planarity: Vec<f64>,
    /// Events within reach at the positions given, its own included.
    pub n_events: Vec<i64>,
    /// The part of the samples that gave a plane.
    pub plane_fraction: Vec<f64>,
}

/// An event in Earth-centred coordinates (km).
pub(crate) struct Hypocentre {
    pub(crate) position: Vec3,
    /// One standard deviation along each axis of the location error.
    errors: [Vec3; 3],
    /// Unit vectors to the east, to the north and up.
    local: [Vec3; 3],
}

impl Hypocentre {
    /// The position after a random location error.
    pub(crate) fn moved(&self, rng: &mut Rng) -> Vec3 {
        let mut position = self.position;
        for error in &self.errors {
            let x = rng.normal();
            for k in 0..3 {
                position[k] += x * error[k];
            }
        }
        position
    }
}

/// Unit vectors to the east, to the north and up at a latitude and a
/// longitude (degrees).
pub(crate) fn local_axes(latitude: f64, longitude: f64) -> [Vec3; 3] {
    let (sin_lat, cos_lat) = latitude.to_radians().sin_cos();
    let (sin_lon, cos_lon) = longitude.to_radians().sin_cos();
    [
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        unit_vector(latitude, longitude),
    ]
}

pub(crate) fn hypocentres(events: &Events) -> Result<Vec<Hypocentre>> {
    let columns = [
        ("latitude", events.latitude),
        ("longitude", events.longitude),
        ("depth", events.depth),
        ("error_azimuth", events.error_azimuth),
        ("major_error", events.major_error),
        ("minor_error", events.minor_error),
        ("depth_error", events.depth_error),
    ];
    for (k, (name, values)) in columns.into_iter().enumerate() {
        require_len(name, values.len(), events.time.len())?;
        all_finite(name, values)?;
        // (The last three are lengths.)
        each(name, values, "must not be negative", |x| k < 4 || *x >= 0.0)?;
    }
    each("latitude", events.latitude, "must be from -90 to 90", |x| {
        x.abs() <= 90.0
    })?;
    let hypocentre = |i: usize| {
        let [east, north, up] = local_axes(events.latitude[i], events.longitude[i]);
        let sin_lat = up[2];
        let radius = A / (1.0 - E2 * sin_lat * sin_lat).sqrt();
        let mut position = up.map(|x| (radius - events.depth[i] / 1000.0) * x);
        position[2] -= E2 * radius * sin_lat;
        let azimuth = events.error_azimuth[i].to_radians();
        let (sin, cos) = azimuth.sin_cos();
        let horizontal = |length: f64, e: f64, n: f64| {
            [0, 1, 2].map(|k| length / 1000.0 * (e * east[k] + n * north[k]))
        };
        let errors = [
            horizontal(events.major_error[i], sin, cos),
            horizontal(events.minor_error[i], cos, -sin),
            up.map(|x| events.depth_error[i] / 1000.0 * x),
        ];
        Hypocentre {
            position,
            errors,
            local: [east, north, up],
        }
    };
    Ok((0..events.time.len()).map(hypocentre).collect())
}

/// The scatter of points about their mean, from the offsets of all but one
/// from that one.
#[derive(Default)]
pub(crate) struct Scatter {
    others: usize,
    sum: Vec3,
    products: [[f64; 3]; 3],
}

impl Scatter {
    pub(crate) fn add(&mut self, d: &Vec3) {
        self.others += 1;
        for a in 0..3 {
            self.sum[a] += d[a];
            for b in 0..3 {
                self.products[a][b] += d[a] * d[b];
            }
        }
    }

    /// The number of points.
    pub(crate) fn count(&self) -> usize {
        self.others + 1
    }

    /// The offset of their mean.
    pub(crate) fn mean(&self) -> Vec3 {
        self.sum.map(|x| x / self.count() as f64)
    }

    /// The sum of their variances along the axes, about the mean and over the
    /// number of points.
    pub(crate) fn total(&self) -> f64 {
        let square: f64 = (0..3).map(|k| self.products[k][k]).sum();
        let mean = self.mean();
        square / self.count() as f64 - dot(&mean, &mean)
    }

    /// The unit normal of the plane that fits the points best, and the
    /// smallest and the middle eigenvalue of their covariance.
    pub(crate) fn plane(&self) -> (Vec3, f64, f64) {
        let m = self.count() as f64;
        let covariance =
            |a: usize, b: usize| (self.products[a][b] - self.sum[a] * self.sum[b] / m) / (m - 1.0);
        let (values, vectors) =
            symmetric_eigen3([0, 1, 2].map(|a| [0, 1, 2].map(|b| covariance(a, b))));
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        let [small, middle, _] = order.map(|k| values[k].max(0.0));
        ([0, 1, 2].map(|k| vectors[k][order[0]]), small, middle)
    }
}

/// The search for planes among positions (km) of the events.
struct Search<'a> {
    time: &'a [f64],
    params: &'a Params,
    max_distance: f64,
    max_time_difference: f64,
    /// The square of the mean location error (km^2). Events whose middle
    /// eigenvalue is no larger may as well be on a line.
    min_eigenvalue: f64,
}

impl Search<'_> {
    /// The events within reach of event `i`, its own included.
    fn neighborhood(&self, at: &[Vec3], grid: &PointGrid, i: usize) -> Scatter {
        let offset = |j: usize| [0, 1, 2].map(|k| at[j][k] - at[i][k]);
        let mut events = Scatter::default();
        let add = |j: usize, _| {
            // (Without a limit, times may be NaN.)
            if (self.time[j] - self.time[i]).abs() > self.max_time_difference {
                return;
            }
            events.add(&offset(j));
        };
        grid.within(i, |j| norm(&offset(j)), add);
        events
    }

    /// The normal and the planarity of the plane at event `i`, or [`NO_PLANE`].
    fn plane(&self, at: &[Vec3], grid: &PointGrid, i: usize) -> [f64; 4] {
        let events = self.neighborhood(at, grid, i);
        if events.count() < self.params.min_events {
            return NO_PLANE;
        }
        let ([x, y, z], small, middle) = events.plane();
        let found = middle > self.min_eigenvalue && middle > self.params.min_planarity * small;
        if found {
            [x, y, z, middle / small]
        } else {
            NO_PLANE
        }
    }
}

/// The mean plane of an event of which `found` are the normals and
/// planarities: strike, dip, the angle about the mean normal that holds
/// `level` percent of the normals, and the median planarity.
fn mean_plane(found: &[[f64; 4]], local: &[Vec3; 3], level: f64) -> [f64; 4] {
    let normals = || found.iter().map(|&[x, y, z, _]| [x, y, z]);
    let axis = mean_axis(normals());
    let mut planarity: Vec<f64> = found.iter().map(|x| x[3]).collect();
    planarity.sort_unstable_by(f64::total_cmp);
    let n = found.len();
    let [strike, dip] = strike_and_dip(&axis, local);
    [
        strike,
        dip,
        cone(normals(), &axis, level),
        0.5 * (planarity[(n - 1) / 2] + planarity[n / 2]),
    ]
}

/// The angle (degrees) about `axis` that holds `level` percent of the
/// `normals`, of which there is at least one.
pub(crate) fn cone(normals: impl Iterator<Item = Vec3>, axis: &Vec3, level: f64) -> f64 {
    let mut angles: Vec<f64> = normals
        .map(|x| norm(&cross(&x, axis)).atan2(dot(&x, axis).abs()))
        .collect();
    angles.sort_unstable_by(f64::total_cmp);
    let n = angles.len();
    let held = ((level * n as f64 / 100.0).ceil() as usize).clamp(1, n);
    angles[held - 1].to_degrees()
}

/// Strike and dip (degrees, right-hand rule) of the plane with this normal,
/// where `local` are the directions of [`local_axes`].
pub(crate) fn strike_and_dip(normal: &Vec3, local: &[Vec3; 3]) -> [f64; 2] {
    let [east, north, up] = local.map(|direction| dot(normal, &direction));
    // The normal that points up leans to where the plane dips.
    let (east, north) = (east * up.signum(), north * up.signum());
    [
        // (An angle that rounds to 360 is 0.)
        wrap360((-north).atan2(east).to_degrees()) % 360.0,
        east.hypot(north).atan2(up.abs()).to_degrees(),
    ]
}

/// The plane at each event through the events up to `max_distance` (m) from
/// it.
///
/// The events around one make a plane if there are `min_events`, if the
/// middle eigenvalue of the covariance of their positions is more than
/// `min_planarity` times the smallest, and if it is larger than the square of
/// the mean location error of the catalog. An event has a plane if 80 % of
/// the `n_samples` gave one.
pub fn event_planes(events: &Events, max_distance: f64, params: &Params) -> Result<EventPlanes> {
    in_blocks(events, max_distance, params, MAX_HELD)
}

/// [`event_planes`] with at most `max_held` planes of samples in memory, or
/// those of one event: any number gives the same result.
fn in_blocks(
    events: &Events,
    max_distance: f64,
    params: &Params,
    max_held: usize,
) -> Result<EventPlanes> {
    params.validate(max_distance)?;
    if params.max_time_difference < f64::INFINITY {
        all_finite("time", events.time)?;
    }
    let catalog = hypocentres(events)?;
    let n = catalog.len();
    let errors: f64 = catalog.iter().flat_map(|e| &e.errors).map(norm).sum();
    // (A millimetre is above the rounding errors of exact positions.)
    let mean_error = (errors / (3 * n).max(1) as f64).max(1e-6);
    let search = Search {
        time: events.time,
        params,
        max_distance: max_distance / 1000.0,
        max_time_difference: params.max_time_difference,
        min_eigenvalue: mean_error * mean_error,
    };
    let given: Vec<Vec3> = catalog.iter().map(|e| e.position).collect();
    let grid = PointGrid::new(&given, search.max_distance, None);
    let count = |i: usize| search.neighborhood(&given, &grid, i).count() as i64;
    let n_events = (0..n).into_par_iter().map(count).collect();
    let mut rows: Vec<[f64; 5]> = Vec::with_capacity(n);
    let block = (max_held / params.n_samples).clamp(1, n.max(1));
    let mut held = vec![NO_PLANE; block.min(n) * params.n_samples];
    for first in (0..n).step_by(block) {
        let size = block.min(n - first);
        let held = &mut held[..size * params.n_samples];
        // Each block of events draws the same samples again.
        held.par_chunks_mut(size)
            .enumerate()
            .for_each(|(s, planes)| {
                let mut rng = Rng::for_stream(params.seed, s as u64);
                let at: Vec<Vec3> = catalog.iter().map(|e| e.moved(&mut rng)).collect();
                let grid = PointGrid::new(&at, search.max_distance, None);
                for (k, plane) in planes.iter_mut().enumerate() {
                    *plane = search.plane(&at, &grid, first + k);
                }
            });
        let mean = |k: usize| {
            let samples = held.iter().skip(k).step_by(size);
            let found: Vec<[f64; 4]> = samples.filter(|x| !x[0].is_nan()).copied().collect();
            let fraction = found.len() as f64 / params.n_samples as f64;
            let local = &catalog[first + k].local;
            let [strike, dip, uncertainty, planarity] = if fraction < MIN_FRACTION {
                [f64::NAN; 4]
            } else {
                mean_plane(&found, local, params.confidence_level)
            };
            [strike, dip, uncertainty, planarity, fraction]
        };
        rows.par_extend((0..size).into_par_iter().map(mean));
    }
    let column = |k: usize| rows.iter().map(|row| row[k]).collect();
    Ok(EventPlanes {
        strike: column(0),
        dip: column(1),
        normal_uncertainty: column(2),
        planarity: column(3),
        n_events,
        plane_fraction: column(4),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use seis_core::geom::sdr_to_vectors;

    /// A catalog; the columns in the order of [`Events`].
    #[derive(Clone)]
    pub(crate) struct Catalog(pub(crate) [Vec<f64>; 8]);

    impl Catalog {
        /// Events at offsets (m) to the north, to the east and down from a
        /// point 5 km below `latitude` and `longitude`, one second apart, with
        /// errors (m) of `sigma` in the epicentre and twice that in depth.
        pub(crate) fn new(offsets: &[Vec3], [latitude, longitude]: [f64; 2], sigma: f64) -> Self {
            // The radii of the meridian and of the circle of latitude (m).
            let (sin, cos) = latitude.to_radians().sin_cos();
            let w = 1.0 - 6.694_379_990_14e-3 * sin * sin;
            let meridian = 6_378_137.0 * (1.0 - 6.694_379_990_14e-3) / w.powf(1.5) - 5000.0;
            let parallel = (6_378_137.0 / w.sqrt() - 5000.0) * cos;
            let of = |f: &dyn Fn(&Vec3) -> f64| offsets.iter().map(f).collect::<Vec<_>>();
            let n = offsets.len();
            Self([
                (0..n).map(|i| i as f64).collect(),
                of(&|x| latitude + (x[0] / meridian).to_degrees()),
                of(&|x| longitude + (x[1] / parallel).to_degrees()),
                of(&|x| 5000.0 + x[2]),
                vec![sigma; n],
                vec![sigma; n],
                vec![0.0; n],
                vec![2.0 * sigma; n],
            ])
        }

        pub(crate) fn events(&self) -> Events<'_> {
            let [
                time,
                latitude,
                longitude,
                depth,
                large,
                small,
                azimuth,
                vertical,
            ] = &self.0;
            Events {
                time,
                latitude,
                longitude,
                depth,
                major_error: large,
                minor_error: small,
                error_azimuth: azimuth,
                depth_error: vertical,
            }
        }

        fn planes(&self, max_distance: f64, params: &Params) -> EventPlanes {
            event_planes(&self.events(), max_distance, params).unwrap()
        }
    }

    /// `n` random points (north, east, down, in m) within `half` of the middle
    /// of a plane along its strike and its dip.
    fn on_plane(n: usize, strike: f64, dip: f64, half: f64) -> Vec<Vec3> {
        let along = |rake: f64| sdr_to_vectors(strike, dip, rake).1;
        let (u, v) = (along(0.0), along(90.0));
        let mut rng = Rng::new(3);
        (0..n)
            .map(|_| {
                let (a, b) = (rng.uniform() * 2.0 - 1.0, rng.uniform() * 2.0 - 1.0);
                [0, 1, 2].map(|k| half * (a * u[k] + b * v[k]))
            })
            .collect()
    }

    /// The angle (degrees) between a plane and the one of `strike` and `dip`.
    fn off(planes: &EventPlanes, i: usize, strike: f64, dip: f64) -> f64 {
        let normal = |s, d| sdr_to_vectors(s, d, 0.0).0;
        let (a, b) = (normal(strike, dip), normal(planes.strike[i], planes.dip[i]));
        norm(&cross(&a, &b)).atan2(dot(&a, &b).abs()).to_degrees()
    }

    const EXACT: Params = Params {
        max_time_difference: f64::INFINITY,
        min_events: 8,
        min_planarity: 5.0,
        n_samples: 1,
        seed: 0,
        confidence_level: 95.0,
    };

    /// Exact events on a plane give it back, anywhere on the Earth.
    #[test]
    fn a_plane_without_errors() {
        for place in [[37.0, 7.4], [-20.0, 180.0], [0.0, -90.0], [-80.0, 540.0]] {
            for (strike, dip) in [(30.0, 60.0), (200.0, 5.0), (275.0, 89.0), (0.0, 45.0)] {
                let catalog = Catalog::new(&on_plane(150, strike, dip, 300.0), place, 0.0);
                let planes = catalog.planes(200.0, &EXACT);
                for i in 0..150 {
                    let angle = off(&planes, i, strike, dip);
                    assert!(angle < 0.01, "{place:?} {strike} {dip}: {angle}");
                    assert!((0.0..360.0).contains(&planes.strike[i]));
                    assert!(planes.normal_uncertainty[i] < 1e-4 && planes.planarity[i] > 1e4);
                    assert_eq!(planes.plane_fraction[i], 1.0);
                }
            }
        }
    }

    /// Events observed with errors, about faults that are known: the cone
    /// holds the true normal about as often as it says, or more often.
    #[test]
    fn the_cone_holds_the_true_plane() {
        for (level, least, most) in [(50.0, 0.5, 0.7), (95.0, 0.95, 1.0)] {
            let params = Params {
                n_samples: 100,
                confidence_level: level,
                ..Params::default()
            };
            let (mut found, mut held) = (0, 0);
            for fault in 0..12 {
                let (strike, dip) = (30.0 * fault as f64, 5.0 + 7.0 * fault as f64);
                let mut rng = Rng::new(fault);
                let mut offsets = on_plane(250, strike, dip, 450.0);
                for (x, sigma) in offsets
                    .as_flattened_mut()
                    .iter_mut()
                    .zip([5.0, 5.0, 10.0].iter().cycle())
                {
                    *x += sigma * rng.normal();
                }
                let planes = Catalog::new(&offsets, [46.0, 7.4], 5.0).planes(150.0, &params);
                for i in 0..250 {
                    assert_eq!(planes.strike[i].is_nan(), planes.plane_fraction[i] < 0.8);
                    if planes.strike[i].is_finite() {
                        found += 1;
                        held +=
                            (off(&planes, i, strike, dip) <= planes.normal_uncertainty[i]) as i32;
                    }
                }
            }
            let part = held as f64 / found as f64;
            assert!(found > 2700, "{found} planes");
            assert!((least..=most).contains(&part), "{level} %: {part}");
        }
    }

    /// The angle that holds a part of the normals, which are
    /// 0.1, 0.2, ... degrees from the mean on each of four sides.
    #[test]
    fn the_cone_is_a_percentile_of_the_angles() {
        let mut found = Vec::new();
        for k in (1..=100).rev() {
            let (sin, cos) = (0.1 * k as f64).to_radians().sin_cos();
            for [x, y] in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]] {
                // (A normal and its opposite are the same.)
                let side = if k % 3 == 0 { -1.0 } else { 1.0 };
                found.push([side * sin * x, side * sin * y, side * cos, k as f64]);
            }
        }
        let local = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (level, angle) in [
            (0.1, 0.1),
            (50.0, 5.0),
            (68.0, 6.8),
            (95.0, 9.5),
            (100.0, 10.0),
        ] {
            let [_, dip, cone, planarity] = mean_plane(&found, &local, level);
            assert!(dip < 1e-9 && (cone - angle).abs() < 1e-9, "{level}: {cone}");
            assert_eq!(planarity, 50.5);
        }
    }

    #[test]
    fn a_line_and_a_ball_are_no_planes() {
        let line: Vec<Vec3> = on_plane(100, 30.0, 0.0, 500.0)
            .iter()
            .map(|x| [x[0], 0.5 * x[0], 0.0])
            .collect();
        let mut rng = Rng::new(4);
        let ball: Vec<Vec3> = (0..600)
            .map(|_| [0, 1, 2].map(|_| 600.0 * rng.uniform()))
            .collect();
        for (offsets, sigma) in [(&line, 1.0), (&line, 5.0), (&ball, 5.0)] {
            let planes = Catalog::new(offsets, [46.0, 7.4], sigma).planes(
                200.0,
                &Params {
                    n_samples: 50,
                    ..Params::default()
                },
            );
            let found = planes.dip.iter().filter(|dip| dip.is_finite()).count();
            assert!(found * 100 <= offsets.len(), "{found} of {}", offsets.len());
        }
    }

    /// The ellipse of an epicentre points to its azimuth.
    #[test]
    fn errors_have_their_directions() {
        let mut catalog = Catalog::new(&[[0.0; 3]], [46.0, 7.4], 0.0);
        catalog.0[4][0] = 30.0;
        catalog.0[5][0] = 20.0;
        catalog.0[6][0] = 60.0;
        catalog.0[7][0] = 50.0;
        let event = &hypocentres(&catalog.events()).unwrap()[0];
        let local = |error: &Vec3| event.local.map(|x| (1000.0 * dot(&x, error)).round());
        assert_eq!(
            event.errors.each_ref().map(local),
            [[26.0, 15.0, 0.0], [10.0, -17.0, 0.0], [0.0, 0.0, 50.0]]
        );
    }

    /// The numbers of events by comparing all pairs, with and without a
    /// longest time; and the fewest events of a plane.
    #[test]
    fn neighbors_in_space_and_time() {
        let offsets = on_plane(200, 40.0, 50.0, 400.0);
        let catalog = Catalog::new(&offsets, [46.0, 7.4], 0.0);
        for time in [f64::INFINITY, 30.0] {
            let mut params = Params {
                max_time_difference: time,
                ..EXACT
            };
            let planes = catalog.planes(130.0, &params);
            let near = |i: usize, j: usize| {
                let d = [0, 1, 2].map(|k| offsets[i][k] - offsets[j][k]);
                norm(&d) <= 130.0 && i.abs_diff(j) as f64 <= time
            };
            let count = |i| (0..200).filter(|&j| near(i, j)).count() as i64;
            assert_eq!(planes.n_events, (0..200).map(count).collect::<Vec<_>>());
            params.min_events = planes.n_events[0] as usize;
            assert!(catalog.planes(130.0, &params).dip[0].is_finite());
            params.min_events += 1;
            assert!(catalog.planes(130.0, &params).dip[0].is_nan());
        }
    }

    #[test]
    fn blocks_do_not_change_results() {
        let catalog = Catalog::new(&on_plane(60, 10.0, 80.0, 200.0), [46.0, 7.4], 4.0);
        let params = Params {
            n_samples: 40,
            ..Params::default()
        };
        let whole = catalog.planes(150.0, &params);
        assert!(whole.dip.iter().any(|dip| dip.is_finite()));
        for held in [1, 7 * 40, 59 * 40] {
            let blocks = in_blocks(&catalog.events(), 150.0, &params, held).unwrap();
            assert_eq!(format!("{blocks:?}"), format!("{whole:?}")); // (NaN is NaN)
        }
        let other = catalog.planes(150.0, &Params { seed: 1, ..params });
        assert_ne!(other.normal_uncertainty, whole.normal_uncertainty);
    }

    #[test]
    fn bad_input() {
        let catalog = Catalog::new(&on_plane(9, 0.0, 0.0, 10.0), [0.0, 0.0], 1.0);
        let message = |catalog: &Catalog, distance: f64, params: &Params| {
            event_planes(&catalog.events(), distance, params)
                .unwrap_err()
                .to_string()
        };
        for (name, distance, params) in [
            ("max_separation", 0.0, EXACT),
            (
                "max_time_difference",
                9.0,
                Params {
                    max_time_difference: -1.0,
                    ..EXACT
                },
            ),
            (
                "min_events",
                9.0,
                Params {
                    min_events: 3,
                    ..EXACT
                },
            ),
            (
                "min_planarity",
                9.0,
                Params {
                    min_planarity: 0.0,
                    ..EXACT
                },
            ),
            (
                "n_trials",
                9.0,
                Params {
                    n_samples: 0,
                    ..EXACT
                },
            ),
            (
                "confidence_level",
                9.0,
                Params {
                    confidence_level: 101.0,
                    ..EXACT
                },
            ),
        ] {
            assert!(
                message(&catalog, distance, &params).starts_with(name),
                "{name}"
            );
        }
        for (column, value) in [(1, 91.0), (3, f64::NAN), (4, -1.0), (7, f64::INFINITY)] {
            let mut bad = catalog.clone();
            bad.0[column][2] = value;
            message(&bad, 9.0, &EXACT);
            bad = catalog.clone();
            bad.0[column].pop();
            message(&bad, 9.0, &EXACT);
        }
        let mut untimed = catalog.clone();
        untimed.0[0][2] = f64::NAN;
        assert_eq!(untimed.planes(9.0, &EXACT).n_events.len(), 9);
        message(
            &untimed,
            9.0,
            &Params {
                max_time_difference: 1.0,
                ..EXACT
            },
        );
        let none = Catalog(std::array::from_fn(|_| Vec::new()));
        assert_eq!(none.planes(9.0, &EXACT), EventPlanes::default());
    }
}
