//! Declustering: which events of a catalog belong to a larger one.
//!
//! * [`windows`]: the space and time windows of Gardner and Knopoff (1974)
//!   after each main shock.
//! * [`links`]: the clusters of linked events of Reasenberg (1985).
//! * [`nearest_neighbors`]: the nearest neighbours in space, time and
//!   magnitude of Baiesi and Paczuski (2004) and Zaliapin and others (2008),
//!   cut where two populations of them meet (Zaliapin and Ben-Zion, 2013).
//!
//! Each puts every event in one cluster, whose main shock is its largest
//! event, the first of several; most clusters are one event. No event is
//! removed. Epicentral distances are great circles on a sphere, so a
//! catalog may cross the antimeridian or cover the whole Earth.

use rayon::prelude::*;
use seis_check::{CheckError, Result, each, nonnegative, positive, require, require_len, within};
use seis_core::geo;
use seis_core::groups::root;

use crate::magnitude::{check_completeness, check_magnitudes};

/// Radius of the sphere (m).
const EARTH_RADIUS: f64 = 6_371_000.0;
pub(crate) const DAY: f64 = 86_400.0;
/// The unit of time of the nearest-neighbour distance (s): a Julian year.
const YEAR: f64 = 365.25 * DAY;

/// The events of a catalog, one value per event in any order.
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    /// Origin times (s) after any instant.
    pub time: &'a [f64],
    /// Latitudes (degrees).
    pub latitude: &'a [f64],
    /// Longitudes (degrees), in any turn.
    pub longitude: &'a [f64],
    pub magnitude: &'a [f64],
}

/// Settings of the functions; each names those it reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// The shortest and the longest time (s) in which [`links`] looks for
    /// the next event of a cluster.
    pub taumin: f64,
    pub taumax: f64,
    /// The probability of seeing the next event of a cluster within the
    /// look-ahead time of [`links`].
    pub p1: f64,
    /// The part of the largest magnitude of a cluster by which [`links`]
    /// raises the completeness magnitude during it.
    pub xk: f64,
    /// The radius around an event in which [`links`] looks for the next
    /// one, in source radii.
    pub rfact: f64,
    /// The fractal dimension of the epicentres of [`nearest_neighbors`].
    pub fractal_dimension: f64,
    /// The b-value of [`nearest_neighbors`].
    pub b_value: f64,
    /// The nearest-neighbour distance from which events belong to different
    /// clusters; `None` finds it from the distances.
    pub threshold: Option<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            taumin: DAY,
            taumax: 10.0 * DAY,
            p1: 0.95,
            xk: 0.5,
            rfact: 10.0,
            fractal_dimension: 1.6,
            b_value: 1.0,
            threshold: None,
        }
    }
}

impl Params {
    /// Check the values.
    pub fn validate(&self) -> Result<()> {
        positive("taumin", self.taumin)?;
        let longer = self.taumax.is_finite() && self.taumax >= self.taumin;
        require(
            "taumax",
            self.taumax,
            longer,
            "must be finite and at least taumin",
        )?;
        let open = 0.0 < self.p1 && self.p1 < 1.0;
        require("p1", self.p1, open, "must be between 0 and 1")?;
        within("xk", self.xk, 0.0, 1.0)?;
        nonnegative("rfact", self.rfact)?;
        within("fractal_dimension", self.fractal_dimension, 0.1, 3.0)?;
        within("b_value", self.b_value, 0.0, 5.0)?;
        if let Some(threshold) = self.threshold {
            positive("threshold", threshold)?;
        }
        Ok(())
    }
}

/// The cluster of each event, in the order of the events given.
#[derive(Clone, Debug, PartialEq)]
pub struct Clusters {
    /// Clusters count from 0 in the order of their first events.
    pub cluster_id: Vec<i64>,
    /// Whether the event is the largest of its cluster.
    pub is_mainshock: Vec<bool>,
}

/// The result of [`nearest_neighbors`], in the order of the events given.
#[derive(Clone, Debug, PartialEq)]
pub struct Neighbors {
    pub clusters: Clusters,
    /// The position of the nearest earlier event; -1 for the first event.
    pub parent: Vec<i64>,
    /// The distance to it (years km^d); NaN for the first event.
    pub nearest_neighbor_distance: Vec<f64>,
    /// Its two factors, the time (years) and the distance (km^d), each with
    /// half of the weight of the parent's magnitude.
    pub rescaled_time: Vec<f64>,
    pub rescaled_distance: Vec<f64>,
    /// The distance from which events belong to different clusters.
    pub threshold: f64,
    /// Why a fitted threshold may divide nothing, if it may.
    pub threshold_doubt: Option<&'static str>,
}

/// The events in the order of time, the larger first of those at one time.
pub(crate) struct Timeline {
    /// The position of each in the events given.
    pub order: Vec<usize>,
    pub time: Vec<f64>,
    /// Epicentres, as unit vectors.
    pub epicentre: Vec<[f64; 3]>,
    pub magnitude: Vec<f64>,
}

impl Timeline {
    pub fn new(events: &Events) -> Result<Self> {
        let Events {
            time,
            latitude,
            longitude,
            magnitude,
        } = *events;
        let n = time.len();
        require_len("latitude", latitude.len(), n)?;
        require_len("longitude", longitude.len(), n)?;
        require_len("magnitude", magnitude.len(), n)?;
        each("time", time, "must be finite", |t| t.is_finite())?;
        each("latitude", latitude, "must be from -90 to 90", |x| {
            x.abs() <= 90.0
        })?;
        each("longitude", longitude, "must be finite", |x| x.is_finite())?;
        check_magnitudes("magnitude", magnitude)?;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let larger = magnitude[b].total_cmp(&magnitude[a]);
            time[a].total_cmp(&time[b]).then(larger)
        });
        Ok(Self {
            time: order.iter().map(|&k| time[k]).collect(),
            epicentre: order
                .iter()
                .map(|&k| geo::unit_vector(latitude[k], longitude[k]))
                .collect(),
            magnitude: order.iter().map(|&k| magnitude[k]).collect(),
            order,
        })
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// The epicentral distance (m) of two events.
    fn distance(&self, i: usize, j: usize) -> f64 {
        EARTH_RADIUS * geo::angle_between(self.epicentre[i], self.epicentre[j])
    }

    /// The later events up to `duration` (s) after event `i`.
    fn after(&self, i: usize, duration: f64) -> impl Iterator<Item = usize> + '_ {
        (i + 1..self.len()).take_while(move |&j| self.time[j] - self.time[i] <= duration)
    }

    /// `values`, one per event of the timeline, in the order given.
    fn restore<T: Clone>(&self, values: impl IntoIterator<Item = T>, fill: T) -> Vec<T> {
        let mut out = vec![fill; self.len()];
        for (&k, value) in self.order.iter().zip(values) {
            out[k] = value;
        }
        out
    }

    /// The clusters of the events that `forest` joins.
    fn clusters(&self, forest: &mut Forest) -> Clusters {
        let mut ids = vec![-1; self.len()];
        let mut cluster = vec![-1; self.len()];
        let mut is_mainshock = vec![false; self.len()];
        let mut n = 0;
        for i in 0..self.len() {
            let root = root(&mut forest.parent, i);
            if ids[root] < 0 {
                ids[root] = n;
                n += 1;
            }
            cluster[i] = ids[root];
            is_mainshock[i] = forest.largest[root] == i;
        }
        Clusters {
            cluster_id: self.restore(cluster, -1),
            is_mainshock: self.restore(is_mainshock, false),
        }
    }
}

/// Events joined into clusters (a union-find), with the largest of each.
struct Forest {
    parent: Vec<usize>,
    /// Whether the cluster of each root has more than one event.
    joined: Vec<bool>,
    /// The largest event of the cluster of each root, the first of several.
    largest: Vec<usize>,
}

impl Forest {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            joined: vec![false; n],
            largest: (0..n).collect(),
        }
    }

    /// The largest event of the cluster of event `i`, if it has others.
    fn largest_of_cluster(&mut self, i: usize) -> Option<usize> {
        let root = root(&mut self.parent, i);
        self.joined[root].then_some(self.largest[root])
    }

    /// Join the clusters of two roots.
    fn join(&mut self, a: usize, b: usize, magnitude: &[f64]) {
        let (one, other) = (self.largest[a], self.largest[b]);
        let (first, second) = (one.min(other), one.max(other));
        let later_is_larger = magnitude[second] > magnitude[first];
        self.parent[b] = a;
        self.joined[a] = true;
        self.largest[a] = if later_is_larger { second } else { first };
    }
}

/// The distance (m) and the time (s) after a main shock of magnitude `m`
/// within which Gardner and Knopoff (1974) look for its aftershocks, by the
/// approximation of their table in van Stiphout and others (2012, equation
/// 1).
fn gardner_knopoff(m: f64) -> (f64, f64) {
    let days = if m >= 6.5 {
        0.032 * m + 2.7389
    } else {
        0.5409 * m - 0.547
    };
    (1000.0 * exp10(0.1238 * m + 0.983), DAY * exp10(days))
}

fn exp10(x: f64) -> f64 {
    10f64.powf(x)
}

/// The aftershocks of each main shock by the windows of Gardner and Knopoff
/// (1974), from the largest event to the smallest: every later event in the
/// window of a main shock belongs to it, unless it belongs to a larger one,
/// and has no window of its own. Events before a main shock are not looked
/// for.
pub fn windows(events: &Events) -> Result<Clusters> {
    let e = Timeline::new(events)?;
    let mut from_largest: Vec<usize> = (0..e.len()).collect();
    from_largest.sort_by(|&a, &b| e.magnitude[b].total_cmp(&e.magnitude[a]));
    // Whether an event is a main shock or in the window of one.
    let mut decided = vec![false; e.len()];
    let mut forest = Forest::new(e.len());
    for i in from_largest {
        if decided[i] {
            continue;
        }
        decided[i] = true;
        let (radius, duration) = gardner_knopoff(e.magnitude[i]);
        for j in e.after(i, duration) {
            if !decided[j] && e.distance(i, j) <= radius {
                decided[j] = true;
                forest.join(i, j, &e.magnitude);
            }
        }
    }
    Ok(e.clusters(&mut forest))
}

/// The greatest distance (m) at which [`links`] links two events.
const MAX_LINK: f64 = 30_000.0;

/// The radius (m) of the source of an event of magnitude `m`, by the
/// scaling of Reasenberg (1985).
fn source_radius(m: f64) -> f64 {
    11.0 * exp10(0.4 * m)
}

/// The clusters of Reasenberg (1985). In the order of time, each event is
/// linked to the later ones near enough to it, within a time that grows
/// with the time since the largest event of its cluster, as aftershocks get
/// rarer. Linked events are of one cluster, and a link between two clusters
/// makes them one.
///
/// `depth` (m) counts in the distance; NaN is an unknown one, taken as that
/// of the other event.
pub fn links(
    events: &Events,
    depth: &[f64],
    completeness_magnitude: f64,
    params: &Params,
) -> Result<Clusters> {
    params.validate()?;
    check_completeness(completeness_magnitude)?;
    let e = Timeline::new(events)?;
    require_len("depth", depth.len(), e.len())?;
    each("depth", depth, "must not be infinite", |z| !z.is_infinite())?;
    let depth: Vec<f64> = e.order.iter().map(|&k| depth[k]).collect();
    let mut forest = Forest::new(e.len());
    for i in 0..e.len() {
        let mut largest = forest.largest_of_cluster(i);
        // (the look-ahead time stays as it is while events are linked to i)
        let tau = largest.map_or(params.taumin, |k| {
            let magnitude = (1.0 - params.xk) * e.magnitude[k] - completeness_magnitude;
            let rate = exp10(2.0 * (magnitude - 1.0) / 3.0);
            let wait = -(1.0 - params.p1).ln() * (e.time[i] - e.time[k]) / rate;
            wait.clamp(params.taumin, params.taumax)
        });
        let near = params.rfact * source_radius(e.magnitude[i]);
        for j in e.after(i, tau) {
            let (a, b) = (root(&mut forest.parent, i), root(&mut forest.parent, j));
            if a == b {
                continue;
            }
            let reach = near + largest.map_or(0.0, |k| source_radius(e.magnitude[k]));
            let height = depth[i] - depth[j];
            let height = if height.is_nan() { 0.0 } else { height };
            if e.distance(i, j).hypot(height) <= reach.min(MAX_LINK) {
                forest.join(a, b, &e.magnitude);
                largest = forest.largest_of_cluster(i);
            }
        }
    }
    Ok(e.clusters(&mut forest))
}

/// The nearest earlier event of an event, with the two factors of its
/// distance: the rescaled time (years) and the rescaled distance (km^d).
#[derive(Clone, Copy)]
struct Nearest {
    parent: usize,
    time: f64,
    distance: f64,
}

impl Nearest {
    fn eta(&self) -> f64 {
        self.time * self.distance
    }
}

/// The nearest earlier event of each event of a timeline, by comparing
/// every pair of events on all threads. Of several at distance 0 (at the
/// same place) it is that of the least rescaled time.
fn nearest_earlier(e: &Timeline, params: &Params) -> Vec<Option<Nearest>> {
    let half_b = 0.5 * params.b_value;
    let half_weight: Vec<f64> = e.magnitude.iter().map(|m| exp10(-half_b * m)).collect();
    let nearest_to = |j: usize| {
        let mut best: Option<Nearest> = None;
        for parent in 0..j {
            let years = (e.time[j] - e.time[parent]) / YEAR;
            if years <= 0.0 {
                break;
            }
            let km = e.distance(parent, j) / 1000.0;
            let new = Nearest {
                parent,
                time: years * half_weight[parent],
                distance: km.powf(params.fractal_dimension) * half_weight[parent],
            };
            if best.is_none_or(|old| (new.eta(), new.time) < (old.eta(), old.time)) {
                best = Some(new);
            }
        }
        best
    };
    (0..e.len()).into_par_iter().map(nearest_to).collect()
}

/// The nearest earlier event of each event, and the clusters left when the
/// links to neighbours at `threshold` or farther are cut.
///
/// The distance is `t r^d 10^(-b m)` (Baiesi and Paczuski, 2004), with the
/// time `t` (years) and the epicentral distance `r` (km) after an event of
/// magnitude `m`. An event at the same time is not an earlier one.
pub fn nearest_neighbors(events: &Events, params: &Params) -> Result<Neighbors> {
    params.validate()?;
    let e = Timeline::new(events)?;
    let nearest = nearest_earlier(&e, params);
    let found = || nearest.iter().flatten().map(Nearest::eta);
    let (threshold, threshold_doubt) = match params.threshold {
        Some(threshold) => (threshold, None),
        None => {
            let logs = found().filter(|&eta| eta > 0.0).map(f64::log10).collect();
            let rule = "cannot be found, as the distances do not fall into two groups: give one";
            let fit =
                boundary(logs, MAX_STEPS).ok_or_else(|| CheckError::value("threshold", rule))?;
            (exp10(fit.at), fit.doubt)
        }
    };
    let mut forest = Forest::new(e.len());
    for (j, link) in nearest.iter().enumerate() {
        if let Some(link) = link.filter(|link| link.eta() < threshold) {
            let (a, b) = (
                root(&mut forest.parent, link.parent),
                root(&mut forest.parent, j),
            );
            forest.join(a, b, &e.magnitude);
        }
    }
    let column = |value: fn(&Nearest) -> f64| {
        let values = nearest.iter().map(|x| x.as_ref().map_or(f64::NAN, value));
        e.restore(values, f64::NAN)
    };
    let parent = |x: &Option<Nearest>| x.map_or(-1, |x| e.order[x.parent] as i64);
    Ok(Neighbors {
        clusters: e.clusters(&mut forest),
        parent: e.restore(nearest.iter().map(parent), -1),
        nearest_neighbor_distance: column(Nearest::eta),
        rescaled_time: column(|x| x.time),
        rescaled_distance: column(|x| x.distance),
        threshold,
        threshold_doubt,
    })
}

/// Steps of expectation maximization at most, and the gain in the mean
/// log-likelihood of a value below which it stops.
const MAX_STEPS: usize = 2000;
const LEAST_GAIN: f64 = 1e-10;
/// The least standard deviation of a population (decades), so that none
/// shrinks onto a few equal values.
const LEAST_SPREAD: f64 = 0.01;

/// The result of [`boundary`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Boundary {
    at: f64,
    /// Why it may divide nothing, if it may.
    doubt: Option<&'static str>,
}

/// The value between two populations of `x` at which an event is as likely
/// of the one as of the other: two normal distributions, fitted by
/// expectation maximization, in `max_steps` at most, from the split of the
/// values that leaves the least variance on either side. `None` if the two
/// have no such value between their means.
fn boundary(mut x: Vec<f64>, max_steps: usize) -> Option<Boundary> {
    x.sort_by(f64::total_cmp); // (a sum depends on its order)
    let (n, total) = (x.len() as f64, x.iter().sum::<f64>());
    let (mut below, mut apart, mut split) = (0.0, 0.0, 0);
    for k in 1..x.len() {
        below += x[k - 1];
        let (low, high) = (k as f64, n - k as f64);
        let difference = (total - below) / high - below / low;
        if low * high * difference * difference > apart {
            (apart, split) = (low * high * difference * difference, k);
        }
    }
    if split == 0 {
        return None;
    }
    let part_of_low = |k: usize| f64::from(u8::from(k < split));
    let mut two = Normal::pair(x.iter().enumerate().map(|(k, &v)| (v, part_of_low(k))), n);
    let mut last = f64::NEG_INFINITY;
    let mut converged = false;
    for _ in 0..max_steps {
        let [low, high] = two;
        let mut likelihood = 0.0;
        let parts = x.iter().map(|&v| {
            let (l, h) = (low.log_density(v), high.log_density(v));
            likelihood += l.max(h) + (-(l - h).abs()).exp().ln_1p();
            (v, 1.0 / (1.0 + (h - l).exp()))
        });
        two = Normal::pair(parts, n);
        converged = likelihood / n - last < LEAST_GAIN;
        if converged {
            break;
        }
        last = likelihood / n;
    }
    let [low, high] = two;
    let lead = |v: f64| low.log_density(v) - high.log_density(v);
    let (mut a, mut b) = (low.mean, high.mean);
    if !(a < b && lead(a) > 0.0 && lead(b) < 0.0) {
        return None;
    }
    for _ in 0..100 {
        let middle = 0.5 * (a + b);
        if lead(middle) > 0.0 {
            a = middle
        } else {
            b = middle
        }
    }
    let doubt = if !two_peaks(&low, &high) {
        Some("the distances form one group, not two")
    } else if !converged {
        Some("the fit of two groups to the distances did not converge")
    } else {
        None
    };
    Some(Boundary {
        at: 0.5 * (a + b),
        doubt,
    })
}

/// Whether the sum of the two densities falls and rises again between the
/// means. If not, nothing shows that there are two populations.
fn two_peaks(low: &Normal, high: &Normal) -> bool {
    const STEPS: u32 = 1000;
    let density = |k: u32| {
        let v = low.mean + (high.mean - low.mean) * f64::from(k) / f64::from(STEPS);
        low.log_density(v).exp() + high.log_density(v).exp()
    };
    let mut falls = (1..=STEPS).map(|k| density(k) < density(k - 1));
    falls.any(|falls| falls) && falls.any(|falls| !falls)
}

/// A normal distribution, times the number of events in it.
#[derive(Clone, Copy)]
struct Normal {
    events: f64,
    mean: f64,
    variance: f64,
}

impl Normal {
    /// The two populations of `n` values, given each value and how much of
    /// it is of the first.
    fn pair(values: impl Iterator<Item = (f64, f64)>, n: f64) -> [Self; 2] {
        let (mut events, mut sum, mut squares) = ([0.0; 2], [0.0; 2], [0.0; 2]);
        for (v, part) in values {
            for (k, part) in [part, 1.0 - part].into_iter().enumerate() {
                events[k] += part;
                sum[k] += part * v;
                squares[k] += part * v * v;
            }
        }
        debug_assert!((events[0] + events[1] - n).abs() < 1e-6 * n);
        [0, 1].map(|k| {
            let mean = sum[k] / events[k];
            let variance = squares[k] / events[k] - mean * mean;
            Self {
                events: events[k],
                mean,
                variance: variance.max(LEAST_SPREAD * LEAST_SPREAD),
            }
        })
    }

    /// The logarithm of the density times the number of events, less a
    /// constant.
    fn log_density(&self, v: f64) -> f64 {
        let from_mean = v - self.mean;
        self.events.ln() - 0.5 * (self.variance.ln() + from_mean * from_mean / self.variance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;
    use seis_core::rng::Rng;

    /// Metres of a degree of a great circle.
    const DEGREE: f64 = EARTH_RADIUS * std::f64::consts::PI / 180.0;

    /// Events on the equator around the antimeridian.
    #[derive(Clone, Default)]
    struct Catalog {
        time: Vec<f64>,
        latitude: Vec<f64>,
        longitude: Vec<f64>,
        depth: Vec<f64>,
        magnitude: Vec<f64>,
    }

    impl Catalog {
        /// Events of days, km north, km east and magnitudes, 5 km deep.
        fn new(rows: &[(f64, f64, f64, f64)]) -> Self {
            let mut c = Self::default();
            for &(days, north, east, magnitude) in rows {
                c.time.push(days * DAY);
                c.latitude.push(1000.0 * north / DEGREE);
                let longitude = 180.0 + 1000.0 * east / DEGREE;
                c.longitude.push(if longitude > 180.0 {
                    longitude - 360.0
                } else {
                    longitude
                });
                c.depth.push(5000.0);
                c.magnitude.push(magnitude);
            }
            c
        }

        fn events(&self) -> Events<'_> {
            Events {
                time: &self.time,
                latitude: &self.latitude,
                longitude: &self.longitude,
                magnitude: &self.magnitude,
            }
        }

        fn windows(&self) -> Clusters {
            windows(&self.events()).unwrap()
        }

        fn links(&self, params: &Params) -> Clusters {
            links(&self.events(), &self.depth, 1.5, params).unwrap()
        }

        fn neighbors(&self, params: &Params) -> Neighbors {
            nearest_neighbors(&self.events(), params).unwrap()
        }

        /// The events in the order `order`.
        fn permuted(&self, order: &[usize]) -> Self {
            let pick = |v: &[f64]| order.iter().map(|&k| v[k]).collect();
            Self {
                time: pick(&self.time),
                latitude: pick(&self.latitude),
                longitude: pick(&self.longitude),
                depth: pick(&self.depth),
                magnitude: pick(&self.magnitude),
            }
        }
    }

    /// Events in groups around some of them, in random order, no two of one
    /// time or one magnitude.
    fn random(seed: u64, n: usize) -> Catalog {
        let mut rng = Rng::new(seed);
        let mut rows: Vec<(f64, f64, f64, f64)> = Vec::new();
        for _ in 0..n {
            let magnitude = 1.5 - rng.uniform().max(1e-3).ln() / 1.5;
            let near = rng.below(2 * rows.len() + 1);
            let (time, north, east, days, km) = match rows.get(near) {
                Some(&(time, north, east, _)) => (time, north, east, 5.0, 8.0),
                None => (0.0, 0.0, 0.0, 2000.0, 200.0),
            };
            let u = [rng.uniform(), rng.uniform(), rng.uniform()];
            let away = |u: f64| km * (2.0 * u - 1.0);
            rows.push((
                time + days * u[0],
                north + away(u[1]),
                east + away(u[2]),
                magnitude,
            ));
        }
        Catalog::new(&rows)
    }

    fn with_threshold(threshold: f64) -> Params {
        Params {
            threshold: Some(threshold),
            ..Params::default()
        }
    }

    /// The numbers are those of the windows' formula, to four digits.
    #[test]
    fn windows_end_where_they_should() {
        let table = [
            (3.0, 22.62, 11.91),
            (6.4, 59.62, 821.8),
            (6.5, 61.35, 884.9),
            (8.0, 94.08, 988.3),
        ];
        for (m, km, days) in table {
            let (inside, outside) = (0.999, 1.001);
            let c = Catalog::new(&[
                (0.0, 0.0, 0.0, m),
                (0.1, inside * km, 0.0, 2.0),
                (0.2, 0.0, -outside * km, 2.0),
                (inside * days, 0.0, 0.0, 2.0),
                (outside * days, 0.0, 0.0, 2.0),
                (-0.1, 0.0, 0.0, 2.0),
            ]);
            let found = c.windows();
            assert_eq!(found.cluster_id, [1, 1, 2, 1, 3, 0], "{m}");
            assert_eq!(found.is_mainshock, [true, false, true, false, true, true]);
        }
    }

    /// The second event is an aftershock of the first and has no window: the
    /// third is out of the first one's. The larger of two main shocks comes
    /// first, and of two equal ones the earlier.
    #[test]
    fn windows_belong_to_the_largest() {
        let c = Catalog::new(&[
            (0.0, 0.0, 0.0, 5.0),
            (1.0, 0.0, 35.0, 4.9),
            (2.0, 0.0, 60.0, 3.0),
        ]);
        assert_eq!(c.windows().cluster_id, [0, 0, 1]);
        let c = Catalog::new(&[
            (0.0, 0.0, 0.0, 5.0),
            (1.0, 0.0, 35.0, 5.1),
            (2.0, 0.0, 30.0, 3.0),
        ]);
        assert_eq!(c.windows().cluster_id, [0, 1, 1]);
        let c = Catalog::new(&[
            (0.0, 0.0, 0.0, 5.0),
            (0.0, 0.0, 0.0, 5.0),
            (0.0, 0.0, 0.0, 5.1),
        ]);
        assert_eq!(c.windows().is_mainshock, [false, false, true]);
    }

    /// Source radii: 1.1 km at magnitude 5 and 0.1743 km at magnitude 3.
    #[test]
    fn links_reach_as_far_as_they_should() {
        let p = Params::default();
        let linked = |rows: &[(f64, f64, f64, f64)]| {
            let ids = Catalog::new(rows).links(&p).cluster_id;
            ids[0] == ids[rows.len() - 1]
        };
        for (m, km) in [(3.0, 1.743), (5.0, 11.0), (7.0, 30.0)] {
            for (part, expected) in [(0.999, true), (1.001, false)] {
                let rows = [(0.0, 0.0, 0.0, m), (0.5, 0.0, part * km, 1.0)];
                assert_eq!(linked(&rows), expected, "{m} {part}");
            }
        }
        // From an aftershock of magnitude 3, 5 km east of a main shock of
        // magnitude 5 that is more than a day before.
        for (part, expected) in [(0.999, true), (1.001, false)] {
            let km = 5.0 + part * (1.743 + 1.1);
            let rows = [
                (0.0, 0.0, 0.0, 5.0),
                (0.9, 0.0, 5.0, 3.0),
                (1.5, 0.0, km, 1.0),
            ];
            assert_eq!(linked(&rows), expected, "{part}");
        }
    }

    #[test]
    fn links_count_depth_if_it_is_known() {
        let mut c = Catalog::new(&[(0.0, 0.0, 0.0, 5.0), (0.5, 0.0, 0.0, 1.0)]);
        for (depth, expected) in [(15_900.0, 0), (16_100.0, 1), (f64::NAN, 0)] {
            c.depth[1] = depth;
            assert_eq!(c.links(&Params::default()).cluster_id, [0, expected]);
        }
    }

    /// 0.9 days after a main shock of magnitude 5, with Mc 1.5:
    /// tau = -ln(0.05) 0.9 days / 10^0 = 2.696 days.
    #[test]
    fn links_look_ahead_as_long_as_they_should() {
        let c = |wait: f64, m: f64| {
            Catalog::new(&[
                (0.0, 0.0, 0.0, m),
                (0.9, 0.0, 0.0, 2.0),
                (0.9 + wait, 0.0, 0.0, 2.0),
            ])
        };
        let last = |c: Catalog, p: &Params| c.links(p).cluster_id[2];
        let p = Params::default();
        let days = -(0.05f64).ln() * 0.9;
        assert_relative_eq!(days, 2.696, max_relative = 1e-3);
        assert_eq!(
            (
                last(c(0.999 * days, 5.0), &p),
                last(c(1.001 * days, 5.0), &p)
            ),
            (0, 1)
        );
        // Held between the limits: 2.696 / 10^(2/3) = 0.58 days for
        // magnitude 7, and 2.696 10^(2/3) = 12.5 for magnitude 3.
        assert_eq!((last(c(0.999, 7.0), &p), last(c(1.001, 7.0), &p)), (0, 1));
        assert_eq!((last(c(9.99, 3.0), &p), last(c(10.01, 3.0), &p)), (0, 1));
    }

    /// Two clusters that a later event links are one, with its largest event
    /// the main shock and earlier ones foreshocks.
    #[test]
    fn links_join_clusters() {
        let mut rows = vec![
            (0.0, 0.0, 0.0, 4.0),
            (0.1, 0.0, 1.0, 2.0),
            (0.2, 0.0, 10.0, 4.5),
            (0.3, 0.0, 9.0, 2.0),
        ];
        assert_eq!(
            Catalog::new(&rows).links(&Params::default()).cluster_id,
            [0, 0, 1, 1]
        );
        rows.push((0.4, 0.0, 5.0, 3.0));
        rows.push((0.5, 0.0, 4.0, 3.0));
        let found = Catalog::new(&rows).links(&Params::default());
        assert_eq!(found.cluster_id, [0; 6]);
        assert_eq!(
            found.is_mainshock,
            [false, false, true, false, false, false]
        );
        // Of two equal ones, the first in time.
        rows[0].3 = 4.5;
        let found = Catalog::new(&rows).links(&Params::default());
        assert_eq!(found.cluster_id, [0; 6]);
        assert_eq!(found.is_mainshock.iter().position(|&x| x), Some(0));
    }

    #[test]
    fn parents_by_hand() {
        let year = 365.25;
        let c = Catalog::new(&[
            (0.0, 0.0, 0.0, 4.0),
            (0.1 * year, 0.0, 10.0, 2.0),
            (0.2 * year, 0.0, 12.0, 2.0),
            (0.2 * year, 0.0, 0.0, 3.0),
        ]);
        let p = Params {
            fractal_dimension: 2.0,
            ..with_threshold(2e-3)
        };
        let found = c.neighbors(&p);
        // 0.1 10^2 10^-4 and 0.2 12^2 10^-4 (0.1 2^2 10^-2 is more)
        assert_eq!(found.parent, [-1, 0, 0, 0]);
        let eta = &found.nearest_neighbor_distance;
        assert!(eta[0].is_nan() && found.rescaled_time[0].is_nan());
        assert_relative_eq!(eta[1], 1e-3, max_relative = 1e-9);
        assert_relative_eq!(eta[2], 2.88e-3, max_relative = 1e-9);
        assert_relative_eq!(found.rescaled_time[1], 1e-3, max_relative = 1e-9);
        assert_relative_eq!(found.rescaled_distance[1], 1.0, max_relative = 1e-9);
        assert_eq!(found.clusters.cluster_id, [0, 0, 1, 0]);
        // At the threshold an event is not of the cluster.
        let same = |threshold| {
            let p = Params {
                threshold: Some(threshold),
                ..p.clone()
            };
            c.neighbors(&p).clusters.cluster_id[1] == 0
        };
        assert!(same(eta[1] * (1.0 + 1e-12)) && !same(eta[1]));
    }

    /// Of events at the same place, the parent is that of the least time.
    #[test]
    fn parents_at_the_same_place() {
        let c = Catalog::new(&[
            (0.0, 0.0, 0.0, 3.0),
            (5.0, 0.0, 0.0, 3.0),
            (9.0, 0.0, 0.0, 3.0),
        ]);
        assert_eq!(c.neighbors(&with_threshold(1e-9)).parent, [-1, 0, 1]);
    }

    #[test]
    fn the_boundary_of_two_known_populations() {
        let mut rng = Rng::new(1);
        let mut normal = |n: usize, (mean, spread): (f64, f64)| -> Vec<f64> {
            (0..n).map(|_| mean + spread * rng.normal()).collect()
        };
        for (n, low, high) in [
            ([20_000, 20_000], (-7.0, 0.8), (-3.0, 0.8)),
            ([5_000, 20_000], (-6.5, 1.0), (-3.0, 0.6)),
            ([20_000, 3_000], (-6.0, 0.7), (-3.0, 0.5)),
        ] {
            let mut x = normal(n[0], low);
            x.extend(normal(n[1], high));
            let part = |n: usize, (mean, spread): (f64, f64)| Normal {
                events: n as f64,
                mean,
                variance: spread * spread,
            };
            let (a, b) = (part(n[0], low), part(n[1], high));
            let found = boundary(x.clone(), MAX_STEPS).unwrap();
            let lead = a.log_density(found.at) - b.log_density(found.at);
            assert!(lead.abs() < 0.15, "{found:?}: {lead}");
            assert_eq!(found.doubt, None);
            let unfinished = boundary(x, 2).unwrap().doubt.unwrap();
            assert!(unfinished.ends_with("did not converge"), "{unfinished}");
        }
        for x in [vec![], vec![1.0], vec![1.0; 9]] {
            assert_eq!(boundary(x, MAX_STEPS), None);
        }
    }

    /// The fit gives a boundary for one population too, but doubts it.
    #[test]
    fn the_boundary_in_one_population() {
        let mut rng = Rng::new(2);
        let normal = (0..5000).map(|_| -5.0 + 0.3 * rng.normal()).collect();
        // (as the distances in a Poisson process are distributed)
        let poisson = (0..5000).map(|_| (-rng.uniform().ln()).log10()).collect();
        for x in [normal, poisson] {
            let doubt = boundary(x, MAX_STEPS).unwrap().doubt;
            assert_eq!(doubt, Some("the distances form one group, not two"));
        }
    }

    #[test]
    fn two_peaks_or_one() {
        let peaks = |events: f64, distance: f64, spread: f64| {
            let part = |events, mean, spread: f64| Normal {
                events,
                mean,
                variance: spread * spread,
            };
            two_peaks(&part(events, 0.0, 1.0), &part(1.0, distance, spread))
        };
        // Equal ones have two peaks if they are over two standard
        // deviations apart.
        assert!(peaks(1.0, 2.01, 1.0) && !peaks(1.0, 1.99, 1.0));
        assert!(peaks(1.0, 5.0, 0.01) && peaks(1.0, 0.5, 0.01));
        assert!(peaks(20.0, 5.0, 1.0) && !peaks(20.0, 2.5, 1.0));
    }

    #[test]
    fn bad_input() {
        let c = Catalog::new(&[(0.0, 0.0, 0.0, 4.0), (0.1, 0.0, 0.0, 2.0)]);
        let message = |e: Events| windows(&e).unwrap_err().to_string();
        let one = [1.0];
        assert_eq!(
            message(Events {
                latitude: &one,
                ..c.events()
            }),
            "latitude: must have length 2, got 1"
        );
        let bad = [0.0, 91.0];
        assert_eq!(
            message(Events {
                latitude: &bad,
                ..c.events()
            }),
            "latitude[1]: must be from -90 to 90, got 91"
        );
        let bad = [f64::NAN, 1.0];
        assert!(
            message(Events {
                time: &bad,
                ..c.events()
            })
            .starts_with("time[0]")
        );
        assert!(
            message(Events {
                longitude: &bad,
                ..c.events()
            })
            .starts_with("longitude[0]")
        );
        assert!(
            message(Events {
                magnitude: &bad,
                ..c.events()
            })
            .starts_with("magnitude[0]")
        );
        let p = Params::default();
        for (name, p) in [
            (
                "taumin",
                Params {
                    taumin: 0.0,
                    ..p.clone()
                },
            ),
            (
                "taumax",
                Params {
                    taumax: 1.0,
                    ..p.clone()
                },
            ),
            (
                "p1",
                Params {
                    p1: 1.0,
                    ..p.clone()
                },
            ),
            (
                "xk",
                Params {
                    xk: 1.5,
                    ..p.clone()
                },
            ),
            (
                "rfact",
                Params {
                    rfact: -1.0,
                    ..p.clone()
                },
            ),
            (
                "fractal_dimension",
                Params {
                    fractal_dimension: 0.0,
                    ..p.clone()
                },
            ),
            (
                "b_value",
                Params {
                    b_value: f64::NAN,
                    ..p.clone()
                },
            ),
            (
                "threshold",
                Params {
                    threshold: Some(0.0),
                    ..p.clone()
                },
            ),
        ] {
            let message = p.validate().unwrap_err().to_string();
            assert!(message.starts_with(&format!("{name}: ")), "{message}");
        }
        let error = nearest_neighbors(&c.events(), &p).unwrap_err().to_string();
        assert!(error.starts_with("threshold: cannot be found"), "{error}");
    }

    /// The windows by their definition, over all pairs of events.
    fn windows_by_definition(c: &Catalog) -> Vec<bool> {
        let n = c.time.len();
        let mut mainshock = vec![true; n];
        let mut from_largest: Vec<usize> = (0..n).collect();
        // (of equal ones the first in time)
        let size = |k: usize| (-c.magnitude[k], c.time[k]);
        from_largest.sort_by(|&a, &b| size(a).partial_cmp(&size(b)).unwrap());
        for (k, &i) in from_largest.iter().enumerate() {
            let (radius, duration) = gardner_knopoff(c.magnitude[i]);
            for &j in &from_largest[k + 1..] {
                let wait = c.time[j] - c.time[i];
                let inside = wait >= 0.0 && wait <= duration && separation(c, i, j) <= radius;
                if mainshock[i] && inside {
                    mainshock[j] = false;
                }
            }
        }
        mainshock
    }

    /// The great circle (m) by the haversine.
    fn separation(c: &Catalog, i: usize, j: usize) -> f64 {
        let (a, b) = (c.latitude[i].to_radians(), c.latitude[j].to_radians());
        let half = |x: f64| (0.5 * x).sin().powi(2);
        let east = (c.longitude[i] - c.longitude[j]).to_radians();
        2.0 * EARTH_RADIUS * (half(a - b) + a.cos() * b.cos() * half(east)).sqrt().asin()
    }

    /// Clusters as sets of events: whether each pair is of one.
    fn together(ids: &[i64]) -> Vec<bool> {
        ids.iter()
            .flat_map(|a| ids.iter().map(move |b| a == b))
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn windows_are_as_defined(seed in 0u64..1 << 40) {
            let c = random(seed, 150);
            prop_assert_eq!(c.windows().is_mainshock, windows_by_definition(&c));
        }

        #[test]
        fn parents_are_the_nearest_of_all(seed in 0u64..1 << 40, d in 1.0f64..3.0, b in 0.5f64..1.5) {
            let c = random(seed, 120);
            let p = Params { fractal_dimension: d, b_value: b, ..with_threshold(1e-4) };
            let found = c.neighbors(&p);
            for j in 0..c.time.len() {
                let eta = |i: usize| {
                    let years = (c.time[j] - c.time[i]) / YEAR;
                    let km = separation(&c, i, j) / 1000.0;
                    years * km.powf(d) * 10f64.powf(-b * c.magnitude[i])
                };
                let earlier = (0..c.time.len()).filter(|&i| c.time[i] < c.time[j]);
                match earlier.min_by(|&a, &b| eta(a).total_cmp(&eta(b))) {
                    None => prop_assert_eq!(found.parent[j], -1),
                    Some(i) => {
                        prop_assert_eq!(found.parent[j], i as i64);
                        let got = found.nearest_neighbor_distance[j];
                        prop_assert!((got / eta(i) - 1.0).abs() < 1e-6);
                        let ids = &found.clusters.cluster_id;
                        prop_assert!(got >= 1e-4 || ids[i] == ids[j]);
                    }
                }
            }
            // A cluster of n events has n - 1 links.
            let links = found.nearest_neighbor_distance.iter().filter(|&&x| x < 1e-4).count();
            let clusters = found.clusters.cluster_id.iter().max().unwrap() + 1;
            prop_assert_eq!(links + clusters as usize, c.time.len());
        }

        /// The order of the events, the date and the meridian do not matter,
        /// and each cluster has one main shock, its largest event (of equal
        /// ones the first in time).
        #[test]
        fn only_the_events_matter(seed in 0u64..1 << 40, turn in -400.0f64..400.0, later in -1e9f64..1e9) {
            let c = random(seed, 150);
            let mut rng = Rng::new(seed);
            let mut order: Vec<(f64, usize)> = (0..150).map(|k| (rng.uniform(), k)).collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let order: Vec<usize> = order.into_iter().map(|x| x.1).collect();
            let mut moved = c.permuted(&order);
            moved.longitude.iter_mut().for_each(|x| *x += turn);
            moved.time.iter_mut().for_each(|t| *t += later);
            let larger = |&a: &usize, &b: &usize| {
                let size = c.magnitude[a].total_cmp(&c.magnitude[b]);
                size.then(c.time[b].total_cmp(&c.time[a]))
            };
            let p = with_threshold(1e-4);
            for method in [
                &|c: &Catalog| c.windows() as Clusters,
                &|c: &Catalog| c.links(&p),
                &|c: &Catalog| c.neighbors(&p).clusters,
            ] as [&dyn Fn(&Catalog) -> Clusters; 3] {
                let (one, other) = (method(&c), method(&moved));
                let put = |v: &[i64]| -> Vec<i64> { order.iter().map(|&k| v[k]).collect() };
                prop_assert_eq!(together(&put(&one.cluster_id)), together(&other.cluster_id));
                for cluster in 0..=*one.cluster_id.iter().max().unwrap() {
                    let members = (0..150).filter(|&k| one.cluster_id[k] == cluster);
                    let largest = members.clone().max_by(larger);
                    let mainshocks: Vec<usize> = members.filter(|&k| one.is_mainshock[k]).collect();
                    prop_assert_eq!(mainshocks, vec![largest.unwrap()]);
                }
            }
        }
    }
}
