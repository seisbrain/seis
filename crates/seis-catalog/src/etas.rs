//! ETAS, the model of background earthquakes and the aftershocks that every
//! earthquake can have, which have aftershocks of their own (Ogata, 1998).
//!
//! * [`fit`]: the parameters that explain a catalog best, with their
//!   uncertainties, and for each event how probably it is a background event
//!   and which event probably triggered it.
//! * [`simulate`]: a random catalog with given parameters, on its own or as
//!   the continuation of another.
//!
//! The model is that of `etas` 4.1.0 by Leila Mizrahi and others (ETH Zurich,
//! MIT licence, `LICENSE-ETAS`), from which its equations are ported, as is
//! the distance beyond which events are unrelated. An event of magnitude `m`
//! has `k exp(alpha (m - m0))` direct aftershocks on average, for a reference
//! magnitude `m0`. Their density in time falls as `(t + c)^-p exp(-t / tau)`
//! and in space as `(r^2 + d exp(gamma (m - m0)))^-q`, with the time `t` and
//! the epicentral distance `r` from it.
//!
//! The way to the parameters is another one: Newton's method on the
//! likelihood of the events in the region, with its exact derivatives.

use nalgebra::{Cholesky, SMatrix, SVector};
use rayon::prelude::*;
use seis_check::{CheckError, Result, each, finite, nonnegative, not_nan, positive, require};
use seis_core::geo;
use seis_core::geom::dot;
use seis_core::rng::Rng;
use std::f64::consts::{LN_10, PI, TAU};

use crate::decluster::{DAY, Events, Timeline};
use crate::magnitude::{self, BValue, b_value, check_magnitudes};

/// Radius of the sphere (km).
const EARTH_RADIUS: f64 = 6371.0;
/// Square metres of a square kilometre.
const M2: f64 = 1e6;

/// Half the width of a 95 % interval, in standard deviations.
const TWO_SIDED_95: f64 = 1.959_963_984_540_054;

/// Pairs of events farther apart than this many lengths of the rupture of the
/// earlier one are left out, but none nearer than `NEAR` (km): below magnitude
/// 3.6 the errors of the locations spread aftershocks wider than ruptures do.
const LENGTHS: f64 = 100.0;
const NEAR: f64 = 50.0;

/// The length (km) of the rupture of an earthquake of magnitude `m` below the
/// surface, for all types of faults (Wells and Coppersmith, 1994).
fn rupture_length(m: f64) -> f64 {
    10f64.powf(0.59 * m - 2.44)
}

/// The numbers that describe the model, in the units of users.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Model {
    /// Background events a day in the whole region.
    pub background_rate: f64,
    /// The mean number of direct aftershocks of an event of the reference
    /// magnitude, at any time and place.
    pub k: f64,
    /// How the logarithm of that number grows with magnitude.
    pub alpha: f64,
    /// The time (s) before which the rate of aftershocks is nearly constant.
    pub c: f64,
    pub p: f64,
    /// The time (s) after which aftershocks end; may be infinite with `p`
    /// above 1.
    pub tau: f64,
    /// The square (m^2) of the distance within which the density of the
    /// aftershocks of an event of the reference magnitude is nearly constant.
    pub d: f64,
    /// How the logarithm of that square grows with magnitude.
    pub gamma: f64,
    pub q: f64,
    pub b_value: f64,
    /// The smallest magnitude of the events of the model.
    pub reference_magnitude: f64,
}

impl Model {
    /// Check the values.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("k", self.k),
            ("c", self.c),
            ("d", self.d),
            ("b_value", self.b_value),
        ] {
            positive(name, value)?;
        }
        nonnegative("background_rate", self.background_rate)?;
        finite("alpha", self.alpha)?;
        finite("gamma", self.gamma)?;
        positive("p", self.p)?;
        require("tau", self.tau, self.tau > 0.0, "must be positive")?;
        let ends = self.p > 1.0 || self.tau < f64::INFINITY;
        require("tau", self.tau, ends, "must be finite unless p is above 1")?;
        let q = self.q;
        require(
            "q",
            q,
            q > 1.0 && q.is_finite(),
            "must be finite and above 1",
        )?;
        check_magnitudes("reference_magnitude", &[self.reference_magnitude])
    }
}

/// A parameter with what the catalog says about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    pub name: &'static str,
    pub value: f64,
    /// Its standard deviation.
    pub uncertainty: f64,
    /// The interval that holds the truth in 95 % of the catalogs.
    pub lower: f64,
    pub upper: f64,
    /// How much of the value comes from the catalog (1) and not from what was
    /// assumed before (0); NaN where nothing was.
    pub resolution: f64,
}

/// The result of [`fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub parameters: Vec<Estimate>,
    /// Whether the search ended at the best parameters.
    pub converged: bool,
    /// The area of the region (m^2).
    pub area: f64,
    /// The positions of the events used, in the order of the events given;
    /// the columns that follow have a value for each.
    pub event: Vec<i64>,
    /// NaN for the events that only trigger others.
    pub background_probability: Vec<f64>,
    /// The position of the event that most probably triggered it, -1 for
    /// none.
    pub parent: Vec<i64>,
    pub parent_probability: Vec<f64>,
    /// The number of its direct aftershocks in the catalog: the sum of the
    /// probabilities that it triggered each.
    pub n_aftershocks: Vec<f64>,
    /// The number that the model expects for its magnitude, in the region
    /// and until the end.
    pub expected_aftershocks: Vec<f64>,
}

/// Settings of [`fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// The first and the last time (s) of the events that the model explains;
    /// by default those of all events given, small ones too. Earlier events
    /// trigger only.
    pub time_min: Option<f64>,
    pub time_max: Option<f64>,
    /// Width of the bins that magnitudes are rounded to.
    pub magnitude_bin: f64,
    /// Fit as `etas` does, for the tests: with all aftershocks of an event in
    /// the region, pairs up to 100 rupture lengths apart, and nothing assumed
    /// about the parameters.
    pub as_original: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            time_min: None,
            time_max: None,
            magnitude_bin: magnitude::Params::default().magnitude_bin,
            as_original: false,
        }
    }
}

// --------------------------------------------------------------------------
// Values with their derivatives
// --------------------------------------------------------------------------

/// A number with its first and second derivatives by `P` parameters.
#[derive(Clone, Copy, Debug)]
struct Jet<const P: usize> {
    value: f64,
    first: SVector<f64, P>,
    second: SMatrix<f64, P, P>,
}

impl<const P: usize> Jet<P> {
    fn zero() -> Self {
        Self {
            value: 0.0,
            first: SVector::zeros(),
            second: SMatrix::zeros(),
        }
    }

    /// Add another, times `weight`.
    fn add(&mut self, weight: f64, other: &Self) {
        self.value += weight * other.value;
        self.first += weight * other.first;
        self.second += weight * other.second;
    }

    /// Add the number whose logarithm is `ln`, times `weight`.
    fn add_exp(&mut self, weight: f64, ln: &Self) {
        let w = weight * ln.value.exp();
        self.value += w;
        for j in 0..P {
            let slope = w * ln.first[j];
            self.first[j] += slope;
            for i in 0..P {
                self.second[(i, j)] += slope * ln.first[i] + w * ln.second[(i, j)];
            }
        }
    }

    /// The logarithm, of a positive number.
    fn ln(&self) -> Self {
        let first = self.first / self.value;
        Self {
            value: self.value.ln(),
            first,
            second: self.second / self.value - first * first.transpose(),
        }
    }
}

/// Points and weights of Gauss's quadrature from -1 to 1.
const GAUSS: [(f64, f64); 5] = [
    (0.0, 128.0 / 225.0),
    (-0.538_469_310_105_683, 0.478_628_670_499_366_5),
    (0.538_469_310_105_683, 0.478_628_670_499_366_5),
    (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
    (0.906_179_845_938_664, 0.236_926_885_056_189_1),
];

/// Points from `from` to `to` and their weights, for integrals of functions
/// that are smooth over `step`.
fn quadrature(from: f64, to: f64, step: f64) -> impl Iterator<Item = (f64, f64)> {
    // (limited, so that an infinite range ends, in a sum that is no number)
    let n = ((to - from) / step).ceil().clamp(1.0, 1e4);
    let half = 0.5 * (to - from) / n;
    (0..n as usize).flat_map(move |i| {
        let middle = from + (2 * i + 1) as f64 * half;
        GAUSS.map(|(x, w)| (middle + half * x, half * w))
    })
}

// --------------------------------------------------------------------------
// The laws of the aftershocks
// --------------------------------------------------------------------------

/// The parameters that a fit finds, with times in days and lengths in km: the
/// logarithms of the background rate and of the rate of aftershocks, alpha,
/// ln c, p, ln tau, ln d, gamma and ln rho, for `rho = q - 1`. The rate of
/// aftershocks is that a day after an event of the reference magnitude, but
/// for the taper: catalogs tell it better than `k`.
const N: usize = 9;
type Vector = SVector<f64, N>;
type Matrix = SMatrix<f64, N, N>;

/// The laws of the aftershocks of an event. The functions give logarithms.
#[derive(Clone, Copy, Debug)]
struct Law {
    ln_rate: f64,
    alpha: f64,
    c: f64,
    p: f64,
    tau: f64,
    ln_d: f64,
    gamma: f64,
    rho: f64,
}

impl Law {
    fn new(theta: &Vector) -> Self {
        Self {
            ln_rate: theta[1],
            alpha: theta[2],
            c: theta[3].exp(),
            p: theta[4],
            tau: theta[5].exp(),
            ln_d: theta[6],
            gamma: theta[7],
            rho: theta[8].exp(),
        }
    }

    /// The decay with the time (days) after an event, by ln c, p and ln tau.
    fn time(&self, t: f64) -> Jet<3> {
        let (ln, x, aged) = ((t + self.c).ln(), self.c / (t + self.c), t / self.tau);
        let slope = -self.p * x;
        Jet {
            value: -self.p * ln - aged,
            first: [slope, -ln, aged].into(),
            second: [
                [slope * (1.0 - x), -x, 0.0],
                [-x, 0.0, 0.0],
                [0.0, 0.0, -aged],
            ]
            .into(),
        }
    }

    /// The square (km^2) of the size of the zone of the aftershocks of an event
    /// `m` above the reference magnitude.
    fn zone(&self, m: f64) -> f64 {
        (self.ln_d + self.gamma * m).exp()
    }

    /// The part of the aftershocks at distances of more than the square root of
    /// `r2` (km^2), by the logarithms of the zone and of rho.
    fn beyond(&self, zone: f64, r2: f64) -> Jet<2> {
        let near = zone / (r2 + zone);
        let ln = self.rho * near.ln();
        let far = self.rho * (1.0 - near);
        Jet {
            value: ln,
            first: [far, ln].into(),
            second: [[-far * near, far], [far, ln]].into(),
        }
    }

    /// Their density (per km^2) there.
    fn space(&self, zone: f64, r2: f64) -> Jet<2> {
        let near = zone / (r2 + zone);
        let mut ln = self.beyond(zone, r2);
        ln.value += (self.rho / (PI * (r2 + zone))).ln();
        ln.first += SVector::from([-near, 1.0]);
        ln.second[(0, 0)] -= near * (1.0 - near);
        ln
    }

    /// The rate of the aftershocks of an event `m` above the reference
    /// magnitude, from its decay in time and its density in space, by all
    /// parameters but the background rate.
    fn aftershocks(&self, m: f64, time: &Jet<3>, space: &Jet<2>) -> Jet<8> {
        let (t, s) = (&time.first, &space.first);
        let (tt, ss) = (&time.second, &space.second);
        let mut second = SMatrix::<f64, 8, 8>::zeros();
        second.fixed_view_mut::<3, 3>(2, 2).copy_from(tt);
        // The zone depends on ln d and, m times as much, on gamma.
        let (zone, both, shape) = (ss[(0, 0)], ss[(0, 1)], ss[(1, 1)]);
        second.fixed_view_mut::<3, 3>(5, 5).copy_from(
            &[
                [zone, m * zone, both],
                [m * zone, m * m * zone, m * both],
                [both, m * both, shape],
            ]
            .into(),
        );
        Jet {
            value: self.ln_rate + self.alpha * m + time.value + space.value,
            first: [1.0, m, t[0], t[1], t[2], s[0], m * s[0], s[1]].into(),
            second,
        }
    }

    /// Add the integral of the decay from `from` to `to` (days) to `sum`.
    fn add_time(&self, sum: &mut Jet<3>, from: f64, to: f64) {
        // (in the logarithm of the time plus c, in which it is smooth)
        let begin = from + self.c;
        for (x, weight) in quadrature(0.0, ((to - from) / begin).ln_1p(), 0.5) {
            sum.add_exp(
                weight * begin * x.exp(),
                &self.time(from + begin * x.exp_m1()),
            );
        }
    }

    /// The integral of the decay over all times, by ln c, p and ln tau, for a
    /// finite tau.
    fn all_time(&self) -> Jet<3> {
        let mut sum = Jet::zero();
        self.add_time(&mut sum, 0.0, 50.0 * self.tau);
        sum.ln()
    }

    /// Its logarithm for any tau.
    fn ln_all_time(&self) -> f64 {
        if self.tau < f64::INFINITY {
            self.all_time().value
        } else {
            (1.0 - self.p) * self.c.ln() - (self.p - 1.0).ln()
        }
    }
}

// --------------------------------------------------------------------------
// Places
// --------------------------------------------------------------------------

/// The square of a distance on the sphere (km^2) from that of the chord
/// between two unit vectors.
fn squared_distance(chord2: f64) -> f64 {
    // (the series of the arcsine is exact to 1e-6 up to 1000 km)
    let angle2 = if chord2 < 0.03 {
        chord2 * (1.0 + chord2 * (1.0 / 12.0 + chord2 / 90.0))
    } else {
        (2.0 * (0.5 * chord2.sqrt()).min(1.0).asin()).powi(2)
    };
    EARTH_RADIUS * EARTH_RADIUS * angle2
}

/// The square of the chord of a distance (km), that of the whole sphere at
/// most.
fn squared_chord(distance: f64) -> f64 {
    let half = (0.5 * distance / EARTH_RADIUS).min(0.5 * PI);
    (2.0 * half.sin()).powi(2)
}

fn chord2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    dot(&d, &d)
}

/// The place (degrees) at a distance (km) and an azimuth (radians) from
/// another.
fn destination(latitude: f64, longitude: f64, distance: f64, azimuth: f64) -> (f64, f64) {
    let (sin, cos) = latitude.to_radians().sin_cos();
    let (sin_d, cos_d) = (distance / EARTH_RADIUS).sin_cos();
    let north = cos * cos_d - sin * sin_d * azimuth.cos();
    let east = sin_d * azimuth.sin();
    let up = sin * cos_d + cos * sin_d * azimuth.cos();
    let turn = east.atan2(north).to_degrees();
    let latitude = up.atan2(north.hypot(east)).to_degrees();
    (latitude, geo::wrap_dlon(longitude + turn))
}

/// The polygon whose events a model explains. Its sides are straight in
/// latitude and longitude, so that four corners can be along parallels.
#[derive(Clone, Debug)]
pub struct Region {
    /// Latitudes and longitudes (degrees) of the corners.
    corners: Vec<(f64, f64)>,
    /// The longitude in the middle of the region.
    middle: f64,
    /// Points on the outline (degrees), counter-clockwise: the first is also
    /// the last.
    outline: Vec<(f64, f64)>,
    /// Square kilometres.
    area: f64,
}

/// The least and the largest of numbers.
fn ends(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
        (a.min(x), b.max(x))
    })
}

type Corner = (f64, f64);

/// The turn from `q` to `r` as seen from `p`: 0 if they are in line.
fn turn(p: Corner, q: Corner, r: Corner) -> f64 {
    (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
}

/// Whether two sides cross or touch, each between two corners.
fn touch((a, b): (Corner, Corner), (c, d): (Corner, Corner)) -> bool {
    let apart = |a: f64, b: f64, c: f64, d: f64| a.max(b) < c.min(d) || c.max(d) < a.min(b);
    !apart(a.0, b.0, c.0, d.0)
        && !apart(a.1, b.1, c.1, d.1)
        && turn(a, b, c) * turn(a, b, d) <= 0.0
        && turn(c, d, a) * turn(c, d, b) <= 0.0
}

/// The longest step (degrees) between points on the outline of a region.
const OUTLINE_STEP: f64 = 1.0;
/// A side bent by no more than this (km) on a map counts as straight.
const LEAST_BEND: f64 = 1e-6;
/// The most places that are tried for one inside a region: enough for the
/// smallest part of its box that a region may have.
const MAX_TRIES: usize = 10_000_000;

impl Region {
    /// The region with the given corners, each a latitude and a longitude
    /// (degrees), in either direction. The longitudes of one across the
    /// antimeridian go on beyond 180.
    pub fn new(corners: &[[f64; 2]]) -> Result<Self> {
        let latitudes = corners.iter().map(|c| &c[0]);
        each(
            "region",
            latitudes,
            "must have latitudes from -90 to 90, each before its longitude",
            |x| x.abs() <= 90.0,
        )?;
        let longitudes = corners.iter().map(|c| &c[1]);
        each("region", longitudes, "must have finite longitudes", |x| {
            x.is_finite()
        })?;
        let mut corners: Vec<_> = corners.iter().map(|&[lat, lon]| (lat, lon)).collect();
        corners.dedup();
        if corners.len() > 1 && corners.first() == corners.last() {
            corners.pop();
        }
        let n = corners.len();
        require("region", n, n >= 3, "must have at least 3 corners")?;
        let (south, north) = ends(corners.iter().map(|c| c.0));
        let (west, east) = ends(corners.iter().map(|c| c.1));
        let rule = "must be at most 180 degrees of longitude wide";
        require("region", east - west, east - west <= 180.0, rule)?;
        let side = |i: usize| (corners[i], corners[(i + 1) % n]);
        // (neighbours share a corner; one that goes back along the other
        // touches a third side too)
        let touches = |i: usize| (i + 2..(n + i - 1).min(n)).any(|j| touch(side(i), side(j)));
        if (0..n).any(touches) {
            let rule = "must not have sides that cross or touch";
            return Err(CheckError::new("region", rule));
        }
        let (mut twice, mut area, mut outline) = (0.0, 0.0, Vec::new());
        for (i, &(lat, lon)) in corners.iter().enumerate() {
            let next = corners[(i + 1) % n];
            let (up, right) = (next.0 - lat, next.1 - lon);
            // The mean sine of the latitude along the side, times its width.
            let half = 0.5 * up.to_radians();
            let sinc = if half == 0.0 { 1.0 } else { half.sin() / half };
            area -= (lat + 0.5 * up).to_radians().sin() * sinc * right.to_radians();
            twice += (lon - west) * up - (lat - south) * right;
            let steps = (up.abs().max(right.abs()) / OUTLINE_STEP).ceil().max(1.0);
            outline.extend((0..steps as usize).map(|k| {
                let part = k as f64 / steps;
                (lat + part * up, lon + part * right)
            }));
        }
        let box_area = (east - west) * (north - south);
        let wide = twice.abs() > 2e-5 * box_area;
        require("region", twice.abs() / 2.0, wide, "must have an area")?;
        if twice < 0.0 {
            outline.reverse();
        }
        outline.push(outline[0]);
        Ok(Self {
            corners,
            middle: 0.5 * (west + east),
            outline,
            area: area.abs() * EARTH_RADIUS * EARTH_RADIUS,
        })
    }

    /// Whether a place (degrees, the longitude in any turn) is inside.
    pub fn contains(&self, latitude: f64, longitude: f64) -> bool {
        let longitude = self.middle + geo::wrap_dlon(longitude - self.middle);
        let mut inside = false;
        let mut last = self.corners[self.corners.len() - 1];
        for &(lat, lon) in &self.corners {
            if (lat > latitude) != (last.0 > latitude) {
                let part = (latitude - lat) / (last.0 - lat);
                inside ^= longitude < lon + part * (last.1 - lon);
            }
            last = (lat, lon);
        }
        inside
    }

    /// A random place inside.
    fn random(&self, rng: &mut Rng) -> Result<(f64, f64)> {
        let (south, north) = ends(self.corners.iter().map(|c| c.0.to_radians().sin()));
        let (west, east) = ends(self.corners.iter().map(|c| c.1));
        for _ in 0..MAX_TRIES {
            let up = south + (north - south) * rng.uniform();
            let latitude = up.clamp(-1.0, 1.0).asin().to_degrees();
            let longitude = west + (east - west) * rng.uniform();
            if self.contains(latitude, longitude) {
                return Ok((latitude, geo::wrap_dlon(longitude)));
            }
        }
        Err(CheckError::new("region", "must have an area"))
    }

    /// The part of the aftershocks around a place that are inside and at most
    /// the square root of `reach2` (km^2) from it: their distribution
    /// integrated along the outline, over the directions from the place.
    fn holds(&self, law: &Law, zone: f64, place: (f64, f64), reach2: f64) -> Jet<2> {
        let [east, north, up] = geo::local_axes(place.0, place.1);
        // A point on a map with true distances and directions from the place.
        let on_map = |(latitude, longitude): (f64, f64)| {
            let q = geo::unit_vector(latitude, longitude);
            let (x, y) = (dot(&q, &east), dot(&q, &north));
            let far = x.hypot(y);
            let scale = if far > 0.0 {
                EARTH_RADIUS * far.atan2(dot(&q, &up)) / far
            } else {
                0.0
            };
            (scale * x, scale * y)
        };
        let mut part = Jet::zero();
        let mut turned = 0.0;
        let mut from = self.outline[0];
        let mut a = on_map(from);
        let mut ahead = Vec::new();
        for &corner in &self.outline[1..] {
            ahead.push((corner, on_map(corner)));
            while let Some(&(to, b)) = ahead.last() {
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let length = dx.hypot(dy);
                // A side is straight in latitude and longitude, as in
                // `contains`, and so bent on the map, by this at most. It is
                // halved until that is little for its distance.
                let bend = 0.25 * length * (to.1 - from.1).to_radians().abs();
                let at = -(a.0 * dx + a.1 * dy) / (length * length);
                let at = at.clamp(0.0, 1.0);
                let nearest = (a.0 + at * dx).hypot(a.1 + at * dy);
                if bend > (0.01 * nearest).max(LEAST_BEND) {
                    let middle = (0.5 * (from.0 + to.0), 0.5 * (from.1 + to.1));
                    ahead.push((middle, on_map(middle)));
                    continue;
                }
                let cross = a.0 * b.1 - a.1 * b.0;
                if cross != 0.0 {
                    let distance = cross.abs() / length;
                    let along = |v: (f64, f64)| (v.0 * dx + v.1 * dy) / length / distance;
                    let sign = cross.signum() / TAU;
                    turned += sign * (along(b).atan() - along(a).atan());
                    // (the variable in which the integral is as smooth for a
                    // place on the outline as for one far from it)
                    for (x, weight) in quadrature(along(a).asinh(), along(b).asinh(), 1.0) {
                        let cosh = x.cosh();
                        let r2 = (distance * cosh).powi(2).min(reach2);
                        part.add_exp(-sign * weight / cosh, &law.beyond(zone, r2));
                    }
                }
                (from, a) = (to, b);
                ahead.pop();
            }
        }
        part.value += turned;
        part
    }
}

// --------------------------------------------------------------------------
// The likelihood
// --------------------------------------------------------------------------

/// Events that one thread takes at a time. Their sums are added in one order,
/// so that results do not depend on the number of threads.
const BLOCK: usize = 32;

/// The sum over blocks of `n` things of what `of` adds for each.
fn total(n: usize, of: impl Fn(usize, &mut Jet<N>) + Sync) -> Jet<N> {
    let block = |b: usize| {
        let mut sum = Jet::zero();
        (b * BLOCK..((b + 1) * BLOCK).min(n)).for_each(|i| of(i, &mut sum));
        sum
    };
    let blocks: Vec<_> = (0..n.div_ceil(BLOCK)).into_par_iter().map(block).collect();
    let mut all = Jet::zero();
    blocks.iter().for_each(|sum| all.add(1.0, sum));
    all
}

/// The events of a model, in the order of time.
struct Problem<'a> {
    region: &'a Region,
    /// Their positions in the events given.
    order: Vec<usize>,
    reference_magnitude: f64,
    b_value: BValue,
    /// Days that the model explains.
    duration: f64,
    /// Days after the start, negative for events before it.
    time: Vec<f64>,
    place: Vec<(f64, f64)>,
    unit: Vec<[f64; 3]>,
    /// Magnitudes above the reference magnitude.
    above: Vec<f64>,
    /// The square of the chord of the longest distance of the aftershocks of
    /// each.
    reach: Vec<f64>,
    /// The events that the model explains, each with the number of earlier
    /// ones.
    targets: Vec<(usize, usize)>,
    /// The times (days) from an event to the start and to the end, and to
    /// itself (0), in their order, and where those of each event are.
    delays: Vec<f64>,
    from: Vec<usize>,
    to: Vec<usize>,
    as_original: bool,
}

impl<'a> Problem<'a> {
    fn new(
        events: &Events,
        completeness_magnitude: f64,
        region: &'a Region,
        params: &Params,
    ) -> Result<Self> {
        let e = Timeline::new(events)?;
        let bins = magnitude::Params {
            magnitude_bin: params.magnitude_bin,
            ..magnitude::Params::default()
        };
        let reference_magnitude = magnitude::lowest(completeness_magnitude, &bins)?;
        let least = reference_magnitude - 1e-4 * params.magnitude_bin;
        let large: Vec<usize> = (0..e.len()).filter(|&i| e.magnitude[i] >= least).collect();
        if large.is_empty() {
            let rule = "must not be above all magnitudes";
            let error = CheckError::new("completeness_magnitude", rule);
            return Err(error.got(completeness_magnitude));
        }
        let start = finite("time_min", params.time_min.unwrap_or(e.time[0]))?;
        let end = finite("time_max", params.time_max.unwrap_or(e.time[e.len() - 1]))?;
        require("time_max", end, end > start, "must be after time_min")?;
        let used: Vec<usize> = large.into_iter().filter(|&i| e.time[i] <= end).collect();

        let order: Vec<usize> = used.iter().map(|&i| e.order[i]).collect();
        let place = |&k: &usize| (events.latitude[k], events.longitude[k]);
        let place: Vec<(f64, f64)> = order.iter().map(place).collect();
        let magnitude: Vec<f64> = used.iter().map(|&i| e.magnitude[i]).collect();
        let time: Vec<f64> = used.iter().map(|&i| (e.time[i] - start) / DAY).collect();
        let explained = |k: &usize| time[*k] >= 0.0 && region.contains(place[*k].0, place[*k].1);
        let targets: Vec<usize> = (0..used.len()).filter(explained).collect();
        if !place.iter().any(|p| region.contains(p.0, p.1)) {
            let rule = "must have events of the completeness magnitude or larger in it \
                (a corner is a latitude, then a longitude)";
            return Err(CheckError::new("region", rule).got("none"));
        }
        let explained: Vec<f64> = targets.iter().map(|&k| magnitude[k]).collect();
        let b_value = b_value(&explained, completeness_magnitude, &bins)?;

        let duration = (end - start) / DAY;
        let from: Vec<f64> = time.iter().map(|t| (-t).max(0.0)).collect();
        let to: Vec<f64> = time.iter().map(|t| duration - t).collect();
        let mut delays = [&from[..], &to].concat();
        delays.sort_by(f64::total_cmp);
        let find = |t: &f64| delays.partition_point(|x| x < t);
        let mut problem = Self {
            region,
            order,
            reference_magnitude,
            b_value,
            duration,
            unit: used.iter().map(|&i| e.epicentre[i]).collect(),
            above: magnitude.iter().map(|m| m - reference_magnitude).collect(),
            reach: Vec::new(),
            targets: targets
                .iter()
                .map(|&k| (k, time.partition_point(|&t| t < time[k])))
                .collect(),
            from: from.iter().map(find).collect(),
            to: to.iter().map(find).collect(),
            delays,
            place,
            time,
            as_original: params.as_original,
        };
        let near = if params.as_original { 0.0 } else { NEAR };
        problem.set_reach(LENGTHS, near);
        Ok(problem)
    }

    /// Leave out the pairs farther apart than `lengths` ruptures and `near`
    /// (km).
    fn set_reach(&mut self, lengths: f64, near: f64) {
        let length = |m| lengths * rupture_length(self.reference_magnitude + m);
        let chord2 = |&m: &f64| squared_chord(length(m).max(near));
        self.reach = self.above.iter().map(chord2).collect();
    }

    /// The logarithm of the rate of the direct aftershocks of event `i` at
    /// event `j`, if that is near enough.
    fn rate(&self, law: &Law, zone: &[f64], i: usize, j: usize) -> Option<Jet<8>> {
        let chord2 = chord2(&self.unit[i], &self.unit[j]);
        (chord2 <= self.reach[i]).then(|| {
            let time = law.time(self.time[j] - self.time[i]);
            let space = law.space(zone[i], squared_distance(chord2));
            law.aftershocks(self.above[i], &time, &space)
        })
    }

    /// The square (km^2) of the size of the zone of each event.
    fn zones(&self, law: &Law) -> Vec<f64> {
        self.above.iter().map(|&m| law.zone(m)).collect()
    }

    /// The expected number of direct aftershocks of each event in the region
    /// and time of the model.
    fn expected(&self, law: &Law, zone: &[f64]) -> Vec<Jet<8>> {
        let mut sum = Jet::zero();
        let mut last = 0.0;
        let mut until = Vec::with_capacity(self.delays.len());
        for &t in &self.delays {
            law.add_time(&mut sum, last, t);
            last = t;
            until.push(sum);
        }
        let of = |i: usize| {
            let mut time = until[self.to[i]];
            time.add(-1.0, &until[self.from[i]]);
            let mut part = Jet::zero();
            if self.as_original {
                part.value = 1.0;
            } else {
                let reach2 = squared_distance(self.reach[i]);
                part = self.region.holds(law, zone[i], self.place[i], reach2);
            }
            let mut n = Jet::zero();
            // (an event far outside has none, but for rounding errors)
            let none = time.value <= 0.0 || part.value <= 1e-12;
            if !none {
                n.add_exp(1.0, &law.aftershocks(self.above[i], &time.ln(), &part.ln()));
            }
            n
        };
        (0..self.time.len()).into_par_iter().map(of).collect()
    }

    /// The logarithm of the likelihood of the events.
    fn likelihood(&self, theta: &Vector) -> Jet<N> {
        let law = Law::new(theta);
        let zone = self.zones(&law);
        let background = theta[0].exp();
        let density = background / self.region.area;
        let mut all = total(self.targets.len(), |t, sum| {
            let (j, earlier) = self.targets[t];
            let mut rate = Jet::zero();
            for i in 0..earlier {
                if let Some(ln) = self.rate(&law, &zone, i, j) {
                    rate.add_exp(1.0, &ln);
                }
            }
            sum.add(1.0, &with_background(density, &rate).ln());
        });
        let expected = self.expected(&law, &zone);
        let triggered = total(expected.len(), |i, sum| {
            sum.add(1.0, &with_background(0.0, &expected[i]));
        });
        all.add(-1.0, &triggered);
        let n_background = background * self.duration;
        all.add(-1.0, &with_background(n_background, &Jet::zero()));
        all
    }

    /// The best parameters, and what the model says about each event.
    fn fit(&self) -> Fit {
        let prior = Prior::new(self);
        let (theta, covariance, converged) =
            maximise(|theta| self.likelihood(theta), &prior, !self.as_original);
        let law = Law::new(&theta);
        let zone = self.zones(&law);
        let density = theta[0].exp() / self.region.area;
        let rate = |i, j| {
            self.rate(&law, &zone, i, j)
                .map_or(0.0, |ln| ln.value.exp())
        };
        // The rate at each event explained, and the most that one earlier
        // event adds to it.
        let origin = |&(j, earlier): &(usize, usize)| {
            let (mut all, mut most, mut parent) = (density, 0.0, None);
            for i in 0..earlier {
                let rate = rate(i, j);
                all += rate;
                if rate > most {
                    (most, parent) = (rate, Some(i));
                }
            }
            (all, most, parent)
        };
        let origins: Vec<_> = self.targets.par_iter().map(origin).collect();
        let triggered = |i: usize| -> f64 {
            let later = self.targets.partition_point(|&(_, earlier)| earlier <= i);
            let pairs = self.targets[later..].iter().zip(&origins[later..]);
            pairs.map(|(&(j, _), (all, ..))| rate(i, j) / all).sum()
        };
        let n = self.order.len();
        let n_aftershocks: Vec<f64> = (0..n).into_par_iter().map(triggered).collect();
        let expected = self.expected(&law, &zone);

        // In the order of the events given.
        let mut rows: Vec<usize> = (0..n).collect();
        rows.sort_by_key(|&k| self.order[k]);
        let mut out = Fit {
            parameters: self.estimates(&theta, &covariance, &prior),
            converged,
            area: self.region.area * M2,
            event: rows.iter().map(|&k| self.order[k] as i64).collect(),
            background_probability: vec![f64::NAN; n],
            parent: vec![-1; n],
            parent_probability: vec![f64::NAN; n],
            n_aftershocks: rows.iter().map(|&k| n_aftershocks[k]).collect(),
            expected_aftershocks: rows.iter().map(|&k| expected[k].value).collect(),
        };
        for (row, &k) in rows.iter().enumerate() {
            let Ok(target) = self.targets.binary_search_by_key(&k, |t| t.0) else {
                continue;
            };
            let (all, most, parent) = origins[target];
            out.background_probability[row] = density / all;
            if let Some(parent) = parent {
                out.parent[row] = self.order[parent] as i64;
                out.parent_probability[row] = most / all;
            }
        }
        out
    }

    /// The parameters in the units of users, with their uncertainties.
    fn estimates(&self, theta: &Vector, covariance: &Matrix, prior: &Prior) -> Vec<Estimate> {
        // A quantity with a normal distribution, and one whose logarithm has
        // one, in `unit` and on top of `base`.
        let linear = |name, value: f64, deviation: f64, resolution| Estimate {
            name,
            value,
            uncertainty: deviation,
            lower: value - TWO_SIDED_95 * deviation,
            upper: value + TWO_SIDED_95 * deviation,
            resolution,
        };
        let positive = |name, ln: f64, deviation: f64, resolution, unit: f64, base: f64| {
            let size = unit * ln.exp();
            Estimate {
                name,
                value: base + size,
                uncertainty: size * deviation,
                lower: base + size * (-TWO_SIDED_95 * deviation).exp(),
                upper: base + size * (TWO_SIDED_95 * deviation).exp(),
                resolution,
            }
        };
        let deviation = covariance.map_diagonal(f64::sqrt);
        let resolution = |i: usize| (1.0 - (deviation[i] / prior.deviation[i]).powi(2)).max(0.0);
        let own = |name, i: usize| linear(name, theta[i], deviation[i], resolution(i));
        let log = |name, i: usize, unit, base| {
            positive(name, theta[i], deviation[i], resolution(i), unit, base)
        };
        // The logarithms of k, and of the branching ratio `k beta / (beta -
        // alpha)`, with their derivatives.
        let law = Law::new(theta);
        let all_time = law.all_time();
        let ln_k = law.ln_rate + all_time.value;
        let mut slope = Vector::zeros();
        slope[1] = 1.0;
        slope.fixed_rows_mut::<3>(3).copy_from(&all_time.first);
        let variance = |slope: &Vector| (covariance * slope).dot(slope);
        let k = positive("k", ln_k, variance(&slope).sqrt(), f64::NAN, 1.0, 0.0);
        let b = &self.b_value;
        let (beta, beta_error) = (b.b_value * LN_10, b.b_value_uncertainty * LN_10);
        let room = beta - law.alpha;
        let (ln_ratio, error) = if room > 0.0 {
            slope[2] = 1.0 / room;
            let of_beta = (1.0 / beta - 1.0 / room) * beta_error;
            let error = (variance(&slope) + of_beta * of_beta).sqrt();
            (ln_k + (beta / room).ln(), error)
        } else {
            (f64::INFINITY, f64::NAN)
        };
        let chosen = self.reference_magnitude;
        vec![
            log("background_rate", 0, 1.0, 0.0),
            k,
            own("alpha", 2),
            log("c", 3, DAY, 0.0),
            own("p", 4),
            log("tau", 5, DAY, 0.0),
            log("d", 6, M2, 0.0),
            own("gamma", 7),
            log("q", 8, 1.0, 1.0),
            linear("b_value", b.b_value, b.b_value_uncertainty, f64::NAN),
            linear("reference_magnitude", chosen, f64::NAN, f64::NAN),
            positive("branching_ratio", ln_ratio, error, f64::NAN, 1.0, 0.0),
        ]
    }
}

/// The rate `background` and one of aftershocks as one, by all parameters.
fn with_background(background: f64, aftershocks: &Jet<8>) -> Jet<N> {
    let mut all = Jet::<N>::zero();
    all.value = background + aftershocks.value;
    all.first[0] = background;
    all.second[(0, 0)] = background;
    all.first
        .fixed_rows_mut::<8>(1)
        .copy_from(&aftershocks.first);
    let mut others = all.second.fixed_view_mut::<8, 8>(1, 1);
    others.copy_from(&aftershocks.second);
    all
}

// --------------------------------------------------------------------------
// The fit
// --------------------------------------------------------------------------

/// What is assumed about the parameters before a fit: normal distributions,
/// wide enough that a catalog with aftershocks decides alone.
struct Prior {
    mean: Vector,
    deviation: Vector,
}

impl Prior {
    fn new(problem: &Problem) -> Self {
        let zone = rupture_length(problem.reference_magnitude).max(0.1).powi(2);
        let half = 0.5 * problem.targets.len() as f64 / problem.duration;
        let logs = [half, 0.02, 0.01, 1000.0, zone, 0.7].map(f64::ln);
        let [half, rate, c, tau, zone, rho] = logs;
        Self {
            mean: [half, rate, 1.5, c, 1.1, tau, zone, 1.2, rho].into(),
            deviation: [3.0, 3.0, 1.0, 3.0, 0.5, 3.0, 3.0, 1.0, 1.0].into(),
        }
    }
}

const MAX_STEPS: usize = 200;
/// The longest step, in standard deviations of what is assumed.
const MAX_STEP: f64 = 2.0;
/// The search ends where a step would raise the logarithm of the likelihood
/// by less than this: then it is within 1/700 of a standard deviation.
const LEAST_GAIN: f64 = 1e-6;

/// The most probable parameters by Newton's method, damped where a step does
/// not lead upwards, their covariance, and whether the search ended there.
fn maximise(
    likelihood: impl Fn(&Vector) -> Jet<N>,
    prior: &Prior,
    use_prior: bool,
) -> (Vector, Matrix, bool) {
    let weight = f64::from(u8::from(use_prior));
    let precision = prior.deviation.map(|s| weight / (s * s));
    let posterior = |theta: &Vector| {
        let away = theta - prior.mean;
        let mut out = likelihood(theta);
        let slope = precision.component_mul(&away);
        out.value -= 0.5 * slope.dot(&away);
        out.first -= slope;
        out.second -= Matrix::from_diagonal(&precision);
        out
    };
    let mut theta = prior.mean;
    let mut now = posterior(&theta);
    let mut damping = 1.0;
    for _ in 0..MAX_STEPS {
        let curvature = -now.second;
        if let Some(exact) = Cholesky::new(curvature) {
            let step = exact.solve(&now.first);
            if 0.5 * step.dot(&now.first) < LEAST_GAIN {
                return (theta, exact.inverse(), true);
            }
        }
        let scale = curvature.diagonal().map(|x| x.abs().max(1e-3));
        let damped = curvature + Matrix::from_diagonal(&(damping * scale));
        let better = Cholesky::new(damped).and_then(|damped| {
            let step = damped.solve(&now.first);
            // Far from what is usual the likelihood is beyond any number.
            let long = step.component_div(&prior.deviation).amax() / MAX_STEP;
            let next = theta + step / long.max(1.0);
            let sum = posterior(&next);
            (sum.value > now.value).then_some((next, sum))
        });
        match better {
            Some((next, sum)) => {
                (theta, now) = (next, sum);
                damping = (0.1 * damping).max(1e-9);
            }
            None => damping *= 10.0,
        }
    }
    let nothing = Matrix::from_element(f64::NAN);
    let covariance = Cholesky::new(-now.second).map_or(nothing, |x| x.inverse());
    (theta, covariance, false)
}

/// The parameters of the model that explain the events in a region from
/// `completeness_magnitude` on, and what the model says about each event.
///
/// Events before the start or outside the region trigger others and are not
/// explained themselves; smaller events and those after the end are left out.
/// The reference magnitude is half a magnitude bin below the completeness
/// magnitude, where the events of the lowest bin begin.
pub fn fit(
    events: &Events,
    completeness_magnitude: f64,
    region: &Region,
    params: &Params,
) -> Result<Fit> {
    Ok(Problem::new(events, completeness_magnitude, region, params)?.fit())
}

// --------------------------------------------------------------------------
// The simulation
// --------------------------------------------------------------------------

/// Settings of [`simulate`].
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationParams {
    /// The largest magnitude; infinite for no limit.
    pub magnitude_max: f64,
    pub seed: u64,
}

impl Default for SimulationParams {
    fn default() -> Self {
        Self {
            magnitude_max: f64::INFINITY,
            seed: 0,
        }
    }
}

/// The most events of a simulation.
pub const MAX_EVENTS: usize = 5_000_000;

/// The result of [`simulate`]: a value for each event, in the order of time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Simulated {
    pub time: Vec<f64>,
    pub latitude: Vec<f64>,
    pub longitude: Vec<f64>,
    pub magnitude: Vec<f64>,
    /// The event that triggered it: its position among the earlier events
    /// given, followed by these; -1 for a background event.
    pub parent: Vec<i64>,
    /// Whether it is in the region. Aftershocks need not be.
    pub in_region: Vec<bool>,
}

/// An event of a simulation: its time (days after the start), its place and
/// its magnitude above the reference magnitude.
struct Quake {
    time: f64,
    place: (f64, f64),
    above: f64,
    parent: i64,
}

/// The integral of `exp(a s)` from 0 to `s`.
fn growth(a: f64, s: f64) -> f64 {
    if a == 0.0 { s } else { (a * s).exp_m1() / a }
}

/// The inverse of [`growth`].
fn growth_inverse(a: f64, g: f64) -> f64 {
    if a == 0.0 { g } else { (a * g).ln_1p() / a }
}

/// A random catalog of the events from `time_min` to `time_max` (s): those of
/// the background in the region, the aftershocks of the `earlier` events up to
/// the start, itself included, and the aftershocks of all of these.
pub fn simulate(
    model: &Model,
    region: &Region,
    time_min: f64,
    time_max: f64,
    earlier: &Events,
    params: &SimulationParams,
) -> Result<Simulated> {
    model.validate()?;
    finite("time_min", time_min)?;
    finite("time_max", time_max)?;
    let rule = "must be after time_min";
    require("time_max", time_max, time_max > time_min, rule)?;
    let magnitude_max = not_nan("magnitude_max", params.magnitude_max)?;
    let above = magnitude_max - model.reference_magnitude;
    let rule = "must be above the reference magnitude";
    require("magnitude_max", magnitude_max, above > 0.0, rule)?;
    let given = Timeline::new(earlier)?;
    let n_given = given.len();
    let duration = (time_max - time_min) / DAY;
    let mut law = Law {
        ln_rate: 0.0,
        alpha: model.alpha,
        c: model.c / DAY,
        p: model.p,
        tau: model.tau / DAY,
        ln_d: (model.d / M2).ln(),
        gamma: model.gamma,
        rho: model.q - 1.0,
    };
    law.ln_rate = model.k.ln() - law.ln_all_time();

    let mut rng = Rng::new(params.seed);
    let exponential = |rng: &mut Rng| -(1.0 - rng.uniform()).ln();
    let beta = model.b_value * LN_10;
    let below_max = -(-beta * above).exp_m1();
    let magnitude = |rng: &mut Rng| -(-below_max * rng.uniform()).ln_1p() / beta;

    let mut quakes = Vec::new();
    for (&k, &time) in given.order.iter().zip(&given.time) {
        let above = earlier.magnitude[k] - model.reference_magnitude;
        if time <= time_min && above > -1e-6 {
            quakes.push(Quake {
                time: (time - time_min) / DAY,
                place: (earlier.latitude[k], earlier.longitude[k]),
                above,
                parent: k as i64, // (its own position)
            });
        }
    }
    let n_earlier = quakes.len();
    let mut n = 0;
    let mut count = || {
        n += 1;
        if n > MAX_EVENTS {
            let rule = format!("must give at most {MAX_EVENTS} events in this time");
            return Err(CheckError::new("parameters", rule));
        }
        Ok(())
    };
    let mut background = exponential(&mut rng);
    while background < model.background_rate * duration {
        count()?;
        quakes.push(Quake {
            time: background / model.background_rate,
            place: region.random(&mut rng)?,
            above: magnitude(&mut rng),
            parent: -1,
        });
        background += exponential(&mut rng);
    }
    // The aftershocks of one event after the other, those of aftershocks
    // too. Without the taper their number grows as `growth` of the logarithm
    // of the time; the taper from the start on then takes some away, and
    // after 40 `tau` all of them.
    let a = 1.0 - law.p;
    let scale = law.c.powf(a);
    let grown = |t: f64| growth(a, (t / law.c).ln_1p());
    let mut k = 0;
    while k < quakes.len() {
        let Quake {
            time,
            place,
            above,
            parent,
        } = quakes[k];
        let from = (-time).max(0.0);
        let to = (duration - time).min(from + 40.0 * law.tau);
        let rate = scale * (law.ln_rate + law.alpha * above - from / law.tau).exp();
        let (mut g, last) = (grown(from), grown(to));
        let own = if k < n_earlier {
            parent
        } else {
            (n_given + k - n_earlier) as i64
        };
        loop {
            g += exponential(&mut rng) / rate;
            if g >= last {
                break;
            }
            let delay = (law.c * growth_inverse(a, g).exp_m1()).max(from).min(to);
            if rng.uniform() >= ((from - delay) / law.tau).exp() {
                continue;
            }
            count()?;
            let r2 = law.zone(above) * (exponential(&mut rng) / law.rho).exp_m1();
            let azimuth = TAU * rng.uniform();
            quakes.push(Quake {
                time: time + delay,
                place: destination(place.0, place.1, r2.sqrt().min(1e9), azimuth),
                above: magnitude(&mut rng),
                parent: own,
            });
        }
        k += 1;
    }

    let new = &quakes[n_earlier..];
    let mut order: Vec<usize> = (0..new.len()).collect();
    order.sort_by(|&i, &j| new[i].time.total_cmp(&new[j].time));
    let mut rank = vec![0; new.len()];
    order.iter().enumerate().for_each(|(at, &i)| rank[i] = at);
    let parent = |q: &Quake| match usize::try_from(q.parent) {
        Ok(p) if p >= n_given => (n_given + rank[p - n_given]) as i64,
        _ => q.parent,
    };
    let sorted = || order.iter().map(|&i| &new[i]);
    Ok(Simulated {
        time: sorted()
            .map(|q| (time_min + DAY * q.time).min(time_max))
            .collect(),
        latitude: sorted().map(|q| q.place.0).collect(),
        longitude: sorted().map(|q| q.place.1).collect(),
        magnitude: sorted()
            .map(|q| model.reference_magnitude + q.above)
            .collect(),
        parent: sorted().map(parent).collect(),
        in_region: sorted()
            .map(|q| region.contains(q.place.0, q.place.1))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use seis_testsupport::on_threads;

    /// The corners of a region of about 440 by 440 km across the antimeridian.
    const CORNERS: [[f64; 2]; 4] = [[40.0, 177.5], [40.0, 182.5], [44.0, 182.5], [44.0, 177.5]];

    fn region() -> Region {
        Region::new(&CORNERS).unwrap()
    }

    const NO_EVENTS: Events = Events {
        time: &[],
        latitude: &[],
        longitude: &[],
        magnitude: &[],
    };

    /// About 1500 events in 4000 days, each with 0.6 direct aftershocks on
    /// average.
    const MODEL: Model = Model {
        background_rate: 0.15,
        k: 0.24,
        alpha: 1.4,
        c: 600.0,
        p: 1.15,
        tau: 1000.0 * DAY,
        d: 1.0e6,
        gamma: 1.1,
        q: 1.8,
        b_value: 1.0,
        reference_magnitude: 2.95,
    };
    const END: f64 = 4000.0 * DAY;

    /// About 500 events, for tests of many catalogs.
    const SMALL: Model = Model {
        background_rate: 0.05,
        ..MODEL
    };

    /// A catalog, and what a simulation knows about it.
    #[derive(Clone)]
    struct Catalog {
        time: Vec<f64>,
        latitude: Vec<f64>,
        longitude: Vec<f64>,
        magnitude: Vec<f64>,
        is_background: Vec<bool>,
    }

    impl Catalog {
        /// The events of a simulation that are in the region.
        fn new(model: &Model, seed: u64) -> Self {
            let params = SimulationParams {
                seed,
                ..SimulationParams::default()
            };
            let s = simulate(model, &region(), 0.0, END, &NO_EVENTS, &params).unwrap();
            let rows: Vec<usize> = (0..s.time.len()).filter(|&i| s.in_region[i]).collect();
            let column = |x: &[f64]| rows.iter().map(|&i| x[i]).collect();
            Self {
                time: column(&s.time),
                latitude: column(&s.latitude),
                longitude: column(&s.longitude),
                magnitude: column(&s.magnitude),
                is_background: rows.iter().map(|&i| s.parent[i] < 0).collect(),
            }
        }

        fn events(&self) -> Events<'_> {
            Events {
                time: &self.time,
                latitude: &self.latitude,
                longitude: &self.longitude,
                magnitude: &self.magnitude,
            }
        }

        /// What a fit from 0 to `END` solves.
        fn problem<'a>(&self, region: &'a Region) -> Problem<'a> {
            let params = Params {
                time_min: Some(0.0),
                time_max: Some(END),
                ..Params::default()
            };
            Problem::new(&self.events(), 3.0, region, &params).unwrap()
        }

        fn fit(&self) -> Fit {
            self.problem(&region()).fit()
        }
    }

    impl Model {
        /// The values in the order of the estimates of a fit.
        fn values(&self) -> [f64; 12] {
            let beta = self.b_value * LN_10;
            let branching_ratio = self.k * beta / (beta - self.alpha);
            [
                self.background_rate,
                self.k,
                self.alpha,
                self.c,
                self.p,
                self.tau,
                self.d,
                self.gamma,
                self.q,
                self.b_value,
                self.reference_magnitude,
                branching_ratio,
            ]
        }

        /// The parameters of a fit.
        fn theta(&self) -> Vector {
            let logs = [self.c / DAY, self.tau / DAY, self.d / M2, self.q - 1.0].map(f64::ln);
            let [c, tau, d, rho] = logs;
            let background = self.background_rate.ln();
            let mut theta: Vector = [
                background, 0.0, self.alpha, c, self.p, tau, d, self.gamma, rho,
            ]
            .into();
            theta[1] = self.k.ln() - Law::new(&theta).all_time().value;
            theta
        }
    }

    impl Fit {
        fn get(&self, name: &str) -> Estimate {
            *self.parameters.iter().find(|x| x.name == name).unwrap()
        }
    }

    /// Check the derivatives of the logarithm of a function at `at`.
    fn check_derivatives<const P: usize>(at: [f64; P], of: impl Fn(&SVector<f64, P>) -> Jet<P>) {
        let at = SVector::from(at);
        let exact = of(&at);
        let step = 1e-5;
        for i in 0..P {
            let mut away = SVector::<f64, P>::zeros();
            away[i] = step;
            let (up, down) = (of(&(at + away)), of(&(at - away)));
            let slope = (up.value - down.value) / (2.0 * step);
            assert_relative_eq!(slope, exact.first[i], epsilon = 1e-6, max_relative = 1e-6);
            for j in 0..P {
                let curvature = (up.first[j] - down.first[j]) / (2.0 * step);
                let (a, b) = (curvature, exact.second[(i, j)]);
                assert_relative_eq!(a, b, epsilon = 1e-6, max_relative = 1e-6);
            }
        }
    }

    fn law_of(time: &SVector<f64, 3>, space: [f64; 2]) -> Law {
        Law {
            ln_rate: 0.0,
            alpha: 0.0,
            c: time[0].exp(),
            p: time[1],
            tau: time[2].exp(),
            ln_d: space[0],
            gamma: 0.0,
            rho: space[1].exp(),
        }
    }

    #[test]
    fn laws_have_the_right_derivatives() {
        let time = [-3.0, 1.2, 4.0];
        for t in [0.001, 0.1, 10.0, 300.0] {
            check_derivatives(time, |x| law_of(x, [0.0; 2]).time(t));
        }
        check_derivatives(time, |x| law_of(x, [0.0; 2]).all_time());
        for r2 in [0.0, 0.01, 1.0, 1e4] {
            let law = |x: &SVector<f64, 2>| law_of(&time.into(), [x[0], x[1]]);
            check_derivatives([0.3, -0.4], |x| law(x).space(x[0].exp(), r2));
            check_derivatives([0.3, -0.4], |x| law(x).beyond(x[0].exp(), r2));
        }
    }

    /// The integrals of the laws against sums over fine steps.
    #[test]
    fn laws_have_the_right_integrals() {
        let mut law = law_of(&[-3.0, 1.2, 4.0].into(), [0.3, -0.4]);
        let steps = |to: f64, of: &dyn Fn(f64) -> f64| -> f64 {
            // (in the logarithm of the variable, by the midpoint rule)
            let (low, n) = (-20.0, 200_000);
            let step = (to.ln() - low) / f64::from(n);
            let x = |i: i32| (low + (f64::from(i) + 0.5) * step).exp();
            (0..n).map(|i| of(x(i)) * x(i) * step).sum()
        };
        let time = |t: f64| law.time(t).value.exp();
        let mut sum = Jet::zero();
        law.add_time(&mut sum, 0.0, 3.0);
        assert_relative_eq!(sum.value, steps(3.0, &time), max_relative = 1e-6);
        law.add_time(&mut sum, 3.0, 400.0);
        assert_relative_eq!(sum.value, steps(400.0, &time), max_relative = 1e-6);
        let all = law.all_time().value.exp();
        assert_relative_eq!(all, steps(1e4, &time), max_relative = 1e-6);
        let zone = law.zone(0.0);
        let near = steps(9.0, &|r2| PI * law.space(zone, r2).value.exp());
        let beyond = law.beyond(zone, 9.0).value.exp();
        assert_relative_eq!(near, 1.0 - beyond, max_relative = 1e-6);
        // The limit of no taper, which has a formula.
        law.tau = 1e9;
        let long = law.ln_all_time();
        law.tau = f64::INFINITY;
        assert_relative_eq!(long, law.ln_all_time(), max_relative = 1e-2);
    }

    #[test]
    fn a_region_knows_its_area_and_its_inside() {
        let mut turned = CORNERS;
        turned.reverse();
        // The area between two parallels.
        let up = |x: f64| x.to_radians().sin();
        let area = (up(44.0) - up(40.0)) * 5f64.to_radians() * EARTH_RADIUS * EARTH_RADIUS;
        for region in [region(), Region::new(&turned).unwrap()] {
            assert_relative_eq!(region.area, area, max_relative = 1e-12);
            for longitude in [178.0, 182.0, -178.0, 542.0] {
                assert!(region.contains(42.0, longitude));
            }
            for (latitude, longitude) in [(39.9, 180.0), (44.1, 180.0), (42.0, 177.4), (42.0, 0.0)]
            {
                assert!(!region.contains(latitude, longitude));
            }
        }
        // A triangle, and an L.
        let half = Region::new(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]).unwrap();
        assert!(half.contains(0.4, 0.4) && !half.contains(0.6, 0.6));
        assert_relative_eq!(half.area, 0.5 * 111.195f64.powi(2), max_relative = 1e-3);
        let hook = [
            [0.0, 0.0],
            [0.0, 2.0],
            [1.0, 2.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [2.0, 0.0],
        ];
        let hook = Region::new(&hook).unwrap();
        assert!(hook.contains(0.5, 1.5) && hook.contains(1.5, 0.5) && !hook.contains(1.5, 1.5));
    }

    #[test]
    fn regions_without_a_clear_inside_are_errors() {
        let error = |corners: &[[f64; 2]]| Region::new(corners).unwrap_err().to_string();
        assert!(error(&[[0.0, 0.0], [1.0, 1.0]]).contains("3 corners"));
        assert!(error(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]).contains("area"));
        assert!(error(&[[0.0, 0.0], [1.0, 1.0], [91.0, 0.0]]).contains("latitudes"));
        assert!(error(&[[0.0, 0.0], [1.0, f64::NAN], [1.0, 0.0]]).contains("longitudes"));
        assert!(error(&[[0.0, 0.0], [1.0, 200.0], [1.0, 0.0]]).contains("180"));
        // The corners of a trapezium in the wrong order.
        assert!(error(&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 2.0]]).contains("cross"));
        // Twice around, a side there and back, and two triangles at a corner.
        let square = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        assert!(error(&[square, square].concat()).contains("touch"));
        for back in [[2.0, 0.0], [-1.0, 0.0], [0.5, 0.0]] {
            let spike = [square[0], square[1], square[2], [1.0, 0.0], back];
            assert_eq!(back[0] == 0.5, Region::new(&spike).is_ok());
        }
        let middle = [0.5, 0.5];
        let pinched = [square[0], square[1], middle, square[2], square[3], middle];
        assert!(error(&pinched).contains("touch"));
        let twice = Region {
            corners: [square, square]
                .concat()
                .iter()
                .map(|c| (c[0], c[1]))
                .collect(),
            ..region()
        };
        assert!(twice.random(&mut Rng::new(1)).is_err());
        // The first corner again at the end is fine.
        let closed = Region::new(&[&square[..], &square[..1]].concat()).unwrap();
        assert!(closed.contains(0.5, 0.5));
    }

    /// The part of the aftershocks in the region against the places of many
    /// simulated ones, of events in the middle, near an edge and outside: with
    /// zones of 10 km, and of 10 m a few metres from a side.
    #[test]
    fn the_part_of_the_aftershocks_in_the_region_is_right() {
        let slanted = Region::new(&[[40.0, 177.0], [41.5, 182.0], [44.0, 182.5], [44.0, 177.0]]);
        let slanted = slanted.unwrap();
        let region = region();
        let mut rng = Rng::new(3);
        for (region, latitude, longitude, zone) in [
            (&region, 42.0, 180.0, 100.0),
            (&region, 40.05, -179.0, 100.0),
            (&region, 40.0, 180.0, 100.0),
            (&region, 44.0, 182.5, 100.0),
            (&region, 39.9, 181.0, 100.0),
            (&region, 45.0, 176.5, 100.0),
            (&region, 40.000_01, 179.9, 1e-4),
            (&region, 44.000_05, 179.9, 1e-4),
            (&region, 43.9999, 181.4, 1e-4),
            (&slanted, 40.750_05, 179.5, 1e-4),
            (&slanted, 40.7499, 179.5, 1e-4),
        ] {
            let law = law_of(&[-3.0, 1.2, 4.0].into(), [f64::ln(zone), 0.7f64.ln()]);
            for reach in [f64::INFINITY, 60.0] {
                let n = 200_000;
                let inside = (0..n).filter(|_| {
                    let r2 = zone * (1.0 - rng.uniform()).powf(-1.0 / law.rho) - zone;
                    let azimuth = TAU * rng.uniform();
                    let distance = r2.sqrt().min(1e4);
                    let at = destination(latitude, longitude, distance, azimuth);
                    distance <= reach && region.contains(at.0, at.1)
                });
                let part = inside.count() as f64 / f64::from(n);
                let exact = region.holds(&law, zone, (latitude, longitude), reach * reach);
                let error = (part * (1.0 - part) / f64::from(n)).sqrt().max(1e-5);
                assert!(
                    (part - exact.value).abs() < 4.0 * error,
                    "{part} {}",
                    exact.value
                );
            }
        }
    }

    /// A main shock a metre from a side, whose aftershocks are within some ten
    /// metres: more corners on the sides don't change its fit.
    #[test]
    fn corners_on_the_sides_of_a_region_do_not_matter() {
        let square = [[40.0, 0.0], [40.0, 1.0], [41.0, 1.0], [41.0, 0.0]];
        let region = Region::new(&square).unwrap();
        let model = Model {
            background_rate: 0.0,
            k: 0.2,
            alpha: 1.5,
            c: 600.0,
            p: 1.1,
            tau: 1e8,
            d: 100.0,
            gamma: 0.0,
            q: 2.0,
            b_value: 1.0,
            reference_magnitude: 3.0,
        };
        let main = Events {
            time: &[-1.0],
            latitude: &[40.000_01],
            longitude: &[0.5],
            magnitude: &[7.0],
        };
        let params = SimulationParams {
            seed: 10,
            ..SimulationParams::default()
        };
        let end = 30.0 * DAY;
        let s = simulate(&model, &region, 0.0, end, &main, &params).unwrap();
        let rows: Vec<usize> = (0..s.time.len()).filter(|&i| s.in_region[i]).collect();
        let with = |first: &[f64], x: &[f64]| -> Vec<f64> {
            let inside = rows.iter().map(|&i| x[i]);
            first.iter().copied().chain(inside).collect()
        };
        let events = Events {
            time: &with(main.time, &s.time),
            latitude: &with(main.latitude, &s.latitude),
            longitude: &with(main.longitude, &s.longitude),
            magnitude: &with(main.magnitude, &s.magnitude),
        };
        let params = Params {
            time_min: Some(0.0),
            time_max: Some(end),
            magnitude_bin: 0.0,
            ..Params::default()
        };
        let mut fine = Vec::new();
        for (i, a) in square.iter().enumerate() {
            let b = square[(i + 1) % 4];
            let at = |k: i32, j: usize| a[j] + f64::from(k) / 100.0 * (b[j] - a[j]);
            fine.extend((0..100).map(|k| [at(k, 0), at(k, 1)]));
        }
        let one = fit(&events, 3.0, &region, &params).unwrap();
        let other = fit(&events, 3.0, &Region::new(&fine).unwrap(), &params).unwrap();
        assert!(one.converged && one.event.len() > 40);
        let k = one.get("k");
        assert!(k.lower < 0.2 && 0.2 < k.upper, "{k:?}");
        for (a, b) in one.parameters.iter().zip(&other.parameters) {
            let away = (a.value - b.value).abs();
            assert!(away < 0.01 * a.uncertainty || a.uncertainty.is_nan());
        }
    }

    /// Small events are not explained, but were observed.
    #[test]
    fn small_events_count_for_the_time_of_a_catalog() {
        let events = Events {
            time: &[-9.0 * DAY, 0.0, DAY, 365.0 * DAY],
            latitude: &[42.0; 4],
            longitude: &[180.0; 4],
            magnitude: &[2.0, 3.0, 4.0, 2.0],
        };
        let given = Params {
            time_min: Some(-9.0 * DAY),
            time_max: Some(365.0 * DAY),
            ..Params::default()
        };
        // (as text, in which NaN is the same as NaN)
        let fit = |params| format!("{:?}", fit(&events, 3.0, &region(), &params).unwrap());
        assert_eq!(fit(Params::default()), fit(given));
    }

    /// A forecast can begin at the time of the main shock.
    #[test]
    fn an_event_at_the_start_has_aftershocks() {
        let count = |time: f64| -> usize {
            let model = Model {
                background_rate: 0.0,
                ..MODEL
            };
            let main = Events {
                time: &[time],
                latitude: &[42.0],
                longitude: &[180.0],
                magnitude: &[6.0],
            };
            let of = |seed| {
                let params = SimulationParams {
                    seed,
                    magnitude_max: 5.0,
                };
                simulate(&model, &region(), DAY, 8.0 * DAY, &main, &params).unwrap()
            };
            (0..20).map(|seed| of(seed).time.len()).sum()
        };
        let at = count(DAY);
        assert!(at > 100 && at == count(DAY - 1e-3), "{at}");
        assert_eq!(count(DAY + 1e-3), 0);
    }

    /// A short `tau` in a long time leaves few aftershocks, and those before
    /// the start are none of the simulation.
    #[test]
    fn a_forecast_long_after_an_earthquake_has_few_aftershocks() {
        let simulate = |tau, age: f64, seed| {
            let model = Model {
                background_rate: 0.0,
                p: 0.2,
                tau,
                ..MODEL
            };
            let main = Events {
                time: &[-age],
                latitude: &[42.0],
                longitude: &[180.0],
                magnitude: &[8.0],
            };
            let params = SimulationParams {
                seed,
                magnitude_max: 3.0,
            };
            let s = simulate(&model, &region(), 0.0, 365.0 * DAY, &main, &params).unwrap();
            let law = Law::new(&model.theta());
            let mut after = Jet::zero();
            law.add_time(&mut after, age / DAY, 365.0);
            let n = (law.ln_rate + MODEL.alpha * 5.05).exp() * after.value;
            (s.parent.iter().filter(|&&p| p == 0).count() as f64, n)
        };
        assert_eq!(simulate(60.0, DAY, 0).0, 0.0);
        let (mut all, mut mean) = (0.0, 0.0);
        for seed in 0..100 {
            let (n, expected) = simulate(3.0 * DAY, 6.0 * DAY, seed);
            all += n;
            mean += expected;
        }
        assert!(
            mean > 1000.0 && (all - mean).abs() < 3.0 * mean.sqrt(),
            "{all} {mean}"
        );
    }

    #[test]
    fn the_likelihood_has_the_right_derivatives() {
        let region = region();
        let problem = Catalog::new(&MODEL, 1).problem(&region);
        let at = MODEL.theta();
        let exact = problem.likelihood(&at);
        for i in 0..N {
            let mut away = Vector::zeros();
            away[i] = 1e-5;
            let up = problem.likelihood(&(at + away));
            let down = problem.likelihood(&(at - away));
            let slope = (up.value - down.value) / 2e-5;
            assert_relative_eq!(slope, exact.first[i], epsilon = 1e-3, max_relative = 1e-5);
            for j in 0..N {
                let curvature = (up.first[j] - down.first[j]) / 2e-5;
                let (a, b) = (curvature, exact.second[(i, j)]);
                assert_relative_eq!(a, b, epsilon = 1e-3, max_relative = 1e-5);
            }
        }
    }

    /// The number of aftershocks in the region that the likelihood expects of
    /// large events, one before the start near an edge and one outside,
    /// against the mean of many simulations of them.
    #[test]
    fn simulations_have_the_expected_numbers_of_aftershocks() {
        let model = Model {
            background_rate: 0.0,
            ..MODEL
        };
        let earlier = Events {
            time: &[-3.0 * DAY, -0.5 * DAY],
            latitude: &[40.1, 44.05],
            longitude: &[180.0, -179.0],
            magnitude: &[6.5, 6.7],
        };
        let region = region();
        let mut problem = Problem {
            // (the b-value and the targets do not matter here)
            time: vec![-3.0, -0.5],
            place: vec![(40.1, 180.0), (44.05, -179.0)],
            above: earlier.magnitude.iter().map(|m| m - 2.95).collect(),
            delays: vec![0.5, 3.0, 4000.5, 4003.0],
            from: vec![1, 0],
            to: vec![3, 2],
            ..Catalog::new(&MODEL, 1).problem(&region)
        };
        problem.set_reach(1e9, 0.0);
        let law = Law::new(&model.theta());
        let expected = problem.expected(&law, &problem.zones(&law));
        let n = 400;
        let mut counts = [0; 2];
        for seed in 0..n {
            let params = SimulationParams {
                seed,
                ..SimulationParams::default()
            };
            let s = simulate(&model, &region, 0.0, END, &earlier, &params).unwrap();
            for (k, count) in counts.iter_mut().enumerate() {
                let own = |&i: &usize| s.in_region[i] && s.parent[i] == k as i64;
                *count += (0..s.time.len()).filter(own).count();
            }
        }
        for (count, expected) in counts.iter().zip(&expected) {
            let mean = expected.value * n as f64;
            let away = (*count as f64 - mean).abs() / mean.sqrt();
            assert!(away < 3.5, "{count} {mean}");
        }
    }

    /// The parameters of many simulated catalogs: the truth lies in the
    /// intervals as often as they say, also where almost every event has an
    /// aftershock.
    #[test]
    #[cfg_attr(coverage, ignore = "too slow with coverage: other jobs run it")]
    fn intervals_hold_the_truth_as_often_as_they_say() {
        let near_critical = Model {
            background_rate: 0.02,
            k: 0.57,
            alpha: 0.9,
            ..MODEL
        };
        let mut held = [0; 12];
        for model in [SMALL, near_critical] {
            for seed in 0..40 {
                let fit = Catalog::new(&model, seed).fit();
                assert!(fit.converged);
                for (k, truth) in model.values().iter().enumerate() {
                    let x = fit.parameters[k];
                    held[k] += u32::from(x.lower <= *truth && *truth <= x.upper);
                }
            }
        }
        // (the reference magnitude is not fitted)
        held[10] = 80;
        // Of 80 intervals that hold the truth with a probability of 95 %, 70 or
        // more do, but for one set of 80 in 300. (The about page has the
        // results for thousands.)
        assert!(held.iter().all(|&n| n >= 70), "{held:?}");
    }

    /// Of the events that a fit gives a probability of 0.3 of being
    /// background events, 30 % are.
    #[test]
    #[cfg_attr(coverage, ignore = "too slow with coverage: other jobs run it")]
    fn background_probabilities_are_right() {
        let (mut expected, mut true_ones, mut n) = ([0.0; 5], [0.0; 5], [0.0; 5]);
        for seed in 0..100 {
            let catalog = Catalog::new(&SMALL, seed);
            let fit = catalog.fit();
            for (&p, &is_background) in fit
                .background_probability
                .iter()
                .zip(&catalog.is_background)
            {
                let bin = ((p * 5.0) as usize).min(4);
                expected[bin] += p;
                true_ones[bin] += f64::from(u8::from(is_background));
                n[bin] += 1.0;
            }
        }
        for k in 0..5 {
            assert!(n[k] > 300.0);
            assert!((expected[k] - true_ones[k]).abs() < 0.04 * n[k]);
        }
    }

    #[test]
    fn a_background_alone_has_no_aftershocks() {
        let model = Model {
            background_rate: 0.3,
            k: 1e-9,
            ..MODEL
        };
        let fit = Catalog::new(&model, 5).fit();
        let ratio = fit.get("branching_ratio");
        assert!(ratio.value < 0.02 && ratio.upper < 0.2, "{ratio:?}");
        let rate = fit.get("background_rate");
        assert!(rate.lower < 0.3 && 0.3 < rate.upper, "{rate:?}");
        // The catalog says nothing about aftershocks: what was assumed stays.
        assert!(fit.get("c").resolution < 0.5);
        let background: f64 = fit.background_probability.iter().sum();
        assert!(background > 0.98 * fit.event.len() as f64);
    }

    /// One main shock with its aftershocks, and nothing else.
    #[test]
    fn a_sequence_belongs_to_its_main_shock() {
        let model = Model {
            background_rate: 0.0,
            k: 0.02,
            alpha: 2.0,
            ..MODEL
        };
        let main = Events {
            time: &[-1.0],
            latitude: &[42.0],
            longitude: &[180.0],
            magnitude: &[7.5],
        };
        let params = SimulationParams {
            magnitude_max: 5.0,
            seed: 2,
        };
        let s = simulate(&model, &region(), 0.0, END, &main, &params).unwrap();
        let with = |x: &[f64], first: f64| [&[first], x].concat();
        let catalog = Catalog {
            time: with(&s.time, -1.0),
            latitude: with(&s.latitude, 42.0),
            longitude: with(&s.longitude, 180.0),
            magnitude: with(&s.magnitude, 7.5),
            is_background: vec![],
        };
        let fit = catalog.fit();
        let own = |parent: &[i64]| parent.iter().filter(|&&p| p == 0).count() as f64;
        assert!(own(&s.parent) > 150.0);
        // The aftershocks of aftershocks are few, and near the main shock.
        assert!(own(&fit.parent) >= own(&s.parent));
        for number in [fit.n_aftershocks[0], fit.expected_aftershocks[0]] {
            assert_relative_eq!(number, own(&s.parent), max_relative = 0.1);
        }
        // (NaN for aftershocks outside the region)
        let probability = fit.background_probability.iter();
        let background: f64 = probability.filter(|p| !p.is_nan()).sum();
        assert!(background < 0.02 * own(&s.parent));
    }

    /// Four events, three of them at the same time and two at the same place,
    /// say little: the search tries parameters far off, and comes back.
    #[test]
    fn a_handful_of_events_has_a_fit() {
        let events = Events {
            time: &[0.0, 0.0, 0.0, 109.0 * DAY],
            latitude: &[42.0; 4],
            longitude: &[180.0, 180.0, 179.9, 180.0],
            magnitude: &[5.9, 6.9, 6.2, 6.2],
        };
        let fit = fit(&events, 3.0, &region(), &Params::default()).unwrap();
        assert!(fit.converged);
        assert!(fit.get("c").resolution < 0.1);
    }

    /// Neither the order of the events, nor the number of threads, nor the
    /// longitude changes a fit.
    #[test]
    fn a_fit_depends_on_the_events_alone() {
        let catalog = Catalog::new(&MODEL, 4);
        let fit = catalog.fit();
        for threads in [1, 3] {
            let other = on_threads(threads, || catalog.fit());
            assert_eq!(format!("{fit:?}"), format!("{other:?}"));
        }
        let n = catalog.time.len();
        let order: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
        assert_ne!(n % 7, 0);
        let column = |x: &[f64]| order.iter().map(|&i| x[i]).collect::<Vec<_>>();
        let shuffled = Catalog {
            time: column(&catalog.time),
            latitude: column(&catalog.latitude),
            longitude: column(&catalog.longitude),
            magnitude: column(&catalog.magnitude),
            is_background: vec![],
        };
        let other = shuffled.fit();
        assert_eq!(
            format!("{:?}", fit.parameters),
            format!("{:?}", other.parameters)
        );
        for (row, &i) in order.iter().enumerate() {
            assert_eq!(
                other.background_probability[row],
                fit.background_probability[i]
            );
            let parent = usize::try_from(other.parent[row]).map_or(-1, |p| order[p] as i64);
            assert_eq!(parent, fit.parent[i]);
        }
        let mut turned = catalog.clone();
        for longitude in &mut turned.longitude {
            *longitude -= 100.0;
        }
        let region = Region::new(&CORNERS.map(|[a, b]| [a, b - 100.0])).unwrap();
        let other = turned.problem(&region).fit();
        for (a, b) in fit.parameters.iter().zip(&other.parameters) {
            assert_relative_eq!(a.value, b.value, max_relative = 1e-6);
        }
    }

    /// Twice the distance at which pairs are left out changes parameters by
    /// little of their uncertainty.
    #[test]
    fn pairs_farther_apart_do_not_matter() {
        let region = region();
        let mut problem = Catalog::new(&MODEL, 4).problem(&region);
        let near = problem.fit();
        problem.set_reach(2.0 * LENGTHS, 2.0 * NEAR);
        let far = problem.fit();
        for (a, b) in near.parameters.iter().zip(&far.parameters) {
            let away = (a.value - b.value).abs();
            assert!(away < 0.05 * a.uncertainty || a.uncertainty.is_nan());
        }
    }

    #[test]
    fn bad_events_and_settings_are_errors() {
        let error = |catalog: &Catalog, mc, params: Params| {
            let fit = fit(&catalog.events(), mc, &region(), &params);
            fit.unwrap_err().to_string()
        };
        let catalog = Catalog::new(&MODEL, 1);
        let all = Params::default;
        assert!(error(&catalog, 19.0, all()).contains("completeness_magnitude"));
        assert!(error(&catalog, f64::NAN, all()).contains("completeness_magnitude"));
        let end = Params {
            time_max: Some(-1.0),
            ..all()
        };
        assert!(error(&catalog, 3.0, end).contains("time_max: must be after time_min"));
        let bin = Params {
            magnitude_bin: 7.0,
            ..all()
        };
        assert!(error(&catalog, 3.0, bin).contains("magnitude_bin"));
        let elsewhere = Catalog {
            latitude: vec![0.0; catalog.time.len()],
            ..catalog
        };
        let message = error(&elsewhere, 3.0, all());
        assert!(message.starts_with("region: must have events"), "{message}");

        let error = |model: Model, time_min, time_max, magnitude_max| {
            let params = SimulationParams {
                magnitude_max,
                seed: 0,
            };
            let s = simulate(&model, &region(), time_min, time_max, &NO_EVENTS, &params);
            s.unwrap_err().to_string()
        };
        let infinite = f64::INFINITY;
        assert!(error(MODEL, 1.0, 1.0, infinite).contains("time_max"));
        assert!(error(MODEL, 0.0, 1.0, 2.0).contains("magnitude_max"));
        let endless = Model {
            tau: infinite,
            p: 1.0,
            ..MODEL
        };
        assert!(error(endless, 0.0, 1.0, infinite).contains("tau"));
        assert!(error(Model { q: 1.0, ..MODEL }, 0.0, 1.0, infinite).contains("q: must"));
        let explosive = Model { k: 2.0, ..MODEL };
        assert!(error(explosive, 0.0, END, infinite).contains("events in this time"));
    }
}
