//! REAL's distance metric: the great-circle arc between geocentric
//! positions, and the azimuth from the first point to the second.
//!
//! Written from Bullen's formulas (Bullen, *An Introduction to the Theory
//! of Seismology*, pp. 154-155): geographic latitudes become geocentric
//! colatitudes θ = π/2 − atan((1 − f)² tan φ) with f = 1/298.257; a point
//! of colatitude θ and longitude λ has the direction cosines
//! A = sin θ cos λ, B = sin θ sin λ, C = cos θ, and the auxiliary
//! D = sin λ, E = −cos λ, G = cos θ cos λ, H = cos θ sin λ, K = −sin θ.
//! The arc Δ between two points (primed: the second) has
//! cos Δ = AA′ + BB′ + CC′, and the azimuth Z at the first point toward the
//! second has tan Z = [(A′ − D)² + (B′ − E)² + C′² − 2] /
//! [(A′ − G)² + (B′ − H)² + (C′ − K)² − 2].
//!
//! REAL measures every window and weight with this metric (in degrees,
//! times 111.19 km), so the port evaluates the same expressions in the same
//! order; with the same libm the values are bit for bit REAL's.

use std::f64::consts::PI;

/// The flattening of the reference ellipsoid of the geocentric correction.
const FLATTENING: f64 = 1.0 / 298.257;

/// Kilometres per degree of arc (REAL's constant).
pub const KM_PER_DEG: f64 = 111.19;

/// One point: its direction cosines and Bullen's auxiliary quantities.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    g: f64,
    h: f64,
    k: f64,
}

impl Point {
    /// The point at geographic latitude `lat` and longitude `lon`
    /// (degrees).
    pub fn new(lat: f64, lon: f64) -> Self {
        let rad = 2.0 * PI / 360.0;
        let q = (1.0 - FLATTENING) * (1.0 - FLATTENING);
        let theta = PI / 2.0 - (q * (lat * rad).tan()).atan();
        let lambda = lon * rad;
        let c = theta.cos();
        let d = lambda.sin();
        let e = -lambda.cos();
        Self {
            a: theta.sin() * lambda.cos(),
            b: theta.sin() * lambda.sin(),
            c,
            d,
            e,
            g: -c * e,
            h: c * d,
            k: -theta.sin(),
        }
    }

    /// The arc (degrees) from this point to `other`; see [`distaz`].
    #[inline]
    pub fn distance(&self, other: &Point, clamp: bool) -> f64 {
        let rad = 2.0 * PI / 360.0;
        let mut cos_delta = self.a * other.a + self.b * other.b + self.c * other.c;
        if clamp {
            cos_delta = cos_delta.clamp(-1.0, 1.0);
        }
        cos_delta.acos() / rad
    }

    /// The azimuth (degrees clockwise from north, in [0, 360)) at this
    /// point toward `other`; see [`distaz`].
    #[inline]
    pub fn azimuth(&self, other: &Point) -> f64 {
        let rad = 2.0 * PI / 360.0;
        let q = other;
        let num =
            (q.a - self.d) * (q.a - self.d) + (q.b - self.e) * (q.b - self.e) + q.c * q.c - 2.0;
        let den = (q.a - self.g) * (q.a - self.g)
            + (q.b - self.h) * (q.b - self.h)
            + (q.c - self.k) * (q.c - self.k)
            - 2.0;
        let mut z = num.atan2(den);
        if z < 0.0 {
            z += 2.0 * PI;
        }
        let azimuth = z / rad;
        if (azimuth - 360.0).abs() < 0.00001 {
            0.0
        } else {
            azimuth
        }
    }
}

/// The arc Δ (degrees) from (`lat1`, `lon1`) to (`lat2`, `lon2`) and the
/// azimuth (degrees clockwise from north, in [0, 360)) at the first point
/// toward the second, on the geocentric sphere.
///
/// `clamp` keeps cos Δ within [−1, 1], so coincident points are 0 apart;
/// REAL takes the arc-cosine as it is, which is NaN when rounding makes
/// cos Δ exceed 1 (the legacy mode keeps that).
pub fn distaz(lat1: f64, lon1: f64, lat2: f64, lon2: f64, clamp: bool) -> (f64, f64) {
    let p = Point::new(lat1, lon1);
    let q = Point::new(lat2, lon2);
    (p.distance(&q, clamp), p.azimuth(&q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_circle_and_cardinal_azimuths() {
        let (d, az) = distaz(0.0, 0.0, 0.0, 90.0, true);
        assert!((d - 90.0).abs() < 1e-12, "{d}");
        assert!((az - 90.0).abs() < 1e-9, "{az}");
        let (d, az) = distaz(0.0, 0.0, 10.0, 0.0, true);
        assert!(az.abs() < 1e-9, "{az}");
        // geocentric latitude: a little less than 10 degrees of arc
        assert!(d < 10.0 && d > 9.9, "{d}");
        let (_, az) = distaz(10.0, 0.0, 0.0, 0.0, true);
        assert!((az - 180.0).abs() < 1e-9, "{az}");
        let (_, az) = distaz(0.0, 10.0, 0.0, 0.0, true);
        assert!((az - 270.0).abs() < 1e-9, "{az}");
    }

    #[test]
    fn symmetric_and_zero_for_coincident_points() {
        let (a, _) = distaz(42.3, 13.1, 42.9, 13.5, true);
        let (b, _) = distaz(42.9, 13.5, 42.3, 13.1, true);
        assert!((a - b).abs() < 1e-12);
        let (d, _) = distaz(42.3, 13.1, 42.3, 13.1, true);
        assert_eq!(d, 0.0);
        // one degree of geocentric arc is about REAL's 111.19 km
        let (d, _) = distaz(0.0, 0.0, 0.0, 1.0, true);
        assert!((d * KM_PER_DEG - 111.19).abs() < 1e-9);
    }

    #[test]
    fn unclamped_coincident_points_may_be_nan() {
        // REAL's acos of a rounded cosine: for some coincident points the
        // cosine rounds above 1 and the arc is NaN; clamped, it is finite:
        // 0, or the arc of a cosine a few ulp below 1 (about 1e-6 degrees,
        // 0.1 m)
        let mut nan = 0;
        for i in 0..400 {
            let (lat, lon) = (-80.0 + 0.4 * i as f64, -170.0 + 0.85 * i as f64);
            let (d, _) = distaz(lat, lon, lat, lon, false);
            nan += usize::from(d.is_nan());
            assert!(d.is_nan() || d.abs() < 1e-5, "{d}");
            let clamped = distaz(lat, lon, lat, lon, true).0;
            assert!(clamped.abs() < 1e-5, "{clamped}");
        }
        assert!(nan > 0);
    }
}
