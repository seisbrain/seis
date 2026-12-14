//! Local Cartesian coordinates.
//!
//! HypoDD works in a flat Cartesian frame centred on each cluster: x east,
//! y north (km) and z the depth (km, positive down). The original's map
//! projection is not documented. Black-box probes of the reference binary
//! (PORTING.md) show that distant stations east and west of a cluster are
//! displaced northward as in a polyconic projection, so this module uses
//! the ellipsoidal American polyconic projection (Snyder, 1987, USGS
//! Professional Paper 1395, ch. 18) on the WGS-84 ellipsoid, with the
//! frame origin on the central meridian.

/// WGS-84 semi-major axis (km).
const A: f64 = 6378.137;
/// WGS-84 first eccentricity squared.
const E2: f64 = 6.694_379_990_14e-3;

/// Meridian arc length from the equator (km) at latitude `phi` (rad).
fn meridian_arc(phi: f64) -> f64 {
    let e4 = E2 * E2;
    let e6 = e4 * E2;
    A * ((1.0 - E2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * E2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * (2.0 * phi).sin()
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * (4.0 * phi).sin()
        - (35.0 * e6 / 3072.0) * (6.0 * phi).sin())
}

/// sin(u) / u.
fn sinc(u: f64) -> f64 {
    if u.abs() < 1e-4 {
        1.0 - u * u / 6.0
    } else {
        u.sin() / u
    }
}

use aseis_core::geo::{mean_longitude, wrap_dlon};

/// A local east-north frame anchored at an origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFrame {
    /// Origin latitude (degrees).
    pub lat0: f64,
    /// Origin longitude (degrees).
    pub lon0: f64,
}

impl LocalFrame {
    /// Frame with origin at (`lat0`, `lon0`).
    pub fn new(lat0: f64, lon0: f64) -> Self {
        Self { lat0, lon0 }
    }

    /// Frame at the centroid of points (`lat`, `lon`): the mean latitude
    /// and the antimeridian-safe mean longitude.
    pub(crate) fn centroid(points: impl Iterator<Item = (f64, f64)> + Clone) -> Self {
        let n = points.clone().count().max(1) as f64;
        let lat0 = points.clone().map(|p| p.0).sum::<f64>() / n;
        Self::new(lat0, mean_longitude(points.map(|p| p.1)))
    }

    /// East and north offsets (km) of a point from the origin.
    pub fn to_xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        let phi = lat.to_radians();
        let dl = wrap_dlon(lon - self.lon0).to_radians();
        let (sp, cp) = phi.sin_cos();
        let n = A / (1.0 - E2 * sp * sp).sqrt();
        // Polyconic: x = N cot(phi) sin(E), y = M - M0 + N cot(phi) (1 -
        // cos E) with E = dl sin(phi), written without dividing by sin(phi).
        let e = dl * sp;
        let x = n * cp * dl * sinc(e);
        let y = meridian_arc(phi) - meridian_arc(self.lat0.to_radians())
            + n * cp * dl * (0.5 * e).sin() * sinc(0.5 * e);
        (x, y)
    }

    /// Whether the east-north offset (km) of `p` maps to a latitude and
    /// longitude that map back to within a metre of it.
    pub fn maps(&self, p: [f64; 3]) -> bool {
        let (lat, lon) = self.to_latlon(p[0], p[1]);
        let (x, y) = self.to_xy(lat, lon);
        (x - p[0]).hypot(y - p[1]) <= 1e-3
    }

    /// Latitude and longitude (degrees) of an east-north offset (km), by
    /// Newton iteration on [`LocalFrame::to_xy`].
    pub fn to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let (mut lat, mut lon) = (
            self.lat0 + y / 111.0,
            self.lon0 + x / (111.0 * self.lat0.to_radians().cos().max(0.01)),
        );
        let h = 1e-6;
        for _ in 0..30 {
            let (fx, fy) = self.to_xy(lat, lon);
            let (rx, ry) = (x - fx, y - fy);
            if rx.abs() < 1e-10 && ry.abs() < 1e-10 {
                break;
            }
            let (ax, ay) = self.to_xy(lat + h, lon);
            let (bx, by) = self.to_xy(lat, lon + h);
            let (j11, j21) = ((ax - fx) / h, (ay - fy) / h);
            let (j12, j22) = ((bx - fx) / h, (by - fy) / h);
            let det = j11 * j22 - j12 * j21;
            lat += (j22 * rx - j12 * ry) / det;
            lon += (-j21 * rx + j11 * ry) / det;
            lat = lat.clamp(-90.0, 90.0);
        }
        (lat, wrap_dlon(lon))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    #[test]
    fn known_scales() {
        let f = LocalFrame::new(37.88, -122.24);
        let (x, y) = f.to_xy(37.89, -122.24);
        assert_abs_diff_eq!(x, 0.0, epsilon = 1e-12);
        // One hundredth of a degree of latitude at 37.9 N is about 1.110 km.
        assert_abs_diff_eq!(y, 1.1100, epsilon = 2e-3);
        let (x, _) = f.to_xy(37.88, -122.23);
        assert_abs_diff_eq!(x, 0.8795, epsilon = 2e-3);
        // Longitudes are wrapped across the antimeridian.
        let g = LocalFrame::new(0.0, 179.99);
        let (x, _) = g.to_xy(0.0, -179.99);
        assert_abs_diff_eq!(x, 2.0 * 1.113_195, epsilon = 1e-4);
    }

    #[test]
    fn centroid_across_the_antimeridian() {
        let f = LocalFrame::centroid([(10.0, 179.5), (20.0, -179.5)].into_iter());
        assert_abs_diff_eq!(f.lat0, 15.0);
        assert_abs_diff_eq!(f.lon0.abs(), 180.0, epsilon = 1e-9);
    }

    proptest! {
        #[test]
        fn projection_round_trip(lat0 in -80.0f64..80.0, lon0 in -180.0f64..180.0,
                                 dx in -200.0f64..200.0, dy in -200.0f64..200.0) {
            let f = LocalFrame::new(lat0, lon0);
            let (lat, lon) = f.to_latlon(dx, dy);
            let (x, y) = f.to_xy(lat, lon);
            prop_assert!((x - dx).abs() < 1e-6 && (y - dy).abs() < 1e-6);
        }
    }
}
