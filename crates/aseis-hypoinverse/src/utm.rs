//! Epicentral distances on a transverse Mercator grid (`utmcal.for`).

use aseis_core::geo;

/// Clarke 1866 equatorial radius in m.
const A: f64 = 6_378_206.4;
/// Clarke 1866 eccentricity squared.
const ESQ: f64 = 0.006_768_66;
/// Degrees to radians. `utmcal.for` uses the truncated `DEGRAD` =
/// 0.0174532 (relative error 5e-6); this is exact (PORTING.md).
const RAD: f64 = std::f64::consts::PI / 180.0;

/// Clarke 1866 meridian arc (m) of a latitude given in degrees and radians.
fn meridian(deg: f64, r: f64) -> f64 {
    111_132.089_4 * deg - 16_216.94 * (2.0 * r).sin() + 17.21 * (4.0 * r).sin()
        - 0.02 * (6.0 * r).sin()
}

/// Meridian arc of an origin latitude (`bigmo`), shared by all stations.
pub(crate) fn origin_meridian(olat: f64) -> f64 {
    meridian(olat, olat * RAD)
}

/// The terms of a point's position on a transverse Mercator grid that depend
/// only on its latitude, so that a station's are computed once rather than
/// for every iteration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StationTerms {
    clat: f64,
    bign: f64,
    /// Meridian arc of the latitude.
    bigm: f64,
    /// `bign * tan(lat)`.
    bign_tlat: f64,
    /// The polynomial coefficients of the `a^3`, `a^5`, `a^4` and `a^6`
    /// terms.
    c3: f64,
    c5: f64,
    c4: f64,
    c6: f64,
}

impl StationTerms {
    pub(crate) fn new(lat: f64) -> Self {
        let alat = lat * RAD;
        let slat = alat.sin();
        let clat = alat.cos();
        let tlat = alat.tan();
        let epsq = ESQ / (1.0 - ESQ);
        let bign = A / (1.0 - ESQ * slat * slat).sqrt();
        let bigt = tlat * tlat;
        let bigc = epsq * clat * clat;
        Self {
            clat,
            bign,
            bigm: meridian(lat, alat),
            bign_tlat: bign * tlat,
            c3: 1.0 - bigt + bigc,
            c5: 5.0 - 18.0 * bigt + bigt * bigt + 72.0 * bigc - 58.0 * epsq,
            c4: 5.0 - bigt + 9.0 * bigc + 4.0 * bigc * bigc,
            c6: 61.0 - 58.0 * bigt + bigt * bigt + 600.0 * bigc - 330.0 * epsq,
        }
    }

    /// Position of this point, at longitude `lon`, relative to an origin on
    /// a transverse Mercator grid whose central meridian passes through the
    /// origin (scale factor 1). The origin has meridian arc `bigmo`
    /// ([`origin_meridian`]) and longitude `olon`.
    ///
    /// Returns `(east, north, distance)` in km. Coordinates are in degrees,
    /// longitudes positive east.
    fn offset(&self, bigmo: f64, olon: f64, lon: f64) -> (f64, f64, f64) {
        // Longitude difference in [-180, 180) so that networks spanning the
        // antimeridian work.
        let dlon = geo::wrap_dlon(lon - olon);
        let biga = dlon * RAD * self.clat;
        let a2 = biga * biga;
        let a3 = a2 * biga;
        let a4 = a3 * biga;
        let a5 = a4 * biga;
        let a6 = a5 * biga;
        let x = self.bign * (biga + self.c3 * a3 / 6.0 + self.c5 * a5 / 120.0);
        let y = self.bigm - bigmo
            + self.bign_tlat * (a2 / 2.0 + self.c4 * a4 / 24.0 + self.c6 * a6 / 720.0);
        (x / 1000.0, y / 1000.0, (x * x + y * y).sqrt() / 1000.0)
    }

    /// Distance and azimuth as [`distance_azimuth`] gives them.
    pub(crate) fn distance_azimuth(&self, bigmo: f64, epi_lon: f64, lon: f64) -> (f64, f64) {
        let (x, y, d) = self.offset(bigmo, epi_lon, lon);
        (d, x.atan2(y).to_degrees())
    }
}

/// Epicentral distance (km) and azimuth (degrees clockwise from north, in
/// (-180, 180]) from an epicenter to a station, as Hypoinverse computes them.
pub fn distance_azimuth(epi_lat: f64, epi_lon: f64, sta_lat: f64, sta_lon: f64) -> (f64, f64) {
    StationTerms::new(sta_lat).distance_azimuth(origin_meridian(epi_lat), epi_lon, sta_lon)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_offset() {
        let (x, y, d) = StationTerms::new(38.0).offset(origin_meridian(38.0), -122.0, -122.0);
        assert_eq!((x, y, d), (0.0, 0.0, 0.0));
    }

    #[test]
    fn north_and_east() {
        // One minute of latitude is about 1.85 km.
        let (d, az) = distance_azimuth(38.0, -122.0, 38.0 + 1.0 / 60.0, -122.0);
        assert!((d - 1.8497).abs() < 2e-3, "{d}");
        assert!(az.abs() < 1e-9);
        let (d, az) = distance_azimuth(38.0, -122.0, 38.0, -122.0 + 1.0 / 60.0);
        assert!((d - 1.4635).abs() < 2e-3, "{d}");
        assert!((az - 90.0).abs() < 0.01);
        let (_, az) = distance_azimuth(38.0, -122.0, 37.9, -122.0);
        assert!((az.abs() - 180.0).abs() < 1e-9);
        let (_, az) = distance_azimuth(38.0, -122.0, 38.0, -122.1);
        assert!((az + 90.0).abs() < 0.1);
    }

    /// Positions computed by the original `utmcal.for` (compiled with
    /// gfortran and called with these REAL*4 coordinates): origin
    /// latitude and longitude, point latitude and longitude, and the
    /// REAL*4 results `XS`, `YS` and `DIST` (km).
    const UTMCAL: [[f64; 7]; 7] = [
        [
            38.0,
            -122.0,
            38.0,
            -117.0,
            4.3930801392E+02,
            1.1818100929E+01,
            4.3946694946E+02,
        ],
        [
            38.0,
            -122.0,
            38.0,
            -127.0,
            -4.3930801392E+02,
            1.1818100929E+01,
            4.3946694946E+02,
        ],
        [
            38.0,
            -122.0,
            40.0,
            -119.0,
            2.5620828247E+02,
            2.2634025574E+02,
            3.4186636353E+02,
        ],
        [
            38.0,
            -122.0,
            36.0,
            -122.0,
            0.0,
            -2.2195013428E+02,
            2.2195013428E+02,
        ],
        [
            38.0,
            -122.0,
            38.25,
            -121.75,
            2.1883874893E+01,
            2.7778675079E+01,
            3.5363239288E+01,
        ],
        [
            -33.5,
            151.0,
            -33.5,
            156.0,
            4.6485357666E+02,
            -1.1212039948E+01,
            4.6498876953E+02,
        ],
        [
            38.0,
            -122.0,
            38.0,
            -121.0,
            8.7835517883E+01,
            4.7193279862E-01,
            8.7836791992E+01,
        ],
    ];

    /// The original's positions are those of the same projection with its
    /// truncated `DEGRAD`, which moves them by up to 3.3e-6 of the
    /// distance (1.5 m at 465 km); the bound is 4e-6 of the distance plus
    /// the REAL*4 rounding of the results. The `a^3` and `a^4` terms of the
    /// series are 135 m and 20 m at 5 degrees of longitude.
    #[test]
    fn matches_utmcal() {
        for [olat, olon, lat, lon, xs, ys, dist] in UTMCAL {
            let (x, y, d) = StationTerms::new(lat).offset(origin_meridian(olat), olon, lon);
            let tol = 4e-6 * dist + 2e-5;
            for (rust, original) in [(x, xs), (y, ys), (d, dist)] {
                assert!(
                    (rust - original).abs() <= tol,
                    "({olat}, {olon}) to ({lat}, {lon}): {rust} km, utmcal {original} km"
                );
            }
        }
    }

    #[test]
    fn antimeridian() {
        let a = distance_azimuth(-40.0, 179.9, -40.0, -179.9);
        let b = distance_azimuth(-40.0, -180.1, -40.0, -179.9);
        assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
        assert!(a.0 < 20.0 && (a.1 - 90.0).abs() < 0.2);
    }
}
