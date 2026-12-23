//! Flat-earth distances, angle wrapping and WGS84 geodesics shared by the
//! program rewrites.
//!
//! The expressions are the ones the ports use, operation for operation, so
//! that switching to these functions leaves results bit-identical. Each
//! original keeps its own kilometres-per-degree constant; the constants are
//! named after the program that defines them.

/// Kilometres per degree on a sphere of radius 6371 km, as GrowClust
/// writes it (`degkm`, ten significant digits).
pub const DEGKM: f64 = 111.194_926_6;

/// Kilometres per degree of Hypoinverse (`111.19`).
pub const KM_PER_DEG_HYPOINVERSE: f64 = 111.19;

/// Kilometres per degree of HypoDD's ph2dt event separations (`111.195`,
/// from black-box probes of the binary).
pub const KM_PER_DEG_HYPODD: f64 = 111.195;

/// NonLinLoc's mean Earth radius (km), GMT's "Sphere" (`AVG_ERAD`).
pub const AVG_ERAD_NONLINLOC: f64 = 6371.0087714;

/// Kilometres per degree of NonLinLoc (`DEG2KM`, `c111`).
pub const KM_PER_DEG_NONLINLOC: f64 = std::f64::consts::PI * AVG_ERAD_NONLINLOC / 180.0;

/// The semi-major axis (km) and the squared eccentricity of the WGS84
/// ellipsoid.
pub const WGS84_A: f64 = 6378.137;
pub const WGS84_E2: f64 = 6.694_379_990_14e-3;

/// Flat-earth epicentral distance (km) of a latitude and a longitude
/// difference (degrees), the longitude scaled by `coslat`:
/// `sqrt((dlon * coslat)^2 + dlat^2) * km_per_deg`. With [`DEGKM`] this is
/// GrowClust's `flat_km`.
#[inline]
pub fn flat_km(dlat: f64, dlon: f64, coslat: f64, km_per_deg: f64) -> f64 {
    let dx = dlon * coslat;
    (dx * dx + dlat * dlat).sqrt() * km_per_deg
}

/// Flat-earth east and north offsets (km) of a latitude and a longitude
/// difference (degrees): `(dlon * km_per_deg * coslat, dlat *
/// km_per_deg)`, the order of operations of GrowClust (`run.rs`,
/// `cluster.rs`) and HypoDD's ph2dt separations (whose callers wrap `dlon`
/// with [`wrap_dlon`] first).
#[inline]
pub fn flat_xy_km(dlat: f64, dlon: f64, coslat: f64, km_per_deg: f64) -> (f64, f64) {
    (dlon * km_per_deg * coslat, dlat * km_per_deg)
}

/// A longitude difference in [-180, 180] degrees, for any finite input:
/// `(d + 180) mod 360 - 180` (HypoDD, GrowClust's projections, Hypoinverse's
/// UTM conversion). 180 maps to -180; 180 comes out only for `d` a rounding
/// error below -180 (mod 360), where `rem_euclid` returns 360, as the
/// originals' `mod` does.
#[inline]
pub fn wrap_dlon(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// A longitude in (-180, 180] degrees (Hypoinverse `normalize_longitude`):
/// the remainder of `lon / 360`, moved by one turn when outside. 180 stays
/// 180 and -180 maps to 180.
#[inline]
pub fn normalize_longitude(lon: f64) -> f64 {
    let l = lon % 360.0;
    if l > 180.0 {
        l - 360.0
    } else if l <= -180.0 {
        l + 360.0
    } else {
        l
    }
}

/// An angle within one turn of [-180, 180] moved into it by at most one
/// turn (NonLinLoc's `wrap180` in its projections): above 180 subtract
/// 360, then below -180 add 360. Both 180 and -180 are kept as they are.
#[inline]
pub fn wrap180_single_turn(d: f64) -> f64 {
    let mut d = d;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// An angle within one turn of [0, 360) moved into it (NonLinLoc's
/// `wrap360`): add 360 below 0, subtract 360 at or above 360. Inputs in
/// [-360, 720) give [0, 360], 360 only for a negative input that rounds to
/// 360 when 360 is added (e.g. -1e-20).
#[inline]
pub fn wrap360(a: f64) -> f64 {
    if a < 0.0 {
        a + 360.0
    } else if a >= 360.0 {
        a - 360.0
    } else {
        a
    }
}

/// An axis direction in [0, 180] (NonLinLoc's `fold180`): [`wrap360`],
/// then subtract 180 at or above 180; 180 only where [`wrap360`] gives
/// 360.
#[inline]
pub fn fold180(a: f64) -> f64 {
    let a = wrap360(a);
    if a >= 180.0 { a - 180.0 } else { a }
}

/// Mean of longitudes (degrees) that is safe across the antimeridian: the
/// mean of the wrapped differences from the first longitude, added to it
/// and wrapped into [-180, 180] (180 only at the rounding edge of
/// [`wrap_dlon`]). 0 for no longitudes (HypoDD).
pub fn mean_longitude(lon: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = lon.into_iter();
    let Some(first) = it.next() else {
        return 0.0;
    };
    let (mut sum, mut n) = (0.0, 1.0);
    for l in it {
        sum += wrap_dlon(l - first);
        n += 1.0;
    }
    wrap_dlon(first + sum / n)
}

/// The unit vector from the centre of a sphere to a point (latitude and
/// longitude in degrees, the longitude in any turn).
pub fn unit_vector(lat: f64, lon: f64) -> [f64; 3] {
    let ((sin_lat, cos_lat), (sin_lon, cos_lon)) =
        (lat.to_radians().sin_cos(), lon.to_radians().sin_cos());
    [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
}

/// Unit vectors to the east, to the north and up at a point (as in
/// [`unit_vector`]), in the coordinates of that function.
pub fn local_axes(lat: f64, lon: f64) -> [[f64; 3]; 3] {
    let (sin_lat, cos_lat) = lat.to_radians().sin_cos();
    let (sin_lon, cos_lon) = lon.to_radians().sin_cos();
    [
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        unit_vector(lat, lon),
    ]
}

/// The angle (radians) between two unit vectors, from the chord between
/// them: as exact for points metres apart as for antipodes, and much
/// faster than [`wgs84_inverse`]. Times the radius of the sphere it is the
/// great-circle distance.
#[inline]
pub fn angle_between(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    2.0 * (0.5 * (x * x + y * y + z * z).sqrt()).min(1.0).asin()
}

/// Distance (m), azimuth and back azimuth (degrees) between two points
/// (latitude and longitude in degrees) on the WGS84 ellipsoid, by Karney's
/// geodesic algorithm (GeographicLib, through ``geographiclib-rs``), which
/// converges for every pair, nearly antipodal ones too. The values are
/// those of ``obspy.geodetics.gps2dist_azimuth`` (with GeographicLib):
/// the azimuth from the first point to the second clockwise from north in
/// [0, 360), and the back azimuth, from the second point to the first, as
/// the azimuth at the second point plus 180, in [0, 360]. NaN for all
/// three when a coordinate is not finite or a latitude lies outside
/// [-90, 90].
pub fn wgs84_inverse(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64, f64) {
    use geographiclib_rs::{Geodesic, InverseGeodesic};
    let ok = |lat: f64, lon: f64| lat.abs() <= 90.0 && lon.is_finite();
    if !(ok(lat1, lon1) && ok(lat2, lon2)) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (s12, azi1, azi2, _a12): (f64, f64, f64, f64) =
        Geodesic::wgs84().inverse(lat1, lon1, lat2, lon2);
    let azimuth = if azi1 < 0.0 { azi1 + 360.0 } else { azi1 };
    (s12, azimuth, azi2 + 180.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn wgs84_inverse_known_values() {
        // The WGS84 meridian quadrant.
        let (s, az, back) = wgs84_inverse(0.0, 0.0, 90.0, 0.0);
        assert!((s - 10_001_965.729_312_1).abs() < 1e-6, "{s}");
        assert_eq!((az, back), (0.0, 180.0));
        // Due west along the equator, and its back azimuth.
        let (s, az, back) = wgs84_inverse(0.0, 10.0, 0.0, 9.0);
        assert!((s - 111_319.490_793_273_6).abs() < 1e-6, "{s}");
        assert!((az - 270.0).abs() < 1e-12 && (back - 90.0).abs() < 1e-12);
        // Nearly antipodal points converge.
        let (s, ..) = wgs84_inverse(0.5, 0.0, -0.5, 179.5);
        assert!(s.is_finite() && s > 19_900_000.0);
        assert_eq!(wgs84_inverse(1.0, 2.0, 1.0, 2.0).0, 0.0);
        for bad in [(91.0, 0.0), (f64::NAN, 0.0), (0.0, f64::INFINITY)] {
            let (d, a, b) = wgs84_inverse(bad.0, bad.1, 0.0, 0.0);
            assert!(d.is_nan() && a.is_nan() && b.is_nan());
            let (d, ..) = wgs84_inverse(0.0, 0.0, bad.0, bad.1);
            assert!(d.is_nan());
        }
    }

    proptest! {
        #[test]
        fn wgs84_inverse_ranges(
            lat1 in -90.0f64..=90.0, lon1 in -540.0f64..540.0,
            lat2 in -90.0f64..=90.0, lon2 in -540.0f64..540.0,
        ) {
            let (s, az, back) = wgs84_inverse(lat1, lon1, lat2, lon2);
            prop_assert!((0.0..=20_004_000.0).contains(&s));
            prop_assert!((0.0..360.0).contains(&az), "{az}");
            prop_assert!((0.0..=360.0).contains(&back), "{back}");
            // Symmetric distance.
            let (back, ..) = wgs84_inverse(lat2, lon2, lat1, lon1);
            prop_assert!((s - back).abs() <= 1e-8 * s.max(1.0));
        }
    }

    /// The ports' original expressions.
    mod original {
        pub fn growclust_flat_km(dlat: f64, dlon: f64, coslat: f64) -> f64 {
            let dx = dlon * coslat;
            (dx * dx + dlat * dlat).sqrt() * 111.194_926_6
        }
        pub fn hypodd_separation(a: &[f64; 3], b: &[f64; 3]) -> f64 {
            let dx =
                super::wrap_dlon(a[1] - b[1]) * 111.195 * (0.5 * (a[0] + b[0])).to_radians().cos();
            let dy = (a[0] - b[0]) * 111.195;
            (dx * dx + dy * dy + (a[2] - b[2]).powi(2)).sqrt()
        }
    }

    #[test]
    fn constants() {
        assert!((DEGKM - std::f64::consts::PI * 6371.0 / 180.0).abs() < 1e-7);
        assert!((KM_PER_DEG_NONLINLOC - 111.19508).abs() < 1e-5);
        assert_eq!(KM_PER_DEG_HYPOINVERSE, 111.19);
        assert_eq!(KM_PER_DEG_HYPODD, 111.195);
    }

    #[test]
    fn boundaries() {
        assert_eq!(wrap_dlon(180.0), -180.0);
        assert_eq!(wrap_dlon(-180.0), -180.0);
        assert_eq!(wrap_dlon(190.0), -170.0);
        assert_eq!(wrap_dlon(-540.0), -180.0);
        assert_eq!(normalize_longitude(180.0), 180.0);
        assert_eq!(normalize_longitude(-180.0), 180.0);
        assert_eq!(normalize_longitude(540.0), 180.0);
        assert_eq!(normalize_longitude(-190.0), 170.0);
        assert_eq!(normalize_longitude(181.0), -179.0);
        assert_eq!(wrap180_single_turn(180.0), 180.0);
        assert_eq!(wrap180_single_turn(-180.0), -180.0);
        assert_eq!(wrap180_single_turn(181.0), -179.0);
        assert_eq!(wrap180_single_turn(-181.0), 179.0);
        assert_eq!(wrap360(-1.0), 359.0);
        assert_eq!(wrap360(360.0), 0.0);
        assert_eq!(wrap360(359.5), 359.5);
        assert_eq!(fold180(180.0), 0.0);
        assert_eq!(fold180(-90.0), 90.0);
        assert_eq!(fold180(179.0), 179.0);
        assert_eq!(mean_longitude([]), 0.0);
        assert!((mean_longitude([179.0, -179.0]) + 180.0).abs() < 1e-9);
        assert!((mean_longitude([10.0, 20.0]) - 15.0).abs() < 1e-9);
    }

    #[test]
    fn angles_on_the_sphere() {
        let angle = |a: (f64, f64), b: (f64, f64)| {
            angle_between(unit_vector(a.0, a.1), unit_vector(b.0, b.1)).to_degrees()
        };
        for (a, b, degrees) in [
            ((0.0, 0.0), (0.0, 90.0), 90.0),
            ((30.0, 10.0), (-30.0, -170.0), 180.0),
            ((90.0, 0.0), (90.0, 77.0), 0.0),
            ((60.0, 0.0), (60.0, 180.0), 60.0),
            ((0.0, 179.0), (0.0, -179.0), 2.0),
            ((0.0, 10.0), (0.0, 371.0), 1.0),
            ((45.0, 7.0), (45.00001, 7.0), 1e-5),
        ] {
            assert!((angle(a, b) - degrees).abs() < 1e-8, "{a:?} {b:?}");
        }
    }

    proptest! {
        #[test]
        fn flat_km_matches_growclust(dlat in -2.0f64..2.0, dlon in -2.0f64..2.0, lat in -80.0f64..80.0) {
            let c = lat.to_radians().cos();
            prop_assert_eq!(flat_km(dlat, dlon, c, DEGKM), original::growclust_flat_km(dlat, dlon, c));
            let (x, y) = flat_xy_km(dlat, dlon, c, DEGKM);
            prop_assert!(((x * x + y * y).sqrt() - flat_km(dlat, dlon, c, DEGKM)).abs() < 1e-9);
        }

        #[test]
        fn flat_xy_matches_hypodd(a0 in -80.0f64..80.0, a1 in -180.0f64..180.0, a2 in 0.0f64..30.0,
                                  b0 in -80.0f64..80.0, b1 in -180.0f64..180.0, b2 in 0.0f64..30.0) {
            let c = (0.5 * (a0 + b0)).to_radians().cos();
            let (dx, dy) = flat_xy_km(a0 - b0, wrap_dlon(a1 - b1), c, KM_PER_DEG_HYPODD);
            let ours = (dx * dx + dy * dy + (a2 - b2).powi(2)).sqrt();
            prop_assert_eq!(ours, original::hypodd_separation(&[a0, a1, a2], &[b0, b1, b2]));
        }

        #[test]
        fn wrapping_ranges(d in -1e4f64..1e4) {
            let w = wrap_dlon(d);
            prop_assert!((-180.0..180.0).contains(&w));
            prop_assert!(((d - w) / 360.0 - ((d - w) / 360.0).round()).abs() < 1e-9);
            let n = normalize_longitude(d);
            prop_assert!(n > -180.0 && n <= 180.0);
            prop_assert!(((d - n) / 360.0 - ((d - n) / 360.0).round()).abs() < 1e-9);
        }

        #[test]
        fn single_turn_ranges(a in -360.0f64..720.0, d in -540.0f64..540.0) {
            prop_assert!((0.0..360.0).contains(&wrap360(a)));
            prop_assert!((0.0..180.0).contains(&fold180(a)));
            let w = wrap180_single_turn(d);
            prop_assert!((-180.0..=180.0).contains(&w));
        }
    }
}
