//! NonLinLoc's `TRANS` projections as this crate uses them (the shared
//! `seis_core::proj::Projection`): the original's values, header text,
//! rotation, longitude wrapping and poles. Against the original programs
//! in `tests/grids.rs::projections_match_original`.

use approx::assert_abs_diff_eq;
use proptest::prelude::*;
use seis_core::geo::{KM_PER_DEG_NONLINLOC as DEG2KM, wrap_dlon};
use seis_nonlinloc::Projection;

fn trans(t: &str) -> Projection {
    Projection::from_nll_trans(t).unwrap()
}

#[test]
fn simple_matches_flat_earth() {
    let p = trans("SIMPLE 35 -118 0");
    let (x, y) = p.to_xy(35.1, -118.0);
    assert_abs_diff_eq!(x, 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(y, 0.1 * DEG2KM, epsilon = 1e-9);
    let (lat, lon) = p.to_latlon(x, y);
    assert_abs_diff_eq!(lat, 35.1, epsilon = 1e-12);
    assert_abs_diff_eq!(lon, -118.0, epsilon = 1e-12);
}

/// `SIMPLE` and `SDC` at the stations' x and y of the original's Grid2Time
/// (the source line of its time grids), which a round trip cannot check.
#[test]
fn simple_and_sdc_match_the_original() {
    for (t, lat, lon, x, y) in [
        ("SIMPLE 35 -118 20", 35.1, -118.1, -4.745685, 13.560421),
        ("SIMPLE 35 -118 20", 36.5, -119.25, -47.946511, 194.948101),
        ("SIMPLE -33 -70 0", -32.5, -70.75, -70.335734, 55.597540),
        ("SDC 35 -118 -15", 35.1, -118.1, -11.684075, 8.355928),
        ("SDC 35 -118 -15", 36.5, -119.25, -152.286259, 131.495018),
        ("SDC -33 -70 25", -34.0, -69.0, 37.353396, -139.774568),
    ] {
        let got = trans(t).to_xy(lat, lon);
        assert_abs_diff_eq!(got.0, x, epsilon = 6e-7);
        assert_abs_diff_eq!(got.1, y, epsilon = 6e-7);
    }
}

#[test]
fn azimuthal_equidist_matches_oracle_header() {
    // Station STA1 of the Grid2Time oracle run: 35.1 -118.1 -> x, y.
    let p = trans("AZIMUTHAL_EQUIDIST WGS-84 35 -118 0");
    let (x, y) = p.to_xy(35.1, -118.1);
    assert_abs_diff_eq!(x, -9.107604, epsilon = 1e-6);
    assert_abs_diff_eq!(y, 11.136512, epsilon = 1e-6);
    assert_eq!(
        p.nll_transform_line().unwrap(),
        "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000"
    );
    assert_eq!(p.to_xy(35.0, -118.0), (0.0, 0.0));
    assert_eq!(p.to_latlon(0.0, 0.0), (35.0, -118.0));
}

#[test]
fn header_text_round_trips() {
    for t in [
        "NONE",
        "SIMPLE 10.5 20.25 30",
        "SDC -10 -20 0",
        "AZIMUTHAL_EQUIDIST WGS-84 35 -118 15",
        "TRANS_MERC WGS-84 35 -118 20",
        "TRANS_MERC Clarke-1880 50 10 -30 1 300000 0.9996",
        "LAMBERT WGS-84 35 -118 33.5 36.5 -15",
    ] {
        let p = trans(t);
        let line = p.nll_transform_line().unwrap();
        assert_eq!(
            Projection::from_nll_transform(&line).unwrap(),
            (t != "NONE").then_some(p.clone()),
            "{line}"
        );
        assert_eq!(trans(&p.nll_trans_args().unwrap()), p, "{t}");
    }
    let n = trans("NONE");
    assert_eq!(n.to_xy(1.0, 2.0), (2.0, 1.0));
    assert_eq!(n.to_latlon(2.0, 1.0), (1.0, 2.0));
    assert_eq!(n.rect_to_geog_azimuth(370.0), 370.0);
    for bad in [
        "LAMBERT x",
        "SIMPLE 1 2",
        "AZIMUTHAL_EQUIDIST Foo 1 2 3",
        "SIMPLE 91 0 0",
        "SIMPLE 0 181 0",
        "SIMPLE 0 0 361",
        "GLOBAL",
        "",
    ] {
        assert!(Projection::from_nll_trans(bad).is_err(), "{bad}");
    }
    assert!(Projection::from_nll_transform("TRANSFORM SIMPLE LatOrig 1").is_err());
    assert!(Projection::from_nll_transform("TRANSFORM LAMBERT").is_err());
}

/// The LAMBERT inverse keeps the longitude's quadrant (PORTING 36): the
/// original's `ilamb` takes `atan(x / (rho0 - y))` and returns about -60
/// degrees for this point 120 degrees east of the central meridian.
#[test]
fn lambert_inverse_keeps_the_quadrant() {
    let p = trans("LAMBERT Sphere 89 0 89 89 0");
    let (x, y) = p.to_xy(89.0, 120.0);
    let (lat, lon) = p.to_latlon(x, y);
    assert_abs_diff_eq!(lat, 89.0, epsilon = 1e-9);
    assert_abs_diff_eq!(lon, 120.0, epsilon = 1e-9);
}

#[test]
fn rotation_and_angles() {
    let p = trans("SIMPLE 0 0 90");
    // North is rotated 90 deg clockwise from the rect y axis: +x.
    let (x, y) = p.to_xy(1.0, 0.0);
    assert_abs_diff_eq!(x, DEG2KM, epsilon = 1e-9);
    assert_abs_diff_eq!(y, 0.0, epsilon = 1e-9);
    assert_abs_diff_eq!(p.rect_to_geog_azimuth(10.0), 280.0);
    assert_abs_diff_eq!(p.rect_to_geog_azimuth(100.0), 10.0);
    assert_abs_diff_eq!(trans("SIMPLE 0 0 -90").rect_to_geog_azimuth(300.0), 30.0);
}

#[test]
fn wrap_and_poles() {
    let p = trans("SIMPLE 0 179 0");
    let (x, _) = p.to_xy(0.0, -179.0);
    assert_abs_diff_eq!(x, 2.0 * DEG2KM, epsilon = 1e-9);
    let (_, lon) = p.to_latlon(x, 0.0);
    assert_abs_diff_eq!(lon, -179.0, epsilon = 1e-9);
    let (_, lon) = trans("SIMPLE 0 -179 0").to_latlon(-2.0 * DEG2KM, 0.0);
    assert_abs_diff_eq!(lon, 179.0, epsilon = 1e-9);
    for lat0 in [90.0f64, -90.0] {
        let a = trans(&format!("AZIMUTHAL_EQUIDIST Sphere {lat0} 0 0"));
        let (x, y) = a.to_xy(lat0 - lat0.signum() * 10.0, 30.0);
        let (lat, lon) = a.to_latlon(x, y);
        assert_abs_diff_eq!(lat, lat0 - lat0.signum() * 10.0, epsilon = 1e-9);
        assert_abs_diff_eq!(lon, 30.0, epsilon = 1e-9);
    }
    let a = trans("AZIMUTHAL_EQUIDIST Sphere 0 170 0");
    let (x, y) = a.to_xy(0.0, -170.0);
    assert_abs_diff_eq!(a.to_latlon(x, y).1, -170.0, epsilon = 1e-9);
    let a = trans("AZIMUTHAL_EQUIDIST Sphere 0 -170 0");
    let (x, y) = a.to_xy(0.0, 170.0);
    assert_abs_diff_eq!(a.to_latlon(x, y).1, 170.0, epsilon = 1e-9);
    // longitudes many turns away are wrapped without looping (PORTING 30)
    let (x, _) = a.to_xy(0.0, 170.0 + 3600.0);
    assert_abs_diff_eq!(x, a.to_xy(0.0, 170.0).0, epsilon = 1e-6);
    assert!(!a.to_xy(0.0, -1.2e60).0.is_infinite());
    // the remainder is exact: 1e20 = 280 (mod 360)
    let far = a.to_xy(10.0, 1e20);
    let near = a.to_xy(10.0, 280.0 - 360.0);
    assert_abs_diff_eq!(far.0, near.0, epsilon = 1e-6);
    assert_abs_diff_eq!(far.1, near.1, epsilon = 1e-6);
    // antipode: projection is degenerate and maps to the origin
    assert_eq!(a.to_xy(0.0, 10.0), (0.0, 0.0));
}

proptest! {
    #[test]
    fn round_trip(lat0 in -60.0f64..60.0, lon0 in -179.0f64..179.0, rot in -90.0f64..90.0,
                  dlat in -1.0f64..1.0, dlon in -1.0f64..1.0, kind in 0usize..5) {
        let p = trans(&match kind {
            0 => format!("SIMPLE {lat0} {lon0} {rot}"),
            1 => format!("SDC {lat0} {lon0} {rot}"),
            2 => format!("AZIMUTHAL_EQUIDIST WGS-84 {lat0} {lon0} {rot}"),
            3 => format!("TRANS_MERC WGS-84 {lat0} {lon0} {rot}"),
            // standard parallels on lat0's side of the equator: a proper cone
            _ => {
                let side = if lat0 < 0.0 { -1.0 } else { 1.0 };
                let (p1, p2) = (side * (lat0.abs() + 1.0), side * (lat0.abs() + 3.0));
                format!("LAMBERT WGS-84 {lat0} {lon0} {p1} {p2} {rot}")
            }
        });
        let (lat, lon) = (lat0 + dlat, lon0 + dlon);
        let (x, y) = p.to_xy(lat, lon);
        let (lat2, lon2) = p.to_latlon(x, y);
        let tol = if kind == 1 { 1e-6 } else { 1e-9 };
        prop_assert!((lat2 - lat).abs() < tol);
        prop_assert!(wrap_dlon(lon2 - lon).abs() < tol);
    }
}
