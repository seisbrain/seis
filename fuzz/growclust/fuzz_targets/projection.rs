//! `Projection::new`/`from_names`, `forward` and `inverse` on random
//! parameters and points: never panics; valid projections round-trip
//! points near the origin.

#![no_main]

mod common;

use aseis_growclust::{Ellipsoid, Projection, ProjectionKind};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

const NAMES: [&str; 6] = ["tmerc", "aeqd", "merc", "lcc", "utm", ""];
const ELLIPSOIDS: [&str; 5] = ["WGS84", "clrk66", "sphere", "bessel", "mars"];

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let lat0 = b.f64(-89.0, 89.0);
    let lon0 = b.f64(-180.0, 180.0);
    let rot = b.f64(-360.0, 360.0);
    let projection = if b.bool() {
        let parallels = b.bool().then(|| (b.f64(-80.0, 80.0), b.f64(-80.0, 80.0)));
        let name = NAMES[b.below(NAMES.len())];
        let ell = ELLIPSOIDS[b.below(ELLIPSOIDS.len())];
        Projection::from_names(name, ell, lat0, lon0, rot, parallels)
    } else {
        let kind = match b.below(4) {
            0 => ProjectionKind::TransverseMercator,
            1 => ProjectionKind::AzimuthalEquidistant,
            2 => ProjectionKind::Mercator,
            _ => ProjectionKind::LambertConformalConic {
                lat1: b.f64(-80.0, 80.0),
                lat2: b.f64(-80.0, 80.0),
            },
        };
        let ell = Ellipsoid {
            a: b.f64(1e6, 1e7),
            f: b.f64(0.0, 0.01),
        };
        Projection::new(kind, ell, lat0, lon0, rot)
    };
    let Ok(mut p) = projection else { return };
    if b.u8() > 200 {
        // Scale and false easting (transverse Mercator only; bounded).
        match p.clone().with_scale_and_false_easting(b.f64(-1.0, 2e3), b.f64(-2e4, 2e4)) {
            Ok(q) => p = q,
            Err(_) => return,
        }
    }
    for _ in 0..4 {
        let (lat, lon) = (b.f64(-90.0, 90.0), b.f64(-540.0, 540.0));
        let (x, y) = p.forward(lat, lon);
        let _ = p.inverse(x, y);
        let _ = p.inverse(b.f64(-1e4, 1e4), b.f64(-1e4, 1e4));
    }
    // A point 0.1 degree from the origin comes back.
    let (lat, lon) = ((lat0 + 0.1).min(89.0), lon0 + 0.1);
    let (x, y) = p.forward(lat, lon);
    let (lat2, lon2) = p.inverse(x, y);
    assert!((lat2 - lat).abs() < 1e-6, "{p:?} {lat} {lat2}");
    let dlon = (lon2 - lon + 540.0).rem_euclid(360.0) - 180.0;
    assert!(
        dlon.abs() * lat.to_radians().cos() < 1e-6,
        "{p:?} {lon} {lon2}"
    );
});
