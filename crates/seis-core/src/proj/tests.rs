use super::*;
use approx::assert_abs_diff_eq;
use proptest::prelude::*;

/// Frozen copies of the programs' projection code as it was before the
/// move (NonLinLoc `projection.rs` and GrowClust `projection.rs` at
/// d9ccdc0): the dispatch, wraps and rotations. The low-level formulas
/// (`kernels`) moved verbatim and are shared.
mod original {
    use super::super::kernels::*;
    use crate::geo::{KM_PER_DEG_NONLINLOC as DEG2KM, wrap_dlon, wrap180_single_turn as wrap180};
    use geographiclib_rs::{DirectGeodesic, Geodesic, InverseGeodesic};

    #[derive(Clone, Debug, PartialEq)]
    pub enum NllKind {
        None,
        Simple,
        Sdc { xltkm: f64, xlnkm: f64 },
        AzimuthalEquidist { eq_radius: f64 },
    }

    /// NonLinLoc's `MapProjection`.
    pub struct Nll {
        pub kind: NllKind,
        pub lat0: f64,
        pub lon0: f64,
        pub rot: f64,
        pub cosang: f64,
        pub sinang: f64,
    }

    impl Nll {
        pub fn new(kind: &str, eq_radius: f64, lat0: f64, lon0: f64, rot: f64) -> Self {
            let kind = match kind {
                "NONE" => {
                    return Self {
                        kind: NllKind::None,
                        lat0: 0.0,
                        lon0: 0.0,
                        rot: 0.0,
                        cosang: 1.0,
                        sinang: 0.0,
                    };
                }
                "SIMPLE" => NllKind::Simple,
                "SDC" => {
                    let dlt1 = (SDC_DRLT * (lat0 * RPD).tan()).atan();
                    let dlt2 = (SDC_DRLT * ((lat0 + 1.0) * RPD).tan()).atan();
                    let r = SDC_ERAD * (1.0 - dlt1.sin().powi(2) * SDC_FLATTENING);
                    let xltkm = r * (dlt2 - dlt1);
                    let del = (1.0 - (1.0 - RPD.cos()) * dlt1.cos().powi(2)).acos();
                    let xlnkm = r * del / dlt1.cos();
                    NllKind::Sdc { xltkm, xlnkm }
                }
                _ => NllKind::AzimuthalEquidist { eq_radius },
            };
            let angle = -RPD * rot;
            Self {
                kind,
                lat0,
                lon0,
                rot,
                cosang: angle.cos(),
                sinang: angle.sin(),
            }
        }

        pub fn rotate_fwd(&self, x: f64, y: f64) -> (f64, f64) {
            (
                x * self.cosang - y * self.sinang,
                y * self.cosang + x * self.sinang,
            )
        }

        pub fn rotate_inv(&self, x: f64, y: f64) -> (f64, f64) {
            (
                x * self.cosang + y * self.sinang,
                y * self.cosang - x * self.sinang,
            )
        }

        pub fn to_xy(&self, lat: f64, lon: f64) -> (f64, f64) {
            match &self.kind {
                NllKind::None => (lon, lat),
                NllKind::Simple => {
                    let x = wrap180(lon - self.lon0) * DEG2KM * (RPD * lat).cos();
                    let y = (lat - self.lat0) * DEG2KM;
                    self.rotate_fwd(x, y)
                }
                NllKind::Sdc { xltkm, xlnkm } => {
                    let x = wrap180(lon - self.lon0);
                    let y = lat - self.lat0;
                    let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                    self.rotate_fwd(x * xlnkm * xlt1.cos(), y * xltkm)
                }
                NllKind::AzimuthalEquidist { eq_radius } => {
                    let (x, y) = azeqdist(*eq_radius, self.lat0, self.lon0, lat, lon);
                    self.rotate_fwd(x / 1000.0, y / 1000.0)
                }
            }
        }

        pub fn to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
            let (lat, lon) = match &self.kind {
                NllKind::None => return (y, x),
                NllKind::Simple => {
                    let (xt, yt) = self.rotate_inv(x, y);
                    let lat = self.lat0 + yt / DEG2KM;
                    (lat, self.lon0 + xt / (DEG2KM * (RPD * lat).cos()))
                }
                NllKind::Sdc { xltkm, xlnkm } => {
                    let (xt, yt) = self.rotate_inv(x, y);
                    let lat = self.lat0 + yt / xltkm;
                    let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                    (lat, self.lon0 + xt / (xlnkm * xlt1.cos()))
                }
                NllKind::AzimuthalEquidist { eq_radius } => {
                    let (xt, yt) = self.rotate_inv(x, y);
                    iazeqdist(*eq_radius, self.lat0, self.lon0, xt * 1000.0, yt * 1000.0)
                }
            };
            let lon = if lon < -180.0 {
                lon + 360.0
            } else if lon > 180.0 {
                lon - 360.0
            } else {
                lon
            };
            (lat, lon)
        }

        pub fn rect_to_geog_angle(&self, angle: f64) -> f64 {
            if self.kind == NllKind::None {
                return angle;
            }
            let a = angle - self.rot;
            if a < 0.0 {
                a + 360.0
            } else if a > 360.0 {
                a - 360.0
            } else {
                a
            }
        }
    }

    pub enum GcInner {
        Tmerc(Box<Tmerc>),
        Aeqd(Box<Geodesic>),
        Merc { k: f64 },
        Lcc { n: f64, af: f64, rho0: f64 },
    }

    /// GrowClust's `Projection` (the forward and inverse dispatch).
    pub struct Gc {
        pub inner: GcInner,
        pub e: f64,
        pub lat0: f64,
        pub lon0: f64,
        pub rotation: f64,
        pub false_easting: f64,
    }

    impl Gc {
        pub fn rotate(&self, east: f64, north: f64) -> (f64, f64) {
            if self.rotation == 0.0 {
                (east, north)
            } else {
                let (s, c) = self.rotation.to_radians().sin_cos();
                (east * c + north * s, -east * s + north * c)
            }
        }

        pub fn unrotate(&self, x: f64, y: f64) -> (f64, f64) {
            if self.rotation == 0.0 {
                (x, y)
            } else {
                let (s, c) = (-self.rotation).to_radians().sin_cos();
                (x * c + y * s, -x * s + y * c)
            }
        }

        pub fn forward(&self, lat: f64, lon: f64) -> (f64, f64) {
            let lam = wrap_dlon(lon - self.lon0).to_radians();
            let phi = lat.to_radians();
            let e = self.e;
            let (x, y) = match &self.inner {
                GcInner::Tmerc(t) => t.forward(phi, lam, e),
                GcInner::Aeqd(g) => {
                    let (s12, azi1, _azi2, _a12): (f64, f64, f64, f64) =
                        g.inverse(self.lat0, self.lon0, lat, lon);
                    let az = azi1.to_radians();
                    (s12 * az.sin() / 1000.0, s12 * az.cos() / 1000.0)
                }
                GcInner::Merc { k } => (k * lam, k * psi(phi, e)),
                GcInner::Lcc { n, af, rho0 } => {
                    let rho = af * lcc_t(phi, e).powf(*n);
                    let th = n * lam;
                    (rho * th.sin(), rho0 - rho * th.cos())
                }
            };
            self.rotate(x + self.false_easting, y)
        }

        pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
            let (x, y) = self.unrotate(x, y);
            let x = x - self.false_easting;
            let e = self.e;
            let (phi, lam) = match &self.inner {
                GcInner::Tmerc(t) => t.inverse(x, y, e),
                GcInner::Aeqd(g) => {
                    let s12 = x.hypot(y) * 1000.0;
                    let azi = x.atan2(y).to_degrees();
                    let (lat, lon): (f64, f64) = g.direct(self.lat0, self.lon0, azi, s12);
                    return (lat, wrap_dlon(lon));
                }
                GcInner::Merc { k } => (tau_to_phi(sinh_psi_inv(y / k, e)), x / k),
                GcInner::Lcc { n, af, rho0 } => {
                    let sgn = n.signum();
                    let rho = sgn * x.hypot(rho0 - y);
                    let theta = (sgn * x).atan2(sgn * (rho0 - y));
                    let lam = theta / n;
                    if rho == 0.0 {
                        (sgn * std::f64::consts::FRAC_PI_2, lam)
                    } else {
                        let t = (rho / af).powf(1.0 / n);
                        (lcc_phi(t, e), lam)
                    }
                }
            };
            (phi.to_degrees(), wrap_dlon(lam.to_degrees() + self.lon0))
        }
    }

    /// GrowClust's setup of the projection constants.
    #[allow(clippy::too_many_arguments)]
    pub fn gc(kind: usize, a: f64, f: f64, lat0: f64, lon0: f64, rot: f64, k0: f64, fe: f64) -> Gc {
        let e = (f * (2.0 - f)).sqrt();
        let a_km = a / 1000.0;
        let inner = match kind {
            0 => {
                let mut t = Tmerc::new(f, a_km, lat0);
                t.a1 *= k0;
                t.y0 *= k0;
                t.k0 = k0;
                GcInner::Tmerc(Box::new(t))
            }
            1 => GcInner::Aeqd(Box::new(Geodesic::new(a, f))),
            2 => {
                let s = lat0.to_radians().sin();
                GcInner::Merc {
                    k: a_km * lat0.to_radians().cos() / (1.0 - e * e * s * s).sqrt(),
                }
            }
            _ => {
                let (lat1, lat2) = (lat0 - 1.5, lat0 + 1.5);
                let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
                let m = |p: f64| p.cos() / (1.0 - e * e * p.sin().powi(2)).sqrt();
                let t = |p: f64| lcc_t(p, e);
                let n = if (lat1 - lat2).abs() < 1e-10 {
                    p1.sin()
                } else {
                    (m(p1).ln() - m(p2).ln()) / (t(p1).ln() - t(p2).ln())
                };
                let af = a_km * m(p1) / (n * t(p1).powf(n));
                let rho0 = af * t(lat0.to_radians()).powf(n);
                GcInner::Lcc { n, af, rho0 }
            }
        };
        Gc {
            inner,
            e,
            lat0,
            lon0,
            rotation: rot,
            false_easting: if kind == 0 { fe } else { 0.0 },
        }
    }
}

/// Bit identity, with any NaN equal to any NaN (the sign of a NaN is not
/// specified by the compiler: `(-a) * b` may become `-(a * b)`).
fn same(a: (f64, f64), b: (f64, f64)) -> bool {
    let eq = |u: f64, v: f64| u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan());
    eq(a.0, b.0) && eq(a.1, b.1)
}

fn nll_kind(i: usize) -> &'static str {
    ["NONE", "SIMPLE", "SDC", "AZIMUTHAL_EQUIDIST"][i]
}

fn shared_nll(i: usize, ell: &str, lat0: f64, lon0: f64, rot: f64) -> Projection {
    match i {
        0 => Projection::identity(),
        1 => Projection::new(ProjectionKind::Simple, None, lat0, lon0, rot).unwrap(),
        2 => Projection::new(ProjectionKind::Sdc, None, lat0, lon0, rot).unwrap(),
        _ => Projection::new(
            ProjectionKind::AzimuthalEquidistantSphere,
            Some(Ellipsoid::nonlinloc(ell).unwrap()),
            lat0,
            lon0,
            rot,
        )
        .unwrap(),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// NonLinLoc's kinds are bit-identical to the original, including the
    /// zero rotation and points far from the origin.
    #[test]
    fn nonlinloc_kinds_are_bit_identical(
        kind in 0usize..4, ell in 0usize..15, lat0 in -90.0f64..=90.0, lon0 in -180.0f64..=180.0,
        rot in prop_oneof![Just(0.0), Just(-0.0), -360.0f64..=360.0],
        lat in -100.0f64..100.0, lon in -720.0f64..720.0,
        x in -2e4f64..2e4, y in -2e4f64..2e4, angle in -400.0f64..800.0,
    ) {
        let (name, a, _) = NLL_ELLIPSOIDS[ell];
        let p = shared_nll(kind, name, lat0, lon0, rot);
        let o = original::Nll::new(nll_kind(kind), a, lat0, lon0, rot);
        prop_assert!(same(p.to_xy(lat, lon), o.to_xy(lat, lon)));
        prop_assert!(same(p.to_latlon(x, y), o.to_latlon(x, y)));
        // The port folds the original's 360 to 0.
        let original = o.rect_to_geog_angle(angle);
        let expected = if original == 360.0 { 0.0 } else { original };
        prop_assert_eq!(p.rect_to_geog_azimuth(angle).to_bits(), expected.to_bits());
    }

    /// One rotation routine serves both programs: GrowClust's form is
    /// NonLinLoc's `rotate_fwd`/`rotate_inv` bit for bit (for a non-zero
    /// rotation; GrowClust skips the arithmetic for a zero one).
    #[test]
    fn rotation_is_nonlinlocs(rot in -360.0f64..=360.0, x in -1e4f64..1e4, y in -1e4f64..1e4) {
        let p = Projection::new(ProjectionKind::Simple, None, 0.0, 0.0, rot).unwrap();
        let o = original::Nll::new("SIMPLE", 0.0, 0.0, 0.0, rot);
        prop_assert!(same(p.rotate_always(x, y), o.rotate_fwd(x, y)));
        prop_assert!(same(p.unrotate_always(x, y), o.rotate_inv(x, y)));
        if rot != 0.0 {
            prop_assert!(same(p.rotate(x, y), o.rotate_fwd(x, y)));
            prop_assert!(same(p.unrotate(x, y), o.rotate_inv(x, y)));
        }
    }

    /// GrowClust's kinds are bit-identical to the original on every PROJ
    /// ellipsoid, with and without rotation, scale and false easting.
    #[test]
    fn growclust_kinds_are_bit_identical(
        kind in 0usize..4, ell in 0usize..12, lat0 in -80.0f64..80.0, lon0 in -360.0f64..=360.0,
        rot in prop_oneof![Just(0.0), -400.0f64..400.0],
        k0 in prop_oneof![Just(1.0), 0.5f64..2.0], fe in prop_oneof![Just(0.0), -1e3f64..1e3],
        dlat in -5.0f64..5.0, dlon in -5.0f64..5.0, lat in -95.0f64..95.0, lon in -1e3f64..1e3,
        x in -2e3f64..2e3, y in -2e3f64..2e3,
    ) {
        let e = Ellipsoid::proj(PROJ_ELLIPSOIDS[ell]).unwrap();
        let kinds = [
            ProjectionKind::TransverseMercator,
            ProjectionKind::AzimuthalEquidistant,
            ProjectionKind::Mercator,
            ProjectionKind::LambertConformalConic { lat1: lat0 - 1.5, lat2: lat0 + 1.5 },
        ];
        let p = Projection::new(kinds[kind], Some(e), lat0, lon0, rot);
        // parallels symmetric about the equator are refused (by both)
        prop_assume!(p.is_ok());
        let mut p = p.unwrap();
        if kind == 0 {
            p = p.with_scale_and_false_easting(k0, fe).unwrap();
        }
        let o = original::gc(kind, e.a, e.f, lat0, lon0, rot, k0, fe);
        for (la, lo) in [(lat0 + dlat, lon0 + dlon), (lat, lon)] {
            prop_assert!(same(p.to_xy(la, lo), o.forward(la, lo)));
        }
        prop_assert!(same(p.to_latlon(x, y), o.inverse(x, y)));
    }

    /// NonLinLoc round trips (NonLinLoc's `projection.rs` test).
    #[test]
    fn round_trip(lat0 in -60.0f64..60.0, lon0 in -179.0f64..179.0, rot in -90.0f64..90.0,
                  dlat in -1.0f64..1.0, dlon in -1.0f64..1.0, kind in 1usize..4) {
        let p = shared_nll(kind, "WGS-84", lat0, lon0, rot);
        let lat = lat0 + dlat;
        let lon = lon0 + dlon;
        let (x, y) = p.to_xy(lat, lon);
        let (lat2, lon2) = p.to_latlon(x, y);
        let tol = if kind == 2 { 1e-6 } else { 1e-9 };
        prop_assert!((lat2 - lat).abs() < tol);
        prop_assert!((crate::geo::wrap180_single_turn(lon2 - lon)).abs() < tol);
    }

    /// Text forms read back exactly.
    #[test]
    fn text_forms_round_trip(
        kind in 0usize..8, ell in 0usize..15, lat0 in -89.0f64..89.0, lon0 in -180.0f64..=180.0,
        rot in -360.0f64..=360.0, k0 in 0.5f64..2.0, fe_m in -1_000_000i64..1_000_000,
    ) {
        let nll = Ellipsoid::nonlinloc(NLL_ELLIPSOIDS[ell].0).unwrap();
        let proj = Ellipsoid::proj(PROJ_ELLIPSOIDS[ell % 12]).unwrap();
        let custom = Ellipsoid::custom(nll.a * 1.001, nll.f).unwrap();
        let p = match kind {
            0 => Projection::identity(),
            1 => Projection::new(ProjectionKind::Simple, None, lat0, lon0, rot).unwrap(),
            2 => Projection::new(ProjectionKind::Sdc, None, lat0, lon0, rot).unwrap(),
            3 => Projection::new(ProjectionKind::AzimuthalEquidistantSphere, Some(nll), lat0, lon0, rot).unwrap(),
            4 => Projection::new(ProjectionKind::TransverseMercator, Some(nll), lat0, lon0, rot)
                .unwrap()
                .with_scale_and_false_easting(k0, fe_m as f64 / 1000.0)
                .unwrap(),
            5 => {
                let lcc = ProjectionKind::LambertConformalConic { lat1: 33.0, lat2: 45.0 };
                let p = Projection::new(lcc, Some(nll), lat0, lon0, rot);
                prop_assume!(p.is_ok());
                p.unwrap()
            }
            6 => Projection::new(ProjectionKind::Mercator, Some(proj), lat0, lon0, rot).unwrap(),
            _ => Projection::new(ProjectionKind::AzimuthalEquidistant, Some(custom), lat0, lon0, rot).unwrap(),
        };
        prop_assert_eq!(&Projection::from_string(&p.to_string()).unwrap(), &p);
        if kind <= 5 {
            let args = p.nll_trans_args().unwrap();
            prop_assert_eq!(&Projection::from_nll_trans(&args).unwrap(), &p);
            let line = p.nll_transform_line().unwrap();
            let back = Projection::from_nll_transform(&line).unwrap();
            prop_assert_eq!(back.is_none(), kind == 0);
            if let Some(b) = back {
                prop_assert_eq!(b.kind().name(), p.kind().name());
                prop_assert!((b.origin().0 - lat0).abs() <= 5e-7);
            }
        } else {
            prop_assert!(p.nll_trans_args().is_none() && p.nll_transform_line().is_none());
        }
    }
}

#[test]
fn proj_pins() {
    // PROJ 9 (through GrowClust3D's Proj.jl) for (38.1, -118.2) about
    // (39.665, -119.69); GrowClust `projection.rs` `known_values`.
    let t = Projection::from_proj_names("tmerc", "WGS84", 39.665, -119.69, 0.0, None).unwrap();
    let (x, y) = t.to_xy(39.665, -119.69);
    assert!(x.abs() < 1e-12 && y.abs() < 1e-9);
    let (_, y) = t.to_xy(40.165, -119.69);
    let (_, y1) = t.to_xy(39.165, -119.69);
    assert!((y - y1 - 111.034).abs() < 0.01, "{}", y - y1);
    let proj = [
        ("tmerc", "WGS84", 130.69600657286443, -172.68701954157729),
        ("tmerc", "clrk66", 130.69928192130146, -172.68353949658504),
        ("tmerc", "sphere", 130.38318414412998, -172.97376448605328),
        ("aeqd", "WGS84", 130.7028355072085, -172.66281482829467),
        ("aeqd", "clrk66", 130.70610986612257, -172.65933419063884),
        ("aeqd", "sphere", 130.390100651144, -172.9496164660041),
        ("merc", "WGS84", 127.85643576825817, 3520.58264937661),
        ("merc", "clrk66", 127.85976695685217, 3520.448647824683),
        ("merc", "sphere", 127.53902219356566, 3532.1179363969354),
        ("lcc", "WGS84", 130.68078254329114, -172.6109929555903),
        ("lcc", "clrk66", 130.68405734671163, -172.60751492286397),
        ("lcc", "sphere", 130.36801105574168, -172.8975678997311),
    ];
    for (kind, ell, xe, ye) in proj {
        let p = Projection::from_proj_names(kind, ell, 39.665, -119.69, 0.0, Some((38.0, 41.0)))
            .unwrap();
        let (x, y) = p.to_xy(38.1, -118.2);
        assert!(
            (x - xe).abs() < 1e-9 && (y - ye).abs() < 1e-9,
            "{kind} {ell}: {x} {y}"
        );
    }
}

#[test]
fn ellipsoids_match_proj() {
    // PROJ 9.5.1's ellipsoid table (`src/ellps.cpp`, through pyproj 3.7.2):
    // a (m) and flattening, and `tmerc` about (39.665, -119.69) of
    // (38.1, -118.2), km (GrowClust `projection.rs`).
    let proj = [
        (
            "WGS84",
            6378137.0,
            0.0033528106647474805,
            130.69600657286443,
            -172.68701954157729,
        ),
        (
            "GRS80",
            6378137.0,
            0.003352810681182319,
            130.69600657368176,
            -172.6870195392143,
        ),
        (
            "WGS72",
            6378135.0,
            0.003352779454167505,
            130.69596403821032,
            -172.686969880097,
        ),
        (
            "clrk80",
            6378249.145,
            0.003407546283849287,
            130.701026713102,
            -172.68218411920014,
        ),
        (
            "clrk66",
            6378206.4,
            0.0033900753039287908,
            130.69928192130146,
            -172.68353949658504,
        ),
        (
            "intl",
            6378388.0,
            0.003367003367003367,
            130.70185573134506,
            -172.69177425601137,
        ),
        (
            "new_intl",
            6378157.5,
            0.003352896192983603,
            130.69643089698218,
            -172.687562276428,
        ),
        (
            "krass",
            6378245.0,
            0.003352329869259135,
            130.69819571683934,
            -172.6900127652288,
        ),
        (
            "aust_SA",
            6378160.0,
            0.003352891869237217,
            130.69648191008386,
            -172.68763058528853,
        ),
        (
            "airy",
            6377563.396,
            0.0033408506414970775,
            130.6836579720135,
            -172.67320902670411,
        ),
        (
            "bessel",
            6377397.155,
            0.003342773182174806,
            130.68034710126318,
            -172.6684316035431,
        ),
        (
            "sphere",
            6370997.0,
            0.0,
            130.38318414412998,
            -172.97376448605328,
        ),
    ];
    for (name, a, f, x, y) in proj {
        let e = Ellipsoid::proj(name).unwrap();
        assert_eq!((e.a, e.name(), e.table()), (a, Some(name), Some("proj")));
        assert!((e.f - f).abs() < 1e-17, "{name}: {} vs {f}", e.f);
        let p = Projection::new(
            ProjectionKind::TransverseMercator,
            Some(e),
            39.665,
            -119.69,
            0.0,
        )
        .unwrap();
        let (px, py) = p.to_xy(38.1, -118.2);
        assert!(
            (px - x).abs() < 1e-9 && (py - y).abs() < 1e-9,
            "{name}: {px} {py}"
        );
    }
    assert_eq!(PROJ_ELLIPSOIDS.len(), 12);
}

#[test]
fn transverse_mercator_domain_scale_and_false_easting() {
    // PROJ 9.5.1 (pyproj 3.7.2), +proj=tmerc +ellps=WGS84 +lat_0=0 +lon_0=0
    // (GrowClust `projection.rs`).
    let p = Projection::from_proj_names("tmerc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
    let (x, y) = p.to_xy(0.0, 85.0);
    assert!(x.is_infinite() && y.is_infinite());
    for (lat, lon, xe, ye, tol) in [
        (0.0, 80.0, 15914.129087164516, 0.0, 1e-3),
        (10.0, 120.0, 8095.101814283248, 17837.00817326388, 1e-9),
        (60.0, 150.0, 1633.1787358857316, 12966.491471638817, 1e-9),
    ] {
        let (x, y) = p.to_xy(lat, lon);
        assert!(
            (x - xe).abs() < 1e-6 && (y - ye).abs() < 1e-6,
            "{lat} {lon}: {x} {y}"
        );
        let (la, lo) = p.to_latlon(x, y);
        assert!((la - lat).abs() < tol && (lo - lon).abs() < tol);
    }
    let (la, lo) = p.to_latlon(TMERC_MAX_ETA * 6400.0, 0.0);
    assert!(la.is_nan() && lo.is_nan());
    let utm = Projection::from_proj_names("tmerc", "WGS84", 36.0, -117.0, 0.0, None)
        .unwrap()
        .with_scale_and_false_easting(0.9996, 500.0)
        .unwrap();
    assert_eq!(utm.scale_and_false_easting(), (0.9996, 500.0));
    for (lat, lon, xe, ye) in [
        (36.5, -117.5, 455.2222001952508, 55.57584742478494),
        (35.4, -116.2, 572.6450758234498, -66.2516442119232),
    ] {
        let (x, y) = utm.to_xy(lat, lon);
        assert!((x - xe).abs() < 1e-9 && (y - ye).abs() < 1e-9, "{x} {y}");
        let (la, lo) = utm.to_latlon(x, y);
        assert!((la - lat).abs() < 1e-9 && (lo - lon).abs() < 1e-9);
    }
    let rot = Projection::from_proj_names("tmerc", "WGS84", 36.0, -117.0, 30.0, None)
        .unwrap()
        .with_scale_and_false_easting(0.9996, 500.0)
        .unwrap();
    let (x, y) = rot.to_xy(36.5, -117.5);
    let (e, n) = rot.unrotate(x, y);
    assert!((e - 455.2222001952508).abs() < 1e-9 && (n - 55.57584742478494).abs() < 1e-9);
    let (re, rn) = rot.rotate(e, n);
    assert!((re - x).abs() < 1e-12 && (rn - y).abs() < 1e-12);
    let base = Projection::from_proj_names("tmerc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
    for (k0, fe) in [
        (0.0, 0.0),
        (f64::NAN, 0.0),
        (2e3, 0.0),
        (1.0, f64::INFINITY),
        (1.0, 2e4),
    ] {
        assert!(base.clone().with_scale_and_false_easting(k0, fe).is_err());
    }
    let merc = Projection::from_proj_names("merc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
    assert!(merc.clone().with_scale_and_false_easting(1.0, 1.0).is_err());
    assert_eq!(merc.scale_and_false_easting(), (1.0, 0.0));
}

#[test]
fn growclust_round_trips() {
    let kinds = [
        ProjectionKind::TransverseMercator,
        ProjectionKind::AzimuthalEquidistant,
        ProjectionKind::Mercator,
        ProjectionKind::LambertConformalConic {
            lat1: 38.0,
            lat2: 41.0,
        },
        ProjectionKind::LambertConformalConic {
            lat1: 39.0,
            lat2: 39.0,
        },
    ];
    for kind in kinds {
        for rot in [0.0, 30.0, -125.0] {
            for ell in ["WGS84", "sphere", "clrk66", "airy"] {
                let e = Some(Ellipsoid::proj(ell).unwrap());
                let p = Projection::new(kind, e, 39.665, -119.69, rot).unwrap();
                for (lat, lon) in [(39.665, -119.69), (40.3, -120.5), (38.1, -118.2)] {
                    let (x, y) = p.to_xy(lat, lon);
                    let (la, lo) = p.to_latlon(x, y);
                    assert!(
                        (la - lat).abs() < 1e-9 && (lo - lon).abs() < 1e-9,
                        "{kind:?} {ell} {rot}: {la} {lo}"
                    );
                }
            }
        }
    }
    // a south-pole cone
    let s = ProjectionKind::LambertConformalConic {
        lat1: -38.0,
        lat2: -41.0,
    };
    let p = Projection::new(s, Some(Ellipsoid::proj("WGS84").unwrap()), -39.0, 20.0, 0.0).unwrap();
    let (x, y) = p.to_xy(-40.0, 21.0);
    let (la, lo) = p.to_latlon(x, y);
    assert!((la + 40.0).abs() < 1e-9 && (lo - 21.0).abs() < 1e-9);
    // the cone's apex
    let (_, _, rho0) = match p.inner {
        Inner::Lcc { n, af, rho0 } => (n, af, rho0),
        _ => unreachable!(),
    };
    assert_eq!(p.to_latlon(0.0, rho0).0, -90.0);
}

#[test]
fn nonlinloc_values_and_text() {
    // Station STA1 of the Grid2Time oracle run: 35.1 -118.1 -> x, y.
    let p = Projection::from_nll_trans("AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0").unwrap();
    let (x, y) = p.to_xy(35.1, -118.1);
    assert_abs_diff_eq!(x, -9.107604, epsilon = 1e-6);
    assert_abs_diff_eq!(y, 11.136512, epsilon = 1e-6);
    assert_eq!(
        p.nll_transform_line().unwrap(),
        "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000"
    );
    assert_eq!(p.to_xy(35.0, -118.0), (0.0, 0.0));
    assert_eq!(p.to_latlon(0.0, 0.0), (35.0, -118.0));
    let s = Projection::from_nll_trans("SIMPLE 35.0 -118.0 0.0").unwrap();
    let (x, y) = s.to_xy(35.1, -118.0);
    assert_abs_diff_eq!(x, 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(y, 0.1 * DEG2KM, epsilon = 1e-9);
    let n = Projection::from_nll_trans("NONE").unwrap();
    assert_eq!(n.nll_transform_line().unwrap(), "TRANSFORM  NONE");
    assert_eq!(n.nll_trans_args().unwrap(), "NONE");
    assert_eq!(n.to_string(), "identity");
    assert_eq!(n.to_xy(1.0, 2.0), (2.0, 1.0));
    assert_eq!(n.to_latlon(2.0, 1.0), (1.0, 2.0));
    assert_eq!(n.rect_to_geog_azimuth(370.0), 370.0);
    assert!(
        Projection::from_nll_transform("TRANSFORM  NONE")
            .unwrap()
            .is_none()
    );
    let r = Projection::from_nll_trans("SIMPLE 0 0 90").unwrap();
    assert_abs_diff_eq!(r.rect_to_geog_azimuth(10.0), 280.0);
    assert_abs_diff_eq!(r.rect_to_geog_azimuth(100.0), 10.0);
    let q = Projection::from_nll_trans("SIMPLE 0 0 -90").unwrap();
    assert_abs_diff_eq!(q.rect_to_geog_azimuth(300.0), 30.0);
    // A full turn is 0, as the conventions' [0, 360) (the original: 360).
    let s = Projection::from_nll_trans("SIMPLE 0 0 -10").unwrap();
    assert_eq!(s.rect_to_geog_azimuth(350.0), 0.0);
    assert_eq!(r.rect_to_geog_azimuth(-270.0), 0.0);
    assert_eq!(r.rect_to_geog_azimuth(90.0), 0.0);
    // the NonLinLoc ranges and parse errors
    for bad in [
        "SIMPLE 91 0 0",
        "SIMPLE 0 181 0",
        "SIMPLE 0 0 361",
        "SIMPLE 1 2",
        "AZIMUTHAL_EQUIDIST Foo 1 2 3",
        "AZIMUTHAL_EQUIDIST WGS84 1 2 3",
        "LAMBERT WGS-84 35 -118 91 36 0",
        "LAMBERT WGS-84 35 -118 33 34",
        "LAMBERT WGS-84 0 0 30 -30 0",
        "TRANS_MERC WGS-84 35 -118 0 x",
        "TRANS_MERC WGS-84 35 -118 0 1 5.5",
        "TRANS_MERC WGS-84 35 -118 0 1 0 abc",
        "TRANS_MERC WGS-84 90 -118 0",
        "GLOBAL",
        "",
    ] {
        assert!(Projection::from_nll_trans(bad).is_err(), "{bad}");
    }
    assert!(matches!(
        Projection::from_nll_trans("GLOBAL"),
        Err(ProjError::Unsupported(_))
    ));
    for bad in [
        "TRANSFORM SIMPLE LatOrig 1",
        "TRANSFORM LAMBERT",
        "TRANSFORM",
        "TRANSFORM GLOBAL",
    ] {
        assert!(Projection::from_nll_transform(bad).is_err(), "{bad}");
    }
    assert!(Projection::from_nll_transform("SDC LatOrig 1 LongOrig 2 RotCW 3").is_ok());
    // the pole is a valid NonLinLoc origin
    let pole = Projection::from_nll_trans("AZIMUTHAL_EQUIDIST Sphere 90 0 0").unwrap();
    let (x, y) = pole.to_xy(80.0, 30.0);
    let (lat, lon) = pole.to_latlon(x, y);
    assert_abs_diff_eq!(lat, 80.0, epsilon = 1e-9);
    assert_abs_diff_eq!(lon, 30.0, epsilon = 1e-9);
}

#[test]
fn trans_merc_and_lambert_in_nonlinloc_syntax() {
    // UseFalseEasting, FalseEasting (integer metres) and ScaleFactor, with
    // NonLinLoc's defaults for the shorter forms (GridLib.c, 5 to 8 fields)
    let five = Projection::from_nll_trans("TRANS_MERC WGS-84 35 -118 20").unwrap();
    assert_eq!(five.scale_and_false_easting(), (1.0, 0.0));
    assert_eq!(five.ellipsoid().unwrap().table(), Some("nonlinloc"));
    let six = Projection::from_nll_trans("TRANS_MERC WGS-84 35 -118 20 1").unwrap();
    assert_eq!(six.scale_and_false_easting(), (1.0, 500.0));
    let eight = Projection::from_nll_trans("TRANS_MERC WGS-84 35 -118 0 1 500000 0.9996").unwrap();
    assert_eq!(eight.scale_and_false_easting(), (0.9996, 500.0));
    assert_eq!(
        eight.nll_transform_line().unwrap(),
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  \
         RotCW 0.000000  UseFalseEasting 1  FalseEasting 500000  ScaleFactor 0.999600"
    );
    assert_eq!(
        eight.nll_trans_args().unwrap(),
        "TRANS_MERC WGS-84 35 -118 0 1 500000 0.9996"
    );
    assert_eq!(
        five.nll_transform_line().unwrap(),
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  \
         RotCW 20.000000  UseFalseEasting 0  FalseEasting 500000  ScaleFactor 1.000000"
    );
    // an older header without the false easting fields
    let old = Projection::from_nll_transform(
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 20.000000",
    )
    .unwrap()
    .unwrap();
    assert_eq!(old, five);
    let back = Projection::from_nll_transform(&eight.nll_transform_line().unwrap()).unwrap();
    assert_eq!(back.unwrap(), eight);
    // the origin is at the false easting
    let (x, y) = eight.to_xy(35.0, -118.0);
    assert_abs_diff_eq!(x, 500.0, epsilon = 1e-9);
    assert_abs_diff_eq!(y, 0.0, epsilon = 1e-9);
    let l = Projection::from_nll_trans("LAMBERT Clarke-1880 40.7804 15.4155 43.1993 44.9961 0")
        .unwrap();
    let line = l.nll_transform_line().unwrap();
    assert_eq!(
        line,
        "TRANSFORM  LAMBERT RefEllipsoid Clarke-1880  LatOrig 40.780400  LongOrig 15.415500  \
         FirstStdParal 43.199300  SecondStdParal 44.996100  RotCW 0.000000"
    );
    assert_eq!(Projection::from_nll_transform(&line).unwrap().unwrap(), l);
    // a false easting that is not a whole number of metres has no NonLinLoc form
    let odd = five
        .clone()
        .with_scale_and_false_easting(1.0, 0.0005)
        .unwrap();
    assert!(odd.nll_transform_line().is_none() && odd.nll_trans_args().is_none());
    // nor an origin outside NonLinLoc's ranges
    let far = Projection::new(ProjectionKind::Simple, None, 0.0, 200.0, 0.0).unwrap();
    assert!(far.nll_trans_args().is_none());
}

/// TRANS_MERC and LAMBERT against values of NonLinLoc's C `map_project.c`
/// (`tm`, `lamb`, through `latlon2rect`; gcc -O2), with the tolerances of
/// the measured differences: Krüger against C's truncated Snyder series
/// within 1e-9 km at 100 km (`proj-grid-spec.md` table 2.1: 0.010 mm at
/// lat0 = 35), LAMBERT to rounding (table 2.4).
#[test]
#[allow(clippy::excessive_precision)] // the C values as printed (%.15f)
fn trans_merc_and_lambert_match_nonlinloc_c() {
    // (TRANS args, lat, lon, x and y km from C `tm`/`lamb` and
    // `latlon2rect`'s rotation)
    let tm = [
        (
            "TRANS_MERC WGS-84 35 -118 0",
            35.5,
            -117.5,
            45.364885418741871,
            55.587526018618604,
        ),
        (
            "TRANS_MERC WGS-84 35 -118 0",
            34.2,
            -118.9,
            -82.952204279383551,
            -88.380399215631186,
        ),
        (
            "TRANS_MERC WGS-84 35 -118 20 1 500000 0.9996",
            35.5,
            -117.5,
            531.462755639076818,
            -134.305276061622180,
        ),
        (
            "TRANS_MERC Clarke-1880 50 10 -30 1 300000 0.9996",
            50.6,
            11.0,
            287.503856207643935,
            243.576856463776295,
        ),
    ];
    let lambert = [
        (
            "LAMBERT WGS-84 35 -118 33.5 36.5 -15",
            35.5,
            -117.5,
            29.423415303487495,
            65.412051616985124,
        ),
        (
            "LAMBERT Clarke-1880 40.7804 15.4155 43.1993 44.9961 0",
            41.2,
            16.0,
            49.085310383511469,
            46.833053251020608,
        ),
    ];
    for (cases, tol) in [(&tm[..], 1e-6), (&lambert[..], 1e-9)] {
        for &(args, lat, lon, xc, yc) in cases.iter() {
            let p = Projection::from_nll_trans(args).unwrap();
            let (x, y) = p.to_xy(lat, lon);
            assert!(
                (x - xc).abs() < tol && (y - yc).abs() < tol,
                "{args}: {x} {y}"
            );
            let (la, lo) = p.to_latlon(x, y);
            assert!((la - lat).abs() < 1e-9 && (lo - lon).abs() < 1e-9, "{args}");
        }
    }
}

#[test]
fn growclust3d_mapping() {
    assert_eq!(Ellipsoid::growclust3d_proj_name("WGS-84"), Some("WGS84"));
    assert_eq!(
        Ellipsoid::growclust3d_proj_name("International"),
        Some("new_intl")
    );
    assert_eq!(Ellipsoid::growclust3d_proj_name("Mars"), None);
    let tm =
        Projection::from_nll_trans("TRANS_MERC International 35 -118 10 1 500000 0.9996").unwrap();
    let g = tm.growclust3d().unwrap();
    assert_eq!(g.ellipsoid().unwrap().id, EllipsoidId::Proj("new_intl"));
    assert_eq!(g.scale_and_false_easting(), (0.9996, 500.0));
    assert_eq!(g.growclust3d().unwrap(), g);
    let az = Projection::from_nll_trans("AZIMUTHAL_EQUIDIST WGS-84 35 -118 0").unwrap();
    assert_eq!(
        az.growclust3d().unwrap().kind(),
        ProjectionKind::AzimuthalEquidistant
    );
    let l = Projection::from_nll_trans("LAMBERT Bessel 35 -118 33 37 0").unwrap();
    assert_eq!(
        l.growclust3d().unwrap().ellipsoid().unwrap().name(),
        Some("bessel")
    );
    for p in [
        Projection::identity(),
        Projection::from_nll_trans("SDC 35 -118 0").unwrap(),
    ] {
        assert!(matches!(p.growclust3d(), Err(ProjError::Unsupported(_))));
    }
    // every name of GrowClust3D's map is a PROJ ellipsoid
    let mut mapped = 0;
    for (name, ..) in super::ellipsoid::NLL_ELLIPSOIDS {
        if let Some(proj) = Ellipsoid::growclust3d_proj_name(name) {
            assert!(Ellipsoid::proj(proj).is_ok(), "{name} -> {proj}");
            mapped += 1;
        }
    }
    assert_eq!(mapped, 12);
    // NonLinLoc names absent from GrowClust3D's map
    let nad = Projection::from_nll_trans("TRANS_MERC NAD-27 35 -118 0").unwrap();
    assert!(matches!(
        nad.growclust3d(),
        Err(ProjError::UnknownEllipsoid(_))
    ));
}

#[test]
fn spherical_azimuthal_equidistant_edges() {
    // the origin and its antipode on the equator: cos(c) is exactly +-1
    let p = Projection::from_nll_trans("AZIMUTHAL_EQUIDIST WGS-84 0 20 0").unwrap();
    assert_eq!(p.to_xy(0.0, 20.0), (0.0, 0.0));
    assert_eq!(p.to_xy(0.0, -160.0), (0.0, 0.0));
    // inverse at the poles
    for (lat0, sign) in [(90.0, 1.0), (-90.0, -1.0)] {
        let p =
            Projection::from_nll_trans(&format!("AZIMUTHAL_EQUIDIST WGS-84 {lat0} 20 0")).unwrap();
        let (x, y) = p.to_xy(sign * 80.0, 50.0);
        let (lat, lon) = p.to_latlon(x, y);
        assert!((lat - sign * 80.0).abs() < 1e-9 && (lon - 50.0).abs() < 1e-9);
    }
}

#[test]
fn text_form_errors() {
    for text in [
        "aeqd a=1e20 f=0 lat0=1 lon0=2 rotation=0",
        "tmerc proj:WGS84 lat0=1 lon0=2 rotation=0 scale=-1 false_easting=0",
        "simple lat0=1 lon0=2",
        "simple lat0=1 lon0=2 rotation=0 extra=3",
    ] {
        assert!(Projection::from_string(text).is_err(), "{text}");
    }
}

#[test]
fn validation_and_errors() {
    let wgs = Some(Ellipsoid::proj("WGS84").unwrap());
    let tm = ProjectionKind::TransverseMercator;
    assert!(Projection::new(tm, wgs, 90.0, 0.0, 0.0).is_err());
    assert!(Projection::new(tm, wgs, 0.0, f64::NAN, 0.0).is_err());
    assert!(Projection::new(tm, wgs, 0.0, 0.0, f64::INFINITY).is_err());
    assert!(Projection::new(tm, None, 0.0, 0.0, 0.0).is_err());
    assert!(Projection::new(ProjectionKind::Simple, wgs, 0.0, 0.0, 0.0).is_err());
    assert!(Projection::new(ProjectionKind::Identity, None, 1.0, 0.0, 0.0).is_err());
    assert!(Projection::new(ProjectionKind::Simple, None, 90.0, 0.0, 0.0).is_ok());
    for (a, f) in [
        (-1.0, 0.0),
        (4e-314, 0.0),
        (1e6, 0.5),
        (1e6, f64::NAN),
        (f64::MAX, 0.0),
        (1.1e9, 0.0),
    ] {
        assert!(Ellipsoid::custom(a, f).is_err());
        let e = Ellipsoid {
            a,
            f,
            id: EllipsoidId::Custom,
        };
        assert!(Projection::new(tm, Some(e), 0.0, 0.0, 0.0).is_err());
    }
    for (lat1, lat2) in [
        (30.0, -30.0),
        (1e-300, -1e-8),
        (90.0, 10.0),
        (f64::NAN, 1.0),
    ] {
        let lcc = ProjectionKind::LambertConformalConic { lat1, lat2 };
        assert!(Projection::new(lcc, wgs, 0.0, 0.0, 0.0).is_err());
    }
    assert!(Ellipsoid::proj("mars").is_err() && Ellipsoid::nonlinloc("WGS84").is_err());
    assert!(Projection::from_proj_names("utm", "WGS84", 0.0, 0.0, 0.0, None).is_err());
    assert!(Projection::from_proj_names("lcc", "WGS84", 0.0, 0.0, 0.0, None).is_err());
    assert!(Projection::from_proj_names("tmerc", "WGS84", 0.0, 361.0, 0.0, None).is_err());
    let p = Projection::from_proj_names("aeqd", "GRS80", 10.0, 20.0, 5.0, None).unwrap();
    assert_eq!(p.kind(), ProjectionKind::AzimuthalEquidistant);
    assert_eq!((p.origin(), p.rotation()), ((10.0, 20.0), 5.0));
    assert_eq!(p.ellipsoid().unwrap().a, 6_378_137.0);
    assert_eq!(Ellipsoid::custom(6e6, 0.0).unwrap().name(), None);
    assert_eq!(Ellipsoid::custom(6e6, 0.0).unwrap().table(), None);
    let e = ProjError::InvalidParameter {
        name: "lat0",
        message: "x".into(),
    };
    assert_eq!(e.to_string(), "lat0: x");
    for bad in [
        "",
        "tmerc",
        "mars lat0=0",
        "simple lat0=0 lon0=0",
        "simple lat0=0 lon0=0 rotation=0 extra=1",
        "simple lat0=0 lat0=0 lon0=0 rotation=0",
        "simple lat0=x lon0=0 rotation=0",
        "simple lat0=0 lon0=0 rotation=0 junk",
        "identity lat0=0",
        "identity nonlinloc:WGS-84",
        "tmerc proj:WGS84 lat0=0 lon0=0 rotation=0",
        "aeqd proj:mars lat0=0 lon0=0 rotation=0",
        "aeqd nonlinloc:mars lat0=0 lon0=0 rotation=0",
        "aeqd a=1 lat0=0 lon0=0 rotation=0",
        "lcc proj:WGS84 lat0=0 lon0=0 rotation=0",
    ] {
        assert!(Projection::from_string(bad).is_err(), "{bad}");
    }
}

#[test]
fn equality_and_hash() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let h = |p: &Projection| {
        let mut s = DefaultHasher::new();
        p.hash(&mut s);
        s.finish()
    };
    let a = Projection::from_nll_trans("SIMPLE 0 0 0").unwrap();
    let b = Projection::new(ProjectionKind::Simple, None, -0.0, 0.0, -0.0).unwrap();
    assert_eq!(a, b);
    assert_eq!(h(&a), h(&b));
    let c = Projection::from_nll_trans("SDC 0 0 0").unwrap();
    assert_ne!(a, c);
    let lcc = Projection::from_nll_trans("LAMBERT WGS-84 35 -118 33 37 0").unwrap();
    let lcc2 = Projection::from_nll_trans("LAMBERT WGS-84 35 -118 33 38 0").unwrap();
    assert_ne!(lcc, lcc2);
    assert_ne!(h(&lcc), h(&lcc2));
    // the same values from another table differ
    let nll = Projection::from_nll_trans("TRANS_MERC GRS-80 35 -118 0").unwrap();
    let e = nll.ellipsoid().unwrap();
    let custom = Projection::new(
        ProjectionKind::TransverseMercator,
        Some(Ellipsoid::custom(e.a, e.f).unwrap()),
        35.0,
        -118.0,
        0.0,
    )
    .unwrap();
    assert_ne!(nll, custom);
    assert_eq!(nll.to_xy(36.0, -117.0), custom.to_xy(36.0, -117.0));
}
