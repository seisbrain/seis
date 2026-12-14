//! Geographic to rectangular transforms (`TRANS` statement; `latlon2rect`,
//! `rect2latlon`, `rect2latlonAngle` in `GridLib.c` and `map_project.c`).

use crate::error::{Result, invalid};

use aseis_core::geo::{KM_PER_DEG_NONLINLOC as DEG2KM, wrap180_single_turn as wrap180};

const RPD: f64 = std::f64::consts::PI / 180.0;
const SDC_DRLT: f64 = 0.99330647;
const SDC_ERAD: f64 = 6378.135;
const SDC_FLATTENING: f64 = 1.0 / 298.26;

/// Reference ellipsoids of `map_project.c` (name, equatorial radius in m,
/// flattening).
pub const ELLIPSOIDS: [(&str, f64, f64); 15] = [
    ("WGS-84", 6378137.0, 1.0 / 298.254),
    ("GRS-80", 6378137.0, 1.0 / 298.257),
    ("WGS-72", 6378135.0, 1.0 / 298.26),
    ("Australian", 6378160.0, 1.0 / 298.25),
    ("Krasovsky", 6378245.0, 1.0 / 298.3),
    ("International", 6378388.0, 1.0 / 297.0),
    ("Hayford-1909", 6378388.0, 1.0 / 297.0),
    ("Clarke-1880", 6378249.1, 1.0 / 293.46),
    ("Clarke-1866", 6378206.4, 1.0 / 294.98),
    ("Airy", 6377563.4, 1.0 / 299.32),
    ("Bessel", 6377397.2, 1.0 / 299.15),
    ("Hayford-1830", 6377276.3, 1.0 / 300.80),
    ("Sphere", 6371008.7714, 0.0),
    ("NAD-27", 6378206.4, 1.0 / 294.98),
    ("NAD-83", 6378137.4, 1.0 / 294.26),
];

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    None,
    Simple,
    Sdc { xltkm: f64, xlnkm: f64 },
    AzimuthalEquidist { ellipsoid: String, eq_radius: f64 },
}

/// A NonLinLoc map transform between geographic and rectangular (km)
/// coordinates: x east, y north, rotated clockwise by `rot` degrees.
#[derive(Clone, Debug, PartialEq)]
pub struct MapProjection {
    kind: Kind,
    lat0: f64,
    lon0: f64,
    rot: f64,
    cosang: f64,
    sinang: f64,
}

fn check_origin(lat0: f64, lon0: f64, rot: f64) -> Result<()> {
    if !(-90.0..=90.0).contains(&lat0) {
        return invalid(format!("TRANS LatOrig {lat0} not in [-90, 90]"));
    }
    if !(-180.0..=180.0).contains(&lon0) {
        return invalid(format!("TRANS LongOrig {lon0} not in [-180, 180]"));
    }
    if !(-360.0..=360.0).contains(&rot) {
        return invalid(format!("TRANS RotCW {rot} not in [-360, 360]"));
    }
    Ok(())
}

impl MapProjection {
    fn with_kind(kind: Kind, lat0: f64, lon0: f64, rot: f64) -> Result<Self> {
        check_origin(lat0, lon0, rot)?;
        let angle = -RPD * rot;
        Ok(Self {
            kind,
            lat0,
            lon0,
            rot,
            cosang: angle.cos(),
            sinang: angle.sin(),
        })
    }

    /// `TRANS NONE`: x is longitude, y is latitude.
    pub fn none() -> Self {
        Self {
            kind: Kind::None,
            lat0: 0.0,
            lon0: 0.0,
            rot: 0.0,
            cosang: 1.0,
            sinang: 0.0,
        }
    }

    /// `TRANS SIMPLE lat0 lon0 rot`.
    pub fn simple(lat0: f64, lon0: f64, rot: f64) -> Result<Self> {
        Self::with_kind(Kind::Simple, lat0, lon0, rot)
    }

    /// `TRANS SDC lat0 lon0 rot` (short-distance conversion).
    pub fn sdc(lat0: f64, lon0: f64, rot: f64) -> Result<Self> {
        check_origin(lat0, lon0, rot)?;
        let dlt1 = (SDC_DRLT * (lat0 * RPD).tan()).atan();
        let dlt2 = (SDC_DRLT * ((lat0 + 1.0) * RPD).tan()).atan();
        let r = SDC_ERAD * (1.0 - dlt1.sin().powi(2) * SDC_FLATTENING);
        let xltkm = r * (dlt2 - dlt1);
        let del = (1.0 - (1.0 - RPD.cos()) * dlt1.cos().powi(2)).acos();
        let xlnkm = r * del / dlt1.cos();
        Self::with_kind(Kind::Sdc { xltkm, xlnkm }, lat0, lon0, rot)
    }

    /// `TRANS AZIMUTHAL_EQUIDIST ellipsoid lat0 lon0 rot`. As in the
    /// original, only the ellipsoid's equatorial radius is used (spherical
    /// formulas).
    pub fn azimuthal_equidist(ellipsoid: &str, lat0: f64, lon0: f64, rot: f64) -> Result<Self> {
        let Some(&(name, eq_radius, _)) = ELLIPSOIDS.iter().find(|e| e.0 == ellipsoid) else {
            return invalid(format!("unknown reference ellipsoid {ellipsoid:?}"));
        };
        let kind = Kind::AzimuthalEquidist {
            ellipsoid: name.to_string(),
            eq_radius,
        };
        Self::with_kind(kind, lat0, lon0, rot)
    }

    /// Parse the arguments of a `TRANS` control statement
    /// (e.g. `AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0`).
    pub fn parse(args: &str) -> Result<Self> {
        let tok: Vec<&str> = args.split_whitespace().collect();
        let num = |i: usize| -> Result<f64> {
            tok.get(i)
                .and_then(|s| s.parse::<f64>().ok())
                .ok_or_else(|| crate::NllError::InvalidParameter(format!("TRANS {args}")))
        };
        match tok.first().copied() {
            Some("NONE") => Ok(Self::none()),
            Some("SIMPLE") => Self::simple(num(1)?, num(2)?, num(3)?),
            Some("SDC") => Self::sdc(num(1)?, num(2)?, num(3)?),
            Some("AZIMUTHAL_EQUIDIST") => {
                let ell = tok.get(1).copied().unwrap_or("");
                Self::azimuthal_equidist(ell, num(2)?, num(3)?, num(4)?)
            }
            _ => invalid(format!("unsupported TRANS {args:?}")),
        }
    }

    /// Clockwise rotation of the rectangular frame (degrees).
    pub fn rotation(&self) -> f64 {
        self.rot
    }

    fn rotate_fwd(&self, x: f64, y: f64) -> (f64, f64) {
        (
            x * self.cosang - y * self.sinang,
            y * self.cosang + x * self.sinang,
        )
    }

    fn rotate_inv(&self, x: f64, y: f64) -> (f64, f64) {
        (
            x * self.cosang + y * self.sinang,
            y * self.cosang - x * self.sinang,
        )
    }

    /// Geographic (deg) to rectangular (km) coordinates (`latlon2rect`).
    pub fn to_xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        match &self.kind {
            Kind::None => (lon, lat),
            Kind::Simple => {
                let x = wrap180(lon - self.lon0) * DEG2KM * (RPD * lat).cos();
                let y = (lat - self.lat0) * DEG2KM;
                self.rotate_fwd(x, y)
            }
            Kind::Sdc { xltkm, xlnkm } => {
                let x = wrap180(lon - self.lon0);
                let y = lat - self.lat0;
                let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                self.rotate_fwd(x * xlnkm * xlt1.cos(), y * xltkm)
            }
            Kind::AzimuthalEquidist { eq_radius, .. } => {
                let (x, y) = azeqdist(*eq_radius, self.lat0, self.lon0, lat, lon);
                self.rotate_fwd(x / 1000.0, y / 1000.0)
            }
        }
    }

    /// Rectangular (km) to geographic (deg) coordinates (`rect2latlon`).
    pub fn to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let (lat, lon) = match &self.kind {
            Kind::None => return (y, x),
            Kind::Simple => {
                let (xt, yt) = self.rotate_inv(x, y);
                let lat = self.lat0 + yt / DEG2KM;
                (lat, self.lon0 + xt / (DEG2KM * (RPD * lat).cos()))
            }
            Kind::Sdc { xltkm, xlnkm } => {
                let (xt, yt) = self.rotate_inv(x, y);
                let lat = self.lat0 + yt / xltkm;
                let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                (lat, self.lon0 + xt / (xlnkm * xlt1.cos()))
            }
            Kind::AzimuthalEquidist { eq_radius, .. } => {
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

    /// Rectangular azimuth (deg) to geographic azimuth (`rect2latlonAngle`).
    pub fn rect_to_geog_angle(&self, angle: f64) -> f64 {
        if self.kind == Kind::None {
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

    /// Parse a `TRANSFORM ...` line of a grid header or hyp file (the
    /// inverse of [`Self::transform_string`]).
    pub fn from_transform(line: &str) -> Result<Self> {
        let tok: Vec<&str> = line.split_whitespace().collect();
        let tok = match tok.first() {
            Some(&"TRANSFORM") => &tok[1..],
            _ => &tok[..],
        };
        let key = |k: &str| -> Result<&str> {
            tok.iter()
                .position(|t| *t == k)
                .and_then(|i| tok.get(i + 1).copied())
                .ok_or_else(|| {
                    crate::NllError::InvalidParameter(format!("TRANSFORM without {k}: {line:?}"))
                })
        };
        match tok.first().copied() {
            Some("NONE") => Ok(Self::none()),
            Some(t @ ("SIMPLE" | "SDC")) => Self::parse(&format!(
                "{t} {} {} {}",
                key("LatOrig")?,
                key("LongOrig")?,
                key("RotCW")?
            )),
            Some("AZIMUTHAL_EQUIDIST") => Self::parse(&format!(
                "AZIMUTHAL_EQUIDIST {} {} {} {}",
                key("RefEllipsoid")?,
                key("LatOrig")?,
                key("LongOrig")?,
                key("RotCW")?
            )),
            _ => invalid(format!("unsupported TRANSFORM {line:?}")),
        }
    }

    /// Projection name: `NONE`, `SIMPLE`, `SDC` or `AZIMUTHAL_EQUIDIST`.
    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::None => "NONE",
            Kind::Simple => "SIMPLE",
            Kind::Sdc { .. } => "SDC",
            Kind::AzimuthalEquidist { .. } => "AZIMUTHAL_EQUIDIST",
        }
    }

    /// Origin latitude and longitude (deg).
    pub fn origin(&self) -> (f64, f64) {
        (self.lat0, self.lon0)
    }

    /// Reference ellipsoid of `AZIMUTHAL_EQUIDIST`.
    pub fn ellipsoid(&self) -> Option<&str> {
        match &self.kind {
            Kind::AzimuthalEquidist { ellipsoid, .. } => Some(ellipsoid),
            _ => None,
        }
    }

    /// The arguments of the `TRANS` control statement (the inverse of
    /// [`Self::parse`]).
    pub fn trans_args(&self) -> String {
        match self.ellipsoid() {
            None if self.kind == Kind::None => "NONE".into(),
            None => format!("{} {} {} {}", self.name(), self.lat0, self.lon0, self.rot),
            Some(e) => format!(
                "AZIMUTHAL_EQUIDIST {e} {} {} {}",
                self.lat0, self.lon0, self.rot
            ),
        }
    }

    /// The `TRANSFORM ...` line written in grid headers and hyp files.
    pub fn transform_string(&self) -> String {
        match &self.kind {
            Kind::None => "TRANSFORM  NONE".to_string(),
            Kind::Simple | Kind::Sdc { .. } => format!(
                "TRANSFORM  {} LatOrig {:.6}  LongOrig {:.6}  RotCW {:.6}",
                if self.kind == Kind::Simple {
                    "SIMPLE"
                } else {
                    "SDC"
                },
                self.lat0,
                self.lon0,
                self.rot
            ),
            Kind::AzimuthalEquidist { ellipsoid, .. } => format!(
                "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid {ellipsoid}  LatOrig {:.6}  LongOrig {:.6}  RotCW {:.6}",
                self.lat0, self.lon0, self.rot
            ),
        }
    }
}

/// `azeqdist`: forward azimuthal equidistant projection (metres).
fn azeqdist(eq_radius: f64, lat0: f64, lon0: f64, lat: f64, lon: f64) -> (f64, f64) {
    // Whole turns into [lon0 - 180, lon0 + 180) by an exact remainder:
    // the original's add-360 loops never end for huge longitudes.
    let d = lon - lon0;
    let lon = if (-180.0..=180.0).contains(&d) {
        lon
    } else {
        lon0 + (lon.rem_euclid(360.0) - lon0 + 180.0).rem_euclid(360.0) - 180.0
    };
    let (sinp, cosp) = (lat0 * RPD).sin_cos();
    let dlon = (lon - lon0) * RPD;
    let lat = lat * RPD;
    let (slat, clat) = lat.sin_cos();
    let clon = dlon.cos();
    let cc = sinp * slat + cosp * clat * clon;
    if cc.abs() >= 1.0 {
        (0.0, 0.0)
    } else {
        let c = cc.acos();
        let k = eq_radius * c / c.sin();
        (
            k * clat * dlon.sin(),
            k * (cosp * slat - sinp * clat * clon),
        )
    }
}

/// `iazeqdist`: inverse azimuthal equidistant projection; returns (lat, lon).
fn iazeqdist(eq_radius: f64, lat0: f64, lon0: f64, x: f64, y: f64) -> (f64, f64) {
    let rho = x.hypot(y);
    if rho == 0.0 {
        return (lat0, lon0);
    }
    let (sinp, cosp) = (lat0 * RPD).sin_cos();
    let c = rho / eq_radius;
    let (sin_c, cos_c) = c.sin_cos();
    let lat = (cos_c * sinp + y * sin_c * cosp / rho).asin() / RPD;
    let mut lon = if lat0 == 90.0 {
        lon0 + x.atan2(-y) / RPD
    } else if lat0 == -90.0 {
        lon0 + x.atan2(y) / RPD
    } else {
        lon0 + (x * sin_c).atan2(rho * cosp * cos_c - y * sinp * sin_c) / RPD
    };
    if lon <= -180.0 {
        lon += 360.0;
    }
    (lat, lon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;

    #[test]
    fn simple_matches_flat_earth() {
        let p = MapProjection::simple(35.0, -118.0, 0.0).unwrap();
        let (x, y) = p.to_xy(35.1, -118.0);
        assert_abs_diff_eq!(x, 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(y, 0.1 * DEG2KM, epsilon = 1e-9);
        let (lat, lon) = p.to_latlon(x, y);
        assert_abs_diff_eq!(lat, 35.1, epsilon = 1e-12);
        assert_abs_diff_eq!(lon, -118.0, epsilon = 1e-12);
    }

    #[test]
    fn azimuthal_equidist_matches_oracle_header() {
        // Station STA1 of the Grid2Time oracle run: 35.1 -118.1 -> x, y.
        let p = MapProjection::azimuthal_equidist("WGS-84", 35.0, -118.0, 0.0).unwrap();
        let (x, y) = p.to_xy(35.1, -118.1);
        assert_abs_diff_eq!(x, -9.107604, epsilon = 1e-6);
        assert_abs_diff_eq!(y, 11.136512, epsilon = 1e-6);
        assert_eq!(
            p.transform_string(),
            "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000"
        );
        assert_eq!(p.to_xy(35.0, -118.0), (0.0, 0.0));
        assert_eq!(p.to_latlon(0.0, 0.0), (35.0, -118.0));
    }

    #[test]
    fn parse_and_strings() {
        let p = MapProjection::parse("SIMPLE 10.0 20.0 30.0").unwrap();
        assert_eq!(p.rotation(), 30.0);
        assert!(
            p.transform_string()
                .starts_with("TRANSFORM  SIMPLE LatOrig 10.000000")
        );
        let s = MapProjection::parse("SDC 10.0 20.0 0.0").unwrap();
        assert!(s.transform_string().starts_with("TRANSFORM  SDC"));
        let n = MapProjection::parse("NONE").unwrap();
        assert_eq!(n.transform_string(), "TRANSFORM  NONE");
        assert_eq!(n.to_xy(1.0, 2.0), (2.0, 1.0));
        assert_eq!(n.to_latlon(2.0, 1.0), (1.0, 2.0));
        assert_eq!(n.rect_to_geog_angle(370.0), 370.0);
        assert!(MapProjection::parse("LAMBERT x").is_err());
        assert!(MapProjection::parse("SIMPLE 1 2").is_err());
        assert!(MapProjection::parse("AZIMUTHAL_EQUIDIST Foo 1 2 3").is_err());
        assert!(MapProjection::simple(91.0, 0.0, 0.0).is_err());
        assert!(MapProjection::simple(0.0, 181.0, 0.0).is_err());
        assert!(MapProjection::simple(0.0, 0.0, 361.0).is_err());
        assert!(MapProjection::parse("").is_err());
        for t in [
            "NONE",
            "SIMPLE 10.5 20.25 30",
            "SDC -10 -20 0",
            "AZIMUTHAL_EQUIDIST WGS-84 35 -118 15",
        ] {
            let p = MapProjection::parse(t).unwrap();
            assert_eq!(
                MapProjection::from_transform(&p.transform_string()).unwrap(),
                p
            );
            assert_eq!(MapProjection::parse(&p.trans_args()).unwrap(), p);
            assert_eq!(p.name(), t.split(' ').next().unwrap());
        }
        let a = MapProjection::parse("AZIMUTHAL_EQUIDIST GRS-80 35 -118 15").unwrap();
        assert_eq!(
            (a.ellipsoid(), a.origin()),
            (Some("GRS-80"), (35.0, -118.0))
        );
        assert_eq!(s.ellipsoid(), None);
        assert!(MapProjection::from_transform("TRANSFORM SIMPLE LatOrig 1").is_err());
        assert!(MapProjection::from_transform("TRANSFORM LAMBERT").is_err());
        assert!(MapProjection::from_transform("SDC LatOrig 1 LongOrig 2 RotCW 3").is_ok());
    }

    #[test]
    fn rotation_and_angles() {
        let p = MapProjection::simple(0.0, 0.0, 90.0).unwrap();
        // North is rotated 90 deg clockwise from the rect y axis: +x.
        let (x, y) = p.to_xy(1.0, 0.0);
        assert_abs_diff_eq!(x, DEG2KM, epsilon = 1e-9);
        assert_abs_diff_eq!(y, 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(p.rect_to_geog_angle(10.0), 280.0);
        assert_abs_diff_eq!(p.rect_to_geog_angle(100.0), 10.0);
        let q = MapProjection::simple(0.0, 0.0, -90.0).unwrap();
        assert_abs_diff_eq!(q.rect_to_geog_angle(300.0), 30.0);
    }

    #[test]
    fn wrap_and_poles() {
        let p = MapProjection::simple(0.0, 179.0, 0.0).unwrap();
        let (x, _) = p.to_xy(0.0, -179.0);
        assert_abs_diff_eq!(x, 2.0 * DEG2KM, epsilon = 1e-9);
        let (_, lon) = p.to_latlon(x, 0.0);
        assert_abs_diff_eq!(lon, -179.0, epsilon = 1e-9);
        let q = MapProjection::simple(0.0, -179.0, 0.0).unwrap();
        let (_, lon) = q.to_latlon(-2.0 * DEG2KM, 0.0);
        assert_abs_diff_eq!(lon, 179.0, epsilon = 1e-9);
        for lat0 in [90.0, -90.0] {
            let a = MapProjection::azimuthal_equidist("Sphere", lat0, 0.0, 0.0).unwrap();
            let (x, y) = a.to_xy(lat0 - lat0.signum() * 10.0, 30.0);
            let (lat, lon) = a.to_latlon(x, y);
            assert_abs_diff_eq!(lat, lat0 - lat0.signum() * 10.0, epsilon = 1e-9);
            assert_abs_diff_eq!(lon, 30.0, epsilon = 1e-9);
        }
        let a = MapProjection::azimuthal_equidist("Sphere", 0.0, 170.0, 0.0).unwrap();
        let (x, y) = a.to_xy(0.0, -170.0);
        let (_, lon) = a.to_latlon(x, y);
        assert_abs_diff_eq!(lon, -170.0, epsilon = 1e-9);
        let a = MapProjection::azimuthal_equidist("Sphere", 0.0, -170.0, 0.0).unwrap();
        let (x, y) = a.to_xy(0.0, 170.0);
        let (_, lon) = a.to_latlon(x, y);
        assert_abs_diff_eq!(lon, 170.0, epsilon = 1e-9);
        // longitudes many turns away are wrapped without looping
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
                      dlat in -1.0f64..1.0, dlon in -1.0f64..1.0, kind in 0usize..3) {
            let p = match kind {
                0 => MapProjection::simple(lat0, lon0, rot).unwrap(),
                1 => MapProjection::sdc(lat0, lon0, rot).unwrap(),
                _ => MapProjection::azimuthal_equidist("WGS-84", lat0, lon0, rot).unwrap(),
            };
            let lat = lat0 + dlat;
            let lon = lon0 + dlon;
            let (x, y) = p.to_xy(lat, lon);
            let (lat2, lon2) = p.to_latlon(x, y);
            let tol = if kind == 1 { 1e-6 } else { 1e-9 };
            prop_assert!((lat2 - lat).abs() < tol);
            prop_assert!((wrap180(lon2 - lon)).abs() < tol);
        }
    }
}
