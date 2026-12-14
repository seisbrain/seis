//! Map projections of GrowClust3D (`projection.jl`, `setup_projection`):
//! transverse Mercator, azimuthal equidistant, Mercator and Lambert conformal
//! conic on the ellipsoids GrowClust3D accepts, in km, followed by a
//! rotation of the axes.
//!
//! GrowClust3D calls PROJ through Proj.jl. These are pure-Rust versions of
//! the same projections: transverse Mercator uses the sixth-order Krüger
//! series (Karney 2011), which is PROJ's default `tmerc` algorithm
//! (Poder/Engsager) to within nanometres; the azimuthal equidistant
//! projection uses exact geodesics (GeographicLib), as PROJ does; Mercator
//! and Lambert conformal conic use the closed forms of Snyder (1987).

use aseis_core::geo::wrap_dlon;
use geographiclib_rs::{DirectGeodesic, Geodesic, InverseGeodesic};

use crate::error::{GrowClustError, Result};

/// Smallest cone constant of a Lambert conformal conic projection (the sine
/// of a standard parallel of about 0.06 degrees).
const MIN_CONE_CONSTANT: f64 = 1e-3;

/// Largest normalized easting of the transverse Mercator projection, about
/// 150 degrees of arc: PROJ's `tmerc` (`exact_e_fwd`, `exact_e_inv`)
/// returns infinities beyond it, where the series no longer converges to
/// the projection (e.g. longitude 85 degrees from the central meridian on
/// the equator).
pub const TMERC_MAX_ETA: f64 = 2.623_395_162_778;

/// A reference ellipsoid: equatorial radius (m) and flattening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// Equatorial radius (m).
    pub a: f64,
    /// Flattening (0 for a sphere).
    pub f: f64,
}

impl Ellipsoid {
    /// PROJ's ellipsoid of a GrowClust3D `rellipse` name (`WGS84`, `GRS80`,
    /// `WGS72`, `clrk80`, `clrk66`, `intl`, `new_intl`, `krass`, `aust_SA`,
    /// `airy`, `bessel`, `sphere`).
    pub fn from_name(name: &str) -> Result<Self> {
        let rf = |a: f64, rf: f64| Ellipsoid { a, f: 1.0 / rf };
        let ab = |a: f64, b: f64| Ellipsoid { a, f: (a - b) / a };
        Ok(match name {
            "WGS84" => rf(6_378_137.0, 298.257_223_563),
            "GRS80" => rf(6_378_137.0, 298.257_222_101),
            "WGS72" => rf(6_378_135.0, 298.26),
            "clrk80" => rf(6_378_249.145, 293.4663),
            "clrk66" => ab(6_378_206.4, 6_356_583.8),
            "intl" => rf(6_378_388.0, 297.0),
            "new_intl" => ab(6_378_157.5, 6_356_772.2),
            "krass" => rf(6_378_245.0, 298.3),
            "aust_SA" => rf(6_378_160.0, 298.25),
            "airy" => rf(6_377_563.396, 299.324_964_6),
            "bessel" => rf(6_377_397.155, 299.152_812_8),
            "sphere" => Ellipsoid {
                a: 6_370_997.0,
                f: 0.0,
            },
            _ => {
                return Err(GrowClustError::param(
                    "rellipse",
                    format!("unknown ellipsoid {name:?}"),
                ));
            }
        })
    }

    /// The GrowClust3D name of NonLinLoc's ellipsoid name in a grid header
    /// (`nllgrid.jl`, `check_proj`).
    pub fn name_from_nll(name: &str) -> Option<&'static str> {
        Some(match name {
            "WGS-84" => "WGS84",
            "GRS-80" => "GRS80",
            "WGS-72" => "WGS72",
            "Australian" => "aust_SA",
            "Krasovsky" => "krass",
            "International" => "new_intl",
            "Hayford-1909" => "intl",
            "Clarke-1880" => "clrk80",
            "Clarke-1866" => "clrk66",
            "Airy" => "airy",
            "Bessel" => "bessel",
            "Sphere" => "sphere",
            _ => return None,
        })
    }

    fn e(&self) -> f64 {
        (self.f * (2.0 - self.f)).sqrt()
    }
}

/// The kind of projection and its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProjectionKind {
    /// Transverse Mercator (`tmerc`), scale 1 on the central meridian
    /// `lon0` (see [`Projection::with_scale_and_false_easting`]), northing
    /// 0 at `lat0`. Points more than [`TMERC_MAX_ETA`] (normalized
    /// easting) from the central meridian are outside the domain.
    TransverseMercator,
    /// Azimuthal equidistant (`aeqd`) about (`lat0`, `lon0`).
    AzimuthalEquidistant,
    /// Mercator (`merc`), true scale at latitude `lat0` (`lat_ts`), northing
    /// 0 at the equator, as GrowClust3D sets it up.
    Mercator,
    /// Lambert conformal conic (`lcc`) with standard parallels `lat1`,
    /// `lat2` and origin (`lat0`, `lon0`).
    LambertConformalConic {
        /// First standard parallel (degrees).
        lat1: f64,
        /// Second standard parallel (degrees).
        lat2: f64,
    },
}

impl ProjectionKind {
    /// The kind of a GrowClust3D / PROJ name (`tmerc`, `aeqd`, `merc`,
    /// `lcc` with the two parallels).
    pub fn from_name(name: &str, lat1: Option<f64>, lat2: Option<f64>) -> Result<Self> {
        Ok(match name {
            "tmerc" => Self::TransverseMercator,
            "aeqd" => Self::AzimuthalEquidistant,
            "merc" => Self::Mercator,
            "lcc" => match (lat1, lat2) {
                (Some(lat1), Some(lat2)) => Self::LambertConformalConic { lat1, lat2 },
                _ => {
                    return Err(GrowClustError::param(
                        "proj",
                        "lcc needs both standard parallels",
                    ));
                }
            },
            _ => {
                return Err(GrowClustError::param(
                    "proj",
                    format!("unknown projection {name:?} (tmerc, aeqd, merc or lcc)"),
                ));
            }
        })
    }

    /// The GrowClust3D name of NonLinLoc's projection name in a grid header.
    /// NonLinLoc's `AZIMUTHAL_EQUIDIST` is spherical and PROJ's `aeqd`
    /// (GrowClust3D's mapping) ellipsoidal, about 0.3 % apart in distance, so
    /// it has none.
    pub fn name_from_nll(name: &str) -> Option<&'static str> {
        Some(match name {
            "TRANS_MERC" => "tmerc",
            "MERC" => "merc",
            "LAMBERT" => "lcc",
            _ => return None,
        })
    }
}

/// A projection from longitude and latitude (degrees) to x (east) and y
/// (north) in km, followed by a rotation of the axes by `rotation` degrees
/// (GrowClust3D's `rotANG`: x' = x cos + y sin, y' = -x sin + y cos).
#[derive(Clone, Debug)]
pub struct Projection {
    kind: ProjectionKind,
    ellipsoid: Ellipsoid,
    lat0: f64,
    lon0: f64,
    rotation: f64,
    /// False easting (km), added before the rotation.
    false_easting: f64,
    inner: Inner,
}

#[derive(Clone, Debug)]
enum Inner {
    Tmerc(Box<Tmerc>),
    Aeqd(Box<Geodesic>),
    Merc { k: f64 },
    Lcc { n: f64, af: f64, rho0: f64 },
}

const N_SERIES: usize = 6;

#[derive(Clone, Debug)]
struct Tmerc {
    /// Rectifying radius times the scale (km).
    a1: f64,
    alpha: [f64; N_SERIES],
    beta: [f64; N_SERIES],
    /// Northing of the origin latitude (km).
    y0: f64,
    /// Scale factor on the central meridian (included in `a1` and `y0`).
    k0: f64,
}

/// Largest ellipsoid radius accepted (m): ten times Jupiter's, far above
/// any body a GrowClust3D frame is used on, and small enough that every
/// projection constant stays finite.
const MAX_RADIUS_M: f64 = 1e9;

impl Projection {
    /// A projection, validating its parameters: finite origin with
    /// |lat0| < 90, finite rotation, and standard parallels in (-90, 90)
    /// that are not opposite.
    pub fn new(
        kind: ProjectionKind,
        ellipsoid: Ellipsoid,
        lat0: f64,
        lon0: f64,
        rotation: f64,
    ) -> Result<Self> {
        let bad = |name: &'static str, why: &str| Err(GrowClustError::param(name, why.to_string()));
        if !(lat0.is_finite() && lat0.abs() < 90.0) {
            return bad("lat0", "must be finite and within (-90, 90)");
        }
        if !(lon0.is_finite() && lon0.abs() <= 360.0) {
            return bad("lon0", "must be finite and within [-360, 360]");
        }
        if !rotation.is_finite() {
            return bad("rotANG", "must be finite");
        }
        if !((1.0..=MAX_RADIUS_M).contains(&ellipsoid.a)
            && ellipsoid.f.is_finite()
            && (0.0..0.5).contains(&ellipsoid.f))
        {
            return bad(
                "rellipse",
                "radius must be within [1 m, 1e9 m] and flattening in [0, 0.5)",
            );
        }
        let e = ellipsoid.e();
        let a_km = ellipsoid.a / 1000.0;
        let inner = match kind {
            ProjectionKind::TransverseMercator => {
                Inner::Tmerc(Box::new(Tmerc::new(ellipsoid.f, a_km, lat0)))
            }
            ProjectionKind::AzimuthalEquidistant => {
                Inner::Aeqd(Box::new(Geodesic::new(ellipsoid.a, ellipsoid.f)))
            }
            ProjectionKind::Mercator => {
                let s = lat0.to_radians().sin();
                Inner::Merc {
                    k: a_km * lat0.to_radians().cos() / (1.0 - e * e * s * s).sqrt(),
                }
            }
            ProjectionKind::LambertConformalConic { lat1, lat2 } => {
                let ok = |p: f64| p.is_finite() && p.abs() < 90.0;
                if !(ok(lat1) && ok(lat2)) || (lat1 + lat2).abs() < 1e-10 {
                    return bad(
                        "latp1",
                        "standard parallels must be within (-90, 90) and not opposite",
                    );
                }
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
                // Parallels (nearly) symmetric about the equator make the
                // cone a cylinder (n -> 0): use Mercator instead.
                if !(n.abs() >= MIN_CONE_CONSTANT && af.is_finite() && rho0.is_finite()) {
                    return bad(
                        "latp1",
                        "standard parallels (nearly) symmetric about the equator \
                         make the cone degenerate; use merc",
                    );
                }
                Inner::Lcc { n, af, rho0 }
            }
        };
        Ok(Self {
            kind,
            ellipsoid,
            lat0,
            lon0,
            rotation,
            false_easting: 0.0,
            inner,
        })
    }

    /// This transverse Mercator projection with scale factor `k0` on the
    /// central meridian (PROJ `+k_0`, NonLinLoc `ScaleFactor`, within
    /// [1e-3, 1e3]) and `false_easting` (km, PROJ `+x_0`, NonLinLoc
    /// `FalseEasting`, at most 1e4 km in magnitude) added to x before the
    /// rotation.
    pub fn with_scale_and_false_easting(mut self, k0: f64, false_easting: f64) -> Result<Self> {
        let Inner::Tmerc(t) = &mut self.inner else {
            return Err(GrowClustError::param(
                "ScaleFactor",
                "a scale factor and false easting need a transverse Mercator projection",
            ));
        };
        if !(1e-3..=1e3).contains(&k0) {
            return Err(GrowClustError::param(
                "ScaleFactor",
                format!("must be within [1e-3, 1e3], got {k0}"),
            ));
        }
        if !(-1e4..=1e4).contains(&false_easting) {
            return Err(GrowClustError::param(
                "FalseEasting",
                format!("must be finite and at most 1e4 km in magnitude, got {false_easting}"),
            ));
        }
        t.a1 *= k0;
        t.y0 *= k0;
        t.k0 = k0;
        self.false_easting = false_easting;
        Ok(self)
    }

    /// Scale factor on the central meridian (1 except for a scaled
    /// transverse Mercator) and false easting (km).
    pub fn scale_and_false_easting(&self) -> (f64, f64) {
        let k0 = match &self.inner {
            Inner::Tmerc(t) => t.k0,
            _ => 1.0,
        };
        (k0, self.false_easting)
    }

    /// Rotate east and north (km) in the projection's own frame to (x, y).
    pub fn rotate(&self, east: f64, north: f64) -> (f64, f64) {
        if self.rotation == 0.0 {
            (east, north)
        } else {
            let (s, c) = self.rotation.to_radians().sin_cos();
            (east * c + north * s, -east * s + north * c)
        }
    }

    /// Undo [`Projection::rotate`].
    pub fn unrotate(&self, x: f64, y: f64) -> (f64, f64) {
        if self.rotation == 0.0 {
            (x, y)
        } else {
            let (s, c) = (-self.rotation).to_radians().sin_cos();
            (x * c + y * s, -x * s + y * c)
        }
    }

    /// A projection from GrowClust3D's names (see [`ProjectionKind`] and
    /// [`Ellipsoid::from_name`]).
    pub fn from_names(
        proj: &str,
        ellipsoid: &str,
        lat0: f64,
        lon0: f64,
        rotation: f64,
        parallels: Option<(f64, f64)>,
    ) -> Result<Self> {
        let kind = ProjectionKind::from_name(proj, parallels.map(|p| p.0), parallels.map(|p| p.1))?;
        Self::new(kind, Ellipsoid::from_name(ellipsoid)?, lat0, lon0, rotation)
    }

    /// The projection kind.
    pub fn kind(&self) -> ProjectionKind {
        self.kind
    }

    /// The ellipsoid.
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Origin latitude, origin longitude and rotation (degrees).
    pub fn origin(&self) -> (f64, f64, f64) {
        (self.lat0, self.lon0, self.rotation)
    }

    /// Project (lat, lon) in degrees to rotated (x, y) in km. Points the
    /// projection cannot represent (a pole in Mercator, the antipode in the
    /// azimuthal equidistant projection, points too far from the central
    /// meridian in transverse Mercator) give non-finite values.
    pub fn forward(&self, lat: f64, lon: f64) -> (f64, f64) {
        let lam = wrap_dlon(lon - self.lon0).to_radians();
        let phi = lat.to_radians();
        let e = self.ellipsoid.e();
        let (x, y) = match &self.inner {
            Inner::Tmerc(t) => t.forward(phi, lam, e),
            Inner::Aeqd(g) => {
                let (s12, azi1, _azi2, _a12): (f64, f64, f64, f64) =
                    g.inverse(self.lat0, self.lon0, lat, lon);
                let az = azi1.to_radians();
                (s12 * az.sin() / 1000.0, s12 * az.cos() / 1000.0)
            }
            Inner::Merc { k } => (k * lam, k * psi(phi, e)),
            Inner::Lcc { n, af, rho0 } => {
                let rho = af * lcc_t(phi, e).powf(*n);
                let th = n * lam;
                (rho * th.sin(), rho0 - rho * th.cos())
            }
        };
        self.rotate(x + self.false_easting, y)
    }

    /// Inverse of [`Projection::forward`]: (lat, lon) in degrees of rotated
    /// (x, y) in km.
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = self.unrotate(x, y);
        let x = x - self.false_easting;
        let e = self.ellipsoid.e();
        let (phi, lam) = match &self.inner {
            Inner::Tmerc(t) => t.inverse(x, y, e),
            Inner::Aeqd(g) => {
                let s12 = x.hypot(y) * 1000.0;
                let azi = x.atan2(y).to_degrees();
                let (lat, lon): (f64, f64) = g.direct(self.lat0, self.lon0, azi, s12);
                return (lat, wrap_dlon(lon));
            }
            Inner::Merc { k } => (tau_to_phi(sinh_psi_inv(y / k, e)), x / k),
            Inner::Lcc { n, af, rho0 } => {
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

/// Isometric latitude.
fn psi(phi: f64, e: f64) -> f64 {
    phi.tan().asinh() - e * (e * phi.sin()).atanh()
}

/// Conformal tan-latitude tau' of tan-latitude tau (Karney 2011, eq. 7).
fn taup(tau: f64, e: f64) -> f64 {
    let tau1 = tau.hypot(1.0);
    let sig = (e * (e * tau / tau1).atanh()).sinh();
    tau * sig.hypot(1.0) - sig * tau1
}

/// Inverse of [`taup`] by Newton's method (Karney 2011, eqs. 19-21).
fn tauf(taup_: f64, e: f64) -> f64 {
    let e2m = 1.0 - e * e;
    let mut tau = taup_ / e2m;
    for _ in 0..10 {
        let tp = taup(tau, e);
        let dtau = (taup_ - tp) * (1.0 + e2m * tau * tau) / (e2m * tau.hypot(1.0) * tp.hypot(1.0));
        tau += dtau;
        if dtau.abs() < 1e-15 * tau.abs().max(1.0) {
            break;
        }
    }
    tau
}

fn tau_to_phi(tau: f64) -> f64 {
    tau.atan()
}

/// tan(phi) of the isometric latitude `psi_`.
fn sinh_psi_inv(psi_: f64, e: f64) -> f64 {
    tauf(psi_.sinh(), e)
}

fn lcc_t(phi: f64, e: f64) -> f64 {
    let s = phi.sin();
    (std::f64::consts::FRAC_PI_4 - phi / 2.0).tan() / ((1.0 - e * s) / (1.0 + e * s)).powf(e / 2.0)
}

fn lcc_phi(t: f64, e: f64) -> f64 {
    // exp(-psi) = t
    tau_to_phi(sinh_psi_inv(-t.ln(), e))
}

impl Tmerc {
    fn new(f: f64, a_km: f64, lat0: f64) -> Self {
        let n = f / (2.0 - f);
        let n2 = n * n;
        let a1 = a_km / (1.0 + n) * (1.0 + n2 / 4.0 + n2 * n2 / 64.0 + n2 * n2 * n2 / 256.0);
        let p = [n, n2, n2 * n, n2 * n2, n2 * n2 * n, n2 * n2 * n2];
        let alpha = [
            p[0] / 2.0 - 2.0 * p[1] / 3.0 + 5.0 * p[2] / 16.0 + 41.0 * p[3] / 180.0
                - 127.0 * p[4] / 288.0
                + 7891.0 * p[5] / 37800.0,
            13.0 * p[1] / 48.0 - 3.0 * p[2] / 5.0 + 557.0 * p[3] / 1440.0 + 281.0 * p[4] / 630.0
                - 1983433.0 * p[5] / 1935360.0,
            61.0 * p[2] / 240.0 - 103.0 * p[3] / 140.0
                + 15061.0 * p[4] / 26880.0
                + 167603.0 * p[5] / 181440.0,
            49561.0 * p[3] / 161280.0 - 179.0 * p[4] / 168.0 + 6601661.0 * p[5] / 7257600.0,
            34729.0 * p[4] / 80640.0 - 3418889.0 * p[5] / 1995840.0,
            212378941.0 * p[5] / 319334400.0,
        ];
        let beta = [
            p[0] / 2.0 - 2.0 * p[1] / 3.0 + 37.0 * p[2] / 96.0 - p[3] / 360.0 - 81.0 * p[4] / 512.0
                + 96199.0 * p[5] / 604800.0,
            p[1] / 48.0 + p[2] / 15.0 - 437.0 * p[3] / 1440.0 + 46.0 * p[4] / 105.0
                - 1118711.0 * p[5] / 3870720.0,
            17.0 * p[2] / 480.0 - 37.0 * p[3] / 840.0 - 209.0 * p[4] / 4480.0
                + 5569.0 * p[5] / 90720.0,
            4397.0 * p[3] / 161280.0 - 11.0 * p[4] / 504.0 - 830251.0 * p[5] / 7257600.0,
            4583.0 * p[4] / 161280.0 - 108847.0 * p[5] / 3991680.0,
            20648693.0 * p[5] / 638668800.0,
        ];
        let mut t = Tmerc {
            a1,
            alpha,
            beta,
            y0: 0.0,
            k0: 1.0,
        };
        let e = (f * (2.0 - f)).sqrt();
        t.y0 = t.forward(lat0.to_radians(), 0.0, e).1;
        t
    }

    fn forward(&self, phi: f64, lam: f64, e: f64) -> (f64, f64) {
        let tp = taup(phi.tan(), e);
        let (sl, cl) = lam.sin_cos();
        let xip = tp.atan2(cl);
        let etap = (sl / tp.hypot(cl)).asinh();
        let (mut xi, mut eta) = (xip, etap);
        for (j, a) in self.alpha.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            xi += a * (k * xip).sin() * (k * etap).cosh();
            eta += a * (k * xip).cos() * (k * etap).sinh();
        }
        if eta.is_nan() || eta.abs() > TMERC_MAX_ETA {
            return (f64::INFINITY, f64::INFINITY);
        }
        (self.a1 * eta, self.a1 * xi - self.y0)
    }

    fn inverse(&self, x: f64, y: f64, e: f64) -> (f64, f64) {
        let xi = (y + self.y0) / self.a1;
        let eta = x / self.a1;
        if eta.is_nan() || eta.abs() > TMERC_MAX_ETA {
            return (f64::NAN, f64::NAN);
        }
        let (mut xip, mut etap) = (xi, eta);
        for (j, b) in self.beta.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            xip -= b * (k * xi).sin() * (k * eta).cosh();
            etap -= b * (k * xi).cos() * (k * eta).sinh();
        }
        let (s, c) = xip.sin_cos();
        let sh = etap.sinh();
        let tp = s / sh.hypot(c);
        let lam = sh.atan2(c);
        (tauf(tp, e).atan(), lam)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wgs84(kind: ProjectionKind, rot: f64) -> Projection {
        Projection::new(
            kind,
            Ellipsoid::from_name("WGS84").unwrap(),
            39.665,
            -119.69,
            rot,
        )
        .unwrap()
    }

    #[test]
    fn known_values() {
        let t = wgs84(ProjectionKind::TransverseMercator, 0.0);
        let (x, y) = t.forward(39.665, -119.69);
        assert!(x.abs() < 1e-12 && y.abs() < 1e-9);
        // One degree of latitude along the central meridian near 40 N is
        // the meridian arc length, 111.03 km.
        let (_, y) = t.forward(40.165, -119.69);
        let (_, y1) = t.forward(39.165, -119.69);
        assert!((y - y1 - 111.034).abs() < 0.01, "{}", y - y1);
        // PROJ 9 (through GrowClust3D's Proj.jl) for (38.1, -118.2).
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
            let p = Projection::from_names(kind, ell, 39.665, -119.69, 0.0, Some((38.0, 41.0)))
                .unwrap();
            let (x, y) = p.forward(38.1, -118.2);
            // 1 micrometre.
            assert!(
                (x - xe).abs() < 1e-9 && (y - ye).abs() < 1e-9,
                "{kind} {ell}: {x} {y}"
            );
        }
    }

    #[test]
    fn ellipsoids_match_proj() {
        // PROJ 9.5.1's ellipsoid table (`src/ellps.cpp`, read through
        // pyproj 3.7.2 `get_ellps_map`): a (m) and flattening, and the
        // `tmerc` projection about (39.665, -119.69) of (38.1, -118.2), km.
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
            let e = Ellipsoid::from_name(name).unwrap();
            assert_eq!(e.a, a, "{name}");
            assert!((e.f - f).abs() < 1e-17, "{name}: {} vs {f}", e.f);
            let p = Projection::new(ProjectionKind::TransverseMercator, e, 39.665, -119.69, 0.0)
                .unwrap();
            let (px, py) = p.forward(38.1, -118.2);
            assert!(
                (px - x).abs() < 1e-9 && (py - y).abs() < 1e-9,
                "{name}: {px} {py}"
            );
        }
    }

    #[test]
    fn transverse_mercator_domain_scale_and_false_easting() {
        // PROJ 9.5.1 (pyproj 3.7.2), +proj=tmerc +ellps=WGS84 +lat_0=0
        // +lon_0=0: (0, 85) is outside the domain (infinite); (0, 80) and
        // the far side (10, 120) are not.
        let p = Projection::from_names("tmerc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
        let (x, y) = p.forward(0.0, 85.0);
        assert!(x.is_infinite() && y.is_infinite());
        // Round trips: near the edge of the domain the series converge
        // slowly (PROJ's own round trip of (0, 80) is off by 1.7e-4 degrees).
        for (lat, lon, xe, ye, tol) in [
            (0.0, 80.0, 15914.129087164516, 0.0, 1e-3),
            (10.0, 120.0, 8095.101814283248, 17837.00817326388, 1e-9),
            (60.0, 150.0, 1633.1787358857316, 12966.491471638817, 1e-9),
        ] {
            let (x, y) = p.forward(lat, lon);
            assert!(
                (x - xe).abs() < 1e-6 && (y - ye).abs() < 1e-6,
                "{lat} {lon}: {x} {y}"
            );
            let (la, lo) = p.inverse(x, y);
            assert!(
                (la - lat).abs() < tol && (lo - lon).abs() < tol,
                "{lat} {lon}: {la} {lo}"
            );
        }
        let (la, lo) = p.inverse(TMERC_MAX_ETA * 6400.0, 0.0);
        assert!(la.is_nan() && lo.is_nan());
        // UTM-style: +lat_0=36 +lon_0=-117 +k_0=0.9996 +x_0=500000.
        let utm = Projection::from_names("tmerc", "WGS84", 36.0, -117.0, 0.0, None)
            .unwrap()
            .with_scale_and_false_easting(0.9996, 500.0)
            .unwrap();
        assert_eq!(utm.scale_and_false_easting(), (0.9996, 500.0));
        for (lat, lon, xe, ye) in [
            (36.5, -117.5, 455.2222001952508, 55.57584742478494),
            (35.4, -116.2, 572.6450758234498, -66.2516442119232),
        ] {
            let (x, y) = utm.forward(lat, lon);
            assert!((x - xe).abs() < 1e-9 && (y - ye).abs() < 1e-9, "{x} {y}");
            let (la, lo) = utm.inverse(x, y);
            assert!((la - lat).abs() < 1e-9 && (lo - lon).abs() < 1e-9);
        }
        // Rotation commutes with the false easting as in NonLinLoc (added
        // before rotating).
        let rot = Projection::from_names("tmerc", "WGS84", 36.0, -117.0, 30.0, None)
            .unwrap()
            .with_scale_and_false_easting(0.9996, 500.0)
            .unwrap();
        let (x, y) = rot.forward(36.5, -117.5);
        let (e, n) = rot.unrotate(x, y);
        assert!((e - 455.2222001952508).abs() < 1e-9 && (n - 55.57584742478494).abs() < 1e-9);
        let (re, rn) = rot.rotate(e, n);
        assert!((re - x).abs() < 1e-12 && (rn - y).abs() < 1e-12);
        // Bounds, and other projections have none.
        let base = Projection::from_names("tmerc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
        for (k0, fe) in [
            (0.0, 0.0),
            (f64::NAN, 0.0),
            (2e3, 0.0),
            (1.0, f64::INFINITY),
            (1.0, 2e4),
        ] {
            assert!(base.clone().with_scale_and_false_easting(k0, fe).is_err());
        }
        let merc = Projection::from_names("merc", "WGS84", 0.0, 0.0, 0.0, None).unwrap();
        assert!(merc.clone().with_scale_and_false_easting(1.0, 1.0).is_err());
        assert_eq!(merc.scale_and_false_easting(), (1.0, 0.0));
    }

    #[test]
    fn round_trips() {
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
                    let p = Projection::new(
                        kind,
                        Ellipsoid::from_name(ell).unwrap(),
                        39.665,
                        -119.69,
                        rot,
                    )
                    .unwrap();
                    for (lat, lon) in [(39.665, -119.69), (40.3, -120.5), (38.1, -118.2)] {
                        let (x, y) = p.forward(lat, lon);
                        let (la, lo) = p.inverse(x, y);
                        assert!(
                            (la - lat).abs() < 1e-9 && (lo - lon).abs() < 1e-9,
                            "{kind:?} {ell} {rot}: {la} {lo}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn local_distances_agree() {
        // All projections are near-isometric close to the origin: distances
        // agree with the geodesic to 0.1 % within 50 km.
        let g = Geodesic::wgs84();
        let (lat2, lon2) = (39.9, -119.4);
        let s: f64 = g.inverse(39.665, -119.69, lat2, lon2);
        for kind in [
            ProjectionKind::TransverseMercator,
            ProjectionKind::AzimuthalEquidistant,
            ProjectionKind::LambertConformalConic {
                lat1: 39.0,
                lat2: 40.0,
            },
        ] {
            let p = wgs84(kind, 17.0);
            let (x0, y0) = p.forward(39.665, -119.69);
            let (x, y) = p.forward(lat2, lon2);
            let d = (x - x0).hypot(y - y0);
            assert!((d - s / 1000.0).abs() < 1e-3 * d, "{kind:?} {d}");
        }
        // Mercator at latitude of true scale 39.665.
        let m = wgs84(ProjectionKind::Mercator, 0.0);
        let (x0, _) = m.forward(39.665, -119.69);
        let (x1, _) = m.forward(39.665, -119.59);
        let along: f64 = g.inverse(39.665, -119.69, 39.665, -119.59);
        assert!(((x1 - x0) - along / 1000.0).abs() < 1e-3);
        // Rotation by 90 degrees maps east to south.
        let r = wgs84(ProjectionKind::TransverseMercator, 90.0);
        let (x, y) = r.forward(39.665, -119.6);
        assert!(x.abs() < 0.01 && y < -7.0, "{x} {y}");
    }

    #[test]
    fn names_and_validation() {
        assert!(Ellipsoid::from_name("mars").is_err());
        assert!(ProjectionKind::from_name("utm", None, None).is_err());
        assert!(ProjectionKind::from_name("lcc", Some(30.0), None).is_err());
        assert_eq!(Ellipsoid::name_from_nll("WGS-84"), Some("WGS84"));
        assert_eq!(Ellipsoid::name_from_nll("Mars"), None);
        assert_eq!(ProjectionKind::name_from_nll("LAMBERT"), Some("lcc"));
        assert_eq!(ProjectionKind::name_from_nll("SIMPLE"), None);
        assert_eq!(ProjectionKind::name_from_nll("AZIMUTHAL_EQUIDIST"), None);
        let ok = Ellipsoid::from_name("WGS84").unwrap();
        let tm = ProjectionKind::TransverseMercator;
        assert!(Projection::new(tm, ok, 90.0, 0.0, 0.0).is_err());
        assert!(Projection::new(tm, ok, 0.0, f64::NAN, 0.0).is_err());
        assert!(Projection::new(tm, ok, 0.0, 0.0, f64::INFINITY).is_err());
        // (A radius of f64::MAX overflowed the transverse Mercator
        // northing of the origin to -inf; found by fuzzing.)
        for (a, f) in [
            (-1.0, 0.0),
            (4e-314, 0.0),
            (1e6, 0.5),
            (1e6, f64::NAN),
            (f64::MAX, 0.0),
            (1.1e9, 0.0),
        ] {
            assert!(Projection::new(tm, Ellipsoid { a, f }, 0.0, 0.0, 0.0).is_err());
        }
        let lcc = ProjectionKind::LambertConformalConic {
            lat1: 30.0,
            lat2: -30.0,
        };
        assert!(Projection::new(lcc, ok, 0.0, 0.0, 0.0).is_err());
        let flat = ProjectionKind::LambertConformalConic {
            lat1: 1e-300,
            lat2: -1e-8,
        };
        assert!(Projection::new(flat, ok, 0.0, 0.0, 0.0).is_err());
        let p = Projection::from_names("aeqd", "GRS80", 10.0, 20.0, 5.0, None).unwrap();
        assert_eq!(p.kind(), ProjectionKind::AzimuthalEquidistant);
        assert_eq!(p.origin(), (10.0, 20.0, 5.0));
        assert_eq!(p.ellipsoid().a, 6_378_137.0);
    }
}
