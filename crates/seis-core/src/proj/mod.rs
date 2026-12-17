//! Map projections between geographic coordinates (degrees) and a local
//! rectangular frame in km (x east, y north, unless rotated: north lies the
//! rotation clockwise from y), shared by the program rewrites.
//!
//! Two families, each moved verbatim from the program that ported it, so
//! that every program keeps its results bit for bit:
//!
//! * NonLinLoc's `TRANS` transforms (`latlon2rect`, `rect2latlon`,
//!   `rect2latlonAngle` in `GridLib.c`; `azeqdist`/`iazeqdist` in
//!   `map_project.c`): [`ProjectionKind::Identity`] (`NONE`),
//!   [`ProjectionKind::Simple`], [`ProjectionKind::Sdc`] and the spherical
//!   [`ProjectionKind::AzimuthalEquidistantSphere`] (`AZIMUTHAL_EQUIDIST`).
//!   They wrap longitude differences by one turn
//!   ([`crate::geo::wrap180_single_turn`]).
//! * GrowClust3D's PROJ projections (`projection.jl`): transverse Mercator
//!   (the sixth-order Krüger series, PROJ's default `tmerc` to within
//!   nanometres), the geodesic azimuthal equidistant projection
//!   (GeographicLib, as PROJ's `aeqd`), Mercator and Lambert conformal
//!   conic (Snyder's closed forms). They wrap with
//!   [`crate::geo::wrap_dlon`]. NonLinLoc's `TRANS_MERC` and `LAMBERT`
//!   use these formulas on NonLinLoc's ellipsoids.
//!
//! The ellipsoid tables are not unified: NonLinLoc's `map_project.c`
//! values are Snyder's rounded ones (its `WGS-84` has 1/f = 298.254) and
//! differ from PROJ's. An [`Ellipsoid`] records the table it came from, and
//! text forms resolve names in the table of their syntax.
//!
//! The rotation is one routine for both families ([`Projection::rotate`]),
//! bit-identical to NonLinLoc's `cos(-rot)`/`sin(-rot)` form; only
//! GrowClust's shortcut for a zero rotation is kept to its kinds.

mod ellipsoid;
mod kernels;
mod text;

#[cfg(test)]
mod tests;

use geographiclib_rs::{DirectGeodesic, Geodesic, InverseGeodesic};

use crate::geo::{KM_PER_DEG_NONLINLOC as DEG2KM, wrap_dlon, wrap180_single_turn as wrap180};
use crate::units::in_m;
use kernels::{
    RPD, SDC_DRLT, Tmerc, azeqdist, iazeqdist, lcc_phi, lcc_t, psi, sdc_constants, sinh_psi_inv,
    tau_to_phi,
};

pub use ellipsoid::{Ellipsoid, EllipsoidId, NLL_ELLIPSOIDS, PROJ_ELLIPSOIDS};

/// Errors of projection parameters and text forms.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ProjError {
    /// A parameter is out of its range.
    #[error("{name}: {message}")]
    InvalidParameter {
        /// The parameter.
        name: &'static str,
        /// What is wrong with it.
        message: String,
    },
    /// An ellipsoid name not in the table of its syntax.
    #[error("unknown ellipsoid {0:?}")]
    UnknownEllipsoid(String),
    /// A projection this module does not implement.
    #[error("unsupported projection {0:?}")]
    Unsupported(String),
    /// Text that is not a projection.
    #[error("cannot parse {what}: {text:?}")]
    Parse {
        /// The form expected.
        what: &'static str,
        /// The text.
        text: String,
    },
}

/// Result of this module.
pub type Result<T> = std::result::Result<T, ProjError>;

/// Largest normalized easting of the transverse Mercator projection, about
/// 150 degrees of arc: PROJ's `tmerc` (`exact_e_fwd`, `exact_e_inv`)
/// returns infinities beyond it, where the series no longer converges to
/// the projection (e.g. longitude 85 degrees from the central meridian on
/// the equator).
pub const TMERC_MAX_ETA: f64 = 2.623_395_162_778;

/// Smallest cone constant of a Lambert conformal conic projection (the sine
/// of a standard parallel of about 0.06 degrees).
const MIN_CONE_CONSTANT: f64 = 1e-3;

/// The kind of projection and its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProjectionKind {
    /// NonLinLoc `NONE`: x is the longitude and y the latitude (degrees).
    Identity,
    /// NonLinLoc `SIMPLE`: flat earth with NonLinLoc's km per degree.
    Simple,
    /// NonLinLoc `SDC`: the USGS short-distance conversion.
    Sdc,
    /// NonLinLoc `AZIMUTHAL_EQUIDIST`: spherical, with the ellipsoid's
    /// equatorial radius.
    AzimuthalEquidistantSphere,
    /// PROJ `aeqd` about (`lat0`, `lon0`): exact geodesics on the ellipsoid.
    AzimuthalEquidistant,
    /// Transverse Mercator (PROJ `tmerc`, NonLinLoc `TRANS_MERC`), scale 1
    /// on the central meridian `lon0` (see
    /// [`Projection::with_scale_and_false_easting`]), northing 0 at `lat0`.
    /// Points more than [`TMERC_MAX_ETA`] (normalized easting) from the
    /// central meridian are outside the domain.
    TransverseMercator,
    /// Mercator (PROJ `merc`), true scale at latitude `lat0` (`lat_ts`),
    /// northing 0 at the equator, as GrowClust3D sets it up.
    Mercator,
    /// Lambert conformal conic (PROJ `lcc`, NonLinLoc `LAMBERT`) with
    /// standard parallels `lat1`, `lat2` and origin (`lat0`, `lon0`).
    LambertConformalConic {
        /// First standard parallel (degrees).
        lat1: f64,
        /// Second standard parallel (degrees).
        lat2: f64,
    },
}

impl ProjectionKind {
    /// The kind's name in [`Projection`]'s text form: `identity`, `simple`,
    /// `sdc`, `aeqd_sphere`, `aeqd`, `tmerc`, `merc` or `lcc`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Simple => "simple",
            Self::Sdc => "sdc",
            Self::AzimuthalEquidistantSphere => "aeqd_sphere",
            Self::AzimuthalEquidistant => "aeqd",
            Self::TransverseMercator => "tmerc",
            Self::Mercator => "merc",
            Self::LambertConformalConic { .. } => "lcc",
        }
    }

    /// True for NonLinLoc's own formulas (single-turn wraps, origin
    /// latitudes up to the poles).
    fn is_nll(&self) -> bool {
        matches!(
            self,
            Self::Identity | Self::Simple | Self::Sdc | Self::AzimuthalEquidistantSphere
        )
    }

    /// True for kinds that use an ellipsoid.
    pub fn uses_ellipsoid(&self) -> bool {
        !matches!(self, Self::Identity | Self::Simple | Self::Sdc)
    }
}

/// A projection from latitude and longitude (degrees) to x (east) and y
/// (north) in km, followed by a rotation of the axes by `rotation` degrees
/// counter-clockwise, so that north lies `rotation` clockwise from y
/// (x' = x cos r + y sin r, y' = -x sin r + y cos r: GrowClust3D's
/// `rotANG`, NonLinLoc's `RotCW`; with r = 30, y points to azimuth 330).
///
/// Equality compares every defining parameter exactly (kind, ellipsoid and
/// its table, origin, rotation, scale and false easting).
#[derive(Clone, Debug)]
pub struct Projection {
    kind: ProjectionKind,
    ellipsoid: Option<Ellipsoid>,
    lat0: f64,
    lon0: f64,
    rotation: f64,
    k0: f64,
    /// False easting (km), added before the rotation.
    false_easting: f64,
    inner: Inner,
}

#[derive(Clone, Debug)]
enum Inner {
    Identity,
    Simple,
    Sdc { xltkm: f64, xlnkm: f64 },
    AzEqSphere { eq_radius: f64 },
    Tmerc(Box<Tmerc>),
    Aeqd(Box<Geodesic>),
    Merc { k: f64 },
    Lcc { n: f64, af: f64, rho0: f64 },
}

fn bad<T>(name: &'static str, message: impl Into<String>) -> Result<T> {
    Err(ProjError::InvalidParameter {
        name,
        message: message.into(),
    })
}

impl Projection {
    /// A projection, checking what keeps its formulas finite: a finite
    /// origin with |lat0| < 90 (|lat0| <= 90 for NonLinLoc's `SIMPLE`, `SDC`
    /// and spherical azimuthal equidistant kinds), a finite rotation, an
    /// ellipsoid for the kinds that use one (and none for the others; see
    /// [`Ellipsoid::validate`]), standard parallels within (-90, 90) that
    /// are not (nearly) opposite. [`ProjectionKind::Identity`] has no
    /// origin or rotation: they must be 0. The text forms add each
    /// original's own ranges.
    pub fn new(
        kind: ProjectionKind,
        ellipsoid: Option<Ellipsoid>,
        lat0: f64,
        lon0: f64,
        rotation: f64,
    ) -> Result<Self> {
        let pole_ok = kind.is_nll() && lat0.abs() == 90.0;
        if !(lat0.is_finite() && (lat0.abs() < 90.0 || pole_ok)) {
            return bad(
                "lat0",
                format!("must be finite and within (-90, 90), got {lat0}"),
            );
        }
        if !lon0.is_finite() {
            return bad("lon0", format!("must be finite, got {lon0}"));
        }
        if !rotation.is_finite() {
            return bad("rotation", format!("must be finite, got {rotation}"));
        }
        if kind == ProjectionKind::Identity && (lat0, lon0, rotation) != (0.0, 0.0, 0.0) {
            return bad("lat0", "the identity (NONE) has no origin or rotation");
        }
        let ell = match (kind.uses_ellipsoid(), ellipsoid) {
            (true, Some(e)) => {
                e.validate()?;
                Some(e)
            }
            (true, None) => return bad("ellipsoid", format!("{} needs one", kind.name())),
            (false, Some(_)) => return bad("ellipsoid", format!("{} takes none", kind.name())),
            (false, None) => None,
        };
        let inner = match (kind, ell) {
            (ProjectionKind::Identity, _) => Inner::Identity,
            (ProjectionKind::Simple, _) => Inner::Simple,
            (ProjectionKind::Sdc, _) => {
                let (xltkm, xlnkm) = sdc_constants(lat0);
                Inner::Sdc { xltkm, xlnkm }
            }
            (ProjectionKind::AzimuthalEquidistantSphere, Some(e)) => {
                Inner::AzEqSphere { eq_radius: e.a }
            }
            (ProjectionKind::TransverseMercator, Some(e)) => {
                Inner::Tmerc(Box::new(Tmerc::new(e.f, e.a / 1000.0, lat0)))
            }
            (ProjectionKind::AzimuthalEquidistant, Some(e)) => {
                Inner::Aeqd(Box::new(Geodesic::new(e.a, e.f)))
            }
            (ProjectionKind::Mercator, Some(e)) => {
                let ecc = e.e();
                let s = lat0.to_radians().sin();
                Inner::Merc {
                    k: e.a / 1000.0 * lat0.to_radians().cos() / (1.0 - ecc * ecc * s * s).sqrt(),
                }
            }
            (ProjectionKind::LambertConformalConic { lat1, lat2 }, Some(el)) => {
                lcc_inner(el, lat0, lat1, lat2)?
            }
            (_, None) => unreachable!("checked above"),
        };
        Ok(Self {
            kind,
            ellipsoid: ell,
            lat0,
            lon0,
            rotation,
            k0: 1.0,
            false_easting: 0.0,
            inner,
        })
    }

    /// NonLinLoc's `TRANS NONE`: x is the longitude, y the latitude.
    pub fn identity() -> Self {
        Self::new(ProjectionKind::Identity, None, 0.0, 0.0, 0.0).expect("valid")
    }

    /// This transverse Mercator projection with scale factor `k0` on the
    /// central meridian (PROJ `+k_0`, NonLinLoc `ScaleFactor`, within
    /// [1e-3, 1e3]) and `false_easting` (km, PROJ `+x_0`, NonLinLoc
    /// `FalseEasting`, at most 1e4 km in magnitude) added to x before the
    /// rotation.
    pub fn with_scale_and_false_easting(mut self, k0: f64, false_easting: f64) -> Result<Self> {
        let Inner::Tmerc(t) = &mut self.inner else {
            return bad(
                "scale",
                "a scale factor and false easting need a transverse Mercator projection",
            );
        };
        if !(1e-3..=1e3).contains(&k0) {
            return bad("scale", format!("must be within [1e-3, 1e3], got {k0}"));
        }
        // km
        const MAX_FALSE_EASTING: f64 = 1e4;
        if !(-MAX_FALSE_EASTING..=MAX_FALSE_EASTING).contains(&false_easting) {
            return bad(
                "false_easting",
                format!(
                    "must be finite and at most {} m in magnitude, got {} m",
                    in_m(MAX_FALSE_EASTING),
                    in_m(false_easting)
                ),
            );
        }
        t.a1 *= k0;
        t.y0 *= k0;
        t.k0 = k0;
        self.k0 = k0;
        self.false_easting = false_easting;
        Ok(self)
    }

    /// The projection kind.
    pub fn kind(&self) -> ProjectionKind {
        self.kind
    }

    /// The ellipsoid (None for `NONE`, `SIMPLE` and `SDC`).
    pub fn ellipsoid(&self) -> Option<Ellipsoid> {
        self.ellipsoid
    }

    /// Origin latitude and longitude (degrees).
    pub fn origin(&self) -> (f64, f64) {
        (self.lat0, self.lon0)
    }

    /// Clockwise rotation of the axes (degrees).
    pub fn rotation(&self) -> f64 {
        self.rotation
    }

    /// Scale factor on the central meridian (1 except for a scaled
    /// transverse Mercator) and false easting (km).
    pub fn scale_and_false_easting(&self) -> (f64, f64) {
        (self.k0, self.false_easting)
    }

    /// Rotate east and north (km) in the projection's own frame to (x, y)
    /// (GrowClust's `rotate`: no arithmetic for a zero rotation).
    pub fn rotate(&self, east: f64, north: f64) -> (f64, f64) {
        if self.rotation == 0.0 {
            (east, north)
        } else {
            self.rotate_always(east, north)
        }
    }

    /// Undo [`Projection::rotate`].
    pub fn unrotate(&self, x: f64, y: f64) -> (f64, f64) {
        if self.rotation == 0.0 {
            (x, y)
        } else {
            self.unrotate_always(x, y)
        }
    }

    /// The rotation formula, also for a zero rotation (NonLinLoc's
    /// `rotate_fwd`, bit for bit; it differs from [`Projection::rotate`]
    /// for a zero rotation only in the sign of zeros and in non-finite
    /// inputs).
    fn rotate_always(&self, east: f64, north: f64) -> (f64, f64) {
        let (s, c) = self.rotation.to_radians().sin_cos();
        (east * c + north * s, -east * s + north * c)
    }

    fn unrotate_always(&self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = (-self.rotation).to_radians().sin_cos();
        (x * c + y * s, -x * s + y * c)
    }

    /// Project (lat, lon) in degrees to rotated (x, y) in km. Points the
    /// projection cannot represent (a pole in Mercator, the antipode in the
    /// geodesic azimuthal equidistant projection, points too far from the
    /// central meridian in transverse Mercator) give non-finite values.
    pub fn to_xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        match &self.inner {
            Inner::Identity => (lon, lat),
            Inner::Simple => {
                let x = wrap180(lon - self.lon0) * DEG2KM * (RPD * lat).cos();
                let y = (lat - self.lat0) * DEG2KM;
                self.rotate_always(x, y)
            }
            Inner::Sdc { xltkm, xlnkm } => {
                let x = wrap180(lon - self.lon0);
                let y = lat - self.lat0;
                let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                self.rotate_always(x * xlnkm * xlt1.cos(), y * xltkm)
            }
            Inner::AzEqSphere { eq_radius } => {
                let (x, y) = azeqdist(*eq_radius, self.lat0, self.lon0, lat, lon);
                self.rotate_always(x / 1000.0, y / 1000.0)
            }
            inner => {
                let lam = wrap_dlon(lon - self.lon0).to_radians();
                let phi = lat.to_radians();
                let e = self.ell().e();
                let (x, y) = match inner {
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
                    _ => unreachable!("NonLinLoc kinds handled above"),
                };
                self.rotate(x + self.false_easting, y)
            }
        }
    }

    /// Inverse of [`Projection::to_xy`]: (lat, lon) in degrees of rotated
    /// (x, y) in km.
    pub fn to_latlon(&self, x: f64, y: f64) -> (f64, f64) {
        let (lat, lon) = match &self.inner {
            Inner::Identity => return (y, x),
            Inner::Simple => {
                let (xt, yt) = self.unrotate_always(x, y);
                let lat = self.lat0 + yt / DEG2KM;
                (lat, self.lon0 + xt / (DEG2KM * (RPD * lat).cos()))
            }
            Inner::Sdc { xltkm, xlnkm } => {
                let (xt, yt) = self.unrotate_always(x, y);
                let lat = self.lat0 + yt / xltkm;
                let xlt1 = (SDC_DRLT * (RPD * (lat + self.lat0) / 2.0).tan()).atan();
                (lat, self.lon0 + xt / (xlnkm * xlt1.cos()))
            }
            Inner::AzEqSphere { eq_radius } => {
                let (xt, yt) = self.unrotate_always(x, y);
                iazeqdist(*eq_radius, self.lat0, self.lon0, xt * 1000.0, yt * 1000.0)
            }
            inner => return self.inverse_proj(inner, x, y),
        };
        // NonLinLoc's single-turn fold of the output longitude
        let lon = if lon < -180.0 {
            lon + 360.0
        } else if lon > 180.0 {
            lon - 360.0
        } else {
            lon
        };
        (lat, lon)
    }

    /// GrowClust's inverse of the PROJ kinds.
    fn inverse_proj(&self, inner: &Inner, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = self.unrotate(x, y);
        let x = x - self.false_easting;
        let e = self.ell().e();
        let (phi, lam) = match inner {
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
            _ => unreachable!("NonLinLoc kinds are handled by to_latlon"),
        };
        (phi.to_degrees(), wrap_dlon(lam.to_degrees() + self.lon0))
    }

    /// Rectangular azimuth (degrees) to geographic azimuth
    /// (`rect2latlonAngle`): the angle minus the rotation, moved by one
    /// turn into [0, 360) (the original keeps 360); unchanged for the
    /// identity.
    pub fn rect_to_geog_azimuth(&self, angle: f64) -> f64 {
        if self.kind == ProjectionKind::Identity {
            return angle;
        }
        let mut a = angle - self.rotation;
        if a < 0.0 {
            a += 360.0;
        }
        if a >= 360.0 {
            a -= 360.0;
        }
        a
    }

    fn ell(&self) -> Ellipsoid {
        self.ellipsoid.expect("the PROJ kinds have an ellipsoid")
    }
}

/// The constants of a Lambert conformal conic projection (GrowClust's
/// `Projection::new`), refusing a (nearly) degenerate cone.
fn lcc_inner(el: Ellipsoid, lat0: f64, lat1: f64, lat2: f64) -> Result<Inner> {
    let ok = |p: f64| p.is_finite() && p.abs() < 90.0;
    if !(ok(lat1) && ok(lat2)) || (lat1 + lat2).abs() < 1e-10 {
        return bad(
            "parallels",
            "standard parallels must be within (-90, 90) and not opposite",
        );
    }
    let e = el.e();
    let a_km = el.a / 1000.0;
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
    // Parallels (nearly) symmetric about the equator make the cone a
    // cylinder (n -> 0): use Mercator instead.
    if !(n.abs() >= MIN_CONE_CONSTANT && af.is_finite() && rho0.is_finite()) {
        return bad(
            "parallels",
            "standard parallels (nearly) symmetric about the equator make the cone \
             degenerate; use merc",
        );
    }
    Ok(Inner::Lcc { n, af, rho0 })
}

impl PartialEq for Projection {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.ellipsoid == other.ellipsoid
            && self.lat0 == other.lat0
            && self.lon0 == other.lon0
            && self.rotation == other.rotation
            && self.k0 == other.k0
            && self.false_easting == other.false_easting
    }
}

impl std::hash::Hash for Projection {
    /// Consistent with equality: zeros of either sign hash alike (every
    /// parameter is finite).
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut put = |v: f64| (v + 0.0).to_bits().hash(state);
        put(self.lat0);
        put(self.lon0);
        put(self.rotation);
        put(self.k0);
        put(self.false_easting);
        if let ProjectionKind::LambertConformalConic { lat1, lat2 } = self.kind {
            put(lat1);
            put(lat2);
        }
        self.kind.name().hash(state);
        if let Some(e) = self.ellipsoid {
            (e.a + 0.0).to_bits().hash(state);
            (e.f + 0.0).to_bits().hash(state);
            e.id.hash(state);
        }
    }
}
