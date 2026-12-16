//! Reference ellipsoids: NonLinLoc's `map_project.c` table and PROJ's
//! `ellps.cpp` values, kept apart (their values differ; see the module
//! documentation of [`crate::proj`]).

use super::{ProjError, Result};

/// Largest ellipsoid radius accepted (m): ten times Jupiter's, far above
/// any body a local frame is used on, and small enough that every
/// projection constant stays finite.
const MAX_RADIUS_M: f64 = 1e9;

/// Reference ellipsoids of NonLinLoc's `map_project.c` (name, equatorial
/// radius in m, flattening): Snyder's rounded values.
pub const NLL_ELLIPSOIDS: [(&str, f64, f64); 15] = [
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

/// The PROJ ellipsoid names [`Ellipsoid::proj`] knows (GrowClust3D's
/// `rellipse` names).
pub const PROJ_ELLIPSOIDS: [&str; 12] = [
    "WGS84", "GRS80", "WGS72", "clrk80", "clrk66", "intl", "new_intl", "krass", "aust_SA", "airy",
    "bessel", "sphere",
];

/// Where an ellipsoid's values came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EllipsoidId {
    /// A name of NonLinLoc's table ([`NLL_ELLIPSOIDS`]).
    Nll(&'static str),
    /// A PROJ name ([`PROJ_ELLIPSOIDS`]).
    Proj(&'static str),
    /// Given by radius and flattening.
    Custom,
}

/// A reference ellipsoid: equatorial radius (m) and flattening, with where
/// the values came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// Equatorial radius (m).
    pub a: f64,
    /// Flattening (0 for a sphere).
    pub f: f64,
    /// The table and name the values came from.
    pub id: EllipsoidId,
}

impl Ellipsoid {
    /// An ellipsoid of NonLinLoc's table by its name there (`WGS-84`,
    /// `Clarke-1880`, `Sphere`, ...).
    pub fn nonlinloc(name: &str) -> Result<Self> {
        NLL_ELLIPSOIDS
            .iter()
            .find(|e| e.0 == name)
            .map(|&(name, a, f)| Ellipsoid {
                a,
                f,
                id: EllipsoidId::Nll(name),
            })
            .ok_or_else(|| ProjError::UnknownEllipsoid(name.to_string()))
    }

    /// PROJ's ellipsoid of a name (`WGS84`, `GRS80`, `WGS72`, `clrk80`,
    /// `clrk66`, `intl`, `new_intl`, `krass`, `aust_SA`, `airy`, `bessel`,
    /// `sphere`).
    pub fn proj(name: &str) -> Result<Self> {
        let rf = |id: &'static str, a: f64, rf: f64| (id, a, 1.0 / rf);
        let ab = |id: &'static str, a: f64, b: f64| (id, a, (a - b) / a);
        let (id, a, f) = match name {
            "WGS84" => rf("WGS84", 6_378_137.0, 298.257_223_563),
            "GRS80" => rf("GRS80", 6_378_137.0, 298.257_222_101),
            "WGS72" => rf("WGS72", 6_378_135.0, 298.26),
            "clrk80" => rf("clrk80", 6_378_249.145, 293.4663),
            "clrk66" => ab("clrk66", 6_378_206.4, 6_356_583.8),
            "intl" => rf("intl", 6_378_388.0, 297.0),
            "new_intl" => ab("new_intl", 6_378_157.5, 6_356_772.2),
            "krass" => rf("krass", 6_378_245.0, 298.3),
            "aust_SA" => rf("aust_SA", 6_378_160.0, 298.25),
            "airy" => rf("airy", 6_377_563.396, 299.324_964_6),
            "bessel" => rf("bessel", 6_377_397.155, 299.152_812_8),
            "sphere" => ("sphere", 6_370_997.0, 0.0),
            _ => return Err(ProjError::UnknownEllipsoid(name.to_string())),
        };
        Ok(Ellipsoid {
            a,
            f,
            id: EllipsoidId::Proj(id),
        })
    }

    /// An ellipsoid of radius `a` (m, within [1, 1e9]) and flattening `f`
    /// (within [0, 0.5)).
    pub fn custom(a: f64, f: f64) -> Result<Self> {
        let e = Ellipsoid {
            a,
            f,
            id: EllipsoidId::Custom,
        };
        e.validate()?;
        Ok(e)
    }

    /// GrowClust3D's PROJ name for a NonLinLoc ellipsoid name in a grid
    /// header (`nllgrid.jl`, `check_proj`). It maps `International` to
    /// `new_intl`, although NonLinLoc's `International` is PROJ's `intl`,
    /// and keeps the names of ellipsoids whose NonLinLoc values are
    /// Snyder's rounded ones.
    pub fn growclust3d_proj_name(nll_name: &str) -> Option<&'static str> {
        Some(match nll_name {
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

    /// The name in its table, if any.
    pub fn name(&self) -> Option<&'static str> {
        match self.id {
            EllipsoidId::Nll(n) | EllipsoidId::Proj(n) => Some(n),
            EllipsoidId::Custom => None,
        }
    }

    /// The table of the name: `"nonlinloc"`, `"proj"` or None for a custom
    /// ellipsoid.
    pub fn table(&self) -> Option<&'static str> {
        match self.id {
            EllipsoidId::Nll(_) => Some("nonlinloc"),
            EllipsoidId::Proj(_) => Some("proj"),
            EllipsoidId::Custom => None,
        }
    }

    /// Check the radius and flattening: radius within [1 m, 1e9 m],
    /// flattening within [0, 0.5).
    pub fn validate(&self) -> Result<()> {
        if (1.0..=MAX_RADIUS_M).contains(&self.a) && (0.0..0.5).contains(&self.f) {
            Ok(())
        } else {
            Err(ProjError::InvalidParameter {
                name: "ellipsoid",
                message: format!(
                    "radius must be within [1 m, 1e9 m] and flattening in [0, 0.5), \
                     got a = {}, f = {}",
                    self.a, self.f
                ),
            })
        }
    }

    /// First eccentricity.
    pub(super) fn e(&self) -> f64 {
        (self.f * (2.0 - self.f)).sqrt()
    }
}
