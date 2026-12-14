//! Text forms of projections: NonLinLoc's `TRANS` statement and
//! `TRANSFORM` header line, PROJ names as GrowClust3D gives them, and the
//! lossless form of [`Projection`]'s `Display` and
//! [`Projection::from_string`].

use std::fmt;

use super::{Ellipsoid, EllipsoidId, ProjError, Projection, ProjectionKind, Result};

fn parse_err<T>(what: &'static str, text: &str) -> Result<T> {
    Err(ProjError::Parse {
        what,
        text: text.to_string(),
    })
}

/// NonLinLoc's ranges of a `TRANS` statement (`GridLib.c`, `checkRangeDouble`).
fn check_nll_origin(lat0: f64, lon0: f64, rot: f64) -> Result<()> {
    let check = |name: &'static str, v: f64, lim: f64| {
        if (-lim..=lim).contains(&v) {
            Ok(())
        } else {
            super::bad(name, format!("{v} not in [-{lim}, {lim}]"))
        }
    };
    check("LatOrig", lat0, 90.0)?;
    check("LongOrig", lon0, 180.0)?;
    check("RotCW", rot, 360.0)
}

fn nll_ellipsoid_name(e: Option<Ellipsoid>) -> Option<&'static str> {
    match e?.id {
        EllipsoidId::Nll(n) => Some(n),
        _ => None,
    }
}

impl Projection {
    /// A projection from the arguments of a NonLinLoc `TRANS` statement:
    /// `NONE`, `SIMPLE lat0 lon0 rot`, `SDC lat0 lon0 rot`,
    /// `AZIMUTHAL_EQUIDIST ellipsoid lat0 lon0 rot`,
    /// `LAMBERT ellipsoid lat0 lon0 parallel1 parallel2 rot` or
    /// `TRANS_MERC ellipsoid lat0 lon0 rot [UseFalseEasting [FalseEasting
    /// [ScaleFactor]]]` (FalseEasting in integer metres, 500000 by default,
    /// used when UseFalseEasting is not 0). Ellipsoid names are NonLinLoc's
    /// ([`super::NLL_ELLIPSOIDS`]). Ranges are NonLinLoc's: lat0 within
    /// [-90, 90], lon0 within [-180, 180], rot within [-360, 360], parallels
    /// within [-90, 90].
    pub fn from_nll_trans(args: &str) -> Result<Self> {
        let tok: Vec<&str> = args.split_whitespace().collect();
        let num = |i: usize| -> Result<f64> {
            tok.get(i)
                .and_then(|s| s.parse::<f64>().ok())
                .map_or_else(|| parse_err("TRANS", args), Ok)
        };
        let int = |i: usize, default: i64| -> Result<i64> {
            match tok.get(i) {
                None => Ok(default),
                Some(s) => s
                    .parse::<i64>()
                    .map_or_else(|_| parse_err("TRANS", args), Ok),
            }
        };
        let ell = || Ellipsoid::nonlinloc(tok.get(1).copied().unwrap_or(""));
        let nll = |kind, e, lat0, lon0, rot| {
            check_nll_origin(lat0, lon0, rot)?;
            Self::new(kind, e, lat0, lon0, rot)
        };
        match tok.first().copied() {
            Some("NONE") => Ok(Self::identity()),
            Some("SIMPLE") => nll(ProjectionKind::Simple, None, num(1)?, num(2)?, num(3)?),
            Some("SDC") => nll(ProjectionKind::Sdc, None, num(1)?, num(2)?, num(3)?),
            Some("AZIMUTHAL_EQUIDIST") => {
                let e = ell()?;
                let kind = ProjectionKind::AzimuthalEquidistantSphere;
                nll(kind, Some(e), num(2)?, num(3)?, num(4)?)
            }
            Some("LAMBERT") => {
                let e = ell()?;
                let (lat1, lat2) = (num(4)?, num(5)?);
                for (name, p) in [("FirstStdParal", lat1), ("SecondStdParal", lat2)] {
                    if !(-90.0..=90.0).contains(&p) {
                        return super::bad(name, format!("{p} not in [-90, 90]"));
                    }
                }
                let kind = ProjectionKind::LambertConformalConic { lat1, lat2 };
                nll(kind, Some(e), num(2)?, num(3)?, num(6)?)
            }
            Some("TRANS_MERC") => {
                let e = ell()?;
                let kind = ProjectionKind::TransverseMercator;
                let p = nll(kind, Some(e), num(2)?, num(3)?, num(4)?)?;
                let use_fe = int(5, 0)? != 0;
                let fe = int(6, 500_000)?;
                let k0 = if tok.len() > 7 { num(7)? } else { 1.0 };
                let fe_km = if use_fe { fe as f64 / 1000.0 } else { 0.0 };
                p.with_scale_and_false_easting(k0, fe_km)
            }
            Some(other) => Err(ProjError::Unsupported(other.to_string())),
            None => parse_err("TRANS", args),
        }
    }

    /// A projection from a NonLinLoc `TRANSFORM` line of a grid header or
    /// hyp file (the leading `TRANSFORM` may be omitted); None for
    /// `TRANSFORM NONE`. TRANS_MERC lines without `UseFalseEasting`,
    /// `FalseEasting` or `ScaleFactor` (older files) take NonLinLoc's
    /// defaults.
    pub fn from_nll_transform(line: &str) -> Result<Option<Self>> {
        let tok: Vec<&str> = line.split_whitespace().collect();
        let tok = match tok.first() {
            Some(&"TRANSFORM") => &tok[1..],
            _ => &tok[..],
        };
        let key = |k: &str| -> Result<&str> {
            tok.iter()
                .position(|t| *t == k)
                .and_then(|i| tok.get(i + 1).copied())
                .map_or_else(|| parse_err("TRANSFORM", line), Ok)
        };
        let opt = |k: &str, default: &'static str| -> &str {
            if tok.contains(&k) {
                key(k).unwrap_or(default)
            } else {
                default
            }
        };
        let base = || -> Result<String> {
            Ok(format!(
                "{} {} {}",
                key("LatOrig")?,
                key("LongOrig")?,
                key("RotCW")?
            ))
        };
        let args = match tok.first().copied() {
            Some("NONE") => return Ok(None),
            Some(t @ ("SIMPLE" | "SDC")) => format!("{t} {}", base()?),
            Some("AZIMUTHAL_EQUIDIST") => {
                format!("AZIMUTHAL_EQUIDIST {} {}", key("RefEllipsoid")?, base()?)
            }
            Some("LAMBERT") => format!(
                "LAMBERT {} {} {} {} {} {}",
                key("RefEllipsoid")?,
                key("LatOrig")?,
                key("LongOrig")?,
                key("FirstStdParal")?,
                key("SecondStdParal")?,
                key("RotCW")?
            ),
            Some("TRANS_MERC") => format!(
                "TRANS_MERC {} {} {} {} {}",
                key("RefEllipsoid")?,
                base()?,
                opt("UseFalseEasting", "0"),
                opt("FalseEasting", "500000"),
                opt("ScaleFactor", "1.0")
            ),
            Some(other) => return Err(ProjError::Unsupported(other.to_string())),
            None => return parse_err("TRANSFORM", line),
        };
        Self::from_nll_trans(&args).map(Some)
    }

    /// NonLinLoc's integer false easting (m) and UseFalseEasting flag, if
    /// the false easting is a whole number of metres.
    fn nll_false_easting(&self) -> Option<(bool, i64)> {
        let fe = self.false_easting;
        if fe == 0.0 {
            return Some((false, 500_000));
        }
        let m = (fe * 1000.0).round();
        (m / 1000.0 == fe).then_some((true, m as i64))
    }

    /// The form NonLinLoc can express, if any: the kind's TRANS keyword and
    /// NonLinLoc ellipsoid name (None for PROJ or custom ellipsoids,
    /// `aeqd`, `merc`, origins outside NonLinLoc's ranges, or a false
    /// easting that is not a whole number of metres).
    fn nll_form(&self) -> Option<(&'static str, Option<&'static str>)> {
        let in_range = (-90.0..=90.0).contains(&self.lat0)
            && (-180.0..=180.0).contains(&self.lon0)
            && (-360.0..=360.0).contains(&self.rotation);
        if !in_range {
            return None;
        }
        let e = nll_ellipsoid_name(self.ellipsoid);
        match self.kind {
            ProjectionKind::Identity => Some(("NONE", None)),
            ProjectionKind::Simple => Some(("SIMPLE", None)),
            ProjectionKind::Sdc => Some(("SDC", None)),
            ProjectionKind::AzimuthalEquidistantSphere => Some(("AZIMUTHAL_EQUIDIST", Some(e?))),
            ProjectionKind::LambertConformalConic { .. } => Some(("LAMBERT", Some(e?))),
            ProjectionKind::TransverseMercator => {
                self.nll_false_easting()?;
                Some(("TRANS_MERC", Some(e?)))
            }
            ProjectionKind::AzimuthalEquidistant | ProjectionKind::Mercator => None,
        }
    }

    /// The arguments of a NonLinLoc `TRANS` statement (the inverse of
    /// [`Projection::from_nll_trans`], exact), or None if NonLinLoc cannot
    /// express the projection.
    pub fn nll_trans_args(&self) -> Option<String> {
        let (name, ell) = self.nll_form()?;
        let (lat0, lon0, rot) = (self.lat0, self.lon0, self.rotation);
        Some(match (self.kind, ell) {
            (ProjectionKind::Identity, _) => "NONE".to_string(),
            (ProjectionKind::LambertConformalConic { lat1, lat2 }, Some(e)) => {
                format!("{name} {e} {lat0} {lon0} {lat1} {lat2} {rot}")
            }
            (ProjectionKind::TransverseMercator, Some(e)) => {
                let (u, fe) = self.nll_false_easting()?;
                let k0 = self.k0;
                format!("{name} {e} {lat0} {lon0} {rot} {} {fe} {k0}", u32::from(u))
            }
            (_, Some(e)) => format!("{name} {e} {lat0} {lon0} {rot}"),
            (_, None) => format!("{name} {lat0} {lon0} {rot}"),
        })
    }

    /// The `TRANSFORM` line NonLinLoc writes in grid headers and hyp files
    /// (`%lf` numbers), or None if NonLinLoc cannot express the projection.
    pub fn nll_transform_line(&self) -> Option<String> {
        let (name, ell) = self.nll_form()?;
        let (lat0, lon0, rot) = (self.lat0, self.lon0, self.rotation);
        Some(match (self.kind, ell) {
            (ProjectionKind::Identity, _) => "TRANSFORM  NONE".to_string(),
            (ProjectionKind::LambertConformalConic { lat1, lat2 }, Some(e)) => format!(
                "TRANSFORM  {name} RefEllipsoid {e}  LatOrig {lat0:.6}  LongOrig {lon0:.6}  \
                 FirstStdParal {lat1:.6}  SecondStdParal {lat2:.6}  RotCW {rot:.6}"
            ),
            (ProjectionKind::TransverseMercator, Some(e)) => {
                let (u, fe) = self.nll_false_easting()?;
                format!(
                    "TRANSFORM  {name} RefEllipsoid {e}  LatOrig {lat0:.6}  LongOrig {lon0:.6}  \
                     RotCW {rot:.6}  UseFalseEasting {}  FalseEasting {fe}  ScaleFactor {:.6}",
                    u32::from(u),
                    self.k0
                )
            }
            (_, Some(e)) => format!(
                "TRANSFORM  {name} RefEllipsoid {e}  LatOrig {lat0:.6}  LongOrig {lon0:.6}  \
                 RotCW {rot:.6}"
            ),
            (_, None) => {
                format!("TRANSFORM  {name} LatOrig {lat0:.6}  LongOrig {lon0:.6}  RotCW {rot:.6}")
            }
        })
    }

    /// A projection from GrowClust3D's PROJ names: `kind` is `tmerc`, `aeqd`,
    /// `merc` or `lcc` (with both standard `parallels`), `ellipsoid` a PROJ
    /// name ([`Ellipsoid::proj`]); |lon0| at most 360 (GrowClust3D's range).
    pub fn from_proj_names(
        kind: &str,
        ellipsoid: &str,
        lat0: f64,
        lon0: f64,
        rotation: f64,
        parallels: Option<(f64, f64)>,
    ) -> Result<Self> {
        let kind = match (kind, parallels) {
            ("tmerc", _) => ProjectionKind::TransverseMercator,
            ("aeqd", _) => ProjectionKind::AzimuthalEquidistant,
            ("merc", _) => ProjectionKind::Mercator,
            ("lcc", Some((lat1, lat2))) => ProjectionKind::LambertConformalConic { lat1, lat2 },
            ("lcc", None) => return super::bad("parallels", "lcc needs both standard parallels"),
            _ => {
                return Err(ProjError::Unsupported(format!(
                    "{kind} (tmerc, aeqd, merc or lcc)"
                )));
            }
        };
        if lon0.is_nan() || lon0.abs() > 360.0 {
            return super::bad("lon0", format!("must be within [-360, 360], got {lon0}"));
        }
        Self::new(
            kind,
            Some(Ellipsoid::proj(ellipsoid)?),
            lat0,
            lon0,
            rotation,
        )
    }

    /// GrowClust3D's reading of a NonLinLoc projection (`nllgrid.jl`,
    /// `check_proj`): NonLinLoc ellipsoids become PROJ ones by
    /// [`Ellipsoid::growclust3d_proj_name`] and the spherical
    /// `AZIMUTHAL_EQUIDIST` becomes PROJ's geodesic `aeqd`. Projections on
    /// PROJ or custom ellipsoids are returned as they are; `NONE`, `SIMPLE`
    /// and `SDC` have no GrowClust3D equivalent.
    pub fn growclust3d(&self) -> Result<Self> {
        let kind = match self.kind {
            ProjectionKind::Identity | ProjectionKind::Simple | ProjectionKind::Sdc => {
                return Err(ProjError::Unsupported(format!(
                    "{} has no GrowClust3D equivalent",
                    self.kind.name()
                )));
            }
            ProjectionKind::AzimuthalEquidistantSphere => ProjectionKind::AzimuthalEquidistant,
            k => k,
        };
        let ell = self.ellipsoid.expect("these kinds have an ellipsoid");
        let ell = match ell.id {
            EllipsoidId::Nll(name) => {
                let proj = Ellipsoid::growclust3d_proj_name(name)
                    .ok_or_else(|| ProjError::UnknownEllipsoid(name.to_string()))?;
                Ellipsoid::proj(proj).expect("GrowClust3D's names are PROJ ellipsoids")
            }
            _ => ell,
        };
        let p = Self::new(kind, Some(ell), self.lat0, self.lon0, self.rotation)?;
        if kind == ProjectionKind::TransverseMercator {
            p.with_scale_and_false_easting(self.k0, self.false_easting)
        } else {
            Ok(p)
        }
    }

    /// The projection of its lossless text form (the inverse of
    /// `to_string()`, exact).
    pub fn from_string(text: &str) -> Result<Self> {
        let mut tok = text.split_whitespace();
        let kind = tok.next().unwrap_or("");
        let mut ell = None;
        let mut vals: Vec<(&str, f64)> = Vec::new();
        for t in tok {
            if let Some(name) = t.strip_prefix("nonlinloc:") {
                ell = Some(Ellipsoid::nonlinloc(name)?);
            } else if let Some(name) = t.strip_prefix("proj:") {
                ell = Some(Ellipsoid::proj(name)?);
            } else if let Some((k, v)) = t.split_once('=')
                && let Ok(v) = v.parse::<f64>()
                && !vals.iter().any(|(seen, _)| *seen == k)
            {
                vals.push((k, v));
            } else {
                return parse_err("projection", text);
            }
        }
        let take = |vals: &mut Vec<(&str, f64)>, k: &str| -> Result<f64> {
            let i = vals.iter().position(|(seen, _)| *seen == k);
            i.map(|i| vals.swap_remove(i).1)
                .map_or_else(|| parse_err("projection", text), Ok)
        };
        let kind = match kind {
            "identity" => ProjectionKind::Identity,
            "simple" => ProjectionKind::Simple,
            "sdc" => ProjectionKind::Sdc,
            "aeqd_sphere" => ProjectionKind::AzimuthalEquidistantSphere,
            "aeqd" => ProjectionKind::AzimuthalEquidistant,
            "tmerc" => ProjectionKind::TransverseMercator,
            "merc" => ProjectionKind::Mercator,
            "lcc" => ProjectionKind::LambertConformalConic {
                lat1: take(&mut vals, "lat1")?,
                lat2: take(&mut vals, "lat2")?,
            },
            _ => return parse_err("projection", text),
        };
        if kind == ProjectionKind::Identity {
            return if vals.is_empty() && ell.is_none() {
                Ok(Self::identity())
            } else {
                parse_err("projection", text)
            };
        }
        if ell.is_none() && kind.uses_ellipsoid() {
            ell = Some(Ellipsoid::custom(
                take(&mut vals, "a")?,
                take(&mut vals, "f")?,
            )?);
        }
        let (lat0, lon0, rot) = (
            take(&mut vals, "lat0")?,
            take(&mut vals, "lon0")?,
            take(&mut vals, "rotation")?,
        );
        let p = Self::new(kind, ell, lat0, lon0, rot)?;
        let p = if kind == ProjectionKind::TransverseMercator {
            p.with_scale_and_false_easting(
                take(&mut vals, "scale")?,
                take(&mut vals, "false_easting")?,
            )?
        } else {
            p
        };
        if vals.is_empty() {
            Ok(p)
        } else {
            parse_err("projection", text)
        }
    }
}

impl fmt::Display for Projection {
    /// The lossless text form: the kind name ([`ProjectionKind::name`]),
    /// the ellipsoid (`nonlinloc:<name>`, `proj:<name>` or `a=<m> f=<f>`),
    /// `lat0=`, `lon0=`, `rotation=`, and `lat1=`, `lat2=` for `lcc` and
    /// `scale=`, `false_easting=` (km) for `tmerc`, with every number in
    /// Rust's shortest form that reads back exactly. `NONE` is `identity`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind.name())?;
        if self.kind == ProjectionKind::Identity {
            return Ok(());
        }
        if let ProjectionKind::LambertConformalConic { lat1, lat2 } = self.kind {
            write!(f, " lat1={lat1} lat2={lat2}")?;
        }
        match self.ellipsoid.map(|e| (e, e.id)) {
            Some((_, EllipsoidId::Nll(n))) => write!(f, " nonlinloc:{n}")?,
            Some((_, EllipsoidId::Proj(n))) => write!(f, " proj:{n}")?,
            Some((e, EllipsoidId::Custom)) => write!(f, " a={} f={}", e.a, e.f)?,
            None => {}
        }
        let (lat0, lon0, rotation) = (self.lat0, self.lon0, self.rotation);
        write!(f, " lat0={lat0} lon0={lon0} rotation={rotation}")?;
        if self.kind == ProjectionKind::TransverseMercator {
            write!(f, " scale={} false_easting={}", self.k0, self.false_easting)?;
        }
        Ok(())
    }
}
