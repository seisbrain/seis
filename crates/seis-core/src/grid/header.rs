//! NonLinLoc grid headers (`<root>.hdr`; `WriteGrid3dHdr`,
//! `ReadGrid3dHdr`) and the source (station) of time and angle grids.

use super::{GridError, GridGeometry, Result};
use crate::geo::wrap360;
use crate::proj::Projection;
use crate::text::lines;

/// Grid types of NonLinLoc (`convert_grid_type`).
pub const GRID_TYPES: [&str; 20] = [
    "VELOCITY",
    "VELOCITY_METERS",
    "SLOWNESS",
    "SLOW_LEN",
    "VEL2",
    "SLOW2",
    "SLOW2_METERS",
    "TIME",
    "TIME2D",
    "ANGLE",
    "ANGLE2D",
    "INCLINATION",
    "INCLINATION2D",
    "PROB_DENSITY",
    "MISFIT",
    "LIKELIHOOD",
    "DEPTH",
    "LENGTH",
    "COULOMB",
    "SSST_TIMECORR",
];

/// The source of a time, angle or inclination grid: a station label and
/// its rectangular coordinates (km).
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// Station label (time grid file label).
    pub label: String,
    /// East (km).
    pub x: f64,
    /// North (km).
    pub y: f64,
    /// Depth (km, positive down; negative above sea level).
    pub z: f64,
}

impl Source {
    /// Coordinates `[x, y, z]` (km).
    pub fn position(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// Epicentral distance (km) from the source to `(x, y)` (`GetEpiDist`).
    pub fn distance(&self, x: f64, y: f64) -> f64 {
        ((x - self.x).powi(2) + (y - self.y).powi(2)).sqrt()
    }

    /// Azimuth (deg, rectangular frame) from `(x, y)` to the source
    /// (`GetEpiAzim`).
    pub fn azimuth_from(&self, x: f64, y: f64) -> f64 {
        wrap360((self.x - x).atan2(self.y - y).to_degrees())
    }
}

/// Element type of a `.buf` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatType {
    /// `FLOAT`: 4-byte floats.
    Float,
    /// `DOUBLE`: 8-byte floats.
    Double,
}

impl FloatType {
    /// Header keyword.
    pub fn as_str(self) -> &'static str {
        match self {
            FloatType::Float => "FLOAT",
            FloatType::Double => "DOUBLE",
        }
    }

    /// The type of a header keyword.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "FLOAT" => Some(FloatType::Float),
            "DOUBLE" => Some(FloatType::Double),
            _ => None,
        }
    }

    /// Bytes per value.
    pub fn size(self) -> usize {
        match self {
            FloatType::Float => 4,
            FloatType::Double => 8,
        }
    }
}

fn parse_err<T>(line: usize, message: impl Into<String>) -> Result<T> {
    Err(GridError::Parse {
        line,
        message: message.into(),
    })
}

/// Contents of a grid header file.
#[derive(Clone, Debug, PartialEq)]
pub struct GridHeader {
    /// Grid geometry.
    pub geometry: GridGeometry,
    /// Grid type (one of [`GRID_TYPES`]).
    pub grid_type: String,
    /// Element type of the `.buf` file.
    pub float_type: FloatType,
    /// Source (station) of time, angle and inclination grids.
    pub source: Option<Source>,
    /// `TRANSFORM ...` (or `TRANS ...`) line, if present, as written.
    pub transform: Option<String>,
}

impl GridHeader {
    /// True for grid types whose header has a source line.
    pub fn needs_source(grid_type: &str) -> bool {
        matches!(
            grid_type,
            "TIME" | "TIME2D" | "ANGLE" | "ANGLE2D" | "INCLINATION" | "INCLINATION2D"
        )
    }

    /// Header text as written by `WriteGrid3dHdr` (without a transform
    /// line, `TRANSFORM  NONE`). A spacing below 5e-7, which `%lf` would
    /// write as 0, is written in exponent form so the header reads back.
    pub fn format(&self) -> String {
        let g = &self.geometry;
        let d = g.spacing.map(|v| {
            let f = format!("{v:.6}");
            if f.parse::<f64>().is_ok_and(|x| x > 0.0) {
                f
            } else {
                format!("{v:e}")
            }
        });
        let mut s = format!(
            "{} {} {}  {:.6} {:.6} {:.6}  {} {} {} {} {}\n",
            g.shape[0],
            g.shape[1],
            g.shape[2],
            g.origin[0],
            g.origin[1],
            g.origin[2],
            d[0],
            d[1],
            d[2],
            self.grid_type,
            self.float_type.as_str()
        );
        if let Some(src) = &self.source {
            s += &format!("{} {:.6} {:.6} {:.6}\n", src.label, src.x, src.y, src.z);
        }
        s += self.transform.as_deref().unwrap_or("TRANSFORM  NONE");
        s += "\n\n";
        s
    }

    /// Parse header text (`ReadGrid3dHdr`): the first line holds the shape,
    /// origin, spacing, grid type and optional float type (`FLOAT` by
    /// default); time, angle and inclination grids have their source on
    /// line 2; a `TRANSFORM` (or GrowClust3D's `TRANS`) line holds the
    /// projection. Headers of cascading grids (`CASCADING_GRID`), whose
    /// buffer layout differs, are refused.
    pub fn parse(text: &str) -> Result<Self> {
        let first = lines(text).next().unwrap_or("");
        let tok: Vec<&str> = first.split_whitespace().collect();
        if tok.len() < 10 {
            return parse_err(1, format!("grid header needs 10 fields: {first:?}"));
        }
        let int = |i: usize| -> Result<usize> {
            tok[i]
                .parse::<usize>()
                .or_else(|_| parse_err(1, format!("bad grid size {:?}", tok[i])))
        };
        let num = |i: usize| -> Result<f64> {
            tok[i]
                .parse::<f64>()
                .or_else(|_| parse_err(1, format!("bad number {:?}", tok[i])))
        };
        let float_type = match tok.get(10) {
            None => FloatType::Float,
            Some(t) => match FloatType::parse(t) {
                Some(ft) => ft,
                None => return parse_err(1, format!("unsupported grid float type {t}")),
            },
        };
        let geometry = GridGeometry::new(
            [int(0)?, int(1)?, int(2)?],
            [num(3)?, num(4)?, num(5)?],
            [num(6)?, num(7)?, num(8)?],
        )
        .or_else(|e| parse_err(1, e.to_string()))?;
        let grid_type = tok[9].to_string();
        if !GRID_TYPES.contains(&grid_type.as_str()) {
            return parse_err(1, format!("unknown grid type {grid_type:?}"));
        }
        let mut source = None;
        let mut transform = None;
        for (i, line) in lines(text).enumerate().skip(1) {
            let t: Vec<&str> = line.split_whitespace().collect();
            match t.first() {
                Some(&("TRANSFORM" | "TRANS")) => transform = Some(line.trim().to_string()),
                Some(&"CASCADING_GRID") => {
                    return parse_err(i + 1, "cascading grids (CASCADING_GRID) are not supported");
                }
                _ if i == 1 && Self::needs_source(&grid_type) => {
                    let bad = || parse_err(2, format!("bad source line {line:?}"));
                    if t.len() < 4 {
                        return bad();
                    }
                    let Some(v) = t[1..4]
                        .iter()
                        .map(|s| s.parse::<f64>().ok().filter(|v| v.is_finite()))
                        .collect::<Option<Vec<f64>>>()
                    else {
                        return bad();
                    };
                    source = Some(Source {
                        label: t[0].to_string(),
                        x: v[0],
                        y: v[1],
                        z: v[2],
                    });
                }
                _ => {}
            }
        }
        if Self::needs_source(&grid_type) && source.is_none() {
            return parse_err(2, format!("{grid_type} grid header has no source line"));
        }
        Ok(Self {
            geometry,
            grid_type,
            float_type,
            source,
            transform,
        })
    }

    /// The projection of the transform line: None without one or for
    /// `NONE`.
    pub fn projection(&self) -> Result<Option<Projection>> {
        let Some(t) = self.transform.as_deref() else {
            return Ok(None);
        };
        Ok(
            match t
                .strip_prefix("TRANS")
                .filter(|r| r.starts_with([' ', '\t']))
            {
                // GrowClust3D's `read_nll_head` reads `TRANS` as `TRANSFORM`
                // (labelled fields); without labels, the arguments of a
                // TRANS statement
                Some(args)
                    if matches!(
                        args.split_whitespace().nth(1),
                        Some("RefEllipsoid" | "LatOrig")
                    ) =>
                {
                    Projection::from_nll_transform(&format!("TRANSFORM{args}"))?
                }
                Some(args) => Some(Projection::from_nll_trans(args)?)
                    .filter(|p| p.kind() != crate::proj::ProjectionKind::Identity),
                None => Projection::from_nll_transform(t)?,
            },
        )
    }

    /// Expected size of the `.buf` file in bytes.
    pub fn buffer_bytes(&self) -> Result<usize> {
        self.geometry
            .shape
            .iter()
            .try_fold(self.float_type.size(), |a, &n| a.checked_mul(n))
            .ok_or_else(|| GridError::InvalidGrid("grid too large".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_spacing_round_trips() {
        let text = "1 27 83  0.0 0.0 -10.0  5e-89 0.5 82.0 VELOCITY FLOAT\nTRANSFORM  NONE\n\n";
        let h = GridHeader::parse(text).unwrap();
        let back = GridHeader::parse(&h.format()).unwrap();
        assert_eq!(back.geometry.spacing, [5e-89, 0.5, 82.0]);
        assert!(
            h.format()
                .starts_with("1 27 83  0.000000 0.000000 -10.000000  5e-89 0.500000 82.000000 ")
        );
    }

    #[test]
    fn header_round_trip() {
        let text = "1 101 61  0.000000 0.000000 -2.000000  0.500000 0.500000 0.500000 TIME2D FLOAT\nSTA1 -9.107604 11.136512 -0.500000\nTRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000\n\n";
        let h = GridHeader::parse(text).unwrap();
        assert_eq!(h.geometry.shape, [1, 101, 61]);
        assert_eq!(h.source.as_ref().unwrap().label, "STA1");
        assert_eq!(h.format(), text);
        // a lone CR ends a line too
        assert_eq!(GridHeader::parse(&text.replace('\n', "\r")).unwrap(), h);
        let p = h.projection().unwrap().unwrap();
        assert_eq!(p.nll_transform_line().as_deref(), h.transform.as_deref());
        let m = "2 3 4  0.0 0.0 0.0  1.0 1.0 1.0 SLOW_LEN DOUBLE\nTRANSFORM  NONE\n\n";
        let hm = GridHeader::parse(m).unwrap();
        assert!(hm.source.is_none());
        assert_eq!(hm.float_type, FloatType::Double);
        assert_eq!(hm.buffer_bytes().unwrap(), 192);
        assert_eq!(hm.transform.as_deref(), Some("TRANSFORM  NONE"));
        assert!(hm.projection().unwrap().is_none());
        let mut no_tr = hm.clone();
        no_tr.transform = None;
        assert!(no_tr.format().contains("TRANSFORM  NONE"));
        assert!(no_tr.projection().unwrap().is_none());
        // the float type is optional (FLOAT)
        let h = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT").unwrap();
        assert_eq!(h.float_type, FloatType::Float);
        assert_eq!(GRID_TYPES.len(), 20);
        // GrowClust3D's TRANS lines
        let t = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT\nTRANS  SIMPLE 35 -118 10\n").unwrap();
        let p = t.projection().unwrap().unwrap();
        assert_eq!(p.nll_trans_args().unwrap(), "SIMPLE 35 -118 10");
        let n = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT\nTRANS NONE\n").unwrap();
        assert!(n.projection().unwrap().is_none());
        let bad = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT\nTRANS BANANA\n").unwrap();
        assert!(matches!(bad.projection(), Err(GridError::Proj(_))));
        let bad = GridHeader::parse("2 3 4 0 0 0 1 1 1 MISFIT\nTRANSFORM BANANA\n").unwrap();
        assert!(bad.projection().is_err());
        assert_eq!(FloatType::parse("INT"), None);
    }

    #[test]
    fn header_errors() {
        for bad in [
            "",
            "1 2 3 0 0 0 1 1 1",
            "x 2 3 0 0 0 1 1 1 TIME FLOAT",
            "1 2 3 0 0 y 1 1 1 TIME FLOAT",
            "1 2 3 0 0 0 1 1 1 TIME INT",
            "1 2 3 0 0 0 1 1 1 TIME FLOAT\n",
            "1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 2\n",
            "1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 2 z\n",
            "1 2 3 0 0 0 1 1 1 TIME FLOAT\nA 1 nan 2\n",
            "1 2 3 0 0 0 1 1 1 BANANA FLOAT",
            "0 2 3 0 0 0 1 1 1 SLOW_LEN FLOAT",
            "2 3 4 0 0 0 1 1 1 SLOW_LEN FLOAT\nCASCADING_GRID 2 3,5\nTRANSFORM  NONE\n",
        ] {
            assert!(GridHeader::parse(bad).is_err(), "{bad:?}");
        }
        let cascading = GridHeader::parse("2 3 4 0 0 0 1 1 1 SLOW_LEN\nCASCADING_GRID 2 3,5\n");
        assert!(
            cascading
                .unwrap_err()
                .to_string()
                .contains("CASCADING_GRID")
        );
        let huge = format!("{} {} 2 0 0 0 1 1 1 SLOW_LEN DOUBLE", usize::MAX / 2, 4);
        assert!(GridHeader::parse(&huge).is_err());
        let big = GridHeader::parse("100000 100000 100000 0 0 0 1 1 1 SLOW_LEN DOUBLE").unwrap();
        assert!(big.buffer_bytes().is_ok());
        let mut over = big.clone();
        over.geometry.shape = [usize::MAX, 1, 1];
        assert!(over.buffer_bytes().is_err());
    }

    #[test]
    fn source_geometry() {
        let s = Source {
            label: "S".into(),
            x: 1.0,
            y: 2.0,
            z: 0.5,
        };
        assert_eq!(s.position(), [1.0, 2.0, 0.5]);
        assert_eq!(s.distance(4.0, 6.0), 5.0);
        assert_eq!(s.azimuth_from(1.0, 1.0), 0.0);
        assert_eq!(s.azimuth_from(2.0, 2.0), 270.0);
    }
}
