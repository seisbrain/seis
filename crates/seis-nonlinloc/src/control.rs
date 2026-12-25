//! NonLinLoc control files: statements parsed into named fields and
//! formatted back to text, and the configuration objects of this crate
//! built from them.
//!
//! Every non-comment line is kept, in order. Statements in
//! [`SCHEMAS`] are parsed into typed fields; other statements keep their
//! text as a single `text` field and are written back unchanged.
//!
//! Comments: a line whose first word starts with `#` is a comment, as in
//! NLLoc, and so is the rest of a statement line from a word starting with
//! `#` (NLLoc reads a statement's values with `sscanf` and never looks at
//! the text after them). Free text (`LOCSIG`, `LOCCOM` and statements
//! without a schema) is kept whole, as NLLoc keeps it. Other text after a
//! statement's values is refused (NLLoc ignores it), as it usually means a
//! misplaced value.
//!
//! `INCLUDE <file>` reads the statements of another file in its place
//! ([`Control::parse_with_includes`], [`Control::parse_including`]); NLLoc
//! opens the file relative to its working directory.

use std::path::Path;

use crate::GridGeometry;
use crate::Projection;
use crate::error::{NllError, Result, parse_err};
use crate::grid2time::{Station, TimeGridMode};
use crate::locate::{
    Gaussian, Gaussian2, LocateConfig, MAX_ARRIVALS, Method, OctTreeParams, Search, StationDelay,
};
use crate::obs::PhaseIds;
use crate::velocity::Layer;

/// Field type of a statement schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Integer.
    Int,
    /// Number.
    Float,
    /// Word.
    Str,
    /// All remaining words.
    Words,
    /// All remaining numbers.
    Floats,
    /// The rest of the line as text.
    Text,
}

/// A field value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Integer.
    Int(i64),
    /// Number.
    Float(f64),
    /// Word or text.
    Str(String),
    /// Words.
    Words(Vec<String>),
    /// Numbers.
    Floats(Vec<f64>),
}

impl Value {
    fn text(&self) -> String {
        match self {
            Value::Int(v) => v.to_string(),
            Value::Float(v) => fmt_f(*v),
            Value::Str(s) => s.clone(),
            Value::Words(w) => w.join(" "),
            Value::Floats(v) => v.iter().map(|x| fmt_f(*x)).collect::<Vec<_>>().join(" "),
        }
    }
}

fn fmt_f(v: f64) -> String {
    let a = v.abs();
    let s = if a != 0.0 && !(1e-5..1e15).contains(&a) {
        format!("{v:e}")
    } else {
        format!("{v}")
    };
    if s.contains(['.', 'e', 'i', 'N']) {
        s
    } else {
        format!("{s}.0")
    }
}

/// Field names and types of the parsed statements. Trailing fields may be
/// missing (the original's defaults apply).
pub const SCHEMAS: &[(&str, &[(&str, Kind)])] = &[
    (
        "CONTROL",
        &[("message_flag", Kind::Int), ("random_seed", Kind::Int)],
    ),
    ("INCLUDE", &[("file", Kind::Str)]),
    ("TRANS", &[("type", Kind::Str), ("params", Kind::Words)]),
    ("VGOUT", &[("root", Kind::Str)]),
    ("VGTYPE", &[("wave", Kind::Str)]),
    ("VGGRID", GRID_FIELDS),
    (
        "LAYER",
        &[
            ("depth", Kind::Float),
            ("vp", Kind::Float),
            ("vp_grad", Kind::Float),
            ("vs", Kind::Float),
            ("vs_grad", Kind::Float),
            ("density", Kind::Float),
            ("density_grad", Kind::Float),
        ],
    ),
    (
        "GTFILES",
        &[
            ("model_root", Kind::Str),
            ("time_root", Kind::Str),
            ("wave", Kind::Str),
            ("swap_bytes", Kind::Int),
        ],
    ),
    (
        "GTMODE",
        &[("grid_mode", Kind::Str), ("angle_mode", Kind::Str)],
    ),
    (
        "GTSRCE",
        &[
            ("label", Kind::Str),
            ("type", Kind::Str),
            ("coordinates", Kind::Floats),
        ],
    ),
    (
        "GT_PLFD",
        &[("hs_eps_init", Kind::Float), ("message_flag", Kind::Int)],
    ),
    ("LOCSIG", &[("text", Kind::Text)]),
    ("LOCCOM", &[("text", Kind::Text)]),
    (
        "LOCFILES",
        &[
            ("obs_files", Kind::Str),
            ("obs_type", Kind::Str),
            ("time_root", Kind::Str),
            ("output_root", Kind::Str),
            ("swap_bytes", Kind::Int),
        ],
    ),
    ("LOCHYPOUT", &[("types", Kind::Words)]),
    (
        "LOCSEARCH",
        &[("type", Kind::Str), ("params", Kind::Floats)],
    ),
    ("LOCGRID", LOCGRID_FIELDS),
    (
        "LOCMETH",
        &[
            ("method", Kind::Str),
            ("max_dist_sta_grid", Kind::Float),
            ("min_num_phases", Kind::Int),
            ("max_num_phases", Kind::Int),
            ("min_num_s_phases", Kind::Int),
            ("vp_vs_ratio", Kind::Float),
            ("max_num_3d_grid_memory", Kind::Int),
            ("min_dist_sta_grid", Kind::Float),
            ("reject_duplicate_arrivals", Kind::Int),
        ],
    ),
    (
        "LOCGAU",
        &[("sigma_time", Kind::Float), ("corr_len", Kind::Float)],
    ),
    (
        "LOCGAU2",
        &[
            ("sigma_t_fraction", Kind::Float),
            ("sigma_t_min", Kind::Float),
            ("sigma_t_max", Kind::Float),
        ],
    ),
    (
        "LOCPHASEID",
        &[("phase", Kind::Str), ("codes", Kind::Words)],
    ),
    ("LOCQUAL2ERR", &[("errors", Kind::Floats)]),
    (
        "LOCANGLES",
        &[("angle_mode", Kind::Str), ("quality_min", Kind::Int)],
    ),
    (
        "LOCDELAY",
        &[
            ("label", Kind::Str),
            ("phase", Kind::Str),
            ("num_readings", Kind::Int),
            ("delay", Kind::Float),
            ("std_dev", Kind::Float),
        ],
    ),
    ("LOCEXCLUDE", &[("label", Kind::Str), ("phase", Kind::Str)]),
];

/// The statements of NLLoc that choose or change its observations, stations or
/// locations and that [`Control::locate_config`] has no counterpart of.
const NOT_LOCATED_WITH: &[&str] = &[
    "LOCINCLUDE",
    "LOCALIAS",
    "LOCSTAWT",
    "LOCSRCE",
    "LOCELEVCORR",
    "LOCDELAY_SURFACE",
    "LOCTOPO_SURFACE",
    "LOCFIXOTIME",
    "LOCPRIOR",
    "LOCPOSTERIOR",
];

const GRID_FIELDS: &[(&str, Kind)] = &[
    ("x_num", Kind::Int),
    ("y_num", Kind::Int),
    ("z_num", Kind::Int),
    ("x_orig", Kind::Float),
    ("y_orig", Kind::Float),
    ("z_orig", Kind::Float),
    ("dx", Kind::Float),
    ("dy", Kind::Float),
    ("dz", Kind::Float),
    ("grid_type", Kind::Str),
];

const LOCGRID_FIELDS: &[(&str, Kind)] = &[
    ("x_num", Kind::Int),
    ("y_num", Kind::Int),
    ("z_num", Kind::Int),
    ("x_orig", Kind::Float),
    ("y_orig", Kind::Float),
    ("z_orig", Kind::Float),
    ("dx", Kind::Float),
    ("dy", Kind::Float),
    ("dz", Kind::Float),
    ("grid_type", Kind::Str),
    ("save", Kind::Str),
];

/// One control statement.
#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    /// Keyword (`LAYER`, `LOCSEARCH`, ...).
    pub keyword: String,
    /// Named fields in schema order; `[("text", ...)]` for statements
    /// without a schema.
    pub fields: Vec<(String, Value)>,
}

impl Statement {
    /// Field value by name.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    fn num(&self, name: &str) -> Result<f64> {
        match self.get(name) {
            Some(Value::Float(v)) => Ok(*v),
            Some(Value::Int(v)) => Ok(*v as f64),
            _ => Err(missing(&self.keyword, name)),
        }
    }

    fn int(&self, name: &str) -> Result<i64> {
        match self.get(name) {
            Some(Value::Int(v)) => Ok(*v),
            _ => Err(missing(&self.keyword, name)),
        }
    }

    pub fn word(&self, name: &str) -> Result<&str> {
        match self.get(name) {
            Some(Value::Str(s)) => Ok(s),
            _ => Err(missing(&self.keyword, name)),
        }
    }

    /// The statement as a control-file line.
    pub fn text(&self) -> String {
        let mut s = self.keyword.clone();
        for (_, v) in &self.fields {
            let t = v.text();
            if !t.is_empty() {
                s.push(' ');
                s += &t;
            }
        }
        s
    }
}

fn missing(kw: &str, name: &str) -> NllError {
    NllError::InvalidParameter(format!("{kw}: missing or invalid {name}"))
}

/// A finite number (the original's `sscanf` also reads `nan` and `inf`,
/// which no statement can use).
fn finite(t: &str) -> Option<f64> {
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse one statement line. The values end at the first word starting
/// with `#` (a trailing comment), except in free text (`Kind::Text`
/// fields and statements without a schema), which is kept whole.
pub fn parse_statement(line: &str, lineno: usize) -> Result<Statement> {
    let line = line.trim();
    let (kw, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let rest = rest.trim();
    let Some((_, schema)) = SCHEMAS.iter().find(|(k, _)| *k == kw) else {
        return Ok(Statement {
            keyword: kw.to_string(),
            fields: vec![("text".into(), Value::Str(rest.to_string()))],
        });
    };
    let tok: Vec<&str> = rest
        .split_whitespace()
        .take_while(|t| !t.starts_with('#'))
        .collect();
    let mut fields = Vec::new();
    let mut i = 0;
    for &(name, kind) in schema.iter() {
        let bad = |t: &str| NllError::Parse {
            line: lineno,
            message: format!("{kw}: bad {name} {t:?}"),
        };
        let v = match kind {
            Kind::Text => Value::Str(rest.to_string()),
            Kind::Words => Value::Words(
                tok[i.min(tok.len())..]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            Kind::Floats => Value::Floats(
                tok[i.min(tok.len())..]
                    .iter()
                    .map(|t| finite(t).ok_or_else(|| bad(t)))
                    .collect::<Result<_>>()?,
            ),
            _ if i >= tok.len() => break,
            Kind::Int => Value::Int(tok[i].parse().map_err(|_| bad(tok[i]))?),
            Kind::Float => Value::Float(finite(tok[i]).ok_or_else(|| bad(tok[i]))?),
            Kind::Str => Value::Str(tok[i].to_string()),
        };
        i = match kind {
            Kind::Text | Kind::Words | Kind::Floats => tok.len(),
            _ => i + 1,
        };
        fields.push((name.to_string(), v));
    }
    if i < tok.len() {
        return parse_err(
            lineno,
            format!("{kw}: too many values in {line:?} (start a trailing comment with #)"),
        );
    }
    Ok(Statement {
        keyword: kw.to_string(),
        fields,
    })
}

/// A control file: its statements in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Control {
    /// Statements (comments and blank lines dropped).
    pub statements: Vec<Statement>,
}

impl Control {
    /// Parse control-file text. Lines starting with `#` and blank lines
    /// are skipped; an `INCLUDE` statement is kept as it is (see
    /// [`Self::parse_with_includes`]).
    pub fn parse(text: &str) -> Result<Self> {
        let statements = lines(text)
            .map(|(i, t)| parse_statement(t, i))
            .collect::<Result<_>>()?;
        Ok(Self { statements })
    }

    /// Parse control-file text, reading the statements of each `INCLUDE`
    /// file in place of the statement, as NLLoc does. `read` gives the text
    /// of the file an `INCLUDE` names. An error in an included file names
    /// the file and its line. An `INCLUDE` inside an included file is
    /// refused: NLLoc keeps one saved file pointer and loses the rest of
    /// the outer file after a nested include.
    pub fn parse_with_includes(
        text: &str,
        mut read: impl FnMut(&str) -> Result<String>,
    ) -> Result<Self> {
        let mut statements = Vec::new();
        for (i, t) in lines(text) {
            let s = parse_statement(t, i)?;
            if s.keyword != "INCLUDE" {
                statements.push(s);
                continue;
            }
            let file = match s.get("file") {
                Some(Value::Str(f)) => f.clone(),
                _ => return parse_err(i, "INCLUDE: missing file name"),
            };
            let included = read(&file)?;
            for (j, t) in lines(&included) {
                let s = parse_statement(t, j).map_err(|e| match e {
                    NllError::Parse { line, message } => NllError::Parse {
                        line,
                        message: format!("in INCLUDE file {file}: {message}"),
                    },
                    e => e,
                })?;
                if s.keyword == "INCLUDE" {
                    return parse_err(
                        j,
                        format!("in INCLUDE file {file}: nested INCLUDE is not supported"),
                    );
                }
                statements.push(s);
            }
        }
        Ok(Self { statements })
    }

    /// [`Self::parse_with_includes`], reading `INCLUDE` files from disk:
    /// a relative path is relative to `root` (NLLoc's working directory);
    /// without `root` only absolute paths can be included. A file that
    /// cannot be read is an I/O error naming it.
    pub fn parse_including(text: &str, root: Option<&Path>) -> Result<Self> {
        Self::parse_with_includes(text, |file| {
            let path = Path::new(file);
            let path = match root {
                _ if path.is_absolute() => path.to_path_buf(),
                Some(root) => root.join(path),
                None => {
                    return Err(NllError::InvalidParameter(format!(
                        "INCLUDE {file}: a relative path needs the directory it is \
                         relative to (NLLoc's working directory)"
                    )));
                }
            };
            std::fs::read_to_string(&path).map_err(|e| {
                NllError::Io(std::io::Error::new(
                    e.kind(),
                    format!("INCLUDE {}: {e}", path.display()),
                ))
            })
        })
    }

    /// Control-file text, one statement per line.
    pub fn text(&self) -> String {
        self.statements.iter().map(|s| s.text() + "\n").collect()
    }

    /// All statements with `keyword`.
    pub fn all<'a>(&'a self, keyword: &'a str) -> impl Iterator<Item = &'a Statement> + 'a {
        self.statements.iter().filter(move |s| s.keyword == keyword)
    }

    /// The last statement with `keyword` (the original keeps the last).
    pub fn last(&self, keyword: &str) -> Option<&Statement> {
        self.statements.iter().rev().find(|s| s.keyword == keyword)
    }

    /// `TRANS` projection (`NONE` if absent).
    pub fn projection(&self) -> Result<Projection> {
        match self.last("TRANS") {
            None => Ok(Projection::identity()),
            Some(s) => Ok(Projection::from_nll_trans(&s.text()["TRANS".len()..])?),
        }
    }

    /// `LAYER` statements.
    pub fn layers(&self) -> Result<Vec<Layer>> {
        self.all("LAYER")
            .map(|s| {
                Ok(Layer {
                    depth: s.num("depth")?,
                    vp: s.num("vp")?,
                    vp_grad: s.num("vp_grad")?,
                    vs: s.num("vs")?,
                    vs_grad: s.num("vs_grad")?,
                    density: s.num("density")?,
                    density_grad: s.num("density_grad")?,
                })
            })
            .collect()
    }

    /// `VGGRID` geometry and grid type.
    pub fn model_grid(&self) -> Result<(GridGeometry, String)> {
        let s = self
            .last("VGGRID")
            .ok_or_else(|| missing("VGGRID", "statement"))?;
        Ok((grid(s)?, s.word("grid_type")?.to_string()))
    }

    /// `GTMODE` grid mode and whether angles are computed.
    pub fn time_mode(&self) -> Result<(TimeGridMode, bool)> {
        let s = self
            .last("GTMODE")
            .ok_or_else(|| missing("GTMODE", "statement"))?;
        let mode = match s.word("grid_mode")? {
            "GRID2D" => TimeGridMode::Grid2D,
            "GRID3D" => TimeGridMode::Grid3D,
            m => {
                return Err(NllError::InvalidParameter(format!(
                    "GTMODE {m} not supported"
                )));
            }
        };
        Ok((mode, s.word("angle_mode").is_ok_and(|a| a == "ANGLES_YES")))
    }

    /// `GTSRCE` stations (`XYZ` and `LATLON`).
    pub fn stations(&self) -> Result<Vec<Station>> {
        let proj = self.projection()?;
        self.all("GTSRCE")
            .map(|s| {
                let label = s.word("label")?;
                let c = match s.get("coordinates") {
                    Some(Value::Floats(c)) if c.len() >= 4 => c,
                    _ => return Err(missing("GTSRCE", "coordinates")),
                };
                match s.word("type")? {
                    "XYZ" => Ok(Station {
                        label: label.to_string(),
                        x: c[0],
                        y: c[1],
                        z: c[2] - c[3],
                    }),
                    "LATLON" => Ok(crate::station_from_latlon(
                        label, c[0], c[1], c[2], c[3], &proj,
                    )),
                    t => Err(NllError::InvalidParameter(format!(
                        "GTSRCE type {t} not supported"
                    ))),
                }
            })
            .collect()
    }

    /// `LOCPHASEID` statements; none without them, as in NLLoc (a phase is
    /// then only itself: `Sn` is not an S phase).
    pub fn phase_ids(&self) -> PhaseIds {
        let mut ids = PhaseIds::new();
        for s in self.all("LOCPHASEID") {
            if let (Ok(p), Some(Value::Words(w))) = (s.word("phase"), s.get("codes")) {
                let w: Vec<&str> = w.iter().map(String::as_str).collect();
                ids.add(p, &w);
            }
        }
        ids
    }

    /// `LOCQUAL2ERR` errors, if given.
    pub fn qual2err(&self) -> Option<Vec<f64>> {
        match self.last("LOCQUAL2ERR")?.get("errors") {
            Some(Value::Floats(v)) => Some(v.clone()),
            _ => None,
        }
    }

    /// The location configuration (`LOCGRID`, `LOCSEARCH`, `LOCMETH`,
    /// `LOCGAU`, `LOCGAU2`, `LOCPHASEID`, `LOCANGLES`, `LOCDELAY`,
    /// `TRANS`, `CONTROL` seed). `LOCEXCLUDE`, which leaves out picks, is for
    /// the caller. Another statement that would change the locations is an
    /// error.
    pub fn locate_config(&self) -> Result<LocateConfig> {
        let unknown = |s: &&Statement| {
            let off = ["LOCSTAWT", "LOCELEVCORR"].contains(&s.keyword.as_str())
                && matches!(s.get("text"), Some(Value::Str(t)) if t.split_whitespace().next() == Some("0"));
            NOT_LOCATED_WITH.contains(&s.keyword.as_str()) && !off
        };
        if let Some(s) = self.statements.iter().find(unknown) {
            return Err(NllError::InvalidParameter(format!(
                "{}: seis has none, and it changes the locations",
                s.keyword
            )));
        }
        if self.all("LOCGRID").count() > 1 {
            return Err(NllError::InvalidParameter(
                "LOCGRID: there are several, and seis searches one: keep the first".into(),
            ));
        }
        let g = self
            .last("LOCGRID")
            .ok_or_else(|| missing("LOCGRID", "statement"))?;
        let grid = grid(g)?;
        let search = self
            .last("LOCSEARCH")
            .ok_or_else(|| missing("LOCSEARCH", "statement"))?;
        let p = match search.get("params") {
            Some(Value::Floats(p)) => p.clone(),
            _ => vec![],
        };
        let count = |v: f64| -> Result<usize> {
            if v >= 0.0 && v.fract() == 0.0 && v <= 1e15 {
                Ok(v as usize)
            } else {
                Err(NllError::InvalidParameter(format!(
                    "LOCSEARCH: bad count {v}"
                )))
            }
        };
        let search = match search.word("type")? {
            "OCT" if p.len() >= 6 => {
                if p.len() >= 7 && p[6] != 0.0 {
                    return Err(NllError::InvalidParameter(
                        "LOCSEARCH OCT useStationsDensity is not supported".into(),
                    ));
                }
                Search::OctTree(OctTreeParams {
                    init_num_cells: [count(p[0])?, count(p[1])?, count(p[2])?],
                    min_node_size: p[3],
                    max_num_nodes: count(p[4])?,
                    num_scatter: count(p[5])?,
                    stop_on_min_node_size: p.get(7).is_none_or(|&v| v != 0.0),
                })
            }
            "GRID" if !p.is_empty() => Search::Grid {
                num_scatter: count(p[0])?,
            },
            t => {
                return Err(NllError::InvalidParameter(format!(
                    "LOCSEARCH {t} not supported or incomplete"
                )));
            }
        };
        let m = self
            .last("LOCMETH")
            .ok_or_else(|| missing("LOCMETH", "statement"))?;
        let gau = self
            .last("LOCGAU")
            .ok_or_else(|| missing("LOCGAU", "statement"))?;
        let mut c = LocateConfig::new(
            grid,
            search,
            Method::parse(m.word("method")?)?,
            Gaussian {
                sigma_t: gau.num("sigma_time")?,
                corr_len: gau.num("corr_len")?,
            },
        );
        if let Ok(v) = m.num("max_dist_sta_grid") {
            c.max_dist_sta_grid = v;
        }
        let nonneg = |v: i64| usize::try_from(v).ok();
        if let Some(v) = m.int("min_num_phases").ok().and_then(nonneg) {
            c.min_num_arrivals = v;
        }
        let limits = |name: &str, given: String| {
            Err(NllError::InvalidParameter(format!(
                "LOCMETH {name}: seis has none, so give -1, not {given}, and reject \
                 those picks in the catalog"
            )))
        };
        match m.int("max_num_phases") {
            Ok(v) if (0..MAX_ARRIVALS as i64).contains(&v) => {
                return limits("maxNumberPhases", v.to_string());
            }
            _ => {}
        }
        match m.num("min_dist_sta_grid") {
            Ok(v) if v > 0.0 => return limits("minDistStaGrid", v.to_string()),
            _ => {}
        }
        if let Some(v) = m.int("min_num_s_phases").ok().and_then(nonneg) {
            c.min_num_s_arrivals = v;
        }
        if let Ok(v) = m.num("vp_vs_ratio") {
            // NLLoc: a positive ratio times the P grids for S; else off
            c.vp_vs_ratio = (v > 0.0).then_some(v);
        }
        if let Some(g2) = self.last("LOCGAU2") {
            c.gaussian2 = Some(Gaussian2 {
                fraction: g2.num("sigma_t_fraction")?,
                min: g2.num("sigma_t_min")?,
                max: g2.num("sigma_t_max")?,
            });
        }
        c.phase_ids = self.phase_ids();
        if let Some(a) = self.last("LOCANGLES") {
            c.angles = a.word("angle_mode")? == "ANGLES_YES";
        }
        c.projection = self.projection()?;
        for d in self.all("LOCDELAY") {
            c.delays.push(StationDelay {
                station: d.word("label")?.to_string(),
                phase: d.word("phase")?.to_string(),
                delay: d.num("delay")?,
            });
        }
        if let Some(seed) = self.last("CONTROL").and_then(|s| s.int("random_seed").ok()) {
            c.seed = seed as u64;
        }
        c.validate()?;
        Ok(c)
    }
}

/// The statement lines of control text: `(line number, trimmed line)`,
/// without blank lines and comment lines.
fn lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    seis_core::text::lines(text)
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim()))
        .filter(|(_, t)| !t.is_empty() && !t.starts_with('#'))
}

fn grid(s: &Statement) -> Result<GridGeometry> {
    let n = |k: &str| -> Result<usize> {
        usize::try_from(s.int(k)?).map_err(|_| missing(&s.keyword, k))
    };
    Ok(GridGeometry::new(
        [n("x_num")?, n("y_num")?, n("z_num")?],
        [s.num("x_orig")?, s.num("y_orig")?, s.num("z_orig")?],
        [s.num("dx")?, s.num("dy")?, s.num("dz")?],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "\
# comment
CONTROL 1 54321
TRANS AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0
VGOUT ./model/layer
VGTYPE P
VGGRID 2 101 61 0.0 0.0 -2.0 0.5 0.5 0.5 SLOW_LEN
LAYER -2.0 4.5 0.0 2.6 0.0 2.7 0.0
LAYER 1.0 5.0 0.04 2.9 0.02 2.7 0.0
GTFILES ./model/layer ./time/layer P
GTMODE GRID2D ANGLES_YES
GTSRCE STA1 LATLON 35.1 -118.1 0.0 0.5
GTSRCE STA2 XYZ 1.0 2.0 0.5 0.25
GT_PLFD 1.0e-3 0
LOCSIG seis test
LOCCOM a comment
LOCFILES ./obs.nll NLLOC_OBS ./time/layer ./loc/out
LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2
LOCSEARCH OCT 10 10 5 0.01 20000 5000 0 1
LOCGRID 41 41 29 -20.0 -20.0 -2.0 1.0 1.0 1.0 PROB_DENSITY SAVE
LOCMETH EDT_OT_WT 9999.0 4 -1 -1 -1 6 -1.0 1
LOCGAU 0.2 0.0
LOCGAU2 0.02 0.05 2.0
LOCPHASEID P P p Pn Pg
LOCPHASEID S S s Sn Sg
LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9
LOCANGLES ANGLES_YES 5
LOCDELAY STA1 P 1 0.25
LOCEXCLUDE STA2 S
LOCTOPO_SURFACE topo.grd 1
";

    #[test]
    fn parse_and_format() {
        let c = Control::parse(TEXT).unwrap();
        assert_eq!(c.statements.len(), 28);
        // a lone CR ends a line too
        assert_eq!(Control::parse(&TEXT.replace('\n', "\r")).unwrap(), c);
        let l = c.all("LAYER").nth(1).unwrap();
        assert_eq!(l.get("vp_grad"), Some(&Value::Float(0.04)));
        let other = c.last("LOCTOPO_SURFACE").unwrap();
        assert_eq!(other.get("text"), Some(&Value::Str("topo.grd 1".into())));
        assert_eq!(
            c.last("LOCSIG").unwrap().get("text"),
            Some(&Value::Str("seis test".into()))
        );
        // text round trip
        let again = Control::parse(&c.text()).unwrap();
        assert_eq!(again, c);
        let layers = c.layers().unwrap();
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[1].vs_grad, 0.02);
        let (g, t) = c.model_grid().unwrap();
        assert_eq!((g.shape, t.as_str()), ([2, 101, 61], "SLOW_LEN"));
        assert_eq!(c.time_mode().unwrap(), (TimeGridMode::Grid2D, true));
        let st = c.stations().unwrap();
        assert_eq!(st[1].z, 0.25);
        assert_eq!(st[0].z, -0.5);
        assert!(st[0].x.abs() < 15.0 && st[0].y > 10.0);
        let refused = c.locate_config().unwrap_err().to_string();
        assert!(refused.contains("LOCTOPO_SURFACE: "), "{refused}");
        let c = Control::parse(&TEXT.replace("LOCTOPO_SURFACE", "LOCPHSTAT")).unwrap();
        let cfg = c.locate_config().unwrap();
        assert_eq!(cfg.method, Method::EdtOtWt);
        assert_eq!(cfg.min_num_arrivals, 4);
        assert_eq!(cfg.seed, 54321);
        assert_eq!(cfg.gaussian2.unwrap().max, 2.0);
        assert_eq!(cfg.delays[0].delay, 0.25);
        assert!(cfg.phase_ids.is("Pg", "P"));
        assert_eq!(c.qual2err().unwrap().len(), 5);
        match cfg.search {
            Search::OctTree(p) => {
                assert_eq!(p.init_num_cells, [10, 10, 5]);
                assert!(p.stop_on_min_node_size);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn errors_and_defaults() {
        assert!(Control::parse("LAYER 1 x").is_err());
        assert!(Control::parse("CONTROL 1 2 3").is_err());
        assert!(Control::parse("LOCQUAL2ERR 1 y").is_err());
        assert!(Control::parse("LOCQUAL2ERR 1 nan").is_err());
        assert!(Control::parse("LOCGAU inf 0").is_err());
        let c = Control::parse("LAYER 1 2").unwrap();
        assert!(c.layers().is_err());
        assert!(c.model_grid().is_err());
        assert!(c.time_mode().is_err());
        assert!(c.locate_config().is_err());
        assert_eq!(c.projection().unwrap(), Projection::identity());
        // no LOCPHASEID: no ids, as in NLLoc (Pn is not P)
        assert!(c.phase_ids().entries().is_empty() && !c.phase_ids().is("Pn", "P"));
        assert!(c.qual2err().is_none());
        let base =
            "LOCGRID 11 11 11 0 0 0 1 1 1 PROB_DENSITY SAVE\nLOCMETH GAU_ANALYTIC\nLOCGAU 0.1 0\n";
        let cfg = Control::parse(&format!("{base}LOCSEARCH GRID 100\n")).unwrap();
        assert_eq!(
            cfg.locate_config().unwrap().search,
            Search::Grid { num_scatter: 100 }
        );
        for bad in [
            "LOCSEARCH MET 1 2 3",
            "LOCSEARCH OCT 1 1 1",
            "LOCSEARCH OCT 1 1 1 0.1 100 10 1 1",
            "LOCSEARCH GRID -1",
            "LOCSEARCH GRID 1.5",
        ] {
            let c = Control::parse(&format!("{base}{bad}\n")).unwrap();
            assert!(c.locate_config().is_err(), "{bad}");
        }
        // limits of the picks that seis does not have: refused where they count
        for (limits, refused) in [
            ("-1 -1 -1 6 -1.0", None),
            ("2000 -1 -1 6 0.0", None),
            ("10 -1 -1 6 -1.0", Some("maxNumberPhases")),
            ("-1 -1 -1 6 5.0", Some("minDistStaGrid")),
        ] {
            let c = format!("{base}LOCSEARCH GRID 100\nLOCMETH EDT 9999.0 4 {limits} 1\n");
            let c = Control::parse(&c).unwrap().locate_config();
            match refused {
                None => assert!(c.is_ok(), "{limits}"),
                Some(name) => assert!(c.unwrap_err().to_string().contains(name)),
            }
        }
        let c = Control::parse("GTMODE GRID1D\nGTSRCE A LATLONDM 1 2 3 4\nGTSRCE B XYZ 1").unwrap();
        assert!(c.time_mode().is_err());
        assert!(c.stations().is_err());
        let c = Control::parse("GTSRCE B XYZ 1").unwrap();
        assert!(c.stations().is_err());
        let c = Control::parse("LOCGRID -1 2 2 0 0 0 1 1 1 X Y").unwrap();
        assert!(grid(c.last("LOCGRID").unwrap()).is_err());
        assert_eq!(fmt_f(1.0), "1.0");
        assert_eq!(fmt_f(0.25), "0.25");
        assert_eq!(fmt_f(1e300), "1e300");
        assert_eq!(fmt_f(-2.5e-7), "-2.5e-7");
        assert_eq!(fmt_f(f64::NAN), "NaN");
    }

    /// Trailing `#` comments end a statement's values, as NLLoc's
    /// `sscanf` reads stop before them; free text keeps them; other extra
    /// values are refused.
    #[test]
    fn trailing_comments() {
        let c = Control::parse(
            "VGGRID 2 401 106 0.0 0.0 -5.0 1.0 1.0 1.0 SLOW_LEN # 400 km\n\
             GTFILES ./model/layer ./time/layer P\t # P only\n\
             LOCPHASEID S S s #Sn\n\
             GTSRCE A LATLON 61.2 -149.9 0 0.03 #comment\n\
             LOCSIG NLL # signature\n\
             LOCTOPO_SURFACE topo.grd 1 # kept\n\
             LOCMETH EDT_OT_WT 9999.0 4 -1 -1 1.68 6 -1.0 1 # Vp/Vs\n",
        )
        .unwrap();
        let (g, t) = c.model_grid().unwrap();
        assert_eq!((g.shape, t.as_str()), ([2, 401, 106], "SLOW_LEN"));
        assert_eq!(c.last("GTFILES").unwrap().get("swap_bytes"), None);
        assert_eq!(
            c.last("LOCPHASEID").unwrap().get("codes"),
            Some(&Value::Words(vec!["S".into(), "s".into()]))
        );
        assert_eq!(c.stations().unwrap().len(), 1);
        let text = |k: &str| c.last(k).unwrap().get("text").cloned();
        assert_eq!(text("LOCSIG"), Some(Value::Str("NLL # signature".into())));
        assert_eq!(
            text("LOCTOPO_SURFACE"),
            Some(Value::Str("topo.grd 1 # kept".into()))
        );
        assert_eq!(Control::parse(&c.text()).unwrap(), c);
        let e = Control::parse("LOCGAU 0.2 0.0 extra")
            .unwrap_err()
            .to_string();
        assert!(e.contains("too many values") && e.contains('#'), "{e}");
    }

    /// `LOCMETH` `VpVsRatio`: positive turns S-from-P times on.
    #[test]
    fn vp_vs_ratio() {
        let base =
            "LOCGRID 11 11 11 0 0 0 1 1 1 PROB_DENSITY SAVE\nLOCSEARCH GRID 10\nLOCGAU 0.1 0\n";
        let ratio = |r: &str| {
            Control::parse(&format!("{base}LOCMETH EDT 9999 4 -1 -1 {r} 6\n"))
                .unwrap()
                .locate_config()
                .unwrap()
                .vp_vs_ratio
        };
        assert_eq!(ratio("1.68"), Some(1.68));
        assert_eq!(ratio("-1"), None);
        assert_eq!(ratio("0"), None);
        let c = Control::parse(&format!("{base}LOCMETH EDT 9999 4\n")).unwrap();
        assert_eq!(c.locate_config().unwrap().vp_vs_ratio, None);
    }

    /// `INCLUDE` reads a file's statements in its place.
    #[test]
    fn includes() {
        let files = |name: &str| -> Result<String> {
            match name {
                "sta.txt" => Ok("# stations\nGTSRCE A XYZ 1 2 0 0\nGTSRCE B XYZ 3 4 0 0\n".into()),
                "bad.txt" => Ok("\nLAYER 1 x\n".into()),
                "nested.txt" => Ok("INCLUDE sta.txt\n".into()),
                // NLLoc's station corrections (`*.stat_totcorr`)
                "delays.txt" => Ok(
                    "#Total Phase Corrections\n#  ID Phase Nres TotCorr StdDev\n\
                                    LOCDELAY A P 3 0.25 0.05\nLOCDELAY B S 1 -0.1 -1.000000\n"
                        .into(),
                ),
                _ => Err(NllError::InvalidParameter(format!("no {name}"))),
            }
        };
        let c = Control::parse_with_includes(
            "CONTROL 1 2\nINCLUDE sta.txt # stations\nGTSRCE C XYZ 5 6 0 0\n",
            files,
        )
        .unwrap();
        let labels: Vec<String> = c.stations().unwrap().into_iter().map(|s| s.label).collect();
        assert_eq!(labels, ["A", "B", "C"]);
        assert_eq!(c.statements[0].keyword, "CONTROL");
        let base = "LOCGRID 11 11 11 0 0 0 1 1 1 PROB_DENSITY SAVE\nLOCSEARCH GRID 10\n\
                    LOCMETH EDT\nLOCGAU 0.1 0\nINCLUDE delays.txt\n";
        let delays = Control::parse_with_includes(base, files)
            .unwrap()
            .locate_config()
            .unwrap()
            .delays;
        let got: Vec<_> = delays
            .iter()
            .map(|d| (d.station.as_str(), d.delay))
            .collect();
        assert_eq!(got, [("A", 0.25), ("B", -0.1)]);
        // kept as a statement without expansion
        let raw = Control::parse("INCLUDE sta.txt\n").unwrap();
        assert_eq!(
            raw.statements[0].get("file"),
            Some(&Value::Str("sta.txt".into()))
        );
        let err = |text: &str| {
            Control::parse_with_includes(text, files)
                .unwrap_err()
                .to_string()
        };
        let e = err("INCLUDE bad.txt\n");
        assert!(e.contains("line 2") && e.contains("bad.txt"), "{e}");
        assert!(err("INCLUDE nested.txt\n").contains("nested INCLUDE"));
        assert!(err("INCLUDE\n").contains("missing file name"));
        assert!(err("INCLUDE gone.txt\n").contains("no gone.txt"));
        assert!(err("LAYER 1 x\n").contains("line 1"));
        // from disk: relative to the root, or absolute
        let dir = seis_testsupport::scratch_dir("nll-include");
        std::fs::create_dir_all(dir.join("obs")).unwrap();
        std::fs::write(dir.join("obs/sta.txt"), files("sta.txt").unwrap()).unwrap();
        let text = "INCLUDE obs/sta.txt\n";
        let c = Control::parse_including(text, Some(&dir)).unwrap();
        assert_eq!(c.stations().unwrap().len(), 2);
        let abs = format!("INCLUDE {}\n", dir.join("obs/sta.txt").display());
        assert_eq!(Control::parse_including(&abs, None).unwrap(), c);
        let e = Control::parse_including(text, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("relative path"), "{e}");
        match Control::parse_including("INCLUDE gone.txt\n", Some(&dir)) {
            Err(NllError::Io(e)) => {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
                assert!(e.to_string().contains("gone.txt"));
            }
            other => panic!("{other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `TRANS LAMBERT` and `TRANS_MERC` (the shared projection): a
    /// degenerate Lambert cone is refused, where the original computes
    /// garbage; a transverse Mercator point beyond the series' domain is
    /// not finite (an error for a station), where the original's series
    /// silently degrades.
    #[test]
    fn lambert_and_trans_merc() {
        let p = |t: &str| {
            Control::parse(&format!("TRANS {t}\n"))
                .unwrap()
                .projection()
        };
        let lcc = p("LAMBERT WGS-84 35 -118 33.5 36.5 -15").unwrap();
        let (x, y) = lcc.to_xy(35.5, -117.5);
        // pinned; tests/grids.rs checks LAMBERT against Grid2Time's headers
        assert!((x - 29.4234153).abs() < 1e-6 && (y - 65.4120516).abs() < 1e-6);
        for degenerate in [
            "LAMBERT WGS-84 0 0 -10 10 0",
            "LAMBERT WGS-84 0 0 -0.01 0.02 0",
        ] {
            let e = p(degenerate).unwrap_err().to_string();
            assert!(e.contains("TRANS") && e.contains("parallels"), "{e}");
        }
        let tm = p("TRANS_MERC WGS-84 0 0 0").unwrap();
        let (x, y) = tm.to_xy(0.0, 85.0);
        assert!(!x.is_finite() && !y.is_finite());
        let st = Control::parse(
            "TRANS TRANS_MERC WGS-84 0 0 0\nGTSRCE FAR LATLON 0 85 0 0\nGTSRCE NEAR LATLON 0 1 0 0\n",
        )
        .unwrap()
        .stations()
        .unwrap();
        assert!(!st[0].x.is_finite() && st[1].x.is_finite());
        assert!(tm.to_xy(0.0, 60.0).0.is_finite());
        let utm = p("TRANS_MERC WGS-84 35 -118 0 1 500000 0.9996").unwrap();
        assert!((utm.to_xy(35.0, -118.0).0 - 500.0).abs() < 1e-9);
    }
}
