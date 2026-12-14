//! NonLinLoc Hypocenter-Phase ("hyp") output (`_WriteLocation`,
//! `WriteArrival` with `NLL_FORMAT_VER_2`).

use crate::angles::fold180;
use crate::cfmt::{e, lg};
use crate::geometry::GridGeometry;
use crate::locate::{EventLocation, Status, stats::qml_confidence_ellipsoid};
use crate::obs::Arrival;
use aseis_core::time::{CivilTime, days_from_civil};

/// Run metadata written to a hyp file.
#[derive(Clone, Debug, PartialEq)]
pub struct HypMeta {
    /// Output file root (`NLLOC` line).
    pub file_root: String,
    /// Event public id (`PUBLIC_ID` line).
    pub public_id: String,
    /// `LOCSIG` signature.
    pub signature: String,
    /// `LOCCOM` comment.
    pub comment: String,
    /// Search grid (`GRID` line).
    pub grid: GridGeometry,
    /// `TRANSFORM ...` line (see [`crate::MapProjection::transform_string`]).
    pub transform: String,
}

fn fixed(x: f64, prec: usize) -> String {
    format!("{x:.prec$}")
}

/// `v`, or `null` for NaN (the original's sentinels).
fn or(v: f64, null: f64) -> f64 {
    if v.is_nan() { null } else { v }
}

/// Hyp text of one location. `picks` are the input picks, indexed by
/// [`crate::locate::LocatedArrival::pick`]. Events without a location give
/// an `ABORTED` block. With `legacy`, the QuakeML ellipsoid uses the
/// original's rotation (see [`qml_confidence_ellipsoid`]).
pub fn format_hyp(loc: &EventLocation, picks: &[Arrival], meta: &HypMeta, legacy: bool) -> String {
    let mut s = String::new();
    let (stat, comm) = match loc.status {
        Status::Located => ("LOCATED", "Location completed.".to_string()),
        Status::Rejected => (
            "REJECTED",
            "WARNING: max prob location on grid boundary, rejecting location.".to_string(),
        ),
        Status::NotLocated | Status::Invalid => ("ABORTED", format!("{:?}", loc.reason)),
    };
    s += &format!("NLLOC \"{}\" \"{stat}\" \"{comm}\"\n", meta.file_root);
    if !loc.has_location() {
        s += "END_NLLOC\n\n";
        return s;
    }
    s += &format!("PUBLIC_ID {}\n", meta.public_id);
    s += &format!("SIGNATURE \"{}\"\n", meta.signature);
    s += &format!("COMMENT \"{}\"\n", meta.comment);
    let g = &meta.grid;
    s += &format!(
        "GRID  {} {} {}  {} {} {}  {} {} {} PROB_DENSITY\n",
        g.shape[0],
        g.shape[1],
        g.shape[2],
        lg(g.origin[0]),
        lg(g.origin[1]),
        lg(g.origin[2]),
        lg(g.spacing[0]),
        lg(g.spacing[1]),
        lg(g.spacing[2])
    );
    s += &format!("SEARCH {}\n", loc.search.text());
    let [x, y, z] = loc.hypocenter;
    let ot = CivilTime::from_epoch(loc.origin_time);
    // grid search: the node; oct-tree: -1
    let node: [i64; 3] = match loc.search {
        crate::locate::SearchInfo::Grid { .. } => std::array::from_fn(|a| {
            ((loc.hypocenter[a] - g.origin[a]) / g.spacing[a]).round() as i64
        }),
        _ => [-1; 3],
    };
    s += &format!(
        "HYPOCENTER  x {} y {} z {}  OT {}  ix {} iy {} iz {} MAXIMUM_LIKELIHOOD\n",
        lg(x),
        lg(y),
        lg(z),
        lg(ot.second),
        node[0],
        node[1],
        node[2]
    );
    s += &format!(
        "GEOGRAPHIC  OT {:04} {:02} {:02}  {:02} {:02} {:.6}  Lat {:.6} Long {:.6} Depth {:.6}\n",
        ot.year, ot.month, ot.day, ot.hour, ot.minute, ot.second, loc.latitude, loc.longitude, z
    );
    s += &format!(
        "QUALITY  Pmax {} MFmin {} MFmax {} RMS {} Nphs {} Gap {} Dist {} Mamp -9.90 0 Mdur -9.90 0\n",
        lg(loc.prob_max),
        lg(loc.misfit),
        lg(loc.misfit_max),
        lg(or(loc.rms, 999.99)),
        loc.nphs,
        lg(loc.gap),
        lg(or(loc.min_distance, 1.0e30))
    );
    s += &format!(
        "VPVSRATIO  VpVsRatio {}  Npair {}  Diff {}\n",
        lg(or(loc.vp_vs, -1.0)),
        loc.vp_vs_pairs,
        lg(or(loc.ts_tp_range, -2.0e30))
    );
    let c = &loc.covariance;
    let el = &loc.ellipsoid;
    let ex = loc.expectation;
    let n1 = |v: f64| lg(or(v, -1.0));
    s += &format!(
        "STATISTICS  ExpectX {:.6} Y {:.6} Z {:.6}  CovXX {} XY {} XZ {} YY {} YZ {} ZZ {} EllAz1  {} Dip1  {} Len1  {} Az2  {} Dip2  {} Len2  {} Len3  {}\n",
        ex[0],
        ex[1],
        ex[2],
        lg(c[0][0]),
        lg(c[0][1]),
        lg(c[0][2]),
        lg(c[1][1]),
        lg(c[1][2]),
        lg(c[2][2]),
        n1(el.az1),
        n1(el.dip1),
        n1(el.len1),
        n1(el.az2),
        n1(el.dip2),
        n1(el.len2),
        e(or(el.len3, -1.0), 6)
    );
    s += &format!(
        "STAT_GEOG  ExpectLat {:.6} Long {:.6} Depth {:.6}\n",
        loc.expectation_latlon[0], loc.expectation_latlon[1], ex[2]
    );
    s += &meta.transform;
    s += "\n";
    s += &format!(
        "QML_OriginQuality  assocPhCt {}  usedPhCt {}  assocStaCt -1  usedStaCt {}  depthPhCt -1  stdErr {}  azGap {}  secAzGap {}  gtLevel -  minDist {} maxDist {} medDist {}\n",
        loc.associated_phase_count,
        loc.nphs,
        loc.used_station_count,
        lg(or(loc.rms, 999.99)),
        lg(loc.gap),
        lg(loc.gap_secondary),
        lg(or(loc.min_distance, 1.0e30)),
        lg(or(loc.max_distance, -1.0)),
        lg(or(loc.median_distance, 1.0e30))
    );
    let az_max = if loc.ellipse.az1.is_nan() {
        -1.0
    } else {
        fold180(loc.ellipse.az1 + 90.0)
    };
    s += &format!(
        "QML_OriginUncertainty  horUnc -1  minHorUnc {}  maxHorUnc {}  azMaxHorUnc {}\n",
        n1(loc.ellipse.len1),
        n1(loc.ellipse.len2),
        lg(az_max)
    );
    let q = qml_confidence_ellipsoid(el, legacy).unwrap_or([-1.0; 6]);
    s += &format!(
        "QML_ConfidenceEllipsoid  semiMajorAxisLength {}  semiMinorAxisLength {}  semiIntermediateAxisLength {}  majorAxisPlunge {}  majorAxisAzimuth {}  majorAxisRotation {}\n",
        lg(q[0]),
        lg(q[1]),
        lg(q[2]),
        lg(q[3]),
        lg(q[4]),
        lg(q[5])
    );
    s += &format!(
        "FOCALMECH  Hyp  {:.6} {:.6} {:.6} Mech  0 0 0 mf  0 nObs -1\n",
        loc.latitude, loc.longitude, z
    );
    s += "PHASE ID Ins Cmp On Pha  FM Date     HrMn   Sec     Err  ErrMag    Coda      Amp       Per       PriorWt  >   TTpred    Res       Weight    StaLoc(X  Y         Z)        SDist    SAzim  RAz  RDip RQual    Tcorr       TTerr\n";
    for a in &loc.arrivals {
        let o = &picks[a.pick];
        let t = CivilTime::from_day_offset(o.day, o.second);
        s += &format!(
            "{:<12} {:<4} {:<4} {:<1} {:<6} {:<1} {:08} {:04} {:>9} {:<3} {:>9} {:>9} {:>9} {:>9} {:>9}",
            o.station,
            o.instrument,
            o.component,
            o.onset,
            o.phase,
            o.first_motion,
            t.year * 10000 + t.month * 100 + t.day,
            t.hour * 100 + t.minute,
            fixed(t.second, 4),
            o.error_type,
            e(o.error, 2),
            e(o.coda_duration, 2),
            e(o.amplitude, 2),
            e(o.period, 2),
            fixed(o.prior_weight, 4)
        );
        s += &format!(
            " > {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6} {:>5} {:>5} {:>2}  {:>9} {:>9}\n",
            fixed(or(a.travel_time, 0.0), 4),
            fixed(or(a.residual, 0.0), 4),
            fixed(a.weight, 4),
            fixed(a.station[0], 4),
            fixed(a.station[1], 4),
            fixed(a.station[2], 4),
            fixed(a.distance, 4),
            fixed(a.azimuth, 2),
            fixed(or(a.ray_azimuth, -1.0), 1),
            fixed(or(a.ray_dip, -1.0), 1),
            a.ray_quality,
            fixed(a.delay, 4),
            fixed(a.tt_error, 4)
        );
    }
    s += "END_PHASE\nEND_NLLOC\n\n";
    s
}

/// Numeric value of `key` on the hyp line starting with `tag`.
pub fn value(text: &str, tag: &str, key: &str) -> Option<f64> {
    let line = text
        .lines()
        .find(|l| l.split_whitespace().next() == Some(tag))?;
    let t: Vec<&str> = line.split_whitespace().collect();
    let i = t.iter().position(|w| *w == key)?;
    t.get(i + 1)?.parse().ok()
}

/// Names of the values after `>` on a hyp phase line
/// (`NLL_FORMAT_VER_2`).
pub const PHASE_VALUES: [&str; 13] = [
    "travel_time",
    "residual",
    "weight",
    "station_x",
    "station_y",
    "station_z",
    "distance",
    "azimuth",
    "ray_azimuth",
    "ray_dip",
    "ray_quality",
    "delay",
    "tt_error",
];

/// One event of a hyp file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HypEvent {
    /// File root of the `NLLOC` line.
    pub file_root: String,
    /// Location status (`LOCATED`, `REJECTED`, `ABORTED`, ...).
    pub status: String,
    /// Status comment of the `NLLOC` line.
    pub status_comment: String,
    /// Text lines: `PUBLIC_ID`, `SIGNATURE`, `COMMENT`, `GRID`, `SEARCH`,
    /// `TRANSFORM` and others without key-value numbers (tag, rest).
    pub text: Vec<(String, String)>,
    /// Numeric key-value pairs `("TAG.key", value)` of the tagged lines
    /// (`HYPOCENTER.x`, `QUALITY.RMS`, `STATISTICS.CovXX`, ...), in order.
    pub values: Vec<(String, f64)>,
    /// Origin time of the `GEOGRAPHIC` line (s since 1970; NaN if absent).
    pub origin_time: f64,
    /// Phases: the observation fields and the [`PHASE_VALUES`] (NaN when
    /// missing).
    pub phases: Vec<(Arrival, Vec<f64>)>,
}

impl HypEvent {
    /// Value of `TAG.key`.
    pub fn get(&self, key: &str) -> Option<f64> {
        self.values.iter().find(|(k, _)| k == key).map(|v| v.1)
    }
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('"').to_string()
}

/// Parse hyp text (one or more events, as in `.hyp` and `.sum.grid0.loc.hyp`
/// files). Lines outside `NLLOC ... END_NLLOC` blocks are ignored.
pub fn parse_hyp(text: &str) -> crate::Result<Vec<HypEvent>> {
    use crate::NllError;
    let err = |line: usize, message: String| NllError::Parse { line, message };
    let opts = crate::ObsOptions::default();
    let mut out = Vec::new();
    let mut cur: Option<HypEvent> = None;
    let mut in_phase = false;
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        let t = line.trim();
        let tag = t.split_whitespace().next().unwrap_or("");
        if tag == "NLLOC" {
            if cur.is_some() {
                return Err(err(n, "NLLOC before END_NLLOC".into()));
            }
            // NLLOC "root" "status" "comment"
            let q: Vec<&str> = t.split('"').collect();
            let field = |i: usize| q.get(i).map_or(String::new(), |s| s.to_string());
            cur = Some(HypEvent {
                file_root: field(1),
                status: field(3),
                status_comment: field(5),
                origin_time: f64::NAN,
                ..Default::default()
            });
            continue;
        }
        let Some(ev) = cur.as_mut() else {
            continue;
        };
        match tag {
            "END_NLLOC" => {
                out.push(cur.take().expect("open event"));
                in_phase = false;
            }
            "PHASE" => in_phase = true,
            "END_PHASE" => in_phase = false,
            _ if in_phase => {
                let (obs, rest) = t
                    .split_once(" > ")
                    .ok_or_else(|| err(n, format!("phase line without '>': {t:?}")))?;
                let a = crate::obs::parse_phase_line(obs, &opts)
                    .map_err(|e| err(n, e.to_string()))?
                    .ok_or_else(|| err(n, format!("bad phase line {t:?}")))?;
                let mut v: Vec<f64> = rest
                    .split_whitespace()
                    .map(|w| w.parse().unwrap_or(f64::NAN))
                    .collect();
                // missing values are NaN; extra ones are ignored (as by
                // the original's sscanf)
                v.resize(PHASE_VALUES.len(), f64::NAN);
                ev.phases.push((a, v));
            }
            "" => {}
            "GEOGRAPHIC" => {
                let w: Vec<&str> = t.split_whitespace().collect();
                // GEOGRAPHIC OT yyyy mm dd hh mm ss Lat .. Long .. Depth ..
                if w.len() >= 8 && w[1] == "OT" {
                    let i = |k: usize| {
                        w[k].parse::<i64>()
                            .map_err(|_| err(n, format!("bad date in {t:?}")))
                    };
                    let (y, mo, d, h, mi) = (i(2)?, i(3)?, i(4)?, i(5)?, i(6)?);
                    let s: f64 = w[7]
                        .parse()
                        .map_err(|_| err(n, format!("bad second in {t:?}")))?;
                    if !(1..=12).contains(&mo)
                        || !(1..=31).contains(&d)
                        || !(-9999..=99999).contains(&y)
                        || !(0..=23).contains(&h)
                        || !(0..=59).contains(&mi)
                        || !(0.0..61.0).contains(&s)
                    {
                        return Err(err(n, format!("bad date in {t:?}")));
                    }
                    let day = days_from_civil(y, mo, d);
                    ev.origin_time = day as f64 * 86400.0 + (h * 3600 + mi * 60) as f64 + s;
                }
                key_values(ev, "GEOGRAPHIC", &w[8.min(w.len())..]);
            }
            "PUBLIC_ID" | "SIGNATURE" | "COMMENT" | "GRID" | "SEARCH" | "TRANSFORM"
            | "FOCALMECH" => {
                let rest = t[tag.len()..].trim();
                ev.text.push((tag.to_string(), unquote(rest)));
                if tag != "SEARCH" && tag != "FOCALMECH" {
                    continue;
                }
                let w: Vec<&str> = rest.split_whitespace().collect();
                key_values(ev, tag, &w);
            }
            _ => {
                let w: Vec<&str> = t.split_whitespace().skip(1).collect();
                key_values(ev, tag, &w);
            }
        }
    }
    if cur.is_some() {
        return Err(err(text.lines().count(), "missing END_NLLOC".into()));
    }
    Ok(out)
}

/// Numeric `key value` pairs of a tagged line.
fn key_values(ev: &mut HypEvent, tag: &str, w: &[&str]) {
    let mut i = 0;
    while i + 1 < w.len() {
        let key_ok = w[i].parse::<f64>().is_err();
        match w[i + 1].parse::<f64>() {
            Ok(v) if key_ok => {
                ev.values.push((format!("{tag}.{}", w[i]), v));
                i += 2;
            }
            _ => i += 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HYP: &str = r#"NLLOC "./loc/out" "LOCATED" "Location completed."
PUBLIC_ID None
SIGNATURE "aseis   obs:./obs.nll"
COMMENT "differential test"
GRID  41 41 29  -20 -20 -2  1 1 1 PROB_DENSITY
SEARCH OCTREE nInitial 500 nEvaluated 20004 smallestNodeSide 0.031250/0.031250/0.043750 oct_tree_integral 2.513467e-01
HYPOCENTER  x 1.07812 y 1.95312 z 4.97812  OT 3.00806  ix -1 iy -1 iz -1 MAXIMUM_LIKELIHOOD
GEOGRAPHIC  OT 2020 01 01  00 00 3.008059  Lat 35.017545 Long -117.988174 Depth 4.978125
QUALITY  Pmax 3.16028e+30 MFmin 20.5795 MFmax 20.8057 RMS 0.0139925 Nphs 12 Gap 91.1303 Dist 3.49784 Mamp -9.90 0 Mdur -9.90 0
TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 35.000000  LongOrig -118.000000  RotCW 0.000000
QML_OriginQuality  assocPhCt 12  gtLevel -  minDist 3.49784
PHASE ID Ins Cmp On Pha  FM Date     HrMn   Sec     Err  ErrMag    Coda      Amp       Per       PriorWt  >   TTpred    Res       Weight    StaLoc(X  Y         Z)        SDist    SAzim  RAz  RDip RQual    Tcorr       TTerr
STA6         ?    HHZ  ? P      ? 20200101 0000    4.2636 GAU  5.00e-02 -1.00e+00 -1.00e+00 -1.00e+00    1.0000 >    1.2541    0.0015    1.2939   -1.8238    0.0002   -0.1000    3.4978 236.06 236.1 145.5  9     0.0000    0.0500
END_PHASE
END_NLLOC

NLLOC "x" "ABORTED" "NoPicks"
END_NLLOC
"#;

    #[test]
    fn parse() {
        let ev = parse_hyp(HYP).unwrap();
        assert_eq!(ev.len(), 2);
        let e = &ev[0];
        assert_eq!(
            (e.status.as_str(), e.file_root.as_str()),
            ("LOCATED", "./loc/out")
        );
        assert_eq!(e.get("HYPOCENTER.x"), Some(1.07812));
        assert_eq!(e.get("HYPOCENTER.ix"), Some(-1.0));
        assert_eq!(e.get("QUALITY.Mamp"), Some(-9.9));
        assert_eq!(e.get("QUALITY.Nphs"), Some(12.0));
        assert_eq!(e.get("GEOGRAPHIC.Lat"), Some(35.017545));
        assert_eq!(e.get("SEARCH.nEvaluated"), Some(20004.0));
        assert_eq!(e.get("QML_OriginQuality.minDist"), Some(3.49784));
        assert_eq!(e.get("QML_OriginQuality.gtLevel"), None);
        assert!((e.origin_time - (1_577_836_800.0 + 3.008059)).abs() < 1e-6);
        assert_eq!(
            e.text[1],
            ("SIGNATURE".to_string(), "aseis   obs:./obs.nll".to_string())
        );
        let tr = e.text.iter().find(|t| t.0 == "TRANSFORM").unwrap();
        assert!(crate::MapProjection::from_transform(&tr.1).is_ok());
        assert_eq!(e.phases.len(), 1);
        let (a, v) = &e.phases[0];
        assert_eq!((a.station.as_str(), a.phase.as_str()), ("STA6", "P"));
        assert!((a.epoch() - (1_577_836_800.0 + 4.2636)).abs() < 1e-9);
        assert_eq!(v.len(), PHASE_VALUES.len());
        assert_eq!((v[0], v[10], v[12]), (1.2541, 9.0, 0.05));
        assert_eq!(ev[1].status, "ABORTED");
        assert!(ev[1].origin_time.is_nan());
        for bad in [
            "NLLOC \"a\"\nNLLOC \"b\"\n",
            "NLLOC \"a\"\n",
            "NLLOC \"a\"\nPHASE\nSTA ? ? ? P ? 20200101 0000 1.0 GAU 0.1 -1 -1 -1 1\nEND_NLLOC",
            "NLLOC \"a\"\nPHASE\nSTA ? ? ? P ? 2020 0000 1.0 GAU 0.1 -1 -1 -1 1 > 1\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 13 01 00 00 1.0\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 x 01 00 00 1.0\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 1 01 00 00 x\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 1 01 9223372036854775807 00 1.0\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 1 01 00 60 1.0\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 1 01 00 00 nan\nEND_NLLOC",
            "NLLOC \"a\"\nGEOGRAPHIC OT 2020 1 01 00 00 -1\nEND_NLLOC",
        ] {
            assert!(parse_hyp(bad).is_err(), "{bad}");
        }
        assert!(parse_hyp("junk\n").unwrap().is_empty());
        // extra phase values are ignored, missing ones are NaN
        let line = "STA ? ? ? P ? 20200101 0000 1.0 GAU 0.1 -1 -1 -1 1 >";
        let many = format!(
            "NLLOC \"a\"\nPHASE\n{line} {}\nEND_NLLOC\n",
            "1 ".repeat(20)
        );
        let few = format!("NLLOC \"a\"\nPHASE\n{line} 1 2\nEND_NLLOC\n");
        for (text, n_set) in [(many, PHASE_VALUES.len()), (few, 2)] {
            let v = &parse_hyp(&text).unwrap()[0].phases[0].1;
            assert_eq!(v.len(), PHASE_VALUES.len());
            assert_eq!(v.iter().filter(|x| !x.is_nan()).count(), n_set);
        }
    }

    #[test]
    fn writer_round_trip() {
        // the writer's output parses back to its values
        let geo = GridGeometry::new([3, 3, 3], [0.0; 3], [1.0; 3]).unwrap();
        let mut loc = EventLocation::failed(Status::Located, crate::Reason::None);
        loc.hypocenter = [1.0, 2.0, 3.0];
        loc.origin_time = 1_577_836_800.5;
        loc.rms = 0.25;
        loc.nphs = 1;
        let meta = HypMeta {
            file_root: "r".into(),
            public_id: "smi:x".into(),
            signature: "sig".into(),
            comment: "c".into(),
            grid: geo,
            transform: crate::MapProjection::none().transform_string(),
        };
        let picks = vec![Arrival::new("A", "P", 18262, 1.5, 0.1)];
        loc.arrivals.push(crate::LocatedArrival {
            pick: 0,
            ignored: crate::IgnoreReason::Used,
            travel_time: 1.0,
            residual: 0.0,
            weight: 1.0,
            station: [0.0; 3],
            distance: 2.0,
            azimuth: 10.0,
            ray_azimuth: f64::NAN,
            ray_dip: f64::NAN,
            ray_quality: 0,
            tt_error: 0.1,
            delay: 0.0,
        });
        let text = format_hyp(&loc, &picks, &meta, false);
        let ev = parse_hyp(&text).unwrap();
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].get("HYPOCENTER.z"), Some(3.0));
        assert_eq!(ev[0].get("QUALITY.RMS"), Some(0.25));
        assert!((ev[0].origin_time - loc.origin_time).abs() < 1e-6);
        assert_eq!(ev[0].phases[0].1[8], -1.0);
        let aborted = format_hyp(
            &EventLocation::failed(Status::NotLocated, crate::Reason::NoPicks),
            &[],
            &meta,
            false,
        );
        assert_eq!(parse_hyp(&aborted).unwrap()[0].status, "ABORTED");
    }
}
