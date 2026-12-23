//! The control files ph2dt.inp and hypoDD.inp (version 2), as documented
//! in appendices A.3.1 and B.3.1 of the user guide.
//!
//! Lines starting with `*` are comments. Blank lines are skipped, and a
//! file name shorter than two characters (for example `-`) means "not
//! given", which lets a writer mark absent files without blank lines.

use std::fmt::Write as _;

use crate::cluster::DataTypes;
use crate::error::{Error, Result};
use crate::io::{float, num};
use crate::ph2dt::Ph2dtConfig;
use crate::relocate::{HypoddConfig, IterationSet, PhaseSelection, Solver, StartLocations};
use crate::velocity::LayeredModel;

/// Non-comment, non-blank lines with their 1-based line numbers.
fn content_lines(text: &str) -> Vec<(usize, &str)> {
    seis_core::text::lines(text)
        .enumerate()
        .filter(|(_, l)| !l.trim_start().starts_with('*') && !l.trim().is_empty())
        .map(|(k, l)| (k + 1, l.trim()))
        .collect()
}

struct Lines<'a> {
    file: &'static str,
    lines: Vec<(usize, &'a str)>,
    pos: usize,
}

impl<'a> Lines<'a> {
    fn next(&mut self, what: &str) -> Result<(usize, &'a str)> {
        let l = self
            .lines
            .get(self.pos)
            .copied()
            .ok_or_else(|| Error::parse(self.file, 0, format!("file ends before {what}")))?;
        self.pos += 1;
        Ok(l)
    }

    fn fields(&mut self, what: &str, n: usize) -> Result<(usize, Vec<&'a str>)> {
        let (ln, l) = self.next(what)?;
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < n {
            return Err(Error::parse(
                self.file,
                ln,
                format!("{what}: expected {n} values"),
            ));
        }
        Ok((ln, f))
    }

    fn file_name(&mut self, what: &str) -> Result<Option<String>> {
        let (_, l) = self.next(what)?;
        Ok(if l.len() < 2 {
            None
        } else {
            Some(l.to_string())
        })
    }
}

/// Content of ph2dt.inp.
#[derive(Clone, Debug, PartialEq)]
pub struct Ph2dtControl {
    /// Station file.
    pub station_file: String,
    /// Phase file.
    pub phase_file: String,
    /// Parameters.
    pub config: Ph2dtConfig,
}

/// Read ph2dt.inp.
pub fn parse_ph2dt_inp(text: &str) -> Result<Ph2dtControl> {
    const F: &str = "ph2dt.inp";
    let mut l = Lines {
        file: F,
        lines: content_lines(text),
        pos: 0,
    };
    let station_file = l.next("the station file")?.1.to_string();
    let phase_file = l.next("the phase file")?.1.to_string();
    let (ln, f) = l.fields("MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS", 7)?;
    let config = Ph2dtConfig {
        min_weight: float(F, ln, f[0], "MINWGHT")?,
        max_dist: float(F, ln, f[1], "MAXDIST")?,
        max_sep: float(F, ln, f[2], "MAXSEP")?,
        max_ngh: num(F, ln, f[3], "MAXNGH")?,
        min_lnk: num(F, ln, f[4], "MINLNK")?,
        min_obs: num(F, ln, f[5], "MINOBS")?,
        max_obs: num(F, ln, f[6], "MAXOBS")?,
    };
    Ok(Ph2dtControl {
        station_file,
        phase_file,
        config,
    })
}

/// Farther (km) than any two points of the Earth: ph2dt.inp's "no limit".
const NO_LIMIT: f64 = 99999.0;

/// Write ph2dt.inp.
pub fn format_ph2dt_inp(c: &Ph2dtControl) -> String {
    let p = &c.config;
    format!(
        "* ph2dt.inp\n* station file:\n{}\n* phase file:\n{}\n* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n{} {} {} {} {} {} {}\n",
        c.station_file,
        c.phase_file,
        p.min_weight,
        p.max_dist.min(NO_LIMIT),
        p.max_sep.min(NO_LIMIT),
        p.max_ngh,
        p.min_lnk,
        p.min_obs,
        p.max_obs
    )
}

/// File names of hypoDD.inp (`None` = not given).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HypoddFiles {
    /// Cross-correlation differential times (dt.cc).
    pub dt_cc: Option<String>,
    /// Catalog differential times (dt.ct).
    pub dt_ct: Option<String>,
    /// Initial hypocenters (event.dat).
    pub events: Option<String>,
    /// Stations (station.dat).
    pub stations: Option<String>,
    /// Initial locations output (hypoDD.loc).
    pub loc: Option<String>,
    /// Relocations output (hypoDD.reloc).
    pub reloc: Option<String>,
    /// Station residual output (hypoDD.sta).
    pub sta: Option<String>,
    /// Data residual output (hypoDD.res).
    pub res: Option<String>,
    /// Takeoff angle output (hypoDD.src).
    pub src: Option<String>,
}

/// Content of hypoDD.inp.
#[derive(Clone, Debug, PartialEq)]
pub struct HypoddControl {
    /// File names.
    pub files: HypoddFiles,
    /// Control parameters.
    pub config: HypoddConfig,
}

/// Values of a model line, up to a `-9` terminator if present.
fn model_values(file: &'static str, ln: usize, line: &str, what: &str) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for f in line.split_whitespace() {
        let v = float(file, ln, f, what)?;
        if v == -9.0 {
            break;
        }
        out.push(v);
    }
    Ok(out)
}

/// Read hypoDD.inp in the version 2 format (first line `hypoDD_2`).
/// Velocity models IMOD 0 and 1 are supported.
pub fn parse_hypodd_inp(text: &str) -> Result<HypoddControl> {
    const F: &str = "hypoDD.inp";
    let first = seis_core::text::lines(text).next().unwrap_or("").trim();
    if !first.starts_with("hypoDD_2") {
        return Err(Error::parse(
            F,
            1,
            "only the version 2 format (first line 'hypoDD_2') is supported",
        ));
    }
    let mut l = Lines {
        file: F,
        lines: content_lines(text).into_iter().skip(1).collect(),
        pos: 0,
    };
    let files = HypoddFiles {
        dt_cc: l.file_name("the dt.cc file")?,
        dt_ct: l.file_name("the dt.ct file")?,
        events: l.file_name("the event file")?,
        stations: l.file_name("the station file")?,
        loc: l.file_name("the .loc file")?,
        reloc: l.file_name("the .reloc file")?,
        sta: l.file_name("the .sta file")?,
        res: l.file_name("the .res file")?,
        src: l.file_name("the .src file")?,
    };
    let (ln, f) = l.fields("IDAT IPHA DIST", 3)?;
    let data = DataTypes::from_code(num(F, ln, f[0], "IDAT")?)
        .ok_or_else(|| Error::parse(F, ln, "IDAT must be 1, 2 or 3"))?;
    let phases = PhaseSelection::from_code(num(F, ln, f[1], "IPHA")?)
        .ok_or_else(|| Error::parse(F, ln, "IPHA must be 1, 2 or 3"))?;
    let max_dist = float(F, ln, f[2], "DIST")?;
    let max_dist = if max_dist < 0.0 {
        f64::INFINITY
    } else {
        max_dist
    };
    let (ln, f) = l.fields("OBSCC OBSCT MINDS MAXDS MAXGAP", 5)?;
    let count = |s: &str, what: &str| -> Result<usize> {
        let v: f64 = float(F, ln, s, what)?;
        Ok(if v > 0.0 { v.round() as usize } else { 0 })
    };
    let (obs_cc, obs_ct) = (count(f[0], "OBSCC")?, count(f[1], "OBSCT")?);
    let min_obs = match data {
        DataTypes::Cross => obs_cc,
        DataTypes::Catalog => obs_ct,
        DataTypes::Both => obs_cc.saturating_add(obs_ct),
    };
    let min_ds = float(F, ln, f[2], "MINDS")?.max(0.0);
    let max_ds = from_nines(float(F, ln, f[3], "MAXDS")?);
    let max_gap = from_nines(float(F, ln, f[4], "MAXGAP")?);
    let (ln, f) = l.fields("ISTART ISOLV IAQ NSET", 4)?;
    let start = StartLocations::from_code(num(F, ln, f[0], "ISTART")?)
        .ok_or_else(|| Error::parse(F, ln, "ISTART must be 1 or 2"))?;
    let solver = Solver::from_code(num(F, ln, f[1], "ISOLV")?)
        .ok_or_else(|| Error::parse(F, ln, "ISOLV must be 1 or 2"))?;
    let remove_airquakes = num::<i64>(F, ln, f[2], "IAQ")? == 1;
    let nset: usize = num(F, ln, f[3], "NSET")?;
    // No capacity reserved: NSET comes from the file.
    let mut iterations = Vec::new();
    for _ in 0..nset {
        let (ln, f) = l.fields("NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP", 10)?;
        let v: Vec<f64> = f[1..10]
            .iter()
            .map(|s| float(F, ln, s, "iteration parameter"))
            .collect::<Result<_>>()?;
        iterations.push(IterationSet {
            niter: num(F, ln, f[0], "NITER")?,
            wt_ccp: v[0],
            wt_ccs: v[1],
            wr_cc: from_nines(v[2]),
            wd_cc: from_nines(v[3]),
            wt_ctp: v[4],
            wt_cts: v[5],
            wr_ct: from_nines(v[6]),
            wd_ct: from_nines(v[7]),
            damp: v[8],
        });
    }
    let (ln, f) = l.fields("IMOD", 1)?;
    let model = match num::<i64>(F, ln, f[0], "IMOD")? {
        0 => {
            let (ln, f) = l.fields("NLAY RATIO", 2)?;
            let nlay: usize = num(F, ln, f[0], "NLAY")?;
            let ratio = float(F, ln, f[1], "RATIO")?;
            let (ln, line) = l.next("TOP")?;
            let top = model_values(F, ln, line, "TOP")?;
            let (ln, line) = l.next("VEL")?;
            let vel = model_values(F, ln, line, "VEL")?;
            if top.len() < nlay || vel.len() < nlay {
                return Err(Error::parse(
                    F,
                    ln,
                    format!(
                        "NLAY = {nlay} but {} tops and {} velocities",
                        top.len(),
                        vel.len()
                    ),
                ));
            }
            LayeredModel::with_ratio(&top[..nlay], &vel[..nlay], ratio)?
        }
        1 => {
            let (ln, line) = l.next("TOP")?;
            let top = model_values(F, ln, line, "TOP")?;
            let (ln, line) = l.next("VELP")?;
            let vel = model_values(F, ln, line, "VELP")?;
            let (ln, line) = l.next("RAT")?;
            let rat = model_values(F, ln, line, "RAT")?;
            LayeredModel::new(&top, &vel, &rat)?
        }
        m => {
            return Err(Error::parse(
                F,
                ln,
                format!("IMOD {m} is not supported (only 0 and 1)"),
            ));
        }
    };
    let cluster = match l.lines.get(l.pos) {
        Some(_) => {
            let (ln, f) = l.fields("CID", 1)?;
            num(F, ln, f[0], "CID")?
        }
        None => 0,
    };
    let mut event_ids = Vec::new();
    while l.pos < l.lines.len() {
        let (ln, line) = l.next("ID")?;
        for f in line.split_whitespace() {
            event_ids.push(num(F, ln, f, "event id")?);
        }
    }
    Ok(HypoddControl {
        files,
        config: HypoddConfig {
            data,
            phases,
            max_dist,
            min_obs,
            min_ds,
            max_ds,
            max_gap,
            start,
            solver,
            remove_airquakes,
            iterations,
            model,
            cluster,
            event_ids,
        },
    })
}

/// The limit `x` of a control file, where one that is not positive is off.
fn from_nines(x: f64) -> f64 {
    if x > 0.0 { x } else { f64::INFINITY }
}

/// The limit `x` as a control file gives it: -9 for none (the original
/// reads other negative values, e.g. -0.009, as limits).
fn nines(x: f64) -> f64 {
    if x > 0.0 && x < f64::INFINITY {
        x
    } else {
        -9.0
    }
}

/// Write hypoDD.inp in the version 2 format (velocity model as IMOD 1).
pub fn format_hypodd_inp(c: &HypoddControl) -> String {
    let name = |f: &Option<String>| f.clone().unwrap_or_else(|| "-".to_string());
    let p = &c.config;
    let mut s = String::from("hypoDD_2\n* hypoDD.inp\n");
    for (label, f) in [
        ("cross-correlation differential times", &c.files.dt_cc),
        ("catalog differential times", &c.files.dt_ct),
        ("events", &c.files.events),
        ("stations", &c.files.stations),
        ("initial locations", &c.files.loc),
        ("relocations", &c.files.reloc),
        ("station residuals", &c.files.sta),
        ("data residuals", &c.files.res),
        ("takeoff angles", &c.files.src),
    ] {
        let _ = writeln!(s, "* {label}:\n{}", name(f));
    }
    let _ = writeln!(
        s,
        "* IDAT IPHA DIST\n{} {} {}",
        p.data.code(),
        p.phases.code(),
        // (0 is a limit: no station)
        if p.max_dist == 0.0 {
            0.0
        } else {
            nines(p.max_dist)
        }
    );
    // (with both kinds of data the original adds them)
    let (obs_cc, obs_ct) = match p.data {
        DataTypes::Cross => (p.min_obs, 0),
        DataTypes::Catalog | DataTypes::Both => (0, p.min_obs),
    };
    let _ = writeln!(
        s,
        "* OBSCC OBSCT MINDS MAXDS MAXGAP\n{obs_cc} {obs_ct} {} {} {}",
        nines(p.min_ds),
        nines(p.max_ds),
        nines(p.max_gap)
    );
    let _ = writeln!(
        s,
        "* ISTART ISOLV IAQ NSET\n{} {} {} {}",
        p.start.code(),
        p.solver.code(),
        i64::from(p.remove_airquakes),
        p.iterations.len()
    );
    s.push_str("* NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP\n");
    for it in &p.iterations {
        let _ = writeln!(
            s,
            "{} {} {} {} {} {} {} {} {} {}",
            it.niter,
            it.wt_ccp,
            it.wt_ccs,
            nines(it.wr_cc),
            nines(it.wd_cc),
            it.wt_ctp,
            it.wt_cts,
            nines(it.wr_ct),
            nines(it.wd_ct),
            it.damp
        );
    }
    let join = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let ratio: Vec<f64> = p
        .model
        .vp()
        .iter()
        .zip(p.model.vs())
        .map(|(a, b)| a / b)
        .collect();
    let _ = writeln!(
        s,
        "* IMOD\n1\n* TOP\n{} -9\n* VELP\n{} -9\n* RAT\n{} -9",
        join(p.model.top()),
        join(p.model.vp()),
        join(&ratio)
    );
    let _ = writeln!(s, "* CID\n{}\n* ID", p.cluster);
    for chunk in p.event_ids.chunks(8) {
        let _ = writeln!(
            s,
            "{}",
            chunk
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = "hypoDD_2
* comment
dt.cc
dt.ct
event.sel
station.sel
hypoDD.loc
hypoDD.reloc
hypoDD.sta
hypoDD.res
-
    3     3      120
     0     8        -999     -999    -999
    2        1     1     2
  1      0.01   0.005  -999  -999  1.00   0.5    20   -999  20  ctcc
  3      1      0.5      6     3   1.00   0.5    10     3   20
1
0.00 0.25 1.50 -9
1.42 3.24 4.82 -9
1.73 1.73 1.75 -9
*
    1
* ID
38542 38520
45165
";

    #[test]
    fn hypodd_inp_round_trip() {
        let c = parse_hypodd_inp(EXAMPLE).unwrap();
        assert_eq!(c.files.dt_cc.as_deref(), Some("dt.cc"));
        assert_eq!(c.files.src, None);
        let p = &c.config;
        assert_eq!(p.data, DataTypes::Both);
        assert_eq!(p.min_obs, 8);
        assert_eq!(p.solver, Solver::Svd);
        assert!(p.remove_airquakes);
        assert_eq!(p.iterations.len(), 2);
        assert_eq!(p.iterations[0].wr_ct, 20.0);
        assert_eq!(
            (p.min_ds, p.max_ds, p.max_gap),
            (0.0, f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(p.iterations[0].wr_cc, f64::INFINITY);
        assert_eq!(p.iterations[1].niter, 3);
        assert_eq!(p.model.top(), &[0.0, 0.25, 1.5]);
        assert_eq!(p.cluster, 1);
        assert_eq!(p.event_ids, vec![38542, 38520, 45165]);
        let again = parse_hypodd_inp(&format_hypodd_inp(&c)).unwrap();
        assert_eq!(again.files, c.files);
        assert_eq!(again.config.iterations, c.config.iterations);
        assert_eq!(again.config.event_ids, c.config.event_ids);
        assert_eq!(again.config.max_ds, f64::INFINITY);
        assert_eq!(again.config.model.top(), c.config.model.top());
        for (a, b) in again.config.model.vs().iter().zip(c.config.model.vs()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    /// The threshold of links is that of the data used, or the sum of both.
    #[test]
    fn min_obs_is_of_the_data_used() {
        for (idat, min_obs, written) in [(1, 3, "3 0"), (2, 8, "0 8"), (3, 11, "0 11")] {
            let text = EXAMPLE
                .replace("    3     3 ", &format!("    {idat}     3 "))
                .replace("     0     8 ", "     3     8 ");
            let c = parse_hypodd_inp(&text).unwrap();
            assert_eq!(c.config.min_obs, min_obs);
            let text = format_hypodd_inp(&c);
            assert!(text.contains(&format!("MAXGAP\n{written} ")), "{text}");
            assert_eq!(parse_hypodd_inp(&text).unwrap().config.min_obs, min_obs);
        }
    }

    /// Lines end at `\n`, `\r\n` or a lone `\r`.
    #[test]
    fn line_endings() {
        let want = format_hypodd_inp(&parse_hypodd_inp(EXAMPLE).unwrap());
        let ph2dt = "* c\nstation.dat\nEl16.pha\n0 120 10 10 8 1 100\n";
        let stations = "AAA 38.0 -122.0\nBBB 38.1 -122.1\n";
        for end in ["\r\n", "\r"] {
            let c = parse_hypodd_inp(&EXAMPLE.replace('\n', end)).unwrap();
            assert_eq!(format_hypodd_inp(&c), want);
            assert_eq!(
                parse_ph2dt_inp(&ph2dt.replace('\n', end)).unwrap(),
                parse_ph2dt_inp(ph2dt).unwrap()
            );
            let s = crate::io::parse_stations(&stations.replace('\n', end)).unwrap();
            assert_eq!(s.code, ["AAA", "BBB"]);
        }
    }

    #[test]
    fn hypodd_inp_imod0_and_errors() {
        let imod0 = EXAMPLE.replace(
            "1\n0.00 0.25 1.50 -9\n1.42 3.24 4.82 -9\n1.73 1.73 1.75 -9\n",
            "0\n3 1.73\n0.0 1.0 3.0\n3.77 4.64 5.34\n",
        );
        let c = parse_hypodd_inp(&imod0).unwrap();
        assert_eq!(c.config.model.vp(), &[3.77, 4.64, 5.34]);
        let short = EXAMPLE.replace(
            "1\n0.00 0.25 1.50 -9\n1.42 3.24 4.82 -9\n1.73 1.73 1.75 -9\n",
            "0\n4 1.73\n0.0 1.0 3.0\n3.77 4.64 5.34\n",
        );
        assert!(parse_hypodd_inp(&short).is_err());
        let imod9 = EXAMPLE.replace("\n1\n0.00", "\n9\n0.00");
        assert!(parse_hypodd_inp(&imod9).is_err());
        assert!(parse_hypodd_inp(&EXAMPLE.replace("hypoDD_2", "* v1")).is_err());
        assert!(
            parse_hypodd_inp(&EXAMPLE.replace("    3     3      120", "    4     3      120"))
                .is_err()
        );
        assert!(
            parse_hypodd_inp(&EXAMPLE.replace("    3     3      120", "    3     5      120"))
                .is_err()
        );
        assert!(
            parse_hypodd_inp(
                &EXAMPLE.replace("    2        1     1     2", "    3        1     1     2")
            )
            .is_err()
        );
        assert!(
            parse_hypodd_inp(
                &EXAMPLE.replace("    2        1     1     2", "    2        3     1     2")
            )
            .is_err()
        );
        assert!(
            parse_hypodd_inp(
                &EXAMPLE.replace("    2        1     1     2", "    2        1     1     3")
            )
            .is_err()
        );
        assert!(parse_hypodd_inp("hypoDD_2\ndt.cc\n").is_err());
        // A huge NSET fails on the missing lines, without reserving memory.
        assert!(
            parse_hypodd_inp(&EXAMPLE.replace(
                "    2        1     1     2",
                "    2        1     1     18446744073709551615"
            ))
            .is_err()
        );
        assert!(parse_hypodd_inp(&EXAMPLE.replace("45165", "x")).is_err());
        // Without CID and ID lines.
        let cut = &EXAMPLE[..EXAMPLE.find("*\n    1").unwrap()];
        let c = parse_hypodd_inp(cut).unwrap();
        assert_eq!(c.config.cluster, 0);
        assert!(c.config.event_ids.is_empty());
    }

    #[test]
    fn ph2dt_inp_round_trip() {
        let text = "* ph2dt.inp\nstation.dat\n* phases\nEl16.pha\n*MINWGHT\n   0      120     10     10     8      1     100\n";
        let c = parse_ph2dt_inp(text).unwrap();
        assert_eq!(c.station_file, "station.dat");
        assert_eq!(c.config.max_obs, 100);
        assert_eq!(parse_ph2dt_inp(&format_ph2dt_inp(&c)).unwrap(), c);
        assert!(parse_ph2dt_inp("a\nb\n1 2 3\n").is_err());
        assert!(parse_ph2dt_inp("a\nb\n1 2 3 x 5 6 7\n").is_err());
        assert!(parse_ph2dt_inp("a\n").is_err());
    }
}
