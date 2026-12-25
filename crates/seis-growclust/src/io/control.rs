//! The control file (`*.inp`) and the parameter namelist.

use std::fmt::Write as _;

use seis_check::{CheckError, require, within};
use seis_core::text::{
    fixed::{constant, items, records},
    lines,
};

use super::fortran::{check_format, parse_int};
use crate::config::{Config, Norm, SampleType, TdifFormat};
use crate::error::{GrowClustError, Result};

/// Contents of a GrowClust control file. The algorithm parameters are in
/// `config` (the `grow_params` part keeps its defaults until a namelist is
/// applied), including `tdif_fmt`. The datum is 0 here: with station format 2
/// the driver sets it to the mean elevation of all listed stations, as the
/// original computes it.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlFile {
    /// Event list format (0-3).
    pub evlist_fmt: i64,
    /// Event list file.
    pub evlist: String,
    /// Station list format (0-2).
    pub stlist_fmt: i64,
    /// Station list file.
    pub stlist: String,
    /// Cross-correlation data format (1 = text; 0 = binary, unsupported).
    pub xcordat_fmt: i64,
    /// Cross-correlation data file.
    pub xcordat: String,
    /// Velocity model file.
    pub vzmodel: String,
    /// Output: interpolated velocity model.
    pub vzfine: String,
    /// Output: P travel-time table.
    pub tt_p: String,
    /// Output: S travel-time table.
    pub tt_s: String,
    /// Output: relocated catalog.
    pub out_cat: String,
    /// Output: cluster file (`none` to skip).
    pub out_clust: String,
    /// Output: log file.
    pub out_log: String,
    /// Output: bootstrap file (`none` to skip).
    pub out_boot: String,
    /// Algorithm parameters.
    pub config: Config,
}

/// True for the `none` placeholder of optional output files.
pub fn is_none_path(p: &str) -> bool {
    p.trim().to_ascii_lowercase().starts_with("none")
}

/// Parse a control file. Lines whose first non-blank character is `*`
/// and blank lines are skipped; the remaining 20 lines are read in order.
pub fn parse_control_file(text: &str, path: &str) -> Result<ControlFile> {
    let mut cards =
        records(text).filter(|r| !r.is_blank() && !r.line().trim_start().starts_with('*'));
    let mut next = |what: &str| {
        cards
            .next()
            .map(|r| (r.number(), r.line().trim().to_string()))
            .ok_or_else(|| GrowClustError::parse(path, 0, format!("missing line: {what}")))
    };
    fn reals(path: &str, line: (usize, String), n: usize) -> Result<Vec<f64>> {
        let t = items(&line.1);
        if t.len() < n {
            return Err(GrowClustError::parse(
                path,
                line.0,
                format!("expected {n} values"),
            ));
        }
        t[..n]
            .iter()
            .map(|s| {
                constant(s)
                    .ok_or_else(|| GrowClustError::parse(path, line.0, format!("bad number {s:?}")))
            })
            .collect()
    }
    fn ints(path: &str, line: (usize, String), n: usize) -> Result<Vec<i64>> {
        let t = items(&line.1);
        if t.len() < n {
            return Err(GrowClustError::parse(
                path,
                line.0,
                format!("expected {n} integers"),
            ));
        }
        t[..n]
            .iter()
            .map(|s| {
                parse_int(s).ok_or_else(|| {
                    GrowClustError::parse(path, line.0, format!("bad integer {s:?}"))
                })
            })
            .collect()
    }
    let evlist_fmt = ints(path, next("evlist_fmt")?, 1)?[0];
    let evlist = next("fin_evlist")?.1;
    let stlist_fmt = ints(path, next("stlist_fmt")?, 1)?[0];
    let stlist = next("fin_stlist")?.1;
    let x = ints(path, next("xcordat_fmt, tdif_fmt")?, 2)?;
    let xcordat = next("fin_xcordat")?.1;
    let vzmodel = next("fin_vzmdl")?.1;
    let vzfine = next("fout_vzfine")?.1;
    let tt_p = next("fout_pTT")?.1;
    let tt_s = next("fout_sTT")?.1;
    let l11 = reals(path, next("vpvs_factor, rayparam_min")?, 2)?;
    let l12 = reals(path, next("tt_dep0, tt_dep1, tt_ddep")?, 3)?;
    let l13 = reals(path, next("tt_del0, tt_del1, tt_ddel")?, 3)?;
    let l14 = reals(path, next("rmin, delmax, rmsmax")?, 3)?;
    let l15line = next("rpsavgmin, rmincut, ngoodmin, iponly")?;
    let l15 = reals(path, l15line.clone(), 2)?;
    let l15i = items(&l15line.1)
        .get(2..4)
        .and_then(|t| t.iter().map(|s| parse_int(s)).collect::<Option<Vec<_>>>())
        .ok_or_else(|| {
            GrowClustError::parse(path, l15line.0, "expected ngoodmin and iponly integers")
        })?;
    let l16 = ints(path, next("nboot, nbranch_min")?, 2)?;
    let out_cat = next("fout_cat")?.1;
    let out_clust = next("fout_clust")?.1;
    let out_log = next("fout_log")?.1;
    let out_boot = next("fout_boot")?.1;

    check_format("evlist_fmt", evlist_fmt, 3)?;
    check_format("stlist_fmt", stlist_fmt, 2)?;
    check_format("xcordat_fmt", x[0], 1)?;
    let tdif_fmt = TdifFormat::from_code(x[1])?;
    let iponly = l15i[1];
    within("iponly", iponly, 0, 2)?;
    require("nboot", l16[0], l16[0] >= 0, "must not be negative")?;
    let config = Config {
        vpvs_factor: l11[0],
        rayparam_min: l11[1],
        tt_dep0: l12[0],
        tt_dep1: l12[1],
        tt_ddep: l12[2],
        tt_del0: l13[0],
        tt_del1: l13[1],
        tt_ddel: l13[2],
        rmin: l14[0],
        delmax: l14[1],
        rmsmax: l14[2],
        rpsavgmin: l15[0],
        rmincut: l15[1],
        ngoodmin: l15i[0].max(0) as usize,
        p_only: iponly == 1,
        nboot: l16[0] as usize,
        nbranch_min: l16[1].max(0) as usize,
        tdif_fmt,
        ..Config::default()
    };
    Ok(ControlFile {
        evlist_fmt,
        evlist,
        stlist_fmt,
        stlist,
        xcordat_fmt: x[0],
        xcordat,
        vzmodel,
        vzfine,
        tt_p,
        tt_s,
        out_cat,
        out_clust,
        out_log,
        out_boot,
        config,
    })
}

/// Format a control file (with comment lines naming each entry).
pub fn format_control_file(c: &ControlFile) -> String {
    let k = &c.config;
    let mut s = String::from("* GrowClust control file (written by seis-growclust)\n");
    let mut put = |comment: &str, value: String| {
        let _ = writeln!(s, "* {comment}\n{value}");
    };
    put(
        "evlist_fmt (0 = evlist, 1 = phase, 2 = GrowClust, 3 = HypoInverse)",
        c.evlist_fmt.to_string(),
    );
    put("fin_evlist", c.evlist.clone());
    put(
        "stlist_fmt (0 = SEED channel, 1 = station name, 2 = with elevation)",
        c.stlist_fmt.to_string(),
    );
    put("fin_stlist", c.stlist.clone());
    put(
        "xcordat_fmt (0 = binary, 1 = text), tdif_fmt (21 = tt2-tt1, 12 = tt1-tt2)",
        format!("{} {}", c.xcordat_fmt, k.tdif_fmt.code()),
    );
    put("fin_xcordat", c.xcordat.clone());
    put("fin_vzmdl", c.vzmodel.clone());
    put("fout_vzfine", c.vzfine.clone());
    put("fout_pTT", c.tt_p.clone());
    put("fout_sTT", c.tt_s.clone());
    put(
        "vpvs_factor rayparam_min",
        format!("{:?} {:?}", k.vpvs_factor, k.rayparam_min),
    );
    put(
        "tt_dep0 tt_dep1 tt_ddep",
        format!("{:?} {:?} {:?}", k.tt_dep0, k.tt_dep1, k.tt_ddep),
    );
    put(
        "tt_del0 tt_del1 tt_ddel",
        format!("{:?} {:?} {:?}", k.tt_del0, k.tt_del1, k.tt_ddel),
    );
    put(
        "rmin delmax rmsmax",
        format!("{:?} {:?} {:?}", k.rmin, k.delmax, k.rmsmax),
    );
    put(
        "rpsavgmin rmincut ngoodmin iponly",
        format!(
            "{:?} {:?} {} {}",
            k.rpsavgmin,
            k.rmincut,
            k.ngoodmin,
            u8::from(k.p_only)
        ),
    );
    put(
        "nboot nbranch_min",
        format!("{} {}", k.nboot, k.nbranch_min),
    );
    put("fout_cat", c.out_cat.clone());
    put("fout_clust", c.out_clust.clone());
    put("fout_log", c.out_log.clone());
    put("fout_boot", c.out_boot.clone());
    s
}

/// Apply the `&growclust_params` namelist in `text` to `config` (only the
/// variables present change).
pub fn apply_namelist(text: &str, config: &mut Config, path: &str) -> Result<()> {
    // Drop comments, then find the group.
    let body: String = lines(text)
        .map(|l| l.split('!').next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let lower = body.to_ascii_lowercase();
    let start = ["&growclust_params", "$growclust_params"]
        .iter()
        .find_map(|g| lower.find(g).map(|p| p + g.len()))
        .ok_or_else(|| {
            GrowClustError::parse(path, 0, "namelist group &growclust_params not found")
        })?;
    let rest = &body[start..];
    let end = rest
        .find('/')
        .or_else(|| rest.to_ascii_lowercase().find("&end"))
        .or_else(|| rest.to_ascii_lowercase().find("$end"))
        .ok_or_else(|| GrowClustError::parse(path, 0, "namelist is not terminated by '/'"))?;
    let spaced = rest[..end].replace('=', " = ");
    let toks = items(&spaced);
    let mut k = 0;
    while k < toks.len() {
        if toks.get(k + 1) != Some(&"=") || k + 2 >= toks.len() {
            return Err(GrowClustError::parse(
                path,
                0,
                format!("expected `name = value` near {:?}", toks[k]),
            ));
        }
        let name = toks[k].to_ascii_lowercase();
        let val = toks[k + 2];
        k += 3;
        let real = |n: &'static str| {
            constant(val)
                .ok_or_else(|| GrowClustError::param(n, format!("must be a number, got {val:?}")))
        };
        let int = |n: &'static str| {
            parse_int(val)
                .ok_or_else(|| GrowClustError::param(n, format!("must be an integer, got {val:?}")))
        };
        match name.as_str() {
            "distmax" => config.distmax = real("distmax")?,
            "distmax2" => config.distmax2 = real("distmax2")?,
            "nclustshiftmin" => config.nclustshiftmin = int("nclustshiftmin")?.max(0) as usize,
            "hshiftmax" => config.hshiftmax = real("hshiftmax")?,
            "vshiftmax" => config.vshiftmax = real("vshiftmax")?,
            "rmedmax" => config.rmedmax = real("rmedmax")?,
            "boxwid" => config.boxwid = real("boxwid")?,
            "nit" => {
                let n = int("nit")?;
                config.nit = usize::try_from(n)
                    .map_err(|_| CheckError::value("nit", "must not be negative").got(n))?;
            }
            "irelonorm" => config.norm = Norm::from_code(int("irelonorm")?)?,
            "tdifmax" => config.tdifmax = real("tdifmax")?,
            "iseed" => config.seed = int("iseed")? as u64,
            "rms_nan" => config.rms_nan = real("rms_nan")?,
            "mad_nan" => config.mad_nan = real("MAD_nan")?,
            "se_nan" => config.se_nan = real("SE_nan")?,
            "samp_type" => config.samp_type = SampleType::from_code(int("samp_type")?)?,
            "vzmodel_type" => {
                let code = int("vzmodel_type")?;
                let rule = "must be 1 or 3, a model by depth (not 2, by radius)";
                require("vzmodel_type", code, matches!(code, 1 | 3), rule)?;
            }
            other => {
                return Err(GrowClustError::parse(
                    path,
                    0,
                    format!("unknown namelist variable {other:?}"),
                ));
            }
        }
    }
    Ok(())
}

/// Format the `&growclust_params` namelist of `config`.
pub fn format_namelist(c: &Config) -> String {
    format!(
        "&growclust_params\n  distmax = {:?},\n  distmax2 = {:?},\n  nclustshiftmin = {},\n  hshiftmax = {:?},\n  \
         vshiftmax = {:?},\n  rmedmax = {:?},\n  boxwid = {:?},\n  nit = {},\n  irelonorm = {},\n  tdifmax = {:?},\n  \
         iseed = {},\n  rms_nan = {:?},\n  MAD_nan = {:?},\n  SE_nan = {:?},\n  samp_type = {}\n/\n",
        c.distmax,
        c.distmax2,
        c.nclustshiftmin,
        c.hshiftmax,
        c.vshiftmax,
        c.rmedmax,
        c.boxwid,
        c.nit,
        c.norm.code(),
        c.tdifmax,
        c.seed as i64,
        c.rms_nan,
        c.mad_nan,
        c.se_nan,
        c.samp_type.code(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> String {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/small/small.inp");
        std::fs::read_to_string(p).unwrap()
    }

    #[test]
    fn reads_the_example_control_file() {
        let c = parse_control_file(&example(), "small.inp").unwrap();
        assert_eq!(c.evlist_fmt, 1);
        assert_eq!(c.evlist, "IN/evlist.txt");
        assert_eq!(
            (c.xcordat_fmt, c.config.tdif_fmt),
            (1, TdifFormat::T1MinusT2)
        );
        assert_eq!(c.tt_s, "TT/tt.sg");
        assert_eq!(c.out_boot, "OUT/out.growclust_boot");
        assert_eq!(c.config, Config::default());
        assert!(!is_none_path(&c.out_clust));
        assert!(is_none_path(" NONE"));
    }

    #[test]
    fn control_file_round_trip() {
        let mut c = parse_control_file(&example(), "x").unwrap();
        c.stlist_fmt = 2;
        c.config.p_only = true;
        c.config.nboot = 7;
        c.config.tdif_fmt = TdifFormat::T2MinusT1;
        let back = parse_control_file(&format_control_file(&c), "x").unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn control_file_errors() {
        let good = parse_control_file(&example(), "x").unwrap();
        let text = format_control_file(&good);
        let lines: Vec<&str> = text.lines().collect();
        // replace the k-th data line
        let with = |k: usize, v: &str| {
            let mut n = 0;
            let mut out = Vec::new();
            for l in &lines {
                if l.starts_with('*') {
                    out.push(l.to_string());
                } else {
                    out.push(if n == k { v.to_string() } else { l.to_string() });
                    n += 1;
                }
            }
            out.join("\n")
        };
        for (k, v) in [
            (0, "5"),
            (0, "x"),
            (2, "3"),
            (4, "2 12"),
            (4, "1 13"),
            (4, "1"),
            (10, "1.7"),
            (10, "1.7 abc"),
            (14, "0 0 0 3"),
            (14, "0 0 0"),
            (15, "-1 1"),
        ] {
            assert!(parse_control_file(&with(k, v), "x").is_err(), "{k} {v}");
        }
        assert!(parse_control_file("1\nev.txt\n", "x").is_err());
    }

    #[test]
    fn namelist_round_trip_and_overrides() {
        let c = Config {
            distmax: 5.5,
            nit: 20,
            norm: Norm::RobustL2,
            seed: 42,
            samp_type: SampleType::PerPair,
            mad_nan: -9.0,
            ..Config::default()
        };
        let mut back = Config::default();
        apply_namelist(&format_namelist(&c), &mut back, "x").unwrap();
        assert_eq!(back, c);

        let mut d = Config::default();
        apply_namelist(
            " ! comment\n$GROWCLUST_PARAMS  Boxwid=2.0d0, nit = 10 ! trailing\n $end",
            &mut d,
            "x",
        )
        .unwrap();
        assert_eq!((d.boxwid, d.nit), (2.0, 10));
        // Codes 1 and 3 both mean a model by depth, the only kind.
        for code in [1, 3] {
            let mut same = Config::default();
            let text = format!("&growclust_params vzmodel_type = {code} /");
            apply_namelist(&text, &mut same, "x").unwrap();
            assert_eq!(same, Config::default());
        }
        for bad in [
            "&other x=1 /",
            "&growclust_params nit = 3",
            "&growclust_params nit 3 /",
            "&growclust_params nit = /",
            "&growclust_params nit = 1.5 /",
            "&growclust_params nit = -1 /",
            "&growclust_params boxwid = x /",
            "&growclust_params foo = 1 /",
            "&growclust_params irelonorm = 4 /",
            "&growclust_params vzmodel_type = 2 /",
            "&growclust_params vzmodel_type = 4 /",
        ] {
            assert!(
                apply_namelist(bad, &mut Config::default(), "x").is_err(),
                "{bad}"
            );
        }
    }
}
