//! Differential tests of the location against the original NLLoc. The
//! main comparisons read the travel-time grids written by the original
//! Grid2Time, so they test the location alone; `*_own_grids` tests locate
//! with grids from this crate's default eikonal solver (fast marching).
//! Skipped unless `SEIS_BIN_DIR` is set (see `common`).

mod common;

use std::path::PathBuf;

use common::*;
use seis_nonlinloc::control::Control as Ctl;
use seis_nonlinloc::hyp::{HypMeta, format_hyp, parse_hyp, value};
use seis_nonlinloc::io::{read_scatter, read_time_grid};
use seis_nonlinloc::{
    EventLocation, Events, ModelGridType, ObsOptions, Observations, Projection, Solver, Station,
    TimeGrid, TimeGridOptions, TravelTimeGrid, WaveType, grid2time, locate_events, parse_nlloc_obs,
    vel2grid,
};

const TRANS: &str = "AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0";
/// A rotated transverse Mercator frame (Krueger's series, PORTING).
const TRANS_MERC: &str = "TRANS_MERC WGS-84 35 -118 20";
/// 2020-01-01T00:00:00 (the picks' day) in seconds since 1970.
const DAY: f64 = 1_577_836_800.0;

/// A station delay: label, phase and seconds (`LOCDELAY`).
type Delay = (&'static str, &'static str, f64);

/// Synthetic picks for two events from the reference grids, with small
/// deterministic errors and one outlier, late by their station's delay.
fn obs_text(grids: &[TimeGrid], delays: &[Delay]) -> String {
    let events = [([1.0, 2.0, 5.0], 3.0), ([-4.0, -3.0, 8.0], 123.0)];
    let mut s = String::new();
    for (e, (h, ot)) in events.iter().enumerate() {
        for (k, g) in grids.iter().enumerate() {
            let t = g.view().travel_time(h[0], h[1], h[2]).unwrap();
            let noise = [0.03, -0.02, 0.0, 0.025, -0.03, 0.01][k % 6];
            let outlier = if e == 0 && g.station.label == "STA5" && g.phase == "P" {
                0.6
            } else {
                0.0
            };
            let delay = delays
                .iter()
                .find(|d| d.0 == g.station.label && d.1 == g.phase)
                .map_or(0.0, |d| d.2);
            let abs = ot + t + noise + outlier + delay;
            let (mm, ss) = ((abs / 60.0).floor(), abs - 60.0 * (abs / 60.0).floor());
            let err = if g.phase == "P" { 0.05 } else { 0.1 };
            s += &format!(
                "{} ? HHZ ? {} ? 20200101 00{:02} {:07.4} GAU {:.3e} -1.00e+00 -1.00e+00 -1.00e+00 1.0\n",
                g.station.label, g.phase, mm as i64, ss, err
            );
        }
        s += "\n";
    }
    s
}

/// A run of the original programs: control file, grids, picks and the
/// per-event hyp files.
struct Reference {
    dir: PathBuf,
    /// The `TRANS` arguments of the run.
    trans: &'static str,
    control: Ctl,
    grids: Vec<TimeGrid>,
    obs: Observations,
    hyp: Vec<String>,
    /// Per-event output file roots (`loc/out.<date>.grid0.loc`).
    roots: Vec<PathBuf>,
}

/// Run Vel2Grid, Grid2Time and NLLoc on the standard model and stations
/// with the location statements `loc` and read back their results.
fn run_reference(name: &str, vggrid: &str, gtmode: &str, loc: &[&str]) -> Option<Reference> {
    run_reference_in(TRANS, name, vggrid, gtmode, loc, &[])
}

/// [`run_reference`] in the frame of the `TRANS` arguments `trans`, with
/// station delays.
fn run_reference_in(
    trans: &'static str,
    name: &str,
    vggrid: &str,
    gtmode: &str,
    loc: &[&str],
    delays: &[Delay],
) -> Option<Reference> {
    let bin = bin_dir()?;
    let dir = workdir(name);
    let mut lines = vec![
        "LOCSIG seis",
        "LOCCOM differential test",
        "LOCFILES ./obs.nll NLLOC_OBS ./time/layer ./loc/out",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2",
        "LOCPHASEID P P p Pn Pg",
        "LOCPHASEID S S s Sn Sg",
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
    ];
    lines.extend_from_slice(loc);
    let delay_lines: Vec<String> = delays
        .iter()
        .map(|(station, phase, t)| format!("LOCDELAY {station} {phase} 1 {t}"))
        .collect();
    lines.extend(delay_lines.iter().map(String::as_str));
    let ctl = Control {
        trans: trans.into(),
        vggrid: vggrid.into(),
        layers: layers(),
        gtmode: gtmode.into(),
        stations: stations(),
        loc: lines.iter().map(|s| s.to_string()).collect(),
    };
    ctl.run_grids(&bin, &dir);
    let mut grids = Vec::new();
    for ph in ["P", "S"] {
        for st in stations() {
            let g = read_time_grid(&dir.join(format!("time/layer.{ph}.{}", st.label)), ph).unwrap();
            assert!(g.angles.is_some());
            grids.push(g);
        }
    }
    let text = obs_text(&grids, delays);
    std::fs::write(dir.join("obs.nll"), &text).unwrap();
    run(&bin, "NLLoc", &dir, "nll_P.in");
    let mut names: Vec<_> = std::fs::read_dir(dir.join("loc"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.starts_with("out.") && n.ends_with(".grid0.loc.hyp") && !n.contains(".sum."))
        .collect();
    names.sort();
    let hyp: Vec<String> = names
        .iter()
        .map(|n| std::fs::read_to_string(dir.join("loc").join(n)).unwrap())
        .collect();
    assert_eq!(hyp.len(), 2);
    // the hyp parser on the original's files: each event file and the
    // multi-event summary
    let sum = parse_hyp(&std::fs::read_to_string(dir.join("loc/out.sum.grid0.loc.hyp")).unwrap())
        .unwrap();
    assert_eq!(sum.len(), 2);
    for (h, s) in hyp.iter().zip(&sum) {
        let one = parse_hyp(h).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].get("HYPOCENTER.x"), value(h, "HYPOCENTER", "x"));
        assert_eq!(
            one[0].get("STATISTICS.CovXX"),
            value(h, "STATISTICS", "CovXX")
        );
        assert_eq!(one[0].phases.len(), phases(h).len());
        assert_eq!(one[0].status, "LOCATED");
        assert!((one[0].origin_time - DAY - ot_seconds(h)).abs() < 1e-6);
        assert_eq!(s.get("HYPOCENTER.z"), one[0].get("HYPOCENTER.z"));
        for ((a, v), (st, ph, w)) in one[0].phases.iter().zip(phases(h)) {
            assert_eq!((&a.station, &a.phase), (&st, &ph));
            assert_eq!(v, &w);
        }
    }
    let control = Ctl::parse(&std::fs::read_to_string(dir.join("nll_P.in")).unwrap()).unwrap();
    let obs = parse_nlloc_obs(&text, &ObsOptions::default()).unwrap();
    let roots = names
        .iter()
        .map(|n| dir.join("loc").join(n.trim_end_matches(".hyp")))
        .collect();
    Some(Reference {
        roots,
        dir,
        trans,
        control,
        grids,
        obs,
        hyp,
    })
}

/// Locate with the configuration parsed from the reference control file.
fn locate_with(r: &Reference, grids: &[TimeGrid], legacy: bool) -> Vec<EventLocation> {
    let mut cfg = r.control.locate_config().unwrap();
    cfg.seed = 11;
    cfg.legacy_nonlinloc = legacy;
    let cols = r.obs.picks();
    let off = r.obs.offsets();
    let views: Vec<TravelTimeGrid> = grids.iter().map(TimeGrid::view).collect();
    let ev = Events {
        offsets: off.view(),
        stream: None,
    };
    locate_events(&cols.view(), &ev, &views, &cfg).unwrap()
}

/// Phase lines of a hyp file: (station, phase, numeric fields after `>`).
fn phases(text: &str) -> Vec<(String, String, Vec<f64>)> {
    text.lines()
        .skip_while(|l| !l.starts_with("PHASE"))
        .skip(1)
        .take_while(|l| !l.starts_with("END_PHASE"))
        .map(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            let i = t.iter().position(|w| *w == ">").unwrap();
            let v = t[i + 1..]
                .iter()
                .map(|w| w.parse::<f64>().unwrap())
                .collect();
            (t[0].to_string(), t[4].to_string(), v)
        })
        .collect()
}

fn ot_seconds(text: &str) -> f64 {
    let l = text.lines().find(|l| l.starts_with("GEOGRAPHIC")).unwrap();
    let t: Vec<&str> = l.split_whitespace().collect();
    // GEOGRAPHIC OT yyyy mm dd hh mm ss ...
    t[5].parse::<f64>().unwrap() * 3600.0
        + t[6].parse::<f64>().unwrap() * 60.0
        + t[7].parse::<f64>().unwrap()
}

/// `|a - b| <= tol`, both finite.
#[track_caller]
fn close(what: &str, a: f64, b: f64, tol: f64) {
    assert!(
        a.is_finite() && b.is_finite(),
        "{what}: non-finite {a} vs {b}"
    );
    if common::measuring() {
        // re-recording the tolerances: print every difference
        eprintln!("CLOSE {what}|{}|{tol}", (a - b).abs());
        return;
    }
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tol {tol})");
}

/// Tolerances of one comparison.
struct Tol {
    /// Maximum-likelihood hypocenter (km).
    hypo: f64,
    /// Origin time (s).
    ot: f64,
    /// Relative RMS.
    rms: f64,
    /// Expectation, in standard deviations, plus `hypo`.
    expect_sd: f64,
    /// Relative variances and ellipsoid length.
    var: f64,
    /// Absolute variance (km^2) added to `var`.
    var_abs: f64,
    /// Predicted travel times and residuals (s).
    tt: f64,
    /// Ray angles (deg).
    angle: f64,
}

fn compare(name: &str, reference: &str, obs: &Observations, loc: &EventLocation, tol: &Tol) {
    let r = |tag: &str, key: &str| value(reference, tag, key).unwrap();
    for (a, key) in ["x", "y", "z"].iter().enumerate() {
        let d = (loc.hypocenter[a] - r("HYPOCENTER", key)).abs();
        eprintln!(
            "{name} ML {key}: ours {} ref {} diff {d:.4}",
            loc.hypocenter[a],
            r("HYPOCENTER", key)
        );
        close(
            &format!("{name} ML {key}"),
            loc.hypocenter[a],
            r("HYPOCENTER", key),
            tol.hypo,
        );
    }
    let ot = loc.origin_time - DAY;
    eprintln!("{name} OT diff {:.5}", (ot - ot_seconds(reference)).abs());
    close(&format!("{name} OT"), ot, ot_seconds(reference), tol.ot);
    assert_eq!(loc.nphs as f64, r("QUALITY", "Nphs"));
    let rms = r("QUALITY", "RMS");
    eprintln!("{name} RMS ours {} ref {rms}", loc.rms);
    close(&format!("{name} RMS"), loc.rms / rms, 1.0, tol.rms);
    // the hyp file prints Gap with 0 decimals, distances with 4 digits
    close(
        &format!("{name} Gap"),
        loc.gap,
        r("QUALITY", "Gap"),
        0.5 + tol.angle,
    );
    let qml = |k| r("QML_OriginQuality", k);
    close(
        &format!("{name} secAzGap"),
        loc.gap_secondary,
        qml("secAzGap"),
        0.5 + tol.angle,
    );
    for (ours, key) in [
        (loc.min_distance, qml("minDist")),
        (loc.max_distance, qml("maxDist")),
        (loc.median_distance, qml("medDist")),
    ] {
        // printed with 6 significant digits
        close(&format!("{name} dist"), ours, key, 1e-5 * key + tol.hypo);
    }
    assert_eq!(loc.used_station_count as f64, qml("usedStaCt"));
    assert_eq!(loc.associated_phase_count as f64, qml("assocPhCt"));
    let rc = [
        r("STATISTICS", "CovXX"),
        r("STATISTICS", "YY"),
        r("STATISTICS", "ZZ"),
    ];
    for (a, key) in ["ExpectX", "Y", "Z"].iter().enumerate() {
        let sd = rc[a].sqrt();
        let ours = loc.expectation[a];
        let d = (ours - r("STATISTICS", key)).abs();
        eprintln!(
            "{name} {key}: diff {d:.6} (sd {sd:.4}); var ours {} ref {}",
            loc.covariance[a][a], rc[a]
        );
        close(
            &format!("{name} {key}"),
            ours,
            r("STATISTICS", key),
            tol.expect_sd * sd + tol.hypo,
        );
        close(
            &format!("{name} var {key}"),
            loc.covariance[a][a],
            rc[a],
            tol.var * rc[a] + tol.var_abs,
        );
    }
    close(
        &format!("{name} Len3"),
        loc.ellipsoid.len3 / r("STATISTICS", "Len3"),
        1.0,
        tol.var,
    );
    let rp = phases(reference);
    assert_eq!(rp.len(), loc.arrivals.len());
    for a in &loc.arrivals {
        let p = &obs.arrivals[a.pick];
        let (_, _, v) = rp
            .iter()
            .find(|(s, ph, _)| *s == p.station && *ph == p.phase)
            .unwrap();
        let ctx = format!("{name} {} {}", p.station, p.phase);
        close(&format!("{ctx} TTpred"), a.travel_time, v[0], tol.tt);
        close(&format!("{ctx} Res"), a.residual, v[1], tol.tt);
        close(
            &format!("{ctx} Weight"),
            a.weight,
            v[2],
            0.05 + 10.0 * tol.tt,
        );
        for k in 0..3 {
            close(&format!("{ctx} station"), a.station[k], v[3 + k], 1e-3);
        }
        close(&format!("{ctx} SDist"), a.distance, v[6], 1e-4 + tol.hypo);
        let daz = (a.azimuth - v[7]).rem_euclid(360.0);
        close(
            &format!("{ctx} SAzim"),
            daz.min(360.0 - daz),
            0.0,
            0.1 + 10.0 * tol.hypo,
        );
        let draz = (a.ray_azimuth - v[8]).rem_euclid(360.0);
        close(
            &format!("{ctx} RAz"),
            draz.min(360.0 - draz),
            0.0,
            tol.angle,
        );
        close(&format!("{ctx} RDip"), a.ray_dip, v[9], tol.angle);
        close(&format!("{ctx} RQual"), a.ray_quality as f64, v[10], 1.0);
        close(&format!("{ctx} TTerr"), a.tt_error, v[12], 1e-3);
    }
}

const OCT_2D: &[&str] = &[
    "LOCSEARCH OCT 10 10 5 0.01 20000 5000 0 1",
    "LOCGRID 41 41 29 -20.0 -20.0 -2.0 1.0 1.0 1.0 PROB_DENSITY SAVE",
    "LOCMETH EDT_OT_WT 9999.0 4 -1 -1 -1 6 -1.0 1",
    "LOCGAU 0.2 0.0",
    "LOCGAU2 0.02 0.05 2.0",
];

const GRID_3D: &[&str] = &[
    "LOCSEARCH GRID 5000",
    "LOCGRID 31 31 19 -15.0 -15.0 -1.0 1.0 1.0 1.0 PROB_DENSITY SAVE",
    "LOCMETH GAU_ANALYTIC 9999.0 4 -1 -1 -1 -1 -1.0 1",
    "LOCGAU 0.15 2.0",
];

#[test]
fn octree_edt_ot_wt_2d_matches_original() {
    let Some(r) = run_reference(
        "loc2d",
        "2 101 61 0.0 0.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
        "GRID2D ANGLES_YES",
        OCT_2D,
    ) else {
        return;
    };
    let locs = locate_with(&r, &r.grids, false);
    assert_eq!(locs.len(), 2);
    // Oct-tree: the same deterministic subdivision, but float (original)
    // vs double sums can reorder near-equal cells, so the maximum
    // likelihood cell may be a neighbouring final cell (0.0625 km, two
    // cells diagonally). Expectation and covariance come from 5000 random
    // samples with different random streams: their sampling error is
    // ~1/sqrt(5000) of a standard deviation for the mean and ~2% for the
    // variances; the tolerances are 0.2 sd and 25%, about 10x the
    // run-to-run spread of the original with different seeds.
    let tol = Tol {
        hypo: 0.0625 * 1.4 * 2.0,
        ot: 0.02,
        rms: 0.05,
        expect_sd: 0.2,
        var: 0.25,
        var_abs: 0.0,
        tt: 0.02,
        angle: 2.0,
    };
    for (i, (l, h)) in locs.iter().zip(&r.hyp).enumerate() {
        // the original's scatter file: 5000 requested samples (slightly
        // fewer drawn), inside the search grid, with the expectation of
        // the hyp file
        let (pmax, sc) = read_scatter(&r.roots[i].with_extension("loc.scat")).unwrap();
        assert!(sc.nrows() > 4500 && sc.nrows() <= 5000, "{}", sc.nrows());
        assert_eq!(sc.ncols(), 4);
        assert!(pmax > 0.0 && sc.iter().all(|v| v.is_finite()));
        for (a, key) in ["ExpectX", "Y", "Z"].iter().enumerate() {
            let m = sc.column(a).mean().unwrap();
            close(
                &format!("scatter mean {key}"),
                m,
                value(h, "STATISTICS", key).unwrap(),
                1e-3,
            );
        }
        let ne = value(h, "SEARCH", "nEvaluated").unwrap();
        eprintln!(
            "event {i}: search ours {} ref nEvaluated {ne}",
            l.search.text()
        );
        compare(&format!("oct2d ev{i}"), h, &r.obs, l, &tol);
    }
    std::fs::remove_dir_all(&r.dir).unwrap();
}

/// Station delays large enough to change the order of the arrivals:
/// `EDT_OT_WT` weights each arrival's origin time by its pairs with the
/// later ones, so its solution depends on the order, which is that of the
/// times less the delays (`SortArrivalsTime` after `ApplyTimeDelays`).
/// A grid search, so that everything compared is deterministic.
#[test]
fn delays_that_reorder_arrivals_match_original() {
    let delays = [
        ("STA1", "P", 4.0),
        ("STA3", "P", -1.5),
        ("STA4", "S", -4.0),
        ("STA6", "P", 2.5),
        ("STA6", "S", 3.0),
    ];
    let mut loc = GRID_3D.to_vec();
    loc[2] = "LOCMETH EDT_OT_WT 9999.0 4 -1 -1 -1 6 -1.0 1";
    let Some(r) = run_reference_in(
        TRANS,
        "delays",
        "81 81 41 -20.0 -20.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
        "GRID3D ANGLES_YES",
        &loc,
        &delays,
    ) else {
        return;
    };
    // the delays change the order in both events
    for e in r.obs.event_offsets.windows(2) {
        let picks = &r.obs.arrivals[e[0]..e[1]];
        let delay = |k: usize| {
            let same = |d: &&Delay| d.0 == picks[k].station && d.1 == picks[k].phase;
            delays.iter().find(same).map_or(0.0, |d| d.2)
        };
        let mut raw: Vec<usize> = (0..picks.len()).collect();
        let mut corrected = raw.clone();
        raw.sort_by(|&a, &b| picks[a].second.total_cmp(&picks[b].second));
        corrected.sort_by(|&a, &b| {
            (picks[a].second - delay(a)).total_cmp(&(picks[b].second - delay(b)))
        });
        assert_ne!(raw, corrected);
    }
    // The same node and statistics from the whole grid; the remaining
    // differences are float32 sums in the original and its printed digits.
    let tol = Tol {
        hypo: 0.0,
        ot: 2e-3,
        rms: 2e-3,
        expect_sd: 1e-3,
        var: 2e-3,
        var_abs: 0.0,
        tt: 2e-3,
        angle: 0.1,
    };
    let locs = locate_with(&r, &r.grids, true);
    for (i, (l, h)) in locs.iter().zip(&r.hyp).enumerate() {
        let pmax = value(h, "QUALITY", "Pmax").unwrap();
        close(&format!("ev{i} Pmax"), l.prob_max / pmax, 1.0, 1e-3);
        compare(&format!("delays ev{i}"), h, &r.obs, l, &tol);
    }
    std::fs::remove_dir_all(&r.dir).unwrap();
}

#[test]
fn grid_gau_analytic_3d_matches_original() {
    let Some(r) = run_reference(
        "loc3d",
        "81 81 41 -20.0 -20.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
        "GRID3D ANGLES_YES",
        GRID_3D,
    ) else {
        return;
    };
    // legacy: the hyp text is compared with the original's
    let locs = locate_with(&r, &r.grids, true);
    let fixed = locate_with(&r, &r.grids, false);
    for (a, b) in locs.iter().zip(&fixed) {
        // GAU_ANALYTIC: maximum likelihood is minimum misfit; only the
        // Vp/Vs estimate differs (see vp_vs_estimate)
        assert_eq!(a.hypocenter, b.hypocenter);
        assert_eq!(a.covariance, b.covariance);
        assert_ne!(a.vp_vs, b.vp_vs);
        eprintln!("Vp/Vs legacy {} fixed {} (model 1.73)", a.vp_vs, b.vp_vs);
    }
    // Grid search is deterministic: the same node, and statistics from
    // the whole grid (no sampling). Remaining differences are float32
    // sums in the original and its printed digits.
    let tol = Tol {
        hypo: 0.0,
        ot: 2e-3,
        rms: 2e-3,
        expect_sd: 1e-3,
        var: 2e-3,
        var_abs: 0.0,
        tt: 2e-3,
        angle: 0.1,
    };
    for (i, (l, h)) in locs.iter().zip(&r.hyp).enumerate() {
        let pmax = value(h, "QUALITY", "Pmax").unwrap();
        eprintln!("grid ev{i}: Pmax ours {} ref {pmax}", l.prob_max);
        close(&format!("ev{i} Pmax"), l.prob_max / pmax, 1.0, 1e-3);
        compare(&format!("grid3d ev{i}"), h, &r.obs, l, &tol);
        compare_hyp_text(&format!("grid3d ev{i}"), h, &r, l);
    }
    std::fs::remove_dir_all(&r.dir).unwrap();
}

/// The grid search of `grid_gau_analytic_3d_matches_original` in a rotated
/// TRANS_MERC frame: the same deterministic node and statistics, and the
/// hyp file's geographic values (Krueger's inverse against the original's
/// series, 1e-6 deg printed) and TRANSFORM line.
#[test]
fn grid_gau_analytic_3d_trans_merc_matches_original() {
    let Some(r) = run_reference_in(
        TRANS_MERC,
        "loc3d_tmerc",
        "81 81 41 -20.0 -20.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
        "GRID3D ANGLES_YES",
        GRID_3D,
        &[],
    ) else {
        return;
    };
    let tol = Tol {
        hypo: 0.0,
        ot: 2e-3,
        rms: 2e-3,
        expect_sd: 1e-3,
        var: 2e-3,
        var_abs: 0.0,
        tt: 2e-3,
        angle: 0.1,
    };
    let proj = Projection::from_nll_trans(TRANS_MERC).unwrap();
    for (i, (l, h)) in locate_with(&r, &r.grids, true)
        .iter()
        .zip(&r.hyp)
        .enumerate()
    {
        compare(&format!("tmerc ev{i}"), h, &r.obs, l, &tol);
        compare_hyp_text(&format!("tmerc ev{i}"), h, &r, l);
        let (lat, lon) = proj.to_latlon(l.hypocenter[0], l.hypocenter[1]);
        let geo = |k| value(h, "GEOGRAPHIC", k).unwrap();
        close(&format!("tmerc ev{i} lat"), lat, geo("Lat"), 1.5e-6);
        close(&format!("tmerc ev{i} lon"), lon, geo("Long"), 1.5e-6);
    }
    std::fs::remove_dir_all(&r.dir).unwrap();
}

/// The hyp writer against the original's file: the same lines with the
/// same keywords, and numbers equal to the printed precision except for
/// those that depend on the run (file names, dates, search statistics).
fn compare_hyp_text(name: &str, reference: &str, r: &Reference, loc: &EventLocation) {
    let cfg = r.control.locate_config().unwrap();
    let meta = HypMeta {
        file_root: String::new(),
        public_id: String::new(),
        signature: "seis".into(),
        comment: "differential test".into(),
        grid: cfg.grid,
        transform: Projection::from_nll_trans(r.trans)
            .unwrap()
            .nll_transform_line()
            .unwrap(),
    };
    let ours = format_hyp(loc, &r.obs.arrivals, &meta, true);
    let skip = [
        "NLLOC",
        "SIGNATURE",
        "COMMENT",
        "PUBLIC_ID",
        "SEARCH",
        "FOCALMECH",
    ];
    let lines = |t: &str| -> Vec<String> {
        t.lines()
            .filter(|l| !l.trim().is_empty())
            .filter(|l| !skip.iter().any(|s| l.starts_with(s)))
            .map(str::to_string)
            .collect()
    };
    let (a, b) = (lines(&ours), lines(reference));
    let keys = |v: &[String]| {
        v.iter()
            .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
            .collect::<Vec<_>>()
    };
    // PHASE lines are compared above; compare the headers and the order
    let head = |v: &[String]| -> Vec<String> {
        v.iter()
            .take_while(|l| !l.starts_with("PHASE"))
            .cloned()
            .collect()
    };
    let (ha, hb) = (head(&a), head(&b));
    let hb: Vec<String> = hb.iter().map(|l| canonical_axes(l)).collect();
    assert_eq!(
        keys(&ha),
        keys(&hb),
        "{name}: hyp header lines differ\n{ours}\n---\n{reference}"
    );
    assert_eq!(a.len(), b.len(), "{name}: hyp line counts");
    let mut n_num = 0;
    for (la, lb) in ha.iter().zip(&hb) {
        let ta: Vec<&str> = la.split_whitespace().collect();
        let tb: Vec<&str> = lb.split_whitespace().collect();
        assert_eq!(ta.len(), tb.len(), "{name}:\n{la}\n{lb}");
        for (x, y) in ta.iter().zip(&tb) {
            match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(u), Ok(v)) => {
                    n_num += 1;
                    // printed precision of the field, plus float32 sums
                    let digits = y
                        .split('.')
                        .nth(1)
                        .map_or(0, |d| d.split(['e', 'E']).next().unwrap().len());
                    let ulp = 10f64.powi(-(digits as i32));
                    let scale = if y.contains(['e', 'E']) { v.abs() } else { 1.0 };
                    let tol = 1.5 * ulp * scale + 2e-3 * v.abs();
                    assert!(
                        (u - v).abs() <= tol || u.is_nan() && v.is_nan(),
                        "{name}: {x} vs {y} in\n{la}\n{lb}"
                    );
                }
                _ => assert_eq!(x, y, "{name}:\n{la}\n{lb}"),
            }
        }
    }
    assert!(n_num >= 80, "{name}: only {n_num} numbers compared");
    eprintln!("{name}: {} hyp lines, {n_num} numbers compared", ha.len());
}

/// The original's ellipsoid axes point up or down as its SVD returns
/// them; this crate points them down (dip >= 0). Flip the original's to
/// compare.
fn canonical_axes(line: &str) -> String {
    let mut t: Vec<String> = line.split_whitespace().map(str::to_string).collect();
    let get = |t: &[String], k: &str| t.iter().position(|w| w == k).unwrap() + 1;
    if t.first().map(String::as_str) == Some("QML_ConfidenceEllipsoid") {
        // major axis pointing up: turn the heading by 180 deg, which
        // mirrors the rotation angle
        let (ip, ia, ir) = (
            get(&t, "majorAxisPlunge"),
            get(&t, "majorAxisAzimuth"),
            get(&t, "majorAxisRotation"),
        );
        let p: f64 = t[ip].parse().unwrap();
        if p < 0.0 {
            let a: f64 = t[ia].parse().unwrap();
            let r: f64 = t[ir].parse().unwrap();
            t[ip] = format!("{}", -p);
            t[ia] = format!("{}", (a + 180.0).rem_euclid(360.0));
            t[ir] = format!("{}", (180.0 - r).rem_euclid(360.0));
        }
        return t.join(" ");
    }
    if t.first().map(String::as_str) != Some("STATISTICS") {
        return line.to_string();
    }
    for (az, dip) in [("EllAz1", "Dip1"), ("Az2", "Dip2")] {
        let ia = t.iter().position(|w| w == az).unwrap() + 1;
        let id = t.iter().position(|w| w == dip).unwrap() + 1;
        let (a, d): (f64, f64) = (t[ia].parse().unwrap(), t[id].parse().unwrap());
        if d < 0.0 {
            t[ia] = format!("{}", (a + 180.0).rem_euclid(360.0));
            t[id] = format!("{}", -d);
        }
    }
    t.join(" ")
}

/// Grids from this crate's fast marching solver at the reference's
/// geometry and stations.
fn own_grids(r: &Reference, solver: Solver) -> Vec<TimeGrid> {
    let (geo, _) = r.control.model_grid().unwrap();
    let (mode, angles) = r.control.time_mode().unwrap();
    let stations: Vec<Station> = r.control.stations().unwrap();
    let layers = r.control.layers().unwrap();
    let opts = TimeGridOptions {
        mode,
        angles,
        solver,
        ..Default::default()
    };
    let mut out = Vec::new();
    for (ph, w) in [("P", WaveType::P), ("S", WaveType::S)] {
        let m = vel2grid(&layers, &geo, w, ModelGridType::SlowLen).unwrap();
        for g in grid2time(m.view(), &geo, ph, &stations, &opts).unwrap() {
            out.push(g.unwrap());
        }
    }
    out
}

/// Locations with the port's grids of each solver against NLLoc with
/// Grid2Time grids (the grids differ by up to |dt|/(1+t) = 1.2e-2 for
/// fast marching and 1.0e-2 for Podvin-Lecomte, see grids.rs). Each
/// tolerance is the measured value over both cases (2D oct-tree and 3D
/// grid search) plus 50%; `ACC_MEASURE=1` prints every difference to
/// re-record them. Measured, fast marching: hypocentres 0.044 km (the
/// expectations within that, 0.052 km), origin times 0.026 s, RMS 25%,
/// variances 34% beyond 0.006 km^2 (grid search on 1 km nodes with sd <
/// 0.1 km: the variance is the pdf on the neighbours of the best node,
/// exponentially sensitive to the times), travel times 0.053 s, ray
/// angles 1.9 deg. Podvin-Lecomte (Grid2Time's method): hypocentres 5e-6
/// km (the rounding of the hyp file's 6 significant digits: the same
/// nodes), expectations 0.027 sd, origin times 0.0030 s, RMS 1.7%,
/// variances 5.6%, travel times 0.0070 s, ray angles 0.3 deg.
#[test]
fn locations_with_own_grids() {
    let tol = |solver| match solver {
        Solver::FastMarching => Tol {
            hypo: 0.066,
            ot: 0.039,
            rms: 0.37,
            expect_sd: 0.0,
            var: 0.5,
            var_abs: 0.006,
            tt: 0.08,
            angle: 2.9,
        },
        Solver::PodvinLecomte => Tol {
            hypo: 7.5e-6,
            ot: 0.0045,
            rms: 0.025,
            expect_sd: 0.04,
            var: 0.083,
            var_abs: 0.0,
            tt: 0.0105,
            angle: 0.45,
        },
    };
    for (name, vggrid, mode, loc) in [
        (
            "own2d",
            "2 101 61 0.0 0.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
            "GRID2D ANGLES_YES",
            OCT_2D,
        ),
        (
            "own3d",
            "81 81 41 -20.0 -20.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
            "GRID3D ANGLES_YES",
            GRID_3D,
        ),
    ] {
        let Some(r) = run_reference(name, vggrid, mode, loc) else {
            return;
        };
        for solver in [Solver::FastMarching, Solver::PodvinLecomte] {
            let grids = own_grids(&r, solver);
            assert_eq!(grids.len(), r.grids.len());
            let locs = locate_with(&r, &grids, false);
            for (i, (l, h)) in locs.iter().zip(&r.hyp).enumerate() {
                let what = format!("{name} {} ev{i}", solver.name());
                compare(&what, h, &r.obs, l, &tol(solver));
            }
        }
        std::fs::remove_dir_all(&r.dir).unwrap();
    }
}
