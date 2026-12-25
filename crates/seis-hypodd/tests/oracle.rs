//! Differential tests against the original `ph2dt` and `hypoDD` binaries,
//! used as black boxes. The binaries come from `SEIS_BIN_DIR`; the
//! HypoDD example data from `SEIS_HYPODD_EXAMPLES`, else from the
//! `examples` directory of the download that `scripts/build_reference.sh`
//! makes next to the binaries (`$SEIS_BIN_DIR/../../cmake/_deps/
//! hypodd_upstream-src/examples`), else from that directory under
//! `build/` in the workspace.
//!
//! Without them the tests print why and pass, unless
//! `SEIS_ORACLE` is set (and not `0`): then they fail. The
//! example 2 and 3 tests are `#[ignore]`d because they are slow in debug
//! builds; the integration pass runs them with `cargo test --release --
//! --include-ignored`.
//!
//! Tolerances, and why they are not tighter, are documented in PORTING.md.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::Command;

use common::examples;
use seis_hypodd::control::{
    HypoddControl, HypoddFiles, Ph2dtControl, format_hypodd_inp, format_ph2dt_inp,
    parse_hypodd_inp, parse_ph2dt_inp,
};
use seis_hypodd::io::{
    format_dt_ct, format_events, format_phase, format_stations, parse_dt_cc, parse_dt_ct,
    parse_events, parse_phase, parse_stations, read_file, write_file,
};
use seis_hypodd::output::{RelocTable, ResTable, format_reloc, parse_reloc, parse_res};
use seis_hypodd::relocate::{EventResults, IterationLog};
use seis_hypodd::synthetic::{SyntheticConfig, generate};
use seis_hypodd::{
    Col, DataTypes, HypoddConfig, IterationSet, Ph2dtConfig, Solver, ph2dt, relocate,
};
use seis_testsupport::oracle::program;
use seis_testsupport::scratch_dir;

fn copy(from: &Path, to: &Path, files: &[&str]) {
    for f in files {
        std::fs::copy(from.join(f), to.join(f)).unwrap_or_else(|e| panic!("copy {f}: {e}"));
    }
}

fn run(bin: &Path, dir: &Path, arg: &str) {
    let out = Command::new(bin)
        .arg(arg)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{} failed: {}",
        bin.display(),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// `v` after checking that it is finite.
fn finite(v: f64, what: &str) -> f64 {
    assert!(v.is_finite(), "{what} is not finite: {v}");
    v
}

/// dt.ct observations keyed by (smaller id, larger id, station, phase),
/// with the differential time oriented the same way and the weight.
fn dt_ct_map(text: &str) -> HashMap<(i64, i64, String, String), (f64, f64)> {
    let mut out = HashMap::new();
    let mut cur = (0i64, 0i64);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f[0] == "#" {
            cur = (f[1].parse().unwrap(), f[2].parse().unwrap());
            continue;
        }
        let (t1, t2, w): (f64, f64, f64) = (
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
            f[3].parse().unwrap(),
        );
        let (a, b, dt) = if cur.0 < cur.1 {
            (cur.0, cur.1, t1 - t2)
        } else {
            (cur.1, cur.0, t2 - t1)
        };
        out.insert((a, b, f[0].to_string(), f[4].to_string()), (dt, w));
    }
    out
}

/// Comparison of two dt.ct files.
#[derive(Debug, PartialEq)]
struct DtComparison {
    common: usize,
    only_a: usize,
    only_b: usize,
    /// Common observations whose time difference or weight differ by more
    /// than the 3-decimal print precision.
    value_mismatches: usize,
}

/// Key (smaller id, larger id, station, phase) of a dt.ct observation.
type DtKey = (i64, i64, String, String);

/// Comparison of dt.ct `a` with `b`, and the common observations whose
/// values differ: (key, time difference in `b`).
fn compare_dt_ct(a: &str, b: &str) -> (DtComparison, Vec<(DtKey, f64)>) {
    let (ma, mb) = (dt_ct_map(a), dt_ct_map(b));
    let mut common = 0;
    let mut mismatched = Vec::new();
    for (k, (dt, w)) in &ma {
        if let Some((dt2, w2)) = mb.get(k) {
            common += 1;
            if (dt - dt2).abs() > 2.1e-3 || (w - w2).abs() > 1.1e-3 {
                mismatched.push((k.clone(), *dt2));
            }
        }
    }
    let cmp = DtComparison {
        common,
        only_a: ma.len() - common,
        only_b: mb.len() - common,
        value_mismatches: mismatched.len(),
    };
    (cmp, mismatched)
}

/// Travel times of the picks of each (event id, station, phase), in file
/// order.
fn pick_times(
    phases: &seis_hypodd::io::PhaseFile,
    codes: &[String],
) -> HashMap<(i64, String, String), Vec<f64>> {
    let mut times: HashMap<_, Vec<f64>> = HashMap::new();
    for k in 0..phases.picks.len() {
        let key = (
            phases.events.id[phases.picks.event[k] as usize],
            codes[phases.picks.station[k] as usize].clone(),
            if phases.picks.phase[k] == 0 { "P" } else { "S" }.to_string(),
        );
        times.entry(key).or_default().push(phases.picks.time[k]);
    }
    times
}

/// Run ph2dt and the port on the control file `inp` in `dir`: the
/// comparison, the mismatched observations the cause does not explain,
/// and the statistics. The port keeps the first of duplicate picks, the
/// oracle sometimes another (PORTING.md); a mismatch is explained when the
/// oracle's time difference is, within the 2.1 ms tolerance, the one that
/// another pick of a duplicated pair of picks gives.
fn ph2dt_both(dir: &Path, inp: &str) -> (DtComparison, Vec<DtKey>, seis_hypodd::ph2dt::Ph2dtStats) {
    run(&program("ph2dt").unwrap(), dir, inp);
    let ctl = parse_ph2dt_inp(&read_file(dir.join(inp)).unwrap()).unwrap();
    let stations = parse_stations(&read_file(dir.join(&ctl.station_file)).unwrap()).unwrap();
    let phases = parse_phase(
        &read_file(dir.join(&ctl.phase_file)).unwrap(),
        &stations.code,
    )
    .unwrap();
    let r = ph2dt(
        phases.events.view(),
        stations.view(),
        phases.picks.view(),
        &ctl.config,
    )
    .unwrap();
    let ours = format_dt_ct(
        r.dt.view(),
        Col::from(&phases.events.id[..]),
        &stations.code,
    )
    .unwrap();
    let (cmp, mismatched) = compare_dt_ct(&ours, &read_file(dir.join("dt.ct")).unwrap());
    let times = pick_times(&phases, &stations.code);
    let explained = |(a, b, sta, ph): &DtKey, oracle_dt: f64| {
        let ta = &times[&(*a, sta.clone(), ph.clone())];
        let tb = &times[&(*b, sta.clone(), ph.clone())];
        (0..ta.len()).any(|i| {
            (0..tb.len()).any(|j| (i, j) != (0, 0) && (ta[i] - tb[j] - oracle_dt).abs() <= 2.1e-3)
        })
    };
    let unexplained = mismatched
        .into_iter()
        .filter(|(k, oracle_dt)| !explained(k, *oracle_dt))
        .map(|(k, _)| k)
        .collect();
    (cmp, unexplained, r.stats)
}

/// The codes of a station file, in its order.
fn codes(stations: &str) -> Vec<String> {
    parse_stations(stations).unwrap().code
}

/// Rows (oracle, port) of the same events; both must relocate the same
/// set.
fn matched(oracle: &RelocTable, ours: &RelocTable) -> Vec<(usize, usize)> {
    let by_id: HashMap<i64, usize> = ours.id.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    assert_eq!(oracle.id.len(), ours.id.len(), "relocated event counts");
    oracle
        .id
        .iter()
        .enumerate()
        .map(|(k, id)| {
            let j = *by_id
                .get(id)
                .unwrap_or_else(|| panic!("event {id} relocated by the oracle only"));
            (k, j)
        })
        .collect()
}

/// Differences (m) east, north and down between the relocations of the
/// same events, in a local frame at their mean latitude.
fn location_differences(a: &RelocTable, b: &RelocTable) -> Vec<[f64; 3]> {
    let pairs = matched(a, b);
    let lat0 = a.lat.iter().sum::<f64>() / a.lat.len() as f64;
    let m_per_deg = 111_195.0;
    pairs
        .iter()
        .map(|&(i, j)| {
            [
                finite(a.lon[i] - b.lon[j], "longitude") * m_per_deg * lat0.to_radians().cos(),
                finite(a.lat[i] - b.lat[j], "latitude") * m_per_deg,
                finite(a.depth[i] - b.depth[j], "depth") * 1000.0,
            ]
        })
        .collect()
}

#[derive(Debug)]
struct Stats {
    rms_h: f64,
    rms_z: f64,
    max_h: f64,
    max_z: f64,
}

fn stats(d: &[[f64; 3]]) -> Stats {
    assert!(!d.is_empty());
    let n = d.len() as f64;
    let h: Vec<f64> = d.iter().map(|v| v[0].hypot(v[1])).collect();
    Stats {
        rms_h: (h.iter().map(|v| v * v).sum::<f64>() / n).sqrt(),
        rms_z: (d.iter().map(|v| v[2] * v[2]).sum::<f64>() / n).sqrt(),
        max_h: h.iter().fold(0.0, |a: f64, &b| a.max(b)),
        max_z: d.iter().fold(0.0, |a: f64, v| a.max(v[2].abs())),
    }
}

/// Largest differences, over the common events, of the origin times (s,
/// beyond the oracle's print resolution), the observation counts
/// (relative to the oracle's) and the RMS residual columns (s).
#[derive(Debug)]
struct ColumnDiffs {
    time: f64,
    counts: f64,
    rms: f64,
}

/// Resolution (s) of the oracle's origin times in hypoDD.reloc: seconds
/// are printed to hundredths, and from 17:00 on only even hundredths
/// occur (black-box finding, PORTING.md).
fn time_resolution(t: f64) -> f64 {
    if seis_core::time::CivilTime::from_epoch(t).hour >= 17 {
        0.02
    } else {
        0.01
    }
}

fn column_differences(a: &RelocTable, b: &RelocTable) -> ColumnDiffs {
    let mut d = ColumnDiffs {
        time: 0.0,
        counts: 0.0,
        rms: 0.0,
    };
    for (i, j) in matched(a, b) {
        let dt = finite(a.time[i] - b.time[j], "time").abs();
        d.time = d.time.max((dt - 0.5 * time_resolution(a.time[i])).max(0.0));
        for (x, y) in [
            (&a.n_cc_p, &b.n_cc_p),
            (&a.n_cc_s, &b.n_cc_s),
            (&a.n_ct_p, &b.n_ct_p),
            (&a.n_ct_s, &b.n_ct_s),
        ] {
            let rel = (x[i] - y[j]).abs() as f64 / (x[i].max(1) as f64);
            d.counts = d.counts.max(rel);
        }
        for (x, y) in [(&a.rms_cc, &b.rms_cc), (&a.rms_ct, &b.rms_ct)] {
            d.rms = d.rms.max(finite(x[i] - y[j], "rms").abs());
        }
    }
    d
}

/// The port's output for one hypoDD.inp.
struct Port {
    /// Per-event results, unrounded, by input row.
    events: EventResults,
    /// Input row of each event id.
    row: std::collections::HashMap<i64, usize>,
    reloc: RelocTable,
    res: ResTable,
    log: IterationLog,
}

/// Locations after iteration `k` of cluster 1, as the oracle writes them
/// to hypoDD.reloc.001.kkk (id, latitude, longitude, depth first).
fn oracle_iteration(dir: &Path, k: usize) -> RelocTable {
    let text = read_file(dir.join(format!("hypoDD.reloc.001.{k:03}"))).unwrap();
    let mut t = RelocTable::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<f64> = line
            .split_whitespace()
            .take(4)
            .map(|v| v.parse().unwrap())
            .collect();
        t.id.push(f[0] as i64);
        t.lat.push(f[1]);
        t.lon.push(f[2]);
        t.depth.push(f[3]);
    }
    t
}

/// The port's locations (as hypoDD.reloc prints them) after the first `k`
/// iterations of `inp` in `dir`.
fn port_iteration(dir: &Path, inp: &str, k: usize) -> RelocTable {
    let mut ctl = parse_hypodd_inp(&read_file(dir.join(inp)).unwrap()).unwrap();
    let mut left = k;
    let mut sets = Vec::new();
    for s in &ctl.config.iterations {
        if left == 0 {
            break;
        }
        let n = s.niter.min(left);
        sets.push(IterationSet { niter: n, ..*s });
        left -= n;
    }
    ctl.config.iterations = sets;
    let f = &ctl.files;
    let stations =
        parse_stations(&read_file(dir.join(f.stations.as_ref().unwrap())).unwrap()).unwrap();
    let events = parse_events(&read_file(dir.join(f.events.as_ref().unwrap())).unwrap()).unwrap();
    let ids = Col::from(&events.id[..]);
    let ct = f.dt_ct.as_ref().map(|p| {
        parse_dt_ct(&read_file(dir.join(p)).unwrap(), ids, &stations.code)
            .unwrap()
            .0
    });
    let cc = f.dt_cc.as_ref().map(|p| {
        parse_dt_cc(&read_file(dir.join(p)).unwrap(), ids, &stations.code)
            .unwrap()
            .0
    });
    let r = relocate(
        events.view(),
        stations.view(),
        ct.as_ref().map(|c| c.view()),
        cc.as_ref().map(|c| c.view()),
        &ctl.config,
    )
    .unwrap();
    parse_reloc(&format_reloc(&r.events, events.view()).unwrap()).unwrap()
}

/// RMS differences (m) after each of the first iterations, which are
/// checked against `bounds` (horizontal, vertical) per iteration.
fn first_iterations_agree(dir: &Path, inp: &str, bounds: &[(f64, f64)], n_events: usize) {
    for (k, &(bh, bz)) in bounds.iter().enumerate() {
        let oracle = oracle_iteration(dir, k + 1);
        let port = port_iteration(dir, inp, k + 1);
        assert_eq!(matched(&oracle, &port).len(), n_events);
        let s = stats(&location_differences(&oracle, &port));
        eprintln!("iteration {}: {s:?}", k + 1);
        assert!(s.rms_h < bh && s.rms_z < bz, "iteration {}: {s:?}", k + 1);
    }
}

/// Run hypoDD and the port on `inp` in `dir`; return (oracle, port).
fn run_both(dir: &Path, inp: &str) -> (RelocTable, Port) {
    run_both_with(dir, inp, false)
}

/// `run_both`, with the port's event coordinates rounded to single
/// precision if `single`: the oracle keeps them so (its hypoDD.loc
/// coordinates of example 2 match the port's to their 0.1 m print digit
/// only then; in double precision they differ by 0.2 m RMS).
fn run_both_with(dir: &Path, inp: &str, single: bool) -> (RelocTable, Port) {
    let bin = program("hypoDD").unwrap();
    let ctl = parse_hypodd_inp(&read_file(dir.join(inp)).unwrap()).unwrap();
    let f = &ctl.files;
    // hypoDD leaves the files of a run whose clusters are all skipped as
    // they are: those of an earlier run must not pass for its results.
    for old in [&f.reloc, &f.res].into_iter().flatten() {
        let _ = std::fs::remove_file(dir.join(old));
    }
    run(&bin, dir, inp);
    let stations =
        parse_stations(&read_file(dir.join(f.stations.as_ref().unwrap())).unwrap()).unwrap();
    let mut events =
        parse_events(&read_file(dir.join(f.events.as_ref().unwrap())).unwrap()).unwrap();
    if single {
        for v in events.lat.iter_mut().chain(events.lon.iter_mut()) {
            *v = f64::from(*v as f32);
        }
    }
    let ids = Col::from(&events.id[..]);
    let ct = f.dt_ct.as_ref().map(|p| {
        parse_dt_ct(&read_file(dir.join(p)).unwrap(), ids, &stations.code)
            .unwrap()
            .0
    });
    let cc = f.dt_cc.as_ref().map(|p| {
        parse_dt_cc(&read_file(dir.join(p)).unwrap(), ids, &stations.code)
            .unwrap()
            .0
    });
    let r = relocate(
        events.view(),
        stations.view(),
        ct.as_ref().map(|c| c.view()),
        cc.as_ref().map(|c| c.view()),
        &ctl.config,
    )
    .unwrap();
    let ours = format_reloc(&r.events, events.view()).unwrap();
    write_file(dir.join("port.reloc"), &ours).unwrap();
    let res = seis_hypodd::output::format_res(&r.residuals, ids, &stations.code).unwrap();
    let oracle = parse_reloc(&read_file(dir.join(f.reloc.as_ref().unwrap())).unwrap()).unwrap();
    let port = Port {
        row: events
            .id
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect(),
        events: r.events,
        reloc: parse_reloc(&ours).unwrap(),
        res: parse_res(&res).unwrap(),
        log: r.iterations,
    };
    (oracle, port)
}

/// Count of hypoDD.res rows of each data type (1-4).
fn kind_counts(res: &ResTable) -> [usize; 4] {
    let mut c = [0; 4];
    for &k in &res.kind {
        c[(k - 1) as usize] += 1;
    }
    c
}

/// The text of hypoDD.log, which may hold bytes that are not UTF-8.
fn oracle_log(dir: &Path) -> String {
    String::from_utf8_lossy(&std::fs::read(dir.join("hypoDD.log")).unwrap()).into_owned()
}

/// The first number after the "=" of a line of hypoDD.log.
fn log_value(line: &str) -> f64 {
    let value = line.split('=').nth(1).unwrap();
    value.split_whitespace().next().unwrap().parse().unwrap()
}

/// Columns of [`log_iterations`].
const LOG: [&str; 14] = [
    "IT", "IS", "EV", "CT", "CC", "RMSCT", "RMSCC", "DX", "DY", "DZ", "DT", "OS", "AQ", "CND",
];

/// The table of iterations of a hypoDD log as [`LOG`]'s columns, in its units
/// (%, ms, m): IT counts all tries and IS the successful ones. NaN: what it
/// does not have, as IS in a try that found air quakes and is repeated.
fn log_iterations(log: &str) -> Vec<[f64; 14]> {
    let mut rows = Vec::new();
    let mut header = None;
    for line in log.lines() {
        if line.trim_start().starts_with("IT   EV") {
            header = Some((line.contains(" CC "), line.contains("CND")));
            continue;
        }
        let (Some((cc, cnd)), false) = (header, line.contains('%')) else {
            continue;
        };
        header = None;
        let mut f: Vec<f64> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let full = if cc { 16 } else { 13 } + usize::from(cnd);
        if f.len() == full - 1 {
            f.insert(1, f64::NAN);
        }
        assert_eq!(f.len(), full, "{line}");
        if !cc {
            f.insert(4, f64::NAN);
            f.splice(7..7, [f64::NAN; 2]);
        }
        if !cnd {
            f.push(f64::NAN);
        }
        // (without the changes of the RMS and RMSST)
        rows.push([0, 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 14, 15, 16].map(|i| f[i]));
    }
    rows
}

/// The port's `log` is the original's table of iterations in `dir`: the same
/// tries, successes and air quakes, the first iteration to the print unit (1 %,
/// ms or m; not CND), and the largest difference of all iterations within
/// `caps`: of EV to RMSCC and of DX to OS in print units, and of CND relative
/// to it (1.3 times the measured one).
fn iterations_agree(dir: &Path, log: &IterationLog, caps: [f64; 3]) {
    let theirs = log_iterations(&oracle_log(dir));
    assert_eq!(theirs.len(), log.iteration.len());
    let mut worst = [[0.0f64; 11]; 2];
    for (k, row) in theirs.iter().enumerate() {
        assert_eq!(row[0], log.iteration[k] as f64);
        assert_eq!(row[12], log.airquakes[k] as f64, "iteration {}", k + 1);
        // The port has no residuals and shifts of a try that it takes back.
        let done = !row[1].is_nan();
        assert_eq!(done, log.rms_ct[k].is_finite());
        if done {
            assert_eq!(row[1], log.successful[k] as f64);
        }
        let ours = [
            log.events_pct[k],
            log.ct_pct[k],
            log.cc_pct[k],
            log.rms_ct[k] * 1e3,
            log.rms_cc[k] * 1e3,
            log.dx[k],
            log.dy[k],
            log.dz[k],
            log.dt[k] * 1e3,
            log.os[k],
            log.cnd[k],
        ];
        for (c, a) in ours.into_iter().enumerate() {
            let b = row[if c < 10 { c + 2 } else { 13 }];
            if b.is_nan() || !done && (3..10).contains(&c) {
                continue;
            }
            // (without data the original has an RMS of 0)
            let a = if a.is_nan() { 0.0 } else { a };
            let d = (a - b).abs() / if c < 10 { 1.0 } else { b };
            for w in &mut worst[usize::from(k > 0)..] {
                w[c] = w[c].max(d);
            }
        }
    }
    for (when, w) in ["first iteration", "all"].iter().zip(&worst) {
        let line: Vec<String> = (LOG[2..12].iter().chain(&LOG[13..]).zip(w))
            .map(|(name, d)| format!("{name} {d:.3}"))
            .collect();
        eprintln!("table of iterations, {when}: {}", line.join(", "));
    }
    let [first, all] = worst;
    assert!(first[..10].iter().all(|&d| d < 0.55), "{first:?}");
    assert!(
        all[..5].iter().all(|&d| d < caps[0])
            && all[5..10].iter().all(|&d| d < caps[1])
            && all[10] <= caps[2],
        "{all:?}"
    );
}

#[test]
fn example_ph2dt_matches_oracle() {
    let Some(_) = program("ph2dt") else { return };
    let Some(ex) = examples() else { return };
    // (example, files, observations, pairs, value mismatches)
    let cases: [(&str, &[&str], usize, usize, usize); 3] = [
        (
            "example1",
            &["station.dat", "El16.pha", "ph2dt.inp"],
            2012,
            101,
            0,
        ),
        (
            "example2",
            &["station.dat", "Calaveras.pha", "ph2dt.inp"],
            66456,
            2956,
            0,
        ),
        // An event has two P picks at a station. The oracle writes both
        // when the event leads a pair and the first one otherwise; the port
        // keeps the first, so three observations carry another pick (each
        // checked to have the oracle's value that the other pick gives).
        (
            "example3",
            &["ncsn.sta", "pkf05.pha.84_05.3D", "ph2dt.inp"],
            112378,
            6689,
            3,
        ),
    ];
    for (name, files, n_obs, n_pairs, mismatches) in cases {
        let dir = scratch_dir(&format!("{name}-ph2dt"));
        copy(&ex.join(name), &dir, files);
        let (cmp, unexplained, stats) = ph2dt_both(&dir, "ph2dt.inp");
        eprintln!("{name}: {cmp:?}");
        assert!(unexplained.is_empty(), "{name}: {unexplained:?}");
        assert_eq!(
            cmp,
            DtComparison {
                common: n_obs,
                only_a: 0,
                only_b: 0,
                value_mismatches: mismatches
            },
            "{name}"
        );
        assert_eq!(stats.linked_pairs, n_pairs, "{name}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// MINOBS above MAXOBS with flagged picks, which let a pair hold more than
/// MAXOBS observations. Every second pick of example 1 is flagged; MAXOBS
/// is 5. MINOBS counts the observations a pair could take before the cap,
/// so pairs may keep fewer than MINOBS. (From MINOBS 18 to 22 a few pairs
/// at near-tied separations differ; PORTING.md.)
#[test]
fn ph2dt_min_obs_above_max_obs_matches_oracle() {
    let Some(_) = program("ph2dt") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ph2dt-flagged");
    copy(&ex.join("example1"), &dir, &["station.dat"]);
    let mut k = 0;
    let flagged: String = read_file(ex.join("example1/El16.pha"))
        .unwrap()
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.is_empty() || f[0] == "#" {
                return format!("{l}\n");
            }
            let w: f64 = f[2].parse::<f64>().unwrap().abs();
            let w = if k % 2 == 1 { -w } else { w };
            k += 1;
            format!("{} {} {w:.3} {}\n", f[0], f[1], f[3])
        })
        .collect();
    write_file(dir.join("flag.pha"), &flagged).unwrap();
    // (MINOBS, pairs, observations) of the oracle.
    for (min_obs, pairs, obs) in [
        (4, 101, 1925),
        (6, 101, 1925),
        (8, 101, 1925),
        (25, 26, 716),
        (30, 12, 373),
    ] {
        let inp = format!("p{min_obs}.inp");
        write_file(
            dir.join(&inp),
            &format_ph2dt_inp(&Ph2dtControl {
                station_file: "station.dat".into(),
                phase_file: "flag.pha".into(),
                config: Ph2dtConfig {
                    min_weight: 0.0,
                    max_dist: 200.0,
                    max_sep: 10.0,
                    max_ngh: 10,
                    min_lnk: 1,
                    min_obs,
                    max_obs: 5,
                },
            }),
        )
        .unwrap();
        let (cmp, unexplained, stats) = ph2dt_both(&dir, &inp);
        assert!(unexplained.is_empty(), "{unexplained:?}");
        eprintln!("MINOBS {min_obs}: {cmp:?}");
        assert_eq!(
            cmp,
            DtComparison {
                common: obs,
                only_a: 0,
                only_b: 0,
                value_mismatches: 0
            },
            "MINOBS {min_obs}"
        );
        assert_eq!(stats.linked_pairs, pairs);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// P and S of one station are at one distance, so one of them is left out
/// when MAXOBS falls between them. Which one ph2dt keeps changes with the
/// order of the picks in the phase file alone; the port keeps S in every
/// order (PORTING.md, *Ties at the MAXOBS cap*; issue #83).
#[test]
fn ph2dt_phase_kept_at_the_cap_follows_the_file_order() {
    let Some(_) = program("ph2dt") else { return };
    let dir = scratch_dir("ph2dt-cap-order");
    let n = 30;
    // Stations 3 km apart on a line, each with a P and an S pick of both
    // events; 25 observations are 12 stations and one phase of the next.
    let stations: String = (0..n)
        .map(|k| format!("S{k:02} {:.4} -120.0000\n", 36.0 + 0.03 * (k + 1) as f64))
        .collect();
    write_file(dir.join("station.dat"), &stations).unwrap();
    let ctl = Ph2dtControl {
        station_file: "station.dat".into(),
        phase_file: "order.pha".into(),
        config: Ph2dtConfig {
            min_weight: 0.0,
            max_dist: 500.0,
            max_sep: 10.0,
            max_ngh: 10,
            min_lnk: 1,
            min_obs: 1,
            max_obs: 25,
        },
    };
    write_file(dir.join("p.inp"), &format_ph2dt_inp(&ctl)).unwrap();
    let mut kept = [Vec::new(), Vec::new()];
    // Strides without a common factor with the 60 picks: 16 orders.
    for stride in (1..60).filter(|s| s % 2 != 0 && s % 3 != 0 && s % 5 != 0) {
        let mut text = String::new();
        for event in 1..=2 {
            text += &format!(
                "# 2020 1 1 0 {event} 0.00 36.0000 -120.0000 8.0{event} 1.0 0 0 0 {event}\n"
            );
            for i in 0..2 * n {
                let pick = i * stride % (2 * n);
                let (k, phase) = (pick / 2, ["P", "S"][pick % 2]);
                let time = (k + 1) as f64 * [0.5, 0.9][pick % 2] + 1.5;
                text += &format!("S{k:02} {time:.3} 1.000 {phase}\n");
            }
        }
        write_file(dir.join("order.pha"), &text).unwrap();
        ph2dt_both(&dir, "p.inp");
        let oracle = dt_ct_map(&read_file(dir.join("dt.ct")).unwrap());
        let phases = parse_phase(&text, &codes(&stations)).unwrap();
        let r = ph2dt(
            phases.events.view(),
            parse_stations(&stations).unwrap().view(),
            phases.picks.view(),
            &ctl.config,
        )
        .unwrap();
        let ours = dt_ct_map(
            &format_dt_ct(
                r.dt.view(),
                Col::from(&phases.events.id[..]),
                &codes(&stations),
            )
            .unwrap(),
        );
        for (map, kept) in [oracle, ours].iter().zip(&mut kept) {
            assert_eq!(map.len(), 25);
            let full = map.keys().filter(|k| k.2.as_str() < "S12").count();
            assert_eq!(full, 24, "the twelve nearest stations");
            let last: Vec<_> = map.keys().filter(|k| k.2 == "S12").collect();
            assert_eq!(last.len(), 1);
            kept.push(last[0].3.clone());
        }
    }
    eprintln!("phase at the cap: ph2dt {:?}, port {:?}", kept[0], kept[1]);
    assert!(kept[0].iter().any(|p| p == "P") && kept[0].iter().any(|p| p == "S"));
    assert!(kept[1].iter().all(|p| p == "S"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Picks of weight 0: ph2dt uses them from MINWGHT 0 on (rows of weight 0
/// when both picks weigh 0) and drops them for any positive MINWGHT
/// (PORTING.md). Example 1 with every pick at NCCBR of weight 0, so its
/// pairs shift the MAXOBS selection of the other stations; the oracle
/// writes 68 rows at NCCBR with MINWGHT 0 and none with 0.5.
#[test]
fn ph2dt_zero_weight_picks_match_oracle() {
    let Some(_) = program("ph2dt") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ph2dt-zero");
    copy(&ex.join("example1"), &dir, &["station.dat", "ph2dt.inp"]);
    let zero: String = read_file(ex.join("example1/El16.pha"))
        .unwrap()
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.first() == Some(&"NCCBR") {
                format!("{} {} 0.000 {}\n", f[0], f[1], f[3])
            } else {
                format!("{l}\n")
            }
        })
        .collect();
    write_file(dir.join("zero.pha"), &zero).unwrap();
    let mut ctl = parse_ph2dt_inp(&read_file(dir.join("ph2dt.inp")).unwrap()).unwrap();
    ctl.phase_file = "zero.pha".into();
    // (MINWGHT, observations, of them at NCCBR) of the oracle.
    for (min_weight, obs, at_zero) in [(0.0, 2012, 68), (0.5, 988, 0)] {
        ctl.config.min_weight = min_weight;
        let inp = format!("zero{min_weight}.inp");
        write_file(dir.join(&inp), &format_ph2dt_inp(&ctl)).unwrap();
        let (cmp, unexplained, _) = ph2dt_both(&dir, &inp);
        eprintln!("MINWGHT {min_weight}: {cmp:?}");
        assert!(unexplained.is_empty(), "{unexplained:?}");
        assert_eq!(
            cmp,
            DtComparison {
                common: obs,
                only_a: 0,
                only_b: 0,
                value_mismatches: 0
            },
            "MINWGHT {min_weight}"
        );
        let rows = read_file(dir.join("dt.ct")).unwrap();
        let nccbr: Vec<&str> = rows.lines().filter(|l| l.starts_with("NCCBR")).collect();
        assert_eq!(nccbr.len(), at_zero);
        assert!(
            nccbr
                .iter()
                .all(|l| l.split_whitespace().nth(3) == Some("0.0000"))
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// MINOBS above MAXOBS without flagged picks, and its strong neighbours:
/// the original tests MINOBS, and counts strong neighbours, on the
/// observations a pair could take before the MAXOBS cap. Ten events on a
/// north-south line (irregular spacing, so no separations tie), with P
/// picks at the first 1 to 8 of 8 stations along an east-west line; a pair
/// shares as many as the poorer event has.
#[test]
fn ph2dt_min_obs_counts_observations_before_max_obs() {
    let Some(_) = program("ph2dt") else { return };
    let dir = scratch_dir("ph2dt-min-obs");
    let lon_scale = 111.19 * 35f64.to_radians().cos();
    let stations: String = (0..8)
        .map(|s| {
            format!(
                "S{s:02} 35.00000 {:.5}\n",
                -118.0 + 5.0 * (s + 1) as f64 / lon_scale
            )
        })
        .collect();
    write_file(dir.join("station.dat"), &stations).unwrap();
    let mut phase = String::new();
    for (i, k) in [1, 2, 3, 4, 5, 6, 8, 8, 3, 4].into_iter().enumerate() {
        let lat = 35.0 + 0.1 * (i as f64).powf(1.37) / 111.19;
        phase += &format!(
            "# 2020 1 1 0 0 {i:.2} {lat:.5} -118.00000 5.0 1.0 0.1 0.1 0.1 {}\n",
            i + 1
        );
        for s in 0..k {
            let tt = 5.0 * (s + 1) as f64 / 6.0 + 0.003 * i as f64;
            phase += &format!("S{s:02} {tt:.4} 1.0 P\n");
        }
    }
    write_file(dir.join("phase.dat"), &phase).unwrap();
    // (MINOBS, MAXOBS, MAXNGH, pairs and observations of the oracle).
    for (min_obs, max_obs, max_ngh, pairs, obs) in [
        (4, 2, 20, 15, 30),
        (6, 3, 20, 3, 9),
        (8, 3, 20, 1, 3),
        (2, 1, 20, 36, 36),
        (4, 2, 1, 5, 10),
        (4, 2, 2, 8, 16),
        (3, 3, 1, 7, 21),
    ] {
        let inp = format!("p{min_obs}_{max_obs}_{max_ngh}.inp");
        write_file(
            dir.join(&inp),
            &format_ph2dt_inp(&Ph2dtControl {
                station_file: "station.dat".into(),
                phase_file: "phase.dat".into(),
                config: Ph2dtConfig {
                    min_weight: 0.0,
                    max_dist: 200.0,
                    max_sep: 20.0,
                    max_ngh,
                    min_lnk: 1,
                    min_obs,
                    max_obs,
                },
            }),
        )
        .unwrap();
        let (cmp, unexplained, stats) = ph2dt_both(&dir, &inp);
        let case = format!("MINOBS {min_obs}, MAXOBS {max_obs}, MAXNGH {max_ngh}");
        assert!(unexplained.is_empty(), "{case}: {unexplained:?}");
        assert_eq!(
            cmp,
            DtComparison {
                common: obs,
                only_a: 0,
                only_b: 0,
                value_mismatches: 0
            },
            "{case}"
        );
        assert_eq!(stats.linked_pairs, pairs, "{case}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn example1(dir: &Path, ex: &Path) {
    copy(
        &ex.join("example1"),
        dir,
        &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
    );
}

#[test]
fn example1_hypodd_svd_matches_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-svd");
    example1(&dir, &ex);
    let (oracle, port) = run_both(&dir, "hypoDD.inp");
    let ours = &port.reloc;
    assert_eq!(oracle.id.len(), 16);
    let s = stats(&location_differences(&oracle, ours));
    let c = column_differences(&oracle, ours);
    eprintln!("example1 SVD: {s:?} {c:?}");
    // Caps by the rule of PORTING.md (1.3 x measured; for printed
    // quantities at least measured + one print unit + 5%). Measured: RMS
    // 0.30 / 0.35 m, max 0.53 / 1 m (horizontal positions print to 0.1 m,
    // depths to 1 m; before the distance taper 2.12 / 3.98 m and 3.48 /
    // 11 m); origin times 5.0 ms beyond half the print resolution (1 ms);
    // counts 2.5%; RMS columns 1 ms (printed to 1 ms).
    assert!(
        s.rms_h < 0.41 && s.rms_z < 1.4 && s.max_h < 0.69 && s.max_z < 2.05,
        "{s:?}"
    );
    assert!(
        c.time < 6.5e-3 && c.counts < 0.033 && c.rms < 2.05e-3,
        "{c:?}"
    );
    // Errors after five sets: single ratios spread with the locations
    // (measured 0.9845 to 1.0110, 0.984 to 1.157 before the distance
    // taper; caps 1.3 x the deviations from 1); example1_svd_error_scale
    // pins the scale.
    let ratios = error_ratios(&oracle, &port, 0.0);
    eprintln!(
        "example1 SVD error ratios {:.4} to {:.4}",
        ratios[0],
        ratios[ratios.len() - 1]
    );
    assert_eq!(ratios.len(), 48);
    assert!(
        ratios.iter().all(|r| (0.9798..1.0143).contains(r)),
        "{ratios:?}"
    );
    // Measured: 0.51 and 0.58 units; SVD prints no CND.
    iterations_agree(&dir, &port.log, [0.67, 0.76, 0.0]);
    // The first four iterations agree to the print precision (measured RMS
    // up to 0.40 m horizontally and 0.50 m in depth; bounds 35% above).
    first_iterations_agree(&dir, "hypoDD.inp", &[(0.54, 0.68); 4], 16);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Ratios of the oracle's errors (printed to 0.1 m) to the port's
/// unrounded ones, over events and components, for oracle errors of at
/// least `min` m; sorted.
fn error_ratios(oracle: &RelocTable, port: &Port, min: f64) -> Vec<f64> {
    let mut ratios = Vec::new();
    for (i, _) in matched(oracle, &port.reloc) {
        let k = port.row[&oracle.id[i]];
        let e = &port.events;
        for (a, b) in [
            (&oracle.ex, &e.ex),
            (&oracle.ey, &e.ey),
            (&oracle.ez, &e.ez),
        ] {
            let r = finite(a[i] / b[k], "error ratio");
            if a[i] >= min {
                ratios.push(r);
            }
        }
    }
    ratios.sort_by(f64::total_cmp);
    ratios
}

/// The SVD error scale: after one iteration from the same start both
/// programs have the same system, so the error ratios are uniform. Their
/// median distinguishes 1.96 from 2 sigma and M - 4N from M degrees of
/// freedom (2% and 1%). All 48 errors exceed 5 m, so that their rounding
/// to 0.1 m stays under 1%; the ratios lie within 0.15% of 1.
#[test]
fn example1_svd_error_scale() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-scale");
    example1(&dir, &ex);
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    ctl.config.iterations.truncate(1);
    write_file(dir.join("one.inp"), &format_hypodd_inp(&ctl)).unwrap();
    let (oracle, port) = run_both(&dir, "one.inp");
    let ratios = error_ratios(&oracle, &port, 5.0);
    eprintln!("example1 SVD, one iteration: error ratios {ratios:?}");
    assert_eq!(ratios.len(), 48);
    let median = ratios[ratios.len() / 2];
    // Measured: median 1.00028, all within 0.00142 of 1; caps 1.3 x.
    assert!((median - 1.0).abs() < 0.00037, "{median}");
    assert!(
        ratios.iter().all(|r| (r - 1.0).abs() < 0.00185),
        "{ratios:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn example1_hypodd_lsqr_matches_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-lsqr");
    example1(&dir, &ex);
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    ctl.config.solver = Solver::Lsqr;
    write_file(dir.join("lsqr.inp"), &format_hypodd_inp(&ctl)).unwrap();
    let (oracle, port) = run_both(&dir, "lsqr.inp");
    let ours = &port.reloc;
    let s = stats(&location_differences(&oracle, ours));
    let c = column_differences(&oracle, ours);
    eprintln!("example1 LSQR: {s:?} {c:?}");
    // Caps by the rule of PORTING.md. Measured: RMS 0.34 / 0.43 m, max
    // 0.57 / 1 m (before the distance taper 1.74 / 2.59 m and 5.12 /
    // 6 m); origin times within half the print resolution (0 ms beyond
    // it), counts 1.2%, RMS columns 0 ms.
    assert!(
        s.rms_h < 0.45 && s.rms_z < 1.49 && s.max_h < 0.75 && s.max_z < 2.05,
        "{s:?}"
    );
    assert!(
        c.time < 1.05e-3 && c.counts < 0.016 && c.rms < 1.05e-3,
        "{c:?}"
    );
    // Measured: 0.50 and 1.2 units (DT), CND 6.4%.
    iterations_agree(&dir, &port.log, [0.65, 1.6, 0.084]);
    // LSQR errors are not reported by default (written as 0).
    assert!(ours.ex.iter().chain(&ours.ez).all(|&e| e == 0.0));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Example 2 (308 events, LSQR, events on layer boundaries).
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn example2_hypodd_lsqr_statistics() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex2");
    copy(
        &ex.join("example2"),
        &dir,
        &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
    );
    let (oracle, port) = run_both(&dir, "hypoDD.inp");
    let d = location_differences(&oracle, &port.reloc);
    let mut h: Vec<f64> = d.iter().map(|v| v[0].hypot(v[1])).collect();
    let mut z: Vec<f64> = d.iter().map(|v| v[2].abs()).collect();
    h.sort_by(f64::total_cmp);
    z.sort_by(f64::total_cmp);
    let (mh, mz) = (h[h.len() / 2], z[z.len() / 2]);
    eprintln!(
        "example2: median h {mh:.3} m, median z {mz:.3} m, {:?}",
        stats(&d)
    );
    // Measured: median 0.346 / 2.0 m (11.29 / 47.0 m before the distance
    // taper, issue #37), RMS 0.77 / 5.99 m, max 4.87 / 49 m; caps 1.3 x,
    // and for the median depth, printed to 1 m, the measurement plus 1.05
    // print units.
    let s = stats(&d);
    assert!(mh < 0.46 && mz < 3.05, "{mh} {mz}");
    assert!(
        s.rms_h < 1.0 && s.rms_z < 7.8 && s.max_h < 6.4 && s.max_z < 64.0,
        "{s:?}"
    );
    // Measured: 0.50 and 2.6 units (DZ), CND 8.1%.
    iterations_agree(&dir, &port.log, [0.65, 3.4, 0.11]);
    // The first iteration agrees to the print precision (measured RMS
    // 0.26 m horizontally, 0.46 m in depth; bounds 35% above). Without the
    // boundary rule of the ray tracer it differs by 2.6 m (PORTING.md).
    first_iterations_agree(&dir, "hypoDD.inp", &[(0.35, 0.62)], h.len());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Example 3 (517 events, 25 LSQR iterations) pins the data removal rules:
/// residual and distance cutoffs remove data for good, and so does a
/// weight below 1e-5 after reweighting (the catalog weights of the last
/// two sets are 0.001 and 0.0005).
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn example3_hypodd_removal_rules() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex3");
    copy(
        &ex.join("example3"),
        &dir,
        &[
            "dt.cc.w1.cc70.n4-40.nn25",
            "dt.ct",
            "event.sel",
            "station.sel",
            "hypoDD.inp",
        ],
    );
    let (oracle, port) = run_both(&dir, "hypoDD.inp");
    assert_eq!(matched(&oracle, &port.reloc).len(), 517);
    let d = location_differences(&oracle, &port.reloc);
    let mut h: Vec<f64> = d.iter().map(|v| v[0].hypot(v[1])).collect();
    let mut z: Vec<f64> = d.iter().map(|v| v[2].abs()).collect();
    h.sort_by(f64::total_cmp);
    z.sort_by(f64::total_cmp);
    let (mh, mz) = (h[h.len() / 2], z[z.len() / 2]);
    let s = stats(&d);
    eprintln!("example3 after 25 iterations: median h {mh:.3} m, z {mz:.3} m, {s:?}");
    // Measured: median 0.56 / 1.0 m (0.8 / 1.0 m before the residual cutoff
    // counted the pairs WDCC removes, issue #82; 36 / 57 m before the
    // distance taper), RMS 35.9 / 7.0 m, max 700 / 112 m (one event each:
    // the ray tolerance, PORTING.md); caps 1.3 x or less, and for the median
    // depth, printed to 1 m, the measurement plus 1.05 print units.
    assert!(mh < 0.73 && mz < 2.05, "{mh} {mz}");
    assert!(
        s.rms_h < 46.4 && s.rms_z < 10.8 && s.max_h < 888.0 && s.max_z < 148.0,
        "{s:?}"
    );
    // Iterations 1 to 3 agree to the print precision (measured RMS 0.32 to
    // 0.38 m horizontally and 0.40 to 0.59 m in depth; bounds 35% above
    // the largest).
    first_iterations_agree(&dir, "hypoDD.inp", &[(0.51, 0.8); 3], 517);
    // Measured: 0.51 and 1.6 units (DZ), CND 6.5%.
    iterations_agree(&dir, &port.log, [0.66, 2.0, 0.085]);
    // Observations used in the last iteration, by type.
    let oracle_res = parse_res(&read_file(dir.join("hypoDD.res")).unwrap()).unwrap();
    let (a, b) = (kind_counts(&oracle_res), kind_counts(&port.res));
    eprintln!("res counts: oracle {a:?}, port {b:?}");
    for k in 0..4 {
        let rel = (a[k] as f64 - b[k] as f64).abs() / a[k] as f64;
        // Measured at most 0.041% (ct S, 2 rows; 0.455%, cc S, before the
        // residual cutoff counted the pairs WDCC removes); cap 0.1%.
        assert!(rel < 0.001, "type {}: {} vs {}", k + 1, a[k], b[k]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_catalog_matches_oracle() {
    let Some(_) = program("ph2dt") else { return };
    let Some(_) = program("hypoDD") else { return };
    let dir = scratch_dir("synthetic");
    let cfg = SyntheticConfig {
        n_events: 25,
        n_stations: 14,
        pick_noise: 0.01,
        seed: 11,
        ..Default::default()
    };
    let s = generate(&cfg).unwrap();
    write_file(
        dir.join("station.dat"),
        &format_stations(&s.stations.code, s.stations.view()).unwrap(),
    )
    .unwrap();
    write_file(
        dir.join("phase.dat"),
        &format_phase(s.catalog.view(), s.picks.view(), &s.stations.code).unwrap(),
    )
    .unwrap();
    let p = Ph2dtConfig {
        max_dist: 200.0,
        max_sep: 5.0,
        max_ngh: 10,
        min_lnk: 8,
        min_obs: 8,
        max_obs: 40,
        min_weight: 0.0,
    };
    write_file(
        dir.join("ph2dt.inp"),
        &format_ph2dt_inp(&Ph2dtControl {
            station_file: "station.dat".into(),
            phase_file: "phase.dat".into(),
            config: p.clone(),
        }),
    )
    .unwrap();
    let (cmp, unexplained, _) = ph2dt_both(&dir, "ph2dt.inp");
    assert!(unexplained.is_empty(), "{unexplained:?}");
    eprintln!("synthetic ph2dt: {cmp:?}");
    assert!(cmp.common > 1000);
    assert_eq!((cmp.only_a, cmp.only_b, cmp.value_mismatches), (0, 0, 0));
    let stations = parse_stations(&read_file(dir.join("station.dat")).unwrap()).unwrap();
    let phases = parse_phase(&read_file(dir.join("phase.dat")).unwrap(), &stations.code).unwrap();

    // hypoDD on the oracle's dt.ct and the catalog, SVD and LSQR.
    write_file(
        dir.join("event.dat"),
        &format_events(phases.events.view()).unwrap(),
    )
    .unwrap();
    let set = |damp| IterationSet {
        niter: 4,
        wt_ccp: -9.0,
        wt_ccs: -9.0,
        wr_ct: 8.0,
        wd_ct: 5.0,
        damp,
        ..Default::default()
    };
    for (solver, name) in [(Solver::Svd, "svd"), (Solver::Lsqr, "lsqr")] {
        let control = HypoddControl {
            files: HypoddFiles {
                dt_ct: Some("dt.ct".into()),
                events: Some("event.dat".into()),
                stations: Some("station.dat".into()),
                loc: Some(format!("{name}.loc")),
                reloc: Some(format!("{name}.reloc")),
                ..Default::default()
            },
            config: HypoddConfig {
                data: DataTypes::Catalog,
                min_ds: -999.0,
                max_ds: -999.0,
                max_gap: -999.0,
                solver,
                iterations: vec![set(5.0), set(5.0)],
                cluster: 1,
                ..HypoddConfig::new(cfg.model.clone())
            },
        };
        write_file(
            dir.join(format!("{name}.inp")),
            &format_hypodd_inp(&control),
        )
        .unwrap();
        let (oracle, port) = run_both(&dir, &format!("{name}.inp"));
        let d = location_differences(&oracle, &port.reloc);
        let n = d.len() as f64;
        let mean: Vec<f64> = (0..3)
            .map(|c| d.iter().map(|v| v[c]).sum::<f64>() / n)
            .collect();
        let rel: Vec<[f64; 3]> = d
            .iter()
            .map(|v| [v[0] - mean[0], v[1] - mean[1], v[2] - mean[2]])
            .collect();
        let s = stats(&rel);
        let c = column_differences(&oracle, &port.reloc);
        eprintln!("synthetic {name}: centroid shift {mean:?} m; relative {s:?}; {c:?}");
        // SVD holds the mean shift at zero; LSQR leaves the centroid free,
        // and its depth is the least constrained quantity. Caps by the rule
        // of PORTING.md, with print units of 0.1 m horizontally (1e-6
        // degrees), 1 m in depth and 1 ms in time; counts (measured equal)
        // within 1%. Measured, SVD: centroid 0.007 / 0.022 / 0 m, relative
        // RMS 0.384 / 0 m, max 0.630 / 0 m, times 3 ms beyond half the
        // print resolution, RMS columns equal. LSQR: centroid 0.088 / 0.053
        // / 0.8 m, relative RMS 0.400 / 0.4 m, max 0.653 / 0.8 m, 3 ms,
        // RMS columns equal.
        let (centroid, rms, max) = if solver == Solver::Svd {
            ([0.13, 0.13, 1.05], [0.5, 1.05], [0.82, 1.05])
        } else {
            ([0.2, 0.2, 1.85], [0.52, 1.45], [0.85, 1.85])
        };
        assert!((0..3).all(|k| mean[k].abs() < centroid[k]), "{mean:?}");
        assert!(
            s.rms_h < rms[0] && s.rms_z < rms[1] && s.max_h < max[0] && s.max_z < max[1],
            "{s:?}"
        );
        assert!(
            c.time < 4.05e-3 && c.counts < 0.01 && c.rms < 1.05e-3,
            "{c:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// hypoDD.res's final weights against WGHT x WT(type): (kind, ratio,
/// taper of the row's separation at the distance cutoffs `wd` = (WDCC,
/// WDCT) km, the weight's distance from the untapered one in units of the
/// print precision: half a unit of WGHT's fourth decimal times WT(type),
/// plus half a unit of WT's sixth).
fn res_ratios(t: &ResTable, set: &IterationSet, wd: (f64, f64)) -> Vec<(i64, f64, f64, f64)> {
    let wt = [set.wt_ccp, set.wt_ccs, set.wt_ctp, set.wt_cts];
    (0..t.kind.len())
        .filter(|&i| t.weight_apriori[i] > 0.0)
        .map(|i| {
            let (cc, k) = (t.kind[i] <= 2, t.kind[i] as usize - 1);
            let (e, cut) = if cc { (5, wd.0) } else { (3, wd.1) };
            let taper = (1.0 - (t.separation[i] / cut).powi(e)).max(0.0).powi(e);
            let untapered = t.weight_apriori[i] * wt[k];
            let off = (t.weight[i] - untapered).abs() / (5e-5 * wt[k] + 5e-7);
            (t.kind[i], t.weight[i] / untapered, taper, off)
        })
        .collect()
}

/// Final weights of the data both programs use in the last iteration,
/// matched by event pair, station and type: (kind, oracle, port) of each
/// row in both, and the rows only the oracle and only the port use.
fn matched_weights(oracle: &ResTable, port: &ResTable) -> (Vec<(i64, f64, f64)>, usize, usize) {
    let key = |t: &ResTable, i: usize| (t.id1[i], t.id2[i], t.station[i].clone(), t.kind[i]);
    let ours: HashMap<_, f64> = (0..port.kind.len())
        .map(|i| (key(port, i), port.weight[i]))
        .collect();
    assert_eq!(ours.len(), port.kind.len(), "repeated port rows");
    let pairs: Vec<_> = (0..oracle.kind.len())
        .filter_map(|i| {
            ours.get(&key(oracle, i))
                .map(|&w| (oracle.kind[i], oracle.weight[i], w))
        })
        .collect();
    let (only_oracle, only_port) = (oracle.kind.len() - pairs.len(), ours.len() - pairs.len());
    (pairs, only_oracle, only_port)
}

/// Largest differences, cross-correlation and catalog, between the final
/// weights of hypoDD.res and the port's after two iterations of example 2
/// (`example2_distance_weights_match_oracle`): 1.3 times the measured
/// 5.93e-4 and 3.61e-4. They come from the locations, which differ by
/// below a metre after the first iteration: the cc taper's slope is at
/// most 1.44e-3 per metre of separation for WDCC = 2 km (at 0.70 WDCC).
const CC_SLACK: f64 = 7.7e-4;
const CT_SLACK: f64 = 4.7e-4;

/// One iteration set: P weight 1, S weight 0.5 for both data types, no
/// residual reweighting, the distance cutoffs `wd` = (WDCC, WDCT) km.
fn distance_set(niter: usize, wd: (f64, f64), damp: f64) -> IterationSet {
    IterationSet {
        niter,
        wd_cc: wd.0,
        wd_ct: wd.1,
        damp,
        ..Default::default()
    }
}

/// The distance cutoffs of the first iteration set act before the clusters
/// are formed (PORTING.md, *First distance cutoff*): with WDCC 0.3 and WDCT
/// 0.6 km, example 2 falls into two clusters in both programs, with the same
/// events in each.
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn example2_first_distance_cutoff_matches_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex2-first-cutoff");
    copy(
        &ex.join("example2"),
        &dir,
        &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
    );
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    ctl.config.iterations[0].wd_cc = 0.3;
    ctl.config.iterations[0].wd_ct = 0.6;
    write_file(dir.join("first.inp"), &format_hypodd_inp(&ctl)).unwrap();
    let (oracle, port) = run_both(&dir, "first.inp");
    let members = |t: &RelocTable| {
        let mut m: Vec<(i64, i64)> = t
            .cluster
            .iter()
            .copied()
            .zip(t.id.iter().copied())
            .collect();
        m.sort_unstable();
        m
    };
    assert_eq!(members(&oracle), members(&port.reloc));
    // The second cluster of both loses its events later; hypoDD's log and the
    // port's table still have it.
    let log = oracle_log(&dir);
    let mut sizes = [0; 2];
    for &c in port.events.cluster.iter().filter(|&&c| c > 0) {
        sizes[c as usize - 1] += 1;
    }
    assert_eq!(sizes, [302, 4]);
    for (k, n) in sizes.iter().enumerate() {
        let want = ["Cluster", &format!("{}:", k + 1), &n.to_string(), "events"].map(str::to_owned);
        let found = log
            .lines()
            .any(|l| l.split_whitespace().take(4).eq(want.iter()));
        assert!(found, "{want:?} not in hypoDD's log");
    }
    let s = stats(&location_differences(&oracle, &port.reloc));
    eprintln!(
        "example 2, first-set cutoffs: {} events, {s:?}",
        oracle.id.len()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The distance cutoffs WDCC and WDCT against hypoDD's final weights on
/// example 2 (issue #37). In the first iteration of a run they only remove
/// the pairs beyond them; from the second successful one on they also
/// taper the others, by (1 - (s/WDCC)^5)^5 for cross-correlation data and
/// (1 - (s/WDCT)^3)^3 for catalog data, s the separation at the start of
/// the iteration (PORTING.md).
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn example2_distance_weights_match_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex2-distance");
    copy(
        &ex.join("example2"),
        &dir,
        &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
    );
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let wd = (2.0, 4.0);
    let mut untapered_rows = 0;
    for niter in [1, 2] {
        let set = distance_set(niter, wd, 80.0);
        ctl.config.iterations = vec![set];
        let inp = format!("distance{niter}.inp");
        write_file(dir.join(&inp), &format_hypodd_inp(&ctl)).unwrap();
        let (_, port) = run_both(&dir, &inp);
        let res = ctl.files.res.as_ref().unwrap();
        let oracle = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
        let (pairs, only_oracle, only_port) = matched_weights(&oracle, &port.res);
        let worst = |cc: bool| {
            pairs
                .iter()
                .filter(|p| (p.0 <= 2) == cc)
                .map(|p| (p.1 - p.2).abs())
                .fold(0.0, f64::max)
        };
        let (cc, ct) = (worst(true), worst(false));
        let tapered = res_ratios(&oracle, &set, wd)
            .iter()
            .filter(|r| r.1 < 0.9)
            .count();
        eprintln!(
            "example 2, {niter} iteration(s): {} rows matched, {only_oracle} only the \
             oracle's, {only_port} only the port's, {tapered} oracle weights tapered below \
             0.9, cc weights within {cc:.2e}, ct within {ct:.2e}",
            pairs.len()
        );
        if niter == 1 {
            // No taper: the same rows, with the same weights to the
            // printed digits.
            untapered_rows = oracle.kind.len();
            assert_eq!((only_oracle, only_port), (0, 0));
            assert_eq!(tapered, 0);
            assert!(cc <= 1.5e-6 && ct <= 1.5e-6, "{cc} {ct}");
        } else {
            // The same rows (measured), the light ones removed in both.
            assert_eq!((only_oracle, only_port), (0, 0));
            assert!(tapered > 1000, "{tapered}");
            assert!(cc < CC_SLACK && ct < CT_SLACK, "{cc} {ct}");
        }
    }
    // A first iteration damped so hard that no event moves: the second,
    // tapered, starts from the catalog locations in both programs (in the
    // oracle's single-precision coordinates), and the weights agree to the
    // printed digits.
    ctl.config.iterations = vec![distance_set(1, wd, 1e9), distance_set(1, wd, 80.0)];
    write_file(dir.join("frozen.inp"), &format_hypodd_inp(&ctl)).unwrap();
    let (_, port) = run_both_with(&dir, "frozen.inp", true);
    let res = ctl.files.res.as_ref().unwrap();
    let oracle = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
    let (pairs, only_oracle, only_port) = matched_weights(&oracle, &port.res);
    let set = distance_set(1, wd, 80.0);
    let tapered = res_ratios(&oracle, &set, wd)
        .iter()
        .filter(|r| r.1 < 0.9)
        .count();
    let worst = pairs.iter().map(|p| (p.1 - p.2).abs()).fold(0.0, f64::max);
    let over = pairs.iter().filter(|p| (p.1 - p.2).abs() > 1.5e-6).count();
    eprintln!(
        "example 2, a frozen first iteration: {} rows matched, {only_oracle} only the \
         oracle's, {only_port} only the port's, {tapered} oracle weights tapered below 0.9, \
         weights within {worst:.2e} ({over} beyond 1.5e-6)",
        pairs.len()
    );
    // 99.65% of the weights agree to the print digit (1.5e-6 with the
    // rounding of both), and all within 9.0e-6: the oracle's
    // single-precision arithmetic of the separations (mm) remains.
    // The same rows: those the taper takes below 1e-5 (measured 116) are
    // removed in both.
    assert_eq!((only_oracle, only_port), (0, 0));
    assert!(
        untapered_rows - pairs.len() > 100,
        "{untapered_rows} {}",
        pairs.len()
    );
    assert!(tapered > 1000, "{tapered}");
    assert!(over * 200 < pairs.len(), "{over} of {}", pairs.len());
    assert!(worst <= 1.2e-5, "{worst}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// In a set with any cutoff on, hypoDD removes the data of either type
/// whose weight is below 1e-5 for the rest of the run, from the set's
/// first iteration on, negative weights included (black-box finding,
/// PORTING.md, *Light data*). Example 2: the rows in use at the end of the
/// data named, by the cutoff that is on; with WTCCS 1e-6 the cc S rows,
/// with WTCCP and WTCCS -999 all cc rows, and with WTCTS 1e-6
/// the ct S rows, each also with no cutoff, where they are kept.
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn example2_light_data_removal_matches_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex2-light");
    copy(
        &ex.join("example2"),
        &dir,
        &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
    );
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let light = |niter: usize, edit: fn(&mut IterationSet)| {
        let mut s = IterationSet {
            niter,
            wt_ccp: 0.01,
            wt_ccs: 1e-6,
            damp: 80.0,
            ..Default::default()
        };
        edit(&mut s);
        s
    };
    fn negative(s: &mut IterationSet) {
        s.wt_ccp = -999.0;
        s.wt_ccs = -999.0;
    }
    // (case, sets, the IDX kinds counted (1 ccP .. 4 ctS, less 1), kept)
    const CC_S: &[usize] = &[1];
    const CC: &[usize] = &[0, 1];
    const CT_S: &[usize] = &[3];
    let cases: [(&str, Vec<IterationSet>, &[usize], bool); 12] = [
        (
            "no cutoff, two iterations",
            vec![light(2, |_| {})],
            CC_S,
            true,
        ),
        ("WDCT 4 km", vec![light(1, |s| s.wd_ct = 4.0)], CC_S, false),
        ("WDCC 2 km", vec![light(1, |s| s.wd_cc = 2.0)], CC_S, false),
        ("WRCT 6", vec![light(1, |s| s.wr_ct = 6.0)], CC_S, false),
        ("WRCC 6", vec![light(1, |s| s.wr_cc = 6.0)], CC_S, false),
        (
            "WDCT 4 km, then a set without cutoffs and WTCCS 1",
            vec![light(1, |s| s.wd_ct = 4.0), light(1, |s| s.wt_ccs = 1.0)],
            CC_S,
            false,
        ),
        ("cc -999, no cutoff", vec![light(1, negative)], CC, true),
        (
            "cc -999, WRCT 6",
            vec![light(1, |s| {
                negative(s);
                s.wr_ct = 6.0
            })],
            CC,
            false,
        ),
        (
            "cc -999, WDCT 4 km",
            vec![light(1, |s| {
                negative(s);
                s.wd_ct = 4.0
            })],
            CC,
            false,
        ),
        (
            "WTCTS 1e-6, no cutoff",
            vec![light(1, |s| s.wt_cts = 1e-6)],
            CT_S,
            true,
        ),
        (
            "WTCTS 1e-6, WDCC 2 km",
            vec![light(1, |s| {
                s.wt_cts = 1e-6;
                s.wd_cc = 2.0
            })],
            CT_S,
            false,
        ),
        (
            "WTCTS 1e-6, WRCC 6",
            vec![light(1, |s| {
                s.wt_cts = 1e-6;
                s.wr_cc = 6.0
            })],
            CT_S,
            false,
        ),
    ];
    for (k, (name, sets, kinds, kept)) in cases.into_iter().enumerate() {
        ctl.config.iterations = sets;
        let inp = format!("light{k}.inp");
        write_file(dir.join(&inp), &format_hypodd_inp(&ctl)).unwrap();
        let (_, port) = run_both(&dir, &inp);
        let res = ctl.files.res.as_ref().unwrap();
        let oracle = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
        let count = |res: &ResTable| -> usize {
            let n = kind_counts(res);
            kinds.iter().map(|&i| n[i]).sum()
        };
        let (o, p) = (count(&oracle), count(&port.res));
        eprintln!("example 2 light data, {name}: rows {kinds:?}, oracle {o}, port {p}");
        assert_eq!(o, p, "{name}");
        assert_eq!(o > 0, kept, "{name}: {o}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// hypoDD repeats an iteration without its air quakes as the first one:
/// the distance cutoffs do not taper it (black-box finding, PORTING.md).
/// Example 1 with every catalog depth 9.5 km shallower and one iteration:
/// air quakes in the first try, and the final weights untapered.
#[test]
fn example1_airquake_repeat_is_not_tapered() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-aq");
    example1(&dir, &ex);
    let mut events = parse_events(&read_file(dir.join("event.sel")).unwrap()).unwrap();
    events.depth.iter_mut().for_each(|z| *z -= 9.5);
    write_file(
        dir.join("event.sel"),
        &format_events(events.view()).unwrap(),
    )
    .unwrap();
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let wd = (1.0, 1.5);
    let set = distance_set(1, wd, 20.0);
    ctl.config.iterations = vec![set];
    write_file(dir.join("aq.inp"), &format_hypodd_inp(&ctl)).unwrap();
    let (_, port) = run_both(&dir, "aq.inp");
    let res = ctl.files.res.as_ref().unwrap();
    let oracle = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
    // Both try iteration 1, find air quakes and repeat it.
    // Measured: 2.2 (CC) and 4.9 units (DZ).
    iterations_agree(&dir, &port.log, [2.9, 6.4, 0.0]);
    assert!(port.log.airquakes[0] > 0, "{:?}", port.log.airquakes);
    assert_eq!(port.log.iteration, [1, 2]);
    assert_eq!(port.log.successful, [0, 1]);
    for (name, t) in [("oracle", &oracle), ("port", &port.res)] {
        let r = res_ratios(t, &set, wd);
        let worst = r.iter().map(|r| r.3).fold(0.0, f64::max);
        let tapers = r.iter().filter(|r| r.2 < 0.9).count();
        eprintln!(
            "example 1 with air quakes, {name}: {} rows, weights within {worst:.2} print \
             units of untapered, {tapers} would taper below 0.9",
            r.len()
        );
        assert!(worst <= 1.0 + 1e-9, "{name}: {worst}");
        assert!(tapers > 100, "{name}: {tapers}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The MAD of a residual cutoff is taken over the data in use before the
/// iteration (PORTING.md, *Cutoff c*; issue #82). The pairs that WDCC and
/// WDCT remove in an iteration do not count in the first (example 2) but do
/// after a successful one (example 2 behind an iteration in which nothing
/// moves), and so do those of the air quakes just removed (example 1 with
/// shallow events). Every case reweights at the catalog locations, so the
/// final weights show the cutoff.
#[test]
#[ignore = "slow in debug builds; run with --release --include-ignored"]
fn residual_cutoff_counts_the_data_dropped_in_the_iteration() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    // The caps are 1.3 times the largest difference measured, 3.95e-4,
    // 2.42e-3 and 1.31e-4. With the other rule each case is out: 0.35, 0.33
    // and 0.10.
    let none = f64::INFINITY;
    for (name, wd, rise, frozen, cap, oracle_rows) in [
        ("example2", (1.0, 2.0), 0.0, false, 5.1e-4, 1),
        ("example2", (0.3, 0.6), 0.0, true, 3.1e-3, 4),
        ("example1", (none, none), 9.5, false, 1.7e-4, 0),
    ] {
        let dir = scratch_dir(&format!("cutoff-{name}"));
        if name == "example1" {
            example1(&dir, &ex);
        } else {
            copy(
                &ex.join(name),
                &dir,
                &["dt.cc", "dt.ct", "event.sel", "station.sel", "hypoDD.inp"],
            );
        }
        let mut events = parse_events(&read_file(dir.join("event.sel")).unwrap()).unwrap();
        events.depth.iter_mut().for_each(|z| *z -= rise);
        write_file(
            dir.join("event.sel"),
            &format_events(events.view()).unwrap(),
        )
        .unwrap();
        let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
        let set = IterationSet {
            wr_cc: 3.0,
            wr_ct: 3.0,
            ..distance_set(1, wd, 80.0)
        };
        // A first iteration in which nothing moves and nothing is removed.
        let still = distance_set(1, (none, none), 1e9);
        ctl.config.iterations = if frozen { vec![still, set] } else { vec![set] };
        write_file(dir.join("cutoff.inp"), &format_hypodd_inp(&ctl)).unwrap();
        let (_, port) = run_both_with(&dir, "cutoff.inp", true);
        let res = ctl.files.res.as_ref().unwrap();
        let oracle = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
        let (pairs, only_oracle, only_port) = matched_weights(&oracle, &port.res);
        let worst = pairs.iter().map(|p| (p.1 - p.2).abs()).fold(0.0, f64::max);
        eprintln!(
            "{name}, residual cutoff: {} rows matched, {only_oracle} only the oracle's, \
             {only_port} only the port's, air quakes {:?}, weights within {worst:.2e}",
            pairs.len(),
            port.log.airquakes,
        );
        assert_eq!(port.log.airquakes[0] > 0, rise > 0.0);
        assert!(worst < cap, "{name}: {worst}");
        // The oracle's few rows more have a weight at the 1e-5 below which
        // data are removed (measured at most 1.1e-5).
        assert!(only_oracle <= oracle_rows && only_port == 0);
        let key = |t: &ResTable, i: usize| (t.id1[i], t.id2[i], t.station[i].clone(), t.kind[i]);
        let ours: std::collections::HashSet<_> = (0..port.res.kind.len())
            .map(|i| key(&port.res, i))
            .collect();
        for i in (0..oracle.kind.len()).filter(|&i| !ours.contains(&key(&oracle, i))) {
            assert!(oracle.weight[i] < 2e-5, "{name}: {}", oracle.weight[i]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// hypoDD's numbers for clusters of one size, and its count of successful
/// iterations, which is the cluster's (black-box findings, PORTING.md,
/// *Cluster numbers* and *Distance cutoff*). Example 1 twice, the copy's
/// ids 1e8 larger and no link between the two, CID 0 and one iteration
/// with distance cutoffs; then two events of the copy renumbered.
#[test]
fn equal_clusters_match_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-twice");
    example1(&dir, &ex);
    let read = |name: &str| read_file(dir.join(name)).unwrap();
    let events = parse_events(&read("event.sel")).unwrap();
    let dt = ["dt.cc", "dt.ct"].map(|name| (name, read(name)));
    let mut ctl = parse_hypodd_inp(&read("hypoDD.inp")).unwrap();
    let wd = (1.0, 1.5);
    let set = distance_set(1, wd, 20.0);
    ctl.config.iterations = vec![set];
    ctl.config.solver = Solver::Lsqr;
    ctl.config.cluster = 0;
    write_file(dir.join("twice.inp"), &format_hypodd_inp(&ctl)).unwrap();
    // (case, ids of the copy that differ from id + 1e8, copy first)
    let cases = [
        ("copy + 1e8", vec![], true),
        // The copy now has the smallest id.
        ("38520 is 1", vec![(38520, 1)], true),
        // 38520 and 38542 are a linked pair: the smallest of the larger ids
        // of the links is 38542 in example 1 and 38000 in the copy.
        (
            "38520 is 1, 38542 is 38000",
            vec![(38520, 1), (38542, 38000)],
            false,
        ),
    ];
    for (name, renumbered, copy_first) in cases {
        let copy_id = |id: i64| {
            let new = renumbered.iter().find(|r| r.0 == id).map(|r| r.1);
            new.unwrap_or(id + 100_000_000)
        };
        let mut copy = events.clone();
        copy.id.iter_mut().for_each(|id| *id = copy_id(*id));
        let both = [&events, &copy].map(|e| format_events(e.view()).unwrap());
        write_file(dir.join("event.sel"), &both.concat()).unwrap();
        for (file, text) in &dt {
            let mut both = text.clone();
            for line in text.lines() {
                if let Some(head) = line.strip_prefix('#') {
                    let f: Vec<&str> = head.split_whitespace().collect();
                    let [a, b] = [0, 1].map(|k| copy_id(f[k].parse().unwrap()));
                    both += &format!("# {a} {b} {}\n", f[2..].join(" "));
                } else {
                    both += line;
                    both.push('\n');
                }
            }
            write_file(dir.join(file), &both).unwrap();
        }
        let (oracle, port) = run_both(&dir, "twice.inp");
        let numbers = |t: &RelocTable| -> BTreeMap<i64, i64> {
            t.id.iter()
                .copied()
                .zip(t.cluster.iter().copied())
                .collect()
        };
        let (o, p) = (numbers(&oracle), numbers(&port.reloc));
        assert_eq!(o, p, "{name}");
        assert_eq!(o.len(), 2 * events.id.len(), "{name}");
        let (first, second) = if copy_first {
            (&copy, &events)
        } else {
            (&events, &copy)
        };
        for (number, members) in [(1, first), (2, second)] {
            assert!(members.id.iter().all(|id| o[id] == number), "{name}: {o:?}");
        }
        // hypoDD.res holds the rows of the last cluster only, and the port's
        // table those of both. The second cluster's first iteration is its
        // first successful one, and no weight of either is tapered.
        let res = parse_res(&read(ctl.files.res.as_ref().unwrap())).unwrap();
        let last =
            |t: &ResTable| -> usize { (0..t.kind.len()).filter(|&i| o[&t.id1[i]] == 2).count() };
        let (pairs, only_oracle, only_port) = matched_weights(&res, &port.res);
        eprintln!(
            "example 1 twice, {name}: res rows {} of the oracle, {} of the port, {} of the last cluster",
            res.kind.len(),
            port.res.kind.len(),
            last(&port.res)
        );
        assert_eq!(last(&res), res.kind.len(), "{name}");
        assert_eq!((pairs.len(), only_oracle), (last(&port.res), 0), "{name}");
        assert_eq!(only_port, port.res.kind.len() - pairs.len(), "{name}");
        assert!(only_port > 0, "{name}");
        for (who, t) in [("oracle", &res), ("port", &port.res)] {
            let r = res_ratios(t, &set, wd);
            assert!(r.iter().all(|r| r.3 <= 1.0 + 1e-9), "{name}, {who}");
            let tapers = r.iter().filter(|r| r.2 < 0.9).count();
            assert!(tapers > 100, "{name}, {who}: {tapers}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The four mean-shift rows of the SVD system (black-box finding,
/// PORTING.md, *Mean-shift constraint*): three events recorded by twelve
/// stations 80 to 160 km away, with pick errors of 0.2 s, so that the data
/// hold the cluster's centroid weakly and the rows' weight sets how far it
/// moves. After one iteration the locations, the centroid's shift in depth
/// and the errors, that of the origin time included, must match.
#[test]
fn three_events_svd_match_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let dir = scratch_dir("three-events");
    let cfg = SyntheticConfig {
        n_events: 3,
        n_stations: 12,
        station_distance: (80.0, 160.0),
        cluster_radius: 3.0,
        location_error: 1.0,
        pick_noise: 0.2,
        ..Default::default()
    };
    let s = generate(&cfg).unwrap();
    let files: [(&str, String); 3] = [
        (
            "station.dat",
            format_stations(&s.stations.code, s.stations.view()).unwrap(),
        ),
        ("event.dat", format_events(s.catalog.view()).unwrap()),
        (
            "dt.ct",
            format_dt_ct(
                s.catalog_dt().view(),
                Col::from(&s.catalog.id[..]),
                &s.stations.code,
            )
            .unwrap(),
        ),
    ];
    for (name, text) in &files {
        write_file(dir.join(name), text).unwrap();
    }
    let control = HypoddControl {
        files: HypoddFiles {
            dt_ct: Some("dt.ct".into()),
            events: Some("event.dat".into()),
            stations: Some("station.dat".into()),
            loc: Some("hypoDD.loc".into()),
            reloc: Some("hypoDD.reloc".into()),
            ..Default::default()
        },
        config: HypoddConfig {
            data: DataTypes::Catalog,
            solver: Solver::Svd,
            iterations: vec![IterationSet {
                niter: 1,
                ..Default::default()
            }],
            cluster: 1,
            ..HypoddConfig::new(cfg.model.clone())
        },
    };
    write_file(dir.join("three.inp"), &format_hypodd_inp(&control)).unwrap();
    let (oracle, port) = run_both(&dir, "three.inp");
    assert_eq!(oracle.id.len(), 3);
    let d = stats(&location_differences(&oracle, &port.reloc));
    let ratios = error_ratios(&oracle, &port, 0.0);
    // The log prints the centroid before and after the iteration to 1e-6
    // km, and the mean errors of x, y, z (m) and the origin time (ms) in
    // fields of seven characters.
    let log = oracle_log(&dir);
    let centroid: Vec<f64> = log
        .lines()
        .filter(|l| l.to_lowercase().contains("centroid at:"))
        .map(|l| l.split_whitespace().last().unwrap().parse().unwrap())
        .collect();
    assert_eq!(centroid.len(), 2, "{log}");
    let shift = (centroid[1] - centroid[0]) * 1000.0;
    let errors = log
        .lines()
        .skip_while(|l| !l.contains("mean 2sig-error"))
        .nth(1)
        .unwrap();
    let time_error: f64 = errors[21..28].trim().parse().unwrap();
    // (The port's offsets are from the centroid the iteration starts at.)
    let ours = port.events.z.iter().sum::<f64>() / 3.0;
    let our_time_error = 1000.0 * port.log.mean_et[0];
    eprintln!(
        "three events: {d:?}; centroid depth shift {shift:.3} m, port {ours:.4}; errors {ratios:.5?}; \
         mean time error {time_error} ms, port {our_time_error:.4}"
    );
    // Caps by the rule of PORTING.md. Measured: RMS 0.24 / 0 m, max 0.33 /
    // 0 m; the centroid's shift within 1.7 mm, errors within 0.011%, the
    // time error within 0.003 ms.
    assert!(
        d.rms_h < 0.35 && d.rms_z < 1.05 && d.max_h < 0.44 && d.max_z < 1.05,
        "{d:?}"
    );
    assert!((shift - ours).abs() < 2.8e-3, "{shift} {ours}");
    assert_eq!(ratios.len(), 9);
    assert!(
        ratios.iter().all(|r| (r - 1.0).abs() < 1.5e-4),
        "{ratios:?}"
    );
    assert!(
        (time_error - our_time_error).abs() < 0.11,
        "{time_error} {our_time_error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A data type of weight 0 in a set without a cutoff counts in M, the
/// number of data, as any other (black-box finding, PORTING.md, *Weight of
/// 0*): in LSQR's damping, DAMP / sqrt(M), and in the degrees of freedom of
/// the SVD errors, M - 4N; it is also in hypoDD.res and in every count and
/// RMS. Example 1 with its cross-correlation data, or all S data, at weight
/// 0.
#[test]
fn example1_zero_type_weight_matches_oracle() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-zero");
    example1(&dir, &ex);
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let cc = IterationSet {
        wt_ccp: 0.0,
        wt_ccs: 0.0,
        damp: 80.0,
        ..Default::default()
    };
    let s = IterationSet {
        wt_ccs: 0.0,
        wt_cts: 0.0,
        damp: 80.0,
        ..Default::default()
    };
    for (name, solver, niter, set) in [
        ("lsqr1", Solver::Lsqr, 1, cc),
        ("lsqr5", Solver::Lsqr, 5, cc),
        ("svd1", Solver::Svd, 1, cc),
        ("s1", Solver::Lsqr, 1, s),
    ] {
        ctl.config.solver = solver;
        ctl.config.iterations = vec![IterationSet { niter, ..set }];
        let inp = format!("{name}.inp");
        write_file(dir.join(&inp), &format_hypodd_inp(&ctl)).unwrap();
        let (oracle, port) = run_both(&dir, &inp);
        let s = stats(&location_differences(&oracle, &port.reloc));
        eprintln!("example 1, cc at weight 0, {name}: {s:?}");
        assert_eq!(oracle.id.len(), 16, "{name}");
        let c = column_differences(&oracle, &port.reloc);
        let res = ctl.files.res.as_ref().unwrap();
        let res = parse_res(&read_file(dir.join(res)).unwrap()).unwrap();
        assert_eq!(kind_counts(&res), kind_counts(&port.res), "{name}");
        // The weighted RMS after the last iteration, catalog and cc (s).
        let log = oracle_log(&dir);
        let logged = ["ct", "cc"].map(|class| {
            let name = format!("weighted {class} rms [s]");
            log_value(log.lines().rfind(|l| l.contains(&name)).unwrap())
        });
        let l = &port.log;
        let ours = [*l.rms_ct.last().unwrap(), *l.rms_cc.last().unwrap()];
        eprintln!(
            "{name}: counts {:?}, RMS {:?}; weighted RMS {logged:?}, {ours:.5?}",
            c.counts, c.rms
        );
        assert_eq!(c.counts, 0.0, "{name}");
        // RCT alone: the oracle's residuals are its linear system's after
        // the last update, which leaves rows of weight 0 as they were; the
        // port's are at the final locations (PORTING.md, *Final residuals*).
        // Measured: at most 2 ms (one event of "svd1"); one print digit more
        // and 5%.
        if set.wt_cts != 0.0 {
            for (i, j) in matched(&oracle, &port.reloc) {
                let d = oracle.rms_ct[i] - port.reloc.rms_ct[j];
                assert!(d.abs() < 3.2e-3, "{name}: RCT off by {d} s");
            }
        }
        for (a, b) in logged.iter().zip(&ours) {
            assert!(
                (a.is_nan() && b.is_nan()) || (a - b).abs() < 1.6e-4,
                "{name}: {a} {b}"
            );
        }
        // Caps by the rule of PORTING.md. Measured: RMS at most 0.34 / 0.25 m,
        // max 0.62 / 1.0 m (the print digit of the depths); SVD errors within
        // 0.12%. With the rows of weight 0 left out of M, "lsqr1" has RMS
        // 39 / 35 m, max 84 / 104 m.
        assert!(
            s.rms_h < 0.48 && s.rms_z < 1.05 && s.max_h < 0.82 && s.max_z < 1.05,
            "{name}: {s:?}"
        );
        if solver == Solver::Svd {
            let ratios = error_ratios(&oracle, &port, 5.0);
            eprintln!("{name}: error ratios {ratios:?}");
            assert!(ratios.len() > 40, "{ratios:?}");
            assert!(
                ratios.iter().all(|r| (r - 1.0).abs() < 0.00185),
                "{ratios:?}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// An iteration repeated without its air quakes removes the light data for
/// good, also in a set without a cutoff (black-box finding, PORTING.md,
/// *Light data*). Example 1 with the cross-correlation data at weight `w`
/// in the first of two sets and 1 (P) and 0.5 (S) in the second, with the depths 9.5
/// km shallower (air quakes) or as they are.
#[test]
fn example1_airquake_repeat_removes_light_data() {
    let Some(_) = program("hypoDD") else { return };
    let Some(ex) = examples() else { return };
    let dir = scratch_dir("ex1-aq-light");
    example1(&dir, &ex);
    let catalog = parse_events(&read_file(dir.join("event.sel")).unwrap()).unwrap();
    let mut ctl = parse_hypodd_inp(&read_file(dir.join("hypoDD.inp")).unwrap()).unwrap();
    let res = ctl.files.res.clone().unwrap();
    for (raise, w, removed) in [
        (9.5, 0.0, true),
        (9.5, 1e-6, true),
        (9.5, -1.0, true),
        (9.5, 1e-4, false),
        (0.0, 0.0, false),
    ] {
        let mut events = catalog.clone();
        events.depth.iter_mut().for_each(|z| *z -= raise);
        write_file(
            dir.join("event.sel"),
            &format_events(events.view()).unwrap(),
        )
        .unwrap();
        let set = IterationSet {
            niter: 1,
            ..Default::default()
        };
        let light = IterationSet {
            wt_ccp: w,
            wt_ccs: w,
            ..set
        };
        ctl.config.iterations = vec![light, set];
        write_file(dir.join("light.inp"), &format_hypodd_inp(&ctl)).unwrap();
        let (_, port) = run_both(&dir, "light.inp");
        // No hypoDD.res: the air quakes left no cluster.
        let oracle =
            read_file(dir.join(&res)).map_or([0; 4], |t| kind_counts(&parse_res(&t).unwrap()));
        let (a, b) = (oracle, kind_counts(&port.res));
        let log = oracle_log(&dir);
        let quakes: Vec<i64> = (log.lines())
            .filter(|l| l.contains("Number of air quakes"))
            .map(|l| log_value(l) as i64)
            .filter(|&n| n > 0)
            .collect();
        let ours: Vec<i64> = (port.log.airquakes.iter().copied())
            .filter(|&n| n > 0)
            .collect();
        let case = format!("{raise} km shallower, weight {w}");
        eprintln!(
            "example 1, {case}: rows {a:?} of the oracle, {b:?} of the port; air quakes {quakes:?}, {ours:?}"
        );
        assert_eq!(quakes, ours, "{case}");
        assert_eq!(!quakes.is_empty(), raise > 0.0, "{case}");
        // The log counts the cc data left after the first repeat.
        if let Some(line) = log.lines().find(|l| l.starts_with("# obs cc")) {
            assert_eq!(log_value(line) == 0.0, removed, "{case}: {line}");
        }
        assert_eq!(a[0] + a[1] == 0, removed, "{case}: {a:?}");
        assert_eq!(a, b, "{case}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
