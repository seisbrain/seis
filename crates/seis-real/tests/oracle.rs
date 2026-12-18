//! Differential tests against the original REAL (`$SEIS_BIN_DIR/REAL`,
//! built by `scripts/build_reference.sh`), which skip when it is missing
//! and fail instead with `SEIS_ORACLE=1`.
//!
//! The legacy mode must reproduce REAL's association exactly: the same
//! events with the same picks. REAL prints its grid origins rounded
//! (`catalog_sel.txt`), so they agree to half the last printed digit:
//! [`TIME`] for times, [`DEGREES`] for coordinates, [`KM`] for depths and
//! [`GAP`] for gaps. REAL seeds its simulated annealing from the clock, so
//! its refined locations (`hypolocSA.dat`) are compared statistically:
//! inside the same search box, with a root-mean-square residual close to
//! REAL's.
//!
//! `SEIS_REAL_DEMO` may name a directory of REAL's demo pick files
//! (`demo_real/Pick/20161014`, or a slice of it) to run the demo too.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use ndarray::Array1;
use seis_core::rng::Rng;
use seis_real::io::{self, CatalogLine, HypoLine, PhaseLine, StationLine};
use seis_real::{Association, Config, Model, Picks, Station, Table, associate};

/// Half the last printed digit of REAL's times (s).
const TIME: f64 = 0.0005 + 1e-9;
/// Of its spreads (s).
const STD: f64 = 0.00005 + 1e-9;
/// Of its coordinates (degrees).
const DEGREES: f64 = 0.00005 + 1e-9;
/// Of its depths (km).
const KM: f64 = 0.005 + 1e-9;
/// Of its gaps (degrees).
const GAP: f64 = 0.005 + 1e-9;

fn real() -> Option<PathBuf> {
    let required = seis_core::env::flag("SEIS_ORACLE");
    let skip = |why: String| {
        assert!(!required, "SEIS_ORACLE is on but {why}");
        eprintln!("skipping: {why}");
        None
    };
    let Some(dir) = std::env::var_os("SEIS_BIN_DIR") else {
        return skip("SEIS_BIN_DIR is not set".into());
    };
    let p = PathBuf::from(dir).join("REAL");
    if !p.is_file() {
        return skip(format!("{} not found", p.display()));
    }
    Some(p)
}

fn vendor() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/real")
}

/// The records of one pick file: time, weight and amplitude.
type Records = Vec<[f64; 3]>;

/// A run of REAL: its options and inputs.
struct Case {
    stations: Vec<StationLine>,
    /// Pick files by station index: P and S records (time, weight, amp).
    picks: Vec<(Option<Records>, Option<Records>)>,
    d: String,
    r: String,
    s: String,
    v: String,
    g: Option<String>,
    table: Option<String>,
}

/// REAL's outputs.
struct Outputs {
    catalog: Vec<CatalogLine>,
    phases: Vec<PhaseLine>,
    hypo: Vec<HypoLine>,
}

fn run_real(bin: &Path, case: &Case, dir: &Path) -> Outputs {
    let _ = std::fs::remove_dir_all(dir);
    let pick_dir = dir.join("picks");
    std::fs::create_dir_all(&pick_dir).unwrap();
    let mut st = String::new();
    for s in &case.stations {
        writeln!(
            st,
            "{} {} {} {} {} {}",
            s.longitude, s.latitude, s.network, s.station, s.channel, s.elevation
        )
        .unwrap();
    }
    std::fs::write(dir.join("station.dat"), st).unwrap();
    for (s, (p, sp)) in case.stations.iter().zip(&case.picks) {
        for (phase, rows) in [("P", p), ("S", sp)] {
            if let Some(rows) = rows {
                let mut t = String::new();
                for r in rows {
                    writeln!(t, "{:?} {:?} {:?}", r[0], r[1], r[2]).unwrap();
                }
                let name = format!("{}.{}.{}.txt", s.network, s.station, phase);
                std::fs::write(pick_dir.join(name), t).unwrap();
            }
        }
    }
    let mut cmd = Command::new(bin);
    cmd.current_dir(dir)
        .env("OMP_NUM_THREADS", "2")
        .arg(format!("-D{}", case.d))
        .arg(format!("-R{}", case.r));
    if let Some(g) = &case.g {
        cmd.arg(format!("-G{g}"));
    }
    cmd.arg(format!("-S{}", case.s))
        .arg(format!("-V{}", case.v))
        .arg("station.dat")
        .arg("picks");
    if let Some(t) = &case.table {
        std::fs::write(dir.join("ttdb.txt"), t).unwrap();
        cmd.arg("ttdb.txt");
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "REAL failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let (catalog, phases) = io::parse_phase_sel(&read("phase_sel.txt")).unwrap();
    // (magnitudes may be NaN: compare as printed)
    let catalog_sel = io::parse_catalog(&read("catalog_sel.txt")).unwrap();
    assert_eq!(format!("{catalog:?}"), format!("{catalog_sel:?}"));
    let hypo = io::parse_hypoloc(&read("hypolocSA.dat")).unwrap();
    Outputs {
        catalog,
        phases,
        hypo,
    }
}

fn split(s: &str) -> Vec<f64> {
    s.split('/').map(|v| v.parse().unwrap()).collect()
}

/// The port's settings and inputs for `case` (REAL's defaults where the
/// options leave them out).
fn run_port(case: &Case, legacy: bool) -> (Association, Vec<Station>, Vec<f64>) {
    let d = split(&case.d);
    let r = split(&case.r);
    let s = split(&case.s);
    let v = split(&case.v);
    let mut c = Config {
        search_radius: Some(r[0]),
        max_depth: r[1],
        grid_spacing: Some(r[2]),
        depth_spacing: r[3],
        min_interevent_time: r[4],
        max_gap: r.get(5).copied().unwrap_or(360.0),
        association_cutoff_distance: Some(r.get(6).copied().unwrap_or(180.0)),
        latitude_center: Some(d[3]),
        vp0: Some(v[0]),
        vs0: Some(v[1]),
        surface_p_velocity: Some(v.get(2).copied().unwrap_or(1.0e6)),
        surface_s_velocity: Some(v.get(3).copied().unwrap_or(1.0e6)),
        use_elevation: v.get(4).copied().unwrap_or(0.0) != 0.0,
        n_p_picks: s[0] as usize,
        n_s_picks: s[1] as usize,
        n_picks: s[2] as usize,
        n_p_and_s_picks: s[3] as usize,
        std0: s[4],
        dtps: s[5],
        nrt: s[6],
        drt: s.get(7).copied().unwrap_or(0.5),
        nxd: s.get(8).copied().unwrap_or(0.5),
        rsel: s.get(9).copied().unwrap_or(4.0),
        legacy_real: legacy,
        ..Config::default()
    };
    if r.len() > 8 {
        c.search_center = Some((r[7], r[8]));
    }
    let model = match (&case.g, &case.table) {
        (Some(g), Some(t)) => {
            let rows = io::parse_table(t)
                .unwrap()
                .into_iter()
                .map(|l| l.row)
                .collect();
            let g = split(g);
            Model::Table(Arc::new(
                Table::new(rows, Some([g[0], g[1], g[2], g[3]]), legacy).unwrap(),
            ))
        }
        _ => Model::Homogeneous { vp: v[0], vs: v[1] },
    };
    // REAL drops stations without pick files
    let mut stations = Vec::new();
    let (mut time, mut station, mut phase, mut weight, mut amp) =
        (vec![], vec![], vec![], vec![], vec![]);
    for (s, (p, sp)) in case.stations.iter().zip(&case.picks) {
        if p.is_none() && sp.is_none() {
            continue;
        }
        let k = stations.len() as i64;
        stations.push(Station {
            latitude: s.latitude,
            longitude: s.longitude,
            elevation: s.elevation,
            network: s.network.clone(),
            code: s.station.clone(),
        });
        for (ph, rows) in [(0, p), (1, sp)] {
            for r in rows.iter().flatten() {
                time.push(r[0]);
                weight.push(r[1]);
                amp.push(r[2]);
                station.push(k);
                phase.push(ph);
            }
        }
    }
    let (time, station, phase, weight) = (
        Array1::from(time),
        Array1::from(station),
        Array1::from(phase),
        Array1::from(weight),
    );
    let picks = Picks {
        time: time.view(),
        station: station.view(),
        phase: phase.view(),
        weight: weight.view(),
    };
    (
        associate(&stations, picks, &model, &c).unwrap(),
        stations,
        amp,
    )
}

/// Compares the legacy port with REAL's outputs.
/// REAL's deepest node of `case` (km; the `-R` rh).
fn max_depth(case: &Case) -> f64 {
    case.r
        .split('/')
        .nth(1)
        .and_then(|v| v.parse().ok())
        .expect("-R rh")
}

fn compare(case: &Case, out: &Outputs) {
    let (a, stations, _) = run_port(case, true);
    eprintln!(
        "REAL: {} events; port: {} events ({} candidates, {} selected)",
        out.catalog.len(),
        a.events.len(),
        a.resolved.n_candidates,
        a.resolved.n_selected
    );
    assert_eq!(a.events.len(), out.catalog.len(), "event counts differ");
    let mut by_event: HashMap<usize, Vec<&PhaseLine>> = HashMap::new();
    for p in &out.phases {
        by_event.entry(p.event).or_default().push(p);
    }
    for (i, (e, c)) in a.events.iter().zip(&out.catalog).enumerate() {
        let near = |a: f64, b: f64, tol: f64, what: &str| {
            assert!(
                (a - b).abs() <= tol,
                "event {}: {what} {a} vs REAL's {b}",
                i + 1
            );
        };
        near(e.grid_time, c.time, TIME, "origin time");
        near(e.std, c.std, STD, "spread");
        near(e.grid_latitude, c.latitude, DEGREES, "latitude");
        near(e.grid_longitude, c.longitude, DEGREES, "longitude");
        near(e.grid_depth, c.depth, KM, "depth");
        near(e.gap, c.gap, GAP, "gap");
        let counts = [e.n_p, e.n_s, e.picks.len(), e.n_p_and_s].map(|v| v as i64);
        assert_eq!(counts, c.counts, "event {}: counts", i + 1);
        let real = &by_event[&i];
        assert_eq!(e.picks.len(), real.len(), "event {}: picks", i + 1);
        for (p, r) in e.picks.iter().zip(real) {
            let s = &stations[p.station];
            let phase = if p.phase == seis_real::Phase::P {
                "P"
            } else {
                "S"
            };
            assert_eq!(
                (s.network.as_str(), s.code.as_str(), phase),
                (r.network.as_str(), r.station.as_str(), r.phase.as_str()),
                "event {}: pick order",
                i + 1
            );
            near(p.time, r.time, 0.00005 + 1e-9, "pick time");
            near(p.grid_residual, r.residual, 0.00005 + 1e-9, "residual");
            near(
                p.grid_backazimuth,
                r.backazimuth,
                0.00005 + 1e-9,
                "back azimuth",
            );
            near(p.weight, r.weight, 0.00005 + 1e-9, "weight");
        }
    }
    // the annealing: statistically, inside REAL's box (REAL prints 1e-4
    // degrees and 1 m)
    assert_eq!(a.events.len(), out.hypo.len());
    let mut worse = 0;
    let (dx, dlon) = (a.resolved.grid_spacing, a.resolved.longitude_spacing);
    let (window, deepest) = (a.resolved.p_window, max_depth(case));
    for (i, (e, h)) in a.events.iter().zip(&out.hypo).enumerate() {
        for (lat, lon, dep, slack) in [
            (e.latitude, e.longitude, e.depth, 1e-9),
            (h.latitude, h.longitude, h.depth, 1e-4),
        ] {
            assert!(
                (lat - e.grid_latitude).abs() <= 2.0 * dx + slack,
                "event {i}"
            );
            assert!(
                (lon - e.grid_longitude).abs() <= 2.0 * dlon + slack,
                "event {i}"
            );
            assert!(
                (-slack..=deepest + slack * 10.0).contains(&dep),
                "event {i}"
            );
        }
        assert!((e.time - e.grid_time).abs() <= window + 1e-9, "event {i}");
        assert!(e.rms.is_finite(), "event {i}");
        assert_eq!(h.picks as usize, e.picks.len());
        if e.rms > h.rms + 0.01 {
            worse += 1;
        }
    }
    assert!(
        worse * 20 <= a.events.len(),
        "{worse} of {} refined locations fit worse than REAL's",
        a.events.len()
    );
}

/// A network of `n` × `n` stations around (42.75 N, 13.25 E) with picks of
/// `n_events` events (straight rays, or the table's times), Gaussian noise
/// and false picks.
fn synthetic(n: usize, n_events: usize, seed: u64, table: Option<&Model>, spacing: f64) -> Case {
    let mut rng = Rng::for_stream(seed, 0);
    let mut stations = Vec::new();
    for i in 0..n * n {
        stations.push(StationLine {
            longitude: 13.0 + 0.5 * (i % n) as f64 / (n - 1) as f64 + 0.01 * rng.uniform(),
            latitude: 42.5 + 0.5 * (i / n) as f64 / (n - 1) as f64 + 0.01 * rng.uniform(),
            network: if i % 3 == 0 { "XO".into() } else { "IV".into() },
            station: format!("S{}{}", "X".repeat(i % 4), i),
            channel: "HHZ".into(),
            elevation: 0.5 * rng.uniform(),
        });
    }
    let homogeneous = Model::Homogeneous { vp: 6.2, vs: 3.3 };
    let model = table.unwrap_or(&homogeneous);
    let mut picks: Vec<(Records, Records)> = vec![(vec![], vec![]); stations.len()];
    for e in 0..n_events {
        let lat = 42.55 + 0.4 * rng.uniform();
        let lon = 13.05 + 0.4 * rng.uniform();
        let dep = 2.0 + 14.0 * rng.uniform();
        let t0 = 30.0 + spacing * e as f64 + spacing / 4.0 * rng.uniform();
        for (k, s) in stations.iter().enumerate() {
            let (d, _) = seis_real::geo::distaz(s.latitude, s.longitude, lat, lon, true);
            if d > 0.45 || rng.uniform() < 0.1 {
                continue;
            }
            for (ph, phase) in [(0, seis_real::Phase::P), (1, seis_real::Phase::S)] {
                if rng.uniform() < 0.1 {
                    continue;
                }
                let t = t0 + model.time(phase, d, dep, false, false) + 0.05 * rng.normal();
                let w = 0.3 + 0.7 * rng.uniform();
                let row = [t, w, 0.0];
                if ph == 0 {
                    picks[k].0.push(row);
                } else {
                    picks[k].1.push(row);
                }
            }
        }
    }
    let end = spacing * n_events as f64 + 60.0;
    for _ in 0..(stations.len() * n_events / 4) {
        let k = (rng.uniform() * stations.len() as f64) as usize;
        let row = [end * rng.uniform(), rng.uniform(), 0.0];
        if rng.uniform() < 0.5 {
            picks[k].0.push(row);
        } else {
            picks[k].1.push(row);
        }
    }
    // one station without picks, one with only S
    let n_st = picks.len();
    let picks = picks
        .into_iter()
        .enumerate()
        .map(|(k, (p, s))| {
            if k == n_st - 1 {
                (None, None)
            } else if k == n_st - 2 {
                (None, Some(s))
            } else {
                (Some(p), Some(s))
            }
        })
        .collect();
    Case {
        stations,
        picks,
        d: "2016/10/14/42.75".into(),
        r: "0.1/20/0.04/2/5".into(),
        s: "3/2/8/2/0.5/0.1/1.2/0.25/0.5/4".into(),
        v: "6.2/3.3".into(),
        g: None,
        table: None,
    }
}

fn scratch(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn homogeneous_synthetic_matches_real() {
    let Some(bin) = real() else { return };
    for seed in 0..3 {
        let mut case = synthetic(6, 12, seed, None, 40.0);
        if seed == 1 {
            case.v = "6.2/3.3/5.5/3.0/1".into();
            case.s = "3/2/8/2/0.5/0.1/1.2/0/0.5/4".into();
        }
        if seed == 2 {
            case.r = "0.12/16/0.03/4/2/300/0.4/42.75/13.25".into();
        }
        let out = run_real(&bin, &case, &scratch(&format!("homo{seed}")));
        assert!(out.catalog.len() >= 6, "seed {seed}: {}", out.catalog.len());
        compare(&case, &out);
    }
}

#[test]
fn table_synthetic_matches_real() {
    let Some(bin) = real() else { return };
    let text = std::fs::read_to_string(vendor().join("demo_real/REAL/tt_db/ttdb.txt")).unwrap();
    let rows = io::parse_table(&text)
        .unwrap()
        .into_iter()
        .map(|l| l.row)
        .collect();
    let table = Model::Table(Arc::new(Table::new(rows, None, false).unwrap()));
    for seed in 0..2 {
        let mut case = synthetic(6, 12, 10 + seed, Some(&table), 40.0);
        case.g = Some("1.4/20/0.01/1".into());
        case.table = Some(text.clone());
        case.v = "6.2/3.3".into();
        if seed == 1 {
            case.v = "6.2/3.3/5.5/3.0/1".into();
        }
        let out = run_real(&bin, &case, &scratch(&format!("table{seed}")));
        assert!(out.catalog.len() >= 6, "seed {seed}: {}", out.catalog.len());
        compare(&case, &out);
    }
}

/// Dense events, a few seconds apart, with many false picks: picks claimed
/// by two events, close candidates and REAL's tie rules.
#[test]
fn dense_synthetic_matches_real() {
    let Some(bin) = real() else { return };
    for seed in 0..4 {
        let mut case = synthetic(7, 40, 20 + seed, None, 6.0);
        case.s = "3/2/6/2/0.6/0.1/1.6/0.5/0.6/4".into();
        if seed % 2 == 1 {
            case.r = "0.1/12/0.05/3/0".into();
            case.s = "2/1/4/1/0.8/0.1/2.0/0/0.6/3".into();
        }
        let out = run_real(&bin, &case, &scratch(&format!("dense{seed}")));
        compare(&case, &out);
    }
}

/// Picks after REAL's MAXTIME listed third in every pick file (first and
/// third in one): REAL reads each file only up to them (`DetermineNg`).
#[test]
fn late_picks_match_real() {
    let Some(bin) = real() else { return };
    let mut case = synthetic(6, 12, 9, None, 40.0);
    let late = [3.0e6, 0.5, 0.0];
    let mut first = true;
    for (p, s) in &mut case.picks {
        for rows in [p, s].into_iter().flatten() {
            rows.insert(rows.len().min(2), late);
            if first {
                rows.insert(0, late);
                first = false;
            }
        }
    }
    let out = run_real(&bin, &case, &scratch("late"));
    let (all, _, _) = run_port(&case, false);
    assert!(
        out.catalog.len() < all.events.len(),
        "{}",
        out.catalog.len()
    );
    compare(&case, &out);
}

/// REAL's demo: `SEIS_REAL_DEMO` names a directory of its pick files.
#[test]
fn demo_matches_real() {
    let Some(dir) = std::env::var_os("SEIS_REAL_DEMO") else {
        eprintln!("skipping: SEIS_REAL_DEMO is not set");
        return;
    };
    let Some(bin) = real() else { return };
    let dir = PathBuf::from(dir);
    let v = vendor().join("demo_real");
    let stations =
        io::parse_stations(&std::fs::read_to_string(v.join("Data/station.dat")).unwrap()).unwrap();
    let read = |s: &StationLine, phase: &str| {
        let p = dir.join(format!("{}.{}.{}.txt", s.network, s.station, phase));
        std::fs::read_to_string(p)
            .ok()
            .map(|t| io::parse_picks(&t).unwrap())
    };
    let picks = stations
        .iter()
        .map(|s| (read(s, "P"), read(s, "S")))
        .collect();
    let case = Case {
        stations,
        picks,
        d: "2016/10/14/42.75".into(),
        r: "0.1/20/0.04/2/5".into(),
        s: "3/2/12/3/0.5/0.2/1/0.25/0.2/4".into(),
        v: "6.2/3.3".into(),
        g: Some("1.4/20/0.01/1".into()),
        table: Some(std::fs::read_to_string(v.join("REAL/tt_db/ttdb.txt")).unwrap()),
    };
    let out = run_real(&bin, &case, &scratch("demo"));
    compare(&case, &out);
}
