//! The port without the original: synthetic truth, the default mode
//! against the legacy one, thread-count determinism, and the deliberate
//! differences of PORTING.md.

use std::sync::Arc;

use ndarray::Array1;
use seis_core::rng::Rng;
use seis_real::geo::distaz;
use seis_real::model::{Phase, Row, Table};
use seis_real::{Association, Config, Model, Picks, RealError, Station, associate};
use seis_testsupport::on_threads;

const VP: f64 = 6.2;
const VS: f64 = 3.3;

/// Stations and picks (time, station, phase, weight) of a synthetic case,
/// and the true events (time, latitude, longitude, depth).
#[derive(Clone)]
struct Case {
    stations: Vec<Station>,
    picks: Vec<(f64, i64, i64, f64)>,
    events: Vec<[f64; 4]>,
}

impl Case {
    fn run(&self, model: &Model, config: &Config) -> Result<Association, RealError> {
        let time = Array1::from_iter(self.picks.iter().map(|p| p.0));
        let station = Array1::from_iter(self.picks.iter().map(|p| p.1));
        let phase = Array1::from_iter(self.picks.iter().map(|p| p.2));
        let weight = Array1::from_iter(self.picks.iter().map(|p| p.3));
        let picks = Picks {
            time: time.view(),
            station: station.view(),
            phase: phase.view(),
            weight: weight.view(),
        };
        associate(&self.stations, picks, model, config)
    }
}

/// `n` × `n` stations 0.5 degrees across with the picks of `n_events`
/// events `spacing` s apart: noise `noise` s, a tenth of the picks missing
/// when `gaps`, and `false_picks` random picks.
fn synthetic(
    n: usize,
    n_events: usize,
    seed: u64,
    noise: f64,
    gaps: bool,
    false_picks: usize,
    spacing: f64,
) -> Case {
    let mut rng = Rng::for_stream(seed, 0);
    let stations: Vec<Station> = (0..n * n)
        .map(|i| Station {
            latitude: 42.5 + 0.5 * (i / n) as f64 / (n - 1) as f64 + 0.01 * rng.uniform(),
            longitude: 13.0 + 0.5 * (i % n) as f64 / (n - 1) as f64 + 0.01 * rng.uniform(),
            elevation: 0.0,
            network: "XX".into(),
            code: format!("S{i}"),
        })
        .collect();
    let model = Model::Homogeneous { vp: VP, vs: VS };
    let mut picks = Vec::new();
    let mut events = Vec::new();
    for e in 0..n_events {
        let lat = 42.6 + 0.3 * rng.uniform();
        let lon = 13.1 + 0.3 * rng.uniform();
        let dep = 3.0 + 12.0 * rng.uniform();
        let t0 = 30.0 + spacing * e as f64;
        events.push([t0, lat, lon, dep]);
        for (k, s) in stations.iter().enumerate() {
            let (d, _) = distaz(s.latitude, s.longitude, lat, lon, true);
            for (ph, phase) in [(0, Phase::P), (1, Phase::S)] {
                if gaps && rng.uniform() < 0.1 {
                    continue;
                }
                let t = t0 + model.time(phase, d, dep, false, false) + noise * rng.normal();
                picks.push((t, k as i64, ph, 0.5 + 0.5 * rng.uniform()));
            }
        }
    }
    let end = 30.0 + spacing * n_events as f64;
    for _ in 0..false_picks {
        let k = (rng.uniform() * stations.len() as f64) as i64;
        picks.push((
            end * rng.uniform(),
            k,
            i64::from(rng.uniform() < 0.5),
            rng.uniform(),
        ));
    }
    Case {
        stations,
        picks,
        events,
    }
}

fn config(legacy: bool) -> Config {
    Config {
        search_radius: Some(0.1),
        grid_spacing: Some(0.02),
        latitude_center: Some(42.75),
        legacy_real: legacy,
        sanum: 300,
        ..Config::default()
    }
}

const HOMOGENEOUS: Model = Model::Homogeneous { vp: VP, vs: VS };

#[test]
fn recovers_noise_free_events() {
    let case = synthetic(5, 5, 1, 0.0, false, 0, 30.0);
    let a = case.run(&HOMOGENEOUS, &config(false)).unwrap();
    assert_eq!(a.events.len(), case.events.len());
    for (e, t) in a.events.iter().zip(&case.events) {
        let (d, _) = distaz(e.latitude, e.longitude, t[1], t[2], true);
        assert!(d * 111.19 < 0.5, "epicentre {} km off", d * 111.19);
        assert!(
            (e.depth - t[3]).abs() < 1.0,
            "depth {} vs {}",
            e.depth,
            t[3]
        );
        assert!((e.time - t[0]).abs() < 0.1);
        let (g, _) = distaz(e.grid_latitude, e.grid_longitude, t[1], t[2], true);
        assert!(g < 1.5 * a.resolved.grid_spacing);
        assert!(e.picks.len() >= 48, "{} picks", e.picks.len());
        assert!(e.rms < 0.1 && e.std < 0.3, "rms {} std {}", e.rms, e.std);
    }
}

#[test]
fn default_mode_matches_legacy_on_most_events() {
    // with REAL's demo drt, so that the window removal (and its rule for
    // the initiating pick) takes part
    let config = |legacy| Config {
        drt: 0.25,
        ..config(legacy)
    };
    for seed in 0..2 {
        let case = synthetic(5, 16, 10 + seed, 0.05, true, 80, 12.0);
        let d = case.run(&HOMOGENEOUS, &config(false)).unwrap();
        let l = case.run(&HOMOGENEOUS, &config(true)).unwrap();
        // the default resolution leaves each pick to one event at most
        let mut rows: Vec<usize> = d
            .events
            .iter()
            .flat_map(|e| e.picks.iter().map(|p| p.row))
            .collect();
        let n = rows.len();
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(rows.len(), n, "seed {seed}: a pick in two events");
        let tint = l.resolved.min_interevent_time;
        let matched = l
            .events
            .iter()
            .filter(|e| {
                d.events
                    .iter()
                    .any(|f| (f.grid_time - e.grid_time).abs() < tint)
            })
            .count();
        assert!(l.events.len() >= 12, "seed {seed}: {}", l.events.len());
        assert!(
            matched * 100 >= 99 * l.events.len(),
            "seed {seed}: {matched} of {} legacy events matched",
            l.events.len()
        );
    }
}

#[test]
fn same_results_for_any_thread_count_and_repeated_runs() {
    let case = synthetic(5, 10, 3, 0.05, true, 60, 10.0);
    let run = |threads: usize, legacy: bool| {
        on_threads(threads, || case.run(&HOMOGENEOUS, &config(legacy)).unwrap())
    };
    for legacy in [false, true] {
        let one = format!("{:?}", run(1, legacy).events);
        assert_eq!(one, format!("{:?}", run(4, legacy).events));
        assert_eq!(one, format!("{:?}", run(4, legacy).events));
    }
    let other = Config {
        seed: 7,
        ..config(false)
    };
    let a = case.run(&HOMOGENEOUS, &config(false)).unwrap();
    let b = case.run(&HOMOGENEOUS, &other).unwrap();
    assert_eq!(a.events.len(), b.events.len());
    assert_ne!(format!("{:?}", a.events), format!("{:?}", b.events));
}

#[test]
fn the_latest_p_pick_initiates_by_default() {
    // one event with a single P pick: REAL never starts from the last P
    // pick of all (REAL.c:528)
    let case = synthetic(4, 1, 2, 0.0, false, 0, 30.0);
    let mut picks: Vec<_> = case.picks.iter().copied().filter(|p| p.2 == 1).collect();
    let first = case
        .picks
        .iter()
        .filter(|p| p.2 == 0)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    picks.push(*first);
    let case = Case { picks, ..case };
    let c = Config {
        n_p_picks: 1,
        n_p_and_s_picks: 1,
        n_picks: 5,
        ..config(false)
    };
    assert_eq!(case.run(&HOMOGENEOUS, &c).unwrap().events.len(), 1);
    let legacy = Config {
        legacy_real: true,
        ..c
    };
    assert_eq!(case.run(&HOMOGENEOUS, &legacy).unwrap().events.len(), 0);
}

/// REAL's straight-ray table from distance `x0` (degrees) to 1.4 degrees
/// and depths to 20 km.
fn table(x0: f64) -> Table {
    let mut rows = Vec::new();
    for iz in 0..=20 {
        for ix in 0..140 {
            let x = x0 + 0.01 * ix as f64;
            let z = iz as f64;
            let (dx, r) = (x * 111.19, (x * 111.19).hypot(z).max(1e-12));
            rows.push(Row {
                distance: x,
                depth: z,
                p_time: r / VP,
                s_time: r / VS,
                p_ray_parameter: dx / r / VP * 111.19,
                s_ray_parameter: dx / r / VS * 111.19,
                p_vertical_slowness: z / r / VP,
                s_vertical_slowness: z / r / VS,
            });
        }
    }
    Table::new(rows, None, false).unwrap()
}

#[test]
fn tables_are_read_by_coordinates() {
    // a table from distance 0: the default mode reads the nearest node
    // and finds the events as the homogeneous model does; the legacy
    // mode reads REAL's row, which is right only for tables that start one
    // step out (REAL.c:663, 2139)
    let case = synthetic(6, 8, 4, 0.0, false, 0, 30.0);
    let at_zero = Model::Table(Arc::new(table(0.0)));
    let c = Config {
        vp0: Some(VP),
        vs0: Some(VS),
        ..config(false)
    };
    let d = case.run(&at_zero, &c).unwrap();
    assert_eq!(d.events.len(), 8);
    for (e, t) in d.events.iter().zip(&case.events) {
        assert!((e.depth - t[3]).abs() < 1.5);
    }
    let one_out = Model::Table(Arc::new(table(0.01)));
    let legacy = Config {
        legacy_real: true,
        ..c.clone()
    };
    let l = case.run(&one_out, &legacy).unwrap();
    assert_eq!(l.events.len(), 8);
    // a cutoff beyond the table: REAL cuts it to the table (REAL.c:316);
    // the default mode takes it as given
    let far = Config {
        association_cutoff_distance: Some(50.0),
        ..c.clone()
    };
    let beyond = case.run(&at_zero, &far).unwrap();
    assert_eq!(beyond.events.len(), 8);
    assert_eq!(beyond.resolved.association_cutoff_distance, 50.0);
    // a station beyond the table has no predicted time, and no pick
    let mut rows = table(0.0).rows().to_vec();
    rows.retain(|r| r.distance < 0.35);
    let short = Model::Table(Arc::new(Table::new(rows, None, false).unwrap()));
    let near = case.run(&short, &far).unwrap();
    let count = |d: &Association| d.events.iter().map(|e| e.picks.len()).sum::<usize>();
    assert!(count(&near) < count(&beyond));
    // last nodes a little off the spacing's (float32 coordinates, within
    // the grid check's tolerance): their own values are the reach and the
    // deepest node, which a cutoff and a max_depth may name
    let mut rows = table(0.0).rows().to_vec();
    let (x_last, z_last) = table(0.0).extent();
    for r in &mut rows {
        if r.distance == x_last {
            r.distance += 5e-9;
        }
        if r.depth == z_last {
            r.depth += 5e-7;
        }
    }
    let nudged = Table::new(rows, None, false).unwrap();
    assert!(nudged.is_regular());
    assert_eq!(nudged.extent(), (x_last + 5e-9, z_last + 5e-7));
    let last = Config {
        association_cutoff_distance: Some(x_last + 5e-9),
        max_depth: z_last + 5e-7,
        ..c.clone()
    };
    let at_last = case.run(&Model::Table(Arc::new(nudged)), &last).unwrap();
    assert_eq!(at_last.resolved.association_cutoff_distance, x_last + 5e-9);
    let far = Config {
        legacy_real: true,
        ..far
    };
    let cut = case.run(&one_out, &far).unwrap();
    assert_eq!(cut.events.len(), 8);
    assert!(cut.resolved.association_cutoff_distance < table(0.01).extent().0);
    let deep = Config {
        max_depth: 30.0,
        ..c.clone()
    };
    assert!(matches!(case.run(&at_zero, &deep), Err(RealError::Config(m)) if m.contains("deeper")));
    let no_window = Config { vp0: None, ..c };
    assert!(matches!(
        case.run(&at_zero, &no_window),
        Err(RealError::Config(_))
    ));
}

#[test]
fn elevations_and_fixed_centres() {
    let mut case = synthetic(5, 4, 5, 0.0, false, 0, 30.0);
    for (i, s) in case.stations.iter_mut().enumerate() {
        s.elevation = 0.1 * (i % 3) as f64;
    }
    let c = Config {
        latref0: Some(42.75),
        lonref0: Some(13.25),
        search_radius: Some(0.25),
        grid_spacing: Some(0.025),
        surface_p_velocity: Some(5.0),
        surface_s_velocity: Some(2.8),
        max_gap: 300.0,
        ..config(false)
    };
    let a = case.run(&HOMOGENEOUS, &c).unwrap();
    assert!(!a.events.is_empty());
    assert_eq!(a.resolved.surface_p_velocity, 5.0);
    let flat = Config {
        use_elevation: false,
        ..c
    };
    assert!(!case.run(&HOMOGENEOUS, &flat).unwrap().events.is_empty());
}

#[test]
fn defaults_from_the_radius_and_the_stations() {
    let case = synthetic(5, 3, 6, 0.0, false, 0, 30.0);
    let a = case
        .run(
            &HOMOGENEOUS,
            &Config {
                search_radius: Some(0.25),
                sanum: 0,
                ..Config::default()
            },
        )
        .unwrap();
    assert_eq!(a.events.len(), 3);
    let r = &a.resolved;
    assert_eq!((r.search_radius, r.grid_spacing), (0.25, 0.05));
    assert!((r.latitude_center - 42.75).abs() < 0.01);
    for e in &a.events {
        assert_eq!(
            (e.latitude, e.depth, e.time),
            (e.grid_latitude, e.grid_depth, e.grid_time)
        );
    }
}

#[test]
fn empty_and_degenerate_inputs() {
    let none: Vec<Station> = Vec::new();
    let empty = Case {
        stations: none,
        picks: Vec::new(),
        events: Vec::new(),
    };
    assert!(
        empty
            .run(&HOMOGENEOUS, &config(false))
            .unwrap()
            .events
            .is_empty()
    );
    let mut one = synthetic(2, 1, 7, 0.0, false, 0, 30.0);
    one.stations.truncate(1);
    one.picks.retain(|p| p.1 == 0);
    assert!(matches!(
        one.run(&HOMOGENEOUS, &Config::default()),
        Err(RealError::Config(_))
    ));
    // one station, a given radius: no cutoff distance, no events
    assert!(
        one.run(&HOMOGENEOUS, &config(false))
            .unwrap()
            .events
            .is_empty()
    );
    let mut quiet = synthetic(4, 1, 8, 0.0, false, 0, 30.0);
    quiet.picks.clear();
    assert!(
        quiet
            .run(&HOMOGENEOUS, &config(false))
            .unwrap()
            .events
            .is_empty()
    );
}

#[test]
fn rejects_bad_input() {
    let case = synthetic(3, 1, 9, 0.0, false, 0, 30.0);
    let bad_model = Model::Homogeneous { vp: -1.0, vs: VS };
    assert!(matches!(
        case.run(&bad_model, &config(false)),
        Err(RealError::Config(_))
    ));
    let bad_config = Config {
        std0: -1.0,
        ..config(false)
    };
    assert!(matches!(
        case.run(&HOMOGENEOUS, &bad_config),
        Err(RealError::Config(_))
    ));
    let huge = Config {
        grid_spacing: Some(1e-5),
        ..config(false)
    };
    assert!(matches!(
        case.run(&HOMOGENEOUS, &huge),
        Err(RealError::Limit(_))
    ));
    let slow = Config {
        min_interevent_time: 2e7,
        ..config(false)
    };
    assert!(case.run(&HOMOGENEOUS, &slow).is_err());
    let mut far = synthetic(3, 1, 9, 0.0, false, 0, 30.0);
    far.stations[0].latitude = 95.0;
    assert!(matches!(
        far.run(&HOMOGENEOUS, &config(false)),
        Err(RealError::Input(_))
    ));
    for change in [
        |p: &mut (f64, i64, i64, f64)| p.0 = f64::NAN,
        |p: &mut (f64, i64, i64, f64)| p.1 = 99,
        |p: &mut (f64, i64, i64, f64)| p.1 = -1,
        |p: &mut (f64, i64, i64, f64)| p.2 = 2,
    ] {
        let mut c = synthetic(3, 1, 9, 0.0, false, 0, 30.0);
        change(&mut c.picks[0]);
        assert!(matches!(
            c.run(&HOMOGENEOUS, &config(false)),
            Err(RealError::Input(_))
        ));
    }
    let time = Array1::from(vec![1.0, 2.0]);
    let short = Array1::from(vec![0_i64]);
    let w = Array1::from(vec![1.0, 1.0]);
    let picks = Picks {
        time: time.view(),
        station: short.view(),
        phase: short.view(),
        weight: w.view(),
    };
    assert!(matches!(
        associate(&case.stations, picks, &HOMOGENEOUS, &config(false)),
        Err(RealError::Input(_))
    ));
}

#[test]
fn irregular_tables_only_in_legacy_mode() {
    let mut rows = table(0.01).rows().to_vec();
    rows.swap(0, 1);
    let t = Model::Table(Arc::new(
        Table::new(rows, Some([1.4, 20.0, 0.01, 1.0]), true).unwrap(),
    ));
    let case = synthetic(4, 2, 11, 0.0, false, 0, 30.0);
    let c = Config {
        vp0: Some(VP),
        vs0: Some(VS),
        ..config(false)
    };
    assert!(matches!(case.run(&t, &c), Err(RealError::Table(_))));
    let legacy = Config {
        legacy_real: true,
        ..c
    };
    assert_eq!(case.run(&t, &legacy).unwrap().events.len(), 2);
}

#[test]
fn legacy_drops_picks_after_a_month() {
    let mut case = synthetic(4, 2, 12, 0.0, false, 0, 30.0);
    for p in &mut case.picks {
        p.0 += 2_700_000.0 - 50.0;
    }
    let d = case.run(&HOMOGENEOUS, &config(false)).unwrap();
    let l = case.run(&HOMOGENEOUS, &config(true)).unwrap();
    assert_eq!(d.events.len(), 2);
    assert!(l.events.len() < 2);
    // a late pick listed between the two events' picks at every station:
    // REAL reads each list only up to it (DetermineNg), so the second
    // event's picks go too; the default mode keeps them
    let mut case = synthetic(4, 2, 12, 0.0, false, 0, 30.0);
    let half = case.picks.len() / 2;
    let late: Vec<_> = (0..16)
        .flat_map(|k| [(3.0e6, k, 0, 1.0), (3.0e6, k, 1, 1.0)])
        .collect();
    case.picks.splice(half..half, late);
    assert_eq!(
        case.run(&HOMOGENEOUS, &config(false)).unwrap().events.len(),
        2
    );
    let l = case.run(&HOMOGENEOUS, &config(true)).unwrap();
    assert_eq!(l.events.len(), 1);
    assert!(l.events[0].picks.iter().all(|p| p.row < half));
}

#[test]
fn quiet_stations_and_the_window_removal() {
    // a station without picks, and drt removing the initiating pick in the
    // default mode
    let mut case = synthetic(5, 6, 13, 0.02, false, 20, 20.0);
    case.stations.push(Station {
        latitude: 42.75,
        longitude: 13.25,
        elevation: 0.0,
        network: "XX".into(),
        code: "QUIET".into(),
    });
    for legacy in [false, true] {
        let c = Config {
            drt: 0.5,
            ..config(legacy)
        };
        assert_eq!(case.run(&HOMOGENEOUS, &c).unwrap().events.len(), 6);
    }
}

#[test]
fn far_events_and_few_picks_are_dropped() {
    let case = synthetic(5, 4, 14, 0.05, false, 0, 20.0);
    for legacy in [false, true] {
        // the nearest station must lie within nxd of the cutoff distance
        let near = Config {
            nxd: Some(1e-6),
            n_s_picks: 2,
            n_p_and_s_picks: 2,
            ..config(legacy)
        };
        let a = case.run(&HOMOGENEOUS, &near).unwrap();
        assert!(a.events.is_empty());
        assert_eq!((a.resolved.n_too_far, a.resolved.n_spread), (4, 0));
        // a spread of the origin times above std0: the search finds none
        let tight = Config {
            std0: 0.02,
            ..config(legacy)
        };
        let a = case.run(&HOMOGENEOUS, &tight).unwrap();
        assert!(a.events.is_empty());
        assert_eq!((a.resolved.n_too_far, a.resolved.n_spread), (0, 4));
        // picks taken within rsel spreads of their predictions: too few
        let tight = Config {
            rsel: 1e-3,
            n_picks: 2,
            n_p_picks: 1,
            n_s_picks: 0,
            n_p_and_s_picks: 0,
            ..config(legacy)
        };
        assert!(case.run(&HOMOGENEOUS, &tight).unwrap().events.len() < 4);
    }
}

/// A network of 2 km with an event as deep as it is wide: farther from every
/// station than REAL's half of the stations' extent, which only `nxd` given
/// or `legacy_real` applies.
#[test]
fn small_networks_keep_their_events() {
    let mut case = synthetic(5, 1, 16, 0.0, false, 0, 20.0);
    let model = &HOMOGENEOUS;
    for s in &mut case.stations {
        s.latitude = 42.75 + (s.latitude - 42.75) * 0.04;
        s.longitude = 13.25 + (s.longitude - 13.25) * 0.04;
    }
    for p in &mut case.picks {
        let s = &case.stations[p.1 as usize];
        let (d, _) = distaz(s.latitude, s.longitude, 42.75, 13.25, true);
        let phase = if p.2 == 0 { Phase::P } else { Phase::S };
        p.0 = 30.0 + model.time(phase, d, 4.0, false, false);
    }
    let config = |nxd, legacy_real| Config {
        search_radius: Some(0.01),
        latitude_center: Some(42.75),
        nxd,
        legacy_real,
        ..Config::default()
    };
    let run = |c| case.run(model, &c).unwrap();
    let a = run(config(None, false));
    assert_eq!((a.events.len(), a.resolved.n_too_far), (1, 0));
    assert_eq!(a.resolved.max_nearest_distance, f64::INFINITY);
    for c in [config(Some(0.5), false), config(None, true)] {
        let a = run(c);
        assert_eq!((a.events.len(), a.resolved.n_too_far), (0, 1));
    }
}

#[test]
fn longitudes_wrap_across_the_antimeridian() {
    for shift in [167.1, -193.4] {
        let mut case = synthetic(5, 3, 15, 0.0, false, 0, 30.0);
        for s in &mut case.stations {
            s.longitude += shift;
        }
        let a = case.run(&HOMOGENEOUS, &config(false)).unwrap();
        assert_eq!(a.events.len(), 3);
        assert!(a.events.iter().any(|e| e.grid_longitude.abs() > 179.0));
        for e in &a.events {
            assert!((-180.0..=180.0).contains(&e.grid_longitude));
            assert!((-180.0..=180.0).contains(&e.longitude), "{}", e.longitude);
        }
    }
}

/// A 6 × 6 network 0.1 degrees across with one shallow noise-free event
/// at its centre, and a straight-ray table from 0 to `reach` degrees
/// (steps of 0.005) and 0 to 10 km.
fn compact(reach: f64) -> (Case, Model) {
    let stations: Vec<Station> = (0..36)
        .map(|i| Station {
            latitude: 42.70 + 0.02 * (i / 6) as f64,
            longitude: 13.20 + 0.02 * (i % 6) as f64,
            elevation: 0.0,
            network: "XX".into(),
            code: format!("C{i}"),
        })
        .collect();
    let (lat, lon, dep, t0) = (42.75, 13.25, 1.0, 30.0);
    let mut picks = Vec::new();
    for (k, s) in stations.iter().enumerate() {
        let (d, _) = distaz(s.latitude, s.longitude, lat, lon, true);
        for (ph, phase) in [(0, Phase::P), (1, Phase::S)] {
            picks.push((
                t0 + HOMOGENEOUS.time(phase, d, dep, false, false),
                k as i64,
                ph,
                1.0,
            ));
        }
    }
    let mut rows = Vec::new();
    let nx = (reach / 0.005).round() as usize + 1;
    for iz in 0..=10 {
        for ix in 0..nx {
            let (x, z) = (0.005 * ix as f64, iz as f64);
            let (h, r) = (x * 111.19, (x * 111.19).hypot(z).max(1e-12));
            rows.push(Row {
                distance: x,
                depth: z,
                p_time: r / VP,
                s_time: r / VS,
                p_ray_parameter: h / r / VP * 111.19,
                s_ray_parameter: h / r / VS * 111.19,
                p_vertical_slowness: z / r / VP,
                s_vertical_slowness: z / r / VS,
            });
        }
    }
    let table = Model::Table(Arc::new(Table::new(rows, None, false).unwrap()));
    let case = Case {
        stations,
        picks,
        events: vec![[t0, lat, lon, dep]],
    };
    (case, table)
}

#[test]
fn networks_across_the_antimeridian() {
    // the same network centred on longitude 0 and on 180 (where its
    // longitudes run from 179.75 to -179.75): the same extent, events and
    // picks; a cutoff given is used as given in the default mode, and
    // capped at REAL's extent in legacy mode
    let base = synthetic(5, 4, 17, 0.02, false, 0, 30.0);
    let centred = |lon0: f64| {
        let mut case = base.clone();
        for s in &mut case.stations {
            let lon = s.longitude - 13.25 + lon0;
            s.longitude = (lon + 180.0).rem_euclid(360.0) - 180.0;
        }
        case
    };
    let run = |lon0: f64, c: &Config| centred(lon0).run(&HOMOGENEOUS, c).unwrap();
    let extent = run(0.0, &config(false))
        .resolved
        .association_cutoff_distance;
    for given in [None, Some(3.0)] {
        let c = Config {
            association_cutoff_distance: given,
            ..config(false)
        };
        let (a, b) = (run(0.0, &c), run(180.0, &c));
        let cutoff = a.resolved.association_cutoff_distance;
        assert!((cutoff - b.resolved.association_cutoff_distance).abs() < 1e-9);
        assert!(given.is_none_or(|g| cutoff == g), "{cutoff}");
        assert!(cutoff > 0.5, "{cutoff}");
        assert_eq!(a.events.len(), 4);
        assert_eq!(a.events.len(), b.events.len());
        for (e, f) in a.events.iter().zip(&b.events) {
            let rows = |e: &seis_real::Event| e.picks.iter().map(|p| p.row).collect::<Vec<_>>();
            assert_eq!(rows(e), rows(f));
            assert!((e.grid_latitude - f.grid_latitude).abs() < 1e-9);
            let dlon = (f.grid_longitude - e.grid_longitude).rem_euclid(360.0);
            assert!((dlon - 180.0).abs() < 1e-9, "{dlon}");
            assert!((e.depth - f.depth).abs() < 1e-6 && (e.latitude - f.latitude).abs() < 1e-6);
        }
    }
    // an event whose grid node and refined epicentre lie on either side
    // of the antimeridian once the network is moved so that it runs
    // between them: the refined longitude is wrapped too, into [-180, 180)
    let c = config(false);
    let a = run(0.0, &c);
    let e = a
        .events
        .iter()
        .max_by(|x, y| {
            let gap = |e: &&seis_real::Event| (e.longitude - e.grid_longitude).abs();
            gap(x).total_cmp(&gap(y))
        })
        .unwrap();
    assert!((e.longitude - e.grid_longitude).abs() > 1e-4);
    let lon0 = 180.0 - (e.longitude + e.grid_longitude) / 2.0;
    let b = run(lon0, &c);
    let f = b
        .events
        .iter()
        .find(|f| (f.grid_time - e.grid_time).abs() < 1e-6)
        .unwrap();
    assert!(f.grid_longitude.signum() != f.longitude.signum());
    for (x, y) in [
        (f.grid_longitude, e.grid_longitude),
        (f.longitude, e.longitude),
    ] {
        assert!((-180.0..180.0).contains(&x), "{x}");
        assert!(
            ((x - y - lon0).rem_euclid(360.0) + 1e-6) % 360.0 < 2e-6,
            "{x} {y}"
        );
    }
    // REAL's corners: the longitudes of the two stations nearest the
    // antimeridian, which cut the extent; centred on 0 they agree
    let legacy = Config {
        association_cutoff_distance: Some(3.0),
        ..config(true)
    };
    let cut = |lon0| run(lon0, &legacy).resolved.association_cutoff_distance;
    assert!((cut(0.0) - extent).abs() < 1e-12);
    assert!(cut(180.0) < extent - 0.05, "{} {extent}", cut(180.0));
}

#[test]
fn nodes_without_an_arrival() {
    // S has no arrival beyond 0.3 degrees: the stations there give no S
    // pick in the default mode; legacy mode refuses the table
    let case = synthetic(6, 4, 18, 0.0, false, 0, 30.0);
    let full = table(0.0);
    let rows: Vec<Row> = full
        .rows()
        .iter()
        .map(|r| Row {
            s_time: if r.distance > 0.3 { f64::NAN } else { r.s_time },
            ..*r
        })
        .collect();
    let partial = Model::Table(Arc::new(Table::new(rows, None, false).unwrap()));
    let c = Config {
        vp0: Some(VP),
        vs0: Some(VS),
        ..config(false)
    };
    let s_picks = |a: &Association| {
        a.events
            .iter()
            .flat_map(|e| &e.picks)
            .filter(|p| p.phase == Phase::S)
            .count()
    };
    let a = case.run(&Model::Table(Arc::new(full)), &c).unwrap();
    let b = case.run(&partial, &c).unwrap();
    assert_eq!(a.events.len(), 4);
    assert_eq!(b.events.len(), 4);
    assert!(s_picks(&b) < s_picks(&a), "{} {}", s_picks(&b), s_picks(&a));
    for e in &b.events {
        assert!(e.rms.is_finite());
    }
    let legacy = Config {
        legacy_real: true,
        ..c
    };
    assert!(matches!(case.run(&partial, &legacy), Err(RealError::Table(m)) if m.contains("NaN")));
}

#[test]
fn short_tables_keep_their_reach() {
    // REAL's cutoff is 0.05 degrees inside its table (REAL.c:316): a table
    // of 0.04 degrees leaves none and REAL finds nothing; the default mode
    // counts the stations the table reaches (the inner 16)
    let (case, table) = compact(0.04);
    let c = |legacy| Config {
        search_radius: Some(0.01),
        grid_spacing: Some(0.005),
        max_depth: 10.0,
        depth_spacing: 1.0,
        latitude_center: Some(42.75),
        vp0: Some(VP),
        vs0: Some(VS),
        sanum: 0,
        legacy_real: legacy,
        ..Config::default()
    };
    let d = case.run(&table, &c(false)).unwrap();
    assert_eq!(d.events.len(), 1);
    assert!((d.resolved.association_cutoff_distance - 0.04).abs() < 1e-12);
    let l = case.run(&table, &c(true)).unwrap();
    assert!(l.events.is_empty());
    // a table that reaches no distance at all
    let (_, point) = compact(0.0);
    assert!(
        matches!(case.run(&point, &c(false)), Err(RealError::Table(m)) if m.contains("reaches"))
    );
}

#[test]
fn reported_rms_is_that_of_the_residuals() {
    // with elevations, which REAL's azimuth sort misplaces in legacy mode:
    // the residuals and the RMS use the same ones
    let mut case = synthetic(5, 4, 16, 0.02, false, 0, 30.0);
    for (i, s) in case.stations.iter_mut().enumerate() {
        s.elevation = 0.05 * i as f64;
    }
    for legacy in [false, true] {
        for sanum in [0, 300] {
            let c = Config {
                sanum,
                ..config(legacy)
            };
            let a = case.run(&HOMOGENEOUS, &c).unwrap();
            assert!(!a.events.is_empty());
            let cutoff = a.resolved.association_cutoff_distance;
            for e in &a.events {
                let (mut sum, mut weight) = (0.0, 0.0);
                for p in &e.picks {
                    let w = if p.distance > cutoff {
                        0.0
                    } else {
                        (p.distance * std::f64::consts::PI / 3.0 / cutoff).cos()
                    };
                    sum += w * p.residual * p.residual;
                    weight += w;
                }
                let rms = (sum / weight).sqrt();
                assert!(
                    (rms - e.rms).abs() < 1e-9,
                    "legacy {legacy}: {rms} {}",
                    e.rms
                );
            }
        }
    }
}
