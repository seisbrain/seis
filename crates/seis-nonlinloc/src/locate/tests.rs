use std::sync::OnceLock;

use ndarray::{Array1, Array3};
use seis_testsupport::on_threads;

use super::*;
use crate::grid::GridValues;
use crate::grid2time::{Station, TimeGrid, TimeGridOptions, grid2time};
use crate::obs::{Arrival, Observations};
use crate::velocity::{Layer, ModelGridType, WaveType, vel2grid};

/// Homogeneous half-space grids (vp 6, vs 3.5) for 5 stations.
fn make_grids(mode: TimeGridMode) -> Vec<TimeGrid> {
    let stas: Vec<Station> = [
        ("A", -12.0, 9.0),
        ("B", 10.0, 11.0),
        ("C", 13.0, -7.0),
        ("D", -9.0, -12.0),
        ("E", 2.0, -1.5),
    ]
    .iter()
    .map(|&(l, x, y)| Station {
        label: l.into(),
        x,
        y,
        z: 0.0,
    })
    .collect();
    let geo = match mode {
        TimeGridMode::Grid2D => GridGeometry::new([2, 81, 41], [0.0, 0.0, -1.0], [0.5; 3]),
        TimeGridMode::Grid3D => GridGeometry::new([41, 41, 21], [-20.0, -20.0, -1.0], [1.0; 3]),
    }
    .unwrap();
    let layers = [Layer::constant(-1.0, 6.0, 3.5)];
    let opts = TimeGridOptions {
        mode,
        ..Default::default()
    };
    let mut out = Vec::new();
    for (ph, w) in [("P", WaveType::P), ("S", WaveType::S)] {
        let m = vel2grid(&layers, &geo, w, ModelGridType::SlowLen).unwrap();
        for g in grid2time(m.view(), &geo, ph, &stas, &opts).unwrap() {
            out.push(g.unwrap());
        }
    }
    out
}

fn grids(mode: TimeGridMode) -> &'static [TimeGrid] {
    static G2: OnceLock<Vec<TimeGrid>> = OnceLock::new();
    static G3: OnceLock<Vec<TimeGrid>> = OnceLock::new();
    match mode {
        TimeGridMode::Grid2D => G2.get_or_init(|| make_grids(mode)),
        TimeGridMode::Grid3D => G3.get_or_init(|| make_grids(mode)),
    }
}

fn synthetic(grids: &[TimeGrid], hypo: [f64; 3], ot: f64, day: i64) -> Vec<Arrival> {
    grids
        .iter()
        .map(|g| {
            let t = g.view().travel_time(hypo[0], hypo[1], hypo[2]).unwrap();
            let err = if g.phase == "P" { 0.05 } else { 0.1 };
            Arrival::new(&g.station.label, &g.phase, day, ot + t, err)
        })
        .collect()
}

fn config(search: Search, method: Method) -> LocateConfig {
    let grid = GridGeometry::new([31, 31, 16], [-15.0, -15.0, 0.0], [1.0; 3]).unwrap();
    let mut c = LocateConfig::new(
        grid,
        search,
        method,
        Gaussian {
            sigma_t: 0.1,
            corr_len: 0.0,
        },
    );
    c.gaussian2 = Some(Gaussian2 {
        fraction: 0.02,
        min: 0.05,
        max: 2.0,
    });
    c.seed = 7;
    c
}

fn oct() -> Search {
    Search::OctTree(OctTreeParams {
        init_num_cells: [6, 6, 3],
        min_node_size: 0.05,
        max_num_nodes: 6000,
        num_scatter: 1000,
        stop_on_min_node_size: true,
    })
}

/// Locate events given as arrival lists.
fn run_events(
    events: &[Vec<Arrival>],
    grids: &[TimeGrid],
    cfg: &LocateConfig,
    stream: Option<&[i64]>,
) -> Result<Vec<EventLocation>> {
    let mut obs = Observations {
        event_offsets: vec![0],
        ..Default::default()
    };
    for e in events {
        obs.arrivals.extend(e.iter().cloned());
        obs.event_offsets.push(obs.arrivals.len());
        obs.public_ids.push(None);
    }
    let cols = obs.picks();
    let offsets = obs.offsets();
    let stream = stream.map(|s| Array1::from(s.to_vec()));
    let views: Vec<TravelTimeGrid> = grids.iter().map(TimeGrid::view).collect();
    let ev = Events {
        offsets: offsets.view(),
        stream: stream.as_ref().map(|s| s.view()),
    };
    locate_events(&cols.view(), &ev, &views, cfg)
}

fn locate_one(arrivals: &[Arrival], grids: &[TimeGrid], cfg: &LocateConfig) -> EventLocation {
    run_events(&[arrivals.to_vec()], grids, cfg, None)
        .unwrap()
        .pop()
        .unwrap()
}

#[test]
fn recovers_synthetic_hypocenter() {
    let truth = [1.3, -2.2, 6.4];
    let ot = 18262.0 * 86400.0 + 12.5;
    for mode in [TimeGridMode::Grid2D, TimeGridMode::Grid3D] {
        let g = grids(mode);
        let arr = synthetic(g, truth, 12.5, 18262);
        for method in [
            Method::Edt,
            Method::EdtOtWt,
            Method::EdtOtWtMl,
            Method::GauAnalytic,
        ] {
            let mut cfg = config(oct(), method);
            cfg.keep_scatter = true;
            let loc = locate_one(&arr, g, &cfg);
            assert_eq!(loc.status, Status::Located);
            for a in 0..3 {
                assert!(
                    (loc.hypocenter[a] - truth[a]).abs() < 0.4,
                    "{mode:?} {method:?} {:?}",
                    loc.hypocenter
                );
                assert!(
                    (loc.expectation[a] - truth[a]).abs() < 1.0,
                    "{mode:?} {method:?} {:?}",
                    loc.expectation
                );
            }
            assert!((loc.origin_time - ot).abs() < 0.05, "{method:?}");
            assert_eq!(loc.nphs, 10);
            assert_eq!(loc.used_station_count, 5);
            // as in the original, slightly fewer samples than requested
            assert!(loc.scatter.len() > 900 && loc.scatter.len() <= 1000);
            assert!(
                loc.rms >= 0.0 && loc.rms < 0.05,
                "{method:?} rms {}",
                loc.rms
            );
            assert!(loc.gap > 0.0 && loc.gap < 180.0);
            assert!(loc.ellipsoid.len3 > 0.0);
            for a in &loc.arrivals {
                assert!(a.residual.abs() < 0.05, "{method:?} {a:?}");
                assert!(a.ray_quality > 0, "{a:?}");
                assert!(a.ray_dip > 90.0, "rays leave upward: {a:?}");
                assert_eq!(a.ignored, IgnoreReason::Used);
                assert_eq!(a.delay, 0.0);
            }
            let d: Vec<f64> = loc.arrivals.iter().map(|a| a.distance).collect();
            assert!(d.windows(2).all(|w| w[0] <= w[1]));
            // every pick is listed once, by its input index
            let mut picks: Vec<usize> = loc.arrivals.iter().map(|a| a.pick).collect();
            picks.sort_unstable();
            assert_eq!(picks, (0..10).collect::<Vec<_>>());
            for a in &loc.arrivals {
                assert_eq!(arr[a.pick].station, g[a.pick].station.label);
            }
        }
    }
}

/// Picks against `f32` grids (as read from NonLinLoc files) locate like
/// `f64` grids.
/// float64 grids (e.g. read from DOUBLE files) give the location of the
/// float32 grids they hold.
#[test]
fn f64_grids() {
    let g = grids(TimeGridMode::Grid3D);
    let arr = synthetic(g, [-3.0, 4.0, 5.0], 100.0, 1);
    let cfg = config(Search::Grid { num_scatter: 0 }, Method::GauAnalytic);
    let times: Vec<Array3<f64>> = g.iter().map(|t| t.times.mapv(f64::from)).collect();
    let views: Vec<TravelTimeGrid> = g
        .iter()
        .zip(&times)
        .map(|(t, a)| TravelTimeGrid {
            times: GridValues::F64(a.view()),
            ..t.view()
        })
        .collect();
    let obs = Observations::single(arr.clone());
    let cols = obs.picks();
    let off = obs.offsets();
    let ev = Events {
        offsets: off.view(),
        stream: None,
    };
    let a = locate_events(&cols.view(), &ev, &views, &cfg).unwrap();
    let b = locate_one(&arr, g, &cfg);
    assert_eq!(a[0].hypocenter, b.hypocenter);
    assert!((a[0].origin_time - b.origin_time).abs() < 1e-4);
}

#[test]
fn grid_search_dropped_and_ignored_picks() {
    let truth = [-3.0, 4.0, 5.0];
    let g = grids(TimeGridMode::Grid3D);
    let mut arr = synthetic(g, truth, 86399.0, 0);
    arr.push(Arrival::new("A", "$", 0, 1.0, 0.1));
    arr.push(Arrival::new("NOGRID", "P", 0, 1.0, 0.1));
    let mut zero = arr[0].clone();
    zero.phase = format!("*{}", zero.phase);
    zero.station = "B".into();
    arr.push(zero);
    let mut cfg = config(Search::Grid { num_scatter: 500 }, Method::GauAnalytic);
    cfg.keep_scatter = true;
    cfg.keep_pdf = true;
    let loc = locate_one(&arr, g, &cfg);
    assert_eq!(loc.hypocenter, truth);
    assert!(loc.scatter.len() > 400);
    assert!(loc.prob_max > 0.0);
    assert_eq!(loc.nphs, 10);
    assert_eq!(loc.arrivals.len(), 11);
    let ign: Vec<_> = loc
        .arrivals
        .iter()
        .filter(|a| a.ignored != IgnoreReason::Used)
        .collect();
    assert_eq!(ign.len(), 1);
    assert_eq!(
        (ign[0].pick, ign[0].ignored),
        (12, IgnoreReason::ZeroWeight)
    );
    assert_eq!(
        loc.dropped,
        vec![(10, DropReason::Dollar), (11, DropReason::NoGrid)]
    );
    // read = 10 + the pick without grid + the zero-weight pick (`$` dropped)
    assert_eq!(loc.associated_phase_count, 12);
    // origin crosses midnight back from the picks' day
    assert!((loc.origin_time - 86399.0).abs() < 1e-3);
    // pdf: every node, normalized, maximum at the hypocenter
    assert_eq!(loc.pdf.len(), cfg.grid.len());
    let integral: f64 = loc
        .pdf
        .iter()
        .map(|c| c[6].exp() * c[3] * c[4] * c[5])
        .sum();
    assert!((integral - 1.0).abs() < 1e-9, "{integral}");
    let best = loc.pdf.iter().max_by(|a, b| a[6].total_cmp(&b[6])).unwrap();
    assert_eq!(&best[..3], &truth);
    assert!((best[6].exp() - loc.prob_max).abs() < 1e-9 * loc.prob_max);
    // deterministic statistics from the pdf grid
    for a in 0..3 {
        let sd = loc.covariance[a][a].sqrt();
        assert!(sd > 0.01 && (loc.expectation[a] - truth[a]).abs() < sd);
    }
}

/// Grid search picks the maximum-likelihood node; the original (legacy)
/// picks the minimum-misfit node, which differs for EDT with travel-time
/// dependent errors (Codex F2).
#[test]
fn grid_search_selects_maximum_likelihood() {
    let g = grids(TimeGridMode::Grid3D);
    let mut arr = synthetic(g, [2.0, -1.0, 6.0], 50.0, 0);
    // inconsistent picks: two outliers
    arr[0].second += 0.9;
    arr[6].second -= 1.3;
    let mut cfg = config(Search::Grid { num_scatter: 0 }, Method::EdtOtWt);
    cfg.gaussian2 = Some(Gaussian2 {
        fraction: 0.3,
        min: 0.05,
        max: 5.0,
    });
    cfg.keep_pdf = true;
    let loc = locate_one(&arr, g, &cfg);
    let best = loc.pdf.iter().max_by(|a, b| a[6].total_cmp(&b[6])).unwrap();
    assert_eq!(&best[..3], &loc.hypocenter);
    cfg.legacy_nonlinloc = true;
    let legacy = locate_one(&arr, g, &cfg);
    assert!(legacy.misfit <= loc.misfit);
    assert_ne!(
        legacy.hypocenter, loc.hypocenter,
        "the two criteria agree here"
    );
}

#[test]
fn deterministic_across_thread_counts_and_batches() {
    let g = grids(TimeGridMode::Grid2D);
    let events: Vec<Vec<Arrival>> = (0..6)
        .map(|k| {
            let truth = [k as f64 - 3.0, 2.0 - k as f64 * 0.5, 3.0 + k as f64];
            synthetic(g, truth, 10.0 + k as f64, 18000 + k)
        })
        .collect();
    let mut cfg = config(oct(), Method::EdtOtWt);
    cfg.keep_scatter = true;
    let run = |threads: usize| on_threads(threads, || run_events(&events, g, &cfg, None).unwrap());
    let one = run(1);
    let many = run(4);
    assert_eq!(one.len(), 6);
    for (a, b) in one.iter().zip(&many) {
        assert_eq!(a.scatter, b.scatter);
        assert_eq!(a.hypocenter, b.hypocenter);
        assert_eq!(a.covariance, b.covariance);
    }
    // golden values (`crate::testutil`): fixture pins always, the digest
    // with `SEIS_GOLDEN_EXACT`
    location_golden(&one).check("locations", &location_tol);
    // an event with its own stream id gives the same result alone
    let alone = run_events(&events[3..4], g, &cfg, Some(&[3])).unwrap();
    assert_eq!(alone[0].scatter, one[3].scatter);
    let other = run_events(&events[3..4], g, &cfg, None).unwrap();
    assert_ne!(other[0].scatter, one[3].scatter);
}

#[test]
fn not_located_and_invalid_events() {
    let g = grids(TimeGridMode::Grid2D);
    let arr = synthetic(g, [0.0, 0.0, 5.0], 1.0, 0);
    let mut cfg = config(oct(), Method::Edt);
    let reason = |arr: &[Arrival], g: &[TimeGrid], cfg: &LocateConfig| {
        let l = locate_one(arr, g, cfg);
        (l.status, l.reason)
    };
    let nl = |r| (Status::NotLocated, r);
    cfg.min_num_arrivals = 20;
    assert_eq!(reason(&arr, g, &cfg), nl(Reason::TooFewArrivals));
    cfg.min_num_arrivals = 0;
    cfg.min_num_s_arrivals = 6;
    assert_eq!(reason(&arr, g, &cfg), nl(Reason::TooFewS));
    cfg.min_num_s_arrivals = 5;
    assert_eq!(reason(&arr, g, &cfg).0, Status::Located);
    cfg.min_num_s_arrivals = 0;
    assert_eq!(reason(&[], g, &cfg), nl(Reason::NoPicks));
    let dollar = [Arrival::new("A", "$", 0, 1.0, 0.1)];
    assert_eq!(reason(&dollar, g, &cfg), nl(Reason::NoPicks));
    assert_eq!(reason(&arr, &[], &cfg), nl(Reason::NoGrid));
    // a search grid reaching above the travel-time grids (top -1 km):
    // every pick is dropped as grid_too_small, and so is the event, also
    // with a pick that has no grid at all
    let mut high = cfg.clone();
    high.grid = GridGeometry::new([31, 31, 16], [-15.0, -15.0, -3.0], [1.0; 3]).unwrap();
    let mut extra = arr.clone();
    extra.push(Arrival::new("NOGRID", "P", 0, 1.0, 0.1));
    let l = locate_one(&extra, g, &high);
    assert_eq!((l.status, l.reason), nl(Reason::GridTooSmall));
    assert_eq!(l.dropped.len(), 11);
    assert!(
        l.dropped[..10]
            .iter()
            .all(|d| d.1 == DropReason::GridTooSmall)
    );
    // station-distance limits ignore all stations
    let mut cd = cfg.clone();
    cd.max_dist_sta_grid = 1.0;
    assert_eq!(reason(&arr, g, &cd), nl(Reason::TooFewArrivals));
    // invalid picks: the lowest offending index is reported
    let mut bad = arr.clone();
    bad[4].second = f64::NAN;
    bad[7].error = -1.0;
    let l = locate_one(&bad, g, &cfg);
    assert_eq!(
        (l.status, l.reason, l.failure_index),
        (Status::Invalid, Reason::InvalidPick, Some(4))
    );
    assert!(l.hypocenter[0].is_nan() && l.origin_time.is_nan());
    let mut bad = arr.clone();
    bad[2].prior_weight = f64::INFINITY;
    assert_eq!(locate_one(&bad, g, &cfg).failure_index, Some(2));
    // EDT with picks that cannot be paired (no absolute timing, distinct
    // stations): no origin time
    let mut rel = arr[..5].to_vec();
    for a in rel.iter_mut() {
        a.instrument = "*".into();
    }
    assert_eq!(reason(&rel, g, &cfg), nl(Reason::OriginTime));
    // zero errors and sigma: singular covariance
    let mut zero = arr.clone();
    for a in zero.iter_mut() {
        a.error = 0.0;
    }
    let mut cz = cfg.clone();
    cz.gaussian.sigma_t = 0.0;
    cz.gaussian2 = None;
    assert_eq!(reason(&zero, g, &cz), nl(Reason::SingularCovariance));
    // grids without valid times anywhere
    let mut none = g.to_vec();
    for t in none.iter_mut() {
        t.times.fill(-1.0);
    }
    for search in [oct(), Search::Grid { num_scatter: 10 }] {
        let mut c = cfg.clone();
        c.search = search;
        assert_eq!(reason(&arr, &none, &c), nl(Reason::NoTravelTimes));
    }
    // max arrivals: only 3 used, the rest ignored
    let mut c3 = cfg.clone();
    c3.max_num_arrivals = 3;
    let loc = locate_one(&arr, g, &c3);
    assert_eq!(loc.nphs, 3);
    let n_max = loc
        .arrivals
        .iter()
        .filter(|a| a.ignored == IgnoreReason::MaxArrivals)
        .count();
    assert_eq!(n_max, 7);
}

#[test]
fn parameter_errors() {
    let g = grids(TimeGridMode::Grid2D);
    let arr = synthetic(g, [0.0, 0.0, 5.0], 1.0, 0);
    let cfg = config(oct(), Method::Edt);
    let err = |c: &LocateConfig| run_events(std::slice::from_ref(&arr), g, c, None).is_err();
    let mut c = cfg.clone();
    c.gaussian.sigma_t = -1.0;
    assert!(err(&c));
    let mut c = cfg.clone();
    c.gaussian2 = Some(Gaussian2 {
        fraction: 0.1,
        min: 2.0,
        max: 1.0,
    });
    assert!(err(&c));
    let octp = |cells: [usize; 3], max: usize, scatter: usize| {
        Search::OctTree(OctTreeParams {
            init_num_cells: cells,
            min_node_size: 1.0,
            max_num_nodes: max,
            num_scatter: scatter,
            stop_on_min_node_size: true,
        })
    };
    for s in [
        octp([0, 1, 1], 10, 0),
        octp([1 << 20, 1 << 20, 1 << 20], 10, 0),
        octp([1, 1, 1], MAX_OCTREE_NODES + 1, 0),
        octp([1, 1, 1], 10, MAX_SCATTER + 1),
        Search::Grid {
            num_scatter: MAX_SCATTER + 1,
        },
    ] {
        let mut c = cfg.clone();
        c.search = s;
        assert!(err(&c), "{s:?}");
    }
    let mut c = cfg.clone();
    c.search = Search::Grid { num_scatter: 0 };
    c.grid = GridGeometry::new([4097, 4097, 2], [0.0; 3], [1.0; 3]).unwrap();
    assert!(err(&c));
    let mut c = cfg.clone();
    c.max_num_arrivals = MAX_ARRIVALS + 1;
    assert!(err(&c));
    let mut c = cfg.clone();
    c.grid = GridGeometry::new([1, 31, 16], [0.0, -15.0, 0.0], [1.0; 3]).unwrap();
    assert!(err(&c));
    let mut c = cfg.clone();
    c.max_dist_sta_grid = f64::NAN;
    assert!(err(&c));
    let mut c = cfg.clone();
    c.delays.push(StationDelay {
        station: "A".into(),
        phase: "P".into(),
        delay: f64::NAN,
    });
    assert!(err(&c));
    // column and offset errors
    let obs = Observations::single(arr.clone());
    let cols = obs.picks();
    let views: Vec<TravelTimeGrid> = g.iter().map(TimeGrid::view).collect();
    // offsets are checked by seis_check::check_offsets
    for (bad, want) in [
        (vec![0i64, 3], "must be the number of rows"),
        (
            vec![1i64, cols.view().len() as i64],
            "offsets[0]: must be 0, got 1",
        ),
        (vec![], "at least one value"),
    ] {
        let bad_off = Array1::from(bad);
        let ev = Events {
            offsets: bad_off.view(),
            stream: None,
        };
        let msg = locate(&cols.view(), &ev, &views, &cfg)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(msg.contains(want), "{msg}");
    }
    let off = obs.offsets();
    let stream = Array1::from(vec![1i64, 2]);
    let ev = Events {
        offsets: off.view(),
        stream: Some(stream.view()),
    };
    assert!(locate(&cols.view(), &ev, &views, &cfg).is_err());
    let mut p = cols.view();
    p.phase = &cols.phase[..3];
    let ev = Events {
        offsets: off.view(),
        stream: None,
    };
    assert!(locate(&p, &ev, &views, &cfg).is_err());
    assert!(!p.is_empty() && ev.len() == 1 && !ev.is_empty());
    for (m, s) in [
        (Method::Edt, "EDT"),
        (Method::EdtOtWt, "EDT_OT_WT"),
        (Method::EdtOtWtMl, "EDT_OT_WT_ML"),
        (Method::GauAnalytic, "GAU_ANALYTIC"),
    ] {
        assert_eq!(Method::parse(s).unwrap(), m);
        assert_eq!(m.as_str(), s);
    }
    assert!(Method::parse("OT_STACK").is_err());
    for (f, p) in [
        (1, DuplicatePolicy::RejectAll),
        (0, DuplicatePolicy::RejectSameTime),
        (-2, DuplicatePolicy::Keep),
    ] {
        assert_eq!(DuplicatePolicy::from_flag(f), p);
        assert_eq!(p.flag(), f);
    }
    assert_eq!(DuplicatePolicy::from_flag(-1), DuplicatePolicy::RejectAll);
}

#[test]
fn duplicates_and_relative_picks() {
    let g = grids(TimeGridMode::Grid2D);
    let base = synthetic(g, [2.0, 1.0, 4.0], 5.0, 0);
    let mut arr = base.clone();
    let mut dup = base[0].clone();
    dup.second += 0.01;
    arr.push(dup.clone());
    let mut far = base[0].clone();
    far.second += 5.0;
    arr.push(far);
    // no absolute timing: kept for EDT, ignored for GAU_ANALYTIC
    let mut rel = base[1].clone();
    rel.instrument = "*rel".into();
    rel.phase = "Pg".into();
    arr.push(rel);
    let mut cfg = config(oct(), Method::Edt);
    let n_used = |cfg: &LocateConfig, arr: &[Arrival]| {
        let loc = locate_one(arr, g, cfg);
        (loc.nphs, loc.arrivals.len(), loc.dropped.len())
    };
    assert_eq!(n_used(&cfg, &arr), (11, 11, 2));
    cfg.duplicates = DuplicatePolicy::RejectSameTime;
    assert_eq!(n_used(&cfg, &arr), (12, 12, 1));
    cfg.duplicates = DuplicatePolicy::Keep;
    assert_eq!(n_used(&cfg, &arr), (13, 13, 0));
    cfg.method = Method::GauAnalytic;
    assert_eq!(n_used(&cfg, &arr), (12, 13, 0));
    let l = locate_one(&arr, g, &cfg);
    let r = l.arrivals.iter().find(|a| a.pick == 12).unwrap();
    assert_eq!(r.ignored, IgnoreReason::Relative);
    // IsDuplicateArrival: within the mean error but in another minute
    cfg.duplicates = DuplicatePolicy::RejectSameTime;
    let mut a = base.clone();
    a[0].second = 59.98;
    let mut b = a[0].clone();
    b.second = 60.03;
    a.push(b.clone());
    assert_eq!(n_used(&cfg, &a).2, 0);
    b.second = 59.99;
    a.pop();
    a.push(b);
    assert_eq!(n_used(&cfg, &a).2, 1);
    // no angles requested / grids without angles
    cfg.angles = false;
    let loc = locate_one(&base, g, &cfg);
    assert!(loc.arrivals.iter().all(|a| a.ray_dip.is_nan()));
    cfg.angles = true;
    let mut g2 = g.to_vec();
    for t in g2.iter_mut() {
        t.angles = None;
    }
    let loc = locate_one(&base, &g2, &cfg);
    assert!(
        loc.arrivals
            .iter()
            .all(|a| a.ray_dip.is_nan() && a.ray_azimuth.is_nan() && a.ray_quality == 0)
    );
}

#[test]
fn station_delays_and_exclusions() {
    let g = grids(TimeGridMode::Grid3D);
    let truth = [1.0, 2.0, 6.0];
    let mut arr = synthetic(g, truth, 30.0, 0);
    // station A's P pick is late by its station correction
    arr[0].second += 0.4;
    arr[0].phase = "Pg".into();
    let mut cfg = config(Search::Grid { num_scatter: 0 }, Method::GauAnalytic);
    let res = |l: &EventLocation| l.arrivals.iter().find(|a| a.pick == 0).unwrap().clone();
    let without = locate_one(&arr, g, &cfg);
    assert!(res(&without).residual > 0.2);
    // matched through the LOCPHASEID mapping Pg -> P
    cfg.delays.push(StationDelay {
        station: "A".into(),
        phase: "P".into(),
        delay: 0.4,
    });
    let with = locate_one(&arr, g, &cfg);
    assert_eq!(with.hypocenter, truth);
    assert!(res(&with).residual.abs() < 1e-3);
    assert_eq!(res(&with).delay, 0.4);
    assert_eq!(station_delay(&cfg, "A", "Pg", "P"), 0.4);
    assert_eq!(station_delay(&cfg, "A", "S", "S"), 0.0);
    // exclusions: label prefix and phase wild card
    let mut cx = config(Search::Grid { num_scatter: 0 }, Method::GauAnalytic);
    cx.exclude.push(Exclude {
        station: "B".into(),
        phase: "*".into(),
    });
    cx.exclude.push(Exclude {
        station: "C".into(),
        phase: "S".into(),
    });
    let l = locate_one(&arr, g, &cx);
    let ex: Vec<_> = l
        .arrivals
        .iter()
        .filter(|a| a.ignored == IgnoreReason::Excluded)
        .map(|a| (arr[a.pick].station.clone(), arr[a.pick].phase.clone()))
        .collect();
    assert_eq!(ex.len(), 3, "{ex:?}");
    assert!(excluded(&cx, "B", "P") && excluded(&cx, "C", "S") && !excluded(&cx, "C", "P"));
    let mut cn = cx.clone();
    cn.exclude = vec![Exclude {
        station: "NET".into(),
        phase: "P".into(),
    }];
    assert!(excluded(&cn, "NE", "P") && excluded(&cn, "NETX", "P") && !excluded(&cn, "NX", "P"));
}

#[test]
fn vp_vs_ratio() {
    // ts = 1.73 tp + c with equal errors: the ratio is recovered
    let pairs: Vec<[f64; 4]> = [1.0, 2.0, 3.5, 5.0]
        .iter()
        .map(|&tp| [tp, 0.05, 1.73 * tp + 0.4, 0.1])
        .collect();
    let (b, n, range) = vp_vs_estimate(&pairs, false);
    assert!((b - 1.73).abs() < 1e-4, "{b}");
    assert_eq!(n, 4);
    assert!((range - 0.73 * 4.0).abs() < 1e-12);
    // legacy leaves the first pair out: change it and nothing moves
    let (bl, _, _) = vp_vs_estimate(&pairs, true);
    let mut p2 = pairs.clone();
    p2[0][2] += 3.0;
    assert_eq!(vp_vs_estimate(&p2, true).0, bl);
    assert_ne!(vp_vs_estimate(&p2, false).0, b);
    let (b1, n1, r1) = vp_vs_estimate(&pairs[..1], false);
    assert!(b1.is_nan() && n1 == 1 && r1 == 0.0);
    let (b0, n0, r0) = vp_vs_estimate(&[], false);
    assert!(b0.is_nan() && n0 == 0 && r0.is_nan());
    // in a location: one P-S pair per station, vp/vs of the model
    let g = grids(TimeGridMode::Grid3D);
    let loc = locate_one(
        &synthetic(g, [1.0, 2.0, 6.0], 30.0, 0),
        g,
        &config(oct(), Method::EdtOtWt),
    );
    assert_eq!(loc.vp_vs_pairs, 5);
    assert!((loc.vp_vs - 6.0 / 3.5).abs() < 0.02, "{}", loc.vp_vs);
}

/// `vp_vs_ratio` (`LOCMETH` `VpVsRatio`, NLLoc's `tfact`): an S pick takes
/// the P times of its station times the ratio, and the P take-off angles,
/// from the grid of its used P companion first, then its own S grid, then
/// the station's P grid.
#[test]
fn s_times_from_p_grids() {
    let g = grids(TimeGridMode::Grid2D);
    let ratio = 6.0 / 3.5;
    let p_only: Vec<TimeGrid> = g.iter().filter(|g| g.phase == "P").cloned().collect();
    // S grids 10% slow: used only where an S pick has no used P companion
    let slow: Vec<TimeGrid> = g
        .iter()
        .map(|g| match g.phase.as_str() {
            "S" => TimeGrid {
                times: g.times.mapv(|t| t * 1.1),
                ..g.clone()
            },
            _ => g.clone(),
        })
        .collect();
    let arr = synthetic(g, [1.0, -2.0, 5.0], 20.0, 0);
    let phase = |a: &LocatedArrival| arr[a.pick].phase.as_str();
    let station = |a: &LocatedArrival| arr[a.pick].station.as_str();
    let mut cfg = config(Search::Grid { num_scatter: 0 }, Method::EdtOtWt);
    // off: no S grids, every S pick dropped
    let off = locate_one(&arr, &p_only, &cfg);
    assert_eq!(off.dropped.len(), 5);
    assert!(off.dropped.iter().all(|d| d.1 == DropReason::NoGrid));
    cfg.vp_vs_ratio = Some(ratio);
    let on = locate_one(&arr, &p_only, &cfg);
    assert!(on.dropped.is_empty() && on.nphs == 10);
    let p_of = |loc: &EventLocation, sta: &str| {
        loc.arrivals
            .iter()
            .find(|a| station(a) == sta && phase(a) == "P")
            .cloned()
            .unwrap()
    };
    for a in on.arrivals.iter().filter(|a| phase(a) == "S") {
        let p = p_of(&on, station(a));
        assert_eq!(a.travel_time, p.travel_time * ratio);
        assert_eq!((a.ray_dip, a.ray_azimuth), (p.ray_dip, p.ray_azimuth));
        assert!(a.ray_dip.is_finite());
    }
    // the ratio of the model: the true hypocentre's node
    assert_eq!(on.hypocenter, [1.0, -2.0, 5.0]);
    // with used P companions the S grids are not read
    let with_s = locate_one(&arr, &slow, &cfg);
    assert_eq!(with_s.hypocenter, on.hypocenter);
    let times = |l: &EventLocation| l.arrivals.iter().map(|a| a.travel_time).collect::<Vec<_>>();
    assert_eq!(times(&with_s), times(&on));
    // without one (station A's P excluded): its own S grid, else the
    // station's P grid times the ratio
    cfg.exclude = vec![Exclude {
        station: "A".into(),
        phase: "P".into(),
    }];
    for (grids, slow_s) in [(&slow, true), (&p_only, false)] {
        let loc = locate_one(&arr, grids, &cfg);
        let s = loc
            .arrivals
            .iter()
            .find(|a| station(a) == "A" && phase(a) == "S")
            .unwrap();
        let [x, y, z] = loc.hypocenter;
        let at = |ph: &str| {
            let k = grids
                .iter()
                .position(|g| g.station.label == "A" && g.phase == ph)
                .unwrap();
            grids[k].view().travel_time(x, y, z).unwrap()
        };
        let want = if slow_s { at("S") } else { at("P") * ratio };
        assert_eq!(s.travel_time, want);
        assert_eq!(s.ignored, IgnoreReason::Used);
    }
    // the companion is the station's first P pick: an earlier P pick of
    // zero weight (not used) leaves the S pick without one
    let mut first = arr.clone();
    let mut px = first[0].clone();
    assert_eq!((px.station.as_str(), px.phase.as_str()), ("A", "P"));
    px.phase = "Px".into();
    px.second -= 0.5;
    px.prior_weight = 0.0;
    first.push(px);
    cfg.exclude.clear();
    cfg.phase_ids.add("P", &["Px"]);
    let loc = locate_one(&first, &slow, &cfg);
    assert!(loc.dropped.is_empty());
    let s = loc
        .arrivals
        .iter()
        .find(|a| first[a.pick].station == "A" && first[a.pick].phase == "S")
        .unwrap();
    let [x, y, z] = loc.hypocenter;
    let own = slow
        .iter()
        .find(|g| g.station.label == "A" && g.phase == "S")
        .unwrap();
    assert_eq!(s.travel_time, own.view().travel_time(x, y, z).unwrap());
    // the companion is resolved again in the order of the corrected times:
    // a later Pg pick whose delay puts it first gives its own P grid
    let mut pg = arr.clone();
    let mut a_pg = pg[0].clone();
    a_pg.phase = "Pg".into();
    a_pg.second += 0.1;
    pg.push(a_pg);
    let mut pg_grids = slow.clone();
    let mut grid_pg = pg_grids
        .iter()
        .find(|g| g.station.label == "A" && g.phase == "P")
        .unwrap()
        .clone();
    grid_pg.phase = "Pg".into();
    grid_pg.times.mapv_inplace(|t| t * 1.2);
    pg_grids.push(grid_pg.clone());
    let s_time = |loc: &EventLocation| {
        loc.arrivals
            .iter()
            .find(|a| pg[a.pick].station == "A" && pg[a.pick].phase == "S")
            .unwrap()
            .travel_time
    };
    let grid_p = pg_grids
        .iter()
        .find(|g| g.station.label == "A" && g.phase == "P")
        .unwrap();
    for (delay, grid) in [(0.0, grid_p), (0.2, &grid_pg)] {
        cfg.delays = vec![StationDelay {
            station: "A".into(),
            phase: "Pg".into(),
            delay,
        }];
        let loc = locate_one(&pg, &pg_grids, &cfg);
        assert_eq!(loc.nphs, 11);
        let [x, y, z] = loc.hypocenter;
        assert_eq!(
            s_time(&loc),
            grid.view().travel_time(x, y, z).unwrap() * ratio
        );
    }
    cfg.delays.clear();
    // an ignored *S pick keeps its station's P grid (NLLoc's second pass
    // can leave it on another station's)
    let mut star = arr.clone();
    let k = star
        .iter()
        .position(|a| a.station == "A" && a.phase == "S")
        .unwrap();
    star[k].phase = "*S".into();
    let loc = locate_one(&star, &p_only, &cfg);
    let s = loc.arrivals.iter().find(|a| a.pick == k).unwrap();
    assert_eq!(s.ignored, IgnoreReason::ZeroWeight);
    let [x, y, z] = loc.hypocenter;
    let a_p = p_only
        .iter()
        .find(|g| g.station.label == "A" && g.phase == "P")
        .unwrap();
    assert_eq!(
        s.travel_time,
        a_p.view().travel_time(x, y, z).unwrap() * ratio
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        cfg.vp_vs_ratio = Some(bad);
        assert!(cfg.validate().is_err(), "{bad}");
    }
}

/// Locating with station delays is locating picks corrected beforehand,
/// also where the delays change the order of the arrivals: NLLoc sorts them
/// by the corrected times (`SortArrivalsTime`). The order matters for
/// `EdtOtWt`, whose origin times are weighted by the pairs with the later
/// arrivals, and for picks without absolute timing, which pair with the
/// later picks of their own instrument only.
#[test]
fn delays_equal_picks_corrected_beforehand() {
    let g = grids(TimeGridMode::Grid2D);
    let mut plain = synthetic(g, [1.0, -2.0, 5.0], 20.0, 0);
    for (k, a) in plain.iter_mut().enumerate() {
        // whole 1/256 s: adding and subtracting the delays is exact
        let late = [0.1, -0.05, 0.0, 0.3, -0.1, 0.02, -0.2][k % 7];
        a.second = ((a.second + late) * 256.0).round() / 256.0;
    }
    let delays: Vec<StationDelay> = [("A", "P", 4.0), ("C", "S", -3.5), ("E", "P", 2.25)]
        .iter()
        .map(|&(station, phase, delay)| StationDelay {
            station: station.into(),
            phase: phase.into(),
            delay,
        })
        .collect();
    for relative in [false, true] {
        if relative {
            for a in plain.iter_mut().filter(|a| a.station == "B") {
                a.instrument = "*rel".into();
            }
        }
        let mut late = plain.clone();
        for a in &mut late {
            let same = |d: &&StationDelay| d.station == a.station && d.phase == a.phase;
            a.second += delays.iter().find(same).map_or(0.0, |d| d.delay);
        }
        let order = |picks: &[Arrival]| {
            let mut k: Vec<usize> = (0..picks.len()).collect();
            k.sort_by(|&a, &b| picks[a].second.total_cmp(&picks[b].second));
            k
        };
        assert_ne!(order(&plain), order(&late));
        for method in [
            Method::EdtOtWt,
            Method::EdtOtWtMl,
            Method::Edt,
            Method::GauAnalytic,
        ] {
            let mut cfg = config(Search::Grid { num_scatter: 0 }, method);
            let want = locate_one(&plain, g, &cfg);
            cfg.delays = delays.clone();
            let got = locate_one(&late, g, &cfg);
            assert_eq!(got.status, Status::Located);
            let of = |l: &EventLocation| {
                // a pick without absolute timing has no residual (NaN)
                let residual = |r: f64| (!r.is_nan()).then_some(r);
                let a = l.arrivals.iter();
                (
                    (l.hypocenter, l.origin_time, l.rms, l.prob_max),
                    (l.expectation, l.covariance),
                    a.map(|a| (a.pick, residual(a.residual), a.weight))
                        .collect::<Vec<_>>(),
                )
            };
            assert_eq!(of(&got), of(&want), "{method:?}, relative {relative}");
        }
    }
}

/// Picks at the same time are taken by station and phase, so that the order in
/// which they are given does not move the event: NLLoc's origin-time weight
/// of `EdtOtWt` counts each pair for its first pick only.
#[test]
fn the_order_of_picks_at_the_same_time_does_not_count() {
    let g = grids(TimeGridMode::Grid2D);
    let mut arr = synthetic(g, [1.0, -2.0, 5.0], 20.0, 0);
    for (k, a) in arr.iter_mut().enumerate() {
        let late = [0.1, -0.1, 0.05, 0.2, -0.15][k % 5];
        a.second = ((a.second + late) * 2.0).round() / 2.0;
    }
    let mut seconds: Vec<f64> = arr.iter().map(|a| a.second).collect();
    seconds.sort_by(f64::total_cmp);
    seconds.dedup();
    assert!(seconds.len() < arr.len() - 2, "{seconds:?}");
    let turned: Vec<Arrival> = arr.iter().rev().cloned().collect();
    for method in [Method::EdtOtWt, Method::EdtOtWtMl, Method::Edt] {
        let cfg = config(Search::Grid { num_scatter: 0 }, method);
        let [a, b] = [&arr, &turned].map(|v| {
            let l = locate_one(v, g, &cfg);
            (
                l.hypocenter,
                l.origin_time,
                l.rms,
                l.prob_max,
                l.expectation,
            )
        });
        assert_eq!(a, b, "{method:?}");
    }
}

/// Two arrivals with the same time less their delays keep the order of the
/// times as picked at any date: in epoch seconds 16.425 s - 0.3 s is
/// 16.125 s in 1970 but 16.12499995 s in 2025. One of the two picks is
/// 0.18 s early, so that their order changes the variance of the origin
/// times and the solution.
#[test]
fn delays_that_make_times_equal_keep_the_order_of_the_times_as_picked() {
    let g = grids(TimeGridMode::Grid2D);
    let (c, d) = (2, 3);
    for day in [0, 20089] {
        let mut plain = synthetic(g, [1.0, -2.0, 5.0], 13.8036, day);
        plain.truncate(5); // the P picks
        assert!((plain[c].second - 16.125).abs() < 0.01);
        assert!((plain[d].second - 16.3036).abs() < 0.01);
        plain[c].second = 16.125;
        plain[d].second = 16.125;
        let mut late = plain.clone();
        late[d].second = 16.425;
        let mut cfg = config(Search::Grid { num_scatter: 0 }, Method::EdtOtWt);
        let want = locate_one(&plain, g, &cfg);
        let mut swapped = plain.clone();
        swapped[c].second += 2e-6; // now the later of the two
        let other = locate_one(&swapped, g, &cfg);
        let change = other.prob_max / want.prob_max - 1.0;
        assert!(change.abs() > 1e-3, "{change:e}");
        cfg.delays = vec![StationDelay {
            station: plain[d].station.clone(),
            phase: plain[d].phase.clone(),
            delay: 0.3,
        }];
        let got = locate_one(&late, g, &cfg);
        assert_eq!(got.hypocenter, want.hypocenter, "day {day}");
        approx::assert_relative_eq!(got.prob_max, want.prob_max, max_relative = 1e-5);
    }
}

#[test]
fn code_names() {
    for (i, (s, _)) in Status::NAMES.iter().enumerate() {
        assert_eq!(*s as usize, i);
    }
    let codes: Vec<i64> = Reason::NAMES.iter().map(|r| r.0 as i64).collect();
    assert_eq!(codes, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]);
    for (i, (d, _)) in DropReason::NAMES.iter().enumerate() {
        assert_eq!(*d as usize, i + 1);
    }
    for (i, (r, _)) in IgnoreReason::NAMES.iter().enumerate() {
        assert_eq!(*r as usize, i);
    }
}

#[test]
fn defaults() {
    let g = GridGeometry::new([3, 3, 3], [0.0; 3], [1.0; 3]).unwrap();
    let c = LocateConfig::with_defaults(g);
    assert_eq!(c.search, Search::OctTree(OctTreeParams::default()));
    assert_eq!((c.method, c.min_num_arrivals), (Method::EdtOtWt, 4));
    assert_eq!(c.gaussian2, Some(Gaussian2::default()));
    assert_eq!(c.gaussian, Gaussian::default());
    c.validate().unwrap();
}

#[test]
fn station_counts_and_distances() {
    // A-P, B-P, A-S, B-S at equal distances: two stations (Codex F6)
    let labels = ["A", "B", "A", "B"];
    assert_eq!(count_stations(labels.iter().copied(), false), 2);
    assert_eq!(count_stations(labels.iter().copied(), true), 4);
    let arr = [("A", 1.0), ("B", 2.0), ("A", 3.0), ("C", 4.0)];
    let (mn, mx, med) = distances(arr.iter().copied(), 3, false);
    assert_eq!((mn, mx, med), (1.0, 4.0, 2.0));
    let (_, _, med) = distances(arr.iter().copied(), 4, true);
    assert_eq!(med, 2.5);
    let (_, _, med) = distances(arr[..2].iter().copied(), 2, false);
    assert_eq!(med, 1.5);
    assert!(distances(std::iter::empty(), 0, false).0.is_nan());
}

#[test]
fn boundary_rejection_and_minimal_search() {
    let g = grids(TimeGridMode::Grid2D);
    // true hypocenter below the search grid bottom
    let arr = synthetic(g, [0.0, 0.0, 18.0], 0.0, 0);
    let cfg = config(oct(), Method::EdtOtWt);
    let loc = locate_one(&arr, g, &cfg);
    assert_eq!(loc.status, Status::Rejected);
    // no subdivision possible: the best initial cell, statistics from
    // the leaves
    let mut c = cfg.clone();
    c.search = Search::OctTree(OctTreeParams {
        init_num_cells: [3, 3, 2],
        min_node_size: 0.1,
        max_num_nodes: 10,
        num_scatter: 0,
        stop_on_min_node_size: false,
    });
    c.keep_pdf = true;
    let loc = locate_one(&arr, g, &c);
    assert!(loc.scatter.is_empty());
    assert_eq!(loc.pdf.len(), 18);
    let best = loc.pdf.iter().max_by(|a, b| a[6].total_cmp(&b[6])).unwrap();
    assert_eq!(&best[..3], &loc.hypocenter);
    assert!(loc.expectation[2] > 8.0, "{:?}", loc.expectation);
    match loc.search {
        SearchInfo::OctTree {
            n_initial,
            n_evaluated,
            scatter_volume,
            ..
        } => assert_eq!((n_initial, n_evaluated, scatter_volume), (18, 18, None)),
        _ => panic!(),
    }
}

/// The grid search's `prob_max` is the maximum of its normalized pdf for
/// every method; legacy, the original's value re-evaluated with the origin
/// time, which for EDT_OT_WT is not the pdf at the hypocentre node.
#[test]
fn grid_search_prob_max_is_the_pdf_maximum() {
    let g = grids(TimeGridMode::Grid3D);
    let arr = synthetic(g, [1.0, -2.0, 7.0], 0.0, 3);
    for method in [
        Method::EdtOtWt,
        Method::Edt,
        Method::EdtOtWtMl,
        Method::GauAnalytic,
    ] {
        let mut cfg = config(Search::Grid { num_scatter: 0 }, method);
        cfg.keep_pdf = true;
        let loc = locate_one(&arr, g, &cfg);
        let best = loc
            .pdf
            .iter()
            .map(|c| c[6])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (best.exp() - loc.prob_max).abs() < 1e-12 * loc.prob_max,
            "{method:?}: {} {}",
            best.exp(),
            loc.prob_max
        );
        cfg.legacy_nonlinloc = true;
        let legacy = locate_one(&arr, g, &cfg);
        let at = legacy
            .pdf
            .iter()
            .find(|c| c[..3] == legacy.hypocenter)
            .unwrap()[6]
            .exp();
        // the re-evaluation adds the maximum-likelihood origin-time term
        // to the methods that search without it
        let reevaluated = matches!(method, Method::Edt | Method::EdtOtWt);
        let rel = (legacy.prob_max - at).abs() / at;
        assert_eq!(
            rel > 0.01,
            reevaluated,
            "{method:?}: {} {at}",
            legacy.prob_max
        );
    }
}

/// Grid-search nodes without travel times have zero probability: with
/// picks so inconsistent that every valid ln pdf is below the original's
/// sentinel (-1e20), `prob_max` and the pdf are still those of the valid
/// nodes.
#[test]
fn grid_search_ignores_nodes_without_travel_times() {
    let mut g = grids(TimeGridMode::Grid3D).to_vec();
    // no travel times west of x = -10 km for the first station
    g[0].times.slice_mut(ndarray::s![..10, .., ..]).fill(-1.0);
    let mut arr = synthetic(&g, [1.0, -2.0, 7.0], 0.0, 0);
    arr[1].second += 1.0e11;
    let mut cfg = config(Search::Grid { num_scatter: 0 }, Method::GauAnalytic);
    cfg.keep_pdf = true;
    let loc = locate_one(&arr, &g, &cfg);
    let valid: Vec<f64> = loc
        .pdf
        .iter()
        .map(|c| c[6])
        .filter(|v| !v.is_nan())
        .collect();
    assert!(valid.len() < loc.pdf.len());
    let best = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(best.is_finite() && loc.prob_max.is_finite());
    assert!((best.exp() - loc.prob_max).abs() < 1e-12 * loc.prob_max);
}

/// Without scatter samples the oct-tree statistics come from the leaves
/// and agree with the sample statistics.
#[test]
fn octree_statistics_without_scatter() {
    let g = grids(TimeGridMode::Grid3D);
    let arr = synthetic(g, [1.0, -2.0, 7.0], 0.0, 0);
    let mut cfg = config(oct(), Method::EdtOtWt);
    cfg.keep_pdf = true;
    let with = locate_one(&arr, g, &cfg);
    if let Search::OctTree(ref mut p) = cfg.search {
        p.num_scatter = 0;
    }
    let without = locate_one(&arr, g, &cfg);
    assert_eq!(with.hypocenter, without.hypocenter);
    for a in 0..3 {
        let sd = with.covariance[a][a].sqrt();
        assert!((with.expectation[a] - without.expectation[a]).abs() < 0.1 * sd + 0.02);
        let r = without.covariance[a][a] / with.covariance[a][a];
        // 1000 samples of a heavy-tailed pdf: sampling noise of ~20%
        assert!((r - 1.0).abs() < 0.25, "variance ratio {r}");
    }
    let integral: f64 = without
        .pdf
        .iter()
        .map(|c| c[6].exp() * c[3] * c[4] * c[5])
        .sum();
    assert!((integral - 1.0).abs() < 1e-9);
    assert!(without.scatter.is_empty() && with.scatter.is_empty());
    // prob_max is the maximum of the normalized pdf, as for the grid
    // search; legacy, the original's unnormalized exp(ln pdf)
    for loc in [&with, &without] {
        let best = loc
            .pdf
            .iter()
            .map(|c| c[6])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (best.exp() - loc.prob_max).abs() < 1e-9 * loc.prob_max,
            "{} {}",
            best.exp(),
            loc.prob_max
        );
    }
    cfg.legacy_nonlinloc = true;
    let legacy = locate_one(&arr, g, &cfg);
    assert_eq!(legacy.hypocenter, without.hypocenter);
    assert!(
        legacy.prob_max > 1e6 * without.prob_max,
        "{}",
        legacy.prob_max
    );
}

#[test]
fn columns() {
    let g = grids(TimeGridMode::Grid2D);
    let ok = synthetic(g, [1.0, 1.0, 5.0], 3.0, 0);
    let mut bad = ok.clone();
    bad[1].second = f64::NAN;
    let mut cfg = config(oct(), Method::EdtOtWt);
    cfg.keep_scatter = true;
    cfg.keep_pdf = true;
    let ev = run_events(&[ok.clone(), vec![], bad], g, &cfg, None).unwrap();
    let c = Locations::from_events(&ev, false);
    assert_eq!(c.status, vec![0, 2, 3]);
    assert_eq!(c.reason, vec![0, 1, 10]);
    assert_eq!(c.failure_index, vec![-1, -1, 11]);
    assert_eq!(c.hypocenter.dim(), (3, 3));
    assert_eq!(c.covariance.dim(), (3, 3, 3));
    assert!(c.hypocenter[[1, 0]].is_nan());
    assert_eq!(c.arrival_event.len(), 10);
    assert!(c.arrival_pick.iter().all(|&p| p < 10));
    assert_eq!(c.arrival_station.dim(), (10, 3));
    assert_eq!(c.scatter.nrows(), ev[0].scatter.len());
    assert_eq!(c.pdf.nrows(), ev[0].pdf.len());
    assert!(c.scatter_event.iter().all(|&e| e == 0));
    assert!(c.confidence_ellipsoid[[0, 0]] > 0.0);
    assert!(c.confidence_ellipsoid[[1, 0]].is_nan());
    assert!(c.search[0].text().starts_with("OCTREE nInitial 108"));
    assert_eq!(c.search[1], SearchInfo::None);
    assert_eq!(c.ellipsoid.dim(), (3, 9));
    assert_eq!(c.ellipse.dim(), (3, 3));
}

#[test]
fn azimuth_gaps() {
    assert_eq!(azimuth_gap(vec![]), (360.0, 360.0));
    assert_eq!(azimuth_gap(vec![10.0]), (360.0, 360.0));
    assert_eq!(azimuth_gap(vec![10.0, 10.0]), (360.0, 360.0));
    let (g1, g2) = azimuth_gap(vec![0.0, 90.0, 180.0, 270.0]);
    assert_eq!((g1, g2), (90.0, 180.0));
    let (g1, _) = azimuth_gap(vec![10.0, 20.0, 20.0, 30.0]);
    assert_eq!(g1, 340.0);
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(12))]
    #[test]
    fn recovers_random_hypocenters(
        x in -8.0f64..8.0, y in -8.0f64..8.0, z in 2.0f64..12.0, ot in 0.0f64..86400.0,
    ) {
        let g = grids(TimeGridMode::Grid2D);
        let loc = locate_one(&synthetic(g, [x, y, z], ot, 20000), g, &config(oct(), Method::EdtOtWt));
        let h = loc.hypocenter;
        proptest::prop_assert!((h[0] - x).abs() < 0.3 && (h[1] - y).abs() < 0.3 && (h[2] - z).abs() < 0.5, "{h:?} vs {:?}", [x, y, z]);
        let t = loc.origin_time - 20000.0 * 86400.0;
        proptest::prop_assert!((t - ot).abs() < 0.05, "{t} vs {ot}");
    }
}

/// Oct-tree cells where a grid has no time (a NaN hole) are not
/// candidates: the location is a cell with times for every arrival, as in
/// the grid search, and no used arrival has a NaN time.
#[test]
fn octree_skips_cells_without_times() {
    let truth = [1.3, -2.2, 6.4];
    let g = grids(TimeGridMode::Grid3D);
    let arr = synthetic(g, truth, 12.5, 18262);
    let hole = |t: &TimeGrid| {
        let mut t = t.clone();
        if t.station.label == "E" && t.phase == "P" {
            let geo = t.geometry;
            t.times.indexed_iter_mut().for_each(|((i, j, k), v)| {
                let p = geo.node([i, j, k]);
                if (0..3).all(|a| (p[a] - truth[a]).abs() <= 3.0) {
                    *v = f32::NAN;
                }
            });
        }
        t
    };
    let holed: Vec<TimeGrid> = g.iter().map(hole).collect();
    for (search, method) in [
        (oct(), Method::Edt),
        (oct(), Method::GauAnalytic),
        (Search::Grid { num_scatter: 0 }, Method::Edt),
    ] {
        let cfg = config(search, method);
        let loc = locate_one(&arr, &holed, &cfg);
        assert_eq!(loc.status, Status::Located);
        let e = holed
            .iter()
            .position(|t| t.station.label == "E" && t.phase == "P");
        let ev = holed[e.unwrap()].view();
        let [x, y, z] = loc.hypocenter;
        assert!(
            ev.travel_time(x, y, z).is_some(),
            "{:?} in the hole",
            loc.hypocenter
        );
        assert_eq!(loc.arrivals.len(), 10);
        for a in &loc.arrivals {
            assert_eq!(a.ignored, IgnoreReason::Used);
            assert!(a.travel_time.is_finite() && a.residual.is_finite(), "{a:?}");
        }
    }
    // no cell has every time: not located
    let all_nan: Vec<TimeGrid> = g
        .iter()
        .map(|t| {
            let mut t = t.clone();
            if t.station.label == "E" && t.phase == "P" {
                t.times.fill(f32::NAN);
            }
            t
        })
        .collect();
    let loc = locate_one(&arr, &all_nan, &config(oct(), Method::GauAnalytic));
    assert_eq!(
        (loc.status, loc.reason),
        (Status::NotLocated, Reason::NoTravelTimes)
    );
}

/// A named value of a location.
type Field = (&'static str, fn(&EventLocation) -> f64);

/// A named integer of a location.
type IntField = (&'static str, fn(&EventLocation) -> i64);

/// A named value of an arrival.
type ArrivalField = (&'static str, fn(&LocatedArrival) -> f64);

/// The golden columns of located events, every field of
/// [`EventLocation`]: per event the status, reason, counts, hypocentre,
/// origin time, quality values, expectation, covariance, ellipsoid,
/// ellipse and search text (as a digest); per arrival every field; the
/// dropped picks; per scatter and pdf sample its values.
fn location_golden(locs: &[EventLocation]) -> crate::testutil::Golden {
    let mut out = crate::testutil::Golden::default();
    let ints: [IntField; 11] = [
        ("status", |l| l.status as i64),
        ("reason", |l| l.reason as i64),
        ("failure_index", |l| {
            l.failure_index.map_or(-1, |i| i as i64)
        }),
        ("nphs", |l| l.nphs as i64),
        ("associated_phase_count", |l| {
            l.associated_phase_count as i64
        }),
        ("used_station_count", |l| l.used_station_count as i64),
        ("vp_vs_pairs", |l| l.vp_vs_pairs as i64),
        ("arrivals", |l| l.arrivals.len() as i64),
        ("dropped", |l| l.dropped.len() as i64),
        ("scatter", |l| l.scatter.len() as i64),
        ("pdf", |l| l.pdf.len() as i64),
    ];
    for (name, f) in ints {
        out.int(name, locs.iter().map(f));
    }
    out.int(
        "search",
        locs.iter()
            .map(|l| crate::testutil::text_digest(&l.search.text())),
    );
    let per_event: [Field; 34] = [
        ("x", |l| l.hypocenter[0]),
        ("y", |l| l.hypocenter[1]),
        ("z", |l| l.hypocenter[2]),
        ("origin_time", |l| l.origin_time),
        ("latitude", |l| l.latitude),
        ("longitude", |l| l.longitude),
        ("prob_max", |l| l.prob_max),
        ("misfit", |l| l.misfit),
        ("misfit_max", |l| l.misfit_max),
        ("rms", |l| l.rms),
        ("gap", |l| l.gap),
        ("gap_secondary", |l| l.gap_secondary),
        ("min_distance", |l| l.min_distance),
        ("max_distance", |l| l.max_distance),
        ("median_distance", |l| l.median_distance),
        ("vp_vs", |l| l.vp_vs),
        ("ts_tp_range", |l| l.ts_tp_range),
        ("expectation_lat", |l| l.expectation_latlon[0]),
        ("expectation_lon", |l| l.expectation_latlon[1]),
        ("ellipsoid_az1", |l| l.ellipsoid.az1),
        ("ellipsoid_dip1", |l| l.ellipsoid.dip1),
        ("ellipsoid_len1", |l| l.ellipsoid.len1),
        ("ellipsoid_az2", |l| l.ellipsoid.az2),
        ("ellipsoid_dip2", |l| l.ellipsoid.dip2),
        ("ellipsoid_len2", |l| l.ellipsoid.len2),
        ("ellipsoid_az3", |l| l.ellipsoid.az3),
        ("ellipsoid_dip3", |l| l.ellipsoid.dip3),
        ("ellipsoid_len3", |l| l.ellipsoid.len3),
        ("ellipse_az1", |l| l.ellipse.az1),
        ("ellipse_len1", |l| l.ellipse.len1),
        ("ellipse_len2", |l| l.ellipse.len2),
        ("expectation0", |l| l.expectation[0]),
        ("expectation1", |l| l.expectation[1]),
        ("expectation2", |l| l.expectation[2]),
    ];
    for (name, f) in per_event {
        out.float(name, locs.iter().map(f));
    }
    for a in 0..3 {
        for b in 0..3 {
            out.float(
                &format!("covariance{a}{b}"),
                locs.iter().map(|l| l.covariance[a][b]),
            );
        }
    }
    let arrivals = || locs.iter().flat_map(|l| &l.arrivals);
    out.int("arrival_pick", arrivals().map(|a| a.pick as i64));
    out.int("arrival_ignored", arrivals().map(|a| a.ignored as i64));
    out.int("arrival_ray_quality", arrivals().map(|a| a.ray_quality));
    let per_arrival: [ArrivalField; 12] = [
        ("travel_time", |a| a.travel_time),
        ("residual", |a| a.residual),
        ("weight", |a| a.weight),
        ("station_x", |a| a.station[0]),
        ("station_y", |a| a.station[1]),
        ("station_z", |a| a.station[2]),
        ("distance", |a| a.distance),
        ("azimuth", |a| a.azimuth),
        ("ray_azimuth", |a| a.ray_azimuth),
        ("ray_dip", |a| a.ray_dip),
        ("tt_error", |a| a.tt_error),
        ("delay", |a| a.delay),
    ];
    for (name, f) in per_arrival {
        out.float(name, arrivals().map(f));
    }
    let dropped = || locs.iter().flat_map(|l| &l.dropped);
    out.int("dropped_pick", dropped().map(|d| d.0 as i64));
    out.int("dropped_reason", dropped().map(|d| d.1 as i64));
    for c in 0..4 {
        out.float(
            &format!("scatter{c}"),
            locs.iter()
                .flat_map(|l| l.scatter.iter().map(move |s| s[c])),
        );
    }
    for c in 0..7 {
        out.float(
            &format!("pdf{c}"),
            locs.iter().flat_map(|l| l.pdf.iter().map(move |s| s[c])),
        );
    }
    out
}

/// Tolerance of a pinned location value `want`: 1e-12 plus 1e-10 of its
/// size. Other math libraries moved values by at most 1.2e-16 relative
/// (PORTING.md, "Golden values"); a relative change of 1e-6 exceeds it.
fn location_tol(want: f64) -> f64 {
    1e-12 + 1e-10 * want.abs()
}

/// The location pins catch a relative change of 1e-6 of one value and
/// reordered scatter samples.
#[test]
fn location_pins_catch_changes() {
    let g = grids(TimeGridMode::Grid2D);
    let events: Vec<Vec<Arrival>> = (0..6)
        .map(|k| {
            let truth = [k as f64 - 3.0, 2.0 - k as f64 * 0.5, 3.0 + k as f64];
            synthetic(g, truth, 10.0 + k as f64, 18000 + k)
        })
        .collect();
    let mut cfg = config(oct(), Method::EdtOtWt);
    cfg.keep_scatter = true;
    let locs = run_events(&events, g, &cfg, None).unwrap();
    assert!(!location_golden(&locs).caught_prefix("locations", &location_tol));
    let changed = |name: &str, f: &dyn Fn(&mut Vec<f64>)| {
        let mut gold = location_golden(&locs);
        f(gold.column_mut(name));
        gold.caught_prefix("locations", &location_tol)
    };
    assert!(changed("z", &|v| v[2] *= 1.0 + 1e-6));
    assert!(changed("covariance01", &|v| v[4] *= 1.0 + 1e-6));
    assert!(changed("scatter2", &|v| v[400] *= 1.0 + 1e-6));
    assert!(changed("scatter3", &|v| v.reverse()));
    assert!(changed("residual", &|v| v.swap(0, 1)));
    // +-1e-6 on two values the former sampled pins skipped
    assert!(changed("scatter0", &|v| {
        crate::testutil::nudge_two_unsampled(v)
    }));
}

#[test]
fn any_finite_correlation_length_is_valid() {
    // (1e306 km is infinite in metres.)
    let mut c = config(oct(), Method::GauAnalytic);
    c.gaussian.corr_len = 1e306;
    c.validate().unwrap();
    c.gaussian.corr_len = f64::INFINITY;
    let err = c.validate().unwrap_err().to_string();
    assert_eq!(err, "LOCGAU corr_len: must be finite, got inf");
}
