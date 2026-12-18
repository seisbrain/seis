//! Ray paths and pierce points through the public API: golden values of
//! ObsPy's TauP, sweeps, errors, the deviations from ObsPy, and properties
//! (paths run from the source to the receiver and end at the arrival,
//! thread-count independence).

use proptest::prelude::*;
use seis_taup::{
    Arrival, Model, PATH_RAY_PARAM_TOL, PathPoint, Paths, Query, SplitDepths, TaupError, builtin,
    pierce_points_by, ray_paths_by,
};

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn query(s: f64, r: f64, d: f64) -> impl Fn(usize) -> Query + Sync {
    move |_| Query {
        source_depth: s,
        receiver_depth: r,
        distance: d,
    }
}

fn paths(model: &Model, s: f64, r: f64, d: f64, phases: &[&str]) -> Paths {
    ray_paths_by(model, 1, query(s, r, d), &names(phases), usize::MAX).unwrap()
}

fn pierce(model: &Model, s: f64, r: f64, d: f64, phases: &[&str], extra: &[f64]) -> Paths {
    pierce_points_by(model, 1, query(s, r, d), &names(phases), extra, usize::MAX).unwrap()
}

/// The points of arrival `i`.
fn points(p: &Paths, i: usize) -> &[PathPoint] {
    &p.points[p.starts[i]..p.starts[i + 1]]
}

/// The phase name of arrival `i`.
fn phase(p: &Paths, i: usize) -> &str {
    &p.arrivals.names[p.arrivals.rows[i].phase]
}

const MODELS: [&str; 3] = ["iasp91", "ak135", "prem"];
const PHASES: &[&str] = &[
    "ttall", "Pn", "Sn", "Pg", "Sg", "PKiKP", "PKJKP", "P410s", "Pv410P", "P^410P", "4kmps",
];

/// ObsPy 1.5.2's pierce points of P at 35 degrees from a source at 10 km in
/// iasp91 (`get_pierce_points(10, 35, ["P"])`): distance (rad), depth (km)
/// and time (s) of each.
const PIERCE_P_35: &[(f64, f64, f64)] = &[
    (0.0, 10.0, 0.0),
    (0.000_793_415_435_269_155_6, 20.0, 1.930_970_421_261_854_8),
    (0.002_179_202_731_128_21, 35.0, 4.605_762_706_621_966),
    (0.025_570_019_136_947_91, 210.0, 32.712_730_365_918_32),
    (0.058_571_782_576_610_58, 410.0, 65.356_079_930_639_84),
    (0.122_709_454_772_613_07, 660.0, 111.333_818_357_962_22),
    (
        0.305_037_314_508_310_4,
        843.201_468_796_890_8,
        205.247_623_094_887_1,
    ),
    (0.487_365_174_244_007_7, 660.0, 299.161_427_831_812_03),
    (0.551_502_846_440_010_2, 410.0, 345.139_166_259_134_4),
    (0.584_504_609_879_672_9, 210.0, 377.782_515_823_855_93),
    (0.607_895_426_285_492_6, 35.0, 405.889_483_483_152_3),
    (0.609_281_213_581_351_7, 20.0, 408.564_275_768_512_4),
    (0.610_074_629_016_620_8, 10.0, 410.495_246_189_774_26),
    (0.610_865_238_198_015_2, 0.0, 412.425_446_261_247_15),
];

#[test]
fn golden_pierce_points_of_obspy() {
    let m = builtin("iasp91").unwrap();
    let p = pierce(&m, 10.0, 0.0, 35.0, &["P"], &[]);
    assert_eq!(p.arrivals.rows.len(), 1);
    let pts = points(&p, 0);
    assert_eq!(pts.len(), PIERCE_P_35.len());
    for (x, &(dist, depth, time)) in pts.iter().zip(PIERCE_P_35) {
        assert!((x.dist - dist).abs() < 1e-12, "{} {}", x.dist, dist);
        assert!((x.depth - depth).abs() < 1e-9, "{} {}", x.depth, depth);
        assert!((x.time - time).abs() < 1e-9, "{} {}", x.time, time);
    }
}

/// ObsPy's `test_pierce_add_depth`: PcP at 50 degrees from 300 km pierces
/// an added depth of 1000 km at 0.051 rad.
#[test]
fn extra_depths_add_pierce_points() {
    let m = builtin("iasp91").unwrap();
    let p = pierce(&m, 300.0, 0.0, 50.0, &["PcP"], &[1000.0]);
    let pts = points(&p, 0);
    assert_eq!(pts[3].depth, 1000.0);
    assert!((pts[3].dist - 0.051).abs() < 2e-3);
    // without it, no point there
    let p = pierce(&m, 300.0, 0.0, 50.0, &["PcP"], &[]);
    assert!(points(&p, 0).iter().all(|x| x.depth != 1000.0));
}

/// Every path of every phase of `ttall` (and more) in the bundled models
/// starts at the source and ends at the receiver and the arrival, and
/// goes forward in distance and time; pierce points too, and their depths
/// are among the path's.
#[test]
fn paths_run_from_the_source_to_the_arrival() {
    for name in MODELS {
        let m = builtin(name).unwrap();
        for (s, r) in [(0.0, 0.0), (10.0, 0.0), (300.0, 2.0), (650.0, 0.0)] {
            for d in [1.0, 15.0, 50.0, 105.0, 150.0, 179.0] {
                let p = paths(&m, s, r, d, PHASES);
                let q = pierce(&m, s, r, d, PHASES, &[]);
                assert_eq!(p.arrivals.rows.len(), q.arrivals.rows.len());
                assert_eq!(p.starts.len(), p.arrivals.rows.len() + 1);
                for (i, a) in p.arrivals.rows.iter().enumerate() {
                    let what = format!("{name} {s} {r} {d} {}", phase(&p, i));
                    for pts in [points(&p, i), points(&q, i)] {
                        let (first, last) = (pts[0], pts[pts.len() - 1]);
                        assert_eq!(
                            (first.time, first.dist, first.depth),
                            (0.0, 0.0, s),
                            "{what}"
                        );
                        // (a surface wave ends at the surface, as in ObsPy)
                        let end = if phase(&p, i).ends_with("kmps") {
                            0.0
                        } else {
                            r
                        };
                        assert_eq!(last.depth, end, "{what}");
                        // (pierce points are interpolated between the
                        // model's sampled rays: 0.05 s off near caustics)
                        assert!((last.dist - a.purist_dist).abs() < 1e-4, "{what}");
                        assert!((last.time - a.time).abs() < 0.1, "{what}");
                        for w in pts.windows(2) {
                            assert!(w[1].dist >= w[0].dist && w[1].time >= w[0].time, "{what}");
                        }
                        assert!(pts.iter().all(|x| (0.0..=m.radius()).contains(&x.depth)));
                    }
                    let path = points(&p, i);
                    assert!(path.iter().all(|x| x.ray_param == a.ray_param), "{what}");
                    // A path's end is at the arrival up to the ray
                    // parameter's refinement (1e-6 s/rad): 1.6e-5 rad and
                    // 0.012 s off for PP at 1 degree in PREM, by a caustic.
                    assert!((path[path.len() - 1].time - a.time).abs() < 0.05, "{what}");
                }
            }
        }
    }
}

/// The arrivals of paths are those of travel times, refined further.
#[test]
fn paths_have_the_arrivals_of_travel_times() {
    let m = builtin("iasp91").unwrap();
    let tt = seis_taup::travel_times(&m, &[100.0], &[0.0], &[60.0], &names(&["ttall"])).unwrap();
    let p = paths(&m, 100.0, 0.0, 60.0, &["ttall"]);
    assert_eq!(tt.rows.len(), p.arrivals.rows.len());
    for (a, b) in tt.rows.iter().zip(&p.arrivals.rows) {
        assert_eq!((a.phase, a.ray_param_index), (b.phase, b.ray_param_index));
        assert!((a.time - b.time).abs() < 0.01 && (a.ray_param - b.ray_param).abs() < 0.1);
    }
}

/// A head wave runs along the Moho, a diffracted wave along the core.
#[test]
fn head_and_diffracted_waves_run_along_their_boundary() {
    let m = builtin("iasp91").unwrap();
    for (ph, d, depth) in [
        ("Pn", 10.0, m.tau.moho_depth),
        ("Pdiff", 120.0, m.tau.cmb_depth),
    ] {
        let p = paths(&m, 0.0, 0.0, d, &[ph]);
        let pts = points(&p, 0);
        let along = pts
            .windows(2)
            .filter(|w| w[0].depth == depth && w[1].depth == depth)
            .map(|w| w[1].dist - w[0].dist)
            .fold(0.0, f64::max);
        assert!(along > 0.05, "{ph} {along}");
    }
}

/// A depth the model is split at is no discontinuity (deviation 15):
/// `P410s` converts at PREM's 400 km with or without a pierce depth at
/// 410 km, as in TauP Java (ObsPy converts at 410 km).
#[test]
fn extra_depths_are_no_discontinuities() {
    let m = builtin("prem").unwrap();
    let plain = pierce(&m, 104.13, 24.67, 86.4, &["P410s", "P^410P"], &[]);
    let split = pierce(&m, 104.13, 24.67, 86.4, &["P410s", "P^410P"], &[410.0]);
    for (a, b) in plain.arrivals.rows.iter().zip(&split.arrivals.rows) {
        assert_eq!(
            plain.arrivals.purist_names[a.purist_name],
            split.arrivals.purist_names[b.purist_name]
        );
        assert!((a.time - b.time).abs() < 1e-6);
    }
    assert_eq!(split.arrivals.purist_names, ["P400.0s", "P^400P"]);
    assert!(points(&split, 0).iter().any(|x| x.depth == 410.0));
    // nor is a source depth (ObsPy converts P410s from 405 km at 405 km;
    // TauP Java at 400 km, 608.54 s at 60 degrees)
    let tt = seis_taup::travel_times(&m, &[405.0], &[0.0], &[60.0], &names(&["P410s"])).unwrap();
    assert_eq!(tt.purist_names[tt.rows[0].purist_name], "P400.0s");
    assert!((tt.rows[0].time - 608.54).abs() < 0.02);
}

/// S waves turning between added depths have pierce points (deviation 16;
/// ObsPy raises AttributeError there).
#[test]
fn s_waves_turning_between_extra_depths() {
    let m = builtin("iasp91").unwrap();
    let p = pierce(&m, 0.0, 0.0, 61.4, &["S", "SS", "PcP"], &[1000.0, 2500.0]);
    assert_eq!(p.arrivals.rows.len(), 3);
    let s = (0..3).find(|&i| phase(&p, i) == "S").unwrap();
    let pts = points(&p, s);
    assert!(pts.iter().any(|x| x.depth == 1000.0));
    let deepest = pts.iter().map(|x| x.depth).fold(0.0, f64::max);
    assert!(deepest > 1000.0 && deepest < 2500.0, "{deepest}");
}

#[test]
fn bad_inputs_are_errors() {
    let m = builtin("iasp91").unwrap();
    for extra in [-1.0, f64::NAN, 6371.0, f64::INFINITY] {
        let e = pierce_points_by(&m, 1, query(0.0, 0.0, 30.0), &names(&["P"]), &[extra], 10);
        assert!(matches!(e, Err(TaupError::Input(_))), "{extra}");
    }
    let e = ray_paths_by(&m, 1, query(-1.0, 0.0, 30.0), &names(&["P"]), 10);
    assert!(matches!(e, Err(TaupError::Input(_))));
    let e = ray_paths_by(&m, 1, query(0.0, 0.0, f64::NAN), &names(&["P"]), 10);
    assert!(matches!(e, Err(TaupError::Input(_))));
    let e = ray_paths_by(&m, 1, query(0.0, 0.0, 30.0), &names(&["Pv410"]), 10);
    assert!(matches!(e, Err(TaupError::Phase(_))));
}

/// More points than allowed is an input error, whatever the threads.
#[test]
fn too_many_points_are_an_error() {
    let m = builtin("iasp91").unwrap();
    let all = paths(&m, 10.0, 0.0, 30.0, &["P", "S"]);
    let n = all.points.len();
    let at = |limit| ray_paths_by(&m, 50, query(10.0, 0.0, 30.0), &names(&["P", "S"]), limit);
    assert!(at(50 * n).is_ok());
    let e = at(50 * n - 1).unwrap_err();
    assert_eq!(e, TaupError::TooManyPoints(50 * n - 1));
    assert!(
        e.to_string()
            .starts_with(&format!("more than {} points", 50 * n - 1))
    );
    // one query of one phase with many long arrivals stops within one
    // arrival's points of the limit
    let long = "P".repeat(60);
    let one = ray_paths_by(&m, 1, query(10.0, 0.0, 35.0), &names(&[&long]), usize::MAX).unwrap();
    assert!(one.points.len() > 500_000 && one.arrivals.rows.len() > 10);
    let e = ray_paths_by(&m, 1, query(10.0, 0.0, 35.0), &names(&[&long]), 10_000).unwrap_err();
    assert_eq!(e, TaupError::TooManyPoints(10_000));
}

/// Depths within 1e-6 km of a discontinuity are the discontinuity
/// (deviation 20): the travel times, paths and pierce points of a source
/// there have the same arrivals, and an extra depth there leaves no phase
/// out (ObsPy fails on a source at 209.999999 km, loses P and pP from one
/// at 210.0000005 km and P's pierce points with an extra depth there).
#[test]
fn depths_near_discontinuities_are_the_discontinuity() {
    let m = builtin("iasp91").unwrap();
    let phases = names(&["P", "pP", "S"]);
    for (source, distance) in [
        (10.0, 78.6),
        (209.9999995, 78.6),
        (209.999999, 50.0),
        (210.0000005, 50.0),
    ] {
        let tt = seis_taup::travel_times(&m, &[source], &[0.0], &[distance], &phases).unwrap();
        let at = |x: f64| if (x - 210.0).abs() < 1e-6 { 210.0 } else { x };
        let exact =
            seis_taup::travel_times(&m, &[at(source)], &[0.0], &[distance], &phases).unwrap();
        assert_eq!(tt.rows, exact.rows);
        let paths = ray_paths_by(&m, 1, query(source, 0.0, distance), &phases, usize::MAX).unwrap();
        let extra = [210.0000005, 35.0000001];
        let pierce = pierce_points_by(
            &m,
            1,
            query(source, 0.0, distance),
            &phases,
            &extra,
            usize::MAX,
        )
        .unwrap();
        for p in [&paths, &pierce] {
            assert!(p.arrivals.skipped.is_empty(), "{:?}", p.arrivals.skipped);
            let got: Vec<_> = (0..p.arrivals.rows.len()).map(|i| phase(p, i)).collect();
            let want: Vec<_> = tt.rows.iter().map(|r| tt.names[r.phase].as_str()).collect();
            assert_eq!(got, want, "source {source} at {distance}");
        }
        for i in 0..pierce.arrivals.rows.len() {
            let pts = points(&pierce, i);
            assert_eq!(pts[0].depth, at(source));
            assert!(pts.iter().any(|x| x.depth == 210.0) || at(source) == 210.0);
        }
    }
}

/// Depths within 1e-6 km of each other are one when the model is split
/// (deviation 20; ObsPy and the split fail on "TauBranch not compatible
/// with slowness sampling"), and more than `MAX_EXTRA_DEPTHS` extra depths
/// are refused.
#[test]
fn nearly_equal_split_depths_are_one() {
    let m = builtin("iasp91").unwrap();
    // a receiver 1e-10 km from the source, an extra depth 1e-14 km from
    // the receiver, two extra depths 1e-10 km apart
    let tt = seis_taup::travel_times(&m, &[1.0000000001], &[1.0], &[27.0], &names(&["P"])).unwrap();
    let same = seis_taup::travel_times(
        &m,
        &[1.0000000001],
        &[1.0000000001],
        &[27.0],
        &names(&["P"]),
    )
    .unwrap();
    assert_eq!(tt.rows, same.rows);
    let p = pierce(
        &m,
        0.0,
        2.0000000000000284e-4,
        27.0,
        &["P"],
        &[1.9999999999998863e-4],
    );
    assert!(!p.arrivals.rows.is_empty());
    let p = pierce(&m, 0.0, 0.0, 27.0, &["P"], &[1.0, 1.0000000001]);
    let q = pierce(&m, 0.0, 0.0, 27.0, &["P"], &[1.0]);
    assert_eq!(p, q);
    let split = m
        .split_depths(1.0, 1.0 + 1e-7, &[2.0, 1.0 + 5e-7, 2.0 + 1e-9, 3.0])
        .unwrap();
    assert_eq!(
        split,
        SplitDepths {
            source: 1.0,
            receiver: 1.0,
            extra: vec![2.0, 3.0],
            kept: vec![0, 3],
        }
    );
    // depths within 1e-6 km of a discontinuity (iasp91's 210 km, 35 km,
    // the surface) are the discontinuity
    let split = m
        .split_depths(209.9999995, 1e-9, &[210.0000005, 35.0000001, 100.0])
        .unwrap();
    assert_eq!(
        split,
        SplitDepths {
            source: 210.0,
            receiver: 0.0,
            extra: vec![35.0, 100.0],
            kept: vec![1, 2],
        }
    );
    // a receiver near both the source and a discontinuity is on the
    // discontinuity, and so compared with the source: 1.2e-6 km apart, two
    // depths (the receiver's within 1e-6 km of the source's no more)
    let split = m.split_depths(34.9999988, 34.9999995, &[]).unwrap();
    assert_eq!((split.source, split.receiver), (34.9999988, 35.0));
    let at = |r: f64| {
        seis_taup::travel_times(&m, &[34.9999988], &[r], &[50.0], &names(&["P"]))
            .unwrap()
            .rows
    };
    assert_eq!(at(34.9999995), at(35.0));
    // an extra depth left out near the source does not hide one kept
    // (10.0000011 km is 1.1e-6 km from the source, 3e-7 from the first)
    let split = m
        .split_depths(10.0, 0.0, &[10.0000008, 10.0000011])
        .unwrap();
    assert_eq!((split.extra, split.kept), (vec![10.0000011], vec![1]));
    let many: Vec<f64> = (0..=seis_taup::MAX_EXTRA_DEPTHS)
        .map(|k| 10.0 + k as f64)
        .collect();
    let e = pierce_points_by(
        &m,
        1,
        query(0.0, 0.0, 30.0),
        &names(&["P"]),
        &many,
        usize::MAX,
    );
    assert!(matches!(e, Err(TaupError::Input(ref s)) if s.contains("extra depths")));
    let fine = &many[..seis_taup::MAX_EXTRA_DEPTHS];
    assert!(
        pierce_points_by(
            &m,
            1,
            query(0.0, 0.0, 30.0),
            &names(&["P"]),
            fine,
            usize::MAX
        )
        .is_ok()
    );
}

/// Paths and pierce points do not depend on the number of threads.
#[test]
fn results_do_not_depend_on_the_thread_count() {
    let m = builtin("ak135").unwrap();
    let n = 40;
    let q = |k: usize| Query {
        source_depth: (k % 7) as f64 * 90.0,
        receiver_depth: (k % 3) as f64,
        distance: k as f64 * 4.4,
    };
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            (
                ray_paths_by(&m, n, q, &names(&["ttbasic"]), usize::MAX).unwrap(),
                pierce_points_by(&m, n, q, &names(&["ttbasic"]), &[500.0], usize::MAX).unwrap(),
            )
        })
    };
    assert_eq!(run(1), run(4));
}

/// The deviations' guard: a path or pierce point that is not finite is an
/// error, which leaves the phase out of its query.
#[test]
fn points_that_are_not_finite_are_errors() {
    let m = builtin("iasp91").unwrap();
    let (phases, _) = m.phases(&names(&["P"]), 0.0, 0.0).unwrap();
    let a = phases[0]
        .calc_time(30.0, PATH_RAY_PARAM_TOL)
        .unwrap()
        .remove(0);
    let bad = Arrival {
        purist_dist: f64::NAN,
        ..a.clone()
    };
    assert!(phases[0].pierce(&bad).is_err());
    let bad = Arrival {
        ray_param: f64::NAN,
        ..a.clone()
    };
    assert!(phases[0].path(&bad).is_err());
    for index in [usize::MAX - 1, usize::MAX] {
        let bad = Arrival {
            ray_param_index: index,
            ..a.clone()
        };
        assert!(phases[0].pierce(&bad).is_err());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Paths of random queries start at the source, end at the receiver
    /// and the arrival, and go forward; pierce points with a random extra
    /// depth have a point there when the path crosses it.
    #[test]
    fn random_paths(
        model in 0usize..3,
        s in 0.0f64..700.0,
        r in prop_oneof![Just(0.0f64), 0.0f64..40.0],
        d in 0.0f64..180.0,
        phase in prop::sample::select(vec!["P", "S", "PcP", "PKIKP", "SKS", "pP", "Pdiff", "PP", "PKKP", "ScS", "Sn"]),
        extra in 50.0f64..3000.0,
    ) {
        let m = builtin(MODELS[model]).unwrap();
        let p = paths(&m, s, r, d, &[phase]);
        let q = pierce(&m, s, r, d, &[phase], &[extra]);
        prop_assert_eq!(p.arrivals.rows.len(), q.arrivals.rows.len());
        for (i, a) in p.arrivals.rows.iter().enumerate() {
            let path = points(&p, i);
            prop_assert_eq!(path[0].depth, s);
            prop_assert_eq!(path[path.len() - 1].depth, r);
            prop_assert!((path[path.len() - 1].dist - a.purist_dist).abs() < 1e-4);
            prop_assert!(path.windows(2).all(|w| w[1].dist >= w[0].dist && w[1].time >= w[0].time));
            // (the turning depth of pierce points is interpolated: a few
            // km off near caustics)
            let deepest = path.iter().map(|x| x.depth).fold(0.0, f64::max);
            let pts = points(&q, i);
            if deepest > extra + 10.0 && s < extra && r < extra {
                prop_assert!(pts.iter().any(|x| x.depth == extra));
            }
            prop_assert!(pts.iter().all(|x| x.depth <= deepest + 10.0));
        }
    }
}
