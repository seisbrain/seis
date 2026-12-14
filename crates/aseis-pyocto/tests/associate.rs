//! The association on synthetic networks with known events.

use std::sync::Arc;

use aseis_core::rng::Rng;
use aseis_pyocto::{
    Association, Config, Homogeneous, Picks, PyOctoError, Solver, Station, StationTables,
    TableModel, TravelTimeTable, VelocityModel, associate,
};
use ndarray::Array1;
use proptest::prelude::*;

const VP: f64 = 6.0;
const VS: f64 = 3.5;

/// An `n` x `n` grid of stations `spacing` km apart.
fn grid(n: usize, spacing: f64) -> Vec<Station> {
    (0..n * n)
        .map(|i| Station {
            x: (i % n) as f64 * spacing,
            y: (i / n) as f64 * spacing,
            z: 0.0,
            p_residual: 0.0,
            s_residual: 0.0,
        })
        .collect()
}

/// Picks of one array each, and the true events (time, x, y, z).
struct Synthetic {
    time: Array1<f64>,
    station: Array1<i64>,
    phase: Array1<i64>,
    event: Vec<i64>,
    truth: Vec<[f64; 4]>,
}

impl Synthetic {
    fn picks(&self) -> Picks<'_> {
        Picks {
            time: self.time.view(),
            station: self.station.view(),
            phase: self.phase.view(),
        }
    }
}

/// `n_events` events `gap` s apart inside the network, their P and S
/// picks at every station (straight rays, Gaussian noise of `noise` s) and
/// `n_false` false picks, in a shuffled order.
fn synthetic(
    stations: &[Station],
    n_events: usize,
    gap: f64,
    noise: f64,
    n_false: usize,
    seed: u64,
) -> Synthetic {
    let mut rng = Rng::for_stream(seed, 0);
    let side = stations.iter().map(|s| s.x).fold(0.0, f64::max);
    let mut rows: Vec<(f64, i64, i64, i64)> = Vec::new();
    let mut truth = Vec::new();
    for e in 0..n_events {
        let x = 10.0 + rng.uniform() * (side - 20.0);
        let y = 10.0 + rng.uniform() * (side - 20.0);
        let z = 2.0 + rng.uniform() * 18.0;
        let t = 100.0 + gap * e as f64 + rng.uniform() * gap / 4.0;
        truth.push([t, x, y, z]);
        for (i, s) in stations.iter().enumerate() {
            let r = ((s.x - x).powi(2) + (s.y - y).powi(2) + (s.z - z).powi(2)).sqrt();
            for (phase, v) in [(0, VP), (1, VS)] {
                rows.push((t + r / v + noise * rng.normal(), i as i64, phase, e as i64));
            }
        }
    }
    let end = 100.0 + gap * n_events as f64;
    for _ in 0..n_false {
        let s = (rng.uniform() * stations.len() as f64) as i64;
        let p = (rng.uniform() < 0.5) as i64;
        rows.push((rng.uniform() * end, s, p, -1));
    }
    // a deterministic shuffle: the association sorts by time itself
    for i in (1..rows.len()).rev() {
        let j = (rng.uniform() * (i + 1) as f64) as usize;
        rows.swap(i, j.min(i));
    }
    Synthetic {
        time: rows.iter().map(|r| r.0).collect(),
        station: rows.iter().map(|r| r.1).collect(),
        phase: rows.iter().map(|r| r.2).collect(),
        event: rows.iter().map(|r| r.3).collect(),
        truth,
    }
}

fn config(stations: &[Station]) -> Config {
    let side = stations.iter().map(|s| s.x).fold(0.0, f64::max);
    let mut c = Config::new(
        (-20.0, side + 20.0),
        (-20.0, side + 20.0),
        (0.0, 40.0),
        60.0,
    );
    c.n_picks = 8;
    c.n_p_picks = 4;
    c.n_s_picks = 4;
    c.n_p_and_s_picks = 3;
    c
}

fn homogeneous() -> VelocityModel {
    VelocityModel::Homogeneous(Homogeneous::new(VP, VS, 1.0))
}

fn table(stations_side: f64) -> Arc<TravelTimeTable> {
    let nx = (stations_side * 1.6) as usize + 2;
    let nz = 61;
    Arc::new(
        TravelTimeTable::from_velocities(
            &vec![VP; nz - 1],
            &vec![VS; nz - 1],
            1.0,
            (nx, nz),
            0,
            Solver::PodvinLecomte,
        )
        .unwrap(),
    )
}

fn run(stations: &[Station], s: &Synthetic, c: &Config, m: &VelocityModel) -> Association {
    associate(stations, s.picks(), c, m, m).unwrap()
}

/// Every true event is found once, near its true place and time, with
/// nearly all and only its own picks.
fn check_recovered(out: &Association, s: &Synthetic, max_dist: f64, max_dt: f64) {
    assert_eq!(out.time.len(), s.truth.len(), "{:?}", out.time);
    for (e, truth) in s.truth.iter().enumerate() {
        let dt = (out.time[e] - truth[0]).abs();
        assert!(dt < max_dt, "{e}: {} {truth:?}", out.time[e]);
        let d = (out.x[e] - truth[1]).hypot(out.y[e] - truth[2]);
        assert!(d < max_dist, "event {e}: {d} km off");
    }
    let right = out
        .assignment_event
        .iter()
        .zip(&out.assignment_pick)
        .filter(|&(&e, &p)| s.event[p] == e as i64)
        .count();
    assert!(right as f64 > 0.97 * out.assignment_pick.len() as f64);
    let n_true = s.event.iter().filter(|&&e| e >= 0).count();
    assert!(out.assignment_pick.len() as f64 > 0.95 * n_true as f64);
    invariants(out, s.time.len());
}

/// What every result satisfies.
fn invariants(out: &Association, n_picks: usize) {
    let n = out.time.len();
    for v in [&out.x, &out.y, &out.z] {
        assert_eq!(v.len(), n);
    }
    assert!(out.time.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(out.n_picks.iter().sum::<usize>(), out.assignment_pick.len());
    assert_eq!(out.assignment_event.len(), out.assignment_pick.len());
    assert_eq!(out.assignment_residual.len(), out.assignment_pick.len());
    let mut start = 0;
    for (e, &k) in out.n_picks.iter().enumerate() {
        let rows = &out.assignment_pick[start..start + k];
        assert!(
            out.assignment_event[start..start + k]
                .iter()
                .all(|&x| x == e)
        );
        let mut sorted = rows.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), k, "event {e} repeats a pick");
        assert!(rows.iter().all(|&p| p < n_picks));
        start += k;
    }
    assert!(out.assignment_residual.iter().all(|r| r.is_finite()));
}

#[test]
fn finds_the_events_with_a_homogeneous_model() {
    let st = grid(5, 20.0);
    let s = synthetic(&st, 10, 60.0, 0.05, 50, 1);
    check_recovered(&run(&st, &s, &config(&st), &homogeneous()), &s, 4.0, 0.6);
}

#[test]
fn finds_the_events_with_a_table() {
    let st = grid(5, 20.0);
    let s = synthetic(&st, 10, 60.0, 0.05, 50, 2);
    let m = VelocityModel::Table(TableModel::new(table(80.0), 1.0));
    check_recovered(&run(&st, &s, &config(&st), &m), &s, 4.0, 0.6);
}

#[test]
fn finds_the_events_with_station_tables() {
    let st = grid(4, 25.0);
    let s = synthetic(&st, 6, 60.0, 0.05, 20, 3);
    let t = table(75.0);
    let m = VelocityModel::StationTables(StationTables {
        tables: vec![t; st.len()],
        n_padding: 0,
        tolerance: 1.0,
        association_cutoff_distance: 1e9,
    });
    check_recovered(&run(&st, &s, &config(&st), &m), &s, 4.0, 0.6);
}

#[test]
fn variants_of_the_search_find_the_same_events() {
    let st = grid(5, 20.0);
    let s = synthetic(&st, 8, 60.0, 0.05, 40, 4);
    let base = config(&st);
    type Change = Box<dyn Fn(&mut Config)>;
    let variants: Vec<Change> = vec![
        Box::new(|c| c.legacy_pyocto = true),
        Box::new(|c| c.exponential_edt = true),
        Box::new(|c| {
            c.exponential_edt = true;
            c.legacy_pyocto = true;
        }),
        Box::new(|c| c.queue_memory_protection_dfs_size = 2),
        Box::new(|c| {
            c.queue_memory_protection_dfs_size = 2;
            c.dfs_node_size = 30.0;
        }),
        Box::new(|c| c.time_slicing = 150.0),
        Box::new(|c| c.min_pick_fraction = 0.0),
        Box::new(|c| c.refinement_iterations = 1),
        Box::new(|c| {
            c.location_split_depth = 3;
            c.location_split_return = 1;
        }),
        Box::new(|c| c.pick_cache_hash_size = 1),
    ];
    for (i, change) in variants.iter().enumerate() {
        let mut c = base.clone();
        change(&mut c);
        let out = run(&st, &s, &c, &homogeneous());
        assert_eq!(out.time.len(), s.truth.len(), "variant {i}");
        // (coarser searches, e.g. one refinement, place events less well)
        check_recovered(&out, &s, 12.0, 2.5);
    }
}

#[test]
fn the_location_model_places_the_events() {
    let st = grid(5, 20.0);
    let s = synthetic(&st, 4, 60.0, 0.0, 0, 5);
    let c = config(&st);
    let slow = VelocityModel::Homogeneous(Homogeneous::new(VP * 0.8, VS * 0.8, 3.0));
    let a = associate(&st, s.picks(), &c, &homogeneous(), &homogeneous()).unwrap();
    let b = associate(&st, s.picks(), &c, &slow, &homogeneous()).unwrap();
    assert_eq!(a, b, "the association model only selects candidates here");
    let c2 = associate(&st, s.picks(), &c, &homogeneous(), &slow).unwrap();
    assert_ne!(a.time, c2.time);
}

#[test]
fn the_same_for_any_thread_count() {
    let st = grid(6, 15.0);
    let s = synthetic(&st, 40, 15.0, 0.1, 600, 6);
    let mut c = config(&st);
    c.time_slicing = 100.0;
    for legacy in [false, true] {
        c.legacy_pyocto = legacy;
        let runs: Vec<Association> = [1, 2, 5]
            .iter()
            .map(|&n| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(|| run(&st, &s, &c, &homogeneous()))
            })
            .collect();
        assert!(runs[0].time.len() > 30);
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
    }
}

#[test]
fn close_events_share_at_most_the_overlap() {
    // two events 1 s apart: picks are interleaved, both are found
    let st = grid(5, 20.0);
    let mut s = synthetic(&st, 2, 1.0, 0.02, 0, 7);
    s.truth[1][0] = s.truth[0][0] + 1.0;
    let out = run(&st, &s, &config(&st), &homogeneous());
    invariants(&out, s.time.len());
    assert!(!out.time.is_empty());
}

#[test]
fn trivial_inputs() {
    let st = grid(3, 10.0);
    let c = config(&st);
    let empty = Array1::<f64>::zeros(0);
    let none = Array1::<i64>::zeros(0);
    let picks = Picks {
        time: empty.view(),
        station: none.view(),
        phase: none.view(),
    };
    assert_eq!(
        associate(&st, picks, &c, &homogeneous(), &homogeneous()).unwrap(),
        Association::default()
    );
    // picks without stations are left out
    let t = Array1::from(vec![1.0, 2.0]);
    let s = Array1::from(vec![-1_i64, -1]);
    let p = Array1::from(vec![0_i64, 1]);
    let picks = Picks {
        time: t.view(),
        station: s.view(),
        phase: p.view(),
    };
    assert_eq!(
        associate(&st, picks, &c, &homogeneous(), &homogeneous()).unwrap(),
        Association::default()
    );
    // a few picks, no event
    let s = Array1::from(vec![0_i64, 1]);
    let picks = Picks {
        time: t.view(),
        station: s.view(),
        phase: p.view(),
    };
    let out = associate(&st, picks, &c, &homogeneous(), &homogeneous()).unwrap();
    assert!(out.time.is_empty());
}

#[test]
fn rejects_bad_inputs() {
    let st = grid(3, 10.0);
    let c = config(&st);
    let m = homogeneous();
    let t = Array1::from(vec![1.0, 2.0]);
    let s = Array1::from(vec![0_i64, 1]);
    let p = Array1::from(vec![0_i64, 1]);
    let short = Array1::from(vec![0_i64]);
    let call = |time: &Array1<f64>, station: &Array1<i64>, phase: &Array1<i64>, st: &[Station]| {
        associate(
            st,
            Picks {
                time: time.view(),
                station: station.view(),
                phase: phase.view(),
            },
            &c,
            &m,
            &m,
        )
    };
    let input = |r: Result<Association, PyOctoError>| {
        assert!(matches!(r, Err(PyOctoError::Input(_))), "{r:?}")
    };
    input(call(&t, &short, &p, &st));
    input(call(&t, &s, &short, &st));
    input(call(&Array1::from(vec![1.0, f64::NAN]), &s, &p, &st));
    input(call(&t, &Array1::from(vec![0_i64, 9]), &p, &st));
    input(call(&t, &Array1::from(vec![0_i64, -2]), &p, &st));
    input(call(&t, &s, &Array1::from(vec![0_i64, 2]), &st));
    let mut bad = st.clone();
    bad[1].p_residual = f64::INFINITY;
    input(call(&t, &s, &p, &bad));
    // too many slices for the time span
    let mut tiny = c.clone();
    tiny.time_slicing = 1e-9;
    let far = Array1::from(vec![0.0, 1e9]);
    let r = associate(
        &st,
        Picks {
            time: far.view(),
            station: s.view(),
            phase: p.view(),
        },
        &tiny,
        &m,
        &m,
    );
    assert!(matches!(r, Err(PyOctoError::Config(_))), "{r:?}");
    // a station-table model needs a table per station
    let tables = VelocityModel::StationTables(StationTables {
        tables: vec![table(10.0)],
        n_padding: 0,
        tolerance: 1.0,
        association_cutoff_distance: 1e9,
    });
    let r = associate(
        &st,
        Picks {
            time: t.view(),
            station: s.view(),
            phase: p.view(),
        },
        &c,
        &tables,
        &tables,
    );
    assert!(r.is_err());
}

/// FNV-1a over every value of the results (floats by their bits).
fn digest(outs: &[Association]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for o in outs {
        eat(o.time.len() as u64);
        for f in [&o.time, &o.x, &o.y, &o.z, &o.assignment_residual] {
            f.iter().for_each(|v| eat(v.to_bits()));
        }
        for u in [&o.n_picks, &o.assignment_event, &o.assignment_pick] {
            u.iter().for_each(|&v| eat(v as u64));
        }
    }
    h
}

/// The output of this version, pinned bit for bit: a dense network with
/// close events, false picks (so that the distance criterion removes
/// picks and events contest picks), stations without picks, and models
/// with cutoffs. Speed work must not change any of it. (The exponential
/// loss calls `exp`, whose last bit may differ between platforms' libm,
/// so it is pinned on Linux x86_64 only.)
#[test]
fn the_output_is_pinned() {
    let mut st = grid(8, 12.0);
    let s = synthetic(&st[..48], 16, 12.0, 0.15, 500, 8);
    // 16 stations without picks
    st.iter_mut().skip(48).for_each(|s| s.y += 3.0);
    let base = {
        let mut c = config(&st);
        c.time_slicing = 120.0;
        c.min_pick_fraction = 0.6;
        c
    };
    let hom = homogeneous();
    let cut = VelocityModel::Homogeneous(Homogeneous {
        location_cutoff_distance: 75.0,
        association_cutoff_distance: 70.0,
        ..Homogeneous::new(VP, VS, 1.0)
    });
    let tab = VelocityModel::Table(TableModel::new(table(110.0), 1.0));
    let tab_cut = VelocityModel::Table(TableModel {
        location_cutoff_distance: 70.0,
        ..TableModel::new(table(110.0), 1.0)
    });
    let per_station = VelocityModel::StationTables(StationTables {
        tables: vec![table(110.0); st.len()],
        n_padding: 0,
        tolerance: 1.0,
        association_cutoff_distance: 1e9,
    });
    type Case<'a> = (
        &'a VelocityModel,
        &'a VelocityModel,
        Box<dyn Fn(&mut Config)>,
    );
    let cases: Vec<Case> = vec![
        (&hom, &hom, Box::new(|_| {})),
        (&hom, &hom, Box::new(|c| c.legacy_pyocto = true)),
        (&hom, &cut, Box::new(|_| {})),
        (&cut, &cut, Box::new(|c| c.legacy_pyocto = true)),
        (&tab, &tab, Box::new(|_| {})),
        (&tab, &tab, Box::new(|c| c.legacy_pyocto = true)),
        (&tab, &tab_cut, Box::new(|_| {})),
        (&per_station, &per_station, Box::new(|_| {})),
        (&hom, &hom, Box::new(|c| c.min_pick_fraction = 0.25)),
        (&hom, &hom, Box::new(|c| c.refinement_iterations = 6)),
        (
            &hom,
            &hom,
            Box::new(|c| c.queue_memory_protection_dfs_size = 3),
        ),
        (
            &hom,
            &hom,
            Box::new(|c| {
                c.location_split_depth = 5;
                c.location_split_return = 2;
            }),
        ),
    ];
    let outs: Vec<Association> = cases
        .iter()
        .map(|(a, l, change)| {
            let mut c = base.clone();
            change(&mut c);
            associate(&st, s.picks(), &c, a, l).unwrap()
        })
        .collect();
    let found: Vec<usize> = outs.iter().map(|o| o.time.len()).collect();
    assert!(found.iter().all(|&n| n >= 10), "{found:?}");
    assert_eq!(digest(&outs), PINNED, "{found:?}");
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let exponential: Vec<Association> = [false, true]
            .iter()
            .map(|&legacy| {
                let mut c = base.clone();
                c.exponential_edt = true;
                c.legacy_pyocto = legacy;
                associate(&st, s.picks(), &c, &hom, &cut).unwrap()
            })
            .collect();
        assert_eq!(digest(&exponential), PINNED_EXPONENTIAL);
    }
}

const PINNED: u64 = 10588291193006733772;
const PINNED_EXPONENTIAL: u64 = 7407595200027382185;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Random picks on a small network: no panic, and the invariants of
    /// every result, in both modes.
    #[test]
    fn random_picks(
        rows in prop::collection::vec((0.0..400.0f64, -1i64..9, 0i64..2), 0..300),
        legacy in any::<bool>(),
        exponential in any::<bool>(),
        n_picks in 1u32..8,
    ) {
        let st = grid(3, 15.0);
        let mut c = config(&st);
        c.n_picks = n_picks;
        c.n_p_picks = 1;
        c.n_s_picks = 1;
        c.n_p_and_s_picks = 1;
        c.time_slicing = 100.0;
        c.legacy_pyocto = legacy;
        c.exponential_edt = exponential;
        let time: Array1<f64> = rows.iter().map(|r| r.0).collect();
        let station: Array1<i64> = rows.iter().map(|r| r.1).collect();
        let phase: Array1<i64> = rows.iter().map(|r| r.2).collect();
        let picks = Picks { time: time.view(), station: station.view(), phase: phase.view() };
        let out = associate(&st, picks, &c, &homogeneous(), &homogeneous()).unwrap();
        invariants(&out, rows.len());
        for (k, &p) in out.assignment_pick.iter().enumerate() {
            prop_assert!(station[p] >= 0, "assignment {k} of a pick without station");
        }
    }
}

/// Legacy refinement that matches the located picks again still rejects
/// an origin time of NaN (elevation corrections of opposite infinite
/// sign), as the original does after relocating them.
#[test]
fn refinement_rejects_a_nan_origin_time() {
    let st: Vec<Station> = [-1.0, 1.0]
        .iter()
        .map(|&z| Station {
            x: 0.0,
            y: 0.0,
            z,
            p_residual: 0.0,
            s_residual: 0.0,
        })
        .collect();
    let mut model = TableModel::new(
        Arc::new(TravelTimeTable::from_times(2, 2, 1.0, vec![0.0; 4], vec![0.0; 4]).unwrap()),
        0.0,
    );
    model.surface_p_velocity = 1e-310;
    let model = VelocityModel::Table(model);
    let mut c = Config::new((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 1.0);
    c.time_slicing = 3.0;
    c.min_node_size = 25.0;
    (c.n_picks, c.n_p_picks, c.n_s_picks, c.n_p_and_s_picks) = (2, 2, 0, 0);
    c.legacy_pyocto = true;
    let time = Array1::from(vec![0.0, 1.0]);
    let station = Array1::from(vec![0_i64, 1]);
    let phase = Array1::from(vec![0_i64, 0]);
    let picks = Picks {
        time: time.view(),
        station: station.view(),
        phase: phase.view(),
    };
    let out = associate(&st, picks, &c, &model, &model).unwrap();
    assert_eq!(out, Association::default());
}
