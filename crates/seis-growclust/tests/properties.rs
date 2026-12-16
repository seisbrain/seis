//! Properties of the relocation: recovery from exact data, independence of
//! the input order where the algorithm is order-independent, and
//! independence of the thread count.

mod common;

use common::*;
use proptest::prelude::*;
use seis_growclust::io::{DiffTimeArrays, EventList, XcorData};
use seis_growclust::{Config, DEGKM, Output, SampleType, relocate_with_tables};

fn run(ev: &EventList, syn: &Synthetic, d: &DiffTimeArrays, cfg: &Config) -> Output {
    relocate_with_tables(
        &ev.view(),
        &syn.stations.view(),
        &d.view(),
        example_tables(),
        cfg,
    )
    .unwrap()
}

/// Bitwise comparison that treats NaN as equal to itself.
fn same(a: &Output, b: &Output) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

fn small(seed: u64, noise: f64) -> SynthSpec {
    SynthSpec {
        n_clusters: 1,
        per_cluster: 6,
        n_stations: 16,
        pair_frac: 1.0,
        noise,
        seed,
        ..SynthSpec::default()
    }
}

/// Rows of the differential-time data, grouped by event pair, in the order
/// given by `perm` (a permutation of the pairs).
fn reorder_pairs(x: &XcorData, perm: &[usize]) -> XcorData {
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    for k in 1..=x.dt.len() {
        if k == x.dt.len() || (x.id1[k], x.id2[k]) != (x.id1[start], x.id2[start]) {
            blocks.push((start, k));
            start = k;
        }
    }
    let mut out = XcorData::default();
    // blocks named in `perm` first (first mention counts), then the rest
    let mut order: Vec<usize> = Vec::new();
    let mut used = vec![false; blocks.len()];
    for k in perm.iter().map(|p| p % blocks.len()).chain(0..blocks.len()) {
        if !std::mem::replace(&mut used[k], true) {
            order.push(k);
        }
    }
    for k in order {
        for r in blocks[k].0..blocks[k].1 {
            out.id1.push(x.id1[r]);
            out.id2.push(x.id2[r]);
            out.station.push(x.station[r].clone());
            out.dt.push(x.dt[r]);
            out.rxcor.push(x.rxcor[r]);
            out.phase.push(x.phase[r]);
            out.otc.push(x.otc[r]);
        }
    }
    out
}

/// Whether two event pairs of `x` have the same similarity (`rfactor`,
/// the sum of the correlations of a pair's good observations), whose order
/// in the clustering loop is then their order in the input (the unstable
/// heapsort of `INDEXX`, as in the original). The synthetic correlations
/// are multiples of 0.001 and every station is within `delmax`, so sums
/// that differ do so by at least 0.001, and sums equal in thousandths are
/// taken as tied (a superset of the exact ties).
fn tied_similarity(x: &XcorData, rmin: f64) -> bool {
    let mut sums = Vec::new();
    let mut start = 0;
    for k in 1..=x.dt.len() {
        if k == x.dt.len() || (x.id1[k], x.id2[k]) != (x.id1[start], x.id2[start]) {
            let s: f64 = (start..k)
                .filter(|&r| x.rxcor[r] >= rmin)
                .map(|r| x.rxcor[r])
                .sum();
            sums.push((s * 1e3).round() as i64);
            start = k;
        }
    }
    sums.sort_unstable();
    sums.windows(2).any(|w| w[0] == w[1])
}

/// Tied similarities are taken in input order, as by the original's
/// `INDEXX`: with seed 860 pairs (1014, 1028) and (1014, 1035) both sum
/// to 17.994, and moving pairs changes which merges first (found by
/// `pair_order_does_not_matter`, which excludes ties since).
#[test]
fn tied_similarities_follow_pair_order() {
    let syn = synthetic(&small(860, 0.005));
    let cfg = Config::default();
    assert!(tied_similarity(&syn.xcor, cfg.rmin));
    let d2 = reorder_pairs(&syn.xcor, &[251, 9705, 6313, 851])
        .resolve(&syn.events, &syn.stations)
        .unwrap();
    let a = run(&syn.events, &syn, &syn.dts(), &cfg);
    let b = run(&syn.events, &syn, &d2, &cfg);
    assert_eq!(a.merges.event2[1..3], [4, 3]);
    assert_eq!(b.merges.event2[1..3], [3, 4]);
}

/// With exact differential times (rounded to 0.1 ms) a cluster is
/// relocated close to the true relative positions. The search is a greedy
/// shrinking-box grid search started with both clusters at their common
/// centroid, so it can stop short of the exact solution, mostly in depth
/// (which trades off with origin time); the double-precision build of the
/// original lands on the same points. The seeds are fixed (0 to 31); their
/// worst errors are 17.6 m horizontally (seed 22) and 89 m in depth (seed
/// 8), and the caps add 7 m and 31 m. Over seeds 0 to 99 999 the errors
/// have a long tail: 0.1 % of the seeds exceed 250 m in depth (worst 1.24
/// km, seed 41568) and the worst horizontal error is 70 m (seed 96506), so
/// a cap that holds for any seed would not test the recovery.
#[test]
fn exact_data_recover_relative_positions() {
    for seed in 0..32 {
        let syn = synthetic(&small(seed, 0.0));
        let d = syn.dts();
        let out = run(&syn.events, &syn, &d, &Config::default());
        let e = &out.events;
        assert!(
            e.cluster_size.iter().all(|&s| s == 6),
            "seed {seed}: {:?}",
            e.cluster_size
        );
        let c = syn.true_lat[0].to_radians().cos();
        // relative to event 0
        for k in 1..6 {
            let dx = ((e.lon[k] - e.lon[0]) - (syn.true_lon[k] - syn.true_lon[0])) * c * DEGKM;
            let dy = ((e.lat[k] - e.lat[0]) - (syn.true_lat[k] - syn.true_lat[0])) * DEGKM;
            let dz = (e.depth[k] - e.depth[0]) - (syn.true_dep[k] - syn.true_dep[0]);
            assert!(
                dx.hypot(dy) < 0.025 && dz.abs() < 0.12,
                "seed {seed}, event {k}: {dx} {dy} {dz}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 12, ..ProptestConfig::default() })]

    /// The result does not depend on the order of the event pairs when
    /// their similarity values are distinct; tied ones are taken in input
    /// order, as by the original's heapsort (`tied_similarities_follow_pair_order`;
    /// 15 of the seeds 0 to 999 have a tie, and are skipped). Within a pair
    /// the observation order is kept, so each pair's sums are the same;
    /// sums over several pairs (cluster centroids, residual statistics)
    /// change order with the pairs and differ in the last bits: at most
    /// 1.7e-18 over the 985 untied seeds with a fixed permutation each, so
    /// 1e-12 bounds rounding and nothing else.
    #[test]
    fn pair_order_does_not_matter(seed in 0u64..1000, perm in proptest::collection::vec(0usize..10_000, 0..40)) {
        let syn = synthetic(&small(seed, 0.005));
        let cfg = Config::default();
        prop_assume!(!tied_similarity(&syn.xcor, cfg.rmin));
        let d = syn.dts();
        let x2 = reorder_pairs(&syn.xcor, &perm);
        let d2 = x2.resolve(&syn.events, &syn.stations).unwrap();
        let a = run(&syn.events, &syn, &d, &cfg);
        let b = run(&syn.events, &syn, &d2, &cfg);
        prop_assert_eq!(&a.events.cluster, &b.events.cluster);
        for k in 0..a.events.lat.len() {
            prop_assert!((a.events.lat[k] - b.events.lat[k]).abs() < 1e-12);
            prop_assert!((a.events.lon[k] - b.events.lon[k]).abs() < 1e-12);
            prop_assert!((a.events.depth[k] - b.events.depth[k]).abs() < 1e-12);
            prop_assert!((a.events.rms[k] - b.events.rms[k]).abs() < 1e-12);
            prop_assert_eq!(a.events.n_dt_p[k], b.events.n_dt_p[k]);
        }
    }

    /// Events are only located relative to each other: shifting the
    /// event-list order does not change any event's result.
    #[test]
    fn event_order_does_not_matter(seed in 0u64..1000, rot in 1usize..6) {
        let syn = synthetic(&small(seed, 0.005));
        let d = syn.dts();
        let mut ev = syn.events.clone();
        for v in [&mut ev.time, &mut ev.lat, &mut ev.lon, &mut ev.depth, &mut ev.mag] {
            v.rotate_left(rot);
        }
        ev.id.rotate_left(rot);
        let d2 = syn.xcor.resolve(&ev, &syn.stations).unwrap();
        let cfg = Config::default();
        let a = run(&syn.events, &syn, &d, &cfg);
        let b = run(&ev, &syn, &d2, &cfg);
        let n = ev.id.len();
        for k in 0..n {
            let j = (k + n - rot) % n;
            prop_assert!((a.events.lat[k] - b.events.lat[j]).abs() < 1e-9);
            prop_assert!((a.events.depth[k] - b.events.depth[j]).abs() < 1e-9);
            prop_assert_eq!(a.events.cluster_size[k], b.events.cluster_size[j]);
        }
    }
}

/// The relocation (grid-search trials evaluated in parallel) and the
/// bootstrap give bit-identical results with one thread and with several,
/// for both resampling schemes, and different seeds give different
/// resamples.
#[test]
fn results_are_independent_of_thread_count() {
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    let specs = [
        (
            SynthSpec {
                seed: 11,
                noise: 0.01,
                ..SynthSpec::default()
            },
            9,
        ),
        (
            SynthSpec {
                seed: 12,
                n_clusters: 3,
                per_cluster: 12,
                ..SynthSpec::default()
            },
            0,
        ),
    ];
    for (spec, nboot) in specs {
        let syn = synthetic(&spec);
        let d = syn.dts();
        for samp in [SampleType::Global, SampleType::PerPair] {
            let cfg = Config {
                nboot,
                samp_type: samp,
                seed: 42,
                ..Config::default()
            };
            let one = pool(1).install(|| run(&syn.events, &syn, &d, &cfg));
            let many = pool(4).install(|| run(&syn.events, &syn, &d, &cfg));
            let default = run(&syn.events, &syn, &d, &cfg);
            assert!(same(&one, &many) && same(&one, &default), "{samp:?}");
            assert!(one.merges.len() > 20);
            let Some(b) = one.bootstrap.as_ref() else {
                assert_eq!(nboot, 0);
                continue;
            };
            assert_eq!(b.nboot, 9);
            assert!(one.events.mad_h.iter().any(|&m| m > 0.0));
            let other = run(
                &syn.events,
                &syn,
                &d,
                &Config {
                    seed: 43,
                    ..cfg.clone()
                },
            );
            assert_ne!(other.bootstrap.as_ref().unwrap().lat, b.lat, "{samp:?}");
            // the main result does not depend on the bootstrap
            assert_eq!(other.events.lat, one.events.lat);
        }
    }
}
