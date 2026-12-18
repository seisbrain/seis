//! Travel times through the public API: golden values of ObsPy's TauP,
//! sweeps over models, depths, distances and phase names, errors, and
//! properties (monotonic first arrivals, reciprocity, thread-count
//! independence).

use std::sync::Arc;

use proptest::prelude::*;
use seis_taup::{
    Model, Profile, Sampling, TaupError, builtin, first_arrivals, parse_nd, parse_tvel,
    phase_names, travel_times,
};

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

fn one(model: &Model, s: f64, r: f64, d: f64, phase: &str) -> Vec<seis_taup::Row> {
    travel_times(model, &[s], &[r], &[d], &names(&[phase]))
        .unwrap()
        .rows
}

/// ObsPy 1.5.2's values (time s, ray parameter s/rad, takeoff and incidence
/// degrees) for a model, source and receiver depth (km), distance
/// (degrees) and phase.
/// (model, source depth, receiver depth, distance, phase, time, ray
/// parameter, takeoff angle, incidence angle)
type Golden = (
    &'static str,
    f64,
    f64,
    f64,
    &'static str,
    f64,
    f64,
    f64,
    f64,
);

const GOLDEN: &[Golden] = &[
    (
        "iasp91",
        10.0,
        0.0,
        30.0,
        "P",
        368.7345094089297,
        506.7486218286084,
        27.5198957018053,
        27.47305025627594,
    ),
    (
        "ak135",
        100.0,
        0.0,
        60.0,
        "S",
        1080.7434188312125,
        733.9328626197646,
        31.743086856981723,
        23.489972048552044,
    ),
    (
        "prem",
        33.0,
        0.0,
        140.0,
        "PKIKP",
        1163.116162151549,
        104.61958497883907,
        7.688879260106374,
        5.465310079318749,
    ),
    (
        "iasp91",
        0.0,
        0.0,
        120.0,
        "Pdiff",
        915.5248033661223,
        254.33137581441554,
        13.387575974993192,
        13.387575974993192,
    ),
    (
        "ak135",
        10.0,
        50.0,
        90.0,
        "P",
        772.3938097725584,
        265.9628680144822,
        14.03453069088588,
        19.777346634330787,
    ),
    (
        "iasp91",
        300.0,
        0.0,
        50.0,
        "sP",
        600.9446671927743,
        439.34432987194384,
        160.2096444712847,
        23.57618768677759,
    ),
];

#[test]
fn golden_values_of_obspy() {
    for &(model, s, r, d, phase, t, p, to, inc) in GOLDEN {
        let m = builtin(model).unwrap();
        let rows = one(&m, s, r, d, phase);
        let a = &rows[0];
        assert!(
            (a.time - t).abs() < 1e-9,
            "{model} {phase}: {} vs {t}",
            a.time
        );
        assert!((a.ray_param - p).abs() < 1e-7 * p, "{model} {phase}");
        assert!((a.takeoff_angle - to).abs() < 1e-8, "{model} {phase}");
        assert!((a.incident_angle - inc).abs() < 1e-8, "{model} {phase}");
    }
}

const SPECIAL: &[&str] = &[
    "ttall", "Pdiff", "Sdiff", "pPdiff", "sSdiff", "PKiKP", "PKIKP", "PKJKP", "SKJKS", "SKiKS",
    "2kmps", "5.5kmps", "20kmps", "P410s", "S660p", "Pv410P", "Sv660S", "PvmP", "SvmS", "p^410P",
    "s^660S", "P^410P", "P^mP", "S^cS", "Pg", "Sg", "Pn", "Sn", "Pb", "Sb", "PmP", "SmS", "PcP",
    "ScS", "PcS", "ScP", "PKKP", "SKKS", "PKKKP", "PKIKKIKP", "Ped", "Sed", "pPed", "PKPPKP",
    "P'P'", "S'S'", "PP", "SS", "PPP", "SSS", "PS", "SP", "pP", "sP", "sS", "pS", "PvcP",
    "PKiKKiKP", "PIP", "PKIIKP", "PKJJKP", "SKJKP", "PKJKS", "Pcp", "Pcs", "PK^cKP", "PKI^iIKP",
    "P300s", "P1000P", "PKP200P",
];

#[test]
fn sweep_of_models_depths_distances_and_phases() {
    let distances = [
        0.0, 0.3, 10.0, 45.0, 90.0, 135.0, 179.9, 180.0, 200.0, 370.0, -20.0,
    ];
    let mut seen_skipped = false;
    for model in ["iasp91", "ak135", "prem"] {
        let m = builtin(model).unwrap();
        for (s, r) in [
            (0.0, 0.0),
            (10.0, 0.0),
            (35.0, 10.0),
            (120.0, 0.0),
            (410.0, 35.0),
            (660.0, 200.0),
            (2000.0, 0.0),
            (2950.0, 0.0),
            (4000.0, 0.0),
            (5200.0, 3000.0),
            (6000.0, 0.0),
            (0.0, 2950.0),
            (20.0, 5500.0),
        ] {
            let n = distances.len();
            let tt = travel_times(&m, &vec![s; n], &vec![r; n], &distances, &names(SPECIAL));
            let tt = match tt {
                Ok(tt) => tt,
                Err(e) => panic!("{model} {s} {r}: {e}"),
            };
            seen_skipped |= !tt.skipped.is_empty();
            for row in &tt.rows {
                assert!(
                    row.time.is_finite() && row.time >= 0.0,
                    "{model} {s} {r} {row:?}"
                );
                assert!(row.ray_param >= 0.0);
                assert!((0.0..=180.0).contains(&row.takeoff_angle), "{row:?}");
                assert!((0.0..=180.0).contains(&row.incident_angle), "{row:?}");
                assert!(row.purist_dist >= 0.0);
                assert!(row.index < n && row.phase < tt.names.len());
                assert!(row.purist_name < tt.purist_names.len());
            }
            // arrivals by query, then by time
            for w in tt.rows.windows(2) {
                assert!(
                    w[0].index < w[1].index || (w[0].index == w[1].index && w[0].time <= w[1].time)
                );
            }
        }
    }
    assert!(seen_skipped);
}

#[test]
fn invalid_phase_names_are_errors() {
    let m = builtin("iasp91").unwrap();
    for bad in [
        "", "Xx", "Ps", "PKPab", "P^", "Pv", "kmps", "P'X", "P^xP", "PKIKPx", "Pé",
    ] {
        let r = travel_times(&m, &[0.0], &[0.0], &[10.0], &names(&[bad]));
        let skipped = r.as_ref().map(|t| !t.skipped.is_empty()).unwrap_or(false);
        assert!(
            matches!(r, Err(TaupError::Phase(_))) || skipped,
            "{bad:?}: {r:?}"
        );
    }
}

#[test]
fn bad_inputs_are_errors() {
    let m = builtin("iasp91").unwrap();
    let p = names(&["P"]);
    assert!(matches!(
        travel_times(&m, &[0.0], &[0.0], &[1.0, 2.0], &p),
        Err(TaupError::Input(_))
    ));
    assert!(matches!(
        travel_times(&m, &[0.0], &[0.0], &[f64::NAN], &p),
        Err(TaupError::Input(_))
    ));
    assert!(travel_times(&m, &[-1.0], &[0.0], &[1.0], &p).is_err());
    assert!(travel_times(&m, &[0.0], &[6371.0], &[1.0], &p).is_err());
    assert!(travel_times(&m, &[f64::NAN], &[0.0], &[1.0], &p).is_err());
    assert!(first_arrivals(&m, &[f64::INFINITY], &[0.0], 0.0, &p).is_err());
    assert!(first_arrivals(&m, &[1.0], &[0.0], 0.0, &names(&["Xx"])).is_err());
    assert!(first_arrivals(&m, &[1.0], &[-5.0], 0.0, &p).is_err());
    assert!(builtin("nope").is_err());
    assert!(builtin("IASP91").is_ok());
}

#[test]
fn first_arrivals_are_the_earliest_arrival() {
    let m = builtin("ak135").unwrap();
    let d = [0.0, 1.0, 25.0, 100.0, 150.0];
    let z = [0.0, 15.0, 300.0];
    let group = names(&["ttp"]);
    let first = first_arrivals(&m, &d, &z, 0.0, &group).unwrap();
    for (i, &di) in d.iter().enumerate() {
        for (j, &zj) in z.iter().enumerate() {
            let tt = travel_times(&m, &[zj], &[0.0], &[di], &group).unwrap();
            let best = &tt.rows[0];
            let k = i * z.len() + j;
            assert_eq!(first.time[k], best.time);
            assert_eq!(first.ray_param[k], best.ray_param);
            assert_eq!(first.takeoff_angle[k], best.takeoff_angle);
            assert_eq!(first.incident_angle[k], best.incident_angle);
        }
    }
    // no arrival: NaN
    let none = first_arrivals(&m, &[30.0], &[10.0], 0.0, &names(&["Pg"])).unwrap();
    assert!(none.time[0].is_nan() && none.ray_param[0].is_nan());
}

#[test]
fn phase_groups_expand() {
    let p = phase_names(&["ttp", "P", "ttp+"]);
    assert!(p.contains(&"PKIKP".to_string()) && p.contains(&"pP".to_string()));
    assert!(p.windows(2).all(|w| w[0] < w[1]));
    let all = phase_names(&["ttall"]);
    assert!(all.len() > 50 && all.contains(&"SKIKSSKIKS".to_string()));
    for g in ["tts", "tts+", "ttbasic", "TTP"] {
        assert!(!phase_names(&[g]).is_empty());
    }
}

#[test]
fn p_prime_p_prime_is_pkppkp() {
    let m = builtin("iasp91").unwrap();
    let a = one(&m, 0.0, 0.0, 60.0, "P'P'");
    let b = one(&m, 0.0, 0.0, 60.0, "PKPPKP");
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.time, y.time);
    }
}

#[test]
fn reciprocity() {
    // the ray from a source at z1 to a receiver at z2 is the reverse of the
    // one from z2 to z1
    let m = builtin("iasp91").unwrap();
    for (z1, z2, d, phase) in [
        (10.0, 100.0, 30.0, "P"),
        (0.0, 600.0, 80.0, "S"),
        (50.0, 300.0, 60.0, "PcP"),
    ] {
        let a = one(&m, z1, z2, d, phase);
        let b = one(&m, z2, z1, d, phase);
        assert_eq!(a.len(), b.len(), "{phase}");
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x.time - y.time).abs() < 1e-6,
                "{phase}: {} {}",
                x.time,
                y.time
            );
            assert!((x.ray_param - y.ray_param).abs() < 1e-6 * x.ray_param);
            assert!((x.takeoff_angle - y.incident_angle).abs() < 1e-6);
        }
    }
}

fn crust_profile() -> Profile {
    Profile {
        depth: vec![0.0, 20.0, 20.0, 35.0, 35.0, 6371.0],
        vp: vec![5.8, 5.8, 6.5, 6.5, 8.04, 8.04],
        vs: vec![3.36, 3.36, 3.75, 3.75, 4.47, 4.47],
        ..Profile::default()
    }
}

#[test]
fn user_models() {
    let m = Model::from_profile("crust", &crust_profile()).unwrap();
    assert_eq!(m.radius(), 6371.0);
    let tt = travel_times(
        &m,
        &[10.0],
        &[0.0],
        &[1.5],
        &names(&["Pg", "Pn", "PmP", "p", "P", "Sg"]),
    )
    .unwrap();
    assert!(tt.rows.len() >= 4);
    // a low-velocity zone in the mantle: high-slowness layers
    let lvz = Profile {
        depth: vec![0.0, 35.0, 35.0, 100.0, 100.0, 200.0, 6371.0],
        vp: vec![6.0, 6.5, 8.0, 8.2, 7.6, 8.4, 10.0],
        vs: vec![3.5, 3.7, 4.5, 4.6, 4.2, 4.7, 5.5],
        ..Profile::default()
    };
    let m = Model::from_profile("lvz", &lvz).unwrap();
    for s in [0.0, 50.0, 120.0, 150.0] {
        let tt = travel_times(
            &m,
            &[s, s],
            &[0.0, 110.0],
            &[5.0, 25.0],
            &names(&["ttbasic", "Pn", "Sn"]),
        )
        .unwrap();
        assert!(!tt.rows.is_empty());
    }
    // a coarser sampling
    let coarse = Sampling {
        max_delta_p: 20.0,
        max_depth_interval: 200.0,
        ..Sampling::default()
    };
    let m = Model::with_sampling("coarse", &crust_profile(), coarse).unwrap();
    assert!(!one(&m, 10.0, 0.0, 10.0, "P").is_empty());
}

#[test]
fn invalid_models_are_errors() {
    let mut p = crust_profile();
    p.vp[1] = -1.0;
    assert!(Model::from_profile("x", &p).is_err());
    let mut p = crust_profile();
    p.vs[0] = 9.0;
    assert!(Model::from_profile("x", &p).is_err());
    let mut p = crust_profile();
    p.depth[0] = 1.0;
    assert!(Model::from_profile("x", &p).is_err());
    let mut p = crust_profile();
    p.depth.swap(2, 4);
    assert!(Model::from_profile("x", &p).is_err());
    let mut p = crust_profile();
    p.moho = Some(-1.0);
    assert!(Model::from_profile("x", &p).is_err());
    let mut p = crust_profile();
    p.vp[2] = f64::NAN;
    assert!(Model::from_profile("x", &p).is_err());
    let p = Profile {
        depth: vec![0.0],
        vp: vec![5.0],
        vs: vec![3.0],
        ..Profile::default()
    };
    assert!(Model::from_profile("x", &p).is_err());
    let p = Profile {
        depth: vec![0.0, 0.0],
        vp: vec![5.0, 5.0],
        vs: vec![3.0, 3.0],
        ..Profile::default()
    };
    assert!(Model::from_profile("x", &p).is_err());
}

#[test]
fn model_files() {
    let nd = "0 5.8 3.2 2.6\n15 5.8 3.2 2.6\nmantle\n15 8.1 4.5 3.4\n2891 13.7 7.3 5.5\nouter-core\n2891 8.0 0 9.9\n5150 10.3 0 12.1\ninner-core\n5150 11.0 3.5 12.7\n6371 11.3 3.7 13.1\n";
    let p = parse_nd(nd).unwrap();
    assert_eq!(
        (p.moho, p.cmb, p.iocb),
        (Some(15.0), Some(2891.0), Some(5150.0))
    );
    let m = Model::from_profile("nd", &p).unwrap();
    assert!(!one(&m, 10.0, 0.0, 150.0, "PKIKP").is_empty());
    let tvel = "a\nb\n0 5 3 2.7\n6371 6 3.5 3\n";
    assert_eq!(parse_tvel(tvel).unwrap().depth, vec![0.0, 6371.0]);
    for bad in ["", "x\ny\n", "x\ny\n0 a 3\n", "x\ny\n0 5\n"] {
        assert!(parse_tvel(bad).is_err(), "{bad:?}");
    }
    for bad in ["0 5 3\nmantle\n", "foo\n", "0 5 3 1 1 1 1\n10 5 3\n"] {
        assert!(parse_nd(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn corrected_models_are_cached() {
    // (a model of its own: other tests use the bundled ones' caches)
    let m = Model::from_profile("crust", &crust_profile()).unwrap();
    let a = m.corrected(10.0, 0.0).unwrap();
    let b = m.corrected(10.0, 0.0).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    for k in 0..140 {
        m.corrected(k as f64, 1.0).unwrap();
    }
    let c = m.corrected(10.0, 0.0).unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    assert!(Arc::ptr_eq(
        &m.corrected(0.0, 0.0).unwrap(),
        &m.corrected(-0.0, 0.0).unwrap()
    ));
}

#[test]
fn results_do_not_depend_on_the_thread_count() {
    let m = builtin("ak135").unwrap();
    let s: Vec<f64> = (0..60).map(|k| (k % 6) as f64 * 100.0).collect();
    let d: Vec<f64> = (0..60).map(|k| k as f64 * 3.0).collect();
    let r = vec![0.0; 60];
    let p = names(&["ttall"]);
    let run = |n: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        pool.install(|| travel_times(&m, &s, &r, &d, &p).unwrap())
    };
    assert_eq!(run(1), run(4));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// The first P arrival is later at a greater distance (its derivative,
    /// the ray parameter, is not negative).
    #[test]
    fn first_arrivals_increase_with_distance(
        z in 0.0f64..700.0,
        d1 in 0.0f64..179.0,
        step in 0.01f64..20.0,
    ) {
        let m = builtin("iasp91").unwrap();
        let d2 = (d1 + step).min(180.0);
        let f = first_arrivals(&m, &[d1, d2], &[z], 0.0, &names(&["ttp"])).unwrap();
        prop_assert!(f.time[1] >= f.time[0] - 1e-6, "{} {} at {z}", f.time[0], f.time[1]);
    }

    /// Distances wrap: d, -d, 360 - d and 360 + d give the same arrivals.
    #[test]
    fn distances_wrap(d in 0.0f64..180.0) {
        let m = builtin("iasp91").unwrap();
        let p = names(&["P", "PKIKP", "S"]);
        let base = travel_times(&m, &[10.0], &[0.0], &[d], &p).unwrap();
        for other in [-d, 360.0 - d, 360.0 + d] {
            let t = travel_times(&m, &[10.0], &[0.0], &[other], &p).unwrap();
            prop_assert_eq!(base.rows.len(), t.rows.len());
            for (a, b) in base.rows.iter().zip(&t.rows) {
                prop_assert!((a.time - b.time).abs() < 1e-9);
            }
        }
    }
}

/// Every name of one to three legs over TauP's tokens, in a model with
/// all three discontinuities and one with an inner core equal to the
/// outer core's top, at sources and receivers above and below them: a
/// name is read or refused, its arrivals are finite, nothing panics.
#[test]
fn every_short_phase_name() {
    const LEGS: &[&str] = &[
        "P", "S", "p", "s", "K", "k", "I", "y", "J", "j", "Ped", "Sed", "Pdiff", "Sdiff", "Kdiff",
        "Pn", "Sg", "c", "i", "m", "^410", "v410", "410", "^m", "vm", "^c", "vc", "^i", "vi",
        "3kmps",
    ];
    let mut all = vec![];
    for a in LEGS {
        all.push(a.to_string());
        for b in LEGS {
            all.push(format!("{a}{b}"));
            for c in [
                "P", "S", "K", "I", "p", "s", "c", "m", "Pdiff", "Kdiff", "^410", "v410",
            ] {
                all.push(format!("{a}{b}{c}"));
            }
        }
    }
    let readable: Vec<String> = all
        .into_iter()
        .filter(|n| seis_taup::phase::tokenize(n).is_ok())
        .collect();
    assert!(readable.len() > 1000);
    // a name must end in a leg that reaches the receiver: one that ends
    // in a reflection, at an interface or in the core is refused
    let (accepted, refused): (Vec<String>, Vec<String>) = readable
        .into_iter()
        .partition(|n| seis_taup::phase::phase_legs(n).is_ok());
    assert!(refused.len() > 1000, "{}", refused.len());
    for name in [
        "Pv410",
        "Sv410",
        "Pvi",
        "PKi",
        "PKKdiff",
        "PP^410",
        "P410",
        "PK",
        "Pm",
        "PKPbc",
        "Pv410v660P",
        "Pv410cP",
        "PcmP",
        "PvicP",
        "PKvicKP",
    ] {
        let got = seis_taup::phase::phase_legs(name);
        assert!(matches!(got, Err(TaupError::Phase(_))), "{name}");
    }
    let no_core = Model::from_profile("crust", &crust_profile()).unwrap();
    let models = [
        builtin("iasp91").unwrap(),
        builtin("prem").unwrap(),
        Arc::new(no_core),
    ];
    for name in &refused {
        let tt = travel_times(
            &models[0],
            &[0.0],
            &[0.0],
            &[10.0],
            std::slice::from_ref(name),
        );
        assert!(matches!(tt, Err(TaupError::Phase(_))), "{name}: {tt:?}");
    }
    let distances = [10.0, 30.0, 150.0];
    for m in &models {
        for (s, r) in [
            (0.0, 0.0),
            (10.0, 0.0),
            (100.0, 40.0),
            (3500.0, 0.0),
            (5500.0, 200.0),
        ] {
            let tt = travel_times(m, &[s; 3], &[r; 3], &distances, &accepted).unwrap();
            assert!(!tt.rows.is_empty());
            for row in &tt.rows {
                let finite = row.time.is_finite()
                    && row.takeoff_angle.is_finite()
                    && row.incident_angle.is_finite();
                assert!(finite, "{} {s} {r}: {row:?}", tt.names[row.phase]);
            }
            // no phase's arrivals fail to compute (travel_times would skip
            // them; PORTING.md deviation 8)
            let (phases, _) = m.phases(&accepted, s, r).unwrap();
            for ph in phases.iter().filter(|p| p.exists()) {
                for d in distances {
                    let got = ph.calc_time(d, seis_taup::RAY_PARAM_TOL);
                    assert!(got.is_ok(), "{} {s} {r} {d}: {got:?}", ph.name);
                }
            }
        }
    }
}

/// A name ending at a reflector is refused, not taken for a ray that stops
/// there: `Pv410` (a slip for `Pv410p`) would arrive 6.9 s before P at
/// 10 degrees and win the first arrival.
#[test]
fn names_that_end_at_a_reflector_are_refused() {
    let m = builtin("iasp91").unwrap();
    let both = names(&["P", "Pv410"]);
    let got = first_arrivals(&m, &[10.0], &[0.0], 0.0, &both);
    assert!(matches!(&got, Err(TaupError::Phase(e)) if e.contains("Pv410 ends in v410")));
    let got = travel_times(&m, &[0.0], &[0.0], &[10.0], &both);
    assert!(matches!(got, Err(TaupError::Phase(_))));
    let got = travel_times(&m, &[0.0], &[0.0], &[10.0], &names(&[""]));
    assert!(matches!(got, Err(TaupError::Phase(e)) if e.contains("empty")));
    let p = first_arrivals(&m, &[10.0], &[0.0], 0.0, &names(&["P", "Pv410p"])).unwrap();
    assert!((p.time[0] - 144.896).abs() < 1e-3, "{}", p.time[0]);
}

/// Cases where ObsPy 1.5.2 raises (PORTING.md, deviations): a receiver or a
/// source a nanometre below the surface (`SlownessModelError`: the moved
/// sample of `split_layer` at layer 0), a receiver a metre above the
/// centre (`UnboundLocalError` in `evaluate_at_bullen`), and a speed of
/// 0 km/s (`ZeroDivisionError`).
#[test]
fn obspy_failures_are_handled() {
    let m = builtin("iasp91").unwrap();
    let near = one(&m, 10.0, 1e-9, 40.0, "P");
    let at_1e6 = one(&m, 10.0, 1e-6, 40.0, "P");
    assert!((near[0].time - at_1e6[0].time).abs() < 1e-6);
    assert!(!one(&m, 1e-9, 0.0, 40.0, "P").is_empty());
    assert!(travel_times(&m, &[10.0], &[6370.999], &[40.0], &names(&["PKIKP"])).is_ok());
    for zero in ["0kmps", "0.0kmps"] {
        let tt = travel_times(&m, &[10.0], &[0.0], &[40.0], &names(&[zero])).unwrap();
        assert!(tt.rows.is_empty() && tt.skipped[0].1.contains("positive"));
    }
}

/// `find_branch` at the centre gives the last branch (ObsPy's gives 1).
#[test]
fn the_branch_at_the_centre_is_the_last() {
    let m = builtin("iasp91").unwrap();
    let n = m.tau.n_branches();
    assert_eq!(m.tau.find_branch(m.radius()).unwrap(), n - 1);
    assert_eq!(m.tau.find_branch(0.0).unwrap(), 0);
}

/// More than the 100 arrivals of one phase that ObsPy's `calc_time`
/// buffers hold (PORTING.md).
#[test]
fn a_phase_has_any_number_of_arrivals() {
    let m = builtin("iasp91").unwrap();
    let rows = one(&m, 0.0, 0.0, 30.0, &"P".repeat(120));
    assert!(rows.len() > 100, "{}", rows.len());
    assert!(rows.iter().all(|r| r.time.is_finite()));
}

/// A model that would need more than `MAX_LAYERS` slowness layers (depths
/// in m read as km, a planet of 1e99 km:
/// found by fuzzing, it filled memory) is an error, quickly; the bundled
/// ones need about 600.
#[test]
fn huge_models_are_refused() {
    // (in m and m/s; a planet of 1e99 km)
    for (radius, v) in [(6.371e6, 5800.0), (2.2e99, 4.0)] {
        let p = Profile {
            depth: vec![0.0, radius],
            vp: vec![v, v],
            vs: vec![v / 1.7, v / 1.7],
            ..Profile::default()
        };
        let start = std::time::Instant::now();
        let err = Model::from_profile("huge", &p).unwrap_err();
        assert!(err.to_string().contains("slowness layers"), "{err}");
        assert!(
            start.elapsed().as_secs_f64() < 5.0,
            "{radius}: {:?}",
            start.elapsed()
        );
    }
    for name in ["iasp91", "ak135", "prem"] {
        let m = builtin(name).unwrap();
        let n = m.tau.s_mod.layers(seis_taup::Wave::P).len();
        assert!(n < seis_taup::slowness::MAX_LAYERS / 10, "{name}: {n}");
    }
}

/// A huge finite distance is the same as its remainder of 360 degrees
/// (ObsPy subtracts 360 until below it, which never ends for 1e30: found
/// by review).
#[test]
fn huge_distances_wrap() {
    let m = builtin("iasp91").unwrap();
    for d in [1e30, -1e300, f64::MAX] {
        let wrapped = d.abs() % 360.0;
        let a = one(&m, 10.0, 0.0, d, "P");
        let b = one(&m, 10.0, 0.0, wrapped, "P");
        assert_eq!(a, b, "{d}");
    }
    // the remainder is exact where ObsPy's subtraction ends
    assert_eq!(
        one(&m, 10.0, 0.0, 30.0 + 7200.0, "P"),
        one(&m, 10.0, 0.0, 30.0, "P")
    );
}

/// A surface wave so slow its time overflows is left out, like 0 kmps,
/// instead of arriving at infinity.
#[test]
fn too_slow_surface_waves_are_skipped() {
    let m = builtin("iasp91").unwrap();
    let slow = format!("0.{}1kmps", "0".repeat(305));
    let tt = travel_times(&m, &[0.0], &[0.0], &[10.0], &names(&[&slow, "4kmps"])).unwrap();
    assert!(!tt.rows.is_empty());
    assert!(
        tt.rows
            .iter()
            .all(|r| r.time.is_finite() && tt.names[r.phase] == "4kmps")
    );
    assert!(
        tt.skipped
            .iter()
            .any(|(n, why)| *n == slow && why.contains("too small"))
    );
}

/// The arrival's ray interval (ObsPy's `ray_param_index`): 175 for P at
/// 30 degrees from 10 km in iasp91, as ObsPy 1.5.2.
#[test]
fn arrivals_carry_their_ray_interval() {
    let m = builtin("iasp91").unwrap();
    assert_eq!(one(&m, 10.0, 0.0, 30.0, "P")[0].ray_param_index, 175);
}

/// The first bad query is the error, whatever the threads.
#[test]
fn the_first_bad_query_is_the_error() {
    let m = builtin("iasp91").unwrap();
    let mut z = vec![10.0; 64];
    z[3] = -1.0;
    z[40] = 7000.0;
    let r = vec![0.0; 64];
    let d = vec![30.0; 64];
    for _ in 0..20 {
        let e = travel_times(&m, &z, &r, &d, &names(&["P"])).unwrap_err();
        assert!(e.to_string().starts_with("query 3: source depth"), "{e}");
    }
}

/// Queries of more depth pairs than are built at once give the arrivals
/// of each query alone.
#[test]
fn many_depth_pairs_are_done_in_batches() {
    let m = builtin("ak135").unwrap();
    let n = 150;
    let z: Vec<f64> = (0..n).map(|k| k as f64 * 2.5).collect();
    let r: Vec<f64> = (0..n).map(|k| (k % 3) as f64).collect();
    let d: Vec<f64> = (0..n).map(|k| 5.0 + k as f64).collect();
    let p = names(&["ttp"]);
    let all = travel_times(&m, &z, &r, &d, &p).unwrap();
    for k in (0..n).step_by(7) {
        let alone = travel_times(&m, &[z[k]], &[r[k]], &[d[k]], &p).unwrap();
        let rows: Vec<_> = all.rows.iter().filter(|x| x.index == k).collect();
        assert_eq!(rows.len(), alone.rows.len(), "{k}");
        for (a, b) in rows.iter().zip(&alone.rows) {
            assert_eq!(a.time, b.time);
            assert_eq!(all.names[a.phase], alone.names[b.phase]);
            assert_eq!(
                all.purist_names[a.purist_name],
                alone.purist_names[b.purist_name]
            );
        }
    }
}

/// A receiver below the source: TauP's phases have no ray straight down
/// to it, so the first arrival comes from the reversed path (found by
/// review: 994 s, PKiKP, for P from the surface to 1 km below it).
#[test]
fn first_arrivals_at_a_deeper_receiver_use_reciprocity() {
    let m = builtin("iasp91").unwrap();
    let d = [0.0, 0.05, 2.0, 30.0];
    for group in [
        names(&["ttp"]),
        names(&["tts"]),
        names(&["p", "P", "Pn", "Pg"]),
    ] {
        let down = first_arrivals(&m, &d, &[0.0, 0.5], 1.0, &group).unwrap();
        for (i, &di) in d.iter().enumerate() {
            let up = first_arrivals(&m, &[di], &[1.0], 0.0, &group).unwrap();
            let up_half = first_arrivals(&m, &[di], &[1.0], 0.5, &group).unwrap();
            for (j, rev) in [(0, &up), (1, &up_half)] {
                let k = i * 2 + j;
                assert!((down.time[k] - rev.time[0]).abs() < 1e-9, "{di} {j}");
                assert!((down.ray_param[k] - rev.ray_param[0]).abs() < 1e-9);
                assert!((down.takeoff_angle[k] - rev.incident_angle[0]).abs() < 1e-9);
                assert!((down.incident_angle[k] - rev.takeoff_angle[0]).abs() < 1e-9);
            }
        }
        // straight down 1 km at 5.8 km/s
        if group[0] != "tts" {
            assert!((down.time[0] - 1.0 / 5.8).abs() < 1e-6, "{}", down.time[0]);
            assert!(down.takeoff_angle[0].abs() < 1e-6);
        }
    }
}

/// Phases the model cannot have are reported by tables too.
#[test]
fn first_arrivals_report_skipped_phases() {
    let m = builtin("iasp91").unwrap();
    let f = first_arrivals(&m, &[10.0], &[0.0, 10.0], 0.0, &names(&["0kmps", "P"])).unwrap();
    assert_eq!(f.skipped.len(), 1);
    assert_eq!(f.skipped[0].0, "0kmps");
}
