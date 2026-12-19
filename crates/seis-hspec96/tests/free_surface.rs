//! Static displacements near a free surface against closed forms in a
//! Poisson half-space: forces on the surface (Boussinesq and Cerruti), a
//! vertical force with a receiver level with it at 8 km, and vertical
//! forces 100 m to 1 km under a surface receiver (Mindlin, 1936). Where the
//! low-frequency wavenumber cap ends the sum too early (PORTING.md 16), the
//! bounds record today's errors as known limits, not as an accuracy, and
//! `cap_limited` says so.
//!
//! The tests take about 90 s in release on four threads and forty minutes
//! instrumented on a slow runner, so they are ignored by default: run them
//! with `cargo test --release -p seis-hspec96 --test free_surface --
//! --ignored`, as CI's greens equivalence matrix job does.

use std::f64::consts::{LN_2, PI};

use seis_hspec96::{Component, Model, Params, Request, compute};

const VP: f64 = 6000.0;
const VS: f64 = 3464.0;
const RHO: f64 = 2700.0;

fn half_space() -> Model {
    Model {
        top: vec![0.0],
        vp: vec![VP],
        vs: vec![VS],
        density: vec![RHO],
        qp: vec![f64::INFINITY],
        qs: vec![f64::INFINITY],
    }
}

/// Poisson's ratio and the shear modulus.
fn nu_mu() -> (f64, f64) {
    let mu = RHO * VS * VS;
    let lambda = RHO * VP * VP - 2.0 * mu;
    (lambda / (2.0 * (lambda + mu)), mu)
}

/// Mindlin (1936): the displacement (radial, down) at distance `r` and
/// depth `z` from a downward unit force at depth `c`.
fn mindlin(r: f64, z: f64, c: f64) -> (f64, f64) {
    let (nu, mu) = nu_mu();
    let (r1, r2) = (r.hypot(z - c), r.hypot(z + c));
    let k = 1.0 / (16.0 * PI * mu * (1.0 - nu));
    let a = 3.0 - 4.0 * nu;
    let uz = k
        * (a / r1
            + (8.0 * (1.0 - nu).powi(2) - a) / r2
            + (z - c).powi(2) / r1.powi(3)
            + (a * (z + c).powi(2) - 2.0 * c * z) / r2.powi(3)
            + 6.0 * c * z * (z + c).powi(2) / r2.powi(5));
    let ur = k
        * r
        * ((z - c) / r1.powi(3) + a * (z - c) / r2.powi(3)
            - 4.0 * (1.0 - nu) * (1.0 - 2.0 * nu) / (r2 * (r2 + z + c))
            + 6.0 * c * z * (z + c) / r2.powi(5));
    (ur, uz)
}

/// The statics of `components` for a source and a receiver at `depths`,
/// per distance and component, and whether the cap limits them.
fn statics(
    depths: (f64, f64),
    distances: &[f64],
    (dt, duration): (f64, f64),
    components: &[Component],
    params: &Params,
) -> (Vec<f64>, bool) {
    let req = Request {
        source_depths: &[depths.0],
        receiver_depths: &[depths.1],
        distances,
        dt,
        n: (duration / dt).round() as usize + 1,
        components,
    };
    let out = compute(&half_space(), &req, params).unwrap();
    (out.static_, out.cap_limited[0])
}

/// The errors of each distance and component, over `scale` of it, within
/// `bounds` (per distance, then per component); `what` names the case.
fn check(what: &str, ours: &[f64], exact: &[Vec<f64>], scale: &[Vec<f64>], bounds: &[Vec<f64>]) {
    let mut failures = vec![];
    for (j, ((row, s), b)) in exact.iter().zip(scale).zip(bounds).enumerate() {
        for (c, ((&e, &s), &b)) in row.iter().zip(s).zip(b).enumerate() {
            let err = (ours[j * row.len() + c] - e) / s.abs();
            eprintln!("{what}: distance {j}, component {c}: {err:+.4}");
            if err.is_nan() || err.abs() > b {
                failures.push(format!(
                    "distance {j}, component {c}: {err:+.4} (at most {b})"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{what}:\n{}", failures.join("\n"));
}

const SURFACE: [Component; 5] = [
    Component::Zvf,
    Component::Rvf,
    Component::Zhf,
    Component::Rhf,
    Component::Thf,
];

/// Boussinesq (an upward force: ZVF, RVF) and Cerruti (a force along R:
/// ZHF, RHF; along T: THF) at the surface, in seis's basis.
fn surface_exact(r: f64) -> Vec<f64> {
    let (nu, mu) = nu_mu();
    vec![
        (1.0 - nu) / (2.0 * PI * mu * r),
        (1.0 - 2.0 * nu) / (4.0 * PI * mu * r),
        -(1.0 - 2.0 * nu) / (4.0 * PI * mu * r),
        1.0 / (2.0 * PI * mu * r),
        (1.0 - nu) / (2.0 * PI * mu * r),
    ]
}

/// Bounds of ZVF, RHF and THF (`exact`) and of RVF and ZHF (`coupled`).
fn surface_bounds(exact: f64, coupled: &[f64]) -> Vec<Vec<f64>> {
    coupled
        .iter()
        .map(|&b| vec![exact, b, b, exact, exact])
        .collect()
}

/// Forces on the surface at 10 Hz (band 2.5 Hz), 0.5 to 10 km, each
/// basis trace over its own closed form. ZVF, RHF and THF are within
/// 0.1 %. RVF and ZHF, alike by reciprocity, are not where the cap ends the
/// sum early: today 18 % at 0.5 km with 10 s windows, 433 % with 120 s and
/// 169 % at `alp = ln 2` (known limits).
#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn surface_forces_match_boussinesq_and_cerruti() {
    let d = [500.0, 2000.0, 5000.0, 10000.0];
    let exact: Vec<Vec<f64>> = d.iter().map(|&r| surface_exact(r)).collect();
    let default = Params::default();
    let weak = Params {
        alp: LN_2,
        ..Params::default()
    };
    // (window, params, bounds of RVF and ZHF per distance; today's
    // errors are 18, 0.7, 1.3 and 0.5 %; 433, 26, 0.7 and 6.4 %; 169, 13,
    // 4.0 and 0.8 %)
    let cases = [
        ("10 s", 10.0, &default, [0.23, 0.02, 0.02, 0.02]),
        ("120 s", 120.0, &default, [5.5, 0.33, 0.02, 0.08]),
        ("10 s at ln 2", 10.0, &weak, [2.1, 0.17, 0.05, 0.02]),
    ];
    for (what, window, params, coupled) in cases {
        let (ours, limited) = statics((0.0, 0.0), &d, (0.1, window), &SURFACE, params);
        check(
            what,
            &ours,
            &exact,
            &exact,
            &surface_bounds(0.002, &coupled),
        );
        assert!(limited, "{what}: the cap limits the statics at 0.5 km");
    }
    // from 2 km at 10 s the sum reaches 5 over the nearest distance (its
    // end times the distance is 7.0), not at 5 km with 10 s at ln 2 (4.9,
    // 4.0 % off)
    let (_, limited) = statics((0.0, 0.0), &d[1..], (0.1, 10.0), &SURFACE[..1], &default);
    assert!(!limited);
    let (_, limited) = statics((0.0, 0.0), &d[2..3], (0.1, 10.0), &SURFACE[..1], &weak);
    assert!(limited);
}

/// A vertical force at 8 km and a receiver level with it, 1 to 10 km, in
/// the matrix's band (0.5 Hz at 4 samples a second): ZVF, and RVF (the
/// free surface's alone, level with the force: 0.1 % to 0.8 % of ZVF), both
/// over ZVF. Within 0.2 % where the cap reaches the free surface's
/// reflection (10 and 100 s windows, both of a 256 s period), and known
/// limits where it does not: today 14 % (ZVF) and 31 % (RVF) at 1 km with
/// 450 s windows (512 s), and 26 % and 44 % with 10 s at `alp = ln 2`.
#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn a_level_vertical_force_matches_mindlin() {
    let (c, d) = (8000.0, [1000.0, 3000.0, 10000.0]);
    // ZVF and RVF of an upward force: Mindlin's of a downward one, the
    // radial one negated
    let exact: Vec<Vec<f64>> = d
        .iter()
        .map(|&r| {
            let (ur, uz) = mindlin(r, c, c);
            vec![uz, -ur]
        })
        .collect();
    let scale: Vec<Vec<f64>> = exact.iter().map(|e| vec![e[0], e[0]]).collect();
    let comps = [Component::Zvf, Component::Rvf];
    let band = |alp: f64| Params {
        alp,
        lead: Some(4.0),
        max_frequency: Some(0.5),
        ..Params::default()
    };
    // (window, alp, bounds of ZVF and RVF per distance, flagged)
    let good = [[0.002; 2]; 3];
    let cases = [
        ("10 s", 10.0, 2.5, good, false),
        ("100 s", 100.0, 2.5, good, false),
        // (today 14.4 and 30.7 %, 0.7 and 6.0 %, 0.05 and 1.5 %)
        (
            "450 s",
            450.0,
            2.5,
            [[0.18, 0.38], [0.01, 0.075], [0.002, 0.02]],
            true,
        ),
        // (today 26.4 and 43.9 %, 9.0 and 10.4 %, 4.1 and 1.0 %)
        (
            "10 s at ln 2",
            10.0,
            LN_2,
            [[0.33, 0.55], [0.12, 0.13], [0.052, 0.013]],
            true,
        ),
    ];
    for (what, window, alp, b, limited) in cases {
        let (ours, flag) = statics((c, c), &d, (0.25, window), &comps, &band(alp));
        let bounds: Vec<Vec<f64>> = b.iter().map(|b| b.to_vec()).collect();
        check(what, &ours, &exact, &scale, &bounds);
        assert_eq!(flag, limited, "{what}");
    }
    // far from the force the 450 s store is not flagged: its sum ends
    // short of 10 over the reflection's path (5.6) but beyond 5 over the
    // distance (10.6 at 30 km)
    let (_, flag) = statics((c, c), &[30e3], (0.25, 450.0), &comps[..1], &band(2.5));
    assert!(!flag);
}

/// Vertical forces 100 m, 300 m and 1 km under a surface receiver, at
/// 10 Hz (band 2.5 Hz), 0, 0.5 and 2 km away: ZVF, and RVF over ZVF. ZVF
/// is within 0.2 % throughout, and so is RVF where the sum reaches what the
/// static needs; where it does not, RVF is off as on the surface: today by
/// 3.2 % of ZVF at 0.5 km 100 m deep in 10 s windows, 86 % in 120 s, and
/// 22 % 300 m deep in 120 s (known limits; 30 m deep, 5.3 % and 128 %, at
/// three times the cost). At 0 km RVF vanishes and ZVF is within 0.2 %.
#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn shallow_vertical_forces_match_mindlin() {
    let d = [0.0, 500.0, 2000.0];
    let comps = [Component::Zvf, Component::Rvf];
    // (depth, window, bounds of RVF at 0.5 and 2 km, flagged; today
    // 3.2 and 0.23 %; 86 and 8.6 %; 0.01 %; 22 and 5.9 %; 0.02 %)
    let cases = [
        (100.0, 10.0, [0.04, 0.003], true),
        (100.0, 120.0, [1.08, 0.11], true),
        (300.0, 10.0, [0.002, 0.002], false),
        (300.0, 120.0, [0.29, 0.075], true),
        (1000.0, 10.0, [0.002, 0.002], false),
        (1000.0, 120.0, [0.002, 0.002], false),
    ];
    for (c, window, b, limited) in cases {
        let exact: Vec<Vec<f64>> = d
            .iter()
            .map(|&r| {
                let (ur, uz) = mindlin(r, 0.0, c);
                vec![uz, -ur]
            })
            .collect();
        let scale: Vec<Vec<f64>> = exact.iter().map(|e| vec![e[0], e[0]]).collect();
        let bounds = [vec![0.003, 0.002], vec![0.002, b[0]], vec![0.002, b[1]]];
        let what = format!("{c} m, {window} s");
        let (ours, flag) = statics((c, 0.0), &d, (0.1, window), &comps, &Params::default());
        check(&what, &ours, &exact, &scale, &bounds);
        assert_eq!(flag, limited, "{what}");
    }
}
