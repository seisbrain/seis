//! Static displacements near a free surface against closed forms in a
//! Poisson half-space: forces on the surface (Boussinesq and Cerruti), a
//! vertical force with a receiver level with it at 8 km, and vertical
//! forces 100 m to 1 km under a surface receiver (Mindlin, 1936). They need
//! wavenumbers far beyond the lowest frequencies over the S velocity
//! (PORTING.md 9).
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
/// per distance and component.
fn statics(
    depths: (f64, f64),
    distances: &[f64],
    (dt, duration): (f64, f64),
    components: &[Component],
    params: &Params,
) -> Vec<f64> {
    let req = Request {
        source_depths: &[depths.0],
        receiver_depths: &[depths.1],
        distances,
        dt,
        n: (duration / dt).round() as usize + 1,
        components,
    };
    compute(&half_space(), &req, params).unwrap().static_
}

/// The errors of each distance and component, over `scale` of it, within
/// `bounds` (per component); `what` names the case.
fn check(what: &str, ours: &[f64], exact: &[Vec<f64>], scale: &[Vec<f64>], bounds: &[f64]) {
    let mut failures = vec![];
    for (j, (row, s)) in exact.iter().zip(scale).enumerate() {
        for (c, ((&e, &s), &bound)) in row.iter().zip(s).zip(bounds).enumerate() {
            let err = (ours[j * row.len() + c] - e) / s.abs();
            eprintln!("{what}: distance {j}, component {c}: {err:+.4}");
            if err.is_nan() || err.abs() > bound {
                failures.push(format!(
                    "distance {j}, component {c}: {err:+.4} (at most {bound})"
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

/// Forces on the surface at 10 Hz (band 2.5 Hz), 0.5 to 10 km, each
/// basis trace over its own closed form.
#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn surface_forces_match_boussinesq_and_cerruti() {
    let d = [500.0, 2000.0, 5000.0, 10000.0];
    let exact: Vec<Vec<f64>> = d.iter().map(|&r| surface_exact(r)).collect();
    let weak = Params {
        alp: LN_2,
        ..Params::default()
    };
    for (what, window, params) in [
        ("10 s", 10.0, &Params::default()),
        ("120 s", 120.0, &Params::default()),
        ("10 s at ln 2", 10.0, &weak),
    ] {
        let ours = statics((0.0, 0.0), &d, (0.1, window), &SURFACE, params);
        let bounds = [0.002, 0.01, 0.01, 0.002, 0.002];
        check(what, &ours, &exact, &exact, &bounds);
    }
}

/// A vertical force at 8 km and a receiver level with it, 1 to 10 km, in
/// the matrix's band (0.5 Hz at 4 samples a second): ZVF, and RVF (the
/// free surface's alone, level with the force: 0.1 % to 0.8 % of ZVF), both
/// over ZVF.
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
        frequency_max: Some(0.5),
        ..Params::default()
    };
    for (what, window, alp) in [
        ("10 s", 10.0, 2.5),
        ("100 s", 100.0, 2.5),
        ("450 s", 450.0, 2.5),
        ("10 s at ln 2", 10.0, LN_2),
    ] {
        let ours = statics((c, c), &d, (0.25, window), &comps, &band(alp));
        check(what, &ours, &exact, &scale, &[0.002; 2]);
    }
}

/// Vertical forces 100 m, 300 m and 1 km under a surface receiver, at
/// 10 Hz (band 2.5 Hz), 0, 0.5 and 2 km away: ZVF, and RVF over ZVF.
#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn shallow_vertical_forces_match_mindlin() {
    let d = [0.0, 500.0, 2000.0];
    let comps = [Component::Zvf, Component::Rvf];
    for (c, window) in [
        (100.0, 10.0),
        (100.0, 120.0),
        (300.0, 10.0),
        (300.0, 120.0),
        (1000.0, 10.0),
        (1000.0, 120.0),
    ] {
        let exact: Vec<Vec<f64>> = d
            .iter()
            .map(|&r| {
                let (ur, uz) = mindlin(r, 0.0, c);
                vec![uz, -ur]
            })
            .collect();
        let scale: Vec<Vec<f64>> = exact.iter().map(|e| vec![e[0], e[0]]).collect();
        let what = format!("{c} m, {window} s");
        let ours = statics((c, 0.0), &d, (0.1, window), &comps, &Params::default());
        // (the first distance is 0)
        check(&what, &ours[..2], &exact[..1], &scale[..1], &[0.003, 0.002]);
        check(&what, &ours[2..], &exact[1..], &scale[1..], &[0.002; 2]);
    }
}
