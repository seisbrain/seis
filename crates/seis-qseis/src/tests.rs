//! Tests of the crate: the whole-space solution (the sign and amplitude
//! check of the basis convention), parameter and input validation, and
//! thread-count determinism.

use super::*;

/// The whole space of the tests: vp, vs (m/s), density (kg/m³).
const VP: f64 = 6000.0;
const VS: f64 = 3464.0;
const RHO: f64 = 2700.0;

fn homogeneous() -> Model {
    let inf = f64::INFINITY;
    Model::from_layers(&[0.0], &[VP], &[VS], &[RHO], &[inf], &[inf]).unwrap()
}

/// QSEIS's wavelet centred on zero, (2/tau) sin²(pi (t + tau/2) / tau).
fn wavelet(t: f64, tau: f64) -> f64 {
    if t.abs() >= 0.5 * tau {
        0.0
    } else {
        2.0 / tau * (std::f64::consts::PI * (t + 0.5 * tau) / tau).sin().powi(2)
    }
}

/// The integral of [`wavelet`] up to `t`.
fn wavelet_step(t: f64, tau: f64) -> f64 {
    let x = (t + 0.5 * tau).clamp(0.0, tau);
    let tau2 = std::f64::consts::TAU;
    x / tau - (tau2 * x / tau).sin() / tau2
}

/// `∫ tau' H(t - tau') dtau'` over `[a, b]` (the near-field term).
fn near(t: f64, a: f64, b: f64) -> f64 {
    let t = t.clamp(a, b);
    0.5 * (t * t - a * a)
}

/// The near-field term convolved with the wavelet.
fn near_smooth(t: f64, a: f64, b: f64, tau: f64) -> f64 {
    let m = 400;
    let ds = tau / m as f64;
    (0..m)
        .map(|i| {
            let s = -0.5 * tau + (i as f64 + 0.5) * ds;
            near(t - s, a, b) * wavelet(s, tau) * ds
        })
        .sum()
}

/// Aki & Richards (2002) eqs. 4.23 and 4.29: the step-response
/// displacement (x north, y east, z down) at `x` (m from the source) of
/// the moment tensor `m` and the force `f`, smoothed by the wavelet.
fn whole_space(x: [f64; 3], m: [[f64; 3]; 3], f: [f64; 3], t: f64, tau: f64) -> [f64; 3] {
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let g = [x[0] / r, x[1] / r, x[2] / r];
    let d = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    let (ta, tb) = (r / VP, r / VS);
    let nf = near_smooth(t, ta, tb, tau);
    let (hp, hs) = (wavelet_step(t - ta, tau), wavelet_step(t - tb, tau));
    let (dp, ds) = (wavelet(t - ta, tau), wavelet(t - tb, tau));
    let c = 1.0 / (4.0 * std::f64::consts::PI * RHO);
    let mut u = [0.0; 3];
    for (n, un) in u.iter_mut().enumerate() {
        let mut v = 0.0;
        for p in 0..3 {
            for q in 0..3 {
                let mpq = m[p][q];
                if mpq == 0.0 {
                    continue;
                }
                let (gn, gp, gq) = (g[n], g[p], g[q]);
                let an = 15.0 * gn * gp * gq
                    - 3.0 * gn * d(p, q)
                    - 3.0 * gp * d(n, q)
                    - 3.0 * gq * d(n, p);
                let aip = 6.0 * gn * gp * gq - gn * d(p, q) - gp * d(n, q) - gq * d(n, p);
                let ais = 6.0 * gn * gp * gq - gn * d(p, q) - gp * d(n, q) - 2.0 * gq * d(n, p);
                let afp = gn * gp * gq;
                let afs = (gn * gp - d(n, p)) * gq;
                v += mpq
                    * (an / r.powi(4) * nf + aip / (VP * VP * r * r) * hp
                        - ais / (VS * VS * r * r) * hs
                        + afp / (VP.powi(3) * r) * dp
                        - afs / (VS.powi(3) * r) * ds);
            }
        }
        for (j, &fj) in f.iter().enumerate() {
            if fj == 0.0 {
                continue;
            }
            let (gn, gj) = (g[n], g[j]);
            v += fj
                * ((3.0 * gn * gj - d(n, j)) / r.powi(3) * nf + gn * gj / (VP * VP * r) * hp
                    - (gn * gj - d(n, j)) / (VS * VS * r) * hs);
        }
        *un = c * v;
    }
    u
}

/// The expected basis trace `name` at distance `r` (north of the source)
/// and `dz` (receiver below source, m), Z up.
fn expected(name: &str, r: f64, dz: f64, t: f64, tau: f64) -> f64 {
    let z = [[0.0; 3]; 3];
    let mut m = z;
    let mut f = [0.0; 3];
    match &name[1..] {
        "SS" if name.starts_with('T') => {
            m[0][1] = -1.0;
            m[1][0] = -1.0;
        }
        "SS" => {
            m[0][0] = 1.0;
            m[1][1] = -1.0;
        }
        "DS" if name.starts_with('T') => {
            m[1][2] = -1.0;
            m[2][1] = -1.0;
        }
        "DS" => {
            m[0][2] = 1.0;
            m[2][0] = 1.0;
        }
        "DD" => {
            m[0][0] = -1.0;
            m[1][1] = -1.0;
            m[2][2] = 2.0;
        }
        "EX" => {
            m[0][0] = 1.0;
            m[1][1] = 1.0;
            m[2][2] = 1.0;
        }
        "VF" => f[2] = -1.0,
        "HF" if name.starts_with('T') => f[1] = 1.0,
        "HF" => f[0] = 1.0,
        _ => unreachable!(),
    }
    let u = whole_space([r, 0.0, dz], m, f, t, tau);
    match name.as_bytes()[0] {
        b'Z' => -u[2],
        b'R' => u[0],
        _ => u[1],
    }
}

/// QSEIS without its free surface in a homogeneous model is the whole
/// space: every basis trace matches Aki & Richards' step response, which
/// checks the signs, the units (m per N·m and per N) and the time of the
/// zero-phase samples.
///
/// Tolerance 4 % of each trace's peak, with the default wavenumber
/// sampling. QSEIS approximates in three ways that this geometry keeps
/// small: the wavenumber sampling repeats the source at a distance 2π/dk,
/// whose slowly decaying static field (1/R for a force) reaches the
/// receiver (QSEIS's usual `wavenumber_sampling` 2.5 errs by up to 20 %
/// on the forces at 8 km); the Gaussian taper of high wavenumbers,
/// exp(-(k r0 / 2)²), smooths the field over r0 / 2 (here 0.35 km; about
/// 1.7 % of the static field at 6.7 km); and the samples of a short
/// wavelet are band-limited at Nyquist (hence a wavelet of 10 samples).
#[test]
fn whole_space_basis() {
    let params = Params {
        filter_surface_effects: 1,
        wavelet_duration_samples: 10.0,
        ..Params::default()
    };
    let (dt, n) = (0.01, 600);
    let tau = params.wavelet_duration_samples * dt;
    let all: Vec<usize> = (0..15).collect();
    for (zs, zr) in [(10000.0, 4000.0), (4000.0, 10000.0)] {
        let r = [3000.0, 8000.0];
        let out = compute(
            &homogeneous(),
            &[zs],
            &[zr],
            &r,
            &all,
            Sampling { dt, n },
            &params,
        )
        .unwrap();
        for (ir, &ri) in r.iter().enumerate() {
            for (ic, name) in COMPONENTS.iter().enumerate() {
                let want: Vec<f64> = (0..n)
                    .map(|k| expected(name, ri, zr - zs, out.t0[[0, 0, ir]] + k as f64 * dt, tau))
                    .collect();
                let got = out.data.slice(ndarray::s![0, 0, ir, ic, ..]);
                let peak = want.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                assert!(got.iter().all(|v| v.is_finite()), "{name}");
                let err = got
                    .iter()
                    .zip(&want)
                    .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
                assert!(
                    err < 0.04 * peak,
                    "{name} at zs {zs}, zr {zr}, r {ri}: error {err:.3e} of peak {peak:.3e}"
                );
            }
        }
    }
}

/// A crust over a mantle, with attenuation.
fn crust() -> Model {
    Model::from_layers(
        &[0.0, 2000.0, 10000.0],
        &[4000.0, 6000.0, 7000.0],
        &[2300.0, 3500.0, 4000.0],
        &[2500.0, 2800.0, 3000.0],
        &[200.0, 500.0, 800.0],
        &[100.0, 250.0, 400.0],
    )
    .unwrap()
}

const SAMPLING: Sampling = Sampling { dt: 0.1, n: 100 };

fn crust_run(distances: &[f64], params: &Params) -> Result<Output> {
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    compute(
        &crust(),
        &[5000.0],
        &[0.0, 1000.0],
        distances,
        &all,
        SAMPLING,
        params,
    )
}

fn message(e: QseisError) -> String {
    e.to_string()
}

#[test]
fn thread_count_does_not_change_results() {
    let params = Params {
        sw_algorithm: 2,
        ..Params::default()
    };
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| crust_run(&[8000.0, 20000.0], &params).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(4));
    assert_eq!(one, run(7));
}

#[test]
fn distances_in_any_order() {
    let params = Params::default();
    let sorted = crust_run(&[8000.0, 20000.0], &params).unwrap();
    let swapped = crust_run(&[20000.0, 8000.0], &params).unwrap();
    for i in 0..2 {
        assert_eq!(
            sorted.data.slice(ndarray::s![.., .., i, .., ..]),
            swapped.data.slice(ndarray::s![.., .., 1 - i, .., ..])
        );
    }
    assert_eq!(
        sorted.max_frequency,
        MAX_FREQUENCY_TAU / (4.0 * SAMPLING.dt)
    );
    assert_eq!(sorted.dt, SAMPLING.dt);
}

#[test]
fn static_is_the_last_sample_and_t0_follows_the_reduction() {
    let params = Params {
        t_start: -1.0,
        t_reduce: 8000.0,
        ..Params::default()
    };
    let out = crust_run(&[8000.0, 16000.0], &params).unwrap();
    assert_eq!(
        out.static_,
        out.data.index_axis(ndarray::Axis(4), SAMPLING.n - 1)
    );
    for ir in 0..2 {
        assert_eq!(out.t0[[0, ir, 0]], 0.0);
        assert_eq!(out.t0[[0, ir, 1]], 1.0);
    }
    assert!(out.data.iter().all(|v| v.is_finite()));
}

#[test]
fn every_algorithm_option_runs() {
    let cases = [
        Params {
            sw_algorithm: 4,
            ..Params::default()
        },
        Params {
            slowness_window: [5e-5, 1e-4, 5e-4, 7e-4],
            filter_surface_effects: 1,
            ..Params::default()
        },
        Params {
            flat_earth: true,
            sw_algorithm: 1,
            ..Params::default()
        },
    ];
    for params in cases {
        let out = crust_run(&[8000.0, 20000.0], &params).unwrap();
        assert!(out.data.iter().all(|v| v.is_finite()));
        assert!(out.data.iter().any(|v| *v != 0.0));
    }
}

#[test]
fn a_fluid_layer_and_gradients() {
    let model = Model::new(
        &[0.0, 1500.0, 1500.0, 4000.0, 6000.0],
        &[1500.0, 1500.0, 2500.0, 3500.0, 6000.0],
        &[0.0, 0.0, 1200.0, 1800.0, 3400.0],
        &[1030.0, 1030.0, 2000.0, 2300.0, 2800.0],
        &[1e4, 1e4, 100.0, 150.0, 500.0],
        &[0.0, 0.0, 50.0, 75.0, 250.0],
    )
    .unwrap();
    let out = compute(
        &model,
        &[5000.0],
        &[1500.0],
        &[8000.0],
        &[0, 14],
        SAMPLING,
        &Params::default(),
    )
    .unwrap();
    assert!(out.data.iter().all(|v| v.is_finite()));
    let err = compute(
        &model,
        &[5000.0],
        &[500.0],
        &[8000.0],
        &[0],
        SAMPLING,
        &Params::default(),
    )
    .unwrap_err();
    assert!(message(err).contains("inside a fluid layer"));
}

#[test]
fn invalid_parameters() {
    let cases: [(Params, &str); 12] = [
        (
            Params {
                t_start: f64::NAN,
                ..Params::default()
            },
            "t_start",
        ),
        (
            Params {
                t_reduce: -1.0,
                ..Params::default()
            },
            "t_reduce",
        ),
        (
            Params {
                sw_algorithm: 5,
                ..Params::default()
            },
            "sw_algorithm",
        ),
        (
            Params {
                slowness_window: [f64::NAN, 0.0, 0.0, 0.0],
                ..Params::default()
            },
            "finite",
        ),
        (
            Params {
                slowness_window: [0.0, 1.0, 0.5, 2.0],
                ..Params::default()
            },
            "slowness_window",
        ),
        (
            Params {
                slowness_window: [0.0, 0.0, 0.0, 1.0],
                ..Params::default()
            },
            "s3 > 0",
        ),
        (
            Params {
                wavenumber_sampling: 0.5,
                ..Params::default()
            },
            "wavenumber_sampling",
        ),
        (
            Params {
                aliasing_suppression: 1.0,
                ..Params::default()
            },
            "aliasing_suppression",
        ),
        (
            Params {
                filter_surface_effects: 3,
                ..Params::default()
            },
            "filter_surface_effects",
        ),
        (
            Params {
                wavelet_duration_samples: 1.5,
                ..Params::default()
            },
            "wavelet_duration",
        ),
        (
            Params {
                gradient_resolution: [0.0, 1.0, 1.0],
                ..Params::default()
            },
            "gradient_resolution",
        ),
        (
            Params {
                gradient_resolution: [f64::INFINITY, 1.0, 1.0],
                ..Params::default()
            },
            "gradient_resolution",
        ),
    ];
    for (params, want) in cases {
        let err = params.validate().unwrap_err();
        assert!(message(err).contains(want), "{want}");
    }
    assert!(Params::default().validate().is_ok());
}

#[test]
fn invalid_requests() {
    let p = Params::default();
    let m = crust();
    let s = SAMPLING;
    let cases: Vec<(Result<Output>, &str)> = vec![
        (
            compute(&m, &[], &[0.0], &[1e4], &[0], s, &p),
            "at least one source depth",
        ),
        (
            compute(&m, &[1e3], &[0.0], &[1e4], &[], s, &p),
            "components must be",
        ),
        (
            compute(&m, &[1e3], &[0.0], &[1e4], &[15], s, &p),
            "components must be",
        ),
        (
            compute(&m, &[-1.0], &[0.0], &[1e4], &[0], s, &p),
            "source_depths",
        ),
        (
            compute(&m, &[1e3], &[f64::NAN], &[1e4], &[0], s, &p),
            "receiver_depths",
        ),
        (
            compute(&m, &[1e3], &[0.0], &[0.0], &[0], s, &p),
            "distances",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                Sampling { dt: 0.0, n: 10 },
                &p,
            ),
            "dt",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                Sampling { dt: 0.1, n: 1 },
                &p,
            ),
            "2 samples",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                Sampling { dt: 0.1, n: 0 },
                &Params {
                    sw_algorithm: 9,
                    ..p
                },
            ),
            "sw_algorithm",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                Sampling { dt: 0.1, n: 0 },
                &p,
            ),
            "2 samples",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                Sampling { dt: 0.1, n: 10 },
                &p,
            ),
            "no wave arrives",
        ),
        (
            compute(
                &m,
                &[1e3],
                &[0.0],
                &[1e4],
                &[0],
                s,
                &Params {
                    flat_earth: true,
                    ..p
                },
            )
            .and(compute(
                &m,
                &[4e6],
                &[0.0],
                &[1e4],
                &[0],
                s,
                &Params {
                    flat_earth: true,
                    ..p
                },
            )),
            "half the Earth",
        ),
    ];
    for (result, want) in cases {
        let err = message(result.unwrap_err());
        assert!(err.contains(want), "{err} lacks {want}");
    }
    let too_many = compute(
        &m,
        &[1e3],
        &[0.0],
        &[1e4],
        &[0],
        Sampling {
            dt: 0.1,
            n: MAX_SAMPLES + 1,
        },
        &p,
    );
    assert!(matches!(too_many, Err(QseisError::TooLarge { .. })));
    let distances: Vec<f64> = (1..=2000).map(|i| i as f64 * 1e3).collect();
    let spectrum = compute(
        &m,
        &[1e3],
        &[0.0],
        &distances,
        &[0],
        Sampling {
            dt: 0.1,
            n: 1 << 13,
        },
        &p,
    );
    assert!(
        matches!(spectrum, Err(QseisError::TooLarge { what, .. }) if what.contains("frequencies"))
    );
    let far = |params: Params| {
        compute(
            &m,
            &[1e3],
            &[0.0],
            &[1e3, 1e7],
            &[0],
            Sampling { dt: 1e-3, n: 64 },
            &Params {
                t_reduce: 6000.0,
                wavenumber_sampling: 100.0,
                ..params
            },
        )
    };
    let scan = far(p);
    assert!(
        matches!(&scan, Err(QseisError::Failed(m)) if m.contains("did not decay")),
        "{scan:?}"
    );
    let bessel = far(Params {
        slowness_window: [0.0, 0.0, 5e-4, 7e-4],
        ..p
    });
    assert!(
        matches!(bessel, Err(QseisError::TooLarge { what, .. }) if what.contains("Bessel")),
        "{bessel:?}"
    );
}

#[test]
fn invalid_models() {
    let one = [1.0];
    let ok = |v: f64| [v];
    let cases: Vec<(Result<Model>, &str)> = vec![
        (
            Model::new(&[], &[], &[], &[], &[], &[]),
            "at least one node",
        ),
        (
            Model::new(&[0.0], &[1.0, 2.0], &one, &one, &one, &one),
            "values,",
        ),
        (
            Model::new(&[f64::NAN], &ok(2.0), &one, &one, &one, &one),
            "finite",
        ),
        (
            Model::new(
                &[1.0, 0.0],
                &[2.0, 2.0],
                &[1.0, 1.0],
                &[1.0, 1.0],
                &[1.0, 1.0],
                &[1.0, 1.0],
            ),
            "not decrease",
        ),
        (Model::new(&[0.0], &ok(-2.0), &one, &one, &one, &one), "vp"),
        (
            Model::new(&[0.0], &ok(2.0), &ok(3.0), &one, &one, &one),
            "vs",
        ),
        (
            Model::new(&[0.0], &ok(2.0), &one, &ok(0.0), &one, &one),
            "density",
        ),
        (
            Model::new(&[0.0], &ok(2.0), &one, &one, &ok(0.0), &one),
            "qp and qs",
        ),
        (
            Model::new(&[0.0], &ok(2.0), &one, &one, &one, &ok(0.0)),
            "qp and qs",
        ),
        (
            Model::new(&[0.0], &ok(2.0), &ok(0.0), &one, &one, &ok(-1.0)),
            "qp and qs",
        ),
        (
            Model::from_layers(
                &[0.0, 0.0],
                &[1.0; 2],
                &[0.5; 2],
                &[1.0; 2],
                &[1.0; 2],
                &[1.0; 2],
            ),
            "strictly",
        ),
        (
            Model::from_layers(&[0.0], &[1.0; 2], &[0.5], &[1.0], &[1.0], &[1.0]),
            "every layer",
        ),
    ];
    for (result, want) in cases {
        let err = message(result.unwrap_err());
        assert!(err.contains(want), "{err} lacks {want}");
    }
    // A fluid may have qs 0.
    assert!(Model::new(&[0.0], &ok(2.0), &ok(0.0), &one, &one, &ok(0.0)).is_ok());
}

#[test]
fn component_names() {
    assert_eq!(component_indices(&["ZSS", "THF"]).unwrap(), vec![0, 14]);
    for (names, want) in [
        (vec!["ZZZ"], "unknown component"),
        (vec!["ZSS", "ZSS"], "given twice"),
        (vec![], "at least one"),
    ] {
        assert!(message(component_indices(&names).unwrap_err()).contains(want));
    }
}

#[test]
fn too_many_sublayers() {
    let model = Model::new(
        &[0.0, 1e5],
        &[1000.0, 8000.0],
        &[500.0, 4500.0],
        &[2000.0, 3300.0],
        &[100.0, 100.0],
        &[50.0, 50.0],
    )
    .unwrap();
    let params = Params {
        gradient_resolution: [1e-6; 3],
        ..Params::default()
    };
    let err = compute(&model, &[1e3], &[0.0], &[1e4], &[0], SAMPLING, &params).unwrap_err();
    assert!(matches!(err, QseisError::TooLarge { what, .. } if what.contains("sublayers")));
}

mod properties {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

        /// Any valid two-layer model gives finite traces whose last sample
        /// is the static value, and whose thread count does not matter.
        #[test]
        fn finite_and_deterministic(
            vp0 in 2000.0..7000.0_f64,
            ratio in prop_oneof![Just(0.0), 0.3..0.65_f64],
            top in 500.0..5000.0_f64,
            q in prop_oneof![Just(f64::INFINITY), 20.0..1000.0_f64],
            zs in 0.0..8000.0_f64,
            zr in 0.0..3000.0_f64,
            r in 1000.0..30000.0_f64,
            surface in 0..3_usize,
            sw in 0..5_usize,
        ) {
            let vs0 = ratio * vp0;
            let model = Model::from_layers(
                &[0.0, top], &[vp0, 7000.0], &[vs0, 4000.0], &[2000.0, 3000.0],
                &[q, q], &[if vs0 > 0.0 { q } else { 0.0 }, q],
            ).unwrap();
            let params = Params { filter_surface_effects: surface, sw_algorithm: sw, ..Params::default() };
            let sampling = Sampling { dt: 0.2, n: 64 };
            let run = || compute(&model, &[zs], &[zr], &[r], &[0, 5, 11, 14], sampling, &params);
            match run() {
                Ok(out) => {
                    prop_assert!(out.data.iter().all(|v| v.is_finite()));
                    prop_assert_eq!(&out.static_, &out.data.index_axis(ndarray::Axis(4), 63));
                    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
                    prop_assert_eq!(out, one.install(run).unwrap());
                }
                Err(e) => {
                    // Only a receiver inside the fluid, a window too short or
                    // starting too late, or the surface correction of a
                    // buried receiver.
                    let m = e.to_string();
                    prop_assert!(
                        ["fluid", "no wave", "after the P wave", "filter_surface_effects=2"]
                            .iter()
                            .any(|s| m.contains(s)),
                        "{}",
                        m
                    );
                }
            }
        }
    }
}

#[test]
fn max_frequency_tau_is_the_two_percent_point() {
    // The spectrum of the unit-area squared half-sine on [0, 1].
    let spectrum = |x: f64| {
        let n = 20000;
        let (mut re, mut im) = (0.0, 0.0);
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            let w = 2.0 * (std::f64::consts::PI * t).sin().powi(2) / n as f64;
            re += w * (std::f64::consts::TAU * x * t).cos();
            im -= w * (std::f64::consts::TAU * x * t).sin();
        }
        (re * re + im * im).sqrt()
    };
    assert!((spectrum(MAX_FREQUENCY_TAU) - 0.98).abs() < 1e-8);
    assert!((spectrum(1.0) - 0.5).abs() < 1e-8);
}

/// The static displacement of a transverse force in the whole space,
/// for wavelets long against the window and strong damping: the wavelet
/// at complex frequencies keeps it within the 2 % of the wavenumber
/// approximations, where QSEIS's (`legacy_qseis`) overshoots by up to
/// 170 % (Kelvin's solution, Aki & Richards 4.23 at late times).
#[test]
fn long_wavelets_keep_the_static_displacement() {
    let model = homogeneous();
    let r = 10000.0;
    let thf = component_indices(&["THF"]).unwrap();
    for (samples, supp) in [(4.0, 0.1), (20.0, 0.1), (40.0, 0.1), (40.0, 0.01)] {
        let run = |legacy| {
            let params = Params {
                filter_surface_effects: 1,
                wavenumber_sampling: 40.0,
                wavelet_duration_samples: samples,
                aliasing_suppression: supp,
                legacy_qseis: legacy,
                ..Params::default()
            };
            let out = compute(
                &model,
                &[5000.0],
                &[0.0],
                &[r],
                &thf,
                Sampling { dt: 0.1, n: 101 },
                &params,
            )
            .unwrap();
            out.static_[[0, 0, 0, 0]] / expected("THF", r, -5000.0, 10.0, 0.4)
        };
        let (fixed, legacy) = (run(false), run(true));
        assert!((fixed - 1.0).abs() < 0.05, "{samples} {supp}: {fixed}");
        assert!(legacy > fixed, "{samples} {supp}: {legacy} {fixed}");
    }
}

#[test]
fn surface_correction_needs_surface_receivers() {
    let params = Params {
        filter_surface_effects: 2,
        ..Params::default()
    };
    let err = crust_run(&[8000.0], &params).unwrap_err();
    assert!(message(err).contains("filter_surface_effects=2"));
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let out = compute(
        &crust(),
        &[5000.0],
        &[0.0],
        &[8000.0],
        &all,
        SAMPLING,
        &params,
    )
    .unwrap();
    assert!(out.data.iter().all(|v| v.is_finite()));
}

#[test]
fn quality_factors_from_and_to_infinity() {
    let inf = f64::INFINITY;
    for (qa, qb) in [(inf, 100.0), (100.0, inf)] {
        let model = Model::new(
            &[0.0, 3000.0, 3000.0],
            &[4000.0, 6000.0, 7000.0],
            &[2300.0, 3500.0, 4000.0],
            &[2500.0, 2800.0, 3000.0],
            &[qa, qb, 800.0],
            &[qa, qb, 400.0],
        )
        .unwrap();
        let out = compute(
            &model,
            &[5000.0],
            &[0.0],
            &[10000.0],
            &[0, 14],
            SAMPLING,
            &Params::default(),
        )
        .unwrap();
        assert!(out.data.iter().all(|v| v.is_finite()));
    }
    // Linear in 1/Q towards infinity, linear in Q between finite values.
    assert_eq!(model::q_between(inf, 100.0, 0.5), 200.0);
    assert_eq!(model::q_between(100.0, inf, 0.0), 100.0);
    assert_eq!(model::q_between(100.0, 300.0, 0.5), 200.0);
}

/// A receiver at the sea floor of a gradient ocean, where summed sublayer
/// thicknesses land just below the node.
#[test]
fn a_receiver_at_a_gradient_sea_floor() {
    let model = Model::new(
        &[0.0, 2000.0, 2000.0],
        &[1500.0, 1520.0, 5600.0],
        &[0.0, 0.0, 3200.0],
        &[1020.0, 1030.0, 2700.0],
        &[1e4, 1e4, 500.0],
        &[0.0, 0.0, 250.0],
    )
    .unwrap();
    let out = compute(
        &model,
        &[5000.0],
        &[2000.0],
        &[8000.0],
        &[0],
        Sampling { dt: 0.1, n: 100 },
        &Params::default(),
    )
    .unwrap();
    assert!(out.data.iter().all(|v| v.is_finite()));
}

#[test]
fn windows_must_hold_the_first_arrival() {
    let model =
        Model::from_layers(&[0.0], &[6000.0], &[3500.0], &[2700.0], &[500.0], &[250.0]).unwrap();
    let run = |t_start: f64, n: usize, zr: f64| {
        let params = Params {
            t_start,
            ..Params::default()
        };
        compute(
            &model,
            &[5000.0],
            &[zr],
            &[10000.0],
            &[0],
            Sampling { dt: 0.01, n },
            &params,
        )
    };
    // Same depth: P arrives at 1.67 s; a window of 0.1 s from 0 sees nothing.
    let err = message(run(0.0, 11, 5000.0).unwrap_err());
    assert!(err.contains("no wave arrives"), "{err}");
    assert!(run(0.0, 300, 5000.0).is_ok());
    // Starting after the P wave along the straight path (1.67 s, 1.86 s).
    for zr in [5000.0, 0.0] {
        let err = message(run(1.9, 300, zr).unwrap_err());
        assert!(err.contains("after the P wave"), "{err}");
    }
    assert!(run(1.6, 300, 5000.0).is_ok());
}

#[test]
fn far_and_large_requests() {
    let p = Params::default();
    let m = crust();
    let flat = Params {
        flat_earth: true,
        ..p
    };
    let err = compute(&m, &[1e3], &[0.0], &[2.1e7], &[0], SAMPLING, &flat).unwrap_err();
    assert!(message(err).contains("half the Earth's circumference"));
    let depths: Vec<f64> = (0..2000).map(|i| i as f64).collect();
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let big = compute(&m, &depths, &depths, &[1e4], &all, SAMPLING, &p).unwrap_err();
    assert!(matches!(big, QseisError::TooLarge { what, .. } if what.contains("output")));
    let wavelet = Params {
        wavelet_duration_samples: 200.0,
        ..p
    };
    let err = compute(&m, &[1e3], &[0.0], &[1e4], &[0], SAMPLING, &wavelet).unwrap_err();
    assert!(message(err).contains("longer than the window"));
}

/// A window long after the origin with strong damping overflows the
/// undamping: an error, not NaN traces.
#[test]
fn overflowing_windows_fail() {
    let params = Params {
        t_reduce: 6000.0,
        aliasing_suppression: 1e-6,
        wavenumber_sampling: 1.0,
        ..Params::default()
    };
    let err = compute(
        &crust(),
        &[1e3],
        &[0.0],
        &[1e7],
        &[0],
        Sampling { dt: 0.1, n: 101 },
        &params,
    )
    .unwrap_err();
    let err = message(err);
    assert!(err.contains("non-finite"), "{err}");
}

#[test]
fn a_start_per_trace() {
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let (sd, rd, d) = ([5000.0], [0.0, 1000.0], [8000.0, 16000.0]);
    let starts = ndarray::Array3::from_shape_vec((1, 2, 2), vec![0.0, 1.0, 0.5, 1.5]).unwrap();
    let p = Params::default();
    let out = compute_with_starts(
        &crust(),
        &sd,
        &rd,
        &d,
        &all,
        SAMPLING,
        Some(starts.view()),
        &p,
    )
    .unwrap();
    assert_eq!(out.t0, starts);
    // Starts linear in distance are QSEIS's t_start and t_reduce.
    for (ir, (&zr, t_start)) in rd.iter().zip([-1.0, -0.5]).enumerate() {
        let linear = Params {
            t_start,
            t_reduce: 8000.0,
            ..p
        };
        let want = compute(&crust(), &sd, &[zr], &d, &all, SAMPLING, &linear).unwrap();
        assert_eq!(
            out.data.slice(ndarray::s![0, ir, .., .., ..]),
            want.data.slice(ndarray::s![0, 0, .., .., ..])
        );
    }
    let wrong = ndarray::Array3::<f64>::zeros((1, 1, 2));
    let err = compute_with_starts(
        &crust(),
        &sd,
        &rd,
        &d,
        &all,
        SAMPLING,
        Some(wrong.view()),
        &p,
    )
    .unwrap_err();
    assert!(message(err).contains("shape"));
    let nan = ndarray::Array3::from_elem((1, 2, 2), f64::NAN);
    let err = compute_with_starts(&crust(), &sd, &rd, &d, &all, SAMPLING, Some(nan.view()), &p)
        .unwrap_err();
    assert!(message(err).contains("finite"));
    let both = Params {
        t_reduce: 6000.0,
        ..p
    };
    let err = compute_with_starts(
        &crust(),
        &sd,
        &rd,
        &d,
        &all,
        SAMPLING,
        Some(starts.view()),
        &both,
    )
    .unwrap_err();
    assert!(message(err).contains("not both"));
}
