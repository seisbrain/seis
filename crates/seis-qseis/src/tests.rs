//! Tests of the crate: the whole-space solution (the sign and amplitude
//! check of the basis convention), parameter and input validation, and
//! thread-count determinism.

use super::*;
use seis_testsupport::on_threads;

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

/// The impulse response of [`band`] for a flat band to `fmax`: a raised
/// cosine of roll-off 1/3 about 1.5 `fmax`.
fn band_impulse(t: f64, fmax: f64) -> f64 {
    let pi = std::f64::consts::PI;
    // (the removable singularities at 2 fmax t = ±1, nudged)
    let mut x = 2.0 * fmax * t;
    if (x.abs() - 1.0).abs() < 1e-7 {
        x *= 1.0 + 2e-7;
    }
    let t = x / (2.0 * fmax);
    let y = 3.0 * fmax * t;
    let sinc = if y == 0.0 {
        1.0
    } else {
        (pi * y).sin() / (pi * y)
    };
    3.0 * fmax * sinc * (pi * fmax * t).cos() / (1.0 - x * x)
}

/// How the expected traces are smoothed.
#[derive(Clone, Copy)]
enum Smoothing {
    /// QSEIS's wavelet of this duration (s), centred on zero.
    Wavelet(f64),
    /// The band limit, flat to this frequency (Hz).
    Band(f64),
}

/// The smoothed near-field term, step and impulse at `t` for P and S
/// arrivals `a` and `b`: `(near, step at a, step at b, impulse at a,
/// impulse at b)`.
fn time_functions(t: f64, a: f64, b: f64, smoothing: Smoothing) -> [f64; 5] {
    match smoothing {
        Smoothing::Wavelet(tau) => {
            let m = 400;
            let ds = tau / m as f64;
            let nf = (0..m)
                .map(|i| {
                    let s = -0.5 * tau + (i as f64 + 0.5) * ds;
                    near(t - s, a, b) * wavelet(s, tau) * ds
                })
                .sum();
            [
                nf,
                wavelet_step(t - a, tau),
                wavelet_step(t - b, tau),
                wavelet(t - a, tau),
                wavelet(t - b, tau),
            ]
        }
        Smoothing::Band(fmax) => {
            // midpoint quadrature over 40 periods each side
            let (half, m) = (40.0 / fmax, 8000);
            let ds = 2.0 * half / m as f64;
            let mut out = [
                0.0,
                0.0,
                0.0,
                band_impulse(t - a, fmax),
                band_impulse(t - b, fmax),
            ];
            for i in 0..m {
                let s = -half + (i as f64 + 0.5) * ds;
                let w = band_impulse(s, fmax) * ds;
                out[0] += near(t - s, a, b) * w;
                out[1] += if t - s > a { w } else { 0.0 };
                out[2] += if t - s > b { w } else { 0.0 };
            }
            out
        }
    }
}

/// Aki & Richards (2002) eqs. 4.23 and 4.29: the step-response
/// displacement (x north, y east, z down) at `x` (m from the source) of
/// the moment tensor `m` and the force `f`, smoothed.
fn whole_space(
    x: [f64; 3],
    m: [[f64; 3]; 3],
    f: [f64; 3],
    t: f64,
    smoothing: Smoothing,
) -> [f64; 3] {
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let g = [x[0] / r, x[1] / r, x[2] / r];
    let d = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    let (ta, tb) = (r / VP, r / VS);
    let [nf, hp, hs, dp, ds] = time_functions(t, ta, tb, smoothing);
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
fn expected(name: &str, r: f64, dz: f64, t: f64, smoothing: Smoothing) -> f64 {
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
    let u = whole_space([r, 0.0, dz], m, f, t, smoothing);
    match name.as_bytes()[0] {
        b'Z' => -u[2],
        b'R' => u[0],
        _ => u[1],
    }
}

/// The largest difference of every basis trace from the whole-space
/// solution, relative to the trace's peak, for source and receiver depths
/// `pairs`, distances `r` and sampling `dt`, `n`.
fn whole_space_errors(
    params: &Params,
    smoothing: Smoothing,
    pairs: &[(f64, f64)],
    r: &[f64],
    dt: f64,
    n: usize,
) -> Vec<(String, f64)> {
    let all: Vec<usize> = (0..15).collect();
    let mut errors = vec![];
    for &(zs, zr) in pairs {
        let out = compute(
            &homogeneous(),
            &[zs],
            &[zr],
            r,
            &all,
            Sampling { dt, n },
            params,
        )
        .unwrap();
        for (ir, &ri) in r.iter().enumerate() {
            for (ic, name) in COMPONENTS.iter().enumerate() {
                let t0 = out.t0[[0, 0, ir]];
                let want: Vec<f64> = (0..n)
                    .map(|k| expected(name, ri, zr - zs, t0 + k as f64 * dt, smoothing))
                    .collect();
                let got = out.data.slice(ndarray::s![0, 0, ir, ic, ..]);
                assert!(got.iter().all(|v| v.is_finite()), "{name}");
                let peak = want.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                let err = got
                    .iter()
                    .zip(&want)
                    .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
                errors.push((format!("{name} zs {zs} zr {zr} r {ri}"), err / peak));
            }
        }
    }
    errors
}

/// QSEIS without its free surface in a homogeneous model is the whole
/// space: every sample of every basis trace matches Aki & Richards' step
/// response, band limited, which checks the signs, the units (m per N·m
/// and per N), the band limit and the time of the zero-phase samples. The
/// default band reaches half the Nyquist frequency (4 samples per period
/// at `max_frequency`), and nothing rings at the Nyquist frequency.
///
/// Tolerance 2 % of each trace's peak (1.5 % at most), with the automatic
/// wavenumber step and the default band. QSEIS approximates in ways that
/// this geometry keeps small: the wavenumber sum repeats the source on
/// rings 2π/dk apart, whose waves and slowly decaying static field (1/R
/// for a force) reach the receiver (QSEIS's usual `sample_rate`
/// 2.5 errs by up to 20 % on the forces at 8 km); and the Gaussian taper
/// of high wavenumbers, exp(-(k r0 / 2)²), smooths the near field over
/// r0 / 2.
#[test]
fn whole_space_basis() {
    let params = Params {
        isurf: 1,
        ..Params::default()
    };
    let (dt, n) = (0.01, 600);
    let errors = whole_space_errors(
        &params,
        Smoothing::Band(0.25 / dt),
        &[(10000.0, 4000.0), (4000.0, 10000.0)],
        &[3000.0, 8000.0],
        dt,
        n,
    );
    for (what, err) in errors {
        assert!(err < 0.02, "{what}: {err:.4} of the peak");
    }
}

/// A band far below the sampling rate (10 samples per period at
/// `max_frequency`) in a window 6 periods long: padded to
/// `MIN_WINDOW_PERIODS`, the damping undone after the band limit hardly
/// weights the impulse, and every sample keeps within 2 % of each trace's
/// peak (1.68 % at most; 1.62 % with 1024 periods, 6.2 % unpadded) even
/// with strong `supp_factor`.
#[test]
fn narrow_bands_in_short_windows_keep_their_shape() {
    let (dt, n, fmax) = (0.1, 60, 1.0);
    for supp_factor in [0.1, 0.01] {
        let params = Params {
            isurf: 1,
            max_frequency: Some(fmax),
            supp_factor,
            ..Params::default()
        };
        let errors = whole_space_errors(
            &params,
            Smoothing::Band(fmax),
            &[(10000.0, 4000.0), (4000.0, 10000.0)],
            &[3000.0, 8000.0],
            dt,
            n,
        );
        for (what, err) in errors {
            assert!(err < 0.02, "{supp_factor} {what}: {err:.4} of the peak");
        }
    }
}

#[test]
fn band_is_flat_then_a_half_cosine() {
    assert_eq!(crate::band(0.0, 2.0), 1.0);
    assert_eq!(crate::band(2.0, 2.0), 1.0);
    assert!((crate::band(3.0, 2.0) - 0.5).abs() < 1e-15);
    assert_eq!(crate::band(4.0, 2.0), 0.0);
    assert_eq!(crate::band(9.0, 2.0), 0.0);
}

/// The same with QSEIS's wavelet (`legacy_qseis`), 10 samples long.
#[test]
fn whole_space_basis_legacy() {
    let params = Params {
        isurf: 1,
        legacy_qseis: true,
        wavelet_duration: Some(10.0),
        ..Params::default()
    };
    let (dt, n) = (0.01, 600);
    let errors = whole_space_errors(
        &params,
        Smoothing::Wavelet(10.0 * dt),
        &[(10000.0, 4000.0), (4000.0, 10000.0)],
        &[3000.0, 8000.0],
        dt,
        n,
    );
    for (what, err) in errors {
        assert!(err < 0.04, "{what}: {err:.4} of the peak");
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
    let transforms = Params {
        sw_algorithm: 2,
        legacy_qseis: true,
        ..Params::default()
    };
    for params in [Params::default(), transforms] {
        let run = |threads| on_threads(threads, || crust_run(&[8000.0, 20000.0], &params).unwrap());
        let one = run(1);
        assert_eq!(one, run(4));
        assert_eq!(one, run(7));
    }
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
    assert_eq!(sorted.max_frequency, 0.25 / SAMPLING.dt);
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
            legacy_qseis: true,
            ..Params::default()
        },
        Params {
            slw: [5e-5, 1e-4, 5e-4, 7e-4],
            isurf: 1,
            ..Params::default()
        },
        Params {
            sw_flat_earth_transform: true,
            sw_algorithm: 1,
            legacy_qseis: true,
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
    let cases: [(Params, &str); 15] = [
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
                slw: [f64::NAN, 0.0, 0.0, 0.0],
                ..Params::default()
            },
            "finite",
        ),
        (
            Params {
                slw: [0.0, 1.0, 0.5, 2.0],
                ..Params::default()
            },
            "slw",
        ),
        (
            Params {
                slw: [0.0, 0.0, 0.0, 1.0],
                ..Params::default()
            },
            "s3 > 0",
        ),
        (
            Params {
                sample_rate: Some(0.5),
                ..Params::default()
            },
            "sample_rate",
        ),
        (
            Params {
                supp_factor: 1.0,
                ..Params::default()
            },
            "supp_factor",
        ),
        (
            Params {
                isurf: 3,
                ..Params::default()
            },
            "isurf",
        ),
        (
            Params {
                wavelet_duration: Some(0.5),
                legacy_qseis: true,
                ..Params::default()
            },
            "wavelet_duration: must be at least 1",
        ),
        (
            Params {
                wavelet_duration: Some(4.0),
                ..Params::default()
            },
            "only with legacy_qseis",
        ),
        (
            Params {
                max_frequency: Some(0.0),
                ..Params::default()
            },
            "max_frequency: must be finite and positive",
        ),
        (
            Params {
                max_frequency: Some(1.0),
                legacy_qseis: true,
                ..Params::default()
            },
            "does not apply to legacy runs",
        ),
        (
            Params {
                vp_res: 0.0,
                ..Params::default()
            },
            "vp_res",
        ),
        (
            Params {
                ro_res: f64::INFINITY,
                ..Params::default()
            },
            "ro_res",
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
            "components: must be",
        ),
        (
            compute(&m, &[1e3], &[0.0], &[1e4], &[15], s, &p),
            "components: must be",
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
                    sw_flat_earth_transform: true,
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
                    sw_flat_earth_transform: true,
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
    // Sample intervals whose frequencies over- or underflow.
    for (dt, legacy_qseis, want) in [
        (1.25e307, false, "out of range"),
        (1.25e307, true, "out of range"),
        (1e-320, false, "too small"),
        (1e-320, true, "out of range"),
    ] {
        let params = Params {
            t_start: -6e307,
            legacy_qseis,
            ..p
        };
        let err = compute(
            &m,
            &[100.0],
            &[0.0],
            &[500.0],
            &[0],
            Sampling { dt, n: 10 },
            &params,
        );
        let err = message(err.unwrap_err());
        assert!(err.contains(want), "{dt} {legacy_qseis}: {err}");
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
    assert!(matches!(too_many, Err(QseisError::Limit(_))));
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
    assert!(matches!(spectrum, Err(QseisError::Limit(e)) if e.name.contains("frequencies")));
    // a wavenumber step of π / 1.4e9 m (a far distance's step, without its
    // long settling time)
    let fine = |params: Params| {
        compute(
            &m,
            &[1e3],
            &[0.0],
            &[1e3],
            &[0],
            Sampling { dt: 1e-3, n: 64 },
            &Params {
                // the window holds the P wave (0.354 s)
                t_start: 0.3,
                sample_rate: Some(1e6),
                ..params
            },
        )
    };
    let scan = fine(p);
    assert!(
        matches!(&scan, Err(QseisError::Limit(e)) if e.name.contains("per frequency")),
        "{scan:?}"
    );
    let wavenumbers = fine(Params {
        slw: [0.0, 0.0, 5e-4, 7e-4],
        ..p
    });
    assert!(
        matches!(&wavenumbers, Err(QseisError::Limit(e)) if e.name.contains("per frequency")),
        "{wavenumbers:?}"
    );
    // 700 000 wavenumbers (up to 4.4e-3 / m, π / 5e8 m apart) at 60
    // distances, over few frequencies (a 0.5 Hz band)
    let many: Vec<f64> = (1..=60).map(|i| 4e4 + f64::from(i) * 1e3).collect();
    let bessel = compute(
        &m,
        &[1e3],
        &[0.0],
        &many,
        &[0],
        Sampling { dt: 0.01, n: 1000 },
        &Params {
            slw: [0.0, 0.0, 5e-4, 7e-4],
            sample_rate: Some(5000.0),
            max_frequency: Some(0.5),
            ..p
        },
    );
    assert!(
        matches!(&bessel, Err(QseisError::Limit(e)) if e.name.contains("Bessel")),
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
        vp_res: 1e-6,
        vs_res: 1e-6,
        ro_res: 1e-6,
        ..Params::default()
    };
    let err = compute(&model, &[1e3], &[0.0], &[1e4], &[0], SAMPLING, &params).unwrap_err();
    assert!(matches!(err, QseisError::Limit(e) if e.name.contains("sublayers")));
    // The error says how many the whole model would have: here a gradient of
    // 33,334, a constant layer and the half-space.
    let model = Model::new(
        &[0.0, 2e4, 3e4],
        &[4000.0, 8000.0, 8000.0],
        &[2000.0, 4000.0, 4000.0],
        &[2000.0, 2000.0, 2000.0],
        &[100.0; 3],
        &[50.0; 3],
    )
    .unwrap();
    let params = Params {
        vp_res: 1e-4,
        vs_res: 1.0,
        ro_res: 1.0,
        ..Params::default()
    };
    let times =
        |params: &Params| first_p_times(&model, &[10.0], &[0.0], &[1e3], params, Some(1e-5));
    assert!(times(&params).is_ok());
    let params = Params {
        vp_res: 2e-5,
        vs_res: 1.0,
        ro_res: 1.0,
        ..params
    };
    let err = times(&params).unwrap_err().to_string();
    assert!(err.contains("8192") && err.contains("33336"), "{err}");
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
            let params = Params {
                t_start: -1.0, isurf: surface, sw_algorithm: sw,
                legacy_qseis: sw > 0, ..Params::default()
            };
            let sampling = Sampling { dt: 0.2, n: 64 };
            let run = || compute(&model, &[zs], &[zr], &[r], &[0, 5, 11, 14], sampling, &params);
            match run() {
                Ok(out) => {
                    prop_assert!(out.data.iter().all(|v| v.is_finite()));
                    prop_assert_eq!(&out.static_, &out.data.index_axis(ndarray::Axis(4), 63));
                    prop_assert_eq!(out, on_threads(1, run).unwrap());
                }
                Err(e) => {
                    // Only a receiver inside the fluid, a window too short or
                    // starting too late, or the surface correction of a
                    // buried receiver.
                    let m = e.to_string();
                    prop_assert!(
                        ["fluid", "no wave", "before its first P arrival", "isurf=2"]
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

/// The static displacement of a transverse force in the whole space, for
/// narrow bands and strong damping, within 2 % (1.5 % at most; Kelvin's
/// solution, Aki & Richards 4.23 at late times). A filter applied at real
/// frequencies to the damped spectra is weighted by the undamping, `h(t)
/// exp(2π |fi| t)`, which changes its area by its curvature at zero
/// frequency: none for the flat band, but QSEIS's wavelet (`legacy_qseis`)
/// falls from zero frequency on, and overshoots by up to 90 % for 40
/// samples.
#[test]
fn narrow_bands_keep_the_static_displacement() {
    let model = homogeneous();
    let r = 10000.0;
    let thf = component_indices(&["THF"]).unwrap();
    let run = |params: Params, smoothing: Smoothing| {
        // (from 5 s before the origin, a lead of 1 / max_frequency)
        let params = Params {
            t_start: -5.0,
            isurf: 1,
            sample_rate: Some(40.0),
            ..params
        };
        let out = compute(
            &model,
            &[5000.0],
            &[0.0],
            &[r],
            &thf,
            Sampling { dt: 0.1, n: 151 },
            &params,
        )
        .unwrap();
        out.static_[[0, 0, 0, 0]] / expected("THF", r, -5000.0, 10.0, smoothing)
    };
    for (fmax, supp) in [(2.5, 0.1), (0.5, 0.1), (0.25, 0.1), (0.25, 0.01)] {
        let band = run(
            Params {
                max_frequency: Some(fmax),
                supp_factor: supp,
                ..Params::default()
            },
            Smoothing::Band(fmax),
        );
        assert!((band - 1.0).abs() < 0.02, "{fmax} {supp}: {band}");
    }
    for (samples, supp, over) in [(20.0, 0.1, 1.2), (40.0, 0.1, 1.4), (40.0, 0.01, 1.8)] {
        let legacy = run(
            Params {
                wavelet_duration: Some(samples),
                supp_factor: supp,
                legacy_qseis: true,
                ..Params::default()
            },
            Smoothing::Wavelet(samples * 0.1),
        );
        assert!(legacy > over, "{samples} {supp}: {legacy}");
    }
}

#[test]
fn surface_correction_needs_surface_receivers() {
    let params = Params {
        isurf: 2,
        ..Params::default()
    };
    let err = crust_run(&[8000.0], &params).unwrap_err();
    assert!(message(err).contains("isurf=2"));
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
    // Starting after the P wave (1.67 s, 1.86 s), or less than a period of
    // max_frequency (0.04 s) before it.
    for (t_start, zr) in [(1.9, 5000.0), (1.9, 0.0), (1.65, 5000.0)] {
        let err = message(run(t_start, 300, zr).unwrap_err());
        assert!(err.contains("before its first P arrival"), "{err}");
    }
    assert!(run(1.6, 300, 5000.0).is_ok());
}

/// Under a fast lid the first arrival is the head wave along its bottom,
/// earlier than the direct wave: a window starting between the two is
/// refused, one before both is not.
#[test]
fn windows_start_before_head_waves_under_a_fast_lid() {
    let model = Model::from_layers(
        &[0.0, 2000.0],
        &[7500.0, 5000.0],
        &[4300.0, 2900.0],
        &[3000.0, 2700.0],
        &[500.0, 500.0],
        &[250.0, 250.0],
    )
    .unwrap();
    let (zs, zr, r) = (6000.0, 6000.0, 40000.0);
    let direct = r / 5000.0;
    let first =
        first_p_times(&model, &[zs], &[zr], &[r], &Params::default(), None).unwrap()[[0, 0, 0]];
    // down 4 km to the lid and back at 5 km/s, 40 - 2 × 4 tan(θ) km at 7.5
    let c = (1.0 / 5000.0_f64.powi(2) - 1.0 / 7500.0_f64.powi(2)).sqrt();
    assert!(
        (first - (r / 7500.0 + 2.0 * 4000.0 * c)).abs() < 1e-9,
        "{first}"
    );
    assert!(first < direct - 1.0);
    let run = |t_start: f64| {
        let params = Params {
            t_start,
            ..Params::default()
        };
        compute(
            &model,
            &[zs],
            &[zr],
            &[r],
            &[0],
            Sampling { dt: 0.05, n: 400 },
            &params,
        )
    };
    let err = message(run(0.5 * (first + direct)).unwrap_err());
    assert!(err.contains("before its first P arrival"), "{err}");
    let long = run(first - 1.0).unwrap();
    // A window that ends before the direct wave holds the head wave alone:
    // the layers are kept down to the ends (the original keeps them only
    // for arrivals from below and finds no wave).
    let short = compute(
        &model,
        &[zs],
        &[zr],
        &[r],
        &[0],
        Sampling { dt: 0.05, n: 40 },
        &Params {
            t_start: first - 1.0,
            ..Params::default()
        },
    )
    .unwrap();
    let a = long.data.slice(ndarray::s![0, 0, 0, 0, ..40]);
    let b = short.data.slice(ndarray::s![0, 0, 0, 0, ..]);
    let peak = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(peak > 0.0);
    let diff = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(diff < 1e-3 * peak, "{diff} of {peak}");
    // QSEIS itself does not check.
    let legacy = Params {
        t_start: 0.5 * (first + direct),
        legacy_qseis: true,
        ..Params::default()
    };
    assert!(
        compute(
            &model,
            &[zs],
            &[zr],
            &[r],
            &[0],
            Sampling { dt: 0.05, n: 400 },
            &legacy
        )
        .is_ok()
    );
    let flat = Params {
        sw_flat_earth_transform: true,
        ..Params::default()
    };
    let err = first_p_times(&model, &[4e6], &[0.0], &[r], &flat, None).unwrap_err();
    assert!(message(err).contains("half the Earth's radius"));
    let err = first_p_times(&model, &[-1.0], &[0.0], &[r], &flat, None).unwrap_err();
    assert!(message(err).contains("source_depths"));
    let slow = Model::from_layers(&[0.0], &[1e-300], &[0.0], &[1000.0], &[100.0], &[0.0]).unwrap();
    let err = first_p_times(&slow, &[0.0], &[0.0], &[1e10], &flat, None).unwrap_err();
    assert!(message(err).contains("not finite"));
}

/// With a sample interval, the first P times are those of the sublayers
/// a run at it computes with, so a window starting exactly one period
/// before them is accepted and a microsecond later refused, in a gradient
/// model and a flattened one.
#[test]
fn first_p_times_are_the_runs() {
    let gradient = Model::new(
        &[0.0, 30000.0, 30000.0],
        &[5000.0, 7000.0, 8000.0],
        &[2900.0, 4000.0, 4600.0],
        &[2600.0, 3000.0, 3300.0],
        &[500.0, 500.0, 800.0],
        &[250.0, 250.0, 400.0],
    )
    .unwrap();
    let sampling = Sampling { dt: 0.1, n: 200 };
    let (zs, r) = (20000.0, 50000.0);
    for (model, sw_flat_earth_transform) in [(&gradient, false), (&crust(), true)] {
        let params = Params {
            sw_flat_earth_transform,
            ..Params::default()
        };
        let tp = first_p_times(model, &[zs], &[0.0], &[r], &params, Some(sampling.dt)).unwrap()
            [[0, 0, 0]];
        let coarse = first_p_times(model, &[zs], &[0.0], &[r], &params, None).unwrap()[[0, 0, 0]];
        assert!((tp - coarse).abs() < 0.01 * tp, "{tp} {coarse}");
        let lead = MIN_LEAD_PERIODS / (MAX_FREQUENCY_FRACTION / sampling.dt);
        let run = |t_start: f64| {
            compute(
                model,
                &[zs],
                &[0.0],
                &[r],
                &[0],
                sampling,
                &Params { t_start, ..params },
            )
        };
        assert!(run(tp - lead).is_ok());
        let err = message(run(tp - lead + 1e-6).unwrap_err());
        assert!(err.contains("before its first P arrival"), "{err}");
    }
    let err = first_p_times(
        &crust(),
        &[0.0],
        &[0.0],
        &[1.0],
        &Params::default(),
        Some(0.0),
    );
    assert!(message(err.unwrap_err()).contains("dt: must be"));
    let many: Vec<f64> = (0..1000).map(f64::from).collect();
    let err = first_p_times(&crust(), &many, &many, &many, &Params::default(), None);
    assert!(matches!(err, Err(QseisError::Limit(_))));
}

#[test]
fn far_and_large_requests() {
    let p = Params::default();
    let m = crust();
    let flat = Params {
        sw_flat_earth_transform: true,
        ..p
    };
    let err = compute(&m, &[1e3], &[0.0], &[2.1e7], &[0], SAMPLING, &flat).unwrap_err();
    assert!(message(err).contains("half the Earth's circumference"));
    let depths: Vec<f64> = (0..2000).map(|i| i as f64).collect();
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let big = compute(&m, &depths, &depths, &[1e4], &all, SAMPLING, &p).unwrap_err();
    assert!(matches!(big, QseisError::Limit(e) if e.name.contains("output")));
    let wavelet = Params {
        wavelet_duration: Some(200.0),
        legacy_qseis: true,
        ..p
    };
    let err = compute(&m, &[1e3], &[0.0], &[1e4], &[0], SAMPLING, &wavelet).unwrap_err();
    assert!(message(err).contains("longer than the window"));
    for (fmax, want) in [(2.6, "half the Nyquist"), (1e-4, "one frequency step")] {
        let band = Params {
            max_frequency: Some(fmax),
            ..p
        };
        let err = compute(&m, &[1e3], &[0.0], &[1e4], &[0], SAMPLING, &band).unwrap_err();
        assert!(message(err).contains(want), "{fmax}");
    }
}

/// A window long after the origin is padded until undoing the damping at
/// its end amplifies the errors of the spectra by less than
/// `MAX_UNDAMPING`; one that would need more than `MAX_FFT_SAMPLES` is
/// refused. With `legacy_qseis` (damped over the window, unpadded) the
/// undamping overflows: an error, not infinite traces.
#[test]
fn overflowing_windows_fail() {
    let params = Params {
        t_start: -5.0,
        t_reduce: 7000.0,
        supp_factor: 1e-8,
        sample_rate: Some(1.0),
        ..Params::default()
    };
    let err = compute(
        &homogeneous(),
        &[1e3],
        &[0.0],
        &[2.4e7],
        &[0],
        Sampling { dt: 0.01, n: 101 },
        &params,
    )
    .unwrap_err();
    let err = message(err);
    assert!(err.contains("an FFT of more than 1048576 samples"), "{err}");
    let legacy = Params {
        legacy_qseis: true,
        supp_factor: 1e-6,
        ..params
    };
    let err = compute(
        &crust(),
        &[1e3],
        &[0.0],
        &[1e7],
        &[0],
        Sampling { dt: 0.1, n: 101 },
        &legacy,
    )
    .unwrap_err();
    let err = message(err);
    assert!(err.contains("non-finite values"), "{err}");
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

/// A trace starting a period of `max_frequency` before its first P arrival
/// keeps the step within 1.5 % (moment tensors in the whole space, where
/// the forces' statics are off by the periodic sources); a shorter lead is
/// refused, as the running sum would lose what rings before the window
/// (28 % of the step at no lead, 6 % at half a period).
#[test]
fn leads_of_a_period_keep_the_step() {
    let fmax = 5.0;
    let params = Params {
        isurf: 1,
        max_frequency: Some(fmax),
        ..Params::default()
    };
    let (dt, n) = (0.05, 400);
    let (zs, zr) = (6000.0, 4000.0);
    let r = [8000.0, 15000.0];
    let moments: Vec<usize> = (0..10).collect();
    let tp = first_p_times(&homogeneous(), &[zs], &[zr], &r, &params, None).unwrap();
    let run = |lead: f64| {
        let starts = tp.mapv(|t| t - lead);
        compute_with_starts(
            &homogeneous(),
            &[zs],
            &[zr],
            &r,
            &moments,
            Sampling { dt, n },
            Some(starts.view()),
            &params,
        )
    };
    let out = run(MIN_LEAD_PERIODS / fmax).unwrap();
    for (ir, &ri) in r.iter().enumerate() {
        for (ic, name) in COMPONENTS[..10].iter().enumerate() {
            let t0 = out.t0[[0, 0, ir]];
            let want: Vec<f64> = (0..n)
                .map(|k| expected(name, ri, zr - zs, t0 + k as f64 * dt, Smoothing::Band(fmax)))
                .collect();
            let got = out.data.slice(ndarray::s![0, 0, ir, ic, ..]);
            let peak = want.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs()));
            assert!(err < 0.015 * peak, "{name} {ri}: {:.4}", err / peak);
        }
    }
    let err = message(run(0.9 / fmax).unwrap_err());
    assert!(
        err.contains("less than 1 / max_frequency (0.200 s)"),
        "{err}"
    );
}

/// The wavenumber sum repeats the source every 2π/dk; with the automatic
/// step, or a `sample_rate` of the largest source-receiver
/// distance rather than the largest distance, an explosion 10 km below
/// receivers 4 km away keeps its static displacement within 1 % (0.3 %
/// and 0.4 % with a sampling of 40). QSEIS's dk at its sampling of 10
/// (scaled by r / hypot(r, dz), so that only dk changes) leaves it 11 %
/// low.
#[test]
fn deep_sources_under_near_receivers_keep_the_static() {
    let fmax = 5.0;
    let (zs, zr, r) = (10000.0, 0.0, [4000.0]);
    let ex = component_indices(&["ZEX"]).unwrap();
    let run = |sample_rate: Option<f64>| {
        let params = Params {
            isurf: 1,
            sample_rate,
            ..Params::default()
        };
        let tp = first_p_times(&homogeneous(), &[zs], &[zr], &r, &params, None).unwrap();
        let starts = tp.mapv(|t| t - 4.0 / fmax);
        let (dt, n) = (0.25 / fmax, 201);
        let out = compute_with_starts(
            &homogeneous(),
            &[zs],
            &[zr],
            &r,
            &ex,
            Sampling { dt, n },
            Some(starts.view()),
            &params,
        )
        .unwrap();
        let end = out.t0[[0, 0, 0]] + (n - 1) as f64 * dt;
        out.static_[[0, 0, 0, 0]] / expected("ZEX", r[0], zr - zs, end, Smoothing::Band(fmax))
    };
    for ours in [run(None), run(Some(40.0))] {
        assert!((ours - 1.0).abs() < 0.01, "{ours}");
    }
    let qseis_dk = run(Some(10.0 * r[0] / r[0].hypot(zs - zr)));
    assert!(qseis_dk < 0.92, "{qseis_dk}");
}

/// A short window far from the source and long after the origin: a
/// surface receiver 1200 km from a source at 10 km in a half-space, 10 s
/// from 4 periods before P (the Opus review's case). Undoing the damping
/// at its end amplifies the errors of the spectra (about 1e-4 of them,
/// whose largest part, the surface waves, is up to 700 times the P wave
/// here) by `exp(2π |fi| t)`. Damped over the 51.2 s of the band's
/// padding, the moment tensors' peaks were 2.25 times too large at the
/// default `supp_factor` (0.1) and 270 times at 0.03, with as much
/// before P; padded until the amplification is at most 100, still 5 % and
/// 22 % off. Padded until it is at most `MAX_UNDAMPING` (10), both are
/// within 0.1 % of a 450 s window damped by only 0.5 per period (so
/// amplified by 2 at most), and within 0.1 % of each other here; the
/// samples more than two periods before P stay below 0.5 % of the peak.
#[test]
fn far_windows_long_after_the_origin_keep_their_amplitude() {
    let model = homogeneous();
    let (zs, r, dt, n) = (10000.0, [1.2e6], 0.1, 101);
    let moments = component_indices(&["ZDD", "ZDS", "ZSS", "ZEX"]).unwrap();
    let fmax = 0.25 / dt;
    let tp = first_p_times(&model, &[zs], &[0.0], &r, &Params::default(), Some(dt)).unwrap();
    let starts = tp.mapv(|t| t - 4.0 / fmax);
    let run = |supp_factor: f64| {
        let params = Params {
            supp_factor,
            ..Params::default()
        };
        compute_with_starts(
            &model,
            &[zs],
            &[0.0],
            &r,
            &moments,
            Sampling { dt, n },
            Some(starts.view()),
            &params,
        )
        .unwrap()
    };
    let (default, strong) = (run(0.1), run(0.03));
    let quiet = (2.0 / fmax / dt) as usize;
    for ic in 0..moments.len() {
        let a = default.data.slice(ndarray::s![0, 0, 0, ic, ..]);
        let b = strong.data.slice(ndarray::s![0, 0, 0, ic, ..]);
        let peak = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let err = a
            .iter()
            .zip(&b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(err < 0.002 * peak, "{ic}: {:.4}", err / peak);
        for trace in [a, b] {
            let before = trace
                .iter()
                .take(quiet)
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(before < 0.005 * peak, "{ic}: {:.4} before P", before / peak);
        }
    }
}

/// Far from the source in a crust the first arrival is a small head wave,
/// and the surface waves arrive long after a short window: what the FFT
/// wraps around from after its period comes back damped by only
/// `supp_factor`. Padded until the window's end alone, 10 s
/// windows 200 to 1000 km away were 14 % to 3390 % off (the Opus
/// re-check). The period now reaches each trace's settling time: 10 s
/// windows 300 km away match the first 10 s of 300 s ones within 1 % of
/// the largest trace of each source kind.
#[test]
fn short_far_windows_in_a_crust_match_long_ones() {
    let crust = crust();
    let (zs, r, dt) = (8000.0, [3.0e5], 0.5);
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let tp = first_p_times(&crust, &[zs], &[0.0], &r, &Params::default(), Some(dt)).unwrap();
    let starts = tp.mapv(|t| t - 8.0);
    let run = |n| {
        compute_with_starts(
            &crust,
            &[zs],
            &[0.0],
            &r,
            &all,
            Sampling { dt, n },
            Some(starts.view()),
            &Params::default(),
        )
        .unwrap()
    };
    let (short, long) = (run(21), run(601));
    let (mut err, mut peak) = ([0.0_f64; 2], [0.0_f64; 2]);
    for (ic, name) in COMPONENTS.iter().enumerate() {
        let kind = usize::from(name.ends_with('F'));
        let a = short.data.slice(ndarray::s![0, 0, 0, ic, ..]);
        let b = long.data.slice(ndarray::s![0, 0, 0, ic, ..21]);
        for (x, y) in a.iter().zip(&b) {
            err[kind] = err[kind].max((x - y).abs());
            peak[kind] = peak[kind].max(y.abs());
        }
    }
    for kind in 0..2 {
        assert!(
            err[kind] < 0.01 * peak[kind],
            "{kind}: {:.4}",
            err[kind] / peak[kind]
        );
    }
}

/// The automatic wavenumber step follows the windows: whole-space traces
/// 6, 30 and 140 s long (a 1 Hz band at 10 samples per second) keep within
/// 2 % of the closed form (1.63 % at most at every length). A fixed
/// `sample_rate` of 10, the former default, ignores the window:
/// the forces drifted from S on by 15 % at 30 s and 68 % at 140 s (the
/// Opus review; the test checks more than 10 % at 140 s), as the source's
/// periodic images arrived in the windows.
#[test]
fn long_windows_converge() {
    let fmax = 1.0;
    let params = Params {
        isurf: 1,
        max_frequency: Some(fmax),
        ..Params::default()
    };
    for n in [61, 301, 1401] {
        let errors = whole_space_errors(
            &params,
            Smoothing::Band(fmax),
            &[(4000.0, 10000.0)],
            &[3000.0, 8000.0],
            0.1,
            n,
        );
        for (what, err) in errors {
            assert!(err < 0.02, "{n} samples, {what}: {err:.4} of the peak");
        }
    }
    let fixed = Params {
        sample_rate: Some(10.0),
        ..params
    };
    let errors = whole_space_errors(
        &fixed,
        Smoothing::Band(fmax),
        &[(4000.0, 10000.0)],
        &[3000.0, 8000.0],
        0.1,
        1401,
    );
    let worst = errors.iter().map(|(_, e)| *e).fold(0.0, f64::max);
    assert!(worst > 0.1, "a fixed step at 140 s: {worst:.4} of the peak");
}

/// `legacy_qseis` reproduces QSEIS, which has no automatic wavenumber
/// step: without `sample_rate` it takes LEGACY_WAVENUMBER_SAMPLING.
#[test]
fn legacy_runs_default_to_a_fixed_step() {
    let legacy = Params {
        legacy_qseis: true,
        ..Params::default()
    };
    let given = Params {
        sample_rate: Some(LEGACY_WAVENUMBER_SAMPLING),
        ..legacy
    };
    let a = crust_run(&[8000.0, 20000.0], &legacy).unwrap();
    let b = crust_run(&[8000.0, 20000.0], &given).unwrap();
    assert_eq!(a.data, b.data);
}

/// Each depth pair is its own run with its own FFT: a deep source in the
/// same call does not lengthen a shallow pair's period (the Codex review:
/// a source 300 km deep made a shallow pair's period eight times as long).
#[test]
fn each_depth_pair_takes_its_own_frequencies() {
    let model = homogeneous();
    let (r, dt) = ([10000.0], 0.1);
    let run = |depths: &[f64]| {
        let tp = first_p_times(&model, depths, &[0.0], &r, &Params::default(), Some(dt)).unwrap();
        let starts = tp.mapv(|t| t - 1.6);
        compute_with_starts(
            &model,
            depths,
            &[0.0],
            &r,
            &[0, 5],
            Sampling { dt, n: 101 },
            Some(starts.view()),
            &Params::default(),
        )
        .unwrap()
    };
    let (alone, with_deep) = (run(&[5000.0]), run(&[5000.0, 100000.0]));
    assert_eq!(
        alone.data.index_axis(ndarray::Axis(0), 0),
        with_deep.data.index_axis(ndarray::Axis(0), 0)
    );
}

/// The settling time follows the slowest wave: the smallest S velocity,
/// P in a fluid, and in a gradient from a fluid node to a solid one the
/// slowest solid sublayer, whose S velocity is down to `VS_VP_MIN` of its
/// P velocity (the Codex review: 1000 m/s counted where the sublayers
/// reach 100 m/s).
#[test]
fn the_slowest_wave_includes_gradients_from_a_fluid() {
    let inf = f64::INFINITY;
    let q = [inf, inf, inf];
    let layers = Model::new(
        &[0.0, 1000.0, 1000.0],
        &[2000.0, 2000.0, 5000.0],
        &[0.0, 0.0, 2900.0],
        &[1000.0, 1000.0, 2500.0],
        &q,
        &q,
    )
    .unwrap();
    assert_eq!(layers.slowest(), 2000.0);
    let gradient = Model::new(
        &[0.0, 1000.0, 1000.0],
        &[2000.0, 2000.0, 5000.0],
        &[0.0, 1000.0, 2900.0],
        &[1000.0, 1000.0, 2500.0],
        &q,
        &q,
    )
    .unwrap();
    assert!((gradient.slowest() - 100.0).abs() < 1e-9);
}

/// QSEIS's differential transforms (`sw_algorithm`) are refused unless
/// `legacy_qseis`: near the source they are off by factors, and at
/// regional distances forces by tens of percent, in QSEIS too
/// (PORTING.md).
#[test]
fn differential_transforms_need_legacy() {
    let transforms = Params {
        sw_algorithm: 1,
        ..Params::default()
    };
    let err = crust_run(&[8000.0], &transforms).unwrap_err();
    assert!(message(err).contains("needs legacy_qseis"));
    let legacy = Params {
        legacy_qseis: true,
        ..transforms
    };
    assert!(crust_run(&[8000.0], &legacy).is_ok());
}

/// The automatic wavenumber step follows the windows' end, so long, late
/// windows need many wavenumbers: runs past MAX_WAVENUMBERS per frequency
/// or MAX_WORK are refused before any is computed.
#[test]
fn long_late_windows_are_bounded() {
    let narrow = Params {
        slw: [0.0, 0.0, 4e-4, 5e-4],
        ..Params::default()
    };
    let run = |n, distances: &[f64]| {
        compute(
            &homogeneous(),
            &[1000.0],
            &[0.0],
            distances,
            &[0],
            Sampling { dt: 0.01, n },
            &narrow,
        )
    };
    // 10000 s: 6.2 million wavenumbers at 50 Hz
    let long = run(1_000_001, &[1e4, 2e4]);
    assert!(
        matches!(&long, Err(QseisError::Limit(e)) if e.name.contains("per frequency")),
        "{long:?}"
    );
    // 1000 s: up to 740 000 wavenumbers at 65 536 frequencies
    let work = run(100_001, &[5e3, 1e4, 1.5e4, 2e4]);
    assert!(
        matches!(&work, Err(QseisError::Limit(e)) if e.name.contains("work of a run")),
        "{work:?}"
    );
}

/// The spectra of a source and receiver depth and distances in the layers
/// `rows` (top, vp, vs, density, qp, qs), up to `top` Hz every `df` Hz; the
/// sum over wavenumbers ends where the waves decay below `crossing` on the
/// way.
fn spectra(
    rows: &[[f64; 6]],
    (zs, zr, r): (f64, f64, &[f64]),
    (top, df): (f64, f64),
    crossing: f64,
) -> Vec<Vec<realfft::num_complex::Complex64>> {
    let [t, vp, vs, ro, qp, qs] = [0, 1, 2, 3, 4, 5].map(|i| {
        let column: Vec<f64> = rows.iter().map(|row| row[i]).collect();
        column
    });
    let model = Model::from_layers(&t, &vp, &vs, &ro, &qp, &qs).unwrap();
    let params = Params::default();
    let t0 = vec![0.0; r.len()];
    let period = 1.0 / df;
    let s =
        model::Structure::new(&model, zs, zr, r, &t0, period, 0.5 / top, true, &params).unwrap();
    let nf = (top / df) as usize + 1;
    let freq = wvint::Frequencies {
        nf,
        nt: nf,
        df,
        fi: params.supp_factor.ln() * df / std::f64::consts::TAU,
        image_time: 2.0 * period,
        full_wave: true,
        crossing,
    };
    wvint::integrate(&s, r, &freq, &params).unwrap().spectrum
}

/// 30 m of soft ground on a crust, and on a half-space.
const SOFT_CRUST: [[f64; 6]; 4] = [
    [0.0, 1500.0, 250.0, 1900.0, 60.0, 30.0],
    [30.0, 4500.0, 2600.0, 2400.0, 200.0, 100.0],
    [2000.0, 5800.0, 3350.0, 2650.0, 400.0, 200.0],
    [20000.0, 6800.0, 3900.0, 2900.0, 800.0, 400.0],
];
const SOFT_HALF_SPACE: [[f64; 6]; 2] = [
    [0.0, 1500.0, 250.0, 1900.0, 60.0, 30.0],
    [30.0, 6000.0, 3500.0, 2700.0, 600.0, 300.0],
];

/// The sum over wavenumbers that ends where no wave crosses from source to
/// receiver is the sum to the slowest layer, within 1 % of the largest
/// component of each distance and source kind at every frequency (observed
/// 0.7 % at zero frequency, 0.06 % above). An end found at the highest frequency
/// and scaled down lost up to 27 % of a band in the last cases.
#[test]
fn the_sum_ends_where_no_wave_crosses() {
    let slow_top = [
        [0.0, 3000.0, 1500.0, 2300.0, 300.0, 150.0],
        [3000.0, 6000.0, 3500.0, 2700.0, 600.0, 300.0],
    ];
    let near = [1e3, 3e3, 1e4];
    type Case<'a> = (&'a [[f64; 6]], (f64, f64, &'a [f64]), (f64, f64));
    let cases: [Case; 6] = [
        (&SOFT_CRUST, (500.0, 0.0, &near), (20.0, 0.1)),
        (&SOFT_CRUST, (5000.0, 0.0, &near), (20.0, 0.1)),
        (&SOFT_CRUST, (500.0, 0.0, &near), (0.5, 0.01)),
        (&slow_top, (3200.0, 0.0, &[9e3]), (20.0, 0.05)),
        (&slow_top, (500.0, 0.0, &near), (2.0, 0.02)),
        (&SOFT_HALF_SPACE, (2100.0, 2000.0, &[3e3]), (5.0, 0.05)),
    ];
    for (rows, geometry, band) in cases {
        let cut = spectra(rows, geometry, band, wvint::CROSSING);
        let whole = spectra(rows, geometry, band, 0.0);
        assert_ne!(cut, whole);
        let nr = geometry.2.len();
        for (ir, lf) in (0..nr).flat_map(|ir| (0..whole[0].len()).map(move |lf| (ir, lf))) {
            // (sources 0 to 3 are moment tensors, the others forces)
            for sources in [0..4, 4..kernel::N_SOURCES] {
                let (mut peak, mut err) = (0.0f64, 0.0f64);
                for t in sources.flat_map(|j| (0..3).map(move |i| (j * 3 + i) * nr + ir)) {
                    peak = peak.max(whole[t][lf].norm());
                    err = err.max((cut[t][lf] - whole[t][lf]).norm());
                }
                let at = (geometry, ir, lf, err / peak);
                assert!(err < 0.01 * peak, "{at:?}");
            }
        }
    }
}

/// Nothing decays on the way from a source inside the soft layer, so its
/// sum goes to the slowest layer's wavenumbers.
#[test]
fn a_source_in_soft_ground_keeps_every_wavenumber() {
    let run = |crossing| {
        spectra(
            &SOFT_CRUST,
            (15.0, 0.0, &[1e3, 1e4]),
            (20.0, 0.25),
            crossing,
        )
    };
    assert_eq!(run(wvint::CROSSING), run(0.0));
}

/// A trace is the same to the bit with and without nearer distances in the
/// run: each has its own taper and its own end of the sum.
#[test]
fn a_trace_does_not_depend_on_nearer_distances() {
    let depths = [(5000.0, 5000.0), (8000.0, 0.0)];
    let (all, far) = ([1e3, 5e3, 2e4, 5e4], [2e4, 5e4]);
    let components: Vec<usize> = (0..15).collect();
    for (zs, zr) in depths {
        let run = |r: &[f64]| {
            let sampling = Sampling { dt: 0.2, n: 201 };
            let params = Params {
                t_start: -4.0,
                ..Params::default()
            };
            compute(&crust(), &[zs], &[zr], r, &components, sampling, &params)
                .unwrap()
                .data
        };
        let (with, without) = (run(&all), run(&far));
        let same = with.slice(ndarray::s![.., .., 2.., .., ..]) == without;
        assert!(same, "{zs} {zr}");
    }
}

/// The layers that no wave reaches in a window are left out of a run. A
/// reflection that arrives keeps its layer whatever the other distances:
/// the time of one between two rays is never taken too late.
#[test]
fn a_window_keeps_the_layers_whose_reflections_arrive() {
    let model = Model::from_layers(
        &[0.0, 30000.0],
        &[6000.0, 6700.0],
        &[3500.0, 3800.0],
        &[2700.0, 2900.0],
        &[600.0, 800.0],
        &[300.0, 400.0],
    )
    .unwrap();
    let layers = |r: &[f64], legacy_qseis| {
        let t0: Vec<f64> = r.iter().map(|r| r / 6000.0 - 3.2).collect();
        let params = Params {
            legacy_qseis,
            ..Params::default()
        };
        model::Structure::new(&model, 5e3, 5e3, r, &t0, 5.2, 0.2, true, &params)
            .unwrap()
            .lp
    };
    // 100 km away the reflection arrives 0.03 s before the window's end, at
    // 97 km 0.02 s after it, and rings into it. (The source's depth divides
    // the upper layer.)
    for (far, legacy) in [(1e5, [3, 2]), (9.7e4, [2, 2])] {
        let (one, two) = ([far], [9e4, far]);
        assert_eq!([layers(&one, false), layers(&two, false)], [3, 3]);
        assert_eq!([layers(&one, true), layers(&two, true)], legacy);
    }
}
