//! The whole inversion on synthetic data of known truth.

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, Array3, Array5, ArrayView5, s};
use seis_isola::{Arrays, Elementary, Inputs, IsolaError, Kind, Mode, Motion, Params, Result, run};

const NS: usize = 4;
const N: usize = 256;
const SR: f64 = 5.0;

/// Element seismograms (velocity) of `np` trial sources.
fn elements(np: usize) -> Array5<f64> {
    Array5::from_shape_fn((np, NS, 3, 6, N), |(p, s, c, j, t)| {
        let x = t as f64 - 30.0 - 4.0 * s as f64 - 3.0 * j as f64 - 2.0 * p as f64;
        let f = 0.11 + 0.023 * c as f64 + 0.017 * j as f64 + 0.013 * s as f64 + 0.05 * p as f64;
        let amp = (1.0 + 0.2 * j as f64) * (1.0 + 0.4 * ((p * (j + 1) + s) % 3) as f64);
        (-(x * x) / 90.0).exp() * (f * x).sin() * amp
    })
}

/// The records of tensor `m` at trial source `p`, shifted by `tau`
/// samples, plus `noise` times a deterministic disturbance.
fn records(g: &Array5<f64>, p: usize, m: [f64; 6], tau: usize, noise: f64) -> Array3<f64> {
    Array3::from_shape_fn((NS, 3, N), |(s, c, t)| {
        let clean = if t >= tau {
            (0..6).map(|j| m[j] * g[[p, s, c, j, t - tau]]).sum::<f64>()
        } else {
            0.0
        };
        clean + noise * (t as f64 * 0.21 + (s * 13 + c * 5) as f64).sin()
    })
}

struct Setup {
    data: Array3<f64>,
    weights: Array2<f64>,
    fmin: Array1<f64>,
    fmax: Array1<f64>,
    distance: Array1<f64>,
    noise: Array3<f64>,
}

impl Setup {
    fn new(data: Array3<f64>) -> Self {
        let mut weights = Array2::from_elem((NS, 3), 1.0);
        weights[[3, 1]] = 0.0;
        weights[[2, 0]] = 0.5;
        Self {
            data,
            weights,
            fmin: Array1::from_vec(vec![0.02, 0.0, 0.03, 0.02]),
            fmax: Array1::from_vec(vec![0.4, 0.5, 0.35, f64::INFINITY]),
            distance: Array1::from_vec(vec![1.0, 9.0, 3.0, 2.0]),
            noise: Array3::from_shape_fn((NS, 3, 200), |(s, c, t)| {
                ((t * 11 + s * 3 + c * 7) as f64 * 0.61).sin() * 0.05
            }),
        }
    }

    fn inputs(&self) -> Inputs<'_> {
        Inputs {
            data: self.data.view(),
            weights: self.weights.view(),
            freq_min: self.fmin.view(),
            freq_max: self.fmax.view(),
            distance: self.distance.view(),
            noise: Some(self.noise.view()),
            sampling_rate: SR,
        }
    }
}

fn params() -> Params {
    Params {
        mode: Mode::Full,
        time_shift: [0.0, 2.0],
        n_samples: 200,
        n_bootstrap: 5,
        seed: 11,
        ..Params::default()
    }
}

const TRUTH: [f64; 6] = [0.4, -0.7, 0.3, 0.9, -0.2, 0.5];

#[test]
fn recovers_the_truth() {
    let g = elements(5);
    for mode in [Mode::Full, Mode::Deviatoric] {
        let mut truth = TRUTH;
        if mode == Mode::Deviatoric {
            // remove the isotropic part
            let iso = (truth[0] + truth[1] + truth[2]) / 3.0;
            for v in &mut truth[..3] {
                *v -= iso;
            }
        }
        let setup = Setup::new(records(&g, 3, truth, 6, 0.0));
        let p = Params { mode, ..params() };
        let out = run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap();
        assert_eq!(out.best_point, 3);
        assert_abs_diff_eq!(out.shifts[out.best_shift], 6.0 / SR, epsilon = 1e-12);
        for k in 0..6 {
            assert_abs_diff_eq!(out.tensor[[3, out.best_shift, k]], truth[k], epsilon = 1e-6);
        }
        assert!(out.variance_reduction[[3, out.best_shift]] > 1.0 - 1e-9);
        assert!(out.condition_number[[3, out.best_shift]] >= 1.0);
        // the synthetic is the processed data
        for (x, y) in out.synthetic.iter().zip(out.data.iter()) {
            assert_abs_diff_eq!(x, y, epsilon = 1e-9);
        }
        assert_eq!(out.samples.tensor.len(), 200);
        // every replicate finds the truth
        assert_eq!(out.bootstrap.point, vec![3; 5]);
        assert_eq!(out.bootstrap.shift, vec![out.best_shift; 5]);
        for m in &out.bootstrap.tensor {
            for k in 0..6 {
                assert_abs_diff_eq!(m[k], truth[k], epsilon = 1e-5);
            }
        }
        let total: f64 = out.probability.iter().sum();
        assert_abs_diff_eq!(total, 1.0, epsilon = 1e-9);
    }
}

#[test]
fn legacy_gram_is_exact_inside_the_window() {
    // unfiltered displacement pulses well inside the window: the unshifted
    // Gram matrix is every shift's
    let g = elements(3);
    let setup = Setup::new(records(&g, 1, TRUTH, 4, 0.01));
    let open = Array1::from_elem(NS, f64::INFINITY);
    let zero = Array1::zeros(NS);
    let inp = Inputs {
        freq_min: zero.view(),
        freq_max: open.view(),
        ..setup.inputs()
    };
    let p = Params {
        motion: Motion::Displacement,
        ..params()
    };
    let exact = run(&inp, &mut Arrays(g.view()), &p).unwrap();
    let legacy = run(
        &inp,
        &mut Arrays(g.view()),
        &Params {
            legacy_isola: true,
            ..p
        },
    )
    .unwrap();
    assert_eq!(exact.best_point, 1);
    assert_eq!(legacy.best_point, 1);
    for (x, y) in exact.tensor.iter().zip(legacy.tensor.iter()) {
        assert_abs_diff_eq!(x, y, epsilon = 1e-9);
    }
}

#[test]
fn double_couple_and_fixed() {
    let g = elements(3);
    let dc = seis_core::tensor::tensor_from_plane(120.0, 40.0, -70.0, 1.5);
    let setup = Setup::new(records(&g, 1, dc, 4, 0.0));
    for mode in [Mode::DoubleCouple, Mode::Fixed] {
        let p = Params {
            mode,
            mechanism: (mode == Mode::Fixed).then_some([120.0, 40.0, -70.0]),
            ..params()
        };
        let out = run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap();
        assert_eq!(out.best_point, 1);
        for k in 0..6 {
            assert_abs_diff_eq!(out.tensor[[1, out.best_shift, k]], dc[k], epsilon = 1e-6);
        }
        assert!(out.samples.tensor.is_empty());
        assert!(out.probability.iter().all(|v| v.is_nan()));
        assert_eq!(
            out.constrained[[1, out.best_shift]],
            mode == Mode::DoubleCouple
        );
    }
}

#[test]
fn covariances() {
    let g = elements(3);
    let setup = Setup::new(records(&g, 2, TRUTH, 5, 0.02));
    for kind in [
        Kind::Exponential,
        Kind::Toeplitz,
        Kind::Nonstationary,
        Kind::Noise,
    ] {
        let p = Params {
            covariance: kind,
            covariance_iterations: 2,
            correlation_time: Some(4.0),
            moving_window: Some(20.0),
            ..params()
        };
        let out = run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap();
        assert_eq!(out.best_point, 2, "{kind:?}");
        // ISOLA's correlation may pick a neighbouring shift with Cd
        for k in 0..6 {
            assert_abs_diff_eq!(out.tensor[[2, 5, k]], TRUTH[k], epsilon = 0.05);
        }
        assert_eq!(out.samples.tensor.len(), 200);
    }
}

/// Elementary seismograms in chunks of two trial sources.
struct Chunked(Array5<f64>);

impl Elementary for Chunked {
    fn n_points(&self) -> usize {
        self.0.shape()[0]
    }
    fn chunk_points(&self) -> usize {
        2
    }
    fn chunk(
        &mut self,
        start: usize,
        stop: usize,
        f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> Result<()> + Send),
    ) -> Result<()> {
        let owned = self.0.slice(s![start..stop, .., .., .., ..]).to_owned();
        f(owned.view())
    }
}

#[test]
fn chunks_and_threads_change_nothing() {
    let g = elements(5);
    let setup = Setup::new(records(&g, 4, TRUTH, 3, 0.05));
    let p = params();
    // NaN compares equal in the debug text
    let text = |o: &seis_isola::Output| format!("{o:?}");
    let whole = run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap();
    let chunked = run(&setup.inputs(), &mut Chunked(g.clone()), &p).unwrap();
    assert_eq!(text(&whole), text(&chunked));
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let single = one.install(|| run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap());
    assert_eq!(text(&whole), text(&single));
    // other seeds, other draws
    let other = run(
        &setup.inputs(),
        &mut Arrays(g.view()),
        &Params { seed: 12, ..p },
    )
    .unwrap();
    assert_ne!(whole.samples, other.samples);
}

#[test]
fn data_variance() {
    let g = elements(2);
    let setup = Setup::new(records(&g, 0, TRUTH, 3, 0.05));
    let of = |data_variance| {
        let p = Params {
            data_variance,
            n_samples: 20_000,
            ..params()
        };
        run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap()
    };
    // that of the farthest used station by default
    let base = of(None);
    let peak = (0..3)
        .filter(|&c| setup.weights[[1, c]] > 0.0)
        .flat_map(|c| base.data.slice(s![1, c, ..]).to_vec())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert_eq!(format!("{base:?}"), format!("{:?}", of(Some(peak * peak))));
    // the posterior widens with the variance
    let spread = |o: &seis_isola::Output| {
        let at: Vec<f64> = o.samples.tensor.iter().map(|m| m[0]).collect();
        let mean = at.iter().sum::<f64>() / at.len() as f64;
        at.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
    };
    assert!(spread(&of(Some(1e6))) > spread(&base));
}

fn invalid(inp: &Inputs<'_>, g: &Array5<f64>, p: &Params) -> String {
    match run(inp, &mut Arrays(g.view()), p) {
        Err(IsolaError::Invalid(m)) => m,
        other => panic!("{other:?}"),
    }
}

#[test]
fn rejects_bad_inputs() {
    let g = elements(2);
    let setup = Setup::new(records(&g, 0, TRUTH, 3, 0.0));
    let p = params();
    let inp = setup.inputs();
    // shapes and values
    let short = Array3::<f64>::zeros((NS, 3, 1));
    assert!(
        invalid(
            &Inputs {
                data: short.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("data must be")
    );
    let mut nan = setup.data.clone();
    nan[[0, 0, 0]] = f64::NAN;
    assert!(
        invalid(
            &Inputs {
                data: nan.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("finite")
    );
    let w = Array2::from_elem((NS, 2), 1.0);
    assert!(
        invalid(
            &Inputs {
                weights: w.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("weights")
    );
    let w = Array2::from_elem((NS, 3), -1.0);
    assert!(
        invalid(
            &Inputs {
                weights: w.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("non-negative")
    );
    let zero = Array2::zeros((NS, 3));
    assert!(
        invalid(
            &Inputs {
                weights: zero.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("signal")
    );
    let f = Array1::from_vec(vec![0.1]);
    assert!(
        invalid(
            &Inputs {
                freq_min: f.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("freqmin")
    );
    let f = Array1::from_vec(vec![1.0; NS]);
    assert!(
        invalid(
            &Inputs {
                freq_max: f.view(),
                freq_min: f.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("freqmin")
    );
    let d = Array1::from_vec(vec![-1.0; NS]);
    assert!(
        invalid(
            &Inputs {
                distance: d.view(),
                ..inp
            },
            &g,
            &p
        )
        .contains("distance")
    );
    assert!(
        invalid(
            &Inputs {
                sampling_rate: 0.0,
                ..inp
            },
            &g,
            &p
        )
        .contains("sampling_rate")
    );
    let z = Array3::<f64>::zeros((NS, 3, 1));
    let noise = Params {
        covariance: Kind::Noise,
        ..params()
    };
    assert!(
        invalid(
            &Inputs {
                noise: Some(z.view()),
                ..inp
            },
            &g,
            &noise
        )
        .contains("noise")
    );
    assert!(invalid(&Inputs { noise: None, ..inp }, &g, &noise).contains("noise records"));
    // parameters
    let bad = |q: Params| invalid(&inp, &g, &q);
    assert!(
        bad(Params {
            mode: Mode::Fixed,
            ..params()
        })
        .contains("needs one")
    );
    assert!(
        bad(Params {
            mode: Mode::Fixed,
            mechanism: Some([0.0, f64::NAN, 0.0]),
            ..params()
        })
        .contains("needs one")
    );
    assert!(
        bad(Params {
            mechanism: Some([0.0, 90.0, 0.0]),
            ..params()
        })
        .contains("no effect")
    );
    assert!(
        bad(Params {
            data_variance: Some(0.0),
            ..params()
        })
        .contains("data_variance")
    );
    assert!(
        bad(Params {
            correlation_time: Some(f64::NAN),
            ..params()
        })
        .contains("correlation_time")
    );
    assert!(
        bad(Params {
            regularization: -1.0,
            ..params()
        })
        .contains("regularization")
    );
    assert!(
        bad(Params {
            covariance: Kind::Toeplitz,
            covariance_iterations: 0,
            ..params()
        })
        .contains("covariance_iterations")
    );
    for time_shift in [[0.0, -1.0], [f64::NAN, 2.0], [0.0, f64::INFINITY]] {
        assert!(
            bad(Params {
                time_shift,
                ..params()
            })
            .contains("in order")
        );
    }
    assert!(
        bad(Params {
            time_shift_step: Some(0.0),
            ..params()
        })
        .contains("step")
    );
    assert!(
        bad(Params {
            time_shift: [0.0, 1e6],
            ..params()
        })
        .contains("shorter")
    );
    // trial sources
    let none = Array5::<f64>::zeros((0, NS, 3, 6, N));
    assert!(invalid(&inp, &none, &p).contains("no trial"));
    let wrong = Array5::<f64>::zeros((1, NS, 3, 6, N - 1));
    assert!(invalid(&inp, &wrong, &p).contains("shape"));
    let flat = Array5::<f64>::zeros((2, NS, 3, 6, N));
    assert!(invalid(&inp, &flat, &p).contains("no trial source"));
}

#[test]
fn limits() {
    let g = elements(1);
    let setup = Setup::new(records(&g, 0, TRUTH, 3, 0.0));
    // replicates times trial sources, before any is computed
    let p = Params {
        n_bootstrap: 100_000,
        ..params()
    };
    assert!(matches!(
        run(&setup.inputs(), &mut Many, &p),
        Err(IsolaError::TooLarge(_))
    ));
    assert!(
        run(
            &setup.inputs(),
            &mut Arrays(g.view()),
            &Params {
                n_samples: usize::MAX,
                ..params()
            }
        )
        .is_err()
    );
}

/// More trial sources than anybody computes.
struct Many;

impl Elementary for Many {
    fn n_points(&self) -> usize {
        1_000_000
    }
    fn chunk_points(&self) -> usize {
        1
    }
    fn chunk(
        &mut self,
        _start: usize,
        _stop: usize,
        _f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> Result<()> + Send),
    ) -> Result<()> {
        unreachable!()
    }
}

/// Delivers the wrong number of trial sources.
struct Liar(Array5<f64>, usize);

impl Elementary for Liar {
    fn n_points(&self) -> usize {
        self.0.shape()[0]
    }
    fn chunk_points(&self) -> usize {
        self.1
    }
    fn chunk(
        &mut self,
        _start: usize,
        _stop: usize,
        f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> Result<()> + Send),
    ) -> Result<()> {
        f(self.0.view())
    }
}

#[test]
fn rejects_wrong_chunks() {
    let g = elements(3);
    let setup = Setup::new(records(&g, 0, TRUTH, 3, 0.0));
    let msg = |e: Result<seis_isola::Output>| match e {
        Err(IsolaError::Invalid(m)) => m,
        other => panic!("{other:?}"),
    };
    assert!(msg(run(&setup.inputs(), &mut Liar(g.clone(), 2), &params())).contains("chunk"));
    // whole chunks are right, but the best source comes back as three
    assert!(msg(run(&setup.inputs(), &mut Liar(g.clone(), 3), &params())).contains("asked for"));
}

#[test]
fn nearly_empty_windows_have_no_solution() {
    // shifts to the end of the records: past the pulses the window holds
    // nothing (or fewer samples than coefficients); those cells have no
    // solution and no posterior weight
    let g = elements(2);
    let setup = Setup::new(records(&g, 1, TRUTH, 4, 0.01));
    let p = Params {
        time_shift: [-((N - 2) as f64) / SR, (N - 1) as f64 / SR],
        n_bootstrap: 0,
        ..params()
    };
    let out = run(&setup.inputs(), &mut Arrays(g.view()), &p).unwrap();
    assert_eq!(out.best_point, 1);
    assert_abs_diff_eq!(out.shifts[out.best_shift], 4.0 / SR, epsilon = 1e-12);
    let last = out.shifts.len() - 1;
    for point in 0..2 {
        for t in [0, last] {
            assert!(out.correlation[[point, t]].is_nan(), "{point} {t}");
            assert_eq!(out.probability[[point, t]], 0.0);
        }
    }
    let total: f64 = out.probability.iter().sum();
    assert_abs_diff_eq!(total, 1.0, epsilon = 1e-9);
    // the posterior stays where the window holds the pulses (before
    // MIN_WINDOW_ENERGY, a one-sample window took 0.9995 of it)
    let inside: f64 = out
        .probability
        .indexed_iter()
        .filter(|((_, t), _)| out.shifts[*t].abs() < (N / 4) as f64 / SR)
        .map(|(_, v)| v)
        .sum();
    assert!(inside > 0.999, "{inside}");
}
