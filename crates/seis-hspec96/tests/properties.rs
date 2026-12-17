//! Properties of `compute` that need no oracle: invariance to splitting a
//! layer, thread-count determinism, boundary conditions far away, and the
//! refusal of bad requests.

use proptest::prelude::*;
use seis_hspec96::{Boundary, Component, Error, Model, Params, Request, compute};

fn crust() -> Model {
    Model {
        top: vec![0.0, 2000.0, 20000.0],
        vp: vec![4500.0, 6000.0, 7800.0],
        vs: vec![2600.0, 3460.0, 4400.0],
        density: vec![2400.0, 2700.0, 3300.0],
        qp: vec![200.0, 600.0, f64::INFINITY],
        qs: vec![100.0, 300.0, f64::INFINITY],
    }
}

/// `model` with layer `i` split at `depth` (strictly inside it).
fn split(model: &Model, i: usize, depth: f64) -> Model {
    let mut m = model.clone();
    m.top.insert(i + 1, depth);
    for col in [&mut m.vp, &mut m.vs, &mut m.density, &mut m.qp, &mut m.qs] {
        col.insert(i + 1, col[i]);
    }
    m
}

const SOURCES: [f64; 2] = [1000.0, 8000.0];
const RECEIVERS: [f64; 2] = [0.0, 5000.0];
const DISTANCES: [f64; 2] = [3000.0, 12000.0];

fn run(model: &Model, params: &Params) -> seis_hspec96::Output {
    let req = Request {
        source_depths: &SOURCES,
        receiver_depths: &RECEIVERS,
        distances: &DISTANCES,
        dt: 0.1,
        n: 100,
        components: &Component::ALL,
    };
    compute(model, &req, params).unwrap()
}

fn assert_close(a: &[f64], b: &[f64], tol: f64) {
    let peak = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let diff = a
        .iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(diff <= tol * peak, "difference {diff:e}, peak {peak:e}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    /// A layer boundary between identical layers changes nothing (it only
    /// adds a propagator of zero contrast), with every source and receiver
    /// layer case and the free surface.
    #[test]
    fn splitting_a_layer_changes_nothing(i in 0usize..3, f in 0.05f64..0.95) {
        let model = crust();
        let (top, bottom) = (model.top[i], if i < 2 { model.top[i + 1] } else { 30000.0 });
        let other = split(&model, i, top + f * (bottom - top));
        let params = Params { max_frequency: Some(3.0), ..Params::default() };
        let (a, b) = (run(&model, &params), run(&other, &params));
        prop_assert_eq!(a.xleng, b.xleng);
        assert_close(&a.data, &b.data, 1e-8);
        assert_close(&a.static_, &b.static_, 1e-8);
    }
}

#[test]
fn thread_count_does_not_change_results() {
    let params = Params {
        causal_q: false,
        ..Params::default()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| run(&crust(), &params));
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| run(&crust(), &params));
    assert_eq!(one.data, four.data);
    assert_eq!(one.static_, four.static_);
    assert_eq!(one.t0, four.t0);
}

/// A boundary far below the receivers changes the traces only after its
/// reflection can arrive.
#[test]
fn far_bottom_boundaries_act_late() {
    let model = Model {
        top: vec![0.0, 60000.0],
        vp: vec![6000.0, 6000.0],
        vs: vec![3464.0, 3464.0],
        density: vec![2700.0, 2700.0],
        qp: vec![f64::INFINITY; 2],
        qs: vec![f64::INFINITY; 2],
    };
    let comps = [Component::Rdd, Component::Rss, Component::Thf];
    let req = Request {
        source_depths: &[10000.0],
        receiver_depths: &[10000.0],
        distances: &[10000.0],
        dt: 0.05,
        n: 256,
        components: &comps,
    };
    let base = Params {
        top_boundary: Boundary::Halfspace,
        reduction_velocity: Some(f64::INFINITY),
        time_shift: Some(0.5),
        xleng: Some(400000.0),
        ..Params::default()
    };
    let half = compute(&model, &req, &base).unwrap();
    // the P reflection from 60 km arrives after hypot(10, 100) / 6 = 16.75 s,
    // beyond the window; the band-limited onset rings a little earlier
    for bottom in [Boundary::Rigid, Boundary::Free] {
        let other = Params {
            bottom_boundary: bottom,
            ..base.clone()
        };
        let out = compute(&model, &req, &other).unwrap();
        for c in 0..comps.len() {
            let early = c * 256..c * 256 + 200;
            // (the correction of the aliased static uses the last sample,
            // which the reflection reaches)
            assert_close(&half.data[early.clone()], &out.data[early], 1e-2);
        }
    }
}

#[test]
fn attenuation_and_band_change_the_traces() {
    let causal = run(&crust(), &Params::default());
    let acausal = run(
        &crust(),
        &Params {
            causal_q: false,
            ..Params::default()
        },
    );
    let band = run(
        &crust(),
        &Params {
            max_frequency: Some(1.0),
            reference_frequency: 2.0,
            ..Params::default()
        },
    );
    assert!(causal.data.iter().all(|v| v.is_finite()));
    assert_ne!(causal.data, acausal.data);
    // the highest frequency of the FFT grid at or below the one requested
    assert_eq!(band.max_frequency, 12.0 / 12.8);
    assert_ne!(causal.data, band.data);
    // with no reduction velocity each trace starts 5 % of its length
    // before its first P arrival
    // (the direct P wave in the top layer)
    let first = causal.t0[0] + 0.05 * 99.0 * 0.1;
    assert!((first - 3000.0f64.hypot(1000.0) / 4500.0).abs() < 1e-9);
}

#[test]
fn bad_requests_are_refused() {
    let model = crust();
    let good = Request {
        source_depths: &[1000.0],
        receiver_depths: &[0.0],
        distances: &[3000.0],
        dt: 0.1,
        n: 64,
        components: &[Component::Zss],
    };
    let params = Params::default();
    let refuse = |req: &Request, p: &Params, m: &Model, what: &str| match compute(m, req, p) {
        Err(Error::Input(msg)) | Err(Error::Model(msg)) => {
            assert!(msg.contains(what), "{msg:?} lacks {what:?}")
        }
        Ok(_) => panic!("accepted: {what}"),
    };
    refuse(
        &Request {
            distances: &[],
            ..good.clone()
        },
        &params,
        &model,
        "must not be empty",
    );
    refuse(
        &Request {
            source_depths: &[-1.0],
            ..good.clone()
        },
        &params,
        &model,
        "not above the model top",
    );
    refuse(
        &Request {
            distances: &[f64::NAN],
            ..good.clone()
        },
        &params,
        &model,
        "distances must be finite",
    );
    refuse(
        &Request {
            dt: 0.0,
            ..good.clone()
        },
        &params,
        &model,
        "dt must be finite",
    );
    refuse(
        &Request {
            n: 1,
            ..good.clone()
        },
        &params,
        &model,
        "samples",
    );
    refuse(
        &Request {
            components: &[],
            ..good.clone()
        },
        &params,
        &model,
        "no components",
    );
    let many = vec![1000.0; 3000];
    refuse(
        &Request {
            source_depths: &many,
            receiver_depths: &many,
            n: 512,
            ..good.clone()
        },
        &params,
        &model,
        "too large",
    );
    let slow = Model {
        vp: vec![200.0, 6000.0, 7800.0],
        vs: vec![101.0, 3460.0, 4400.0],
        ..crust()
    };
    let long = Request {
        distances: &[1.0e6],
        dt: 0.01,
        n: 4096,
        ..good.clone()
    };
    refuse(&long, &params, &slow, "wavenumber evaluations");
    refuse(
        &good,
        &Params {
            alp: 11.0,
            ..Params::default()
        },
        &model,
        "alp must be at most",
    );
    // depths are in the model's frame
    let raised = Model {
        top: vec![-500.0, 2000.0, 20000.0],
        ..crust()
    };
    let at_top = Request {
        receiver_depths: &[-500.0],
        ..good.clone()
    };
    assert!(compute(&raised, &at_top, &params).is_ok());
    refuse(&at_top, &params, &model, "not above the model top");
}
