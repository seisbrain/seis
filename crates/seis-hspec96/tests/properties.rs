//! Properties of `compute` that need no oracle: invariance to splitting a
//! layer, thread-count determinism, boundary conditions far away, and the
//! refusal of bad requests.

use proptest::prelude::*;
use seis_hspec96::{Boundary, Component, Error, Model, Params, Request, compute};
use seis_testsupport::on_threads;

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

/// The source spacing of most tests here: shorter than the automatic one
/// (about 1600 km for these windows, padded to 128 periods of the band),
/// which the properties do not need and which costs ten times as much.
const XLENG: Option<f64> = Some(400000.0);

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
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "non-finite values"
    );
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
        let params = Params { max_frequency: Some(1.5), xleng: XLENG, ..Params::default() };
        let (a, b) = (run(&model, &params), run(&other, &params));
        // (rounding over the FFT padded to 102.4 s: up to 1.4e-6 of the
        // peak in the saved cases, under 1e-8 unpadded)
        assert_close(&a.data, &b.data, 1e-5);
        assert_close(&a.static_, &b.static_, 1e-5);
    }
}

/// The automatic `xleng` follows from first arrivals, which a boundary
/// between identical layers does not change; the traces then agree within
/// rounding (largest in the static: the near-static frequencies sum
/// wavenumber rings over 1600 km, 1.3e-6 of the peak).
#[test]
fn splitting_a_layer_keeps_the_automatic_xleng() {
    let model = crust();
    let other = split(&model, 1, 9000.0);
    let req = Request {
        source_depths: &[8000.0],
        receiver_depths: &[0.0],
        distances: &[12000.0],
        dt: 0.1,
        n: 100,
        components: &[Component::Zss, Component::Thf],
    };
    let params = Params {
        max_frequency: Some(1.5),
        ..Params::default()
    };
    let a = compute(&model, &req, &params).unwrap();
    let b = compute(&other, &req, &params).unwrap();
    assert_eq!(a.xleng, b.xleng);
    assert_close(&a.data, &b.data, 1e-5);
    assert_close(&a.static_, &b.static_, 1e-5);
}

#[test]
fn thread_count_does_not_change_results() {
    let params = Params {
        causal_q: false,
        xleng: XLENG,
        ..Params::default()
    };
    let one = on_threads(1, || run(&crust(), &params));
    let four = on_threads(4, || run(&crust(), &params));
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
        vred: Some(f64::INFINITY),
        lead: Some(0.0),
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
            // (the correction of the aliased static is read at 19.15 s,
            // halfway into the padding, after the reflection)
            assert_close(&half.data[early.clone()], &out.data[early], 2e-2);
        }
    }
}

#[test]
fn attenuation_and_band_change_the_traces() {
    let base = Params {
        xleng: XLENG,
        ..Params::default()
    };
    let causal = run(&crust(), &base);
    let acausal = run(
        &crust(),
        &Params {
            causal_q: false,
            ..base.clone()
        },
    );
    let band = run(
        &crust(),
        &Params {
            max_frequency: Some(1.0),
            reference_frequency: 2.0,
            ..base
        },
    );
    assert!(causal.data.iter().all(|v| v.is_finite()));
    assert_ne!(causal.data, acausal.data);
    // the flat band as requested, whatever the FFT grid
    assert_eq!(band.max_frequency, 1.0);
    assert_ne!(causal.data, band.data);
    // with no reduction velocity each trace starts four periods of
    // max_frequency (2.5 Hz) before its first P arrival
    // (the direct P wave in the top layer)
    let first = causal.t0[0] + 4.0 / 2.5;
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
        "not negative",
    );
    refuse(
        &Request {
            distances: &[f64::NAN],
            ..good.clone()
        },
        &params,
        &model,
        "distances: must be finite",
    );
    refuse(
        &Request {
            dt: 0.0,
            ..good.clone()
        },
        &params,
        &model,
        "dt: must be finite",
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
        distances: &[1.0e4],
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
        "alp: must be at most",
    );
    let legacy = |p: Params| Params {
        legacy_hspec96: true,
        ..p
    };
    // a huge band is the Nyquist frequency if legacy
    let band = |f| Params {
        max_frequency: Some(f),
        ..Params::default()
    };

    // legacy runs compute up to max_frequency, two steps of 1 / 6.4 s
    refuse(&good, &legacy(band(0.15625)), &model, "two frequency steps");
    assert!(compute(&model, &good, &legacy(band(0.3125))).is_ok());
    refuse(&good, &band(2.6), &model, "at most half the Nyquist");
    // short traces pass the output bound, but their spectra are padded
    let far = vec![3000.0; 300_000];
    let padded = Request {
        distances: &far,
        n: 4,
        components: &Component::ALL,
        ..good.clone()
    };
    refuse(&padded, &params, &model, "its spectra need");
    // finite inputs whose traces end at no finite time
    let endless = Request {
        dt: 1e308,
        n: 3,
        ..good.clone()
    };
    refuse(&endless, &params, &model, "end at a finite time");
    let nyquist = compute(&model, &good, &legacy(band(1e30))).unwrap();
    assert_eq!(nyquist.max_frequency, 5.0);
    // a trace starts a period before its first arrival, unless legacy
    let late = Params {
        vred: Some(100.0),
        lead: Some(0.0),
        ..Params::default()
    };
    refuse(&good, &late, &model, "before its first P arrival");
    assert!(compute(&model, &good, &legacy(late)).is_ok());
    // traces that end before the origin time leave hprep96's source
    // spacing at zero
    let early = Params {
        lead: Some(100.0),
        ..Params::default()
    };
    let at_source = Request {
        distances: &[0.0],
        ..good.clone()
    };
    assert!(compute(&model, &at_source, &early).is_ok());
    refuse(&at_source, &legacy(early), &model, "no source spacing");
    // a free or rigid bottom is at the last top
    let floor = Params {
        bottom_boundary: Boundary::Rigid,
        ..Params::default()
    };
    let deep = Request {
        source_depths: &[25000.0],
        ..good.clone()
    };
    refuse(&deep, &floor, &model, "below the free or rigid bottom");
    let one = Model {
        top: vec![0.0],
        vp: vec![6000.0],
        vs: vec![3464.0],
        density: vec![2700.0],
        qp: vec![f64::INFINITY],
        qs: vec![f64::INFINITY],
    };
    refuse(&good, &floor, &one, "at least two layers");
    // many layers and many depth pairs
    let layered = Model {
        top: (0..1000).map(|i| f64::from(i) * 10.0).collect(),
        vp: vec![6000.0; 1000],
        vs: vec![3464.0; 1000],
        density: vec![2700.0; 1000],
        qp: vec![f64::INFINITY; 1000],
        qs: vec![f64::INFINITY; 1000],
    };
    let depths: Vec<f64> = (0..100).map(f64::from).collect();
    let pairs = Request {
        source_depths: &depths,
        receiver_depths: &depths,
        ..good.clone()
    };
    refuse(&pairs, &params, &layered, "too many depth pairs");
    // depths are measured below the model's first top
    let raised = Model {
        top: vec![-500.0, 2000.0, 20000.0],
        ..crust()
    };
    let at_top = Request {
        receiver_depths: &[0.0],
        ..good.clone()
    };
    assert!(compute(&raised, &at_top, &params).is_ok());
}

/// The sum has converged at the default `xfac` (PORTING.md 17): moment
/// tensors and forces of shallow sources under a surface receiver, in a
/// band to 0.1 Hz.
#[test]
fn a_larger_xfac_changes_little() {
    let of = |xfac: f64| {
        let req = Request {
            source_depths: &[600.0, 2000.0, 6000.0],
            receiver_depths: &[0.0],
            distances: &[10000.0, 30000.0],
            dt: 2.0,
            n: 100,
            components: &Component::ALL,
        };
        let params = Params {
            max_frequency: Some(0.1),
            xleng: XLENG,
            xfac,
            ..Params::default()
        };
        compute(&crust(), &req, &params).unwrap().data
    };
    let (ours, larger) = (of(Params::default().xfac), of(12.0));
    // per depth and distance: ten moment-tensor traces, then five of forces
    for (a, b) in ours.chunks(1500).zip(larger.chunks(1500)) {
        assert_close(&a[..1000], &b[..1000], 0.005);
        assert_close(&a[1000..], &b[1000..], 0.002);
    }
}

/// Pairs close in depth sum like a pair at the same depth (a few metres
/// apart, the sum's end at 5 / depth reaches wavenumbers where the matrices
/// of the lowest frequencies are noise; PORTING.md 9).
#[test]
fn close_depths_are_continuous() {
    let model = Model {
        top: vec![0.0],
        vp: vec![6000.0],
        vs: vec![3464.0],
        density: vec![2700.0],
        qp: vec![f64::INFINITY],
        qs: vec![f64::INFINITY],
    };
    let params = Params {
        top_boundary: Boundary::Halfspace,
        xleng: Some(200000.0),
        ..Params::default()
    };
    // (force traces that do not vanish at the same depth by symmetry)
    let comps = [Component::Zvf, Component::Rhf, Component::Thf];
    let at = |hr: f64| {
        let req = Request {
            source_depths: &[10000.0],
            receiver_depths: &[hr],
            distances: &[10000.0],
            dt: 0.25,
            n: 32,
            components: &comps,
        };
        compute(&model, &req, &params).unwrap()
    };
    let same = at(10000.0);
    let scale = same.static_.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for dz in [1.0, 2.0, 10.0] {
        let out = at(10000.0 + dz);
        assert_close(&same.data, &out.data, 1e-2);
        for (a, b) in same.static_.iter().zip(&out.static_) {
            assert!(
                (a - b).abs() <= 1e-2 * scale,
                "{dz} m: static {b:e}, not {a:e}"
            );
        }
    }
}

/// Windows are padded to 128 periods of the band (`seis_greens::band`), so
/// a short window holds what a long one does: 10 s windows (padded to
/// 204.8 s) are within 0.5 % of each trace's peak of 256 s ones (409.6 s;
/// 0.32 % at most, from the static correction, read at another time).
/// Unpadded, they differed by 3 % at 10 and 20 km and by 174 % at 50 km,
/// where the S coda reaches the window's end and wraps in.
#[test]
fn short_windows_match_long_ones() {
    let distances = [10000.0, 20000.0, 50000.0];
    let run = |n: usize| {
        let req = Request {
            source_depths: &[8000.0],
            receiver_depths: &[0.0],
            distances: &distances,
            dt: 0.1,
            n,
            components: &Component::ALL,
        };
        let params = Params {
            max_frequency: Some(1.0),
            lead: Some(4.0),
            ..Params::default()
        };
        compute(&crust(), &req, &params).unwrap()
    };
    let (short, long) = (run(101), run(2561));
    assert_eq!((short.nfft, long.nfft), (2048, 4096));
    assert_eq!(short.t0, long.t0);
    let nc = Component::ALL.len();
    for d in 0..distances.len() {
        for c in 0..nc {
            let a = &short.data[(d * nc + c) * 101..][..101];
            let b = &long.data[(d * nc + c) * 2561..][..101];
            assert_close(a, b, 0.005);
        }
    }
}

/// Far from the source a short window's padding ended in the surface waves:
/// the static read halfway into it offset every sample of a 10 s window
/// 150 km away by 41 times its peak (the Opus re-check). The period now
/// reaches each trace's settling time, and the static is read after it:
/// 10 s windows at 150 and 300 km match 300 s ones within 1 % of the
/// largest trace of each source kind.
#[test]
fn far_short_windows_in_a_crust_match_long_ones() {
    let distances = [150000.0, 300000.0];
    let run = |n: usize| {
        let req = Request {
            source_depths: &[8000.0],
            receiver_depths: &[0.0],
            distances: &distances,
            dt: 0.5,
            n,
            components: &Component::ALL,
        };
        let params = Params {
            lead: Some(4.0),
            ..Params::default()
        };
        compute(&crust(), &req, &params).unwrap()
    };
    let (short, long) = (run(21), run(601));
    assert_eq!(short.t0, long.t0);
    let nc = Component::ALL.len();
    for d in 0..distances.len() {
        let (mut err, mut peak) = ([0.0f64; 2], [0.0f64; 2]);
        for (c, comp) in Component::ALL.iter().enumerate() {
            let kind = usize::from(comp.name().ends_with('F'));
            let a = &short.data[(d * nc + c) * 21..][..21];
            let b = &long.data[(d * nc + c) * 601..][..21];
            // (f64::max drops a NaN)
            assert!(a.iter().chain(b).all(|v| v.is_finite()));
            for (x, y) in a.iter().zip(b) {
                err[kind] = err[kind].max((x - y).abs());
                peak[kind] = peak[kind].max(y.abs());
            }
        }
        for kind in 0..2 {
            assert!(
                err[kind] < 0.01 * peak[kind],
                "{d} {kind}: {:.4}",
                err[kind] / peak[kind]
            );
        }
    }
}

/// A window that starts a period before its first arrival, the least, and
/// fills its FFT period would read the static displacement next to that arrival wrapped around from
/// the next period, whose band-limited onset reaches back to it, and the
/// static correction would carry the error into every sample (23 times
/// the static at 511 samples in the whole space). The FFT keeps
/// STATIC_GUARD_PERIODS periods on either side of the static sample.
#[test]
fn windows_that_fill_their_period_keep_the_static() {
    let run = |n: usize| {
        let req = Request {
            source_depths: &[8000.0],
            receiver_depths: &[0.0],
            distances: &[6000.0],
            dt: 0.1,
            n,
            components: &[Component::Zex, Component::Rex],
        };
        let params = Params {
            alp: 2.0,
            lead: Some(0.4),
            xleng: Some(600000.0),
            ..Params::default()
        };
        compute(&crust(), &req, &params).unwrap()
    };
    let (short, long) = (run(511), run(1500));
    assert_eq!((short.nfft, long.nfft), (1024, 2048));
    for c in 0..2 {
        let a = &short.data[c * 511..][..511];
        let b = &long.data[c * 1500..][..511];
        assert_close(a, b, 0.01);
        let peak = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!((short.static_[c] - long.static_[c]).abs() <= 0.01 * peak);
    }
}

/// Each distance has its own end of the wavenumber sum, so another distance
/// changes nothing (at the same `xleng` and FFT), also where the surface's
/// image sets the end.
#[test]
fn another_distance_changes_nothing() {
    let run = |distances: &[f64]| {
        let req = Request {
            source_depths: &[200.0],
            receiver_depths: &[100.0],
            distances,
            dt: 0.5,
            n: 100,
            components: &Component::ALL,
        };
        let params = Params {
            max_frequency: Some(0.5),
            xleng: Some(200000.0),
            vred: Some(f64::INFINITY),
            ..Params::default()
        };
        compute(&crust(), &req, &params).unwrap()
    };
    let (alone, both) = (run(&[5000.0]), run(&[200.0, 5000.0]));
    assert_eq!(alone.nfft, both.nfft);
    let nc = Component::ALL.len();
    assert_eq!(alone.static_, both.static_[nc..]);
    assert_eq!(alone.data, both.data[nc * 100..]);
}
