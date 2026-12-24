//! Sources in, at and just under a thin soft layer, and depths near the
//! surface, an interface or each other, against exact statics.
//!
//! 30 m with an S velocity of 250 m/s over 4500 m/s and a source 31 m deep:
//! the displacement a few kilometres away is 1e-4 to 1e-6 of that near the
//! source, so an error of 1e-4 in the kernels (rounding in the faster layer,
//! or the abrupt end of the sum) shows as tens of percent (PORTING.md 9
//! and 18). The half-space is cut at 2 km, which changes nothing but gives
//! the fast velocity a layer to round in. The other cases need the sum to
//! end where the reflections are gone, and no later. The reference values
//! are of `scripts/layered_statics.py`: propagator matrices in 250 digits,
//! checked against Mogi's closed form.

use seis_hspec96::{Component, Model, Params, Request, compute};

/// ZEX, REX, ZDD and RDD at each distance against `exact`, within `bounds`
/// of the largest of the four, in a `band` (Hz). (The waves of images of
/// the source nearer than `xleng` reach the static.)
fn check(
    model: &Model,
    depths: (f64, f64),
    band: f64,
    distances: &[f64],
    exact: &[[f64; 4]],
    bounds: &[f64],
) {
    let components = [
        Component::Zex,
        Component::Rex,
        Component::Zdd,
        Component::Rdd,
    ];
    let req = Request {
        source_depths: &[depths.0],
        receiver_depths: &[depths.1],
        distances,
        dt: 0.24 / band,
        n: 26,
        components: &components,
    };
    let params = Params {
        max_frequency: Some(band),
        xleng: Some(48000.0 / band),
        ..Params::default()
    };
    let out = compute(model, &req, &params).unwrap();
    let mut failures = vec![];
    for (j, (got, want)) in out.static_.chunks(4).zip(exact).enumerate() {
        // (f64::max drops a NaN)
        assert!(got.iter().all(|v| v.is_finite()), "{depths:?} m: {got:?}");
        let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let error = got
            .iter()
            .zip(want)
            .fold(0.0f64, |m, (g, w)| m.max((g - w).abs() / largest));
        eprintln!("{depths:?} m, {} m away: {error:.4}", distances[j]);
        if error > bounds[j] {
            failures.push(format!("{} m: {error:.4}", distances[j]));
        }
    }
    assert!(failures.is_empty(), "{depths:?} m: {failures:?}");
}

fn soft_layer() -> Model {
    Model {
        top: vec![0.0, 30.0, 2000.0],
        vp: vec![1500.0, 8000.0, 8000.0],
        vs: vec![250.0, 4500.0, 4500.0],
        density: vec![1900.0, 3300.0, 3300.0],
        qp: vec![f64::INFINITY; 3],
        qs: vec![f64::INFINITY; 3],
    }
}

#[test]
fn a_source_under_a_soft_layer_matches_exact_statics() {
    let exact = [
        [
            4.06026636e-21,
            2.76052258e-19,
            -1.11280864e-20,
            -7.56585350e-19,
        ],
        [
            2.59231113e-22,
            4.41065745e-20,
            -7.10484759e-22,
            -1.20884627e-19,
        ],
    ];
    check(
        &soft_layer(),
        (31.0, 0.0),
        0.06,
        &[2000.0, 5000.0],
        &exact,
        &[0.002, 0.002],
    );
}

/// In the layer the reflections from its bottom exceed the displacement far
/// away: seen by their slant, as a boundary's are, they leave 53 % and 9 %.
#[test]
fn a_source_in_a_soft_layer_matches_exact_statics() {
    let exact = [
        [
            2.06884189e-20,
            4.46942258e-19,
            -1.06163265e-18,
            -2.31985246e-17,
        ],
        [
            4.21983415e-23,
            2.42579458e-20,
            -2.19429965e-21,
            -1.26138905e-18,
        ],
    ];
    check(
        &soft_layer(),
        (5.0, 0.0),
        0.24,
        &[500.0, 2000.0],
        &exact,
        &[0.05, 0.01],
    );
}

/// Pairs of depths nearer to each other than the path by the free surface,
/// and a source 5 m deep, whose sum to 7 / depth would be refused. The model
/// is a half-space's, but for a faster one below 30 km, which adds less
/// than 0.002 at these distances.
#[test]
fn near_and_shallow_depths_match_exact_statics() {
    let model = Model {
        top: vec![0.0, 30000.0],
        vp: vec![6000.0, 8000.0],
        vs: vec![3464.0, 4500.0],
        density: vec![2700.0, 3300.0],
        qp: vec![f64::INFINITY; 2],
        qs: vec![f64::INFINITY; 2],
    };
    let near = [
        [
            5.32808130e-17,
            2.94629172e-17,
            1.83386828e-16,
            5.41334636e-18,
        ],
        [
            2.92513362e-18,
            6.12396262e-18,
            -4.07293960e-18,
            -1.15651464e-17,
        ],
    ];
    let d = [100.0, 500.0];
    check(&model, (200.0, 100.0), 0.24, &d, &near, &[0.003, 0.01]);
    let shallow = [[
        9.82261760e-20,
        9.82261760e-18,
        -2.45502971e-19,
        -2.45502971e-17,
    ]];
    check(&model, (5.0, 0.0), 0.24, &[500.0], &shallow, &[0.002]);
}

/// A source at the bottom of the soft layer, or at an interface in a crust:
/// between it and the surface the wave goes back and forth, which leaves 25 %
/// at 50 m and 18 % at 250 m if only reflectors at neither depth count.
#[test]
fn a_source_at_an_interface_matches_exact_statics() {
    let soft = [
        [
            1.02092067e-16,
            4.23871745e-16,
            -2.65399690e-16,
            -4.34596964e-16,
        ],
        [
            2.64604824e-18,
            2.05929059e-17,
            -6.71592837e-18,
            -5.50546929e-17,
        ],
    ];
    check(
        &soft_layer(),
        (30.0, 0.0),
        0.24,
        &[50.0, 250.0],
        &soft,
        &[0.05, 0.005],
    );
    let model = Model {
        top: vec![0.0, 2000.0],
        vp: vec![4500.0, 5800.0],
        vs: vec![2600.0, 3350.0],
        density: vec![2400.0, 2650.0],
        qp: vec![f64::INFINITY; 2],
        qs: vec![f64::INFINITY; 2],
    };
    let crust = [
        [
            2.68091907e-19,
            3.16841721e-19,
            3.96095944e-19,
            4.42984896e-19,
        ],
        [
            3.08538683e-20,
            1.06624603e-19,
            -4.98421513e-20,
            -1.54972592e-19,
        ],
    ];
    check(
        &model,
        (2000.0, 0.0),
        0.1,
        &[2000.0, 5000.0],
        &crust,
        &[0.003, 0.003],
    );
}

/// Depths on an interface whose depth is a sum of thicknesses (0.1 + 0.2 is
/// not 0.3): taken as a reflector 1e-17 km away, it needed 1e22 wavenumbers.
/// The static does not depend on the band.
#[test]
fn depths_on_an_interface_are_on_it() {
    let model = Model {
        top: vec![0.0, 100.0, 300.0],
        vp: vec![1500.0, 3000.0, 5000.0],
        vs: vec![600.0, 1500.0, 2900.0],
        density: vec![1900.0, 2300.0, 2600.0],
        qp: vec![f64::INFINITY; 3],
        qs: vec![f64::INFINITY; 3],
    };
    let run = |band: f64| {
        let components = [
            Component::Zex,
            Component::Rex,
            Component::Zdd,
            Component::Rdd,
        ];
        let req = Request {
            source_depths: &[300.0],
            receiver_depths: &[300.0],
            distances: &[500.0, 2000.0],
            dt: 0.24 / band,
            n: 26,
            components: &components,
        };
        let params = Params {
            max_frequency: Some(band),
            xleng: Some(1.0e6),
            ..Params::default()
        };
        compute(&model, &req, &params).unwrap().static_
    };
    let (low, high) = (run(0.1), run(1.0));
    for (a, b) in low.chunks(4).zip(high.chunks(4)) {
        let largest = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 0.002 * largest, "{a:?}, {b:?}");
        }
    }
}
