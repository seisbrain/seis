//! The inversion against stresses known beforehand: mechanisms that slip
//! along the shear traction of a given tensor.

use ndarray::Array1;
use seis_core::geom::{Vec3, auxiliary_plane, cross, dot, norm, ray_vector, unit, vectors_to_sdr};
use seis_core::rng::Rng;
use seis_satsi::planes::instability;
use seis_satsi::stress::Stress;
use seis_satsi::{MAX_BOOTSTRAP, Mechanisms, Output, Params, SatsiError, run};

/// Mechanisms with the probabilities of their planes, and which are given
/// by the auxiliary plane.
struct Group {
    strike: Array1<f64>,
    dip: Array1<f64>,
    rake: Array1<f64>,
    probability: Array1<f64>,
    swapped: Vec<bool>,
}

impl Group {
    fn new(planes: &[(f64, f64, f64)], probability: f64) -> Self {
        Self {
            strike: planes.iter().map(|p| p.0).collect(),
            dip: planes.iter().map(|p| p.1).collect(),
            rake: planes.iter().map(|p| p.2).collect(),
            probability: Array1::from_elem(planes.len(), probability),
            swapped: vec![false; planes.len()],
        }
    }

    fn view(&self) -> Mechanisms<'_> {
        Mechanisms {
            strike: self.strike.view(),
            dip: self.dip.view(),
            rake: self.rake.view(),
            fault_plane_probability: Some(self.probability.view()),
        }
    }

    fn run(&self, params: &Params) -> Output {
        run(&self.view(), params).unwrap()
    }
}

/// `v` turned by a random angle with a deviation of `degrees` on each axis.
fn turn(v: &Vec3, about: &Vec3) -> Vec3 {
    let angle = norm(about);
    let (axis, (sin, cos)) = (unit(about), angle.sin_cos());
    let (across, along) = (cross(&axis, v), dot(&axis, v));
    [0, 1, 2].map(|i| v[i] * cos + across[i] * sin + axis[i] * along * (1.0 - cos))
}

/// `n` faults that slip along the shear traction of `stress`, on random
/// planes of at least `min_instability`, turned at random by `noise`
/// degrees; half of them given by the auxiliary plane if `swap`.
fn faults(stress: &Stress, n: usize, noise: f64, min_instability: f64, swap: bool) -> Group {
    faults_of(7, stress, n, noise, min_instability, swap)
}

fn faults_of(
    seed: u64,
    stress: &Stress,
    n: usize,
    noise: f64,
    min_instability: f64,
    swap: bool,
) -> Group {
    let mut rng = Rng::new(seed);
    let mut swapped = Vec::new();
    let mut planes = Vec::new();
    while planes.len() < n {
        let normal = unit(&[rng.normal(), rng.normal(), rng.normal()]);
        if instability(stress, &normal, &[0.6]) < min_instability {
            continue;
        }
        let slip = unit(&stress.traction(&normal).1);
        let about = [0; 3].map(|_| noise.to_radians() * rng.normal());
        let (strike, dip, rake) = vectors_to_sdr(&turn(&normal, &about), &turn(&slip, &about));
        swapped.push(swap && rng.uniform() < 0.5);
        planes.push(if swapped[swapped.len() - 1] {
            auxiliary_plane(strike, dip, rake)
        } else {
            (strike, dip, rake)
        });
    }
    Group {
        swapped,
        ..Group::new(&planes, if swap { 0.5 } else { 1.0 })
    }
}

/// An oblique stress with the given `phi`.
fn oblique(phi: f64) -> Stress {
    // S1 plunges 30 degrees toward 40, S3 is horizontal
    let s1 = ray_vector(120.0, 40.0);
    let s3 = ray_vector(90.0, 130.0);
    let s2 = cross(&s1, &s3);
    let m = |i: usize, j: usize| -s1[i] * s1[j] - phi * s2[i] * s2[j];
    Stress::new(&[m(2, 2), m(0, 0), m(1, 1), m(0, 2), -m(1, 2), -m(0, 1)]).unwrap()
}

/// The angles (degrees) between the axes of `out` and of `truth`.
fn errors(out: &Output, truth: &Stress) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let (a, b) = (out.axes[k], truth.axes[k]);
        let a = ray_vector(90.0 + a.plunge, a.azimuth);
        let b = ray_vector(90.0 + b.plunge, b.azimuth);
        dot(&a, &b).abs().min(1.0).acos().to_degrees()
    })
}

fn params(n_bootstrap: usize) -> Params {
    Params {
        n_bootstrap,
        ..Params::default()
    }
}

#[test]
fn recovers_the_stress_and_states_the_error() {
    for phi in [0.2, 0.5, 0.8] {
        let truth = oblique(phi);
        let group = faults(&truth, 100, 5.0, 0.0, false);
        let out = group.run(&params(500));
        for (e, axis) in errors(&out, &truth).iter().zip(&out.axes) {
            assert!(*e < axis.uncertainty + 1.0, "{e} {axis:?}");
            assert!(axis.uncertainty < 10.0, "{axis:?}");
        }
        assert!((out.phi - phi).abs() < 0.1, "{} for {phi}", out.phi);
        assert!(out.misfit_angle < 20.0, "{}", out.misfit_angle);
        assert_eq!(out.planes.fault_plane, [1; 100]);
        assert_eq!(out.planes.strike, group.strike.to_vec());
        assert_eq!(out.samples.len(), 501);
        let p = &out.planes.probability;
        assert!(p.iter().all(|p| *p == 1.0));
    }
}

/// With unstable faults, the instability tells the fault from the auxiliary
/// plane, and the stress gains by it: the averages of 20 groups of 100.
#[test]
fn iterations_find_the_fault_planes() {
    let truth = oblique(0.5);
    let study = |n_iterations: usize| {
        let mut sums = [0.0; 5];
        for seed in 0..20 {
            let group = faults_of(seed, &truth, 100, 5.0, 0.9, true);
            let out = group.run(&Params {
                n_iterations,
                ..params(200)
            });
            let found = out.planes.fault_plane.iter().zip(&group.swapped);
            let right = found.filter(|(plane, s)| (**plane == 2) == **s).count();
            let one = [
                right as f64 / 100.0,
                errors(&out, &truth)[0],
                (out.phi - 0.5).abs(),
                out.axes[0].uncertainty,
                out.misfit_angle,
            ];
            for (sum, v) in sums.iter_mut().zip(one) {
                *sum += v / 20.0;
            }
        }
        sums
    };
    let (before, after) = (study(0), study(10));
    let both = format!("{before:?} {after:?}");
    assert!((before[0] - 0.5).abs() < 0.05 && after[0] > 0.9, "{both}");
    assert!((1..5).all(|k| after[k] < before[k]), "{both}");
}

#[test]
fn threads_change_nothing_and_the_seed_does() {
    let group = faults(&oblique(0.4), 30, 10.0, 0.0, true);
    let params = Params {
        n_iterations: 3,
        ..params(64)
    };
    let on = |threads: usize, params: &Params| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| group.run(params))
    };
    let one = on(1, &params);
    assert_eq!(one, on(5, &params));
    let seed = Params { seed: 1, ..params };
    assert_ne!(one.samples, on(1, &seed).samples);
}

#[test]
fn without_bootstrap_there_is_no_uncertainty() {
    let truth = oblique(0.5);
    let out = faults(&truth, 20, 0.0, 0.0, false).run(&params(0));
    assert_eq!(out.samples.len(), 1);
    assert!(out.phi_uncertainty.is_nan());
    assert!(out.axes.iter().all(|a| a.uncertainty.is_nan()));
    assert!(errors(&out, &truth).iter().all(|e| *e < 10.0));
}

#[test]
fn too_few_or_equal_mechanisms_are_an_error() {
    let plane = (33.0, 48.0, -71.0);
    for planes in [
        vec![],
        vec![plane],
        vec![plane; 40],
        vec![plane, (120.0, 80.0, 10.0)],
    ] {
        let group = Group::new(&planes, 0.5);
        let error = run(&group.view(), &params(10)).unwrap_err();
        assert_eq!(error, SatsiError::Undetermined(planes.len()));
    }
}

/// The same plane with the slip the other way.
fn opposite((strike, dip, rake): (f64, f64, f64)) -> (f64, f64, f64) {
    (strike, dip, rake + 180.0)
}

/// Each mechanism beside its opposite: what is left of the slips is
/// rounding error, which depends on the order of the rows.
#[test]
fn slips_that_cancel_are_an_error() {
    let mut planes = vec![
        (0.0, 45.0, 0.0),
        (60.0, 60.0, 30.0),
        (120.0, 30.0, 60.0),
        (180.0, 45.0, 90.0),
        (240.0, 60.0, 120.0),
        (300.0, 30.0, 150.0),
    ];
    planes.extend(planes.clone().into_iter().map(opposite));
    for _ in 0..2 {
        let error = run(&Group::new(&planes, 1.0).view(), &params(0)).unwrap_err();
        assert_eq!(error, SatsiError::Undetermined(12));
        planes.reverse();
    }
}

/// Of four mechanisms, two are opposite: the samples that hold only these
/// two, equally often, have no stress (6 of the 256 possible draws).
#[test]
fn samples_whose_slips_cancel_are_left_out() {
    let first = (0.0, 45.0, 0.0);
    let planes = [
        first,
        opposite(first),
        (60.0, 60.0, 30.0),
        (120.0, 30.0, 60.0),
    ];
    let out = Group::new(&planes, 1.0).run(&params(1000));
    let left_out = 1001 - out.samples.len();
    assert!((5..50).contains(&left_out), "{left_out}");
}

/// Nearly equal mechanisms give a stress with a small stated uncertainty
/// that is wrong: only the condition number shows it.
#[test]
fn the_condition_number_tells_mechanisms_that_are_alike() {
    let mut rng = Rng::new(3);
    let mut near = |v: f64| v + 3.0 * rng.normal();
    let planes: Vec<_> = (0..50)
        .map(|_| (near(33.0), near(48.0), near(-71.0)))
        .collect();
    let alike = Group::new(&planes, 1.0).run(&params(100));
    assert!(alike.condition_number > 7.0, "{}", alike.condition_number);
    assert!(alike.axes[0].uncertainty < 15.0);
    let varied = faults(&oblique(0.5), 50, 0.0, 0.0, false).run(&params(0));
    assert!(varied.condition_number < 2.0, "{}", varied.condition_number);
}

#[test]
fn invalid_input_is_an_error() {
    let good = faults(&oblique(0.5), 10, 0.0, 0.0, false);
    let message = |change: &dyn Fn(&mut Group, &mut Params)| {
        let mut group = Group {
            strike: good.strike.clone(),
            dip: good.dip.clone(),
            rake: good.rake.clone(),
            probability: good.probability.clone(),
            swapped: Vec::new(),
        };
        let mut p = params(5);
        change(&mut group, &mut p);
        run(&group.view(), &p).unwrap_err().to_string()
    };
    type Change<'a> = &'a dyn Fn(&mut Group, &mut Params);
    let cases: [(Change, &str); 15] = [
        (&|g, _| g.strike[2] = f64::NAN, "strike[2]"),
        (&|g, _| g.dip[1] = 91.0, "dip[1]"),
        (&|g, _| g.rake[0] = f64::INFINITY, "rake[0]"),
        (&|g, _| g.probability[3] = 1.5, "fault_plane_probability[3]"),
        (&|g, _| g.dip = Array1::zeros(3), "dip: must have length 10"),
        (
            &|g, _| g.rake = Array1::zeros(3),
            "rake: must have length 10",
        ),
        (
            &|g, _| g.probability = Array1::zeros(3),
            "fault_plane_probability: must have length 10",
        ),
        (
            &|_, p| p.fault_plane_probability = 1.5,
            "fault_plane_probability: must be",
        ),
        (&|_, p| p.n_bootstrap = MAX_BOOTSTRAP + 1, "n_bootstrap"),
        (&|_, p| p.confidence_level = 100.0, "confidence_level"),
        (&|_, p| p.iteration_weight = -0.1, "iteration_weight"),
        (&|_, p| p.instability_weight = 1.1, "instability_weight"),
        (
            &|_, p| p.convergence_threshold = f64::NAN,
            "convergence_threshold",
        ),
        (&|_, p| p.friction.clear(), "friction: must not be empty"),
        (&|_, p| p.friction[1] = -1.0, "friction[1]"),
    ];
    for (change, expected) in cases {
        let got = message(change);
        assert!(got.starts_with(expected), "{got} for {expected}");
    }
}
