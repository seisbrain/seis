//! The inversion against stresses known beforehand: mechanisms that slip
//! along the shear traction of a given tensor.

use ndarray::{Array1, Array2, ArrayView2};
use seis_core::geom::{Vec3, auxiliary_plane, cross, dot, norm, ray_vector, unit, vectors_to_sdr};
use seis_core::rng::Rng;
use seis_satsi::planes::instability;
use seis_satsi::stress::Stress;
use seis_satsi::{
    FieldOutput, GroupStress, Groups, MAX_BOOTSTRAP, MAX_GROUPS, Mechanisms, Output, Params,
    SatsiError, run, run_field,
};
use seis_testsupport::{Fnv, exact_golden, on_threads};

/// Mechanisms with the probabilities of their planes, and which are given
/// by the auxiliary plane.
#[derive(Clone)]
struct Group {
    strike: Array1<f64>,
    dip: Array1<f64>,
    rake: Array1<f64>,
    /// Of the plane given, for all.
    probability: f64,
    swapped: Vec<bool>,
}

impl Group {
    fn new(planes: &[(f64, f64, f64)], probability: f64) -> Self {
        Self {
            strike: planes.iter().map(|p| p.0).collect(),
            dip: planes.iter().map(|p| p.1).collect(),
            rake: planes.iter().map(|p| p.2).collect(),
            probability,
            swapped: vec![false; planes.len()],
        }
    }

    fn view(&self) -> Mechanisms<'_> {
        Mechanisms {
            strike: self.strike.view(),
            dip: self.dip.view(),
            rake: self.rake.view(),
        }
    }

    fn params(&self, params: &Params) -> Params {
        Params {
            fault_plane_probability: self.probability,
            ..params.clone()
        }
    }

    fn run(&self, params: &Params) -> Output {
        run(&self.view(), &self.params(params)).unwrap()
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

/// The stress of [`oblique`] turned by `degrees` about the vertical.
fn turned(phi: f64, degrees: f64) -> Stress {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let r = Array2::from_shape_vec((3, 3), vec![cos, -sin, 0.0, sin, cos, 0.0, 0.0, 0.0, 1.0]);
    let r = r.unwrap();
    let [dd, nn, ee, nd, ed, ne] = oblique(phi).tensor;
    let (ed, ne) = (-ed, -ne);
    let m = Array2::from_shape_vec((3, 3), vec![nn, ne, nd, ne, ee, ed, nd, ed, dd]).unwrap();
    let m = r.dot(&m).dot(&r.t());
    let at = |i: usize, j: usize| m[(i, j)];
    Stress::new(&[at(2, 2), at(0, 0), at(1, 1), at(0, 2), -at(1, 2), -at(0, 1)]).unwrap()
}

/// The angles (degrees) between the axes of `out` and of `truth`.
fn errors(out: &GroupStress, truth: &Stress) -> [f64; 3] {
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
        for (e, axis) in errors(&out.stress, &truth).iter().zip(&out.stress.axes) {
            assert!(*e < axis.uncertainty + 1.0, "{e} {axis:?}");
            assert!(axis.uncertainty < 10.0, "{axis:?}");
        }
        assert!(
            (out.stress.phi - phi).abs() < 0.1,
            "{} for {phi}",
            out.stress.phi
        );
        assert!(
            out.stress.misfit_angle < 20.0,
            "{}",
            out.stress.misfit_angle
        );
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
                choose_planes: true,
                n_iterations,
                ..params(200)
            });
            let found = out.planes.fault_plane.iter().zip(&group.swapped);
            let right = found.filter(|(plane, s)| (**plane == 2) == **s).count();
            let one = [
                right as f64 / 100.0,
                errors(&out.stress, &truth)[0],
                (out.stress.phi - 0.5).abs(),
                out.stress.axes[0].uncertainty,
                out.stress.misfit_angle,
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
fn the_result_says_whether_the_planes_came_to_rest() {
    let group = faults(&oblique(0.5), 40, 5.0, 0.0, true);
    let converged = |choose_planes: bool, n_iterations: usize| {
        let p = Params {
            choose_planes,
            n_iterations,
            ..params(0)
        };
        group.run(&p).converged
    };
    assert!(converged(false, 1));
    assert!(!converged(true, 1));
    assert!(converged(true, 100));
    // Mechanisms whose group has no stress don't count: here more than a
    // hundred times as many, which leave the mean change below the threshold.
    let few = faults(&oblique(0.5), 2, 5.0, 0.0, true);
    let mut groups = vec![few; 4000];
    groups.push(group);
    let once = |groups: Vec<Group>| {
        let p = Params {
            choose_planes: true,
            n_iterations: 1,
            ..params(0)
        };
        let none = Array2::zeros((0, 2));
        Row::new(groups).run_with(none.view(), None, &p)
    };
    assert!(!once(groups.clone()).converged);
    let unsolved = once(groups[..2].to_vec());
    assert!(!unsolved.converged && unsolved.stresses.iter().all(|s| s.phi.is_nan()));
}

#[test]
fn threads_change_nothing_and_the_seed_does() {
    let group = faults(&oblique(0.4), 30, 10.0, 0.0, true);
    let params = Params {
        choose_planes: true,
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
    assert!(out.stress.phi_uncertainty.is_nan());
    assert!(out.stress.axes.iter().all(|a| a.uncertainty.is_nan()));
    assert!(errors(&out.stress, &truth).iter().all(|e| *e < 10.0));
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
    assert!(
        alike.stress.condition_number > 7.0,
        "{}",
        alike.stress.condition_number
    );
    assert!(alike.stress.axes[0].uncertainty < 15.0);
    let varied = faults(&oblique(0.5), 50, 0.0, 0.0, false).run(&params(0));
    assert!(
        varied.stress.condition_number < 2.0,
        "{}",
        varied.stress.condition_number
    );
}

#[test]
fn invalid_input_is_an_error() {
    let good = faults(&oblique(0.5), 10, 0.0, 0.0, false);
    let message = |change: &dyn Fn(&mut Group, &mut Params)| {
        let mut group = Group {
            strike: good.strike.clone(),
            dip: good.dip.clone(),
            rake: good.rake.clone(),
            probability: good.probability,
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
        (&|g, _| g.dip = Array1::zeros(3), "dip: must have length 10"),
        (
            &|g, _| g.rake = Array1::zeros(3),
            "rake: must have length 10",
        ),
        (
            &|_, p| p.fault_plane_probability = 1.5,
            "fault_plane_probability: must be",
        ),
        (
            &|_, p| (p.choose_planes, p.fault_plane_probability) = (true, 1.0),
            "fault_plane_probability: must be above 0 and below 1",
        ),
        (
            &|_, p| (p.choose_planes, p.fault_plane_probability) = (true, 0.0),
            "fault_plane_probability: must be above 0 and below 1",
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

/// The mechanisms of all `groups`, the number of each mechanism's group, and
/// one after the other as neighbours.
struct Row {
    all: Group,
    group: Array1<i64>,
    neighbors: Array2<i64>,
}

impl Row {
    fn new(groups: Vec<Group>) -> Self {
        let sizes: Vec<usize> = groups.iter().map(|g| g.strike.len()).collect();
        let join = |column: fn(&Group) -> &Array1<f64>| -> Array1<f64> {
            groups.iter().flat_map(|g| column(g).to_vec()).collect()
        };
        let number = |(g, n): (usize, &usize)| vec![g as i64; *n];
        Self {
            all: Group {
                strike: join(|g| &g.strike),
                dip: join(|g| &g.dip),
                rake: join(|g| &g.rake),
                probability: groups[0].probability,
                swapped: Vec::new(),
            },
            group: sizes.iter().enumerate().flat_map(number).collect(),
            neighbors: Array2::from_shape_fn((sizes.len() - 1, 2), |(i, k)| (i + k) as i64),
        }
    }

    fn run(&self, damping: Option<f64>, params: &Params) -> FieldOutput {
        self.run_with(self.neighbors.view(), damping, params)
    }

    fn run_with(
        &self,
        neighbors: ArrayView2<'_, i64>,
        damping: Option<f64>,
        params: &Params,
    ) -> FieldOutput {
        self.result(neighbors, damping, params).unwrap()
    }

    fn result(
        &self,
        neighbors: ArrayView2<'_, i64>,
        damping: Option<f64>,
        params: &Params,
    ) -> Result<FieldOutput, SatsiError> {
        let groups = Groups {
            group: self.group.view(),
            n_groups: self.neighbors.nrows() + 1,
            neighbors,
        };
        let params = self.all.params(params);
        run_field(&self.all.view(), &groups, damping, &params)
    }
}

/// The largest difference of the tensors of two stresses.
fn apart(a: &GroupStress, b: &GroupStress) -> f64 {
    let pairs = a.tensor.iter().zip(&b.tensor);
    pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Eight groups of a stress that turns by 10 degrees from one to the next:
/// the damping chosen makes the errors smaller, and the stated ones hold
/// them.
#[test]
fn neighbours_help_each_other() {
    let truths: Vec<Stress> = (0..8).map(|g| turned(0.5, 10.0 * f64::from(g))).collect();
    let mut sums = [0.0; 3];
    for seed in 0..10 {
        let one =
            |(g, truth): (u64, &Stress)| faults_of(100 * seed + g, truth, 12, 15.0, 0.0, true);
        let row = Row::new((0..).zip(&truths).map(one).collect());
        for (k, damping) in [Some(0.0), None].into_iter().enumerate() {
            let out = row.run(damping, &params(200));
            for (s, truth) in out.stresses.iter().zip(&truths) {
                let error = errors(s, truth)[0];
                sums[k] += error / 80.0;
                if k == 1 && error < s.axes[0].uncertainty {
                    sums[2] += 1.0 / 80.0;
                }
            }
        }
    }
    let [apart, damped, held] = sums;
    assert!(damped < 0.7 * apart, "{sums:?}");
    assert!(held > 0.9, "{sums:?}");
}

/// Neither the order of the mechanisms nor the numbers of the groups change
/// a stress.
#[test]
fn the_order_changes_nothing() {
    let row = || {
        let faults = |g: u64| faults_of(g, &turned(0.5, 10.0 * g as f64), 15, 10.0, 0.0, true);
        Row::new((0..8).map(faults).collect())
    };
    let mut back = row();
    let all = &mut back.all;
    for column in [&mut all.strike, &mut all.dip, &mut all.rake] {
        column.invert_axis(ndarray::Axis(0));
    }
    let [one, other] = [row(), back].map(|row| row.run(Some(1.0), &params(0)));
    for (a, b) in one.stresses.iter().zip(other.stresses.iter().rev()) {
        assert!(apart(a, b) < 1e-7);
    }
}

#[test]
fn the_damping_is_that_which_predicts_best() {
    let truth = oblique(0.5);
    let same = Row::new(
        (0..6)
            .map(|g| faults_of(g, &truth, 20, 10.0, 0.0, true))
            .collect(),
    );
    let turning = |g: u64| faults_of(g, &turned(0.5, 30.0 * g as f64), 60, 5.0, 0.0, false);
    let varied = Row::new((0..6).map(turning).collect());
    let [same, varied] = [same, varied].map(|row| row.run(None, &params(0)));
    for out in [&same, &varied] {
        let taken: Vec<_> = out
            .trials
            .iter()
            .filter(|t| t.damping == out.damping)
            .collect();
        assert_eq!(taken.len(), 1);
        let best = |t: &seis_satsi::Trial| t.prediction_misfit >= taken[0].prediction_misfit;
        assert!(out.trials.iter().all(best));
        for pair in out.trials.windows(2) {
            assert_eq!(pair[1].damping, 2.0 * pair[0].damping);
            assert!(pair[1].roughness < pair[0].roughness && pair[1].misfit > pair[0].misfit);
        }
        assert!(out.trials[0].prediction_misfit > out.trials[0].misfit);
    }
    assert!(
        same.damping > 10.0 * varied.damping,
        "{} {}",
        same.damping,
        varied.damping
    );
}

/// Without bootstrap samples, so that the draws do not matter.
#[test]
fn the_damping_goes_from_groups_alone_to_all_in_one() {
    let groups = |g: u64| faults_of(g, &turned(0.4, 20.0 * g as f64), 15, 5.0, 0.0, true);
    let row = Row::new((0..4).map(groups).collect());
    let alone: Vec<Output> = (0..4).map(|g| groups(g).run(&params(0))).collect();
    let none = Array2::zeros((0, 2));
    let untied = row.run_with(none.view(), None, &params(0));
    let zero = row.run(Some(0.0), &params(0));
    // (by their text, as NaN is not equal to itself)
    let text = |s: &[GroupStress]| format!("{s:?}");
    let stresses: Vec<_> = alone.iter().map(|o| o.stress.clone()).collect();
    assert_eq!(text(&untied.stresses), text(&stresses));
    assert_eq!(text(&zero.stresses), text(&stresses));
    assert!(untied.trials.is_empty() && untied.damping.is_nan() && zero.damping == 0.0);
    let together = row.all.run(&params(0)).stress;
    for (weak, strong) in [(1e-9, 1e9), (f64::from_bits(1), f64::MAX)] {
        let [weak, strong] = [weak, strong].map(|d| row.run(Some(d), &params(0)));
        for g in 0..4 {
            assert!(apart(&weak.stresses[g], &alone[g].stress) < 1e-6);
            assert!(apart(&strong.stresses[g], &together) < 1e-6);
        }
    }
    assert!(alone.iter().all(|o| apart(&o.stress, &together) > 0.05));
}

/// Two groups with an empty one between them are tied half as much as
/// neighbours are.
#[test]
fn an_empty_group_passes_the_damping_on() {
    let [a, b] = [0, 1].map(|g| faults_of(g, &turned(0.4, 40.0 * g as f64), 15, 5.0, 0.0, true));
    let mut row = Row::new(vec![a, Group::new(&[], 0.5), b]);
    let between = row.run(Some(6.0), &params(0));
    assert_eq!(between.group, [0, 2]);
    row.neighbors = Array2::from_shape_vec((2, 2), vec![0, 2, 2, 0]).unwrap();
    let beside = row.run(Some(3.0), &params(0));
    for (a, b) in between.stresses.iter().zip(&beside.stresses) {
        assert!(apart(a, b) < 1e-9);
    }
    assert!(apart(&between.stresses[0], &between.stresses[1]) > 0.01);
}

/// Mechanisms that determine no stress alone get one from their neighbours.
#[test]
fn few_mechanisms_need_neighbours() {
    let few = || Group::new(&[(33.0, 48.0, -71.0), (120.0, 80.0, 10.0)], 0.5);
    let enough = || faults(&oblique(0.5), 40, 5.0, 0.0, true);
    let row = Row::new(vec![enough(), few(), few()]);
    let out = row.run_with(
        row.neighbors.view().split_at(ndarray::Axis(0), 1).0,
        None,
        &params(50),
    );
    assert_eq!(out.group, [0, 1, 2]);
    let [_, tied, alone] = &out.stresses[..] else {
        unreachable!()
    };
    assert!(tied.axes[0].uncertainty > 0.0);
    assert!(alone.tensor.iter().all(|v| v.is_nan()) && alone.misfit_angle.is_nan());
    assert_eq!(
        (alone.n_mechanisms, alone.axes[1].uncertainty.is_nan()),
        (2, true)
    );
    let misfits = &out.planes.misfit_angle;
    assert!(
        misfits[..42].iter().all(|a| a.is_finite()) && misfits[42..].iter().all(|a| a.is_nan())
    );
}

/// Neighbours none of which has a mechanism change nothing, whatever the
/// damping, and give nothing to choose it from.
#[test]
fn neighbours_without_mechanisms_say_nothing() {
    let one = faults(&oblique(0.5), 20, 5.0, 0.0, true);
    let row = Row::new(vec![one, Group::new(&[], 0.5), Group::new(&[], 0.5)]);
    let pairs = row.neighbors.view().split_at(ndarray::Axis(0), 1).1;
    let none = Array2::zeros((0, 2));
    let alone = row.run_with(none.view(), None, &params(20));
    let out = row.run_with(pairs, None, &params(20));
    assert!(out.trials.is_empty() && out.damping.is_nan());
    assert_eq!(out.group, [0]);
    assert_eq!(
        format!("{:?}", out.stresses),
        format!("{:?}", alone.stresses)
    );
    for damping in [5e-324, f64::MAX] {
        let e = row.result(pairs, Some(damping), &params(20)).unwrap_err();
        assert!(e.to_string().starts_with("damping: has no effect"), "{e}");
    }
}

/// Nor do empty groups that are neighbours of each other alone.
#[test]
fn a_ring_of_empty_groups_changes_nothing() {
    let pair = |seed| faults_of(seed, &oblique(0.5), 20, 5.0, 0.0, true);
    let empty = || Group::new(&[], 0.5);
    let row = Row::new(vec![pair(1), pair(2), empty(), empty(), empty()]);
    let ring = ndarray::array![[0, 1], [2, 3], [3, 4], [4, 2]];
    let [with, without] =
        [ring.view(), ring.slice(ndarray::s![..1, ..])].map(|n| row.run_with(n, None, &params(20)));
    assert!(with.trials.len() > 1);
    assert_eq!(with, without);
}

/// Mechanisms of one fault repeat one error of the method. Alone, their
/// small uncertainty misses the stress. Between groups of varied faults it is
/// large, holds the stress, and is not smaller for more of them.
#[test]
fn mechanisms_of_one_kind_count_as_one() {
    let truths: Vec<Stress> = (0..3).map(|g| turned(0.5, 15.0 * f64::from(g))).collect();
    let one_fault = |seed: u64, n: usize| {
        let mut rng = Rng::new(seed);
        let normal = unit(&[rng.normal(), rng.normal(), rng.normal()]);
        let slip = unit(&truths[1].traction(&normal).1);
        let one = |_| {
            let about = [0; 3].map(|_| 10f64.to_radians() * rng.normal());
            vectors_to_sdr(&turn(&normal, &about), &turn(&slip, &about))
        };
        Group::new(&(0..n).map(one).collect::<Vec<_>>(), 0.5)
    };
    let mut held = [0; 2];
    let mut cones = [0.0; 3];
    for seed in 0..20 {
        for (k, n) in [15, 60].into_iter().enumerate() {
            let row = Row::new(vec![
                faults_of(100 + seed, &truths[0], 30, 10.0, 0.0, true),
                one_fault(seed, n),
                faults_of(200 + seed, &truths[2], 30, 10.0, 0.0, true),
            ]);
            let out = row.run(None, &params(200));
            let [side, middle, _] = &out.stresses[..] else {
                unreachable!()
            };
            cones[k] += middle.axes[0].uncertainty / 20.0;
            cones[2] += side.axes[0].uncertainty / 40.0;
            let hold = |s: &GroupStress| errors(s, &truths[1])[0] <= s.axes[0].uncertainty;
            held[1] += usize::from(hold(middle));
            held[0] += usize::from(hold(&row.run(Some(0.0), &params(200)).stresses[1]));
        }
    }
    assert!(held[0] < 24 && held[1] >= 37, "{held:?} of 40");
    let [few, many, varied] = cones;
    assert!(few.min(many) > 1.4 * varied, "{cones:?}");
    assert!(many > 0.8 * few, "{cones:?}");
    // Beside empty groups only, it is as it is alone.
    let varied = faults(&truths[0], 30, 10.0, 0.0, true);
    let row = Row::new(vec![varied, one_fault(1, 40), Group::new(&[], 0.5)]);
    let pairs = row.neighbors.view().split_at(ndarray::Axis(0), 1).1;
    let none = Array2::zeros((0, 2));
    let [beside, alone] = [pairs, none.view()].map(|n| row.run_with(n, None, &params(50)));
    assert!(beside.trials.is_empty() && beside.stresses == alone.stresses);
    assert!(beside.stresses[1].axes[0].uncertainty < 20.0);
}

/// Two conjugate sets of faults are not of one kind: with neighbours, an
/// ordinary strike-slip volume knows its stress as well as alone.
#[test]
fn conjugate_faults_count_one_by_one() {
    let mut rng = Rng::new(1);
    let mut volume = |shmax: f64| {
        let one = |i: usize| {
            let mut near = |angle: f64| angle + 5.0 * rng.normal();
            let (side, rake) = [(-30.0, 180.0), (30.0, 0.0)][i % 2];
            (near(shmax + side), 90.0 - near(0.0).abs(), near(rake))
        };
        Group::new(&(0..75).map(one).collect::<Vec<_>>(), 0.5)
    };
    let row = Row::new(vec![volume(10.0), volume(40.0)]);
    let [tied, alone] = [None, Some(0.0)].map(|d| row.run(d, &params(200)).stresses);
    for ((tied, alone), shmax) in tied.iter().zip(&alone).zip([10.0, 40.0]) {
        let both = format!("{tied:?} {alone:?}");
        assert!((tied.shmax_azimuth - shmax).abs() < 3.0, "{both}");
        assert!(
            tied.shmax_uncertainty < 2.0 * alone.shmax_uncertainty,
            "{both}"
        );
        assert!(alone.shmax_uncertainty < 5.0, "{both}");
    }
}

/// Directions turn with the mechanisms, and nothing else changes: the size
/// of a difference does not depend on the coordinates.
#[test]
fn the_damping_does_not_depend_on_the_directions() {
    let groups = |g: u64| faults_of(g, &turned(0.4, 20.0 * g as f64), 10, 5.0, 0.0, true);
    let mut row = Row::new((0..4).map(groups).collect());
    let before = row.run(None, &params(0));
    row.all.strike += 25.0;
    let after = row.run(None, &params(0));
    assert_eq!(before.damping, after.damping);
    for (a, b) in before.stresses.iter().zip(&after.stresses) {
        assert!((a.phi - b.phi).abs() < 1e-7);
        for (a, b) in a.axes.iter().zip(&b.axes) {
            let turn = (b.azimuth - a.azimuth).rem_euclid(360.0);
            assert!((turn - 25.0).abs() < 1e-4 && (a.plunge - b.plunge).abs() < 1e-4);
        }
    }
}

#[test]
fn threads_and_the_order_of_neighbours_change_nothing() {
    let groups = |g: u64| faults_of(g, &turned(0.4, 20.0 * g as f64), 10, 5.0, 0.8, true);
    let row = Row::new((0..5).map(groups).collect());
    let params = Params {
        choose_planes: true,
        n_iterations: 3,
        ..params(40)
    };
    let on = |threads: usize, neighbors: &Array2<i64>| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let run = || row.run_with(neighbors.view(), None, &params);
        pool.build().unwrap().install(run)
    };
    let one = on(1, &row.neighbors);
    assert_eq!(one, on(5, &row.neighbors));
    // each pair twice, once the other way round
    let twice = Array2::from_shape_fn((8, 2), |(i, k)| row.neighbors[(i / 2, (i + k) % 2)]);
    assert_eq!(one, on(1, &twice));
    // the iterations turned some planes, by the stress of their groups
    let first = row.run(
        None,
        &Params {
            choose_planes: false,
            ..params.clone()
        },
    );
    assert_eq!(first.trials, one.trials);
    assert_ne!(first.planes.fault_plane, one.planes.fault_plane);
}

/// The sum over many mechanisms on one plane can carry more rounding than the
/// solver allows for. That is an error with the number of the group, not a
/// stress: more of a correction would decide what the neighbours know, and
/// turn SHmax of the first of these fields by 89 degrees.
#[test]
fn too_many_mechanisms_on_one_plane_are_an_error() {
    let a = [(80.0, 70.0, -60.0)];
    let x = [
        (90.0, 22.5, 30.0),
        (120.0, 67.5, 150.0),
        (330.0, 45.0, 150.0),
    ];
    let opposite = |planes: &[(f64, f64, f64)]| -> Vec<_> {
        let turned =
            |&(s, d, r): &(f64, f64, f64)| (s, d, if r > 0.0 { r - 180.0 } else { r + 180.0 });
        planes.iter().map(turned).collect()
    };
    let copies = || Group::new(&a.repeat(30_000), 1.0);
    let varied = || Group::new(&x.repeat(10_000), 1.0);
    // (their slips cancel, but for those that the neighbour adds)
    let cancelling = [opposite(&a), x.to_vec(), opposite(&x)].concat();
    let cancelling = Group::new(&cancelling.repeat(15_000), 1.0);
    for (groups, damping, bad) in [
        (vec![copies(), varied()], Some(1e-10), 0),
        (vec![copies(), varied()], None, 0),
        (vec![cancelling, copies()], Some(15_000.0), 1),
        (vec![varied(), copies(), copies()], Some(1e6), 1),
    ] {
        let row = Row::new(groups);
        let error = row.result(row.neighbors.view(), damping, &params(2));
        let error = error.unwrap_err();
        assert_eq!(error, SatsiError::Rounding(bad));
        let message = format!("group {bad}: too many of its mechanisms are on the same plane: ");
        assert!(error.to_string().starts_with(&message));
    }
    // Beside an empty group alone, they have no stress, as without neighbours.
    let row = Row::new(vec![copies(), Group::new(&[], 1.0)]);
    let out = row.run_with(row.neighbors.view(), None, &params(2));
    assert!(out.stresses[0].phi.is_nan() && out.trials.is_empty());
}

/// Mechanisms that all differ, but on one plane, fail once a bootstrap sample
/// draws them several times over. Where several samples fail, each in another
/// group, that of the first is named, for any number of threads.
#[test]
fn the_group_of_the_first_sample_that_fails_is_named() {
    let x = [
        (90.0, 22.5, 30.0),
        (120.0, 67.5, 150.0),
        (330.0, 45.0, 150.0),
    ];
    let fault = |strike: f64, dip: f64, n: usize| {
        let rake = |k: usize| -90.0 + 60.0 * k as f64 / (n - 1) as f64;
        Group::new(
            &(0..n).map(|k| (strike, dip, rake(k))).collect::<Vec<_>>(),
            1.0,
        )
    };
    // (the second field has the failure of its group 1 alone)
    for (last, group) in [((80.0, 70.0), 2), ((0.0, 90.0), 1)] {
        let row = Row::new(vec![
            Group::new(&x.repeat(5), 1.0),
            fault(80.0, 70.0, 7_500),
            fault(last.0, last.1, 10_000),
        ]);
        let run = |n_bootstrap: usize, threads: usize| {
            let params = params(n_bootstrap);
            let run = || row.result(row.neighbors.view(), Some(1.0), &params).err();
            on_threads(threads, run)
        };
        assert_eq!(run(0, 1), None);
        let error = run(20, 1);
        assert_eq!(error, run(20, 3));
        // (which sample is the first depends on the last bits)
        if exact_golden() {
            assert_eq!(error, Some(SatsiError::Rounding(group)));
        }
    }
}

/// The digest of every value of the result.
fn digest(out: &FieldOutput) -> u64 {
    let mut h = Fnv::new();
    for s in &out.stresses {
        h.u64(s.n_mechanisms as u64);
        h.f64s(&s.tensor);
        for a in &s.axes {
            h.f64s(&[a.azimuth, a.plunge, a.uncertainty]);
        }
        h.f64s(&[s.shmax_azimuth, s.shmax_uncertainty, s.phi]);
        h.f64s(&[s.phi_uncertainty, s.misfit_angle]);
        h.f64s(&[s.condition_number, s.plane_spread]);
    }
    for t in &out.trials {
        h.f64s(&[t.damping, t.misfit, t.roughness, t.prediction_misfit]);
    }
    let p = &out.planes;
    h.i64s(&out.group);
    h.i64s(&p.fault_plane);
    for column in [&p.strike, &p.dip, &p.rake, &p.probability, &p.misfit_angle] {
        h.f64s(column);
    }
    h.f64s(&[out.damping]);
    h.finish()
}

/// Few and many groups give the results recorded: one stress on every platform,
/// and by the rule of `SEIS_GOLDEN_EXACT` the digests, recorded with
/// `--release` (a debug build rounds the second otherwise, and so do other
/// math functions of the system than those of the CI).
#[test]
fn golden_fields() {
    let cases = [
        (
            6,
            None,
            0x26eb_e8eb_e477_2cfe,
            [0.570661103523, 57.549916780386, 9.817657582461],
        ),
        (
            1100,
            Some(2.0),
            0x49e8_4f09_3085_f5c9,
            [0.650498775985, 62.432289641350, 17.954457660153],
        ),
    ];
    for (n, damping, expected, [phi, shmax, uncertainty]) in cases {
        let one = |g: u64| {
            let truth = turned(0.4, 7.0 * (g % 9) as f64);
            let mut group = faults_of(g, &truth, 1 + (g % 5) as usize, 10.0, 0.0, true);
            // (their last bits depend on how the test is compiled)
            for angles in [&mut group.strike, &mut group.dip, &mut group.rake] {
                angles.mapv_inplace(|v| (1000.0 * v).round() / 1000.0);
            }
            group
        };
        let row = Row::new((0..n).map(one).collect());
        let params = Params {
            choose_planes: true,
            n_iterations: 1,
            ..params(8)
        };
        let out = on_threads(3, || row.run(damping, &params));
        let s = &out.stresses[4];
        assert!((s.phi - phi).abs() < 1e-6, "{n}: {}", s.phi);
        assert!(
            (s.shmax_azimuth - shmax).abs() < 1e-4,
            "{n}: {}",
            s.shmax_azimuth
        );
        assert!(
            (s.shmax_uncertainty - uncertainty).abs() < 1e-4,
            "{n}: {}",
            s.shmax_uncertainty
        );
        if exact_golden() {
            assert_eq!(digest(&out), expected, "{n}: {:#x}", digest(&out));
        }
    }
}

#[test]
fn invalid_groups_are_an_error() {
    let all = faults(&oblique(0.5), 3, 0.0, 0.0, false);
    let message =
        |group: Vec<i64>, n_groups: usize, pairs: Vec<i64>, columns: usize, damping: f64| {
            let neighbors =
                Array2::from_shape_vec((pairs.len() / columns, columns), pairs).unwrap();
            let group = Array1::from(group);
            let groups = Groups {
                group: group.view(),
                n_groups,
                neighbors: neighbors.view(),
            };
            let error = run_field(&all.view(), &groups, Some(damping), &params(0)).unwrap_err();
            error.to_string()
        };
    for (error, expected) in [
        (
            message(vec![0, 1], 2, vec![], 2, 1.0),
            "group: must have length 3",
        ),
        (message(vec![0, 2, 1], 2, vec![], 2, 1.0), "group[1]"),
        (message(vec![0, -1, 1], 2, vec![], 2, 1.0), "group[1]"),
        (
            message(vec![0; 3], MAX_GROUPS + 1, vec![], 2, 1.0),
            "n_groups",
        ),
        (
            message(vec![0; 3], 2, vec![0, 1, 1], 3, 1.0),
            "neighbors, columns",
        ),
        (
            message(vec![0; 3], 2, vec![0, 1, 1, 2], 2, 1.0),
            "neighbors[",
        ),
        (
            message(vec![0; 3], 2, vec![0, 1, 1, 1], 2, 1.0),
            "neighbors[1]",
        ),
        (message(vec![0; 3], 2, vec![0, 1], 2, -1.0), "damping"),
        (message(vec![0; 3], 2, vec![0, 1], 2, f64::NAN), "damping"),
        // (group 1 has no mechanism)
        (
            message(vec![0; 3], 2, vec![0, 1], 2, 1.0),
            "damping: has no effect",
        ),
        (
            message(vec![0, 1, 1], 2, vec![], 2, 0.0),
            "damping: has no effect",
        ),
    ] {
        assert!(error.starts_with(expected), "{error} for {expected}");
    }
}
