//! What holds for any mesh: energy, reciprocity, symmetry, threads, checks.

use proptest::prelude::*;
use seis_specfem2d::mesh::VOID;
use seis_specfem2d::{
    Band, Error, Material, Mesh, Probe, Quantity, Settings, Source, Waves, simulate,
};
use seis_testsupport::on_threads;

const ROCK: Material = Material {
    vp: 3000.0,
    vs: 1700.0,
    density: 2300.0,
    qp: f64::INFINITY,
    qs: f64::INFINITY,
};
const SOIL: Material = Material {
    vp: 1500.0,
    vs: 700.0,
    density: 1900.0,
    qp: f64::INFINITY,
    qs: f64::INFINITY,
};

const BAND: Band = Band {
    low: 0.5,
    high: 50.0,
    reference: 5.0,
};

const WATER: Material = Material {
    vp: 1500.0,
    vs: 0.0,
    density: 1000.0,
    ..ROCK
};

/// 100 m elements, inner corners moved by up to `warp` m, with soil on top
/// and maybe a cavity.
fn mesh(nx: usize, nz: usize, warp: f64, cavity: bool) -> Mesh {
    mesh_of(nx, nz, warp, cavity, ROCK, SOIL)
}

fn mesh_of(nx: usize, nz: usize, warp: f64, cavity: bool, below: Material, top: Material) -> Mesh {
    let mut corners = Vec::new();
    for iz in 0..=nz {
        for ix in 0..=nx {
            let inner = ix > 0 && ix < nx && iz > 0;
            let (a, b) = (ix as f64, iz as f64);
            let by = if inner { warp } else { 0.0 };
            corners.push([
                100.0 * a + by * (3.0 * a + b).sin(),
                100.0 * b + by * (2.0 * b - a).cos(),
            ]);
        }
    }
    let mut cell = vec![0; nx * nz];
    cell[(nz - 1) * nx..].fill(1);
    if cavity {
        cell[(nz / 2) * nx + nx / 2] = VOID;
    }
    Mesh::new(nx, nz, corners, cell, vec![below, top]).unwrap()
}

fn settings(waves: Waves, steps: usize) -> Settings {
    Settings {
        waves,
        dt: 1e-3,
        steps,
        every: 1,
        absorbing: [true, true, true, false],
        band: BAND,
    }
}

/// A smooth pulse of 5 Hz, `steps` long.
fn pulse(steps: usize) -> Vec<f64> {
    (0..steps)
        .map(|k| {
            let a = (std::f64::consts::PI * 5.0 * (k as f64 * 1e-3 - 0.25)).powi(2);
            (1.0 - 2.0 * a) * (-a).exp()
        })
        .collect()
}

fn push(x: f64, z: f64, force: [f64; 3]) -> Source {
    Source {
        x,
        z,
        force,
        moment: [0.0; 5],
    }
}

fn read(x: f64, z: f64, way: [f64; 3]) -> Probe {
    Probe {
        terms: vec![([x, z], way)],
    }
}

/// The largest difference over the largest value.
fn off(a: &[f64], b: &[f64]) -> f64 {
    let most = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, |m: f64, v| m.max(v.abs()));
    most(&mut a.iter().zip(b).map(|(a, b)| a - b)) / most(&mut a.iter().copied())
}

#[test]
fn source_and_receiver_can_be_swapped() {
    let m = mesh(12, 8, 12.0, true);
    let (a, b) = ([330.0, 410.0], [940.0, 795.0]);
    for (waves, one, other) in [
        (Waves::Psv, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        (Waves::Psv, [0.6, 0.0, 0.8], [1.0, 0.0, 0.0]),
        (Waves::Sh, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
    ] {
        let go = |s: [f64; 2], f, r: [f64; 2], way| {
            simulate(
                &m,
                &[push(s[0], s[1], f)],
                &pulse(1200),
                &[read(r[0], r[1], way)],
                Quantity::Displacement,
                &settings(waves, 1200),
            )
            .unwrap()
        };
        let (there, back) = (go(a, one, b, other), go(b, other, a, one));
        assert!(off(&there, &back) < 1e-11, "{}", off(&there, &back));
    }
}

/// Water over rock, both with attenuation.
fn sea() -> Mesh {
    let rock = Material {
        qp: 60.0,
        qs: 30.0,
        ..ROCK
    };
    let water = Material { qp: 90.0, ..WATER };
    mesh_of(12, 8, 12.0, true, rock, water)
}

#[test]
fn a_shot_in_water_and_a_push_on_rock_can_be_swapped() {
    // the pressure of a force and the motion of an explosion: with
    // p = -kappa div u, an explosion of rate g gives the velocity that a
    // force g gives as minus the pressure over the modulus, and the
    // attenuating modulus is part of both
    let explosion = |at: [f64; 2]| Source {
        moment: [1.0, 1.0, 0.0, 0.0, 0.0],
        ..push(at[0], at[1], [0.0; 3])
    };
    let run = |m: &Mesh, s: Source, r: Probe, q| {
        let out = settings(Waves::Psv, 1200);
        simulate(m, &[s], &pulse(1200), &[r], q, &out).unwrap()
    };
    let (wet, dry) = ([410.0, 755.0], [930.0, 310.0]);
    let m = mesh_of(12, 8, 12.0, true, ROCK, WATER);
    let there = run(
        &m,
        explosion(wet),
        read(dry[0], dry[1], [0.6, 0.0, 0.8]),
        Quantity::Displacement,
    );
    let back = run(
        &m,
        push(dry[0], dry[1], [0.6, 0.0, 0.8]),
        read(wet[0], wet[1], [1.0; 3]),
        Quantity::Pressure,
    );
    let kappa = WATER.density * WATER.vp * WATER.vp;
    // div u = -p / kappa
    let back: Vec<f64> = back.iter().map(|p| -p / kappa).collect();
    assert!(off(&there, &back) < 1e-11, "{}", off(&there, &back));
    // from rock to rock through water that relaxes, to rounding
    let m = sea();
    let (a, b) = ([330.0, 410.0], [940.0, 520.0]);
    let x = [1.0, 0.0, 0.0];
    let z = [0.0, 0.0, 1.0];
    let one = run(
        &m,
        push(a[0], a[1], x),
        read(b[0], b[1], z),
        Quantity::Displacement,
    );
    let two = run(
        &m,
        push(b[0], b[1], z),
        read(a[0], a[1], x),
        Quantity::Displacement,
    );
    assert!(off(&one, &two) < 1e-10, "{}", off(&one, &two));
}

#[test]
fn water_stays_calm_on_top_and_takes_no_shear() {
    let m = mesh_of(12, 8, 0.0, false, ROCK, WATER);
    let s = settings(Waves::Psv, 900);
    let shot = Source {
        moment: [1.0, 1.0, 0.0, 0.0, 0.0],
        ..push(510.0, 740.0, [0.0; 3])
    };
    let go = |r: Probe, q| simulate(&m, std::slice::from_ref(&shot), &pulse(900), &[r], q, &s);
    let peak = |v: Vec<f64>| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let inside = peak(go(read(700.0, 750.0, [1.0; 3]), Quantity::Pressure).unwrap());
    let top = peak(go(read(700.0, 800.0, [1.0; 3]), Quantity::Pressure).unwrap());
    assert!(inside > 0.0 && top == 0.0, "{inside} {top}");
    // no pressure in rock, no shear source in water, none across it
    assert!(go(read(700.0, 350.0, [1.0; 3]), Quantity::Pressure).is_err());
    for bad in [
        push(510.0, 740.0, [0.0, 0.0, 1.0]),
        Source {
            moment: [1.0, 0.5, 0.0, 0.0, 0.0],
            ..shot.clone()
        },
        Source {
            moment: [1.0, 1.0, 0.1, 0.0, 0.0],
            ..shot.clone()
        },
    ] {
        let r = read(700.0, 350.0, [1.0; 3]);
        assert!(simulate(&m, &[bad], &pulse(900), &[r], Quantity::Velocity, &s).is_err());
    }
}

#[test]
fn nothing_is_gained_or_lost_between_free_edges() {
    // a force that ends leaves the closed block with a steady mean motion:
    // its momentum is the force's sum over time
    let m = mesh(6, 5, 10.0, true);
    let free = Settings {
        absorbing: [false; 4],
        ..settings(Waves::Sh, 4000)
    };
    let mut drive = vec![0.0; 4000];
    for (k, f) in drive.iter_mut().enumerate().take(400) {
        *f = (std::f64::consts::PI * k as f64 / 400.0).sin().powi(2);
    }
    let probes: Vec<Probe> = (0..13)
        .flat_map(|i| (0..11).map(move |j| (i, j)))
        .map(|(i, j)| read(50.0 * i as f64, 50.0 * j as f64, [0.0, 1.0, 0.0]))
        .filter(|p| {
            // the corners were moved, so an edge point may be just outside
            m.locate(p.terms[0].0[0], p.terms[0].0[1], |_| true)
                .is_some()
        })
        .collect();
    let v = simulate(
        &m,
        &[push(140.0, 260.0, [0.0, 1.0, 0.0])],
        &drive,
        &probes,
        Quantity::Velocity,
        &free,
    )
    .unwrap();
    // no point moves faster late than early: no energy comes from nowhere
    let peak = |from: usize, to: usize| {
        v.chunks(4000)
            .flat_map(|t| &t[from..to])
            .fold(0.0f64, |m, v| m.max(v.abs()))
    };
    assert!(peak(3000, 4000) < 1.5 * peak(500, 1500));
    let momentum: f64 = drive.iter().sum::<f64>() * 1e-3;
    let area = 100.0 * 100.0;
    let mass = (24.0 * ROCK.density + 6.0 * SOIL.density - ROCK.density) * area;
    // the mean over time of any point's velocity is that of the block
    for t in v.chunks(4000) {
        let mean = t[1000..].iter().sum::<f64>() / 3000.0;
        assert!(
            (mean * mass / momentum - 1.0).abs() < 0.3,
            "{}",
            mean * mass / momentum
        );
    }
}

#[test]
fn the_same_bits_for_any_number_of_threads() {
    let wet = Material { qp: 90.0, ..WATER };
    let rock = Material {
        qp: 60.0,
        qs: 30.0,
        ..ROCK
    };
    for m in [
        mesh(70, 6, 10.0, true),
        mesh_of(70, 6, 10.0, true, rock, wet),
    ] {
        for waves in [Waves::Psv, Waves::Sh] {
            let force = match waves {
                Waves::Psv => [0.3, 0.0, 1.0],
                Waves::Sh => [0.0, 1.0, 0.0],
            };
            let probes: Vec<Probe> = (0..300)
                .map(|k| read(20.0 * f64::from(k), 455.0, [0.5, 1.0, 1.0]))
                .collect();
            let go = |n| {
                on_threads(n, || {
                    simulate(
                        &m,
                        &[push(3210.0, 300.0, force)],
                        &pulse(400),
                        &probes,
                        Quantity::Velocity,
                        &settings(waves, 400),
                    )
                    .unwrap()
                })
            };
            let one = go(1);
            assert!(one.iter().any(|v| *v != 0.0));
            assert!(go(4) == one && go(7) == one);
        }
    }
}

#[test]
fn bad_input_is_an_error() {
    let m = mesh(4, 4, 0.0, true);
    let good = push(120.0, 130.0, [1.0, 0.0, 0.0]);
    let s = settings(Waves::Psv, 10);
    let go = |source: &Source, series: &[f64], probe: Probe, s: &Settings| {
        simulate(
            &m,
            std::slice::from_ref(source),
            series,
            &[probe],
            Quantity::Velocity,
            s,
        )
    };
    let probe = || read(300.0, 390.0, [1.0, 0.0, 0.0]);
    let series = pulse(10);
    assert_eq!(go(&good, &series, probe(), &s).unwrap().len(), 10);
    for bad in [
        push(500.0, 130.0, [1.0, 0.0, 0.0]),
        push(250.0, 250.0, [1.0, 0.0, 0.0]),
        push(120.0, f64::NAN, [1.0, 0.0, 0.0]),
        push(120.0, 130.0, [f64::INFINITY, 0.0, 0.0]),
        push(120.0, 130.0, [0.0, 1.0, 0.0]),
    ] {
        assert!(go(&bad, &series, probe(), &s).is_err());
    }
    let sh = Settings {
        waves: Waves::Sh,
        ..s
    };
    assert!(go(&good, &series, probe(), &sh).is_err());
    assert!(go(&good, &series[..9], probe(), &s).is_err());
    assert!(go(&good, &series, read(-1.0, 0.0, [1.0; 3]), &s).is_err());
    assert!(go(&good, &series, read(1.0, 0.0, [f64::NAN; 3]), &s).is_err());
    assert!(go(&good, &series, read(1.0, 0.0, [1e300; 3]), &s).is_err());
    for bad in [
        Settings { dt: 0.0, ..s },
        Settings { dt: 1.0, ..s },
        Settings { steps: 0, ..s },
        Settings {
            steps: usize::MAX,
            ..s
        },
        Settings { every: 0, ..s },
    ] {
        assert!(go(&good, &series, probe(), &bad).is_err());
    }
    let late = Settings { every: 20, ..s };
    assert_eq!(go(&good, &series, probe(), &late).unwrap().len(), 1);
}

#[test]
fn a_run_that_grows_without_bound_stops() {
    let m = mesh(4, 4, 0.0, false);
    // just within the check of the step, beyond what is stable
    let s = Settings {
        dt: 0.99 * m.crossing_time(),
        steps: 20_000,
        ..settings(Waves::Psv, 1)
    };
    let mut series = vec![0.0; s.steps];
    series[0] = 1.0;
    let got = simulate(
        &m,
        &[push(120.0, 130.0, [1.0, 0.0, 0.0])],
        &series,
        &[],
        Quantity::Velocity,
        &s,
    );
    assert!(matches!(got, Err(Error::Unstable { .. })), "{got:?}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Motion is linear in the sources, whatever they are.
    #[test]
    fn sources_add_up(
        x in 10.0..990.0f64, z in 10.0..590.0f64,
        moment in proptest::array::uniform3(-1.0..1.0f64), fx in -1.0..1.0f64,
    ) {
        let m = mesh(10, 6, 9.0, false);
        let s = settings(Waves::Psv, 300);
        let one = push(x, z, [fx, 0.0, 0.5]);
        let two = Source {
            moment: [moment[0], moment[1], moment[2], 0.0, 0.0],
            ..push(500.0, 300.0, [0.0; 3])
        };
        let probes = [read(700.0, 590.0, [1.0, 0.0, 0.0]), read(80.0, 80.0, [0.0, 0.0, 1.0])];
        let go = |sources: &[Source]| {
            let series = pulse(300).repeat(sources.len());
            simulate(&m, sources, &series, &probes, Quantity::Displacement, &s).unwrap()
        };
        let sum: Vec<f64> = go(std::slice::from_ref(&one))
            .iter()
            .zip(go(std::slice::from_ref(&two)))
            .map(|(a, b)| a + b)
            .collect();
        prop_assert!(off(&go(&[one, two]), &sum) < 1e-10);
    }
}
