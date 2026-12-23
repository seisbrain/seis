//! What holds for any mesh: energy, reciprocity, symmetry, threads, checks.

use proptest::prelude::*;
use seis_specfem2d::mesh::VOID;
use seis_specfem2d::{
    Band, Error, MAX_COURANT, Material, Mesh, Probe, Quantity, Settings, Source, Waves, memory,
    simulate,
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
    pulse_of(steps, 1e-3)
}

/// The same with steps of `dt` s.
fn pulse_of(steps: usize, dt: f64) -> Vec<f64> {
    (0..steps)
        .map(|k| {
            let a = (std::f64::consts::PI * 5.0 * (k as f64 * dt - 0.25)).powi(2);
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

/// Water over rock with attenuation.
fn sea() -> Mesh {
    let rock = Material {
        qp: 60.0,
        qs: 30.0,
        ..ROCK
    };
    mesh_of(12, 8, 12.0, true, rock, WATER)
}

#[test]
fn a_shot_in_water_and_a_push_on_rock_can_be_swapped() {
    // the pressure of a force and the motion of an explosion: with
    // p = -kappa div u, an explosion of rate g gives the velocity that a
    // force g gives as minus the pressure over the modulus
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
    // from rock that relaxes to such rock through water, to rounding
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
    let rock = Material {
        qp: 60.0,
        qs: 30.0,
        ..ROCK
    };
    for m in [
        mesh(70, 6, 10.0, true),
        mesh_of(70, 6, 10.0, true, rock, WATER),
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
fn the_first_bad_probe_is_named() {
    let m = mesh(4, 4, 0.0, false);
    let s = settings(Waves::Psv, 10);
    let mut probes = vec![read(300.0, 390.0, [1.0, 0.0, 0.0]); 3];
    probes.extend((0..3000).map(|k| read(-1.0 - f64::from(k), 0.0, [1.0, 0.0, 0.0])));
    for _ in 0..20 {
        let got = on_threads(4, || {
            simulate(
                &m,
                &[push(120.0, 130.0, [1.0, 0.0, 0.0])],
                &pulse(10),
                &probes,
                Quantity::Velocity,
                &s,
            )
        });
        let text = got.unwrap_err().to_string();
        assert!(text.starts_with("receivers[3]: (-1, 0) m"), "{text}");
    }
}

/// Elements of about 50 m whose corners are moved by up to `by`, always the
/// same way; the sides stay vertical and the bottom flat.
fn rough(nx: usize, nz: usize, by: f64, rock: Material) -> Mesh {
    let mut state = 7u64;
    let mut shift = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        by * ((state >> 33) as f64 / (1u64 << 30) as f64 - 1.0)
    };
    let mut corners = Vec::new();
    for iz in 0..=nz {
        for ix in 0..=nx {
            let (a, b) = (shift(), shift());
            corners.push([
                50.0 * ix as f64 + if ix == 0 || ix == nx { 0.0 } else { a },
                50.0 * iz as f64 + if iz == 0 { 0.0 } else { b },
            ]);
        }
    }
    Mesh::new(nx, nz, corners, vec![0; nx * nz], vec![rock]).unwrap()
}

#[test]
fn the_longest_step_is_stable() {
    // an impulse, which has every frequency, between free edges for thousands
    // of steps, and with edges that absorb, also a rough top
    let steps = 10_000;
    for (by, part) in [
        (0.0, 0.05),
        (0.0, 0.86),
        (12.0, 0.05),
        (12.0, 0.577),
        (12.0, 0.86),
    ] {
        let m = rough(
            4,
            4,
            by,
            Material {
                vs: part * ROCK.vp,
                ..ROCK
            },
        );
        for (waves, way) in [(Waves::Psv, [1.0, 0.0, 0.5]), (Waves::Sh, [0.0, 1.0, 0.0])] {
            for absorbing in [[false; 4], [true; 4]] {
                let s = Settings {
                    dt: MAX_COURANT * m.crossing_time(),
                    steps,
                    absorbing,
                    ..settings(waves, 1)
                };
                let mut series = vec![0.0; steps];
                series[0] = 1.0;
                let force = [push(120.0, 130.0, way)];
                let probe = [read(80.0, 60.0, way), read(130.0, 175.0, way)];
                let v = simulate(&m, &force, &series, &probe, Quantity::Velocity, &s).unwrap();
                let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for trace in v.chunks(steps) {
                    let (early, late) = (peak(&trace[..1700]), peak(&trace[8300..]));
                    let most = if absorbing[0] { 0.5 } else { 1.5 };
                    assert!(
                        late < most * early,
                        "{by} {part} {waves:?} {early:e} {late:e}"
                    );
                }
                // and no longer one is let through
                let s = Settings {
                    dt: 1.001 * s.dt,
                    ..s
                };
                let e = simulate(&m, &force, &series, &probe, Quantity::Velocity, &s).unwrap_err();
                assert!(e.to_string().contains("dt: must be at most"), "{e}");
            }
        }
    }
}

#[test]
fn the_longest_step_is_stable_where_water_touches_soil() {
    // (with half the crossing time as a step this grew to 1e87)
    let soil = Material {
        vp: 1650.0,
        vs: 450.0,
        density: 1650.0,
        qp: 30.0,
        qs: 30.0,
    };
    let corners = (0..=8)
        .flat_map(|iz| (0..=8).map(move |ix| [5.0 * f64::from(ix), 5.0 * f64::from(iz)]))
        .collect();
    let cell = (0..64).map(|k| i64::from(k >= 32)).collect();
    let m = Mesh::new(8, 8, corners, cell, vec![soil, WATER]).unwrap();
    let steps = 4000;
    let mut series = vec![0.0; steps];
    series[0] = 1.0;
    for absorbing in [[false; 4], [true, true, true, false]] {
        let s = Settings {
            dt: MAX_COURANT * m.crossing_time(),
            absorbing,
            ..settings(Waves::Psv, steps)
        };
        let force = [push(21.0, 18.0, [0.3, 0.0, 1.0])];
        let probe = [read(17.0, 16.0, [1.0, 0.0, 1.0])];
        let v = simulate(&m, &force, &series, &probe, Quantity::Velocity, &s).unwrap();
        let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak(&v[3500..]) < 1.5 * peak(&v[..1000]));
    }
}

#[test]
fn a_fluid_is_not_attenuated() {
    let corners = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]];
    for wet in [
        Material { qp: 90.0, ..WATER },
        Material { qs: 90.0, ..WATER },
    ] {
        let e = Mesh::new(1, 1, corners.clone(), vec![0], vec![wet]).unwrap_err();
        assert!(e.to_string().contains("fluids are not attenuated"), "{e}");
    }
}

#[test]
fn a_motion_too_large_for_numbers_is_an_error() {
    let m = mesh(4, 4, 0.0, false);
    let got = simulate(
        &m,
        &[push(120.0, 130.0, [1e250, 0.0, 0.0])],
        &[1.0; 10],
        &[read(120.0, 130.0, [1.0, 0.0, 0.0])],
        Quantity::Velocity,
        &settings(Waves::Psv, 10),
    );
    assert!(matches!(got, Err(Error::TooLarge(_))), "{got:?}");
}

#[test]
fn a_mesh_is_measured() {
    let m = row(4, 3);
    // elements of 50 m, one wavelength of S long
    assert!((m.resolved_frequency(1.0) - ROCK.vs / 50.0).abs() < 1e-12);
    assert!((m.resolved_frequency(2.0) - ROCK.vs / 100.0).abs() < 1e-12);
    let (across, within) = (memory(&m, Waves::Sh), memory(&m, Waves::Psv));
    // at least four fields of one and of two values
    assert!(across > 4 * 8 * m.n_points() && within > 2 * 4 * 8 * m.n_points());
    assert!(within < 10 * across);
}

/// A row of elements of 50 m in uniform rock.
fn row(nx: usize, nz: usize) -> Mesh {
    let corners = (0..=nz)
        .flat_map(|iz| (0..=nx).map(move |ix| [50.0 * ix as f64, 50.0 * iz as f64]))
        .collect();
    Mesh::new(nx, nz, corners, vec![0; nx * nz], vec![ROCK]).unwrap()
}

/// The forces of a sheet across the rows of elements of 50 m at `x`, 1 N along
/// `way` for each m².
fn sheet(x: f64, nz: usize, way: [f64; 3]) -> Vec<Source> {
    let heights = [0.0, 0.5 - (3.0f64 / 28.0).sqrt(), 0.5];
    let mut out = Vec::new();
    for iz in 0..nz {
        for (h, w) in heights.iter().zip([0.05, 49.0 / 180.0, 32.0 / 90.0]) {
            let z = |h: f64| 50.0 * (iz as f64 + h);
            out.push(push(x, z(*h), way.map(|f| 50.0 * w * f)));
            if *h < 0.5 {
                out.push(push(x, z(1.0 - h), way.map(|f| 50.0 * w * f)));
            }
        }
    }
    out
}

/// The motion of a sheet of forces is half the force over density times
/// velocity, late by the way over the velocity.
fn plane_wave(k: usize, dt: f64, way: f64, speed: f64) -> f64 {
    let a = std::f64::consts::PI * 5.0 * (k as f64 * dt - 0.25 - way / speed);
    0.5 / (ROCK.density * speed) * (1.0 - 2.0 * a * a) * (-a * a).exp()
}

#[test]
fn plane_p_and_sv_waves_are_exact() {
    // in the middle of a high section, before the waves of its ends arrive
    let (m, steps, dt) = (row(6, 80), 1160, 5e-4);
    for (way, speed) in [([1.0, 0.0, 0.0], ROCK.vp), ([0.0, 0.0, 1.0], ROCK.vs)] {
        let sources = sheet(110.0, 80, way);
        let s = Settings {
            dt,
            absorbing: [true, true, false, false],
            ..settings(Waves::Psv, steps)
        };
        let series = pulse_of(steps, dt).repeat(sources.len());
        let probe = [read(220.0, 2010.0, way)];
        let v = simulate(&m, &sources, &series, &probe, Quantity::Velocity, &s).unwrap();
        for (k, v) in v.iter().enumerate() {
            let want = plane_wave(k, dt, 110.0, speed);
            let most = 0.5 / (ROCK.density * speed);
            assert!((v - want).abs() < 5e-3 * most, "{k}: {v:e} {want:e}");
        }
    }
}

#[test]
fn a_plane_sh_wave_is_exact_and_leaves_through_the_sides() {
    let m = row(40, 1);
    let sheet = sheet(700.0, 1, [0.0, 1.0, 0.0]);
    let (steps, dt) = (3600, 5e-4);
    let series = pulse_of(steps, dt).repeat(sheet.len());
    let probes = [125.0, 1330.0].map(|x| read(x, 20.0, [0.0, 1.0, 0.0]));
    let s = Settings {
        dt,
        absorbing: [true, true, false, false],
        ..settings(Waves::Sh, steps)
    };
    let v = simulate(&m, &sheet, &series, &probes, Quantity::Velocity, &s).unwrap();
    let most = 0.5 / (ROCK.density * ROCK.vs);
    for (trace, x) in v.chunks(steps).zip([125.0f64, 1330.0]) {
        for (k, v) in trace.iter().enumerate() {
            let want = plane_wave(k, dt, (x - 700.0).abs(), ROCK.vs);
            // (what comes back from a side would arrive at the end)
            assert!((v - want).abs() < 2e-3 * most, "{x} {k}: {v:e} {want:e}");
        }
    }
}

#[test]
fn head_on_waves_leave_through_an_absorbing_edge() {
    // near the right edge, P from a force along x and S from one along z
    // are the waves of a section that goes on
    // (the waves are circles, so 5 % come back; with vp and vs swapped it
    // would be a quarter)
    let far = [false, true, true, true];
    for way in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
        let go = |nx: usize| {
            simulate(
                &row(nx, 16),
                &[push(510.0, 410.0, way)],
                &pulse_of(1240, 5e-4),
                &[read(980.0, 410.0, way)],
                Quantity::Velocity,
                &Settings {
                    absorbing: far,
                    dt: 5e-4,
                    ..settings(Waves::Psv, 1240)
                },
            )
            .unwrap()
        };
        let (near, on) = (go(20), go(28));
        assert!(off(&on, &near) < 0.07, "{way:?} {}", off(&on, &near));
    }
}

#[test]
fn a_moment_is_a_pair_of_forces() {
    let m = mesh(12, 8, 9.0, false);
    let (x, z, h) = (560.0, 340.0, 0.5);
    let probes = [
        read(300.0, 760.0, [1.0, 1.0, 0.0]),
        read(830.0, 420.0, [0.0, 1.0, 1.0]),
    ];
    // the parts of the moment tensor (xx, zz, xz, xy, yz): force and arm; the
    // xz part is two pairs
    let (ex, ey, ez) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let along = ([h, 0.0], [0.0, h]);
    for (part, pairs) in [
        vec![(ex, along.0)],
        vec![(ez, along.1)],
        vec![(ex, along.1), (ez, along.0)],
        vec![(ey, along.0)],
        vec![(ey, along.1)],
    ]
    .into_iter()
    .enumerate()
    {
        let waves = if part < 3 { Waves::Psv } else { Waves::Sh };
        let go = |sources: &[Source]| {
            let series = pulse(700).repeat(sources.len());
            let s = settings(waves, 700);
            simulate(&m, sources, &series, &probes, Quantity::Displacement, &s).unwrap()
        };
        let mut moment = push(x, z, [0.0; 3]);
        moment.moment[part] = 1.0;
        let forces: Vec<Source> = pairs
            .iter()
            .flat_map(|&(f, [a, b])| {
                [0.5, -0.5].map(|s| push(x + s * a, z + s * b, f.map(|v| 2.0 * s * v / h)))
            })
            .collect();
        let off = off(&go(&[moment]), &go(&forces));
        assert!(off < 1e-4, "part {part}: {off:e}");
    }
}

#[test]
fn a_slanted_absorbing_top_lets_waves_out() {
    // under a slope of 30 degrees, a wave head-on to it: with the part of the
    // edge that couples the components, only a little comes back
    let (nx, slope) = (24usize, 30f64.to_radians().tan());
    let build = |high: f64| {
        let nz = (high / 50.0) as usize;
        let corners = (0..=nz)
            .flat_map(|iz| (0..=nx).map(move |ix| (ix, iz)))
            .map(|(ix, iz)| {
                let x = 50.0 * ix as f64;
                [x, (high + slope * x) * iz as f64 / nz as f64]
            })
            .collect();
        Mesh::new(nx, nz, corners, vec![0; nx * nz], vec![ROCK]).unwrap()
    };
    let (sin, cos) = 30f64.to_radians().sin_cos();
    // 500 m below the middle of the slope, across it, and 60 m below
    let middle = [600.0, 700.0 + slope * 600.0];
    let at = |d: f64| [middle[0] + d * sin, middle[1] - d * cos];
    let (out, along) = ([-sin, 0.0, cos], [cos, 0.0, sin]);
    let go = |high: f64, way: [f64; 3]| {
        let ([x, z], [rx, rz]) = (at(500.0), at(60.0));
        simulate(
            &build(high),
            &[push(x, z, way)],
            &pulse_of(960, 5e-4),
            &[read(rx, rz, out), read(rx, rz, along)],
            Quantity::Velocity,
            &Settings {
                dt: 5e-4,
                absorbing: [true; 4],
                ..settings(Waves::Psv, 960)
            },
        )
        .unwrap()
    };
    for way in [out, along] {
        let (near, on) = (go(700.0, way), go(1300.0, way));
        assert!(off(&on, &near) < 0.04, "{way:?} {}", off(&on, &near));
    }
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
