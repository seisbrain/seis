//! A whole simulation: sources, places where the motion is read, and the
//! steps (`compute_arrays_source.f90`, `compute_add_sources_*`,
//! `write_seismograms.F90`, `iterate_time.F90`).

use crate::gll::{Gll, N, NN};
use crate::mesh::{Mesh, Place};
use crate::solver::Solver;
use crate::{Error, Result, Waves};
use rayon::prelude::*;
use seis_check::{CheckError, Kind, all_finite, check_size, positive, require, require_len};
use std::collections::BTreeMap;

/// Most time steps of a simulation.
pub const MAX_STEPS: usize = 50_000_000;
/// Most values in the output, and in the time functions of the sources.
pub const MAX_VALUES: usize = 2_000_000_000;

/// Largest time step over [`Mesh::crossing_time`]. The largest step is 2 over
/// the highest frequency of the discrete ground, which is at most that of its
/// worst element alone. Over all shapes of an element and all velocities the
/// step of one element is at least 0.57 of its crossing time.
pub const MAX_COURANT: f64 = 0.5;

/// How often the motion is searched for values out of bounds (steps).
const WATCH: usize = 500;
/// Most acceleration over what the forces of the sources give the points they
/// act on. Those points are light, a small part of an element, so that waves
/// are far below it, also after many steps between free edges.
pub(crate) const MOST_GROWTH: f64 = 1e3;
/// Largest acceleration at all.
const MOST: f64 = 1e200;
/// Largest part of a probe's direction: with motion below `MOST` a trace stays
/// a number.
const MAX_WEIGHT: f64 = 1e100;

/// A line source.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// Where it is (m).
    pub x: f64,
    /// Up (m).
    pub z: f64,
    /// Force (N/m) along x, across the section (y) and up (z).
    pub force: [f64; 3],
    /// Moment tensor (N·m/m): xx, zz, xz, xy, yz.
    pub moment: [f64; 5],
}

/// What is recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// Displacement (m).
    Displacement,
    /// Velocity (m/s).
    Velocity,
    /// Acceleration (m/s²).
    Acceleration,
}

/// One recorded trace: a sum of motions at places, each along a direction
/// `[x, y, z]`, whose length weighs it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Probe {
    /// The places `(x, z)` (m) and directions.
    pub terms: Vec<([f64; 2], [f64; 3])>,
}

/// How to run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Which waves.
    pub waves: Waves,
    /// Time step (s).
    pub dt: f64,
    /// Number of steps; the first is at the first sample of the sources.
    pub steps: usize,
    /// A sample is recorded every so many steps, from the first.
    pub every: usize,
    /// Whether the left, right, bottom and top edge absorb; the others are free.
    pub absorbing: [bool; 4],
}

impl Settings {
    fn check(&self, mesh: &Mesh) -> Result<()> {
        positive("dt", self.dt)?;
        let most = MAX_COURANT * mesh.crossing_time();
        let rule = format!(
            "must be at most {most:e} s, half the time in which a P wave crosses the points of an element"
        );
        require("dt", self.dt, self.dt <= most, &rule)?;
        check_size("steps", self.steps, MAX_STEPS)?;
        require("steps", self.steps, self.steps > 0, "must be positive")?;
        require("every", self.every, self.every > 0, "must be positive")?;
        Ok(())
    }
}

/// The memory (bytes) a mesh takes with its motion, about, without the time
/// functions of the sources, the probes and the output. The mesh counts three
/// times: here, where the caller has it, and while it is handed over.
pub fn memory(mesh: &Mesh, waves: Waves) -> usize {
    Solver::bytes(mesh, waves) + 3 * mesh.bytes()
}

/// Numbers to multiply the values of a field with.
type Weights = Vec<(usize, f64)>;

fn place(mesh: &Mesh, x: f64, z: f64, what: &str) -> Result<Place> {
    all_finite(what, &[x, z])?;
    mesh.locate(x, z)
        .ok_or_else(|| Error::Place(format!("{what}: ({x}, {z}) m is not inside the mesh")))
}

/// What a source pushes, for 1 of its time function.
fn pushes(mesh: &Mesh, g: &Gll, waves: Waves, k: usize, s: &Source) -> Result<Weights> {
    let name = format!("sources[{k}]");
    all_finite(&name, s.force.iter().chain(&s.moment))?;
    let p = place(mesh, s.x, s.z, &name)?;
    let [value, dx, dz] = mesh.weights(g, &p);
    let points =
        |c: usize, width: usize| move |q: usize| width * mesh.point(p.element, q % N, q / N) + c;
    let [fx, fy, fz] = s.force;
    let [xx, zz, xz, xy, yz] = s.moment;
    let bad = |rule: &str| Err(Error::Place(format!("{name}: {rule}")));
    let (inside, outside) = (
        [fx, fz, xx, zz, xz].iter().any(|&v| v != 0.0),
        [fy, xy, yz].iter().any(|&v| v != 0.0),
    );
    match waves {
        Waves::Psv if outside => {
            return bad("a force or moment across the section makes SH waves, not P-SV");
        }
        Waves::Sh if inside => {
            return bad("a force or moment in the section makes P-SV waves, not SH");
        }
        _ => {}
    }
    let mut out = Vec::new();
    if waves == Waves::Sh {
        let at = points(0, 1);
        out.extend((0..NN).map(|q| (at(q), fy * value[q] + xy * dx[q] + yz * dz[q])));
    } else {
        let (a, b) = (points(0, 2), points(1, 2));
        for q in 0..NN {
            out.push((a(q), fx * value[q] + xx * dx[q] + xz * dz[q]));
            out.push((b(q), fz * value[q] + xz * dx[q] + zz * dz[q]));
        }
    }
    Ok(out)
}

/// The values a probe adds up.
fn reads(mesh: &Mesh, g: &Gll, waves: Waves, k: usize, p: &Probe) -> Result<Weights> {
    let name = format!("receivers[{k}]");
    let mut out = BTreeMap::<usize, f64>::new();
    for &([x, z], way) in &p.terms {
        all_finite(&name, &way)?;
        let most = way.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
        let rule = "must have a direction no longer than 1e100";
        require(&name, most, most <= MAX_WEIGHT, rule)?;
        let at = place(mesh, x, z, &name)?;
        let [value, _, _] = mesh.weights(g, &at);
        for (q, value) in value.iter().enumerate() {
            let n = mesh.point(at.element, q % N, q / N);
            let mut add = |n: usize, w: f64| *out.entry(n).or_default() += w * value;
            if waves == Waves::Sh {
                add(n, way[1]);
            } else {
                add(2 * n, way[0]);
                add(2 * n + 1, way[2]);
            }
        }
    }
    let mut out: Weights = out.into_iter().filter(|(_, w)| *w != 0.0).collect();
    out.shrink_to_fit();
    Ok(out)
}

/// The traces of `probes`, one after the other, `(steps - 1) / every + 1`
/// samples each, from the motion the `sources` make in a mesh at rest.
///
/// `series` holds the time function of each source, one after the other,
/// `steps` values each: its force or moment tensor times the value acts at
/// that step.
///
/// # Errors
///
/// For settings, sources or places that are not allowed, and a simulation
/// that becomes unstable.
pub fn simulate(
    mesh: &Mesh,
    sources: &[Source],
    series: &[f64],
    probes: &[Probe],
    quantity: Quantity,
    settings: &Settings,
) -> Result<Vec<f64>> {
    let Settings {
        waves,
        dt,
        steps,
        every,
        ..
    } = *settings;
    settings.check(mesh)?;
    let values = sources.len().saturating_mul(steps);
    check_size("source time functions", values, MAX_VALUES)?;
    require_len("source time functions", series.len(), values)?;
    all_finite("source time functions", series)?;
    let samples = (steps - 1) / every + 1;
    let total = probes.len().saturating_mul(samples);
    check_size("output", total, MAX_VALUES)?;
    let g = Gll::default();
    let pushes: Vec<Weights> = sources
        .iter()
        .enumerate()
        .map(|(k, s)| self::pushes(mesh, &g, waves, k, s))
        .collect::<Result<_>>()?;
    let reads: Vec<Weights> = probes
        .par_iter()
        .enumerate()
        .map(|(k, p)| self::reads(mesh, &g, waves, k, p))
        .collect::<Vec<_>>()
        .into_iter()
        // (one by one, so that the error is that of the first bad probe)
        .collect::<Result<_>>()?;
    let mut data = Vec::new();
    data.try_reserve_exact(total).map_err(|_| {
        CheckError::new(Kind::TooLarge, "output", "must fit in the memory").got(total)
    })?;
    data.resize(total, 0.0);

    let mut solver = Solver::new(mesh, waves, settings.absorbing, dt);
    let mut push = Vec::new();
    let mut most = 0.0f64;
    for (k, weights) in pushes.iter().enumerate() {
        let peak = series[k * steps..(k + 1) * steps]
            .iter()
            .fold(0.0, |m: f64, v| m.max(v.abs()));
        most += solver.kick(weights) * peak;
    }
    let most = (MOST_GROWTH * most).min(MOST);
    for step in 0..steps {
        push.clear();
        for (k, weights) in pushes.iter().enumerate() {
            let f = series[k * steps + step];
            if f != 0.0 {
                push.extend(weights.iter().map(|&(n, w)| (n, w * f)));
            }
        }
        solver.step(&push);
        if step % every == 0 {
            let field = match quantity {
                Quantity::Displacement => &solver.solid.u,
                Quantity::Velocity => &solver.solid.v,
                Quantity::Acceleration => &solver.solid.a,
            };
            data.par_chunks_mut(samples)
                .zip(&reads)
                .with_min_len(256)
                .for_each(|(trace, w)| {
                    trace[step / every] = w.iter().map(|&(n, w)| w * field[n]).sum();
                });
        }
        if (step % WATCH == WATCH - 1 || step + 1 == steps) && !solver.sound(most) {
            return Err(Error::Unstable {
                time: format!("{:.6}", step as f64 * dt),
                step: format!("{dt:e}"),
            });
        }
    }
    Ok(data)
}
