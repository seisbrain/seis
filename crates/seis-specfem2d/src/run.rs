//! A whole simulation: sources, places where the motion is read, and the
//! steps (`compute_arrays_source.f90`, `compute_add_sources_*`,
//! `write_seismograms.F90`, `iterate_time.F90`).

use crate::gll::{Gll, N, NN};
use crate::mesh::{Mesh, Place};
use crate::solver::{Band, Moduli, Solver};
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
    /// Pressure (Pa), in fluids.
    Pressure,
}

/// One recorded trace: a sum of motions at places, each along a direction
/// `[x, y, z]`, whose length weighs it. Of a pressure, only the first
/// number of the direction counts, as the weight.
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
    /// Where the quality factors and velocities hold.
    pub band: Band,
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
        let Band {
            low,
            high,
            reference,
        } = self.band;
        positive("band low", low)?;
        positive("band high", high)?;
        positive("reference frequency", reference)?;
        require("band high", high, high > low, "must be above its low end")?;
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

fn place(mesh: &Mesh, x: f64, z: f64, fluid: bool, what: &str) -> Result<Place> {
    all_finite(what, &[x, z])?;
    mesh.locate(x, z, |m| m.fluid() == fluid)
        .ok_or_else(|| Error::Place(format!("{what}: ({x}, {z}) m is not inside the mesh")))
}

/// What each source pushes, for 1 of its time function: on the solid field
/// and on the fluid field.
fn pushes(mesh: &Mesh, g: &Gll, settings: &Settings, k: usize, s: &Source) -> Result<[Weights; 2]> {
    let waves = settings.waves;
    let name = format!("sources[{k}]");
    all_finite(&name, s.force.iter().chain(&s.moment))?;
    let p = place(mesh, s.x, s.z, false, &name)?;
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
    let m = mesh.material(p.element).copied();
    if let Some(m) = m.filter(crate::Material::fluid) {
        if waves == Waves::Sh || fx != 0.0 || fz != 0.0 || xz != 0.0 || xx != zz {
            return bad("in a fluid only an explosion (xx = zz) can act");
        }
        // a moment is a stress, which the modulus of an instant change turns
        // into a change of volume
        let at = points(0, 1);
        let modulus = Moduli::new(&m, &settings.band, settings.dt)?.bulk;
        return Ok([
            Vec::new(),
            (0..NN).map(|q| (at(q), -xx / modulus * value[q])).collect(),
        ]);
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
    Ok([out, Vec::new()])
}

/// The values a probe adds up, of the solid field and of the fluid field.
fn reads(
    mesh: &Mesh,
    g: &Gll,
    waves: Waves,
    quantity: Quantity,
    k: usize,
    p: &Probe,
) -> Result<[Weights; 2]> {
    let name = format!("receivers[{k}]");
    let mut out = [BTreeMap::<usize, f64>::new(), BTreeMap::new()];
    for &([x, z], way) in &p.terms {
        all_finite(&name, &way)?;
        let most = way.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
        let rule = "must have a direction no longer than 1e100";
        require(&name, most, most <= MAX_WEIGHT, rule)?;
        let at = place(mesh, x, z, quantity == Quantity::Pressure, &name)?;
        let [value, dx, dz] = mesh.weights(g, &at);
        let fluid = mesh
            .material(at.element)
            .copied()
            .filter(crate::Material::fluid);
        if quantity == Quantity::Pressure && fluid.is_none() {
            return Err(Error::Place(format!(
                "{name}: pressure is recorded in fluids, and ({x}, {z}) m is in a solid"
            )));
        }
        for q in 0..NN {
            let n = mesh.point(at.element, q % N, q / N);
            let mut add = |field: usize, n: usize, w: f64| *out[field].entry(n).or_default() += w;
            match (fluid, waves) {
                // SH waves do not enter a fluid
                (Some(_), Waves::Sh) => {}
                (Some(_), _) if quantity == Quantity::Pressure => add(1, n, -way[0] * value[q]),
                (Some(m), _) => add(1, n, (way[0] * dx[q] + way[2] * dz[q]) / m.density),
                (None, Waves::Sh) => add(0, n, way[1] * value[q]),
                (None, _) => {
                    add(0, 2 * n, way[0] * value[q]);
                    add(0, 2 * n + 1, way[2] * value[q]);
                }
            }
        }
    }
    Ok(out.map(|w| {
        let mut w: Weights = w.into_iter().filter(|(_, w)| *w != 0.0).collect();
        w.shrink_to_fit();
        w
    }))
}

/// The largest acceleration (solids) and pressure (fluids) that are let
/// through, from what the forces give the points they act on. Where a wave goes
/// from one kind of matter into the other, its pressure is acceleration times
/// density, velocity and a time between a step and the whole run.
fn largest(mesh: &Mesh, [solid, fluid]: [f64; 2], dt: f64, steps: usize) -> [f64; 2] {
    let stiff = mesh.materials().iter().map(|m| m.density * m.vp);
    let (low, high) = stiff.fold((f64::MAX, 0.0f64), |(a, b), z| (a.min(z), b.max(z)));
    let long = dt * steps as f64;
    [solid + fluid / (low * dt), fluid + solid * high * long]
        .map(|most| (MOST_GROWTH * most).min(MOST))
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
/// For settings, sources or places that are not allowed, attenuation that
/// cannot be, and a simulation that becomes unstable.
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
    if waves == Waves::Sh && quantity == Quantity::Pressure {
        return Err(CheckError::value("quantity", "SH waves have no pressure").into());
    }
    let values = sources.len().saturating_mul(steps);
    check_size("source time functions", values, MAX_VALUES)?;
    require_len("source time functions", series.len(), values)?;
    all_finite("source time functions", series)?;
    let samples = (steps - 1) / every + 1;
    let total = probes.len().saturating_mul(samples);
    check_size("output", total, MAX_VALUES)?;
    let g = Gll::default();
    let pushes: Vec<[Weights; 2]> = sources
        .iter()
        .enumerate()
        .map(|(k, s)| self::pushes(mesh, &g, settings, k, s))
        .collect::<Result<_>>()?;
    let reads: Vec<[Weights; 2]> = probes
        .par_iter()
        .enumerate()
        .map(|(k, p)| self::reads(mesh, &g, waves, quantity, k, p))
        .collect::<Vec<_>>()
        .into_iter()
        // (one by one, so that the error is that of the first bad probe)
        .collect::<Result<_>>()?;
    let mut data = Vec::new();
    data.try_reserve_exact(total).map_err(|_| {
        CheckError::new(Kind::TooLarge, "output", "must fit in the memory").got(total)
    })?;
    data.resize(total, 0.0);

    let mut solver = Solver::new(mesh, waves, &settings.band, settings.absorbing, dt)?;
    let (mut on_solid, mut on_fluid) = (Vec::new(), Vec::new());
    let mut kick = [0.0f64; 2];
    for (k, weights) in pushes.iter().enumerate() {
        let peak = series[k * steps..(k + 1) * steps]
            .iter()
            .fold(0.0, |m: f64, v| m.max(v.abs()));
        for (sum, k) in kick.iter_mut().zip(solver.kick(weights)) {
            *sum += k * peak;
        }
    }
    let most = largest(mesh, kick, dt, steps);
    for step in 0..steps {
        on_solid.clear();
        on_fluid.clear();
        for (k, [solid, fluid]) in pushes.iter().enumerate() {
            let f = series[k * steps + step];
            if f != 0.0 {
                on_solid.extend(solid.iter().map(|&(n, w)| (n, w * f)));
                on_fluid.extend(fluid.iter().map(|&(n, w)| (n, w * f)));
            }
        }
        solver.step(&on_solid, &on_fluid);
        if step % every == 0 {
            let fields = [&solver.solid, &solver.fluid].map(|f| match quantity {
                Quantity::Displacement => &f.u,
                Quantity::Velocity => &f.v,
                Quantity::Acceleration | Quantity::Pressure => &f.a,
            });
            data.par_chunks_mut(samples)
                .zip(&reads)
                .with_min_len(256)
                .for_each(|(trace, w)| {
                    trace[step / every] = (0..2)
                        .map(|c| w[c].iter().map(|&(n, w)| w * fields[c][n]).sum::<f64>())
                        .sum();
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
