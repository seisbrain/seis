//! The motion of a mesh, step by step: forces of the elements, coupling of
//! fluids and solids, absorbing edges and Newmark's explicit scheme
//! (`compute_forces_viscoelastic.F90`, `compute_forces_viscoacoustic.F90`,
//! `compute_coupling_*`, `compute_stacey_*`, `invert_mass_matrix.F90`,
//! `update_displacement_Newmark.F90`).
//!
//! Solids move by their displacement; fluids by a potential whose gradient
//! over the density is the displacement and whose second derivative in time
//! is minus the pressure.
//!
//! The columns of the mesh are cut into strips, whose number does not depend
//! on the threads. Strips two apart share no point, so that the even ones and
//! then the odd ones run side by side, and every sum has one order: results
//! are the same bits for any number of threads.

use crate::attenuation::{BODIES, Decay, Relaxation, bulk_quality};
use crate::gll::{Gll, N, NN};
use crate::mesh::{Material, Mesh, Side, map};
use crate::{Result, Waves};
use rayon::prelude::*;
use std::ops::Range;

/// Elements computed side by side.
const L: usize = 8;
type Lane = [f64; L];
type Nodes = [Lane; NN];

/// Most strips the columns are cut into.
const STRIPS: usize = 64;

/// Values handled by one task where points do not depend on each other.
const CHUNK: usize = 16_384;

/// Smaller accelerations are set to 0. Ahead of a wave they fall by a factor
/// for each element and would soon be numbers too small for a computer's
/// normal arithmetic, which are many times slower (the original flushes them
/// too).
const NOTHING: f64 = 1e-150;

/// Where the points of `L` elements are, from the first point of the strip.
type Index = [[u32; L]; NN];

/// `C` coefficients at the points of `L` elements: xi_x, xi_z, gamma_x,
/// gamma_z and moduli times weight and Jacobian. Where a strip has no `L`
/// elements left the last is repeated with moduli of 0.
struct Block<const C: usize> {
    index: Index,
    c: [Nodes; C],
}

/// The memory of `L` elements for `F` strains, one after the other for each
/// body, held as it decays to the next step.
struct Memory<const F: usize> {
    e: [[Nodes; BODIES]; F],
    half: [[Lane; BODIES]; F],
    gain: [[Lane; BODIES]; F],
}

impl<const F: usize> Memory<F> {
    fn new() -> Self {
        Self {
            e: [[[[0.0; L]; NN]; BODIES]; F],
            half: [[[0.0; L]; BODIES]; F],
            gain: [[[0.0; L]; BODIES]; F],
        }
    }

    fn set(&mut self, f: usize, lane: usize, d: &Decay) {
        for k in 0..BODIES {
            self.half[f][k][lane] = d.half[k];
            self.gain[f][k][lane] = d.gain[k];
        }
    }

    /// Adds to strain `f` at point `p` what the past leaves of it.
    #[inline(always)]
    fn add(&mut self, f: usize, p: usize, strain: &mut Lane) {
        let now = *strain;
        for k in 0..BODIES {
            let (half, gain) = (&self.half[f][k], &self.gain[f][k]);
            let e = &mut self.e[f][k][p];
            for l in 0..L {
                let g = gain[l] * now[l];
                let total = e[l] + g;
                strain[l] += total;
                // the next step's e, but for its own strain
                e[l] = half[l] * (half[l] * total + g);
            }
        }
    }
}

type SolidPair = (Block<6>, Option<Box<Memory<3>>>);
type ScalarPair = (Block<5>, Option<Box<Memory<2>>>);
type FluidPair = (Block<5>, Option<Box<Memory<1>>>);

/// Neighbouring columns.
struct Strip {
    /// Its points.
    points: Range<usize>,
    /// Solids moving in the section.
    solid: Vec<SolidPair>,
    /// Solids moving across it.
    across: Vec<ScalarPair>,
    fluid: Vec<FluidPair>,
}

type Slopes = [[f64; N]; N];

/// The derivatives of `u` along the two axes of the elements at point `(i, j)`.
#[inline(always)]
fn slopes(u: &Nodes, d: &Slopes, i: usize, j: usize) -> (Lane, Lane) {
    let (mut a, mut b) = ([0.0; L], [0.0; L]);
    for k in 0..N {
        let (r, s) = (d[i][k], d[j][k]);
        let (f, g) = (&u[j * N + k], &u[k * N + i]);
        for l in 0..L {
            a[l] += r * f[l];
            b[l] += s * g[l];
        }
    }
    (a, b)
}

/// What the fluxes `a` and `b` along the two axes give at point `(i, j)`.
#[inline(always)]
fn gather(a: &Nodes, b: &Nodes, d: &Slopes, i: usize, j: usize) -> Lane {
    let mut sum = [0.0; L];
    for k in 0..N {
        let (r, s) = (d[k][i], d[k][j]);
        let (f, g) = (&a[j * N + k], &b[k * N + i]);
        for l in 0..L {
            sum[l] += r * f[l] + s * g[l];
        }
    }
    sum
}

#[inline(always)]
fn read<const C: usize>(index: &Index, u: &[f64], c: usize) -> Nodes {
    let mut out = [[0.0; L]; NN];
    for (out, at) in out.iter_mut().zip(index) {
        for l in 0..L {
            out[l] = u[C * at[l] as usize + c];
        }
    }
    out
}

const ZERO: Nodes = [[0.0; L]; NN];

#[inline(always)]
fn solid_body(blocks: &mut [SolidPair], d: &Slopes, u: &[f64], out: &mut [f64]) {
    for (b, memory) in blocks {
        let (ux, uz) = (read::<2>(&b.index, u, 0), read::<2>(&b.index, u, 1));
        let (mut x1, mut z1, mut x2, mut z2) = (ZERO, ZERO, ZERO, ZERO);
        let [xix, xiz, gax, gaz, bulk, shear] = &b.c;
        for j in 0..N {
            for i in 0..N {
                let p = j * N + i;
                let (xa, xb) = slopes(&ux, d, i, j);
                let (za, zb) = slopes(&uz, d, i, j);
                // the strain: its trace, half the difference and the shear
                let (mut tr, mut dif, mut exz) = ([0.0; L], [0.0; L], [0.0; L]);
                for l in 0..L {
                    let exx = xa[l] * xix[p][l] + xb[l] * gax[p][l];
                    let ezz = za[l] * xiz[p][l] + zb[l] * gaz[p][l];
                    tr[l] = exx + ezz;
                    dif[l] = exx - ezz;
                    exz[l] = xa[l] * xiz[p][l]
                        + xb[l] * gaz[p][l]
                        + za[l] * xix[p][l]
                        + zb[l] * gax[p][l];
                }
                if let Some(m) = memory {
                    m.add(0, p, &mut tr);
                    m.add(1, p, &mut dif);
                    m.add(2, p, &mut exz);
                }
                for l in 0..L {
                    let mean = bulk[p][l] * tr[l];
                    let half = shear[p][l] * dif[l];
                    let (sxx, szz, sxz) = (mean + half, mean - half, shear[p][l] * exz[l]);
                    x1[p][l] = sxx * xix[p][l] + sxz * xiz[p][l];
                    z1[p][l] = sxz * xix[p][l] + szz * xiz[p][l];
                    x2[p][l] = sxx * gax[p][l] + sxz * gaz[p][l];
                    z2[p][l] = sxz * gax[p][l] + szz * gaz[p][l];
                }
            }
        }
        for j in 0..N {
            for i in 0..N {
                let fx = gather(&x1, &x2, d, i, j);
                let fz = gather(&z1, &z2, d, i, j);
                let at = &b.index[j * N + i];
                for l in 0..L {
                    let q = 2 * at[l] as usize;
                    out[q] -= fx[l];
                    out[q + 1] -= fz[l];
                }
            }
        }
    }
}

/// The fluxes of a scalar field, whose gradient `bend` may change.
#[inline(always)]
fn fluxes(
    b: &Block<5>,
    d: &Slopes,
    u: &Nodes,
    mut bend: impl FnMut(usize, &mut Lane, &mut Lane),
) -> [Nodes; 2] {
    let (mut one, mut two) = (ZERO, ZERO);
    let [xix, xiz, gax, gaz, modulus] = &b.c;
    for j in 0..N {
        for i in 0..N {
            let p = j * N + i;
            let (a, c) = slopes(u, d, i, j);
            let (mut gx, mut gz) = ([0.0; L], [0.0; L]);
            for l in 0..L {
                gx[l] = a[l] * xix[p][l] + c[l] * gax[p][l];
                gz[l] = a[l] * xiz[p][l] + c[l] * gaz[p][l];
            }
            bend(p, &mut gx, &mut gz);
            for l in 0..L {
                let (fx, fz) = (modulus[p][l] * gx[l], modulus[p][l] * gz[l]);
                one[p][l] = fx * xix[p][l] + fz * xiz[p][l];
                two[p][l] = fx * gax[p][l] + fz * gaz[p][l];
            }
        }
    }
    [one, two]
}

#[inline(always)]
fn across_body(blocks: &mut [ScalarPair], d: &Slopes, u: &[f64], out: &mut [f64]) {
    for (b, memory) in blocks {
        let u = read::<1>(&b.index, u, 0);
        let [one, two] = fluxes(b, d, &u, |p, gx, gz| {
            if let Some(m) = memory {
                m.add(0, p, gx);
                m.add(1, p, gz);
            }
        });
        for j in 0..N {
            for i in 0..N {
                let f = gather(&one, &two, d, i, j);
                let at = &b.index[j * N + i];
                for l in 0..L {
                    out[at[l] as usize] -= f[l];
                }
            }
        }
    }
}

#[inline(always)]
fn fluid_body(blocks: &mut [FluidPair], d: &Slopes, u: &[f64], out: &mut [f64]) {
    for (b, memory) in blocks {
        let u = read::<1>(&b.index, u, 0);
        let [one, two] = fluxes(b, d, &u, |_, _, _| {});
        for j in 0..N {
            for i in 0..N {
                let p = j * N + i;
                // the integral of the change of volume over the element, which
                // is what relaxes in a fluid
                let mut f = gather(&one, &two, d, i, j);
                if let Some(m) = memory {
                    m.add(0, p, &mut f);
                }
                let at = &b.index[p];
                for l in 0..L {
                    out[at[l] as usize] -= f[l];
                }
            }
        }
    }
}

/// Defines `$name`, which runs `$body` compiled for AVX2 where the computer
/// has it. No operation is contracted, so that both give the same bits.
macro_rules! kernel {
    ($name:ident, $body:ident, $pair:ty) => {
        fn $name(blocks: &mut [$pair], d: &Slopes, u: &[f64], out: &mut [f64]) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn wide(blocks: &mut [$pair], d: &Slopes, u: &[f64], out: &mut [f64]) {
                    $body(blocks, d, u, out);
                }
                // SAFETY: the processor has AVX2, as just asked.
                return unsafe { wide(blocks, d, u, out) };
            }
            $body(blocks, d, u, out);
        }
    };
}

kernel!(solid_forces, solid_body, SolidPair);
kernel!(across_forces, across_body, ScalarPair);
kernel!(fluid_forces, fluid_body, FluidPair);

/// A field at every point, `width` values each.
#[derive(Default)]
pub(crate) struct Field {
    /// Displacement or potential.
    pub u: Vec<f64>,
    /// Its rate.
    pub v: Vec<f64>,
    /// Its second derivative.
    pub a: Vec<f64>,
    /// One over the mass, with half a step of the absorbing edges.
    inverse: Vec<f64>,
    width: usize,
}

impl Field {
    fn new(points: usize, width: usize) -> Self {
        let zero = vec![0.0; points * width];
        Self {
            u: zero.clone(),
            v: zero.clone(),
            a: zero.clone(),
            inverse: zero,
            width,
        }
    }

    /// The first half of a step: `u` at the new time, `v` half a step on.
    fn predict(&mut self, dt: f64) {
        let (half, square) = (0.5 * dt, 0.5 * dt * dt);
        (
            self.u.par_chunks_mut(CHUNK),
            self.v.par_chunks_mut(CHUNK),
            self.a.par_chunks_mut(CHUNK),
        )
            .into_par_iter()
            .for_each(|(u, v, a)| {
                for ((u, v), a) in u.iter_mut().zip(v).zip(a) {
                    *u += dt * *v + square * *a;
                    *v += half * *a;
                    *a = 0.0;
                }
            });
    }

    /// The second half, from the forces in `a`.
    fn correct(&mut self, dt: f64) {
        let half = 0.5 * dt;
        (
            self.a.par_chunks_mut(CHUNK),
            self.v.par_chunks_mut(CHUNK),
            self.inverse.par_chunks(CHUNK),
        )
            .into_par_iter()
            .for_each(|(a, v, m)| {
                for ((a, v), m) in a.iter_mut().zip(v).zip(m) {
                    let new = *a * m;
                    *a = if new.abs() < NOTHING { 0.0 } else { new };
                    *v += half * *a;
                }
            });
    }

    /// The parts of `u` and `a` of every second strip from `first` on.
    fn parts<'a>(&'a mut self, strips: &[Strip], first: usize) -> Vec<(&'a [f64], &'a mut [f64])> {
        let mut out = Vec::with_capacity(strips.len() / 2 + 1);
        if self.width == 0 {
            return out;
        }
        let (mut rest, mut at) = (self.a.as_mut_slice(), 0);
        for s in strips.iter().skip(first).step_by(2) {
            let r = self.width * s.points.start..self.width * s.points.end;
            let (part, after) = rest.split_at_mut(r.start - at).1.split_at_mut(r.len());
            out.push((&self.u[r.clone()], part));
            (rest, at) = (after, r.end);
        }
        out
    }
}

/// What a side of a fluid element lets through, and its memory.
struct Flow {
    points: [u32; N],
    decay: Option<Decay>,
    e: [[f64; BODIES]; N],
}

impl Flow {
    /// The flow at point `k` of the side with what the past leaves of it.
    fn relaxed(&mut self, k: usize, now: f64) -> f64 {
        let Some(d) = &self.decay else { return now };
        let mut sum = now;
        for (b, e) in self.e[k].iter_mut().enumerate() {
            let g = d.gain[b] * now;
            let total = *e + g;
            sum += total;
            *e = d.half[b] * (d.half[b] * total + g);
        }
        sum
    }
}

/// A side between a fluid and a solid: the normal out of the fluid times the
/// length each point stands for.
struct Contact {
    flow: Flow,
    normal: [[f64; 2]; N],
}

/// A model in motion.
pub(crate) struct Solver {
    strips: Vec<Strip>,
    slopes: Slopes,
    /// The motion of solids: `[x, z]` or `[y]` at each point.
    pub solid: Field,
    /// The potential of fluids.
    pub fluid: Field,
    /// Values of the solid field an absorbing edge brakes, and how much.
    brakes: Vec<(u32, f64)>,
    contacts: Vec<Contact>,
    /// Absorbing sides of fluids, and how much of the rate flows out.
    outlets: Vec<(Flow, [f64; N])>,
    /// Points of fluids without pressure.
    free: Vec<u32>,
    /// Where an absorbing edge is slanted: a point's value along x (that
    /// along z is the next), and how much each brakes the other.
    turns: Vec<(u32, f64)>,
    dt: f64,
}

/// The moduli of a material in the time steps, and how they relax.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moduli {
    /// `lambda + mu` (Pa); of a fluid, `lambda`.
    pub bulk: f64,
    /// `mu` (Pa).
    pub shear: f64,
    bulk_decay: Option<Decay>,
    shear_decay: Option<Decay>,
}

/// The band of a constant quality factor and the frequency (Hz) at which the
/// waves have the given velocities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    /// From (Hz).
    pub low: f64,
    /// To (Hz).
    pub high: f64,
    /// Where the velocities hold (Hz).
    pub reference: f64,
}

impl Moduli {
    pub(crate) fn new(m: &Material, band: &Band, dt: f64) -> Result<Self> {
        let (p, shear) = (m.density * m.vp * m.vp, m.density * m.vs * m.vs);
        let relax = |q: f64| -> Result<(f64, Option<Decay>)> {
            let r = Relaxation::fit(q, band.low, band.high)?;
            Ok((r.unrelaxed(band.reference), r.active().then(|| r.decay(dt))))
        };
        if m.fluid() {
            let (up, bulk_decay) = relax(m.qp)?;
            return Ok(Self {
                bulk: p * up,
                shear: 0.0,
                bulk_decay,
                shear_decay: None,
            });
        }
        let (up, bulk_decay) = relax(bulk_quality(m.vp, m.vs, m.qp, m.qs)?)?;
        let (shear_up, shear_decay) = relax(m.qs)?;
        Ok(Self {
            bulk: (p - shear) * up,
            shear: shear * shear_up,
            bulk_decay,
            shear_decay,
        })
    }

    /// The velocities of P and S waves (m/s) in the time steps.
    pub(crate) fn velocities(&self, density: f64) -> [f64; 2] {
        [
            ((self.bulk + self.shear) / density).sqrt(),
            (self.shear / density).sqrt(),
        ]
    }
}

/// The tangent of a side at its point `k`, times the length it stands for.
fn along(g: &Gll, c: &[[f64; 2]; 4], side: Side, k: usize) -> [f64; 2] {
    let (i, j) = side.point(k);
    let (_, q) = map(c, g.x[i], g.x[j]);
    match side {
        Side::Left | Side::Right => [g.w[k] * q[1], g.w[k] * q[3]],
        Side::Bottom | Side::Top => [g.w[k] * q[0], g.w[k] * q[2]],
    }
}

/// The normal out of the element, times the length.
fn normal(side: Side, t: [f64; 2]) -> [f64; 2] {
    match side {
        Side::Right | Side::Bottom => [t[1], -t[0]],
        Side::Left | Side::Top => [-t[1], t[0]],
    }
}

impl Solver {
    /// The memory (bytes) it takes, about.
    pub(crate) fn bytes(mesh: &Mesh, waves: Waves) -> usize {
        let across = waves == Waves::Sh;
        // elements of solids and fluids, without and with memory
        let mut count = [0usize; 4];
        for m in mesh.elements().filter_map(|e| mesh.material(e)) {
            let relaxes = m.qs.is_finite() || (!across && m.qp.is_finite());
            count[2 * usize::from(m.fluid()) + usize::from(relaxes)] += 1;
        }
        let field = 4 * mesh.n_points() * size_of::<f64>();
        let sizes = if across {
            [size_of::<Block<5>>(), size_of::<Memory<2>>(), 0, 0]
        } else {
            [
                size_of::<Block<6>>(),
                size_of::<Memory<3>>(),
                size_of::<Block<5>>(),
                size_of::<Memory<1>>(),
            ]
        };
        let [solid, with, fluid, wet] = count.map(|n| n.div_ceil(L));
        (solid + with) * sizes[0]
            + with * sizes[1]
            + (fluid + wet) * sizes[2]
            + wet * sizes[3]
            + if count[0] + count[1] > 0 {
                field * if across { 1 } else { 2 }
            } else {
                0
            }
            + if count[2] + count[3] > 0 && !across {
                field
            } else {
                0
            }
    }

    /// `absorbing` tells for each of [`Side::ALL`] whether that edge of the
    /// mesh absorbs; every other edge, and the wall of a cavity, is free.
    /// Only the top may be slanted.
    pub(crate) fn new(
        mesh: &Mesh,
        waves: Waves,
        band: &Band,
        absorbing: [bool; 4],
        dt: f64,
    ) -> Result<Self> {
        let g = Gll::default();
        let moduli: Vec<Moduli> = mesh
            .materials()
            .iter()
            .map(|m| Moduli::new(m, band, dt))
            .collect::<Result<_>>()?;
        let across = waves == Waves::Sh;
        let width = if across { 1 } else { 2 };
        let kinds = |fluid: bool| {
            mesh.elements()
                .any(|e| mesh.material(e).is_some_and(|m| m.fluid() == fluid))
        };
        let points = mesh.n_points();
        let mut solid = if kinds(false) {
            Field::new(points, width)
        } else {
            Field::default()
        };
        // SH waves do not enter a fluid
        let mut fluid = if kinds(true) && !across {
            Field::new(points, 1)
        } else {
            Field::default()
        };

        let columns = mesh.nx().div_ceil(STRIPS).max(1);
        let height = mesh.nz() * (N - 1) + 1;
        let mut strips = Vec::new();
        for first in (0..mesh.nx()).step_by(columns) {
            let last = (first + columns).min(mesh.nx());
            let from = first * (N - 1) * height;
            let mut strip = Strip {
                points: from..(last * (N - 1) + 1) * height,
                solid: Vec::new(),
                across: Vec::new(),
                fluid: Vec::new(),
            };
            // elements of a kind, those with memory last
            let mut lists: [Vec<(usize, &Material, &Moduli)>; 4] = Default::default();
            for e in first * mesh.nz()..last * mesh.nz() {
                let Ok(k) = usize::try_from(mesh.material_index(e)) else {
                    continue;
                };
                let (m, q) = (&mesh.materials()[k], &moduli[k]);
                let relaxes = q.shear_decay.is_some() || (!across && q.bulk_decay.is_some());
                lists[2 * usize::from(m.fluid()) + usize::from(relaxes)].push((e, m, q));
            }
            let [s, sm, f, fm] = &lists;
            let blocks = |a: &Vec<_>, b: &Vec<_>| a.len().div_ceil(L) + b.len().div_ceil(L);
            if across {
                strip.across.reserve_exact(blocks(s, sm));
            } else {
                strip.solid.reserve_exact(blocks(s, sm));
                strip.fluid.reserve_exact(blocks(f, fm));
            }
            for (list, relaxes) in [(s, false), (sm, true)] {
                for part in list.chunks(L) {
                    if across {
                        let b = block(mesh, &g, part, from, |_, q| [q.shear]);
                        let memory = relaxes.then(|| {
                            let mut m = Box::new(Memory::new());
                            for (l, (_, _, q)) in part.iter().enumerate() {
                                let d = q.shear_decay.unwrap_or_default();
                                m.set(0, l, &d);
                                m.set(1, l, &d);
                            }
                            m
                        });
                        strip.across.push((b, memory));
                    } else {
                        let b = block(mesh, &g, part, from, |_, q| [q.bulk, q.shear]);
                        let memory = relaxes.then(|| {
                            let mut m = Box::new(Memory::new());
                            for (l, (_, _, q)) in part.iter().enumerate() {
                                m.set(0, l, &q.bulk_decay.unwrap_or_default());
                                let d = q.shear_decay.unwrap_or_default();
                                m.set(1, l, &d);
                                m.set(2, l, &d);
                            }
                            m
                        });
                        strip.solid.push((b, memory));
                    }
                }
            }
            for (list, relaxes) in [(f, false), (fm, true)] {
                for part in list.chunks(L).filter(|_| !across) {
                    let b = block(mesh, &g, part, from, |m, _| [1.0 / m.density]);
                    let memory = relaxes.then(|| {
                        let mut m = Box::new(Memory::new());
                        for (l, (_, _, q)) in part.iter().enumerate() {
                            m.set(0, l, &q.bulk_decay.unwrap_or_default());
                        }
                        m
                    });
                    strip.fluid.push((b, memory));
                }
            }
            strips.push(strip);
        }

        // masses, edges and contacts
        let mut brakes = std::collections::BTreeMap::<u32, f64>::new();
        let mut free = std::collections::BTreeSet::<u32>::new();
        let (mut contacts, mut outlets) = (Vec::new(), Vec::new());
        let mut turns = std::collections::BTreeMap::<u32, f64>::new();
        for e in mesh.elements() {
            let k = mesh.material_index(e) as usize;
            let (m, q, c) = (&mesh.materials()[k], &moduli[k], mesh.quad(e));
            if across && m.fluid() {
                continue;
            }
            for j in 0..N {
                for i in 0..N {
                    let n = mesh.point(e, i, j);
                    let (_, t) = map(&c, g.x[i], g.x[j]);
                    let area = g.w[i] * g.w[j] * (t[0] * t[3] - t[1] * t[2]);
                    if m.fluid() {
                        fluid.inverse[n] += area / q.bulk;
                    } else {
                        for c in 0..width {
                            solid.inverse[width * n + c] += area * m.density;
                        }
                    }
                }
            }
            for (s, side) in Side::ALL.into_iter().enumerate() {
                let beyond = mesh.neighbour(e, side);
                let point = |k: usize| {
                    let (i, j) = side.point(k);
                    mesh.point(e, i, j) as u32
                };
                let flow = || Flow {
                    points: std::array::from_fn(point),
                    decay: q.bulk_decay,
                    e: [[0.0; BODIES]; N],
                };
                let normals: [[f64; 2]; N] =
                    std::array::from_fn(|k| normal(side, along(&g, &c, side, k)));
                if let Some(other) = beyond.and_then(|b| mesh.material(b)) {
                    if m.fluid() && !other.fluid() {
                        contacts.push(Contact {
                            flow: flow(),
                            normal: normals,
                        });
                    }
                    continue;
                }
                if beyond.is_some() || !absorbing[s] {
                    if m.fluid() {
                        free.extend((0..N).map(point));
                    }
                    continue;
                }
                // the end of a level edge belongs to the absorbing side there,
                // and the end of a fluid's edge to the solid it touches there
                let corner = |k: usize| {
                    let level = matches!(side, Side::Bottom | Side::Top);
                    let end = match (k, level) {
                        (0, true) => Side::Left,
                        (0, false) => Side::Bottom,
                        (k, true) if k == N - 1 => Side::Right,
                        (k, false) if k == N - 1 => Side::Top,
                        _ => return false,
                    };
                    match mesh.neighbour(e, end) {
                        None => level && absorbing[usize::from(end == Side::Right)],
                        Some(b) => m.fluid() && mesh.material(b).is_some_and(|b| !b.fluid()),
                    }
                };
                let [vp, vs] = q.velocities(m.density);
                let mut out = [0.0; N];
                for (k, out) in out.iter_mut().enumerate().filter(|&(k, _)| !corner(k)) {
                    let [nx, nz] = normals[k];
                    let length = nx.hypot(nz);
                    if m.fluid() {
                        *out = length / (m.density * vp);
                        continue;
                    }
                    let n = width as u32 * point(k);
                    if across {
                        *brakes.entry(n).or_default() += m.density * vs * length;
                        continue;
                    }
                    // Stacey's traction: vp along the normal, vs across it
                    for (c, part) in [nx, nz].into_iter().enumerate() {
                        let s = (part / length).powi(2);
                        *brakes.entry(n + c as u32).or_default() +=
                            m.density * length * (vp * s + vs * (1.0 - s));
                    }
                    let both = m.density * (vp - vs) * nx * nz / length;
                    if both != 0.0 {
                        *turns.entry(n).or_default() += both;
                    }
                }
                if m.fluid() {
                    outlets.push((flow(), out));
                }
            }
        }
        for (&n, &s) in &brakes {
            solid.inverse[n as usize] += 0.5 * dt * s;
        }
        // (as the original, which puts equal motion along both axes)
        for (&n, &s) in &turns {
            solid.inverse[n as usize] += 0.5 * dt * s;
            solid.inverse[n as usize + 1] += 0.5 * dt * s;
        }
        for (flow, out) in &outlets {
            for (&n, s) in flow.points.iter().zip(out) {
                fluid.inverse[n as usize] += 0.5 * dt * s;
            }
        }
        for field in [&mut solid, &mut fluid] {
            for m in field.inverse.iter_mut().filter(|m| **m > 0.0) {
                *m = 1.0 / *m;
            }
        }
        Ok(Self {
            strips,
            slopes: g.d,
            solid,
            fluid,
            brakes: brakes.into_iter().collect(),
            contacts,
            outlets,
            free: free.into_iter().collect(),
            turns: turns.into_iter().collect(),
            dt,
        })
    }

    /// One step. The pairs are forces of the sources at the new time: which
    /// value of the solid or the fluid field, and how much.
    pub(crate) fn step(&mut self, on_solid: &[(usize, f64)], on_fluid: &[(usize, f64)]) {
        self.solid.predict(self.dt);
        self.fluid.predict(self.dt);
        if self.fluid.width > 0 {
            for &n in &self.free {
                let n = n as usize;
                (self.fluid.u[n], self.fluid.v[n]) = (0.0, 0.0);
            }
            self.forces(true);
            for (flow, out) in &mut self.outlets {
                for k in 0..N {
                    let n = flow.points[k] as usize;
                    let now = -out[k] * self.fluid.v[n];
                    self.fluid.a[n] += flow.relaxed(k, now);
                }
            }
            for c in &mut self.contacts {
                for k in 0..N {
                    let (n, [nx, nz]) = (c.flow.points[k] as usize, c.normal[k]);
                    let now = nx * self.solid.u[2 * n] + nz * self.solid.u[2 * n + 1];
                    self.fluid.a[n] += c.flow.relaxed(k, now);
                }
            }
            for &(n, f) in on_fluid {
                self.fluid.a[n] += f;
            }
            for &n in &self.free {
                self.fluid.a[n as usize] = 0.0;
            }
            self.fluid.correct(self.dt);
        }
        if self.solid.width > 0 {
            self.forces(false);
            for &(n, s) in &self.brakes {
                self.solid.a[n as usize] -= s * self.solid.v[n as usize];
            }
            for &(n, s) in &self.turns {
                let n = n as usize;
                self.solid.a[n] -= s * self.solid.v[n + 1];
                self.solid.a[n + 1] -= s * self.solid.v[n];
            }
            for c in &self.contacts {
                for k in 0..N {
                    let (n, [nx, nz]) = (c.flow.points[k] as usize, c.normal[k]);
                    // the pressure pushes out of the fluid
                    let pressure = -self.fluid.a[n];
                    self.solid.a[2 * n] += nx * pressure;
                    self.solid.a[2 * n + 1] += nz * pressure;
                }
            }
            for &(n, f) in on_solid {
                self.solid.a[n] += f;
            }
            self.solid.correct(self.dt);
        }
    }

    fn forces(&mut self, fluid: bool) {
        let d = &self.slopes;
        for first in 0..2 {
            let field = if fluid {
                &mut self.fluid
            } else {
                &mut self.solid
            };
            let parts = field.parts(&self.strips, first);
            let strips: Vec<&mut Strip> = self.strips.iter_mut().skip(first).step_by(2).collect();
            strips.into_par_iter().zip(parts).for_each(|(s, (u, a))| {
                if fluid {
                    fluid_forces(&mut s.fluid, d, u, a);
                } else {
                    solid_forces(&mut s.solid, d, u, a);
                    across_forces(&mut s.across, d, u, a);
                }
            });
        }
    }

    /// What forces give their points at rest: the largest acceleration of
    /// solids and pressure of fluids, of the pairs as `step` takes them.
    pub(crate) fn kick(&self, [solid, fluid]: &[Vec<(usize, f64)>; 2]) -> [f64; 2] {
        [(&self.solid, solid), (&self.fluid, fluid)].map(|(field, push)| {
            push.iter()
                .fold(0.0, |m: f64, &(n, f)| m.max((f * field.inverse[n]).abs()))
        })
    }

    /// Whether no acceleration of solids and no pressure of fluids is above
    /// its part of `most`, and all are numbers.
    pub(crate) fn sound(&self, most: [f64; 2]) -> bool {
        [&self.solid, &self.fluid]
            .into_iter()
            .zip(most)
            .all(|(f, most)| {
                f.a.par_chunks(CHUNK)
                    .all(|a| a.iter().all(|a| a.abs() <= most))
            })
    }
}

/// The block of up to `L` elements, its moduli from `modulus`.
fn block<const K: usize, const C: usize>(
    mesh: &Mesh,
    g: &Gll,
    part: &[(usize, &Material, &Moduli)],
    from: usize,
    modulus: impl Fn(&Material, &Moduli) -> [f64; K],
) -> Block<C> {
    const { assert!(C == K + 4) };
    let mut b = Block {
        index: [[0; L]; NN],
        c: [ZERO; C],
    };
    for l in 0..L {
        let (e, m, q) = part[l.min(part.len() - 1)];
        let (c, moduli) = (mesh.quad(e), modulus(m, q));
        for j in 0..N {
            for i in 0..N {
                let p = j * N + i;
                let (_, t) = map(&c, g.x[i], g.x[j]);
                let det = t[0] * t[3] - t[1] * t[2];
                b.index[p][l] = (mesh.point(e, i, j) - from) as u32;
                let metric = [t[3] / det, -t[1] / det, -t[2] / det, t[0] / det];
                for (to, v) in b.c.iter_mut().zip(metric) {
                    to[p][l] = v;
                }
                let area = if l < part.len() {
                    g.w[i] * g.w[j] * det
                } else {
                    0.0
                };
                for (to, v) in b.c[4..].iter_mut().zip(moduli) {
                    to[p][l] = v * area;
                }
            }
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK: Material = Material {
        vp: 3000.0,
        vs: 1700.0,
        density: 2300.0,
        qp: f64::INFINITY,
        qs: f64::INFINITY,
    };
    const BAND: Band = Band {
        low: 0.5,
        high: 50.0,
        reference: 5.0,
    };

    /// `nx` by `nz` elements of `h` m.
    fn block(nx: usize, nz: usize, h: f64) -> Mesh {
        let at = |k: usize| [h * (k % (nx + 1)) as f64, h * (k / (nx + 1)) as f64];
        let corners = (0..(nx + 1) * (nz + 1)).map(at).collect();
        Mesh::new(nx, nz, corners, vec![0; nx * nz], vec![ROCK]).unwrap()
    }

    #[test]
    fn the_corners_of_absorbing_edges_belong_to_the_sides() {
        let (nx, nz, h) = (3, 2, 40.0);
        let m = block(nx, nz, h);
        let total = |waves, absorbing| -> [f64; 2] {
            let s = Solver::new(&m, waves, &BAND, absorbing, 1e-3).unwrap();
            assert!(s.turns.is_empty());
            s.brakes.iter().fold([0.0; 2], |mut sum, &(n, b)| {
                sum[if waves == Waves::Psv {
                    n as usize % 2
                } else {
                    0
                }] += b;
                sum
            })
        };
        let (p, s) = (ROCK.density * ROCK.vp, ROCK.density * ROCK.vs);
        let (high, wide) = (nz as f64 * h, nx as f64 * h);
        // what an end point of an element's side stands for
        let end = 0.5 * h * Gll::default().w[0];
        for (sides, level, want) in [
            // sides alone, the bottom alone, both, and all four
            (true, [false; 2], [2.0 * high * p, 2.0 * high * s]),
            (false, [true, false], [wide * s, wide * p]),
            (
                true,
                [true, false],
                [
                    2.0 * high * p + (wide - 2.0 * end) * s,
                    2.0 * high * s + (wide - 2.0 * end) * p,
                ],
            ),
            (
                true,
                [true; 2],
                [
                    2.0 * high * p + 2.0 * (wide - 2.0 * end) * s,
                    2.0 * high * s + 2.0 * (wide - 2.0 * end) * p,
                ],
            ),
        ] {
            let edges = [sides, sides, level[0], level[1]];
            for (got, want) in total(Waves::Psv, edges).iter().zip(want) {
                assert!((got / want - 1.0).abs() < 1e-12, "{edges:?} {got} {want}");
            }
            let across = (want[0] + want[1]) * ROCK.vs / (ROCK.vp + ROCK.vs);
            let got = total(Waves::Sh, edges)[0];
            assert!(
                (got / across - 1.0).abs() < 1e-12,
                "{edges:?} {got} {across}"
            );
        }
    }

    #[test]
    fn a_slanted_edge_brakes_along_its_normal_and_across_it() {
        // one element 50 m wide under a slope of 30 degrees, moving as one
        let slope = 30f64.to_radians();
        let corners = vec![
            [0.0, 0.0],
            [50.0, 0.0],
            [0.0, 60.0],
            [50.0, 60.0 + 50.0 * slope.tan()],
        ];
        let m = Mesh::new(1, 1, corners, vec![0], vec![ROCK]).unwrap();
        let (sin, cos) = slope.sin_cos();
        for (way, speed) in [([-sin, cos], ROCK.vp), ([cos, sin], ROCK.vs)] {
            let mut s =
                Solver::new(&m, Waves::Psv, &BAND, [false, false, false, true], 1e-6).unwrap();
            for v in s.solid.v.chunks_mut(2) {
                v.copy_from_slice(&way);
            }
            s.step(&[], &[]);
            let mut force = [0.0; 2];
            for (n, a) in s.solid.a.iter().enumerate() {
                force[n % 2] += a / s.solid.inverse[n];
            }
            for (got, way) in force.iter().zip(way) {
                let want = -ROCK.density * speed * way * 50.0 / cos;
                assert!((got / want - 1.0).abs() < 1e-4, "{got} {want}");
            }
        }
    }

    #[test]
    fn no_shape_of_an_element_needs_a_shorter_step() {
        // The largest frequency of a mesh is at most that of its worst element
        // alone, here by repeated multiplication with its matrices. The first
        // shapes are the worst of 40 000 random ones.
        let slant = |up: f64, high: f64| [[0.0, 0.0], [1.0, up], [0.0, high], [1.0, up + high]];
        let shapes = [
            slant(0.0, 1.0),
            slant(-0.1, 0.981),
            slant(0.0, 0.05),
            slant(3.0, 1.0),
            slant(0.0, 20.0),
            [[0.0, 0.0], [1.0, -2.0], [0.0, 1.0], [1.0, 0.3]],
            [[0.0, 0.0], [1.0, 0.2], [0.0, 0.1], [1.0, 3.0]],
        ];
        for c in shapes {
            for part in [0.02, 0.577, 0.8, 0.866] {
                let vs = part * ROCK.vp;
                // (the sides of a mesh are vertical and its bottom flat, so the
                // shape stands on a flat element, which is left empty)
                let mut corners = vec![[0.0, -10.0], [1.0, -10.0]];
                corners.extend(c);
                let m = Mesh::new(1, 2, corners, vec![-1, 0], vec![Material { vs, ..ROCK }]);
                let m = m.unwrap();
                for waves in [Waves::Psv, Waves::Sh] {
                    let mut s = Solver::new(&m, waves, &BAND, [false; 4], 1e-9).unwrap();
                    for (k, u) in s.solid.u.iter_mut().enumerate() {
                        *u = (k as f64 * 1.7).sin();
                    }
                    let mut most = 0.0;
                    for _ in 0..3000 {
                        s.solid.a.fill(0.0);
                        s.forces(false);
                        let field = &mut s.solid;
                        for (a, m) in field.a.iter_mut().zip(&field.inverse) {
                            *a *= m;
                        }
                        most = field.a.iter().map(|a| a * a).sum::<f64>().sqrt();
                        for (u, a) in field.u.iter_mut().zip(&field.a) {
                            *u = a / most;
                        }
                    }
                    let longest = 2.0 / most.sqrt() / m.crossing_time();
                    assert!(longest > 0.57, "{c:?} {part} {waves:?} {longest}");
                }
            }
        }
        const { assert!(crate::MAX_COURANT < 0.57) };
    }

    #[test]
    fn growth_is_noticed_long_before_the_numbers_end() {
        let m = block(4, 4, 50.0);
        for (part, good) in [(crate::MAX_COURANT, true), (0.99, false)] {
            let dt = part * m.crossing_time();
            let mut s = Solver::new(&m, Waves::Psv, &BAND, [false; 4], dt).unwrap();
            let push = [(400, 1.0)];
            let most = crate::run::MOST_GROWTH * s.kick(&[push.to_vec(), Vec::new()])[0];
            let most = [most, 0.0];
            s.step(&push, &[]);
            for _ in 0..2000 {
                if s.sound(most) {
                    s.step(&[], &[]);
                }
            }
            assert_eq!(s.sound(most), good);
            assert!(s.sound([1e10 * most[0], 0.0]));
        }
    }

    #[test]
    fn nothing_is_too_small_for_normal_arithmetic() {
        let m = block(60, 1, 40.0);
        for waves in [Waves::Psv, Waves::Sh] {
            let mut s = Solver::new(&m, waves, &BAND, [false; 4], 1e-4).unwrap();
            let mut least = f64::INFINITY;
            for _ in 0..40 {
                s.step(&[(0, 1.0)], &[]);
                let small = s.solid.a.iter().map(|a| a.abs()).filter(|&a| a > 0.0);
                least = small.fold(least, f64::min);
            }
            // the motion ahead of the wave does fall that far
            assert!((NOTHING..1e10 * NOTHING).contains(&least), "{least:e}");
        }
    }
}
