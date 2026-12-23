//! The motion of a mesh, step by step: forces of the elements, absorbing
//! edges and Newmark's explicit scheme (`compute_forces_viscoelastic.F90`,
//! `compute_stacey_*`, `invert_mass_matrix.F90`,
//! `update_displacement_Newmark.F90`).
//!
//! The columns of the mesh are cut into strips, whose number does not depend
//! on the threads. Strips two apart share no point, so that the even ones and
//! then the odd ones run side by side, and every sum has one order: results
//! are the same bits for any number of threads.

use crate::Waves;
use crate::gll::{Gll, N, NN};
use crate::mesh::{Material, Mesh, Side, map};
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

/// Neighbouring columns.
struct Strip {
    /// Its points.
    points: Range<usize>,
    /// Solids moving in the section.
    solid: Vec<Block<6>>,
    /// Solids moving across it.
    across: Vec<Block<5>>,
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
fn solid_body(blocks: &[Block<6>], d: &Slopes, u: &[f64], out: &mut [f64]) {
    for b in blocks {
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

/// The fluxes of a scalar field.
#[inline(always)]
fn fluxes(b: &Block<5>, d: &Slopes, u: &Nodes) -> [Nodes; 2] {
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
fn across_body(blocks: &[Block<5>], d: &Slopes, u: &[f64], out: &mut [f64]) {
    for b in blocks {
        let u = read::<1>(&b.index, u, 0);
        let [one, two] = fluxes(b, d, &u);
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

/// Defines `$name`, which runs `$body` compiled for AVX2 where the computer
/// has it. No operation is contracted, so that both give the same bits.
macro_rules! kernel {
    ($name:ident, $body:ident, $block:ty) => {
        fn $name(blocks: &[$block], d: &Slopes, u: &[f64], out: &mut [f64]) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                #[target_feature(enable = "avx2")]
                fn wide(blocks: &[$block], d: &Slopes, u: &[f64], out: &mut [f64]) {
                    $body(blocks, d, u, out);
                }
                // SAFETY: the processor has AVX2, as just asked.
                return unsafe { wide(blocks, d, u, out) };
            }
            $body(blocks, d, u, out);
        }
    };
}

kernel!(solid_forces, solid_body, Block<6>);
kernel!(across_forces, across_body, Block<5>);

/// A field at every point, `width` values each.
pub(crate) struct Field {
    /// Displacement.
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

/// A model in motion.
pub(crate) struct Solver {
    strips: Vec<Strip>,
    slopes: Slopes,
    /// The motion of solids: `[x, z]` or `[y]` at each point.
    pub solid: Field,
    /// Values of the solid field an absorbing edge brakes, and how much.
    brakes: Vec<(u32, f64)>,
    dt: f64,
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
        let (width, block) = match waves {
            Waves::Psv => (2, size_of::<Block<6>>()),
            Waves::Sh => (1, size_of::<Block<5>>()),
        };
        mesh.elements().count().div_ceil(L) * block + 4 * width * mesh.n_points() * size_of::<f64>()
    }

    /// `absorbing` tells for each of [`Side::ALL`] whether that edge of the
    /// mesh absorbs; every other edge, and the wall of a cavity, is free.
    pub(crate) fn new(mesh: &Mesh, waves: Waves, absorbing: [bool; 4], dt: f64) -> Self {
        let g = Gll::default();
        let across = waves == Waves::Sh;
        let width = if across { 1 } else { 2 };
        let mut solid = Field::new(mesh.n_points(), width);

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
            };
            let list: Vec<(usize, &Material)> = (first * mesh.nz()..last * mesh.nz())
                .filter_map(|e| Some((e, mesh.material(e)?)))
                .collect();
            for part in list.chunks(L) {
                if across {
                    strip
                        .across
                        .push(block(mesh, &g, part, from, |m| [m.shear()]));
                } else {
                    let moduli = |m: &Material| [m.density * m.vp * m.vp - m.shear(), m.shear()];
                    strip.solid.push(block(mesh, &g, part, from, moduli));
                }
            }
            strips.push(strip);
        }

        // masses and edges
        let mut brakes = std::collections::BTreeMap::<u32, f64>::new();
        for e in mesh.elements() {
            let Some(m) = mesh.material(e) else { continue };
            let c = mesh.quad(e);
            for j in 0..N {
                for i in 0..N {
                    let n = mesh.point(e, i, j);
                    let (_, t) = map(&c, g.x[i], g.x[j]);
                    let area = g.w[i] * g.w[j] * (t[0] * t[3] - t[1] * t[2]);
                    for c in 0..width {
                        solid.inverse[width * n + c] += area * m.density;
                    }
                }
            }
            for (s, side) in Side::ALL.into_iter().enumerate() {
                if !absorbing[s] || mesh.neighbour(e, side).is_some() {
                    continue;
                }
                // the end of a level edge belongs to the absorbing side there
                let corner = |k: usize| {
                    let level = matches!(side, Side::Bottom | Side::Top);
                    let ends = |end: Side, at: usize| {
                        k == at
                            && absorbing[usize::from(end == Side::Right)]
                            && mesh.neighbour(e, end).is_none()
                    };
                    level && (ends(Side::Left, 0) || ends(Side::Right, N - 1))
                };
                for k in (0..N).filter(|&k| !corner(k)) {
                    let [nx, nz] = normal(side, along(&g, &c, side, k));
                    let length = nx.hypot(nz);
                    let (i, j) = side.point(k);
                    let n = (width * mesh.point(e, i, j)) as u32;
                    if across {
                        *brakes.entry(n).or_default() += m.density * m.vs * length;
                        continue;
                    }
                    // Stacey's edge, where the normal is along an axis; the
                    // products of its two parts are 0 on the sides and the bottom
                    for (c, part) in [nx, nz].into_iter().enumerate() {
                        let s = (part / length).powi(2);
                        *brakes.entry(n + c as u32).or_default() +=
                            m.density * length * (m.vp * s + m.vs * (1.0 - s));
                    }
                }
            }
        }
        for (&n, &s) in &brakes {
            solid.inverse[n as usize] += 0.5 * dt * s;
        }
        for m in solid.inverse.iter_mut().filter(|m| **m > 0.0) {
            *m = 1.0 / *m;
        }
        Self {
            strips,
            slopes: g.d,
            solid,
            brakes: brakes.into_iter().collect(),
            dt,
        }
    }

    /// One step. The pairs are forces of the sources at the new time: which
    /// value of the field, and how much.
    pub(crate) fn step(&mut self, push: &[(usize, f64)]) {
        self.solid.predict(self.dt);
        self.forces();
        for &(n, s) in &self.brakes {
            self.solid.a[n as usize] -= s * self.solid.v[n as usize];
        }
        for &(n, f) in push {
            self.solid.a[n] += f;
        }
        self.solid.correct(self.dt);
    }

    fn forces(&mut self) {
        let d = &self.slopes;
        for first in 0..2 {
            let parts = self.solid.parts(&self.strips, first);
            let strips: Vec<&Strip> = self.strips.iter().skip(first).step_by(2).collect();
            strips.into_par_iter().zip(parts).for_each(|(s, (u, a))| {
                solid_forces(&s.solid, d, u, a);
                across_forces(&s.across, d, u, a);
            });
        }
    }

    /// Whether the motion is still made of numbers.
    pub(crate) fn sound(&self) -> bool {
        let good = |a: &[f64]| a.iter().all(|a| a.abs() < 1e200);
        self.solid.a.par_chunks(CHUNK).all(good)
    }
}

/// The block of up to `L` elements, its moduli from `modulus`.
fn block<const K: usize, const C: usize>(
    mesh: &Mesh,
    g: &Gll,
    part: &[(usize, &Material)],
    from: usize,
    modulus: impl Fn(&Material) -> [f64; K],
) -> Block<C> {
    const { assert!(C == K + 4) };
    let mut b = Block {
        index: [[0; L]; NN],
        c: [ZERO; C],
    };
    for l in 0..L {
        let (e, m) = part[l.min(part.len() - 1)];
        let (c, moduli) = (mesh.quad(e), modulus(m));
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
