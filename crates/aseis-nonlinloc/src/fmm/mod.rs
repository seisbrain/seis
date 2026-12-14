//! First-arrival eikonal solver: fast marching on a cell-slowness
//! grid with factored, second-order upwind updates.
//!
//! Methods (see `PORTING.md` for references):
//!
//! * Fast marching ordering (Sethian, 1996): nodes are accepted in order of
//!   increasing time from a 4-ary heap with decrease-key; each acceptance
//!   updates the tentative times of the node's six neighbours.
//! * Multiplicative factorization (Fomel, Luo & Zhao, 2009; Treister &
//!   Haber, 2016): `T = tau * d` with `d` the distance to the source, so the
//!   point-source singularity is carried by `d` and the upwind differences
//!   act on the smooth factor `tau`. In a homogeneous region `tau` is
//!   constant and the updates are exact. Where the upwind `tau` differs
//!   from the cell slowness by more than [`FACTOR_RANGE`] (fronts refracted
//!   through much faster or slower cells), the factorization amplifies the
//!   stencil error and the update is unfactored.
//! * Second-order one-sided differences where the two upwind nodes are
//!   accepted (Sethian, 1999; Rickett & Fomel, 1999), first order
//!   otherwise and where the stencil's far cell differs from the update's
//!   cell by more than `INTERFACE_JUMP` (5%): across an interface the time
//!   has a kink and the second-order difference makes the node early.
//! * Cell slowness, as in NonLinLoc's Grid2Time: value `hs[i, j, k]` is the
//!   slowness times spacing of the cell between nodes `i..i+1`, `j..j+1`,
//!   `k..k+1`. A node's tentative time is the minimum over the updates
//!   through each cell around it (Huygens' principle) and the straight
//!   paths along its cell edges at the fastest adjacent cell's slowness,
//!   which carry head waves along velocity interfaces.
//! * Source: the nodes of the cell(s) containing the source get the exact
//!   time through that cell; the box of cells around the source is solved
//!   first on a grid 4 times finer, whose times seed the box.
//! * Storage: one float32 per node, the factor `tau` (with the accepted
//!   flag in its sign bit); `T = tau * d` is formed in double precision.
//!   A constant factor stays exactly constant, which storing float32 times
//!   and forming `tau = T / d` would not (their rounding, differenced and
//!   multiplied by `d`, perturbs the factored updates).
//!
//! Accuracy: exact (to float32 rounding) in homogeneous media; first order
//! in the cell size where fronts cross (direct and head waves), with times
//! up to about 0.02 s early on a 0.5 km grid for layered models (0.05 s at
//! a 1:5 velocity contrast). `tests/accuracy.rs` compares it with the
//! analytic solutions and with the original Grid2Time.

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};

use crate::eikonal::{check_grid, check_input, other_axes, source_cells};
use crate::error::Result;

mod plane;

/// Min-heap of `(time, node)` keys packed in a `u64` (time bits high, node
/// low: non-negative floats order like their bits, and ties break by
/// index, so the order is deterministic), indexed by node so that a node
/// whose time decreases moves up in place (one entry per node).
struct Heap {
    keys: Vec<u64>,
    /// Heap slot of each node plus one; 0 when not in the heap.
    pos: Vec<u32>,
}

/// Children per heap node.
const ARITY: usize = 4;

#[inline]
fn key(t: f32, i: usize) -> u64 {
    debug_assert!(t >= 0.0 && i <= u32::MAX as usize);
    (u64::from(t.to_bits()) << 32) | i as u64
}

impl Heap {
    fn new(nodes: usize) -> Self {
        Self {
            keys: Vec::new(),
            pos: vec![0; nodes],
        }
    }

    #[inline(always)]
    fn place(&mut self, k: usize, e: u64) {
        // SAFETY: `k` is a heap slot and `e` holds the index of a node.
        unsafe {
            *self.keys.get_unchecked_mut(k) = e;
            *self.pos.get_unchecked_mut(e as u32 as usize) = k as u32 + 1;
        }
    }

    /// Insert `e`, or lower its node's key to `e` (never raised).
    #[inline]
    fn push(&mut self, e: u64) {
        let node = e as u32 as usize;
        debug_assert!(node < self.pos.len());
        // SAFETY: nodes index `pos` (asserted above).
        let slot = unsafe { *self.pos.get_unchecked(node) } as usize;
        let mut k = if slot == 0 {
            if self.keys.len() == self.keys.capacity() {
                // grow at most to one entry per node (each node is in the
                // heap at most once)
                let room = self.pos.len() - self.keys.len();
                self.keys
                    .reserve_exact(self.keys.capacity().max(1024).min(room));
            }
            self.keys.push(e);
            self.keys.len() - 1
        } else if e < self.keys[slot - 1] {
            slot - 1
        } else {
            // a lower factor can round to the same float32 time
            return;
        };
        while k > 0 {
            let parent = (k - 1) / ARITY;
            let p = self.keys[parent];
            if e >= p {
                break;
            }
            self.place(k, p);
            k = parent;
        }
        self.place(k, e);
    }

    /// Pop the smallest key, with an unrolled 4-way child selection (keys
    /// are unique, so the order is that of any min-heap).
    #[inline]
    fn pop(&mut self) -> Option<u64> {
        let top = *self.keys.first()?;
        self.pos[top as u32 as usize] = 0;
        let last = self.keys.pop().expect("not empty");
        let n = self.keys.len();
        if n == 0 {
            return Some(top);
        }
        let mut k = 0;
        loop {
            let l = ARITY * k + 1;
            if l + 3 < n {
                let keys = &self.keys;
                let (a, b, c, d) = (keys[l], keys[l + 1], keys[l + 2], keys[l + 3]);
                let (m1, i1) = if b < a { (b, l + 1) } else { (a, l) };
                let (m2, i2) = if d < c { (d, l + 3) } else { (c, l + 2) };
                let (m, i) = if m2 < m1 { (m2, i2) } else { (m1, i1) };
                if m >= last {
                    break;
                }
                self.place(k, m);
                k = i;
            } else {
                if l >= n {
                    break;
                }
                let (mut c, mut cv) = (l, self.keys[l]);
                for (j, &v) in self.keys.iter().enumerate().take(n).skip(l + 1) {
                    if v < cv {
                        (c, cv) = (j, v);
                    }
                }
                if cv < last {
                    self.place(k, cv);
                    k = c;
                }
                break;
            }
        }
        self.place(k, last);
        Some(top)
    }
}

/// Sign bit of a stored factor: set once the node is accepted (factors
/// are never negative).
const DONE: u32 = 1 << 31;

/// Node factors `tau = T / d` (time over distance to the source, in grid
/// units) in single precision, with the accepted flag in the sign bit: 4
/// bytes per node. Storing `tau` rather than `T` keeps a constant factor
/// exactly constant (homogeneous media stay exact to float32 rounding);
/// `T = tau d` is formed in double precision where needed.
struct Taus(Vec<f32>);

impl Taus {
    fn new(n: usize) -> Self {
        Self(vec![f32::INFINITY; n])
    }

    #[inline(always)]
    fn raw(&self, i: usize) -> f32 {
        debug_assert!(i < self.0.len());
        // SAFETY: callers pass indices of nodes inside the grid, checked
        // against the grid shape per axis.
        unsafe { *self.0.get_unchecked(i) }
    }

    /// Factor of an accepted node, or `None`.
    #[inline(always)]
    fn done(&self, i: usize) -> Option<f32> {
        let v = self.raw(i);
        (v.to_bits() & DONE != 0).then(|| -v)
    }

    #[inline(always)]
    fn is_done(&self, i: usize) -> bool {
        self.raw(i).to_bits() & DONE != 0
    }

    /// Lower the tentative factor of node `i` to `tau`; false if not lower
    /// (an accepted node is never lowered: its stored value is negative).
    #[inline(always)]
    fn lower(&mut self, i: usize, tau: f32) -> bool {
        if tau < self.raw(i) {
            self.0[i] = tau;
            true
        } else {
            false
        }
    }

    fn accept(&mut self, i: usize) {
        self.0[i] = -self.0[i];
    }

    /// The factors, without the flags.
    fn into_inner(self) -> Vec<f32> {
        let mut v = self.0;
        for t in &mut v {
            *t = t.abs();
        }
        v
    }
}

/// Time of a node at distance `d` with factor `tau` (0 at the source).
#[inline(always)]
fn time_of(tau: f32, d: f64) -> f64 {
    if d > 0.0 { f64::from(tau) * d } else { 0.0 }
}

struct Marcher<'a> {
    /// Cell slowness in standard layout (indexed like the nodes).
    hs: &'a [f64],
    n: [i64; 3],
    /// Strides of `hs` and of the nodes (standard layout).
    stride: [i64; 3],
    src: [f64; 3],
    tt: Taus,
    heap: Heap,
    /// Nodes `lo..=hi` whose times come from a refined grid.
    frozen: Option<([i64; 3], [i64; 3])>,
    second_order: bool,
}

/// First-arrival times (s) at the nodes from a point source.
///
/// * `hs`: slowness times node spacing (`SLOW_LEN`), shape `(nx, ny, nz)`,
///   finite and non-negative. Value `[i, j, k]` belongs to the cell between
///   nodes `i..i+1`, `j..j+1`, `k..k+1`; the last index along each axis is
///   not used.
/// * `source`: source position in grid-index units (each in `[0, n-1]`).
/// * `second_order`: use second-order differences where possible.
///
/// Times are computed in double precision and stored in single precision
/// (as NonLinLoc's time grids). The working memory is 8 bytes per node
/// (the float32 factors `tau`, which become the times, and the heap
/// index) and the heap of the front, at most 8 bytes per node (and a
/// standard-layout copy of `hs` if it is not in that layout).
pub fn fast_marching(
    hs: ArrayView3<f64>,
    source: [f64; 3],
    second_order: bool,
) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    check_input(&[nx, ny, nz], &source, hs.iter())?;
    Ok(times_3d(hs, source, second_order))
}

/// [`fast_marching`] on a model whose slowness values passed
/// [`check_slowness`] (the travel-time grids check each model once for
/// all stations).
pub(crate) fn fast_marching_checked(
    hs: ArrayView3<f64>,
    source: [f64; 3],
    second_order: bool,
) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    check_grid(&[nx, ny, nz], &source)?;
    Ok(times_3d(hs, source, second_order))
}

fn times_3d(hs: ArrayView3<f64>, source: [f64; 3], second_order: bool) -> Array3<f32> {
    let tau = solve(hs, source, second_order, REFINE_LEVELS);
    let mut t = Array3::from_shape_vec(hs.dim(), tau).expect("shape kept");
    ndarray::Zip::indexed(&mut t).for_each(|(i, j, k), v| {
        let d = norm3([
            i as f64 - source[0],
            j as f64 - source[1],
            k as f64 - source[2],
        ]);
        *v = time_of(*v, d) as f32;
    });
    t
}

/// First-arrival times (s) on a 2D sheet (`GRID2D`) from a source in it.
///
/// * `hs`: slowness times node spacing of the sheet's cells, shape
///   `(ny, nz)` (value `[j, k]` belongs to the cell between nodes `j..j+1`,
///   `k..k+1`), finite and non-negative.
/// * `source`: source position (y, z) in grid-index units.
///
/// The scheme is [`fast_marching`]'s on a plane containing the source:
/// the slope across the plane is zero, so each update goes through the
/// two cells of the plane sharing an edge, and along the edge.
pub fn fast_marching_2d(
    hs: ArrayView2<f64>,
    source: [f64; 2],
    second_order: bool,
) -> Result<Array2<f32>> {
    let (ny, nz) = hs.dim();
    check_input(&[ny, nz], &source, hs.iter())?;
    Ok(times_2d(hs, source, second_order))
}

/// [`fast_marching_2d`] on a sheet whose slowness values passed
/// [`check_slowness`].
pub(crate) fn fast_marching_2d_checked(
    hs: ArrayView2<f64>,
    source: [f64; 2],
    second_order: bool,
) -> Result<Array2<f32>> {
    let (ny, nz) = hs.dim();
    check_grid(&[ny, nz], &source)?;
    Ok(times_2d(hs, source, second_order))
}

fn times_2d(hs: ArrayView2<f64>, source: [f64; 2], second_order: bool) -> Array2<f32> {
    let tau = plane::solve(hs, source, second_order, REFINE_LEVELS);
    let mut t = Array2::from_shape_vec(hs.dim(), tau).expect("shape kept");
    ndarray::Zip::indexed(&mut t).for_each(|(j, k), v| {
        let d = (j as f64 - source[0]).hypot(k as f64 - source[1]);
        *v = time_of(*v, d) as f32;
    });
    t
}

/// Number of nested refined grids around the source. One level halves the
/// error for an interface within the box (0.25 km under a source on a
/// 0.5 km grid: 0.041 to 0.019 s); a second level or a factor 2 instead of
/// 4 changes no tested error by more than 0.001 s.
const REFINE_LEVELS: u32 = 1;
/// Refinement factor of each nested grid.
const REFINE: i64 = 4;
/// Half-width (cells) of the refined box around the source cell.
const REFINE_RADIUS: i64 = 4;
/// Extra cells solved around the refined box, so that its faces see paths
/// through the cells just outside it.
const REFINE_HALO: i64 = 2;
/// Factored updates assume a front centred on the source in a medium like
/// the local cell (`tau` close to the cell slowness). Where an upwind
/// node's `tau` differs from the cell slowness by more than this factor
/// (a front refracted through much faster or slower cells, e.g. a head
/// wave), the factorization amplifies the stencil error and the update is
/// unfactored.
pub const FACTOR_RANGE: f64 = 2.5;

/// Relative slowness jump between the cells of a second-order stencil
/// above which the stencil crosses an interface, where the time has a kink
/// and the one-sided second-order difference overstates the gradient (the
/// node is then early); the term is first order there. Smooth gradients
/// change much less per cell and keep second order.
const INTERFACE_JUMP: f64 = 0.05;

/// True if cells of slowness `v` and `beyond` meet at an interface.
#[inline(always)]
fn interface(v: f64, beyond: f64) -> bool {
    (beyond - v).abs() > INTERFACE_JUMP * v
}

/// Most nodes of the refined grids around a source on a model grid of
/// `shape` (each level solved before the coarser one); a sheet has
/// `shape[0] == 1`.
pub fn refined_nodes(shape: [usize; 3]) -> usize {
    let mut shape = shape;
    let mut total = 0;
    for _ in 0..REFINE_LEVELS {
        let cells = (2 * (REFINE_RADIUS + REFINE_HALO) + 1) as usize;
        shape = shape.map(|n| n.saturating_sub(1).min(cells) * REFINE as usize + 1);
        total += shape.iter().product::<usize>();
    }
    total
}

/// Factors `tau` on a validated grid; with `levels > 0` the box around the
/// source is first solved on a grid `REFINE` times finer (recursively), and
/// its factors are set on the coarse nodes of the box.
fn solve(hs: ArrayView3<f64>, source: [f64; 3], second_order: bool, levels: u32) -> Vec<f32> {
    let (nx, ny, nz) = hs.dim();
    let n = [nx as i64, ny as i64, nz as i64];
    let hs = hs.as_standard_layout();
    let mut m = Marcher {
        hs: hs.as_slice().expect("standard layout"),
        n,
        stride: [n[1] * n[2], n[2], 1],
        src: source,
        tt: Taus::new(nx * ny * nz),
        heap: Heap::new(nx * ny * nz),
        frozen: None,
        second_order,
    };
    if levels == 0 {
        m.initialize();
    } else {
        m.refine(levels);
    }
    m.march();
    m.tt.into_inner()
}

/// Distance of a node at offset `v` (grid units) from the source.
#[inline(always)]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

impl Marcher<'_> {
    #[inline(always)]
    fn idx(&self, p: [i64; 3]) -> usize {
        (p[0] * self.stride[0] + p[1] * self.stride[1] + p[2] * self.stride[2]) as usize
    }

    #[inline(always)]
    fn inside(&self, p: [i64; 3]) -> bool {
        (0..3).all(|a| p[a] >= 0 && p[a] < self.n[a])
    }

    /// Slowness of the cell with lower corner `c`, if it exists.
    #[inline(always)]
    fn cell(&self, c: [i64; 3]) -> Option<f64> {
        (0..3)
            .all(|a| c[a] >= 0 && c[a] < self.n[a] - 1)
            .then(|| self.slow(self.idx(c)))
    }

    #[inline(always)]
    fn slow(&self, i: usize) -> f64 {
        debug_assert!(i < self.hs.len());
        // SAFETY: callers pass indices of cells inside the grid.
        unsafe { *self.hs.get_unchecked(i) }
    }

    /// Offset of node `p` from the source (grid units).
    #[inline(always)]
    fn offset(&self, p: [i64; 3]) -> [f64; 3] {
        std::array::from_fn(|a| p[a] as f64 - self.src[a])
    }

    /// Distance to the source and its unit gradient at node `p`.
    #[inline(always)]
    fn geometry(&self, p: [i64; 3]) -> (f64, [f64; 3]) {
        let v = self.offset(p);
        let d = norm3(v);
        if d > 0.0 {
            (d, v.map(|x| x / d))
        } else {
            (0.0, [0.0; 3])
        }
    }

    /// Time of node `q` with factor `tau`.
    #[inline(always)]
    fn time(&self, q: [i64; 3], tau: f32) -> f64 {
        time_of(tau, norm3(self.offset(q)))
    }

    #[inline(always)]
    fn is_frozen(&self, p: [i64; 3]) -> bool {
        self.frozen
            .is_some_and(|(lo, hi)| (0..3).all(|a| p[a] >= lo[a] && p[a] <= hi[a]))
    }

    /// Set the time `t` of node `i` at distance `d` if earlier (the
    /// source node, at time 0, is never lowered).
    #[inline(always)]
    fn set(&mut self, i: usize, t: f64, d: f64) {
        if d > 0.0 {
            self.put(i, (t / d) as f32, t as f32);
        }
    }

    /// Set the factor `tau` and time `t` of node `i` if earlier.
    #[inline(always)]
    fn put(&mut self, i: usize, tau: f32, t: f32) {
        // `+ 0.0` turns -0 (from a -0 slowness) into +0: the sign bit is
        // the accepted flag, and keys order by bits
        let (tau, t) = (tau + 0.0, t + 0.0);
        if self.tt.lower(i, tau) {
            self.heap.push(key(t, i));
        }
    }

    /// Solve the box of cells around the source on a finer grid and set
    /// its times on the nodes of the box (local source grid refinement).
    /// The fine grid also covers `REFINE_HALO` cells around the box, so
    /// paths leaving and re-entering the box are seen. The box's interior
    /// nodes keep their times unless an edge path from outside is faster;
    /// its faces stay correctable by the coarse march.
    fn refine(&mut self, levels: u32) {
        let mut lo = [0i64; 3];
        let mut hi = [0i64; 3];
        let mut glo = [0i64; 3];
        let mut ghi = [0i64; 3];
        for a in 0..3 {
            let c = (self.src[a].floor() as i64).min(self.n[a] - 2);
            lo[a] = (c - REFINE_RADIUS).max(0);
            hi[a] = (c + 1 + REFINE_RADIUS).min(self.n[a] - 1);
            glo[a] = (lo[a] - REFINE_HALO).max(0);
            ghi[a] = (hi[a] + REFINE_HALO).min(self.n[a] - 1);
        }
        let shape =
            std::array::from_fn::<usize, 3, _>(|a| ((ghi[a] - glo[a]) * REFINE + 1) as usize);
        let fine = Array3::from_shape_fn((shape[0], shape[1], shape[2]), |(i, j, k)| {
            let f = [i as i64, j as i64, k as i64];
            let c: [i64; 3] =
                std::array::from_fn(|a| glo[a] + (f[a] / REFINE).min(ghi[a] - glo[a] - 1));
            self.hs[self.idx(c)] / REFINE as f64
        });
        let src = std::array::from_fn(|a| (self.src[a] - glo[a] as f64) * REFINE as f64);
        let tau = solve(fine.view(), src, self.second_order, levels - 1);
        let fstride = [shape[1] * shape[2], shape[2], 1];
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let p = [x, y, z];
                    let fi: usize = (0..3)
                        .map(|a| ((p[a] - glo[a]) * REFINE) as usize * fstride[a])
                        .sum();
                    let i = self.idx(p);
                    // `REFINE` times the fine factor (exact in float32):
                    // the same time at a `REFINE` times smaller distance
                    let tau = tau[fi] * REFINE as f32;
                    let t = self.time(p, tau);
                    self.put(i, tau, t as f32);
                }
            }
        }
        // The box's nodes are final except its faces that are not on the
        // grid boundary, which stay open to the coarse updates.
        let flo = std::array::from_fn(|a| if lo[a] > 0 { lo[a] + 1 } else { lo[a] });
        let fhi = std::array::from_fn(|a| {
            if hi[a] < self.n[a] - 1 {
                hi[a] - 1
            } else {
                hi[a]
            }
        });
        self.frozen = Some((flo, fhi));
    }

    /// Exact times at the nodes of the cells containing the source.
    fn initialize(&mut self) {
        let ranges: [[i64; 2]; 3] = std::array::from_fn(|a| {
            source_cells(self.src[a], self.n[a] as usize).map(|c| c as i64)
        });
        for cx in ranges[0][0]..=ranges[0][1] {
            for cy in ranges[1][0]..=ranges[1][1] {
                for cz in ranges[2][0]..=ranges[2][1] {
                    let Some(s) = self.cell([cx, cy, cz]) else {
                        continue;
                    };
                    for corner in 0..8 {
                        let p = [
                            cx + (corner >> 2 & 1),
                            cy + (corner >> 1 & 1),
                            cz + (corner & 1),
                        ];
                        let d = norm3(self.offset(p));
                        // at the source node, the fastest of the cells
                        self.put(self.idx(p), s as f32, (s * d) as f32);
                    }
                }
            }
        }
        debug_assert!(!self.heap.keys.is_empty(), "a valid source lies in a cell");
    }

    fn march(&mut self) {
        let st = self.stride;
        while let Some(k) = self.heap.pop() {
            let i = k as u32 as usize;
            if self.tt.is_done(i) {
                continue;
            }
            self.tt.accept(i);
            let q = [
                i as i64 / st[0],
                (i as i64 % st[0]) / st[1],
                i as i64 % st[1],
            ];
            // all six neighbours inside the grid and outside the refined
            // box: no per-neighbour checks
            let open = (0..3).all(|a| q[a] >= 1 && q[a] <= self.n[a] - 2)
                && !self
                    .frozen
                    .is_some_and(|(lo, hi)| (0..3).all(|a| q[a] >= lo[a] - 1 && q[a] <= hi[a] + 1));
            for a in 0..3 {
                for s in [-1i64, 1] {
                    let mut p = q;
                    p[a] -= s;
                    if !open && !self.inside(p) {
                        continue;
                    }
                    let ip = (i as i64 - s * st[a]) as usize;
                    if self.tt.is_done(ip) {
                        continue;
                    }
                    if !open && self.is_frozen(p) {
                        // a refined node keeps its time unless a path
                        // leaving the refined grid is faster (e.g. around
                        // a slow body): only the edge paths, which are
                        // never earlier than a real path, correct it
                        let v = self.edge_slowness(p, a, s);
                        if !v.is_nan() {
                            let t = self.time(q, -self.tt.raw(i)) + v;
                            self.set(ip, t, norm3(self.offset(p)));
                        }
                    } else {
                        self.update(p, ip, a, s);
                    }
                }
            }
        }
    }

    /// Slowness of the cells sharing the edge `p -> p + s e_a`, by side
    /// of the other two axes `b`, `c` (NaN outside the grid).
    #[inline(always)]
    fn edge_cells(&self, p: [i64; 3], ip: usize, a: usize, s: i64) -> [[f64; 2]; 2] {
        let (b, c) = other_axes(a);
        let st = self.stride;
        if p[b] >= 1 && p[b] <= self.n[b] - 2 && p[c] >= 1 && p[c] <= self.n[c] - 2 {
            // all four cells exist (p and p + s e_a are inside)
            let base = ip as i64 + s.min(0) * st[a];
            return [
                [
                    self.slow((base - st[b] - st[c]) as usize),
                    self.slow((base - st[b]) as usize),
                ],
                [self.slow((base - st[c]) as usize), self.slow(base as usize)],
            ];
        }
        let mut lo = p;
        lo[a] += s.min(0);
        let mut slow = [[f64::NAN; 2]; 2];
        for (ib, sb) in [(0usize, -1i64), (1, 1)] {
            for (ic, sc) in [(0usize, -1i64), (1, 1)] {
                let mut cell = lo;
                cell[b] += sb.min(0);
                cell[c] += sc.min(0);
                slow[ib][ic] = self.cell(cell).unwrap_or(f64::NAN);
            }
        }
        slow
    }

    /// Slowness of the fastest cell along the edge `p -> p + s e_a` (NaN
    /// if the edge has no cell in the grid).
    fn edge_slowness(&self, p: [i64; 3], a: usize, s: i64) -> f64 {
        self.edge_cells(p, self.idx(p), a, s)
            .into_iter()
            .flatten()
            .filter(|v| !v.is_nan())
            .fold(f64::NAN, f64::min)
    }

    /// Recompute the updates of `p` (index `ip`) that use its newly
    /// accepted neighbour at `p + s e_a`: through each of the four cells
    /// sharing the edge to it, and along that edge.
    #[inline(always)]
    fn update(&mut self, p: [i64; 3], ip: usize, a: usize, s: i64) {
        let (b, c) = other_axes(a);
        let (d, g) = self.geometry(p);
        if d == 0.0 {
            return;
        }
        let ta = self.term(p, ip, d, g, a, s);
        let Term::Done { t1: t_a, .. } = ta else {
            // the accepted neighbour's factor is not finite (beyond
            // float32): no update from it
            return;
        };
        let slow = self.edge_cells(p, ip, a, s);
        let st = self.stride;
        // index of the cell on side (sb, sc) of axes b, c (if it exists)
        let base = ip as i64 + s.min(0) * st[a];
        let cell = |sb: i64, sc: i64| base + sb.min(0) * st[b] + sc.min(0) * st[c];
        // the terms through cell `ci` of slowness `v`, each first order
        // where its second-order stencil leaves for a cell of another
        // slowness (an interface: the time is not smooth there)
        let smooth = |t: Term, v: f64, beyond: i64| match t {
            Term::Done { w, .. } if w > 1.0 && interface(v, self.slow(beyond as usize)) => {
                t.first_order()
            }
            _ => t,
        };
        let v = slow[0][0];
        let mut best;
        let mut fastest = v;
        if slow[0][1] == v && slow[1][0] == v && slow[1][1] == v {
            // Equal cells (no interface): the update through the cell on
            // the upwind side of each axis is the smallest, as in
            // Godunov's scheme.
            let (sb, sc) = (self.upwind(p, ip, g, b), self.upwind(p, ip, g, c));
            let ci = cell(sb, sc);
            let tb = smooth(self.term(p, ip, d, g, b, sb), v, ci + sb * st[b]);
            let tc = smooth(self.term(p, ip, d, g, c, sc), v, ci + sc * st[c]);
            best = through(d, v, [smooth(ta, v, ci + s * st[a]), tb, tc]);
        } else {
            best = f64::INFINITY;
            let tb = [self.term(p, ip, d, g, b, -1), self.term(p, ip, d, g, b, 1)];
            let tc = [self.term(p, ip, d, g, c, -1), self.term(p, ip, d, g, c, 1)];
            for (ib, sb) in [-1i64, 1].into_iter().enumerate() {
                for (ic, sc) in [-1i64, 1].into_iter().enumerate() {
                    let v = slow[ib][ic];
                    if v.is_nan() {
                        continue;
                    }
                    fastest = if fastest.is_nan() { v } else { fastest.min(v) };
                    let ci = cell(sb, sc);
                    let terms = [
                        smooth(ta, v, ci + s * st[a]),
                        smooth(tb[ib], v, ci + sb * st[b]),
                        smooth(tc[ic], v, ci + sc * st[c]),
                    ];
                    best = best.min(through(d, v, terms));
                }
            }
        }
        // The straight path along the edge through its fastest cell: a
        // real path, so the time is never later than this (it carries head
        // waves along interfaces where the cell updates are inaccurate).
        if !fastest.is_nan() {
            best = best.min(t_a + fastest);
        }
        if best.is_finite() {
            self.set(ip, best, d);
        }
    }

    /// The side (-1 or +1) of axis `i` whose term gives the smaller update
    /// through equal cells: a source tie, else the earlier accepted node.
    #[inline(always)]
    fn upwind(&self, p: [i64; 3], ip: usize, g: [f64; 3], i: usize) -> i64 {
        let rank = |si: i64| {
            if (0..self.n[i]).contains(&(p[i] + si))
                && let Some(tau) = self.tt.done((ip as i64 + si * self.stride[i]) as usize)
            {
                // the squared time orders the same (no square root)
                let mut q = p;
                q[i] += si;
                let v = self.offset(q);
                return f64::from(tau).powi(2) * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
            if ties(p[i] as f64 - self.src[i], g[i], si) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        };
        if rank(1) < rank(-1) { 1 } else { -1 }
    }

    /// Upwind term of node `p` (index `ip`) along axis `i` towards side
    /// `si`.
    #[inline(always)]
    fn term(&self, p: [i64; 3], ip: usize, d: f64, g: [f64; 3], i: usize, si: i64) -> Term {
        let off = si * self.stride[i];
        let mut q1 = p;
        q1[i] += si;
        if q1[i] >= 0 && q1[i] < self.n[i] {
            let i1 = (ip as i64 + off) as usize;
            if let Some(tau1) = self.tt.done(i1) {
                let t1 = self.time(q1, tau1);
                let mut second = None;
                let mut q2 = q1;
                q2[i] += si;
                if self.second_order && q2[i] >= 0 && q2[i] < self.n[i] {
                    let i2 = (i1 as i64 + off) as usize;
                    if let Some(tau2) = self.tt.done(i2) {
                        let t2 = self.time(q2, tau2);
                        if t2 <= t1 {
                            second = Some((t2, tau2));
                        }
                    }
                }
                return done_term(t1, tau1, second, d, g[i], si);
            }
        }
        tie_or_none(p[i] as f64 - self.src[i], g[i], si)
    }
}

/// Term of an accepted upwind node with time `t1` and factor `tau1` (and
/// the accepted, not later node beyond it, for second order).
#[inline(always)]
fn done_term(t1: f64, tau1: f32, second: Option<(f64, f32)>, d: f64, g: f64, si: i64) -> Term {
    let sf = si as f64;
    let tau1 = f64::from(tau1);
    let (mut w, mut k, mut kt) = (1.0, tau1, t1);
    if let Some((t2, tau2)) = second {
        // second order when the next node is accepted and not later
        let k2 = 2.0 * tau1 - 0.5 * f64::from(tau2);
        if k2.is_finite() {
            (w, k, kt) = (1.5, k2, 2.0 * t1 - 0.5 * t2);
        }
    }
    if !k.is_finite() {
        return Term::Unusable;
    }
    Term::Done {
        alpha: g - sf * w * d,
        beta: sf * d * k,
        t1,
        tau1,
        w,
        kt,
        sd: sf * d,
    }
}

/// Term without an accepted upwind node: a tie with the source direction
/// if the source lies within half a cell of the node's plane (the upwind
/// node may tie with the node), else none.
#[inline(always)]
fn tie_or_none(offset: f64, g: f64, si: i64) -> Term {
    if ties(offset, g, si) {
        Term::Tie { alpha: g }
    } else {
        Term::None
    }
}

/// The tie rule of [`tie_or_none`]: the node is within half a cell of the
/// source along the axis (`offset`, grid units) and side `si` is not
/// downwind of the update's direction `g`.
#[inline(always)]
fn ties(offset: f64, g: f64, si: i64) -> bool {
    si as f64 * g <= 0.0 && offset.abs() <= 0.5 + 1e-9
}

/// Update through one cell of slowness `v`: factored if every upwind `tau`
/// is within [`FACTOR_RANGE`] of `v`, else unfactored.
#[inline(always)]
fn through(d: f64, v: f64, terms: [Term; 3]) -> f64 {
    if factorable(v, &terms) {
        factored(d, v, &terms)
    } else {
        unfactored(v, &terms)
    }
}

/// Upwind information of one axis and side.
#[derive(Clone, Copy)]
enum Term {
    /// Accepted upwind node with time `t1` and factor `tau1`. Factored:
    /// `dT/dx_i = alpha * tau + beta`; unfactored: `|dT/dx_i| = w * T -
    /// kt` (first order `w = 1`, `kt = t1`; second order `w = 1.5`).
    Done {
        alpha: f64,
        beta: f64,
        t1: f64,
        tau1: f64,
        w: f64,
        kt: f64,
        /// Side times distance to the source (`alpha = g - w sd`).
        sd: f64,
    },
    /// Source within half a cell of the node's plane (factored only):
    /// `dT/dx_i = alpha * tau`.
    Tie { alpha: f64 },
    /// No upwind information: the axis is dropped (`dT/dx_i = 0`).
    None,
    /// An upwind node whose factor is not finite (a slowness beyond the
    /// float32 range): no update through this side.
    Unusable,
}

impl Term {
    /// The first-order form of a term.
    #[inline(always)]
    fn first_order(self) -> Term {
        match self {
            Term::Done {
                alpha,
                t1,
                tau1,
                w,
                sd,
                ..
            } => Term::Done {
                alpha: alpha + (w - 1.0) * sd,
                beta: sd * tau1,
                t1,
                tau1,
                w: 1.0,
                kt: t1,
                sd,
            },
            t => t,
        }
    }
}

/// True if the factored update suits a cell of slowness `slow`: every
/// upwind node's `tau` is within [`FACTOR_RANGE`] of it.
#[inline]
fn factorable(slow: f64, terms: &[Term; 3]) -> bool {
    terms.iter().all(|t| match *t {
        Term::Done { tau1, .. } => tau1 <= FACTOR_RANGE * slow && tau1 * FACTOR_RANGE >= slow,
        _ => true,
    })
}

/// Factored update through a cell of slowness `slow`: `|grad T| = slow`
/// with `T = tau d`, causal (not earlier than the accepted nodes used);
/// infinite if there is none.
#[inline]
fn factored(d: f64, slow: f64, terms: &[Term; 3]) -> f64 {
    let (mut qa, mut qb, mut qc) = (0.0, 0.0, -slow * slow);
    let mut t_max: f64 = 0.0;
    for term in terms {
        let (alpha, beta) = match *term {
            Term::Done {
                alpha, beta, t1, ..
            } => {
                t_max = t_max.max(t1);
                (alpha, beta)
            }
            Term::Tie { alpha } => (alpha, 0.0),
            Term::None => continue,
            Term::Unusable => return f64::INFINITY,
        };
        qa += alpha * alpha;
        qb += 2.0 * alpha * beta;
        qc += beta * beta;
    }
    match larger_root(qa, qb, qc) {
        Some(tau) if tau * d >= t_max => tau * d,
        _ => f64::INFINITY,
    }
}

/// Unfactored update through a cell of slowness `slow` from the accepted
/// upwind nodes, dropping the latest node until the solution is causal;
/// infinite if there is none.
#[inline]
fn unfactored(slow: f64, terms: &[Term; 3]) -> f64 {
    let mut v = [(0.0, 0.0, 0.0); 3];
    let mut n = 0;
    for t in terms {
        if let Term::Done { t1, w, kt, .. } = *t {
            v[n] = (w, kt, t1);
            n += 1;
        }
    }
    v[..n].sort_unstable_by(|x, y| x.2.total_cmp(&y.2));
    while n > 0 {
        let (mut qa, mut qb, mut qc) = (0.0, 0.0, -slow * slow);
        for &(w, k, _) in &v[..n] {
            qa += w * w;
            qb -= 2.0 * w * k;
            qc += k * k;
        }
        if let Some(t) = larger_root(qa, qb, qc)
            && t >= v[n - 1].2
        {
            return t;
        }
        n -= 1;
    }
    f64::INFINITY
}

/// Larger root of `a x^2 + b x + c`, if real and finite.
#[inline]
fn larger_root(a: f64, b: f64, c: f64) -> Option<f64> {
    let disc = b * b - 4.0 * a * c;
    let r = (-b + disc.sqrt()) / (2.0 * a);
    (a > 0.0 && disc >= 0.0 && r.is_finite()).then_some(r)
}

#[cfg(test)]
mod tests {
    //! Exactness and input checks; the accuracy against analytic solutions
    //! and the original Grid2Time is in `tests/accuracy.rs`.
    use super::*;
    use proptest::prelude::*;

    /// Largest error relative to the exact time `hs * distance`.
    fn homogeneous_err(t: &Array3<f32>, hs: f64, src: [f64; 3]) -> f64 {
        let mut err: f64 = 0.0;
        for ((i, j, k), &v) in t.indexed_iter() {
            let p = [i as f64, j as f64, k as f64];
            let d = (0..3).map(|a| (p[a] - src[a]).powi(2)).sum::<f64>().sqrt();
            let exact = hs * d;
            let e = (f64::from(v) - exact).abs() / exact.max(hs);
            assert!(e.is_finite(), "non-finite time {v} at {:?}", (i, j, k));
            err = err.max(e);
        }
        err
    }

    /// Single-precision storage: exact to a few float32 roundings (the
    /// factor `tau` is stored in float32 too).
    const F32_REL: f64 = 8.0 * f32::EPSILON as f64;

    #[test]
    fn homogeneous_is_exact_for_node_face_edge_and_interior_sources() {
        let m = Array3::from_elem((14, 15, 13), 0.2);
        for src in [
            [5.0, 6.0, 7.0],  // node
            [5.0, 6.0, 7.5],  // edge (x, y on nodes)
            [5.0, 6.25, 7.5], // face (x on a node)
            [5.3, 6.7, 2.2],  // interior
            [0.0, 0.0, 0.0],  // grid corner
            [13.0, 14.0, 12.0],
        ] {
            for order in [false, true] {
                let t = fast_marching(m.view(), src, order).unwrap();
                let e = homogeneous_err(&t, 0.2, src);
                assert!(e < F32_REL, "src {src:?} order2 {order} err {e}");
            }
        }
    }

    #[test]
    fn errors() {
        let m = Array3::from_elem((3, 3, 3), 0.1);
        assert!(fast_marching(m.view(), [3.0, 0.0, 0.0], true).is_err());
        assert!(fast_marching(m.view(), [f64::NAN, 0.0, 0.0], true).is_err());
        let small = Array3::from_elem((1, 3, 3), 0.1);
        assert!(fast_marching(small.view(), [0.0; 3], true).is_err());
        let mut bad = m.clone();
        bad[[1, 1, 1]] = -1.0;
        assert!(fast_marching(bad.view(), [0.0; 3], true).is_err());
        bad[[1, 1, 1]] = f64::INFINITY;
        assert!(fast_marching(bad.view(), [0.0; 3], true).is_err());
        // finite, but times beyond float32
        bad[[1, 1, 1]] = 1e40;
        assert!(fast_marching(bad.view(), [0.0; 3], true).is_err());
        let sheet = Array2::from_elem((3, 3), 1e40);
        assert!(fast_marching_2d(sheet.view(), [0.0; 2], true).is_err());
    }

    /// A -0 slowness is +0 (the sign bit of a factor is the accepted flag).
    #[test]
    fn negative_zero_slowness() {
        let mut m = Array3::from_elem((10, 10, 10), 0.2);
        m[[0, 0, 0]] = 0.0;
        let t = fast_marching(m.view(), [0.0; 3], true).unwrap();
        m[[0, 0, 0]] = -0.0;
        assert_eq!(fast_marching(m.view(), [0.0; 3], true).unwrap(), t);
        let mut m = Array2::from_elem((10, 10), 0.2);
        m[[0, 0]] = 0.0;
        let t = fast_marching_2d(m.view(), [0.0; 2], true).unwrap();
        m[[0, 0]] = -0.0;
        assert_eq!(fast_marching_2d(m.view(), [0.0; 2], true).unwrap(), t);
    }

    /// A slow wall through the refined box: nodes behind it inside the box
    /// take the path around the wall, which leaves the refined grid.
    #[test]
    fn paths_leaving_the_refined_box() {
        let mut hs = Array3::from_elem((25, 25, 25), 1.0);
        hs.slice_mut(ndarray::s![11, ..18, ..]).fill(100.0);
        let t = fast_marching(hs.view(), [10.0, 10.0, 10.0], true).unwrap();
        // around the wall's end at y = 18: at least the straight lines
        // via (11..12, 18), at most the path along the grid lines
        let shortest = 2.0 * (8.0f64 * 8.0 + 1.5 * 1.5).sqrt();
        let v = f64::from(t[[13, 10, 10]]);
        assert!(v >= shortest - 0.5 && v <= 19.0 + 1e-4, "{v}");
    }

    /// The heap holds each node at most once, and its capacity never
    /// grows beyond one entry per node (the memory budget counts that):
    /// pushing every node, also past a growth step, and lowering keys.
    #[test]
    fn heap_capacity_is_capped_at_the_nodes() {
        for n in [1, 10, 1024, 1025, 1500, 3000] {
            let mut h = Heap::new(n);
            for i in (0..n).rev() {
                h.push(key(1.0 + i as f32, i));
            }
            for i in 0..n {
                h.push(key(0.5, i));
            }
            assert_eq!(h.keys.len(), n);
            assert!(h.keys.capacity() <= n, "{n}: {}", h.keys.capacity());
            let mut last = 0;
            while let Some(e) = h.pop() {
                assert!(e >= last);
                last = e;
            }
        }
    }

    #[test]
    fn refined_grid_size() {
        // 13 coarse cells (box and halo) at 4 times finer, or the whole grid
        assert_eq!(refined_nodes([14, 14, 14]), 53 * 53 * 53);
        assert_eq!(refined_nodes([100, 3, 2]), 53 * 9 * 5);
    }

    #[test]
    fn zero_slowness_cells() {
        // zero slowness (infinite velocity) carries the source time
        let m = Array3::from_elem((4, 4, 4), 0.0);
        let t = fast_marching(m.view(), [1.5, 1.5, 1.5], true).unwrap();
        assert!(t.iter().all(|&v| v == 0.0));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn homogeneous_random_sources(
            sx in 0.0f64..11.0, sy in 0.0f64..11.0, sz in 0.0f64..11.0,
            hs in 0.01f64..2.0, snap in 0usize..4,
        ) {
            // Snap some coordinates to nodes so that node, edge and face
            // sources are drawn too.
            let mut src = [sx, sy, sz];
            for (a, v) in src.iter_mut().enumerate() {
                if snap > a {
                    *v = v.round();
                }
            }
            let m = Array3::from_elem((12, 12, 12), hs);
            let t = fast_marching(m.view(), src, true).unwrap();
            let e = homogeneous_err(&t, hs, src);
            prop_assert!(e <= F32_REL, "err {}", e);
        }
    }
}
