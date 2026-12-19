//! First-arrival times by Podvin & Lecomte's finite differences
//! (Podvin & Lecomte, 1991, Geophys. J. Int. 105, 271-284), the method of
//! NonLinLoc's Grid2Time (`Time_3d_NLL.c`, P. Podvin's Time_3d).
//!
//! Method:
//!
//! * Cell slowness, as in NonLinLoc's `SLOW_LEN` grids: value
//!   `hs[i, j, k]` is the slowness times spacing of the cell between nodes
//!   `i..i+1`, `j..j+1`, `k..k+1` (the last index along each axis is not
//!   used; cells outside the model are infinitely slow).
//! * Huygens' principle on the cells: a node's time is the smallest over
//!   the transmitted (1D, 2D and 3D), diffracted (edge and point) and head
//!   waves through the cells around it from its timed neighbours, each
//!   exact for a locally plane wavefront in a homogeneous cell.
//! * Wavefront expansion over a growing box around the source: each step
//!   times one side (a plane of nodes) of the box from the plane behind it,
//!   first with the stencils that use only the plane behind (explicit
//!   step), then with those along the side itself, scanned in each of the
//!   four in-plane directions that the times call for (implicit step).
//!   Head waves along a side flag the scans that must follow them, and a
//!   side whose nodes are last timed by a wave along it sends the
//!   computation back through the planes behind it (reverse propagation),
//!   until no time changes.
//! * Source: exact times in the largest box of homogeneous cells around the
//!   source (within [`HOMOGENEITY`]); if that box reaches less than
//!   [`INIT_MIN`] cells from the source on some side (inside the grid), the
//!   cube reaching `INIT_MIN` cells from the source node on every side is
//!   first solved on a grid twice as fine, whose times seed the cube.
//!
//! Each side is computed in double precision on contiguous copies of its
//! two node planes and two cell planes ([`face`]); times are stored
//! between sides in single precision, the precision of NonLinLoc's time
//! grids. `PORTING.md` describes the differences from `Time_3d_NLL.c`.

mod face;

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, s};

use crate::eikonal::{check_grid, check_input, other_axes, source_cells};
use crate::error::{EikonalError, Result};
use face::Face;

/// Relative slowness tolerance of the homogeneous box around the source
/// whose times are set exactly (`GT_PLFD` `hs_eps_init`, 1e-3 in
/// NonLinLoc's examples).
pub const HOMOGENEITY: f64 = 1e-3;

/// Cells that the exact box must reach from the source node on every side
/// inside the grid; a smaller box is replaced by a solve on a twice finer
/// grid reaching this many cells from the source node on every side
/// (`INIT_MIN`).
pub const INIT_MIN: usize = 7;

/// Half-width (cells of the finest grid) of the box around the source
/// node first timed along straight rays where the homogeneous box is
/// smaller; these times are upper bounds that the finite differences,
/// growing from the inner box, lower where a refracted path is faster.
/// The original times only the source cell's nodes there (with the source
/// cell's slowness); the finite differences continued from that box are
/// late by about 0.02 s at its neighbours in a 1% per cell gradient, an
/// error carried to the whole grid. Radius 1, 2, 3, 4 gave largest errors
/// of 0.0506, 0.0456, 0.0428, 0.0407 s on the 3D gradient case of
/// `tests/accuracy.rs` (0.0667 s with none, 0.0591 s for the original) and
/// left the layered cases unchanged, also with the source 0.25 km from a
/// 1:5 contrast.
pub const EXACT_RADIUS: usize = 3;

/// Once a face of the homogeneous box around the source meets a
/// heterogeneity, the other faces grow no further than this many cells
/// from the source. Unbounded, a box spanning the grid along a layer
/// (a station above a flat interface on a wide 2D grid) sends each later
/// side's head waves back through all of it: 1775 reverse passes and 5
/// times the work on a 1001 x 301 sheet. The original stops every face
/// soon after the first meets a heterogeneity, which loses accuracy
/// (0.0459 s instead of 0.0224 s with the source 0.25 km above an
/// interface in `tests/accuracy.rs`); this radius gives the same errors
/// as no bound on every case there (12 and 16 did not).
pub const BOX_RADIUS: usize = 3 * INIT_MIN;

/// Smallest relative decrease of a stored time that counts as a change
/// of its side (which continues the reverse passes): 8 float32 roundings.
const CHANGE: f64 = 8.0 * f32::EPSILON as f64;

/// First-arrival times (s) at the nodes from a point source.
///
/// * `hs`: slowness times node spacing (`SLOW_LEN`), shape `(nx, ny, nz)`,
///   finite and non-negative. Value `[i, j, k]` belongs to the cell between
///   nodes `i..i+1`, `j..j+1`, `k..k+1`; the last index along each axis is
///   not used.
/// * `source`: source position in grid-index units (each in `[0, n-1]`).
///
/// The working memory is the float32 times (4 bytes per node) and the
/// planes of one side ([`work_bytes`]), plus a standard-layout copy of
/// `hs` if it is not in that layout.
pub fn podvin_lecomte(hs: ArrayView3<f64>, source: [f64; 3]) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    check_input(&[nx, ny, nz], &source, hs.iter())?;
    podvin_lecomte_checked(hs, source)
}

/// [`podvin_lecomte`] on a model whose slowness values passed
/// [`check_slowness`](crate::check_slowness) (the travel-time
/// grids check each model once for all stations).
pub fn podvin_lecomte_checked(hs: ArrayView3<f64>, source: [f64; 3]) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    check_grid(&[nx, ny, nz], &source)?;
    let hs = hs.as_standard_layout();
    let t = solve(
        hs.as_slice().expect("standard layout"),
        [nx, ny, nz],
        source,
        0,
    );
    Ok(Array3::from_shape_vec((nx, ny, nz), t).expect("shape kept"))
}

/// The bare finite-difference scheme from a source at node `node`, with
/// time 0 there and no other initialization (the original's
/// multiple-source mode with one finite time): for validating the scheme
/// against `Time_3d`. `hs` as in [`podvin_lecomte`].
pub fn podvin_lecomte_from_node(hs: ArrayView3<f64>, node: [usize; 3]) -> Result<Array3<f32>> {
    let (nx, ny, nz) = hs.dim();
    check_input(&[nx, ny, nz], &node.map(|v| v as f64), hs.iter())?;
    let hs = hs.as_standard_layout();
    let mut s = Solver::new(hs.as_slice().expect("standard layout"), [nx, ny, nz]);
    s.lo = node;
    s.hi = node;
    let i = s.node(node);
    s.t[i] = 0.0;
    s.expand();
    Ok(Array3::from_shape_vec((nx, ny, nz), s.t).expect("shape kept"))
}

/// First-arrival times (s) on a 2D sheet (`GRID2D`) from a source in it.
///
/// * `hs`: slowness times node spacing of the sheet's cells, shape
///   `(ny, nz)` (value `[j, k]` belongs to the cell between nodes `j..j+1`,
///   `k..k+1`), finite and non-negative.
/// * `source`: source position (y, z) in grid-index units.
///
/// As Grid2Time does, the sheet is solved as a slab one cell thick (two
/// planes of nodes) with the source on one face; its times are returned.
pub fn podvin_lecomte_2d(hs: ArrayView2<f64>, source: [f64; 2]) -> Result<Array2<f32>> {
    let (ny, nz) = hs.dim();
    check_input(&[ny, nz], &source, hs.iter())?;
    let mut slab = Array3::zeros((2, ny, nz));
    slab.slice_mut(s![0, .., ..]).assign(&hs);
    slab_checked(slab.view(), source)
}

/// Grid2Time's 2D grid: the times of the first plane of a model of two
/// planes, `hs` of shape `(2, ny, nz)` (its second plane's cells are not
/// used; the first plane's values passed
/// [`check_slowness`](crate::check_slowness)), from source
/// `(0, y, z)`, without copying the model if it is in standard layout.
pub fn slab_checked(hs: ArrayView3<f64>, source: [f64; 2]) -> Result<Array2<f32>> {
    let (nx, ny, nz) = hs.dim();
    if nx != 2 {
        return Err(EikonalError::InvalidParameter(format!(
            "a slab must have 2 planes, got {nx}"
        )));
    }
    check_grid(&[ny, nz], &source)?;
    let hs = hs.as_standard_layout();
    let mut t = solve(
        hs.as_slice().expect("standard layout"),
        [2, ny, nz],
        [0.0, source[0], source[1]],
        0,
    );
    t.truncate(ny * nz);
    t.shrink_to_fit();
    Ok(Array2::from_shape_vec((ny, nz), t).expect("shape kept"))
}

/// Working memory (bytes) of one solve on a grid of `shape` (a 2D sheet
/// has `shape[0] == 1` and is solved as a slab of two planes): the float32
/// times, the planes of the largest side and the refined source grid with
/// its own planes, which are alive at the same time.
pub fn work_bytes(shape: [usize; 3]) -> usize {
    let shape = if shape[0] == 1 {
        [2, shape[1], shape[2]]
    } else {
        shape
    };
    // the refined grid: twice as fine over the source's node +- INIT_MIN
    // and a cell beyond, clipped to the grid
    let fine = std::array::from_fn::<usize, 3, _>(|a| (2 * shape[a] - 1).min(4 * INIT_MIN + 3));
    grid_bytes(shape) + grid_bytes(fine) + fine.iter().product::<usize>() * 8
}

/// Times and side planes of one grid of `shape`. An axis of 2 nodes has
/// no sides: the box around the source spans both from the start.
fn grid_bytes(n: [usize; 3]) -> usize {
    let nodes: usize = n.iter().product();
    let face = (0..3)
        .filter(|&a| n[a] > 2)
        .map(|a| {
            let (u, v) = other_axes(a);
            Face::bytes(n[u], n[v])
        })
        .max()
        .unwrap_or(0);
    nodes * 4 + face
}

/// Grid of cell slowness in standard layout, with the timed box.
struct Solver<'a> {
    hs: &'a [f64],
    n: [usize; 3],
    stride: [usize; 3],
    t: Vec<f32>,
    /// Timed box (inclusive node ranges).
    lo: [usize; 3],
    hi: [usize; 3],
    face: Face,
}

/// Round half up (`NINT` of a non-negative coordinate).
fn nearest(x: f64) -> usize {
    (x + 0.5).floor() as usize
}

/// Times on a validated grid (`level` 1 for the refined source grid, which
/// is not refined again).
fn solve(hs: &[f64], n: [usize; 3], source: [f64; 3], level: u32) -> Vec<f32> {
    let mut s = Solver::new(hs, n);
    s.initialize(source, level);
    // the box spans every axis of 2 nodes, so no side along one is timed
    // (`work_bytes` counts none; the from-node scheme times them)
    debug_assert!((0..3).all(|a| n[a] > 2 || (s.lo[a], s.hi[a]) == (0, 1)));
    s.expand();
    s.t
}

impl<'a> Solver<'a> {
    /// No times yet, an empty box.
    fn new(hs: &'a [f64], n: [usize; 3]) -> Self {
        Self {
            hs,
            n,
            stride: [n[1] * n[2], n[2], 1],
            t: vec![f32::INFINITY; n.iter().product()],
            lo: [0; 3],
            hi: [0; 3],
            face: Face::default(),
        }
    }

    #[inline]
    fn node(&self, p: [usize; 3]) -> usize {
        p[0] * self.stride[0] + p[1] * self.stride[1] + p[2] * self.stride[2]
    }

    /// Slowness of the cell with low corner `c` (`None` outside the model).
    fn cell(&self, c: [usize; 3]) -> Option<f64> {
        (0..3)
            .all(|a| c[a] + 1 < self.n[a])
            .then(|| self.hs[self.node(c)])
    }

    /// Exact times around the source, or the refined grid's.
    fn initialize(&mut self, src: [f64; 3], level: u32) {
        let n = self.n;
        // cells containing the source, per axis
        let cells: [[usize; 2]; 3] = std::array::from_fn(|a| source_cells(src[a], n[a]));
        // the source cell (on the high side of a source on a face, inside
        // the grid)
        let hs0 = self
            .cell(std::array::from_fn(|a| {
                (src[a].floor() as usize).min(n[a] - 2)
            }))
            .expect("source inside the grid");
        let tol = hs0 * HOMOGENEITY;
        let same = |v: f64| (v - hs0).abs() <= tol;
        let mut src_cells = Vec::with_capacity(8);
        for x in cells[0][0]..=cells[0][1] {
            for y in cells[1][0]..=cells[1][1] {
                for z in cells[2][0]..=cells[2][1] {
                    let c = [x, y, z];
                    src_cells.push((c, self.cell(c).expect("inside")));
                }
            }
        }
        let xs: [usize; 3] = std::array::from_fn(|a| nearest(src[a]));
        let dist = |p: [usize; 3]| -> f64 {
            (0..3)
                .map(|a| (p[a] as f64 - src[a]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        // the cells around the source's nearest node (which hold the
        // source): if they are homogeneous, grow the box of homogeneous
        // cells from them a face at a time. Starting from these (not only
        // the source's own cells) keeps the box from growing as a thin slab
        // along a gradient, whose finite-difference continuation near the
        // source is poor (as in the original, which starts from them too).
        // Once a face meets a heterogeneity, the others grow no further
        // than `BOX_RADIUS` cells from the source: a flat box spanning the
        // grid along a layer would send each later side's head waves back
        // through all of it.
        let mut blo: [usize; 3] = std::array::from_fn(|a| xs[a].saturating_sub(1));
        let mut bhi: [usize; 3] = std::array::from_fn(|a| xs[a].min(n[a] - 2));
        let homogeneous = src_cells.iter().all(|&(_, v)| same(v));
        let (lo, hi);
        if homogeneous && self.cells_all(blo, bhi, same) {
            let mut open = [[true; 3]; 2];
            let mut radius = usize::MAX;
            loop {
                let mut grew = false;
                for (side, open) in open.iter_mut().enumerate() {
                    for a in 0..3 {
                        if !open[a] {
                            continue;
                        }
                        let next = if side == 0 {
                            blo[a].checked_sub(1).filter(|&c| xs[a] - c <= radius)
                        } else {
                            Some(bhi[a] + 1).filter(|&c| c + 1 < n[a] && c + 1 - xs[a] <= radius)
                        };
                        let ok = next.is_some_and(|c| {
                            let (mut l, mut h) = (blo, bhi);
                            l[a] = c;
                            h[a] = c;
                            self.cells_all(l, h, same)
                        });
                        match (ok, next) {
                            (true, Some(c)) => {
                                if side == 0 {
                                    blo[a] = c;
                                } else {
                                    bhi[a] = c;
                                }
                                grew = true;
                            }
                            (false, Some(_)) => {
                                open[a] = false;
                                radius = BOX_RADIUS;
                            }
                            _ => open[a] = false,
                        }
                    }
                }
                if !grew {
                    break;
                }
            }
            // nodes of the box, but not those on a face inside the grid
            // (an interface: left to the finite differences, which carry
            // head waves along it), keeping the source cells' nodes
            lo = std::array::from_fn::<usize, 3, _>(|a| {
                let l = if blo[a] == 0 { 0 } else { blo[a] + 1 };
                l.min(cells[a][0])
            });
            hi = std::array::from_fn::<usize, 3, _>(|a| {
                let h = if bhi[a] + 2 == n[a] { n[a] - 1 } else { bhi[a] };
                h.max(cells[a][1] + 1)
            });
        } else {
            // the nodes of the source's cells (each timed through the
            // fastest of its cells that hold the source if they differ)
            lo = cells.map(|c| c[0]);
            hi = cells.map(|c| c[1] + 1);
        }
        let reach = (0..3).all(|a| {
            (lo[a] == 0 || xs[a] - lo[a] >= INIT_MIN)
                && (hi[a] == n[a] - 1 || hi[a] - xs[a] >= INIT_MIN)
        });
        if level >= 1 || reach {
            // on the finest grid, a box too small for the finite
            // differences to start from (a point source's wavefront is too
            // curved for their plane-wave stencils next to it) is widened
            // to `EXACT_RADIUS` cells, timed along straight rays through
            // the cells
            let r = if reach { 0 } else { EXACT_RADIUS };
            let wlo: [usize; 3] = std::array::from_fn(|a| lo[a].min(xs[a].saturating_sub(r)));
            let whi: [usize; 3] = std::array::from_fn(|a| hi[a].max((xs[a] + r).min(n[a] - 1)));
            for x in wlo[0]..=whi[0] {
                for y in wlo[1]..=whi[1] {
                    for z in wlo[2]..=whi[2] {
                        let p = [x, y, z];
                        let d = dist(p);
                        let inside = (0..3).all(|a| p[a] >= lo[a] && p[a] <= hi[a]);
                        let t = if !inside {
                            self.ray_time(src, p)
                        } else if homogeneous {
                            hs0 * d
                        } else {
                            src_cells
                                .iter()
                                .filter(|(c, _)| (0..3).all(|a| p[a] >= c[a] && p[a] <= c[a] + 1))
                                .map(|&(_, v)| v * d)
                                .fold(f64::INFINITY, f64::min)
                        };
                        let i = self.node(p);
                        self.t[i] = t as f32;
                    }
                }
            }
            // the straight rays are upper bounds (a refracted path can be
            // faster): the box grows from the inner one, so that its sides
            // and their reverse passes can lower them
            self.lo = lo;
            self.hi = hi;
        } else {
            self.refine(src, xs);
        }
    }

    /// Time along the straight ray from `src` to node `p` through the
    /// cells (a segment on a cell face or edge takes the fastest cell
    /// along it).
    fn ray_time(&self, src: [f64; 3], p: [usize; 3]) -> f64 {
        let q = p.map(|v| v as f64);
        let d: [f64; 3] = std::array::from_fn(|a| q[a] - src[a]);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len == 0.0 {
            return 0.0;
        }
        // ray parameters where it crosses the cell planes
        let mut cuts = vec![0.0, 1.0];
        for a in 0..3 {
            if d[a] != 0.0 {
                let (lo, hi) = (src[a].min(q[a]), src[a].max(q[a]));
                let mut k = lo.floor() + 1.0;
                while k < hi {
                    cuts.push((k - src[a]) / d[a]);
                    k += 1.0;
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        let mut t = 0.0;
        for w in cuts.windows(2) {
            let (a0, a1) = (w[0], w[1]);
            if a1 <= a0 {
                continue;
            }
            let mid: [f64; 3] = std::array::from_fn(|a| src[a] + d[a] * 0.5 * (a0 + a1));
            // candidate cells per axis: two on a cell plane
            let cand = |a: usize| -> [usize; 2] {
                let m = mid[a];
                let k = m.floor();
                let last = self.n[a] - 2;
                if (m - m.round()).abs() < 1e-9 {
                    let k = m.round() as usize;
                    [k.saturating_sub(1), k.min(last)]
                } else {
                    let k = (k as usize).min(last);
                    [k, k]
                }
            };
            let (cx, cy, cz) = (cand(0), cand(1), cand(2));
            let mut h = f64::INFINITY;
            for x in cx {
                for y in cy {
                    for z in cz {
                        h = h.min(self.hs[self.node([x, y, z])]);
                    }
                }
            }
            t += h * (a1 - a0) * len;
        }
        t
    }

    /// True if every cell in the inclusive box `lo..=hi` satisfies `f`.
    fn cells_all(&self, lo: [usize; 3], hi: [usize; 3], f: impl Fn(f64) -> bool) -> bool {
        (lo[0]..=hi[0]).all(|x| {
            (lo[1]..=hi[1]).all(|y| (lo[2]..=hi[2]).all(|z| f(self.hs[self.node([x, y, z])])))
        })
    }

    /// Solve the cube reaching [`INIT_MIN`] cells from source node `xs` on
    /// every side on a grid twice as fine (reaching half a coarse cell beyond the cube
    /// inside the grid) and take its times at the cube's nodes.
    fn refine(&mut self, src: [f64; 3], xs: [usize; 3]) {
        let n = self.n;
        // fine grid extent in coarse coordinates, doubled (integers)
        let a2: [usize; 3] = std::array::from_fn(|a| {
            if xs[a] <= INIT_MIN {
                0
            } else {
                2 * (xs[a] - INIT_MIN) - 1
            }
        });
        let b2: [usize; 3] = std::array::from_fn(|a| {
            if xs[a] + INIT_MIN >= n[a] - 1 {
                2 * (n[a] - 1)
            } else {
                2 * (xs[a] + INIT_MIN) + 1
            }
        });
        let m: [usize; 3] = std::array::from_fn(|a| b2[a] - a2[a] + 1);
        // fine cell j covers coarse [(a2 + j) / 2, (a2 + j + 1) / 2]
        let coarse = |a: usize, j: usize| ((a2[a] + j) / 2).min(n[a] - 2);
        let fine = Array3::from_shape_fn((m[0], m[1], m[2]), |(i, j, k)| {
            0.5 * self.hs[self.node([coarse(0, i), coarse(1, j), coarse(2, k)])]
        });
        let fsrc = std::array::from_fn(|a| 2.0 * src[a] - a2[a] as f64);
        let ft = solve(fine.as_slice().expect("standard"), m, fsrc, 1);
        let fstride = [m[1] * m[2], m[2], 1];
        let lo: [usize; 3] = std::array::from_fn(|a| xs[a].saturating_sub(INIT_MIN));
        let hi: [usize; 3] = std::array::from_fn(|a| (xs[a] + INIT_MIN).min(n[a] - 1));
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let p = [x, y, z];
                    let fi: usize = (0..3).map(|a| (2 * p[a] - a2[a]) * fstride[a]).sum();
                    let i = self.node(p);
                    self.t[i] = ft[fi];
                }
            }
        }
        self.lo = lo;
        self.hi = hi;
    }

    /// Grow the timed box by one side at a time until it fills the grid.
    fn expand(&mut self) {
        loop {
            let mut grew = false;
            for a in 0..3 {
                if self.lo[a] > 0 {
                    self.lo[a] -= 1;
                    self.side_and_reverse(a, self.lo[a], -1);
                    grew = true;
                }
            }
            for a in 0..3 {
                if self.hi[a] + 1 < self.n[a] {
                    self.hi[a] += 1;
                    self.side_and_reverse(a, self.hi[a], 1);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }

    /// Time side `x` normal to axis `s` from the plane `x - dir`, then, as
    /// long as waves along the sides call for it, the planes back towards
    /// (and beyond) the box, alternating direction for nested calls.
    fn side_and_reverse(&mut self, s: usize, x: usize, dir: isize) {
        // the plane ahead of the front, where nested reversals stop
        let limit = x as isize + dir;
        if !self.side(s, x, dir).1 {
            return;
        }
        struct Pass {
            x: isize,
            dir: isize,
            stop: bool,
        }
        let mut stack = vec![Pass {
            x: x as isize - dir,
            dir: -dir,
            stop: false,
        }];
        let n = self.n[s] as isize;
        while let Some(p) = stack.last_mut() {
            let (xr, d) = (p.x, p.dir);
            if p.stop || xr == limit || xr < 0 || xr >= n {
                stack.pop();
                continue;
            }
            let (changed, long) = self.side(s, xr as usize, d);
            if changed {
                p.x += d;
            } else {
                p.stop = true;
            }
            if long {
                stack.push(Pass {
                    x: xr - d,
                    dir: -d,
                    stop: false,
                });
            }
        }
    }

    /// Time plane `x` normal to axis `s` over the box's extent from plane
    /// `x - dir`; returns (any time lowered, head waves along the plane).
    fn side(&mut self, s: usize, x: usize, dir: isize) -> (bool, bool) {
        let (ua, va) = other_axes(s);
        let (ub, ue, vb, ve) = (self.lo[ua], self.hi[ua], self.lo[va], self.hi[va]);
        let (nu, nv) = (ue - ub + 1, ve - vb + 1);
        let x0 = x.wrapping_add_signed(-dir);
        // cells between the planes, and beyond plane x
        let near = x.min(x0);
        let far = near.checked_add_signed(dir).filter(|&c| c < self.n[s] - 1);
        let st = self.stride;
        let mut f = std::mem::take(&mut self.face);
        f.resize(nu, nv);
        for (iu, u) in (ub..=ue).enumerate() {
            let b0 = x0 * st[s] + u * st[ua] + vb * st[va];
            let b1 = x * st[s] + u * st[ua] + vb * st[va];
            let row = iu * nv;
            for iv in 0..nv {
                f.past[row + iv] = f64::from(self.t[b0 + iv * st[va]]);
                f.cur[row + iv] = f64::from(self.t[b1 + iv * st[va]]);
            }
        }
        // cells (ub - 1 ..= ue) x (vb - 1 ..= ve); outside the model: slow
        let cs = nv + 1;
        for (plane, slot) in [(Some(near), 0), (far, 1)] {
            let buf = if slot == 0 { &mut f.near } else { &mut f.far };
            let Some(xc) = plane else {
                buf.fill(f64::INFINITY);
                continue;
            };
            for cu in 0..=nu {
                let gu = (ub + cu).wrapping_sub(1);
                let row = &mut buf[cu * cs..(cu + 1) * cs];
                if gu >= self.n[ua] - 1 {
                    row.fill(f64::INFINITY);
                    continue;
                }
                let base = xc * st[s] + gu * st[ua];
                for (cv, c) in row.iter_mut().enumerate() {
                    let gv = (vb + cv).wrapping_sub(1);
                    *c = if gv < self.n[va] - 1 {
                        self.hs[base + gv * st[va]]
                    } else {
                        f64::INFINITY
                    };
                }
            }
        }
        let (mut changed, long) = face::sweep(&mut f);
        if changed {
            // only a stored decrease beyond rounding counts as a change
            // (which continues the reverse passes): a lowered time can
            // round back to the stored float32 (the passes would repeat the
            // same update forever), and a last-bit decrease, which depends
            // on the rounding, must not decide where they stop
            changed = false;
            for (iu, u) in (ub..=ue).enumerate() {
                let b1 = x * st[s] + u * st[ua] + vb * st[va];
                for iv in 0..nv {
                    let new = f.cur[iu * nv + iv];
                    let slot = &mut self.t[b1 + iv * st[va]];
                    let old = f64::from(*slot);
                    if (new as f32) < *slot {
                        *slot = new as f32;
                        changed |= new < old * (1.0 - CHANGE);
                    }
                }
            }
        }
        self.face = f;
        (changed, changed && long)
    }
}

#[cfg(test)]
mod tests;
