//! Fast marching on a 2D sheet (`GRID2D`): the station's vertical plane.
//!
//! The 3D scheme on a plane containing the source: the slope across the
//! plane is zero at every node, so each update is the 3D update with a
//! zero term across the plane, through the two cells of the plane that
//! share the edge (each solved, as the 3D update does where the cells
//! around an edge differ), and along the edge.

use ndarray::{Array2, ArrayView2};

use crate::eikonal::source_cells;

use super::{
    Heap, REFINE, REFINE_HALO, REFINE_RADIUS, Taus, Term, done_term, interface, key, through,
    tie_or_none, time_of,
};

/// The across-plane term: the source lies in the plane (zero slope).
const ACROSS: Term = Term::Tie { alpha: 0.0 };

struct Plane<'a> {
    /// Cell slowness, `(ny, nz)` standard layout (indexed like the nodes;
    /// the last row and column are not used).
    hs: &'a [f64],
    n: [i64; 2],
    src: [f64; 2],
    tt: Taus,
    heap: Heap,
    frozen: Option<([i64; 2], [i64; 2])>,
    second_order: bool,
}

/// Factors `tau` on a validated sheet of cell slowness `hs` (`(ny, nz)`) from a
/// source at grid coordinates `source` (y, z).
pub(super) fn solve(
    hs: ArrayView2<f64>,
    source: [f64; 2],
    second_order: bool,
    levels: u32,
) -> Vec<f32> {
    let (ny, nz) = hs.dim();
    let hs = hs.as_standard_layout();
    let mut m = Plane {
        hs: hs.as_slice().expect("standard layout"),
        n: [ny as i64, nz as i64],
        src: source,
        tt: Taus::new(ny * nz),
        heap: Heap::new(ny * nz),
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

#[inline(always)]
fn norm2(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

impl Plane<'_> {
    #[inline(always)]
    fn idx(&self, p: [i64; 2]) -> usize {
        (p[0] * self.n[1] + p[1]) as usize
    }

    #[inline(always)]
    fn stride(&self, a: usize) -> i64 {
        if a == 0 { self.n[1] } else { 1 }
    }

    #[inline(always)]
    fn inside(&self, p: [i64; 2]) -> bool {
        p[0] >= 0 && p[0] < self.n[0] && p[1] >= 0 && p[1] < self.n[1]
    }

    #[inline(always)]
    fn cell(&self, c: [i64; 2]) -> Option<f64> {
        (c[0] >= 0 && c[0] < self.n[0] - 1 && c[1] >= 0 && c[1] < self.n[1] - 1)
            .then(|| self.slow(self.idx(c)))
    }

    #[inline(always)]
    fn slow(&self, i: usize) -> f64 {
        debug_assert!(i < self.hs.len());
        // SAFETY: callers pass indices of cells inside the sheet.
        unsafe { *self.hs.get_unchecked(i) }
    }

    #[inline(always)]
    fn offset(&self, p: [i64; 2]) -> [f64; 2] {
        [p[0] as f64 - self.src[0], p[1] as f64 - self.src[1]]
    }

    /// Distance to the source and its unit gradient (in-plane components).
    #[inline(always)]
    fn geometry(&self, p: [i64; 2]) -> (f64, [f64; 2]) {
        let v = self.offset(p);
        let d = norm2(v);
        if d > 0.0 {
            (d, v.map(|x| x / d))
        } else {
            (0.0, [0.0; 2])
        }
    }

    #[inline(always)]
    fn time(&self, q: [i64; 2], tau: f32) -> f64 {
        time_of(tau, norm2(self.offset(q)))
    }

    #[inline(always)]
    fn is_frozen(&self, p: [i64; 2]) -> bool {
        self.frozen
            .is_some_and(|(lo, hi)| (0..2).all(|a| p[a] >= lo[a] && p[a] <= hi[a]))
    }

    #[inline(always)]
    fn set(&mut self, i: usize, t: f64, d: f64) {
        if d > 0.0 {
            self.put(i, (t / d) as f32, t as f32);
        }
    }

    #[inline(always)]
    fn put(&mut self, i: usize, tau: f32, t: f32) {
        let (tau, t) = (tau + 0.0, t + 0.0);
        if self.tt.lower(i, tau) {
            self.heap.push(key(t, i));
        }
    }

    /// Local refinement around the source, as in 3D.
    fn refine(&mut self, levels: u32) {
        let (mut lo, mut hi, mut glo, mut ghi) = ([0i64; 2], [0i64; 2], [0i64; 2], [0i64; 2]);
        for a in 0..2 {
            let c = (self.src[a].floor() as i64).min(self.n[a] - 2);
            lo[a] = (c - REFINE_RADIUS).max(0);
            hi[a] = (c + 1 + REFINE_RADIUS).min(self.n[a] - 1);
            glo[a] = (lo[a] - REFINE_HALO).max(0);
            ghi[a] = (hi[a] + REFINE_HALO).min(self.n[a] - 1);
        }
        let shape: [usize; 2] = std::array::from_fn(|a| ((ghi[a] - glo[a]) * REFINE + 1) as usize);
        let fine = Array2::from_shape_fn((shape[0], shape[1]), |(i, j)| {
            let f = [i as i64, j as i64];
            let c: [i64; 2] =
                std::array::from_fn(|a| glo[a] + (f[a] / REFINE).min(ghi[a] - glo[a] - 1));
            self.hs[self.idx(c)] / REFINE as f64
        });
        let src = std::array::from_fn(|a| (self.src[a] - glo[a] as f64) * REFINE as f64);
        let tau = solve(fine.view(), src, self.second_order, levels - 1);
        for y in lo[0]..=hi[0] {
            for z in lo[1]..=hi[1] {
                let p = [y, z];
                let fi =
                    ((y - glo[0]) * REFINE) as usize * shape[1] + ((z - glo[1]) * REFINE) as usize;
                let i = self.idx(p);
                let tau = tau[fi] * REFINE as f32;
                let t = self.time(p, tau);
                self.put(i, tau, t as f32);
            }
        }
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

    /// Exact times at the corners of the cells containing the source.
    fn initialize(&mut self) {
        let ranges: [[i64; 2]; 2] = std::array::from_fn(|a| {
            source_cells(self.src[a], self.n[a] as usize).map(|c| c as i64)
        });
        for cy in ranges[0][0]..=ranges[0][1] {
            for cz in ranges[1][0]..=ranges[1][1] {
                let Some(s) = self.cell([cy, cz]) else {
                    continue;
                };
                for corner in 0..4 {
                    let p = [cy + (corner >> 1 & 1), cz + (corner & 1)];
                    let d = norm2(self.offset(p));
                    self.put(self.idx(p), s as f32, (s * d) as f32);
                }
            }
        }
        debug_assert!(!self.heap.keys.is_empty(), "a valid source lies in a cell");
    }

    fn march(&mut self) {
        let nz = self.n[1];
        while let Some(k) = self.heap.pop() {
            let i = k as u32 as usize;
            if self.tt.is_done(i) {
                continue;
            }
            self.tt.accept(i);
            let q = [i as i64 / nz, i as i64 % nz];
            let open = (0..2).all(|a| q[a] >= 1 && q[a] <= self.n[a] - 2)
                && !self
                    .frozen
                    .is_some_and(|(lo, hi)| (0..2).all(|a| q[a] >= lo[a] - 1 && q[a] <= hi[a] + 1));
            for a in 0..2 {
                for s in [-1i64, 1] {
                    let mut p = q;
                    p[a] -= s;
                    if !open && !self.inside(p) {
                        continue;
                    }
                    let ip = (i as i64 - s * self.stride(a)) as usize;
                    if self.tt.is_done(ip) {
                        continue;
                    }
                    if !open && self.is_frozen(p) {
                        // only edge paths correct a refined node (as in 3D)
                        let v = self.edge_slowness(p, a, s);
                        if !v.is_nan() {
                            let t = self.time(q, -self.tt.raw(i)) + v;
                            self.set(ip, t, norm2(self.offset(p)));
                        }
                    } else {
                        self.update(p, ip, a, s);
                    }
                }
            }
        }
    }

    /// Slowness of the two cells sharing the edge `p -> p + s e_a` (NaN
    /// outside the sheet), on the low and high side of the other axis.
    #[inline(always)]
    fn edge_cells(&self, p: [i64; 2], ip: usize, a: usize, s: i64) -> [f64; 2] {
        let c = 1 - a;
        if p[c] >= 1 && p[c] <= self.n[c] - 2 {
            let cell = ip as i64 + s.min(0) * self.stride(a);
            return [
                self.slow((cell - self.stride(c)) as usize),
                self.slow(cell as usize),
            ];
        }
        let mut lo = p;
        lo[a] += s.min(0);
        let mut below = lo;
        below[c] -= 1;
        [
            self.cell(below).unwrap_or(f64::NAN),
            self.cell(lo).unwrap_or(f64::NAN),
        ]
    }

    fn edge_slowness(&self, p: [i64; 2], a: usize, s: i64) -> f64 {
        self.edge_cells(p, self.idx(p), a, s)
            .into_iter()
            .filter(|v| !v.is_nan())
            .fold(f64::NAN, f64::min)
    }

    /// Update of `p` (index `ip`) from its accepted neighbour at
    /// `p + s e_a`: through each cell sharing the edge, and along the edge.
    #[inline(always)]
    fn update(&mut self, p: [i64; 2], ip: usize, a: usize, s: i64) {
        let c = 1 - a;
        let (d, g) = self.geometry(p);
        if d == 0.0 {
            return;
        }
        let ta = self.term(p, ip, d, g, a, s);
        let Term::Done { t1: t_a, .. } = ta else {
            return;
        };
        let slow = self.edge_cells(p, ip, a, s);
        let tc = [self.term(p, ip, d, g, c, -1), self.term(p, ip, d, g, c, 1)];
        let base = ip as i64 + s.min(0) * self.stride(a);
        // first order where a second-order stencil leaves for a cell of
        // another slowness (as in 3D)
        let smooth = |t: Term, v: f64, beyond: i64| match t {
            Term::Done { w, .. } if w > 1.0 && interface(v, self.slow(beyond as usize)) => {
                t.first_order()
            }
            _ => t,
        };
        let mut best = f64::INFINITY;
        let mut fastest = f64::NAN;
        for (ic, sc) in [-1i64, 1].into_iter().enumerate() {
            let v = slow[ic];
            if v.is_nan() {
                continue;
            }
            fastest = if fastest.is_nan() { v } else { fastest.min(v) };
            let ci = base + sc.min(0) * self.stride(c);
            let terms = [
                smooth(ta, v, ci + s * self.stride(a)),
                ACROSS,
                smooth(tc[ic], v, ci + sc * self.stride(c)),
            ];
            best = best.min(through(d, v, terms));
        }
        if !fastest.is_nan() {
            best = best.min(t_a + fastest);
        }
        if best.is_finite() {
            self.set(ip, best, d);
        }
    }

    /// Upwind term of `p` (index `ip`) along axis `i` towards side `si`.
    #[inline(always)]
    fn term(&self, p: [i64; 2], ip: usize, d: f64, g: [f64; 2], i: usize, si: i64) -> Term {
        let off = si * self.stride(i);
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
