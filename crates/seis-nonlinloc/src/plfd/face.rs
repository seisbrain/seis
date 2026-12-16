//! One side of the growing box: the times of a plane of nodes from the
//! times of the parallel plane behind it (Podvin & Lecomte, 1991), on
//! contiguous double-precision copies of the two node planes and of the two
//! cell planes around the new one.
//!
//! In-plane coordinates are `(u, v)`; the new plane is called "current",
//! the plane behind it (towards the source) "past". The cells between the
//! past and the current plane are `near`, the cells beyond the current
//! plane `far`.

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

const SQRT3: f64 = 1.732_050_807_568_877_2;
const FRAC_1_SQRT3: f64 = 0.577_350_269_189_625_8;
const INF: f64 = f64::INFINITY;

/// Scan directions `(du, dv)`, in the order they are examined.
const DIRS: [(isize, isize); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

/// Index in [`DIRS`] of direction `(du, dv)`.
#[inline(always)]
const fn dir(du: isize, dv: isize) -> usize {
    match (du > 0, dv > 0) {
        (true, true) => 0,
        (true, false) => 1,
        (false, false) => 2,
        (false, true) => 3,
    }
}

/// Working planes of one side: `nu * nv` nodes (index `u * nv + v`) and
/// `(nu + 1) * (nv + 1)` cells (index `cu * (nv + 1) + cv`, where the cell
/// on the low side of node `(u, v)` along both axes is `(u, v)`; cells
/// outside the model are infinitely slow).
#[derive(Default)]
pub(super) struct Face {
    pub nu: usize,
    pub nv: usize,
    /// Times of the past plane.
    pub past: Vec<f64>,
    /// Times of the current plane (updated).
    pub cur: Vec<f64>,
    /// Slowness of the cells between the two planes.
    pub near: Vec<f64>,
    /// Slowness of the cells beyond the current plane.
    pub far: Vec<f64>,
    /// Nodes of the current plane last timed by a wave along the plane (a
    /// head wave that can send a conical wave back into the timed box).
    long: Vec<bool>,
}

impl Face {
    /// Size the buffers for `nu * nv` nodes (contents unspecified).
    pub fn resize(&mut self, nu: usize, nv: usize) {
        self.nu = nu;
        self.nv = nv;
        let nodes = nu * nv;
        let cells = (nu + 1) * (nv + 1);
        for b in [&mut self.past, &mut self.cur] {
            b.resize(nodes, INF);
        }
        for b in [&mut self.near, &mut self.far] {
            b.resize(cells, INF);
        }
        self.long.clear();
        self.long.resize(nodes, false);
    }

    /// Bytes of the buffers for a face of `nu * nv` nodes.
    pub fn bytes(nu: usize, nv: usize) -> usize {
        nu * nv * (2 * 8 + 1) + (nu + 1) * (nv + 1) * 2 * 8
    }
}

/// Relative rounding within which two times or differences of times are
/// taken as equal where a stencil's validity depends on their order: the
/// order of equal times in exact arithmetic (common where times are sums
/// of equal steps) must not depend on rounding (8 float32 roundings, the
/// precision of the stored times).
const TIE: f64 = 8.0 * f32::EPSILON as f64;

/// Lower `best` to `estimate`; true if it was lower.
#[inline(always)]
fn lower(best: &mut f64, estimate: f64) -> bool {
    if estimate < *best {
        *best = estimate;
        true
    } else {
        false
    }
}

/// 2D transmission through the face of slowness `h` from the edge
/// `t0 -> t1` (`t1` the first neighbour of the node).
#[inline(always)]
fn trans_2d(best: &mut f64, t0: f64, t1: f64, h: f64) -> bool {
    let dt = t1 - t0;
    let room = *best - t1;
    if dt < -TIE * t1 || room < 0.0 {
        return false;
    }
    let u2 = h * h - dt * dt;
    dt <= h * FRAC_1_SQRT_2 && u2 <= room * room && lower(best, t1 + u2.sqrt())
}

/// 3D edge diffraction: from the edge `t0 -> t1` not coplanar with the
/// node, through the cell of slowness `h`.
#[inline(always)]
fn edge_diff(best: &mut f64, t0: f64, t1: f64, h: f64) -> bool {
    let dt = t1 - t0;
    let room = *best - t1;
    if dt < -TIE * t1 || room < 0.0 {
        return false;
    }
    let u2 = h * h - dt * dt;
    dt <= h * FRAC_1_SQRT3 && 2.0 * u2 <= room * room && lower(best, t1 + SQRT_2 * u2.sqrt())
}

/// 3D transmission from the face `t0, tl, tr` of the cell `h`, where the
/// node is the first neighbour of `t0` (the partial stencil of the
/// explicit step).
#[inline(always)]
fn trans_3d_near(best: &mut f64, t0: f64, tl: f64, tr: f64, h: f64) -> bool {
    let dtl = t0 - tl;
    let dtr = t0 - tr;
    let room = *best - t0;
    let e = -TIE * t0;
    if room < 0.0 || dtl < e || dtr < e {
        return false;
    }
    let h2 = h * h;
    let s2 = dtl * dtl + dtr * dtr;
    if s2 + dtl * dtr > 0.5 * h2 {
        return false;
    }
    let u2 = h2 - s2;
    u2 < room * room && lower(best, t0 + u2.sqrt())
}

/// 3D transmission through the cell `h` from the face `t0, tl, tr, td`
/// opposite the node, which is diagonal to `t0` and a first neighbour of
/// `td` (`tl`, `tr` its second neighbours). With `skip_td_face`, the
/// stencil through `tl, tr, td` is left out (computed by
/// [`trans_3d_near`] already).
#[inline(always)]
fn trans_3d(
    best: &mut f64,
    t0: f64,
    tl: f64,
    tr: f64,
    td: f64,
    h: f64,
    skip_td_face: bool,
) -> bool {
    let h2 = h * h;
    let mut any = false;
    let dl = tl - t0;
    let dr = tr - t0;
    let (dl2, dr2) = (dl * dl, dr * dr);
    // differences of times compared within rounding (`TIE`; times are
    // non-negative, infinite ones fail the conditions on `h2`)
    let e = TIE * if tl < tr { tr } else { tl };
    if dl >= -e
        && dr >= -e
        && dl2 + dr2 + dl * dr >= 0.5 * h2
        && 2.0 * dl2 + dr2 <= h2
        && 2.0 * dr2 + dl2 <= h2
    {
        // through the face t0, tl, tr (the wave reaches td after the node)
        let room = *best - tr - tl + t0;
        if room >= 0.0 {
            let r2 = h2 - dl2 - dr2;
            if r2 < room * room {
                any |= lower(best, tr + tl - t0 + r2.sqrt());
            }
        }
    }
    let room = *best - td;
    // NaN when both are infinite
    if room.is_nan() || room < 0.0 {
        return any;
    }
    // `td` is finite here
    let e = TIE * td;
    let mut u2 = INF;
    let dld = td - tl;
    let dld2 = dld * dld;
    if dl >= -e && dld >= dl - e && 2.0 * dld2 + dl2 <= h2 {
        u2 = h2 - dl2 - dld2;
    }
    let drd = td - tr;
    let drd2 = drd * drd;
    if !skip_td_face && drd >= -e && dld >= -e && drd2 + dld2 + drd * dld <= 0.5 * h2 {
        u2 = min(u2, h2 - drd2 - dld2);
    }
    if dr >= -e && drd >= dr - e && 2.0 * drd2 + dr2 <= h2 {
        u2 = min(u2, h2 - drd2 - dr2);
    }
    u2 < room * room && lower(best, td + u2.sqrt())
}

/// The smaller of two values that are not NaN (slowness, times and the
/// stencils' squared lengths): one comparison, unlike `f64::min`.
#[inline(always)]
fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline(always)]
fn min4(a: f64, b: f64, c: f64, d: f64) -> f64 {
    min(min(a, b), min(c, d))
}

/// Value at `i` of a working buffer. The callers' loop bounds keep every
/// index inside the face (checked once per side by [`sweep`]'s asserts).
#[inline(always)]
fn at(b: &[f64], i: usize) -> f64 {
    debug_assert!(i < b.len());
    // SAFETY: `i < b.len()` (see above).
    unsafe { *b.get_unchecked(i) }
}

/// Pending scans of the implicit step: per direction, whether it must be
/// (re)examined and where it starts.
struct Scans {
    flag: [bool; 4],
    u0: [usize; 4],
    v0: [usize; 4],
    nu: usize,
    nv: usize,
}

impl Scans {
    fn new(nu: usize, nv: usize) -> Self {
        let mut s = Self {
            flag: [false; 4],
            u0: [0; 4],
            v0: [0; 4],
            nu,
            nv,
        };
        for d in 0..4 {
            s.reset(d);
        }
        s
    }

    /// No pending work in direction `d`: its start at the far end.
    fn reset(&mut self, d: usize) {
        let (du, dv) = DIRS[d];
        self.flag[d] = false;
        self.u0[d] = if du > 0 { self.nu - 1 } else { 0 };
        self.v0[d] = if dv > 0 { self.nv - 1 } else { 0 };
    }

    /// Move the start of direction `d` back (against `(du, dv)`) to
    /// include `u` (if `Some`) and `v`.
    #[inline(always)]
    fn widen_u(&mut self, d: usize, u: usize) {
        self.u0[d] = if DIRS[d].0 > 0 {
            self.u0[d].min(u)
        } else {
            self.u0[d].max(u)
        };
    }

    #[inline(always)]
    fn widen_v(&mut self, d: usize, v: usize) {
        self.v0[d] = if DIRS[d].1 > 0 {
            self.v0[d].min(v)
        } else {
            self.v0[d].max(v)
        };
    }
}

/// Time the current plane from the past one. Returns whether any time was
/// lowered, and whether a wave along the plane timed some node last (then
/// the planes behind must be revisited).
pub(super) fn sweep(f: &mut Face) -> (bool, bool) {
    let (nu, nv) = (f.nu, f.nv);
    assert!(nu >= 1 && nv >= 1);
    assert!(f.past.len() == nu * nv && f.cur.len() == nu * nv && f.long.len() == nu * nv);
    assert!(f.near.len() == (nu + 1) * (nv + 1) && f.far.len() == (nu + 1) * (nv + 1));
    let mut scans = Scans::new(nu, nv);
    let mut changed = explicit(f, &mut scans);
    if nu == 1 || nv == 1 {
        // a plane without area (near the source): every direction
        for d in 0..4 {
            let (du, dv) = DIRS[d];
            scans.flag[d] = true;
            scans.u0[d] = if du > 0 { 0 } else { nu - 1 };
            scans.v0[d] = if dv > 0 { 0 } else { nv - 1 };
        }
    }
    loop {
        let mut any = false;
        for d in 0..4 {
            if scans.flag[d] {
                any = true;
                changed |= match d {
                    0 => scan::<true, true>(f, &mut scans),
                    1 => scan::<true, false>(f, &mut scans),
                    2 => scan::<false, false>(f, &mut scans),
                    _ => scan::<false, true>(f, &mut scans),
                };
            }
        }
        if !any {
            break;
        }
    }
    (changed, f.long.iter().any(|&l| l))
}

/// The explicit step: every stencil that uses only the past plane, for
/// each node of the current plane (the order does not matter), and the
/// directions in which the past plane's times increase, which select the
/// scans of the implicit step.
fn explicit(f: &mut Face, scans: &mut Scans) -> bool {
    let (nu, nv) = (f.nu, f.nv);
    let (past, near) = (&f.past[..], &f.near[..]);
    let cur = &mut f.cur[..];
    let cs = nv + 1;
    let mut changed = false;
    for u in 0..nu {
        let (um, up) = (u > 0, u + 1 < nu);
        for v in 0..nv {
            let (vm, vp) = (v > 0, v + 1 < nv);
            let i = u * nv + v;
            let ci = u * cs + v;
            // cells around the node: m/p = low/high side along u, then v
            let (cmm, cmp, cpm, cpp) = (
                at(near, ci),
                at(near, ci + 1),
                at(near, ci + cs),
                at(near, ci + cs + 1),
            );
            let t = at(past, i);
            let tum = if um { at(past, i - nv) } else { INF };
            let tup = if up { at(past, i + nv) } else { INF };
            let tvm = if vm { at(past, i - 1) } else { INF };
            let tvp = if vp { at(past, i + 1) } else { INF };
            let old = cur[i];
            let mut best = old;
            // first neighbour: 1D transmission and 3D transmission from
            // the faces around it
            lower(&mut best, t + min4(cmm, cmp, cpm, cpp));
            if up && vp {
                trans_3d_near(&mut best, t, tup, tvp, cpp);
            }
            if um && vp {
                trans_3d_near(&mut best, t, tum, tvp, cmp);
            }
            if um && vm {
                trans_3d_near(&mut best, t, tum, tvm, cmm);
            }
            if up && vm {
                trans_3d_near(&mut best, t, tup, tvm, cpm);
            }
            // second neighbours along u and v (when the past plane's time
            // increases towards this node): 2D diffraction and transmission
            if um && tum <= t {
                let h = min(cmm, cmp);
                lower(&mut best, tum + SQRT_2 * h);
                trans_2d(&mut best, tum, t, h);
            }
            if up && tup <= t {
                let h = min(cpm, cpp);
                lower(&mut best, tup + SQRT_2 * h);
                trans_2d(&mut best, tup, t, h);
            }
            if vm && tvm <= t {
                let h = min(cmm, cpm);
                lower(&mut best, tvm + SQRT_2 * h);
                trans_2d(&mut best, tvm, t, h);
            }
            if vp && tvp <= t {
                let h = min(cmp, cpp);
                lower(&mut best, tvp + SQRT_2 * h);
                trans_2d(&mut best, tvp, t, h);
            }
            // third neighbours (diagonal in the past plane, whose time
            // increases along both axes towards this node): point and edge
            // diffraction and 3D transmission
            let mut diagonal = |s: f64, tl: f64, tr: f64, h: f64| {
                if s <= tl && s <= tr {
                    lower(&mut best, s + SQRT3 * h);
                    edge_diff(&mut best, s, tl, h);
                    edge_diff(&mut best, s, tr, h);
                    trans_3d(&mut best, s, tl, tr, t, h, true);
                }
            };
            if um && vm {
                diagonal(at(past, i - nv - 1), tvm, tum, cmm);
            }
            if up && vm {
                diagonal(at(past, i + nv - 1), tvm, tup, cpm);
            }
            if up && vp {
                diagonal(at(past, i + nv + 1), tvp, tup, cpp);
            }
            if um && vp {
                diagonal(at(past, i - nv + 1), tvp, tum, cmp);
            }
            if best < old {
                cur[i] = best;
                changed = true;
            }
            // directions of increasing time from this node
            let (iup, ium) = (up && t <= tup, um && t <= tum);
            let (ivp, ivm) = (vp && t <= tvp, vm && t <= tvm);
            if iup {
                scans.widen_u(dir(1, 1), u);
                scans.widen_u(dir(1, -1), u);
            }
            if ium {
                scans.widen_u(dir(-1, -1), u);
                scans.widen_u(dir(-1, 1), u);
            }
            if ivp {
                scans.widen_v(dir(1, 1), v);
                scans.widen_v(dir(-1, 1), v);
            }
            if ivm {
                scans.widen_v(dir(1, -1), v);
                scans.widen_v(dir(-1, -1), v);
            }
            scans.flag[dir(1, 1)] |= iup && ivp;
            scans.flag[dir(1, -1)] |= iup && ivm;
            scans.flag[dir(-1, -1)] |= ium && ivm;
            scans.flag[dir(-1, 1)] |= ium && ivp;
        }
    }
    changed
}

/// One scan of the implicit step in direction `(du, dv)` (`UP`: `du = 1`,
/// `VP`: `dv = 1`): stencils that use nodes of the current plane, in causal
/// order. Waves along the plane's lines (head waves on an interface) flag
/// the scans that must follow them sideways.
fn scan<const UP: bool, const VP: bool>(f: &mut Face, scans: &mut Scans) -> bool {
    let du: isize = if UP { 1 } else { -1 };
    let dv: isize = if VP { 1 } else { -1 };
    let d = dir(du, dv);
    let (nu, nv) = (f.nu, f.nv);
    let (u0, v0) = (scans.u0[d], scans.v0[d]);
    // u, v run from the start to one node before the end (the target is
    // the next node)
    let nsu = if UP { nu - 1 - u0 } else { u0 };
    let nsv = if VP { nv - 1 - v0 } else { v0 };
    let (past, near, far) = (&f.past[..], &f.near[..], &f.far[..]);
    let cur = &mut f.cur[..];
    let long = &mut f.long[..];
    let cs = nv + 1;
    let su = du * nv as isize;
    let csu = du * cs as isize;
    // cell between node u and u + du (cell coordinates)
    let cell_u = |u: usize| if UP { u + 1 } else { u };
    let cell_v = |v: usize| if VP { v + 1 } else { v };
    let step = |x: usize, dx: isize| x.wrapping_add_signed(dx);
    let mut changed = false;
    // waves along the first line (v = v0) and the first column (u = u0)
    for k in 0..nsu {
        let u = step(u0, du * k as isize);
        let i = u * nv + v0;
        let target = step(i, su);
        let cu = cell_u(u) * cs;
        let (lo, hi) = (cu + v0, cu + v0 + 1);
        let tc = at(cur, i);
        let old = cur[target];
        let mut best = old;
        let a1 = lower(
            &mut best,
            tc + min4(at(near, lo), at(near, hi), at(far, lo), at(far, hi)),
        );
        let a0 = trans_2d(&mut best, at(past, i), tc, min(at(near, lo), at(near, hi)));
        if a1 || a0 {
            long[target] = !a0;
            cur[target] = best;
            changed = true;
        }
    }
    for k in 0..nsv {
        let v = step(v0, dv * k as isize);
        let i = u0 * nv + v;
        let target = step(i, dv);
        let cv = cell_v(v);
        let (lo, hi) = (u0 * cs + cv, (u0 + 1) * cs + cv);
        let tc = at(cur, i);
        let old = cur[target];
        let mut best = old;
        let a1 = lower(
            &mut best,
            tc + min4(at(near, lo), at(near, hi), at(far, lo), at(far, hi)),
        );
        let a0 = trans_2d(&mut best, at(past, i), tc, min(at(near, lo), at(near, hi)));
        if a1 || a0 {
            long[target] = !a0;
            cur[target] = best;
            changed = true;
        }
    }
    // the bulk
    for ku in 0..nsu {
        let u = step(u0, du * ku as isize);
        let cu = cell_u(u);
        for kv in 0..nsv {
            let v = step(v0, dv * kv as isize);
            let i = u * nv + v;
            let iu = step(i, su);
            let iv = step(i, dv);
            let target = step(iu, dv);
            let c = cu * cs + cell_v(v);
            let (cv, cu_) = (step(c, dv), step(c, csu));
            let (h0, hv, hu) = (at(near, c), at(near, cv), at(near, cu_));
            let (g0, gv, gu) = (at(far, c), at(far, cv), at(far, cu_));
            let (t, tu, tv) = (at(cur, i), at(cur, iu), at(cur, iv));
            let (p, pu, pv) = (at(past, i), at(past, iu), at(past, iv));
            let old = at(cur, target);
            let mut best = old;
            // bulk waves: edge diffraction and 3D transmission
            let bulk = edge_diff(&mut best, p, t, h0)
                | trans_3d(&mut best, p, pu, t, tu, h0, false)
                | trans_3d(&mut best, p, pv, t, tv, h0, false);
            let mut flag = bulk.then_some(false);
            // waves along u (from the node before the target along u)
            let a1 = lower(&mut best, tv + min4(h0, hv, g0, gv));
            let a0 = trans_2d(&mut best, pv, tv, min(h0, hv));
            if a1 || a0 {
                let e = dir(du, -dv);
                scans.flag[e] = true;
                scans.widen_u(e, u);
                scans.widen_v(e, step(v, dv));
                flag = Some(a1);
            }
            // waves along v
            let a1 = lower(&mut best, tu + min4(h0, hu, g0, gu));
            let a0 = trans_2d(&mut best, pu, tu, min(h0, hu));
            if a1 || a0 {
                let e = dir(-du, dv);
                scans.flag[e] = true;
                scans.widen_u(e, step(u, du));
                scans.widen_v(e, v);
                flag = Some(a1);
            }
            // waves in the current plane: 2D diffraction and transmission
            let h = min(h0, g0);
            if lower(&mut best, t + SQRT_2 * h)
                | trans_2d(&mut best, t, tu, h)
                | trans_2d(&mut best, t, tv, h)
            {
                flag = Some(true);
            }
            if let Some(l) = flag {
                long[target] = l;
            }
            if best < old {
                cur[target] = best;
                changed = true;
            }
        }
    }
    scans.reset(d);
    changed
}
