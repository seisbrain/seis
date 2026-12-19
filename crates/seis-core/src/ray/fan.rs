//! First arrivals from a fan of rays through a 1D model, as HASH
//! (`MK_TABLE`, `GET_TTS`; `vel_subs.f`) and GrowClust (`DEPTABLE`,
//! `GET_TT_FAST`; `vel_subs.f90`, `growclust.f90`) build and read their
//! tables: each ray is shot from the surface down, the points where it
//! crosses a source depth give that depth's travel-time branch, and the
//! branch is interpolated at the distances of the table.
//!
//! Which model nodes sample which table depth, the rays cut, the latest
//! arrival kept and what a table holds stay with each program. The
//! expressions and their evaluation order are those of the originals; the
//! golden digests of both programs pin them.

use super::{RayExit, layer_trace};

/// Shoots a ray of horizontal slowness `p` down from the first node of the
/// model with node depths `z` and slownesses `slow` (equal depths are an
/// interface). `cross(i, x, t)` gets the range and time at each node `i`
/// that the ray reaches from above. Returns the range and time of its last
/// point, and whether it turned (a ray that did not left the model).
pub fn shoot(
    p: f64,
    z: &[f64],
    slow: &[f64],
    mut cross: impl FnMut(usize, f64, f64),
) -> (f64, f64, bool) {
    let (mut x, mut t) = (0.0, 0.0);
    for i in 1..z.len() {
        let h = z[i] - z[i - 1];
        if h == 0.0 {
            continue;
        }
        let (dx, dt, exit) = layer_trace(p, h, slow[i - 1], slow[i]);
        x += dx;
        t += dt;
        if exit != RayExit::Through {
            return (x, t, true);
        }
        cross(i, x, t);
    }
    (x, t, false)
}

/// One point of a travel-time branch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchPoint {
    /// Range from the source.
    pub x: f64,
    /// Travel time.
    pub t: f64,
    /// Index of the ray in the fan.
    pub ray: usize,
    /// Whether the ray leaves the source upward.
    pub up: bool,
}

/// The travel-time branch of a source depth, for a fan of `n` rays in
/// order of increasing slowness: the upgoing rays while their range
/// increases, then the same rays downgoing, in reverse. A source at the
/// `surface` has the downgoing rays only.
///
/// `at(i)` is the range and time from the surface to the source depth of
/// ray `i`, `total(i)` those from surface to surface; a NaN range is a ray
/// that does not get there.
pub fn branch(
    n: usize,
    surface: bool,
    at: impl Fn(usize) -> (f64, f64),
    total: impl Fn(usize) -> (f64, f64),
) -> Vec<BranchPoint> {
    let mut out = Vec::new();
    let mut end = n;
    if !surface {
        let mut last = f64::NEG_INFINITY;
        end = 0;
        while end < n {
            let (x, t) = at(end);
            if x.is_nan() || x <= last {
                break;
            }
            out.push(BranchPoint {
                x,
                t,
                ray: end,
                up: true,
            });
            last = x;
            end += 1;
        }
    }
    for ray in (0..end).rev() {
        let ((x, t), (total_x, total_t)) = (at(ray), total(ray));
        if x.is_nan() || total_x.is_nan() {
            continue;
        }
        out.push(BranchPoint {
            x: total_x - x,
            t: total_t - t,
            ray,
            up: false,
        });
    }
    out
}

/// The arrivals of a branch at the `distances` (increasing): `arrival(k, t,
/// b)` gets the time `t` at distance `k`, interpolated linearly over each
/// segment of the branch that spans it, and the segment's second point
/// `b`, in segment order. Segments whose second point is `cut`, and those
/// whose range decreases, are skipped. (A segment of no extent gives NaN
/// times.)
pub fn crossings(
    branch: &[BranchPoint],
    distances: &[f64],
    cut: impl Fn(&BranchPoint) -> bool,
    mut arrival: impl FnMut(usize, f64, &BranchPoint),
) {
    for w in branch.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if cut(b) {
            continue;
        }
        let first = distances.partition_point(|&d| d < a.x);
        // (`take_while` gives none where the range decreases.)
        let spanned = distances[first..].iter().take_while(|&&d| d <= b.x);
        for (k, d) in (first..).zip(spanned) {
            let frac = (d - a.x) / (b.x - a.x);
            arrival(k, a.t + frac * (b.t - a.t), b);
        }
    }
}

/// The node `i` whose pair `(i - 1, i)` of `usable` nodes has its midpoint
/// nearest to `at` and within `limit` of it: the pair a lookup
/// extrapolates from.
pub fn nearest_pair(
    nodes: &[f64],
    at: f64,
    limit: f64,
    usable: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut best = None;
    let mut nearest = limit;
    for i in 1..nodes.len() {
        if usable(i - 1) && usable(i) {
            let off = ((nodes[i - 1] + nodes[i]) / 2.0 - at).abs();
            if off < nearest {
                nearest = off;
                best = Some(i);
            }
        }
    }
    best
}

/// `a` to `b` at the fraction `f`.
#[inline(always)]
pub fn lerp(a: f64, b: f64, f: f64) -> f64 {
    a + f * (b - a)
}

/// Bilinear interpolation in a table cell: `t[ix][id]` at its corners, at
/// the fractions `fx` in distance, taken first, and `fd` in depth.
#[inline(always)]
pub fn lerp2(t: [[f64; 2]; 2], fx: f64, fd: f64) -> f64 {
    lerp(lerp(t[0][0], t[1][0], fx), lerp(t[0][1], t[1][1], fx), fd)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fan through a half-space of velocity 5 under a source at depth 3:
    /// the first arrivals are the straight rays.
    #[test]
    fn uniform_model_gives_straight_rays() {
        let (z, slow) = ([0.0, 3.0, 400.0], [0.2, 0.2, 0.2]);
        let n = 20_000;
        let rays: Vec<_> = (0..n)
            .map(|i| {
                let mut at = (f64::NAN, f64::NAN);
                let p = 0.2 * i as f64 / n as f64;
                let (x, t, turned) = shoot(p, &z, &slow, |k, x, t| {
                    if k == 1 {
                        at = (x, t);
                    }
                });
                assert!(!turned);
                (at, (2.0 * x, 2.0 * t))
            })
            .collect();
        let points = branch(n, false, |i| rays[i].0, |i| rays[i].1);
        assert_eq!(points.iter().filter(|p| p.up).count(), n);
        assert_eq!(points.len(), 2 * n);
        let distances = [0.0, 1.0, 7.5, 40.0];
        let mut best = [f64::INFINITY; 4];
        crossings(
            &points,
            &distances,
            |_| false,
            |k, t, _| best[k] = best[k].min(t),
        );
        for (d, t) in distances.iter().zip(best) {
            let want = d.hypot(3.0) / 5.0;
            assert!((t - want).abs() < 1e-5 * want, "{d}: {t} {want}");
        }
        // At the surface there are downgoing rays only.
        let surface = branch(n, true, |_| (0.0, 0.0), |i| rays[i].1);
        assert!(surface.iter().all(|p| !p.up) && surface[0].ray == n - 1);
    }

    #[test]
    fn rays_turn_in_a_gradient() {
        let (_, _, turned) = shoot(0.18, &[0.0, 0.0, 10.0], &[0.2, 0.2, 0.15], |_, _, _| {
            panic!("no node is reached")
        });
        assert!(turned);
        // The branch ends where the range stops increasing or a ray is
        // missing.
        let at = [(1.0, 0.1), (2.0, 0.2), (2.0, 0.3), (f64::NAN, 0.4)];
        let total = |i: usize| (if i == 0 { f64::NAN } else { 10.0 }, 1.0);
        let points = branch(4, false, |i| at[i], total);
        let got: Vec<_> = points.iter().map(|p| (p.ray, p.up, p.x)).collect();
        assert_eq!(got, [(0, true, 1.0), (1, true, 2.0), (1, false, 8.0)]);
        // ... each on its own.
        let at = [(1.0, 0.1), (f64::NAN, 0.2), (3.0, 0.3)];
        let points = branch(3, false, |i| at[i], |_| (10.0, 1.0));
        let got: Vec<_> = points.iter().map(|p| (p.ray, p.up)).collect();
        assert_eq!(got, [(0, true), (0, false)]);
    }

    /// A segment gives the distances at both its ends, and none where its
    /// range decreases or its second point is cut.
    #[test]
    fn crossings_of_segments() {
        let at = [(0.0, 0.0), (2.0, 1.0), (1.0, 5.0), (4.0, 2.0)];
        let points: Vec<_> = (at.iter().enumerate())
            .map(|(ray, &(x, t))| BranchPoint {
                x,
                t,
                ray,
                up: true,
            })
            .collect();
        let got = |cut: usize| {
            let mut out = Vec::new();
            crossings(
                &points,
                &[0.0, 1.0, 2.0, 3.0, 5.0],
                |b| b.ray == cut,
                |k, t, b| out.push((k, t, b.ray)),
            );
            out
        };
        let first = [(0, 0.0, 1), (1, 0.5, 1), (2, 1.0, 1)];
        let last = [(1, 5.0, 3), (2, 4.0, 3), (3, 3.0, 3)];
        assert_eq!(got(9), [first, last].concat());
        assert_eq!(got(1), last);
        assert_eq!(got(3), first);
    }

    #[test]
    fn lookups() {
        let nodes = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(nearest_pair(&nodes, 1.6, 9.0, |_| true), Some(2));
        assert_eq!(nearest_pair(&nodes, 1.6, 9.0, |i| i != 2), Some(1));
        assert_eq!(nearest_pair(&nodes, 20.0, 9.0, |_| true), None);
        assert_eq!(nearest_pair(&nodes[..1], 0.0, 9.0, |_| true), None);
        // The first of two pairs as near; the limit itself is too far.
        assert_eq!(nearest_pair(&nodes, 1.0, 9.0, |_| true), Some(1));
        assert_eq!(nearest_pair(&nodes, 4.5, 2.0, |_| true), None);
        assert_eq!(nearest_pair(&nodes, 4.4, 2.0, |_| true), Some(3));
        assert_eq!(lerp2([[1.0, 2.0], [3.0, 8.0]], 0.5, 0.5), 3.5);
    }
}
