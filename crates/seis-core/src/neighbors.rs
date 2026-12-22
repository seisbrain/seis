//! Neighbors of points in space, nearest first: all within a distance, or
//! the nearest few.
//!
//! ```
//! use seis_core::geom::{Vec3, norm};
//! use seis_core::neighbors::PointGrid;
//!
//! let points: [Vec3; 3] = [[0.0, 0.0, 5.0], [3.0, 0.0, 5.0], [0.0, 1.0, 5.0]];
//! let distance = |i: usize, j: usize| norm(&[0, 1, 2].map(|k| points[i][k] - points[j][k]));
//! // All within 2 km of the first point.
//! let grid = PointGrid::new(&points, 2.0, None);
//! assert_eq!(grid.nearest(0, |j| distance(0, j)).collect::<Vec<_>>(), [(2, 1.0)]);
//! // The nearest one to the second, however far.
//! let grid = PointGrid::new(&points, f64::INFINITY, None);
//! assert_eq!(grid.nearest(1, |j| distance(1, j)).next(), Some((0, 3.0)));
//! ```

use std::collections::HashMap;

/// Points per cell aimed at by [`PointGrid::new`] for evenly spread points.
const POINTS_PER_CELL: f64 = 8.0;
/// For a finite search distance, cells are at least this fraction of it
/// wide, which bounds the cells a full search visits.
const MAX_RINGS: f64 = 8.0;
/// Smallest cell (km); smaller search distances still work, with cells
/// larger than the distance.
const MIN_CELL: f64 = 1e-6;

/// A uniform grid of points (km), searched in shells of cells (rings) of
/// increasing Chebyshev distance from a point's cell. Points k rings apart
/// are more than (k - 1) cell widths apart, so the nearest are found
/// without the distances to all others.
pub struct PointGrid {
    /// Index into `occupied` of each non-empty cell.
    cells: HashMap<[i64; 3], usize>,
    /// The non-empty cells and their points (indices in increasing order).
    occupied: Vec<([i64; 3], Vec<usize>)>,
    cell_of: Vec<[i64; 3]>,
    /// Number of points in the cells: those that are finite.
    n: usize,
    /// Number of cells around the first axis.
    nx: i64,
    /// Cell width (km).
    width: f64,
    /// Bound on the rounding errors of the cell indices and distances (km),
    /// subtracted from the ring distances.
    slack: f64,
    max_distance: f64,
    /// Last ring that can hold points within `max_distance`.
    last_ring: i64,
}

impl PointGrid {
    /// The grid of `points` for searches up to `max_distance` (km), which
    /// may be infinite. A point with a coordinate that is not finite is no
    /// one's neighbor. With a `period` (km) the first axis is closed: it
    /// ends where it begins, as a circle of latitude does.
    ///
    /// All cells are equally wide, so without a longest distance a tight
    /// swarm in a wide catalog may lie in one cell, which every search of
    /// its points then reads whole.
    pub fn new(points: &[[f64; 3]], max_distance: f64, period: Option<f64>) -> Self {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let mut n = 0usize;
        for p in points.iter().filter(|p| finite(p)) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            n += 1;
        }
        let mut sides = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(0.0));
        sides.sort_unstable_by(|a, b| b.total_cmp(a));
        // Width of the cells that hold POINTS_PER_CELL points spread along a
        // line, over a plane or through a volume (1 to 3 axes).
        let fit = |axes: usize| {
            let size: f64 = sides[..axes].iter().product();
            (POINTS_PER_CELL * size / n.max(1) as f64).powf(1.0 / axes as f64)
        };
        // Cells that fit a volume are too narrow for a plane or a line of
        // points. A longest distance bounds the rings all the same; without
        // one, the widest of the three fits the shape of the cloud.
        let width = if max_distance.is_finite() {
            // Wider than the distance and the rounding errors together, the
            // cells that touch a point's own hold all within the distance.
            fit(3).min(max_distance + 2.0 * slack(points, period))
        } else {
            fit(1).max(fit(2)).max(fit(3))
        };
        Self::with_width(points, max_distance, period, width)
    }

    /// [`Self::new`] with cells about `width` km wide (raised to keep the
    /// rings few and wider than the rounding errors): a performance choice
    /// only, any width gives the same neighbors.
    fn with_width(points: &[[f64; 3]], max_distance: f64, period: Option<f64>, width: f64) -> Self {
        let slack = slack(points, period);
        let mut width = width.max(MIN_CELL).max(slack);
        if max_distance.is_finite() {
            width = width.max(max_distance / MAX_RINGS);
        }
        // An open axis is a closed one too long for the points to meet
        // around it.
        let (nx, width_x) = match period {
            Some(period) => {
                let nx = ((period / width).floor() as i64).max(1);
                (nx, period / nx as f64)
            }
            None => (1 << 62, width),
        };
        let mut cells = HashMap::new();
        let mut occupied: Vec<([i64; 3], Vec<usize>)> = Vec::new();
        let cell_of: Vec<[i64; 3]> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if !finite(p) {
                    return [0; 3];
                }
                let cell = [
                    ((p[0] / width_x).floor() as i64 + nx / 2).rem_euclid(nx),
                    (p[1] / width).floor() as i64,
                    (p[2] / width).floor() as i64,
                ];
                let k = *cells.entry(cell).or_insert_with(|| {
                    occupied.push((cell, Vec::new()));
                    occupied.len() - 1
                });
                occupied[k].1.push(i);
                cell
            })
            .collect();
        let span = |k: usize| {
            let along = || occupied.iter().map(|(cell, _)| cell[k]);
            along().max().unwrap_or(0) - along().min().unwrap_or(0)
        };
        // Points beyond ring r are more than r widths (less the slack)
        // apart.
        let within = ((max_distance.max(0.0) + slack) / width).floor() as i64;
        let last_ring = within
            .saturating_add(1)
            .min(span(0).max(span(1)).max(span(2)));
        Self {
            cells,
            n: occupied.iter().map(|(_, points)| points.len()).sum(),
            occupied,
            cell_of,
            nx,
            width,
            slack,
            max_distance,
            last_ring,
        }
    }

    /// The other points within the grid's distance of point `i` and their
    /// distances, nearest first (ties by index). They are found ring by
    /// ring as the iterator reaches them, so `take(k)` gives the nearest k
    /// without a search of the rest.
    ///
    /// `distance(j)` is the distance (km) from `i` to `j`: the straight
    /// line, or any that is never less than the difference of the two
    /// points along an axis.
    pub fn nearest<D: Fn(usize) -> f64>(
        &self,
        i: usize,
        distance: D,
    ) -> impl Iterator<Item = (usize, f64)> {
        Nearest {
            grid: self,
            i,
            distance,
            ring: 0,
            unseen: self.n,
            pending: Vec::new(),
            ready: Vec::new(),
            next: 0,
        }
    }

    /// Every other point within the grid's distance of point `i`, in no
    /// particular order, with its distance: what [`Self::nearest`] gives, for
    /// a sum over the points around one, which needs no order.
    pub fn within(
        &self,
        i: usize,
        distance: impl Fn(usize) -> f64,
        mut visit: impl FnMut(usize, f64),
    ) {
        let mut unseen = self.n;
        for ring in 0..=self.last_ring {
            if unseen == 0 {
                break;
            }
            self.visit_ring(i, ring, |points| {
                unseen -= points.len();
                for &j in points.iter().filter(|&&j| j != i) {
                    let d = distance(j);
                    if d <= self.max_distance {
                        visit(j, d);
                    }
                }
            });
        }
    }

    /// Cyclic distance between two cell indices of the first axis.
    fn x_distance(&self, a: i64, b: i64) -> i64 {
        let d = (a - b).rem_euclid(self.nx);
        d.min(self.nx - d)
    }

    /// Visit the points of the cells of ring `r` around point `i`: by
    /// enumerating the cells of the ring, or the occupied cells when there
    /// are fewer of those.
    fn visit_ring(&self, i: usize, r: i64, mut visit: impl FnMut(&[usize])) {
        let c = self.cell_of[i];
        let side = 2 * r as usize + 1;
        if side.saturating_pow(3) > self.occupied.len() {
            for (cell, points) in &self.occupied {
                let ring = self
                    .x_distance(cell[0], c[0])
                    .max((cell[1] - c[1]).abs())
                    .max((cell[2] - c[2]).abs());
                if ring == r {
                    visit(points);
                }
            }
            return;
        }
        for kx in 0..=r.min(self.nx / 2) {
            let x1 = (c[0] + kx).rem_euclid(self.nx);
            let x2 = (c[0] - kx).rem_euclid(self.nx);
            let xs: &[i64] = if x1 == x2 { &[x1] } else { &[x1, x2] };
            for dy in -r..=r {
                // Inside the shell only the two z faces belong to ring r.
                let full = kx == r || dy.abs() == r;
                let step = if full || r == 0 { 1 } else { 2 * r as usize };
                for dz in (-r..=r).step_by(step) {
                    for &x in xs {
                        if let Some(&k) = self.cells.get(&[x, c[1] + dy, c[2] + dz]) {
                            visit(&self.occupied[k].1);
                        }
                    }
                }
            }
        }
    }
}

/// Bound on the rounding errors of the cell indices and distances (km): each
/// coordinate and distance is within a few ulps of its exact value, far below
/// 1e-12 of the extent.
fn slack(points: &[[f64; 3]], period: Option<f64>) -> f64 {
    let coordinates = points.iter().filter(|p| finite(p)).flatten();
    1e-12 * coordinates.fold(period.unwrap_or(0.0), |m, x| m.max(x.abs()))
}

fn finite(p: &[f64; 3]) -> bool {
    p.iter().all(|x| x.is_finite())
}

fn by_distance(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

/// Iterator over the neighbors of a point in (distance, index) order.
/// After rings 0..=r are collected, every point closer than r widths has
/// been seen, so those are sorted and returned before the next ring.
struct Nearest<'a, D> {
    grid: &'a PointGrid,
    i: usize,
    distance: D,
    /// Next ring to collect.
    ring: i64,
    /// Points in the cells of the rings to come: none are left to collect
    /// once this is 0, which on a closed axis can be long before the last
    /// ring.
    unseen: usize,
    /// Collected, not yet certain to come next.
    pending: Vec<(usize, f64)>,
    /// Sorted, to be returned from `next`.
    ready: Vec<(usize, f64)>,
    next: usize,
}

impl<D: Fn(usize) -> f64> Iterator for Nearest<'_, D> {
    type Item = (usize, f64);
    fn next(&mut self) -> Option<(usize, f64)> {
        while self.next == self.ready.len() {
            let g = self.grid;
            if self.ring > g.last_ring || self.unseen == 0 {
                return None;
            }
            g.visit_ring(self.i, self.ring, |points| {
                self.unseen -= points.len();
                for &j in points {
                    if j != self.i {
                        let d = (self.distance)(j);
                        if d <= g.max_distance {
                            self.pending.push((j, d));
                        }
                    }
                }
            });
            // Points not yet collected are more than `ring` widths away
            // (less the slack for rounding).
            let all = self.ring == g.last_ring || self.unseen == 0;
            let bound = self.ring as f64 * g.width - g.slack;
            self.ring += 1;
            self.ready.clear();
            self.next = 0;
            let mut k = 0;
            while k < self.pending.len() {
                if all || self.pending[k].1 < bound {
                    self.ready.push(self.pending.swap_remove(k));
                } else {
                    k += 1;
                }
            }
            self.ready.sort_unstable_by(by_distance);
        }
        let p = self.ready[self.next];
        self.next += 1;
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use std::cell::Cell;

    /// The straight line, the shorter way around a closed first axis.
    fn distance(a: &[f64; 3], b: &[f64; 3], period: Option<f64>) -> f64 {
        let dx = (a[0] - b[0]).abs();
        let dx = period.map_or(dx, |p| (dx % p).min(p - dx % p));
        (dx * dx + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    /// Every search of `grid` against a sort of the distances to all
    /// points; the nearest 7 alone too.
    fn check(points: &[[f64; 3]], grid: &PointGrid, max: f64, period: Option<f64>, what: &str) {
        for i in (0..points.len()).filter(|&i| finite(&points[i])) {
            let from_i = |j: usize| distance(&points[i], &points[j], period);
            let mut all: Vec<(usize, f64)> = (0..points.len())
                .filter(|&j| j != i && finite(&points[j]))
                .map(|j| (j, from_i(j)))
                .filter(|p| p.1 <= max)
                .collect();
            // (Stable, so ties stay in the order of their indices.)
            all.sort_by(|a, b| a.1.total_cmp(&b.1));
            let found: Vec<(usize, f64)> = grid.nearest(i, from_i).collect();
            assert_eq!(found, all, "{what}, point {i}");
            let few: Vec<(usize, f64)> = grid.nearest(i, from_i).take(7).collect();
            assert_eq!(few, all[..all.len().min(7)], "{what}, point {i}");
            let mut unordered = Vec::new();
            grid.within(i, from_i, |j, d| unordered.push((j, d)));
            unordered.sort_by(by_distance);
            assert_eq!(unordered, all, "{what}, point {i}");
        }
    }

    /// The search yields exactly the points within the distance in
    /// (distance, index) order, for any cell width: dense and sparse
    /// clouds, planes, lines, closed axes, points that are not finite,
    /// coincident points, and a distance of zero or without end.
    #[test]
    fn matches_a_full_sort() {
        let mut rng = Rng::new(11);
        // Sides of the box of points (km), its corner, and the period.
        let shapes = [
            ([5.0, 5.0, 10.0], [-2.0, 4000.0, 0.0], None),
            ([2.0, 3.0, 2.0], [-1.0, -1.0, 5.0], Some(40.0)),
            ([4.0, 4.0, 4.0], [0.0, 0.0, 0.0], Some(4.0)),
            ([300.0, 200.0, 0.0], [-9.0, 50.0, 8.0], None),
            ([0.0, 90.0, 0.0], [1.0, -30.0, 8.0], None),
            ([200.0, 200.0, 600.0], [-100.0, 0.0, 0.0], Some(300.0)),
        ];
        for (sides, corner, period) in shapes {
            let n = 150;
            let mut points: Vec<[f64; 3]> = (0..n)
                .map(|_| [0, 1, 2].map(|k| corner[k] + sides[k] * rng.uniform()))
                .collect();
            points[1] = points[0];
            points[2] = points[0];
            for i in (5..n).step_by(17) {
                points[i][i % 3] = [f64::NAN, f64::INFINITY][i % 2];
            }
            for max in [0.0, 0.3, 2.0, 50.0, f64::INFINITY] {
                // (Without a longest distance, cells much smaller than the
                // box would mean very many rings.)
                let scale = max.min(100.0);
                let mut widths = vec![None, Some(scale / 3.0), Some(1e9)];
                if max.is_finite() {
                    widths.push(Some(1e-9));
                }
                widths.extend((0..3).map(|_| Some(scale * (0.1 + 0.9 * rng.uniform()))));
                for width in widths {
                    let grid = match width {
                        None => PointGrid::new(&points, max, period),
                        Some(w) => PointGrid::with_width(&points, max, period, w),
                    };
                    let what = format!("sides {sides:?}, within {max}, width {width:?}");
                    check(&points, &grid, max, period, &what);
                }
            }
        }
        for points in [&[][..], &[[f64::NAN; 3]], &[[1.0; 3]]] {
            let grid = PointGrid::new(points, f64::INFINITY, None);
            check(points, &grid, f64::INFINITY, None, "at most one point");
        }
    }

    /// Without a longest distance the search ends when it has seen every
    /// point, also where the points lie on both sides of the place where a
    /// closed axis meets, in the first and the last of 10^12 cells.
    #[test]
    fn ends_when_all_are_seen() {
        let points = [-500_000.0 - 1e-7, -500_000.0 + 1e-7, -500_000.0].map(|x| [x, 0.0, 0.0]);
        let period = Some(1e6);
        let grid = PointGrid::new(&points, f64::INFINITY, period);
        assert!(grid.last_ring > 1_000_000_000);
        check(&points, &grid, f64::INFINITY, period, "at the seam");
        // Points so far apart that their distance is infinite.
        let points = [[0.0; 3], [1e200, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let grid = PointGrid::new(&points, f64::INFINITY, None);
        check(
            &points,
            &grid,
            f64::INFINITY,
            None,
            "beyond the largest number",
        );
    }

    /// A search up to a distance reads the 27 cells around a point, also
    /// where rounding errors are as large as in Earth-centred coordinates.
    #[test]
    fn a_finite_search_reads_the_cells_around() {
        let mut rng = Rng::new(5);
        let points: Vec<[f64; 3]> = (0..100)
            .map(|_| [0, 1, 2].map(|_| 6371.0 + rng.uniform()))
            .collect();
        let grid = PointGrid::new(&points, 0.05, None);
        assert_eq!(grid.last_ring, 1);
        check(&points, &grid, 0.05, None, "far from the origin");
    }

    /// The same on lattices whose spacing is a fraction of the cell width,
    /// so that many points lie on cell boundaries and many distances tie at
    /// whole cell widths (where the rounding slack decides which ring a
    /// point is certain to be beyond).
    #[test]
    fn matches_a_full_sort_on_lattices() {
        let mut cases = Vec::new();
        for step in [0.1, 0.3, 0.7, 1.0 / 3.0, 0.05] {
            // 8 x 8 points.
            let points: Vec<[f64; 3]> = (0..64)
                .map(|k| [2.0, 1100.0 + (k / 8) as f64 * step, (k % 8) as f64 * step])
                .collect();
            cases.push((step, points));
        }
        for step in [0.1, 0.05] {
            // A column of 400 depths, deepest first: at 9.3 km (0.1 km
            // steps) 9.3 / 0.3 rounds below 31, so the point at 10.8 km is
            // 6 cells away, yet its computed distance, 1.5 km, is below the
            // computed 5 x 0.3 km (by an ulp); the point at 7.8 km ties
            // with it and has the higher index. Without the slack the tie
            // comes out in the wrong order.
            let points: Vec<[f64; 3]> = (0..400)
                .rev()
                .map(|k| [2.0, 1100.0, k as f64 * step])
                .collect();
            cases.push((step, points));
        }
        for (step, points) in cases {
            for m in 1..=3 {
                let width = m as f64 * step;
                for max in [2.0 * width, 3.5 * width, 8.0 * width, f64::INFINITY] {
                    let grid = PointGrid::with_width(&points, max, None, width);
                    let what = format!("step {step}, width {width}, within {max}");
                    check(&points, &grid, max, None, &what);
                }
            }
        }
    }

    /// The nearest few take the distances to few points: in a volume, on a
    /// plane and on a line, with or without a longest distance.
    #[test]
    fn looks_at_few_points() {
        let mut rng = Rng::new(3);
        let n = 20_000;
        for sides in [[30.0, 30.0, 30.0], [300.0, 300.0, 0.0], [0.0, 3000.0, 0.0]] {
            let points: Vec<[f64; 3]> = (0..n)
                .map(|_| sides.map(|side: f64| side * rng.uniform()))
                .collect();
            for max in [20.0, f64::INFINITY] {
                let grid = PointGrid::new(&points, max, None);
                let looked = Cell::new(0);
                for i in 0..100 {
                    let from_i = |j: usize| {
                        looked.set(looked.get() + 1);
                        distance(&points[i], &points[j], None)
                    };
                    assert_eq!(grid.nearest(i, from_i).take(10).count(), 10);
                }
                let mean = looked.get() / 100;
                assert!(
                    mean < 1000,
                    "{mean} of {n} points, sides {sides:?}, within {max}"
                );
            }
        }
    }
}
