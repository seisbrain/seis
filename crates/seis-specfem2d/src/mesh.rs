//! The mesh: columns of quadrilaterals between a flat bottom and the top.
//!
//! It is a grid of `nx` by `nz` cells whose corners may lie anywhere, so that
//! rows of cells follow the topography and the interfaces, as in
//! `meshfem2D`. Each cell has a material or is empty (a cavity). `z` is up.
//! The sides of a cell are straight and the inside is bilinear in the
//! corners (the original's elements of 4 nodes).

use crate::gll::{Gll, N, NN, lagrange};
use crate::{Error, Result};
use seis_check::{CheckError, all_finite, check_indices, checked_product, positive, require_len};

/// Most elements of a mesh. The solver holds up to about 9 kB for each.
pub const MAX_ELEMENTS: usize = 4_000_000;

/// The index of the material of a cell with nothing in it.
pub const VOID: i64 = -1;

/// What an element is made of. A fluid has `vs` 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// P velocity (m/s).
    pub vp: f64,
    /// S velocity (m/s).
    pub vs: f64,
    /// Density (kg/m³).
    pub density: f64,
    /// Quality factor of P waves; infinite for none.
    pub qp: f64,
    /// Quality factor of S waves; infinite for none.
    pub qs: f64,
}

impl Material {
    /// Whether it carries no S waves.
    pub fn fluid(&self) -> bool {
        self.vs == 0.0
    }

    /// The velocity of its slowest wave (m/s).
    pub fn slowest(&self) -> f64 {
        if self.fluid() { self.vp } else { self.vs }
    }

    /// An error naming the first value that cannot be.
    pub fn check(&self, name: &str) -> Result<()> {
        positive(&format!("{name}.vp"), self.vp)?;
        positive(&format!("{name}.density"), self.density)?;
        // above it the bulk modulus is negative
        if !(self.vs >= 0.0 && self.vs < self.vp * 0.75f64.sqrt()) {
            let rule = "must be 0 (a fluid) or positive, and below 0.866 of vp";
            return Err(CheckError::value(format!("{name}.vs"), rule)
                .got(self.vs)
                .into());
        }
        for (q, what) in [(self.qp, "qp"), (self.qs, "qs")] {
            if q.is_nan() || q <= 0.0 {
                let rule = "must be positive (inf for no attenuation)";
                return Err(CheckError::value(format!("{name}.{what}"), rule)
                    .got(q)
                    .into());
            }
        }
        Ok(())
    }
}

/// How far beyond the edge of the mesh a point may be, over the size of the
/// element there.
const SLACK: f64 = 1e-6;

/// A side of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Towards smaller x.
    Left,
    /// Towards larger x.
    Right,
    /// Down.
    Bottom,
    /// Up.
    Top,
}

impl Side {
    /// All four.
    pub const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Bottom, Self::Top];

    /// The local point `k` along the side: `(i, j)`.
    pub fn point(self, k: usize) -> (usize, usize) {
        match self {
            Self::Left => (0, k),
            Self::Right => (N - 1, k),
            Self::Bottom => (k, 0),
            Self::Top => (k, N - 1),
        }
    }
}

/// A place in an element, by its local coordinates (-1 to 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// The element.
    pub element: usize,
    /// Along x.
    pub xi: f64,
    /// Along z.
    pub gamma: f64,
}

/// The mesh.
#[derive(Clone, Debug)]
pub struct Mesh {
    nx: usize,
    nz: usize,
    corners: Vec<[f64; 2]>,
    cell: Vec<i64>,
    materials: Vec<Material>,
    /// The least and largest x at which `locate` looks into each column.
    columns: Vec<[f64; 2]>,
}

/// The position of a local point of the quadrilateral `c`, and the
/// derivatives dx/dxi, dx/dgamma, dz/dxi, dz/dgamma there.
pub(crate) fn map(c: &[[f64; 2]; 4], xi: f64, gamma: f64) -> ([f64; 2], [f64; 4]) {
    let (l, r) = (0.5 * (1.0 - xi), 0.5 * (1.0 + xi));
    let (b, t) = (0.5 * (1.0 - gamma), 0.5 * (1.0 + gamma));
    let at = |d: usize| b * (l * c[0][d] + r * c[1][d]) + t * (l * c[2][d] + r * c[3][d]);
    let along = |d: usize| 0.5 * (b * (c[1][d] - c[0][d]) + t * (c[3][d] - c[2][d]));
    let across = |d: usize| 0.5 * (l * (c[2][d] - c[0][d]) + r * (c[3][d] - c[1][d]));
    ([at(0), at(1)], [along(0), across(0), along(1), across(1)])
}

/// How much an element narrows a step in its own coordinates at most, from the
/// derivatives of [`map`]: the least singular value of its Jacobian.
fn width(t: &[f64; 4]) -> f64 {
    let det = (t[0] * t[3] - t[1] * t[2]).abs();
    let sum: f64 = t.iter().map(|v| v * v).sum();
    let apart = (sum * sum - 4.0 * det * det).max(0.0).sqrt();
    det / (0.5 * (sum + apart)).sqrt()
}

impl Mesh {
    /// A mesh of `nx` by `nz` cells.
    ///
    /// `corners` are the `(nx + 1) * (nz + 1)` corners, x fastest, from the
    /// bottom row up; `cell` the material of each cell, x fastest, from the
    /// bottom up ([`VOID`] for none).
    ///
    /// # Errors
    ///
    /// For arrays of the wrong length, values that are not finite, a mesh that
    /// does not run from left to right and from the bottom up, a cell that is
    /// folded, sides that are not vertical or a bottom that is not
    /// flat, a bad material and a mesh without elements.
    pub fn new(
        nx: usize,
        nz: usize,
        corners: Vec<[f64; 2]>,
        cell: Vec<i64>,
        materials: Vec<Material>,
    ) -> Result<Self> {
        let n = checked_product("mesh", &[nx, nz], MAX_ELEMENTS)?;
        if n == 0 {
            return Err(CheckError::value("mesh", "must have at least one element").into());
        }
        require_len("corners", corners.len(), (nx + 1) * (nz + 1))?;
        require_len("material", cell.len(), n)?;
        all_finite("corners", corners.iter().flatten())?;
        for (k, m) in materials.iter().enumerate() {
            m.check(&format!("materials[{k}]"))?;
        }
        check_indices(
            "material",
            cell.iter().filter(|&&m| m != VOID),
            materials.len(),
        )?;
        if cell.iter().all(|&m| m == VOID) {
            return Err(CheckError::value("mesh", "must have at least one element").into());
        }
        let row = |k: usize| &corners[k * (nx + 1)..(k + 1) * (nx + 1)];
        // (turned by half a circle, no cell is folded, but every side is another)
        if row(0)[0][0] >= row(0)[nx][0] || row(0)[0][1] >= row(nz)[0][1] {
            return Err(Error::Mesh(
                "the mesh must have its top row of corners above the bottom one and x must increase along a row"
                    .into(),
            ));
        }
        let straight =
            (0..=nz).all(|k| row(k)[0][0] == row(0)[0][0] && row(k)[nx][0] == row(0)[nx][0]);
        if !straight || row(0).iter().any(|c| c[1] != row(0)[0][1]) {
            return Err(Error::Mesh(
                "the sides of the mesh must be vertical and its bottom flat".into(),
            ));
        }
        let mut mesh = Self {
            nx,
            nz,
            corners,
            cell,
            materials,
            columns: Vec::with_capacity(nx),
        };
        for e in mesh.elements() {
            let c = mesh.quad(e);
            // the determinant is bilinear, so its least value is at a corner
            for (xi, gamma) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let (p, j) = map(&c, xi, gamma);
                let det = j[0] * j[3] - j[1] * j[2];
                if det.is_nan() || det <= 0.0 {
                    return Err(Error::Mesh(format!(
                        "the cell at x = {:.6}, z = {:.6} m is folded or has no area",
                        p[0], p[1]
                    )));
                }
            }
        }
        for column in 0..nx {
            let spans = (column * nz..(column + 1) * nz).map(|e| mesh.span(e)[0]);
            let widest = spans.fold([f64::MAX, f64::MIN], |[a, b], [x0, x1]| {
                [a.min(x0), b.max(x1)]
            });
            mesh.columns.push(widest);
        }
        Ok(mesh)
    }

    /// Cells along x.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Cells along z.
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// The cells that hold something, column by column. Element `e` is in
    /// column `e / nz`, row `e % nz`.
    pub fn elements(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.nx * self.nz).filter(|&e| self.material(e).is_some())
    }

    fn cell_index(&self, ix: usize, iz: usize) -> usize {
        iz * self.nx + ix
    }

    /// What element `e` is made of.
    pub fn material(&self, e: usize) -> Option<&Material> {
        let k = self.cell[self.cell_index(e / self.nz, e % self.nz)];
        usize::try_from(k).ok().map(|k| &self.materials[k])
    }

    /// The index of the material of element `e`, [`VOID`] for none.
    pub(crate) fn material_index(&self, e: usize) -> i64 {
        self.cell[self.cell_index(e / self.nz, e % self.nz)]
    }

    /// The materials.
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    /// The element beyond a side of `e`: `None` at the edge of the mesh.
    pub fn neighbour(&self, e: usize, side: Side) -> Option<usize> {
        let (ix, iz) = (e / self.nz, e % self.nz);
        match side {
            Side::Left => (ix > 0).then(|| e - self.nz),
            Side::Right => (ix + 1 < self.nx).then(|| e + self.nz),
            Side::Bottom => (iz > 0).then(|| e - 1),
            Side::Top => (iz + 1 < self.nz).then(|| e + 1),
        }
    }

    /// The corners of element `e`: bottom left and right, top left and right.
    pub(crate) fn quad(&self, e: usize) -> [[f64; 2]; 4] {
        let k = (e % self.nz) * (self.nx + 1) + e / self.nz;
        let up = k + self.nx + 1;
        [
            self.corners[k],
            self.corners[k + 1],
            self.corners[up],
            self.corners[up + 1],
        ]
    }

    /// The number of points of the grid (those inside a cavity included).
    pub fn n_points(&self) -> usize {
        (self.nx * (N - 1) + 1) * (self.nz * (N - 1) + 1)
    }

    /// The number of a local point of element `e`. Points are numbered up the
    /// columns, so that neighbouring columns are near each other in memory.
    pub(crate) fn point(&self, e: usize, i: usize, j: usize) -> usize {
        let (ix, iz) = (e / self.nz, e % self.nz);
        (ix * (N - 1) + i) * (self.nz * (N - 1) + 1) + iz * (N - 1) + j
    }

    /// The least and largest x, and z, of a point that may be in cell `e`: a
    /// millionth of its size beyond its corners.
    fn span(&self, e: usize) -> [[f64; 2]; 2] {
        let c = self.quad(e);
        let ends = [0, 1].map(|d| {
            c.iter()
                .fold([f64::MAX, f64::MIN], |[a, b], p| [a.min(p[d]), b.max(p[d])])
        });
        let slack = SLACK * ends.iter().fold(0.0, |m: f64, [a, b]| m.max(b - a));
        ends.map(|[a, b]| [a - slack, b + slack])
    }

    /// The memory (bytes) of its arrays.
    pub(crate) fn bytes(&self) -> usize {
        size_of_val(&self.corners[..])
            + size_of_val(&self.cell[..])
            + size_of_val(&self.columns[..])
    }

    /// The largest side of element `e` (m).
    pub fn size(&self, e: usize) -> f64 {
        let c = self.quad(e);
        [(0, 1), (2, 3), (0, 2), (1, 3)]
            .iter()
            .map(|&(a, b)| (c[a][0] - c[b][0]).hypot(c[a][1] - c[b][1]))
            .fold(0.0, f64::max)
    }

    /// The highest frequency (Hz) at which every element's largest side is at
    /// most the shortest wavelength over `per_wavelength`.
    pub fn resolved_frequency(&self, per_wavelength: f64) -> f64 {
        self.elements()
            .filter_map(|e| Some(self.material(e)?.slowest() / self.size(e)))
            .fold(f64::INFINITY, f64::min)
            / per_wavelength
    }

    /// The shortest time (s) a P wave takes between two neighbouring points
    /// of an element: the time step over it is the Courant number.
    ///
    /// Of a slanted element it is the time across it, not along its sides:
    /// a rectangle that fits into it at a point has the same limit of the step
    /// (the least singular value of the Jacobian times the gap in the
    /// element's own coordinates).
    pub fn crossing_time(&self) -> f64 {
        let g = Gll::default();
        let gap = g.x[1] - g.x[0];
        let mut least = f64::INFINITY;
        for e in self.elements() {
            let Some(m) = self.material(e) else { continue };
            let c = self.quad(e);
            for j in 0..N {
                for i in 0..N {
                    let (_, t) = map(&c, g.x[i], g.x[j]);
                    least = least.min(width(&t) * gap / m.vp);
                }
            }
        }
        least
    }

    /// The element that holds the point `(x, z)`, and where in it. Of elements
    /// that share it, one for which `prefer` holds is taken, else the first,
    /// which is the lowest. A point beyond the edge of the mesh or in a cavity
    /// by a millionth of an element is taken to be on that edge; `None` further
    /// out.
    pub fn locate(&self, x: f64, z: f64, prefer: impl Fn(&Material) -> bool) -> Option<Place> {
        let mut best: Option<(bool, Place)> = None;
        let within = |[low, high]: [f64; 2], v: f64| v >= low && v <= high;
        let columns = (0..self.nx).filter(|&ix| within(self.columns[ix], x));
        let cells = columns.flat_map(|ix| ix * self.nz..(ix + 1) * self.nz);
        let mut near: Option<(f64, Place)> = None;
        for e in cells.filter(|&e| self.material(e).is_some()) {
            let [across, up] = self.span(e);
            if !within(across, x) || !within(up, z) {
                continue;
            }
            let c = self.quad(e);
            let (mut xi, mut gamma) = (0.0f64, 0.0f64);
            for _ in 0..30 {
                let (p, j) = map(&c, xi, gamma);
                let det = j[0] * j[3] - j[1] * j[2];
                let (rx, rz) = (x - p[0], z - p[1]);
                xi += (j[3] * rx - j[1] * rz) / det;
                gamma += (j[0] * rz - j[2] * rx) / det;
                // the inverse of a bilinear map may leave the cell far behind
                (xi, gamma) = (xi.clamp(-1.5, 1.5), gamma.clamp(-1.5, 1.5));
            }
            let beyond = xi.abs().max(gamma.abs()) - 1.0;
            let place = Place {
                element: e,
                xi,
                gamma,
            };
            // what rounding of the coordinates may add
            let far = c.iter().flatten().fold(0.0, |m: f64, v| m.max(v.abs()));
            if beyond <= 16.0 * f64::EPSILON * (1.0 + far / width(&map(&c, xi, gamma).1)) {
                let good = self.material(e).is_some_and(&prefer);
                if best.is_none_or(|(was, _)| good && !was) {
                    best = Some((good, place));
                }
            } else if beyond <= SLACK && near.as_ref().is_none_or(|(least, _)| beyond < *least) {
                near = Some((beyond, place));
            }
        }
        best.map(|(_, place)| place).or(near.map(|(_, place)| place))
    }

    /// The middle of the first part of the way from `a` to `b` that is outside
    /// the mesh or in a cavity, by more than a millionth of an element: 0 is at
    /// `a` and 1 at `b`. `None` if there is none.
    pub fn gap(&self, a: [f64; 2], b: [f64; 2]) -> Option<f64> {
        let way = [b[0] - a[0], b[1] - a[1]];
        let ends = [0, 1].map(|d| [a[d].min(b[d]), a[d].max(b[d])]);
        let meets = |s: [f64; 2], d: usize| s[0] <= ends[d][1] && s[1] >= ends[d][0];
        let columns = (0..self.nx).filter(|&ix| meets(self.columns[ix], 0));
        let cells = columns.flat_map(|ix| ix * self.nz..(ix + 1) * self.nz);
        let mut parts = Vec::new();
        for e in cells.filter(|&e| self.material(e).is_some()) {
            let [across, up] = self.span(e);
            if !meets(across, 0) || !meets(up, 1) {
                continue;
            }
            // a cell has no angle beyond 180 degrees: cut the way at each side
            let c = self.quad(e);
            let slack = SLACK * self.size(e);
            let (mut from, mut to) = (0.0f64, 1.0f64);
            for (p, q) in [(0, 1), (1, 3), (3, 2), (2, 0)].map(|(p, q)| (c[p], c[q])) {
                let side = [q[0] - p[0], q[1] - p[1]];
                let length = side[0].hypot(side[1]);
                let inward = |v: [f64; 2]| (side[0] * v[1] - side[1] * v[0]) / length;
                let start = inward([a[0] - p[0], a[1] - p[1]]) + slack;
                let rate = inward(way);
                if rate > 0.0 {
                    from = from.max(-start / rate);
                } else if rate < 0.0 {
                    to = to.min(-start / rate);
                } else if start < 0.0 {
                    to = -1.0;
                }
            }
            if from <= to {
                parts.push((from, to));
            }
        }
        parts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut reached = 0.0f64;
        for (from, to) in parts {
            if from > reached {
                return Some(0.5 * (reached + from));
            }
            reached = reached.max(to);
        }
        (reached < 1.0).then(|| 0.5 * (reached + 1.0))
    }

    /// What each point of an element adds to a value, its derivative along x
    /// and that along z, at a place.
    pub(crate) fn weights(&self, g: &Gll, p: &Place) -> [[f64; NN]; 3] {
        let (hx, dx) = lagrange(&g.x, p.xi);
        let (hz, dz) = lagrange(&g.x, p.gamma);
        let (_, q) = map(&self.quad(p.element), p.xi, p.gamma);
        let det = q[0] * q[3] - q[1] * q[2];
        let mut w = [[0.0; NN]; 3];
        for j in 0..N {
            for i in 0..N {
                let (a, b) = (dx[i] * hz[j], hx[i] * dz[j]);
                w[0][j * N + i] = hx[i] * hz[j];
                w[1][j * N + i] = (a * q[3] - b * q[2]) / det;
                w[2][j * N + i] = (b * q[0] - a * q[1]) / det;
            }
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const ROCK: Material = Material {
        vp: 3000.0,
        vs: 1500.0,
        density: 2300.0,
        qp: f64::INFINITY,
        qs: f64::INFINITY,
    };

    fn skewed() -> Mesh {
        let corners = vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
            [0.0, 9.0],
            [11.0, 10.0],
            [20.0, 12.0],
            [0.0, 20.0],
            [9.0, 22.0],
            [20.0, 19.0],
        ];
        Mesh::new(2, 2, corners, vec![0, 0, 0, VOID], vec![ROCK]).unwrap()
    }

    #[test]
    fn a_place_is_found_and_a_linear_field_is_exact_there() {
        let (m, g) = (skewed(), Gll::default());
        for (x, z) in [
            (3.0, 4.0),
            (15.0, 3.0),
            (4.0, 17.0),
            (0.0, 0.0),
            (20.0, 12.0),
        ] {
            let p = m.locate(x, z, |_| true).unwrap();
            let c = m.quad(p.element);
            let w = m.weights(&g, &p);
            let mut got = [0.0; 3];
            for j in 0..N {
                for i in 0..N {
                    let q = map(&c, g.x[i], g.x[j]).0;
                    let f = 2.0 * q[0] - 3.0 * q[1];
                    for (s, w) in got.iter_mut().zip(&w) {
                        *s += w[j * N + i] * f;
                    }
                }
            }
            for (got, want) in got.iter().zip([2.0 * x - 3.0 * z, 2.0, -3.0]) {
                assert!((got - want).abs() < 1e-10, "{got} {want}");
            }
        }
        assert!(m.locate(16.0, 17.0, |_| true).is_none(), "in the cavity");
        assert!(m.locate(-1.0, 3.0, |_| true).is_none());
    }

    #[test]
    fn a_point_is_in_the_element_that_holds_it() {
        // also a hair from a side, and far from the origin
        for x0 in [0.0, 5e5] {
            let c = |x: f64, z: f64| [x0 + x, z];
            let corners = [0.0, 100.0, 200.0]
                .into_iter()
                .flat_map(|z| [c(0.0, z), c(100.0, z), c(200.0, z)])
                .collect();
            let m = Mesh::new(2, 2, corners, vec![0; 4], vec![ROCK]).unwrap();
            let at = |x: f64, z: f64| m.locate(x0 + x, z, |_| true).map(|p| p.element);
            // up the columns: 0 and 1, then 2 and 3
            for (z, e) in [(100.0 - 1e-7, 0), (100.0, 0), (100.0 + 1e-7, 1)] {
                assert_eq!(at(50.0, z), Some(e), "{z}");
            }
            for (x, e) in [(100.0 - 1e-7, 0), (100.0, 0), (100.0 + 1e-7, 2)] {
                assert_eq!(at(x, 50.0), Some(e), "{x}");
            }
            // at the edge of the mesh, a millionth of an element is let pass
            assert_eq!(at(50.0, 200.0 + 1e-5), Some(1));
            assert_eq!(at(50.0, 200.0 + 1e-3), None);
        }
    }

    #[test]
    fn a_way_that_leaves_the_mesh_is_seen() {
        // a dent of the surface, and a cavity
        let corners = [0.0, 100.0]
            .into_iter()
            .flat_map(|z| [0.0, 100.0, 200.0, 300.0, 400.0].map(|x| [x, z]))
            .collect::<Vec<_>>();
        let dented = {
            let mut c = corners.clone();
            c[6][1] = 60.0;
            Mesh::new(4, 1, c, vec![0; 4], vec![ROCK]).unwrap()
        };
        let hollow = Mesh::new(4, 1, corners, vec![0, 0, VOID, 0], vec![ROCK]).unwrap();
        let near = |got: Option<f64>, want: f64| {
            let got = got.unwrap();
            assert!((got - want).abs() < 1e-4, "{got} {want}");
        };
        near(dented.gap([0.0, 100.0], [200.0, 100.0]), 0.5);
        near(dented.gap([200.0, 100.0], [0.0, 100.0]), 0.5);
        assert_eq!(dented.gap([0.0, 100.0], [100.0, 60.0]), None);
        assert_eq!(dented.gap([0.0, 59.0], [400.0, 59.0]), None);
        assert_eq!(dented.gap([100.0, 0.0], [100.0, 60.0]), None);
        near(hollow.gap([0.0, 50.0], [400.0, 50.0]), 0.625);
        near(hollow.gap([0.0, 50.0], [250.0, 50.0]), 0.9);
        near(hollow.gap([-100.0, 50.0], [100.0, 50.0]), 0.25);
        near(hollow.gap([250.0, 20.0], [250.0, 20.0]), 0.5);
        assert_eq!(hollow.gap([150.0, 20.0], [150.0, 20.0]), None);
    }

    #[test]
    fn a_mesh_upside_down_is_an_error() {
        // turned by half a circle, so that no cell is folded
        let corners = [100.0, 0.0]
            .into_iter()
            .flat_map(|z| [[100.0, z], [0.0, z]])
            .collect();
        let e = Mesh::new(1, 1, corners, vec![0], vec![ROCK]).unwrap_err();
        assert!(e.to_string().contains("above the bottom one"), "{e}");
    }

    #[test]
    fn a_slanted_element_is_as_thin_as_it_is_high() {
        // 1 m wide with a flat bottom and 1 m high on the left: with a steep
        // top it is thin there, though no side is short
        let at = |by: f64| {
            let c = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0 + by]];
            Mesh::new(1, 1, c, vec![0], vec![ROCK])
                .unwrap()
                .crossing_time()
        };
        let g = Gll::default();
        let square = 0.5 * (g.x[1] - g.x[0]) / ROCK.vp;
        assert!((at(0.0) / square - 1.0).abs() < 1e-14);
        assert!(at(8.0) < 0.2 * square, "{} {square}", at(8.0));
    }

    #[test]
    fn neighbours_share_points() {
        let m = skewed();
        for e in 0..4 {
            for (side, other) in [(Side::Right, Side::Left), (Side::Top, Side::Bottom)] {
                let Some(n) = m.neighbour(e, side) else {
                    continue;
                };
                assert_eq!(m.neighbour(n, other), Some(e));
                for k in 0..N {
                    let ((i, j), (p, q)) = (side.point(k), other.point(k));
                    assert_eq!(m.point(e, i, j), m.point(n, p, q));
                }
            }
        }
    }

    #[test]
    fn bad_meshes_are_errors() {
        let square = |z: f64| vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, z]];
        let new = |c, cell, m| Mesh::new(1, 1, c, cell, vec![m]);
        assert!(new(square(1.0), vec![0], ROCK).is_ok());
        // a slanted side on the left and on the right, and an uneven bottom
        for (corner, by) in [(2, [0.1, 0.0]), (3, [0.1, 0.0]), (1, [0.0, 0.1])] {
            let mut c = square(1.0);
            c[corner] = [c[corner][0] + by[0], c[corner][1] + by[1]];
            let got = new(c, vec![0], ROCK);
            assert!(matches!(got, Err(Error::Mesh(m)) if m.contains("must be vertical")));
        }
        assert!(new(square(-0.1), vec![0], ROCK).is_err());
        assert!(new(square(f64::NAN), vec![0], ROCK).is_err());
        assert!(new(square(1.0), vec![1], ROCK).is_err());
        assert!(new(square(1.0), vec![-2], ROCK).is_err());
        assert!(new(square(1.0), vec![VOID], ROCK).is_err());
        assert!(new(square(1.0), vec![0], Material { vs: 2900.0, ..ROCK }).is_err());
        assert!(new(square(1.0), vec![0], Material { qp: 0.0, ..ROCK }).is_err());
        assert!(Mesh::new(usize::MAX, 2, vec![], vec![], vec![]).is_err());
        assert!(Mesh::new(0, 2, vec![], vec![], vec![]).is_err());
    }
}
