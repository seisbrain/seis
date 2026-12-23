//! Interpolation on regular grids (`ReadAbsInterpGrid3d`,
//! `ReadAbsInterpGrid2d`, `InterpCubeLagrange`, `InterpSquareLagrange`).

use super::GridGeometry;

const VERY_SMALL_DOUBLE: f64 = 1.0e-30;
const SMALL_FLOAT: f64 = 1.0e-20;
/// Fractional offsets this close outside `[0, 1]` (in cells) are floating
/// point roundoff of a point on the first or last node plane.
pub(super) const ROUNDOFF: f64 = 1.0e-9;

/// Trilinear interpolation weights of the 8 cube corners
/// (`InterpCubeLagrange`). Corners are ordered `[x][y][z]` (index
/// `4*ix + 2*iy + iz`).
pub fn cube_lagrange(d: [f64; 3], v: [f64; 8]) -> f64 {
    let (x, y, z) = (d[0], d[1], d[2]);
    let (mx, my, mz) = (1.0 - x, 1.0 - y, 1.0 - z);
    mx * (my * (v[0] * mz + v[1] * z) + y * (v[2] * mz + v[3] * z))
        + x * (my * (v[4] * mz + v[5] * z) + y * (v[6] * mz + v[7] * z))
}

/// Location of a point in a grid cell: lower corner indices, upper corner
/// indices (clamped to the grid) and fractional offsets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellPos {
    /// Lower corner node indices.
    pub lo: [usize; 3],
    /// Upper corner node indices (equal to `lo` on the last node).
    pub hi: [usize; 3],
    /// Fractional position in the cell, each in `[0, 1]`.
    pub frac: [f64; 3],
    /// True if the point is (numerically) on node `lo`.
    pub at_node: bool,
}

/// Find the cell of `p` in `g`, following `ReadAbsInterpGrid3d`: the lower
/// index is `(int)(offset - 1e-30)`. Offsets within 1e-9 cells outside the
/// first or last node plane are roundoff and are clamped onto it; points
/// farther beyond the last node are rejected (the original extrapolates
/// there; see `PORTING.md`). Returns `None` outside the grid or for
/// non-finite coordinates.
pub fn locate_cell(g: &GridGeometry, p: [f64; 3]) -> Option<CellPos> {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    let mut frac = [0.0; 3];
    for a in 0..3 {
        let off = (p[a] - g.origin[a]) / g.spacing[a];
        if !off.is_finite() {
            return None;
        }
        // C truncation toward zero.
        let i0 = (off - VERY_SMALL_DOUBLE).trunc();
        let last = (g.shape[a] - 1) as f64;
        if i0 < 0.0 || i0 > last {
            return None;
        }
        let mut d = off - i0;
        if (-ROUNDOFF..0.0).contains(&d) {
            d = 0.0;
        }
        if !(0.0..=1.0).contains(&d) {
            return None;
        }
        let i0 = i0 as usize;
        let i1 = if i0 < g.shape[a] - 1 { i0 + 1 } else { i0 };
        if i1 == i0 && d > 0.0 {
            if d > ROUNDOFF {
                return None;
            }
            d = 0.0;
        }
        lo[a] = i0;
        hi[a] = i1;
        frac[a] = d;
    }
    Some(CellPos {
        lo,
        hi,
        frac,
        at_node: frac[0] + frac[1] + frac[2] < SMALL_FLOAT,
    })
}

/// Values at the 8 corners of a cell, ordered as for [`cube_lagrange`].
pub fn corners<T>(c: &CellPos, value: impl Fn([usize; 3]) -> T) -> [T; 8] {
    let x = [c.lo[0], c.hi[0]];
    let y = [c.lo[1], c.hi[1]];
    let z = [c.lo[2], c.hi[2]];
    std::array::from_fn(|k| value([x[k >> 2], y[(k >> 1) & 1], z[k & 1]]))
}

/// Trilinear interpolation of a scalar grid at `p` (`ReadAbsInterpGrid3d`).
/// Returns `None` outside the grid or if any corner value is negative or
/// NaN (negative values flag invalid nodes, e.g. no travel time).
pub fn interp3(g: &GridGeometry, value: impl Fn([usize; 3]) -> f64, p: [f64; 3]) -> Option<f64> {
    let c = locate_cell(g, p)?;
    if c.at_node {
        return Some(value(c.lo));
    }
    let v = corners(&c, value);
    if v.iter().any(|&x| x.is_nan() || x < 0.0) {
        return None;
    }
    Some(cube_lagrange(c.frac, v))
}

/// Trilinear interpolation of any scalar grid at `p`: NaN outside the grid
/// or if a corner is NaN (negative values are ordinary values, unlike
/// [`interp3`]).
pub fn interp_value(g: &GridGeometry, value: impl Fn([usize; 3]) -> f64, p: [f64; 3]) -> f64 {
    let Some(c) = locate_cell(g, p) else {
        return f64::NAN;
    };
    if c.at_node {
        return value(c.lo);
    }
    cube_lagrange(c.frac, corners(&c, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn interp_value_keeps_negative_values() {
        let g = GridGeometry::new([2, 2, 2], [0.0; 3], [1.0; 3]).unwrap();
        let v = |i: [usize; 3]| -(i[0] as f64) - 2.0 * i[2] as f64;
        assert!((interp_value(&g, v, [0.5, 0.5, 0.5]) + 1.5).abs() < 1e-12);
        assert!(interp3(&g, v, [0.5, 0.5, 0.5]).is_none());
        assert_eq!(interp_value(&g, v, [0.0, 0.0, 1.0]), -2.0);
        assert!(interp_value(&g, v, [2.5, 0.0, 0.0]).is_nan());
        assert!(interp_value(&g, |_| f64::NAN, [0.5; 3]).is_nan());
    }

    #[test]
    fn trilinear_is_exact_for_linear_fields() {
        let g = GridGeometry::new([3, 4, 5], [1.0, -2.0, 0.5], [0.5, 1.0, 2.0]).unwrap();
        let f = |x: f64, y: f64, z: f64| 1.0 + 2.0 * x - 0.5 * y + 0.25 * z + 10.0;
        let a = Array3::from_shape_fn((3, 4, 5), |(i, j, k)| {
            f(1.0 + 0.5 * i as f64, -2.0 + j as f64, 0.5 + 2.0 * k as f64)
        });
        let v = |i: [usize; 3]| a[i];
        let p = [1.3, -0.7, 3.1];
        assert!((interp3(&g, v, p).unwrap() - f(p[0], p[1], p[2])).abs() < 1e-12);
        // exact node and last node
        assert_eq!(interp3(&g, v, [1.0, -2.0, 0.5]), Some(a[[0, 0, 0]]));
        assert_eq!(interp3(&g, v, [2.0, 1.0, 8.5]), Some(a[[2, 3, 4]]));
        // outside
        assert_eq!(interp3(&g, v, [0.9, 0.0, 1.0]), None);
        assert_eq!(interp3(&g, v, [2.01, 0.0, 1.0]), None);
        assert_eq!(interp3(&g, v, [f64::NAN, 0.0, 1.0]), None);
        assert_eq!(interp3(&g, v, [-10.0, 0.0, 1.0]), None);
        // negative or NaN corner rejects
        let mut b = a.clone();
        b[[1, 1, 1]] = -1.0;
        assert_eq!(interp3(&g, |i| b[i], [1.6, -0.5, 3.0]), None);
        b[[1, 1, 1]] = f64::NAN;
        assert_eq!(interp3(&g, |i| b[i], [1.6, -0.5, 3.0]), None);
    }

    #[test]
    fn roundoff_on_the_boundary_planes_is_clamped() {
        // 0.1 + 2 * 0.1 = 0.30000000000000004 and (0.3... - 0.1) / 0.1
        // gives 2.0000000000000004: a point on the last node plane.
        let g = GridGeometry::new([3; 3], [0.1; 3], [0.1; 3]).unwrap();
        let a = Array3::from_shape_fn((3, 3, 3), |(i, j, k)| (i + 3 * j + 9 * k) as f64);
        let top = [g.max(0), g.max(1), g.max(2)];
        assert!(g.contains(top));
        assert_eq!(interp3(&g, |i| a[i], top), Some(26.0));
        let c = locate_cell(&g, top).unwrap();
        assert_eq!(c.lo, [2, 2, 2]);
        assert_eq!(c.frac, [0.0; 3]);
        // just below the first plane by roundoff
        let low = [f64::from_bits(0.1f64.to_bits() - 1), 0.1, 0.1];
        assert_eq!(interp3(&g, |i| a[i], low), Some(0.0));
        // a real step beyond the last plane is still rejected
        assert_eq!(interp3(&g, |i| a[i], [0.3 + 1e-6, 0.2, 0.2]), None);
    }
}
