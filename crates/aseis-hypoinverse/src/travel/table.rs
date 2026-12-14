//! Travel times interpolated from a CRT travel-time table (`hytrt.for`).

use super::Ray;
use crate::model::TravelTimeTable;

/// Scale of the condensed reduced times.
const SCFAC: f64 = 2000.0;

/// Index of the grid point nearest to `x` (0-based, at least 1 so that it has
/// a neighbour on each side) and the position of `x` relative to it in units
/// of the spacing, for a grid with `n1` intervals of `d1` followed by `n2`
/// intervals of `d2`. Also returns the spacing and whether `x` lies beyond the
/// grid (where Hypoinverse extrapolates linearly).
struct Locator {
    /// Nearest point (3-point interpolation centre).
    i: usize,
    /// Fraction of a spacing from point `i`.
    x: f64,
    /// Spacing around `i`.
    h: f64,
    /// Point above `x` (2-point interpolation).
    i1: usize,
    /// Fraction of a spacing from point `i1`.
    y: f64,
    beyond: bool,
}

/// `g2` says whether the second part exists (`GD2`/`GZ2` of the original).
fn locate(v: f64, d1: f64, n1: usize, d2: f64, n2: usize, g2: bool) -> Locator {
    let n = n1 + n2 + 1;
    let g1 = n1 != 0 && d1 != 0.0;
    let edge = n1 as f64 * if g1 { d1 } else { 0.0 };
    let clamp = |k: f64, lo: usize, hi: usize| (k.max(lo as f64).min(hi as f64)) as usize;
    let mut out = if (!g1 || v > edge) && g2 {
        // Far (deep) part, 1-based indices as in the original.
        let tmp = (v - edge) / d2;
        let i = clamp((n1 as f64 + tmp + 1.5001).floor(), n1 + 2, n - 1);
        let i1 = clamp((n1 as f64 + tmp + 1.0).floor(), 1, n - 1);
        Locator {
            i,
            // Signed: with `legacy` the part can be empty (see `ray`).
            x: tmp - (i as f64 - n1 as f64 - 1.0),
            h: d2,
            i1,
            y: tmp - (i1 as f64 - n1 as f64 - 1.0),
            beyond: v > edge + d2 * n2 as f64,
        }
    } else {
        let tmp = v / d1;
        let i = clamp((tmp + 1.5).floor(), 2, n1.max(2));
        let i1 = clamp((tmp + 1.0).floor(), 1, n - 1);
        Locator {
            i,
            x: tmp - (i - 1) as f64,
            h: d1,
            i1,
            y: tmp - (i1 - 1) as f64,
            beyond: v > edge + if g2 { d2 * n2 as f64 } else { 0.0 },
        }
    };
    // Convert to 0-based indices.
    out.i -= 1;
    out.i1 -= 1;
    out
}

/// Interpolation weights `(ca, cb, cc)` of the points `i-1, i, i+1` and of
/// their derivative `(da, db, dc)` (per spacing).
fn weights(x: f64, beyond: bool) -> ([f64; 3], [f64; 3]) {
    if beyond {
        ([0.0, 1.0 - x, x], [0.0, -1.0, 1.0])
    } else {
        (
            [x * 0.5 * (x - 1.0), 1.0 - x * x, x * 0.5 * (x + 1.0)],
            [x - 0.5, -2.0 * x, x + 0.5],
        )
    }
}

/// Travel time from `hytrt.for`. With `legacy` the depth interpolation
/// tests for a far distance part (`GD2`) where it means the deep depth part
/// (`GZ2`), as the original does.
pub(super) fn ray(t: &TravelTimeTable, z1: f64, dx: f64, legacy: bool) -> Ray {
    let (g, n) = (&t.grid, &t.n);
    let has_far = n.nd2 != 0 && g.dd2 != 0.0;
    let has_deep = n.nz2 != 0 && g.dz2 != 0.0;
    // Velocity at the hypocenter.
    let lay = t.depths.len();
    let l = t.depths.iter().rposition(|&d| d < z1).unwrap_or(0);
    let vh = if l + 1 < lay {
        t.velocities[l]
            + (t.velocities[l + 1] - t.velocities[l]) * (z1 - t.depths[l])
                / (t.depths[l + 1] - t.depths[l])
    } else {
        t.velocities[lay - 1]
    };

    // Depth interpolation of the times at every distance point.
    let deep = if legacy { has_far } else { has_deep };
    let zl = locate(z1, g.dz1, n.nz1, g.dz2, n.nz2, deep);
    let kdhr = |i: usize| f64::from(t.kdhr[i]);
    let mut dhrz = (kdhr(zl.i1) + zl.y * (kdhr(zl.i1 + 1) - kdhr(zl.i1))) * 0.1;
    if zl.beyond {
        dhrz = 1000.0;
    }
    let (cz, dz) = weights(zl.x, zl.beyond);

    // Distance interpolation. Only the three distance points around the
    // station are interpolated in depth (the same arithmetic as
    // interpolating every point and picking three).
    let xl = locate(dx, g.dd1, n.nd1, g.dd2, n.nd2, has_far);
    let (cx, dxw) = weights(xl.x, xl.beyond);
    let j = xl.i;
    let depth_point = |j: usize| {
        let dist = g.distance(j);
        let k = |r: usize| f64::from(t.kt[[r, j]]);
        let (a, b, c) = (k(zl.i - 1), k(zl.i), k(zl.i + 1));
        (
            (cz[0] * a + cz[1] * b + cz[2] * c + 32000.0) / SCFAC + dist * t.redv,
            (dz[0] * a + dz[1] * b + dz[2] * c) / (SCFAC * zl.h),
        )
    };
    let (t0, d0) = depth_point(j - 1);
    let (t1, d1) = depth_point(j);
    let (t2, d2) = depth_point(j + 1);
    let time = cx[0] * t0 + cx[1] * t1 + cx[2] * t2;
    let dtdz = cx[0] * d0 + cx[1] * d1 + cx[2] * d2;
    let dtdr = ((dxw[0] * t0 + dxw[1] * t1 + dxw[2] * t2) / xl.h).max(0.0);
    let mut takeoff = (vh * dtdr).min(0.99999).asin().to_degrees();
    if dx < dhrz {
        takeoff = 180.0 - takeoff;
    }
    Ray {
        time,
        dtdr,
        dtdz,
        takeoff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TableGrid;
    use ndarray::{Array2, aview1};

    /// Analytic linear gradient `v0 + k z` travel time from depth `z` to the
    /// surface at distance `x`.
    fn gradient_time(v0: f64, k: f64, z: f64, x: f64) -> f64 {
        (1.0 + k * k * (x * x + z * z) / (2.0 * v0 * (v0 + k * z))).acosh() / k
    }

    /// A table for the gradient `v0 + k z` with the given grid.
    fn gradient_table(v0: f64, k: f64, grid: TableGrid, redv: f64) -> TravelTimeTable {
        let n = grid.counts().unwrap();
        let kt = Array2::from_shape_fn((n.nz(), n.nd()), |(i, j)| {
            let (z, x) = (grid.depth(i), grid.distance(j));
            let red = gradient_time(v0, k, z, x) - x * redv;
            (red * SCFAC - 32000.0).round() as i64
        });
        let kdhr: Vec<i64> = (0..n.nz())
            .map(|i| {
                let vz = v0 + k * grid.depth(i);
                ((vz * vz - v0 * v0).sqrt() / k * 10.0).round() as i64
            })
            .collect();
        let zmax = grid.depth(n.nz() - 1) + 50.0;
        TravelTimeTable::new(
            "GRADIENT",
            redv,
            aview1(&[0.0, zmax]),
            aview1(&[v0, v0 + k * zmax]),
            grid,
            aview1(&kdhr),
            kt.view(),
        )
        .unwrap()
    }

    fn grid() -> TableGrid {
        TableGrid {
            dd1: 1.0,
            nd1: 20,
            dd2: 5.0,
            nd2: 21,
            dz1: 0.5,
            nz1: 10,
            dz2: 1.0,
            nz2: 17,
        }
    }

    #[test]
    fn interpolates_gradient_times() {
        let (v0, k) = (4.5, 0.08);
        let tab = gradient_table(v0, k, grid(), 1.0 / 6.0);
        for &z in &[0.0, 0.3, 2.2, 4.9, 7.5, 15.0, 21.9] {
            for &x in &[0.0, 0.7, 3.3, 12.0, 19.5, 33.0, 77.0, 120.0] {
                let r = ray(&tab, z, x, false);
                let t = gradient_time(v0, k, z, x);
                // Quadratic interpolation of the hyperbolic moveout is poor
                // within a grid spacing of a shallow source.
                let near = x < 2.0 && z < 1.0;
                let tol = if near { 0.015 } else { 0.003 };
                assert!((r.time - t).abs() < tol, "z={z} x={x}: {} {t}", r.time);
                let h = 1e-3;
                let dtdr = (gradient_time(v0, k, z, x + h)
                    - gradient_time(v0, k, z, (x - h).abs()))
                    / (2.0 * h);
                if x > 0.0 && !near {
                    assert!((r.dtdr - dtdr).abs() < 0.02, "z={z} x={x}");
                }
                if z > 0.5 && x > 1.0 {
                    let dtdz = (gradient_time(v0, k, z + h, x) - gradient_time(v0, k, z - h, x))
                        / (2.0 * h);
                    assert!(
                        (r.dtdz - dtdz).abs() < 0.03,
                        "z={z} x={x} {} {dtdz}",
                        r.dtdz
                    );
                }
            }
        }
        // Up-going close, down-going far.
        assert!(ray(&tab, 10.0, 2.0, false).takeoff > 90.0);
        assert!(ray(&tab, 10.0, 100.0, false).takeoff < 90.0);
        // Beyond the depth and distance ranges: linear extrapolation.
        let r = ray(&tab, 30.0, 150.0, false);
        assert!(r.time.is_finite() && r.dtdr > 0.0);
    }

    /// Rays leave up-going (takeoff above 90 degrees) to stations closer
    /// than the horizontal-ray distance of the gradient,
    /// `sqrt((v0 + k z)^2 - v0^2) / k`, and down-going beyond it, within 1 %
    /// (the table stores the distance to 0.1 km).
    #[test]
    fn branch_switches_at_horizontal_ray() {
        let (v0, k) = (4.5, 0.08);
        let tab = gradient_table(v0, k, grid(), 1.0 / 6.0);
        for z in [2.0, 5.0, 10.0, 15.0, 20.0] {
            let vz = v0 + k * z;
            let dhrz = (vz * vz - v0 * v0).sqrt() / k;
            for legacy in [false, true] {
                assert!(ray(&tab, z, 0.99 * dhrz, legacy).takeoff > 90.0, "z={z}");
                assert!(ray(&tab, z, 1.01 * dhrz, legacy).takeoff < 90.0, "z={z}");
            }
        }
    }

    #[test]
    fn single_part_grids() {
        let g = TableGrid {
            dd1: 2.0,
            nd1: 40,
            dd2: 0.0,
            nd2: 0,
            dz1: 1.0,
            nz1: 20,
            dz2: 0.0,
            nz2: 0,
        };
        let tab = gradient_table(5.0, 0.05, g, 0.0);
        let r = ray(&tab, 6.3, 31.0, false);
        assert!((r.time - gradient_time(5.0, 0.05, 6.3, 31.0)).abs() < 0.003);
        let far_only = TableGrid {
            dd1: 0.0,
            nd1: 0,
            dd2: 2.0,
            nd2: 40,
            dz1: 0.0,
            nz1: 0,
            dz2: 1.0,
            nz2: 20,
        };
        let tab = gradient_table(5.0, 0.05, far_only, 0.0);
        let r = ray(&tab, 6.3, 31.0, false);
        assert!((r.time - gradient_time(5.0, 0.05, 6.3, 31.0)).abs() < 0.003);
    }

    /// A table with a far distance part but a single depth part: the
    /// original's `GD2` test sends the depth interpolation into the missing
    /// deep part (spacing 0) and its times are not finite; the rewrite
    /// tests `GZ2` (PORTING.md).
    #[test]
    fn far_distances_without_deep_depths() {
        let g = TableGrid {
            dd1: 1.0,
            nd1: 20,
            dd2: 5.0,
            nd2: 10,
            dz1: 1.0,
            nz1: 10,
            dz2: 0.0,
            nz2: 0,
        };
        let tab = gradient_table(5.0, 0.05, g, 0.0);
        // Within the table both agree; below it the original fails.
        let r = ray(&tab, 6.3, 31.0, false);
        assert!((r.time - gradient_time(5.0, 0.05, 6.3, 31.0)).abs() < 0.003);
        assert_eq!(r, ray(&tab, 6.3, 31.0, true));
        assert!(ray(&tab, 10.5, 31.0, false).time.is_finite());
        assert!(!ray(&tab, 10.5, 31.0, true).time.is_finite());
    }
}
