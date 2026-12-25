//! Take-off angles from travel-time gradients (`CalcAnglesGradient`,
//! `GetGradientAngles`, `CalcAnglesQuality` in `GridLib.c`), computed by
//! Grid2Time. The packed angle words of `.angle.buf` files and their
//! interpolation are shared: [`seis_core::grid::angles`], re-exported
//! here.
//!
//! Angles are kept unquantized in `f64` until they are packed into
//! NonLinLoc's word format ([`pack`]).

use ndarray::{Array3, ArrayView3};

pub use seis_core::grid::angles::*;

use seis_core::geo::wrap360;

const SMALL_DOUBLE: f64 = 1.0e-20;

/// Quality of a gradient estimate from its two one-sided differences
/// (`CalcAnglesQuality`).
fn quality(grad_low: f64, grad_high: f64) -> f64 {
    if grad_low.abs() + grad_high.abs() < SMALL_DOUBLE {
        return 10.0;
    }
    let ratio = 2.0 * grad_low * grad_high / (grad_low * grad_low + grad_high * grad_high);
    if ratio > 0.0 {
        (10.01 * ratio).trunc()
    } else {
        0.0
    }
}

/// Angles at a node from its time and its six neighbours
/// (`GetGradientAngles`). `zlow`/`zhigh` are the times below/above.
#[allow(clippy::too_many_arguments)]
fn gradient_angles(
    vcent: f64,
    x: Option<(f64, f64)>,
    ylow: f64,
    yhigh: f64,
    zlow: f64,
    zhigh: f64,
    d: [f64; 3],
) -> TakeOff {
    let gl = (vcent - zlow) / d[2];
    let gh = (zhigh - vcent) / d[2];
    let qz = quality(gl, gh);
    let gradz = -(gl + gh) / 2.0;
    let gl = (vcent - ylow) / d[1];
    let gh = (yhigh - vcent) / d[1];
    let qy = quality(gl, gh);
    let grady = -(gl + gh) / 2.0;
    let (azimuth, dip, q) = match x {
        None => {
            let dip = grady.abs().atan2(-gradz).to_degrees();
            let az = if grady > 0.0 { -1.0 } else { 1.0 };
            let q = (grady.abs() * qy + gradz.abs() * qz) / (grady.abs() + gradz.abs());
            (az, dip, q)
        }
        Some((xlow, xhigh)) => {
            let gl = (vcent - xlow) / d[0];
            let gh = (xhigh - vcent) / d[0];
            let qx = quality(gl, gh);
            let gradx = -(gl + gh) / 2.0;
            let q = (gradx.abs() * qx + grady.abs() * qy + gradz.abs() * qz)
                / (gradx.abs() + grady.abs() + gradz.abs());
            let dip = (gradx * gradx + grady * grady)
                .sqrt()
                .atan2(-gradz)
                .to_degrees();
            (wrap360(gradx.atan2(grady).to_degrees()), dip, q)
        }
    };
    // A flat neighbourhood (all gradients zero) or non-finite times give
    // an undefined quality; the original then converts NaN to int.
    let quality = if q.is_finite() { q.trunc() as i64 } else { 0 };
    if !(azimuth.is_finite() && dip.is_finite()) {
        return NULL_ANGLES;
    }
    TakeOff {
        azimuth,
        dip,
        quality,
    }
}

/// Take-off angles of a travel-time grid (`CalcAnglesGradient`).
///
/// `two_d`: the grid is a station-centred 2D sheet (x is ignored; `times`
/// has shape `(1, ny, nz)` or more and only `x = 0` is used). Edge nodes get
/// [`NULL_ANGLES`].
pub fn angles_from_times(times: ArrayView3<f32>, spacing: [f64; 3], two_d: bool) -> AngleGrid {
    use rayon::prelude::*;
    let (nx, ny, nz) = times.dim();
    let nxo = if two_d { nx.min(1) } else { nx };
    let null = pack(NULL_ANGLES);
    let mut packed = Array3::from_elem((nxo, ny, nz), null);
    let t = |i: usize, j: usize, k: usize| f64::from(times[[i, j, k]]);
    // x slices in parallel (each node depends only on the times)
    packed
        .as_slice_mut()
        .expect("standard layout")
        .par_chunks_mut((ny * nz).max(1))
        .enumerate()
        .for_each(|(ix, slice)| {
            if !two_d && (ix == 0 || ix + 1 >= nx) {
                return;
            }
            for iy in 1..ny.saturating_sub(1) {
                for iz in 1..nz.saturating_sub(1) {
                    let x = (!two_d).then(|| (t(ix - 1, iy, iz), t(ix + 1, iy, iz)));
                    let a = gradient_angles(
                        t(ix, iy, iz),
                        x,
                        t(ix, iy - 1, iz),
                        t(ix, iy + 1, iz),
                        t(ix, iy, iz + 1),
                        t(ix, iy, iz - 1),
                        spacing,
                    );
                    slice[iy * nz + iz] = pack(a);
                }
            }
        });
    AngleGrid { packed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_rules() {
        assert_eq!(quality(0.0, 0.0), 10.0);
        assert_eq!(quality(1.0, 1.0), 10.0);
        assert_eq!(quality(1.0, -1.0), 0.0);
        assert_eq!(quality(1.0, 2.0), 8.0);
    }

    #[test]
    fn gradient_of_linear_field() {
        // t increases to +x and downward: ray leaves toward -x, upward.
        let d = [1.0, 1.0, 1.0];
        let t = Array3::from_shape_fn((3, 3, 3), |(i, j, k)| {
            10.0 + i as f32 * 0.1 + 0.0 * j as f32 + k as f32 * 0.1
        });
        let g = angles_from_times(t.view(), d, false);
        let a = g.view().get([1, 1, 1]);
        assert_eq!((a.azimuth, a.dip, a.quality), (270.0, 135.0, 10));
        assert_eq!(g.view().get([0, 1, 1]), NULL_ANGLES);
        // 2D: times increasing with distance and depth -> toward station, up
        let g2 = angles_from_times(t.view(), d, true);
        assert_eq!(g2.packed.dim(), (1, 3, 3));
        let t2 = Array3::from_shape_fn((1, 3, 3), |(_, j, k)| {
            10.0 + j as f32 * 0.1 + k as f32 * 0.1
        });
        let g2 = angles_from_times(t2.view(), d, true);
        let a = g2.view().get([0, 1, 1]);
        assert_eq!((a.azimuth, a.dip), (1.0, 135.0));
        let t3 = Array3::from_shape_fn((1, 3, 3), |(_, j, k)| {
            10.0 - j as f32 * 0.1 + k as f32 * 0.1
        });
        let g3 = angles_from_times(t3.view(), d, true);
        assert_eq!(g3.view().get([0, 1, 1]).azimuth, -1.0);
        // flat field: undefined quality
        let flat = Array3::from_elem((3, 3, 3), 1.0f32);
        let g = angles_from_times(flat.view(), d, false);
        assert_eq!(g.view().get([1, 1, 1]).quality, 0);
        let mut bad = flat.clone();
        bad[[1, 1, 1]] = f32::NAN;
        let g = angles_from_times(bad.view(), d, false);
        assert_eq!(g.view().get([1, 1, 1]), NULL_ANGLES);
    }

    #[test]
    fn split_round_trip() {
        let t = Array3::from_shape_fn((3, 4, 4), |(i, j, k)| (i + 2 * j + 3 * k) as f32);
        let g = angles_from_times(t.view(), [1.0; 3], false);
        let (az, dip, q) = unpack_split(g.packed.view());
        assert_eq!(dip[[1, 1, 1]], g.view().get([1, 1, 1]).dip);
        // edge nodes are null: NaN
        assert!(g.view().get([0, 1, 1]).is_null());
        assert!(dip[[0, 1, 1]].is_nan() && az[[0, 1, 1]].is_nan());
        assert_eq!(q[[0, 1, 1]], 0);
        let back = pack_split(az.view(), dip.view(), q.view()).unwrap();
        assert_eq!(back.mapv(f32::to_bits), g.packed.mapv(f32::to_bits));
        assert!(pack_split(az.view(), dip.view(), q.slice(ndarray::s![..1, .., ..])).is_none());
    }
}
