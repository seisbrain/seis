//! Take-off angles from travel-time gradients (`CalcAnglesGradient`,
//! `GetGradientAngles`, `CalcAnglesQuality`, `InterpCubeAngles`,
//! `ReadTakeOffAnglesFile` in `GridLib.c`).
//!
//! Angles are kept unquantized in `f64`; the NonLinLoc packed format
//! (tenths of degrees in two 16-bit words of a float) is produced only by
//! [`pack`] when writing grid files.

use ndarray::{Array3, ArrayView3, Zip};

use crate::geometry::GridGeometry;
use crate::interp::{corners, cube_lagrange, locate_cell};

/// Angles with a quality below this value are not interpolated.
pub const ANGLE_QUALITY_CUTOFF: i64 = 5;
/// Packed-format offset between quality and dip bits.
const ANGLES_OFFSET: u32 = 16;
/// Packed azimuth word flagging a reversed 2D azimuth.
const ANGLES_DIP_REVERSE: u32 = 65535;
/// Largest azimuth not treated as a reversal flag.
const ANGLES_DIP_MAX: f64 = 360.0001;
const SMALL_DOUBLE: f64 = 1.0e-20;

/// Ray take-off direction at a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TakeOff {
    /// Azimuth (degrees clockwise from +y). For 2D grids: +1 if the ray
    /// leaves toward the station, -1 if away from it.
    pub azimuth: f64,
    /// Dip (degrees, 0 = down, 180 = up).
    pub dip: f64,
    /// Quality 0 (unusable) to 10.
    pub quality: i64,
}

impl TakeOff {
    /// True for the null angles of grid edges ([`NULL_ANGLES`]): no
    /// direction.
    pub fn is_null(&self) -> bool {
        self.azimuth > ANGLES_DIP_MAX || self.dip > 180.0
    }

    /// The angles, or NaN azimuth and dip (quality 0) for null angles.
    pub fn or_nan(self) -> TakeOff {
        if self.is_null() {
            TakeOff {
                azimuth: f64::NAN,
                dip: f64::NAN,
                quality: 0,
            }
        } else {
            self
        }
    }
}

/// Angles at grid edges (`AnglesNULL`).
pub const NULL_ANGLES: TakeOff = TakeOff {
    azimuth: 400.0,
    dip: 200.0,
    quality: 0,
};

/// Take-off angle grid: azimuth, dip and quality per node.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleGrid {
    /// Packed NonLinLoc words (see [`pack`]): azimuth and dip in tenths of
    /// a degree and the quality, 4 bytes per node as in `.angle.buf`
    /// files.
    pub packed: Array3<f32>,
}

impl AngleGrid {
    /// Angles at a node.
    pub fn get(&self, i: [usize; 3]) -> TakeOff {
        unpack(self.packed[i])
    }

    /// Borrowed view of the grid.
    pub fn view(&self) -> AngleValues<'_> {
        AngleValues::Packed(self.packed.view())
    }
}

/// Unpack every word of a packed angle grid into azimuth, dip (degrees)
/// and quality arrays; null angles become NaN (see [`TakeOff::or_nan`]).
pub fn unpack_split(packed: ArrayView3<f32>) -> (Array3<f64>, Array3<f64>, Array3<i64>) {
    let mut az = Array3::zeros(packed.dim());
    let mut dip = Array3::zeros(packed.dim());
    let mut q = Array3::zeros(packed.dim());
    Zip::from(&mut az)
        .and(&mut dip)
        .and(&mut q)
        .and(&packed)
        .for_each(|a, d, q, &p| {
            let t = unpack(p).or_nan();
            (*a, *d, *q) = (t.azimuth, t.dip, t.quality);
        });
    (az, dip, q)
}

/// Pack azimuth, dip (degrees) and quality arrays of equal shape (see
/// [`pack`]); `None` if the shapes differ.
pub fn pack_split(
    azimuth: ArrayView3<f64>,
    dip: ArrayView3<f64>,
    quality: ArrayView3<i64>,
) -> Option<Array3<f32>> {
    if azimuth.dim() != dip.dim() || dip.dim() != quality.dim() {
        return None;
    }
    let mut out = Array3::zeros(azimuth.dim());
    Zip::from(&mut out)
        .and(&azimuth)
        .and(&dip)
        .and(&quality)
        .for_each(|o, &azimuth, &dip, &quality| {
            *o = pack(TakeOff {
                azimuth,
                dip,
                quality,
            })
        });
    Some(out)
}

/// Take-off angles borrowed from the caller: packed NonLinLoc words (the
/// `.angle.buf` layout, e.g. a memory-mapped file) or separate arrays.
#[derive(Clone, Copy, Debug)]
pub enum AngleValues<'a> {
    /// Packed words (see [`unpack`]).
    Packed(ArrayView3<'a, f32>),
    /// Azimuth, dip (degrees) and quality arrays of equal shape.
    Split {
        /// Azimuth (see [`TakeOff::azimuth`]).
        azimuth: ArrayView3<'a, f64>,
        /// Dip (degrees).
        dip: ArrayView3<'a, f64>,
        /// Quality 0-10.
        quality: ArrayView3<'a, i64>,
    },
}

impl AngleValues<'_> {
    /// Shape of the grid; `None` if the split arrays differ in shape.
    pub fn shape(&self) -> Option<[usize; 3]> {
        match self {
            AngleValues::Packed(p) => Some(dim(p.dim())),
            AngleValues::Split {
                azimuth,
                dip,
                quality,
            } => (azimuth.dim() == dip.dim() && dip.dim() == quality.dim())
                .then(|| dim(azimuth.dim())),
        }
    }

    /// Angles at a node.
    pub fn get(&self, i: [usize; 3]) -> TakeOff {
        match self {
            AngleValues::Packed(p) => unpack(p[i]),
            AngleValues::Split {
                azimuth,
                dip,
                quality,
            } => TakeOff {
                azimuth: azimuth[i],
                dip: dip[i],
                quality: quality[i],
            },
        }
    }
}

fn dim(d: (usize, usize, usize)) -> [usize; 3] {
    [d.0, d.1, d.2]
}

/// Pack angles into the NonLinLoc float word (`SetTakeOffAngles`): low
/// 16 bits `quality + 16 * round(10 dip)`, high 16 bits `round(10 azimuth)`
/// or 65535 for a negative (reversed) azimuth. Values are clamped to the
/// 16-bit fields; a NaN azimuth or dip packs [`NULL_ANGLES`] (the inverse
/// of [`TakeOff::or_nan`]).
pub fn pack(a: TakeOff) -> f32 {
    let a = if a.azimuth.is_nan() || a.dip.is_nan() {
        NULL_ANGLES
    } else {
        a
    };
    let tenth = |v: f64| (0.5 + 10.0 * v).clamp(0.0, 65535.0) as u32;
    let az = if a.azimuth < 0.0 {
        ANGLES_DIP_REVERSE
    } else {
        tenth(a.azimuth)
    };
    let dip = tenth(a.dip).min((65535 - 15) / ANGLES_OFFSET);
    let lo = a.quality.clamp(0, 15) as u32 + ANGLES_OFFSET * dip;
    f32::from_bits(lo | (az << 16))
}

/// Unpack a NonLinLoc angle float word (`GetTakeOffAngles`). A reversed
/// 2D azimuth (65535) is returned as -1 and other 2D flags keep their
/// stored value (1 = toward the station).
pub fn unpack(v: f32) -> TakeOff {
    let bits = v.to_bits();
    let lo = bits & 0xFFFF;
    let hi = bits >> 16;
    TakeOff {
        azimuth: if hi == ANGLES_DIP_REVERSE {
            -1.0
        } else {
            f64::from(hi) / 10.0
        },
        dip: f64::from(lo / ANGLES_OFFSET) / 10.0,
        quality: i64::from(lo % ANGLES_OFFSET),
    }
}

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

pub(crate) use aseis_core::geo::{fold180, wrap360};

fn is_reversed(az: f64) -> bool {
    !(0.0..=ANGLES_DIP_MAX).contains(&az)
}

/// Take-off angles at `p` (`ReadAbsInterpGrid3d` on an angle grid with
/// `InterpCubeAngles`). If any corner has a quality below
/// [`ANGLE_QUALITY_CUTOFF`] the lowest corner is returned; otherwise
/// azimuth (unwrapped around the lowest corner) and dip are interpolated
/// with the lowest corner quality. For 2D grids the toward/away flag is
/// interpolated and its sign kept. Returns `None` outside the grid.
pub fn interp_angles(
    g: &GridGeometry,
    a: &AngleValues,
    p: [f64; 3],
    two_d: bool,
) -> Option<TakeOff> {
    let c = locate_cell(g, p)?;
    let base = a.get(c.lo);
    if c.at_node {
        return Some(base);
    }
    let corner = corners(&c, |i| a.get(i));
    let mut az = corner.map(|t| t.azimuth);
    let dip = corner.map(|t| t.dip);
    let qlow = corner.iter().map(|t| t.quality).min().expect("8 corners");
    if qlow < ANGLE_QUALITY_CUTOFF {
        return Some(base);
    }
    let dip = cube_lagrange(c.frac, dip);
    if two_d {
        let flags = az.map(|v| if is_reversed(v) { -1.0 } else { 1.0 });
        let f = cube_lagrange(c.frac, flags);
        return Some(TakeOff {
            azimuth: if f < 0.0 { -1.0 } else { 1.0 },
            dip,
            quality: qlow,
        });
    }
    let az_ref = az[0];
    for v in az.iter_mut() {
        let d = *v - az_ref;
        if d < -90.0 {
            *v += 360.0;
        } else if d > 90.0 {
            *v -= 360.0;
        }
    }
    let mut azi = cube_lagrange(c.frac, az);
    if azi < 0.0 {
        azi += 360.0;
    } else if azi > 360.0 {
        azi -= 360.0;
    }
    Some(TakeOff {
        azimuth: azi,
        dip,
        quality: qlow,
    })
}

/// Resolve a 2D grid's toward/away flag into a ray azimuth given the
/// azimuth from the source to the station (`ReadTakeOffAnglesFile`).
pub fn resolve_2d_azimuth(flag: f64, sta_azim: f64) -> f64 {
    if is_reversed(flag) {
        wrap360(sta_azim - 180.0)
    } else {
        sta_azim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_round_trip() {
        let a = TakeOff {
            azimuth: 123.44,
            dip: 98.76,
            quality: 9,
        };
        let u = unpack(pack(a));
        assert!((u.azimuth - 123.4).abs() < 1e-9);
        assert!((u.dip - 98.8).abs() < 1e-9);
        assert_eq!(u.quality, 9);
        let r = unpack(pack(TakeOff {
            azimuth: -1.0,
            dip: 10.0,
            quality: 3,
        }));
        assert_eq!(r.azimuth, -1.0);
        let n = unpack(pack(NULL_ANGLES));
        assert_eq!(n, NULL_ANGLES);
        // bit layout of the original union on little-endian machines
        let bits = pack(TakeOff {
            azimuth: 1.0,
            dip: 0.0,
            quality: 10,
        })
        .to_bits();
        assert_eq!(bits, 10 | (10 << 16));
    }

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
        let a = g.get([1, 1, 1]);
        assert_eq!((a.azimuth, a.dip, a.quality), (270.0, 135.0, 10));
        assert_eq!(g.get([0, 1, 1]), NULL_ANGLES);
        // 2D: times increasing with distance and depth -> toward station, up
        let g2 = angles_from_times(t.view(), d, true);
        assert_eq!(g2.packed.dim(), (1, 3, 3));
        let t2 = Array3::from_shape_fn((1, 3, 3), |(_, j, k)| {
            10.0 + j as f32 * 0.1 + k as f32 * 0.1
        });
        let g2 = angles_from_times(t2.view(), d, true);
        let a = g2.get([0, 1, 1]);
        assert_eq!((a.azimuth, a.dip), (1.0, 135.0));
        let t3 = Array3::from_shape_fn((1, 3, 3), |(_, j, k)| {
            10.0 - j as f32 * 0.1 + k as f32 * 0.1
        });
        assert_eq!(
            angles_from_times(t3.view(), d, true).get([0, 1, 1]).azimuth,
            -1.0
        );
        // flat field: undefined quality
        let flat = Array3::from_elem((3, 3, 3), 1.0f32);
        let f = angles_from_times(flat.view(), d, false).get([1, 1, 1]);
        assert_eq!(f.quality, 0);
        let mut bad = flat.clone();
        bad[[1, 1, 1]] = f32::NAN;
        assert_eq!(
            angles_from_times(bad.view(), d, false).get([1, 1, 1]),
            NULL_ANGLES
        );
    }

    #[test]
    fn split_round_trip() {
        let t = Array3::from_shape_fn((3, 4, 4), |(i, j, k)| (i + 2 * j + 3 * k) as f32);
        let g = angles_from_times(t.view(), [1.0; 3], false);
        let (az, dip, q) = unpack_split(g.packed.view());
        assert_eq!(dip[[1, 1, 1]], g.get([1, 1, 1]).dip);
        // edge nodes are null: NaN
        assert!(g.get([0, 1, 1]).is_null() && dip[[0, 1, 1]].is_nan() && az[[0, 1, 1]].is_nan());
        assert_eq!(q[[0, 1, 1]], 0);
        let back = pack_split(az.view(), dip.view(), q.view()).unwrap();
        assert_eq!(back.mapv(f32::to_bits), g.packed.mapv(f32::to_bits));
        assert!(pack_split(az.view(), dip.view(), q.slice(ndarray::s![..1, .., ..])).is_none());
    }

    #[test]
    fn interpolation_rules() {
        let geo = GridGeometry::new([2, 2, 2], [0.0; 3], [1.0; 3]).unwrap();
        struct G {
            azimuth: Array3<f64>,
            dip: Array3<f64>,
            quality: Array3<i64>,
        }
        impl G {
            fn view(&self) -> AngleValues<'_> {
                AngleValues::Split {
                    azimuth: self.azimuth.view(),
                    dip: self.dip.view(),
                    quality: self.quality.view(),
                }
            }
            fn get(&self, i: [usize; 3]) -> TakeOff {
                self.view().get(i)
            }
        }
        let mut g = G {
            azimuth: Array3::from_elem((2, 2, 2), 350.0),
            dip: Array3::from_elem((2, 2, 2), 90.0),
            quality: Array3::from_elem((2, 2, 2), 10),
        };
        g.azimuth[[1, 1, 1]] = 10.0;
        g.dip[[1, 1, 1]] = 100.0;
        let a = interp_angles(&geo, &g.view(), [1.0, 1.0, 0.999_999], false).unwrap();
        assert!(a.azimuth < 10.0 && a.azimuth > 9.9);
        let a = interp_angles(&geo, &g.view(), [0.5, 0.5, 0.5], false).unwrap();
        assert!((a.azimuth - 352.5).abs() < 1e-9);
        assert!((a.dip - 91.25).abs() < 1e-9);
        g.azimuth.fill(10.0);
        g.azimuth[[0, 0, 0]] = 350.0;
        let a = interp_angles(&geo, &g.view(), [1.0, 1.0, 0.999_999_9], false).unwrap();
        assert!((a.azimuth - 10.0).abs() < 1e-3);
        let a = interp_angles(&geo, &g.view(), [0.001, 0.0, 0.0], false).unwrap();
        assert!(a.azimuth > 350.0);
        // at node
        assert_eq!(
            interp_angles(&geo, &g.view(), [0.0; 3], false)
                .unwrap()
                .azimuth,
            350.0
        );
        // low quality corner -> lowest corner returned
        g.quality[[1, 0, 0]] = 2;
        let a = interp_angles(&geo, &g.view(), [0.5, 0.5, 0.5], false).unwrap();
        assert_eq!(a, g.get([0, 0, 0]));
        assert!(interp_angles(&geo, &g.view(), [3.0, 0.5, 0.5], false).is_none());
        // 2D flags
        g.quality.fill(10);
        g.azimuth.fill(1.0);
        g.azimuth[[0, 0, 0]] = -1.0;
        assert_eq!(
            interp_angles(&geo, &g.view(), [0.5, 0.5, 0.5], true)
                .unwrap()
                .azimuth,
            1.0
        );
        assert_eq!(
            interp_angles(&geo, &g.view(), [0.01, 0.01, 0.01], true)
                .unwrap()
                .azimuth,
            -1.0
        );
        assert_eq!(resolve_2d_azimuth(1.0, 30.0), 30.0);
        assert_eq!(resolve_2d_azimuth(-1.0, 30.0), 210.0);
        assert_eq!(resolve_2d_azimuth(400.0, 200.0), 20.0);
    }

    proptest::proptest! {
        #[test]
        fn pack_round_trip_random(az in 0.0f64..360.0, dip in 0.0f64..180.0, q in 0i64..=10) {
            let a = unpack(pack(TakeOff { azimuth: az, dip, quality: q }));
            proptest::prop_assert!((a.azimuth - az).abs() <= 0.05 + 1e-9);
            proptest::prop_assert!((a.dip - dip).abs() <= 0.05 + 1e-9);
            proptest::prop_assert_eq!(a.quality, q);
        }
    }
}
