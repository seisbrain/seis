//! Take-off angle grids: NonLinLoc's packed angle words (tenths of degrees
//! in two 16-bit words of a float, the `.angle.buf` layout) and their
//! interpolation (`InterpCubeAngles`, `ReadTakeOffAnglesFile` in
//! `GridLib.c`). Computing angles from travel times (Grid2Time's
//! `CalcAnglesGradient`) stays in NonLinLoc.

use ndarray::{Array3, ArrayView3, Zip};

use super::GridGeometry;
use super::interp::{corners, cube_lagrange, locate_cell};
use crate::geo::wrap360;

/// Angles with a quality below this value are not interpolated.
pub const ANGLE_QUALITY_CUTOFF: i64 = 5;
/// Packed-format offset between quality and dip bits.
const ANGLES_OFFSET: u32 = 16;
/// Packed azimuth word flagging a reversed 2D azimuth.
const ANGLES_DIP_REVERSE: u32 = 65535;
/// Largest azimuth not treated as a reversal flag.
const ANGLES_DIP_MAX: f64 = 360.0001;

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
    fn split_round_trip() {
        let mut g = AngleGrid {
            packed: Array3::from_elem((3, 4, 4), pack(NULL_ANGLES)),
        };
        g.packed[[1, 1, 1]] = pack(TakeOff {
            azimuth: 123.4,
            dip: 56.7,
            quality: 8,
        });
        g.packed[[1, 2, 1]] = pack(TakeOff {
            azimuth: -1.0,
            dip: 10.0,
            quality: 3,
        });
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
        // the reference corner just east of north, the others west of it
        g.azimuth.fill(350.0);
        g.azimuth[[0, 0, 0]] = 10.0;
        let a = interp_angles(&geo, &g.view(), [0.9, 0.9, 0.9], false).unwrap();
        assert!(a.azimuth > 350.0 && a.azimuth < 351.0);
        // packed words and split arrays agree; shapes
        let packed = AngleGrid {
            packed: Array3::from_shape_fn((2, 2, 2), |(i, j, k)| pack(g.get([i, j, k]))),
        };
        assert_eq!(packed.view().shape(), Some([2, 2, 2]));
        assert_eq!(g.view().shape(), Some([2, 2, 2]));
        assert_eq!(packed.view().get([0, 0, 0]), packed.get([0, 0, 0]));
        let p = interp_angles(&geo, &packed.view(), [0.9, 0.9, 0.9], false).unwrap();
        assert!((p.azimuth - a.azimuth).abs() < 0.1);
        let short = Array3::zeros((1, 2, 2));
        let mismatched = AngleValues::Split {
            azimuth: g.azimuth.view(),
            dip: g.dip.view(),
            quality: short.view(),
        };
        assert_eq!(mismatched.shape(), None);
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
