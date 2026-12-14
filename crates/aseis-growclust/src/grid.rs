//! Travel-time grids of GrowClust3D (`nllgrid.jl`): per station and phase,
//! either a 2-D grid of epicentral distance and depth (NonLinLoc `TIME2D`)
//! or a 3-D grid of projected x, y and depth (NonLinLoc `TIME`), borrowed
//! from the caller and interpolated linearly.
//!
//! Outside the grid the interpolation extrapolates linearly from the edge,
//! as GrowClust3D's `Interpolations.jl` objects with `Line()` boundary
//! conditions do (value plus gradient at the nearest grid point times the
//! offset); above the top of the grid the [`ShallowMode`] applies.

use ndarray::ArrayView3;

use crate::error::{GrowClustError, Result};

/// Largest number of nodes of one grid (about 4 GB of f64).
pub const MAX_TIME_GRID_NODES: usize = 500_000_000;

/// Smallest grid spacing (km). Finer spacings are not physical and make the
/// extrapolation gradient overflow.
pub const MIN_GRID_SPACING_KM: f64 = 1e-6;

/// Largest travel time (s) and scale of a grid: bounds that keep
/// interpolated and extrapolated times finite.
pub const MAX_GRID_TIME: f64 = 1e6;
/// Largest grid scale factor.
pub const MAX_GRID_SCALE: f64 = 1e3;
/// Largest absolute grid origin and spacing (km).
pub const MAX_GRID_EXTENT_KM: f64 = 1e6;

/// How travel times are found for sources above the top of a grid
/// (GrowClust3D's `shallowmode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShallowMode {
    /// Use the value at the top depth (`flat`, GrowClust3D's default).
    #[default]
    Flat,
    /// Fold a depth above the top back into the grid by repeated
    /// reflection at its top and bottom (`reflect`).
    Reflect,
    /// Extrapolate linearly (`linear`).
    Linear,
    /// Fail (`throw`).
    Error,
}

impl ShallowMode {
    /// The mode of a GrowClust3D name (`flat`, `reflect`, `linear`,
    /// `throw`).
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "flat" => Self::Flat,
            "reflect" => Self::Reflect,
            "linear" => Self::Linear,
            "throw" => Self::Error,
            _ => {
                return Err(GrowClustError::param(
                    "shallowmode",
                    format!("unknown mode {name:?} (flat, reflect, linear or throw)"),
                ));
            }
        })
    }
}

/// Grid values: borrowed f64 or f32 (as NonLinLoc stores them).
#[derive(Clone, Copy, Debug)]
pub enum GridValues<'a> {
    /// Double precision.
    F64(ArrayView3<'a, f64>),
    /// Single precision.
    F32(ArrayView3<'a, f32>),
}

impl GridValues<'_> {
    fn shape(&self) -> [usize; 3] {
        let s = match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        };
        [s[0], s[1], s[2]]
    }

    #[inline]
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        match self {
            Self::F64(a) => a[[i, j, k]],
            Self::F32(a) => f64::from(a[[i, j, k]]),
        }
    }
}

/// Whether a grid is indexed by distance from the station or by position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridKind {
    /// Axes (1, distance, depth): a 1-D model (NonLinLoc `TIME2D`). The
    /// first axis has length 1 and the distance is measured from the
    /// station's projected position.
    Distance,
    /// Axes (x, y, depth) in the projected, rotated frame (NonLinLoc
    /// `TIME`).
    Volume,
}

/// One travel-time grid: values `values[i, j, k]` at `origin + (i, j, k) *
/// spacing` (km), times `scale` (e.g. Vp/Vs to use a P grid for S, as
/// GrowClust3D does when the S grid is missing).
#[derive(Clone, Copy, Debug)]
pub struct TravelTimeGrid<'a> {
    /// Travel times (s).
    pub values: GridValues<'a>,
    /// How the grid is indexed.
    pub kind: GridKind,
    /// Position of the first node (km): x, y and depth, or (ignored),
    /// distance and depth.
    pub origin: [f64; 3],
    /// Node spacing (km) along each axis.
    pub spacing: [f64; 3],
    /// Factor applied to every value.
    pub scale: f64,
}

/// Position of `u` on an axis: the lower node of the cell used, the
/// fractional position in it, and the distance beyond the axis ends
/// (negative below, positive above; 0 inside) for linear extrapolation.
#[derive(Clone, Copy)]
struct Axis {
    i: usize,
    t: f64,
    beyond: f64,
    single: bool,
}

/// `y` folded into [`l`, `u`] by repeated reflection at both ends (the
/// `Reflect()` extrapolation of `Interpolations.jl`, `reflect`).
pub(crate) fn reflect(y: f64, l: f64, u: f64) -> f64 {
    if u <= l {
        return l;
    }
    let yr = (y - l).rem_euclid(2.0 * (u - l)) + l;
    if yr > u { 2.0 * u - yr } else { yr }
}

fn axis(u: f64, origin: f64, step: f64, n: usize) -> Axis {
    let top = (n - 1) as f64;
    let s = (u - origin) / step;
    let c = s.clamp(0.0, top);
    if n == 1 {
        return Axis {
            i: 0,
            t: 0.0,
            beyond: 0.0,
            single: true,
        };
    }
    let i = (c.floor() as usize).min(n - 2);
    Axis {
        i,
        t: c - i as f64,
        beyond: (s - c) * step,
        single: false,
    }
}

impl TravelTimeGrid<'_> {
    /// Check the geometry and values: positive finite spacing, finite
    /// origin and scale, at least one node, finite values, and for
    /// [`GridKind::Distance`] a first axis of length 1.
    pub fn validate(&self) -> Result<()> {
        let bad = |why: String| Err(GrowClustError::param("grid", why));
        let shape = self.values.shape();
        let nodes = shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n));
        if nodes.is_none_or(|n| n == 0 || n > MAX_TIME_GRID_NODES) {
            return bad(format!(
                "shape {shape:?} must have between 1 and {MAX_TIME_GRID_NODES} nodes"
            ));
        }
        if self.kind == GridKind::Distance && shape[0] != 1 {
            return bad(format!(
                "a distance grid has shape (1, n_distance, n_depth), got {shape:?}"
            ));
        }
        if !self
            .spacing
            .iter()
            .all(|s| (MIN_GRID_SPACING_KM..=MAX_GRID_EXTENT_KM).contains(s))
        {
            return bad(format!(
                "spacing {:?} must be within [{MIN_GRID_SPACING_KM}, {MAX_GRID_EXTENT_KM}] km",
                self.spacing
            ));
        }
        if !self.origin.iter().all(|o| o.abs() <= MAX_GRID_EXTENT_KM) {
            return bad(format!(
                "origin {:?} must be finite and within {MAX_GRID_EXTENT_KM} km of zero",
                self.origin
            ));
        }
        if !(self.scale > 0.0 && self.scale <= MAX_GRID_SCALE) {
            return bad(format!("scale must be in (0, {MAX_GRID_SCALE}]"));
        }
        let ok = |v: f64| v.is_finite() && v.abs() <= MAX_GRID_TIME;
        let finite = match self.values {
            GridValues::F64(a) => a.iter().all(|&v| ok(v)),
            GridValues::F32(a) => a.iter().all(|&v| ok(f64::from(v))),
        };
        if !finite {
            return bad(format!(
                "travel times must be finite and at most {MAX_GRID_TIME} s"
            ));
        }
        Ok(())
    }

    /// Travel time (s) to a source at projected position (`x`, `y`) and
    /// `depth` (km) from a station at (`sx`, `sy`); `None` above the grid
    /// with [`ShallowMode::Error`] or for non-finite positions.
    pub fn time(
        &self,
        x: f64,
        y: f64,
        depth: f64,
        sx: f64,
        sy: f64,
        shallow: ShallowMode,
    ) -> Option<f64> {
        let n2 = self.values.shape()[2];
        let (u0, u1) = match self.kind {
            GridKind::Distance => (self.origin[0], (x - sx).hypot(y - sy)),
            GridKind::Volume => (x, y),
        };
        if !(u0.is_finite() && u1.is_finite() && depth.is_finite()) {
            return None;
        }
        let z0 = self.origin[2];
        let (zq, flat) = if depth < z0 {
            match shallow {
                ShallowMode::Flat => (z0, true),
                ShallowMode::Reflect => {
                    let bottom = z0 + self.spacing[2] * (n2 - 1) as f64;
                    (reflect(depth, z0, bottom), false)
                }
                ShallowMode::Linear => (depth, false),
                ShallowMode::Error => return None,
            }
        } else {
            (depth, false)
        };
        let u = [u0, u1, zq];
        // Inside the grid every `beyond` of `interpolate` is +0.0 and the
        // gradient is finite, so its extrapolation adds signed zeros to the
        // interpolated value, which leaves it unchanged (that value is never
        // -0.0: its sum starts at +0.0).
        let inside = match self.values {
            GridValues::F64(a) => a.as_slice().and_then(|v| self.inside(v, u)),
            GridValues::F32(a) => a.as_slice().and_then(|v| self.inside(v, u)),
        };
        Some(inside.unwrap_or_else(|| self.interpolate(u, flat)) * self.scale)
    }

    /// The interpolated (and, outside the grid, extrapolated) value at grid
    /// coordinates `u`, without extrapolation in depth if `flat`.
    fn interpolate(&self, u: [f64; 3], flat: bool) -> f64 {
        let [n0, n1, n2] = self.values.shape();
        let a = [
            axis(u[0], self.origin[0], self.spacing[0], n0),
            axis(u[1], self.origin[1], self.spacing[1], n1),
            axis(u[2], self.origin[2], self.spacing[2], n2),
        ];
        // Value and gradient of the multilinear interpolant at the nearest
        // point of the grid, then linear extrapolation beyond it.
        let mut value = 0.0;
        let mut grad = [0.0; 3];
        for c in 0..8usize {
            let bit = |d: usize| (c >> d) & 1;
            if (0..3).any(|d| a[d].single && bit(d) == 1) {
                continue;
            }
            let v = self
                .values
                .at(a[0].i + bit(0), a[1].i + bit(1), a[2].i + bit(2));
            let w = |d: usize| if bit(d) == 1 { a[d].t } else { 1.0 - a[d].t };
            let dw = |d: usize| if bit(d) == 1 { 1.0 } else { -1.0 };
            value += v * w(0) * w(1) * w(2);
            for d in 0..3 {
                if !a[d].single {
                    let others: f64 = (0..3).filter(|&e| e != d).map(w).product();
                    grad[d] += v * dw(d) * others / self.spacing[d];
                }
            }
        }
        let mut t = value;
        for d in 0..3 {
            if !(d == 2 && flat) {
                t += grad[d] * a[d].beyond;
            }
        }
        t
    }

    /// The multilinear interpolant at grid coordinates `u` if `u` is inside
    /// the grid, computed exactly as `interpolate` computes `value`; `v`
    /// holds the values in standard (C) order.
    #[inline]
    fn inside<T: Copy + Into<f64>>(&self, v: &[T], u: [f64; 3]) -> Option<f64> {
        let n = self.values.shape();
        let mut i = [0usize; 3];
        let mut t = [0.0f64; 3];
        let mut single = [false; 3];
        for d in 0..3 {
            if n[d] == 1 {
                single[d] = true;
                continue;
            }
            let s = (u[d] - self.origin[d]) / self.spacing[d];
            if !(s >= 0.0 && s <= (n[d] - 1) as f64) {
                return None;
            }
            // s >= 0: truncation is the floor of `axis`.
            i[d] = (s as usize).min(n[d] - 2);
            t[d] = s - i[d] as f64;
        }
        let (s1, s0) = (n[2], n[1] * n[2]);
        let base = i[0] * s0 + i[1] * s1 + i[2];
        // Weights of the lower and upper node on each axis (`w` of
        // `interpolate`).
        let w = |d: usize| [1.0 - t[d], t[d]];
        let (w0, w1, w2) = (w(0), w(1), w(2));
        // Corners in the order of `interpolate` (axis 0 fastest), skipping the
        // upper node of single-node axes.
        let (m0, m1, m2) = (
            usize::from(!single[0]),
            usize::from(!single[1]),
            usize::from(!single[2]),
        );
        let mut value = 0.0;
        for b2 in 0..=m2 {
            for b1 in 0..=m1 {
                for b0 in 0..=m0 {
                    let x: f64 = v[base + b0 * s0 + b1 * s1 + b2].into();
                    value += x * w0[b0] * w1[b1] * w2[b2];
                }
            }
        }
        Some(value)
    }
}

/// A NonLinLoc grid header (`*.hdr`, `read_nll_head`).
#[derive(Clone, Debug, PartialEq)]
pub struct NllHeader {
    /// Number of nodes along x, y, z.
    pub n: [usize; 3],
    /// Position of the first node (km).
    pub origin: [f64; 3],
    /// Node spacing (km).
    pub spacing: [f64; 3],
    /// Grid type (`TIME`, `TIME2D`, ...).
    pub grid_type: String,
    /// Data type (`FLOAT`, `DOUBLE`).
    pub data_type: String,
    /// Station name and position (km), if given.
    pub station: Option<(String, [f64; 3])>,
    /// The `TRANSFORM` line, if given.
    pub transform: Option<NllTransform>,
}

/// The `TRANSFORM` line of a NonLinLoc header.
#[derive(Clone, Debug, PartialEq)]
pub struct NllTransform {
    /// NonLinLoc projection name (`TRANS_MERC`, `LAMBERT`, `SIMPLE`, ...).
    pub projection: String,
    /// NonLinLoc ellipsoid name (`WGS-84`, ...), if the projection has one.
    pub ellipsoid: Option<String>,
    /// Origin latitude and longitude (degrees).
    pub lat0: f64,
    /// Origin longitude (degrees).
    pub lon0: f64,
    /// Rotation angle (degrees).
    pub rotation: f64,
    /// Standard parallels (`LAMBERT` only).
    pub parallels: Option<(f64, f64)>,
    /// False easting (km) added to x (`TRANS_MERC` with `UseFalseEasting
    /// 1`; else 0).
    pub false_easting_km: f64,
    /// Scale factor on the central meridian (`TRANS_MERC` `ScaleFactor`;
    /// else 1).
    pub scale_factor: f64,
}

/// Parse a NonLinLoc grid header: the geometry line, then optionally a
/// station line and a `TRANS`/`TRANSFORM` line (`NONE`, `SIMPLE`, `SDC`,
/// `LAMBERT`, `TRANS_MERC`, `AZIMUTHAL_EQUIDIST`).
pub fn parse_nll_header(text: &str, path: &str) -> Result<NllHeader> {
    let bad = |ln: usize, why: &str| GrowClustError::parse(path, ln, why.to_string());
    let mut head: Option<NllHeader> = None;
    for (n, line) in text.lines().enumerate() {
        let ln = n + 1;
        let v: Vec<&str> = line.split_whitespace().collect();
        if v.is_empty() {
            continue;
        }
        let real = |k: usize, what: &str| -> Result<f64> {
            v.get(k)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite())
                .ok_or_else(|| bad(ln, &format!("expected a number for {what}")))
        };
        // The number after the optional `key` (NonLinLoc's later TRANS_MERC
        // fields), or `default` without it.
        let keyed = |key: &str, default: f64| -> Result<f64> {
            match v.iter().position(|w| *w == key) {
                Some(k) => real(k + 1, key),
                None => Ok(default),
            }
        };
        let Some(h) = head.as_mut() else {
            if v.len() < 11 {
                return Err(bad(ln, "expected nx ny nz x0 y0 z0 dx dy dz type datatype"));
            }
            let int = |k: usize| -> Result<usize> {
                v[k].parse::<usize>()
                    .map_err(|_| bad(ln, "grid sizes must be non-negative integers"))
            };
            head = Some(NllHeader {
                n: [int(0)?, int(1)?, int(2)?],
                origin: [real(3, "x0")?, real(4, "y0")?, real(5, "z0")?],
                spacing: [real(6, "dx")?, real(7, "dy")?, real(8, "dz")?],
                grid_type: v[9].to_string(),
                data_type: v[10].to_string(),
                station: None,
                transform: None,
            });
            continue;
        };
        if v[0] == "TRANS" || v[0] == "TRANSFORM" {
            let proj = v.get(1).ok_or_else(|| bad(ln, "missing projection"))?;
            let t = match *proj {
                "NONE" => continue,
                "SIMPLE" | "SDC" => NllTransform {
                    projection: proj.to_string(),
                    ellipsoid: None,
                    lat0: real(3, "LatOrig")?,
                    lon0: real(5, "LongOrig")?,
                    rotation: real(7, "RotCW")?,
                    parallels: None,
                    false_easting_km: 0.0,
                    scale_factor: 1.0,
                },
                "LAMBERT" => NllTransform {
                    projection: proj.to_string(),
                    ellipsoid: v.get(3).map(|s| s.to_string()),
                    lat0: real(5, "LatOrig")?,
                    lon0: real(7, "LongOrig")?,
                    parallels: Some((real(9, "FirstStdParal")?, real(11, "SecondStdParal")?)),
                    rotation: real(13, "RotCW")?,
                    false_easting_km: 0.0,
                    scale_factor: 1.0,
                },
                "TRANS_MERC" | "AZIMUTHAL_EQUIDIST" => {
                    // NonLinLoc's defaults (GridLib.c): no false easting,
                    // 500 km when enabled, scale 1.
                    let use_fe = keyed("UseFalseEasting", 0.0)? != 0.0;
                    NllTransform {
                        projection: proj.to_string(),
                        ellipsoid: v.get(3).map(|s| s.to_string()),
                        lat0: real(5, "LatOrig")?,
                        lon0: real(7, "LongOrig")?,
                        rotation: real(9, "RotCW")?,
                        parallels: None,
                        false_easting_km: if use_fe {
                            keyed("FalseEasting", 500_000.0)? / 1000.0
                        } else {
                            0.0
                        },
                        scale_factor: keyed("ScaleFactor", 1.0)?,
                    }
                }
                other => return Err(bad(ln, &format!("unknown projection {other}"))),
            };
            h.transform = Some(t);
        } else {
            h.station = Some((
                v[0].to_string(),
                [
                    real(1, "station x")?,
                    real(2, "station y")?,
                    real(3, "station z")?,
                ],
            ));
        }
    }
    head.ok_or_else(|| bad(0, "empty header"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;
    use proptest::prelude::*;

    fn linear(shape: (usize, usize, usize)) -> Array3<f64> {
        Array3::from_shape_fn(shape, |(i, j, k)| {
            1.0 + 2.0 * i as f64 + 3.0 * j as f64 + 0.5 * k as f64
        })
    }

    fn grid(values: GridValues<'_>, kind: GridKind) -> TravelTimeGrid<'_> {
        TravelTimeGrid {
            values,
            kind,
            origin: [-1.0, 0.0, 0.0],
            spacing: [1.0, 2.0, 0.5],
            scale: 1.0,
        }
    }

    proptest! {
        /// The interior fast path returns the bits of the general path, for
        /// spacings and origins that are not powers of two, any station,
        /// every shallow mode and one to four nodes per axis.
        #[test]
        fn inside_fast_path_is_bit_identical(
            n in (1usize..4, 1usize..4, 1usize..5),
            values in prop::collection::vec(
                prop_oneof![-3.0..3.0f64, Just(0.0), Just(-0.0)],
                36,
            ),
            dyadic in any::<bool>(),
            origin in (-2.0..2.0f64, -2.0..2.0f64, -1.0..1.0f64),
            p in (-0.4..1.4f64, -0.4..1.4f64, -0.4..1.4f64),
            node in any::<bool>(),
            single in any::<bool>(),
            station in (-1.5..1.5f64, -1.5..1.5f64),
            mode in 0usize..4,
            scale in 0.5..2.0f64,
        ) {
            let shape = (n.0, n.1, n.2);
            let a = Array3::from_shape_fn(shape, |(i, j, k)| values[(i * 12 + j * 3 + k) % 36]);
            let a32 = a.mapv(|v| v as f32);
            let (origin, spacing) = if dyadic {
                ([-1.0, 0.0, 0.0], [1.0, 2.0, 0.5])
            } else {
                ([origin.0, origin.1, origin.2], [1.1, 2.3, 0.7])
            };
            // Points as fractions of the grid's extent (a little beyond it),
            // rounded to nodes (exact grid coordinates) or not.
            let at = |d: usize, f: f64| {
                let m = (shape_of(shape)[d].max(2) - 1) as f64;
                let k = if node { (f * m).round() } else { f * m };
                origin[d] + k * spacing[d]
            };
            let (x, y, z) = (at(0, p.0), at(1, p.1), at(2, p.2));
            let (sx, sy) = station;
            let shallow = [
                ShallowMode::Flat,
                ShallowMode::Reflect,
                ShallowMode::Linear,
                ShallowMode::Error,
            ][mode];
            for values in [GridValues::F64(a.view()), GridValues::F32(a32.view())] {
                if single && n.0 != 1 {
                    continue;
                }
                let g = TravelTimeGrid {
                    values,
                    kind: if single { GridKind::Distance } else { GridKind::Volume },
                    origin,
                    spacing,
                    scale,
                };
                let u0 = if single { origin[0] } else { x };
                let u1 = if single { (x - sx).hypot(y - sy) } else { y };
                // The general path, as `time` chooses its depth.
                let z0 = origin[2];
                let general = if z < z0 {
                    match shallow {
                        ShallowMode::Flat => Some(g.interpolate([u0, u1, z0], true)),
                        ShallowMode::Reflect => {
                            let bottom = z0 + spacing[2] * (n.2 - 1) as f64;
                            Some(g.interpolate([u0, u1, reflect(z, z0, bottom)], false))
                        }
                        ShallowMode::Linear => Some(g.interpolate([u0, u1, z], false)),
                        ShallowMode::Error => None,
                    }
                } else {
                    Some(g.interpolate([u0, u1, z], false))
                }
                .map(|t| t * scale);
                let fast = g.time(x, y, z, sx, sy, shallow);
                prop_assert_eq!(fast.map(f64::to_bits), general.map(f64::to_bits));
            }
        }
    }

    fn shape_of(s: (usize, usize, usize)) -> [usize; 3] {
        [s.0, s.1, s.2]
    }

    #[test]
    fn trilinear_reproduces_linear_fields_everywhere() {
        let a = linear((3, 4, 5));
        let g = grid(GridValues::F64(a.view()), GridKind::Volume);
        g.validate().unwrap();
        // f = 1 + 2 (x + 1) + 1.5 y + depth: exact inside and, by linear
        // extrapolation, outside (except above the top with Flat).
        let f = |x: f64, y: f64, z: f64| 1.0 + 2.0 * (x + 1.0) + 1.5 * y + z;
        for (x, y, z) in [
            (0.3, 1.7, 0.9),
            (-3.0, 9.0, 2.5),
            (5.0, -2.0, 7.0),
            (1.0, 6.0, 2.0),
        ] {
            let t = g.time(x, y, z, 0.0, 0.0, ShallowMode::Flat).unwrap();
            assert!((t - f(x, y, z)).abs() < 1e-12, "{x} {y} {z}: {t}");
        }
        // Above the top: flat, reflected, linear, error.
        let t = |m| g.time(0.0, 2.0, -0.6, 0.0, 0.0, m);
        assert!((t(ShallowMode::Flat).unwrap() - f(0.0, 2.0, 0.0)).abs() < 1e-12);
        assert!((t(ShallowMode::Reflect).unwrap() - f(0.0, 2.0, 0.6)).abs() < 1e-12);
        assert!((t(ShallowMode::Linear).unwrap() - f(0.0, 2.0, -0.6)).abs() < 1e-12);
        assert_eq!(t(ShallowMode::Error), None);
        assert_eq!(
            g.time(f64::NAN, 0.0, 1.0, 0.0, 0.0, ShallowMode::Flat),
            None
        );
    }

    #[test]
    fn extrapolation_uses_the_gradient_at_the_nearest_point() {
        // f = x * y on the unit square: outside in both x and y the value
        // is f(1,1) + gradient . offset = 1 + 1 + 1 = 3 at (2, 2), not 4.
        let a = Array3::from_shape_fn((2, 2, 1), |(i, j, _)| (i * j) as f64);
        let g = TravelTimeGrid {
            values: GridValues::F64(a.view()),
            kind: GridKind::Volume,
            origin: [0.0; 3],
            spacing: [1.0; 3],
            scale: 2.0,
        };
        assert_eq!(
            g.time(2.0, 2.0, 0.0, 0.0, 0.0, ShallowMode::Flat),
            Some(6.0)
        );
        assert_eq!(
            g.time(0.5, 0.5, 3.0, 0.0, 0.0, ShallowMode::Flat),
            Some(0.5)
        );
    }

    #[test]
    fn reflect_folds_repeatedly() {
        // Interpolations.jl `reflect(y, l, u)` on [0, 1].
        for (y, r) in [
            (-0.25, 0.25),
            (-1.0, 1.0),
            (-1.25, 0.75),
            (-3.0, 1.0),
            (-3.5, 0.5),
            (2.5, 0.5),
            (0.4, 0.4),
        ] {
            assert!((reflect(y, 0.0, 1.0) - r).abs() < 1e-12, "{y}");
        }
        assert_eq!(reflect(-2.0, 3.0, 3.0), 3.0);
        // T = depth on a 0-1 km grid: a source at -3 km gets 1 s, not 3 s.
        let a = Array3::from_shape_fn((1, 1, 2), |(_, _, k)| k as f64);
        let g = TravelTimeGrid {
            values: GridValues::F64(a.view()),
            kind: GridKind::Volume,
            origin: [0.0; 3],
            spacing: [1.0; 3],
            scale: 1.0,
        };
        let t = |z| g.time(0.0, 0.0, z, 0.0, 0.0, ShallowMode::Reflect).unwrap();
        assert!((t(-3.0) - 1.0).abs() < 1e-12);
        assert!((t(-0.3) - 0.3).abs() < 1e-12);
        // Below the bottom: linear extrapolation, not reflection.
        assert!((t(2.5) - 2.5).abs() < 1e-12);
        // A single depth node.
        let one = Array3::from_elem((1, 1, 1), 4.0);
        let g1 = TravelTimeGrid {
            values: GridValues::F64(one.view()),
            ..g
        };
        assert_eq!(
            g1.time(0.0, 0.0, -5.0, 0.0, 0.0, ShallowMode::Reflect),
            Some(4.0)
        );
    }

    #[test]
    fn distance_grids_and_f32() {
        let a = Array3::from_shape_fn((1, 11, 6), |(_, j, k)| (j as f64).hypot(k as f64) as f32);
        let g = TravelTimeGrid {
            values: GridValues::F32(a.view()),
            kind: GridKind::Distance,
            origin: [0.0; 3],
            spacing: [1.0; 3],
            scale: 1.0,
        };
        g.validate().unwrap();
        // 3-4-5: station at (1, 1), source at (4, 5) and depth 0.
        let t = g.time(4.0, 5.0, 0.0, 1.0, 1.0, ShallowMode::Flat).unwrap();
        assert!((t - 5.0).abs() < 1e-6);
        let mut bad = g;
        bad.kind = GridKind::Distance;
        let b = Array3::<f32>::zeros((2, 2, 2));
        bad.values = GridValues::F32(b.view());
        assert!(bad.validate().is_err());
    }

    #[test]
    fn validation() {
        let a = linear((2, 2, 2));
        let ok = grid(GridValues::F64(a.view()), GridKind::Volume);
        let mut g = ok;
        g.spacing[1] = 0.0;
        assert!(g.validate().is_err());
        let mut g = ok;
        g.origin[0] = f64::NAN;
        assert!(g.validate().is_err());
        for scale in [f64::INFINITY, f64::NAN, 0.0, -1.0, 2e3] {
            let mut g = ok;
            g.scale = scale;
            assert!(g.validate().is_err(), "{scale}");
        }
        // A tiny spacing would make the extrapolation gradient overflow.
        for (k, v) in [(2, 1e-300), (0, 2e6), (1, f64::NAN)] {
            let mut g = ok;
            g.spacing[k] = v;
            assert!(g.validate().is_err(), "{v}");
        }
        let mut g = ok;
        g.origin[2] = -f64::MAX;
        assert!(g.validate().is_err());
        let mut big = linear((2, 2, 2));
        big[[0, 0, 0]] = 2e6;
        assert!(
            grid(GridValues::F64(big.view()), GridKind::Volume)
                .validate()
                .is_err()
        );
        let e = Array3::<f64>::zeros((0, 2, 2));
        assert!(
            grid(GridValues::F64(e.view()), GridKind::Volume)
                .validate()
                .is_err()
        );
        let mut n = linear((2, 2, 2));
        n[[1, 1, 1]] = f64::NAN;
        assert!(
            grid(GridValues::F64(n.view()), GridKind::Volume)
                .validate()
                .is_err()
        );
        let mut n32 = Array3::<f32>::zeros((2, 2, 2));
        n32[[0, 1, 1]] = f32::INFINITY;
        assert!(
            grid(GridValues::F32(n32.view()), GridKind::Volume)
                .validate()
                .is_err()
        );
        assert_eq!(
            ShallowMode::from_name("reflect").unwrap(),
            ShallowMode::Reflect
        );
        assert!(ShallowMode::from_name("up").is_err());
    }

    #[test]
    fn nll_headers() {
        let text = "1 101 41  0.0 0.0 -2.0  1.0 1.0 0.5 TIME2D FLOAT\n\
                    BAB -3.21 4.5 -1.2\n\
                    TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 39.665  LongOrig -119.69  RotCW 0.0\n";
        let h = parse_nll_header(text, "h").unwrap();
        assert_eq!(h.n, [1, 101, 41]);
        assert_eq!(h.origin, [0.0, 0.0, -2.0]);
        assert_eq!(h.grid_type, "TIME2D");
        assert_eq!(h.station.as_ref().unwrap().0, "BAB");
        let t = h.transform.unwrap();
        assert_eq!((t.lat0, t.lon0, t.rotation), (39.665, -119.69, 0.0));
        assert_eq!(t.ellipsoid.as_deref(), Some("WGS-84"));
        let lam = "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS LAMBERT RefEllipsoid Clarke-1880 LatOrig 30 LongOrig 10 FirstStdParal 20 SecondStdParal 40 RotCW 5\n";
        let t = parse_nll_header(lam, "h").unwrap().transform.unwrap();
        assert_eq!((t.parallels, t.rotation), (Some((20.0, 40.0)), 5.0));
        let simple = "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS SIMPLE LatOrig 30 LongOrig 10 RotCW 5\n";
        assert_eq!(
            parse_nll_header(simple, "h")
                .unwrap()
                .transform
                .unwrap()
                .ellipsoid,
            None
        );
        assert_eq!((t.false_easting_km, t.scale_factor), (0.0, 1.0));
        // NonLinLoc's later TRANS_MERC fields (GridLib.c).
        let utm = "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANSFORM  TRANS_MERC RefEllipsoid WGS-84  \
                   LatOrig 0.0  LongOrig -117.0  RotCW 0.0  UseFalseEasting 1  \
                   FalseEasting 500000  ScaleFactor 0.9996\n";
        let t = parse_nll_header(utm, "h").unwrap().transform.unwrap();
        assert_eq!((t.false_easting_km, t.scale_factor), (500.0, 0.9996));
        let off = utm.replace("UseFalseEasting 1", "UseFalseEasting 0");
        let t = parse_nll_header(&off, "h").unwrap().transform.unwrap();
        assert_eq!((t.false_easting_km, t.scale_factor), (0.0, 0.9996));
        let default = utm.replace("  FalseEasting 500000  ScaleFactor 0.9996", "");
        let t = parse_nll_header(&default, "h").unwrap().transform.unwrap();
        assert_eq!((t.false_easting_km, t.scale_factor), (500.0, 1.0));
        assert!(parse_nll_header(&utm.replace("0.9996", "x"), "h").is_err());
        let none = "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS NONE\n";
        assert_eq!(parse_nll_header(none, "h").unwrap().transform, None);
        for bad in [
            "",
            "2 2 2 0 0 0 1 1 1 TIME\n",
            "-2 2 2 0 0 0 1 1 1 TIME FLOAT\n",
            "2 2 2 0 0 nan 1 1 1 TIME FLOAT\n",
            "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS\n",
            "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS MOLLWEIDE\n",
            "2 2 2 0 0 0 1 1 1 TIME FLOAT\nTRANS SIMPLE LatOrig x\n",
            "2 2 2 0 0 0 1 1 1 TIME FLOAT\nSTA 1 2\n",
        ] {
            assert!(parse_nll_header(bad, "h").is_err(), "{bad:?}");
        }
    }
}
