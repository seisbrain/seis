//! Crust (velocity) models.
//!
//! | Hypoinverse command | Rust type |
//! |---|---|
//! | CRH (homogeneous layers) | [`LayeredModel`] |
//! | CRT (travel-time table) | [`TravelTimeTable`] |
//! | CRL (linear gradient half space) | [`LinearGradient`] |
//! | CRV (gradient layer over a half space) | [`GradientOverHalfspace`] |
//! | SAL / POS / PSM (S travel times) | [`SModel`] |

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::{HypoError, bad_model};
use crate::input::MAX_DELAY;
use seis_check::require;
use seis_core::units::in_m;
use std::sync::Arc;

/// 1 mm (km): differences of depths are compared with that much to spare,
/// so that the outcome does not depend on how they round.
pub(crate) const MM: f64 = 1e-6;

/// Homogeneous layers over a half space (CRH). Stations are on the model
/// surface; depths are below the surface. Layers whose depths are below sea
/// level ([`LayeredModel::below_sea_level`]) are cut at each event's depth
/// datum, their surface there, before an event is located in them.
#[derive(Debug, Clone, PartialEq)]
pub struct LayeredModel {
    pub(crate) velocity: Vec<f64>,
    pub(crate) top: Vec<f64>,
    pub(crate) thickness: Vec<f64>,
    pub(crate) vsq: Vec<f64>,
    /// The layer tops below sea level (km), where they are known.
    sea_level: Option<Vec<f64>>,
}

impl LayeredModel {
    /// Build a model from layer velocities (km/s) and the depths (km) of the
    /// layer tops. The first top must be 0, tops must increase and
    /// velocities must not decrease with depth. Adjacent layers with equal
    /// velocity are merged into one layer.
    pub fn new(velocity: ArrayView1<f64>, top: ArrayView1<f64>) -> Result<Self, HypoError> {
        if velocity.len() > MAX_TABLE_POINTS {
            return Err(bad_model(format!("more than {MAX_TABLE_POINTS} layers")));
        }
        if velocity.is_empty() || velocity.len() != top.len() {
            return Err(bad_model(
                "a layered model needs equal, non-zero numbers of velocities and tops",
            ));
        }
        if velocity
            .iter()
            .any(|v| !(v.is_finite() && *v >= MIN_VELOCITY))
        {
            return Err(bad_model(format!(
                "layer velocities must be finite and at least {} m/s ({MIN_VELOCITY} km/s in a \
                 CRH file)",
                in_m(MIN_VELOCITY)
            )));
        }
        if top.iter().any(|z| !z.is_finite()) || top[0] != 0.0 {
            return Err(bad_model("layer tops must be finite and start at 0"));
        }
        let mut vel = vec![velocity[0]];
        let mut tops = vec![0.0];
        for i in 1..velocity.len() {
            if top[i] <= top[i - 1] {
                return Err(bad_model("layer tops must increase with depth"));
            }
            if velocity[i] < velocity[i - 1] {
                return Err(bad_model("layer velocities must not decrease with depth"));
            }
            if velocity[i] > velocity[i - 1] {
                vel.push(velocity[i]);
                tops.push(top[i]);
            }
        }
        let n = vel.len();
        let mut thickness: Vec<f64> = (0..n - 1).map(|i| tops[i + 1] - tops[i]).collect();
        thickness.push(999.0);
        let vsq = vel.iter().map(|v| v * v).collect();
        Ok(Self {
            velocity: vel,
            top: tops,
            thickness,
            vsq,
            sea_level: None,
        })
    }

    /// Build a model from layer velocities (km/s) and the depths of the
    /// layer tops in km below sea level, which start anywhere.
    pub fn below_sea_level(
        velocity: ArrayView1<f64>,
        depth: ArrayView1<f64>,
    ) -> Result<Self, HypoError> {
        let first = depth.first().copied().unwrap_or(0.0);
        let mut model = Self::new(velocity, depth.mapv(|z| z - first).view())?;
        // (of adjacent layers of one velocity the first alone, as in `new`)
        let kept = (0..velocity.len()).filter(|&i| i == 0 || velocity[i] > velocity[i - 1]);
        model.sea_level = Some(kept.map(|i| depth[i]).collect());
        Ok(model)
    }

    /// The layers of a model below sea level from `datum` (km above sea
    /// level) down: what lies above it is cut off, and a model that starts
    /// below it has its first layer extended up to it. A model whose depths
    /// are below its surface stays as it is.
    fn cut(&self, datum: f64) -> Self {
        let Some(sea_level) = &self.sea_level else {
            return self.clone();
        };
        let tops: Vec<f64> = sea_level.iter().map(|z| z + datum).collect();
        // The layers with some thickness below the surface, to which the first
        // reaches up. (One of 1 mm at most can be a layer above it, rounded.)
        let from = |i: usize| if i == 0 { 0.0 } else { tops[i].max(0.0) };
        let kept = |&i: &usize| tops.get(i + 1).is_none_or(|&next| next > from(i) + MM);
        let kept: Vec<usize> = (0..tops.len()).filter(kept).collect();
        let velocity: Array1<f64> = kept.iter().map(|&i| self.velocity[i]).collect();
        let mut top: Array1<f64> = kept.iter().map(|&i| tops[i]).collect();
        top[0] = 0.0;
        Self::new(velocity.view(), top.view()).expect("layers of a valid model")
    }

    /// Layer velocities (km/s) after merging equal adjacent layers.
    pub fn velocity(&self) -> &[f64] {
        &self.velocity
    }

    /// Depths of the layer tops (km) after merging equal adjacent layers.
    pub fn top(&self) -> &[f64] {
        &self.top
    }
}

/// Linear velocity increase with depth in a half space (CRL).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearGradient {
    /// Reference (maximum) elevation above sea level in km. Earthquakes are
    /// kept below it; velocities and the ray computation are referred to it.
    pub reference_elevation: f64,
    /// Velocity at the reference elevation (km/s).
    pub velocity: f64,
    /// Velocity gradient (1/s).
    pub gradient: f64,
    /// Place stations at their elevations (else at sea level, as
    /// `hylin.for` does with `STZ=ELEVMX`).
    pub use_station_elevation: bool,
}

/// A linear-gradient layer over a homogeneous half space (CRV).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientOverHalfspace {
    /// Velocity at sea level (km/s).
    pub sea_level_velocity: f64,
    /// Velocity gradient of the layer (1/s).
    pub gradient: f64,
    /// Depth below sea level of the half space top (km).
    pub thickness: f64,
    /// Half space velocity (km/s).
    pub halfspace_velocity: f64,
    /// Reference (maximum) elevation above sea level in km.
    pub reference_elevation: f64,
    /// Place stations at their elevations (else at sea level).
    pub use_station_elevation: bool,
}

/// Slowest allowed model velocity (km/s): layer velocities and the top
/// velocities of gradient models. The original accepts any velocity it can
/// read (at least 0.01 km/s in a CRH file); far slower ones overflow travel
/// times and residuals.
pub const MIN_VELOCITY: f64 = 0.001;

/// Largest number of times of a [`TravelTimeTable`] (depths times
/// distances): 40 MB of 32-bit times.
pub const MAX_TABLE_ELEMENTS: usize = 10_000_000;

/// Largest allowed P to S velocity ratio of [`SModel::Ratio`].
pub const MAX_VP_VS: f64 = 100.0;

/// Largest number of distance or depth points of a [`TravelTimeTable`], of
/// its velocity points, and of layers of a [`LayeredModel`].
pub const MAX_TABLE_POINTS: usize = 100_000;

/// Grid layout of a [`TravelTimeTable`]: two distance and two depth
/// spacings. Point `j` of a part with `n1` intervals of `d1` followed by
/// `n2` intervals of `d2` lies at `j * d1` for `j <= n1`, else at
/// `n1 * d1 + (j - n1) * d2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableGrid {
    /// Near distance spacing (km).
    pub dd1: f64,
    /// Number of near distance intervals.
    pub nd1: i64,
    /// Far distance spacing (km).
    pub dd2: f64,
    /// Number of far distance intervals.
    pub nd2: i64,
    /// Shallow depth spacing (km).
    pub dz1: f64,
    /// Number of shallow depth intervals.
    pub nz1: i64,
    /// Deep depth spacing (km).
    pub dz2: f64,
    /// Number of deep depth intervals.
    pub nz2: i64,
}

/// Validated interval counts of a [`TableGrid`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Counts {
    pub nd1: usize,
    pub nd2: usize,
    pub nz1: usize,
    pub nz2: usize,
}

impl Counts {
    pub(crate) fn nd(&self) -> usize {
        self.nd1 + self.nd2 + 1
    }

    pub(crate) fn nz(&self) -> usize {
        self.nz1 + self.nz2 + 1
    }
}

/// Position of grid point `j` of a two-part grid (see [`TableGrid`]).
pub(crate) fn grid_point(j: usize, d1: f64, n1: usize, d2: f64) -> f64 {
    if j > n1 {
        n1 as f64 * d1 + (j - n1) as f64 * d2
    } else {
        j as f64 * d1
    }
}

impl TableGrid {
    /// Check the counts (non-negative, at most [`MAX_TABLE_POINTS`] points
    /// per axis and [`MAX_TABLE_ELEMENTS`] in all) and spacings.
    pub(crate) fn counts(&self) -> Result<Counts, HypoError> {
        let count = |n: i64| usize::try_from(n).ok().filter(|&n| n < MAX_TABLE_POINTS);
        let (Some(nd1), Some(nd2), Some(nz1), Some(nz2)) = (
            count(self.nd1),
            count(self.nd2),
            count(self.nz1),
            count(self.nz2),
        ) else {
            return Err(bad_model(format!(
                "CRT interval counts must be non-negative and below {MAX_TABLE_POINTS}"
            )));
        };
        let c = Counts { nd1, nd2, nz1, nz2 };
        if c.nd() > MAX_TABLE_POINTS || c.nz() > MAX_TABLE_POINTS {
            return Err(bad_model(format!(
                "CRT tables have at most {MAX_TABLE_POINTS} distances and depths"
            )));
        }
        if c.nd().saturating_mul(c.nz()) > MAX_TABLE_ELEMENTS {
            return Err(bad_model(format!(
                "CRT tables have at most {MAX_TABLE_ELEMENTS} times (depths times distances)"
            )));
        }
        if c.nd() < 3 || c.nz() < 3 {
            return Err(bad_model("CRT table needs at least 3 distances and depths"));
        }
        let spacing_ok = |d: f64, n: usize| n == 0 || (d.is_finite() && d > 0.0);
        if !(spacing_ok(self.dd1, nd1)
            && spacing_ok(self.dd2, nd2)
            && spacing_ok(self.dz1, nz1)
            && spacing_ok(self.dz2, nz2))
        {
            return Err(bad_model("CRT grid spacings must be positive"));
        }
        if nd2 == 1 || nz2 == 1 {
            return Err(bad_model(
                "CRT far distance and deep depth parts need 2 or more intervals",
            ));
        }
        Ok(c)
    }

    /// Distance (km) of table column `j`.
    pub fn distance(&self, j: usize) -> f64 {
        grid_point(j, self.dd1, self.nd1.max(0) as usize, self.dd2)
    }

    /// Depth (km) of table row `i`.
    pub fn depth(&self, i: usize) -> f64 {
        grid_point(i, self.dz1, self.nz1.max(0) as usize, self.dz2)
    }
}

/// A travel-time table for a linear-gradient model (CRT), as written by
/// the program TTGEN. Reduced times are stored as in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct TravelTimeTable {
    pub(crate) name: String,
    /// Reducing slowness (s/km).
    pub(crate) redv: f64,
    pub(crate) depths: Vec<f64>,
    pub(crate) velocities: Vec<f64>,
    pub(crate) grid: TableGrid,
    pub(crate) n: Counts,
    /// Distance (0.1 km) at which a horizontal ray emerges, per depth.
    pub(crate) kdhr: Vec<i32>,
    /// Condensed reduced times, `kt[[depth, distance]]`.
    pub(crate) kt: Array2<i32>,
}

impl TravelTimeTable {
    /// Build a table. `depths` and `velocities` describe the gradient model
    /// (velocity points); `kdhr` has one entry per table depth and `kt` has
    /// shape `(nz1 + nz2 + 1, nd1 + nd2 + 1)`. The condensed time `k`
    /// stands for the reduced time `(k + 32000) / 2000` s; the travel time
    /// is the reduced time plus `distance * redv`. `kdhr` and `kt` values
    /// must fit 32-bit integers.
    pub fn new(
        name: &str,
        redv: f64,
        depths: ArrayView1<f64>,
        velocities: ArrayView1<f64>,
        grid: TableGrid,
        kdhr: ArrayView1<i64>,
        kt: ArrayView2<i64>,
    ) -> Result<Self, HypoError> {
        if depths.len() > MAX_TABLE_POINTS {
            return Err(bad_model(format!(
                "more than {MAX_TABLE_POINTS} CRT model points"
            )));
        }
        if depths.is_empty() || depths.len() != velocities.len() {
            return Err(bad_model(
                "CRT model needs equal numbers of depths and velocities",
            ));
        }
        if depths.iter().chain(&velocities).any(|x| !x.is_finite())
            || velocities.iter().any(|v| *v <= 0.0)
            || depths.windows(2).into_iter().any(|w| w[1] <= w[0])
        {
            return Err(bad_model(
                "CRT model points must be finite, increasing in depth",
            ));
        }
        // A slowness of 1 / MIN_VELOCITY at most keeps travel times finite:
        // a reducing slowness of -5e173 s/km located events at infinite rms.
        if !redv.is_finite() || redv.abs() > 1.0 / MIN_VELOCITY {
            return Err(bad_model(format!(
                "CRT reducing slowness must be finite and at most {} s/m in size ({} s/km in a \
                 CRT file)",
                1.0 / in_m(MIN_VELOCITY),
                1.0 / MIN_VELOCITY
            )));
        }
        let n = grid.counts()?;
        if kdhr.len() != n.nz() || kt.dim() != (n.nz(), n.nd()) {
            return Err(bad_model("CRT table dimensions do not match its grid"));
        }
        let small = |x: &i64| i32::try_from(*x).ok();
        let kdhr: Option<Vec<i32>> = kdhr.iter().map(small).collect();
        let kt: Option<Vec<i32>> = kt.iter().map(small).collect();
        let (Some(kdhr), Some(kt)) = (kdhr, kt) else {
            return Err(bad_model("CRT table values must fit 32-bit integers"));
        };
        let kt =
            Array2::from_shape_vec((n.nz(), n.nd()), kt).map_err(|e| bad_model(e.to_string()))?;
        Ok(Self {
            name: name.to_string(),
            redv,
            depths: depths.to_vec(),
            velocities: velocities.to_vec(),
            grid,
            n,
            kdhr,
            kt,
        })
    }

    /// Model name from the table header.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Reducing slowness (s/km).
    pub fn redv(&self) -> f64 {
        self.redv
    }

    /// Depths (km) of the velocity points.
    pub fn depths(&self) -> &[f64] {
        &self.depths
    }

    /// Velocities (km/s) of the velocity points.
    pub fn velocities(&self) -> &[f64] {
        &self.velocities
    }

    /// The grid layout.
    pub fn grid(&self) -> TableGrid {
        self.grid
    }

    /// Distance (0.1 km) at which a horizontal ray emerges, per table depth.
    pub fn kdhr(&self) -> &[i32] {
        &self.kdhr
    }

    /// Condensed reduced times, shape `(depths, distances)`.
    pub fn kt(&self) -> ndarray::ArrayView2<'_, i32> {
        self.kt.view()
    }
}

/// A P (or S) velocity model.
#[derive(Debug, Clone, PartialEq)]
pub enum VelocityModel {
    /// Homogeneous layers (CRH).
    Layered(LayeredModel),
    /// Travel-time table (CRT).
    Table(TravelTimeTable),
    /// Linear gradient half space (CRL).
    Gradient(LinearGradient),
    /// Gradient layer over a half space (CRV).
    GradientOverHalfspace(GradientOverHalfspace),
}

impl VelocityModel {
    /// Height (km above sea level) that earthquakes may not rise above, as a
    /// depth limit `-elevation_limit()`. Zero for CRH and CRT models, whose
    /// depths are below the model surface.
    pub fn elevation_limit(&self) -> f64 {
        match self {
            Self::Layered(_) | Self::Table(_) => 0.0,
            Self::Gradient(g) => g.reference_elevation,
            Self::GradientOverHalfspace(g) => g.reference_elevation,
        }
    }

    /// Smallest allowed source depth (km): `-elevation_limit()`.
    pub fn min_depth(&self) -> f64 {
        -self.elevation_limit()
    }

    /// Whether depths are below the model surface (CRH, CRT), in which case
    /// the depth datum is estimated from station elevations; otherwise
    /// depths are below sea level.
    pub fn depth_below_surface(&self) -> bool {
        matches!(self, Self::Layered(_) | Self::Table(_))
    }

    /// Whether the model has layers below sea level
    /// ([`LayeredModel::below_sea_level`]).
    fn below_sea_level(&self) -> bool {
        matches!(self, Self::Layered(m) if m.sea_level.is_some())
    }

    /// Depths (km) of the layer tops, the surface first; empty for models
    /// without layers.
    pub(crate) fn layer_tops(&self) -> &[f64] {
        match self {
            Self::Layered(m) => m.top(),
            _ => &[],
        }
    }

    /// Check the parameters of gradient models (layered models and tables
    /// are checked when built).
    pub fn validate(&self) -> Result<(), HypoError> {
        match self {
            Self::Layered(_) | Self::Table(_) => Ok(()),
            Self::Gradient(g) => {
                let ok = [g.reference_elevation, g.velocity, g.gradient]
                    .iter()
                    .all(|x| x.is_finite())
                    && g.velocity >= MIN_VELOCITY
                    && g.gradient > 0.0;
                if ok {
                    Ok(())
                } else {
                    Err(bad_model(format!(
                        "CRL model needs finite values, velocity >= {} m/s, gradient > 0",
                        in_m(MIN_VELOCITY)
                    )))
                }
            }
            Self::GradientOverHalfspace(g) => {
                let ok = [
                    g.sea_level_velocity,
                    g.gradient,
                    g.thickness,
                    g.halfspace_velocity,
                    g.reference_elevation,
                ]
                .iter()
                .all(|x| x.is_finite())
                    && g.gradient > 0.0
                    && g.thickness > 0.0
                    && g.reference_elevation >= 0.0
                    && g.sea_level_velocity - g.gradient * g.reference_elevation >= MIN_VELOCITY
                    && g.sea_level_velocity + g.gradient * g.thickness <= g.halfspace_velocity;
                if ok {
                    Ok(())
                } else {
                    Err(bad_model(format!(
                        "CRV model needs a velocity at the reference elevation of at least {} \
                         m/s, positive gradient and thickness, and a half space at least as \
                         fast as the base of the gradient layer",
                        in_m(MIN_VELOCITY)
                    )))
                }
            }
        }
    }
}

/// How S travel times are obtained.
#[derive(Debug, Clone, PartialEq)]
pub enum SModel {
    /// S time = `vp_vs` * P time + `offset` (POS, PSM). S station delays
    /// default to `vp_vs` times the P delays.
    Ratio {
        /// P to S velocity ratio.
        vp_vs: f64,
        /// Constant added to S travel times (s).
        offset: f64,
    },
    /// An independent S velocity model (SAL). S station delays default to
    /// the P delays.
    Model(Arc<VelocityModel>),
}

/// P and S velocity models used to locate events.
#[derive(Debug, Clone, PartialEq)]
pub struct CrustModel {
    /// P velocity model, shared (not copied) by every call that uses it.
    pub p: Arc<VelocityModel>,
    /// S velocities.
    pub s: SModel,
}

impl CrustModel {
    /// Whether the depths are those of layers below sea level, which
    /// [`CrustModel::cut`] cuts for each event.
    pub(crate) fn below_sea_level(&self) -> bool {
        self.p.below_sea_level()
    }

    /// The layers below sea level from an event's depth datum `datum` (km
    /// above sea level) down.
    pub(crate) fn cut(&self, datum: f64) -> Self {
        let cut = |model: &Arc<VelocityModel>| match &**model {
            VelocityModel::Layered(m) => Arc::new(VelocityModel::Layered(m.cut(datum))),
            _ => Arc::clone(model),
        };
        Self {
            p: cut(&self.p),
            s: match &self.s {
                SModel::Model(m) => SModel::Model(cut(m)),
                ratio => ratio.clone(),
            },
        }
    }

    /// A P model with S times from a P to S velocity ratio (POS).
    pub fn with_ratio(p: impl Into<Arc<VelocityModel>>, vp_vs: f64) -> Self {
        Self {
            p: p.into(),
            s: SModel::Ratio { vp_vs, offset: 0.0 },
        }
    }

    /// Independent P and S models (SAL).
    pub fn with_s_model(
        p: impl Into<Arc<VelocityModel>>,
        s: impl Into<Arc<VelocityModel>>,
    ) -> Self {
        Self {
            p: p.into(),
            s: SModel::Model(s.into()),
        }
    }

    /// Check both models.
    pub fn validate(&self) -> Result<(), HypoError> {
        self.p.validate()?;
        match &self.s {
            SModel::Ratio { vp_vs, offset } => {
                let rule = format!("must be positive and at most {MAX_VP_VS}");
                let ok = *vp_vs > 0.0 && *vp_vs <= MAX_VP_VS;
                require("vp_vs_ratio", *vp_vs, ok, &rule)?;
                let rule = format!("must be at most {MAX_DELAY} s in size");
                require("posb", *offset, offset.abs() <= MAX_DELAY, &rule)?;
                Ok(())
            }
            SModel::Model(m) if m.below_sea_level() != self.p.below_sea_level() => Err(bad_model(
                "the layers of P and S must both be below sea level, or neither",
            )),
            SModel::Model(m) => m.validate(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, aview1};

    fn layered(v: &[f64], top: &[f64]) -> Result<LayeredModel, HypoError> {
        LayeredModel::new(aview1(v), aview1(top))
    }

    #[test]
    fn layered_validation_and_merge() {
        let m = layered(&[4.0, 5.0, 5.0, 6.0], &[0.0, 2.0, 4.0, 10.0]).unwrap();
        assert_eq!(m.velocity(), &[4.0, 5.0, 6.0]);
        assert_eq!(m.top(), &[0.0, 2.0, 10.0]);
        assert_eq!(m.thickness, vec![2.0, 8.0, 999.0]);
        assert!(layered(&[], &[]).is_err());
        assert!(layered(&[4.0], &[1.0]).is_err());
        assert!(layered(&[4.0, 3.0], &[0.0, 1.0]).is_err());
        assert!(layered(&[4.0, 5.0], &[0.0, 0.0]).is_err());
        assert!(layered(&[-4.0], &[0.0]).is_err());
        assert!(layered(&[4.0, 5.0], &[0.0]).is_err());
    }

    #[test]
    fn layers_below_sea_level_begin_at_the_datum() {
        let below = |v: &[f64], z: &[f64]| LayeredModel::below_sea_level(aview1(v), aview1(z));
        let v = [4.0, 5.0, 5.0, 6.0, 8.0];
        let model = below(&v, &[-2.0, -1.3, 0.5, 3.0, 30.0]).unwrap();
        for (datum, velocity, top) in [
            (2.0, &[4.0, 5.0, 6.0, 8.0][..], &[0.0, 0.7, 5.0, 32.0][..]), // its own top
            (3.0, &[4.0, 5.0, 6.0, 8.0], &[0.0, 1.7, 6.0, 33.0]),         // extended
            (1.3, &[5.0, 6.0, 8.0], &[0.0, 4.3, 31.3]),                   // from a layer top
            (0.0, &[5.0, 6.0, 8.0], &[0.0, 3.0, 30.0]),
            (-3.5, &[6.0, 8.0], &[0.0, 26.5]),
            (-30.0, &[8.0], &[0.0]), // the half space alone
            (-900.0, &[8.0], &[0.0]),
        ] {
            let cut = model.cut(datum);
            assert_eq!(cut, layered(velocity, cut.top()).unwrap());
            assert_eq!(cut.top().len(), top.len(), "{datum}");
            assert!(
                cut.top()
                    .iter()
                    .zip(top)
                    .all(|(a, b)| (a - b).abs() < 1e-12)
            );
        }
        // from sea level nothing changes
        let model = below(&v, &[0.0, 1.1, 2.0, 3.3, 30.7]).unwrap();
        let same = layered(&v, &[0.0, 1.1, 2.0, 3.3, 30.7]).unwrap();
        assert_eq!(model.cut(0.0), same);
        assert_eq!(same.cut(1.0), same);
        // a layer that rounding closes is left out
        let thin = below(&[4.0, 5.0, 6.0], &[0.0, 1e-17, 2e-17]).unwrap();
        assert_eq!(thin.cut(1.5), layered(&[4.0, 6.0], &[0.0, 1.5]).unwrap());
        // and so is one above the stations that rounding puts below them
        let mean = (500.1 + 500.1 + 500.1) / 3.0 / 1000.0;
        assert!(mean > 0.5001);
        let above = below(&[3.0, 5.0, 6.0], &[-1.0, -0.5001, 3.0]).unwrap();
        assert_eq!(above.cut(mean).velocity(), &[5.0, 6.0]);
        // P and S have depths of one kind
        let ground = VelocityModel::Layered(same);
        let sea = VelocityModel::Layered(model);
        assert!(
            CrustModel::with_s_model(sea.clone(), sea.clone())
                .validate()
                .is_ok()
        );
        assert!(
            CrustModel::with_s_model(ground.clone(), ground.clone())
                .validate()
                .is_ok()
        );
        assert!(
            CrustModel::with_s_model(ground.clone(), sea.clone())
                .validate()
                .is_err()
        );
        assert!(CrustModel::with_s_model(sea, ground).validate().is_err());
        assert!(below(&[], &[]).is_err());
        assert!(below(&[4.0], &[f64::NAN]).is_err());
        assert!(below(&[4.0, 5.0], &[1.0, 1.0]).is_err());
    }

    fn grid() -> TableGrid {
        TableGrid {
            dd1: 1.0,
            nd1: 2,
            dd2: 0.0,
            nd2: 0,
            dz1: 1.0,
            nz1: 2,
            dz2: 0.0,
            nz2: 0,
        }
    }

    fn table(
        depths: &[f64],
        vel: &[f64],
        g: TableGrid,
        kdhr: &[i64],
        kt: &Array2<i64>,
        redv: f64,
    ) -> Result<TravelTimeTable, HypoError> {
        TravelTimeTable::new(
            "T",
            redv,
            aview1(depths),
            aview1(vel),
            g,
            aview1(kdhr),
            kt.view(),
        )
    }

    #[test]
    fn table_validation() {
        let kt = Array2::<i64>::zeros((3, 3));
        let ok = table(&[0.0], &[5.0], grid(), &[0; 3], &kt, 0.2).unwrap();
        assert_eq!(ok.name(), "T");
        assert_eq!(
            (ok.redv(), ok.depths(), ok.velocities()),
            (0.2, &[0.0][..], &[5.0][..])
        );
        assert_eq!(
            (ok.grid(), ok.kdhr(), ok.kt().dim()),
            (grid(), &[0; 3][..], (3, 3))
        );
        let bad = |depths: &[f64], vel: &[f64], g: TableGrid, kdhr: &[i64], redv: f64| {
            table(depths, vel, g, kdhr, &kt, redv).is_err()
        };
        assert!(bad(&[], &[], grid(), &[0; 3], 0.2));
        assert!(bad(&[0.0], &[-1.0], grid(), &[0; 3], 0.2));
        assert!(bad(&[0.0], &[5.0], grid(), &[0; 3], f64::NAN));
        // Found by the `locate` fuzz target: -5e173 s/km gave infinite rms.
        assert!(bad(&[0.0], &[5.0], grid(), &[0; 3], -4.946608029462091e173));
        assert!(bad(&[0.0], &[5.0], grid(), &[0; 3], 1000.001));
        assert!(!bad(&[0.0], &[5.0], grid(), &[0; 3], -1000.0));
        assert!(bad(&[0.0], &[5.0], grid(), &[0; 2], 0.2));
        // KDHR values that do not fit the original's integers.
        assert!(bad(&[0.0], &[5.0], grid(), &[0, 0, 1 << 40], 0.2));
        let mut huge = kt.clone();
        huge[[1, 1]] = -(1 << 33);
        assert!(table(&[0.0], &[5.0], grid(), &[0; 3], &huge, 0.2).is_err());
        let mut g = grid();
        g.nd1 = 1;
        assert!(bad(&[0.0], &[5.0], g, &[0; 3], 0.2));
        let mut g = grid();
        g.dz1 = 0.0;
        assert!(bad(&[0.0], &[5.0], g, &[0; 3], 0.2));
        let mut g = grid();
        g.dd2 = 1.0;
        g.nd2 = 1;
        assert!(bad(&[0.0], &[5.0], g, &[0; 3], 0.2));
        // Counts that would overflow or exceed the size limit.
        for n in [-1, i64::MAX, MAX_TABLE_POINTS as i64] {
            let mut g = grid();
            g.nd1 = n;
            assert!(bad(&[0.0], &[5.0], g, &[0; 3], 0.2), "{n}");
        }
        let mut g = grid();
        g.nd1 = MAX_TABLE_POINTS as i64 - 1;
        g.nd2 = 2;
        g.dd2 = 1.0;
        assert!(bad(&[0.0], &[5.0], g, &[0; 3], 0.2));
        assert_eq!(grid().distance(2), 2.0);
        let g = TableGrid {
            nd2: 3,
            dd2: 5.0,
            ..grid()
        };
        assert_eq!((g.distance(4), g.depth(1)), (12.0, 1.0));
    }

    #[test]
    fn model_validation() {
        let lay = VelocityModel::Layered(layered(&[5.0], &[0.0]).unwrap());
        assert!(CrustModel::with_ratio(lay.clone(), 1.75).validate().is_ok());
        assert!(CrustModel::with_ratio(lay.clone(), 0.0).validate().is_err());
        // Found by fuzzing: velocities of 1e-308 km/s located events at
        // infinite rms.
        assert!(
            CrustModel::with_ratio(lay.clone(), MAX_VP_VS)
                .validate()
                .is_ok()
        );
        assert!(
            CrustModel::with_ratio(lay.clone(), 2.0 * MAX_VP_VS)
                .validate()
                .is_err()
        );
        assert!(layered(&[MIN_VELOCITY], &[0.0]).is_ok());
        assert!(layered(&[f64::MIN_POSITIVE], &[0.0]).is_err());
        let slow = LinearGradient {
            reference_elevation: 0.0,
            velocity: f64::MIN_POSITIVE,
            gradient: 0.1,
            use_station_elevation: false,
        };
        assert!(VelocityModel::Gradient(slow).validate().is_err());
        // A slow surface layer the original accepts (0.08 km/s) is fine.
        assert!(layered(&[0.08, 3.0], &[0.0, 0.05]).is_ok());
        let slow = GradientOverHalfspace {
            sea_level_velocity: 0.0005,
            gradient: 0.1,
            thickness: 10.0,
            halfspace_velocity: 6.5,
            reference_elevation: 0.0,
            use_station_elevation: false,
        };
        assert!(
            VelocityModel::GradientOverHalfspace(slow)
                .validate()
                .is_err()
        );
        let g = LinearGradient {
            reference_elevation: 1.0,
            velocity: 4.0,
            gradient: 0.1,
            use_station_elevation: true,
        };
        assert!(VelocityModel::Gradient(g).validate().is_ok());
        assert_eq!(VelocityModel::Gradient(g).elevation_limit(), 1.0);
        assert_eq!(VelocityModel::Gradient(g).min_depth(), -1.0);
        assert!(!VelocityModel::Gradient(g).depth_below_surface());
        let bad = LinearGradient { gradient: 0.0, ..g };
        assert!(
            CrustModel::with_s_model(lay.clone(), VelocityModel::Gradient(bad))
                .validate()
                .is_err()
        );
        let v = GradientOverHalfspace {
            sea_level_velocity: 5.0,
            gradient: 0.1,
            thickness: 10.0,
            halfspace_velocity: 6.5,
            reference_elevation: 1.0,
            use_station_elevation: true,
        };
        assert!(VelocityModel::GradientOverHalfspace(v).validate().is_ok());
        assert_eq!(
            VelocityModel::GradientOverHalfspace(v).elevation_limit(),
            1.0
        );
        let slow = GradientOverHalfspace {
            halfspace_velocity: 5.5,
            ..v
        };
        assert!(
            VelocityModel::GradientOverHalfspace(slow)
                .validate()
                .is_err()
        );
        assert_eq!(lay.elevation_limit(), 0.0);
        assert_eq!(lay.min_depth(), 0.0);
        assert!(lay.depth_below_surface());
    }
}
