//! Travel times, their derivatives and takeoff angles (`hytra.for` and the
//! model-specific routines).

mod gradient;
mod layered;
mod table;

use crate::model::VelocityModel;
pub(crate) use layered::Prepared;

/// A first-arriving ray from a source to a station.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Travel time (s).
    pub time: f64,
    /// Derivative of the travel time with respect to epicentral distance (s/km).
    pub dtdr: f64,
    /// Derivative of the travel time with respect to source depth (s/km).
    pub dtdz: f64,
    /// Takeoff angle at the source in degrees from down (nadir).
    pub takeoff: f64,
}

impl Ray {
    fn is_finite(&self) -> bool {
        self.time.is_finite()
            && self.dtdr.is_finite()
            && self.dtdz.is_finite()
            && self.takeoff.is_finite()
    }
}

/// `asin` of `x` clamped to [-1, 1].
pub(crate) fn asin_clamped(x: f64) -> f64 {
    x.clamp(-1.0, 1.0).asin()
}

/// Convert the sine of the takeoff angle as Hypoinverse stores it (negative
/// for down-going rays) into degrees from nadir.
pub(crate) fn takeoff_from_sine(anin: f64) -> f64 {
    let mut ain = asin_clamped(anin).to_degrees();
    if ain < 0.0 {
        ain += 180.0;
    }
    180.0 - ain
}

impl VelocityModel {
    /// Travel time and derivatives for a source at `depth` km (model depth,
    /// see [`VelocityModel::depth_below_surface`]) and a station at
    /// `distance` km with elevation `elevation` m above sea level.
    ///
    /// Returns `None` if no ray can be computed (for example a negative depth
    /// in a CRH or CRT model, where the original program stops).
    pub fn ray(&self, distance: f64, depth: f64, elevation: f64) -> Option<Ray> {
        self.ray_with(distance, depth, elevation, false)
    }

    /// [`VelocityModel::ray`] as Hypoinverse 1.41 computes it, with the
    /// bugs that the rewrite fixes (see `PORTING.md`): the CRL depth
    /// reference, the CRT deep-part test and the unfinished direct-ray
    /// search of CRH models.
    pub fn legacy_ray(&self, distance: f64, depth: f64, elevation: f64) -> Option<Ray> {
        self.ray_with(distance, depth, elevation, true)
    }

    pub(crate) fn ray_with(
        &self,
        distance: f64,
        depth: f64,
        elevation: f64,
        legacy: bool,
    ) -> Option<Ray> {
        self.ray_with_terms(None, distance, depth, elevation, legacy)
    }

    /// The depth terms of a source at `depth`, shared by the rays of one
    /// iteration (only layered models have them).
    pub(crate) fn depth_terms(&self, depth: f64) -> Option<Prepared> {
        match self {
            Self::Layered(m) if depth.is_finite() && depth >= self.min_depth() => {
                Some(layered::prepare(m, depth))
            }
            _ => None,
        }
    }

    /// [`VelocityModel::ray_with`] with the depth terms of `depth`
    /// ([`VelocityModel::depth_terms`]), or `None` to compute them here.
    pub(crate) fn ray_with_terms(
        &self,
        terms: Option<&Prepared>,
        distance: f64,
        depth: f64,
        elevation: f64,
        legacy: bool,
    ) -> Option<Ray> {
        if !(distance.is_finite() && depth.is_finite() && elevation.is_finite())
            || distance < 0.0
            || depth < self.min_depth()
        {
            return None;
        }
        let ray = match (self, terms) {
            (Self::Layered(m), Some(p)) => {
                debug_assert!(p.z1 == depth, "depth terms of another depth");
                layered::ray_prepared(m, p, distance, legacy)
            }
            (Self::Layered(m), None) => layered::ray(m, depth, distance, legacy),
            (Self::Table(t), _) => table::ray(t, depth, distance, legacy),
            (Self::Gradient(g), _) => gradient::linear(g, depth, distance, elevation, legacy),
            (Self::GradientOverHalfspace(g), _) => {
                gradient::over_halfspace(g, depth, distance, elevation)?
            }
        };
        ray.is_finite().then_some(ray)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GradientOverHalfspace, LayeredModel, LinearGradient};

    #[test]
    fn takeoff_conversion() {
        assert!((takeoff_from_sine(0.0) - 180.0).abs() < 1e-12);
        assert!((takeoff_from_sine(1.0) - 90.0).abs() < 1e-12);
        assert!((takeoff_from_sine(-0.5) - 30.0).abs() < 1e-9);
        assert!((takeoff_from_sine(0.5) - 150.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_bad_arguments() {
        let m = VelocityModel::Layered(
            LayeredModel::new(ndarray::aview1(&[5.0]), ndarray::aview1(&[0.0])).unwrap(),
        );
        assert!(m.ray(f64::NAN, 1.0, 0.0).is_none());
        assert!(m.ray(-1.0, 1.0, 0.0).is_none());
        assert!(m.ray(1.0, -1.0, 0.0).is_none());
        assert!(m.ray(1.0, 1.0, 0.0).is_some());
        let g = VelocityModel::Gradient(LinearGradient {
            reference_elevation: 1.0,
            velocity: 4.0,
            gradient: 0.1,
            use_station_elevation: false,
        });
        assert!(g.ray(10.0, -0.5, 0.0).is_some());
        // Above the reference elevation.
        assert!(g.ray(10.0, -1.5, 0.0).is_none());
        // The legacy CRL ray is 1 km (the reference elevation) higher.
        assert_eq!(g.legacy_ray(10.0, 3.0, 0.0), g.ray(10.0, 2.0, 0.0));
        let (theirs, ours) = (m.legacy_ray(1.0, 1.0, 0.0), m.ray(1.0, 1.0, 0.0));
        assert!((theirs.unwrap().time - ours.unwrap().time).abs() < 1e-6);
        // Found by fuzzing: a station above the level where the velocity
        // of a gradient reaches zero has no ray (it had a takeoff angle
        // above 180 degrees).
        let slow = VelocityModel::Gradient(LinearGradient {
            reference_elevation: 2.5,
            velocity: f64::MIN_POSITIVE,
            gradient: 0.2,
            use_station_elevation: true,
        });
        assert!(slow.ray(7.0, 1.0, 2988.0).is_none());
        assert!(slow.legacy_ray(7.0, -1.0, 2000.0).is_none());
        assert!(slow.ray(7.0, 1.0, 2000.0).is_some());
        let crv = VelocityModel::GradientOverHalfspace(GradientOverHalfspace {
            sea_level_velocity: 1.0,
            gradient: 0.5,
            thickness: 10.0,
            halfspace_velocity: 7.0,
            reference_elevation: 1.0,
            use_station_elevation: true,
        });
        assert!(crv.ray(7.0, 1.0, 1500.0).is_some());
        assert!(crv.ray(7.0, 1.0, 2500.0).is_none());
    }
}
