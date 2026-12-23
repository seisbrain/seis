//! Regular grid geometry (NonLinLoc `GridDesc` without the data).

use super::{GridError, Result};

/// Geometry of a regular 3D grid of nodes, in km.
///
/// Node `(ix, iy, iz)` sits at `origin + (ix, iy, iz) * spacing`. Arrays on
/// the grid are C-ordered with shape `(nx, ny, nz)`, as in NonLinLoc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridGeometry {
    /// Number of nodes along x, y and z.
    pub shape: [usize; 3],
    /// Coordinates of node (0, 0, 0): x east, y north, z depth (km).
    pub origin: [f64; 3],
    /// Node spacing along x, y and z (km).
    pub spacing: [f64; 3],
}

impl GridGeometry {
    /// New geometry; see [`GridGeometry::validate`].
    pub fn new(shape: [usize; 3], origin: [f64; 3], spacing: [f64; 3]) -> Result<Self> {
        let g = Self {
            shape,
            origin,
            spacing,
        };
        g.validate()?;
        Ok(g)
    }

    /// Check the geometry: non-empty, finite origin, positive spacing.
    pub fn validate(&self) -> Result<()> {
        if self.shape.contains(&0) {
            return Err(GridError::InvalidGrid(format!(
                "grid shape {:?} has an empty axis",
                self.shape
            )));
        }
        if self
            .shape
            .iter()
            .try_fold(1usize, |a, &n| a.checked_mul(n))
            .is_none()
        {
            return Err(GridError::InvalidGrid("grid too large".into()));
        }
        if !self.origin.iter().all(|v| v.is_finite()) {
            return Err(GridError::InvalidGrid("non-finite grid origin".into()));
        }
        if !self.spacing.iter().all(|&d| d.is_finite() && d > 0.0) {
            // no values: a grid header holds km, seis's API m
            return Err(GridError::InvalidGrid(
                "grid spacing must be finite and positive on every axis".into(),
            ));
        }
        Ok(())
    }

    /// Total number of nodes.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// True if the grid has no nodes (never true for a validated grid).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Coordinates of node `i`.
    pub fn node(&self, i: [usize; 3]) -> [f64; 3] {
        std::array::from_fn(|a| self.origin[a] + i[a] as f64 * self.spacing[a])
    }

    /// Coordinate of the last node along `axis`.
    pub fn max(&self, axis: usize) -> f64 {
        self.origin[axis] + (self.shape[axis] - 1) as f64 * self.spacing[axis]
    }

    /// True if the point lies inside the node bounding box (`IsPointInsideGrid`).
    pub fn contains(&self, p: [f64; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.origin[a] && p[a] <= self.max(a))
    }

    /// True if `self` lies entirely inside `other` (`IsGridInside`), but for the
    /// roundoff that [`super::interp::locate_cell`] allows too.
    pub fn is_inside(&self, other: &GridGeometry) -> bool {
        (0..3).all(|a| {
            let roundoff = super::interp::ROUNDOFF * other.spacing[a];
            self.origin[a] >= other.origin[a] - roundoff && self.max(a) <= other.max(a) + roundoff
        })
    }

    /// True if all three spacings are equal (required by Grid2Time).
    pub fn is_cubic(&self) -> bool {
        self.spacing[0] == self.spacing[1] && self.spacing[0] == self.spacing[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_basics() {
        let g = GridGeometry::new([3, 4, 5], [1.0, 2.0, -1.0], [0.5, 0.5, 0.5]).unwrap();
        assert_eq!(g.len(), 60);
        assert!(!g.is_empty());
        assert_eq!(g.max(0), 2.0);
        assert_eq!(g.node([1, 2, 3]), [1.5, 3.0, 0.5]);
        assert!(g.contains([1.5, 3.0, 0.0]));
        assert!(!g.contains([0.9, 3.0, 0.0]));
        assert!(g.is_cubic());
        let small = GridGeometry::new([2, 2, 2], [1.0, 2.0, -1.0], [0.5, 0.5, 0.5]).unwrap();
        assert!(small.is_inside(&g));
        assert!(!g.is_inside(&small));
        // the last nodes, 31 and 30.999999999999993, differ by rounding
        let wide = GridGeometry::new([46; 3], [-32.0; 3], [1.4; 3]).unwrap();
        let search = |last| GridGeometry::new([64; 3], [last - 63.0; 3], [1.0; 3]).unwrap();
        assert!(search(31.0).max(0) > wide.max(0));
        assert!(search(31.0).is_inside(&wide) && !search(31.001).is_inside(&wide));
    }

    #[test]
    fn geometry_rejects_bad_input() {
        assert!(GridGeometry::new([0, 1, 1], [0.0; 3], [1.0; 3]).is_err());
        assert!(GridGeometry::new([1, 1, 1], [f64::NAN, 0.0, 0.0], [1.0; 3]).is_err());
        // no values in the message: header files hold km, seis's API m
        assert_eq!(
            GridGeometry::new([1, 1, 1], [0.0; 3], [1.0, -2.0, 1.0])
                .unwrap_err()
                .to_string(),
            "invalid grid: grid spacing must be finite and positive on every axis"
        );
        assert!(GridGeometry::new([usize::MAX, 2, 2], [0.0; 3], [1.0; 3]).is_err());
        let g = GridGeometry::new([2, 2, 2], [0.0; 3], [1.0, 2.0, 1.0]).unwrap();
        assert!(!g.is_cubic());
    }
}
