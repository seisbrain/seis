//! Travel-time grid views and the memory limit of the crate. Grid values
//! are borrowed without a copy ([`GridValues`], shared with
//! [`aseis_core::grid`]): `f32` (the NonLinLoc file type, e.g. a
//! memory-mapped `.buf`) or `f64` arrays with any strides, all arithmetic
//! in `f64`.

use crate::GridGeometry;
use crate::angles::{AngleValues, TakeOff, interp_angles};
use crate::error::{NllError, Result};
use crate::grid2time::{Station, TimeGridMode};
use crate::interp::{interp3, locate_cell};

pub use aseis_core::grid::{GridValues, MAX_GRID_NODES};

/// Check that a grid of `shape` may be allocated (at most
/// [`MAX_GRID_NODES`] nodes, the limit of model grids, travel-time grids
/// and grids read into memory) and return its number of nodes
/// ([`aseis_core::grid::check_alloc`]).
pub fn check_alloc(shape: [usize; 3], what: &str) -> Result<usize> {
    aseis_core::grid::check_alloc(shape, MAX_GRID_NODES, what)
        .ok()
        .ok_or_else(|| {
            NllError::InvalidParameter(format!(
                "{what} grid {shape:?} has more than {MAX_GRID_NODES} nodes"
            ))
        })
}

/// A travel-time grid of one station and phase, borrowing its arrays
/// (`GRID_TIME`/`GRID_TIME_2D` with the optional `.angle` grid).
#[derive(Clone, Debug)]
pub struct TravelTimeGrid<'a> {
    /// The station (source of the times).
    pub station: Station,
    /// Phase label (e.g. "P").
    pub phase: String,
    /// 2D or 3D.
    pub mode: TimeGridMode,
    /// Geometry of `times`; 2D grids have one node along x.
    pub geometry: GridGeometry,
    /// Times (s); negative or NaN values mark nodes without a time.
    pub times: GridValues<'a>,
    /// Take-off angles on the same nodes, if available.
    pub angles: Option<AngleValues<'a>>,
}

impl<'a> TravelTimeGrid<'a> {
    /// New view, checking the array shapes against the geometry.
    pub fn new(
        station: Station,
        phase: &str,
        mode: TimeGridMode,
        geometry: GridGeometry,
        times: GridValues<'a>,
        angles: Option<AngleValues<'a>>,
    ) -> Result<Self> {
        let g = Self {
            station,
            phase: phase.to_string(),
            mode,
            geometry,
            times,
            angles,
        };
        g.validate()?;
        Ok(g)
    }

    /// Check the array shapes against the geometry, the 2D layout and the
    /// station coordinates.
    pub fn validate(&self) -> Result<()> {
        self.geometry.validate()?;
        if self.times.shape() != self.geometry.shape {
            return Err(NllError::InvalidGrid(format!(
                "time array shape {:?} != geometry {:?}",
                self.times.shape(),
                self.geometry.shape
            )));
        }
        if let Some(a) = &self.angles
            && a.shape() != Some(self.geometry.shape)
        {
            return Err(NllError::InvalidGrid("angle grid shape mismatch".into()));
        }
        if self.mode == TimeGridMode::Grid2D && self.geometry.shape[0] != 1 {
            return Err(NllError::InvalidGrid(
                "2D time grid must have nx = 1".into(),
            ));
        }
        if !self.station.position().iter().all(|v| v.is_finite()) {
            return Err(NllError::InvalidGrid(format!(
                "station {} has non-finite coordinates",
                self.station.label
            )));
        }
        Ok(())
    }

    /// Point of the grid frame for the location `(x, y, z)`: itself in 3D,
    /// `(origin x, epicentral distance, z)` in 2D.
    pub fn grid_point(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        match self.mode {
            TimeGridMode::Grid3D => [x, y, z],
            TimeGridMode::Grid2D => [self.geometry.origin[0], self.station.distance(x, y), z],
        }
    }

    /// Interpolated travel time (s) at `(x, y, z)`; `None` outside the grid
    /// or where a node holds a negative or NaN (invalid) time
    /// (`ReadAbsInterpGrid3d`/`ReadAbsInterpGrid2d`).
    pub fn travel_time(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        let v = interp3(
            &self.geometry,
            |i| self.times.get(i),
            self.grid_point(x, y, z),
        )?;
        (v >= 0.0).then_some(v)
    }

    /// True if `(x, y, z)` falls inside the grid.
    pub fn contains(&self, x: f64, y: f64, z: f64) -> bool {
        locate_cell(&self.geometry, self.grid_point(x, y, z)).is_some()
    }

    /// Interpolated take-off angles at `(x, y, z)`; for 2D grids the azimuth
    /// is the toward/away flag (see [`crate::angles::resolve_2d_azimuth`]).
    pub fn take_off(&self, x: f64, y: f64, z: f64) -> Option<TakeOff> {
        let a = self.angles.as_ref()?;
        interp_angles(
            &self.geometry,
            a,
            self.grid_point(x, y, z),
            self.mode == TimeGridMode::Grid2D,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angles::AngleGrid;
    use ndarray::Array3;

    fn sta() -> Station {
        Station {
            label: "S".into(),
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    #[test]
    fn f32_and_f64_views_agree() {
        let g = GridGeometry::new([2, 3, 4], [0.0; 3], [1.0; 3]).unwrap();
        let a64 = Array3::from_shape_fn((2, 3, 4), |(i, j, k)| (i + j + k) as f64 * 0.5);
        let a32 = a64.mapv(|v| v as f32);
        let t64 = TravelTimeGrid::new(sta(), "P", TimeGridMode::Grid3D, g, a64.view().into(), None)
            .unwrap();
        let t32 = TravelTimeGrid::new(sta(), "P", TimeGridMode::Grid3D, g, a32.view().into(), None)
            .unwrap();
        let p = [0.3, 1.7, 2.2];
        assert_eq!(
            t64.travel_time(p[0], p[1], p[2]),
            t32.travel_time(p[0], p[1], p[2])
        );
        assert_eq!(t32.times.to_f64(), a64);
        assert_eq!(t64.times.to_f64(), a64);
        // strided (transposed) views are accepted
        let tr = a64.view().reversed_axes();
        let gt = GridGeometry::new([4, 3, 2], [0.0; 3], [1.0; 3]).unwrap();
        let tt =
            TravelTimeGrid::new(sta(), "P", TimeGridMode::Grid3D, gt, tr.into(), None).unwrap();
        assert_eq!(tt.travel_time(2.0, 1.0, 1.0), Some(a64[[1, 1, 2]]));
        assert!(tt.take_off(1.0, 1.0, 1.0).is_none());
    }

    #[test]
    fn shape_checks() {
        let g = GridGeometry::new([1, 3, 4], [0.0; 3], [1.0; 3]).unwrap();
        let t = Array3::<f64>::zeros((1, 3, 4));
        let bad = Array3::<f64>::zeros((1, 3, 3));
        assert!(
            TravelTimeGrid::new(sta(), "P", TimeGridMode::Grid2D, g, bad.view().into(), None)
                .is_err()
        );
        let ag = AngleGrid {
            packed: Array3::zeros((1, 3, 3)),
        };
        assert!(
            TravelTimeGrid::new(
                sta(),
                "P",
                TimeGridMode::Grid2D,
                g,
                t.view().into(),
                Some(ag.view())
            )
            .is_err()
        );
        let g3 = GridGeometry::new([2, 3, 4], [0.0; 3], [1.0; 3]).unwrap();
        let t3 = Array3::<f64>::zeros((2, 3, 4));
        assert!(
            TravelTimeGrid::new(sta(), "P", TimeGridMode::Grid2D, g3, t3.view().into(), None)
                .is_err()
        );
        let mut s = sta();
        s.x = f64::NAN;
        assert!(
            TravelTimeGrid::new(s, "P", TimeGridMode::Grid2D, g, t.view().into(), None).is_err()
        );
        assert!(check_alloc([1 << 20, 1 << 20, 1], "x").is_err());
        assert!(check_alloc([usize::MAX, 2, 1], "x").is_err());
        assert_eq!(check_alloc([2, 3, 4], "x").unwrap(), 24);
        assert!(check_alloc([0, usize::MAX >> 1, 2], "x").is_err());
        assert!(check_alloc([0, 1 << 40, 1], "x").is_err());
        assert_eq!(check_alloc([0, 5, 2], "x").unwrap(), 0);
    }
}
