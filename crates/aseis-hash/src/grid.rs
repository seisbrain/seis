//! Grid of trial double-couple orientations (HASH FOCALMC set-up).

use crate::error::HashError;
use crate::kernel::Isa;
use aseis_core::geom::{Vec3, cross, vectors_to_sdr};

/// Smallest accepted grid spacing (degrees). One degree already gives about
/// 3.7 million orientations; finer grids would need gigabytes of memory.
pub const MIN_GRID_SPACING: f64 = 1.0;

/// Trial orientations, each a right-handed frame: ``b3`` is the fault normal,
/// ``b1`` the slip vector and ``b2 = b3 x b1`` the null axis.
///
/// The fault normal samples the lower half of the focal sphere at roughly
/// ``spacing`` degrees and the slip vector is rotated about it in
/// ``spacing`` steps over 180 degrees, exactly as in HASH. Orientation
/// ``i`` has normal ``i / n_slips`` and slip step ``i % n_slips``.
///
/// The vectors are stored as columns (one array per component), the
/// normals once per normal rather than once per orientation: 48 bytes per
/// orientation, for the vectorized fit kernels.
#[derive(Clone, Debug)]
pub struct RotationGrid {
    spacing: f64,
    n_slips: usize,
    /// x, y, z of the normals, one entry per normal.
    b3: [Vec<f64>; 3],
    /// x, y, z of the slips, one entry per orientation.
    b1: [Vec<f64>; 3],
    /// x, y, z of the null axes, one entry per orientation.
    b2: [Vec<f64>; 3],
    isa: Isa,
}

/// Borrowed columns of a run of whole normals of a [`RotationGrid`].
#[derive(Clone, Copy)]
pub(crate) struct GridColumns<'a> {
    pub(crate) n_slips: usize,
    pub(crate) b3: [&'a [f64]; 3],
    pub(crate) b1: [&'a [f64]; 3],
    pub(crate) b2: [&'a [f64]; 3],
}

/// Check a grid spacing in degrees: finite and at least
/// [`MIN_GRID_SPACING`].
pub(crate) fn check_spacing(spacing: f64) -> Result<(), HashError> {
    if !(spacing.is_finite() && spacing >= MIN_GRID_SPACING) {
        return Err(HashError::param(
            "grid_spacing",
            format!("must be a finite angle of at least {MIN_GRID_SPACING} degrees, got {spacing}"),
        ));
    }
    Ok(())
}

impl RotationGrid {
    /// Build the grid for a spacing in degrees, at least
    /// [`MIN_GRID_SPACING`]. Also fails if ``ASEIS_HASH_KERNEL`` is invalid
    /// (see [`crate::fit_kernel`]).
    pub fn new(spacing: f64) -> Result<Self, HashError> {
        check_spacing(spacing)?;
        let nthe = (90.1 / spacing) as usize;
        let nzeta = (179.9 / spacing) as usize;
        let mut grid = Self {
            spacing,
            n_slips: nzeta + 1,
            b3: Default::default(),
            b1: Default::default(),
            b2: Default::default(),
            isa: Isa::detect()?,
        };
        for ithe in 0..=nthe {
            let the = (ithe as f64 * spacing).to_radians();
            let (sinthe, costhe) = the.sin_cos();
            let numphi = (360.0 / spacing * sinthe).round();
            let dphi = if numphi != 0.0 {
                360.0 / numphi
            } else {
                10000.0
            };
            let nphi = (359.9 / dphi) as usize;
            for iphi in 0..=nphi {
                let (sinphi, cosphi) = (iphi as f64 * dphi).to_radians().sin_cos();
                let bb3 = [sinthe * cosphi, sinthe * sinphi, costhe];
                let bb1 = [costhe * cosphi, costhe * sinphi, -sinthe];
                let bb2 = cross(&bb3, &bb1);
                for c in 0..3 {
                    grid.b3[c].push(bb3[c]);
                }
                for izeta in 0..=nzeta {
                    let (sinz, cosz) = (izeta as f64 * spacing).to_radians().sin_cos();
                    for c in 0..3 {
                        grid.b1[c].push(bb1[c] * cosz + bb2[c] * sinz);
                        grid.b2[c].push(bb2[c] * cosz - bb1[c] * sinz);
                    }
                }
            }
        }
        Ok(grid)
    }

    /// The same grid with the fit kernels for ``isa``, which must be
    /// [`Isa::Baseline`] or come from [`Isa::best`] or [`Isa::detect`]: the
    /// AVX2 kernels run only where that instruction set is detected.
    pub(crate) fn with_isa(mut self, isa: Isa) -> Self {
        self.isa = isa;
        self
    }

    /// The same grid with the baseline (not AVX2) build of the fit
    /// kernels, which gives identical results. For differential tests.
    #[doc(hidden)]
    pub fn with_baseline_kernels(self) -> Self {
        self.with_isa(Isa::Baseline)
    }

    /// Instruction set used by the fit kernels.
    pub(crate) fn isa(&self) -> Isa {
        self.isa
    }

    /// Grid spacing in degrees.
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Number of trial orientations.
    pub fn len(&self) -> usize {
        self.b1[0].len()
    }

    /// True if the grid is empty (never, for a valid spacing).
    pub fn is_empty(&self) -> bool {
        self.b1[0].is_empty()
    }

    /// Number of slip directions per fault normal.
    pub fn n_slips(&self) -> usize {
        self.n_slips
    }

    /// Slip vector (``b1``) of orientation ``index``.
    pub fn slip(&self, index: usize) -> Vec3 {
        let [x, y, z] = &self.b1;
        [x[index], y[index], z[index]]
    }

    /// Null axis (``b2``) of orientation ``index``.
    pub fn null_axis(&self, index: usize) -> Vec3 {
        let [x, y, z] = &self.b2;
        [x[index], y[index], z[index]]
    }

    /// Fault normal (``b3``) of orientation ``index``.
    pub fn normal(&self, index: usize) -> Vec3 {
        let j = index / self.n_slips;
        let [x, y, z] = &self.b3;
        [x[j], y[j], z[j]]
    }

    /// Strike, dip and rake (degrees) of orientation ``index`` (HASH FPCOOR).
    pub fn sdr(&self, index: usize) -> (f64, f64, f64) {
        vectors_to_sdr(&self.normal(index), &self.slip(index))
    }

    /// The columns of normals ``first .. first + count``, with their
    /// orientations.
    pub(crate) fn columns(&self, first: usize, count: usize) -> GridColumns<'_> {
        fn cols(v: &[Vec<f64>; 3], range: std::ops::Range<usize>) -> [&[f64]; 3] {
            [&v[0][range.clone()], &v[1][range.clone()], &v[2][range]]
        }
        let n = first..first + count;
        let r = first * self.n_slips..(first + count) * self.n_slips;
        GridColumns {
            n_slips: self.n_slips,
            b3: cols(&self.b3, n),
            b1: cols(&self.b1, r.clone()),
            b2: cols(&self.b2, r),
        }
    }

    /// Number of fault normals.
    #[cfg(test)]
    pub(crate) fn n_normals(&self) -> usize {
        self.b3[0].len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aseis_core::geom::{dot, norm};

    #[test]
    fn sizes_match_hash_rot_inc() {
        // ncoor values documented in HASH rot.inc for these spacings.
        assert_eq!(RotationGrid::new(10.0).unwrap().len(), 4032);
        assert_eq!(RotationGrid::new(7.0).unwrap().len(), 10426);
        assert_eq!(RotationGrid::new(5.0).unwrap().len(), 31032);
        assert_eq!(RotationGrid::new(3.0).unwrap().len(), 141180);
        assert!(RotationGrid::new(2.0).unwrap().len() <= 472410);
    }

    #[test]
    fn rejects_bad_spacing() {
        for s in [0.0, -5.0, 0.5, f64::NAN, f64::INFINITY] {
            assert!(RotationGrid::new(s).is_err(), "{s}");
        }
    }

    #[test]
    fn frames_are_orthonormal() {
        let g = RotationGrid::new(7.0).unwrap();
        assert!(!g.is_empty());
        assert_eq!(g.spacing(), 7.0);
        assert_eq!(g.len(), g.n_normals() * g.n_slips());
        assert_eq!(g.n_slips(), 26);
        for i in 0..g.len() {
            let (b1, b2, b3) = (g.slip(i), g.null_axis(i), g.normal(i));
            for v in [&b1, &b2, &b3] {
                assert!((norm(v) - 1.0).abs() < 1e-12);
            }
            assert!(dot(&b1, &b3).abs() < 1e-12);
            assert!(dot(&b2, &b3).abs() < 1e-12);
            assert!((dot(&cross(&b3, &b1), &b2) - 1.0).abs() < 1e-12);
            assert!(b3[2] >= -1e-12, "normals on the lower hemisphere");
        }
        let (s, d, r) = g.sdr(0);
        assert!(s.is_finite() && d.abs() < 1e-9 && r.is_finite());
        // Column views cover whole normals.
        let c = g.columns(2, 3);
        assert_eq!(c.b3[0].len(), 3);
        assert_eq!(c.b1[2].len(), 3 * g.n_slips());
        assert_eq!(c.b2[1][0], g.null_axis(2 * g.n_slips())[1]);
        assert_eq!(c.b3[2][1], g.normal(3 * g.n_slips() + 5)[2]);
        assert_eq!(g.clone().with_baseline_kernels().isa(), Isa::Baseline);
    }
}
