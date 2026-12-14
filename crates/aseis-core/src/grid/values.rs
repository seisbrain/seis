//! Grid values borrowed from the caller, and the check before allocating a
//! grid.
//!
//! Large read-only grids are never copied: [`GridValues`] borrows `f32`
//! (the NonLinLoc file type, e.g. a memory-mapped `.buf`) or `f64` arrays
//! with any strides, and all arithmetic is in `f64`.

use ndarray::{Array3, ArrayView3};

use super::{GridError, Result};

/// Largest number of nodes of a grid this module allocates (grids read
/// into memory): 2^27 nodes, 1 GiB of `f64` (NonLinLoc's limit).
pub const MAX_GRID_NODES: usize = 1 << 27;

/// Check that a grid of `shape` with at most `max` nodes may be allocated
/// and return its number of nodes. Empty axes count as 1 in the check, so
/// an empty grid cannot have other axes beyond the limit (which ndarray
/// refuses).
pub fn check_alloc(shape: [usize; 3], max: usize, what: &str) -> Result<usize> {
    let fits = shape
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n.max(1)))
        .is_some_and(|n| n <= max);
    if !fits {
        return Err(GridError::InvalidGrid(format!(
            "{what} grid {shape:?} has more than {max} nodes"
        )));
    }
    Ok(shape.iter().product())
}

/// Scalar grid values: `f32` or `f64`, borrowed.
#[derive(Clone, Copy, Debug)]
pub enum GridValues<'a> {
    /// Single precision (NonLinLoc `FLOAT` files).
    F32(ArrayView3<'a, f32>),
    /// Double precision.
    F64(ArrayView3<'a, f64>),
}

impl<'a> From<ArrayView3<'a, f64>> for GridValues<'a> {
    fn from(a: ArrayView3<'a, f64>) -> Self {
        GridValues::F64(a)
    }
}

impl<'a> From<ArrayView3<'a, f32>> for GridValues<'a> {
    fn from(a: ArrayView3<'a, f32>) -> Self {
        GridValues::F32(a)
    }
}

impl GridValues<'_> {
    /// Shape `[nx, ny, nz]`.
    pub fn shape(&self) -> [usize; 3] {
        let d = match self {
            GridValues::F32(a) => a.dim(),
            GridValues::F64(a) => a.dim(),
        };
        [d.0, d.1, d.2]
    }

    /// Value at a node, in `f64`.
    #[inline]
    pub fn get(&self, i: [usize; 3]) -> f64 {
        match self {
            GridValues::F32(a) => f64::from(a[i]),
            GridValues::F64(a) => a[i],
        }
    }

    /// Owned `f64` copy.
    pub fn to_f64(&self) -> Array3<f64> {
        match self {
            GridValues::F32(a) => a.mapv(f64::from),
            GridValues::F64(a) => a.to_owned(),
        }
    }

    /// The values in C order as one slice, if `f32` and contiguous.
    pub fn as_slice_f32(&self) -> Option<&[f32]> {
        match self {
            GridValues::F32(a) => a.as_slice(),
            GridValues::F64(_) => None,
        }
    }

    /// The values in C order as one slice, if `f64` and contiguous.
    pub fn as_slice_f64(&self) -> Option<&[f64]> {
        match self {
            GridValues::F64(a) => a.as_slice(),
            GridValues::F32(_) => None,
        }
    }
}

/// Grid values read into memory.
#[derive(Clone, Debug, PartialEq)]
pub enum GridData {
    /// `FLOAT` file.
    F32(Array3<f32>),
    /// `DOUBLE` file.
    F64(Array3<f64>),
}

impl GridData {
    /// Borrowed view.
    pub fn view(&self) -> GridValues<'_> {
        match self {
            GridData::F32(a) => GridValues::F32(a.view()),
            GridData::F64(a) => GridValues::F64(a.view()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_limits() {
        let a64 = Array3::from_shape_fn((2, 3, 4), |(i, j, k)| (i + j + k) as f64 * 0.5);
        let a32 = a64.mapv(|v| v as f32);
        let (v64, v32) = (GridValues::from(a64.view()), GridValues::from(a32.view()));
        assert_eq!(v64.shape(), [2, 3, 4]);
        assert_eq!(v32.get([1, 2, 3]), 3.0);
        assert_eq!(v32.to_f64(), a64);
        assert_eq!(v64.to_f64(), a64);
        assert_eq!(v64.as_slice_f64().unwrap().len(), 24);
        assert_eq!(v32.as_slice_f32().unwrap()[23], 3.0);
        assert!(v64.as_slice_f32().is_none() && v32.as_slice_f64().is_none());
        // strided views have no slice
        let t = a64.view().reversed_axes();
        assert!(GridValues::from(t).as_slice_f64().is_none());
        assert_eq!(GridData::F32(a32.clone()).view().shape(), [2, 3, 4]);
        assert_eq!(GridData::F64(a64.clone()).view().get([0, 0, 1]), 0.5);
        assert!(check_alloc([1 << 20, 1 << 20, 1], MAX_GRID_NODES, "x").is_err());
        assert!(check_alloc([usize::MAX, 2, 1], MAX_GRID_NODES, "x").is_err());
        assert_eq!(check_alloc([2, 3, 4], 24, "x").unwrap(), 24);
        assert!(check_alloc([2, 3, 4], 23, "x").is_err());
        assert!(check_alloc([0, usize::MAX >> 1, 2], MAX_GRID_NODES, "x").is_err());
        assert_eq!(check_alloc([0, 5, 2], MAX_GRID_NODES, "x").unwrap(), 0);
    }
}
