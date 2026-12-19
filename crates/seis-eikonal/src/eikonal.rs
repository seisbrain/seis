//! Conventions shared by the travel-time solvers ([`crate::fmm`] and
//! [`crate::plfd`]): input checks, the cells holding the source and the
//! axes of a plane.

use crate::error::{EikonalError, Result};

/// Checks of one solve: the grid shape and the source ([`check_grid`]) and
/// the slowness values ([`check_slowness`]).
pub(crate) fn check_input<'a>(
    n: &[usize],
    source: &[f64],
    hs: impl Iterator<Item = &'a f64>,
) -> Result<()> {
    check_grid(n, source)?;
    check_slowness(hs, n)
}

/// At least 2 nodes per axis and the source (grid-index units) inside.
pub(crate) fn check_grid(n: &[usize], source: &[f64]) -> Result<()> {
    if n.iter().any(|&n| n < 2) {
        return Err(EikonalError::Eikonal(format!(
            "grid {n:?} needs at least 2 nodes per axis"
        )));
    }
    if source
        .iter()
        .zip(n)
        .all(|(&s, &n)| s >= 0.0 && s <= (n - 1) as f64)
    {
        Ok(())
    } else {
        Err(EikonalError::OutsideGrid(format!(
            "source {source:?} not inside grid of {n:?} nodes"
        )))
    }
}

/// Slowness values must be finite and non-negative, not subnormal (which
/// the refined grids' fractions of a cell can round to zero), and small
/// enough that times across a grid of `shape` (at most the largest value
/// times the nodes per axis summed, along the grid edges) and their
/// factors stay well within the float32 range.
pub fn check_slowness<'a>(hs: impl Iterator<Item = &'a f64>, shape: &[usize]) -> Result<()> {
    let mut max: f64 = 0.0;
    for &v in hs {
        if !(v.is_finite() && v >= 0.0) {
            return Err(EikonalError::Eikonal(
                "slowness values must be finite and non-negative".into(),
            ));
        }
        if v != 0.0 && !v.is_normal() {
            return Err(EikonalError::Eikonal(format!(
                "slowness {v:e} is subnormal (use 0 or at least {:e})",
                f64::MIN_POSITIVE
            )));
        }
        max = max.max(v);
    }
    let extent: f64 = shape.iter().map(|&n| n as f64).sum();
    if max * extent > f64::from(f32::MAX) / 16.0 {
        return Err(EikonalError::Eikonal(format!(
            "slowness {max} too large for float32 times"
        )));
    }
    Ok(())
}

/// The cells (low corners, inclusive) along an axis of `n >= 2` nodes that
/// hold a source at coordinate `src` in `[0, n-1]`: a node takes the
/// cells on both sides of it that exist.
pub(crate) fn source_cells(src: f64, n: usize) -> [usize; 2] {
    debug_assert!(n >= 2 && (0.0..=(n - 1) as f64).contains(&src));
    let k = src.floor() as usize;
    if src == k as f64 {
        [k.saturating_sub(1), k.min(n - 2)]
    } else {
        [k, k]
    }
}

/// The in-plane axes of a plane normal to axis `a`.
#[inline(always)]
pub(crate) const fn other_axes(a: usize) -> (usize, usize) {
    match a {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slowness_of_any_shape_is_checked() {
        check_slowness([0.0, 0.2].iter(), &[2, 3]).unwrap();
        // (Sides whose sum overflows.)
        check_slowness([0.2].iter(), &[usize::MAX; 2]).unwrap();
        for (hs, shape) in [(f64::NAN, 2), (-0.1, 2), (1e-310, 2), (1e300, 2)] {
            let err = check_slowness([hs].iter(), &[shape, shape]).unwrap_err();
            assert!(matches!(err, EikonalError::Eikonal(_)), "{err}");
        }
    }

    #[test]
    fn source_cells_at_nodes_and_between() {
        assert_eq!(source_cells(0.0, 5), [0, 0]);
        assert_eq!(source_cells(2.0, 5), [1, 2]);
        assert_eq!(source_cells(4.0, 5), [3, 3]);
        assert_eq!(source_cells(2.5, 5), [2, 2]);
        assert_eq!(source_cells(1.0, 2), [0, 0]);
    }
}
