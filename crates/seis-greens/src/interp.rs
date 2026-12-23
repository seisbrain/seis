//! Interpolation weights on the rectilinear grid of a layered store:
//! source depth, receiver depth and distance.

use crate::error::{GreensError, Result, invalid};

/// How to interpolate between grid nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Linear in each axis (trilinear).
    Linear,
    /// The nearest node (the lower one at a tie).
    Nearest,
}

impl Method {
    /// The method of a name, ``"linear"`` or ``"nearest"``.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "linear" => Ok(Self::Linear),
            "nearest" => Ok(Self::Nearest),
            _ => Err(invalid(format!(
                "interpolation: must be 'linear' or 'nearest', got {name:?}"
            ))),
        }
    }
}

/// The axes' names, for messages.
pub const AXES: [&str; 3] = ["source_depth", "receiver_depth", "distance"];

/// The nodes around a point (up to 8) and their weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corners {
    /// The node of each corner: an index into each axis.
    pub index: [[usize; 3]; 8],
    /// The weight of each corner.
    pub weight: [f64; 8],
    /// The number of corners used.
    pub count: usize,
}

/// Checks an axis: non-empty, finite, strictly increasing.
pub fn check_axis(values: &[f64], name: &str) -> Result<()> {
    if values.is_empty() {
        return Err(invalid(format!("the {name} axis must not be empty")));
    }
    seis_check::all_finite(name, values)?;
    if values.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(format!("the {name} axis must increase strictly")));
    }
    Ok(())
}

/// The nodes and weights of `x` on one axis: one node, or two.
fn axis(values: &[f64], x: f64, method: Method, name: &str) -> Result<[(usize, f64); 2]> {
    let (lo, hi) = (values[0], values[values.len() - 1]);
    let tol = 1e-9 * (hi - lo).abs().max(x.abs()).max(1.0);
    if !x.is_finite() || x < lo - tol || x > hi + tol {
        return Err(GreensError::OutOfRange(format!(
            "{name} {x} is outside the store ({lo} to {hi})"
        )));
    }
    // The first node above x (at least 1, at most len - 1).
    let i = values
        .partition_point(|&v| v <= x)
        .clamp(1, values.len().max(2) - 1);
    if values.len() == 1 {
        return Ok([(0, 1.0), (0, 0.0)]);
    }
    let (a, b) = (values[i - 1], values[i]);
    let f = ((x - a) / (b - a)).clamp(0.0, 1.0);
    Ok(match method {
        Method::Nearest if f <= 0.5 => [(i - 1, 1.0), (i, 0.0)],
        Method::Nearest => [(i, 1.0), (i - 1, 0.0)],
        Method::Linear => [(i - 1, 1.0 - f), (i, f)],
    })
}

/// The corners of `point` (source depth, receiver depth, distance) on
/// `axes`, with zero-weight corners left out.
pub fn corners(axes: [&[f64]; 3], point: [f64; 3], method: Method) -> Result<Corners> {
    for (a, name) in axes.iter().zip(AXES) {
        check_axis(a, name)?;
    }
    let w: Vec<[(usize, f64); 2]> = (0..3)
        .map(|a| axis(axes[a], point[a], method, AXES[a]))
        .collect::<Result<_>>()?;
    let mut out = Corners {
        index: [[0; 3]; 8],
        weight: [0.0; 8],
        count: 0,
    };
    for &(i, wi) in &w[0] {
        for &(j, wj) in &w[1] {
            for &(k, wk) in &w[2] {
                let weight = wi * wj * wk;
                if weight != 0.0 {
                    out.index[out.count] = [i, j, k];
                    out.weight[out.count] = weight;
                    out.count += 1;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const SD: [f64; 3] = [1000.0, 2000.0, 4000.0];
    const RD: [f64; 1] = [0.0];
    const D: [f64; 4] = [0.0, 100.0, 200.0, 300.0];

    #[test]
    fn names() {
        assert_eq!(Method::from_name("linear").unwrap(), Method::Linear);
        assert_eq!(Method::from_name("nearest").unwrap(), Method::Nearest);
        assert!(Method::from_name("cubic").is_err());
    }

    #[test]
    fn linear_weights() {
        let c = corners([&SD, &RD, &D], [1500.0, 0.0, 250.0], Method::Linear).unwrap();
        assert_eq!(c.count, 4);
        assert_relative_eq!(c.weight[..4].iter().sum::<f64>(), 1.0);
        assert_eq!(c.index[0], [0, 0, 2]);
        assert_relative_eq!(c.weight[0], 0.25);
        // On a node: one corner.
        let c = corners([&SD, &RD, &D], [4000.0, 0.0, 300.0], Method::Linear).unwrap();
        assert_eq!(c.count, 1);
        assert_eq!(c.index[0], [2, 0, 3]);
        let c = corners([&SD, &RD, &D], [1000.0, 0.0, 0.0], Method::Linear).unwrap();
        assert_eq!((c.count, c.index[0]), (1, [0, 0, 0]));
    }

    #[test]
    fn nearest_weights() {
        let c = corners([&SD, &RD, &D], [1500.0, 0.0, 260.0], Method::Nearest).unwrap();
        assert_eq!(c.count, 1);
        assert_eq!(c.index[0], [0, 0, 3]);
        let c = corners([&SD, &RD, &D], [1600.0, 0.0, 240.0], Method::Nearest).unwrap();
        assert_eq!(c.index[0], [1, 0, 2]);
    }

    #[test]
    fn out_of_range() {
        let e = corners([&SD, &RD, &D], [500.0, 0.0, 0.0], Method::Linear).unwrap_err();
        assert!(matches!(e, GreensError::OutOfRange(m) if m.contains("source_depth")));
        assert!(corners([&SD, &RD, &D], [1000.0, 1.0, 0.0], Method::Linear).is_err());
        assert!(corners([&SD, &RD, &D], [1000.0, 0.0, f64::NAN], Method::Linear).is_err());
        // Within the tolerance of an end.
        assert!(
            corners(
                [&SD, &RD, &D],
                [1000.0, 1e-12, 300.0 + 1e-8],
                Method::Linear
            )
            .is_ok()
        );
    }

    #[test]
    fn axis_checks() {
        assert!(check_axis(&[], "x").is_err());
        assert!(check_axis(&[1.0, 1.0], "x").is_err());
        assert!(check_axis(&[f64::NAN], "x").is_err());
        assert!(check_axis(&[0.0, 1.0], "x").is_ok());
        let p = [0.0, 0.0, 0.0];
        assert!(corners([&[], &[0.0], &[0.0]], p, Method::Linear).is_err());
        assert!(corners([&[0.0], &[1.0, 0.0], &[0.0]], p, Method::Linear).is_err());
    }
}
