//! 1D layered velocity models and model grids (Vel2Grid; `velmod.c`
//! `get_layer_vel` and `Vel2Grid1.c` `VelModToGrid3d`).

use ndarray::Array3;

use crate::GridGeometry;
use crate::error::{Result, invalid};
use crate::grid::GridValues;
use seis_core::units::in_m;

/// One `LAYER` statement: velocities (km/s) and density at the layer top
/// and their depth gradients (per km).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Depth of the layer top (km).
    pub depth: f64,
    /// P velocity at the top.
    pub vp: f64,
    /// P velocity gradient.
    pub vp_grad: f64,
    /// S velocity at the top.
    pub vs: f64,
    /// S velocity gradient.
    pub vs_grad: f64,
    /// Density at the top.
    pub density: f64,
    /// Density gradient.
    pub density_grad: f64,
}

impl Layer {
    /// Constant-velocity layer.
    pub fn constant(depth: f64, vp: f64, vs: f64) -> Self {
        Self {
            depth,
            vp,
            vp_grad: 0.0,
            vs,
            vs_grad: 0.0,
            density: 2.7,
            density_grad: 0.0,
        }
    }
}

/// Wave type of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaveType {
    /// Compressional.
    P,
    /// Shear.
    S,
}

impl WaveType {
    /// Parse "P" or "S".
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "P" => Ok(WaveType::P),
            "S" => Ok(WaveType::S),
            _ => invalid(format!("wave type {s:?} is not P or S")),
        }
    }

    /// "P" or "S".
    pub fn as_str(self) -> &'static str {
        match self {
            WaveType::P => "P",
            WaveType::S => "S",
        }
    }
}

/// Velocity at `depth` of a layered model (`get_layer_vel`): the deepest
/// layer whose top is not below `depth` (in input order), with its
/// gradient; above the first layer the first layer is extrapolated.
/// Returns `None` for an empty model.
pub fn layer_velocity(layers: &[Layer], depth: f64, wave: WaveType) -> Option<f64> {
    if layers.is_empty() {
        return None;
    }
    let mut n = 0;
    while n < layers.len() - 1 && depth >= layers[n + 1].depth {
        n += 1;
    }
    let l = &layers[n];
    Some(match wave {
        WaveType::P => l.vp + l.vp_grad * (depth - l.depth),
        WaveType::S => l.vs + l.vs_grad * (depth - l.depth),
    })
}

/// Build a model grid (Vel2Grid) of the type `SLOW_LEN`, which Grid2Time
/// needs: the slowness times the node spacing (s). Velocities are evaluated at the cell
/// centres `origin + spacing/2 + i*spacing` (staggered grid), so node
/// `(ix, iy, iz)` holds the value of the cell extending from it in +x, +y
/// and +z. Errors on an empty model, a negative velocity or more than
/// [`crate::MAX_GRID_NODES`] nodes.
pub fn vel2grid(layers: &[Layer], geometry: &GridGeometry, wave: WaveType) -> Result<Array3<f64>> {
    geometry.validate()?;
    crate::grid::check_alloc(geometry.shape, "model grid")?;
    if layers.is_empty() {
        return invalid("velocity model has no layers");
    }
    let [nx, ny, nz] = geometry.shape;
    let dx = geometry.spacing[0];
    // One column suffices for a 1D model: the value depends on depth only.
    let mut column = Vec::with_capacity(nz);
    let mut zdepth = geometry.origin[2] + geometry.spacing[2] / 2.0;
    for _ in 0..nz {
        let vel = layer_velocity(layers, zdepth, wave).unwrap_or(-1.0);
        if vel < 0.0 || vel.is_nan() {
            return invalid(format!(
                "velocity {} m/s < 0 at depth {} m",
                in_m(vel),
                in_m(zdepth)
            ));
        }
        column.push(dx / vel);
        zdepth += geometry.spacing[2];
    }
    Ok(Array3::from_shape_fn((nx, ny, nz), |(_, _, iz)| column[iz]))
}

/// The velocities of a 3D model on its grid's nodes (`f32` or `f64`, any
/// strides) as they are, for a model grid of node spacing `dx`. The values are
/// NonLinLoc's cell values, as [`vel2grid`] makes them: the value at a node is
/// the velocity of the cell that extends from it in +x, +y and +z. Errors on a
/// velocity that is not finite and positive (with its node), a spacing that is
/// not, or more than [`crate::MAX_GRID_NODES`] nodes.
pub fn node_velocities(velocity: GridValues, dx: f64) -> Result<Array3<f64>> {
    if !(dx.is_finite() && dx > 0.0) {
        return invalid(format!("node spacing {dx} must be finite and > 0"));
    }
    crate::grid::check_alloc(velocity.shape(), "model grid")?;
    let bad = |v: f64| !(v.is_finite() && v > 0.0);
    let first_bad = match velocity {
        GridValues::F32(a) => a
            .indexed_iter()
            .map(|(i, &v)| (i, f64::from(v)))
            .find(|&(_, v)| bad(v)),
        GridValues::F64(a) => a
            .indexed_iter()
            .map(|(i, &v)| (i, v))
            .find(|&(_, v)| bad(v)),
    };
    if let Some((i, v)) = first_bad {
        return invalid(format!("velocity {v} at node {i:?} must be finite and > 0"));
    }
    Ok(match velocity {
        GridValues::F32(a) => a.mapv(f64::from),
        GridValues::F64(a) => a.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer from the 7 values of a `LAYER` statement.
    fn layer([depth, vp, vp_grad, vs, vs_grad, density, density_grad]: [f64; 7]) -> Layer {
        Layer {
            depth,
            vp,
            vp_grad,
            vs,
            vs_grad,
            density,
            density_grad,
        }
    }

    fn model() -> Vec<Layer> {
        vec![
            layer([0.0, 5.0, 0.1, 3.0, 0.05, 2.7, 0.0]),
            layer([10.0, 6.0, 0.0, 3.5, 0.0, 2.8, 0.0]),
        ]
    }

    #[test]
    fn layer_lookup() {
        let m = model();
        assert_eq!(layer_velocity(&m, -1.0, WaveType::P), Some(4.9));
        assert_eq!(layer_velocity(&m, 5.0, WaveType::P), Some(5.5));
        assert_eq!(layer_velocity(&m, 5.0, WaveType::S), Some(3.25));
        assert_eq!(layer_velocity(&m, 10.0, WaveType::P), Some(6.0));
        assert_eq!(layer_velocity(&m, 20.0, WaveType::S), Some(3.5));
        assert_eq!(layer_velocity(&[], 1.0, WaveType::P), None);
        assert_eq!(WaveType::S.as_str(), "S");
        assert_eq!(Layer::constant(1.0, 2.0, 1.0).vs, 1.0);
    }

    #[test]
    fn grid_values() {
        let g = GridGeometry::new([2, 3, 4], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]).unwrap();
        let m = model();
        let slow = vel2grid(&m, &g, WaveType::P).unwrap();
        assert_eq!(slow.dim(), (2, 3, 4));
        // cell centre depth 1 -> v = 5.1
        assert!((slow[[1, 2, 0]] - 2.0 / 5.1).abs() < 1e-12);
        assert_eq!(WaveType::parse("S").unwrap().as_str(), "S");
        assert!(WaveType::parse("X").is_err());
        assert!(vel2grid(&[], &g, WaveType::P).is_err());
        let neg = vec![layer([0.0, 1.0, -1.0, 1.0, 0.0, 2.7, 0.0])];
        assert_eq!(
            vel2grid(&neg, &g, WaveType::P).unwrap_err().to_string(),
            "invalid parameter: velocity -2000 m/s < 0 at depth 3000 m"
        );
        let huge = GridGeometry::new([1 << 10, 1 << 10, 1 << 8], [0.0; 3], [1.0; 3]).unwrap();
        assert!(vel2grid(&model(), &huge, WaveType::P).is_err());
    }

    /// The values follow their nodes whatever the strides, and float32
    /// velocities are widened.
    #[test]
    fn three_d_model_of_any_layout() {
        let v = Array3::from_shape_fn((3, 4, 9), |(i, j, k)| 5.1 + (i + 7 * j + 31 * k) as f64);
        let got = node_velocities(GridValues::F64(v.slice(ndarray::s![.., ..;-1, ..])), 0.5);
        assert_eq!(got.unwrap()[[1, 0, 3]], v[[1, 3, 3]]);
        let v32 = v.mapv(|v| v as f32);
        let got = node_velocities(GridValues::F32(v32.view()), 0.5).unwrap();
        assert_eq!(got, v32.mapv(f64::from));
    }

    #[test]
    fn three_d_model_errors() {
        let mut v = Array3::from_elem((2, 2, 2), 5.0);
        let ok = |v: &Array3<f64>, dx| node_velocities(GridValues::F64(v.view()), dx);
        assert!(ok(&v, 1.0).is_ok());
        for dx in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(ok(&v, dx).is_err(), "{dx}");
        }
        for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            v[[1, 0, 1]] = bad;
            let e = ok(&v, 1.0).unwrap_err().to_string();
            assert!(e.contains("(1, 0, 1)"), "{e}");
        }
        let v32 = Array3::from_elem((1, 1, 2), f32::NAN);
        assert!(node_velocities(GridValues::F32(v32.view()), 1.0).is_err());
        // the node count is checked before anything is read or allocated
        let one = [5.0f64];
        use ndarray::ShapeBuilder;
        let huge = ndarray::ArrayView3::from_shape((1 << 14, 1 << 14, 2).strides((0, 0, 0)), &one)
            .unwrap();
        let e = node_velocities(GridValues::F64(huge), 1.0);
        assert!(e.unwrap_err().to_string().contains("nodes"));
    }
}
