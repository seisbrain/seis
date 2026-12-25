//! The layered model in hspec96's working units (km, km/s, g/cm³) and the
//! insertion of source and receiver depths as layer boundaries
//! (`insert`, `srclyr` and `velbnd` of `hspec96.f`).

use crate::Error;

/// One constant layer in km, km/s and g/cm³, with inverse quality factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Layer {
    /// Thickness in km (0 for the half-space).
    pub d: f64,
    /// P velocity in km/s.
    pub a: f64,
    /// S velocity in km/s.
    pub b: f64,
    /// Density in g/cm³.
    pub rho: f64,
    /// 1/Qp (0: no attenuation).
    pub qa: f64,
    /// 1/Qs (0: no attenuation).
    pub qb: f64,
}

/// A depth closer than this (km) to a layer boundary is on it. hspec96
/// compares single-precision sums exactly; a relative tolerance keeps the
/// float64 sums of thicknesses from creating slivers.
const ON_BOUNDARY: f64 = 1.0e-9;

/// A layered model over a half-space, in SI units as given by the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// Depth of the top of each layer in m, strictly increasing. The first
    /// top is the free surface, from which source and receiver depths are
    /// measured; the last layer is the half-space.
    pub top: Vec<f64>,
    /// P velocity in m/s.
    pub vp: Vec<f64>,
    /// S velocity in m/s.
    pub vs: Vec<f64>,
    /// Density in kg/m³.
    pub density: Vec<f64>,
    /// P quality factor (positive; `f64::INFINITY` for none).
    pub qp: Vec<f64>,
    /// S quality factor (positive; `f64::INFINITY` for none).
    pub qs: Vec<f64>,
}

impl Model {
    /// Check the model: equal non-zero lengths, finite tops strictly
    /// increasing, finite positive velocities with `vs < vp` (no fluid
    /// layers), positive density and positive Q.
    pub fn validate(&self) -> Result<(), Error> {
        let n = self.top.len();
        if n == 0 {
            return Err(Error::Input("the model needs at least one layer".into()));
        }
        let lens = [
            self.vp.len(),
            self.vs.len(),
            self.density.len(),
            self.qp.len(),
            self.qs.len(),
        ];
        if lens.iter().any(|&l| l != n) {
            return Err(Error::Input(
                "top, vp, vs, density, qp and qs must have the same length".into(),
            ));
        }
        for i in 0..n {
            let (vp, vs) = (self.vp[i], self.vs[i]);
            if !self.top[i].is_finite() {
                return Err(Error::Input("layer tops must be finite".into()));
            }
            if i > 0 && self.top[i] <= self.top[i - 1] {
                return Err(Error::Input(
                    "layer tops must be strictly increasing".into(),
                ));
            }
            if !(vp.is_finite() && vp > 0.0) {
                return Err(Error::Input("vp must be finite and positive".into()));
            }
            if !(vs.is_finite() && vs < vp) {
                return Err(Error::Input("vs must be finite and smaller than vp".into()));
            }
            if vs <= 1.0e-4 * vp {
                return Err(Error::Input(
                    "fluid layers (vs = 0) are not supported yet".into(),
                ));
            }
            let rho = self.density[i];
            if !(rho.is_finite() && rho > 0.0) {
                return Err(Error::Input("density must be finite and positive".into()));
            }
            if !(self.qp[i] > 0.0 && self.qs[i] > 0.0) {
                return Err(Error::Input(
                    "qp and qs must be positive (infinity for no attenuation)".into(),
                ));
            }
        }
        Ok(())
    }

    /// The model in working units: thicknesses in km (the half-space 0).
    pub(crate) fn layers(&self) -> Vec<Layer> {
        let n = self.top.len();
        (0..n)
            .map(|i| Layer {
                d: if i + 1 < n {
                    (self.top[i + 1] - self.top[i]) / 1000.0
                } else {
                    0.0
                },
                a: self.vp[i] / 1000.0,
                b: self.vs[i] / 1000.0,
                rho: self.density[i] / 1000.0,
                qa: 1.0 / self.qp[i],
                qb: 1.0 / self.qs[i],
            })
            .collect()
    }
}

/// Whether two depths (km) are the same boundary.
pub(crate) fn same_depth(a: f64, b: f64) -> bool {
    (a - b).abs() <= ON_BOUNDARY * b.max(1.0)
}

/// Split a layer so that `dph` (km, at or below the surface) is the top of
/// a layer (`insert` of `hspec96.f`). The half-space (thickness 0) is
/// extended down to a depth below its top, leaving a new zero-thickness
/// half-space there.
pub(crate) fn insert(layers: &mut Vec<Layer>, dph: f64) {
    if dph <= 0.0 {
        return;
    }
    let mmax = layers.len();
    let tol = ON_BOUNDARY * dph.max(1.0);
    let mut dep = 0.0;
    let mut dphh = -1.0;
    let mut ls = 0;
    for (m, layer) in layers.iter_mut().enumerate() {
        if m + 1 == mmax && (layer.d <= 0.0 || dep + layer.d - dph < 0.0) {
            layer.d = dph - dep;
        }
        dep += layer.d;
        dphh = dep - dph;
        ls = m;
        if dphh >= -tol {
            break;
        }
    }
    if dphh.abs() <= tol && ls + 1 != mmax {
        return;
    }
    let mut below = layers[ls];
    below.d = dphh.max(0.0);
    layers[ls].d -= below.d;
    layers.insert(ls + 1, below);
    let last = layers.len() - 1;
    if layers[last].d < 0.0 {
        layers[last].d = 0.0;
    }
}

/// The 1-based index of the layer whose top is at `depth` (km), after
/// [`insert`] (`srclyr` of `hspec96.f`); 1 at the surface.
pub(crate) fn layer_index(layers: &[Layer], depth: f64) -> usize {
    if depth <= 0.0 {
        return 1;
    }
    let mut dep = 0.0;
    let mut lmax = 1;
    for m in 2..=layers.len() {
        dep += layers[m - 2].d;
        lmax = m;
        // the tolerance of `insert`, which put a top here (srclyr's,
        // 1e-4 of the layer above, can pick a different top nearby)
        if (dep - depth).abs() <= ON_BOUNDARY * depth.max(1.0) {
            break;
        }
    }
    lmax
}

/// The slowest velocity of the model (km/s), which bounds the
/// wavenumbers: the smallest S velocity. `velbnd` (`legacy`) takes the P
/// velocity of a layer with an S velocity of 0.1 km/s or less, as for a
/// fluid, which leaves slow S waves out of the integration.
pub(crate) fn slowest(layers: &[Layer], legacy: bool) -> f64 {
    layers
        .iter()
        .map(|l| if legacy && l.b <= 0.1 { l.a } else { l.b })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Vec<Layer> {
        let l = |d, a| Layer {
            d,
            a,
            b: a / 1.8,
            rho: 2.7,
            qa: 0.0,
            qb: 0.0,
        };
        vec![l(5.0, 5.0), l(10.0, 6.0), l(0.0, 7.0)]
    }

    #[test]
    fn insert_inside_a_layer_splits_it() {
        let mut m = model();
        insert(&mut m, 8.0);
        let d: Vec<f64> = m.iter().map(|l| l.d).collect();
        assert_eq!(d, vec![5.0, 3.0, 7.0, 0.0]);
        assert_eq!(layer_index(&m, 8.0), 3);
        assert_eq!(m[1].a, m[2].a);
    }

    #[test]
    fn insert_on_a_boundary_or_at_the_surface_keeps_the_layers() {
        let mut m = model();
        insert(&mut m, 5.0);
        insert(&mut m, 0.0);
        assert_eq!(m.len(), 3);
        assert_eq!(layer_index(&m, 5.0), 2);
        assert_eq!(layer_index(&m, 0.0), 1);
    }

    #[test]
    fn insert_in_the_half_space_extends_it() {
        let mut m = model();
        insert(&mut m, 20.0);
        let d: Vec<f64> = m.iter().map(|l| l.d).collect();
        assert_eq!(d, vec![5.0, 10.0, 5.0, 0.0]);
        assert_eq!(layer_index(&m, 20.0), 4);
        let mut m = model();
        insert(&mut m, 15.0);
        let d: Vec<f64> = m.iter().map(|l| l.d).collect();
        assert_eq!(d, vec![5.0, 10.0, 0.0]);
        assert_eq!(layer_index(&m, 15.0), 3);
    }

    #[test]
    fn lookup_uses_the_insertion_tolerance() {
        // a thin layer under a thick one: srclyr's tolerance (1e-4 of the
        // layer above, 1 m here) would take 10.0005 km for the top at 10
        let l = |d, a| Layer {
            d,
            a,
            b: a / 1.8,
            rho: 2.7,
            qa: 0.0,
            qb: 0.0,
        };
        let mut m = vec![l(10.0, 5.0), l(0.0005, 3.0), l(0.0, 7.0)];
        insert(&mut m, 10.0005);
        assert_eq!(m.len(), 3);
        assert_eq!(layer_index(&m, 10.0005), 3);
        assert_eq!(layer_index(&m, 10.0), 2);
        // slow S waves bound the wavenumbers unless legacy
        let slow = [l(0.0, 1.8)].map(|mut x| {
            x.b = 0.075;
            x
        });
        assert_eq!(slowest(&slow, false), 0.075);
        assert_eq!(slowest(&slow, true), 1.8);
    }

    #[test]
    fn validate_refuses_bad_models() {
        let good = Model {
            top: vec![0.0, 1000.0],
            vp: vec![5000.0, 6000.0],
            vs: vec![2900.0, 3500.0],
            density: vec![2600.0, 2700.0],
            qp: vec![f64::INFINITY, 500.0],
            qs: vec![f64::INFINITY, 250.0],
        };
        assert!(good.validate().is_ok());
        let layers = good.layers();
        assert_eq!(layers[0].d, 1.0);
        assert_eq!(layers[0].qa, 0.0);
        assert_eq!(layers[1].qb, 1.0 / 250.0);
        assert_eq!(slowest(&layers, false), 2.9);
        type Edit = Box<dyn Fn(&mut Model)>;
        let cases: Vec<Edit> = vec![
            Box::new(|m| m.top.clear()),
            Box::new(|m| m.vp.pop().map(|_| ()).unwrap()),
            Box::new(|m| m.top[0] = f64::NAN),
            Box::new(|m| m.top[1] = 0.0),
            Box::new(|m| m.vp[0] = -1.0),
            Box::new(|m| m.vs[0] = 6000.0),
            Box::new(|m| m.vs[0] = 0.0),
            Box::new(|m| m.density[0] = 0.0),
            Box::new(|m| m.qs[0] = 0.0),
        ];
        for case in cases {
            let mut m = good.clone();
            case(&mut m);
            assert!(m.validate().is_err());
        }
    }
}
