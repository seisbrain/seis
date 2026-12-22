//! A spherical earth as a flat one: layers whose velocities and densities
//! change so that a flat stack of them has nearly the same dispersion, and
//! the correction of what remains (`sphere` of `srfdis96.f`, `sprayl` of
//! `srfdrr96.f` and `splove` of `srfdrl96.f`; Schwab and Knopoff 1972, with
//! the densities of Biswas 1972).

use crate::Wave;
use crate::layers::Layer;
use crate::partials::Partials;

/// The radius of the earth in km.
pub(crate) const RADIUS: f64 = 6371.0;

/// The thickness (km) that the half-space is given to flatten it.
const HALFSPACE: f64 = 1.0;

/// How the layers of one model were flattened.
#[derive(Clone, Debug)]
pub(crate) struct Flattening {
    /// Radius of the top of each layer, and of the bottom of the last.
    radius: Vec<f64>,
    /// The density of a layer falls with this power of its factor.
    power: f64,
    /// g in the correction sqrt(1 + (g c / 2 a ω)²).
    g: f64,
}

impl Flattening {
    /// Of `wave` in layers of these thicknesses (km).
    pub fn new(wave: Wave, layers: &[Layer<f64>]) -> Self {
        let (power, g) = match wave {
            Wave::Love => (5.0, 3.0),
            Wave::Rayleigh => (2.275, 1.0),
        };
        let mut radius = vec![RADIUS];
        let mut r = RADIUS;
        for (i, l) in layers.iter().enumerate() {
            r -= if i + 1 < layers.len() { l.d } else { HALFSPACE };
            radius.push(r);
        }
        Self { radius, power, g }
    }

    /// What the velocities of layer `i` are multiplied by: the ratio of the
    /// earth's radius to that of the middle of the layer.
    fn factor(&self, i: usize) -> f64 {
        2.0 * RADIUS / (self.radius[i] + self.radius[i + 1])
    }

    /// The flat layers.
    pub fn layers(&self, layers: &[Layer<f64>]) -> Vec<Layer<f64>> {
        let flat = |(i, l): (usize, &Layer<f64>)| {
            let f = self.factor(i);
            Layer {
                a: l.a * f,
                b: l.b * f,
                rho: l.rho * f.powf(-self.power),
                d: RADIUS * (self.radius[i] / self.radius[i + 1]).ln(),
            }
        };
        layers.iter().enumerate().map(flat).collect()
    }

    /// The phase and group velocities on the sphere of a mode that has
    /// velocities `c` and `u` in the flat layers.
    pub fn velocities(&self, omega: f64, c: f64, u: f64) -> (f64, f64) {
        let tm = self.correction(omega, c);
        (c / tm, u * tm)
    }

    fn correction(&self, omega: f64, c: f64) -> f64 {
        (1.0 + (self.g * c / (2.0 * RADIUS * omega)).powi(2)).sqrt()
    }

    /// The derivatives of [`Flattening::velocities`] to the properties of
    /// the spherical `layers`, from those to the properties of the flat
    /// ones.
    pub fn partials(
        &self,
        layers: &[Layer<f64>],
        omega: f64,
        (c, u): (f64, f64),
        flat: &Partials,
    ) -> Partials {
        let tm = self.correction(omega, c);
        let phase = self.of_layers(layers, &flat.phase);
        let group = self.of_layers(layers, &flat.group);
        // d(tm)/dc = (tm² - 1) / (c tm)
        let by_c = u * (tm * tm - 1.0) / (c * tm);
        let group = group.iter().zip(&phase).map(|(u_p, c_p)| Layer {
            a: tm * u_p.a + by_c * c_p.a,
            b: tm * u_p.b + by_c * c_p.b,
            rho: tm * u_p.rho + by_c * c_p.rho,
            d: tm * u_p.d + by_c * c_p.d,
        });
        Partials {
            group: group.collect(),
            phase: phase
                .iter()
                .map(|l| l.map(|c_p| c_p / (tm * tm * tm)))
                .collect(),
        }
    }

    /// The derivatives of a velocity in the flat layers to the properties
    /// of the spherical ones.
    ///
    /// A thicker layer moves every layer below it down, which changes their
    /// flat properties too. (The originals leave that out.)
    fn of_layers(&self, layers: &[Layer<f64>], flat: &[Layer<f64>]) -> Vec<Layer<f64>> {
        let last = layers.len() - 1;
        let mut out = flat.to_vec();
        let mut below = 0.0;
        for i in (0..layers.len()).rev() {
            let (l, f, Layer { a, b, rho, d }) = (&layers[i], self.factor(i), flat[i]);
            let (top, bottom) = (self.radius[i], self.radius[i + 1]);
            let density = f.powf(-self.power);
            // to the factor, and to the depth of the layer's middle
            let by_factor = l.a * a + l.b * b - self.power * l.rho * density / f * rho;
            let by_depth = by_factor * f * f / RADIUS;
            let thickness = if i < last {
                RADIUS / bottom * d + 0.5 * by_depth + below
            } else {
                0.0
            };
            out[i] = Layer {
                a: f * a,
                b: f * b,
                rho: density * rho,
                d: thickness,
            };
            below += by_depth + RADIUS * (1.0 / bottom - 1.0 / top) * d;
        }
        out
    }
}
