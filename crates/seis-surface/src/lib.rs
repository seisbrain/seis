//! Dispersion of surface waves in a layered earth: the phase and group
//! velocities of the modes of Rayleigh and Love waves, and their partial
//! derivatives to the properties of each layer, as `srfdis96`, `srfdrr96`
//! and `srfdrl96` of Computer Programs in Seismology by Robert B. Herrmann
//! compute them.
//!
//! Herrmann, R. B. (2013). Computer Programs in Seismology: An evolving
//! tool for instruction and research. Seismological Research Letters, 84,
//! 1081-1088, doi:10.1785/0220110096.
//!
//! The originals are distributed under the MIT License
//! (<https://github.com/rbherrmann/ComputerProgramsSeismology>), whose
//! notice is kept here and in `LICENSE-CPS`:
//!
//! > Copyright (c) 2024 Robert B. Herrmann
//! >
//! > Permission is hereby granted, free of charge, to any person obtaining
//! > a copy of this software and associated documentation files (the
//! > "Software"), to deal in the Software without restriction, including
//! > without limitation the rights to use, copy, modify, merge, publish,
//! > distribute, sublicense, and/or sell copies of the Software, and to
//! > permit persons to whom the Software is furnished to do so, subject to
//! > the following conditions:
//! >
//! > The above copyright notice and this permission notice shall be
//! > included in all copies or substantial portions of the Software.
//! >
//! > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! > EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//! > MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//! > IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! > CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! > TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//! > SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//!
//! The rest of seis is GPL-3.0-only, and so is this crate as a whole.
//!
//! Only part of the originals is ported: the equations of the waves in a
//! layer (Haskell, 1953; Dunkin, 1965) and the flattening of a spherical
//! earth (Schwab and Knopoff, 1972; Biswas, 1972). The rest is written from
//! published methods:
//!
//! * The modes are found by counting them (Wittrick and Williams, 1971,
//!   doi:10.1093/qjmam/24.3.263) and refined by Brent's method. `nevill`,
//!   the root refinement of `srfdis96.f`, whose origin isn't known, isn't
//!   ported.
//! * The derivatives are those of the period equation (Novotný, 1970,
//!   doi:10.1007/BF02585549; Cercato, 2007,
//!   doi:10.1111/j.1365-246X.2007.03383.x), and for the group velocity
//!   those along the dispersion curve (Rodi and others, 1975,
//!   doi:10.1785/BSSA0650051105).
//!
//! So the results differ where `srfdis96` goes wrong. It raises the
//! velocity in steps and misses two modes that lie within one, and then
//! gives the modes above them the wrong numbers. `docs/about/surface.qmd`
//! has an example, `PORTING.md` every other difference.
//!
//! * [`dispersion`]: the velocities of the modes at each period.
//! * [`sensitivity`]: the same with their partial derivatives.

mod flatten;
mod jet;
mod layers;
mod modes;
mod partials;

use std::f64::consts::PI;

use rayon::prelude::*;
use seis_check::{Rows, check_size, checked_product, each, require};

pub use seis_check::{CheckError, Result};

use flatten::Flattening;
use layers::{Layer, Love, Point, Rayleigh, Stack, Waves, half_waves};
use partials::{Partials, group_velocity, partials, slope};

/// Largest number of values of one output array.
pub const MAX_VALUES: usize = 10_000_000;

/// Largest number of layers of a model.
pub const MAX_LAYERS: usize = 10_000;

/// Largest thickness of a model in half vertical wavelengths of its S waves,
/// which is about the number of its modes at that period.
pub const MAX_HALF_WAVES: f64 = 10_000.0;

/// Largest thickness of a model in radians of its slowest wave, by which the
/// waves can decay. The derivatives of the group velocity lose digits with
/// its square: here they are good to 1e-5 if vp is 1.4 vs or more, and to a
/// few parts in 100 if it is hardly more than vs.
pub const MAX_RADIANS: f64 = 1e5;

/// The kind of surface wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wave {
    /// Vertical and radial motion.
    Rayleigh,
    /// Transverse motion.
    Love,
}

impl Wave {
    /// The name: `"rayleigh"` or `"love"`.
    pub fn name(self) -> &'static str {
        match self {
            Wave::Rayleigh => "rayleigh",
            Wave::Love => "love",
        }
    }

    /// The wave of a name (see [`Wave::name`]).
    pub fn from_name(name: &str) -> Option<Wave> {
        [Wave::Rayleigh, Wave::Love]
            .into_iter()
            .find(|w| w.name() == name)
    }
}

/// What to compute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// The kind of wave.
    pub wave: Wave,
    /// The number of modes, from the fundamental up.
    pub n_modes: usize,
    /// Whether the layers are shells of a sphere of 6371 km.
    pub spherical: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            wave: Wave::Rayleigh,
            n_modes: 1,
            spherical: false,
        }
    }
}

impl Params {
    /// Check the parameters that need no data.
    pub fn validate(&self) -> Result<()> {
        let n = self.n_modes;
        require("n_modes", n, n > 0, "must be at least 1").map(drop)
    }
}

/// Layers over a half-space, in SI units.
#[derive(Clone, Copy, Debug)]
pub struct Model<'a> {
    /// Depth of the top of each layer in m, increasing. The first is the
    /// free surface, the last layer is the half-space.
    pub top: &'a [f64],
    /// P velocity in m/s.
    pub vp: &'a [f64],
    /// S velocity in m/s; 0 in the first layer for water.
    pub vs: &'a [f64],
    /// Density in kg/m³.
    pub density: &'a [f64],
}

impl Model<'_> {
    /// The checked layers in working units (km, km/s and g/cm³).
    fn layers(&self) -> Result<Vec<Layer<f64>>> {
        let (top, vp, vs, density) = (self.top, self.vp, self.vs, self.density);
        let n = top.len();
        require("velocity_model", n, n > 0, "must have at least one layer")?;
        let rows = Rows::checked("velocity_model", n, MAX_LAYERS)?;
        rows.column("vp", vp.len())?;
        rows.column("vs", vs.len())?;
        rows.column("density", density.len())?;
        // (the period equation multiplies them, and mustn't overflow)
        let usable = |v: &f64| (1e-3..=1e6).contains(v);
        let rule = "must be between 0.001 and 1000000";
        each("velocity_model.vp", vp, rule, usable)?;
        each("velocity_model.density", density, rule, usable)?;
        let rule = "must be 0 or between 0.001 and 1000000";
        each("velocity_model.vs", vs, rule, |v| usable(v) || *v == 0.0)?;
        let error = |name: &str, i: usize, rule: &str, got: f64| {
            CheckError::value(format!("velocity_model.{name}"), rule)
                .at(i)
                .got(got)
        };
        for i in 0..n {
            if vs[i] >= vp[i] {
                return Err(error("vs", i, "must be smaller than vp", vs[i]));
            }
            if vs[i] == 0.0 && (i > 0 || n == 1) {
                let rule = "must be positive below the first layer (water can only be on top)";
                return Err(error("vs", i, rule, vs[i]));
            }
            if !top[i].is_finite() || (i > 0 && top[i] <= top[i - 1]) {
                return Err(error("depth", i, "must be finite and increase", top[i]));
            }
        }
        let layer = |i: usize| Layer {
            a: vp[i] / 1000.0,
            b: vs[i] / 1000.0,
            rho: density[i] / 1000.0,
            d: top
                .get(i + 1)
                .map_or(0.0, |below| (below - top[i]) / 1000.0),
        };
        Ok((0..n).map(layer).collect())
    }
}

/// The velocities of the modes in m/s. Each array holds a value per mode
/// (from the fundamental up) and period, the period changing fastest; NaN
/// where the mode doesn't exist.
#[derive(Clone, Debug, PartialEq)]
pub struct Dispersion {
    /// Phase velocity.
    pub phase_velocity: Vec<f64>,
    /// Group velocity.
    pub group_velocity: Vec<f64>,
}

/// The partial derivatives of a velocity (in m/s) to the properties of each
/// layer, in SI units. Each array holds a value per mode, period and layer,
/// the layer changing fastest; NaN where the mode doesn't exist.
#[derive(Clone, Debug, PartialEq)]
pub struct Derivatives {
    /// To the P velocity.
    pub vp: Vec<f64>,
    /// To the S velocity (0 in water).
    pub vs: Vec<f64>,
    /// To the density.
    pub density: Vec<f64>,
    /// To the thickness, the layers below moving with it (0 for the
    /// half-space).
    pub thickness: Vec<f64>,
}

/// What [`sensitivity`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Sensitivity {
    /// The velocities.
    pub dispersion: Dispersion,
    /// The derivatives of the phase velocity.
    pub phase: Derivatives,
    /// The derivatives of the group velocity.
    pub group: Derivatives,
}

/// A checked call.
struct Problem {
    params: Params,
    /// The layers of the model, and how they were flattened.
    layers: Vec<Layer<f64>>,
    flattening: Option<Flattening>,
    stack: Stack,
    /// Angular frequencies.
    omega: Vec<f64>,
}

/// One mode at one frequency, in km/s.
struct Mode {
    phase: f64,
    group: f64,
    partials: Option<Partials>,
}

impl Problem {
    fn new(model: &Model, periods: &[f64], params: &Params) -> Result<Self> {
        let layers = model.layers()?;
        each("periods", periods, "must be finite and positive", |t| {
            t.is_finite() && *t > 0.0
        })?;
        params.validate()?;
        let dims = [params.n_modes, periods.len()];
        checked_product("the number of modes and periods", &dims, MAX_VALUES)?;
        let depth: f64 = layers.iter().map(|l| l.d).sum();
        if params.spherical && depth > flatten::RADIUS - 100.0 {
            let rule = "must end at least 100 km above the centre of a spherical earth";
            return Err(CheckError::value("velocity_model", rule));
        }
        let flattening = params
            .spherical
            .then(|| Flattening::new(params.wave, &layers));
        let mut solid = match &flattening {
            Some(f) => f.layers(&layers),
            None => layers.clone(),
        };
        let halfspace = solid.remove(solid.len() - 1);
        let water = (layers[0].b == 0.0).then(|| solid.remove(0));
        let omega: Vec<f64> = periods.iter().map(|t| 2.0 * PI / t).collect();
        let velocities = solid.iter().map(|l| l.b).chain(water.map(|l| l.a));
        let slowest = velocities.fold(halfspace.b, f64::min);
        let thickness: f64 = solid.iter().chain(&water).map(|l| l.d).sum();
        for (i, (&omega, period)) in omega.iter().zip(periods).enumerate() {
            let c = halfspace.b;
            let at = Point { c, omega };
            let n: f64 = solid.iter().map(|l| half_waves(&at, l.b, l.d)).sum();
            let error = |rule| Err(CheckError::value("periods", rule).at(i).got(period));
            let radians = omega * thickness / slowest;
            if n > MAX_HALF_WAVES || radians.is_nan() || radians > MAX_RADIANS {
                return error("is too short for the thickness of the model");
            }
            if params.spherical && c * period > 2.0 * PI * flatten::RADIUS {
                return error(
                    "is too long for a spherical earth, whose circumference is shorter than the wave",
                );
            }
        }
        Ok(Self {
            params: *params,
            layers,
            flattening,
            stack: Stack {
                water,
                solid,
                halfspace,
            },
            omega,
        })
    }

    /// The modes at each period.
    fn solve(&self, with_partials: bool) -> Vec<Vec<Mode>> {
        self.omega
            .par_iter()
            .map(|&omega| match self.params.wave {
                Wave::Rayleigh => self.modes::<Rayleigh, 5>(omega, with_partials),
                Wave::Love => self.modes::<Love, 2>(omega, with_partials),
            })
            .collect()
    }

    fn modes<W: Waves<N>, const N: usize>(&self, omega: f64, with_partials: bool) -> Vec<Mode> {
        modes::phase_velocities::<W, N>(&self.stack, omega, self.params.n_modes)
            .into_iter()
            .map(|c| {
                let slope = slope::<W, N>(&self.stack, omega, c);
                let mut u = group_velocity(omega, c, slope);
                let mut derivatives =
                    with_partials.then(|| partials::<W, N>(&self.stack, omega, c, slope));
                let mut c = c;
                if let Some(f) = &self.flattening {
                    derivatives = derivatives.map(|d| f.partials(&self.layers, omega, (c, u), &d));
                    (c, u) = f.velocities(omega, c, u);
                }
                Mode {
                    phase: c,
                    group: u,
                    partials: derivatives,
                }
            })
            .collect()
    }

    /// `width` values of each mode at each period: `write` fills them for a
    /// mode that exists.
    fn table(
        &self,
        modes: &[Vec<Mode>],
        width: usize,
        write: impl Fn(&Mode, &mut [f64]),
    ) -> Vec<f64> {
        let mut out = vec![f64::NAN; self.params.n_modes * self.omega.len() * width];
        for (i, at_period) in modes.iter().enumerate() {
            for (j, mode) in at_period.iter().enumerate() {
                let start = (j * self.omega.len() + i) * width;
                write(mode, &mut out[start..start + width]);
            }
        }
        out
    }

    fn velocities(&self, modes: &[Vec<Mode>]) -> Dispersion {
        Dispersion {
            phase_velocity: self.table(modes, 1, |m, out| out[0] = 1000.0 * m.phase),
            group_velocity: self.table(modes, 1, |m, out| out[0] = 1000.0 * m.group),
        }
    }
}

/// The phase and group velocities of the modes of `params` at `periods` (s,
/// in any order).
pub fn dispersion(model: &Model, periods: &[f64], params: &Params) -> Result<Dispersion> {
    let problem = Problem::new(model, periods, params)?;
    Ok(problem.velocities(&problem.solve(false)))
}

/// [`dispersion`] with the partial derivatives to the properties of each
/// layer.
pub fn sensitivity(model: &Model, periods: &[f64], params: &Params) -> Result<Sensitivity> {
    let problem = Problem::new(model, periods, params)?;
    let n = problem.layers.len();
    let size = params.n_modes * periods.len();
    let name = "the number of modes, periods and layers";
    check_size(name, size.saturating_mul(n), MAX_VALUES)?;
    let modes = problem.solve(true);
    let derivatives = |of: fn(&Partials) -> &[Layer<f64>], property: fn(&Layer<f64>) -> f64| {
        problem.table(&modes, n, |m, out| {
            for (out, layer) in out.iter_mut().zip(m.partials.iter().flat_map(of)) {
                *out = property(layer);
            }
        })
    };
    // km/s to km/s, to g/cm³ and to km are the same numbers in m and kg
    let all = |of| Derivatives {
        vp: derivatives(of, |l| l.a),
        vs: derivatives(of, |l| l.b),
        density: derivatives(of, |l| l.rho),
        thickness: derivatives(of, |l| l.d),
    };
    Ok(Sensitivity {
        dispersion: problem.velocities(&modes),
        phase: all(|p| &p.phase),
        group: all(|p| &p.group),
    })
}
