//! Velocity models: the `.nd` and `.tvel` files and the layers built from
//! them (ObsPy's `velocity_model.py` and `velocity_layer.py`).
//!
//! Units are TauP's: depths in km below the surface, velocities in km/s,
//! densities in g/cm³.

use crate::error::{Result, TaupError};

/// The depth (km) of the Moho for a model that does not name it.
pub const DEFAULT_MOHO: f64 = 35.0;
/// The depth (km) of the core-mantle boundary for a model that does not
/// name it.
pub const DEFAULT_CMB: f64 = 2889.0;
/// The depth (km) of the inner-core boundary for a model that does not
/// name it.
pub const DEFAULT_IOCB: f64 = 5153.9;

/// The wave of a velocity or slowness: compressional or shear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    /// P waves (`vp`).
    P,
    /// S waves (`vs`).
    S,
}

impl Wave {
    /// The wave of TauP's `is_p_wave`.
    pub fn of(is_p: bool) -> Self {
        if is_p { Wave::P } else { Wave::S }
    }

    /// Whether this is the P wave.
    pub fn is_p(self) -> bool {
        self == Wave::P
    }
}

/// The points of a model as a file lists them: depths (km), velocities
/// (km/s) and, when given, densities (g/cm³) and quality factors, with
/// the depths of the discontinuities the file names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Profile {
    /// Depth of each point (km), not decreasing; a repeated depth is a
    /// discontinuity.
    pub depth: Vec<f64>,
    /// P velocity of each point (km/s).
    pub vp: Vec<f64>,
    /// S velocity of each point (km/s); 0 in fluids.
    pub vs: Vec<f64>,
    /// Density of each point (g/cm³), when the file has it.
    pub density: Option<Vec<f64>>,
    /// P quality factor of each point, when the file has it.
    pub qp: Option<Vec<f64>>,
    /// S quality factor of each point, when the file has it.
    pub qs: Option<Vec<f64>>,
    /// Depth of the Moho (km), when named (`mantle` or `moho`).
    pub moho: Option<f64>,
    /// Depth of the core-mantle boundary (km), when named (`outer-core` or
    /// `cmb`).
    pub cmb: Option<f64>,
    /// Depth of the inner-core boundary (km), when named (`inner-core` or
    /// `iocb`).
    pub iocb: Option<f64>,
}

fn numbers(fields: &[&str], line_no: usize) -> Result<Vec<f64>> {
    fields
        .iter()
        .map(|f| {
            f.parse::<f64>()
                .map_err(|_| TaupError::Parse(format!("line {line_no}: {f:?} is not a number")))
        })
        .collect()
}

fn push_row(p: &mut Profile, row: &[f64], ncol: usize, line_no: usize) -> Result<()> {
    if row.len() != ncol {
        return Err(TaupError::Parse(format!(
            "line {line_no}: {} values where the first row has {ncol}",
            row.len()
        )));
    }
    p.depth.push(row[0]);
    p.vp.push(row[1]);
    p.vs.push(row[2]);
    for (k, col) in [(3, &mut p.density), (4, &mut p.qp), (5, &mut p.qs)] {
        if let Some(c) = col.as_mut() {
            c.push(row[k]);
        } else if ncol > k && p.depth.len() == 1 {
            *col = Some(vec![row[k]]);
        }
    }
    Ok(())
}

fn first_row(p: &mut Profile, row: &[f64], line_no: usize) -> Result<usize> {
    if row.len() < 3 {
        return Err(TaupError::Parse(format!(
            "line {line_no}: a point needs depth, P and S velocity, not {} values",
            row.len()
        )));
    }
    push_row(p, row, row.len(), line_no)?;
    Ok(row.len())
}

fn strip(line: &str) -> &str {
    line.split('#').next().unwrap_or("")
}

/// Read a `.tvel` file: two header lines, then `depth vp vs density`
/// points (`#` starts a comment). Columns past the fourth are ignored.
pub fn parse_tvel(text: &str) -> Result<Profile> {
    let mut p = Profile::default();
    let mut ncol = 0;
    for (i, line) in text.lines().enumerate().skip(2) {
        let fields: Vec<&str> = strip(line).split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        let row = numbers(&fields, i + 1)?;
        let row = &row[..row.len().min(4)];
        if ncol == 0 {
            ncol = first_row(&mut p, row, i + 1)?;
        } else {
            push_row(&mut p, row, ncol, i + 1)?;
        }
    }
    check_points(&p)?;
    Ok(p)
}

/// Read a `.nd` file: `depth vp vs density qp qs` points, the last
/// three optional, with the discontinuities named on lines of their own
/// (`mantle` or `moho`, `outer-core` or `cmb`, `inner-core` or `iocb`)
/// after the point above them (`#` starts a comment). Columns past the
/// sixth are ignored.
pub fn parse_nd(text: &str) -> Result<Profile> {
    let mut p = Profile::default();
    let mut ncol = 0;
    for (i, line) in text.lines().enumerate() {
        let fields: Vec<&str> = strip(line).split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        if fields.len() == 1 && ncol > 0 && fields[0].parse::<f64>().is_err() {
            let depth = *p.depth.last().expect("a point was read");
            let slot = match fields[0].to_lowercase().as_str() {
                "mantle" | "moho" => &mut p.moho,
                "outer-core" | "cmb" => &mut p.cmb,
                "inner-core" | "iocb" => &mut p.iocb,
                _ => {
                    return Err(TaupError::Parse(format!(
                        "line {}: unrecognized discontinuity name {:?}",
                        i + 1,
                        fields[0]
                    )));
                }
            };
            *slot = Some(depth);
            continue;
        }
        let row = numbers(&fields, i + 1)?;
        let row = &row[..row.len().min(6)];
        if ncol == 0 {
            ncol = first_row(&mut p, row, i + 1)?;
        } else {
            push_row(&mut p, row, ncol, i + 1)?;
        }
    }
    check_points(&p)?;
    Ok(p)
}

/// Check the points of a profile: at least two, finite, depths starting
/// at 0 and not decreasing, velocities not negative and S not above P.
pub fn check_points(p: &Profile) -> Result<()> {
    let n = p.depth.len();
    if n < 2 {
        return Err(TaupError::Parse(format!(
            "a model needs at least two points, not {n}"
        )));
    }
    if p.vp.len() != n || p.vs.len() != n {
        return Err(TaupError::Parse(
            "depth, vp and vs must have the same length".into(),
        ));
    }
    let extra = [&p.density, &p.qp, &p.qs];
    if extra
        .iter()
        .any(|c| c.as_ref().is_some_and(|c| c.len() != n))
    {
        return Err(TaupError::Parse(
            "every column must have a value at every point".into(),
        ));
    }
    let all = p.depth.iter().chain(&p.vp).chain(&p.vs);
    if all.clone().any(|v| !v.is_finite()) {
        return Err(TaupError::Parse(
            "depths and velocities must be finite".into(),
        ));
    }
    if p.depth[0] != 0.0 {
        return Err(TaupError::Parse(format!(
            "a model starts at depth 0 (its surface), not {}",
            p.depth[0]
        )));
    }
    if p.depth.windows(2).any(|w| w[1] < w[0]) {
        return Err(TaupError::Parse("depths must not decrease".into()));
    }
    if p.depth[n - 1] <= 0.0 {
        return Err(TaupError::Parse(
            "the deepest point (the centre) must be below the surface".into(),
        ));
    }
    if let Some(k) = (0..n).find(|&k| p.vs[k] > p.vp[k]) {
        return Err(TaupError::Parse(format!(
            "S velocity is greater than the P velocity at depth {}",
            p.depth[k]
        )));
    }
    for (name, d) in [("moho", p.moho), ("cmb", p.cmb), ("iocb", p.iocb)] {
        if d.is_some_and(|d| !d.is_finite()) {
            return Err(TaupError::Parse(format!("{name} must be finite")));
        }
    }
    Ok(())
}

/// One layer of a velocity model, linear in depth between its top and
/// bottom (ObsPy's `VelocityLayer`; the quality factors, which TauP
/// does not use, are left out).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityLayer {
    /// Top depth (km).
    pub top_depth: f64,
    /// Bottom depth (km).
    pub bot_depth: f64,
    /// P velocity at the top (km/s).
    pub top_vp: f64,
    /// P velocity at the bottom (km/s).
    pub bot_vp: f64,
    /// S velocity at the top (km/s).
    pub top_vs: f64,
    /// S velocity at the bottom (km/s).
    pub bot_vs: f64,
}

impl VelocityLayer {
    /// The velocity of `wave` at the top.
    pub fn top(&self, wave: Wave) -> f64 {
        match wave {
            Wave::P => self.top_vp,
            Wave::S => self.top_vs,
        }
    }

    /// The velocity of `wave` at the bottom.
    pub fn bot(&self, wave: Wave) -> f64 {
        match wave {
            Wave::P => self.bot_vp,
            Wave::S => self.bot_vs,
        }
    }

    /// The velocity of `wave` at `depth` within the layer (linear).
    pub fn at(&self, depth: f64, wave: Wave) -> f64 {
        let thick = self.bot_depth - self.top_depth;
        let slope = (self.bot(wave) - self.top(wave)) / thick;
        slope * (depth - self.top_depth) + self.top(wave)
    }
}

/// A spherical planet model of velocity layers (ObsPy's
/// `VelocityModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct VelocityModel {
    /// The model's name.
    pub name: String,
    /// Radius of the planet (km): the depth of the deepest point.
    pub radius: f64,
    /// Depth of the Moho (km).
    pub moho_depth: f64,
    /// Depth of the core-mantle boundary (km).
    pub cmb_depth: f64,
    /// Depth of the inner-core boundary (km).
    pub iocb_depth: f64,
    /// The layers, top down, without zero-thickness layers.
    pub layers: Vec<VelocityLayer>,
}

impl VelocityModel {
    /// The model of a profile, its discontinuity depths fixed to those of
    /// the model (`read_velocity_file`).
    pub fn from_profile(name: &str, p: &Profile) -> Result<Self> {
        check_points(p)?;
        let layers: Vec<VelocityLayer> = (0..p.depth.len() - 1)
            .map(|k| VelocityLayer {
                top_depth: p.depth[k],
                bot_depth: p.depth[k + 1],
                top_vp: p.vp[k],
                bot_vp: p.vp[k + 1],
                top_vs: p.vs[k],
                bot_vs: p.vs[k + 1],
            })
            .filter(|l| l.top_depth != l.bot_depth)
            .collect();
        let radius = p.depth[p.depth.len() - 1];
        let mut model = VelocityModel {
            name: name.to_string(),
            radius,
            moho_depth: p.moho.unwrap_or(DEFAULT_MOHO),
            cmb_depth: p.cmb.unwrap_or(DEFAULT_CMB),
            iocb_depth: p.iocb.unwrap_or(DEFAULT_IOCB),
            layers,
        };
        model.validate()?;
        model.fix_discontinuity_depths();
        Ok(model)
    }

    /// Internal consistency checks (`validate`).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(TaupError::Model(m));
        if self.radius <= 0.0 {
            return bad(format!(
                "radius of the planet is not positive: {}",
                self.radius
            ));
        }
        if self.moho_depth < 0.0 {
            return bad(format!("moho depth is negative: {}", self.moho_depth));
        }
        if self.cmb_depth < self.moho_depth {
            return bad(format!(
                "cmb depth ({}) < moho depth ({})",
                self.cmb_depth, self.moho_depth
            ));
        }
        if self.iocb_depth < self.cmb_depth {
            return bad(format!(
                "iocb depth ({}) < cmb depth ({})",
                self.iocb_depth, self.cmb_depth
            ));
        }
        for (k, l) in self.layers.iter().enumerate() {
            if l.top_vp <= 0.0 || l.bot_vp <= 0.0 {
                return bad(format!("layer {k} has a P velocity that is not positive"));
            }
            if l.top_vs < 0.0 || l.bot_vs < 0.0 {
                return bad(format!("layer {k} has a negative S velocity"));
            }
            if (l.top_vs != 0.0 && l.bot_vs == 0.0 || l.top_vs == 0.0 && l.bot_vs != 0.0)
                && l.top_depth != 0.0
            {
                return bad(format!(
                    "layer {k} ({} to {} km) goes to zero S velocity without a \
                     discontinuity; make the velocity small, followed by a \
                     discontinuity to zero velocity",
                    l.top_depth, l.bot_depth
                ));
            }
        }
        if self.layers.is_empty() {
            return bad("the model has no layers".into());
        }
        if self.layers[0].top_vs == 0.0 {
            return bad(
                "zero S velocity at the surface: TauP cannot handle a fluid layer at \
                 the surface"
                    .into(),
            );
        }
        Ok(())
    }

    /// The layer containing `depth`, the upper one at a boundary
    /// (`layer_number_above`).
    pub fn layer_above(&self, depth: f64) -> Option<usize> {
        let i = self.layers.partition_point(|l| l.bot_depth < depth);
        (i < self.layers.len() && self.layers[i].top_depth < depth).then_some(i)
    }

    /// The layer containing `depth`, the lower one at a boundary
    /// (`layer_number_below`).
    pub fn layer_below(&self, depth: f64) -> Option<usize> {
        let i = self.layers.partition_point(|l| l.bot_depth <= depth);
        (i < self.layers.len() && self.layers[i].top_depth <= depth).then_some(i)
    }

    /// The velocity at `depth`, of the upper layer at a boundary.
    pub fn evaluate_above(&self, depth: f64, wave: Wave) -> Result<f64> {
        let i = self
            .layer_above(depth)
            .ok_or_else(|| TaupError::Model(format!("no layer contains depth {depth}")))?;
        Ok(self.layers[i].at(depth, wave))
    }

    /// The velocity at `depth`, of the lower layer at a boundary.
    pub fn evaluate_below(&self, depth: f64, wave: Wave) -> Result<f64> {
        let i = self
            .layer_below(depth)
            .ok_or_else(|| TaupError::Model(format!("no layer contains depth {depth}")))?;
        Ok(self.layers[i].at(depth, wave))
    }

    /// Whether `depth` is a discontinuity (or the top or bottom).
    pub fn is_discontinuity(&self, depth: f64) -> bool {
        let n = self.layers.len();
        depth == self.layers[0].top_depth
            || depth == self.layers[n - 1].bot_depth
            || self.layers.windows(2).any(|w| {
                (w[0].bot_vp != w[1].top_vp || w[0].bot_vs != w[1].top_vs)
                    && w[0].bot_depth == depth
            })
    }

    /// Move the Moho, CMB and IOCB to the discontinuities of the model
    /// closest to them (`fix_discontinuity_depths`).
    pub fn fix_discontinuity_depths(&mut self) {
        let moho_min = 65.0;
        let mut cmb_min = self.radius;
        let mut iocb_min = self.radius - 100.0;
        let mut moho = 0.0;
        let mut cmb = self.radius;
        let mut iocb = self.radius;
        let n = self.layers.len();
        if n < 2 {
            self.moho_depth = moho;
            self.cmb_depth = cmb;
            self.iocb_depth = iocb;
            return;
        }
        let pairs: Vec<(VelocityLayer, VelocityLayer)> =
            self.layers.windows(2).map(|w| (w[0], w[1])).collect();
        let discon =
            |a: &VelocityLayer, b: &VelocityLayer| a.bot_vp != b.top_vp || a.bot_vs != b.top_vs;
        // (numpy's argmin: the first of equal values)
        let argmin = |v: &[f64]| {
            let mut best = 0;
            for (k, x) in v.iter().enumerate() {
                if *x < v[best] {
                    best = k;
                }
            }
            best
        };
        let moho_diff: Vec<f64> = pairs
            .iter()
            .map(|(a, b)| {
                if discon(a, b) {
                    (self.moho_depth - a.bot_depth).abs()
                } else {
                    moho_min
                }
            })
            .collect();
        let k = argmin(&moho_diff);
        if moho_diff[k] < moho_min {
            moho = pairs[k].0.bot_depth;
        }
        let cmb_diff: Vec<f64> = pairs
            .iter()
            .map(|(a, b)| {
                if discon(a, b) {
                    (self.cmb_depth - a.bot_depth).abs()
                } else {
                    cmb_min
                }
            })
            .collect();
        let k = argmin(&cmb_diff);
        if cmb_diff[k] < cmb_min && pairs[k].0.bot_depth > moho {
            cmb = pairs[k].0.bot_depth;
            cmb_min = (self.cmb_depth - pairs[k].0.bot_depth).abs();
        }
        let iocb_diff: Vec<f64> = pairs
            .iter()
            .map(|(a, b)| {
                if !discon(a, b) || a.bot_vs != 0.0 || b.top_vs <= 0.0 {
                    iocb_min
                } else {
                    self.iocb_depth - a.bot_depth
                }
            })
            .collect();
        let k = argmin(&iocb_diff);
        if iocb_diff[k] < iocb_min {
            iocb = pairs[k].0.bot_depth;
            iocb_min = (self.iocb_depth - pairs[k].0.bot_depth).abs();
        }
        let last = self.layers[n - 1];
        if last.bot_depth > moho && (self.cmb_depth - last.bot_depth).abs() < cmb_min {
            cmb = last.bot_depth;
        }
        if last.bot_depth == cmb || (last.bot_vs == 0.0 && iocb == cmb) {
            iocb = last.bot_depth;
        }
        let _ = iocb_min;
        self.moho_depth = moho;
        self.cmb_depth = cmb;
        self.iocb_depth = if cmb != iocb { iocb } else { self.radius };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_nd_with_names_and_comments() {
        let text = "# a model\n0 5.8 3.2 2.6\n15 5.8 3.2 2.6 # crust\n15 6.8 3.9 2.9\n24 6.8 \
                    3.9 2.9\nmantle\n24 8.1 4.5 3.4\n6371 11 3.5 13\n";
        let p = parse_nd(text).unwrap();
        assert_eq!(p.depth, vec![0.0, 15.0, 15.0, 24.0, 24.0, 6371.0]);
        assert_eq!(p.moho, Some(24.0));
        assert_eq!(p.density.as_ref().unwrap().len(), 6);
        assert!(p.qp.is_none());
        let m = VelocityModel::from_profile("x", &p).unwrap();
        assert_eq!(m.layers.len(), 3);
        assert_eq!(m.moho_depth, 24.0);
    }

    #[test]
    fn refuses_bad_files() {
        assert!(parse_nd("mantle\n0 5 3 2\n").is_err());
        assert!(parse_nd("0 5 3 2\n10 5 3\n").is_err());
        assert!(parse_nd("0 5 3 2\nfoo\n10 5 3 2\n").is_err());
        assert!(parse_nd("0 5\n10 5\n").is_err());
        assert!(parse_nd("0 5 3\n").is_err());
        assert!(parse_nd("1 5 3\n10 5 3\n").is_err());
        assert!(parse_nd("0 5 3\n10 5 6\n").is_err());
        assert!(parse_nd("0 5 3\n10 5 x\n").is_err());
        assert!(parse_nd("0 5 3\n10 5 3\n5 5 3\n").is_err());
        assert!(parse_tvel("a\nb\n0 5 3 2\n").is_err());
        assert!(parse_tvel("a\nb\n0 5 3 2\n10 5 3 2\n").is_ok());
    }

    #[test]
    fn layers_are_found_at_boundaries() {
        let p = parse_tvel("a\nb\n0 5 3 2\n10 5 3 2\n10 6 3.5 2\n20 7 4 2\n").unwrap();
        let m = VelocityModel::from_profile("x", &p).unwrap();
        assert_eq!(m.layer_above(10.0), Some(0));
        assert_eq!(m.layer_below(10.0), Some(1));
        assert_eq!(m.layer_above(0.0), None);
        assert_eq!(m.layer_below(20.0), None);
        assert_eq!(m.evaluate_below(15.0, Wave::P).unwrap(), 6.5);
        assert!(m.is_discontinuity(10.0));
        assert!(!m.is_discontinuity(15.0));
    }
}
