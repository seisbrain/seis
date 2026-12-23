//! Slowness layers and the slowness sampling of a velocity model (ObsPy's
//! `slowness_layer.py`, `slowness_model.py` and the C loop
//! `bullen_radial_slowness_inner_loop`).
//!
//! A slowness (ray parameter) is `(radius - depth) / velocity`, in s per
//! radian; depths are km.

use std::cmp::Ordering;
use std::sync::Arc;

use dasrust_core::kernels::sum::pairwise;

use crate::error::{Result, TaupError, slowness_err};
use crate::velocity::{VelocityLayer, VelocityModel, Wave};

/// One slowness layer: the slowness at its top and bottom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlownessLayer {
    /// Slowness at the top (s/rad).
    pub top_p: f64,
    /// Top depth (km).
    pub top_depth: f64,
    /// Slowness at the bottom (s/rad).
    pub bot_p: f64,
    /// Bottom depth (km).
    pub bot_depth: f64,
}

/// A depth range: a fluid zone, or a high-slowness zone with the
/// smallest ray parameter above it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthRange {
    /// Top depth (km).
    pub top_depth: f64,
    /// Bottom depth (km).
    pub bot_depth: f64,
    /// Ray parameter (s/rad), -1 when none.
    pub ray_param: f64,
}

impl DepthRange {
    fn top(top_depth: f64, ray_param: f64) -> Self {
        DepthRange {
            top_depth,
            bot_depth: f64::NAN,
            ray_param,
        }
    }
}

/// A critical depth of the model: a discontinuity or a slowness extremum,
/// with the slowness layers that start there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalDepth {
    /// Depth (km).
    pub depth: f64,
    /// The velocity layer starting there.
    pub vel_layer_num: usize,
    /// The P slowness layer starting there.
    pub p_layer_num: usize,
    /// The S slowness layer starting there.
    pub s_layer_num: usize,
}

impl CriticalDepth {
    /// The slowness layer of `wave` starting there.
    pub fn layer_num(&self, wave: Wave) -> usize {
        match wave {
            Wave::P => self.p_layer_num,
            Wave::S => self.s_layer_num,
        }
    }
}

/// Time (s) and distance (rad) increments.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct TimeDist {
    pub time: f64,
    pub dist: f64,
}

/// `min` as Python's builtin computes it: the first unless the second is
/// smaller.
pub(crate) fn pymin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `numpy.minimum`: NaN if either is NaN.
fn np_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// `numpy.maximum`: NaN if either is NaN.
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// The slowness layer of a velocity layer (`create_from_vlayer`).
pub(crate) fn from_velocity_layer(v: &VelocityLayer, wave: Wave, radius: f64) -> SlownessLayer {
    SlownessLayer {
        top_p: (radius - v.top_depth) / v.top(wave),
        top_depth: v.top_depth,
        bot_p: (radius - v.bot_depth) / v.bot(wave),
        bot_depth: v.bot_depth,
    }
}

/// Time and distance increments of a ray of ray parameter `p` through
/// a layer with the Bullen law `p = A r^B` (half of the round trip);
/// zero for a layer thinner than 1e-10 km.
pub(crate) fn bullen_radial(l: &SlownessLayer, p: f64, radius: f64) -> TimeDist {
    let thick = l.bot_depth - l.top_depth;
    if thick < 1e-10 || thick.is_nan() {
        return TimeDist::default();
    }
    let b = (l.top_p / l.bot_p).ln() / ((radius - l.top_depth) / (radius - l.bot_depth)).ln();
    let mut arg_top = l.top_p * l.top_p - p * p;
    let mut arg_bot = l.bot_p * l.bot_p - p * p;
    if arg_top < 0.0 {
        arg_top = 0.0;
    }
    if arg_bot < 0.0 {
        arg_bot = 0.0;
    }
    let (st, sb) = (arg_top.sqrt(), arg_bot.sqrt());
    TimeDist {
        dist: (p.atan2(sb) - p.atan2(st)) / b,
        time: (st - sb) / b,
    }
}

fn bad(td: TimeDist) -> bool {
    td.time < 0.0 || td.time.is_nan() || td.dist < 0.0 || td.dist.is_nan()
}

/// [`bullen_radial`] with the check of ObsPy's `bullen_radial_slowness`:
/// an error for a negative or NaN time or distance.
pub(crate) fn bullen_radial_checked(l: &SlownessLayer, p: f64, radius: f64) -> Result<TimeDist> {
    let td = bullen_radial(l, p, radius);
    if bad(td) {
        return slowness_err("timedist.time or .dist < 0 or NaN");
    }
    Ok(td)
}

fn linear_depth(l: &SlownessLayer, p: f64) -> f64 {
    (l.bot_depth - l.top_depth) / (l.bot_p - l.top_p) * (p - l.top_p) + l.top_depth
}

/// The depth of ray parameter `p` within a layer, by the Bullen law
/// (`bullen_depth_for`). With `check`, a `p` outside the layer, or a
/// depth outside a layer thicker than 5 km, is an error; without, a `p`
/// outside the layer gives NaN.
pub(crate) fn bullen_depth_for(l: &SlownessLayer, p: f64, radius: f64, check: bool) -> Result<f64> {
    let valid = (l.top_p - p) * (p - l.bot_p) >= 0.0;
    if !valid {
        if check {
            return slowness_err("ray parameter is not contained within this slowness layer");
        }
        return Ok(f64::NAN);
    }
    if l.top_depth == l.bot_depth {
        return Ok(l.bot_depth);
    }
    if l.top_p == p {
        return Ok(l.top_depth);
    }
    if l.bot_p == p {
        return Ok(l.bot_depth);
    }
    if l.bot_p != 0.0 && l.bot_depth != radius {
        let b = (l.top_p / l.bot_p).ln() / ((radius - l.top_depth) / (radius - l.bot_depth)).ln();
        let denom = (radius - l.top_depth).powf(b);
        let a = l.top_p / denom;
        let mut depth = if a != 0.0 && b != 0.0 {
            radius - (1.0 / b * (p / a).ln()).exp()
        } else {
            linear_depth(l, p)
        };
        if l.top_depth > depth && depth > l.top_depth - 0.000001 {
            depth = l.top_depth;
        }
        if l.bot_depth < depth && depth < l.bot_depth + 0.000001 {
            depth = l.bot_depth;
        }
        if depth < 0.0
            || depth.is_nan()
            || depth.is_infinite()
            || depth < l.top_depth
            || depth > l.bot_depth
        {
            if check && l.bot_depth - l.top_depth > 5.0 {
                return slowness_err("calculated depth is outside layer, negative, or NaN");
            }
            depth = linear_depth(l, p);
        }
        if depth < l.top_depth && l.top_depth - depth < 1e-10 {
            depth = l.top_depth;
        }
        if depth > l.bot_depth && depth - l.bot_depth < 1e-10 {
            depth = l.bot_depth;
        }
        return Ok(depth);
    }
    if l.top_p != l.bot_p {
        return Ok(l.bot_depth + (p - l.bot_p) * (l.top_depth - l.bot_depth) / (l.top_p - l.bot_p));
    }
    Ok(l.bot_depth)
}

/// Whether a result over- or underflowed (numpy raises for both under
/// `errstate(all="raise")`).
fn out_of_range(x: f64) -> bool {
    !x.is_finite() || (x != 0.0 && x.abs() < f64::MIN_POSITIVE)
}

/// The slowness at `depth` within a layer by the Bullen law
/// (`evaluate_at_bullen`), falling back to linear interpolation in thin
/// layers.
pub(crate) fn evaluate_at_bullen(l: &SlownessLayer, depth: f64, radius: f64) -> Result<f64> {
    if depth == l.top_depth {
        return Ok(l.top_p);
    }
    if depth == l.bot_depth {
        return Ok(l.bot_p);
    }
    let ratio = l.top_p / l.bot_p;
    let b = ratio.ln() / ((radius - l.top_depth) / (radius - l.bot_depth)).ln();
    let denom = (radius - l.top_depth).powf(b);
    let mut answer = f64::NAN;
    if !out_of_range(ratio) && !out_of_range(denom) {
        let a = l.top_p / denom;
        let v = a * (radius - depth).powf(b);
        if !out_of_range(a) && !out_of_range(v) {
            answer = v;
        }
    }
    if answer < 0.0 || answer.is_nan() || answer.is_infinite() {
        if l.bot_depth - l.top_depth < 2.0 || denom.is_infinite() || l.bot_p == 0.0 {
            let linear =
                (l.bot_p - l.top_p) / (l.bot_depth - l.top_depth) * (depth - l.top_depth) + l.top_p;
            if !(linear < 0.0 || linear.is_infinite() || linear.is_nan()) {
                return Ok(linear);
            }
        }
        return slowness_err("calculated slowness is NaN or negative");
    }
    Ok(answer)
}

/// An in-place write of a layer of one generation of a wave's layers by
/// `add_slowness`; a numpy element view of that generation sees it.
#[derive(Debug, Clone, Copy)]
struct Write {
    wave: Wave,
    generation: u64,
    index: usize,
    value: SlownessLayer,
}

/// A layer read as numpy reads `layers[j]` of a structured array: a view
/// of one generation of the array, which in-place writes change.
#[derive(Debug, Clone, Copy)]
struct View {
    wave: Wave,
    generation: u64,
    index: usize,
    value: SlownessLayer,
}

impl View {
    fn apply(&mut self, writes: &[Write]) {
        for w in writes {
            if w.wave == self.wave && w.generation == self.generation && w.index == self.index {
                self.value = w.value;
            }
        }
    }
}

/// Most slowness layers of one wave, unless the model has more than an
/// eighth of that in velocity layers (then 8 per velocity layer): the
/// bundled models need about 600; a model that needs more (depths in m
/// read as km, a planet of 1e99 km) is refused instead of filling memory.
pub const MAX_LAYERS: usize = 10_000;

/// The sampling parameters of a slowness model (TauP's `taup.create`
/// properties).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Smallest slowness step of a split (s/rad).
    pub min_delta_p: f64,
    /// Largest slowness step of a layer (s/rad).
    pub max_delta_p: f64,
    /// Thickest layer (km).
    pub max_depth_interval: f64,
    /// Largest distance step between samples (rad).
    pub max_range_interval: f64,
    /// Largest interpolation error in time (s).
    pub max_interp_error: f64,
    /// Whether S waves propagate in the inner core.
    pub allow_inner_core_s: bool,
    /// Slownesses closer than this are equal (s/rad).
    pub slowness_tolerance: f64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            min_delta_p: 0.1,
            max_delta_p: 11.0,
            max_depth_interval: 115.0,
            max_range_interval: 2.5 * std::f64::consts::PI / 180.0,
            max_interp_error: 0.05,
            allow_inner_core_s: true,
            slowness_tolerance: 1e-16,
        }
    }
}

/// The slowness sampling of a velocity model (ObsPy's `SlownessModel`).
#[derive(Debug, Clone)]
pub struct SlownessModel {
    /// The velocity model.
    pub v_mod: Arc<VelocityModel>,
    /// Radius of the planet (km).
    pub radius: f64,
    /// Sampling parameters.
    pub sampling: Sampling,
    /// Critical depths, top to bottom.
    pub critical_depths: Vec<CriticalDepth>,
    /// High-slowness zones of P.
    pub high_slowness_p: Vec<DepthRange>,
    /// High-slowness zones of S.
    pub high_slowness_s: Vec<DepthRange>,
    /// Fluid zones.
    pub fluid: Vec<DepthRange>,
    /// P slowness layers.
    pub p_layers: Vec<SlownessLayer>,
    /// S slowness layers.
    pub s_layers: Vec<SlownessLayer>,
    p_gen: u64,
    s_gen: u64,
}

impl SlownessModel {
    /// Sample a velocity model (`create_sample`).
    pub fn new(v_mod: Arc<VelocityModel>, sampling: Sampling) -> Result<Self> {
        if sampling.max_depth_interval.is_nan() || sampling.max_depth_interval <= 0.0 {
            return slowness_err("max_depth_interval must be positive");
        }
        v_mod.validate()?;
        let radius = v_mod.radius;
        let mut s = SlownessModel {
            v_mod,
            radius,
            sampling,
            critical_depths: vec![],
            high_slowness_p: vec![],
            high_slowness_s: vec![],
            fluid: vec![],
            p_layers: vec![],
            s_layers: vec![],
            p_gen: 0,
            s_gen: 0,
        };
        s.find_critical_points()?;
        s.coarse_sample()?;
        s.ray_param_inc_check()?;
        s.depth_inc_check()?;
        s.distance_check()?;
        s.fix_critical_points()?;
        s.validate()?;
        Ok(s)
    }

    /// An error when sampling would need more than `n` layers of a wave
    /// (see [`MAX_LAYERS`]).
    fn check_layer_count(&self, n: f64) -> Result<()> {
        let max = MAX_LAYERS.max(8 * self.v_mod.layers.len());
        if n > max as f64 {
            return slowness_err(format!(
                "sampling the model needs more than {max} slowness layers: check its \
                 units, m and m/s (km and km/s in a .nd or .tvel file)"
            ));
        }
        Ok(())
    }

    /// The layers of `wave`.
    pub fn layers(&self, wave: Wave) -> &[SlownessLayer] {
        match wave {
            Wave::P => &self.p_layers,
            Wave::S => &self.s_layers,
        }
    }

    fn high_slowness(&self, wave: Wave) -> &[DepthRange] {
        match wave {
            Wave::P => &self.high_slowness_p,
            Wave::S => &self.high_slowness_s,
        }
    }

    fn to_slowness(&self, velocity: f64, depth: f64) -> Result<f64> {
        if velocity == 0.0 {
            return slowness_err(format!("velocity can't be zero, at depth {depth}"));
        }
        Ok((self.radius - depth) / velocity)
    }

    fn interpolate(&self, p: f64, top_velocity: f64, top_depth: f64, slope: f64) -> Result<f64> {
        let denominator = p * slope + 1.0;
        if denominator == 0.0 {
            return slowness_err(
                "negative velocity gradient that just balances the slowness gradient of \
                 the spherical slowness",
            );
        }
        Ok((self.radius + p * (top_depth * slope - top_velocity)) / denominator)
    }

    /// Whether `depth` is in a fluid zone (its top included, its bottom not).
    pub fn depth_in_fluid(&self, depth: f64) -> bool {
        self.fluid
            .iter()
            .any(|f| f.top_depth <= depth && depth < f.bot_depth)
    }

    /// The high-slowness zone containing `depth` for ray parameter
    /// `ray_param` (`depth_in_high_slowness`).
    pub fn depth_in_high_slowness(
        &self,
        depth: f64,
        ray_param: f64,
        wave: Wave,
    ) -> Option<DepthRange> {
        self.high_slowness(wave).iter().copied().find(|r| {
            r.top_depth <= depth
                && depth <= r.bot_depth
                && (ray_param > r.ray_param || (ray_param == r.ray_param && depth == r.top_depth))
        })
    }

    /// The layer containing `depth`, the shallower at a boundary
    /// (`layer_number_above`).
    pub fn layer_number_above(&self, depth: f64, wave: Wave) -> Result<usize> {
        let layers = self.layers(wave);
        if layers.is_empty()
            || depth < layers[0].top_depth
            || depth > layers[layers.len() - 1].bot_depth
            || depth.is_nan()
        {
            return slowness_err("no layer contains this depth");
        }
        let k = layers.partition_point(|l| l.top_depth < depth);
        Ok(k.saturating_sub(1))
    }

    /// The layer containing `depth`, the deeper at a boundary
    /// (`layer_number_below`).
    pub fn layer_number_below(&self, depth: f64, wave: Wave) -> Result<usize> {
        let layers = self.layers(wave);
        if layers.is_empty()
            || depth < layers[0].top_depth
            || depth > layers[layers.len() - 1].bot_depth
            || depth.is_nan()
        {
            return slowness_err("no layer contains this depth");
        }
        let k = layers.partition_point(|l| l.bot_depth <= depth);
        Ok(if k == layers.len() { k - 1 } else { k })
    }

    fn find_critical_points(&mut self) -> Result<()> {
        let v = Arc::clone(&self.v_mod);
        let r = self.radius;
        let allow_s = self.sampling.allow_inner_core_s;
        let mut hsz_p = DepthRange::top(f64::NAN, -1.0);
        let mut hsz_s = DepthRange::top(f64::NAN, -1.0);
        let mut fluid_zone = DepthRange::top(f64::NAN, -1.0);
        let mut in_fluid = false;
        let mut below_outer_core = false;
        let mut in_hsz_p = false;
        let mut in_hsz_s = false;
        let mut min_p = 1.1e300;
        let mut min_s = 1.1e300;
        self.critical_depths.clear();
        self.high_slowness_p.clear();
        self.high_slowness_s.clear();
        self.fluid.clear();
        let first = v.layers[0];
        let mut curr_v = VelocityLayer {
            bot_depth: first.top_depth,
            bot_vp: first.top_vp,
            bot_vs: first.top_vs,
            ..first
        };
        let mut curr_s = from_velocity_layer(&curr_v, Wave::S, r);
        let mut curr_p = from_velocity_layer(&curr_v, Wave::P, r);
        self.critical_depths.push(CriticalDepth {
            depth: 0.0,
            vel_layer_num: 0,
            p_layer_num: 0,
            s_layer_num: 0,
        });
        if curr_v.top_vs == 0.0 {
            in_fluid = true;
            fluid_zone = DepthRange::top(curr_v.top_depth, -1.0);
            curr_s = curr_p;
        }
        if min_s > curr_s.top_p {
            min_s = curr_s.top_p;
        }
        if min_p > curr_p.top_p {
            min_p = curr_p.top_p;
        }
        let critical = |depth: f64, k: usize| CriticalDepth {
            depth,
            vel_layer_num: k,
            p_layer_num: usize::MAX,
            s_layer_num: usize::MAX,
        };
        for (layer_num, layer) in v.layers.iter().enumerate() {
            let prev_v = curr_v;
            let prev_s = curr_s;
            let prev_p = curr_p;
            curr_v = *layer;
            if !in_fluid && curr_v.top_vs == 0.0 {
                in_fluid = true;
                fluid_zone = DepthRange::top(curr_v.top_depth, -1.0);
            }
            if in_fluid && curr_v.top_vs != 0.0 {
                if prev_v.bot_depth > v.iocb_depth {
                    below_outer_core = true;
                }
                in_fluid = false;
                fluid_zone.bot_depth = prev_v.bot_depth;
                self.fluid.push(fluid_zone);
            }
            curr_p = from_velocity_layer(&curr_v, Wave::P, r);
            curr_s = if in_fluid || (below_outer_core && !allow_s) {
                curr_p
            } else {
                from_velocity_layer(&curr_v, Wave::S, r)
            };
            if prev_s.bot_p != curr_s.top_p || prev_p.bot_p != curr_p.top_p {
                self.critical_depths
                    .push(critical(curr_s.top_depth, layer_num));
                if in_hsz_s && curr_s.top_p < min_s {
                    hsz_s.bot_depth = curr_s.top_depth;
                    self.high_slowness_s.push(hsz_s);
                    in_hsz_s = false;
                }
                if in_hsz_p && curr_p.top_p < min_p {
                    hsz_p.bot_depth = curr_s.top_depth;
                    self.high_slowness_p.push(hsz_p);
                    in_hsz_p = false;
                }
                if min_p > curr_p.top_p {
                    min_p = curr_p.top_p;
                }
                if min_s > curr_s.top_p {
                    min_s = curr_s.top_p;
                }
                if !in_hsz_s && (prev_s.bot_p < curr_s.top_p || curr_s.top_p < curr_s.bot_p) {
                    in_hsz_s = true;
                    hsz_s = DepthRange::top(curr_s.top_depth, min_s);
                }
                if !in_hsz_p && (prev_p.bot_p < curr_p.top_p || curr_p.top_p < curr_p.bot_p) {
                    in_hsz_p = true;
                    hsz_p = DepthRange::top(curr_p.top_depth, min_p);
                }
            } else if (prev_s.top_p - prev_s.bot_p) * (prev_s.bot_p - curr_s.bot_p) < 0.0
                || (prev_p.top_p - prev_p.bot_p) * (prev_p.bot_p - curr_p.bot_p) < 0.0
            {
                self.critical_depths
                    .push(critical(curr_s.top_depth, layer_num));
                if !in_hsz_p && curr_p.top_p < curr_p.bot_p {
                    in_hsz_p = true;
                    hsz_p = DepthRange::top(curr_p.top_depth, min_p);
                }
                if !in_hsz_s && curr_s.top_p < curr_s.bot_p {
                    in_hsz_s = true;
                    hsz_s = DepthRange::top(curr_s.top_depth, min_s);
                }
            }
            if in_hsz_p && curr_p.bot_p < min_p {
                hsz_p.bot_depth =
                    self.find_depth_from_layers(min_p, layer_num, layer_num, Wave::P)?;
                self.high_slowness_p.push(hsz_p);
                in_hsz_p = false;
            }
            if in_hsz_s && curr_s.bot_p < min_s {
                let wave = if curr_s == curr_p { Wave::P } else { Wave::S };
                hsz_s.bot_depth = self.find_depth_from_layers(min_s, layer_num, layer_num, wave)?;
                self.high_slowness_s.push(hsz_s);
                in_hsz_s = false;
            }
            if min_p > curr_p.bot_p {
                min_p = curr_p.bot_p;
            }
            if min_p > curr_p.top_p {
                min_p = curr_p.top_p;
            }
            if min_s > curr_s.bot_p {
                min_s = curr_s.bot_p;
            }
            if min_s > curr_s.top_p {
                min_s = curr_s.top_p;
            }
        }
        self.critical_depths.push(critical(r, v.layers.len()));
        if in_hsz_s {
            hsz_s.bot_depth = curr_v.bot_depth;
            self.high_slowness_s.push(hsz_s);
        }
        if in_hsz_p {
            hsz_p.bot_depth = curr_v.bot_depth;
            self.high_slowness_p.push(hsz_p);
        }
        if in_fluid {
            fluid_zone.bot_depth = curr_v.bot_depth;
            self.fluid.push(fluid_zone);
        }
        self.validate()
    }

    /// The depth of slowness `p` between two depths (km), the velocity
    /// layers below `top_depth` and above `bot_depth` searched
    /// (`find_depth_from_depths`).
    pub(crate) fn find_depth_from_depths(
        &self,
        p: f64,
        top_depth: f64,
        bot_depth: f64,
        wave: Wave,
    ) -> Result<f64> {
        let v = &self.v_mod;
        let none = || {
            TaupError::Slowness(format!(
                "no velocity layer contains depth {top_depth} or {bot_depth}"
            ))
        };
        let mut top = v.layer_below(top_depth).ok_or_else(none)?;
        if v.layers[top].bot_depth == top_depth {
            top += 1;
        }
        let bot = v.layer_above(bot_depth).ok_or_else(none)?;
        self.find_depth_from_layers(p, top, bot, wave)
    }

    /// The depth of slowness `p` between two velocity layers
    /// (`find_depth_from_layers`).
    fn find_depth_from_layers(
        &self,
        p: f64,
        top_layer: usize,
        bot_layer: usize,
        wave: Wave,
    ) -> Result<f64> {
        if top_layer > bot_layer {
            return slowness_err("find_depth: no layers to search");
        }
        let tol = self.sampling.slowness_tolerance;
        let layers = &self.v_mod.layers;
        for layer_num in top_layer..=bot_layer {
            let vl = layers[layer_num];
            let tv = vl.top(wave);
            let bv = vl.bot(wave);
            let top_p = self.to_slowness(tv, vl.top_depth)?;
            let bot_p = self.to_slowness(bv, vl.bot_depth)?;
            if (top_p - p).abs() < tol {
                return Ok(vl.top_depth);
            }
            if (p - bot_p).abs() < tol {
                return Ok(vl.bot_depth);
            }
            if (top_p - p) * (p - bot_p) >= 0.0 {
                let slope = (bv - tv) / (vl.bot_depth - vl.top_depth);
                return self.interpolate(p, tv, vl.top_depth, slope);
            }
            if layer_num + 1 < layers.len() {
                let next = layers[layer_num + 1];
                let mut ntv = next.top(wave);
                if wave == Wave::S && self.depth_in_fluid(next.top_depth) {
                    ntv = next.top_vp;
                }
                let ntop_p = self.to_slowness(ntv, next.top_depth)?;
                if bot_p >= p && p >= ntop_p {
                    return Ok(next.top_depth);
                }
            }
        }
        slowness_err(format!(
            "slowness p={p} is not contained within the specified layers \
             ({top_layer} to {bot_layer})"
        ))
    }

    fn coarse_sample(&mut self) -> Result<()> {
        let v = Arc::clone(&self.v_mod);
        let r = self.radius;
        let allow_s = self.sampling.allow_inner_core_s;
        let mut p_layers: Vec<SlownessLayer> = v
            .layers
            .iter()
            .map(|l| from_velocity_layer(l, Wave::P, r))
            .collect();
        let mut s_layers: Vec<SlownessLayer> = v
            .layers
            .iter()
            .map(|l| from_velocity_layer(l, Wave::S, r))
            .collect();
        for (k, l) in v.layers.iter().enumerate() {
            if self.depth_in_fluid(l.top_depth) || (!allow_s && l.top_depth >= v.iocb_depth) {
                s_layers[k] = p_layers[k];
            }
        }
        // a zero-thickness layer at each first-order discontinuity
        let mut new_p = Vec::with_capacity(2 * p_layers.len());
        let mut new_s = Vec::with_capacity(2 * s_layers.len());
        for k in 0..v.layers.len() {
            if k > 0 {
                let above = v.layers[k - 1];
                let below = v.layers[k];
                if above.bot_vp != below.top_vp
                    || (above.bot_vs != below.top_vs && (allow_s || below.top_depth < v.iocb_depth))
                {
                    let top_s = if above.bot_vs == 0.0 {
                        above.bot_vp
                    } else {
                        above.bot_vs
                    };
                    let bot_s = if below.top_vs == 0.0 {
                        below.top_vp
                    } else {
                        below.top_vs
                    };
                    let d = above.bot_depth;
                    let zl = VelocityLayer {
                        top_depth: d,
                        bot_depth: d,
                        top_vp: above.bot_vp,
                        bot_vp: below.top_vp,
                        top_vs: top_s,
                        bot_vs: bot_s,
                    };
                    let pl = from_velocity_layer(&zl, Wave::P, r);
                    let mut sl = from_velocity_layer(&zl, Wave::S, r);
                    if (above.bot_vs == 0.0 && below.top_vs == 0.0)
                        || (!allow_s && d >= v.iocb_depth)
                    {
                        sl = pl;
                    }
                    new_p.push(pl);
                    new_s.push(sl);
                }
            }
            new_p.push(p_layers[k]);
            new_s.push(s_layers[k]);
        }
        p_layers = new_p;
        s_layers = new_s;
        self.p_layers = p_layers;
        self.s_layers = s_layers;
        self.p_gen += 1;
        self.s_gen += 1;
        // every high-slowness zone sampled exactly at its bottom
        for wave in [Wave::S, Wave::P] {
            let zones = self.high_slowness(wave).to_vec();
            for zone in zones {
                let mut k = self.layer_number_above(zone.bot_depth, wave)?;
                let mut l = self.layers(wave)[k];
                while l.top_depth == l.bot_depth
                    && (l.top_p - zone.ray_param) * (zone.ray_param - l.bot_p) < 0.0
                {
                    k += 1;
                    l = *self.layers(wave).get(k).ok_or_else(|| {
                        TaupError::Slowness("high-slowness zone past the model".into())
                    })?;
                }
                if zone.ray_param != l.bot_p {
                    self.add_slowness(zone.ray_param, wave)?;
                }
            }
        }
        // P and S consistent: each one's samples added to the other
        for (from, to) in [(Wave::P, Wave::S), (Wave::S, Wave::P)] {
            let mut uniq: Vec<f64> = self
                .layers(from)
                .iter()
                .flat_map(|l| [l.top_p, l.bot_p])
                .collect();
            uniq.sort_by(f64::total_cmp);
            uniq.dedup_by(|a, b| a == b);
            for p in uniq {
                self.add_slowness(p, to)?;
            }
        }
        Ok(())
    }

    /// Add slowness `p` to the sampling of `wave` (`add_slowness`),
    /// splitting each layer that contains it and the layers of the other
    /// wave that are the same layer (fluids). Returns the in-place writes
    /// numpy makes before it builds the new arrays.
    fn add_slowness(&mut self, p: f64, wave: Wave) -> Result<Vec<Write>> {
        self.check_layer_count(self.p_layers.len().max(self.s_layers.len()) as f64 + 1.0)?;
        let other_wave = if wave.is_p() { Wave::S } else { Wave::P };
        let (this_gen, other_gen) = match wave {
            Wave::P => (self.p_gen, self.s_gen),
            Wave::S => (self.s_gen, self.p_gen),
        };
        let layers = self.layers(wave);
        let other = self.layers(other_wave);
        // (index, original, top part, bottom part)
        let mut split: Vec<(usize, SlownessLayer, SlownessLayer, SlownessLayer)> = vec![];
        for (i, l) in layers.iter().enumerate() {
            let inside = (l.top_p - p) * (p - l.bot_p);
            if inside.is_nan() || inside <= 0.0 {
                continue;
            }
            let nonzero = l.top_depth != l.bot_depth;
            let above = self.v_mod.evaluate_above(l.bot_depth, wave)?;
            let below = self.v_mod.evaluate_below(l.top_depth, wave)?;
            let (tv, bv) = if nonzero {
                (below, above)
            } else {
                (above, below)
            };
            if wave == Wave::S {
                if tv == 0.0 {
                    continue;
                }
                if !self.sampling.allow_inner_core_s && l.bot_depth > self.v_mod.iocb_depth {
                    continue;
                }
            }
            let depth = if nonzero {
                let slope = (bv - tv) / (l.bot_depth - l.top_depth);
                self.interpolate(p, tv, l.top_depth, slope)?
            } else {
                l.bot_depth
            };
            let top = SlownessLayer {
                top_p: l.top_p,
                top_depth: l.top_depth,
                bot_p: p,
                bot_depth: depth,
            };
            let bot = SlownessLayer {
                top_p: p,
                top_depth: depth,
                bot_p: l.bot_p,
                bot_depth: l.bot_depth,
            };
            split.push((i, *l, top, bot));
        }
        let mut writes = Vec::new();
        // (position in other, which split)
        let mut pairs: Vec<(usize, usize)> = vec![];
        for (m, (_, orig, _, _)) in split.iter().enumerate() {
            for (j, o) in other.iter().enumerate() {
                if o == orig {
                    pairs.push((j, m));
                }
            }
        }
        let mut new_layers = Vec::with_capacity(layers.len() + split.len());
        let mut next = 0;
        for &(i, _, top, bot) in &split {
            new_layers.extend_from_slice(&layers[next..i]);
            new_layers.push(top);
            new_layers.push(bot);
            writes.push(Write {
                wave,
                generation: this_gen,
                index: i,
                value: bot,
            });
            next = i + 1;
        }
        new_layers.extend_from_slice(&layers[next..]);
        let new_other = if pairs.is_empty() {
            None
        } else {
            let mut written = other.to_vec();
            for &(j, m) in &pairs {
                written[j] = split[m].3;
                writes.push(Write {
                    wave: other_wave,
                    generation: other_gen,
                    index: j,
                    value: split[m].3,
                });
            }
            let mut inserts: Vec<(usize, SlownessLayer)> =
                pairs.iter().map(|&(j, m)| (j, split[m].2)).collect();
            inserts.sort_by_key(|x| x.0);
            let mut out = Vec::with_capacity(written.len() + inserts.len());
            let mut it = inserts.into_iter().peekable();
            for (k, l) in written.into_iter().enumerate() {
                while let Some(&(j, top)) = it.peek() {
                    if j != k {
                        break;
                    }
                    out.push(top);
                    it.next();
                }
                out.push(l);
            }
            Some(out)
        };
        match wave {
            Wave::P => {
                self.p_layers = new_layers;
                self.p_gen += 1;
                if let Some(o) = new_other {
                    self.s_layers = o;
                    self.s_gen += 1;
                }
            }
            Wave::S => {
                self.s_layers = new_layers;
                self.s_gen += 1;
                if let Some(o) = new_other {
                    self.p_layers = o;
                    self.p_gen += 1;
                }
            }
        }
        Ok(writes)
    }

    fn view(&self, wave: Wave, index: usize) -> View {
        let generation = match wave {
            Wave::P => self.p_gen,
            Wave::S => self.s_gen,
        };
        View {
            wave,
            generation,
            index,
            value: self.layers(wave)[index],
        }
    }

    fn ray_param_inc_check(&mut self) -> Result<()> {
        let max = self.sampling.max_delta_p;
        for wave in [Wave::S, Wave::P] {
            let layers = self.layers(wave).to_vec();
            // (each new sample splits a layer of both waves)
            let new: f64 = layers
                .iter()
                .map(|l| ((l.top_p - l.bot_p).abs() / max).ceil() - 1.0)
                .filter(|&n| n > 0.0)
                .sum();
            self.check_layer_count(self.p_layers.len().max(self.s_layers.len()) as f64 + new)?;
            for l in layers {
                let diff = l.top_p - l.bot_p;
                if diff.abs().partial_cmp(&max) != Some(Ordering::Greater) {
                    continue;
                }
                let n = (diff.abs() / max).ceil() as i64;
                let step = diff / n as f64;
                for j in 1..n {
                    let p = l.top_p + j as f64 * step;
                    self.add_slowness(p, Wave::P)?;
                    self.add_slowness(p, Wave::S)?;
                }
            }
        }
        Ok(())
    }

    fn depth_inc_check(&mut self) -> Result<()> {
        let max = self.sampling.max_depth_interval;
        let v = Arc::clone(&self.v_mod);
        for wave in [Wave::S, Wave::P] {
            let layers = self.layers(wave).to_vec();
            let new: f64 = layers
                .iter()
                .map(|l| ((l.bot_depth - l.top_depth) / max).ceil() - 1.0)
                .filter(|&n| n > 0.0)
                .sum();
            self.check_layer_count(self.p_layers.len().max(self.s_layers.len()) as f64 + new)?;
            for l in layers {
                let diff = l.bot_depth - l.top_depth;
                if diff.partial_cmp(&max) != Some(Ordering::Greater) {
                    continue;
                }
                let n = (diff / max).ceil() as i64;
                let step = diff / n as f64;
                let mut slownesses = Vec::with_capacity(n as usize);
                for j in 1..n {
                    let depth = l.top_depth + j as f64 * step;
                    let mut vel = v.evaluate_above(depth, wave)?;
                    if wave == Wave::S
                        && (vel == 0.0
                            || (!self.sampling.allow_inner_core_s && depth >= v.iocb_depth))
                    {
                        vel = v.evaluate_above(depth, Wave::P)?;
                    }
                    slownesses.push(self.to_slowness(vel, depth)?);
                }
                for p in slownesses {
                    self.add_slowness(p, Wave::P)?;
                    self.add_slowness(p, Wave::S)?;
                }
            }
        }
        Ok(())
    }

    fn add_both(&mut self, p: f64, views: &mut [&mut View]) -> Result<()> {
        for wave in [Wave::P, Wave::S] {
            let writes = self.add_slowness(p, wave)?;
            for v in views.iter_mut() {
                v.apply(&writes);
            }
        }
        Ok(())
    }

    fn distance_check(&mut self) -> Result<()> {
        let s = self.sampling;
        for wave in [Wave::S, Wave::P] {
            let mut is_curr_ok = false;
            let mut is_prev_ok = false;
            let mut prev_prev: Option<TimeDist> = None;
            let mut prev_td: Option<TimeDist> = None;
            let mut curr_td: Option<TimeDist> = None;
            let mut j: usize = 0;
            let mut s_layer = self.view(wave, 0);
            while j < self.layers(wave).len() {
                let mut prev_s_layer = s_layer;
                s_layer = self.view(wave, j);
                let sl = s_layer.value;
                if self
                    .depth_in_high_slowness(sl.bot_depth, sl.bot_p, wave)
                    .is_none()
                    && self
                        .depth_in_high_slowness(sl.top_depth, sl.top_p, wave)
                        .is_none()
                {
                    if is_curr_ok && curr_td.is_some() {
                        prev_prev = if is_prev_ok { prev_td } else { None };
                        prev_td = curr_td;
                        is_prev_ok = true;
                    } else {
                        prev_td = Some(self.approx_distance(j as isize - 1, sl.top_p, wave)?);
                        is_prev_ok = true;
                    }
                    let curr = self.approx_distance(j as isize, sl.bot_p, wave)?;
                    curr_td = Some(curr);
                    is_curr_ok = true;
                    let prev = prev_td.expect("set above");
                    if (prev.dist - curr.dist).abs() > s.max_range_interval
                        && (sl.top_p - sl.bot_p).abs() > 2.0 * s.min_delta_p
                    {
                        let p = (sl.top_p + sl.bot_p) / 2.0;
                        self.add_both(p, &mut [&mut s_layer, &mut prev_s_layer])?;
                        curr_td = prev_td;
                        is_curr_ok = is_prev_ok;
                        prev_td = prev_prev;
                        prev_prev = None;
                        is_prev_ok = prev_td.is_some();
                    } else {
                        let split_p = (sl.top_p + sl.bot_p) / 2.0;
                        let all_but = self.approx_distance(j as isize - 1, split_p, wave)?;
                        let split = SlownessLayer {
                            top_p: sl.top_p,
                            top_depth: sl.top_depth,
                            bot_p: split_p,
                            bot_depth: bullen_depth_for(&sl, split_p, self.radius, true)?,
                        };
                        let just = bullen_radial(&split, split_p, self.radius);
                        if bad(just) {
                            return slowness_err("timedist.time or .dist < 0 or NaN");
                        }
                        let split_time = all_but.time + 2.0 * just.time;
                        let split_dist = all_but.dist + 2.0 * just.dist;
                        let diff = curr.time
                            - ((split_time - prev.time)
                                * ((curr.dist - prev.dist) / (split_dist - prev.dist))
                                + prev.time);
                        if diff.abs() > s.max_interp_error {
                            let p1 = (prev_s_layer.value.top_p + prev_s_layer.value.bot_p) / 2.0;
                            let p2 = (sl.top_p + sl.bot_p) / 2.0;
                            self.add_both(p1, &mut [&mut s_layer, &mut prev_s_layer])?;
                            self.add_both(p2, &mut [&mut s_layer, &mut prev_s_layer])?;
                            curr_td = prev_prev;
                            is_curr_ok = curr_td.is_some();
                            is_prev_ok = false;
                            if j > 0 {
                                j -= 1;
                                s_layer = self.view(wave, j.saturating_sub(1));
                            } else {
                                is_prev_ok = false;
                                is_curr_ok = false;
                            }
                        } else {
                            j += 1;
                        }
                    }
                } else {
                    prev_prev = None;
                    prev_td = None;
                    curr_td = None;
                    is_curr_ok = false;
                    is_prev_ok = false;
                    j += 1;
                }
            }
        }
        Ok(())
    }

    /// Time and distance of a ray from a surface source turning at the
    /// bottom of layer `turn` (`approx_distance`).
    fn approx_distance(&self, turn: isize, p: f64, wave: Wave) -> Result<TimeDist> {
        if turn >= self.layers(wave).len() as isize {
            return slowness_err("can't calculate a distance below the last layer");
        }
        if p < 0.0 {
            return slowness_err("ray parameter must not be negative");
        }
        if turn < 0 {
            return Ok(TimeDist::default());
        }
        let mut times = Vec::with_capacity(turn as usize + 1);
        let mut dists = Vec::with_capacity(turn as usize + 1);
        for k in 0..=turn as usize {
            let td = self.layer_time_dist(p, k, wave, true, false)?;
            times.push(td.time);
            dists.push(td.dist);
        }
        Ok(TimeDist {
            // numpy sums from 0.0, so never to -0.0
            time: 2.0 * (0.0 + pairwise(&times)),
            dist: 2.0 * (0.0 + pairwise(&dists)),
        })
    }

    /// Time and distance increments of ray parameter `p` through layer
    /// `k` of `wave` (`layer_time_dist`), half of a round trip. A ray
    /// turning in the layer (allowed without `check`) turns at the depth
    /// of `p`.
    pub(crate) fn layer_time_dist(
        &self,
        p: f64,
        k: usize,
        wave: Wave,
        check: bool,
        allow_turn: bool,
    ) -> Result<TimeDist> {
        let mut l = self.layers(wave)[k];
        if check {
            if !allow_turn && p > np_minimum(l.top_p, l.bot_p) {
                return slowness_err(format!(
                    "ray turns in the middle of this layer! layer_num = {k}"
                ));
            }
            if p > l.top_p {
                return slowness_err(
                    "ray cannot propagate within this layer, given ray param too large",
                );
            }
        }
        if p < 0.0 {
            return slowness_err("ray parameter must not be negative");
        }
        if p > l.bot_p {
            let turn = bullen_depth_for(&l, p, self.radius, false)?;
            l.bot_p = p;
            l.bot_depth = turn;
        }
        if check && p > np_maximum(l.top_p, l.bot_p) {
            return slowness_err(
                "ray cannot propagate within this layer, given ray param too large",
            );
        }
        if l.top_depth == l.bot_depth {
            return Ok(TimeDist::default());
        }
        let r = self.radius;
        if p == 0.0 && l.bot_depth == r {
            if k != self.layers(wave).len() - 1 {
                return slowness_err("there are layers deeper than the centre of the planet");
            }
            return Ok(TimeDist {
                time: l.top_p,
                dist: std::f64::consts::FRAC_PI_2,
            });
        }
        let top_radius = r - l.top_depth;
        let bot_radius = r - l.bot_depth;
        let vel = bot_radius / l.bot_p;
        let td = if (top_radius / l.top_p - vel).abs() < self.sampling.slowness_tolerance {
            let mut top_term = top_radius * top_radius - (p * vel) * (p * vel);
            if top_term.abs() < self.sampling.slowness_tolerance {
                top_term = 0.0;
            }
            let bot_term = if p != l.bot_p {
                bot_radius * bot_radius - (p * vel) * (p * vel)
            } else {
                0.0
            };
            let b = top_term.sqrt() - bot_term.sqrt();
            TimeDist {
                time: b / vel,
                dist: (b * p * vel / (top_radius * bot_radius)).asin(),
            }
        } else {
            let td = bullen_radial(&l, p, r);
            if check && bad(td) {
                return slowness_err("timedist.time or .dist < 0 or NaN");
            }
            td
        };
        if check && bad(td) {
            return slowness_err("layer time|dist < 0 or NaN");
        }
        Ok(td)
    }

    fn fix_critical_points(&mut self) -> Result<()> {
        let mut cds = std::mem::take(&mut self.critical_depths);
        for cd in cds.iter_mut() {
            for wave in [Wave::P, Wave::S] {
                let mut k = self.layer_number_below(cd.depth, wave)?;
                let layers = self.layers(wave);
                if k == layers.len() - 1 && layers[k].bot_depth == cd.depth {
                    k += 1;
                }
                match wave {
                    Wave::P => cd.p_layer_num = k,
                    Wave::S => cd.s_layer_num = k,
                }
            }
        }
        self.critical_depths = cds;
        Ok(())
    }

    /// Consistency checks of the sampling (`validate`).
    pub fn validate(&self) -> Result<()> {
        if self.radius <= 0.0 {
            return slowness_err("radius of planet must be positive");
        }
        for wave in [Wave::P, Wave::S] {
            let mut prev = -1e300;
            for z in self.high_slowness(wave) {
                if z.top_depth >= z.bot_depth {
                    return slowness_err("high slowness zone has zero or negative thickness");
                }
                if z.top_depth < prev
                    || (z.top_depth == prev && !self.v_mod.is_discontinuity(z.top_depth))
                {
                    return slowness_err("high slowness zone overlaps previous zone");
                }
                prev = z.bot_depth;
            }
        }
        let mut prev = -1e300;
        for f in &self.fluid {
            if f.top_depth >= f.bot_depth {
                return slowness_err("fluid zone has zero or negative thickness");
            }
            if f.top_depth <= prev {
                return slowness_err("fluid zone overlaps previous zone");
            }
            prev = f.bot_depth;
        }
        for layers in [&self.p_layers, &self.s_layers] {
            if layers.is_empty() {
                continue;
            }
            for l in layers.iter() {
                if l.top_p.is_nan() || l.bot_p.is_nan() {
                    return slowness_err("slowness layer has NaN values");
                }
                if l.top_p < 0.0 || l.bot_p < 0.0 {
                    return slowness_err("slowness layer has negative slowness");
                }
                if l.top_depth > l.bot_depth {
                    return slowness_err("slowness layer has negative thickness");
                }
                if l.top_depth.is_nan() || l.bot_depth.is_nan() {
                    return slowness_err("slowness layer depth is NaN");
                }
                if l.bot_depth > self.radius {
                    return slowness_err("slowness layer deeper than the radius of the planet");
                }
            }
            for w in layers.windows(2) {
                if w[1].top_p != w[0].bot_p {
                    return slowness_err("slowness layer does not agree with the previous layer");
                }
                if w[1].top_depth != w[0].bot_depth {
                    return slowness_err("gap or overlap between slowness layers");
                }
            }
            if layers[0].top_depth != 0.0 {
                return slowness_err("gap between slowness layers at the surface");
            }
        }
        Ok(())
    }

    /// The smallest ray parameter that turns (not reflects) at or above
    /// `depth` (`get_min_turn_ray_param`).
    pub fn min_turn_ray_param(&self, depth: f64, wave: Wave) -> Result<f64> {
        let mut min = 1e300;
        if self.depth_in_high_slowness(depth, 1e300, wave).is_some() {
            for l in self.layers(wave) {
                if l.bot_depth == depth {
                    return Ok(pymin(min, l.bot_p));
                } else if l.bot_depth > depth {
                    return Ok(pymin(min, evaluate_at_bullen(l, depth, self.radius)?));
                }
                min = pymin(min, l.bot_p);
            }
            Ok(min)
        } else {
            let l = self.layers(wave)[self.layer_number_above(depth, wave)?];
            if depth == l.bot_depth {
                Ok(l.bot_p)
            } else {
                evaluate_at_bullen(&l, depth, self.radius)
            }
        }
    }

    /// The smallest ray parameter that turns or reflects at or above
    /// `depth` (`get_min_ray_param`).
    pub fn min_ray_param(&self, depth: f64, wave: Wave) -> Result<f64> {
        let mut min = self.min_turn_ray_param(depth, wave)?;
        let layers = self.layers(wave);
        let above = layers[self.layer_number_above(depth, wave)?];
        let below = layers[self.layer_number_below(depth, wave)?];
        if above.bot_depth == depth {
            min = pymin(pymin(min, above.bot_p), below.top_p);
        }
        Ok(min)
    }

    /// A copy of the model with the layers of `wave` split at `depth`
    /// (`split_layer`): `(model, needed_split, moved_sample, ray_param)`.
    pub fn split_layer(&self, depth: f64, wave: Wave) -> Result<(SlownessModel, bool, bool, f64)> {
        let k = self.layer_number_above(depth, wave)?;
        let l = self.layers(wave)[k];
        if l.top_depth == depth || l.bot_depth == depth {
            return Ok((self.clone(), false, false, 0.0));
        }
        let mut out = self.clone();
        if (l.top_depth - depth).abs() < 0.000001 && k > 0 {
            let above = self.layers(wave)[k - 1];
            let layers = match wave {
                Wave::P => &mut out.p_layers,
                Wave::S => &mut out.s_layers,
            };
            layers[k] = SlownessLayer {
                top_depth: depth,
                ..l
            };
            layers[k - 1] = SlownessLayer {
                bot_depth: depth,
                ..above
            };
            return Ok((out, false, true, above.bot_p));
        }
        if (depth - l.bot_depth).abs() < 0.000001 && k + 1 < self.layers(wave).len() {
            let below = self.layers(wave)[k + 1];
            let layers = match wave {
                Wave::P => &mut out.p_layers,
                Wave::S => &mut out.s_layers,
            };
            layers[k] = SlownessLayer {
                bot_depth: depth,
                ..l
            };
            layers[k + 1] = SlownessLayer {
                top_depth: depth,
                ..below
            };
            return Ok((out, false, true, below.bot_p));
        }
        let p = evaluate_at_bullen(&l, depth, self.radius)?;
        let top = SlownessLayer {
            top_p: l.top_p,
            top_depth: l.top_depth,
            bot_p: p,
            bot_depth: depth,
        };
        let bot = SlownessLayer {
            top_p: p,
            top_depth: depth,
            bot_p: l.bot_p,
            bot_depth: l.bot_depth,
        };
        let (layers, other) = match wave {
            Wave::P => (&mut out.p_layers, &mut out.s_layers),
            Wave::S => (&mut out.s_layers, &mut out.p_layers),
        };
        layers[k] = bot;
        layers.insert(k, top);
        *other = self.fix_other_layers(other, p, &l, top, bot)?;
        Ok((out, true, false, p))
    }

    /// The layers of the other wave after a split (`_fix_other_layers`):
    /// a shared (fluid) layer split the same way, and every layer that
    /// contains the new slowness split at its depth.
    fn fix_other_layers(
        &self,
        other: &[SlownessLayer],
        p: f64,
        changed: &SlownessLayer,
        top: SlownessLayer,
        bot: SlownessLayer,
    ) -> Result<Vec<SlownessLayer>> {
        let mut out = Vec::with_capacity(other.len() + 2);
        for l in other {
            if l == changed {
                out.push(top);
                out.push(bot);
            } else {
                out.push(*l);
            }
        }
        let snapshot = out.clone();
        let mut added = 0;
        for (k, l) in snapshot.iter().enumerate() {
            if (l.top_p - p) * (p - l.bot_p) > 0.0 {
                let d = bullen_depth_for(l, p, self.radius, true)?;
                let t = SlownessLayer {
                    top_p: l.top_p,
                    top_depth: l.top_depth,
                    bot_p: p,
                    bot_depth: d,
                };
                let b = SlownessLayer {
                    top_p: p,
                    top_depth: d,
                    bot_p: l.bot_p,
                    bot_depth: l.bot_depth,
                };
                out[k + added] = b;
                out.insert(k + added, t);
                added += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(top_p: f64, top_depth: f64, bot_p: f64, bot_depth: f64) -> SlownessLayer {
        SlownessLayer {
            top_p,
            top_depth,
            bot_p,
            bot_depth,
        }
    }

    #[test]
    fn bullen_depth_ends_and_outside() {
        let l = layer(1000.0, 0.0, 900.0, 100.0);
        assert_eq!(bullen_depth_for(&l, 1000.0, 6371.0, true).unwrap(), 0.0);
        assert_eq!(bullen_depth_for(&l, 900.0, 6371.0, true).unwrap(), 100.0);
        let d = bullen_depth_for(&l, 950.0, 6371.0, true).unwrap();
        assert!(d > 0.0 && d < 100.0);
        assert!(bullen_depth_for(&l, 800.0, 6371.0, true).is_err());
        assert!(bullen_depth_for(&l, 800.0, 6371.0, false).unwrap().is_nan());
        let flat = layer(500.0, 10.0, 500.0, 10.0);
        assert_eq!(bullen_depth_for(&flat, 500.0, 6371.0, true).unwrap(), 10.0);
        // the centre: linear
        let c = layer(100.0, 6000.0, 0.0, 6371.0);
        let d = bullen_depth_for(&c, 50.0, 6371.0, true).unwrap();
        assert!((d - 6185.5).abs() < 1e-9);
    }

    #[test]
    fn bullen_slowness_at_ends() {
        let l = layer(1000.0, 0.0, 900.0, 100.0);
        assert_eq!(evaluate_at_bullen(&l, 0.0, 6371.0).unwrap(), 1000.0);
        assert_eq!(evaluate_at_bullen(&l, 100.0, 6371.0).unwrap(), 900.0);
        let mid = evaluate_at_bullen(&l, 50.0, 6371.0).unwrap();
        assert!(mid < 1000.0 && mid > 900.0);
        // a thin layer whose power law overflows falls back to linear
        let thin = layer(1000.0, 10.0, 999.0, 10.000_000_1);
        let v = evaluate_at_bullen(&thin, 10.000_000_05, 6371.0).unwrap();
        assert!((999.0..=1000.0).contains(&v));
        let neg = layer(-1.0, 0.0, -2.0, 1.0);
        assert!(evaluate_at_bullen(&neg, 0.5, 6371.0).is_err());
    }

    #[test]
    fn thin_layers_have_no_increment() {
        let l = layer(1000.0, 10.0, 999.0, 10.0);
        assert_eq!(bullen_radial(&l, 900.0, 6371.0), TimeDist::default());
    }
}
