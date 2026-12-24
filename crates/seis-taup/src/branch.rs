//! Tau branches: the time, distance and tau of every ray parameter
//! through the depth range between two critical depths (ObsPy's
//! `tau_branch.py` and the C loop `tau_branch_calc_time_dist_inner_loop`).

use std::cmp::Ordering;

use dasrust_core::kernels::sum::pairwise;

use crate::error::{Result, tau_err};
use crate::phase::PathPoint;
use crate::slowness::{
    SlownessLayer, SlownessModel, TimeDist, bullen_depth_for, bullen_radial_checked,
};
use crate::velocity::Wave;

/// One branch of a tau model.
#[derive(Debug, Clone, PartialEq)]
pub struct TauBranch {
    /// Top depth (km).
    pub top_depth: f64,
    /// Bottom depth (km).
    pub bot_depth: f64,
    /// The wave of the branch.
    pub wave: Wave,
    /// Largest ray parameter that propagates in the branch (s/rad).
    pub max_ray_param: f64,
    /// Smallest ray parameter that turns, not reflects, in or above the
    /// branch (s/rad).
    pub min_turn_ray_param: f64,
    /// Smallest ray parameter that turns or reflects in or above the
    /// branch (s/rad).
    pub min_ray_param: f64,
    /// Time of each ray parameter of the model through the branch (s).
    pub time: Vec<f64>,
    /// Distance of each ray parameter through the branch (rad).
    pub dist: Vec<f64>,
    /// Tau of each ray parameter (s).
    pub tau: Vec<f64>,
}

impl TauBranch {
    fn empty(top_depth: f64, bot_depth: f64, wave: Wave) -> Self {
        TauBranch {
            top_depth,
            bot_depth,
            wave,
            max_ray_param: 0.0,
            min_turn_ray_param: 0.0,
            min_ray_param: 0.0,
            time: vec![],
            dist: vec![],
            tau: vec![],
        }
    }

    /// The branch between two depths for the ray parameters of the model
    /// (`create_branch`); `min_p_so_far` is the largest ray parameter that
    /// reaches the top of the branch.
    pub fn create(
        s_mod: &SlownessModel,
        top_depth: f64,
        bot_depth: f64,
        wave: Wave,
        min_p_so_far: f64,
        ray_params: &[f64],
    ) -> Result<Self> {
        let mut b = TauBranch::empty(top_depth, bot_depth, wave);
        let top_num = s_mod.layer_number_below(b.top_depth, wave)?;
        let bot_num = s_mod.layer_number_above(b.bot_depth, wave)?;
        let layers = s_mod.layers(wave);
        let top = layers[top_num];
        let bot = layers[bot_num];
        if top.top_depth != b.top_depth || bot.bot_depth != b.bot_depth {
            if top.top_depth != b.top_depth && (top.top_depth - b.top_depth).abs() < 0.000001 {
                b.top_depth = top.top_depth;
            } else if bot.bot_depth != b.bot_depth && (bot.bot_depth - b.bot_depth).abs() < 0.000001
            {
                b.bot_depth = bot.bot_depth;
            } else {
                return tau_err(format!(
                    "branch not compatible with the slowness sampling at depth {}",
                    b.top_depth
                ));
            }
        }
        b.max_ray_param = min_p_so_far;
        b.min_turn_ray_param = s_mod.min_turn_ray_param(b.bot_depth, wave)?;
        b.min_ray_param = s_mod.min_ray_param(b.bot_depth, wave)?;
        let td: Vec<TimeDist> = ray_params
            .iter()
            .map(|&p| b.calc_time_dist(s_mod, top_num, bot_num, p, false))
            .collect::<Result<_>>()?;
        b.time = td.iter().map(|t| t.time).collect();
        b.dist = td.iter().map(|t| t.dist).collect();
        b.tau = ray_params
            .iter()
            .zip(&td)
            .map(|(p, t)| t.time - p * t.dist)
            .collect();
        Ok(b)
    }

    /// Time and distance of ray parameter `p` through layers `top..=bot`
    /// (`calc_time_dist`): zero above the branch's largest ray parameter,
    /// else the sum down to the layer where the ray turns, that layer
    /// included with `allow_turn`.
    pub(crate) fn calc_time_dist(
        &self,
        s_mod: &SlownessModel,
        top: usize,
        bot: usize,
        p: f64,
        allow_turn: bool,
    ) -> Result<TimeDist> {
        let mut out = TimeDist::default();
        if p > self.max_ray_param {
            return Ok(out);
        }
        let layers = s_mod.layers(self.wave);
        let mut j = top;
        while j <= bot {
            let l = layers[j];
            if p > l.top_p || p > l.bot_p {
                break;
            }
            let td = s_mod.layer_time_dist(p, j, self.wave, false, true)?;
            out.time += td.time;
            out.dist += td.dist;
            j += 1;
        }
        if j <= bot && allow_turn {
            let l = layers[j];
            if (l.top_p - p) * (p - l.bot_p) > 0.0 {
                let td = s_mod.layer_time_dist(p, j, self.wave, false, true)?;
                out.time += td.time;
                out.dist += td.dist;
            }
        }
        Ok(out)
    }

    fn layer_range(&self, s_mod: &SlownessModel) -> Result<(usize, usize)> {
        let top_num = s_mod.layer_number_below(self.top_depth, self.wave)?;
        let bot_num = s_mod.layer_number_above(self.bot_depth, self.wave)?;
        let layers = s_mod.layers(self.wave);
        if layers[top_num].top_depth != self.top_depth
            || layers[bot_num].bot_depth != self.bot_depth
        {
            return tau_err("branch depths not compatible with the slowness sampling");
        }
        Ok((top_num, bot_num))
    }

    /// The path of ray parameter `p` through the branch, going down or
    /// up (`TauBranch.path`): one point per slowness layer crossed, with
    /// the time and distance increments of the layer and the depth where
    /// the ray leaves it, the layer where it turns included (by the
    /// Bullen law). Empty when `p` does not reach the branch.
    pub(crate) fn path(&self, p: f64, down: bool, s_mod: &SlownessModel) -> Result<Vec<PathPoint>> {
        if p > self.max_ray_param {
            return Ok(vec![]);
        }
        if p.is_nan() || p < 0.0 {
            return tau_err(format!("ray parameter {p} is negative"));
        }
        let (top, bot) = self.layer_range(s_mod)?;
        if bot < top {
            return tau_err("branch has no slowness layers");
        }
        let wave = self.wave;
        let layers = s_mod.layers(wave);
        let radius = s_mod.radius;
        let thick = |l: &SlownessLayer| l.top_depth != l.bot_depth;
        let point = |td: TimeDist, depth: f64| PathPoint {
            ray_param: p,
            time: td.time,
            dist: td.dist,
            depth,
        };
        // The part of layer `l` above the depth where `p` turns.
        let turning = |l: &SlownessLayer| -> Result<(TimeDist, f64)> {
            let turn = bullen_depth_for(l, p, radius, true)?;
            let part = SlownessLayer {
                top_p: l.top_p,
                top_depth: l.top_depth,
                bot_p: p,
                bot_depth: turn,
            };
            Ok((bullen_radial_checked(&part, p, radius)?, turn))
        };
        let mut out = vec![];
        if down {
            // Down through the layers whose bottom `p` reaches (skipping
            // those of no thickness), then turn in the next.
            let mut next = top;
            for (j, l) in layers.iter().enumerate().take(bot + 1).skip(top) {
                // (not >=, NaN included)
                if matches!(l.bot_p.partial_cmp(&p), None | Some(Ordering::Less)) {
                    break;
                }
                if thick(l) {
                    let td = s_mod.layer_time_dist(p, j, wave, true, false)?;
                    out.push(point(td, l.bot_depth));
                    next = j + 1;
                }
            }
            if next <= bot && thick(&layers[next]) {
                let (td, turn) = turning(&layers[next])?;
                out.push(point(td, turn));
            }
        } else {
            // Up from the layer where `p` turns: skip the layers below it
            // (whose top `p` does not reach, or of no thickness), keeping
            // the top layer whatever it is.
            let up: Vec<usize> = (top..=bot).rev().collect();
            let below = up
                .iter()
                .take_while(|&&j| layers[j].top_p <= p || !thick(&layers[j]))
                .count()
                .min(up.len() - 1);
            let mut first = below;
            let l = layers[up[below]];
            if l.bot_p < p {
                let (td, _) = turning(&l)?;
                out.push(point(td, l.top_depth));
                first += 1;
            }
            for &j in &up[first..] {
                let l = layers[j];
                if thick(&l) {
                    let td = s_mod.layer_time_dist(p, j, wave, true, false)?;
                    out.push(point(td, l.top_depth));
                }
            }
        }
        Ok(out)
    }

    /// Insert ray parameter `p` at `index` of the branch's arrays
    /// (`insert`).
    pub fn insert(&mut self, p: f64, s_mod: &SlownessModel, index: usize) -> Result<()> {
        let (top_num, bot_num) = self.layer_range(s_mod)?;
        let layers = s_mod.layers(self.wave);
        let top = layers[top_num];
        let mut new_time = 0.0;
        let mut new_dist = 0.0;
        // (A ray that turns above the branch, whatever its top layer.)
        if p <= self.max_ray_param && top.bot_p >= p && top.top_p >= p {
            let mut times = vec![];
            let mut dists = vec![];
            for (k, l) in layers.iter().enumerate().take(bot_num + 1).skip(top_num) {
                // (not >=, NaN included)
                if matches!(l.bot_p.partial_cmp(&p), None | Some(Ordering::Less)) {
                    break;
                }
                let td = s_mod.layer_time_dist(p, k, self.wave, true, false)?;
                times.push(td.time);
                dists.push(td.dist);
            }
            if !times.is_empty() {
                // numpy sums from 0.0, so never to -0.0
                new_time = 0.0 + pairwise(&times);
                new_dist = 0.0 + pairwise(&dists);
            }
        }
        let new_tau = new_time - p * new_dist;
        self.time.insert(index, new_time);
        self.dist.insert(index, new_dist);
        self.tau.insert(index, new_tau);
        Ok(())
    }

    /// The part of this branch below `top_branch`, a branch with the same
    /// top (`difference`). `index_p` and `index_s` are the indices of ray
    /// parameters new to the model since this branch was made (-1 for
    /// none); `ray_params` are the model's ray parameters with them.
    pub fn difference(
        &self,
        top_branch: &TauBranch,
        index_p: isize,
        index_s: isize,
        s_mod: &SlownessModel,
        ray_params: &[f64],
    ) -> Result<TauBranch> {
        if (top_branch.top_depth != self.top_depth || top_branch.bot_depth > self.bot_depth)
            && !(top_branch.top_depth != self.top_depth
                && (top_branch.top_depth - self.top_depth).abs() < 0.000001)
        {
            return tau_err("branch not compatible with the slowness sampling");
        }
        if top_branch.wave != self.wave {
            return tau_err("cannot subtract branches of different waves");
        }
        let wave = self.wave;
        let layers = s_mod.layers(wave);
        let top_num = s_mod.layer_number_below(top_branch.bot_depth, wave)?;
        let mut bot_num = s_mod.layer_number_below(self.bot_depth, wave)?;
        let mut bot = layers[bot_num];
        if bot.top_depth == self.bot_depth && bot.bot_depth > self.bot_depth {
            bot_num = bot_num.checked_sub(1).ok_or_else(|| {
                crate::error::TaupError::Tau("no layer above the branch bottom".into())
            })?;
            bot = layers[bot_num];
        }
        if layers[top_num].top_depth != top_branch.bot_depth || bot.bot_depth != self.bot_depth {
            return tau_err("branch not compatible with the slowness sampling");
        }
        let top_p_at = |w: Wave| -> Result<f64> {
            let k = s_mod.layer_number_below(top_branch.bot_depth, w)?;
            Ok(s_mod.layers(w)[k].top_p)
        };
        if index_p >= 0 && top_p_at(Wave::P)? != ray_params[index_p as usize] {
            return tau_err("P wave index does not match the top layer");
        }
        if index_s >= 0 && top_p_at(Wave::S)? != ray_params[index_s as usize] {
            return tau_err("S wave index does not match the top layer");
        }
        let mut out = TauBranch::empty(top_branch.bot_depth, self.bot_depth, wave);
        out.max_ray_param = top_branch.min_ray_param;
        out.min_turn_ray_param = self.min_turn_ray_param;
        out.min_ray_param = self.min_ray_param;
        let index_s = if index_s != -1 && index_s != index_p {
            index_s
        } else {
            -1
        };
        let mut new: Vec<(usize, TimeDist, f64)> = vec![];
        for idx in [index_p, index_s] {
            if idx != -1 {
                let p = ray_params[idx as usize];
                let td = out.calc_time_dist(s_mod, top_num, bot_num, p, false)?;
                new.push((idx as usize, td, p));
            }
        }
        let n = self.dist.len() + new.len();
        if top_branch.time.len() != n {
            return tau_err("branches of different ray parameter sampling");
        }
        out.time = Vec::with_capacity(n);
        out.dist = Vec::with_capacity(n);
        out.tau = Vec::with_capacity(n);
        let mut src = 0;
        for k in 0..n {
            if let Some((_, td, p)) = new.iter().find(|x| x.0 == k) {
                out.time.push(td.time);
                out.dist.push(td.dist);
                out.tau.push(td.time - p * td.dist);
            } else {
                out.time.push(self.time[src] - top_branch.time[k]);
                out.dist.push(self.dist[src] - top_branch.dist[k]);
                out.tau.push(self.tau[src] - top_branch.tau[k]);
                src += 1;
            }
        }
        Ok(out)
    }
}
