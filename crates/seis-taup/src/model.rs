//! Tau models: the tau branches of a slowness model, corrected for the
//! depth of a source or receiver (ObsPy's `tau_model.py`).

use std::sync::Arc;

use crate::branch::TauBranch;
use crate::error::{Result, TaupError, tau_err};
use crate::slowness::{SlownessModel, pymin};
use crate::velocity::Wave;

/// The tau branches of a model, P and S, for a source at one depth.
#[derive(Debug, Clone)]
pub struct TauModel {
    /// The slowness sampling, split at the source and receiver depths.
    pub s_mod: Arc<SlownessModel>,
    /// Radius of the planet (km).
    pub radius: f64,
    /// Depth of the source (km).
    pub source_depth: f64,
    /// The branch whose top is the source.
    pub source_branch: usize,
    /// The ray parameters of the model, decreasing (s/rad).
    pub ray_params: Vec<f64>,
    /// The P branches, top down.
    pub p_branches: Vec<TauBranch>,
    /// The S branches, top down.
    pub s_branches: Vec<TauBranch>,
    /// The branch whose top is the Moho.
    pub moho_branch: usize,
    /// The branch whose top is the core-mantle boundary.
    pub cmb_branch: usize,
    /// The branch whose top is the inner-core boundary.
    pub iocb_branch: usize,
    /// Depth of the Moho (km).
    pub moho_depth: f64,
    /// Depth of the core-mantle boundary (km).
    pub cmb_depth: f64,
    /// Depth of the inner-core boundary (km).
    pub iocb_depth: f64,
    /// Branch boundaries that are not discontinuities of the velocity
    /// model (source and receiver depths).
    pub no_discon_depths: Vec<f64>,
}

impl TauModel {
    /// The tau model of a surface source (`calc_tau_inc_from`).
    pub fn new(s_mod: Arc<SlownessModel>) -> Result<Self> {
        if s_mod.p_layers.is_empty() || s_mod.s_layers.is_empty() {
            return Err(TaupError::Slowness("no slowness samples".into()));
        }
        s_mod.validate()?;
        let mut ray_params = Vec::with_capacity(s_mod.s_layers.len() + 1);
        let mut min_p = s_mod.s_layers[0].top_p;
        ray_params.push(min_p);
        for l in &s_mod.s_layers {
            if l.top_p < min_p {
                ray_params.push(l.top_p);
                min_p = l.top_p;
            }
            if l.bot_p < min_p {
                ray_params.push(l.bot_p);
                min_p = l.bot_p;
            }
        }
        let cds = &s_mod.critical_depths;
        let mut branches: [Vec<TauBranch>; 2] = [vec![], vec![]];
        for (wave_num, wave) in [Wave::P, Wave::S].into_iter().enumerate() {
            let layers = s_mod.layers(wave);
            let mut min_p = layers[0].top_p;
            for w in cds.windows(2) {
                let (top, bot) = (w[0], w[1]);
                let b = TauBranch::create(&s_mod, top.depth, bot.depth, wave, min_p, &ray_params)?;
                branches[wave_num].push(b);
                let top_l = layers[top.layer_num(wave)];
                let bot_l = layers[bot.layer_num(wave) - 1];
                min_p = pymin(min_p, pymin(top_l.top_p, bot_l.bot_p));
                let above = layers[s_mod.layer_number_above(bot.depth, wave)?];
                min_p = pymin(min_p, above.bot_p);
            }
        }
        let [p_branches, s_branches] = branches;
        let v = &s_mod.v_mod;
        let (mut best_moho, mut best_cmb, mut best_iocb) = (1e300, 1e300, 1e300);
        let (mut moho_branch, mut cmb_branch, mut iocb_branch) = (0, 0, 0);
        for (k, b) in p_branches.iter().enumerate() {
            if (b.top_depth - v.moho_depth).abs() <= best_moho {
                moho_branch = k;
                best_moho = (b.top_depth - v.moho_depth).abs();
            }
            if (b.top_depth - v.cmb_depth).abs() < best_cmb {
                cmb_branch = k;
                best_cmb = (b.top_depth - v.cmb_depth).abs();
            }
            if (b.top_depth - v.iocb_depth).abs() < best_iocb {
                iocb_branch = k;
                best_iocb = (b.top_depth - v.iocb_depth).abs();
            }
        }
        let n = p_branches.len();
        let last = &p_branches[n - 1];
        let mut cmb_depth = f64::NAN;
        let mut iocb_depth = f64::NAN;
        if (last.bot_depth - v.cmb_depth).abs() < best_cmb {
            cmb_branch = n;
            cmb_depth = last.bot_depth;
        }
        if (last.bot_depth - v.iocb_depth).abs() < best_iocb {
            iocb_branch = n;
            iocb_depth = last.bot_depth;
        }
        let moho_depth = p_branches[moho_branch].top_depth;
        if cmb_branch < n {
            cmb_depth = p_branches[cmb_branch].top_depth;
        }
        if iocb_branch < n {
            iocb_depth = p_branches[iocb_branch].top_depth;
        }
        let radius = s_mod.radius;
        Ok(TauModel {
            s_mod,
            radius,
            source_depth: 0.0,
            source_branch: 0,
            ray_params,
            p_branches,
            s_branches,
            moho_branch,
            cmb_branch,
            iocb_branch,
            moho_depth,
            cmb_depth,
            iocb_depth,
            no_discon_depths: vec![],
        })
    }

    /// The branches of `wave`.
    pub fn branches(&self, wave: Wave) -> &[TauBranch] {
        match wave {
            Wave::P => &self.p_branches,
            Wave::S => &self.s_branches,
        }
    }

    /// The branch of `wave` numbered `k`.
    pub fn branch(&self, k: usize, wave: Wave) -> &TauBranch {
        &self.branches(wave)[k]
    }

    /// Number of branches.
    pub fn n_branches(&self) -> usize {
        self.p_branches.len()
    }

    /// The model for a source at `depth` (`depth_correct`, without the
    /// cache, which [`crate::Model`] keeps).
    pub fn depth_correct(&self, depth: f64) -> Result<TauModel> {
        if self.source_depth != 0.0 {
            return tau_err("cannot depth correct a model that is not for a surface source");
        }
        if depth > self.radius {
            return tau_err(
                "cannot depth correct to a source deeper than the radius of the planet",
            );
        }
        let mut m = self.split_branch(depth)?;
        m.source_depth = depth;
        m.source_branch = m.find_branch(depth)?;
        Ok(m)
    }

    /// A copy of the model with a branch boundary at `depth`
    /// (`split_branch`).
    pub fn split_branch(&self, depth: f64) -> Result<TauModel> {
        if self
            .p_branches
            .iter()
            .any(|b| b.top_depth == depth || b.bot_depth == depth)
        {
            return Ok(self.clone());
        }
        let mut index_p: isize = -1;
        let mut index_s: isize = -1;
        let mut p_ray = -1.0;
        let mut s_ray = -1.0;
        let mut s_mod = (*self.s_mod).clone();
        let mut ray_params = self.ray_params.clone();
        for wave in [Wave::S, Wave::P] {
            let (out, needed, moved, p) = s_mod.split_layer(depth, wave)?;
            s_mod = out;
            if needed && !moved {
                if let Some(k) = ray_params.windows(2).position(|w| w[0] > p && p > w[1]) {
                    let index = k + 1;
                    ray_params.insert(index, p);
                    match wave {
                        Wave::P => {
                            index_p = index as isize;
                            p_ray = p;
                        }
                        Wave::S => {
                            index_s = index as isize;
                            s_ray = p;
                        }
                    }
                }
            }
        }
        let s_mod = Arc::new(s_mod);
        let split = self.find_branch(depth)?;
        let n = self.n_branches();
        let mut out: [Vec<TauBranch>; 2] = [Vec::with_capacity(n + 1), Vec::with_capacity(n + 1)];
        let insert_both = |b: &mut TauBranch| -> Result<()> {
            if index_s != -1 {
                b.insert(s_ray, &s_mod, index_s as usize)?;
            }
            if index_p != -1 {
                b.insert(p_ray, &s_mod, index_p as usize)?;
            }
            Ok(())
        };
        for (w, wave) in [Wave::P, Wave::S].into_iter().enumerate() {
            let old = self.branches(wave);
            for b in &old[..split] {
                let mut b = b.clone();
                insert_both(&mut b)?;
                out[w].push(b);
            }
            let orig = &old[split];
            let top = TauBranch::create(
                &s_mod,
                orig.top_depth,
                depth,
                wave,
                orig.max_ray_param,
                &ray_params,
            )?;
            let bot = orig.difference(&top, index_p, index_s, &s_mod, &ray_params)?;
            out[w].push(top);
            out[w].push(bot);
            for b in &old[split + 1..] {
                let mut b = b.clone();
                insert_both(&mut b)?;
                out[w].push(b);
            }
        }
        let bump = |branch: usize, d: f64| if d > depth { branch + 1 } else { branch };
        let [p_branches, s_branches] = out;
        let mut no_discon_depths = self.no_discon_depths.clone();
        no_discon_depths.push(depth);
        Ok(TauModel {
            s_mod,
            radius: self.radius,
            source_depth: self.source_depth,
            source_branch: bump(self.source_branch, self.source_depth),
            ray_params,
            p_branches,
            s_branches,
            moho_branch: bump(self.moho_branch, self.moho_depth),
            cmb_branch: bump(self.cmb_branch, self.cmb_depth),
            iocb_branch: bump(self.iocb_branch, self.iocb_depth),
            moho_depth: self.moho_depth,
            cmb_depth: self.cmb_depth,
            iocb_depth: self.iocb_depth,
            no_discon_depths,
        })
    }

    /// The branch containing `depth`: the one whose top it is at a
    /// boundary, the last at the bottom (`find_branch`).
    pub fn find_branch(&self, depth: f64) -> Result<usize> {
        if let Some(k) = self
            .p_branches
            .iter()
            .position(|b| b.top_depth <= depth && depth < b.bot_depth)
        {
            return Ok(k);
        }
        let n = self.n_branches();
        if self.p_branches[n - 1].bot_depth == depth {
            return Ok(n - 1);
        }
        tau_err(format!("no branch contains depth {depth}"))
    }

    /// The depths of the tops of the branches.
    pub fn branch_depths(&self) -> Vec<f64> {
        self.p_branches.iter().map(|b| b.top_depth).collect()
    }
}
