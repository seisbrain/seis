//! Seismic phases: phase names read into sequences of tau branches, and
//! the travel times of a phase at a distance (ObsPy's `seismic_phase.py`
//! and the C loop `seismic_phase_calc_time_inner_loop`).
//!
//! Branch numbers follow Python's indexing, where -1 is the last branch,
//! so that phases that reach the ends of a model behave as in ObsPy.

use std::f64::consts::PI;
use std::sync::Arc;

use seis_core::brent::brentq;

use crate::error::{Result, TaupError, tau_err};
use crate::model::TauModel;
use crate::slowness::pymin;
use crate::util::py_float;
use crate::velocity::Wave;

/// Largest distance (rad) of head waves past their critical distance.
const MAX_REFRACTION: f64 = 20.0 * (PI / 180.0);
/// Largest distance (rad) of diffracted waves past the core shadow.
const MAX_DIFFRACTION: f64 = 60.0 * (PI / 180.0);
/// Largest number of iterations of the ray parameter search.
const MAX_RECURSION: usize = 50;
/// Tolerance (s/rad) of the ray parameter search.
pub const RAY_PARAM_TOL: f64 = 0.1;
/// Tolerance (s/rad) of the ray parameter search of ray paths and pierce
/// points (ObsPy's `default_path_ray_param_tol`).
pub const PATH_RAY_PARAM_TOL: f64 = 1e-6;

/// What a ray does at the end of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Turn,
    ReflectUnderside,
    ReflectTopside,
    TransUp,
    TransDown,
    Diffract,
}

/// A run of branches travelled in one direction as one wave.
#[derive(Debug, Clone, Copy)]
struct Segment {
    start: isize,
    end: isize,
    action: Action,
    down: bool,
}

/// One arrival of a phase.
#[derive(Debug, Clone, PartialEq)]
pub struct Arrival {
    /// Travel time (s).
    pub time: f64,
    /// Ray parameter (s/rad).
    pub ray_param: f64,
    /// Distance the ray travels (rad), which may exceed π or include
    /// laps around the planet.
    pub purist_dist: f64,
    /// Takeoff angle at the source (degrees from down).
    pub takeoff_angle: f64,
    /// Incidence angle at the receiver (degrees from up for a ray
    /// arriving from below).
    pub incident_angle: f64,
    /// The interval of the phase's sampled rays (index into
    /// [`SeismicPhase::ray_param`]) the arrival was found in.
    pub ray_param_index: usize,
}

/// A point of a ray path, or a pierce point (ObsPy's `TimeDist`): the
/// time and distance the ray has travelled to reach a depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPoint {
    /// Ray parameter (s/rad).
    pub ray_param: f64,
    /// Time from the source (s).
    pub time: f64,
    /// Distance from the source (rad).
    pub dist: f64,
    /// Depth (km).
    pub depth: f64,
}

fn idx(k: isize, n: usize) -> Result<usize> {
    let n = n as isize;
    if (-n..n).contains(&k) {
        Ok(if k < 0 { (k + n) as usize } else { k as usize })
    } else {
        tau_err(format!("branch {k} outside the model"))
    }
}

/// Python's `max` of two values: the first unless the second is larger.
fn pymax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn starts(s: &str, c: &[char]) -> bool {
    s.chars().next().is_some_and(|f| c.contains(&f))
}

fn first(s: &str) -> char {
    s.chars().next().unwrap_or('\0')
}

/// Read a phase name into legs, followed by `END` (`leg_puller`). `P'` and
/// `S'` are read as `PKP` and `SKS`.
pub fn tokenize(name: &str) -> Result<Vec<String>> {
    let name = name.replace("P'", "PKP").replace("S'", "SKS");
    let b = name.as_bytes();
    let mut legs = vec![];
    let mut i = 0;
    let digits = |mut j: usize| {
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        j
    };
    // `\.?\d+\.?\d*` at j: the end of the match, if any
    let number = |j: usize| -> Option<usize> {
        let k = if j < b.len() && b[j] == b'.' {
            j + 1
        } else {
            j
        };
        let e = digits(k);
        if e == k {
            return None;
        }
        let e = if e < b.len() && b[e] == b'.' {
            e + 1
        } else {
            e
        };
        Some(digits(e))
    };
    // `\.?\d+\.?\d*kmps` at j: a shorter number never ends before a `k`,
    // so the greedy number is the only candidate
    let kmps = |j: usize| -> Option<usize> {
        let e = number(j)?;
        b[e..].starts_with(b"kmps").then_some(e + 4)
    };
    let named = [
        "Pn", "Sn", "Pg", "Sg", "Pb", "Sb", "Pdiff", "Sdiff", "Kdiff", "Ped", "Sed",
    ];
    while i < b.len() {
        if let Some(e) = kmps(i) {
            legs.push(name[i..e].to_string());
            i = e;
            continue;
        }
        if let Some(n) = named.iter().find(|n| b[i..].starts_with(n.as_bytes())) {
            legs.push(n.to_string());
            i += n.len();
            continue;
        }
        if b[i] == b'^' || b[i] == b'v' {
            if i + 1 < b.len() && matches!(b[i + 1], b'm' | b'c' | b'i') {
                legs.push(name[i..i + 2].to_string());
                i += 2;
                continue;
            }
            if let Some(e) = number(i + 1) {
                legs.push(name[i..e].to_string());
                i = e;
                continue;
            }
        }
        if i + 1 < b.len() && matches!(b[i], b'P' | b'S') && matches!(b[i + 1], b'p' | b's') {
            return Err(TaupError::Phase(format!(
                "invalid phase name: {} cannot be followed by {} in {}",
                b[i] as char,
                b[i + 1] as char,
                &name[i..i + 2]
            )));
        }
        if b"KkIiJmcPpSs".contains(&b[i]) {
            legs.push(name[i..i + 1].to_string());
            i += 1;
            continue;
        }
        if let Some(e) = number(i) {
            legs.push(name[i..e].to_string());
            i = e;
            continue;
        }
        return Err(TaupError::Phase(format!(
            "invalid phase name: {} could not be parsed in {name}",
            &name[i..]
        )));
    }
    legs.push("END".to_string());
    Ok(legs)
}

/// The legs of a phase name, followed by `END` ([`tokenize`]), refusing
/// a name whose last leg does not reach the receiver: one ending in
/// a reflection (`Pv410`), at an interface (`P410`, `PKi`) or in the core
/// (`PK`, `PKKdiff`). Only a P or S leg (`P`, `p`, `Pn`, `Pdiff`, `Ped`, the
/// S ones) or a surface-wave speed alone (`4kmps`) ends at a receiver. ObsPy
/// has no arrival for the others, or fails as it looks up the velocity at
/// the receiver, and TauP Java fails too. A name with two reflections or
/// interfaces in a row (`Pv410v660P`, `PcmP`) is refused too: ObsPy reads
/// it as the first alone, TauP Java gives no arrival.
pub fn phase_legs(name: &str) -> Result<Vec<String>> {
    let legs = tokenize(name)?;
    let Some(last) = legs.len().checked_sub(2).map(|k| legs[k].as_str()) else {
        return Err(TaupError::Phase("invalid phase name: it is empty".into()));
    };
    if !(starts(last, &['P', 'S', 'p', 's']) || (legs.len() == 2 && last.ends_with("kmps"))) {
        return Err(TaupError::Phase(format!(
            "invalid phase name: {name} ends in {last}, which does not reach the receiver; \
             end it with a P or S leg (P, p, S, s, Pn, Pdiff, ...)"
        )));
    }
    let at_interface = |leg: &str| {
        starts(leg, &['v', '^']) || ["c", "i", "m"].contains(&leg) || leg_number(leg).is_some()
    };
    if let Some(w) = legs
        .windows(2)
        .find(|w| at_interface(&w[0]) && at_interface(&w[1]))
    {
        return Err(TaupError::Phase(format!(
            "invalid phase name: {name} has {} right after {}, with no leg between them",
            w[1], w[0]
        )));
    }
    Ok(legs)
}

/// Whether `s` is all `\.?\d+\.?\d*`.
fn valid_number(s: &[u8]) -> bool {
    let mut k = 0;
    if k < s.len() && s[k] == b'.' {
        k += 1;
    }
    let d0 = k;
    while k < s.len() && s[k].is_ascii_digit() {
        k += 1;
    }
    if k == d0 {
        return false;
    }
    if k < s.len() && s[k] == b'.' {
        k += 1;
    }
    while k < s.len() && s[k].is_ascii_digit() {
        k += 1;
    }
    k == s.len()
}

/// The number of a numeric leg (Python's `float`).
fn leg_number(s: &str) -> Option<f64> {
    if valid_number(s.as_bytes()) {
        s.parse().ok()
    } else {
        None
    }
}

/// The branch whose top is the discontinuity closest to the depth of a
/// leg (`closest_branch_to_depth`).
fn closest_branch_to_depth(tm: &TauModel, depth: &str) -> Result<isize> {
    match depth {
        "m" => return Ok(tm.moho_branch as isize),
        "c" => return Ok(tm.cmb_branch as isize),
        "i" => return Ok(tm.iocb_branch as isize),
        _ => {}
    }
    let d = leg_number(depth)
        .ok_or_else(|| TaupError::Phase(format!("invalid phase name: {depth:?} is not a depth")))?;
    let mut branch = -1;
    let mut best = 1e300;
    for (i, b) in tm.p_branches.iter().enumerate() {
        if (d - b.top_depth).abs() < best && !tm.no_discon_depths.contains(&b.top_depth) {
            branch = i as isize;
            best = (d - b.top_depth).abs();
        }
    }
    Ok(branch)
}

/// A seismic phase in a tau model corrected for its source and receiver
/// depths (ObsPy's `SeismicPhase`).
#[derive(Debug, Clone)]
pub struct SeismicPhase {
    /// The name the phase was asked for.
    pub name: String,
    /// The name with `P'` and `S'` read as `PKP` and `SKS`.
    canonical: String,
    /// The name with the depths of the discontinuities of the model.
    pub purist_name: String,
    legs: Vec<String>,
    tm: Arc<TauModel>,
    /// Depth of the source (km).
    pub source_depth: f64,
    /// Depth of the receiver (km).
    pub receiver_depth: f64,
    /// Smallest ray parameter of the phase (s/rad), -1 when none.
    pub min_ray_param: f64,
    /// Largest ray parameter of the phase (s/rad), -1 when none.
    pub max_ray_param: f64,
    max_ray_param_index: isize,
    min_ray_param_index: isize,
    current_branch: isize,
    /// Distances of the sampled rays (rad).
    pub dist: Vec<f64>,
    /// Times of the sampled rays (s).
    pub time: Vec<f64>,
    /// Ray parameters of the sampled rays (s/rad).
    pub ray_param: Vec<f64>,
    /// Smallest distance of the phase (rad).
    pub min_distance: f64,
    /// Largest distance of the phase (rad), -1 when none.
    pub max_distance: f64,
    branch_seq: Vec<isize>,
    head_or_diffract_seq: Vec<usize>,
    /// Depth (km) of the boundary each head or diffracted wave of
    /// `head_or_diffract_seq` travels along.
    head_or_diffract_depth: Vec<f64>,
    segments: Vec<Segment>,
    down_going: Vec<bool>,
    wave_type: Vec<bool>,
}

impl SeismicPhase {
    /// The phase `name` in a tau model corrected for its source depth and
    /// split at `receiver_depth`. A name that cannot be read is a
    /// [`TaupError::Phase`]; a phase that the model cannot have is a
    /// [`TaupError::Tau`].
    pub fn new(name: &str, tm: Arc<TauModel>, receiver_depth: f64) -> Result<Self> {
        let legs = phase_legs(name)?;
        let canonical = name.replace("P'", "PKP").replace("S'", "SKS");
        let mut ph = SeismicPhase {
            name: name.to_string(),
            canonical,
            purist_name: String::new(),
            legs,
            source_depth: tm.source_depth,
            tm,
            receiver_depth,
            min_ray_param: 0.0,
            max_ray_param: 0.0,
            max_ray_param_index: -1,
            min_ray_param_index: -1,
            current_branch: 0,
            dist: vec![],
            time: vec![],
            ray_param: vec![],
            min_distance: 0.0,
            max_distance: 1e300,
            branch_seq: vec![],
            head_or_diffract_seq: vec![],
            head_or_diffract_depth: vec![],
            segments: vec![],
            down_going: vec![],
            wave_type: vec![],
        };
        ph.purist_name = ph.create_purist_name()?;
        ph.parse_name()?;
        ph.sum_branches()?;
        Ok(ph)
    }

    fn is_kmps(&self) -> bool {
        self.legs.len() == 2 && self.legs[0].ends_with("kmps")
    }

    fn create_purist_name(&self) -> Result<String> {
        if self.is_kmps() {
            return Ok(self.name.clone());
        }
        let tm = &self.tm;
        let mut out = String::new();
        for leg in &self.legs[..self.legs.len() - 1] {
            if starts(leg, &['v', '^']) {
                let k = idx(closest_branch_to_depth(tm, &leg[1..])?, tm.n_branches())?;
                out.push(first(leg));
                out.push_str(&format!(
                    "{}",
                    tm.p_branches[k].top_depth.round_ties_even() as i64
                ));
            } else if leg_number(leg).is_some() {
                let k = idx(closest_branch_to_depth(tm, leg)?, tm.n_branches())?;
                out.push_str(&py_float(tm.p_branches[k].top_depth));
            } else {
                out.push_str(leg);
            }
        }
        Ok(out)
    }

    fn br(&self, k: isize, is_p: bool) -> Result<&crate::branch::TauBranch> {
        let i = idx(k, self.tm.n_branches())?;
        Ok(self.tm.branch(i, Wave::of(is_p)))
    }

    fn not_found(&mut self) {
        self.max_ray_param = -1.0;
        self.min_ray_param = -1.0;
    }

    fn parse_name(&mut self) -> Result<()> {
        let tm = Arc::clone(&self.tm);
        let legs = self.legs.clone();
        let unknown =
            |a: &str, b: &str| tau_err(format!("phase not recognized: {a} followed by {b}"));
        let mut current_leg: &str = &legs[0];
        let mut next_leg: &str = current_leg;
        if self.is_kmps() {
            return Ok(());
        }
        if self.canonical.contains('J') && !tm.s_mod.sampling.allow_inner_core_s {
            return tau_err(format!(
                "J phases are not created for this model: {}",
                self.name
            ));
        }
        let mut is_p;
        if ["p", "k", "I"].contains(&current_leg) || starts(current_leg, &['P', 'K']) {
            is_p = true;
        } else if ["s", "J"].contains(&current_leg) || starts(current_leg, &['S']) {
            is_p = false;
        } else {
            return tau_err(format!("unknown starting phase: {current_leg}"));
        }
        let is_p_prev = is_p;
        let upgoing_rec_branch = tm.find_branch(self.receiver_depth)? as isize;
        let downgoing_rec_branch = upgoing_rec_branch - 1;
        if starts(current_leg, &['s', 'S']) {
            let d = tm.source_depth;
            if tm.cmb_depth < d && d < tm.iocb_depth {
                self.not_found();
                return Ok(());
            }
        }
        let mut end_action;
        if starts(current_leg, &['P', 'S']) {
            self.current_branch = tm.source_branch as isize;
            end_action = Action::ReflectUnderside;
            self.max_ray_param = tm.branch(tm.source_branch, Wave::of(is_p)).max_ray_param;
        } else if current_leg == "p" || current_leg == "s" {
            end_action = Action::ReflectTopside;
            let wave = Wave::of(is_p_prev);
            let s_mod = &tm.s_mod;
            let k = s_mod.layer_number_above(tm.source_depth, wave)?;
            self.max_ray_param = s_mod.layers(wave)[k].bot_p;
            if let Some(r) = s_mod.depth_in_high_slowness(tm.source_depth, self.max_ray_param, wave)
            {
                self.max_ray_param = pymin(self.max_ray_param, r.ray_param);
            }
            if tm.source_branch != 0 {
                self.current_branch = tm.source_branch as isize - 1;
            } else {
                self.not_found();
                return Ok(());
            }
        } else {
            return tau_err(format!(
                "first phase not recognised {current_leg}: must be one of P, Pg, Pn, Pdiff, p, \
                 Ped or the S equivalents"
            ));
        }
        if self.receiver_depth != 0.0 {
            let last = legs[legs.len() - 2].as_str();
            if last == "Ped" || last == "Sed" {
                let b = self.br(downgoing_rec_branch, is_p)?.min_turn_ray_param;
                self.max_ray_param = pymin(b, self.max_ray_param);
            } else {
                let b = self.br(upgoing_rec_branch, is_p)?.max_ray_param;
                self.max_ray_param = pymin(b, self.max_ray_param);
            }
        }
        self.min_ray_param = 0.0;
        let mut is_next_leg_depth = false;
        current_leg = "START";
        let n_branches = tm.n_branches() as isize;
        let cmb = tm.cmb_branch as isize;
        let moho = tm.moho_branch as isize;
        let iocb = tm.iocb_branch as isize;
        for leg_num in 0..legs.len() - 1 {
            let prev_leg = current_leg;
            current_leg = next_leg;
            next_leg = &legs[leg_num + 1];
            let is_leg_depth = is_next_leg_depth;
            let next_leg_depth = leg_number(next_leg);
            is_next_leg_depth = next_leg_depth.is_some();
            let next_leg_depth = next_leg_depth.unwrap_or(-1.0);
            let is_p_prev = is_p;
            if ["p", "k", "I"].contains(&current_leg) || starts(current_leg, &['P']) {
                is_p = true;
            } else if ["s", "J"].contains(&current_leg) || starts(current_leg, &['S']) {
                is_p = false;
            }
            if let Some(&last) = self.branch_seq.last()
                && is_p_prev != is_p
            {
                self.phase_conversion(last, end_action, is_p_prev)?;
            }
            let cb = self.current_branch;
            let nl0 = first(next_leg);
            if current_leg == "Ped" || current_leg == "Sed" {
                if next_leg == "END" {
                    if self.receiver_depth > 0.0 {
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(cb, downgoing_rec_branch, is_p, end_action)?;
                    } else {
                        self.not_found();
                        return Ok(());
                    }
                } else if next_leg == "Pdiff" || next_leg == "Sdiff" {
                    end_action = Action::Diffract;
                    self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                    if first(current_leg) != nl0 {
                        is_p = !is_p;
                    }
                } else if nl0 == 'K' {
                    end_action = Action::TransDown;
                    self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                } else if next_leg == "m" {
                    end_action = Action::TransDown;
                    self.add_to_branch(cb, moho - 1, is_p, end_action)?;
                } else if let Some(depth) = next_leg.strip_prefix('v') {
                    let d = closest_branch_to_depth(&tm, depth)?;
                    if cb < d {
                        end_action = Action::ReflectTopside;
                        self.add_to_branch(cb, d - 1, is_p, end_action)?;
                    } else {
                        return unknown(current_leg, next_leg);
                    }
                } else if next_leg == "I" || next_leg == "J" {
                    if tm.cmb_depth == tm.iocb_depth {
                        end_action = Action::TransDown;
                        self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                    } else {
                        self.max_ray_param = -1.0;
                        return Ok(());
                    }
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if ["p", "s", "k"].contains(&current_leg) {
                if nl0 == 'v' {
                    return tau_err(
                        "p and s must always be upgoing and cannot come immediately before a \
                         top-sided reflection",
                    );
                } else if let Some(depth) = next_leg.strip_prefix('^') {
                    let d = closest_branch_to_depth(&tm, depth)?;
                    if cb >= d {
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(cb, d, is_p, end_action)?;
                    } else {
                        return unknown(current_leg, next_leg);
                    }
                } else if next_leg == "m" && cb >= moho {
                    end_action = Action::TransUp;
                    self.add_to_branch(cb, moho, is_p, end_action)?;
                } else if ['P', 'S', 'K'].contains(&nl0) || next_leg == "END" {
                    let d = if next_leg == "END" {
                        upgoing_rec_branch
                    } else if nl0 == 'K' {
                        cmb
                    } else {
                        0
                    };
                    end_action = if current_leg == "k" && nl0 != 'K' {
                        Action::TransUp
                    } else {
                        Action::ReflectUnderside
                    };
                    self.add_to_branch(cb, d, is_p, end_action)?;
                } else if is_next_leg_depth {
                    let d = closest_branch_to_depth(&tm, next_leg)?;
                    end_action = Action::TransUp;
                    self.add_to_branch(cb, d, is_p, end_action)?;
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if current_leg == "P" || current_leg == "S" {
                if ["P", "S", "Pn", "Sn", "Pdiff", "Sdiff", "END"].contains(&next_leg) {
                    if end_action == Action::TransDown || end_action == Action::ReflectUnderside {
                        end_action = Action::Turn;
                        self.add_to_branch(self.current_branch, cmb - 1, is_p, end_action)?;
                    }
                    end_action = Action::ReflectUnderside;
                    let to = if next_leg == "END" {
                        upgoing_rec_branch
                    } else {
                        0
                    };
                    self.add_to_branch(self.current_branch, to, is_p, end_action)?;
                } else if nl0 == 'v' {
                    let d = closest_branch_to_depth(&tm, &next_leg[1..])?;
                    if cb < d {
                        end_action = Action::ReflectTopside;
                        self.add_to_branch(cb, d - 1, is_p, end_action)?;
                    } else {
                        return unknown(current_leg, next_leg);
                    }
                } else if nl0 == '^' {
                    let d = closest_branch_to_depth(&tm, &next_leg[1..])?;
                    let p0 = first(prev_leg);
                    if p0 == 'K' {
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(cb, d, is_p, end_action)?;
                    } else if p0 == '^' || ["P", "S", "p", "s", "START"].contains(&prev_leg) {
                        end_action = Action::Turn;
                        self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(self.current_branch, d, is_p, end_action)?;
                    } else if (p0 == 'v' && d < closest_branch_to_depth(&tm, &prev_leg[1..])?)
                        || (prev_leg == "m" && d < moho)
                        || (prev_leg == "c" && d < cmb)
                    {
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(cb, d, is_p, end_action)?;
                    } else {
                        return unknown(current_leg, next_leg);
                    }
                } else if next_leg == "c" {
                    end_action = Action::ReflectTopside;
                    self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                } else if nl0 == 'K' {
                    end_action = Action::TransDown;
                    self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                } else if next_leg == "m" || (is_next_leg_depth && next_leg_depth < tm.cmb_depth) {
                    let d = closest_branch_to_depth(&tm, next_leg)?;
                    if matches!(
                        end_action,
                        Action::Turn | Action::ReflectTopside | Action::TransUp
                    ) {
                        if d > cb {
                            return unknown(current_leg, next_leg);
                        }
                        end_action = Action::TransUp;
                        self.add_to_branch(cb, d, is_p, end_action)?;
                    } else {
                        let next_next = legs[leg_num + 2].as_str();
                        if next_next == "p" || next_next == "s" {
                            end_action = Action::Turn;
                            self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                            end_action = Action::TransUp;
                            self.add_to_branch(self.current_branch, d, is_p, end_action)?;
                        } else if next_next == "P" || next_next == "S" {
                            if d > cb {
                                end_action = Action::TransDown;
                                self.add_to_branch(cb, d - 1, is_p, end_action)?;
                            } else {
                                self.max_ray_param = -1.0;
                                return Ok(());
                            }
                        } else {
                            return tau_err(format!(
                                "phase not recognized: {current_leg} followed by {next_leg} \
                                 followed by {next_next}"
                            ));
                        }
                    }
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if starts(current_leg, &['P', 'S']) {
                if current_leg == "Pdiff" || current_leg == "Sdiff" {
                    let turn = self.br(cmb - 1, is_p)?.min_turn_ray_param;
                    if self.max_ray_param >= turn && turn >= self.min_ray_param {
                        if cb < cmb - 1
                            || (cb == cmb - 1
                                && end_action != Action::Diffract
                                && first(prev_leg) != 'K')
                        {
                            end_action = Action::Diffract;
                            self.add_to_branch(cb, cmb - 1, is_p, end_action)?;
                        }
                        self.head_or_diffract_seq
                            .push(self.branch_seq.len().wrapping_sub(1));
                        self.head_or_diffract_depth.push(tm.cmb_depth);
                        self.max_ray_param = turn;
                        self.min_ray_param = turn;
                        if next_leg == "END" {
                            end_action = Action::ReflectUnderside;
                            self.add_to_branch(
                                self.current_branch,
                                upgoing_rec_branch,
                                is_p,
                                end_action,
                            )?;
                        } else if nl0 == 'K' {
                            end_action = Action::TransDown;
                            self.current_branch += 1;
                        } else if nl0 == 'P' || nl0 == 'S' {
                            end_action = Action::ReflectUnderside;
                            self.add_to_branch(self.current_branch, 0, is_p, end_action)?;
                        } else {
                            return unknown(current_leg, next_leg);
                        }
                    } else {
                        self.max_ray_param = -1.0;
                        return Ok(());
                    }
                } else if ["Pg", "Sg", "Pn", "Sn"].contains(&current_leg) {
                    if cb >= moho {
                        self.max_ray_param = -1.0;
                        return Ok(());
                    }
                    if current_leg == "Pg" || current_leg == "Sg" {
                        end_action = Action::Turn;
                        self.add_to_branch(cb, moho - 1, is_p, end_action)?;
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(
                            self.current_branch,
                            upgoing_rec_branch,
                            is_p,
                            end_action,
                        )?;
                    } else {
                        let top = self.br(moho, is_p)?.max_ray_param;
                        if self.max_ray_param >= top && top >= self.min_ray_param {
                            end_action = Action::Turn;
                            self.add_to_branch(cb, moho, is_p, end_action)?;
                            self.head_or_diffract_seq
                                .push(self.branch_seq.len().wrapping_sub(1));
                            self.head_or_diffract_depth.push(tm.moho_depth);
                            end_action = Action::TransUp;
                            self.add_to_branch(self.current_branch, moho, is_p, end_action)?;
                            self.min_ray_param = self.max_ray_param;
                            if next_leg == "END" {
                                end_action = Action::ReflectUnderside;
                                self.add_to_branch(
                                    self.current_branch,
                                    upgoing_rec_branch,
                                    is_p,
                                    end_action,
                                )?;
                            } else if nl0 == 'P' || nl0 == 'S' {
                                end_action = Action::ReflectUnderside;
                                self.add_to_branch(self.current_branch, 0, is_p, end_action)?;
                            }
                        } else {
                            self.max_ray_param = -1.0;
                            return Ok(());
                        }
                    }
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if current_leg == "K" {
                if tm.cmb_depth == tm.radius || tm.cmb_depth == tm.iocb_depth {
                    self.max_ray_param = -1.0;
                    return Ok(());
                }
                if ["P", "S", "p", "s", "Pdiff", "Sdiff"].contains(&next_leg) {
                    if ["P", "S", "Pdiff", "Sdiff", "K", "k", "Kdiff", "START"].contains(&prev_leg)
                    {
                        end_action = Action::Turn;
                        self.add_to_branch(cb, iocb - 1, is_p, end_action)?;
                    }
                    end_action = Action::TransUp;
                    self.add_to_branch(self.current_branch, cmb, is_p, end_action)?;
                } else if nl0 == 'K' {
                    if ["P", "S", "K", "Pdiff", "Sdiff", "Kdiff"].contains(&prev_leg) {
                        end_action = Action::Turn;
                        self.add_to_branch(cb, iocb - 1, is_p, end_action)?;
                    }
                    end_action = Action::ReflectUnderside;
                    self.add_to_branch(self.current_branch, cmb, is_p, end_action)?;
                } else if next_leg == "I" || next_leg == "J" {
                    if tm.iocb_depth == tm.radius {
                        self.max_ray_param = -1.0;
                        return Ok(());
                    }
                    end_action = Action::TransDown;
                    self.add_to_branch(cb, iocb - 1, is_p, end_action)?;
                } else if next_leg == "i" {
                    end_action = Action::ReflectTopside;
                    self.add_to_branch(cb, iocb - 1, is_p, end_action)?;
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if current_leg == "Kdiff" {
                let turn = self.br(iocb - 1, is_p)?.min_turn_ray_param;
                if self.max_ray_param >= turn && turn >= self.min_ray_param {
                    if cb < iocb - 1 || (cb == iocb - 1 && end_action != Action::Diffract) {
                        end_action = Action::Diffract;
                        self.add_to_branch(cb, iocb - 1, is_p, end_action)?;
                    }
                    self.head_or_diffract_seq
                        .push(self.branch_seq.len().wrapping_sub(1));
                    self.head_or_diffract_depth.push(tm.iocb_depth);
                    self.max_ray_param = turn;
                    self.min_ray_param = turn;
                    if nl0 == 'K' {
                        end_action = Action::ReflectUnderside;
                        self.add_to_branch(self.current_branch, cmb, is_p, end_action)?;
                    }
                    if nl0 == 'P' || nl0 == 'S' {
                        end_action = Action::TransUp;
                        self.add_to_branch(self.current_branch, cmb, is_p, end_action)?;
                    }
                } else {
                    return unknown(current_leg, next_leg);
                }
            } else if current_leg == "I" || current_leg == "J" {
                end_action = Action::Turn;
                self.add_to_branch(cb, n_branches - 1, is_p, end_action)?;
                if next_leg == "I" || next_leg == "J" {
                    end_action = Action::ReflectUnderside;
                    self.add_to_branch(self.current_branch, iocb, is_p, end_action)?;
                } else if nl0 == 'K' {
                    end_action = Action::TransUp;
                    self.add_to_branch(self.current_branch, iocb, is_p, end_action)?;
                }
            } else if ["m", "c", "i"].contains(&current_leg) || starts(current_leg, &['^']) {
            } else if starts(current_leg, &['v']) {
                let b = closest_branch_to_depth(&tm, &current_leg[1..])?;
                if b == 0 {
                    return tau_err(format!(
                        "phase not recognized: {current_leg} looks like a top side reflection at \
                         the free surface"
                    ));
                }
            } else if is_leg_depth {
                let b = closest_branch_to_depth(&tm, current_leg)?;
                if b == 0 && (next_leg == "p" || next_leg == "s") {
                    return tau_err(format!(
                        "phase not recognized: {current_leg} followed by {next_leg} looks like an \
                         upgoing wave from the free surface"
                    ));
                }
            } else {
                return unknown(current_leg, next_leg);
            }
        }
        if self.max_ray_param != -1.0 {
            let last = *self
                .branch_seq
                .last()
                .ok_or_else(|| TaupError::Tau("the phase has no branches".into()))?;
            if (end_action == Action::ReflectUnderside && downgoing_rec_branch == last)
                || (end_action == Action::ReflectTopside && upgoing_rec_branch == last)
            {
                self.not_found();
            }
        }
        Ok(())
    }

    fn phase_conversion(&mut self, from: isize, action: Action, is_p_to_s: bool) -> Result<()> {
        let (a, b) = match action {
            Action::Turn => return tau_err("phase conversion is not allowed at turn points"),
            Action::ReflectUnderside => (
                self.br(from, is_p_to_s)?.max_ray_param,
                self.br(from, !is_p_to_s)?.max_ray_param,
            ),
            Action::ReflectTopside => (
                self.br(from, is_p_to_s)?.min_turn_ray_param,
                self.br(from, !is_p_to_s)?.min_turn_ray_param,
            ),
            Action::TransUp => (
                self.br(from, is_p_to_s)?.max_ray_param,
                self.br(from - 1, !is_p_to_s)?.min_turn_ray_param,
            ),
            Action::TransDown => (
                self.br(from, is_p_to_s)?.min_ray_param,
                self.br(from + 1, !is_p_to_s)?.max_ray_param,
            ),
            Action::Diffract => return tau_err("illegal end action"),
        };
        self.max_ray_param = pymin(pymin(self.max_ray_param, a), b);
        Ok(())
    }

    fn add_to_branch(
        &mut self,
        start: isize,
        mut end: isize,
        is_p: bool,
        action: Action,
    ) -> Result<()> {
        let n = self.tm.n_branches() as isize;
        if end < 0 || end > n {
            return tau_err(format!("end branch outside range: {end}"));
        }
        let (offset, down) = match action {
            Action::Turn => {
                self.min_ray_param =
                    pymax(self.min_ray_param, self.br(end, is_p)?.min_turn_ray_param);
                let mut b = end;
                while b >= start {
                    let top = self.br(b, is_p)?.top_depth;
                    let in_hs = self
                        .tm
                        .s_mod
                        .depth_in_high_slowness(top, self.min_ray_param, Wave::of(is_p))
                        .is_some();
                    let not_critical =
                        b + 1 >= n || self.min_ray_param <= self.br(b + 1, is_p)?.max_ray_param;
                    if in_hs && not_critical {
                        end = b - 1;
                        b -= 1;
                    } else {
                        break;
                    }
                }
                (0, true)
            }
            Action::ReflectUnderside => {
                self.max_ray_param = pymin(self.max_ray_param, self.br(end, is_p)?.max_ray_param);
                (0, false)
            }
            Action::ReflectTopside => {
                self.max_ray_param =
                    pymin(self.max_ray_param, self.br(end, is_p)?.min_turn_ray_param);
                (0, true)
            }
            Action::TransUp => {
                self.max_ray_param = pymin(self.max_ray_param, self.br(end, is_p)?.max_ray_param);
                (-1, false)
            }
            Action::TransDown => {
                self.max_ray_param = pymin(self.max_ray_param, self.br(end, is_p)?.min_ray_param);
                (1, true)
            }
            Action::Diffract => {
                self.max_ray_param =
                    pymin(self.max_ray_param, self.br(end, is_p)?.min_turn_ray_param);
                (0, true)
            }
        };
        let seg = Segment {
            start,
            end,
            action,
            down,
        };
        if let Some(prev) = self.segments.last() {
            check_segments(prev, &seg)?;
        }
        self.segments.push(seg);
        if down {
            if start > end {
                self.not_found();
            } else {
                for i in start..=end {
                    self.branch_seq.push(i);
                    self.down_going.push(true);
                    self.wave_type.push(is_p);
                }
            }
        } else if start < end {
            self.not_found();
        } else {
            for i in (end..=start).rev() {
                self.branch_seq.push(i);
                self.down_going.push(false);
                self.wave_type.push(is_p);
            }
        }
        self.current_branch = end + offset;
        Ok(())
    }

    /// How many times the phase travels each branch: `[P, S]` counts.
    fn branch_mult(&self) -> Result<[Vec<f64>; 2]> {
        let n = self.tm.n_branches();
        let mut m = [vec![0.0; n], vec![0.0; n]];
        for (&wt, &bs) in self.wave_type.iter().zip(&self.branch_seq) {
            m[if wt { 0 } else { 1 }][idx(bs, n)?] += 1.0;
        }
        Ok(m)
    }

    fn sum_branches(&mut self) -> Result<()> {
        let tm = Arc::clone(&self.tm);
        let r = tm.radius;
        if self.canonical.ends_with("kmps") {
            let v: f64 = self.canonical[..self.canonical.len() - 4]
                .parse()
                .map_err(|_| TaupError::Tau(format!("not a velocity: {}", self.name)))?;
            if v.is_nan() || v <= 0.0 || !v.is_finite() {
                return tau_err(format!("the velocity of {} must be positive", self.name));
            }
            if !(2.0 * PI * r / v).is_finite() {
                return tau_err(format!("the velocity of {} is too small", self.name));
            }
            self.ray_param = vec![r / v, r / v];
            self.dist = vec![0.0, 2.0 * PI];
            self.time = vec![0.0, 2.0 * PI * r / v];
            self.min_distance = 0.0;
            self.max_distance = 2.0 * PI;
            return Ok(());
        }
        if self.max_ray_param < 0.0 || self.min_ray_param > self.max_ray_param {
            self.ray_param.clear();
            self.min_ray_param = -1.0;
            self.max_ray_param = -1.0;
            self.dist.clear();
            self.time.clear();
            self.max_distance = -1.0;
            return Ok(());
        }
        let rps = &tm.ray_params;
        let last_ge = |x: f64| rps.iter().rposition(|&p| p >= x).map(|k| k as isize);
        if let Some(k) = last_ge(self.min_ray_param) {
            self.min_ray_param_index = k;
        }
        if let Some(k) = last_ge(self.max_ray_param) {
            self.max_ray_param_index = k;
        }
        let (imax, imin) = (self.max_ray_param_index, self.min_ray_param_index);
        if imax < 0 || imin < imax {
            return tau_err("ray parameters of the phase outside the model");
        }
        let (imax, imin) = (imax as usize, imin as usize);
        self.ray_param = if imax == imin {
            vec![self.min_ray_param, self.min_ray_param]
        } else {
            rps[imax..=imin].to_vec()
        };
        self.dist = vec![0.0; self.ray_param.len()];
        self.time = vec![0.0; self.ray_param.len()];
        let mult = self.branch_mult()?;
        let size = imin - imax + 1;
        for i in 0..tm.n_branches() {
            for (wave, counts) in [Wave::P, Wave::S].into_iter().zip(&mult) {
                let t = counts[i];
                if t != 0.0 {
                    let b = tm.branch(i, wave);
                    for k in 0..size {
                        self.dist[k] += t * b.dist[imax + k];
                        self.time[k] += t * b.time[imax + k];
                    }
                }
            }
        }
        let name = &self.canonical;
        if name.contains("Sdiff") || name.contains("Pdiff") {
            let wave = Wave::of(name.starts_with('P'));
            if tm.cmb_depth == tm.radius
                || tm
                    .s_mod
                    .depth_in_high_slowness(tm.cmb_depth - 1e-10, self.min_ray_param, wave)
                    .is_some()
            {
                self.not_found();
                self.max_distance = -1.0;
                self.time.clear();
                self.dist.clear();
                self.ray_param.clear();
                return Ok(());
            }
            self.dist[1] = self.dist[0] + MAX_DIFFRACTION;
            self.time[1] = self.time[0] + MAX_DIFFRACTION * self.min_ray_param;
        } else if name.contains("Kdiff") {
            self.dist[1] = self.dist[0] + MAX_DIFFRACTION;
            self.time[1] = self.time[0] + MAX_DIFFRACTION * self.min_ray_param;
        } else if name.contains("Pn") || name.contains("Sn") {
            self.dist[1] = self.dist[0] + MAX_REFRACTION;
            self.time[1] = self.time[0] + MAX_REFRACTION * self.min_ray_param;
        } else if imax == imin {
            self.dist[1] = self.dist[0];
            self.time[1] = self.time[0];
        }
        self.min_distance = np_min(&self.dist);
        self.max_distance = np_max(&self.dist);
        self.insert_high_slowness_rays(&mult, imax)?;
        Ok(())
    }

    /// Rays at the ray parameters of high-slowness zones that the phase
    /// travels down through, which bound the shadow zones.
    fn insert_high_slowness_rays(&mut self, mult: &[Vec<f64>; 2], imax: usize) -> Result<()> {
        let tm = Arc::clone(&self.tm);
        for is_p in [true, false] {
            let zones = if is_p {
                &tm.s_mod.high_slowness_p
            } else {
                &tm.s_mod.high_slowness_s
            };
            let mut offset = 0;
            for z in zones {
                if !(self.max_ray_param > z.ray_param && z.ray_param > self.min_ray_param) {
                    continue;
                }
                let branch = tm.find_branch(z.top_depth)? as isize;
                let n = self.branch_seq.len();
                let at = |k: isize| ((k + n as isize) as usize) % n.max(1);
                let overlap = (0..n).any(|k| {
                    let j = at(k as isize - 1);
                    self.branch_seq[k] == branch
                        && self.wave_type[k] == is_p
                        && self.down_going[k]
                        && self.branch_seq[j] == branch - 1
                        && self.wave_type[j] == is_p
                        && self.down_going[j]
                });
                if !overlap {
                    continue;
                }
                let h = self
                    .ray_param
                    .iter()
                    .position(|&p| p == z.ray_param)
                    .ok_or_else(|| {
                        TaupError::Tau("high-slowness ray parameter not sampled".into())
                    })?;
                let src = (imax + h).checked_sub(offset).ok_or_else(|| {
                    TaupError::Tau("high-slowness ray outside the branches".into())
                })?;
                let (mut d, mut t) = (0.0, 0.0);
                for i in 0..tm.n_branches() {
                    let (tb, tbs) = (mult[0][i], mult[1][i]);
                    let (bp, bs) = (&tm.p_branches[i], &tm.s_branches[i]);
                    if tb != 0.0 && bp.top_depth < z.top_depth {
                        d += tb * bp.dist[src];
                        t += tb * bp.time[src];
                    }
                    if tbs != 0.0 && bs.top_depth < z.top_depth {
                        d += tbs * bs.dist[src];
                        t += tbs * bs.time[src];
                    }
                }
                self.ray_param.insert(h, z.ray_param);
                self.dist.insert(h, d);
                self.time.insert(h, t);
                offset += 1;
            }
        }
        Ok(())
    }

    /// Whether the phase has any rays.
    pub fn exists(&self) -> bool {
        self.max_distance >= 0.0 && !self.dist.is_empty()
    }

    /// The arrivals of the phase at `degrees` of distance, refined to
    /// `tol` (s/rad) of ray parameter (`calc_time`).
    pub fn calc_time(&self, degrees: f64, tol: f64) -> Result<Vec<Arrival>> {
        let hits = self.search(degrees);
        hits.into_iter()
            .map(|(dist, k)| {
                let mut a = self.refine_arrival(k, dist, tol, MAX_RECURSION)?;
                a.ray_param_index = k;
                Ok(a)
            })
            .collect()
    }

    /// The distances (rad, with laps) that `degrees` is to this phase and
    /// the ray intervals that contain them.
    fn search(&self, degrees: f64) -> Vec<(f64, usize)> {
        let mut out = vec![];
        let count = self.dist.len();
        if count < 2 {
            return out;
        }
        // (ObsPy subtracts 360 while above it: the same, exactly, for any
        // distance it ends for)
        let mut deg = degrees.abs() % 360.0;
        if deg > 180.0 {
            deg = 360.0 - deg;
        }
        let rad = deg * PI / 180.0;
        let (dist, rp) = (&self.dist, &self.ray_param);
        let scan = |s: f64, out: &mut Vec<(f64, usize)>| {
            for r in 0..count - 1 {
                if s == dist[r + 1] && r + 1 != count - 1 {
                    continue;
                } else if (dist[r] - s) * (s - dist[r + 1]) >= 0.0 {
                    if rp[r] == rp[r + 1] && count > 2 {
                        continue;
                    }
                    out.push((s, r));
                }
            }
        };
        let mut n = 0u32;
        while f64::from(n) * 2.0 * PI + rad <= self.max_distance {
            scan(f64::from(n * 2) * PI + rad, &mut out);
            if deg != 180.0 {
                scan(f64::from(n + 1) * 2.0 * PI - rad, &mut out);
            }
            n += 1;
        }
        out
    }

    fn arrival(&self, time: f64, dist: f64, ray_param: f64) -> Result<Arrival> {
        if time.is_nan() {
            return tau_err(format!("time of {} is NaN", self.name));
        }
        Ok(Arrival {
            time,
            ray_param,
            purist_dist: dist,
            takeoff_angle: f64::NAN,
            incident_angle: f64::NAN,
            ray_param_index: 0,
        })
    }

    /// The arrival with its angles: an error if the velocity at the source
    /// or the receiver cannot be looked up (ObsPy fails there too).
    fn with_angles(&self, mut a: Arrival) -> Result<Arrival> {
        a.takeoff_angle = self.takeoff_angle(a.ray_param);
        a.incident_angle = self.incident_angle(a.ray_param);
        if a.takeoff_angle.is_nan() || a.incident_angle.is_nan() {
            return tau_err(format!(
                "the velocity at the source or the receiver of {} cannot be looked up",
                self.name
            ));
        }
        Ok(a)
    }

    fn refine_arrival(&self, k: usize, dist: f64, tol: f64, limit: usize) -> Result<Arrival> {
        let left = self.arrival(self.time[k], self.dist[k], self.ray_param[k])?;
        let right = self.arrival(self.time[k + 1], self.dist[k + 1], self.ray_param[k + 1])?;
        let estimate = self.linear_interp(dist, &left, &right)?;
        if limit == 0 || self.is_kmps() || !self.head_or_diffract_seq.is_empty() {
            return self.with_angles(estimate);
        }
        let (lp, rp) = (left.ray_param, right.ray_param);
        let (ld, rd) = (left.purist_dist, right.purist_dist);
        let mut last = estimate.clone();
        let root = brentq(
            |p| -> Result<f64> {
                let d = if p == lp {
                    ld
                } else if p == rp {
                    rd
                } else {
                    let shot = self.shoot_ray(p)?;
                    let d = shot.purist_dist;
                    last = shot;
                    d
                };
                Ok(dist - d)
            },
            lp,
            rp,
            tol,
            limit,
        );
        let root = match root {
            Ok(Some(r)) => r,
            Ok(None) => return tau_err("ray parameters do not bracket the distance"),
            // a shot outside the phase's rays: keep the linear estimate
            Err(_) => return self.with_angles(estimate),
        };
        let theta = last.time + last.ray_param * (dist - last.purist_dist);
        let a = self.arrival(theta, dist, root)?;
        self.with_angles(a)
    }

    /// Time and distance of the ray of ray parameter `p` (`shoot_ray`).
    fn shoot_ray(&self, p: f64) -> Result<Arrival> {
        if !self.head_or_diffract_seq.is_empty() || self.is_kmps() {
            return tau_err("unable to shoot rays of non-body waves");
        }
        if p < self.min_ray_param || self.max_ray_param < p {
            return tau_err(format!(
                "ray parameter {p} is outside the range of the phase"
            ));
        }
        let tm = &self.tm;
        let s_mod = &tm.s_mod;
        let mult = self.branch_mult()?;
        let (mut time, mut dist) = (0.0, 0.0);
        for j in 0..tm.n_branches() {
            for (wave, counts) in [Wave::P, Wave::S].into_iter().zip(&mult) {
                let t = counts[j];
                if t != 0.0 {
                    let b = tm.branch(j, wave);
                    let top = s_mod.layer_number_below(b.top_depth, wave)?;
                    let bot = s_mod.layer_number_above(b.bot_depth, wave)?;
                    let td = b.calc_time_dist(s_mod, top, bot, p, true)?;
                    time += t * td.time;
                    dist += t * td.dist;
                }
            }
        }
        self.arrival(time, dist, p)
    }

    fn linear_interp(&self, search: f64, left: &Arrival, right: &Arrival) -> Result<Arrival> {
        if left.purist_dist == search {
            return Ok(left.clone());
        }
        if right.purist_dist == search {
            return Ok(right.clone());
        }
        let dp_dx = (left.ray_param - right.ray_param) / (left.purist_dist - right.purist_dist);
        let ray_param = (search - right.purist_dist) * dp_dx + right.ray_param;
        let lt = left.time + left.ray_param * (search - left.purist_dist);
        let rt = right.time + right.ray_param * (search - right.purist_dist);
        let time = if dp_dx > 0.0 {
            pymax(lt, rt)
        } else {
            pymin(lt, rt)
        };
        self.arrival(time, search, ray_param)
    }

    fn velocity(&self, depth: f64, wave_char: char, below: bool) -> Option<f64> {
        let wave = match wave_char {
            'P' | 'p' | 'K' | 'k' | 'I' => Wave::P,
            'S' | 's' | 'J' => Wave::S,
            _ => return None,
        };
        let v = &self.tm.s_mod.v_mod;
        if below {
            v.evaluate_below(depth, wave).ok()
        } else {
            v.evaluate_above(depth, wave).ok()
        }
    }

    /// Takeoff angle (degrees from down) of a ray (`calc_takeoff_angle`).
    pub fn takeoff_angle(&self, ray_param: f64) -> f64 {
        if self.is_kmps() {
            return 0.0;
        }
        let Some(&down) = self.down_going.first() else {
            return f64::NAN;
        };
        let Some(v) = self.velocity(self.source_depth, first(&self.canonical), down) else {
            return f64::NAN;
        };
        let x = (v * ray_param / (self.tm.radius - self.source_depth)).clamp(-1.0, 1.0);
        let a = x.asin() * (180.0 / PI);
        if down { a } else { 180.0 - a }
    }

    /// The phase with its last leg replaced by `leg`, as no name read by
    /// [`phase_legs`] ends (for tests of the failure path).
    #[cfg(test)]
    pub(crate) fn ending_in(mut self, leg: &str) -> Self {
        let k = self.legs.len() - 2;
        self.legs[k] = leg.to_string();
        self
    }

    /// Incidence angle (degrees from up) of a ray at the receiver
    /// (`calc_incident_angle`).
    pub fn incident_angle(&self, ray_param: f64) -> f64 {
        if self.is_kmps() {
            return 0.0;
        }
        let Some(&down) = self.down_going.last() else {
            return f64::NAN;
        };
        let last = first(&self.legs[self.legs.len() - 2]);
        let Some(v) = self.velocity(self.receiver_depth, last, !down) else {
            return f64::NAN;
        };
        let x = (v * ray_param / (self.tm.radius - self.receiver_depth)).clamp(-1.0, 1.0);
        let a = x.asin() * (180.0 / PI);
        if down { 180.0 - a } else { a }
    }

    /// The branches of the phase in order: index, branch, wave (true for
    /// P) and direction (true down).
    fn legs_in_order(&self) -> impl Iterator<Item = (usize, isize, bool, bool)> + '_ {
        self.branch_seq
            .iter()
            .zip(&self.wave_type)
            .zip(&self.down_going)
            .enumerate()
            .map(|(i, ((&b, &p), &d))| (i, b, p, d))
    }

    /// The head or diffracted wave after branch `i`: its share of the
    /// distance travelled along boundaries and the boundary's depth.
    fn head_or_diffract_at(&self, i: usize, a: &Arrival) -> Option<(f64, f64)> {
        let k = self.head_or_diffract_seq.iter().position(|&j| j == i)?;
        let n = self.head_or_diffract_seq.len() as f64;
        let start = self.dist.first().copied().unwrap_or(f64::NAN);
        Some(((a.purist_dist - start) / n, self.head_or_diffract_depth[k]))
    }

    /// The ray path of arrival `a` of this phase (`calc_path_from_arrival`):
    /// from the source, a point at the bottom (going down) or top (going
    /// up) of each slowness layer crossed and where the ray turns, with
    /// the time and distance travelled to it.
    pub fn path(&self, a: &Arrival) -> Result<Vec<PathPoint>> {
        let tm = &self.tm;
        let p = a.ray_param;
        let mut out = vec![PathPoint {
            ray_param: p,
            time: 0.0,
            dist: 0.0,
            depth: tm.source_depth,
        }];
        for (i, b, is_p, down) in self.legs_in_order() {
            let part = self.br(b, is_p)?.path(p, down, &tm.s_mod)?;
            if part.iter().any(|x| x.dist < 0.0) {
                return tau_err(format!("the path of {} goes backwards", self.name));
            }
            out.extend(part);
            if let Some((dist, depth)) = self.head_or_diffract_at(i, a) {
                out.push(PathPoint {
                    ray_param: p,
                    time: dist * p,
                    dist,
                    depth,
                });
            }
        }
        if self.is_kmps() {
            out.push(PathPoint {
                ray_param: p,
                time: a.purist_dist * p,
                dist: a.purist_dist,
                depth: 0.0,
            });
        }
        for k in 1..out.len() {
            out[k].time += out[k - 1].time;
            out[k].dist += out[k - 1].dist;
        }
        self.finite(out)
    }

    /// The pierce points of arrival `a` of this phase
    /// (`calc_pierce_from_arrival`): the source, then where the ray leaves
    /// each branch (a boundary, or where it turns), each head or
    /// diffracted wave's end, and the receiver of a surface wave. The
    /// times and distances are interpolated between the model's sampled
    /// rays, at the ray parameter interpolated between the phase's.
    pub fn pierce(&self, a: &Arrival) -> Result<Vec<PathPoint>> {
        let tm = &self.tm;
        let s_mod = &tm.s_mod;
        let n_rays = tm.ray_params.len();
        let ray_num = tm.ray_params[..n_rays.saturating_sub(1)]
            .iter()
            .take_while(|&&rp| rp >= a.ray_param)
            .count()
            .saturating_sub(1);
        let k = a.ray_param_index;
        if k >= self.ray_param.len().saturating_sub(1) || ray_num + 1 >= n_rays {
            return tau_err(format!("arrival of {} outside the phase's rays", self.name));
        }
        let (dist_a, dist_b) = (self.dist[k], self.dist[k + 1]);
        let ratio = (a.purist_dist - dist_a) / (dist_b - dist_a);
        let (rp_a, rp_b) = (self.ray_param[k], self.ray_param[k + 1]);
        let p = ratio * (rp_b - rp_a) + rp_a;
        let mut out = vec![PathPoint {
            ray_param: p,
            time: 0.0,
            dist: 0.0,
            depth: tm.source_depth,
        }];
        let (mut dist, mut time) = (0.0, 0.0);
        for (i, b, is_p, down) in self.legs_in_order() {
            let br = self.br(b, is_p)?;
            let turn = if p > br.max_ray_param {
                br.top_depth
            } else if p <= br.min_ray_param {
                br.bot_depth
            } else {
                let fluid = s_mod.depth_in_fluid((br.top_depth + br.bot_depth) / 2.0);
                let wave = if is_p || fluid { Wave::P } else { Wave::S };
                s_mod.find_depth_from_depths(p, br.top_depth, br.bot_depth, wave)?
            };
            let (d_a, t_a) = (br.dist[ray_num], br.time[ray_num]);
            let (d_b, t_b) = if self.head_or_diffract_seq.is_empty() {
                (br.dist[ray_num + 1], br.time[ray_num + 1])
            } else {
                (d_a, t_a)
            };
            dist += ratio * (d_b - d_a) + d_a;
            let before = time;
            time += ratio * (t_b - t_a) + t_a;
            let depth = pymin(if down { br.bot_depth } else { br.top_depth }, turn);
            // (a branch the ray does not reach adds no time)
            if (before - time).abs() > 1e-10 {
                out.push(PathPoint {
                    ray_param: p,
                    time,
                    dist,
                    depth,
                });
            }
            if let Some((along, _)) = self.head_or_diffract_at(i, a) {
                let t = along * a.ray_param;
                out.push(PathPoint {
                    ray_param: p,
                    time: time + t,
                    dist: dist + along,
                    depth,
                });
                dist += along;
                time += t;
            }
        }
        if self.is_kmps() {
            out.push(PathPoint {
                ray_param: p,
                time: a.time,
                dist: a.purist_dist,
                depth: 0.0,
            });
        }
        self.finite(out)
    }

    /// `points`, or an error if any is not finite (ObsPy gives NaN).
    fn finite(&self, points: Vec<PathPoint>) -> Result<Vec<PathPoint>> {
        let ok = |x: &PathPoint| {
            x.ray_param.is_finite()
                && x.time.is_finite()
                && x.dist.is_finite()
                && x.depth.is_finite()
        };
        if !points.iter().all(ok) {
            return tau_err(format!(
                "a point of the path of {} is not finite",
                self.name
            ));
        }
        Ok(points)
    }
}

fn np_min(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::INFINITY, |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.min(b)
        }
    })
}

fn np_max(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    })
}

fn check_segments(prev: &Segment, seg: &Segment) -> Result<()> {
    let bad = |m: &str| tau_err(format!("inconsistent phase segments: {m}"));
    if seg.down {
        if prev.end > seg.start {
            return bad("downgoing, but already below the start");
        }
        if matches!(
            prev.action,
            Action::ReflectTopside | Action::Turn | Action::TransUp
        ) {
            return bad("downgoing after an upward action");
        }
        if prev.end == seg.start && !prev.down && prev.action != Action::ReflectUnderside {
            return bad("downgoing, but the previous action was not an underside reflection");
        }
    } else {
        if prev.end < seg.start {
            return bad("upgoing, but already above the start");
        }
        if matches!(prev.action, Action::ReflectUnderside | Action::TransDown) {
            return bad("upgoing after a downward action");
        }
        if prev.end == seg.start
            && prev.down
            && !matches!(
                prev.action,
                Action::Turn | Action::Diffract | Action::ReflectTopside
            )
        {
            return bad("upgoing, but the previous action was not a turn or topside reflection");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legs(name: &str) -> Vec<String> {
        tokenize(name).unwrap()
    }

    #[test]
    fn tokenizes_like_obspy() {
        assert_eq!(legs("PKiKP"), ["P", "K", "i", "K", "P", "END"]);
        assert_eq!(legs("Pdiff"), ["Pdiff", "END"]);
        assert_eq!(legs("p^410P"), ["p", "^410", "P", "END"]);
        assert_eq!(legs("PvmP"), ["P", "vm", "P", "END"]);
        assert_eq!(legs("P410s"), ["P", "410", "s", "END"]);
        assert_eq!(legs("5.5kmps"), ["5.5kmps", "END"]);
        assert_eq!(legs(".5kmps"), [".5kmps", "END"]);
        assert_eq!(legs("P'P'"), ["P", "K", "P", "P", "K", "P", "END"]);
        assert_eq!(legs("SKS"), ["S", "K", "S", "END"]);
        assert_eq!(legs("Pv35.5p"), ["P", "v35.5", "p", "END"]);
        assert!(matches!(tokenize("Ps"), Err(TaupError::Phase(_))));
        assert!(matches!(tokenize("PxP"), Err(TaupError::Phase(_))));
        assert!(matches!(tokenize("5.5.kmps"), Err(TaupError::Phase(_))));
        assert_eq!(legs(""), ["END"]);
    }

    #[test]
    fn numbers_are_read_as_python_does() {
        assert_eq!(leg_number("410"), Some(410.0));
        assert_eq!(leg_number(".5"), Some(0.5));
        assert_eq!(leg_number("5."), Some(5.0));
        assert_eq!(leg_number("inf"), None);
        assert_eq!(leg_number("END"), None);
        assert!(!valid_number(b"."));
    }
}
