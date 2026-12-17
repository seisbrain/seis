//! Models built from velocity profiles, with a cache of depth-corrected
//! tau models, and travel times for many sources, receivers and
//! distances at once (ObsPy's `TauPyModel`, `TauPTime` and
//! `parse_phase_list`).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::error::{Result, TaupError};
use crate::model::TauModel;
use crate::phase::SeismicPhase;
use crate::slowness::{Sampling, SlownessModel};
use crate::velocity::{Profile, VelocityModel, parse_nd, parse_tvel};

/// Number of depth-corrected models a [`Model`] keeps.
const CACHE_SIZE: usize = 128;

/// The models that come with the crate: name, file text, and whether the
/// text is `.nd` (else `.tvel`).
pub const BUILTIN: [(&str, &str, bool); 3] = [
    ("ak135", include_str!("../data/ak135.tvel"), false),
    ("iasp91", include_str!("../data/iasp91.tvel"), false),
    ("prem", include_str!("../data/prem.nd"), true),
];

/// A model ready for travel times: the tau model of a surface source and
/// a cache of the models corrected for other source and receiver depths.
#[derive(Debug)]
pub struct Model {
    /// The model's name.
    pub name: String,
    /// The tau model of a surface source.
    pub tau: Arc<TauModel>,
    cache: Mutex<Vec<((u64, u64), Arc<TauModel>)>>,
}

impl Model {
    /// The model of a velocity profile, sampled with the default
    /// parameters of ObsPy's `taup_create`.
    pub fn from_profile(name: &str, profile: &Profile) -> Result<Self> {
        Self::with_sampling(name, profile, Sampling::default())
    }

    /// The model of a velocity profile, sampled with `sampling`.
    pub fn with_sampling(name: &str, profile: &Profile, sampling: Sampling) -> Result<Self> {
        let v = Arc::new(VelocityModel::from_profile(name, profile)?);
        let s = Arc::new(SlownessModel::new(v, sampling)?);
        let tau = Arc::new(TauModel::new(s)?);
        Ok(Model {
            name: name.to_string(),
            tau,
            cache: Mutex::new(Vec::new()),
        })
    }

    /// Radius of the planet (km).
    pub fn radius(&self) -> f64 {
        self.tau.radius
    }

    /// The tau model for a source at `source_depth` and a receiver at
    /// `receiver_depth` (km), from the cache when it was made before.
    pub fn corrected(&self, source_depth: f64, receiver_depth: f64) -> Result<Arc<TauModel>> {
        check_depth(source_depth, self.radius(), "source")?;
        check_depth(receiver_depth, self.radius(), "receiver")?;
        // (-0.0 is 0.0)
        let key = (
            (source_depth + 0.0).to_bits(),
            (receiver_depth + 0.0).to_bits(),
        );
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = cache.iter().position(|(c, _)| *c == key) {
                let hit = cache.remove(k);
                let tm = Arc::clone(&hit.1);
                cache.push(hit);
                return Ok(tm);
            }
        }
        let mut tm = if source_depth == 0.0 {
            (*self.tau).clone()
        } else {
            self.tau.depth_correct(source_depth)?
        };
        if receiver_depth != source_depth {
            tm = tm.split_branch(receiver_depth)?;
        }
        let tm = Arc::new(tm);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cache.iter().any(|(c, _)| *c == key) {
            cache.push((key, Arc::clone(&tm)));
            if cache.len() > CACHE_SIZE {
                cache.remove(0);
            }
        }
        Ok(tm)
    }

    /// The phases `names` for a source and receiver, and the names the
    /// model cannot have with the reason. A name that cannot be read is
    /// an error.
    pub fn phases(
        &self,
        names: &[String],
        source_depth: f64,
        receiver_depth: f64,
    ) -> Result<(Vec<SeismicPhase>, Vec<(String, String)>)> {
        let tm = self.corrected(source_depth, receiver_depth)?;
        let mut phases = vec![];
        let mut skipped = vec![];
        for name in names {
            match SeismicPhase::new(name, Arc::clone(&tm), receiver_depth) {
                Ok(p) => phases.push(p),
                Err(TaupError::Phase(m)) => return Err(TaupError::Phase(m)),
                Err(e) => skipped.push((name.clone(), e.to_string())),
            }
        }
        Ok((phases, skipped))
    }
}

fn check_depth(depth: f64, radius: f64, what: &str) -> Result<()> {
    if !(depth.is_finite() && (0.0..radius).contains(&depth)) {
        return Err(TaupError::Input(format!(
            "{what} depth must be at least 0 and less than the radius of the model \
             ({radius} km), not {depth}"
        )));
    }
    Ok(())
}

/// One of the models that come with the crate (`ak135`, `iasp91`,
/// `prem`; any case), built on first use.
pub fn builtin(name: &str) -> Result<Arc<Model>> {
    static MODELS: OnceLock<Mutex<HashMap<&'static str, Arc<Model>>>> = OnceLock::new();
    let lower = name.to_lowercase();
    let Some(&(key, text, nd)) = BUILTIN.iter().find(|(n, _, _)| *n == lower) else {
        return Err(TaupError::Input(format!(
            "unknown model {name:?}; the bundled models are ak135, iasp91 and prem"
        )));
    };
    let models = MODELS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(m) = models.lock().unwrap_or_else(|e| e.into_inner()).get(key) {
        return Ok(Arc::clone(m));
    }
    let profile = if nd {
        parse_nd(text)?
    } else {
        parse_tvel(text)?
    };
    let model = Arc::new(Model::from_profile(key, &profile)?);
    let mut map = models.lock().unwrap_or_else(|e| e.into_inner());
    Ok(Arc::clone(map.entry(key).or_insert(model)))
}

/// The phase names of a list, with TauP's groups (`ttp`, `tts`, `ttp+`,
/// `tts+`, `ttbasic`, `ttall`, any case) expanded, without repeats, sorted
/// (`parse_phase_list`).
pub fn phase_names<S: AsRef<str>>(list: &[S]) -> Vec<String> {
    let mut out = BTreeSet::new();
    for name in list {
        let name = name.as_ref();
        let l = name.to_lowercase();
        let groups = ["ttp", "tts", "ttbasic", "tts+", "ttp+", "ttall"];
        if !groups.contains(&l.as_str()) {
            out.insert(name.to_string());
            continue;
        }
        let mut add = |names: &[&str]| out.extend(names.iter().map(|s| s.to_string()));
        let l = l.as_str();
        if ["ttp", "ttp+", "ttbasic", "ttall"].contains(&l) {
            add(&["p", "P", "Pn", "Pdiff", "PKP", "PKiKP", "PKIKP"]);
        }
        if ["tts", "tts+", "ttbasic", "ttall"].contains(&l) {
            add(&["s", "S", "Sn", "Sdiff", "SKS", "SKIKS"]);
        }
        if ["ttp+", "ttbasic", "ttall"].contains(&l) {
            add(&[
                "PcP", "pP", "pPdiff", "pPKP", "pPKIKP", "pPKiKP", "sP", "sPdiff", "sPKP",
                "sPKIKP", "sPKiKP",
            ]);
        }
        if ["tts+", "ttbasic", "ttall"].contains(&l) {
            add(&[
                "sS", "sSdiff", "sSKS", "sSKIKS", "ScS", "pS", "pSdiff", "pSKS", "pSKIKS",
            ]);
        }
        if ["ttbasic", "ttall"].contains(&l) {
            add(&[
                "ScP",
                "SKP",
                "SKIKP",
                "PKKP",
                "PKIKKIKP",
                "SKKP",
                "SKIKKIKP",
                "PP",
                "PKPPKP",
                "PKIKPPKIKP",
            ]);
        }
        if l == "ttall" {
            add(&[
                "SKiKP",
                "PP",
                "ScS",
                "PcS",
                "PKS",
                "PKIKS",
                "PKKS",
                "PKIKKIKS",
                "SKKS",
                "SKIKKIKS",
                "SKSSKS",
                "SKIKSSKIKS",
                "SS",
                "SP",
                "PS",
            ]);
        }
    }
    out.into_iter().collect()
}

/// One arrival of a [`travel_times`] query.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The query (index into its inputs) the arrival belongs to.
    pub index: usize,
    /// The phase (index into the names of [`TravelTimes::names`]).
    pub phase: usize,
    /// Travel time (s).
    pub time: f64,
    /// Ray parameter (s/rad).
    pub ray_param: f64,
    /// Takeoff angle (degrees from down).
    pub takeoff_angle: f64,
    /// Incidence angle (degrees from up).
    pub incident_angle: f64,
    /// Distance travelled (rad).
    pub purist_dist: f64,
    /// Purist name (index into [`TravelTimes::purist_names`]).
    pub purist_name: usize,
}

/// The arrivals of many queries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TravelTimes {
    /// The phase names asked for, expanded.
    pub names: Vec<String>,
    /// The purist names of the arrivals.
    pub purist_names: Vec<String>,
    /// The arrivals, by query, then by time.
    pub rows: Vec<Row>,
    /// Phases the model cannot have, with the reason, without repeats.
    pub skipped: Vec<(String, String)>,
}

fn key(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

/// The arrivals of the phases `names` (expanded with [`phase_names`]) for
/// each query `k`: a source at `source_depth[k]`, a receiver at
/// `receiver_depth[k]` (km) and `distance[k]` (degrees). Queries run in
/// parallel; the result does not depend on the number of threads.
pub fn travel_times(
    model: &Model,
    source_depth: &[f64],
    receiver_depth: &[f64],
    distance: &[f64],
    names: &[String],
) -> Result<TravelTimes> {
    let n = source_depth.len();
    if receiver_depth.len() != n || distance.len() != n {
        return Err(TaupError::Input(
            "source_depth, receiver_depth and distance must have the same length".into(),
        ));
    }
    if let Some(d) = distance.iter().find(|d| !d.is_finite()) {
        return Err(TaupError::Input(format!(
            "distance must be finite, not {d}"
        )));
    }
    let names = phase_names(names);
    for name in &names {
        crate::phase::tokenize(name)?;
    }
    let mut pairs: Vec<(f64, f64)> = vec![];
    let mut pair_of: HashMap<(u64, u64), usize> = HashMap::new();
    let mut which = Vec::with_capacity(n);
    for k in 0..n {
        let (s, r) = (source_depth[k], receiver_depth[k]);
        let id = *pair_of.entry((key(s), key(r))).or_insert_with(|| {
            pairs.push((s, r));
            pairs.len() - 1
        });
        which.push(id);
    }
    let built: Vec<(Vec<SeismicPhase>, Vec<(String, String)>)> = pairs
        .par_iter()
        .map(|&(s, r)| model.phases(&names, s, r))
        .collect::<Result<_>>()?;
    let phase_index: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let per: Vec<Vec<(usize, crate::phase::Arrival, &str)>> = (0..n)
        .into_par_iter()
        .map(|k| {
            let (phases, _) = &built[which[k]];
            let mut out = vec![];
            for ph in phases {
                if !ph.exists() {
                    continue;
                }
                // a phase whose arrival cannot be computed has none
                if let Ok(arrivals) = ph.calc_time(distance[k], crate::phase::RAY_PARAM_TOL) {
                    for a in arrivals {
                        out.push((phase_index[ph.name.as_str()], a, ph.purist_name.as_str()));
                    }
                }
            }
            out.sort_by(|a, b| a.1.time.total_cmp(&b.1.time));
            out
        })
        .collect();
    let mut purist: Vec<String> = vec![];
    let mut purist_of: HashMap<&str, usize> = HashMap::new();
    let mut rows = vec![];
    for (k, arrivals) in per.iter().enumerate() {
        for (phase, a, pn) in arrivals {
            let p = *purist_of.entry(pn).or_insert_with(|| {
                purist.push(pn.to_string());
                purist.len() - 1
            });
            rows.push(Row {
                index: k,
                phase: *phase,
                time: a.time,
                ray_param: a.ray_param,
                takeoff_angle: a.takeoff_angle,
                incident_angle: a.incident_angle,
                purist_dist: a.purist_dist,
                purist_name: p,
            });
        }
    }
    let mut skipped: Vec<(String, String)> = vec![];
    for (_, s) in &built {
        for item in s {
            if !skipped.iter().any(|x| x.0 == item.0) {
                skipped.push(item.clone());
            }
        }
    }
    Ok(TravelTimes {
        names,
        purist_names: purist,
        rows,
        skipped,
    })
}

/// The first arrivals of a [`first_arrivals`] table: each field is a
/// `distance.len()` × `source_depth.len()` table, row-major, NaN where no
/// phase arrives.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FirstArrivals {
    /// Travel time (s).
    pub time: Vec<f64>,
    /// Ray parameter (s/rad).
    pub ray_param: Vec<f64>,
    /// Takeoff angle (degrees from down).
    pub takeoff_angle: Vec<f64>,
    /// Incidence angle (degrees from up).
    pub incident_angle: Vec<f64>,
}

/// The first arrival among the phases `names` (expanded with
/// [`phase_names`]) for each pair of `distance` (degrees) and
/// `source_depth` (km), with a receiver at `receiver_depth` (km): the
/// earliest arrival of any of the phases (the first listed of exactly equal
/// times, in the order of [`phase_names`] and of each phase's arrivals).
/// Depths run in parallel; the result does not depend on the number of
/// threads.
pub fn first_arrivals(
    model: &Model,
    distance: &[f64],
    source_depth: &[f64],
    receiver_depth: f64,
    names: &[String],
) -> Result<FirstArrivals> {
    if let Some(d) = distance.iter().find(|d| !d.is_finite()) {
        return Err(TaupError::Input(format!(
            "distance must be finite, not {d}"
        )));
    }
    let names = phase_names(names);
    for name in &names {
        crate::phase::tokenize(name)?;
    }
    let columns: Vec<Vec<Option<crate::phase::Arrival>>> = source_depth
        .par_iter()
        .map(|&z| -> Result<Vec<Option<crate::phase::Arrival>>> {
            let (phases, _) = model.phases(&names, z, receiver_depth)?;
            Ok(distance
                .iter()
                .map(|&d| {
                    let mut best: Option<crate::phase::Arrival> = None;
                    for ph in phases.iter().filter(|p| p.exists()) {
                        if let Ok(arrivals) = ph.calc_time(d, crate::phase::RAY_PARAM_TOL) {
                            for a in arrivals {
                                if best.as_ref().is_none_or(|b| a.time < b.time) {
                                    best = Some(a);
                                }
                            }
                        }
                    }
                    best
                })
                .collect())
        })
        .collect::<Result<_>>()?;
    let nz = source_depth.len();
    let size = distance.len() * nz;
    let mut out = FirstArrivals {
        time: vec![f64::NAN; size],
        ray_param: vec![f64::NAN; size],
        takeoff_angle: vec![f64::NAN; size],
        incident_angle: vec![f64::NAN; size],
    };
    for (j, col) in columns.iter().enumerate() {
        for (i, a) in col.iter().enumerate() {
            if let Some(a) = a {
                let k = i * nz + j;
                out.time[k] = a.time;
                out.ray_param[k] = a.ray_param;
                out.takeoff_angle[k] = a.takeoff_angle;
                out.incident_angle[k] = a.incident_angle;
            }
        }
    }
    Ok(out)
}
