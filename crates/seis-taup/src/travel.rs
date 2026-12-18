//! Models built from velocity profiles, with a cache of depth-corrected
//! tau models, and travel times for many sources, receivers and
//! distances at once (ObsPy's `TauPyModel`, `TauPTime` and
//! `parse_phase_list`).

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::error::{Result, TaupError};
use crate::model::TauModel;
use crate::phase::{Arrival, PATH_RAY_PARAM_TOL, PathPoint, SeismicPhase};
use crate::slowness::{Sampling, SlownessModel};
use crate::velocity::{Profile, VelocityModel, parse_nd, parse_tvel};

/// The bits of a source and a receiver depth (a key of the cache).
type DepthKey = (u64, u64);

/// Phase names left out (the model cannot have them, or their arrivals
/// cannot be computed), with the reason.
pub type Skipped = Vec<(String, String)>;

/// Number of depth-corrected models a [`Model`] keeps.
const CACHE_SIZE: usize = 128;
/// Most extra depths (km) a model may be split at: each adds a branch to
/// the model of every depth pair of a call (64 make a model about twice
/// its size; ObsPy has no bound).
pub const MAX_EXTRA_DEPTHS: usize = 64;
/// Depths (km) closer than this are one depth when the model is split
/// (the tolerance within which `split_layer` moves a sample instead of
/// splitting a layer, which would undo a split already made there).
const SAME_DEPTH: f64 = 1e-6;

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
    cache: Mutex<Vec<(DepthKey, Arc<TauModel>)>>,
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
        self.corrected_at(source_depth, receiver_depth, &[])
    }

    /// [`Model::corrected`] with branch boundaries at `extra_depths` (km)
    /// too, split in order before the source's (as ObsPy's
    /// `TauPPierce.depth_correct`), for pierce points there. Depths within
    /// 1e-6 km of each other or of a discontinuity are one
    /// ([`Model::split_depths`]). Models with extra depths are not cached.
    pub fn corrected_at(
        &self,
        source_depth: f64,
        receiver_depth: f64,
        extra_depths: &[f64],
    ) -> Result<Arc<TauModel>> {
        let SplitDepths {
            source: source_depth,
            receiver: receiver_depth,
            extra: extra_depths,
            ..
        } = self.split_depths(source_depth, receiver_depth, extra_depths)?;
        let key = (key(source_depth), key(receiver_depth));
        if extra_depths.is_empty() {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = cache.iter().position(|(c, _)| *c == key) {
                let hit = cache.remove(k);
                let tm = Arc::clone(&hit.1);
                cache.push(hit);
                return Ok(tm);
            }
        }
        let mut surface = std::borrow::Cow::Borrowed(&*self.tau);
        for &d in &extra_depths {
            surface = std::borrow::Cow::Owned(surface.split_branch(d)?);
        }
        let mut tm = if source_depth == 0.0 {
            surface.into_owned()
        } else {
            surface.depth_correct(source_depth)?
        };
        if receiver_depth != source_depth {
            tm = tm.split_branch(receiver_depth)?;
        }
        let tm = Arc::new(tm);
        if !extra_depths.is_empty() {
            return Ok(tm);
        }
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
    ) -> Result<(Vec<SeismicPhase>, Skipped)> {
        self.phases_at(names, source_depth, receiver_depth, &[])
    }

    /// [`Model::phases`] in the model split at `extra_depths` too
    /// ([`Model::corrected_at`]).
    pub fn phases_at(
        &self,
        names: &[String],
        source_depth: f64,
        receiver_depth: f64,
        extra_depths: &[f64],
    ) -> Result<(Vec<SeismicPhase>, Skipped)> {
        let tm = self.corrected_at(source_depth, receiver_depth, extra_depths)?;
        let receiver_depth = self
            .split_depths(source_depth, receiver_depth, &[])?
            .receiver;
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

/// The depths (km) a model is split at for a query ([`Model::split_depths`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SplitDepths {
    /// The source's depth.
    pub source: f64,
    /// The receiver's depth.
    pub receiver: f64,
    /// The extra depths to split at, in order, none within 1e-6 km of
    /// the source's, the receiver's or another.
    pub extra: Vec<f64>,
    /// The index in `extra_depths` of each of `extra`.
    pub kept: Vec<usize>,
}

impl Model {
    /// The depths (km) the model is split at for a source and receiver
    /// depth and `extra_depths`, checked. A depth within 1e-6 km of a
    /// discontinuity of the model (a branch boundary) is that
    /// discontinuity; then a receiver's within 1e-6 km of the source's is
    /// the source's, and an extra depth within 1e-6 km of the source's,
    /// the receiver's or an extra depth before it is left out (a split
    /// there is already made). Splitting at two such depths fails (as in
    /// ObsPy): the second moves a sample of the first's boundary. The
    /// depths kept are at least 1e-6 km from each other and from every
    /// other discontinuity.
    pub fn split_depths(
        &self,
        source_depth: f64,
        receiver_depth: f64,
        extra_depths: &[f64],
    ) -> Result<SplitDepths> {
        let radius = self.radius();
        check_depth(source_depth, radius, "source")?;
        check_depth(receiver_depth, radius, "receiver")?;
        if extra_depths.len() > MAX_EXTRA_DEPTHS {
            return Err(TaupError::Input(format!(
                "{} extra depths are more than {MAX_EXTRA_DEPTHS}",
                extra_depths.len()
            )));
        }
        let near = |a: f64, b: f64| (a - b).abs() < SAME_DEPTH;
        // (the branches' tops: the surface and every discontinuity, not
        // the centre, which no depth reaches)
        let on_boundary = |d: f64| {
            self.tau
                .p_branches
                .iter()
                .map(|b| b.top_depth)
                .find(|&b| near(b, d))
                .unwrap_or(d)
        };
        let source = on_boundary(source_depth);
        let receiver = match on_boundary(receiver_depth) {
            r if near(r, source) => source,
            r => r,
        };
        let (mut extra, mut kept) = (vec![], vec![]);
        for (j, &d) in extra_depths.iter().enumerate() {
            check_depth(d, radius, "extra")?;
            let d = on_boundary(d);
            if !near(d, source) && !near(d, receiver) && !extra.iter().any(|&k| near(d, k)) {
                extra.push(d);
                kept.push(j);
            }
        }
        Ok(SplitDepths {
            source,
            receiver,
            extra,
            kept,
        })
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
    /// The interval of the phase's sampled rays the arrival was found in
    /// ([`Arrival::ray_param_index`]).
    pub ray_param_index: usize,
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
    /// Phases left out (the model cannot have them, or their arrivals
    /// cannot be computed), with the reason, without repeats.
    pub skipped: Skipped,
}

fn key(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

/// One query of [`travel_times_by`]: a source and a receiver at depths
/// (km) a distance (degrees) apart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Query {
    /// Source depth (km).
    pub source_depth: f64,
    /// Receiver depth (km).
    pub receiver_depth: f64,
    /// Distance (degrees).
    pub distance: f64,
}

/// Number of distinct pairs of source and receiver depths whose phases
/// [`travel_times_by`] holds at once: each pair's corrected model and
/// phases are released when its queries are done, so a batch of many
/// depths needs no more memory than this many.
const PAIRS_AT_ONCE: usize = 64;

/// An error for an input depth that is not finite or not in
/// [0, radius).
fn check_query_depth(depth: f64, radius: f64, what: &str, k: usize) -> Result<()> {
    check_depth(depth, radius, what).map_err(|e| TaupError::Input(format!("query {k}: {e}")))
}

/// The phase names of `names` expanded with [`phase_names`], each
/// checked to be a phase name.
fn checked_names(names: &[String]) -> Result<Vec<String>> {
    let names = phase_names(names);
    for name in &names {
        crate::phase::phase_legs(name)?;
    }
    Ok(names)
}

/// What a query computes for each arrival besides the arrival (nothing
/// for travel times, the points of a ray path or of its pierce points):
/// an error leaves the arrival's phase out of the query, with the reason.
type PerArrival<'a, T> = &'a (dyn Fn(&SeismicPhase, &Arrival) -> Result<T> + Sync);

/// The arrivals of `phases` at `degrees` with what `more` computes for
/// each, by time (the order of `phases` and of each phase's arrivals among
/// exactly equal times), with the index of the phase in `phases`. A phase
/// whose arrivals cannot be computed has none: it is in the second list,
/// with the reason.
fn arrivals_at<T>(
    phases: &[SeismicPhase],
    degrees: f64,
    tol: f64,
    more: PerArrival<'_, T>,
) -> (Vec<(usize, Arrival, T)>, Skipped) {
    let mut out = vec![];
    let mut skipped = vec![];
    for (i, ph) in phases.iter().enumerate() {
        if !ph.exists() {
            continue;
        }
        let found = ph.calc_time(degrees, tol).and_then(|arrivals| {
            arrivals
                .into_iter()
                .map(|a| more(ph, &a).map(|t| (i, a, t)))
                .collect::<Result<Vec<_>>>()
        });
        match found {
            Ok(arrivals) => out.extend(arrivals),
            Err(e) => add_skipped(&mut skipped, vec![(ph.name.clone(), e.to_string())]),
        }
    }
    out.sort_by(|a, b| a.1.time.total_cmp(&b.1.time));
    (out, skipped)
}

fn add_skipped(all: &mut Vec<(String, String)>, new: Vec<(String, String)>) {
    for item in new {
        if !all.iter().any(|x| x.0 == item.0) {
            all.push(item);
        }
    }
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
    let query = |k: usize| Query {
        source_depth: source_depth[k],
        receiver_depth: receiver_depth[k],
        distance: distance[k],
    };
    travel_times_by(model, n, query, names)
}

/// [`travel_times`] of the `n` queries `query(0)`, ..., `query(n - 1)`,
/// read as they are needed (so the inputs need not be slices). Inputs
/// are checked in order first: the error is of the first bad query.
pub fn travel_times_by<F>(
    model: &Model,
    n: usize,
    query: F,
    names: &[String],
) -> Result<TravelTimes>
where
    F: Fn(usize) -> Query + Sync,
{
    let how = How {
        extra_depths: &[],
        tol: crate::phase::RAY_PARAM_TOL,
        max_points: usize::MAX,
    };
    let (tt, _) = arrivals_by(model, n, query, names, &how, &|_, _| Ok(Vec::new()))?;
    Ok(tt)
}

/// How [`arrivals_by`] finds arrivals: in the model split at
/// `extra_depths` (km) too, ray parameters refined to `tol` (s/rad), and
/// at most `max_points` points in all.
struct How<'a> {
    extra_depths: &'a [f64],
    tol: f64,
    max_points: usize,
}

/// The arrivals of `n` queries with the points `more` computes for each
/// (the second result: per row of the first, in its order).
fn arrivals_by<F>(
    model: &Model,
    n: usize,
    query: F,
    names: &[String],
    how: &How<'_>,
    more: PerArrival<'_, Vec<PathPoint>>,
) -> Result<(TravelTimes, Vec<Vec<PathPoint>>)>
where
    F: Fn(usize) -> Query + Sync,
{
    let radius = model.radius();
    let mut pairs: Vec<(f64, f64)> = vec![];
    let mut queries_of: Vec<Vec<usize>> = vec![];
    let mut pair_of: HashMap<(u64, u64), usize> = HashMap::new();
    for k in 0..n {
        let q = query(k);
        if !q.distance.is_finite() {
            return Err(TaupError::Input(format!(
                "query {k}: distance must be finite, not {}",
                q.distance
            )));
        }
        check_query_depth(q.source_depth, radius, "source", k)?;
        check_query_depth(q.receiver_depth, radius, "receiver", k)?;
        let (s, r) = (q.source_depth, q.receiver_depth);
        let id = *pair_of.entry((key(s), key(r))).or_insert_with(|| {
            pairs.push((s, r));
            queries_of.push(vec![]);
            pairs.len() - 1
        });
        queries_of[id].push(k);
    }
    for &d in how.extra_depths {
        check_depth(d, radius, "extra")?;
    }
    let names = checked_names(names)?;
    let phase_index: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    type Found = Vec<(usize, Arrival, Vec<PathPoint>)>;
    // (phase, arrival, purist name, points) of each query
    type Kept = Vec<(usize, Arrival, usize, Vec<PathPoint>)>;
    let mut per: Vec<Kept> = vec![Vec::new(); n];
    let mut purist: Vec<String> = vec![];
    let mut purist_of: HashMap<String, usize> = HashMap::new();
    let mut skipped: Vec<(String, String)> = vec![];
    // Points are counted as each arrival's are made, so a call stops
    // within one arrival's points of the limit (and errs iff the points
    // made exceed it, whatever the threads).
    let points = AtomicUsize::new(0);
    let over = AtomicBool::new(false);
    let too_many = TaupError::TooManyPoints(how.max_points);
    let counted = |ph: &SeismicPhase, a: &Arrival| -> Result<Vec<PathPoint>> {
        if over.load(Ordering::Relaxed) {
            return Err(too_many.clone());
        }
        let made = more(ph, a)?;
        let total = points
            .fetch_add(made.len(), Ordering::Relaxed)
            .saturating_add(made.len());
        if total > how.max_points {
            over.store(true, Ordering::Relaxed);
            return Err(too_many.clone());
        }
        Ok(made)
    };
    type Done = (Vec<(usize, String)>, Skipped, Vec<(usize, Found)>);
    let ids: Vec<usize> = (0..pairs.len()).collect();
    for batch in ids.chunks(PAIRS_AT_ONCE) {
        let done: Vec<Done> = batch
            .par_iter()
            .map(|&id| -> Result<Done> {
                let (s, r) = pairs[id];
                let (phases, mut skip) = model.phases_at(&names, s, r, how.extra_depths)?;
                let found: Vec<_> = queries_of[id]
                    .par_iter()
                    .map(|&k| -> Result<_> {
                        let found = arrivals_at(&phases, query(k).distance, how.tol, &counted);
                        if over.load(Ordering::Relaxed) {
                            return Err(too_many.clone());
                        }
                        Ok((k, found))
                    })
                    .collect::<Result<_>>()?;
                let mut results = Vec::with_capacity(found.len());
                for (k, (arrivals, s)) in found {
                    add_skipped(&mut skip, s);
                    results.push((k, arrivals));
                }
                let about = phases
                    .iter()
                    .map(|p| (phase_index[p.name.as_str()], p.purist_name.clone()))
                    .collect();
                Ok((about, skip, results))
            })
            .collect::<Result<_>>()?;
        for (about, skip, results) in done {
            add_skipped(&mut skipped, skip);
            let ids: Vec<(usize, usize)> = about
                .into_iter()
                .map(|(phase, name)| {
                    let next = purist.len();
                    let p = *purist_of.entry(name.clone()).or_insert(next);
                    if p == next {
                        purist.push(name);
                    }
                    (phase, p)
                })
                .collect();
            for (k, arrivals) in results {
                per[k] = arrivals
                    .into_iter()
                    .map(|(i, a, t)| (ids[i].0, a, ids[i].1, t))
                    .collect();
            }
        }
    }
    let mut rows = vec![];
    let mut more_of = vec![];
    for (k, arrivals) in per.into_iter().enumerate() {
        for (phase, a, p, t) in arrivals {
            rows.push(Row {
                index: k,
                phase,
                time: a.time,
                ray_param: a.ray_param,
                takeoff_angle: a.takeoff_angle,
                incident_angle: a.incident_angle,
                purist_dist: a.purist_dist,
                purist_name: p,
                ray_param_index: a.ray_param_index,
            });
            more_of.push(t);
        }
    }
    let tt = TravelTimes {
        names,
        purist_names: purist,
        rows,
        skipped,
    };
    Ok((tt, more_of))
}

/// Arrivals with points along their rays: a ray path, or pierce points.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Paths {
    /// The arrivals, as [`travel_times`] gives them (but with ray
    /// parameters refined to [`PATH_RAY_PARAM_TOL`]).
    pub arrivals: TravelTimes,
    /// The points of every arrival, by arrival, then from the source on.
    pub points: Vec<PathPoint>,
    /// Where each arrival's points start in `points`: arrival `i`'s are
    /// `points[starts[i]..starts[i + 1]]` (one more than the arrivals).
    pub starts: Vec<usize>,
}

impl Paths {
    fn new(arrivals: TravelTimes, per: Vec<Vec<PathPoint>>) -> Self {
        let mut starts = Vec::with_capacity(per.len() + 1);
        starts.push(0);
        let mut points = Vec::with_capacity(per.iter().map(Vec::len).sum());
        for p in per {
            points.extend(p);
            starts.push(points.len());
        }
        Paths {
            arrivals,
            points,
            starts,
        }
    }
}

/// The ray paths of the arrivals of the phases `names` for the `n`
/// queries `query(k)` ([`travel_times_by`], with ray parameters refined
/// to [`PATH_RAY_PARAM_TOL`] as ObsPy's `get_ray_paths`): each arrival's
/// path from the source to the receiver ([`SeismicPhase::path`]). More
/// than `max_points` points in all is an error. A phase whose path cannot
/// be computed is left out of the query, with the reason.
pub fn ray_paths_by<F>(
    model: &Model,
    n: usize,
    query: F,
    names: &[String],
    max_points: usize,
) -> Result<Paths>
where
    F: Fn(usize) -> Query + Sync,
{
    let how = How {
        extra_depths: &[],
        tol: PATH_RAY_PARAM_TOL,
        max_points,
    };
    let (tt, per) = arrivals_by(model, n, query, names, &how, &|ph, a| ph.path(a))?;
    Ok(Paths::new(tt, per))
}

/// The pierce points of the arrivals of the phases `names` for the `n`
/// queries `query(k)` ([`ray_paths_by`]'s arrivals): where each crosses
/// a branch boundary of the model (its discontinuities, the source and
/// receiver depths, and `extra_depths` (km), as ObsPy's
/// `get_pierce_points` with `add_depth`) or turns
/// ([`SeismicPhase::pierce`]).
pub fn pierce_points_by<F>(
    model: &Model,
    n: usize,
    query: F,
    names: &[String],
    extra_depths: &[f64],
    max_points: usize,
) -> Result<Paths>
where
    F: Fn(usize) -> Query + Sync,
{
    let how = How {
        extra_depths,
        tol: PATH_RAY_PARAM_TOL,
        max_points,
    };
    let (tt, per) = arrivals_by(model, n, query, names, &how, &|ph, a| ph.pierce(a))?;
    Ok(Paths::new(tt, per))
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
    /// Phases left out (the model cannot have them, or their arrivals
    /// cannot be computed), with the reason, without repeats.
    pub skipped: Skipped,
}

/// The first arrival among the phases `names` (expanded with
/// [`phase_names`]) for each pair of `distance` (degrees) and
/// `source_depth` (km), with a receiver at `receiver_depth` (km): the
/// earliest arrival of any of the phases (the first listed of exactly equal
/// times, in the order of [`phase_names`] and of each phase's arrivals).
///
/// TauP's phases from a source above the receiver have no ray going
/// straight down to it (TauP 2's `Ped`), so for such a source the arrivals
/// of the reversed path (a source at the receiver's depth and a receiver
/// at the source's) count too, by reciprocity: the same time and ray
/// parameter, the takeoff angle the reversed ray's incidence angle and the
/// incidence angle its takeoff angle. Depths run in parallel; the result
/// does not depend on the number of threads.
pub fn first_arrivals(
    model: &Model,
    distance: &[f64],
    source_depth: &[f64],
    receiver_depth: f64,
    names: &[String],
) -> Result<FirstArrivals> {
    first_arrivals_by(
        model,
        (distance.len(), |i| distance[i]),
        (source_depth.len(), |j| source_depth[j]),
        receiver_depth,
        names,
    )
}

/// [`first_arrivals`] of the axes `(len, value)`: distances (degrees)
/// `distance.1(i)` and source depths (km) `source_depth.1(j)`, read as
/// they are needed. Inputs are checked in order first.
pub fn first_arrivals_by<D, Z>(
    model: &Model,
    distance: (usize, D),
    source_depth: (usize, Z),
    receiver_depth: f64,
    names: &[String],
) -> Result<FirstArrivals>
where
    D: Fn(usize) -> f64 + Sync,
    Z: Fn(usize) -> f64 + Sync,
{
    let ((nx, dist), (nz, depth)) = (distance, source_depth);
    let radius = model.radius();
    for i in 0..nx {
        let d = dist(i);
        if !d.is_finite() {
            return Err(TaupError::Input(format!(
                "distance {i} must be finite, not {d}"
            )));
        }
    }
    for j in 0..nz {
        check_query_depth(depth(j), radius, "source", j)?;
    }
    check_depth(receiver_depth, radius, "receiver")?;
    let names = checked_names(names)?;
    type Column = (Vec<Option<Arrival>>, Vec<(String, String)>);
    let columns: Vec<Column> = (0..nz)
        .into_par_iter()
        .map(|j| -> Result<Column> {
            let z = depth(j);
            let (phases, mut skipped) = model.phases(&names, z, receiver_depth)?;
            let reversed = if z < receiver_depth {
                let (p, s) = model.phases(&names, receiver_depth, z)?;
                add_skipped(&mut skipped, s);
                p
            } else {
                vec![]
            };
            let column = (0..nx)
                .map(|i| {
                    let d = dist(i);
                    let mut first = |phases: &[SeismicPhase]| {
                        let (arrivals, s) =
                            arrivals_at(phases, d, crate::phase::RAY_PARAM_TOL, &|_, _| Ok(()));
                        add_skipped(&mut skipped, s);
                        arrivals.into_iter().next().map(|(_, a, ())| a)
                    };
                    let direct = first(&phases);
                    let back = first(&reversed).map(|a| Arrival {
                        takeoff_angle: a.incident_angle,
                        incident_angle: a.takeoff_angle,
                        ..a
                    });
                    match (direct, back) {
                        (Some(a), Some(b)) => Some(if b.time < a.time { b } else { a }),
                        (a, b) => a.or(b),
                    }
                })
                .collect();
            Ok((column, skipped))
        })
        .collect::<Result<_>>()?;
    let size = nx * nz;
    let mut out = FirstArrivals {
        time: vec![f64::NAN; size],
        ray_param: vec![f64::NAN; size],
        takeoff_angle: vec![f64::NAN; size],
        incident_angle: vec![f64::NAN; size],
        skipped: vec![],
    };
    for (j, (col, skipped)) in columns.into_iter().enumerate() {
        add_skipped(&mut out.skipped, skipped);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A phase whose angles cannot be computed is left out with its
    /// reason, once, and the other phases keep their arrivals.
    #[test]
    fn failed_arrivals_are_skipped_with_the_reason() {
        let m = builtin("iasp91").unwrap();
        let (mut phases, _) = m.phases(&["P".into(), "S".into()], 0.0, 0.0).unwrap();
        let broken = phases.pop().unwrap().ending_in("v410");
        phases.push(broken);
        let (arrivals, skipped) = arrivals_at(&phases, 30.0, crate::RAY_PARAM_TOL, &|_, _| Ok(()));
        assert!(!arrivals.is_empty() && arrivals.iter().all(|(i, _, ())| *i == 0));
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].0, "S");
        assert!(
            skipped[0].1.contains("cannot be looked up"),
            "{}",
            skipped[0].1
        );
    }
}
