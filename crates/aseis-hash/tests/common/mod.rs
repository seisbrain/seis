//! Helpers for differential tests against the original HASH (the
//! ``hash_aseis`` driver built from ``vendor/hash``; protocol documented at
//! the top of ``vendor/hash/aseis_driver.f``).
#![allow(dead_code)]

use aseis_core::geom::{dot, sdr_to_vectors};
use aseis_core::rng::Rng;
use aseis_hash::misfit::{predicted_polarity, predicted_sp_ratio};
use aseis_hash::{
    EventResult, Events, FocalMechanisms, HashError, HashParams, Observations, RaySource,
    TableGrid, TakeoffTable, focal_mechanisms,
};
use ndarray::{Array1, aview1};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The oracle binary, or ``None`` when ``ASEIS_BIN_DIR`` is unset or does
/// not hold ``hash_aseis`` (the latter with a note). With
/// ``ASEIS_REQUIRE_REFERENCE`` on ([`aseis_core::env::flag`]) a missing
/// oracle is a test failure.
pub fn oracle() -> Option<PathBuf> {
    let required = aseis_core::env::flag("ASEIS_REQUIRE_REFERENCE");
    let Some(dir) = std::env::var_os("ASEIS_BIN_DIR") else {
        assert!(
            !required,
            "ASEIS_REQUIRE_REFERENCE is on but ASEIS_BIN_DIR is not set"
        );
        return None;
    };
    let bin = Path::new(&dir).join("hash_aseis");
    if bin.is_file() {
        Some(bin)
    } else {
        assert!(
            !required,
            "ASEIS_REQUIRE_REFERENCE is on but {} is missing",
            bin.display()
        );
        eprintln!("skipping: {} not found", bin.display());
        None
    }
}

#[allow(unused_macros)] // Not every test target uses it.
macro_rules! require_oracle {
    () => {
        match common::oracle() {
            Some(bin) => bin,
            None => {
                eprintln!("skipping differential test: ASEIS_BIN_DIR is unset or lacks hash_aseis");
                return;
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use require_oracle;

pub fn vendor_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/hash")
}

/// One observation in the oracle's input format. Values are rounded to the
/// precision written to the file so both programs see the same numbers.
#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub azi: f64,
    pub the: f64,
    pub sazi: f64,
    pub sthe: f64,
    pub dist: f64,
    pub pol: i64,
    pub qual: u8,
    pub spr: f64,
}

fn round_to(x: f64, decimals: i32) -> f64 {
    let s = format!("{:.*}", decimals as usize, x);
    s.parse().unwrap()
}

impl Obs {
    /// One line of the oracle input (``azi the sazi sthe dist pol qual spr``).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        azi: f64,
        the: f64,
        sazi: f64,
        sthe: f64,
        dist: f64,
        pol: i64,
        qual: u8,
        spr: f64,
    ) -> Self {
        Self {
            azi: round_to(azi, 3),
            the: round_to(the, 3),
            sazi: round_to(sazi, 3),
            sthe: round_to(sthe, 3),
            dist: round_to(dist, 4),
            pol,
            qual,
            spr: round_to(spr, 5),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub depth: f64,
    pub sez: f64,
    pub obs: Vec<Obs>,
}

impl Event {
    pub fn new(depth: f64, sez: f64, obs: Vec<Obs>) -> Self {
        Self {
            depth: round_to(depth, 4),
            sez: round_to(sez, 4),
            obs,
        }
    }
}

/// Control parameters of one oracle run (``aseis_driver.f`` lines 3 to 5).
#[derive(Clone, Debug)]
pub struct Control {
    pub npolmin: usize,
    pub max_agap: i64,
    pub max_pgap: i64,
    pub dang: f64,
    pub nmc: usize,
    pub maxout: usize,
    pub badfrac: f64,
    pub delmax: f64,
    pub cangle: f64,
    pub prob_max: f64,
    pub use_amp: bool,
    pub qbadfac: f64,
    /// Velocity model files (takeoff mode 1) or none (mode 0).
    pub models: Vec<PathBuf>,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            npolmin: 8,
            max_agap: 90,
            max_pgap: 60,
            dang: 5.0,
            nmc: 1,
            maxout: 500,
            badfrac: 0.1,
            delmax: 120.0,
            cangle: 45.0,
            prob_max: 0.1,
            use_amp: false,
            qbadfac: 0.3,
            models: Vec::new(),
        }
    }
}

impl Control {
    /// The rewrite's parameters, with HASH v1.2's bugs reproduced if
    /// ``legacy``.
    pub fn params(&self, seed: u64, legacy: bool) -> aseis_hash::HashParams {
        aseis_hash::HashParams {
            min_observations: self.npolmin,
            max_azimuthal_gap: self.max_agap as f64,
            max_takeoff_gap: self.max_pgap as f64,
            grid_spacing: self.dang,
            n_trials: self.nmc,
            max_output: self.maxout,
            bad_fraction: self.badfrac,
            max_distance: self.delmax,
            cutoff_angle: self.cangle,
            min_multiple_probability: self.prob_max,
            use_sp_ratios: self.use_amp,
            sp_noise: self.qbadfac,
            seed,
            legacy_hash_v12: legacy,
            ..aseis_hash::HashParams::default()
        }
    }
}

/// One MECH line.
#[derive(Clone, Debug)]
pub struct OracleMech {
    pub event: usize,
    pub imult: usize,
    pub nmult: usize,
    pub strike: f64,
    pub dip: f64,
    pub rake: f64,
    pub var1: f64,
    pub var2: f64,
    pub nppl: usize,
    pub nspr: usize,
    pub mfrac: f64,
    pub mavg: f64,
    pub stdr: f64,
    pub prob: f64,
    pub magap: i64,
    pub mpgap: i64,
    pub nacc: usize,
    pub qual: char,
}

#[derive(Debug, Default)]
pub struct OracleOutput {
    /// Per event (0-based): (observation index, azimuth, takeoff) of used obs.
    pub obs: HashMap<usize, Vec<(usize, f64, f64)>>,
    pub mechs: HashMap<usize, Vec<OracleMech>>,
    pub planes: HashMap<usize, Vec<[f64; 3]>>,
}

static RUN: AtomicUsize = AtomicUsize::new(0);

fn work_dir(tag: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!(
        "hash-oracle-{tag}-{}-{}",
        std::process::id(),
        RUN.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run the oracle on ``events`` in the order ``order`` (indices into
/// ``events``); the output is keyed by the index into ``events``. HASH
/// draws its random numbers from one stream for the whole run, so another
/// order gives each event other random numbers.
pub fn run_oracle_in_order(
    bin: &Path,
    tag: &str,
    events: &[Event],
    c: &Control,
    order: &[usize],
) -> OracleOutput {
    let permuted: Vec<Event> = order.iter().map(|&i| events[i].clone()).collect();
    let out = run_oracle(bin, tag, &permuted, c);
    let key = |j: usize| order[j];
    OracleOutput {
        obs: out.obs.into_iter().map(|(j, v)| (key(j), v)).collect(),
        mechs: out
            .mechs
            .into_iter()
            .map(|(j, mut v)| {
                for m in &mut v {
                    m.event = key(j);
                }
                (key(j), v)
            })
            .collect(),
        planes: out.planes.into_iter().map(|(j, v)| (key(j), v)).collect(),
    }
}

/// Events and control parameters of an oracle run on disk: a control file
/// as ``hash_aseis`` reads it on stdin, whose input and model file names
/// are relative to the control file's directory. The inverse of
/// [`run_oracle`]'s input, for timing the rewrite on the oracle's files.
pub fn read_driver_input(control: &Path) -> (Vec<Event>, Control) {
    let dir = control.parent().unwrap();
    let text = std::fs::read_to_string(control).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let numbers = |line: &str| -> Vec<f64> {
        line.split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect()
    };
    let (p, amp) = (numbers(lines[2]), numbers(lines[3]));
    let models = if lines[4].trim() == "1" {
        let n: usize = lines[5].trim().parse().unwrap();
        (0..n).map(|k| dir.join(lines[6 + k].trim())).collect()
    } else {
        Vec::new()
    };
    let c = Control {
        npolmin: p[0] as usize,
        max_agap: p[1] as i64,
        max_pgap: p[2] as i64,
        dang: p[3],
        nmc: p[4] as usize,
        maxout: p[5] as usize,
        badfrac: p[6],
        delmax: p[7],
        cangle: p[8],
        prob_max: p[9],
        use_amp: amp[0] == 1.0,
        qbadfac: amp[1],
        models,
    };
    let input = std::fs::read_to_string(dir.join(lines[0].trim())).unwrap();
    let mut rows = input.lines().filter(|l| !l.trim().is_empty());
    let mut events = Vec::new();
    while let Some(head) = rows.next() {
        let h = numbers(head);
        let obs = (0..h[1] as usize)
            .map(|_| {
                let v: Vec<&str> = rows.next().unwrap().split_whitespace().collect();
                let f = |i: usize| v[i].parse::<f64>().unwrap();
                let (pol, qual) = (v[5].parse().unwrap(), v[6].parse().unwrap());
                Obs::new(f(0), f(1), f(2), f(3), f(4), pol, qual, f(7))
            })
            .collect();
        events.push(Event::new(h[4], h[6], obs));
    }
    (events, c)
}

/// Run the oracle on ``events``.
pub fn run_oracle(bin: &Path, tag: &str, events: &[Event], c: &Control) -> OracleOutput {
    let dir = work_dir(tag);
    let mut input = String::new();
    for (i, ev) in events.iter().enumerate() {
        input.push_str(&format!(
            "{} {} 34.0 -118.0 {:.4} 0.0 {:.4}\n",
            i + 1,
            ev.obs.len(),
            ev.depth,
            ev.sez
        ));
        for o in &ev.obs {
            input.push_str(&format!(
                "{:.3} {:.3} {:.3} {:.3} {:.4} {} {} {:.5}\n",
                o.azi, o.the, o.sazi, o.sthe, o.dist, o.pol, o.qual, o.spr
            ));
        }
    }
    std::fs::write(dir.join("hash.inp"), input).unwrap();
    let mut control = format!(
        "hash.inp\nhash.out\n{} {} {} {} {} {} {} {} {} {}\n{} {}\n{}\n",
        c.npolmin,
        c.max_agap,
        c.max_pgap,
        c.dang,
        c.nmc,
        c.maxout,
        c.badfrac,
        c.delmax,
        c.cangle,
        c.prob_max,
        u8::from(c.use_amp),
        c.qbadfac,
        u8::from(!c.models.is_empty())
    );
    if !c.models.is_empty() {
        control.push_str(&format!("{}\n", c.models.len()));
        for (k, m) in c.models.iter().enumerate() {
            let name = format!("vz{k}.txt");
            std::fs::copy(m, dir.join(&name)).unwrap();
            control.push_str(&format!("{name}\n"));
        }
    }
    let mut child = Command::new(bin)
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(control.as_bytes())
        .unwrap();
    let status = child.wait().unwrap();
    assert!(status.success(), "oracle failed: {status}");
    let text = std::fs::read_to_string(dir.join("hash.out")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    parse_output(&text)
}

fn parse_output(text: &str) -> OracleOutput {
    let mut out = OracleOutput::default();
    for line in text.lines() {
        let v: Vec<&str> = line.split_whitespace().collect();
        if v.is_empty() {
            continue;
        }
        let f = |i: usize| v[i].parse::<f64>().unwrap();
        let u = |i: usize| v[i].parse::<usize>().unwrap();
        let ev = u(1) - 1;
        match v[0] {
            "OBS" => out.obs.entry(ev).or_default().push((u(2) - 1, f(3), f(4))),
            "PLANE" => out.planes.entry(ev).or_default().push([f(2), f(3), f(4)]),
            "MECH" => out.mechs.entry(ev).or_default().push(OracleMech {
                event: ev,
                imult: u(2),
                nmult: u(3),
                strike: f(4),
                dip: f(5),
                rake: f(6),
                var1: f(7),
                var2: f(8),
                nppl: u(9),
                nspr: u(10),
                mfrac: f(11),
                mavg: f(12),
                stdr: f(13),
                prob: f(14),
                magap: v[15].parse().unwrap(),
                mpgap: v[16].parse().unwrap(),
                nacc: u(17),
                qual: v[18].chars().next().unwrap(),
            }),
            other => panic!("unexpected line {other}"),
        }
    }
    out
}

#[path = "../../src/testutil/columns.rs"]
mod columns;

/// Flat arrays of the same events for [`aseis_hash::focal_mechanisms`].
pub type Flat = columns::Columns;

impl Flat {
    pub fn new(events: &[Event]) -> Self {
        let obs = || events.iter().flat_map(|e| &e.obs);
        let mut offsets = vec![0i64];
        for ev in events {
            offsets.push(offsets[offsets.len() - 1] + ev.obs.len() as i64);
        }
        Flat {
            azimuth: obs().map(|o| o.azi).collect(),
            // The driver takes takeoff angles from the downward vertical.
            takeoff: obs().map(|o| 180.0 - o.the).collect(),
            azimuth_sigma: obs().map(|o| o.sazi).collect(),
            takeoff_sigma: obs().map(|o| o.sthe).collect(),
            distance: obs().map(|o| o.dist).collect(),
            polarity: obs().map(|o| o.pol).collect(),
            impulsive: obs().map(|o| o.qual == 0).collect(),
            sp_ratio: obs().map(|o| o.spr).collect(),
            offsets: Array1::from(offsets),
            depth: events.iter().map(|e| e.depth).collect(),
            depth_sigma: events.iter().map(|e| e.sez).collect(),
        }
    }

    /// Polarity, impulsive flag and S/P ratio of the observations an event
    /// used.
    pub fn used_obs(&self, r: &EventResult) -> (Array1<i64>, Array1<bool>, Array1<f64>) {
        (
            r.used.iter().map(|&i| self.polarity[i]).collect(),
            r.used.iter().map(|&i| self.impulsive[i]).collect(),
            r.used.iter().map(|&i| self.sp_ratio[i]).collect(),
        )
    }
}

/// First-trial azimuths and takeoff angles of an event, the latter in
/// HASH's convention (from the upward vertical) as the search modules and
/// the oracle use them.
pub fn rays_of(r: &EventResult) -> (Array1<f64>, Array1<f64>) {
    (
        Array1::from(r.azimuth.clone()),
        r.takeoff.iter().map(|t| 180.0 - t).collect(),
    )
}

pub fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// Quantile of sorted values (nearest rank below).
pub fn quantile(v: &[f64], q: f64) -> f64 {
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)]
}

pub fn median(v: &[f64]) -> f64 {
    quantile(&sorted(v.to_vec()), 0.5)
}

pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Read a two-column (depth, velocity) model file as MK_TABLE does.
pub fn read_model(path: &Path) -> (Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut z = Vec::new();
    let mut v = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if let (Some(a), Some(b)) = (it.next(), it.next()) {
            z.push(a.parse().unwrap());
            v.push(b.parse().unwrap());
        }
    }
    (z, v)
}

pub const MODELS: [&str; 5] = ["vz.socal", "vz.north", "vz.lab1", "vz.sgm1", "vz.vb1"];

pub fn model_paths() -> Vec<PathBuf> {
    MODELS.iter().map(|m| vendor_dir().join(m)).collect()
}

pub fn tables(paths: &[PathBuf]) -> Vec<TakeoffTable> {
    paths
        .iter()
        .map(|p| {
            let (z, v) = read_model(p);
            TakeoffTable::new(aview1(&z), aview1(&v), &TableGrid::default()).unwrap()
        })
        .collect()
}

/// Rotation angle (degrees) between two mechanisms given as strike, dip,
/// rake.
pub fn rotation(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (n1, s1) = sdr_to_vectors(a[0], a[1], a[2]);
    let (n2, s2) = sdr_to_vectors(b[0], b[1], b[2]);
    aseis_hash::prob::mech_rot(&n1, &s1, &n2, &s2).0
}

/// Do two (strike, dip, rake) describe the same normal and slip (up to a
/// common sign) within ``tol_deg``? Unlike [`rotation`] this does not
/// identify a plane with its auxiliary plane.
pub fn same_plane(a: [f64; 3], b: [f64; 3], tol_deg: f64) -> bool {
    let (n1, s1) = sdr_to_vectors(a[0], a[1], a[2]);
    let (n2, s2) = sdr_to_vectors(b[0], b[1], b[2]);
    let c = tol_deg.to_radians().cos();
    let (dn, ds) = (dot(&n1, &n2), dot(&s1, &s2));
    (dn > c && ds > c) || (dn < -c && ds < -c)
}

/// Fraction of ``a`` with a match in ``b`` and of ``b`` with one in ``a``.
pub fn overlap(a: &[[f64; 3]], b: &[[f64; 3]]) -> (f64, f64) {
    let frac = |x: &[[f64; 3]], y: &[[f64; 3]]| {
        if x.is_empty() {
            return 1.0;
        }
        x.iter()
            .filter(|p| y.iter().any(|q| same_plane(**p, *q, 0.1)))
            .count() as f64
            / x.len() as f64
    };
    (frac(a, b), frac(b, a))
}

/// Synthetic events with given rays: ``n_obs`` stations at random azimuths
/// and takeoff angles, polarities from a random mechanism with a fraction
/// ``flip`` reversed and a fraction ``emergent`` emergent.
pub fn synthetic_given(
    seed: u64,
    n_events: usize,
    n_obs: (usize, usize),
    flip: f64,
    emergent: f64,
    sigma: (f64, f64),
) -> (Vec<Event>, Vec<[f64; 3]>) {
    let mut rng = Rng::new(seed);
    let mut events = Vec::new();
    let mut truth = Vec::new();
    for _ in 0..n_events {
        let sdr = [
            360.0 * rng.uniform(),
            5.0 + 80.0 * rng.uniform(),
            360.0 * rng.uniform() - 180.0,
        ];
        let nobs = n_obs.0 + rng.below(n_obs.1 - n_obs.0 + 1);
        let mut obs = Vec::new();
        for _ in 0..nobs {
            let azi = 360.0 * rng.uniform();
            let the = 20.0 + 140.0 * rng.uniform();
            let mut pol = predicted_polarity(the, azi, sdr);
            if rng.uniform() < flip {
                pol = -pol;
            }
            let qual = u8::from(rng.uniform() < emergent);
            obs.push(Obs::new(
                azi,
                the,
                sigma.0,
                sigma.1,
                10.0 + 90.0 * rng.uniform(),
                pol,
                qual,
                0.0,
            ));
        }
        events.push(Event::new(10.0, 1.0, obs));
        truth.push(sdr);
    }
    (events, truth)
}

/// Fortran ``Fw.d`` read of a fixed-width field: blanks are ignored and a
/// field without a decimal point has ``d`` implied decimals.
fn fortran_real(field: &str, decimals: i32) -> f64 {
    let s: String = field.chars().filter(|c| !c.is_whitespace()).collect();
    if s.is_empty() {
        return 0.0;
    }
    if s.contains('.') {
        s.parse().unwrap()
    } else {
        s.parse::<f64>().unwrap() / 10f64.powi(decimals)
    }
}

fn field(line: &str, from: usize, to: usize) -> &str {
    line.get(from - 1..to.min(line.len())).unwrap_or("")
}

/// Events of ``vendor/hash/north1.phase`` read as hash_driver1 does
/// (station polarity reversals are not applied; both programs see the same
/// polarities). Takeoff angles in the file are from down: HASH uses
/// ``180 - angle``.
pub fn north1_events() -> Vec<Event> {
    let text = std::fs::read_to_string(vendor_dir().join("north1.phase")).unwrap();
    let mut events = Vec::new();
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        if head.trim().is_empty() {
            continue;
        }
        let depth = fortran_real(field(head, 30, 34), 2);
        let sez = fortran_real(field(head, 85, 88), 2);
        let mut obs = Vec::new();
        for line in lines.by_ref() {
            if field(line, 1, 4).trim().is_empty() {
                break;
            }
            let pol = match field(line, 7, 7) {
                "U" | "u" | "+" => 1,
                "D" | "d" | "-" => -1,
                _ => continue,
            };
            let qual: u8 = field(line, 8, 8).trim().parse().unwrap_or(0);
            if qual > 1 {
                continue;
            }
            let dist = fortran_real(field(line, 59, 62), 1);
            let int = |a, b| fortran_real(field(line, a, b), 0);
            let (ith, iaz, isthe, isazi) = (int(63, 65), int(76, 78), int(80, 82), int(84, 86));
            let azi = if iaz < 0.0 { iaz + 360.0 } else { iaz };
            obs.push(Obs::new(
                azi,
                180.0 - ith,
                isazi,
                isthe,
                dist,
                pol,
                qual,
                0.0,
            ));
        }
        events.push(Event::new(depth, if sez == 0.0 { 1.0 } else { sez }, obs));
    }
    events
}

/// Synthetic events for the joint polarity and S/P search: impulsive
/// polarities (a fraction ``flip`` reversed) and S/P ratios with Gaussian
/// noise of ``sp_sigma`` (log10), from a random mechanism.
pub fn synthetic_amp(
    seed: u64,
    n_events: usize,
    n_pol: usize,
    n_sp: usize,
    flip: f64,
    sp_sigma: f64,
) -> (Vec<Event>, Vec<[f64; 3]>) {
    let mut rng = Rng::new(seed);
    let mut events = Vec::new();
    let mut truth = Vec::new();
    for _ in 0..n_events {
        let sdr = [
            360.0 * rng.uniform(),
            5.0 + 80.0 * rng.uniform(),
            360.0 * rng.uniform() - 180.0,
        ];
        let mut obs = Vec::new();
        for k in 0..n_pol + n_sp {
            let azi = 360.0 * rng.uniform();
            let the = 20.0 + 140.0 * rng.uniform();
            let dist = 10.0 + 90.0 * rng.uniform();
            if k < n_pol {
                let mut pol = predicted_polarity(the, azi, sdr);
                if rng.uniform() < flip {
                    pol = -pol;
                }
                obs.push(Obs::new(azi, the, 5.0, 5.0, dist, pol, 0, 0.0));
            } else {
                let spr =
                    (predicted_sp_ratio(the, azi, sdr) + sp_sigma * rng.normal()).clamp(-1.5, 2.5);
                obs.push(Obs::new(azi, the, 5.0, 5.0, dist, 0, 0, spr));
            }
        }
        events.push(Event::new(10.0, 1.0, obs));
        truth.push(sdr);
    }
    (events, truth)
}
