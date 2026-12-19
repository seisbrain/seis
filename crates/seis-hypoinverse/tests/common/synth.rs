//! Synthetic networks and events written in the Hypoinverse file formats
//! (with the crate's writers), located by both the Rust port and (when
//! available) the original program.

use super::{Diffs, RunView, compare, oracle_binary};
use ndarray::{Array1, Array2};
use seis_core::rng::Rng;
use seis_hypoinverse::formats::{
    ArchiveEvent, ArchiveHeader, ArchivePhase, ArchiveReading, ArchiveTerminator, Dataset,
    DelayRecord, Letters, StationRecord, TrialSource, build_dataset, read_archive, read_delays,
    read_stations, write_archive, write_crt, write_delays, write_stations,
};
use seis_hypoinverse::{
    Config, CrustModel, Locations, Remark, SModel, Status, TableGrid, TravelTimeTable,
    VelocityModel, locate,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Round a coordinate to 0.01 minute, the precision Hypoinverse stores.
pub fn quantize(deg: f64) -> f64 {
    (deg * 6000.0).round() / 6000.0
}

pub struct SynthStation {
    pub name: String,
    pub latitude: f64,
    pub longitude: f64,
    pub elevation: f64,
    pub delay: f64,
}

fn station_records(stations: &[SynthStation]) -> Vec<StationRecord> {
    stations
        .iter()
        .map(|s| StationRecord {
            station: s.name.clone(),
            network: "XX".into(),
            component1: String::new(),
            channel: "HHZ".into(),
            location: "--".into(),
            latitude: s.latitude,
            longitude: s.longitude,
            elevation: s.elevation,
            weight: 1.0,
        })
        .collect()
}

fn delay_records(stations: &[SynthStation]) -> Vec<DelayRecord> {
    stations
        .iter()
        .map(|s| DelayRecord {
            station: s.name.clone(),
            network: "XX".into(),
            delay: s.delay,
        })
        .collect()
}

#[derive(Clone)]
pub struct SynthPick {
    pub station: usize,
    pub p: Option<(f64, i64)>,
    pub s: Option<(f64, i64)>,
}

/// How an event's trial is given in the phase file.
#[derive(Clone, Copy, PartialEq)]
pub enum SynthTrial {
    /// Nothing (blank terminator).
    None,
    /// Terminator: fix code and trial depth only.
    Depth(char, f64),
    /// Terminator: fix code, origin time, epicenter and depth.
    Full(char, f64, f64, f64, f64),
    /// Header: trial origin time, epicenter and depth.
    Header(f64, f64, f64, f64),
}

#[derive(Clone)]
pub struct SynthEvent {
    pub origin_time: f64,
    pub latitude: f64,
    pub longitude: f64,
    pub depth: f64,
    pub picks: Vec<SynthPick>,
    pub trial: SynthTrial,
}

/// Start of the minute (epoch s) of `t`, rounded to 0.01 s.
fn minute_of(t: f64) -> f64 {
    ((t * 100.0).round() / 6000.0).floor() * 60.0
}

fn header(t: f64, lat: f64, lon: f64, depth: f64, id: i64) -> ArchiveHeader {
    let minute = minute_of(t);
    ArchiveHeader {
        minute,
        seconds: t - minute,
        latitude: lat,
        longitude: lon,
        depth,
        n_weighted: 0,
        gap: 0.0,
        min_distance: 0.0,
        rms: 0.0,
        error_axes: [(0.0, 0.0, 0.0); 3],
        remark: ' ',
        n_s_weighted: 0,
        erh: 0.0,
        erz: 0.0,
        n_valid: 0,
        crust_model: String::new(),
        event_id: id,
        datum: 0.0,
        geoid_depth: 0.0,
    }
}

fn reading(remark: &str, (time, code): (f64, i64)) -> ArchiveReading {
    ArchiveReading {
        remark: remark.into(),
        weight_code: code,
        time,
        residual: 0.0,
        weight: 0.0,
        delay: 0.0,
        importance: 0.0,
    }
}

fn terminator(fix: char, t: f64, lat: f64, lon: f64, depth: f64, id: i64) -> ArchiveTerminator {
    let minute = minute_of(t);
    let of_day = (minute.rem_euclid(86_400.0) / 60.0) as i64;
    ArchiveTerminator {
        hour: of_day / 60,
        minute: of_day % 60,
        seconds: t - minute,
        latitude: lat,
        longitude: lon,
        depth,
        fix,
        event_id: id,
    }
}

/// The phase file events of a list of synthetic events.
pub fn archive_events(stations: &[SynthStation], events: &[SynthEvent]) -> Vec<ArchiveEvent> {
    let mut out = Vec::new();
    for (k, ev) in events.iter().enumerate() {
        let id = k as i64 + 1;
        let first = ev
            .picks
            .iter()
            .flat_map(|p| p.p.iter().chain(p.s.iter()).map(|x| x.0))
            .fold(f64::INFINITY, f64::min);
        let header = match ev.trial {
            SynthTrial::Header(t, lat, lon, z) => header(t, lat, lon, z, id),
            _ => header(first, 0.0, 0.0, 0.0, id),
        };
        let phases = ev
            .picks
            .iter()
            .map(|p| ArchivePhase {
                line: 0,
                station: stations[p.station].name.clone(),
                network: "XX".into(),
                component1: String::new(),
                channel: "HHZ".into(),
                location: "--".into(),
                minute: minute_of(p.p.or(p.s).unwrap().0),
                p: p.p.map(|x| reading(" P", x)),
                s: p.s.map(|x| reading(" S", x)),
                distance: 0.0,
                takeoff: 0.0,
                azimuth: 0.0,
            })
            .collect();
        let terminator = match ev.trial {
            SynthTrial::Depth(fix, z) => Some(ArchiveTerminator {
                hour: 0,
                minute: 0,
                seconds: 0.0,
                latitude: 0.0,
                longitude: 0.0,
                depth: z,
                fix,
                event_id: id,
            }),
            SynthTrial::Full(fix, t, lat, lon, z) => Some(terminator(fix, t, lat, lon, z, id)),
            _ => None,
        };
        out.push(ArchiveEvent {
            header,
            phases,
            terminator,
        });
    }
    out
}

/// Options of a synthetic data set.
pub struct SynthSpec {
    pub seed: u64,
    pub n_stations: usize,
    pub n_events: usize,
    /// Radius of the network (km).
    pub radius: f64,
    /// Depth range of the events (km, model depth).
    pub depth: (f64, f64),
    /// Range of station elevations (m).
    pub elevation: (f64, f64),
    /// Fraction of stations with an S pick.
    pub s_fraction: f64,
    /// Fraction of picks with a 0.5-1.5 s error.
    pub outliers: f64,
    /// Station delays drawn from +-`delays` s.
    pub delays: f64,
}

/// The data set of most cases: 25 stations within 50 km at 0-1200 m,
/// events at 1-20 km, S picks at 40 % of the stations and 3 % outliers.
pub fn spec(seed: u64, n_events: usize) -> SynthSpec {
    SynthSpec {
        seed,
        n_stations: 25,
        n_events,
        radius: 50.0,
        depth: (1.0, 20.0),
        elevation: (0.0, 1200.0),
        s_fraction: 0.4,
        outliers: 0.03,
        delays: 0.0,
    }
}

/// The CRT case: a travel-time table file of the gradient 4.5 + 0.08 z
/// km/s, its model with a P/S ratio of 1.75, and the data set (events at
/// 0.5-25 km).
pub fn crt(n_events: usize) -> (String, CrustModel, SynthSpec) {
    let text = gradient_table_file(4.5, 0.08, 0.1);
    let table = seis_hypoinverse::formats::read_crt(&text).unwrap();
    let model = CrustModel::with_ratio(VelocityModel::Table(table), 1.75);
    let sp = SynthSpec {
        depth: (0.5, 25.0),
        ..spec(9, n_events)
    };
    (text, model, sp)
}

/// The independent layered P and S models of [`layered_texts`] (SAL).
pub fn sal_model() -> CrustModel {
    let (p, s) = layered_texts();
    let layered =
        |text: &str| VelocityModel::Layered(seis_hypoinverse::formats::read_crh(text).unwrap().1);
    CrustModel::with_s_model(layered(&p), layered(&s))
}

pub struct Synth {
    pub stations: Vec<SynthStation>,
    pub events: Vec<SynthEvent>,
}

/// A synthetic data set in the original's file formats, written with this
/// crate's writers, and what this crate reads from them.
pub struct Inputs {
    pub stations: String,
    pub delays: String,
    pub phases: String,
    pub input: Vec<ArchiveEvent>,
    pub data: Dataset,
}

impl Synth {
    /// Write the station file, the delay file (read only `with_delays`) and
    /// the phase file, and read them back into a [`Dataset`].
    pub fn inputs(&self, with_delays: bool, trial_source: TrialSource) -> Inputs {
        let stations = write_stations(&station_records(&self.stations)).unwrap();
        let delays = write_delays(&delay_records(&self.stations)).unwrap();
        let phases = write_archive(&archive_events(&self.stations, &self.events)).unwrap();
        let delay_records = if with_delays {
            read_delays(&delays).unwrap()
        } else {
            Vec::new()
        };
        let input = read_archive(&phases).unwrap();
        assert_eq!(input.len(), self.events.len());
        let data = build_dataset(
            &read_stations(&stations).unwrap(),
            &delay_records,
            &input,
            Letters::default(),
            trial_source,
        )
        .unwrap();
        Inputs {
            stations,
            delays,
            phases,
            input,
            data,
        }
    }
}

/// Locate a data set with `config` in the default or the legacy mode.
pub fn locate_data(config: &Config, legacy: bool, model: &CrustModel, data: &Dataset) -> Locations {
    let config = Config {
        legacy_hypoinverse141: legacy,
        ..config.clone()
    };
    locate(
        &config,
        model,
        &data.stations(),
        &data.picks(),
        Some(&data.trials()),
    )
    .unwrap()
}

pub const LAT0: f64 = 38.5;
pub const LON0: f64 = -122.5;

/// The point `north` and `east` km from (`lat`, `lon`).
pub fn offset(lat: f64, lon: f64, north: f64, east: f64) -> (f64, f64) {
    (
        lat + north / 111.19,
        lon + east / (111.19 * lat.to_radians().cos()),
    )
}

fn weight_code(rng: &mut Rng) -> i64 {
    let u = rng.uniform();
    match u {
        u if u < 0.5 => 0,
        u if u < 0.75 => 1,
        u if u < 0.88 => 2,
        u if u < 0.96 => 3,
        _ => 4,
    }
}

/// Travel time of a P (or, with `s`, an S) wave without station delays.
pub fn travel_time(model: &CrustModel, s: bool, dist: f64, depth: f64, elev: f64) -> Option<f64> {
    Some(match (&model.s, s) {
        (_, false) => model.p.ray(dist, depth, elev)?.time,
        (SModel::Ratio { vp_vs, offset }, true) => {
            model.p.ray(dist, depth, elev)?.time * vp_vs + offset
        }
        (SModel::Model(m), true) => m.ray(dist, depth, elev)?.time,
    })
}

/// The layered P model of [`layered_texts`].
pub fn layered_p() -> seis_hypoinverse::VelocityModel {
    let (p, _) = layered_texts();
    seis_hypoinverse::VelocityModel::Layered(seis_hypoinverse::formats::read_crh(&p).unwrap().1)
}

/// Generate stations and events with travel times from `model`.
pub fn generate(spec: &SynthSpec, model: &CrustModel) -> Synth {
    let mut rng = Rng::for_stream(spec.seed, 0);
    let stations: Vec<SynthStation> = (0..spec.n_stations)
        .map(|j| {
            let r = spec.radius * rng.uniform().sqrt();
            let a = rng.uniform() * std::f64::consts::TAU;
            let (lat, lon) = offset(LAT0, LON0, r * a.cos(), r * a.sin());
            SynthStation {
                name: format!("S{j:03}"),
                latitude: quantize(lat),
                longitude: quantize(lon),
                elevation: (spec.elevation.0
                    + (spec.elevation.1 - spec.elevation.0) * rng.uniform())
                .round(),
                delay: ((rng.uniform() * 2.0 - 1.0) * spec.delays * 100.0).round() / 100.0,
            }
        })
        .collect();
    let mut events = Vec::new();
    for k in 0..spec.n_events {
        let mut rng = Rng::for_stream(spec.seed, 1 + k as u64);
        let r = 0.7 * spec.radius * rng.uniform().sqrt();
        let a = rng.uniform() * std::f64::consts::TAU;
        let (lat, lon) = offset(LAT0, LON0, r * a.cos(), r * a.sin());
        let depth = spec.depth.0 + (spec.depth.1 - spec.depth.0) * rng.uniform();
        let origin_time = 1_592_222_400.0 + 900.0 * k as f64 + 10.0 + 30.0 * rng.uniform();
        let mut picks = Vec::new();
        for (j, s) in stations.iter().enumerate() {
            if rng.uniform() < 0.15 {
                continue;
            }
            let (dist, _) = seis_hypoinverse::distance_azimuth(lat, lon, s.latitude, s.longitude);
            let arrival = |phase_s: bool, rng: &mut Rng| -> Option<(f64, i64)> {
                let tt = travel_time(model, phase_s, dist, depth, s.elevation)?;
                let delay = match (&model.s, phase_s) {
                    (SModel::Ratio { vp_vs, .. }, true) => vp_vs * s.delay,
                    _ => s.delay,
                };
                let code = weight_code(rng);
                let mut err = 0.02 * (1.0 + code.min(3) as f64) * rng.normal();
                if rng.uniform() < spec.outliers {
                    err += (0.5 + rng.uniform()) * if rng.uniform() < 0.5 { -1.0 } else { 1.0 };
                }
                let t = origin_time + tt + delay + err;
                Some(((t * 100.0).round() / 100.0, code))
            };
            let p = arrival(false, &mut rng);
            let s = if rng.uniform() < spec.s_fraction {
                arrival(true, &mut rng)
            } else {
                None
            };
            // Keep S on the P line only within the seconds field range.
            let s = s.filter(|st| p.is_none_or(|pt| st.0 - minute_of(pt.0) < 999.99));
            if p.is_some() || s.is_some() {
                picks.push(SynthPick { station: j, p, s });
            }
        }
        events.push(SynthEvent {
            origin_time,
            latitude: lat,
            longitude: lon,
            depth,
            picks,
            trial: SynthTrial::None,
        });
    }
    Synth { stations, events }
}

/// A synthetic location case.
pub struct Case {
    pub name: String,
    /// Model and other commands for the command file.
    pub commands: Vec<String>,
    /// Extra files (name, content), e.g. crust model files.
    pub files: Vec<(String, String)>,
    pub trial_source: TrialSource,
    pub config: Config,
    pub model: CrustModel,
    pub synth: Synth,
    pub with_delays: bool,
}

pub struct CaseRun {
    pub data: Dataset,
    pub input: Vec<ArchiveEvent>,
    /// Rust runs with `legacy_hypoinverse141` off and on.
    pub rust: Locations,
    pub legacy: Locations,
    /// Oracle archive events by event ID (None without `SEIS_BIN_DIR`).
    pub oracle: Option<Vec<Option<ArchiveEvent>>>,
}

impl CaseRun {
    pub fn view<'a>(&'a self, model: &'a CrustModel, legacy: bool) -> RunView<'a> {
        RunView {
            model,
            legacy,
            data: &self.data,
            input: &self.input,
            out: if legacy { &self.legacy } else { &self.rust },
        }
    }
}

pub fn case_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("hypoinverse")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run `hyp2000` in `dir` on command file `cmd`.
pub fn run_oracle(bin: &Path, dir: &Path, cmd: &str) {
    use std::io::Write;
    let mut child = Command::new(bin)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(format!("@{cmd}\nLOC\nSTO\n").as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    std::fs::write(dir.join("stdout.txt"), &out.stdout).unwrap();
}

impl Case {
    pub fn run(&self) -> CaseRun {
        let dir = case_dir(&self.name);
        let inputs = self.synth.inputs(self.with_delays, self.trial_source);
        std::fs::write(dir.join("syn.sta"), &inputs.stations).unwrap();
        std::fs::write(dir.join("syn.del"), &inputs.delays).unwrap();
        std::fs::write(dir.join("syn.phs"), &inputs.phases).unwrap();
        for (name, text) in &self.files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        let c = &self.config;
        let h71 = if self.trial_source == TrialSource::Header {
            3
        } else {
            1
        };
        let mut cmd = vec![
            "200 T 1900 0".to_string(),
            "LET 5 2 3 2 2".into(),
            format!("H71 1 {h71} 3"),
            "STA 'syn.sta'".into(),
        ];
        cmd.extend(self.commands.iter().cloned());
        if self.with_delays {
            cmd.push("DEL 1 'syn.del'".into());
        }
        cmd.extend([
            format!(
                "ZTR {:.2} {}",
                c.trial_depths[0],
                if c.fix_depth { 'T' } else { 'F' }
            ),
            format!("MIN {}", c.min_stations),
            format!("ERR {:.3}", c.reading_error),
            "ERF T".into(),
            "REP F F".into(),
            "TOP F".into(),
            "LST 0 0 0".into(),
            "KPR 2".into(),
            "COP 3".into(),
            "CAR 1".into(),
            "PHS 'syn.phs'".into(),
            "PRT 'syn.prt'".into(),
            "SUM 'syn.sum'".into(),
            "ARC 'syn.arc'".into(),
        ]);
        std::fs::write(dir.join("syn.hyp"), cmd.join("\n") + "\n").unwrap();

        // The Rust run reads the same files.
        let Inputs { input, data, .. } = inputs;
        let rust = locate_data(&self.config, false, &self.model, &data);
        let legacy = locate_data(&self.config, true, &self.model, &data);

        let oracle = oracle_binary().map(|bin| {
            let _ = std::fs::remove_file(dir.join("syn.arc"));
            run_oracle(&bin, &dir, "syn.hyp");
            let arc = std::fs::read_to_string(dir.join("syn.arc")).unwrap_or_default();
            let events = read_archive(&arc).unwrap();
            let mut by_id: Vec<Option<ArchiveEvent>> = vec![None; input.len()];
            for ev in events {
                let id = ev.header.event_id as usize;
                assert!((1..=input.len()).contains(&id), "unexpected event id {id}");
                by_id[id - 1] = Some(ev);
            }
            by_id
        });
        CaseRun {
            data,
            input,
            rust,
            legacy,
            oracle,
        }
    }
}

/// Tolerances of a differential comparison.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub horizontal: f64,
    pub depth: f64,
    pub datum: f64,
    pub origin_time: f64,
    pub rms: f64,
    pub erh: f64,
    pub erz: f64,
    pub n_weighted: i64,
    pub gap: f64,
    pub min_distance: f64,
    pub axis_length: f64,
    pub axis_direction: f64,
    pub residual: f64,
    pub weight: f64,
    pub distance: f64,
    pub takeoff: f64,
    pub azimuth: f64,
    pub delay: f64,
}

impl Default for Tolerance {
    /// See the justification in `PORTING.md` ("Differential tests").
    fn default() -> Self {
        Self {
            horizontal: 0.1,
            depth: 0.1,
            datum: 0.5,
            origin_time: 0.015,
            rms: 0.006,
            erh: 0.015,
            erz: 0.015,
            n_weighted: 2,
            gap: 2.0,
            min_distance: 0.6,
            axis_length: 0.015,
            axis_direction: 3.0,
            residual: 0.025,
            weight: 0.04,
            distance: 0.1,
            takeoff: 2.0,
            azimuth: 2.0,
            delay: 0.006,
        }
    }
}

impl Tolerance {
    /// Tolerances of the legacy mode, which reproduces the original's
    /// truncations and roundings (see `PORTING.md`).
    pub fn legacy() -> Self {
        Self {
            horizontal: 0.05,
            depth: 0.1,
            datum: 0.0,
            origin_time: 0.01,
            rms: 0.006,
            n_weighted: 1,
            gap: 1.0,
            residual: 0.03,
            weight: 0.02,
            ..Self::default()
        }
    }
}

/// Violations of `tol` in `d` (empty if within tolerance). Error sizes may
/// also differ by 3 % of their size, and are not compared in events with a
/// branch flip.
pub fn violations(d: &Diffs, tol: &Tolerance, h: &ArchiveHeader) -> Vec<String> {
    let mut v = Vec::new();
    let mut check = |name: &str, x: f64, t: f64| {
        // NaN differences are violations too.
        if x.partial_cmp(&t).is_none_or(|o| o.is_gt()) {
            v.push(format!("{name}: {x:.4} > {t}"));
        }
    };
    let largest = h.error_axes.iter().map(|a| a.2).fold(0.0, f64::max);
    check("horizontal", d.horizontal, tol.horizontal);
    check("depth", d.depth, tol.depth);
    // Both depths are written to 0.01 km.
    check(
        "geoid_depth",
        d.geoid_depth,
        tol.depth + 0.005 + tol.datum / 1000.0,
    );
    check("datum", d.datum, tol.datum);
    check("origin_time", d.origin_time, tol.origin_time);
    check("rms", d.rms, tol.rms);
    // A ray on the other branch has another depth derivative, which
    // changes the error ellipsoid.
    if d.branch_flips == 0 {
        check("erh", d.erh, tol.erh + 0.03 * h.erh);
        check("erz", d.erz, tol.erz + 0.03 * h.erz);
        check(
            "axis_length",
            d.axis_length,
            tol.axis_length + 0.03 * largest,
        );
        check("axis_direction", d.axis_direction, tol.axis_direction);
    }
    check("n_weighted", d.n_weighted as f64, tol.n_weighted as f64);
    check("n_s_weighted", d.n_s_weighted as f64, tol.n_weighted as f64);
    check("gap", d.gap, tol.gap);
    check("min_distance", d.min_distance, tol.min_distance);
    check("residual", d.residual, tol.residual);
    check("weight", d.weight, tol.weight);
    check("distance", d.distance, tol.distance);
    check("takeoff", d.takeoff, tol.takeoff);
    check("azimuth", d.azimuth, tol.azimuth);
    check("delay", d.delay, tol.delay);
    check("unmatched picks", d.unmatched as f64, 0.0);
    if d.remark {
        v.push("remark differs".into());
    }
    if d.axis_convention {
        v.push("error axis azimuth or dip out of range".into());
    }
    v
}

/// Summary of a differential case.
#[derive(Debug, Default)]
pub struct Summary {
    /// Events located by both programs.
    pub compared: usize,
    /// Events within the tight tolerances.
    pub matched: usize,
    /// Events outside the tight tolerances that [`diverged_within`] accepts.
    pub diverged: Vec<String>,
    /// Events outside both bounds that a [`Cause`] explains.
    pub explained: Vec<(Cause, String)>,
    /// Events (from 1) that meet [`trial_on_top`], whatever their bounds.
    pub trial_on_top: Vec<usize>,
    /// Other events outside both bounds, and events located by only one
    /// program.
    pub failures: Vec<String>,
    /// Largest differences over the matched events.
    pub max: Diffs,
    /// Picks compared and branch flips over all compared events.
    pub n_picks: usize,
    pub branch_flips: usize,
}

/// Largest epicenter (km), depth (km) and origin time (s) differences of
/// a diverged event that is the same solution ([`diverged_within`]).
pub const NEAR: (f64, f64, f64) = (1.5, 2.0, 0.1);
/// Largest epicenter and depth differences (km) of a better solution.
pub const BETTER: (f64, f64) = (3.0, 5.0);

/// Whether an event outside the tight tolerances is still the same
/// solution. Discrete decisions (moving back after an RMS increase, the
/// convergence test, the ray branch near a crossover or a layer top, a
/// singular value near the cutoff) can go either way between single and
/// double precision, and events that oscillate between iterations stop at
/// a random point of the cycle. Both solutions must then be points of the
/// same poorly resolved minimum: within [`NEAR`], with the same remark, an
/// RMS at most 20 % worse, and error sizes within 40 % (unless a ray left
/// on the other branch, which changes its depth derivative). A Rust
/// solution with a lower RMS may lie up to [`BETTER`] away, with another
/// remark, if it is no farther from the synthetic `truth` (latitude,
/// longitude, depth) than the original's. Either way the network geometry
/// must agree: the number of weighted readings within 3, the gap within 15
/// degrees and the closest distance up to the epicenter shift.
pub fn diverged_within(
    d: &Diffs,
    tol: &Tolerance,
    h: &ArchiveHeader,
    loc: &seis_hypoinverse::Location,
    truth: (f64, f64, f64),
) -> bool {
    let better = loc.rms < h.rms - tol.rms
        && miss(truth, loc.latitude, loc.longitude, loc.model_depth)
            <= miss(truth, h.latitude, h.longitude, h.depth) + tol.horizontal
        && d.horizontal <= BETTER.0
        && d.depth <= BETTER.1;
    let near = d.horizontal <= NEAR.0
        && d.depth <= NEAR.1
        && d.origin_time <= NEAR.2
        && loc.rms <= 1.2 * h.rms + tol.rms
        && !d.remark;
    let errors = d.branch_flips > 0
        || (d.erh <= tol.erh + 0.4 * h.erh.max(loc.erh)
            && d.erz <= tol.erz + 0.4 * h.erz.max(loc.erz));
    (better || (near && errors)) && same_geometry(d, tol)
}

/// Distance (km) from the synthetic truth (latitude, longitude, depth) to
/// a hypocenter.
fn miss(truth: (f64, f64, f64), lat: f64, lon: f64, z: f64) -> f64 {
    let (km, _) = seis_hypoinverse::distance_azimuth(lat, lon, truth.0, truth.1);
    km.hypot(z - truth.2)
}

/// The network geometry of two solutions agrees: the numbers of weighted
/// readings within 3, the gap within 15 degrees, the closest distance up
/// to the epicenter shift, no reading weighted by Rust only, and error
/// axes in range.
fn same_geometry(d: &Diffs, tol: &Tolerance) -> bool {
    d.gap <= 15.0
        && d.min_distance <= tol.min_distance + d.horizontal
        && d.n_weighted <= 3
        && d.n_s_weighted <= 3
        && d.unmatched == 0
        && !d.axis_convention
}

/// The causes of the events outside both bounds of [`diverged_within`]
/// that PORTING.md ("Large cases") explains. Each is a predicate on the
/// two solutions: the event must show the cause, have finite outputs and
/// differ only in the way the cause predicts. Any other event outside both
/// bounds fails its case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cause {
    /// The original's azimuth is 0 for a station due south (`hyloc.for`
    /// line 102): only that reading's azimuth and the gap differ, and the
    /// gap of the Rust azimuths with that azimuth set to 0 is the
    /// original's.
    DueSouth,
    /// A reading's weight lies on the other side of the 0.1 threshold of
    /// the gap: only the gap differs, and the gap of the Rust azimuths of
    /// the readings the original weights at least 0.1 is the original's.
    WeightThreshold,
    /// One program stops adjusting the depth (remark `-`, a singular
    /// value below `EIGTOL`) at a layer top, with a large ERZ; the other
    /// does not, and the epicenters are within [`BETTER`].
    LayerTop,
    /// The original never leaves a trial depth that is a layer top, where
    /// it takes rays for horizontal that are not, and default-mode Rust
    /// finds the better minimum ([`trial_on_top`]).
    TrialOnTop,
    /// Both programs stop at points of a minimum that is flat in depth (a
    /// small singular value): the same remark and RMS, depths within the
    /// ERZ, otherwise within [`NEAR`], with only the error sizes more than
    /// 40 % apart.
    PoorDepth,
    /// Rust stops at a non-minimum (the RMS-change test, or the end of an
    /// oscillation) where the original goes on to a lower RMS: the
    /// converse of the better-minimum rule of [`diverged_within`].
    EarlyStop,
}

/// Whether the Rust outputs of event `e` are finite: the hypocenter,
/// statistics, errors and singular values, and every column of the picks
/// that either program weights.
fn finite(
    view: &RunView,
    e: usize,
    pairs: &[(usize, Option<(&ArchivePhase, &ArchiveReading)>)],
) -> bool {
    let loc = view.out.event(e);
    let event = [
        loc.origin_time,
        loc.latitude,
        loc.longitude,
        loc.depth,
        loc.model_depth,
        loc.rms,
        loc.erh,
        loc.erz,
        loc.gap,
        loc.min_distance,
    ]
    .into_iter()
    .chain(loc.singular_values)
    .chain(
        loc.error_axes
            .iter()
            .flat_map(|a| [a.length, a.azimuth, a.dip]),
    )
    .all(f64::is_finite);
    let o = view.out;
    event
        && pairs.iter().all(|&(i, pair)| {
            let weighted = o.pick_weight[i] >= 0.1 || pair.is_some_and(|(_, r)| r.weight >= 0.1);
            !weighted
                || [
                    o.pick_residual[i],
                    o.pick_weight[i],
                    o.pick_distance[i],
                    o.pick_azimuth[i],
                    o.pick_takeoff[i],
                    o.pick_delay[i],
                ]
                .into_iter()
                .all(f64::is_finite)
        })
}

/// Largest azimuthal gap (degrees) of a set of azimuths, by the pairwise
/// loop of `hylst.for`.
fn gap_of(az: &[f64]) -> f64 {
    let mut gap: f64 = 0.0;
    for (i, a) in az.iter().enumerate() {
        let mut mingap: f64 = 360.0;
        for (k, b) in az.iter().enumerate() {
            if k != i {
                let mut g = a - b;
                if g <= 0.0 {
                    g += 360.0;
                }
                mingap = mingap.min(g);
            }
        }
        gap = gap.max(mingap);
    }
    gap
}

/// Depths (km below the model top) of the layer tops below the surface of
/// the layered models of `model`.
fn layer_tops(model: &CrustModel) -> Vec<f64> {
    let mut tops = Vec::new();
    for m in [
        Some(model.p.as_ref()),
        match &model.s {
            SModel::Model(m) => Some(m.as_ref()),
            _ => None,
        },
    ]
    .into_iter()
    .flatten()
    {
        if let VelocityModel::Layered(l) = m {
            tops.extend(l.top().iter().copied().filter(|&t| t > 0.0));
        }
    }
    tops
}

/// Depth window (km) around a layer top in which [`Cause::LayerTop`]
/// finds a trapped depth: the depth steps that cross the top stop up to
/// 0.56 km from it in the large cases.
const TRAP_KM: f64 = 0.75;

/// Largest smallest singular value of a Rust solution whose depth
/// [`Cause::PoorDepth`] finds poorly resolved (0.02-0.11 in the large
/// cases; well-resolved solutions have 0.2-0.4).
const POOR_SINGULAR: f64 = 0.15;

/// Whether the original is trapped at the trial depth of event `e` where
/// default-mode Rust is not ([`Cause::TrialOnTop`]): the trial depth is
/// exactly a layer top of the case's model, the original's depth (to the
/// archive's 0.01 km) is still the trial depth, with remark `-`, and the
/// `legacy` run agrees with the original within the legacy tolerances. The
/// run of `view` converged with a lower RMS, is no farther from the `truth`
/// in space and origin time, and has the original's station delays and depth
/// datum, which do not depend on the depth.
pub fn trial_on_top(
    view: &RunView,
    legacy: &RunView,
    e: usize,
    arc: &ArchiveEvent,
    tol: &Tolerance,
    truth: &SynthEvent,
) -> bool {
    let loc = view.out.event(e);
    let h = &arc.header;
    let trapped = !view.legacy
        && legacy.legacy
        && layer_tops(view.model).contains(&loc.trial_depth)
        && (h.depth - loc.trial_depth).abs() < 0.005
        && h.remark == '-'
        && violations(&compare(legacy, e, arc), &Tolerance::legacy(), h).is_empty();
    if !trapped {
        return false;
    }
    let d = compare(view, e, arc);
    let place = (truth.latitude, truth.longitude, truth.depth);
    let late = |t: f64| (t - truth.origin_time).abs();
    loc.remark == Remark::None
        && loc.rms < h.rms - tol.rms
        && miss(place, loc.latitude, loc.longitude, loc.model_depth)
            <= miss(place, h.latitude, h.longitude, h.depth)
        && late(loc.origin_time) <= late(h.minute + h.seconds)
        && d.delay <= tol.delay
        && d.datum <= tol.datum
}

/// The cause of an event outside both bounds, if one of [`Cause`]
/// explains it. `legacy` is the legacy-mode run of the same data.
pub fn explain(
    view: &RunView,
    legacy: &RunView,
    e: usize,
    arc: &ArchiveEvent,
    d: &Diffs,
    tol: &Tolerance,
    event: &SynthEvent,
) -> Option<Cause> {
    let truth = (event.latitude, event.longitude, event.depth);
    let pairs = super::readings(view, e, arc);
    if !finite(view, e, &pairs) {
        return None;
    }
    let loc = view.out.event(e);
    let h = &arc.header;
    let o = view.out;

    // Rust's gap and closest distance are those of its weighted readings.
    let rust_weighted: Vec<usize> = pairs
        .iter()
        .map(|&(i, _)| i)
        .filter(|&i| o.pick_weight[i] >= 0.1)
        .collect();
    let rust_az: Vec<f64> = rust_weighted.iter().map(|&i| o.pick_azimuth[i]).collect();
    let rust_min = rust_weighted
        .iter()
        .map(|&i| o.pick_distance[i])
        .fold(f64::INFINITY, f64::min);
    if (gap_of(&rust_az) - loc.gap).abs() > 1e-9 || rust_min != loc.min_distance {
        return None;
    }

    // A reading the original places due south of its epicenter has its
    // azimuth 0 there; Rust's epicenter may lie up to the epicenter
    // tolerance to the side.
    let due_south = |i: usize, line: &ArchivePhase| {
        let j = view.data.pick_station[i] as usize;
        let (dist, az) = seis_hypoinverse::distance_azimuth(
            loc.latitude,
            loc.longitude,
            view.data.latitude[j],
            view.data.longitude[j],
        );
        let az = az.to_radians();
        line.azimuth == 0.0 && az.cos() < 0.0 && dist * az.sin().abs() <= tol.horizontal
    };
    // The original's weighted readings, with Rust's azimuths (0 for a
    // reading due south) and distances, predict the original's gap and
    // closest distance.
    let (mut south, mut crossing, mut azimuths_differ) = (false, false, false);
    let (mut predicted_az, mut predicted_min) = (Vec::new(), f64::INFINITY);
    for &(i, pair) in &pairs {
        let Some((line, r)) = pair else { continue };
        let w = o.pick_weight[i];
        let s = due_south(i, line);
        south |= s && (w >= 0.1 || r.weight >= 0.1);
        azimuths_differ |= super::angle_diff(o.pick_azimuth[i], line.azimuth) > tol.azimuth && !s;
        crossing |= (w >= 0.1) != (r.weight >= 0.1);
        if r.weight >= 0.1 {
            predicted_az.push(if s { 0.0 } else { o.pick_azimuth[i] });
            predicted_min = predicted_min.min(o.pick_distance[i]);
        }
    }
    let predicted_gap = gap_of(&predicted_az);

    // Gap-only causes: apart from the gap and the azimuths of readings due
    // south, everything is within the tight tolerances.
    let gap_only = Diffs {
        gap: 0.0,
        azimuth: 0.0,
        ..d.clone()
    };
    if violations(&gap_only, tol, h).is_empty() {
        if azimuths_differ || (predicted_gap - h.gap).abs() > tol.gap {
            return None;
        }
        return if south {
            Some(Cause::DueSouth)
        } else if crossing {
            Some(Cause::WeightThreshold)
        } else {
            None
        };
    }

    // The other causes move the hypocenter, which may change the weights
    // of readings on the residual taper and with them the gap and the
    // closest distance; the original's weighted readings must predict
    // them.
    let geometry = d.n_weighted <= 3
        && d.n_s_weighted <= 3
        && d.unmatched == 0
        && !d.axis_convention
        && (predicted_gap - h.gap).abs() <= 15.0
        && (predicted_min - h.min_distance).abs() <= tol.min_distance + d.horizontal;
    if !geometry {
        return None;
    }
    let tops = layer_tops(view.model);
    let at_top = |z: f64| tops.iter().any(|t| (z - t).abs() <= TRAP_KM);
    let rust_fixed = loc.remark == Remark::DepthFixed;
    if rust_fixed != (h.remark == '-') {
        let (z, erz, other_erz, other_free) = if rust_fixed {
            (loc.model_depth, loc.erz, h.erz, h.remark == ' ')
        } else {
            (h.depth, h.erz, loc.erz, loc.remark == Remark::None)
        };
        let trapped = at_top(z) && erz > other_erz && other_free;
        if trapped && d.horizontal <= BETTER.0 && d.depth <= BETTER.1 {
            return Some(Cause::LayerTop);
        }
        return trial_on_top(view, legacy, e, arc, tol, event).then_some(Cause::TrialOnTop);
    }
    let smallest = loc
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !d.remark
        && d.rms <= tol.rms
        && d.horizontal <= NEAR.0
        && d.origin_time <= NEAR.2
        && d.depth <= NEAR.1.min(h.erz.max(loc.erz))
        && smallest <= POOR_SINGULAR
    {
        return Some(Cause::PoorDepth);
    }
    let early = h.rms < loc.rms - tol.rms
        && miss(truth, h.latitude, h.longitude, h.depth)
            <= miss(truth, loc.latitude, loc.longitude, loc.model_depth) + tol.horizontal
        && d.horizontal <= BETTER.0
        && d.depth <= BETTER.1
        && loc.remark == Remark::None;
    early.then_some(Cause::EarlyStop)
}

/// Compare every event of a run with the oracle.
pub fn compare_run(
    run: &CaseRun,
    view: &RunView,
    tol: &Tolerance,
    truth: &[SynthEvent],
) -> Summary {
    let mut s = Summary::default();
    let Some(oracle) = &run.oracle else { return s };
    let legacy = run.view(view.model, true);
    for (e, arc) in oracle.iter().enumerate() {
        let loc = view.out.event(e);
        let Some(arc) = arc else {
            if loc.status == Status::Located {
                s.failures
                    .push(format!("event {}: located by Rust only", e + 1));
            }
            continue;
        };
        if loc.status != Status::Located {
            s.failures.push(format!(
                "event {}: located by Hypoinverse only ({:?})",
                e + 1,
                loc.status
            ));
            continue;
        }
        s.compared += 1;
        let d = compare(view, e, arc);
        s.n_picks += d.n_picks;
        s.branch_flips += d.branch_flips;
        let h = &arc.header;
        let event = &truth[e];
        let t = (event.latitude, event.longitude, event.depth);
        if trial_on_top(view, &legacy, e, arc, tol, event) {
            s.trial_on_top.push(e + 1);
        }
        let v = violations(&d, tol, h);
        if v.is_empty() {
            s.matched += 1;
            let m = &mut s.max;
            for (a, b) in [
                (&mut m.horizontal, d.horizontal),
                (&mut m.depth, d.depth),
                (&mut m.geoid_depth, d.geoid_depth),
                (&mut m.datum, d.datum),
                (&mut m.origin_time, d.origin_time),
                (&mut m.rms, d.rms),
                (&mut m.erh, d.erh),
                (&mut m.erz, d.erz),
                (&mut m.gap, d.gap),
                (&mut m.min_distance, d.min_distance),
                (&mut m.axis_length, d.axis_length),
                (&mut m.axis_direction, d.axis_direction),
                (&mut m.residual, d.residual),
                (&mut m.weight, d.weight),
                (&mut m.distance, d.distance),
                (&mut m.takeoff, d.takeoff),
                (&mut m.azimuth, d.azimuth),
                (&mut m.delay, d.delay),
            ] {
                *a = a.max(b);
            }
            m.n_weighted = m.n_weighted.max(d.n_weighted);
            m.n_s_weighted = m.n_s_weighted.max(d.n_s_weighted);
            m.n_picks += d.n_picks;
            m.branch_flips += d.branch_flips;
            continue;
        }
        let text = format!(
            "event {}: {} (ERH {:.2} ERZ {:.2}, RMS rust {:.3} hypoinverse {:.2})",
            e + 1,
            v.join(", "),
            h.erh,
            h.erz,
            loc.rms,
            h.rms
        );
        if diverged_within(&d, tol, h, &loc, t) {
            s.diverged.push(text);
        } else if let Some(cause) = explain(view, &legacy, e, arc, &d, tol, event) {
            s.explained.push((cause, text));
        } else {
            s.failures.push(text);
        }
    }
    s
}

/// The P velocity model used by most cases and its S counterpart.
pub fn layered_texts() -> (String, String) {
    let p = "SYNP SYNTHETIC P\n 4.50 0.00\n 5.50 2.00\n 6.10 6.00\n 6.50 15.00\n 7.90 28.00\n";
    let s = "SYNS SYNTHETIC S\n 2.60 0.00\n 3.18 2.00\n 3.52 6.00\n 3.75 15.00\n 4.56 28.00\n";
    (p.to_string(), s.to_string())
}

/// Analytic linear-gradient travel time `v0 + k z` from depth `z` to the
/// surface at distance `x`.
pub fn gradient_time(v0: f64, k: f64, z: f64, x: f64) -> f64 {
    (1.0 + k * k * (x * x + z * z) / (2.0 * v0 * (v0 + k * z))).acosh() / k
}

/// A CRT travel-time table file for the gradient `v0 + k z`, with the
/// largest grid the original accepts (42 distances, 28 depths).
pub fn gradient_table_file(v0: f64, k: f64, redv: f64) -> String {
    let grid = TableGrid {
        dd1: 2.0,
        nd1: 20,
        dd2: 4.0,
        nd2: 21,
        dz1: 1.0,
        nz1: 10,
        dz2: 2.0,
        nz2: 17,
    };
    let zmax = 60.0;
    let kdhr = Array1::from_shape_fn(28, |i| {
        let vz = v0 + k * grid.depth(i);
        ((vz * vz - v0 * v0).sqrt() / k * 10.0).round() as i64
    });
    let kt = Array2::from_shape_fn((28, 42), |(i, j)| {
        let (z, x) = (grid.depth(i), grid.distance(j));
        ((gradient_time(v0, k, z, x) - x * redv) * 2000.0 - 32000.0).round() as i64
    });
    let table = TravelTimeTable::new(
        "GRADIENT TABLE",
        redv,
        ndarray::aview1(&[0.0, zmax]),
        ndarray::aview1(&[v0, v0 + k * zmax]),
        grid,
        kdhr.view(),
        kt.view(),
    )
    .unwrap();
    write_crt(&table).unwrap()
}

/// Print the per-pick comparison of event `e` (0-based) of a run.
pub fn debug_event(run: &CaseRun, legacy: bool, e: usize) {
    let out = if legacy { &run.legacy } else { &run.rust };
    let loc = out.event(e);
    let Some(Some(arc)) = run.oracle.as_ref().map(|o| o[e].as_ref()) else {
        eprintln!("event {}: not located by Hypoinverse; rust {loc:?}", e + 1);
        return;
    };
    let h = &arc.header;
    eprintln!(
        "rust: lat {:.5} lon {:.5} z {:.3} ot {:.3} rms {:.4} erh {:.3} erz {:.3} itr {} nwr {} rmk {:?}",
        loc.latitude,
        loc.longitude,
        loc.model_depth,
        loc.origin_time - h.minute,
        loc.rms,
        loc.erh,
        loc.erz,
        loc.iterations,
        loc.n_weighted,
        loc.remark
    );
    eprintln!(
        "orac: lat {:.5} lon {:.5} z {:.3} ot {:.3} rms {:.4} erh {:.3} erz {:.3} nwr {} rmk {:?}",
        h.latitude, h.longitude, h.depth, h.seconds, h.rms, h.erh, h.erz, h.n_weighted, h.remark
    );
    let range = run.data.event_offsets[e] as usize..run.data.event_offsets[e + 1] as usize;
    for i in range {
        let src = &run.input[e].phases[run.data.pick_line[i] as usize];
        let Some(o) = arc.phases.iter().find(|q| q.station == src.station) else {
            continue;
        };
        let r = if run.data.pick_phase[i] == 0 {
            o.p.as_ref()
        } else {
            o.s.as_ref()
        };
        eprintln!(
            "{} {} code {} | dist {:6.2} {:6.1} | tko {:6.1} {:4} | az {:6.1} {:4} | res {:6.3} {:6.2} | w {:5.2} {:5.2}",
            src.station,
            if run.data.pick_phase[i] == 0 {
                'P'
            } else {
                'S'
            },
            run.data.pick_weight_code[i],
            out.pick_distance[i],
            o.distance,
            out.pick_takeoff[i],
            o.takeoff,
            out.pick_azimuth[i],
            o.azimuth,
            out.pick_residual[i],
            r.map_or(f64::NAN, |r| r.residual),
            out.pick_weight[i],
            r.map_or(f64::NAN, |r| r.weight)
        );
    }
}
