//! A layered velocity model from the arrival times of local earthquakes: the
//! velocities of P and S in layers whose tops are fixed, a delay for each
//! station and phase, and the hypocentres ([`invert`]).
//!
//! The coupled problem is that of Crosson (1976); its solution is the
//! "minimum 1D model" of Kissling and others (1994), which their program
//! VELEST finds. This crate is written from the papers. VELEST states no
//! licence: its source was not read, and it runs as an oracle only.
//!
//! * Crosson, R. S. (1976). Crustal structure modeling of earthquake data 1.
//!   Simultaneous least squares estimation of hypocenter and velocity
//!   parameters. *J. Geophys. Res.* 81, 3036-3046.
//! * Kissling, E., Ellsworth, W. L., Eberhart-Phillips, D. & Kradolfer, U.
//!   (1994). Initial reference models in local earthquake tomography.
//!   *J. Geophys. Res.* 99, 19635-19646.
//! * Pavlis, G. L. & Booker, J. R. (1980). The mixed discrete-continuous
//!   inverse problem: application to the simultaneous determination of
//!   earthquake hypocenters and velocity structure. *J. Geophys. Res.* 85,
//!   4801-4810 (the hypocentres are projected out of the equations).
//! * Tarantola, A. & Valette, B. (1982). Generalized nonlinear inverse
//!   problems solved using the least squares criterion. *Rev. Geophys.* 20,
//!   219-232 (the start model counts as a datum with an uncertainty).
//! * Hildreth, C. (1957). A quadratic programming procedure. *Naval Res.
//!   Logist. Q.* 4, 79-85 (layers in order of velocity).
//!
//! # Layout
//!
//! * `event`: one event located in a given model, and its equations without
//!   its hypocentre. The rays are [`seis_core::ray::layered`]'s.
//! * `bounded`: least squares with bounds on differences.
//! * `invert`: the search, the trials and the variances of the times.
//!
//! Inputs and outputs are in m and m/s, and the work in km and km/s. The
//! trials run in parallel on the current rayon pool, those that are drawn each
//! with a random stream of its own, so results do not depend on the number of
//! threads.

mod bounded;
mod event;
mod invert;

use seis_check::{
    CheckError, Result, Rows, all_finite, check_indices, check_offsets, each, nonnegative, within,
};
use seis_core::frame::LocalFrame;

use bounded::Difference;
use event::{Columns, Event, Pick, Setting, Station};
use invert::Problem;

/// The most layers, stations and trials, and the most picks and events. The
/// memory grows as the square of the first two together.
pub const MAX_LAYERS: usize = 200;
pub const MAX_STATIONS: usize = 3000;
pub const MAX_TRIALS: usize = 10_000;
pub const MAX_PICKS: usize = 10_000_000;
/// The least picks of an event: it has four unknowns.
pub const MIN_PICKS: usize = 5;

/// The start model and how wrong it may be.
#[derive(Clone, Copy, Debug)]
pub struct Layers<'a> {
    /// Tops (m below sea level), increasing; the first layer has no upper
    /// end.
    pub depth: &'a [f64],
    /// Velocities (m/s).
    pub vp: &'a [f64],
    pub vs: &'a [f64],
    /// One standard deviation of each (m/s); 0 holds it.
    pub vp_uncertainty: &'a [f64],
    pub vs_uncertainty: &'a [f64],
    /// One standard deviation of the tops (m) but the first, by which the
    /// trials move them; the model keeps those given.
    pub top_uncertainty: &'a [f64],
}

/// The receivers (degrees, and m above sea level).
#[derive(Clone, Copy, Debug)]
pub struct Stations<'a> {
    pub latitude: &'a [f64],
    pub longitude: &'a [f64],
    pub elevation: &'a [f64],
}

/// The events at their places in the catalog (degrees, and m below sea
/// level). The picks of event `i` are rows `offsets[i]..offsets[i + 1]`.
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    pub latitude: &'a [f64],
    pub longitude: &'a [f64],
    pub depth: &'a [f64],
    pub offsets: &'a [i64],
}

/// The arrival times.
#[derive(Clone, Copy, Debug)]
pub struct Picks<'a> {
    pub station: &'a [i64],
    /// 0 for P, 1 for S.
    pub phase: &'a [i64],
    /// Seconds after the event's origin time in the catalog.
    pub time: &'a [f64],
    /// One standard deviation (s), 0 where it is not known.
    pub uncertainty: &'a [f64],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// How large the delays may be (s, one standard deviation); 0 for none.
    pub delay_uncertainty: f64,
    /// Whether a layer may be slower than the one above it.
    pub low_velocity_layers: bool,
    /// How many slower and faster start models to try besides the one given,
    /// and how many to draw with this seed if tops may be wrong.
    pub n_trials: usize,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            delay_uncertainty: 0.3,
            low_velocity_layers: false,
            n_trials: 20,
            seed: 0,
        }
    }
}

impl Params {
    /// Check the values.
    pub fn validate(&self) -> Result<()> {
        nonnegative("delay_uncertainty", self.delay_uncertainty)?;
        within("n_trials", self.n_trials, 0, MAX_TRIALS).map(drop)
    }
}

/// The result of [`invert`]. Uncertainties are standard deviations.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// The velocities (m/s) of P and of S in each layer, their
    /// uncertainties, how far those of the trials ended from them (the
    /// weighted root mean square), and the part of the start model's variance
    /// that the picks remove (0 to 1).
    pub velocity: [Vec<f64>; 2],
    pub velocity_uncertainty: [Vec<f64>; 2],
    pub velocity_spread: [Vec<f64>; 2],
    pub resolution: [Vec<f64>; 2],
    /// The delay (s) of P and of S at each station, NaN without picks, and
    /// its uncertainty.
    pub delay: [Vec<f64>; 2],
    pub delay_uncertainty: [Vec<f64>; 2],
    /// The hypocentres: seconds after the origin time in the catalog,
    /// degrees, and m below sea level.
    pub time: Vec<f64>,
    pub latitude: Vec<f64>,
    pub longitude: Vec<f64>,
    pub depth: Vec<f64>,
    /// The covariance of each (s, and m east, north and down).
    pub covariance: Vec<[[f64; 4]; 4]>,
    /// Of each pick: the travel time (s) with the delay, the uncertainty (s)
    /// that it was given, and the takeoff angle (degrees from down).
    pub predicted: Vec<f64>,
    pub uncertainty: Vec<f64>,
    pub takeoff: Vec<f64>,
    /// The uncertainty (s) of P and of S times beyond the picks' own.
    pub extra_uncertainty: [f64; 2],
    pub converged: bool,
}

/// The least ratio of Vp to Vs.
const LEAST_RATIO: f64 = 1.01;
/// The uncertainty (s) of all times beyond the picks' own at first.
const START_ERROR: f64 = 0.1;

/// The velocities, delays and hypocentres that together explain the arrival
/// times best.
pub fn invert(
    layers: &Layers,
    stations: &Stations,
    events: &Events,
    picks: &Picks,
    params: &Params,
) -> Result<Output> {
    params.validate()?;
    check(layers, stations, events, picks, params)?;
    let n_layers = layers.depth.len();
    let points = stations.latitude.iter().zip(stations.longitude);
    let points = points.chain(events.latitude.iter().zip(events.longitude));
    let frame = LocalFrame::centroid(points.map(|(&lat, &lon)| (lat, lon)));
    let km = |v: &[f64]| v.iter().map(|v| v / 1000.0).collect::<Vec<f64>>();

    let receivers: Vec<Station> = (0..stations.latitude.len())
        .map(|i| {
            let (x, y) = frame.to_xy(stations.latitude[i], stations.longitude[i]);
            let z = -stations.elevation[i] / 1000.0;
            Station { x, y, z }
        })
        .collect();
    let times: Vec<Pick> = (0..picks.time.len())
        .map(|i| Pick {
            station: picks.station[i] as usize,
            phase: picks.phase[i] as usize,
            time: picks.time[i],
        })
        .collect();
    // A delay for each station and phase with a pick.
    let mut next = 2 * n_layers;
    let mut delays = [0..0, 0..0];
    let mut columns = [(); 2].map(|()| vec![usize::MAX; receivers.len()]);
    for phase in 0..2 {
        let first = next;
        for pick in times.iter().filter(|p| p.phase == phase) {
            columns[phase][pick.station] = 0;
        }
        for column in columns[phase].iter_mut().filter(|c| **c == 0) {
            *column = next;
            next += 1;
        }
        delays[phase] = first..next;
    }
    let highest = times.iter().map(|p| receivers[p.station].z);
    let own: Vec<f64> = picks.uncertainty.iter().map(|e| e * e).collect();
    let mut setting = Setting {
        stations: &receivers,
        picks: &times,
        variance: own
            .iter()
            .map(|own| own + START_ERROR * START_ERROR)
            .collect(),
        highest: highest.fold(f64::INFINITY, f64::min),
    };
    let velocities = [layers.vp, layers.vs].concat();
    let errors = [layers.vp_uncertainty, layers.vs_uncertainty].concat();
    let start: Vec<f64> = velocities.iter().map(|v| (v / 1000.0).ln()).collect();
    let difference = |above: usize, under: usize, least: f64| Difference {
        above,
        under,
        least: least.min(start[above] - start[under]),
    };
    let mut bounds: Vec<Difference> = (0..n_layers)
        .map(|k| difference(k, n_layers + k, LEAST_RATIO.ln()))
        .collect();
    if !params.low_velocity_layers {
        for first in [0, n_layers] {
            let pairs = first + 1..first + n_layers;
            bounds.extend(pairs.map(|k| difference(k, k - 1, 0.0)));
        }
    }
    let problem = Problem {
        events: (0..events.latitude.len())
            .map(|i| {
                let (x, y) = frame.to_xy(events.latitude[i], events.longitude[i]);
                Event {
                    picks: events.offsets[i] as usize..events.offsets[i + 1] as usize,
                    start: [0.0, x, y, events.depth[i] / 1000.0],
                }
            })
            .collect(),
        own,
        top: km(layers.depth),
        top_error: km(layers.top_uncertainty),
        scale: errors.iter().zip(&velocities).map(|(e, v)| e / v).collect(),
        start,
        delay_error: params.delay_uncertainty,
        columns: Columns { delay: columns },
        delays,
        bounds,
    };
    let (end, trials) = problem.run(&mut setting, params.n_trials, params.seed);
    let off_the_map = |l: &event::Located| !frame.maps([l.at[1], l.at[2], l.at[3]]);
    if end.state.located.iter().any(off_the_map) {
        let rule = "must stay near the stations: are the coordinates of every station right?";
        return Err(CheckError::value("events", rule));
    }
    let mut out = output(&problem, &setting, &end, &trials, &frame);
    for (phase, (v, error)) in [
        (layers.vp, layers.vp_uncertainty),
        (layers.vs, layers.vs_uncertainty),
    ]
    .into_iter()
    .enumerate()
    {
        // A held velocity stays to the last digit.
        for k in (0..n_layers).filter(|&k| error[k] == 0.0) {
            out.velocity[phase][k] = v[k];
        }
        // Layers that the search holds together differ by rounding.
        for k in (1..n_layers).filter(|_| !params.low_velocity_layers) {
            out.velocity[phase][k] = out.velocity[phase][k].max(out.velocity[phase][k - 1]);
        }
    }
    Ok(out)
}

fn check(
    layers: &Layers,
    stations: &Stations,
    events: &Events,
    picks: &Picks,
    params: &Params,
) -> Result<()> {
    let rows = Rows::checked("layers", layers.depth.len(), MAX_LAYERS)?;
    if rows.count() == 0 {
        return Err(CheckError::value("velocity_model", "must have a layer"));
    }
    all_finite("depth", layers.depth)?;
    if !layers.depth.is_sorted_by(|a, b| a < b) {
        return Err(CheckError::value("depth", "must increase"));
    }
    rows.column("top_uncertainty", layers.top_uncertainty.len())?;
    let rule = "must be from 0 to 1e6 m";
    each("top_uncertainty", layers.top_uncertainty, rule, |e| {
        (0.0..=1e6).contains(e)
    })?;
    for (name, v, error) in [
        ("vp", layers.vp, layers.vp_uncertainty),
        ("vs", layers.vs, layers.vs_uncertainty),
    ] {
        rows.column(name, v.len())?;
        rows.column(&format!("{name}_uncertainty"), error.len())?;
        let range = "must be from 1 to 1e6 m/s";
        each(name, v, range, |v| (1.0..=1e6).contains(v))?;
        let name = format!("{name}_uncertainty");
        let rule = "must be from 0 to the velocity";
        each(&name, error, rule, |e| *e >= 0.0)?;
        if let Some(i) = (0..v.len()).find(|&i| error[i] > v[i]) {
            return Err(CheckError::value(name, rule).at(i).got(error[i]));
        }
        // (The layers of a result may be equal but for rounding.)
        let slower = (1..v.len()).find(|&i| v[i] < v[i - 1] * (1.0 - 1e-6));
        if let (Some(i), false) = (slower, params.low_velocity_layers) {
            let rule = "must not be below that of the layer above without low_velocity_layers=True";
            return Err(CheckError::value(&name[..2], rule).at(i).got(v[i]));
        }
    }
    if let Some(i) = (0..rows.count()).find(|&i| layers.vs[i] >= layers.vp[i]) {
        return Err(CheckError::value("vs", "must be below vp")
            .at(i)
            .got(layers.vs[i]));
    }
    let far = |v: &f64| v.abs() <= 1e7;
    let place = |table: Rows, latitude: &[f64], longitude: &[f64]| {
        table.column("latitude", latitude.len())?;
        table.column("longitude", longitude.len())?;
        let rule = "must be from -90 to 90";
        each("latitude", latitude, rule, |v| v.abs() <= 90.0)?;
        each("longitude", longitude, "must be from -360 to 360", |v| {
            v.abs() <= 360.0
        })
    };
    let table = Rows::checked("stations", stations.latitude.len(), MAX_STATIONS)?;
    place(table, stations.latitude, stations.longitude)?;
    table.column("elevation", stations.elevation.len())?;
    each(
        "elevation",
        stations.elevation,
        "must be a height in m",
        far,
    )?;

    let n_picks = picks.time.len();
    let n = check_offsets(
        "offsets",
        events.offsets.iter().copied(),
        n_picks,
        MAX_PICKS,
    )?;
    let table = Rows::unlimited("events", n);
    place(table, events.latitude, events.longitude)?;
    table.column("depth", events.depth.len())?;
    each("depth", events.depth, "must be a depth in m", far)?;
    if n == 0 {
        return Err(CheckError::value("catalog", "has no event to use"));
    }
    let few = events.offsets.windows(2).map(|w| (w[1] - w[0]) as usize);
    if let Some((i, n)) = few.enumerate().find(|&(_, n)| n < MIN_PICKS) {
        let rule = format!("must have at least {MIN_PICKS} picks");
        return Err(CheckError::value("events", rule).at(i).got(n));
    }
    let table = Rows::checked("picks", n_picks, MAX_PICKS)?;
    for (name, len) in [
        ("station", picks.station.len()),
        ("phase", picks.phase.len()),
        ("uncertainty", picks.uncertainty.len()),
    ] {
        table.column(name, len)?;
    }
    check_indices("station", picks.station, stations.latitude.len())?;
    check_indices("phase", picks.phase, 2)?;
    let rule = "must be within 1e6 s of the origin time";
    each("time", picks.time, rule, |t| t.abs() <= 1e6)?;
    let rule = "must be from 0 to 1e6 s";
    each("uncertainty", picks.uncertainty, rule, |e| {
        (0.0..=1e6).contains(e)
    })
}

/// The root mean square distance from `center` of values with weights, NaN
/// without any.
fn spread(center: f64, values: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut squares, mut weights) = (0.0, 0.0);
    for (weight, value) in values {
        squares += weight * (value - center).powi(2);
        weights += weight;
    }
    (squares / weights).sqrt()
}

fn output(
    problem: &Problem,
    setting: &Setting,
    end: &invert::End,
    trials: &[invert::Trial],
    frame: &LocalFrame,
) -> Output {
    let n_layers = problem.top.len();
    let model = &end.state.model;
    let c = |i, j| end.covariance[(i, j)];
    let mut out = Output {
        extra_uncertainty: end.extra.map(f64::sqrt),
        converged: end.converged,
        ..Output::default()
    };
    for phase in 0..2 {
        let v = &model.velocity[phase];
        let sigma = |k: usize| {
            let column = phase * n_layers + k;
            (c(column, column).max(0.0).sqrt(), problem.scale[column])
        };
        out.velocity[phase] = v.iter().map(|v| 1000.0 * v).collect();
        out.velocity_uncertainty[phase] =
            (0..n_layers).map(|k| 1000.0 * v[k] * sigma(k).0).collect();
        out.resolution[phase] = (0..n_layers)
            .map(|k| match sigma(k) {
                (_, 0.0) => 0.0,
                (after, before) => 1.0 - (after / before).powi(2),
            })
            .collect();
        out.velocity_spread[phase] = (0..n_layers)
            .map(|k| 1000.0 * spread(v[k], trials.iter().map(|(w, t)| (*w, t[phase][k]))))
            .collect();
        let columns = &problem.columns.delay[phase];
        out.delay[phase] = (columns.iter().zip(&model.delay[phase]))
            .map(|(&i, &delay)| if i == usize::MAX { f64::NAN } else { delay })
            .collect();
        out.delay_uncertainty[phase] = (columns.iter())
            .map(|&i| {
                if i == usize::MAX {
                    f64::NAN
                } else {
                    c(i, i).max(0.0).sqrt()
                }
            })
            .collect();
    }
    let state = problem.events.iter().zip(&end.state.located);
    for ((event, located), equations) in state.zip(&end.equations) {
        let [time, x, y, z] = located.at;
        let (latitude, longitude) = frame.to_latlon(x, y);
        out.time.push(time);
        out.latitude.push(latitude);
        out.longitude.push(longitude);
        out.depth.push(1000.0 * z);
        let unit = |i: usize| if i == 0 { 1.0 } else { 1000.0 };
        let mut covariance = equations.covariance(c);
        for (i, row) in covariance.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v *= unit(i) * unit(j);
            }
        }
        out.covariance.push(covariance);
        for (i, r) in event.picks.clone().zip(equations.residuals()) {
            let error = end.variance[i].sqrt();
            out.predicted.push(setting.picks[i].time - time - r * error);
            out.uncertainty.push(error);
        }
        out.takeoff.extend(setting.takeoffs(model, event, located));
    }
    out
}

#[cfg(test)]
mod tests;
