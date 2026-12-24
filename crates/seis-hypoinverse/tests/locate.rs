//! Behaviour of `locate` on synthetic data with known truth.

mod common;

use common::synth::{self, LAT0, LON0, offset};
use ndarray::{ShapeBuilder, aview1};
use proptest::prelude::*;
use seis_core::rng::Rng;
use seis_hypoinverse::{
    Config, CrustModel, GradientOverHalfspace, HypoError, LayeredModel, LinearGradient, Locations,
    Picks, Remark, SModel, Stations, Status, Trials, VelocityModel, distance_azimuth, fits_card,
    locate, trial_datums,
};
use seis_testsupport::on_threads;

const T0: f64 = 1_600_000_000.0;

struct Net {
    lat: Vec<f64>,
    lon: Vec<f64>,
    elev: Vec<f64>,
}

impl Net {
    fn stations(&self) -> Stations<'_> {
        Stations::new(aview1(&self.lat), aview1(&self.lon), aview1(&self.elev))
    }
}

/// A ring of `n` stations around (38.5, -122.5) plus one in the middle.
fn network(n: usize, radius: f64) -> Net {
    let mut net = Net {
        lat: vec![LAT0],
        lon: vec![LON0],
        elev: vec![300.0],
    };
    for k in 0..n {
        let a = k as f64 / n as f64 * std::f64::consts::TAU;
        let r = radius * (0.4 + 0.6 * ((k % 3) as f64) / 2.0);
        let (lat, lon) = offset(LAT0, LON0, r * a.cos(), r * a.sin());
        net.lat.push(lat);
        net.lon.push(lon);
        net.elev.push(100.0 * (k % 5) as f64);
    }
    net
}

#[derive(Default, Clone)]
struct PickSet {
    offsets: Vec<i64>,
    station: Vec<i64>,
    phase: Vec<i64>,
    time: Vec<f64>,
    code: Vec<i64>,
}

impl PickSet {
    fn picks(&self) -> Picks<'_> {
        Picks {
            event_offsets: aview1(&self.offsets),
            station: aview1(&self.station),
            phase: aview1(&self.phase),
            time: aview1(&self.time),
            weight_code: aview1(&self.code),
        }
    }
}

/// Exact P (and S at every other station) arrival times of events.
fn exact_picks(model: &CrustModel, net: &Net, events: &[(f64, f64, f64, f64)]) -> PickSet {
    let mut p = PickSet {
        offsets: vec![0],
        ..PickSet::default()
    };
    for &(lat, lon, z, ot) in events {
        for j in 0..net.lat.len() {
            let (d, _) = distance_azimuth(lat, lon, net.lat[j], net.lon[j]);
            for s in [false, true] {
                if s && j % 2 == 1 {
                    continue;
                }
                p.station.push(j as i64);
                p.phase.push(i64::from(s));
                p.time
                    .push(ot + synth::travel_time(model, s, d, z, net.elev[j]).unwrap());
                p.code.push(i64::from(s));
            }
        }
        p.offsets.push(p.station.len() as i64);
    }
    p
}

fn layered() -> VelocityModel {
    synth::layered_p()
}

fn config() -> Config {
    Config {
        min_adjustment: 0.001,
        min_rms_change: 1e-6,
        ..Config::default()
    }
}

fn km(a: (f64, f64), b: (f64, f64)) -> f64 {
    distance_azimuth(a.0, a.1, b.0, b.1).0
}

fn assert_recovers(model: &CrustModel, events: &[(f64, f64, f64, f64)], tol: f64) -> Locations {
    let net = network(12, 40.0);
    let p = exact_picks(model, &net, events);
    let out = locate(&config(), model, &net.stations(), &p.picks(), None).unwrap();
    for (e, &(lat, lon, z, ot)) in events.iter().enumerate() {
        let loc = out.event(e);
        assert_eq!(loc.status, Status::Located);
        assert!(
            km((loc.latitude, loc.longitude), (lat, lon)) < tol,
            "{loc:?}"
        );
        assert!((loc.model_depth - z).abs() < tol, "{loc:?} vs {z}");
        assert!((loc.origin_time - ot).abs() < tol / 5.0, "{loc:?}");
        assert!(loc.rms < 0.01, "{loc:?}");
    }
    out
}

const EVENTS: [(f64, f64, f64, f64); 3] = [
    (38.55, -122.45, 8.0, T0 + 10.0),
    (38.42, -122.61, 3.5, T0 + 600.0),
    (38.5, -122.52, 13.0, T0 + 1200.0),
];

#[test]
fn recovers_layered_ratio() {
    let out = assert_recovers(&CrustModel::with_ratio(layered(), 1.73), &EVENTS, 0.02);
    // Per-pick outputs are aligned with the input.
    let n = out.pick_residual.len();
    assert_eq!(n, out.pick_weight.len());
    assert!(out.pick_residual.iter().all(|r| r.abs() < 0.02));
    assert!(out.pick_azimuth.iter().all(|a| (0.0..360.0).contains(a)));
    assert!(out.pick_importance.iter().all(|x| x.is_finite()));
    let loc = out.event(0);
    assert_eq!(loc.remark, Remark::None);
    assert!(loc.erh > 0.0 && loc.erz > 0.0 && loc.gap < 180.0);
    assert!(loc.quality == b'A' || loc.quality == b'B');
    assert_eq!(loc.datum_stations, 5);
    // The depth below sea level is the model depth below the datum.
    assert!((loc.depth - (loc.model_depth - loc.depth_datum / 1000.0)).abs() < 1e-12);
    assert!(loc.depth_datum > 0.0);
    for axis in &loc.error_axes {
        assert!((0.0..=360.0).contains(&axis.azimuth) && (0.0..=90.0).contains(&axis.dip));
    }
}

#[test]
fn recovers_layered_independent_s() {
    let s = VelocityModel::Layered(
        LayeredModel::new(
            aview1(&[2.6, 3.2, 3.5, 3.8, 4.6]),
            aview1(&[0.0, 2.0, 6.0, 15.0, 28.0]),
        )
        .unwrap(),
    );
    assert_recovers(&CrustModel::with_s_model(layered(), s), &EVENTS, 0.02);
}

#[test]
fn recovers_gradient_models() {
    let crl = VelocityModel::Gradient(LinearGradient {
        reference_elevation: 1.0,
        velocity: 4.6,
        gradient: 0.07,
        use_station_elevation: true,
    });
    let out = assert_recovers(&CrustModel::with_ratio(crl, 1.75), &EVENTS, 0.01);
    assert_eq!(out.depth_datum[0], 0.0);
    assert_eq!(out.depth[0], out.model_depth[0]);
    let crv = VelocityModel::GradientOverHalfspace(GradientOverHalfspace {
        sea_level_velocity: 5.0,
        gradient: 0.06,
        thickness: 10.0,
        halfspace_velocity: 6.8,
        reference_elevation: 1.0,
        use_station_elevation: true,
    });
    let shallow = [
        (38.55, -122.45, -0.3, T0),
        (38.45, -122.55, 12.0, T0 + 100.0),
    ];
    assert_recovers(&CrustModel::with_ratio(crv, 1.75), &shallow, 0.01);
}

#[test]
fn depth_datum() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &EVENTS[..1]);
    let mut c = config();
    let base = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    // Channels of one site count once (`hydatum.for` compares station,
    // network and location codes): give the closest station a second
    // channel at a different elevation that would otherwise be averaged.
    let mut two = Net {
        lat: net.lat.clone(),
        lon: net.lon.clone(),
        elev: net.elev.clone(),
    };
    two.lat.push(net.lat[0]);
    two.lon.push(net.lon[0]);
    two.elev.push(5000.0);
    let mut p2 = exact_picks(&model, &net, &EVENTS[..1]);
    // Move the S pick of the closest station to the second channel; its P
    // pick comes first and is the one averaged.
    let k = p2.station.iter().position(|&j| j == 0).unwrap() + 1;
    assert_eq!((p2.station[k], p2.phase[k]), (0, 1));
    p2.station[k] = (two.lat.len() - 1) as i64;
    let site: Vec<i64> = (0..two.lat.len() as i64)
        .map(|j| if j == 13 { 0 } else { j })
        .collect();
    let st = Stations {
        site: Some(aview1(&site)),
        ..two.stations()
    };
    let out = locate(&c, &model, &st, &p2.picks(), None).unwrap();
    assert_eq!(out.datum_stations[0], 5);
    let shared = (out.depth_datum[0] - base.depth_datum[0]).abs();
    assert!(
        shared < 1.0,
        "{} vs {}",
        out.depth_datum[0],
        base.depth_datum[0]
    );
    // At equal distance the first listed channel is averaged (a stable
    // sort; PORTING.md: the original's order of ties is SORT4's): listed
    // first, the second channel's 5000 m counts.
    let mut swapped = p2.clone();
    swapped.station.swap(k - 1, k);
    swapped.phase.swap(k - 1, k);
    swapped.time.swap(k - 1, k);
    swapped.code.swap(k - 1, k);
    let first = locate(&c, &model, &st, &swapped.picks(), None).unwrap();
    assert!(first.depth_datum[0] > base.depth_datum[0] + 500.0);
    // As separate sites both channels are averaged.
    let st = Stations {
        site: None,
        ..two.stations()
    };
    let out = locate(&c, &model, &st, &p2.picks(), None).unwrap();
    assert!(out.depth_datum[0] > base.depth_datum[0] + 500.0);
    // The legacy mode rounds the datum to whole metres.
    let net3 = Net {
        elev: net.elev.iter().map(|e| e + 0.3).collect(),
        ..network(12, 40.0)
    };
    let legacy = Config {
        legacy_hypoinverse141: true,
        ..config()
    };
    let out = locate(&legacy, &model, &net3.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.depth_datum[0], out.depth_datum[0].round());
    let out = locate(&c, &model, &net3.stations(), &p.picks(), None).unwrap();
    assert!((out.depth_datum[0] - out.depth_datum[0].round()).abs() > 0.1);
    // Stations below the minimum datum elevation are skipped, and with none
    // left the closest station's elevation is the datum.
    c.min_datum_elevation = 10_000.0;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.datum_stations[0], 0);
    assert!(net.elev.contains(&out.depth_datum[0]));
}

#[test]
fn thread_count_does_not_change_results() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(15, 50.0);
    let mut rng = Rng::for_stream(11, 0);
    let events: Vec<_> = (0..40)
        .map(|k| {
            (
                38.5 + 0.3 * (rng.uniform() - 0.5),
                -122.5 + 0.3 * (rng.uniform() - 0.5),
                1.0 + 15.0 * rng.uniform(),
                T0 + 300.0 * k as f64,
            )
        })
        .collect();
    let mut p = exact_picks(&model, &net, &events);
    for t in &mut p.time {
        *t += 0.05 * rng.normal();
    }
    let run = |threads: usize| {
        on_threads(threads, || {
            locate(
                &Config::default(),
                &model,
                &net.stations(),
                &p.picks(),
                None,
            )
            .unwrap()
        })
    };
    let one = run(1);
    // NaN fields compare unequal; compare the debug text.
    assert_eq!(format!("{one:?}"), format!("{:?}", run(4)));
    assert_eq!(format!("{one:?}"), format!("{:?}", run(7)));
}

#[test]
fn multiple_trial_depths_keep_the_best() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.52, -122.47, 9.0, T0)]);
    let mut c = config();
    c.trial_depths = vec![0.5, 5.0, 20.0];
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert!((out.model_depth[0] - 9.0).abs() < 0.02);
    assert!(c.trial_depths.contains(&out.trial_depth[0]));
    // With a fixed depth a single trial depth is needed.
    c.fix_depth = true;
    assert!(locate(&c, &model, &net.stations(), &p.picks(), None).is_err());
    c.trial_depths = vec![0.5];
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.model_depth[0], 0.5);
    assert_eq!(out.trial_depth[0], 0.5);
    assert_eq!(out.event(0).remark, Remark::DepthFixed);
}

struct TrialSet {
    lat: Vec<f64>,
    lon: Vec<f64>,
    z: Vec<f64>,
    ot: Vec<f64>,
    fix: Vec<i64>,
}

impl TrialSet {
    fn trials(&self) -> Trials<'_> {
        Trials {
            latitude: aview1(&self.lat),
            longitude: aview1(&self.lon),
            depth: aview1(&self.z),
            origin_time: aview1(&self.ot),
            fix: aview1(&self.fix),
        }
    }
}

#[test]
fn fix_modes() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let truth = (38.52, -122.47, 9.0, T0 + 5.0);
    let p = exact_picks(&model, &net, &[truth; 6]);
    let nan = f64::NAN;
    let t = TrialSet {
        lat: vec![38.53, 38.53, 38.53, 38.53, 38.53, nan],
        lon: vec![-122.46; 6],
        z: vec![8.0, 8.0, 8.0, 8.0, nan, 8.0],
        ot: vec![T0 + 5.3, T0 + 5.3, T0 + 5.3, nan, nan, T0 + 5.3],
        fix: vec![1, 2, 3, 3, 0, 3],
    };
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &p.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    let e: Vec<_> = (0..6).map(|k| out.event(k)).collect();
    // Depth fixed at the trial depth.
    assert_eq!(e[0].model_depth, 8.0);
    assert_eq!(e[0].remark, Remark::DepthFixed);
    // Hypocenter fixed, origin time solved.
    assert_eq!(
        (e[1].latitude, e[1].longitude, e[1].model_depth),
        (38.53, -122.46, 8.0)
    );
    assert_eq!(e[1].remark, Remark::HypocenterFixed);
    assert_eq!(e[1].iterations, 1);
    assert!((e[1].origin_time - T0 - 5.0).abs() < 0.3);
    // Everything fixed.
    assert_eq!(e[2].origin_time, T0 + 5.3);
    assert_eq!(e[2].remark, Remark::AllFixed);
    // Fixing the origin time without one falls back to fixing the depth.
    assert_eq!(e[3].remark, Remark::DepthFixed);
    assert_eq!(e[3].model_depth, 8.0);
    // A trial epicenter only is a starting point.
    assert!(km((e[4].latitude, e[4].longitude), (truth.0, truth.1)) < 0.02);
    // `O` with a time but no epicenter: located with the depth fixed and
    // reported as `O` (`hyphs.for` keeps ALLFIX).
    assert_eq!(e[5].remark, Remark::AllFixed);
    assert_eq!(e[5].model_depth, 8.0);
    assert!(e[5].iterations > 1);
    assert!(km((e[5].latitude, e[5].longitude), (truth.0, truth.1)) < 1.0);
}

#[test]
fn zero_iteration_limit() {
    // As in the original, `max_iterations = 0` frees the depth from the
    // first iteration, removes the mean residual from the origin time at
    // every iteration and stops as soon as the weighting has started.
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    let mut c = config();
    c.max_iterations = 0;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    let loc = out.event(0);
    assert_eq!(loc.iterations, 5);
    assert_eq!(loc.remark, Remark::Convergence);
    assert!((loc.model_depth - 7.0).abs() < 0.5, "{loc:?}");
    // (which it does at iteration 4, here from the first)
    c.distance_weighting.start_iteration = 1;
    c.residual_weighting.start_iteration = 1;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.event(0).iterations, 2);
}

#[test]
fn degenerate_events() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let full = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    // Event 0: two stations only. Event 1: three readings. Event 2: no
    // weighted reading. Event 3: no picks at all.
    let p = PickSet {
        offsets: vec![0, 4, 7, 12, 12],
        station: vec![0, 0, 1, 1, 0, 1, 2, 0, 1, 2, 3, 4],
        phase: vec![0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        time: full.time[..12].to_vec(),
        code: vec![0, 0, 0, 0, 0, 0, 0, 4, 9, 4, 4, 4],
    };
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.status, vec![Status::Insufficient as i64; 4]);
    assert!(out.latitude.iter().all(|x| x.is_nan()));
    assert!(out.pick_residual.iter().all(|r| r.is_nan()));
    assert_eq!(out.pick_residual.len(), 12);
}

/// An invalid pick or trial fails only its event, naming the pick.
#[test]
fn invalid_data_fails_one_event() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let good = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0); 6]);
    let per = good.offsets[1] as usize;
    let mut p = PickSet {
        offsets: good.offsets.clone(),
        station: good.station.clone(),
        phase: good.phase.clone(),
        time: good.time.clone(),
        code: good.code.clone(),
    };
    p.station[per + 2] = 99;
    p.phase[2 * per + 3] = 2;
    p.time[3 * per + 1] = f64::NAN;
    p.code[4 * per + 4] = 10;
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.status, vec![0, 4, 4, 4, 4, 0]);
    let first_bad = [
        -1,
        (per + 2) as i64,
        (2 * per + 3) as i64,
        (3 * per + 1) as i64,
        (4 * per + 4) as i64,
        -1,
    ];
    assert_eq!(out.invalid_pick, first_bad);
    assert!(out.pick_residual[per..2 * per].iter().all(|r| r.is_nan()));
    // Trials: a fix code outside 0-3, an epicenter off the globe, an
    // infinite value, a depth above the model top or below MAX_DEPTH (found
    // by fuzzing) fail their event.
    let nan = f64::NAN;
    let t = TrialSet {
        lat: vec![nan, nan, 91.0, nan, nan, nan],
        lon: vec![nan, nan, nan, f64::INFINITY, nan, nan],
        z: vec![nan, nan, nan, nan, -0.5, f64::MAX],
        ot: vec![nan; 6],
        fix: vec![0, 4, 0, 0, 0, 0],
    };
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &good.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    assert_eq!(out.status, vec![0, 4, 4, 4, 4, 4]);
    assert_eq!(out.invalid_pick, vec![-1; 6]);
}

#[test]
fn time_window_judges_phase_cards() {
    // As on a Hypoinverse phase card, an S listed directly after the P of
    // its station has the P's minute, within the card's seconds field
    // (fits_card); other picks are cards of their own.
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let mut p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0); 4]);
    let per = p.offsets[1] as usize;
    // Picks 0 and 1 of each event are station 0's P and S.
    assert_eq!((p.phase[0], p.phase[1], p.station[1]), (0, 1, 0));
    p.time[1] += 500.0; // event 0: on the P's card, kept
    p.time[per + 1] += 1200.0; // event 1: beyond the card, skipped
    // Event 2: S listed first, its own card, anchors the window.
    let e2 = 2 * per;
    p.time[e2 + 1] += 500.0;
    p.station.swap(e2, e2 + 1);
    p.phase.swap(e2, e2 + 1);
    p.time.swap(e2, e2 + 1);
    p.code.swap(e2, e2 + 1);
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    let skipped = |e: usize| -> Vec<usize> {
        (e * per..(e + 1) * per)
            .filter(|&i| out.pick_skipped[i])
            .map(|i| i - e * per)
            .collect()
    };
    assert!(skipped(0).is_empty());
    assert_eq!(skipped(1), vec![1]);
    assert_eq!(skipped(2), (1..per).collect::<Vec<_>>());
    assert_eq!(out.status[2], Status::Insufficient as i64);
    // An S before its P's minute: 30 s before is on the card, 100.5 s
    // before is not. The reference minute (the trial origin time's) is 6
    // after the P's, so only the card keeps the S.
    let mut q = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0); 2]);
    let p_minute = (q.time[0] / 60.0).floor() * 60.0;
    assert_eq!(p_minute, (q.time[per] / 60.0).floor() * 60.0);
    q.time[1] = p_minute - 30.0;
    q.time[per + 1] = p_minute - 100.5;
    let nan = f64::NAN;
    let t = TrialSet {
        lat: vec![nan; 2],
        lon: vec![nan; 2],
        z: vec![nan; 2],
        ot: vec![p_minute + 6.0 * 60.0 + 1.0; 2],
        fix: vec![0; 2],
    };
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &q.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    assert!(!out.pick_skipped[0] && !out.pick_skipped[1]);
    assert!(!out.pick_skipped[per] && out.pick_skipped[per + 1]);
}

#[test]
fn card_field_endpoints() {
    // The S fits its P's card at both ends of the F5.2 field, -99.99 and
    // 999.99 s after the P's minute, though epoch differences put them
    // just beyond (999.9900000095 s), and not one centisecond further.
    // Off the card the S is judged by its own minute, out of the window:
    // the reference minute is the P's, or 6 after it for the early ones.
    let base = 1_577_836_800.0; // 2020-01-01T00:00:00
    assert!(fits_card(base + 999.99 - base) && fits_card(-99.99));
    assert!(!fits_card(1000.0) && !fits_card(-100.0));
    let offsets = [999.99, 1000.0, -99.99, -100.0];
    let mut p = PickSet {
        offsets: vec![0],
        ..PickSet::default()
    };
    for s in offsets {
        p.station.extend([0, 0]);
        p.phase.extend([0, 1]);
        p.time.extend([base + 10.0, base + s]);
        p.code.extend([0, 0]);
        p.offsets.push(p.station.len() as i64);
    }
    assert!(p.time[1] - 60.0 * (p.time[0] / 60.0).floor() > 999.99);
    let nan = f64::NAN;
    let late = base + 6.0 * 60.0 + 1.0;
    let t = TrialSet {
        lat: vec![nan; 4],
        lon: vec![nan; 4],
        z: vec![nan; 4],
        ot: vec![nan, nan, late, late],
        fix: vec![0; 4],
    };
    let net = network(12, 40.0);
    let model = CrustModel::with_ratio(layered(), 1.73);
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &p.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    let s_skipped: Vec<bool> = (0..4).map(|e| out.pick_skipped[2 * e + 1]).collect();
    assert_eq!(s_skipped, [false, true, false, true]);
    assert!((0..4).all(|e| !out.pick_skipped[2 * e]));
}

#[test]
fn time_window_skips_picks() {
    // Picks more than 6 whole minutes from the reference minute (the trial
    // origin time, else the event's first card) are skipped, as hyphs.for
    // skips phase cards "with wrong time"; the rest locate the event.
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let good = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0); 6]);
    let per = good.offsets[1] as usize;
    let mut p = good.clone();
    p.time[5] += 3700.0; // event 0: one pick an hour late
    p.time[per + 5] += 300.0; // event 1: 5 minutes late, kept
    p.time[5 * per] += 3700.0; // event 5: the first pick is late
    let nan = f64::NAN;
    let t = TrialSet {
        lat: vec![nan; 6],
        lon: vec![nan; 6],
        z: vec![nan; 6],
        ot: vec![nan, nan, T0 - 3600.0, 1e300, T0, nan],
        fix: vec![0; 6],
    };
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &p.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    let skipped = |e: usize| -> Vec<usize> {
        (e * per..(e + 1) * per)
            .filter(|&i| out.pick_skipped[i])
            .map(|i| i - e * per)
            .collect()
    };
    assert_eq!(out.status, vec![0, 0, 2, 2, 0, 2]);
    assert_eq!(out.invalid_pick, vec![-1; 6]);
    assert_eq!(skipped(0), vec![5]);
    assert!(out.pick_residual[5].is_nan() && out.pick_distance[5].is_nan());
    assert!(out.pick_residual[..5].iter().all(|r| r.abs() < 0.01));
    let (lat, z) = (out.latitude[0], out.model_depth[0]);
    assert!(
        (lat - 38.52).abs() < 1e-3 && (z - 7.0).abs() < 0.05,
        "{lat} {z}"
    );
    assert!(skipped(1).is_empty());
    assert_eq!(skipped(2).len(), per);
    assert_eq!(skipped(3).len(), per);
    assert!(skipped(4).is_empty());
    assert_eq!(skipped(5), (1..per).collect::<Vec<_>>());
    let empty = PickSet {
        offsets: vec![0, 0],
        ..PickSet::default()
    };
    let t = TrialSet {
        lat: vec![nan],
        lon: vec![nan],
        z: vec![nan],
        ot: vec![1e300],
        fix: vec![0],
    };
    let out = locate(
        &config(),
        &model,
        &net.stations(),
        &empty.picks(),
        Some(&t.trials()),
    )
    .unwrap();
    assert_eq!(out.status, vec![Status::Insufficient as i64]);
}

/// `synth::layered_p` or its S model at `ratio`, the layers below sea level
/// from `top` (km) on.
fn sea_level(model: &VelocityModel, top: f64, ratio: f64) -> VelocityModel {
    let VelocityModel::Layered(m) = model else {
        panic!("layers");
    };
    let velocity: Vec<f64> = m.velocity().iter().map(|v| v / ratio).collect();
    let depth: Vec<f64> = m.top().iter().map(|z| z + top).collect();
    let layers = LayeredModel::below_sea_level(aview1(&velocity), aview1(&depth)).unwrap();
    VelocityModel::Layered(layers)
}

#[test]
fn layers_below_sea_level_begin_at_the_trial_datum() {
    // The model starts 0.3 km above the sea, as high as every station, so its
    // cut is the model that made the times.
    let mut net = network(12, 40.0);
    net.elev.fill(300.0);
    let truth = CrustModel::with_ratio(layered(), 1.73);
    let p = exact_picks(&truth, &net, &EVENTS);
    let n = EVENTS.len();
    let (below, s) = (
        sea_level(&layered(), -0.3, 1.0),
        sea_level(&layered(), -0.3, 1.73),
    );
    let run =
        |model: &CrustModel| locate(&config(), model, &net.stations(), &p.picks(), None).unwrap();
    let (hung, cut) = (
        run(&truth),
        run(&CrustModel::with_ratio(below.clone(), 1.73)),
    );
    let two = run(&CrustModel::with_s_model(below, s));
    for e in 0..n {
        for out in [&hung, &cut, &two] {
            assert!((out.depth[e] - (EVENTS[e].2 - 0.3)).abs() < 0.02);
            assert_eq!(out.depth_datum[e], 300.0);
        }
        assert!((hung.depth[e] - cut.depth[e]).abs() < 1e-9);
        assert!((two.depth[e] - cut.depth[e]).abs() < 1e-3);
    }

    // Among stations of other heights the datum is that of the trial, also
    // where the solution's is another.
    let net = network(12, 40.0);
    let model = CrustModel::with_ratio(sea_level(&layered(), 0.0, 1.0), 1.73);
    let far = offset(LAT0, LON0, 38.0, 0.0);
    let t = TrialSet {
        lat: vec![far.0; n],
        lon: vec![far.1; n],
        z: vec![5.0; n],
        ot: vec![f64::NAN; n],
        fix: vec![0; n],
    };
    let (picks, trials) = (p.picks(), t.trials());
    let out = locate(&config(), &model, &net.stations(), &picks, Some(&trials)).unwrap();
    let datum = trial_datums(&config(), &model, &net.stations(), &picks, &trials).unwrap();
    assert_eq!(out.depth_datum, datum);
    let solution = TrialSet {
        lat: out.latitude.clone(),
        lon: out.longitude.clone(),
        ..t
    };
    let there = trial_datums(
        &config(),
        &model,
        &net.stations(),
        &picks,
        &solution.trials(),
    )
    .unwrap();
    assert!(there.iter().zip(&datum).any(|(a, b)| (a - b).abs() > 10.0));
    for e in 0..n {
        let depth = out.model_depth[e] - datum[e] / 1000.0;
        assert!((out.depth[e] - depth).abs() < 1e-12);
    }
}

#[test]
fn trial_datums_match_the_solution_datum() {
    // The datum at a solution's epicenter is the solution's datum, so a
    // depth below sea level converts back to the same model depth: a
    // relocation from a reported depth does not drift.
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &EVENTS);
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    assert!(out.status.iter().all(|&s| s == 0));
    let n = EVENTS.len();
    // (without an epicenter it is that of the start, next to a station)
    let mut lat = out.latitude.clone();
    lat[n - 1] = f64::NAN;
    let t = TrialSet {
        lat,
        lon: out.longitude.clone(),
        z: vec![f64::NAN; n],
        ot: out.origin_time.clone(),
        fix: vec![0; n],
    };
    let datum = trial_datums(&config(), &model, &net.stations(), &p.picks(), &t.trials()).unwrap();
    assert_eq!(datum[..n - 1], out.depth_datum[..n - 1]);
    assert!(datum[n - 1].is_finite());
    for e in 0..n - 1 {
        let model_depth = out.depth[e] + datum[e] / 1000.0;
        assert!((model_depth - out.model_depth[e]).abs() < 1e-9);
    }
    // Depths below sea level need no datum.
    let crl = CrustModel::with_ratio(
        VelocityModel::Gradient(LinearGradient {
            reference_elevation: 1.0,
            velocity: 4.0,
            gradient: 0.1,
            use_station_elevation: true,
        }),
        1.73,
    );
    let datum = trial_datums(&config(), &crl, &net.stations(), &p.picks(), &t.trials()).unwrap();
    assert!(datum.iter().all(|&d| d == 0.0));
    // Invalid data has no datum; bad parameters are errors.
    let mut bad = p.clone();
    bad.station[0] = 99;
    let datum = trial_datums(
        &config(),
        &model,
        &net.stations(),
        &bad.picks(),
        &t.trials(),
    )
    .unwrap();
    assert!(datum[0].is_nan());
    let mut bad_t = t;
    bad_t.fix[1] = 9;
    let datum = trial_datums(
        &config(),
        &model,
        &net.stations(),
        &p.picks(),
        &bad_t.trials(),
    )
    .unwrap();
    assert!(datum[1].is_nan());
    let empty = PickSet {
        offsets: vec![0, 0],
        ..PickSet::default()
    };
    let one = TrialSet {
        lat: vec![38.5],
        lon: vec![-122.5],
        z: vec![f64::NAN],
        ot: vec![f64::NAN],
        fix: vec![0],
    };
    let datum = trial_datums(
        &config(),
        &model,
        &net.stations(),
        &empty.picks(),
        &one.trials(),
    )
    .unwrap();
    assert!(datum[0].is_nan());
    let short = TrialSet {
        lat: vec![],
        lon: vec![],
        z: vec![],
        ot: vec![],
        fix: vec![],
    };
    assert!(
        trial_datums(
            &config(),
            &model,
            &net.stations(),
            &p.picks(),
            &short.trials()
        )
        .is_err()
    );
}

#[test]
fn too_few_weighted_readings() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let mut p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    // Leave 5 weighted readings.
    for (i, c) in p.code.iter_mut().enumerate() {
        if i >= 5 {
            *c = 4;
        }
    }
    let mut c = config();
    c.min_stations = 6;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.event(0).status, Status::TooFewReadings);
    // Down to 3 weighted readings the event cannot be solved, unless weak
    // events are kept (weighting cancelled, `#` remark).
    for (i, code) in p.code.iter_mut().enumerate() {
        if i >= 3 {
            *code = 4;
        }
    }
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.event(0).status, Status::Insufficient);
    c.keep_weak_events = true;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.event(0).status, Status::TooFewReadings);
    assert!(matches!(
        out.event(0).remark,
        Remark::Convergence | Remark::DepthFixed
    ));
}

#[test]
fn single_weighted_station() {
    // All weighted readings at one station: the distance weighting scale is
    // the closest distance (the original reads an unset second-closest
    // index here; PORTING.md).
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let mut p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    for (i, code) in p.code.iter_mut().enumerate() {
        if p.station[i] != 0 {
            *code = 4;
        }
    }
    let c = Config {
        keep_weak_events: true,
        ..config()
    };
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    let loc = out.event(0);
    assert!(loc.status != Status::Located, "{loc:?}");
    assert_eq!(loc.n_weighted, 2);
}

#[test]
fn trial_depths_above_the_model_are_errors() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    let mut c = config();
    c.trial_depths = vec![-1.0, 5.0];
    let e = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap_err();
    assert!(e.to_string().contains("model top"), "{e}");
    // Gradient models start at their reference elevation.
    let crl = CrustModel::with_ratio(
        VelocityModel::Gradient(LinearGradient {
            reference_elevation: 1.0,
            velocity: 4.6,
            gradient: 0.07,
            use_station_elevation: true,
        }),
        1.75,
    );
    c.trial_depths = vec![-0.9];
    assert!(locate(&c, &crl, &net.stations(), &p.picks(), None).is_ok());
    c.trial_depths = vec![-1.1];
    assert!(locate(&c, &crl, &net.stations(), &p.picks(), None).is_err());
}

#[test]
fn shallow_events_stay_below_the_surface() {
    // A surface event: steps that would take it into the air are cut back
    // (`dzair`) and the depth stays non-negative.
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.52, -122.47, 0.05, T0)]);
    let mut c = config();
    c.trial_depths = vec![12.0];
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    let z = out.model_depth[0];
    assert!((0.0..0.5).contains(&z), "{z}");
}

#[test]
fn damping_controls() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.7, -122.2, 15.0, T0)]);
    let mut c = config();
    c.damping.dxmax = 2.0;
    c.damping.dzmax = 1.0;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert!(out.iterations[0] > 5);
    // Stop when the second closest station is too far away.
    c.damping.d2far = 1.0;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert!(out.stopped_far[0]);
    assert_eq!(out.iterations[0], 1);
    // Depth steps damped below the convergence threshold: iterations stop
    // within the limit after a damped step, which is a convergence remark.
    let mut c = Config::default();
    c.damping.dzmax = 0.01;
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert!(
        out.iterations[0] < c.max_iterations,
        "{}",
        out.iterations[0]
    );
    assert_eq!(out.remark[0], b'#');
}

#[test]
fn iteration_limits_are_bounded() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    let c = Config {
        max_iterations: seis_hypoinverse::MAX_ITERATIONS,
        ..config()
    };
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.event(0).status, Status::Located);
    let c = Config {
        max_iterations: i64::MAX,
        ..config()
    };
    assert!(locate(&c, &model, &net.stations(), &p.picks(), None).is_err());
}

#[test]
fn residual_weighting_drops_outliers() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(15, 40.0);
    let mut p = exact_picks(&model, &net, &[(38.52, -122.47, 7.0, T0)]);
    p.time[3] += 2.0;
    p.time[10] -= 1.5;
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    assert_eq!(out.pick_weight[3], 0.0);
    assert_eq!(out.pick_weight[10], 0.0);
    assert!((out.pick_residual[3] - 2.0).abs() < 0.05);
    assert!(out.rms[0] < 0.01);
}

#[test]
fn station_delays_and_weights() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let truth = (38.52, -122.47, 7.0, T0);
    let mut p = exact_picks(&model, &net, &[truth]);
    let delays: Vec<f64> = (0..net.lat.len())
        .map(|j| 0.05 * (j % 4) as f64 - 0.07)
        .collect();
    for i in 0..p.time.len() {
        let j = p.station[i] as usize;
        p.time[i] += if p.phase[i] == 0 {
            delays[j]
        } else {
            1.73 * delays[j]
        };
    }
    let mut weights = vec![1.0; net.lat.len()];
    weights[1] = 0.0;
    let sites: Vec<i64> = (0..net.lat.len() as i64).map(|j| j / 2).collect();
    let st = Stations {
        p_delay: Some(aview1(&delays)),
        weight: Some(aview1(&weights)),
        site: Some(aview1(&sites)),
        ..net.stations()
    };
    let out = locate(&config(), &model, &st, &p.picks(), None).unwrap();
    let loc = out.event(0);
    assert!(km((loc.latitude, loc.longitude), (truth.0, truth.1)) < 0.02);
    let i1 = p.station.iter().position(|&j| j == 1).unwrap();
    assert_eq!(out.pick_weight[i1], 0.0);
    assert_eq!(out.pick_delay[i1], delays[1]);
    // Explicit S delays replace the scaled P delays.
    let s_delays: Vec<f64> = delays.iter().map(|d| 1.73 * d).collect();
    let st2 = Stations {
        s_delay: Some(aview1(&s_delays)),
        ..st
    };
    let out2 = locate(&config(), &model, &st2, &p.picks(), None).unwrap();
    assert!((out2.latitude[0] - loc.latitude).abs() < 1e-9);
}

#[test]
fn antimeridian_network() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let mut net = network(12, 40.0);
    for lon in &mut net.lon {
        *lon += 302.5; // around 180 E
        if *lon > 180.0 {
            *lon -= 360.0;
        }
    }
    let truth = (38.52, 179.97, 7.0, T0);
    let p = exact_picks(&model, &net, &[truth]);
    let out = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    let loc = out.event(0);
    assert!(
        km((loc.latitude, loc.longitude), (truth.0, truth.1)) < 0.02,
        "{loc:?}"
    );
    assert!(loc.longitude > -180.0 && loc.longitude <= 180.0);
}

/// The legacy mode reproduces the original's truncations: calculated
/// times in whole hundredths, integer azimuths, coordinates to 0.01 minute.
#[test]
fn legacy_mode() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &EVENTS);
    let c = Config {
        legacy_hypoinverse141: true,
        ..config()
    };
    let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
    let exact = locate(&config(), &model, &net.stations(), &p.picks(), None).unwrap();
    for e in 0..EVENTS.len() {
        assert_eq!(out.event(e).status, Status::Located);
        let shift = km(
            (out.latitude[e], out.longitude[e]),
            (exact.latitude[e], exact.longitude[e]),
        );
        assert!(shift > 1e-4 && shift < 0.1, "{shift}");
    }
    assert!(out.pick_azimuth.iter().all(|a| a.fract() == 0.0));
    assert!(exact.pick_azimuth.iter().any(|a| a.fract() != 0.0));
    let hundredths = |t: &f64| ((t * 100.0).round() - t * 100.0).abs() < 1e-6;
    let p_times = out
        .pick_travel_time
        .iter()
        .zip(&p.phase)
        .filter(|(_, ph)| **ph == 0);
    assert!(p_times.clone().count() > 30);
    assert!(p_times.map(|(t, _)| t).all(hundredths));
}

/// Legacy mode measures distances to the station coordinates rounded to
/// 0.01 minute, as the original stores them; the default mode uses them as
/// given. The ring stations are off that grid.
#[test]
fn legacy_rounds_station_coordinates() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let (lat, lon) = (38.53, -122.46);
    let p = exact_picks(&model, &net, &[(lat, lon, 8.0, T0 + 5.0)]);
    let t = TrialSet {
        lat: vec![lat],
        lon: vec![lon],
        z: vec![8.0],
        ot: vec![T0 + 5.0],
        fix: vec![3],
    };
    let round = |x: f64| (x * 6000.0).round() / 6000.0;
    let mut moved = 0;
    for legacy in [false, true] {
        let c = Config {
            legacy_hypoinverse141: legacy,
            ..config()
        };
        let st = net.stations();
        let out = locate(&c, &model, &st, &p.picks(), Some(&t.trials())).unwrap();
        for (i, &j) in p.station.iter().enumerate() {
            let j = j as usize;
            let exact = distance_azimuth(lat, lon, net.lat[j], net.lon[j]).0;
            let rounded = distance_azimuth(lat, lon, round(net.lat[j]), round(net.lon[j])).0;
            let expected = if legacy { rounded } else { exact };
            assert_eq!(
                out.pick_distance[i], expected,
                "station {j} legacy={legacy}"
            );
            moved += usize::from((rounded - exact).abs() > 1e-4);
        }
    }
    // Rounding moves most stations by metres.
    assert!(moved > 20, "{moved}");
}

#[test]
fn invalid_inputs_are_errors() {
    let model = CrustModel::with_ratio(layered(), 1.73);
    let net = network(12, 40.0);
    let p = exact_picks(&model, &net, &EVENTS[..2]);
    let st = net.stations();
    let pk = p.picks();
    // Counts beyond the limits are errors before anything is allocated,
    // even for broadcast inputs that take no memory.
    let (zero, izero) = ([0.0], [0i64]);
    let wide = |n: usize| ndarray::ArrayView1::from_shape((n,).strides((0,)), &zero).unwrap();
    let iwide = |n: usize| ndarray::ArrayView1::from_shape((n,).strides((0,)), &izero).unwrap();
    let many = seis_hypoinverse::MAX_STATIONS + 1;
    let big = Stations::new(wide(many), wide(many), wide(many));
    let e = locate(&Config::default(), &model, &big, &pk, None).unwrap_err();
    assert!(e.to_string().contains("stations"), "{e}");
    let many = seis_hypoinverse::MAX_PICKS + 1;
    let picks = Picks {
        event_offsets: pk.event_offsets,
        station: iwide(many),
        phase: iwide(many),
        time: wide(many),
        weight_code: iwide(many),
    };
    let e = locate(&Config::default(), &model, &st, &picks, None).unwrap_err();
    assert!(e.to_string().contains("picks"), "{e}");
    let picks = Picks {
        event_offsets: iwide(seis_hypoinverse::MAX_EVENTS + 2),
        ..pk
    };
    let e = locate(&Config::default(), &model, &st, &picks, None).unwrap_err();
    assert!(e.to_string().contains("events"), "{e}");
    let layers = seis_hypoinverse::MAX_TABLE_POINTS + 1;
    assert!(LayeredModel::new(wide(layers), wide(layers)).is_err());
    let bad_config = Config {
        trial_depths: vec![],
        ..Config::default()
    };
    assert!(matches!(
        locate(&bad_config, &model, &st, &pk, None),
        Err(HypoError::Check(_))
    ));
    let bad_model = CrustModel::with_ratio(layered(), -1.0);
    let e = locate(&config(), &bad_model, &st, &pk, None).unwrap_err();
    assert!(e.to_string().starts_with("vp_vs_ratio: must be"), "{e}");
    let short = [1.0];
    let bad_st = Stations::new(aview1(&short), aview1(&net.lon), aview1(&net.elev));
    assert!(locate(&config(), &model, &bad_st, &pk, None).is_err());
    // Found by fuzzing: an elevation or a delay of f64::MAX located events
    // at infinite rms. Elevations, delays and the S offset are bounded.
    let mut high = net.elev.clone();
    high[0] = seis_hypoinverse::MAX_ELEVATION + 1.0;
    let bad_st = Stations::new(aview1(&net.lat), aview1(&net.lon), aview1(&high));
    let e = locate(&config(), &model, &bad_st, &pk, None).unwrap_err();
    assert!(e.to_string().contains("MAX_ELEVATION"), "{e}");
    let mut delay = vec![0.0; net.lat.len()];
    delay[1] = f64::MAX;
    let bad_st = Stations {
        s_delay: Some(aview1(&delay)),
        ..st
    };
    let e = locate(&config(), &model, &bad_st, &pk, None).unwrap_err();
    assert!(e.to_string().contains("s_delay[1]"), "{e}");
    let far = CrustModel {
        s: SModel::Ratio {
            vp_vs: 1.73,
            offset: 1e9,
        },
        ..model.clone()
    };
    let e = locate(&config(), &far, &st, &pk, None).unwrap_err();
    assert!(e.to_string().starts_with("posb: must be"), "{e}");
    let bad_pk = Picks {
        event_offsets: aview1(&[0, 1]),
        ..pk
    };
    assert!(locate(&config(), &model, &st, &bad_pk, None).is_err());
    let one = [f64::NAN];
    let t = Trials {
        latitude: aview1(&one),
        longitude: aview1(&one),
        depth: aview1(&one),
        origin_time: aview1(&one),
        fix: aview1(&[0]),
    };
    assert!(locate(&config(), &model, &st, &pk, Some(&t)).is_err());
    // No events at all is fine.
    let empty = PickSet {
        offsets: vec![0],
        ..PickSet::default()
    };
    let out = locate(&config(), &model, &st, &empty.picks(), None).unwrap();
    assert!(out.is_empty() && out.pick_residual.is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Exact picks from any hypocenter inside the network are located at it.
    /// Sources just below a layer top are excluded: there the original's ray
    /// tracing treats distant rays as horizontal with a zero depth derivative
    /// (`hytrh.for`, `U > .9999`), which can stall the depth (kept as in the
    /// original, see PORTING.md).
    #[test]
    fn recovers_random_hypocenters(
        north in -20.0f64..20.0,
        east in -20.0f64..20.0,
        z in 0.5f64..25.0,
        ot in 0.0f64..60.0,
    ) {
        prop_assume!([2.0, 6.0, 15.0].iter().all(|top| !(0.0..0.5).contains(&(z - top))));
        let model = CrustModel::with_ratio(layered(), 1.73);
        let (lat, lon) = offset(LAT0, LON0, north, east);
        let net = network(12, 40.0);
        let p = exact_picks(&model, &net, &[(lat, lon, z, T0 + ot)]);
        let mut c = config();
        c.trial_depths = vec![5.0, 15.0];
        let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
        let loc = out.event(0);
        prop_assert_eq!(loc.status, Status::Located);
        // The depth derivative jumps at layer tops, so a source near one
        // (or near the edge of the network) can converge to a nearby point
        // that fits the data almost as well; it stays within its errors.
        prop_assert!(loc.rms < 0.01, "{:?}", loc);
        let dh = km((loc.latitude, loc.longitude), (lat, lon));
        prop_assert!(dh < 0.05_f64.max(2.0 * loc.erh), "{:?}", loc);
        prop_assert!((loc.model_depth - z).abs() < 0.1_f64.max(2.0 * loc.erz), "{:?} vs {}", loc, z);
        if dh < 0.05 && (loc.model_depth - z).abs() < 0.1 {
            prop_assert!((loc.origin_time - T0 - ot).abs() < 0.02);
        }
    }

    /// Locating never panics on arbitrary picks, and invalid ones fail only
    /// their event.
    #[test]
    fn arbitrary_picks_do_not_panic(
        times in prop::collection::vec(-1.0f64..30.0, 4..20),
        codes in prop::collection::vec(-1i64..11, 20),
        stations in prop::collection::vec(-1i64..14, 20),
        z in 0.0f64..40.0,
        legacy in any::<bool>(),
    ) {
        let model = CrustModel::with_ratio(layered(), 1.73);
        let net = network(12, 40.0);
        let n = times.len();
        let p = PickSet {
            offsets: vec![0, n as i64],
            station: stations[..n].to_vec(),
            phase: (0..n as i64).map(|i| i64::from(i % 3 == 0)).collect(),
            time: times.iter().map(|t| if *t < 0.0 { f64::NAN } else { T0 + t }).collect(),
            code: codes[..n].to_vec(),
        };
        let c = Config {
            trial_depths: vec![z],
            legacy_hypoinverse141: legacy,
            ..Config::default()
        };
        let out = locate(&c, &model, &net.stations(), &p.picks(), None).unwrap();
        prop_assert_eq!(out.len(), 1);
        let bad = (0..n).find(|&i| {
            !(0..13).contains(&p.station[i]) || !(0..10).contains(&p.code[i]) || p.time[i].is_nan()
        });
        if let Some(i) = bad {
            prop_assert_eq!(out.status[0], 4);
            prop_assert_eq!(out.invalid_pick[0], i as i64);
        } else {
            prop_assert_ne!(out.status[0], 4);
        }
    }
}
