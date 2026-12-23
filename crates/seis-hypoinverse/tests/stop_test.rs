//! Two real events whose depths are poorly resolved, so that the
//! convergence test of `hyloc.for` decides where the iterations end, and
//! so the solution: from iteration 5 (after both weightings have started)
//! the original stops when the RMS changes by less than `DRQT` (0.001 s)
//! or the last step was shorter than `DQUIT` (0.04 km), provided the depth
//! has been freed or is fixed for the event; or after `ITRLIM` (20)
//! iterations, provided the RMS is less than `RBACK` (0.02 s) above its
//! smallest so far. A synthetic case checks the depth condition.
//!
//! For each event, `tests/data/stop_test` holds the files that the seis
//! reference wrapper (`seis.test.reference.hypoinverse`) wrote for a seis
//! case study (station file, CRH models, a phase file with the trial in
//! the header) and the archive `hyp2000` wrote from them. The picks are
//! seis's, on open network data: the UUSS network (UU, doi:10.7914/SN/UU)
//! for Bingham Canyon; the Berkeley Digital Seismic Network (BK,
//! doi:10.7932/BDSN) through the NCEDC (doi:10.7932/NCEDC) for Delta.
//! Bingham Canyon's model is its study's (the UUSS Wasatch Front model);
//! Delta's CRH files hold the model of `seis.examples.make_synthetic`
//! instead of its study's, which comes from HypoDD's example 2 and which
//! seis does not redistribute. Legacy mode follows the original to the
//! same iteration; the default mode, or a trial that the header's
//! precision did not round, can stop at another (see `PORTING.md`,
//! "Reference inputs and the stop test").

mod common;

use common::synth::{self, Case, SynthTrial, Tolerance};
use common::{Diffs, RunView};
use seis_hypoinverse::formats::{
    ArchiveEvent, Dataset, Letters, TrialSource, build_dataset, read_archive, read_crh,
    read_stations,
};
use seis_hypoinverse::{Config, CrustModel, Locations, Remark, Status, VelocityModel};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/stop_test")
}

/// The files of `name`, read with the crate's readers.
struct Event {
    model: CrustModel,
    data: Dataset,
    input: Vec<ArchiveEvent>,
}

fn event(name: &str) -> Event {
    let read = |suffix: &str| common::read(&data_dir().join(format!("{name}{suffix}")));
    let stations = read_stations(&read(".sta")).unwrap();
    let (_, p) = read_crh(&read("_p.crh")).unwrap();
    let (_, s) = read_crh(&read("_s.crh")).unwrap();
    let input = read_archive(&read(".phs")).unwrap();
    let data = build_dataset(
        &stations,
        &[],
        &input,
        Letters::default(),
        TrialSource::Header,
    )
    .unwrap();
    let model = CrustModel::with_s_model(VelocityModel::Layered(p), VelocityModel::Layered(s));
    Event { model, data, input }
}

/// The event located with the reference wrapper's settings (the
/// defaults).
fn located(ev: &Event, legacy: bool) -> Locations {
    let out = synth::locate_data(&Config::default(), legacy, &ev.model, &ev.data);
    assert_eq!(out.event(0).status, Status::Located);
    out
}

fn diffs(ev: &Event, out: &Locations, legacy: bool, arc: &ArchiveEvent) -> Diffs {
    let view = RunView {
        model: &ev.model,
        legacy,
        data: &ev.data,
        input: &ev.input,
        out,
    };
    common::compare(&view, 0, arc)
}

/// The original's result for `name`: its archive and its iteration count.
/// The stored archive always, with the count of the run that wrote it;
/// with `SEIS_BIN_DIR` also a fresh run on the same files, whose count is
/// read from its print file (`ITR`, columns 27-30 of the summary line,
/// `hylst.for`).
fn originals(name: &str, recorded_iterations: i64) -> Vec<(ArchiveEvent, i64)> {
    let parse = |text: &str| {
        let mut a = read_archive(text).unwrap();
        assert_eq!(a.len(), 1);
        a.remove(0)
    };
    let stored = common::read(&data_dir().join(format!("{name}.arc")));
    let mut runs = vec![(parse(&stored), recorded_iterations)];
    if let Some(bin) = common::oracle_binary() {
        let phases = common::read(&data_dir().join(format!("{name}.phs")));
        let (fresh, itr) = run_original(&bin, name, "", &phases);
        assert_eq!(fresh.lines().next(), stored.lines().next());
        runs.push((parse(&fresh), itr));
    }
    runs
}

/// The archive and the iteration count of a run of the original on the
/// files of `name` with the phase file `phases` (one event), in the folder
/// of `name` and `label`.
fn run_original(bin: &Path, name: &str, label: &str, phases: &str) -> (String, i64) {
    let dir = synth::case_dir(&format!("stop_test_{name}{label}"));
    for suffix in [".sta", "_p.crh", "_s.crh"] {
        let file = format!("{name}{suffix}");
        std::fs::copy(data_dir().join(&file), dir.join(&file)).unwrap();
    }
    std::fs::write(dir.join(format!("{name}.phs")), phases).unwrap();
    // The commands of the seis reference wrapper.
    let commands = format!(
        "200 T 1900 0\nLET 5 2 3 2 2\nH71 1 3 3\nSTA '{name}.sta'\n\
         CRH 1 '{name}_p.crh'\nCRH 2 '{name}_s.crh'\nSAL 1 2\nZTR 5.00 F\n\
         MIN 4\nERR 0.100\nERF T\nREP F F\nTOP F\nLST 0 0 0\nKPR 2\nCOP 3\n\
         CAR 1\nPHS '{name}.phs'\nPRT 'out.prt'\nARC 'out.arc'\n"
    );
    std::fs::write(dir.join("run.hyp"), commands).unwrap();
    for out in ["out.arc", "out.prt"] {
        let _ = std::fs::remove_file(dir.join(out));
    }
    synth::run_oracle(bin, &dir, "run.hyp");
    let [itr] = printed_iterations(&common::read(&dir.join("out.prt")))[..] else {
        panic!("one event expected in the print file");
    };
    (common::read(&dir.join("out.arc")), itr)
}

/// Case study 10 (Bingham Canyon, 2013-04-04 15:10 UTC), 7 P picks. The
/// trial is at 10.82 km and the steps aim above the model top: three
/// air-quake halvings bring the depth to 1.35 km, just above the 1.4 km
/// layer top, where it is unresolved (a fourth singular value of 4e-7,
/// remark `-`). From the header's trial the RMS falls by 0.0014 s at
/// iteration 5, just more than `DRQT`, after a step of 1.35 km; the
/// original goes on and stops at iteration 7, after a step of 0.02 km
/// (RMS 0.25 s). From the catalog's trial before the header rounded it
/// (by 0.005 s, 0.004 minutes and 2 m) the RMS rises by 0.0007 s at
/// iteration 5 and legacy mode stops there, 0.13 s later and 0.15 km away
/// horizontally, 0.03 km in depth (RMS 0.29 s).
#[test]
fn bingham_canyon_trial_precision_decides_the_stop() {
    let mut ev = event("bingham_canyon");
    let legacy = located(&ev, true);
    let default = located(&ev, false);
    for (arc, itr) in originals("bingham_canyon", 7) {
        assert_eq!(legacy.event(0).iterations, itr);
        let d = diffs(&ev, &legacy, true, &arc);
        let v = synth::violations(&d, &Tolerance::legacy(), &arc.header);
        assert!(v.is_empty(), "legacy: {v:?}");
        let d = diffs(&ev, &default, false, &arc);
        let v = synth::violations(&d, &Tolerance::default(), &arc.header);
        assert!(v.is_empty(), "default: {v:?}");
    }
    let (rms, time) = (legacy.event(0).rms, legacy.event(0).origin_time);
    let d = &mut ev.data;
    // The header's trial: 57.69 s, 40 32.85N, 112 7.09W, 10.82 km.
    assert!((d.trial_origin_time[0] - 1365088257.69).abs() < 1e-6);
    assert!((d.trial_latitude[0] - (40.0 + 32.85 / 60.0)).abs() < 1e-9);
    assert!((d.trial_longitude[0] + 112.0 + 7.09 / 60.0).abs() < 1e-9);
    assert!((d.trial_depth[0] - 10.82).abs() < 1e-9);
    d.trial_origin_time[0] = 1365088257.694695;
    d.trial_latitude[0] = 40.54743787602333;
    d.trial_longitude[0] = -112.11824217870358;
    d.trial_depth[0] = 10.82215;
    let moved = located(&ev, true).event(0);
    assert_eq!(moved.iterations, 5);
    assert!(moved.rms > rms + 0.03, "{} {rms}", moved.rms);
    assert!(
        moved.origin_time - time > 0.1,
        "{}",
        moved.origin_time - time
    );
}

/// The same event from a trial one unit of the header earlier (0.01 s),
/// farther north and farther east (0.01 minute each), on which legacy mode
/// and the original stop at different iterations (issue #81). At iteration
/// 4 the travel time to HER is 2.13998 s; the original's single-precision
/// hypocenter, 0.4 m farther from the station, makes it 2.14004 s. Both
/// keep whole hundredths, 213 and 214, so that the residual differs by 0.01
/// s and the RMS by 0.0017 s: from iteration 4 to 5 it changes by 0.0007 s
/// in legacy mode, less than `DRQT`, and by 0.0013 s in the original, which
/// goes on to iteration 7. The original compiled in double precision stops
/// at iteration 5, at RMSs within 1e-6 s of legacy mode's in every
/// iteration (`PORTING.md`, "Single precision in the original").
#[test]
fn a_time_near_a_hundredth_moves_the_stop() {
    let mut ev = event("bingham_canyon");
    let d = &mut ev.data;
    d.trial_origin_time[0] -= 0.01;
    d.trial_latitude[0] += 0.01 / 60.0;
    d.trial_longitude[0] += 0.01 / 60.0;
    let legacy = located(&ev, true);
    assert_eq!(legacy.event(0).iterations, 5);
    assert!((legacy.event(0).rms - 0.286_970_6).abs() < 1e-6);
    // HER at iteration 4: 10.5478 km away, the source at 2.705 km.
    let time = |distance| ev.model.p.legacy_ray(distance, 2.705, 1.502).unwrap().time;
    let (exact, single) = (time(10.547_798_67), time(10.548_229_22));
    assert!((2.1399..2.14).contains(&exact), "{exact}");
    assert!((2.14..2.1401).contains(&single), "{single}");
    if let Some(bin) = common::oracle_binary() {
        let stored = common::read(&data_dir().join("bingham_canyon.phs"));
        let trial = "201304041510576940 3285112  709 1082";
        assert!(stored.starts_with(trial));
        let phases = stored.replacen(trial, "201304041510576840 3286112  708 1082", 1);
        let (_, itr) = run_original(&bin, "bingham_canyon", "_moved", &phases);
        assert_eq!(itr, 7);
    }
}

/// Case study 08 (Delta, 2023-10-18 16:29 UTC, M4.2): the originals' 11 P
/// picks, the closest station 54 km away, in the model of
/// `seis.examples.make_synthetic` (5.0, 6.0, 6.6 and 8.0 km/s from 0, 4,
/// 15 and 30 km; S at P/1.75, not read: there are no S picks). The steps
/// shrink to 0.031 km before iteration 8, below `DQUIT`, and the original
/// stops there (9.27 km, RMS 0.06 s); so do both modes, the default mode
/// 0.02 km shallower. From the catalog's trial before the header rounded it
/// (by 0.0007 s, 0.003 minutes and 3 m), legacy mode goes on and stops at
/// iteration 10, 0.03 km deeper.
#[test]
fn delta_trial_precision_moves_the_stop() {
    let mut ev = event("delta");
    let legacy = located(&ev, true);
    let default = located(&ev, false);
    for (arc, itr) in originals("delta", 8) {
        assert_eq!(legacy.event(0).iterations, itr);
        assert_eq!(default.event(0).iterations, itr);
        let d = diffs(&ev, &legacy, true, &arc);
        let v = synth::violations(&d, &Tolerance::legacy(), &arc.header);
        assert!(v.is_empty(), "legacy: {v:?}");
        // The default mode's exact times move the residual weights of the
        // down-weighted readings by up to 0.055.
        let d = diffs(&ev, &default, false, &arc);
        let tol = Tolerance {
            weight: 0.06,
            ..Tolerance::default()
        };
        let v = synth::violations(&d, &tol, &arc.header);
        assert!(v.is_empty(), "default: {v:?}");
    }
    let d = &mut ev.data;
    // The header's trial: 16:29:12.66, 38 10.98N, 121 38.57W, 3.68 km.
    assert!((d.trial_origin_time[0] - 1697646552.66).abs() < 1e-6);
    assert!((d.trial_latitude[0] - (38.0 + 10.98 / 60.0)).abs() < 1e-9);
    assert!((d.trial_longitude[0] + 121.0 + 38.57 / 60.0).abs() < 1e-9);
    assert!((d.trial_depth[0] - 3.68).abs() < 1e-9);
    d.trial_origin_time[0] = 1697646552.659315;
    d.trial_latitude[0] = 38.18295599754952;
    d.trial_longitude[0] = -121.64282368200867;
    d.trial_depth[0] = 3.67711;
    let moved = located(&ev, true);
    assert_eq!(moved.event(0).iterations, 10);
    let deeper = moved.model_depth[0] - legacy.model_depth[0];
    assert!(deeper > 0.02 && deeper < 0.04, "{deeper}");
}

/// `ITR` of every event of a print file (columns 27-30 of the line after
/// each summary heading, `hylst.for`).
fn printed_iterations(prt: &str) -> Vec<i64> {
    let lines: Vec<&str> = prt.lines().collect();
    (1..lines.len())
        .filter(|&i| lines[i - 1].starts_with(" NSTA NPHS  DMIN MODEL GAP ITR"))
        .map(|i| lines[i][26..30].trim().parse().unwrap())
        .collect()
}

/// The free-depth case: 12 synthetic events, their trials 4 km below the
/// truth, with `DXFIX` 0 and the depth free (`fix_depth` false) or fixed.
fn free_depth_case(fix_depth: bool) -> (Case, CrustModel) {
    let (p, _) = synth::layered_texts();
    let model = CrustModel::with_ratio(VelocityModel::Layered(read_crh(&p).unwrap().1), 1.73);
    let mut sp = synth::spec(41, 12);
    sp.depth = (4.0, 16.0);
    sp.outliers = 0.0;
    sp.s_fraction = 0.5;
    let mut synth = synth::generate(&sp, &model);
    for ev in &mut synth.events {
        ev.trial = SynthTrial::Full(
            ' ',
            (ev.origin_time * 100.0).round() / 100.0,
            synth::quantize(ev.latitude),
            synth::quantize(ev.longitude),
            ((ev.depth + 4.0) * 100.0).round() / 100.0,
        );
    }
    let mut config = Config::default();
    config.damping.dxfix = 0.0;
    config.fix_depth = fix_depth;
    let case = Case {
        name: format!("stop_test_free_depth_{fix_depth}"),
        commands: vec![
            "CRH 1 'p.crh'".into(),
            "POS 1.73".into(),
            "DAM 0 30 0.5 0.9 0.012 0.02 0.6 50 250".into(),
        ],
        files: vec![("p.crh".into(), p)],
        trial_source: TrialSource::Terminator,
        config,
        model: model.clone(),
        synth,
        with_delays: false,
    };
    (case, model)
}

/// The depth condition of the convergence test: the RMS change and step
/// tests end the location only once the depth is free, or if it is fixed
/// for the event. With `DXFIX` 0 (`DAM`; the default is 7 km) the depth is
/// never freed, so neither test can end the location: each event, its
/// depth held at the trial 4 km below the truth, runs to the iteration
/// limit (iteration 21; remark `-`, the depth held) in both modes and in
/// the original, although its RMS settles within a few iterations. With
/// the depth fixed for the event (`ZTR ... T`) the same events stop
/// before the limit.
#[test]
fn the_stop_waits_for_the_free_depth() {
    for fix_depth in [false, true] {
        let (case, model) = free_depth_case(fix_depth);
        let run = case.run();
        let printed = run.oracle.as_ref().map(|_| {
            printed_iterations(&common::read(&synth::case_dir(&case.name).join("syn.prt")))
        });
        for out in [&run.rust, &run.legacy] {
            assert_eq!(out.len(), 12);
            for e in 0..out.len() {
                let l = out.event(e);
                assert_eq!(l.status, Status::Located);
                assert_eq!(l.n_free, 3, "event {}", e + 1);
                assert_eq!(l.remark, Remark::DepthFixed, "event {}", e + 1);
                assert_eq!(l.model_depth, l.trial_depth, "event {}", e + 1);
                if fix_depth {
                    assert!(l.iterations < 21, "event {}: {l:?}", e + 1);
                } else {
                    assert_eq!(l.iterations, 21, "event {}: {l:?}", e + 1);
                }
            }
        }
        if let (Some(oracle), Some(printed)) = (&run.oracle, printed) {
            assert_eq!(printed.len(), 12);
            for (e, arc) in oracle.iter().enumerate() {
                if fix_depth {
                    assert!(printed[e] < 21, "event {}: {}", e + 1, printed[e]);
                } else {
                    assert_eq!(printed[e], 21, "event {}", e + 1);
                }
                let arc = arc.as_ref().unwrap();
                let d = common::compare(&run.view(&model, true), e, arc);
                let v = synth::violations(&d, &Tolerance::legacy(), &arc.header);
                assert!(
                    v.is_empty(),
                    "fix_depth {fix_depth}, event {}: {v:?}",
                    e + 1
                );
            }
        }
    }
}
